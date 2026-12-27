// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Unit tests for near-lossless Ling-3.3-flash FP8_E4M3 -> BFP8_b & Row-Calibrated K-BFP4 streaming packer.
#include "ling_pack.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_fails = 0;

void check(bool cond, const char *msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fails;
    }
}

double compute_pcc(const std::vector<float> &a, const std::vector<float> &b) {
    double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
    const size_t n = a.size();
    for (size_t i = 0u; i < n; ++i) {
        const double x = double(a[i]), y = double(b[i]);
        sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y;
    }
    const double dn = double(n);
    const double cov = sxy - sx * sy / dn;
    const double vx = sxx - sx * sx / dn;
    const double vy = syy - sy * sy / dn;
    return (vx > 0.0 && vy > 0.0) ? (cov / std::sqrt(vx * vy)) : 0.0;
}

double compute_snr_db(const std::vector<float> &ref, const std::vector<float> &q) {
    double sig = 0.0, noise = 0.0;
    for (size_t i = 0u; i < ref.size(); ++i) {
        const double a = double(ref[i]), d = double(ref[i]) - double(q[i]);
        sig += a * a;
        noise += d * d;
    }
    return 10.0 * std::log10(sig / std::max(noise, 1e-30));
}

// Quantize FP32 -> OCP E4M3FN byte (nearest) for synthetic shard test
uint8_t f32_to_e4m3fn(float x) {
    uint8_t best = 0u;
    float best_d = 1e30f;
    for (uint32_t c = 0u; c < 256u; ++c) {
        const float v = ling::fp8_e4m3fn_to_f32(uint8_t(c));
        if (std::isnan(v)) continue;
        const float d = std::fabs(v - x);
        if (d < best_d) {
            best_d = d;
            best = uint8_t(c);
        }
    }
    return best;
}

void test_e4m3fn_lut() {
    check(ling::fp8_e4m3fn_to_f32(0x00u) == 0.0f, "e4m3fn 0x00 == 0");
    check(ling::fp8_e4m3fn_to_f32(0x80u) == 0.0f && std::signbit(ling::fp8_e4m3fn_to_f32(0x80u)), "e4m3fn 0x80 == -0");
    check(ling::fp8_e4m3fn_to_f32(0x38u) == 1.0f, "e4m3fn 0x38 == 1.0");
    check(ling::fp8_e4m3fn_to_f32(0xB8u) == -1.0f, "e4m3fn 0xB8 == -1.0");
    check(ling::fp8_e4m3fn_to_f32(0x7Eu) == 448.0f, "e4m3fn 0x7E == 448.0");
    check(ling::fp8_e4m3fn_to_f32(0xFEu) == -448.0f, "e4m3fn 0xFE == -448.0");
    check(ling::fp8_e4m3fn_to_f32(0x01u) == 1.0f / 512.0f, "e4m3fn 0x01 == 2^-9");
    check(std::isnan(ling::fp8_e4m3fn_to_f32(0x7Fu)), "e4m3fn 0x7F == NaN");
    check(std::isnan(ling::fp8_e4m3fn_to_f32(0xFFu)), "e4m3fn 0xFF == NaN");
    std::printf("[PASS] OCP FP8 E4M3FN LUT bit-exact checks\n");
}

void test_bfp8_and_kbfp4_accuracy() {
    constexpr uint32_t R = 128u;
    constexpr uint32_t C = 4096u;
    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Generate FP8 block-128 quantized weight matrix
    std::vector<uint8_t> w_fp8(size_t(R) * C);
    std::vector<float> scale_inv(size_t(R / 128u) * (C / 128u));
    for (uint32_t bc = 0u; bc < C / 128u; ++bc) {
        scale_inv[bc] = (0.015f + 0.01f * std::fabs(nd(rng))) / 448.0f;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        const float r_mult = 0.7f + 0.6f * std::fabs(nd(rng));
        for (uint32_t c = 0u; c < C; ++c) {
            const float sc = scale_inv[c / 128u];
            const float v = std::clamp(nd(rng) * 0.012f * r_mult / sc, -448.0f, 448.0f);
            w_fp8[size_t(r) * C + c] = f32_to_e4m3fn(v);
        }
    }

    std::vector<float> w_ref(size_t(R) * C);
    ling::dequant_fp8_block128_rows(w_fp8.data(), scale_inv.data(), R, C, 0u, R, w_ref.data());

    // Random activation x[4, C]
    std::vector<float> x(4u * C);
    for (auto &xv : x) xv = nd(rng);
    auto matmul_ref = [&](const std::vector<float> &W) {
        std::vector<float> y(4u * R, 0.0f);
        for (uint32_t b = 0u; b < 4u; ++b) {
            for (uint32_t r = 0u; r < R; ++r) {
                double acc = 0.0;
                for (uint32_t c = 0u; c < C; ++c) acc += double(x[b * C + c]) * double(W[size_t(r) * C + c]);
                y[b * R + r] = float(acc);
            }
        }
        return y;
    };
    const std::vector<float> y_ref = matmul_ref(w_ref);

    // 1. BFP8_b strips
    std::vector<uint8_t> bfp8_buf(size_t(R / 16u) * C * 17u);
    std::vector<float> w_bfp8(size_t(R) * C);
    for (uint32_t s = 0u; s < R / 16u; ++s) {
        uint8_t *dst = bfp8_buf.data() + size_t(s) * C * 17u;
        ling::pack_bfp8_strip(w_ref.data() + size_t(s * 16u) * C, C, dst);
        for (uint32_t r = 0u; r < 16u; ++r) {
            ling::unpack_bfp8_strip_row(dst, C, r, w_bfp8.data() + size_t(s * 16u + r) * C);
        }
    }
    const double pcc8 = compute_pcc(y_ref, matmul_ref(w_bfp8));
    const double snr8 = compute_snr_db(w_ref, w_bfp8);
    std::printf("[TEST] BFP8_b (8.50 bpw)          : MVMUL_PCC=%.6f | weight_SNR=%.2f dB\n", pcc8, snr8);
    check(pcc8 >= 0.9999, "BFP8_b MVMUL_PCC >= 0.9999");

    // 2. Row-calibrated K-BFP4 strips
    std::vector<uint8_t> bfp4_buf(size_t(R / 16u) * C * 9u);
    std::vector<float> alphas(R);
    std::vector<float> w_bfp4(size_t(R) * C);
    for (uint32_t s = 0u; s < R / 16u; ++s) {
        uint8_t *dst = bfp4_buf.data() + size_t(s) * C * 9u;
        ling::pack_kbfp4_strip_row_alpha(w_ref.data() + size_t(s * 16u) * C, C, dst, alphas.data() + s * 16u, 4u);
        for (uint32_t r = 0u; r < 16u; ++r) {
            ling::unpack_kbfp4_strip_row(dst, C, r, alphas[s * 16u + r], w_bfp4.data() + size_t(s * 16u + r) * C);
        }
    }
    const double pcc4 = compute_pcc(y_ref, matmul_ref(w_bfp4));
    const double snr4 = compute_snr_db(w_ref, w_bfp4);
    std::printf("[TEST] K-BFP4+row_alpha (4.50 bpw): MVMUL_PCC=%.6f | weight_SNR=%.2f dB\n", pcc4, snr4);
    check(pcc4 >= 0.9935, "K-BFP4+row_alpha MVMUL_PCC >= 0.9935");
}

void test_synthetic_shard_roundtrip() {
    // Write a minimal valid safetensors shard with 1 routed expert (L4 E0) + 1 KDA proj + 1 norm -> pack_ling_shard_file
    const std::string dir = "/tmp/test_ling_pack_out";
    const std::string shard = "/tmp/test_ling_pack_shard.safetensors";
    if (std::system(("rm -rf " + dir + " " + shard).c_str()) != 0) {}

    const size_t w13_n = size_t(ling::LING_MOE_HIDDEN) * ling::LING_DIM; // 1280 * 4096
    const size_t s13_n = size_t(ling::LING_MOE_HIDDEN / 128u) * (ling::LING_DIM / 128u); // 10 * 32
    const size_t w2_n = size_t(ling::LING_DIM) * ling::LING_MOE_HIDDEN; // 4096 * 1280
    const size_t s2_n = size_t(ling::LING_DIM / 128u) * (ling::LING_MOE_HIDDEN / 128u); // 32 * 10
    const size_t norm_n = ling::LING_DIM;

    std::vector<uint8_t> payload;
    auto push_bytes = [&](const void *p, size_t n) -> std::pair<uint64_t, uint64_t> {
        const uint64_t o0 = payload.size();
        const auto *b = static_cast<const uint8_t *>(p);
        payload.insert(payload.end(), b, b + n);
        return {o0, payload.size()};
    };

    std::vector<uint8_t> e_w13(w13_n, 0x38u); // 1.0 in e4m3fn
    std::vector<float> e_s13(s13_n, 0.01f);
    std::vector<uint8_t> e_w2(w2_n, 0xB8u); // -1.0 in e4m3fn
    std::vector<float> e_s2(s2_n, 0.02f);
    std::vector<uint16_t> norm_w(norm_n, 0x3F80u); // 1.0 in BF16

    const auto o_gw = push_bytes(e_w13.data(), e_w13.size());
    const auto o_gs = push_bytes(e_s13.data(), e_s13.size() * 4u);
    const auto o_uw = push_bytes(e_w13.data(), e_w13.size());
    const auto o_us = push_bytes(e_s13.data(), e_s13.size() * 4u);
    const auto o_dw = push_bytes(e_w2.data(), e_w2.size());
    const auto o_ds = push_bytes(e_s2.data(), e_s2.size() * 4u);
    const auto o_nm = push_bytes(norm_w.data(), norm_w.size() * 2u);

    auto entry = [](const char *name, const char *dt, const char *sh, std::pair<uint64_t, uint64_t> o) {
        return std::string("\"") + name + "\":{\"dtype\":\"" + dt + "\",\"shape\":" + sh +
               ",\"data_offsets\":[" + std::to_string(o.first) + "," + std::to_string(o.second) + "]}";
    };
    std::string hdr = "{";
    hdr += entry("model.layers.4.mlp.experts.0.gate_proj.weight", "F8_E4M3", "[1280,4096]", o_gw) + ",";
    hdr += entry("model.layers.4.mlp.experts.0.gate_proj.weight_scale_inv", "F32", "[10,32]", o_gs) + ",";
    hdr += entry("model.layers.4.mlp.experts.0.up_proj.weight", "F8_E4M3", "[1280,4096]", o_uw) + ",";
    hdr += entry("model.layers.4.mlp.experts.0.up_proj.weight_scale_inv", "F32", "[10,32]", o_us) + ",";
    hdr += entry("model.layers.4.mlp.experts.0.down_proj.weight", "F8_E4M3", "[4096,1280]", o_dw) + ",";
    hdr += entry("model.layers.4.mlp.experts.0.down_proj.weight_scale_inv", "F32", "[32,10]", o_ds) + ",";
    hdr += entry("model.layers.4.input_layernorm.weight", "BF16", "[4096]", o_nm);
    hdr += "}";

    const int fd = ::open(shard.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    check(fd >= 0, "create synthetic shard");
    const uint64_t hlen = hdr.size();
    check(::write(fd, &hlen, 8u) == 8, "write hdr len");
    check(::write(fd, hdr.data(), hdr.size()) == ssize_t(hdr.size()), "write hdr");
    check(::write(fd, payload.data(), payload.size()) == ssize_t(payload.size()), "write payload");
    ::close(fd);

    ling::ShardPackStats st{};
    std::string err;
    const bool ok = ling::pack_ling_shard_file(shard, dir, 4u, &st, &err, 2u);
    if (!ok) std::fprintf(stderr, "pack_ling_shard_file err: %s\n", err.c_str());
    check(ok, "pack_ling_shard_file succeeded");
    check(st.experts_packed == 1u, "packed 1 routed expert");
    check(st.backbone_tensors == 1u, "packed 1 backbone tensor");

    // Read back packed expert 0 chip 0 gate_proj row 0 and down_proj row 0 to verify exact values!
    const int efd = ::open((dir + "/experts_kbfp4.bin").c_str(), O_RDONLY);
    check(efd >= 0, "open experts_kbfp4.bin");
    std::vector<uint8_t> chip0(ling::LING_EXP_COMPACT_CHIP_B);
    check(::pread(efd, chip0.data(), chip0.size(), 0) == ssize_t(chip0.size()), "read packed chip0");
    ::close(efd);

    const auto *a_gate = reinterpret_cast<const float *>(chip0.data() + ling::LING_EXP_W13_CHIP_B * 2u + ling::LING_EXP_W2_CHIP_B);
    const float *a_down = a_gate + ling::LING_MOE_HIDDEN_CHIP * 2u;
    std::vector<float> g0(ling::LING_DIM), d0(ling::LING_MOE_HIDDEN_CHIP);
    ling::unpack_kbfp4_strip_row(chip0.data(), ling::LING_DIM, 0u, a_gate[0], g0.data());
    ling::unpack_kbfp4_strip_row(chip0.data() + ling::LING_EXP_W13_CHIP_B * 2u, ling::LING_MOE_HIDDEN_CHIP, 0u,
                                 a_down[0], d0.data());
    check(std::fabs(g0[0] - 0.01f) < 1e-4f, "unpacked gate_proj[0,0] == +0.01");
    check(std::fabs(d0[0] - (-0.02f)) < 1e-4f, "unpacked down_proj[0,0] == -0.02");
    if (std::system(("rm -rf " + dir + " " + shard).c_str()) != 0) {}
    std::printf("[PASS] Synthetic Ling shard pack + readback round-trip (g0=%.5f, d0=%.5f)\n", g0[0], d0[0]);
}

} // namespace

int main() {
    test_e4m3fn_lut();
    test_bfp8_and_kbfp4_accuracy();
    test_synthetic_shard_roundtrip();
    if (g_fails > 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_fails);
        return 1;
    }
    std::printf("ALL LING PACKER TESTS PASSED!\n");
    return 0;
}
