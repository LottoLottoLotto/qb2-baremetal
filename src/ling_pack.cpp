// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ling_pack.h"
#include "nc_ttq.h"
#include "requant.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>

namespace ling {

namespace {

std::array<float, 256> build_e4m3fn_lut() noexcept {
    std::array<float, 256> lut{};
    for (uint32_t code = 0u; code < 256u; ++code) {
        const uint32_t exp = (code >> 3u) & 0xFu;
        const uint32_t man = code & 0x7u;
        if (exp == 15u && man == 7u) {
            lut[code] = std::numeric_limits<float>::quiet_NaN();
            continue;
        }
        float val = 0.0f;
        if (exp == 0u) {
            val = float(man) * (1.0f / 512.0f); // 2^-6 * (man / 8)
        } else {
            const int shift = int(exp) - 7;
            const float sc = (shift >= 0) ? float(1u << uint32_t(shift)) : (1.0f / float(1u << uint32_t(-shift)));
            val = (1.0f + float(man) * 0.125f) * sc;
        }
        lut[code] = (code & 0x80u) ? -val : val;
    }
    return lut;
}

bool pwrite_all(int fd, uint64_t off, const void *src, size_t nbytes, std::string *err) {
    const auto *p = static_cast<const uint8_t *>(src);
    size_t done = 0u;
    while (done < nbytes) {
        const ssize_t w = ::pwrite(fd, p + done, nbytes - done, static_cast<off_t>(off + done));
        if (w <= 0) {
            if (err) *err = std::string("pwrite failed: ") + std::strerror(errno);
            return false;
        }
        done += size_t(w);
    }
    return true;
}

bool write_all_append(int fd, const void *src, size_t nbytes, uint64_t *out_off, std::string *err) {
    const off_t cur = ::lseek(fd, 0, SEEK_END);
    if (cur < 0) {
        if (err) *err = std::string("lseek(SEEK_END) failed: ") + std::strerror(errno);
        return false;
    }
    const uint64_t aligned = (uint64_t(cur) + 63u) & ~uint64_t(63u);
    if (aligned > uint64_t(cur)) {
        uint8_t zeros[64]{};
        if (!pwrite_all(fd, uint64_t(cur), zeros, size_t(aligned - uint64_t(cur)), err)) return false;
    }
    if (!pwrite_all(fd, aligned, src, nbytes, err)) return false;
    if (out_off) *out_off = aligned;
    return true;
}

bool ensure_dir(const std::string &dir, std::string *err) {
    struct stat st{};
    if (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return true;
    if (::mkdir(dir.c_str(), 0755) != 0 && errno != EEXIST) {
        if (err) *err = "mkdir(" + dir + ") failed: " + std::strerror(errno);
        return false;
    }
    return true;
}

// Fast MSE-optimal 16-element BFP4_b section packer (matches requant.cpp::pack_bfp4_section layout).
// Also returns reconstructed sum(w*q) and sum(q*q) for exact closed-form row least-squares alpha_ls!
inline uint8_t pack_bfp4_section_fast(const float *v, float inv_alpha, uint8_t *nib8,
                                      double &dot_wq, double &dot_qq) noexcept {
    float g[16];
    uint8_t max_exp = 0u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        const float gi = v[i] * inv_alpha;
        g[i] = gi;
        if (gi != 0.0f) {
            const uint32_t raw = std::bit_cast<uint32_t>(std::fabs(gi));
            const uint8_t e = uint8_t((raw >> 23u) & 0xFFu);
            if (e > max_exp) max_exp = e;
        }
    }
    if (max_exp == 0u) {
        std::memset(nib8, 0, 8u);
        return 0u;
    }

    auto eval_exp = [&](uint8_t exp, double &out_err, uint8_t tmp_nibs[16], float tmp_q[16]) {
        const float scale = std::ldexp(1.0f, int(exp) - 129);
        const float inv_s = 1.0f / scale;
        double err = 0.0;
        for (uint32_t i = 0u; i < 16u; ++i) {
            const float gi = g[i];
            const uint32_t sgn = std::signbit(gi) ? 8u : 0u;
            uint32_t mag = uint32_t(std::floor(std::fabs(gi) * inv_s + 0.5f));
            if (mag > 7u) mag = 7u;
            const float qi = (mag == 0u) ? 0.0f : (sgn ? -scale * float(mag) : scale * float(mag));
            tmp_nibs[i] = (mag == 0u) ? 0u : uint8_t(sgn | mag);
            tmp_q[i] = qi;
            const double d = double(qi) - double(gi);
            err += d * d;
        }
        out_err = err;
    };

    uint8_t best_exp = max_exp;
    uint8_t nib_a[16], nib_b[16];
    float q_a[16], q_b[16];
    double err_a = 0.0, err_b = 0.0;
    eval_exp(max_exp, err_a, nib_a, q_a);
    const uint8_t *use_n = nib_a;
    const float *use_q = q_a;
    if (max_exp > 1u) {
        eval_exp(uint8_t(max_exp - 1u), err_b, nib_b, q_b);
        if (err_b < err_a) {
            best_exp = uint8_t(max_exp - 1u);
            use_n = nib_b;
            use_q = q_b;
        }
    }
    for (uint32_t i = 0u; i < 8u; ++i) {
        nib8[i] = uint8_t(use_n[2u * i] | (use_n[2u * i + 1u] << 4u));
    }
    for (uint32_t i = 0u; i < 16u; ++i) {
        dot_wq += double(v[i]) * double(use_q[i]);
        dot_qq += double(use_q[i]) * double(use_q[i]);
    }
    return best_exp;
}

// Helper: extract `[rn, cols]` FP32 rows [r0..r0+rn) from either FP8_E4M3 (+block128 scale) or BF16 or F32 tensor.
bool extract_rows_f32(const ds::DsTensorView &w, const ds::DsTensorView *scale, uint32_t r0, uint32_t rn,
                      uint32_t c0, uint32_t cn, float *dst_f32, std::string *err) {
    if (w.ndim != 2u) {
        if (err) *err = "extract_rows_f32: expected 2D tensor";
        return false;
    }
    const uint32_t rows = uint32_t(w.shape[0]);
    const uint32_t cols = uint32_t(w.shape[1]);
    if (r0 + rn > rows || c0 + cn > cols) {
        if (err) *err = "extract_rows_f32: slice out of bounds";
        return false;
    }
    if (w.dtype == ds::DsDtype::F8_E4M3) {
        if (!scale || scale->dtype != ds::DsDtype::F32 || scale->ndim != 2u) {
            if (err) *err = "extract_rows_f32: missing F32 weight_scale_inv for F8_E4M3 tensor";
            return false;
        }
        const auto *sc_ptr = reinterpret_cast<const float *>(scale->data);
        const uint32_t sc_cols = uint32_t(scale->shape[1]);
        for (uint32_t r = 0u; r < rn; ++r) {
            const uint32_t gr = r0 + r;
            const uint32_t sr = gr >> 7u;
            const uint8_t *w_row = w.data + size_t(gr) * cols + c0;
            float *d_row = dst_f32 + size_t(r) * cn;
            for (uint32_t c = 0u; c < cn; ++c) {
                const uint32_t gc = c0 + c;
                const float s = sc_ptr[size_t(sr) * sc_cols + (gc >> 7u)];
                d_row[c] = fp8_e4m3fn_to_f32(w_row[c]) * s;
            }
        }
        return true;
    }
    if (w.dtype == ds::DsDtype::BF16) {
        const auto *bf_ptr = reinterpret_cast<const uint16_t *>(w.data);
        for (uint32_t r = 0u; r < rn; ++r) {
            const uint16_t *w_row = bf_ptr + size_t(r0 + r) * cols + c0;
            float *d_row = dst_f32 + size_t(r) * cn;
            for (uint32_t c = 0u; c < cn; ++c) {
                d_row[c] = ds::DsSafetensors::bf16_to_f32(w_row[c]);
            }
        }
        return true;
    }
    if (w.dtype == ds::DsDtype::F32) {
        const auto *f_ptr = reinterpret_cast<const float *>(w.data);
        for (uint32_t r = 0u; r < rn; ++r) {
            std::memcpy(dst_f32 + size_t(r) * cn, f_ptr + size_t(r0 + r) * cols + c0, size_t(cn) * sizeof(float));
        }
        return true;
    }
    if (err) *err = std::string("extract_rows_f32: unsupported dtype ") + ds::ds_dtype_name(w.dtype);
    return false;
}

bool starts_with(std::string_view s, std::string_view p) noexcept {
    return s.size() >= p.size() && s.substr(0u, p.size()) == p;
}
bool ends_with(std::string_view s, std::string_view p) noexcept {
    return s.size() >= p.size() && s.substr(s.size() - p.size()) == p;
}

// Determine TP=4 sharding mode for non-routed Ling-3.3-flash / DSpark linear weights.
enum class ShardKind : uint8_t {
    Raw = 0,          // Native BF16 / F32 stored unmodified
    Bfp8RowShard = 1, // [rows, cols] -> 4 chips of [rows/4, cols] BFP8_b
    Bfp8ColShard = 2, // [rows, cols] -> 4 chips of [rows, cols/4] BFP8_b
    Bfp8Repl = 3,     // [rows, cols] -> 1 replicated copy [rows, cols] BFP8_b
};

ShardKind classify_backbone_tensor(std::string_view name, const ds::DsTensorView &tv) noexcept {
    if (tv.ndim != 2u) return ShardKind::Raw;
    // Keep all native BF16/F32 small/sensitive tensors unquantized:
    // routers (mlp.gate.weight), KDA b_proj, CSA indexer.*, CSA g_proj, DSpark confidence_head.
    if (tv.dtype != ds::DsDtype::F8_E4M3) {
        // Exception: lm_head.weight [157184, 4096] BF16 -> BFP8_b row-sharded (43 dB SNR, saves 0.6 GiB GDDR6)
        if (name == "lm_head.weight") return ShardKind::Bfp8RowShard;
        // DSpark BF16 large projections -> BFP8_b TP=4
        if (starts_with(name, "dspark.layers.")) {
            if (ends_with(name, ".attention.q_b_proj.weight") || ends_with(name, ".attention.kv_b_proj.weight") ||
                ends_with(name, ".mlp.shared_experts.gate_proj.weight") ||
                ends_with(name, ".mlp.shared_experts.up_proj.weight")) {
                return ShardKind::Bfp8RowShard;
            }
            if (ends_with(name, ".attention.dense.weight") ||
                ends_with(name, ".mlp.shared_experts.down_proj.weight")) {
                return ShardKind::Bfp8ColShard;
            }
            if (ends_with(name, ".attention.q_a_proj.weight") ||
                ends_with(name, ".attention.kv_a_proj_with_mqa.weight")) {
                return ShardKind::Bfp8Repl;
            }
        }
        return ShardKind::Raw;
    }

    // All F8_E4M3 2D non-routed linear matrices -> BFP8_b (PCC=0.999975 vs FP8!):
    if (ends_with(name, ".attention.o_proj.weight") || ends_with(name, ".attention.dense.weight") ||
        ends_with(name, ".mlp.down_proj.weight") || ends_with(name, ".mlp.shared_experts.down_proj.weight")) {
        return ShardKind::Bfp8ColShard;
    }
    if (ends_with(name, ".attention.q_a_proj.weight") || ends_with(name, ".attention.kv_a_proj_with_mqa.weight")) {
        return ShardKind::Bfp8Repl;
    }
    // KDA q/k/v/f/g_proj [8192,4096], CSA q_b_proj [12288,1536], Dense/Shared gate_proj & up_proj -> RowShard!
    return ShardKind::Bfp8RowShard;
}

const char *shard_kind_str(ShardKind k) noexcept {
    switch (k) {
    case ShardKind::Raw: return "RAW";
    case ShardKind::Bfp8RowShard: return "BFP8_ROW4";
    case ShardKind::Bfp8ColShard: return "BFP8_COL4";
    case ShardKind::Bfp8Repl: return "BFP8_REPL";
    }
    return "RAW";
}

bool pack_matrix_bfp8_4chip(const ds::DsTensorView &w, const ds::DsTensorView *scale, ShardKind kind,
                            std::vector<uint8_t> &out_buf, std::string *err) {
    const uint32_t rows = uint32_t(w.shape[0]);
    const uint32_t cols = uint32_t(w.shape[1]);
    const uint32_t n_chips = (kind == ShardKind::Bfp8Repl) ? 1u : LING_NUM_CHIPS;
    const uint32_t chip_rows = (kind == ShardKind::Bfp8RowShard) ? (rows / LING_NUM_CHIPS) : rows;
    const uint32_t chip_cols = (kind == ShardKind::Bfp8ColShard) ? (cols / LING_NUM_CHIPS) : cols;
    if ((chip_rows % 16u) != 0u || (chip_cols % 16u) != 0u) {
        if (err) *err = "pack_matrix_bfp8_4chip: non-tile-aligned dimensions";
        return false;
    }
    const uint32_t n_strips = chip_rows >> 4u;
    const size_t strip_b = size_t(chip_cols) * 17u;
    const size_t chip_b = size_t(n_strips) * strip_b;
    out_buf.resize(size_t(n_chips) * chip_b);

    std::vector<float> rows16(size_t(16u) * chip_cols);
    for (uint32_t c = 0u; c < n_chips; ++c) {
        const uint32_t r_base = (kind == ShardKind::Bfp8RowShard) ? (c * chip_rows) : 0u;
        const uint32_t c_base = (kind == ShardKind::Bfp8ColShard) ? (c * chip_cols) : 0u;
        uint8_t *dst_chip = out_buf.data() + size_t(c) * chip_b;
        for (uint32_t s = 0u; s < n_strips; ++s) {
            if (!extract_rows_f32(w, scale, r_base + s * 16u, 16u, c_base, chip_cols, rows16.data(), err)) {
                return false;
            }
            pack_bfp8_strip(rows16.data(), chip_cols, dst_chip + size_t(s) * strip_b);
        }
    }
    return true;
}

} // namespace

float fp8_e4m3fn_to_f32(uint8_t code) noexcept {
    static const std::array<float, 256> kLut = build_e4m3fn_lut();
    return kLut[code];
}

void dequant_fp8_block128_rows(const uint8_t *w_fp8, const float *scale_inv, uint32_t rows, uint32_t cols,
                               uint32_t r0, uint32_t rn, float *dst_f32) noexcept {
    const uint32_t sc_cols = (cols + 127u) >> 7u;
    (void)rows;
    for (uint32_t r = 0u; r < rn; ++r) {
        const uint32_t gr = r0 + r;
        const uint32_t sr = gr >> 7u;
        const uint8_t *src_r = w_fp8 + size_t(gr) * cols;
        float *dst_r = dst_f32 + size_t(r) * cols;
        for (uint32_t c = 0u; c < cols; ++c) {
            dst_r[c] = fp8_e4m3fn_to_f32(src_r[c]) * scale_inv[size_t(sr) * sc_cols + (c >> 7u)];
        }
    }
}

void pack_bfp8_strip(const float *rows16, uint32_t cols, uint8_t *dst_strip) noexcept {
    nc::pack_bfp8_strip_chunked(rows16, cols, dst_strip);
}

void pack_kbfp4_strip_row_alpha(const float *rows16, uint32_t cols, uint8_t *dst_strip, float alpha_out[16],
                                uint32_t num_phases) noexcept {
    const uint32_t k_tiles = cols >> 4u;
    const uint32_t n_ph = (num_phases == 0u) ? 1u : num_phases;
    std::vector<uint8_t> best_exp(k_tiles);
    std::vector<uint8_t> best_nib(size_t(k_tiles) * 8u);
    std::vector<uint8_t> cur_exp(k_tiles);
    std::vector<uint8_t> cur_nib(size_t(k_tiles) * 8u);

    for (uint32_t r = 0u; r < 16u; ++r) {
        const float *row = rows16 + size_t(r) * cols;
        double sum_ww = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            sum_ww += double(row[c]) * double(row[c]);
        }
        if (sum_ww == 0.0) {
            alpha_out[r] = 1.0f;
            std::memset(best_exp.data(), 0, k_tiles);
            std::memset(best_nib.data(), 0, size_t(k_tiles) * 8u);
        } else {
            double best_err = std::numeric_limits<double>::infinity();
            float best_alpha = 1.0f;
            for (uint32_t ph = 0u; ph < n_ph; ++ph) {
                const float inv_alpha = (ph == 0u) ? 1.0f : std::pow(2.0f, -float(ph) / float(n_ph));
                double dot_wq = 0.0;
                double dot_qq = 0.0;
                for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                    cur_exp[kt] = pack_bfp4_section_fast(row + size_t(kt) * 16u, inv_alpha,
                                                         cur_nib.data() + size_t(kt) * 8u, dot_wq, dot_qq);
                }
                const double alpha_ls = (dot_qq > 1e-30) ? (dot_wq / dot_qq) : 1.0;
                // ||w - alpha_ls * q||^2 = sum_ww - dot_wq^2 / dot_qq
                const double err = sum_ww - ((dot_qq > 1e-30) ? (dot_wq * dot_wq / dot_qq) : 0.0);
                if (err < best_err) {
                    best_err = err;
                    best_alpha = float(alpha_ls);
                    std::memcpy(best_exp.data(), cur_exp.data(), k_tiles);
                    std::memcpy(best_nib.data(), cur_nib.data(), size_t(k_tiles) * 8u);
                }
            }
            alpha_out[r] = best_alpha;
        }

        // Write this row into hardware 128-tile-chunked BFP4_b strip layout (identical to nc::pack_bfp4_strip_chunked!)
        for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
            const uint32_t ct = std::min(128u, k_tiles - first_t);
            uint8_t *e_ptr = dst_strip + size_t(first_t) * 144u;
            uint8_t *d_ptr = e_ptr + size_t(ct) * 16u;
            for (uint32_t lt = 0u; lt < ct; ++lt) {
                const uint32_t kt = first_t + lt;
                e_ptr[size_t(lt) * 16u + r] = best_exp[kt];
                std::memcpy(d_ptr + (size_t(lt) * 16u + r) * 8u, best_nib.data() + size_t(kt) * 8u, 8u);
            }
        }
    }
}

void unpack_kbfp4_strip_row(const uint8_t *strip, uint32_t cols, uint32_t row_in_strip, float alpha,
                            float *dst_f32) noexcept {
    const uint32_t k_tiles = cols >> 4u;
    for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
        const uint32_t ct = std::min(128u, k_tiles - first_t);
        const uint8_t *chunk = strip + size_t(first_t) * 144u;
        const uint8_t *dat = chunk + size_t(ct) * 16u;
        for (uint32_t lt = 0u; lt < ct; ++lt) {
            const uint8_t exp = chunk[size_t(lt) * 16u + row_in_strip];
            const uint8_t *np = dat + (size_t(lt) * 16u + row_in_strip) * 8u;
            float *out = dst_f32 + size_t(first_t + lt) * 16u;
            if (exp == 0u) {
                std::memset(out, 0, 16u * sizeof(float));
                continue;
            }
            const float scale = std::ldexp(1.0f, int(exp) - 129) * alpha;
            for (uint32_t b = 0u; b < 8u; ++b) {
                const uint8_t byte = np[b];
                const uint8_t lo = byte & 0x0Fu;
                const uint8_t hi = byte >> 4u;
                const float vlo = float(lo & 7u) * scale;
                const float vhi = float(hi & 7u) * scale;
                out[2u * b + 0u] = (lo & 8u) ? -vlo : vlo;
                out[2u * b + 1u] = (hi & 8u) ? -vhi : vhi;
            }
        }
    }
}

void unpack_bfp8_strip_row(const uint8_t *strip, uint32_t cols, uint32_t row_in_strip, float *dst_f32) noexcept {
    nc::unpack_bfp8_strip_row(strip, cols, row_in_strip, dst_f32);
}

bool pack_routed_expert_4chip(const ds::DsTensorView &gate_w, const ds::DsTensorView *gate_s,
                              const ds::DsTensorView &up_w, const ds::DsTensorView *up_s,
                              const ds::DsTensorView &down_w, const ds::DsTensorView *down_s,
                              uint8_t *dst_4chip, std::string *err, uint32_t num_phases) {
    if (!gate_w.matches_shape({LING_MOE_HIDDEN, LING_DIM}) || !up_w.matches_shape({LING_MOE_HIDDEN, LING_DIM}) ||
        !down_w.matches_shape({LING_DIM, LING_MOE_HIDDEN})) {
        if (err) *err = "pack_routed_expert_4chip: unexpected expert tensor shape";
        return false;
    }

    std::vector<float> rows16_w13(size_t(16u) * LING_DIM);
    std::vector<float> rows16_w2(size_t(16u) * LING_MOE_HIDDEN_CHIP);

    for (uint32_t chip = 0u; chip < LING_NUM_CHIPS; ++chip) {
        uint8_t *chip_dst = dst_4chip + size_t(chip) * LING_EXP_COMPACT_CHIP_B;
        uint8_t *w1_dst = chip_dst;
        uint8_t *w3_dst = w1_dst + LING_EXP_W13_CHIP_B;
        uint8_t *w2_dst = w3_dst + LING_EXP_W13_CHIP_B;
        auto *a_gate = reinterpret_cast<float *>(w2_dst + LING_EXP_W2_CHIP_B);
        float *a_up = a_gate + LING_MOE_HIDDEN_CHIP;
        float *a_down = a_up + LING_MOE_HIDDEN_CHIP;

        const uint32_t h0 = chip * LING_MOE_HIDDEN_CHIP;
        // gate_proj & up_proj: [320, 4096] = 20 strips/chip
        for (uint32_t s = 0u; s < LING_MOE_HIDDEN_TILES; ++s) {
            if (!extract_rows_f32(gate_w, gate_s, h0 + s * 16u, 16u, 0u, LING_DIM, rows16_w13.data(), err)) {
                return false;
            }
            pack_kbfp4_strip_row_alpha(rows16_w13.data(), LING_DIM, w1_dst + size_t(s) * LING_EXP_W13_STRIP_B,
                                       a_gate + s * 16u, num_phases);

            if (!extract_rows_f32(up_w, up_s, h0 + s * 16u, 16u, 0u, LING_DIM, rows16_w13.data(), err)) {
                return false;
            }
            pack_kbfp4_strip_row_alpha(rows16_w13.data(), LING_DIM, w3_dst + size_t(s) * LING_EXP_W13_STRIP_B,
                                       a_up + s * 16u, num_phases);
        }
        // down_proj: [4096, 320] = 256 strips/chip
        for (uint32_t s = 0u; s < LING_DIM_TILES; ++s) {
            if (!extract_rows_f32(down_w, down_s, s * 16u, 16u, h0, LING_MOE_HIDDEN_CHIP, rows16_w2.data(), err)) {
                return false;
            }
            pack_kbfp4_strip_row_alpha(rows16_w2.data(), LING_MOE_HIDDEN_CHIP, w2_dst + size_t(s) * LING_EXP_W2_STRIP_B,
                                       a_down + s * 16u, num_phases);
        }
    }
    return true;
}

bool pack_ling_shard_file(const std::string &shard_path, const std::string &out_dir, uint32_t num_threads,
                          ShardPackStats *stats, std::string *err, uint32_t num_phases) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!ensure_dir(out_dir, err)) return false;

    ds::DsSafetensors st;
    if (!st.open_file(shard_path, err)) return false;

    const std::vector<std::string> names = st.tensor_names();

    // Partition tensors into routed experts vs word_embeddings vs vision vs backbone
    std::set<std::pair<uint32_t, uint32_t>> expert_pairs;
    std::vector<std::string> backbone_names;
    std::vector<std::string> vit_names;
    bool has_embed = false;

    for (const auto &k : names) {
        if (ends_with(k, "_scale_inv")) continue;
        if (k == "model.word_embeddings.weight") {
            has_embed = true;
            continue;
        }
        if (starts_with(k, "model.visual.") || starts_with(k, "linear_proj.")) {
            vit_names.push_back(k);
            continue;
        }
        const size_t pos = k.find(".mlp.experts.");
        if (pos != std::string::npos) {
            // model.layers.<l>.mlp.experts.<e>.<proj>.weight
            uint32_t l = 0u, e = 0u;
            if (std::sscanf(k.c_str(), "model.layers.%u.mlp.experts.%u.", &l, &e) == 2) {
                expert_pairs.insert({l, e});
                continue;
            }
        }
        backbone_names.push_back(k);
    }

    uint64_t bytes_written = 0u;

    // 1. Word embeddings -> embed_bf16.bin
    if (has_embed) {
        const ds::DsTensorView *tv = st.find("model.word_embeddings.weight");
        if (!tv || tv->dtype != ds::DsDtype::BF16 || !tv->matches_shape({LING_VOCAB, LING_DIM})) {
            if (err) *err = "unexpected model.word_embeddings.weight shape/dtype";
            return false;
        }
        const std::string ep = out_dir + "/embed_bf16.bin";
        const int fd = ::open(ep.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            if (err) *err = "open(" + ep + ") failed";
            return false;
        }
        const bool ok = pwrite_all(fd, 0u, tv->data, tv->nbytes, err);
        ::fsync(fd);
        ::close(fd);
        if (!ok) return false;
        bytes_written += tv->nbytes;
    }

    // 2. Routed experts -> pre-positioned pwrite into experts_kbfp4.bin across `num_threads` threads
    std::vector<std::pair<uint32_t, uint32_t>> experts(expert_pairs.begin(), expert_pairs.end());
    if (!experts.empty()) {
        const std::string ex_path = out_dir + "/experts_kbfp4.bin";
        const int ex_fd = ::open(ex_path.c_str(), O_WRONLY | O_CREAT, 0644);
        if (ex_fd < 0) {
            if (err) *err = "open(" + ex_path + ") failed: " + std::strerror(errno);
            return false;
        }
        const uint32_t nt = std::max(1u, std::min<uint32_t>(num_threads, uint32_t(experts.size())));
        std::atomic<size_t> next_idx{0u};
        std::atomic<bool> failed{false};
        std::mutex err_mu;
        std::string first_err;

        std::vector<std::thread> workers;
        workers.reserve(nt);
        for (uint32_t ti = 0u; ti < nt; ++ti) {
            workers.emplace_back([&]() {
                std::vector<uint8_t> buf(LING_EXP_COMPACT_4CHIP_B);
                for (;;) {
                    if (failed.load(std::memory_order_relaxed)) break;
                    const size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
                    if (i >= experts.size()) break;
                    const uint32_t l = experts[i].first;
                    const uint32_t e = experts[i].second;
                    const std::string p = "model.layers." + std::to_string(l) + ".mlp.experts." + std::to_string(e) + ".";
                    const ds::DsTensorView *gw = st.find(p + "gate_proj.weight");
                    const ds::DsTensorView *gs = st.find(p + "gate_proj.weight_scale_inv");
                    const ds::DsTensorView *uw = st.find(p + "up_proj.weight");
                    const ds::DsTensorView *us = st.find(p + "up_proj.weight_scale_inv");
                    const ds::DsTensorView *dw = st.find(p + "down_proj.weight");
                    const ds::DsTensorView *ds_v = st.find(p + "down_proj.weight_scale_inv");
                    std::string lerr;
                    if (!gw || !uw || !dw) {
                        lerr = "missing gate/up/down tensor for " + p;
                    } else if (!pack_routed_expert_4chip(*gw, gs, *uw, us, *dw, ds_v, buf.data(), &lerr, num_phases)) {
                    } else {
                        const uint64_t off = uint64_t(ling_expert_global_id(l, e)) * LING_EXP_COMPACT_4CHIP_B;
                        pwrite_all(ex_fd, off, buf.data(), buf.size(), &lerr);
                    }
                    if (!lerr.empty()) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (first_err.empty()) first_err = lerr;
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
            });
        }
        for (auto &th : workers) th.join();
        ::fdatasync(ex_fd);
        ::close(ex_fd);
        if (failed.load()) {
            if (err) *err = first_err;
            return false;
        }
        bytes_written += uint64_t(experts.size()) * LING_EXP_COMPACT_4CHIP_B;
    }

    // 3. Non-routed backbone tensors -> backbone_4chip.bin + backbone_index.tsv
    if (!backbone_names.empty()) {
        const std::string bb_path = out_dir + "/backbone_4chip.bin";
        const std::string idx_path = out_dir + "/backbone_index.tsv";
        const int bb_fd = ::open(bb_path.c_str(), O_WRONLY | O_CREAT, 0644);
        if (bb_fd < 0) {
            if (err) *err = "open(" + bb_path + ") failed";
            return false;
        }
        std::ofstream idx(idx_path, std::ios::app);
        std::vector<uint8_t> tmp_buf;
        for (const auto &k : backbone_names) {
            const ds::DsTensorView *tv = st.find(k);
            if (!tv) continue;
            const ds::DsTensorView *sc = st.find(k + "_scale_inv");
            const ShardKind kind = classify_backbone_tensor(k, *tv);
            uint64_t off = 0u;
            size_t sz = 0u;
            if (kind == ShardKind::Raw) {
                if (!write_all_append(bb_fd, tv->data, tv->nbytes, &off, err)) {
                    ::close(bb_fd);
                    return false;
                }
                sz = tv->nbytes;
            } else {
                if (!pack_matrix_bfp8_4chip(*tv, sc, kind, tmp_buf, err)) {
                    ::close(bb_fd);
                    return false;
                }
                if (!write_all_append(bb_fd, tmp_buf.data(), tmp_buf.size(), &off, err)) {
                    ::close(bb_fd);
                    return false;
                }
                sz = tmp_buf.size();
            }
            const uint64_t d0 = (tv->ndim >= 1u) ? tv->shape[0] : 0u;
            const uint64_t d1 = (tv->ndim >= 2u) ? tv->shape[1] : 0u;
            const uint64_t d2 = (tv->ndim >= 3u) ? tv->shape[2] : 0u;
            idx << k << '\t' << shard_kind_str(kind) << '\t' << ds::ds_dtype_name(tv->dtype) << '\t'
                << tv->ndim << '\t' << d0 << '\t' << d1 << '\t' << d2 << '\t' << off << '\t' << sz << '\n';
            bytes_written += sz;
        }
        idx.flush();
        ::fdatasync(bb_fd);
        ::close(bb_fd);
    }

    // 4. Vision tensors -> vit_bf16.bin + vit_index.tsv (native BF16/F32 preserved bit-for-bit!)
    if (!vit_names.empty()) {
        const std::string vp = out_dir + "/vit_bf16.bin";
        const std::string ip = out_dir + "/vit_index.tsv";
        const int vfd = ::open(vp.c_str(), O_WRONLY | O_CREAT, 0644);
        if (vfd < 0) {
            if (err) *err = "open(" + vp + ") failed";
            return false;
        }
        std::ofstream idx(ip, std::ios::app);
        for (const auto &k : vit_names) {
            const ds::DsTensorView *tv = st.find(k);
            if (!tv) continue;
            uint64_t off = 0u;
            if (!write_all_append(vfd, tv->data, tv->nbytes, &off, err)) {
                ::close(vfd);
                return false;
            }
            const uint64_t d0 = (tv->ndim >= 1u) ? tv->shape[0] : 0u;
            const uint64_t d1 = (tv->ndim >= 2u) ? tv->shape[1] : 0u;
            const uint64_t d2 = (tv->ndim >= 3u) ? tv->shape[2] : 0u;
            idx << k << "\tRAW\t" << ds::ds_dtype_name(tv->dtype) << '\t' << tv->ndim << '\t'
                << d0 << '\t' << d1 << '\t' << d2 << '\t' << off << '\t' << tv->nbytes << '\n';
            bytes_written += tv->nbytes;
        }
        idx.flush();
        ::fdatasync(vfd);
        ::close(vfd);
    }

    st.release_page_cache();
    if (stats) {
        stats->experts_packed = uint32_t(experts.size());
        stats->backbone_tensors = uint32_t(backbone_names.size());
        stats->vit_tensors = uint32_t(vit_names.size());
        stats->wrote_embed = has_embed;
        stats->bytes_written = bytes_written;
        stats->elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

bool pack_ling_dspark_file(const std::string &draft_path, const std::string &out_dir, uint32_t num_threads,
                           ShardPackStats *stats, std::string *err, uint32_t num_phases) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!ensure_dir(out_dir, err)) return false;

    ds::DsSafetensors st;
    if (!st.open_file(draft_path, err)) return false;

    const std::vector<std::string> names = st.tensor_names();
    std::set<std::pair<uint32_t, uint32_t>> expert_pairs;
    std::vector<std::string> non_exp;

    for (const auto &k : names) {
        uint32_t l = 0u, e = 0u;
        if (std::sscanf(k.c_str(), "dspark.layers.%u.mlp.experts.%u.", &l, &e) == 2) {
            expert_pairs.insert({l, e});
        } else {
            non_exp.push_back(k);
        }
    }

    uint64_t bytes_written = 0u;

    // 1. DSpark routed experts (3 * 128 = 384 experts)
    std::vector<std::pair<uint32_t, uint32_t>> experts(expert_pairs.begin(), expert_pairs.end());
    if (!experts.empty()) {
        // Verify exact shape on first expert before packing!
        const std::string p0 = "dspark.layers." + std::to_string(experts[0].first) + ".mlp.experts." +
                               std::to_string(experts[0].second) + ".";
        const ds::DsTensorView *gw0 = st.find(p0 + "gate_proj.weight");
        if (!gw0 || !gw0->matches_shape({LING_MOE_HIDDEN, LING_DIM})) {
            if (err) {
                *err = "pack_ling_dspark_file: unexpected DSpark expert gate_proj shape [" +
                       std::to_string(gw0 ? gw0->shape[0] : 0u) + ", " +
                       std::to_string(gw0 ? gw0->shape[1] : 0u) + "] (expected [1280, 4096])";
            }
            return false;
        }
        const std::string ex_path = out_dir + "/dspark_experts_kbfp4.bin";
        const int ex_fd = ::open(ex_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (ex_fd < 0) {
            if (err) *err = "open(" + ex_path + ") failed";
            return false;
        }
        const uint32_t nt = std::max(1u, std::min<uint32_t>(num_threads, uint32_t(experts.size())));
        std::atomic<size_t> next_idx{0u};
        std::atomic<bool> failed{false};
        std::mutex err_mu;
        std::string first_err;
        std::vector<std::thread> workers;
        workers.reserve(nt);
        for (uint32_t ti = 0u; ti < nt; ++ti) {
            workers.emplace_back([&]() {
                std::vector<uint8_t> buf(LING_EXP_COMPACT_4CHIP_B);
                for (;;) {
                    if (failed.load(std::memory_order_relaxed)) break;
                    const size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
                    if (i >= experts.size()) break;
                    const uint32_t l = experts[i].first;
                    const uint32_t e = experts[i].second;
                    const std::string p = "dspark.layers." + std::to_string(l) + ".mlp.experts." + std::to_string(e) + ".";
                    const ds::DsTensorView *gw = st.find(p + "gate_proj.weight");
                    const ds::DsTensorView *uw = st.find(p + "up_proj.weight");
                    const ds::DsTensorView *dw = st.find(p + "down_proj.weight");
                    std::string lerr;
                    if (!gw || !uw || !dw) {
                        lerr = "missing DSpark expert tensor under " + p;
                    } else if (!pack_routed_expert_4chip(*gw, nullptr, *uw, nullptr, *dw, nullptr, buf.data(), &lerr,
                                                         num_phases)) {
                    } else {
                        const uint64_t off = uint64_t(l * LING_DSPARK_EXPERTS + e) * LING_EXP_COMPACT_4CHIP_B;
                        pwrite_all(ex_fd, off, buf.data(), buf.size(), &lerr);
                    }
                    if (!lerr.empty()) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (first_err.empty()) first_err = lerr;
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
            });
        }
        for (auto &th : workers) th.join();
        ::fdatasync(ex_fd);
        ::close(ex_fd);
        if (failed.load()) {
            if (err) *err = first_err;
            return false;
        }
        bytes_written += uint64_t(experts.size()) * LING_EXP_COMPACT_4CHIP_B;
    }

    // 2. DSpark non-expert tensors -> dspark_4chip.bin + dspark_index.tsv
    const std::string dp = out_dir + "/dspark_4chip.bin";
    const std::string ip = out_dir + "/dspark_index.tsv";
    const int dfd = ::open(dp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (dfd < 0) {
        if (err) *err = "open(" + dp + ") failed";
        return false;
    }
    std::ofstream idx(ip, std::ios::trunc);
    std::vector<uint8_t> tmp_buf;
    for (const auto &k : non_exp) {
        const ds::DsTensorView *tv = st.find(k);
        if (!tv) continue;
        const ShardKind kind = classify_backbone_tensor(k, *tv);
        uint64_t off = 0u;
        size_t sz = 0u;
        if (kind == ShardKind::Raw) {
            if (!write_all_append(dfd, tv->data, tv->nbytes, &off, err)) {
                ::close(dfd);
                return false;
            }
            sz = tv->nbytes;
        } else {
            if (!pack_matrix_bfp8_4chip(*tv, nullptr, kind, tmp_buf, err)) {
                ::close(dfd);
                return false;
            }
            if (!write_all_append(dfd, tmp_buf.data(), tmp_buf.size(), &off, err)) {
                ::close(dfd);
                return false;
            }
            sz = tmp_buf.size();
        }
        const uint64_t d0 = (tv->ndim >= 1u) ? tv->shape[0] : 0u;
        const uint64_t d1 = (tv->ndim >= 2u) ? tv->shape[1] : 0u;
        const uint64_t d2 = (tv->ndim >= 3u) ? tv->shape[2] : 0u;
        idx << k << '\t' << shard_kind_str(kind) << '\t' << ds::ds_dtype_name(tv->dtype) << '\t'
            << tv->ndim << '\t' << d0 << '\t' << d1 << '\t' << d2 << '\t' << off << '\t' << sz << '\n';
        bytes_written += sz;
    }
    idx.flush();
    ::fdatasync(dfd);
    ::close(dfd);
    st.release_page_cache();

    if (stats) {
        stats->experts_packed = uint32_t(experts.size());
        stats->backbone_tensors = uint32_t(non_exp.size());
        stats->bytes_written = bytes_written;
        stats->elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

} // namespace ling
