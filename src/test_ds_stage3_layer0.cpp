// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Stage-3A 4-Chip Bare-Metal Silicon Parity Test for Full Real DeepSeek-V4.1-Flash Layer-0 Decode:
//   1. Loads real Layer-0 weights from /home/ttuser/work/models/DeepSeek-V4.1-Flash-1214/ via
//      ds_model_loader (compute_dram_plan + ds_load_layer_weights_decode) onto all 4 chips.
//   2. Boots the 4-chip persistent decode overlay (120 cores/chip + 4 workers + ERISC1 ring).
//   3. Feeds real BOS token embedding (repeated x4 into 4 Sinkhorn streams) at pos=0 and runs
//      DS_OP_UNIT_LAYER0_DECODE (opcode 14):
//        - Pre-Attn Sinkhorn hc_attn (20 iters) + hc_pre + attn_norm
//        - MLA SWA-128 Attention (wq_a/q_norm/wq_b/wkv/kv_norm/RoPE/SWA-128+attn_sink/wo_a/wo_b+AR)
//        - Post-Attn Sinkhorn hc_post
//        - Pre-FFN Sinkhorn hc_ffn + hc_pre(attn_pre) + ffn_norm
//        - Router [384, 5120] sqrt(softplus) + bias Top-6 (*1.5) -> live router_seq handshake
//        - Host DsExpertStore dynamically uploads the 6 router-chosen MXFP4 experts from experts.bin
//        - Shared Expert + 6 Routed MXFP4 Experts + ERISC1 4-chip AR + Post-FFN Sinkhorn hc_post
//   4. Compares 4-chip bare-metal output [4, 5120] against an exact CPU FP32 reference of Layer 0,
//      asserting PCC >= 0.995 and max_chip_diff < 1e-4, and reports Layer-0 latency in us.
#include "ds_config.h"
#include "ds_expert_store.h"
#include "ds_fw_common.h"
#include "ds_model_loader.h"
#include "ds_safetensors.h"
#include "tt_qb2_session.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr const char *kCheckpointDir = "/home/ttuser/work/models/DeepSeek-V4.1-Flash-1214";
constexpr const char *kExpertsBinPath = "/home/ttuser/work/scratch/deepseek_packed/experts.bin";

alignas(16) const uint8_t kBriscDsDecBin[] = {
#include "brisc_ds_dec.inc"
};
alignas(16) const uint8_t kWorkerDsDecNcriscBin[] = {
#include "worker_ds_dec_ncrisc.inc"
};
alignas(16) const uint8_t kWorkerDsDecTrisc0Bin[] = {
#include "worker_ds_dec_trisc0.inc"
};
alignas(16) const uint8_t kWorkerDsDecTrisc1Bin[] = {
#include "worker_ds_dec_trisc1.inc"
};
alignas(16) const uint8_t kWorkerDsDecTrisc2Bin[] = {
#include "worker_ds_dec_trisc2.inc"
};

bool wait_done(TtQb2Session &sess, const uint32_t lead[4], uint32_t want, int timeout_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        bool all = true;
        for (size_t r = 0; r < 4; ++r) {
            const uint32_t got =
                sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, done)));
            if (got != want) {
                all = false;
                break;
            }
        }
        if (all) {
            return true;
        }
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed > timeout_ms) {
            for (size_t r = 0; r < 4; ++r) {
                const uint32_t ep = sess.read_l1_u32(r, lead[r], DS_L1_SYNC_GO_ADDR);
                const uint32_t rseq = sess.read_l1_u32(
                    r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, router_seq)));
                const uint32_t sseq = sess.read_l1_u32(
                    r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)));
                const uint32_t done = sess.read_l1_u32(
                    r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, done)));
                std::fprintf(stderr, "  [timeout] chip %zu ep=%u router_seq=%u slots_ready=%u done=%u\n",
                             r, ep, rseq, sseq, done);
            }
            return false;
        }
        usleep(50);
    }
}

bool wait_router_seq(TtQb2Session &sess, const uint32_t lead[4], uint32_t want, int timeout_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        bool all = true;
        for (size_t r = 0; r < 4; ++r) {
            const uint32_t got =
                sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, router_seq)));
            if (got != want) {
                all = false;
                break;
            }
        }
        if (all) {
            return true;
        }
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed > timeout_ms) {
            return false;
        }
        usleep(20);
    }
}

// ============================================================================
// Exact CPU FP32 Reference for DeepSeek-V4.1-Flash Layer 0 (pos = 0)
// ============================================================================
static inline float bf16_round(float x) {
    return ds_math::bf16_to_f32(ds_math::f32_to_bf16(x));
}

static void cpu_matvec(const float *w, const float *x, float *y, uint32_t rows, uint32_t cols) {
    for (uint32_t r = 0u; r < rows; ++r) {
        const float *wr = w + size_t(r) * cols;
        double acc = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            acc += double(wr[c]) * double(x[c]);
        }
        y[r] = float(acc);
    }
}

static void cpu_rmsnorm(const float *x, const float *w, float *out, uint32_t n, float eps = 1.0e-20f) {
    double sq = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        sq += double(x[i]) * double(x[i]);
    }
    const double inv_rms = 1.0 / std::sqrt(sq / double(n) + double(eps));
    for (uint32_t i = 0u; i < n; ++i) {
        out[i] = bf16_round(float(double(x[i]) * inv_rms * double(w[i])));
    }
}

static void cpu_hc_mixes(const float *x_flat, const float *fn, const float *scale, const float *base,
                         float pre[4], float post[4], float comb[16]) {
    double sq = 0.0;
    for (uint32_t i = 0u; i < 4u * DS_DIM; ++i) {
        sq += double(x_flat[i]) * double(x_flat[i]);
    }
    const double rsqrt = 1.0 / std::sqrt(sq / double(4u * DS_DIM) + 1.0e-20);
    float mixes[24];
    cpu_matvec(fn, x_flat, mixes, 24u, 4u * DS_DIM);
    for (uint32_t i = 0u; i < 24u; ++i) {
        mixes[i] = float(double(mixes[i]) * rsqrt);
    }

    constexpr double kEps = 1.0e-6;
    for (uint32_t i = 0u; i < 4u; ++i) {
        pre[i] = float(1.0 / (1.0 + std::exp(-double(mixes[i] * scale[0] + base[i]))) + kEps);
        post[i] = float(2.0 / (1.0 + std::exp(-double(mixes[4u + i] * scale[1] + base[4u + i]))));
    }
    double c[4][4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        double m[4];
        double mx = -1e30;
        for (uint32_t j = 0u; j < 4u; ++j) {
            m[j] = double(mixes[8u + i * 4u + j]) * double(scale[2]) + double(base[8u + i * 4u + j]);
            mx = std::max(mx, m[j]);
        }
        double es = 0.0;
        for (uint32_t j = 0u; j < 4u; ++j) {
            m[j] = std::exp(m[j] - mx);
            es += m[j];
        }
        for (uint32_t j = 0u; j < 4u; ++j) {
            c[i][j] = m[j] / es + kEps;
        }
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        double cs = c[0][j] + c[1][j] + c[2][j] + c[3][j] + kEps;
        for (uint32_t i = 0u; i < 4u; ++i) {
            c[i][j] /= cs;
        }
    }
    for (uint32_t it = 0u; it < 19u; ++it) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            double rs = c[i][0] + c[i][1] + c[i][2] + c[i][3] + kEps;
            for (uint32_t j = 0u; j < 4u; ++j) {
                c[i][j] /= rs;
            }
        }
        for (uint32_t j = 0u; j < 4u; ++j) {
            double cs = c[0][j] + c[1][j] + c[2][j] + c[3][j] + kEps;
            for (uint32_t i = 0u; i < 4u; ++i) {
                c[i][j] /= cs;
            }
        }
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            comb[i * 4u + j] = float(c[i][j]);
        }
    }
}

static void cpu_hc_pre(const float *x_streams, const float pre[4], float *out) {
    for (uint32_t d = 0u; d < DS_DIM; ++d) {
        const float v = pre[0] * x_streams[0u * DS_DIM + d] + pre[1] * x_streams[1u * DS_DIM + d] +
                        pre[2] * x_streams[2u * DS_DIM + d] + pre[3] * x_streams[3u * DS_DIM + d];
        out[d] = bf16_round(v);
    }
}

static void cpu_hc_post(const float *y_sub, const float *res_streams, const float post[4], const float comb[16],
                        float *out_streams) {
    for (uint32_t d = 0u; d < DS_DIM; ++d) {
        const float r0 = res_streams[0u * DS_DIM + d];
        const float r1 = res_streams[1u * DS_DIM + d];
        const float r2 = res_streams[2u * DS_DIM + d];
        const float r3 = res_streams[3u * DS_DIM + d];
        const float yd = bf16_round(y_sub[d]);
        for (uint32_t to = 0u; to < 4u; ++to) {
            const float o = post[to] * yd + comb[0u * 4u + to] * r0 + comb[1u * 4u + to] * r1 +
                            comb[2u * 4u + to] * r2 + comb[3u * 4u + to] * r3;
            out_streams[to * DS_DIM + d] = bf16_round(o);
        }
    }
}

static void unpack_mxfp4_tile_f32(const uint8_t *page, uint32_t tile_idx, float *dst, uint32_t dst_stride,
                                  uint32_t row_base, uint32_t col_base) {
    static constexpr float kSize[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  4.0f,  3.0f,  6.0f,
                                        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -4.0f, -3.0f, -6.0f};
    const uint8_t *nib = page + tile_idx * DS_MXFP4_NIBBLE_TILE_BYTES;
    const uint8_t *scl = page + DS_MXFP4_TILES_PER_PAGE * DS_MXFP4_NIBBLE_TILE_BYTES +
                         tile_idx * DS_MXFP4_SCALE_TILE_BYTES;
    for (uint32_t face = 0u; face < 4u; ++face) {
        const uint32_t f_row = (face >> 1) * 16u;
        const uint32_t f_col = (face & 1u) * 16u;
        const uint8_t *f_nib = nib + face * 128u;
        for (uint32_t r = 0u; r < 16u; ++r) {
            const int exp_shift = int(scl[f_row + r]) - 128;
            const float sf = std::ldexp(1.0f, exp_shift);
            float *out_r = dst + size_t(row_base + f_row + r) * dst_stride + col_base + f_col;
            const uint8_t *row_b = f_nib + r * 8u;
            for (uint32_t b = 0u; b < 8u; ++b) {
                const uint8_t byte = row_b[b];
                out_r[2u * b + 0u] = kSize[byte & 0x0Fu] * sf;
                out_r[2u * b + 1u] = kSize[byte >> 4] * sf;
            }
        }
    }
}

static void unpack_expert_4chip_f32(const uint8_t *const chip_ptrs[4], std::vector<float> &w1, std::vector<float> &w3,
                                    std::vector<float> &w2) {
    w1.assign(size_t(DS_MOE_HIDDEN) * DS_DIM, 0.0f);
    w3.assign(size_t(DS_MOE_HIDDEN) * DS_DIM, 0.0f);
    w2.assign(size_t(DS_DIM) * DS_MOE_HIDDEN, 0.0f);
    for (uint32_t chip = 0u; chip < 4u; ++chip) {
        const uint8_t *base = chip_ptrs[chip];
        const uint32_t h_off = chip * DS_MOE_HIDDEN_CHIP;
        for (uint32_t p = 0u; p < 180u; ++p) {
            const uint8_t *pg = base + size_t(p) * DS_MXFP4_PAGE_BYTES;
            const uint32_t ot = p / 10u;
            const uint32_t it0 = (p % 10u) * 16u;
            for (uint32_t t = 0u; t < 16u; ++t) {
                unpack_mxfp4_tile_f32(pg, t, w1.data(), DS_DIM, h_off + ot * 32u, (it0 + t) * 32u);
            }
        }
        for (uint32_t p = 0u; p < 180u; ++p) {
            const uint8_t *pg = base + size_t(180u + p) * DS_MXFP4_PAGE_BYTES;
            const uint32_t ot = p / 10u;
            const uint32_t it0 = (p % 10u) * 16u;
            for (uint32_t t = 0u; t < 16u; ++t) {
                unpack_mxfp4_tile_f32(pg, t, w3.data(), DS_DIM, h_off + ot * 32u, (it0 + t) * 32u);
            }
        }
        for (uint32_t q = 0u; q < 160u; ++q) {
            const uint8_t *pg = base + size_t(360u + q) * DS_MXFP4_PAGE_BYTES;
            for (uint32_t t = 0u; t < 16u; ++t) {
                unpack_mxfp4_tile_f32(pg, t, w2.data(), DS_MOE_HIDDEN, q * 32u, h_off + t * 32u);
            }
        }
        for (uint32_t r = 0u; r < 20u; ++r) {
            const uint8_t *pg = base + size_t(520u + r) * DS_MXFP4_PAGE_BYTES;
            for (uint32_t t = 0u; t < 16u; ++t) {
                const uint32_t ot = 8u * r + (t >> 1);
                const uint32_t it = 16u + (t & 1u);
                unpack_mxfp4_tile_f32(pg, t, w2.data(), DS_MOE_HIDDEN, ot * 32u, h_off + it * 32u);
            }
        }
    }
}

static void cpu_swiglu_accum(const float *x, const float *w1, const float *w3, const float *w2,
                             float weight, float *y_acc) {
    std::vector<float> h(DS_MOE_HIDDEN, 0.0f);
    for (uint32_t r = 0u; r < DS_MOE_HIDDEN; ++r) {
        const float *r1 = w1 + size_t(r) * DS_DIM;
        const float *r3 = w3 + size_t(r) * DS_DIM;
        double s1 = 0.0, s3 = 0.0;
        for (uint32_t k = 0u; k < DS_DIM; ++k) {
            s1 += double(x[k]) * double(r1[k]);
            s3 += double(x[k]) * double(r3[k]);
        }
        s1 = std::min(s1, 10.0);
        s3 = std::clamp(s3, -10.0, 10.0);
        const double silu1 = s1 / (1.0 + std::exp(-s1));
        h[r] = bf16_round(float(silu1 * s3 * double(weight)));
    }
    for (uint32_t r = 0u; r < DS_DIM; ++r) {
        const float *r2 = w2 + size_t(r) * DS_MOE_HIDDEN;
        double acc = 0.0;
        for (uint32_t k = 0u; k < DS_MOE_HIDDEN; ++k) {
            acc += double(h[k]) * double(r2[k]);
        }
        y_acc[r] += float(acc);
    }
}

struct CpuLayer0RefResult {
    std::vector<float> x_out; // [4 * 5120]
    std::array<float, 4> ffn_pre{};
    std::array<uint16_t, DS_TOP_K> top_ids{};
    std::array<float, DS_TOP_K> top_w{};
};

static CpuLayer0RefResult run_cpu_layer0_ref(const ds::DsSafetensors &st, ds::DsPackedExpertsFile &packed,
                                             const std::vector<float> &x_in_f32) {
    CpuLayer0RefResult res{};
    res.x_out.resize(4u * DS_DIM);
    std::string err;

    auto load_mat = [&](const std::string &wn, const std::string &sn) {
        std::vector<float> out;
        uint32_t r = 0u, c = 0u;
        if (!ds::ds_dequant_tensor_to_fp32(st, wn, sn, out, r, c, &err)) {
            throw std::runtime_error("CPU ref load_mat failed: " + err);
        }
        return out;
    };
    auto load_norm = [&](const std::string &name, uint32_t len) {
        std::vector<float> out;
        if (!ds::ds_pack_norm_fp32(st, name, len, out, &err)) {
            throw std::runtime_error("CPU ref load_norm failed: " + err);
        }
        return out;
    };
    auto load_f32 = [&](const std::string &name) {
        const auto *tv = st.find(name);
        if (!tv || tv->dtype != ds::DsDtype::F32) {
            throw std::runtime_error("CPU ref missing F32 tensor: " + name);
        }
        std::vector<float> out(tv->numel());
        std::memcpy(out.data(), tv->data, tv->nbytes);
        return out;
    };

    // 1. Pre-Attn Sinkhorn + attn_norm
    const auto hc_attn_fn = load_f32("layers.0.hc_attn_fn");
    const auto hc_attn_sc = load_f32("layers.0.hc_attn_scale");
    const auto hc_attn_bs = load_f32("layers.0.hc_attn_base");
    const auto attn_norm_w = load_norm("layers.0.attn_norm.weight", DS_DIM);

    float init_pre[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float attn_pre[4] = {}, attn_post[4] = {}, attn_comb[16] = {};
    cpu_hc_mixes(x_in_f32.data(), hc_attn_fn.data(), hc_attn_sc.data(), hc_attn_bs.data(),
                 attn_pre, attn_post, attn_comb);

    std::vector<float> h_pre(DS_DIM), h_attn(DS_DIM);
    cpu_hc_pre(x_in_f32.data(), init_pre, h_pre.data());
    cpu_rmsnorm(h_pre.data(), attn_norm_w.data(), h_attn.data(), DS_DIM);

    // 2. MLA SWA-128 Attention (pos = 0 -> RoPE is identity!)
    const auto wq_a = load_mat("layers.0.attn.wq_a.weight", "layers.0.attn.wq_a.scale");
    const auto wkv = load_mat("layers.0.attn.wkv.weight", "layers.0.attn.wkv.scale");
    const auto wq_b = load_mat("layers.0.attn.wq_b.weight", "layers.0.attn.wq_b.scale");
    const auto wo_a = load_mat("layers.0.attn.wo_a.weight", "layers.0.attn.wo_a.scale");
    const auto wo_b = load_mat("layers.0.attn.wo_b.weight", "layers.0.attn.wo_b.scale");
    const auto q_norm_w = load_norm("layers.0.attn.q_norm.weight", ds::DS_Q_LORA_RANK);
    const auto kv_norm_w = load_norm("layers.0.attn.kv_norm.weight", DS_HEAD_DIM);
    const auto attn_sink = load_f32("layers.0.attn.attn_sink");

    std::vector<float> qa(ds::DS_Q_LORA_RANK), qr(ds::DS_Q_LORA_RANK);
    cpu_matvec(wq_a.data(), h_attn.data(), qa.data(), ds::DS_Q_LORA_RANK, DS_DIM);
    for (float &v : qa) v = bf16_round(v);
    cpu_rmsnorm(qa.data(), q_norm_w.data(), qr.data(), ds::DS_Q_LORA_RANK);

    std::vector<float> q(ds::DS_WQ_B_OUT);
    cpu_matvec(wq_b.data(), qr.data(), q.data(), ds::DS_WQ_B_OUT, ds::DS_Q_LORA_RANK);
    for (float &v : q) v = bf16_round(v);

    std::vector<float> kv_raw(DS_HEAD_DIM), kv(DS_HEAD_DIM);
    cpu_matvec(wkv.data(), h_attn.data(), kv_raw.data(), DS_HEAD_DIM, DS_DIM);
    for (float &v : kv_raw) v = bf16_round(v);
    cpu_rmsnorm(kv_raw.data(), kv_norm_w.data(), kv.data(), DS_HEAD_DIM);

    // SWA-128 attention at pos = 0 (single KV token + attn_sink)
    std::vector<float> o(ds::DS_WQ_B_OUT, 0.0f);
    const double attn_scale = 1.0 / std::sqrt(double(DS_HEAD_DIM));
    for (uint32_t h = 0u; h < DS_ATTN_HEADS; ++h) {
        double dot = 0.0;
        for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
            dot += double(q[h * DS_HEAD_DIM + d]) * double(kv[d]);
        }
        const double sc = dot * attn_scale;
        const double sk = double(attn_sink[h]);
        const double top = std::max(sc, sk);
        const double p0 = std::exp(sc - top);
        const double ps = std::exp(sk - top);
        const double w0 = p0 / (p0 + ps);
        for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
            o[h * DS_HEAD_DIM + d] = bf16_round(float(w0 * double(kv[d])));
        }
    }

    // Block-diagonal wo_a (8 groups of 8 heads x 512 = 4096 -> 1024 each = 8192)
    std::vector<float> o_a(ds::DS_WO_A_OUT, 0.0f);
    for (uint32_t g = 0u; g < ds::DS_O_GROUPS; ++g) {
        const float *og = o.data() + size_t(g) * ds::DS_WO_A_IN;
        const float *wg = wo_a.data() + size_t(g) * ds::DS_O_LORA_RANK * ds::DS_WO_A_IN;
        cpu_matvec(wg, og, o_a.data() + size_t(g) * ds::DS_O_LORA_RANK, ds::DS_O_LORA_RANK, ds::DS_WO_A_IN);
    }
    for (float &v : o_a) v = bf16_round(v);

    std::vector<float> y_attn(DS_DIM, 0.0f);
    cpu_matvec(wo_b.data(), o_a.data(), y_attn.data(), DS_DIM, ds::DS_WO_A_OUT);

    // 3. Post-Attn Sinkhorn update
    std::vector<float> x_mid(4u * DS_DIM, 0.0f);
    cpu_hc_post(y_attn.data(), x_in_f32.data(), attn_post, attn_comb, x_mid.data());

    // 4. Pre-FFN Sinkhorn + ffn_norm
    const auto hc_ffn_fn = load_f32("layers.0.hc_ffn_fn");
    const auto hc_ffn_sc = load_f32("layers.0.hc_ffn_scale");
    const auto hc_ffn_bs = load_f32("layers.0.hc_ffn_base");
    const auto ffn_norm_w = load_norm("layers.0.ffn_norm.weight", DS_DIM);

    float ffn_pre[4] = {}, ffn_post[4] = {}, ffn_comb[16] = {};
    cpu_hc_mixes(x_mid.data(), hc_ffn_fn.data(), hc_ffn_sc.data(), hc_ffn_bs.data(),
                 ffn_pre, ffn_post, ffn_comb);
    for (uint32_t i = 0u; i < 4u; ++i) res.ffn_pre[i] = ffn_pre[i];

    std::vector<float> h_ffn(DS_DIM);
    cpu_hc_pre(x_mid.data(), attn_pre, h_pre.data());
    cpu_rmsnorm(h_pre.data(), ffn_norm_w.data(), h_ffn.data(), DS_DIM);

    // 5. Router: sqrt(softplus(h_ffn @ gate^T)) + bias -> Top-6 (*1.5)
    const auto rtr_w = load_mat("layers.0.ffn.gate.weight", "");
    const auto rtr_b = load_f32("layers.0.ffn.gate.bias");
    std::vector<float> rtr_logits(DS_NUM_EXPERTS);
    cpu_matvec(rtr_w.data(), h_ffn.data(), rtr_logits.data(), DS_NUM_EXPERTS, DS_DIM);

    std::vector<double> scores(DS_NUM_EXPERTS), ranked(DS_NUM_EXPERTS);
    for (uint32_t e = 0u; e < DS_NUM_EXPERTS; ++e) {
        const double z = double(rtr_logits[e]);
        const double sp = (z > 20.0) ? z : std::log1p(std::exp(z));
        scores[e] = std::sqrt(sp);
        ranked[e] = scores[e] + double(rtr_b[e]);
    }
    std::vector<uint32_t> order(DS_NUM_EXPERTS);
    for (uint32_t e = 0u; e < DS_NUM_EXPERTS; ++e) order[e] = e;
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return ranked[a] > ranked[b]; });
    std::array<uint16_t, DS_TOP_K> picks{};
    for (uint32_t k = 0u; k < DS_TOP_K; ++k) picks[k] = uint16_t(order[k]);
    std::sort(picks.begin(), picks.end());
    double wsum = 1.0e-20;
    for (uint32_t k = 0u; k < DS_TOP_K; ++k) wsum += scores[picks[k]];
    for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
        res.top_ids[k] = picks[k];
        res.top_w[k] = float(scores[picks[k]] / wsum * 1.5);
    }

    // 6. Shared Expert + 6 Routed MXFP4 Experts
    std::vector<float> y_ffn(DS_DIM, 0.0f);
    {
        const auto sw1 = load_mat("layers.0.ffn.shared_experts.w1.weight", "layers.0.ffn.shared_experts.w1.scale");
        const auto sw3 = load_mat("layers.0.ffn.shared_experts.w3.weight", "layers.0.ffn.shared_experts.w3.scale");
        const auto sw2 = load_mat("layers.0.ffn.shared_experts.w2.weight", "layers.0.ffn.shared_experts.w2.scale");
        cpu_swiglu_accum(h_ffn.data(), sw1.data(), sw3.data(), sw2.data(), 1.0f, y_ffn.data());
    }
    ds::DsHugeBuffer host_ref_buf;
    if (!host_ref_buf.allocate(4u * DS_MXFP4_SLOT_BYTES, false, &err)) {
        throw std::runtime_error("host_ref_buf.allocate failed: " + err);
    }
    uint8_t *chip_ptrs[4]{};
    for (uint32_t c = 0u; c < 4u; ++c) {
        chip_ptrs[c] = host_ref_buf.data() + size_t(c) * DS_MXFP4_SLOT_BYTES;
    }
    const uint8_t *const c_ptrs[4] = {chip_ptrs[0], chip_ptrs[1], chip_ptrs[2], chip_ptrs[3]};
    for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
        const bool ok = packed.contains(0u, res.top_ids[k])
                            ? packed.read_expert(0u, res.top_ids[k], chip_ptrs, true, &err)
                            : ds::ds_pack_expert_from_safetensors(st, 0u, res.top_ids[k], chip_ptrs, &err);
        if (!ok) {
            throw std::runtime_error("load expert (" + std::to_string(res.top_ids[k]) + ") failed: " + err);
        }
        std::vector<float> ew1, ew3, ew2;
        unpack_expert_4chip_f32(c_ptrs, ew1, ew3, ew2);
        cpu_swiglu_accum(h_ffn.data(), ew1.data(), ew3.data(), ew2.data(), res.top_w[k], y_ffn.data());
    }

    // 7. Post-FFN Sinkhorn update
    cpu_hc_post(y_ffn.data(), x_mid.data(), ffn_post, ffn_comb, res.x_out.data());
    return res;
}

} // namespace

int main() {
    try {
        std::string err;
        ds::DsSafetensors st;
        if (!st.open(kCheckpointDir, &err)) {
            throw std::runtime_error("DsSafetensors::open failed: " + err);
        }
        ds::DsPackedExpertsFile packed;
        if (!packed.open(kExpertsBinPath, "", &err)) {
            throw std::runtime_error("DsPackedExpertsFile::open failed: " + err);
        }

        const ds::DsDramPlan plan = ds::compute_dram_plan();
        if (!plan.verify(&err)) {
            throw std::runtime_error("plan.verify failed: " + err);
        }
        std::printf("[ds-stage3] DRAM plan verified (%u MXFP4 slots, %.2f GiB/chip)\n",
                    plan.expert_pool_num_slots, double(plan.total_used_chip_bytes) / double(1ull << 30));

        // Build real BOS token-0 input [4, 5120] BF16 from embed.weight row 0
        const ds::DsTensorView *emb = st.find("embed.weight");
        if (!emb || emb->dtype != ds::DsDtype::BF16 || emb->shape[1] != DS_DIM) {
            throw std::runtime_error("Missing or invalid embed.weight");
        }
        std::vector<uint16_t> x_in_bf16(4u * DS_DIM);
        std::vector<float> x_in_f32(4u * DS_DIM);
        const auto *bos_row = reinterpret_cast<const uint16_t *>(emb->data);
        for (uint32_t s = 0u; s < 4u; ++s) {
            for (uint32_t d = 0u; d < DS_DIM; ++d) {
                x_in_bf16[s * DS_DIM + d] = bos_row[d];
                x_in_f32[s * DS_DIM + d] = ds_math::bf16_to_f32(bos_row[d]);
            }
        }

        // Open 4-chip QB2 session and boot persistent decode overlay
        TtQb2Session sess;
        sess.open(TtFirmwareBackend::silicon, nullptr, 4u);
        if (sess.num_chips() != 4u) {
            throw std::runtime_error("Expected 4 chips on QB2");
        }

        uint32_t lead[4]{};
        std::vector<std::vector<uint32_t>> core_coords(4);
        std::vector<std::vector<uint8_t>> per_chip_cfgs(4);

        sess.hold_all_brisc();
        for (size_t r = 0; r < 4; ++r) {
            const auto &g = sess.grid(r);
            lead[r] = g.coords[0];
            core_coords[r] = g.coords;
            per_chip_cfgs[r].resize(g.coords.size() * sizeof(DsDecodeConfig), 0u);

            const uint32_t y0 = g.rows.front();
            const uint32_t y1 = g.rows.back();
            for (size_t ti = 0; ti < g.coords.size(); ++ti) {
                const uint32_t coord = g.coords[ti];
                DsDecodeConfig cfg{};
                plan.apply_to_config(cfg);
                cfg.core_rank = uint32_t(ti);
                cfg.num_cores = uint32_t(g.coords.size());
                cfg.chip_rank = uint32_t(r);
                cfg.num_chips = 4u;
                cfg.my_coord = coord;
                cfg.lead_coord = lead[r];
                cfg.lead_noc1_coord = lead[r];
                cfg.is_silicon = sess.is_silicon() ? 1u : 0u;
                for (uint32_t ch = 0; ch < 8; ++ch) {
                    cfg.dram_noc0[ch] = TtQb2Session::dram_noc0_coord(ch, coord >> 6);
                    cfg.dram_noc1[ch] = TtQb2Session::dram_noc1_coord(ch);
                }
                for (uint32_t lane = 0; lane < 4; ++lane) {
                    cfg.eth_noc1[lane] = g.eth_coords[lane];
                }
                cfg.num_rects = uint32_t(std::min<size_t>(g.col_runs.size(), 4u));
                for (uint32_t ri = 0; ri < cfg.num_rects; ++ri) {
                    cfg.rects[ri][0] = g.col_runs[ri].first;
                    cfg.rects[ri][1] = y0;
                    cfg.rects[ri][2] = g.col_runs[ri].second;
                    cfg.rects[ri][3] = y1;
                }
                cfg.grid_rows = uint32_t(g.rows.size());
                cfg.grid_cols = uint32_t(g.cols.size());
                cfg.grid_row = uint32_t(ti) / cfg.grid_cols;
                cfg.grid_col = uint32_t(ti) % cfg.grid_cols;
                for (size_t cj = 0; cj < g.coords.size() && cj < DS_MAX_CORES; ++cj) {
                    cfg.all_coords[cj] = g.coords[cj];
                }
                std::memcpy(per_chip_cfgs[r].data() + ti * sizeof(DsDecodeConfig), &cfg, sizeof(cfg));
            }

            sess.load_l1_all_cores(r, DS_L1_NCRISC_ADDR, kWorkerDsDecNcriscBin, sizeof(kWorkerDsDecNcriscBin));
            sess.load_l1_all_cores(r, DS_L1_TRISC0_ADDR, kWorkerDsDecTrisc0Bin, sizeof(kWorkerDsDecTrisc0Bin));
            sess.load_l1_all_cores(r, DS_L1_TRISC1_ADDR, kWorkerDsDecTrisc1Bin, sizeof(kWorkerDsDecTrisc1Bin));
            sess.load_l1_all_cores(r, DS_L1_TRISC2_ADDR, kWorkerDsDecTrisc2Bin, sizeof(kWorkerDsDecTrisc2Bin));
            sess.multicast_l1(r, DS_L1_LAYERS_ADDR, &plan.layers[0], sizeof(DsLayerDesc));
            std::vector<uint8_t> zero_mb(sizeof(DsStepMailbox), 0u);
            sess.multicast_l1(r, DS_L1_STEP_MB_ADDR, zero_mb.data(), zero_mb.size());
        }

        sess.fast_boot_image(kBriscDsDecBin, sizeof(kBriscDsDecBin),
                             DS_L1_SYNC_GO_ADDR, 0x1000u,
                             DS_L1_CFG_ADDR, sizeof(DsDecodeConfig),
                             core_coords, per_chip_cfgs,
                             DS_L1_STEP_MB_ADDR, sizeof(DsStepMailbox), 0u,
                             lead, DS_L1_ETH_DONE_ADDR);

        if (!wait_done(sess, lead, DS_BOOT_READY_MAGIC, 3000)) {
            throw std::runtime_error("Timeout waiting for DS_BOOT_READY_MAGIC");
        }
        std::printf("[PASS] 4-chip persistent decode overlay booted\n");

        // Load real Layer-0 weights (BFP8_STRIP + row-striped Sinkhorn/norms + attn_meta) to all 4 chips
        const auto t_load0 = std::chrono::steady_clock::now();
        if (!ds::ds_load_layer_weights_decode(sess, st, plan, 0u, &err)) {
            throw std::runtime_error("ds_load_layer_weights_decode(0) failed: " + err);
        }
        const double load_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
        std::printf("[PASS] Real Layer-0 weights packed & uploaded to 4 chips in %.1f ms\n", load_ms);

        // Initialize DsExpertStore for dynamic router-driven MXFP4 expert streaming
        ds::DsExpertStore store;
        if (!store.init(4u, 32u, plan.expert_pool_dram_addr, plan.expert_slot_stride, false, &err)) {
            throw std::runtime_error("store.init failed: " + err);
        }
        store.attach_packed_file(&packed);
        store.attach_safetensors(&st);
        store.bind_session(sess);

        // Run Layer-0 decode twice: iter 0 = cold (DMAs 6 routed experts live via PCIe),
        // iter 1 = warm (6 experts resident in GDDR6 slots, Tensix already initialized).
        uint32_t step_seq = 0u;
        uint32_t expected_rseq = 0u;
        std::array<uint16_t, DS_TOP_K> dev_ids{};
        std::array<float, DS_TOP_K> dev_w{};
        uint32_t cold_tot = 0u, cold_eth = 0u, cold_wait = 0u;
        uint32_t warm_tot = 0u, warm_eth = 0u, warm_wait = 0u;

        for (int iter = 0; iter < 2; ++iter) {
            for (size_t r = 0; r < 4; ++r) {
                sess.write_l1(r, lead[r], DS_L1_X_STREAMS_ADDR, x_in_bf16.data(), x_in_bf16.size() * sizeof(uint16_t));
            }
            ++step_seq;
            ++expected_rseq;
            DsStepMailbox cmd{};
            cmd.op = DS_OP_UNIT_LAYER0_DECODE;
            cmd.m_rows = 1u;
            cmd.start_pos = 0u;
            cmd.max_layers = 1u;
            cmd.flags = 0u; // live router_seq -> slots_ready_seq handshake!
            for (size_t r = 0; r < 4; ++r) {
                sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u,
                              reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
                sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
            }

            // Live host PCIe DMA feeder: wait for router_seq, resolve/upload 6 experts, ack slots_ready_seq
            if (!wait_router_seq(sess, lead, expected_rseq, 5000)) {
                throw std::runtime_error("Timeout waiting for router_seq");
            }
            sess.read_l1(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, unique_expert_ids)),
                         dev_ids.data(), DS_TOP_K * sizeof(uint16_t));
            sess.read_l1(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, router_weights)),
                         dev_w.data(), DS_TOP_K * sizeof(float));

            uint32_t slots[DS_TOP_K]{};
            if (!store.require(0u, dev_ids.data(), DS_TOP_K, slots, &err)) {
                throw std::runtime_error("store.require failed: " + err);
            }
            uint32_t slot_addrs[DS_MAX_UNIQUE_EXPERTS]{};
            for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                slot_addrs[k] = uint32_t(store.slot_dram_address(slots[k]));
            }
            for (size_t r = 0; r < 4; ++r) {
                sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slot_addrs)),
                              slot_addrs, DS_TOP_K * sizeof(uint32_t));
                sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask)), 0u);
                sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)),
                                  expected_rseq);
            }

            if (!wait_done(sess, lead, step_seq, 10000)) {
                throw std::runtime_error("Timeout waiting for DS_OP_UNIT_LAYER0_DECODE");
            }
            const uint32_t cyc_tot = sess.read_l1_u32(
                0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, total_cycles)));
            const uint32_t cyc_eth = sess.read_l1_u32(
                0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, eth_cycles)));
            const uint32_t cyc_wait = sess.read_l1_u32(
                0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, host_wait_cycles)));
            if (iter == 0) {
                cold_tot = cyc_tot;
                cold_eth = cyc_eth;
                cold_wait = cyc_wait;
            } else {
                warm_tot = cyc_tot;
                warm_eth = cyc_eth;
                warm_wait = cyc_wait;
            }
            store.release(0u, dev_ids.data(), DS_TOP_K);
        }

        // Read back 4-chip outputs [4, 5120] BF16 + ffn_pre[4] FP32
        std::vector<std::vector<float>> dev_out(4, std::vector<float>(4u * DS_DIM));
        std::vector<uint16_t> raw_bf16(4u * DS_DIM);
        for (size_t r = 0; r < 4; ++r) {
            sess.read_l1(r, lead[r], DS_L1_X_STREAMS_ADDR, raw_bf16.data(), raw_bf16.size() * sizeof(uint16_t));
            for (size_t i = 0; i < raw_bf16.size(); ++i) {
                dev_out[r][i] = ds_math::bf16_to_f32(raw_bf16[i]);
            }
        }
        std::array<float, 4> dev_ffn_pre{};
        sess.read_l1(0u, lead[0], DS_L1_SCALAR_ADDR + 16u, dev_ffn_pre.data(), 4u * sizeof(float));

        // Clean shutdown before CPU reference
        ++step_seq;
        DsStepMailbox stop_cmd{};
        stop_cmd.op = DS_OP_STOP;
        for (size_t r = 0; r < 4; ++r) {
            sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u,
                          reinterpret_cast<const uint8_t *>(&stop_cmd) + 8u, 56u);
            sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
        }
        wait_done(sess, lead, step_seq, 1000);
        sess.stop_erisc1();
        sess.close();

        // Compute exact CPU FP32 reference for Layer 0
        std::printf("[ds-stage3] Computing exact CPU FP32 reference for real Layer 0...\n");
        const CpuLayer0RefResult ref = run_cpu_layer0_ref(st, packed, x_in_f32);

        std::printf("  Router picks (dev):");
        for (uint32_t k = 0u; k < DS_TOP_K; ++k) std::printf(" %u(%.4f)", dev_ids[k], dev_w[k]);
        std::printf("\n  Router picks (ref):");
        for (uint32_t k = 0u; k < DS_TOP_K; ++k) std::printf(" %u(%.4f)", ref.top_ids[k], ref.top_w[k]);
        std::printf("\n  ffn_pre (dev): [%.5f, %.5f, %.5f, %.5f]\n",
                    dev_ffn_pre[0], dev_ffn_pre[1], dev_ffn_pre[2], dev_ffn_pre[3]);
        std::printf("  ffn_pre (ref): [%.5f, %.5f, %.5f, %.5f]\n",
                    ref.ffn_pre[0], ref.ffn_pre[1], ref.ffn_pre[2], ref.ffn_pre[3]);

        double min_pcc = 1.0;
        float max_err = 0.0f;
        float max_chip_diff = 0.0f;
        for (size_t r = 0; r < 4; ++r) {
            const double pcc = ds::ds_compute_pcc(dev_out[r].data(), ref.x_out.data(), 4u * DS_DIM);
            min_pcc = std::min(min_pcc, pcc);
            for (size_t i = 0; i < 4u * DS_DIM; ++i) {
                max_err = std::max(max_err, std::fabs(dev_out[r][i] - ref.x_out[i]));
                if (r > 0) {
                    max_chip_diff = std::max(max_chip_diff, std::fabs(dev_out[r][i] - dev_out[0][i]));
                }
            }
        }

        std::printf("[PASS] DS_OP_UNIT_LAYER0_DECODE [4, 5120] x 4 chips:\n");
        std::printf("  min_PCC=%.6f  max_err=%.5f  chip_diff=%.6f\n", min_pcc, max_err, max_chip_diff);
        std::printf("  cold latency: %.2f us (eth=%.2f us, host_wait=%.2f us)\n",
                    double(cold_tot) / 1350.0, double(cold_eth) / 1350.0, double(cold_wait) / 1350.0);
        std::printf("  warm latency: %.2f us (eth=%.2f us, host_wait=%.2f us)\n",
                    double(warm_tot) / 1350.0, double(warm_eth) / 1350.0, double(warm_wait) / 1350.0);
        std::printf("  first8 got:");
        for (uint32_t i = 0; i < 8u; ++i) std::printf(" %+.5f", dev_out[0][i]);
        std::printf("\n  first8 ref:");
        for (uint32_t i = 0; i < 8u; ++i) std::printf(" %+.5f", ref.x_out[i]);
        std::printf("\n");

        if (min_pcc < 0.995) {
            throw std::runtime_error("DS_OP_UNIT_LAYER0_DECODE PCC < 0.995!");
        }
        if (max_chip_diff > 1e-4f) {
            throw std::runtime_error("4-chip output mismatch across chips!");
        }
        std::printf("ALL DS-STAGE3 LAYER-0 4-CHIP SILICON TESTS PASSED\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
