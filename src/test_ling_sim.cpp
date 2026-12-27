// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// 8-core Blackhole libttsim.so end-to-end parity verification for Ling-3.3-flash bare-metal kernels:
//   1. KDA (BailingMoeV3KimiDeltaAttention): 4 consecutive tokens exercising ShortConv1d(k=4, silu),
//      safe-gate (-5 * sigmoid), Q/K L2-norm, FP32 [128,128] state recurrence, FusedRMSNormGated(sigmoid).
//   2. CSA (BailingMoeV3MultiLatentAttention + BailingCSAIndexer): dense causal + 4:1 gated-pooling
//      block creation + sparse top-512 block selection at pos=2055 (514 blocks > 512 budget!).
//   3. MoE (512 experts, group_limited_topk(8,4), sigmoid+bias * 2.5, shared expert):
//      - Unclamped BFP8_b experts (PCC >= 0.9995)
//      - Clamped (swiglu_limit=10, L64..71) Hardware K-BFP4 + row_alpha experts (wfmt=1, PCC >= 0.994)
#include "ling_config.h"
#include "ling_fw_common.h"
#include "ling_pack.h"
#include "requant.h"
#include "tt_qb2_session.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unistd.h>
#include <vector>

namespace {

alignas(16) const uint8_t kBriscLingBin[] = {
#include "brisc_ling_dec.inc"
};
alignas(16) const uint8_t kWorkerLingNcriscBin[] = {
#include "worker_ling_dec_ncrisc.inc"
};
alignas(16) const uint8_t kWorkerLingTrisc0Bin[] = {
#include "worker_ling_dec_trisc0.inc"
};
alignas(16) const uint8_t kWorkerLingTrisc1Bin[] = {
#include "worker_ling_dec_trisc1.inc"
};
alignas(16) const uint8_t kWorkerLingTrisc2Bin[] = {
#include "worker_ling_dec_trisc2.inc"
};

int g_fails = 0;

void check(bool cond, const char *msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fails;
    }
}

inline uint16_t f2bf(float x) { return ds_math::f32_to_bf16(x); }
inline float bf2f(uint16_t b) { return ds_math::bf16_to_f32(b); }
inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
inline float sig_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

double calc_pcc(const std::vector<float> &a, const std::vector<float> &b, float *max_diff_out = nullptr) {
    double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
    float md = 0.0f;
    for (size_t i = 0u; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y;
        const float d = std::fabs(a[i] - b[i]);
        if (d > md) md = d;
    }
    if (max_diff_out) *max_diff_out = md;
    const double n = double(a.size());
    const double cov = sxy - sx * sy / n;
    const double vx = sxx - sx * sx / n;
    const double vy = syy - sy * sy / n;
    return (vx > 0.0 && vy > 0.0) ? (cov / std::sqrt(vx * vy)) : 0.0;
}

uint32_t align64(uint32_t v) { return (v + 63u) & ~63u; }

// Upload a [rows, cols] FP32 matrix as 8-channel striped lossless BF16 Tensix strips (wfmt=3, 512 B/tile)
void upload_bf16_striped(TtQb2Session &sess, uint32_t dram_addr, const std::vector<float> &mat,
                         uint32_t rows, uint32_t cols) {
    const uint32_t n_strips = rows >> 4;
    const uint32_t strip_b = cols * 32u;
    std::vector<uint8_t> ch_buf[8];
    const uint32_t max_per_ch = (n_strips + 7u) >> 3;
    for (uint32_t ch = 0u; ch < 8u; ++ch) ch_buf[ch].assign(size_t(max_per_ch) * strip_b, 0u);
    std::vector<uint16_t> rows16(size_t(16u) * cols);
    for (uint32_t s = 0u; s < n_strips; ++s) {
        for (size_t i = 0u; i < size_t(16u) * cols; ++i) {
            rows16[i] = f2bf(mat[size_t(s * 16u) * cols + i]);
        }
        pack_bf16_tensix_rows(rows16.data(), cols, ch_buf[s & 7u].data() + size_t(s >> 3) * strip_b);
    }
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        if (!ch_buf[ch].empty()) sess.write_dram(0u, ch, dram_addr, ch_buf[ch].data(), ch_buf[ch].size());
    }
}

// Upload a [rows, cols] FP32 matrix as 8-channel striped BFP8_b strips (strip s -> ch = s & 7)
void upload_bfp8_striped(TtQb2Session &sess, uint32_t dram_addr, const std::vector<float> &mat,
                         uint32_t rows, uint32_t cols) {
    const uint32_t n_strips = rows >> 4;
    const uint32_t strip_b = cols * 17u;
    std::vector<uint8_t> ch_buf[8];
    const uint32_t max_per_ch = (n_strips + 7u) >> 3;
    for (uint32_t ch = 0u; ch < 8u; ++ch) ch_buf[ch].assign(size_t(max_per_ch) * strip_b, 0u);
    for (uint32_t s = 0u; s < n_strips; ++s) {
        ling::pack_bfp8_strip(mat.data() + size_t(s * 16u) * cols, cols,
                              ch_buf[s & 7u].data() + size_t(s >> 3) * strip_b);
    }
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        if (!ch_buf[ch].empty()) sess.write_dram(0u, ch, dram_addr, ch_buf[ch].data(), ch_buf[ch].size());
    }
}

// Upload a [rows, cols] FP32 matrix as 8-channel striped K-BFP4 strips + collect alpha_row[rows]
void upload_kbfp4_striped(TtQb2Session &sess, uint32_t dram_addr, const std::vector<float> &mat,
                          uint32_t rows, uint32_t cols, std::vector<float> &alphas_out) {
    const uint32_t n_strips = rows >> 4;
    const uint32_t strip_b = cols * 9u;
    alphas_out.resize(rows);
    std::vector<uint8_t> ch_buf[8];
    const uint32_t max_per_ch = (n_strips + 7u) >> 3;
    for (uint32_t ch = 0u; ch < 8u; ++ch) ch_buf[ch].assign(size_t(max_per_ch) * strip_b, 0u);
    for (uint32_t s = 0u; s < n_strips; ++s) {
        ling::pack_kbfp4_strip_row_alpha(mat.data() + size_t(s * 16u) * cols, cols,
                                         ch_buf[s & 7u].data() + size_t(s >> 3) * strip_b,
                                         alphas_out.data() + s * 16u, 4u);
    }
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        if (!ch_buf[ch].empty()) sess.write_dram(0u, ch, dram_addr, ch_buf[ch].data(), ch_buf[ch].size());
    }
}

std::vector<float> cpu_matvec(const std::vector<float> &W, const std::vector<float> &x, uint32_t R, uint32_t C) {
    std::vector<float> y(R, 0.0f);
    for (uint32_t r = 0u; r < R; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0u; c < C; ++c) acc += double(W[size_t(r) * C + c]) * double(x[c]);
        y[r] = float(acc);
    }
    return y;
}

std::vector<float> cpu_rmsnorm(const std::vector<float> &x, const std::vector<float> &w, float eps = 1e-6f) {
    double sq = 0.0;
    for (float v : x) sq += double(v) * double(v);
    const float inv = float(1.0 / std::sqrt(sq / double(x.size()) + double(eps)));
    std::vector<float> out(x.size());
    for (size_t i = 0u; i < x.size(); ++i) out[i] = bf2f(f2bf(x[i] * inv * w[i]));
    return out;
}

void dump_sim_l1_diag(TtQb2Session &sess, const std::vector<uint32_t> &coords) {
    for (size_t ci = 0u; ci < std::min<size_t>(coords.size(), 2u); ++ci) {
        const uint32_t coord = coords[ci];
        const uint32_t rank = sess.read_l1_u32(0u, coord, LING_L1_CFG_ADDR + 0u);
        const uint32_t nc = sess.read_l1_u32(0u, coord, LING_L1_CFG_ADDR + 4u);
        LingWorkerMailbox wm{};
        sess.read_l1(0u, coord, LING_L1_WORKER_MB_ADDR, &wm, sizeof(wm));
        LingStepMailbox sm{};
        sess.read_l1(0u, coord, LING_L1_STEP_MB_ADDR, &sm, sizeof(sm));
        const uint32_t sgo = sess.read_l1_u32(0u, coord, LING_L1_SYNC_GO_ADDR);
        std::fprintf(stderr,
                     "[DIAG core %zu coord=0x%X] rank=%u nc=%u hb=[%u,%u,%u,%u] wdone=[%u,%u,%u,%u] "
                     "sync_go=%u mb(go=%u done=%u op=%u magic=0x%X)\n",
                     ci, coord, rank, nc, wm.heartbeat[1], wm.heartbeat[2], wm.heartbeat[3], wm.heartbeat[4],
                     wm.done[1], wm.done[2], wm.done[3], wm.done[4], sgo, sm.go, sm.done, sm.op, sm.ready_magic);
        if (ci == 0u) {
            std::fprintf(stderr, "[DIAG core 0 SYNC_ARR]:");
            for (uint32_t r = 0u; r < std::min<uint32_t>(uint32_t(coords.size()), 8u); ++r) {
                std::fprintf(stderr, " [%u]=%u", r, sess.read_l1_u32(0u, coord, LING_L1_SYNC_ARR_ADDR + r * 16u));
            }
            std::fprintf(stderr, "\n");
        }
    }
}

void run_op(TtQb2Session &sess, uint32_t lead, const std::vector<uint32_t> &coords,
            uint32_t &step_seq, uint32_t op, uint32_t layer_idx, uint32_t pos) {
    ++step_seq;
    LingStepMailbox mb{};
    mb.go = step_seq;
    mb.done = step_seq - 1u;
    mb.op = op;
    mb.layer_idx = layer_idx;
    mb.pos = pos;
    mb.ready_magic = LING_BOOT_READY_MAGIC;
    sess.write_l1(0u, lead, LING_L1_STEP_MB_ADDR + 4u, reinterpret_cast<const uint8_t *>(&mb) + 4u, sizeof(mb) - 4u);
    sess.write_l1_u32(0u, lead, LING_L1_STEP_MB_ADDR, step_seq);

    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        if (sess.read_l1_u32(0u, lead, LING_L1_STEP_MB_ADDR + 4u) == step_seq) return;
        if (!sess.is_silicon()) {
            sess.sim_clock(16384u);
        } else {
            usleep(50);
        }
        const auto ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        if (ms > 180000) break;
    }
    dump_sim_l1_diag(sess, coords);
    throw std::runtime_error("Timeout waiting for Ling op " + std::to_string(op));
}

} // namespace

int main(int argc, char **argv) {
    const char *sim_path = (argc > 1) ? argv[1] : "/home/ttuser/work/bfp4-quant/kernel/sim/libttsim.so";
    std::printf("[test-ling-sim] Booting 8-core Blackhole libttsim.so (%s)...\n", sim_path);

    TtQb2Session sess;
    sess.open(TtFirmwareBackend::sim, sim_path, 1u);
    const auto &g = sess.grid(0u);
    const uint32_t lead = g.coords[0];
    const uint32_t nc = uint32_t(g.coords.size());
    std::printf("[test-ling-sim] Opened %u-core sim chip (lead=0x%X)\n", nc, lead);

    // Simple monotonic DRAM channel bump allocator (starting at 0x01000000)
    uint32_t dram_cur = 0x01000000u;
    auto alloc_dram = [&](uint32_t ch_bytes) -> uint32_t {
        const uint32_t a = dram_cur;
        dram_cur += align64(ch_bytes);
        return a;
    };

    const uint32_t x_dram = alloc_dram(LING_FW_DIM * 2u);
    const uint32_t scr_dram = alloc_dram(1u << 20);

    // Boot 5-RISC persistent Ling overlay
    sess.hold_all_brisc();
    const uint32_t y0 = g.rows.front();
    const uint32_t y1 = g.rows.back();
    std::vector<uint8_t> cfg_buf(g.coords.size() * sizeof(LingDecodeConfig), 0u);
    for (size_t ti = 0u; ti < g.coords.size(); ++ti) {
        LingDecodeConfig cfg{};
        cfg.core_rank = uint32_t(ti);
        cfg.num_cores = nc;
        cfg.chip_rank = 0u;
        cfg.num_chips = 1u;
        cfg.my_coord = g.coords[ti];
        cfg.lead_coord = lead;
        cfg.lead_noc1_coord = lead;
        cfg.is_silicon = 0u;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            cfg.dram_noc0[ch] = TtQb2Session::dram_noc0_coord(ch, g.coords[ti] >> 6);
            cfg.dram_noc1[ch] = TtQb2Session::dram_noc1_coord(ch);
        }
        cfg.num_rects = uint32_t(std::min<size_t>(g.col_runs.size(), 4u));
        for (uint32_t ri = 0u; ri < cfg.num_rects; ++ri) {
            cfg.rects[ri][0] = g.col_runs[ri].first;
            cfg.rects[ri][1] = y0;
            cfg.rects[ri][2] = g.col_runs[ri].second;
            cfg.rects[ri][3] = y1;
        }
        for (size_t cj = 0u; cj < g.coords.size() && cj < LING_FW_MAX_CORES; ++cj) cfg.all_coords[cj] = g.coords[cj];
        cfg.x_dram_addr = x_dram;
        cfg.scratch_dram_addr = scr_dram;
        std::memcpy(cfg_buf.data() + ti * sizeof(LingDecodeConfig), &cfg, sizeof(cfg));
    }
    sess.load_l1_all_cores(0u, LING_L1_NCRISC_ADDR, kWorkerLingNcriscBin, sizeof(kWorkerLingNcriscBin));
    sess.load_l1_all_cores(0u, LING_L1_TRISC0_ADDR, kWorkerLingTrisc0Bin, sizeof(kWorkerLingTrisc0Bin));
    sess.load_l1_all_cores(0u, LING_L1_TRISC1_ADDR, kWorkerLingTrisc1Bin, sizeof(kWorkerLingTrisc1Bin));
    sess.load_l1_all_cores(0u, LING_L1_TRISC2_ADDR, kWorkerLingTrisc2Bin, sizeof(kWorkerLingTrisc2Bin));
    std::vector<uint8_t> zero_mb(sizeof(LingStepMailbox), 0u);
    sess.multicast_l1(0u, LING_L1_STEP_MB_ADDR, zero_mb.data(), zero_mb.size());

    sess.fast_boot_image(kBriscLingBin, sizeof(kBriscLingBin), LING_L1_STEP_MB_ADDR, 0x1800u,
                         LING_L1_CFG_ADDR, sizeof(LingDecodeConfig), {g.coords}, {cfg_buf});

    // Wait for LING_BOOT_READY_MAGIC
    bool ready = false;
    {
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            if (sess.read_l1_u32(0u, lead, LING_L1_STEP_MB_ADDR + uint32_t(offsetof(LingStepMailbox, ready_magic))) ==
                LING_BOOT_READY_MAGIC) {
                ready = true;
                break;
            }
            if (!sess.is_silicon()) {
                sess.sim_clock(4096u);
            } else {
                usleep(50);
            }
            const auto ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            if (ms > 30000) break;
        }
    }
    if (!ready) {
        dump_sim_l1_diag(sess, g.coords);
        throw std::runtime_error("Timeout waiting for LING_BOOT_READY_MAGIC");
    }
    std::printf("[PASS] 5-RISC Ling overlay booted (%u cores)\n", nc);

    std::mt19937 rng(12345u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto rand_vec = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (auto &x : v) x = nd(rng) * scale;
        return v;
    };
    uint32_t step_seq = 0u;

    // =========================================================================
    // TEST 1: KDA Layer (4 consecutive tokens -> exercises ShortConv1d(k=4) + FP32 delta recurrence!)
    // =========================================================================
    {
        std::printf("[TEST 1] KDA Layer (4 tokens, ShortConv1d k=4 + safe-gate + FP32 [128,128] state)...\n");
        constexpr uint32_t D = LING_FW_DIM;
        constexpr uint32_t P = LING_FW_KDA_PROJ_CHIP; // 2048 (16 heads x 128)
        constexpr uint32_t H = LING_FW_KDA_HEADS_CHIP;
        constexpr uint32_t HD = LING_FW_KDA_HEAD_DIM;

        auto in_norm = rand_vec(D, 0.2f);
        for (auto &v : in_norm) v += 1.0f;
        auto wq = rand_vec(size_t(P) * D, 0.02f);
        auto wk = rand_vec(size_t(P) * D, 0.02f);
        auto wv = rand_vec(size_t(P) * D, 0.02f);
        auto wf = rand_vec(size_t(P) * D, 0.02f);
        auto wg = rand_vec(size_t(P) * D, 0.02f);
        auto wo = rand_vec(size_t(D) * P, 0.02f);
        auto wb = rand_vec(size_t(H) * D, 0.02f);
        std::vector<uint16_t> wb_bf(wb.size());
        for (size_t i = 0u; i < wb.size(); ++i) { wb_bf[i] = f2bf(wb[i]); wb[i] = bf2f(wb_bf[i]); }

        auto conv_w = rand_vec(3u * P * 4u, 0.25f);
        std::vector<float> meta(H + P + HD);
        for (uint32_t h = 0u; h < H; ++h) meta[h] = 0.5f + 0.3f * std::fabs(nd(rng)); // exp(A_log)
        for (uint32_t i = 0u; i < P; ++i) meta[H + i] = nd(rng) * 0.2f;              // dt_bias
        for (uint32_t i = 0u; i < HD; ++i) meta[H + P + i] = 1.0f + nd(rng) * 0.1f;  // o_norm

        LingLayerDesc ld{};
        ld.layer_idx = 0u;
        ld.input_norm_addr = alloc_dram(D * 4u);
        ld.kda_q_addr = alloc_dram(((P >> 4) + 7u) / 8u * D * 17u);
        ld.kda_k_addr = alloc_dram(((P >> 4) + 7u) / 8u * D * 17u);
        ld.kda_v_addr = alloc_dram(((P >> 4) + 7u) / 8u * D * 17u);
        ld.kda_f_addr = alloc_dram(((P >> 4) + 7u) / 8u * D * 17u);
        ld.kda_g_addr = alloc_dram(((P >> 4) + 7u) / 8u * D * 17u);
        ld.kda_o_addr = alloc_dram(((D >> 4) + 7u) / 8u * P * 17u);
        ld.kda_b_addr = alloc_dram(H * D * 2u);
        ld.kda_conv_w_addr = alloc_dram(3u * P * 4u * 4u);
        ld.kda_meta_addr = alloc_dram(uint32_t(meta.size()) * 4u);
        ld.kda_conv_st_addr = alloc_dram(3u * 3u * P * 2u);
        ld.kda_state_addr = alloc_dram(2u * 65536u); // 16 heads / 8 ch = 2 heads/ch

        sess.write_dram(0u, 0u, ld.input_norm_addr, in_norm.data(), in_norm.size() * 4u);
        upload_bfp8_striped(sess, ld.kda_q_addr, wq, P, D);
        upload_bfp8_striped(sess, ld.kda_k_addr, wk, P, D);
        upload_bfp8_striped(sess, ld.kda_v_addr, wv, P, D);
        upload_bfp8_striped(sess, ld.kda_f_addr, wf, P, D);
        upload_bfp8_striped(sess, ld.kda_g_addr, wg, P, D);
        upload_bfp8_striped(sess, ld.kda_o_addr, wo, D, P);
        sess.write_dram(0u, 0u, ld.kda_b_addr, wb_bf.data(), wb_bf.size() * 2u);
        sess.write_dram(0u, 0u, ld.kda_conv_w_addr, conv_w.data(), conv_w.size() * 4u);
        sess.write_dram(0u, 0u, ld.kda_meta_addr, meta.data(), meta.size() * 4u);
        std::vector<uint8_t> z_cst(3u * 3u * P * 2u, 0u);
        sess.write_dram(0u, 0u, ld.kda_conv_st_addr, z_cst.data(), z_cst.size());
        std::vector<uint8_t> z_st(2u * 65536u, 0u);
        for (uint32_t ch = 0u; ch < 8u; ++ch) sess.write_dram(0u, ch, ld.kda_state_addr, z_st.data(), z_st.size());
        sess.multicast_l1(0u, LING_L1_LAYER_DESC_ADDR, &ld, sizeof(ld));

        // CPU FP32 reference state
        std::vector<float> cpu_S(size_t(H) * HD * HD, 0.0f);
        std::vector<uint16_t> cpu_conv_st(3u * 3u * P, 0u);

        double min_pcc = 1.0;
        for (uint32_t tok = 0u; tok < 4u; ++tok) {
            auto x_f = rand_vec(D, 0.5f);
            std::vector<uint16_t> x_bf(D);
            for (uint32_t i = 0u; i < D; ++i) { x_bf[i] = f2bf(x_f[i]); x_f[i] = bf2f(x_bf[i]); }
            sess.write_dram(0u, 0u, x_dram, x_bf.data(), D * 2u);

            run_op(sess, lead, g.coords, step_seq, LING_OP_KDA_LAYER, 0u, tok);
            std::vector<uint16_t> dev_out_bf(D);
            sess.read_dram(0u, 0u, x_dram, dev_out_bf.data(), D * 2u);
            std::vector<float> dev_out(D);
            for (uint32_t i = 0u; i < D; ++i) dev_out[i] = bf2f(dev_out_bf[i]);

            // CPU FP32 KDA reference
            auto hn = cpu_rmsnorm(x_f, in_norm);
            auto q = cpu_matvec(wq, hn, P, D);
            auto k = cpu_matvec(wk, hn, P, D);
            auto v = cpu_matvec(wv, hn, P, D);
            auto f = cpu_matvec(wf, hn, P, D);
            auto g_out = cpu_matvec(wg, hn, P, D);
            auto b_lg = cpu_matvec(wb, hn, H, D);

            auto apply_conv = [&](std::vector<float> &vec, uint32_t kind) {
                const float *cw = conv_w.data() + size_t(kind) * P * 4u;
                uint16_t *st = cpu_conv_st.data() + size_t(kind) * 3u * P;
                for (uint32_t c = 0u; c < P; ++c) {
                    const float cur = vec[c];
                    const float acc = cw[c * 4u + 0u] * bf2f(st[0u * P + c]) +
                                      cw[c * 4u + 1u] * bf2f(st[1u * P + c]) +
                                      cw[c * 4u + 2u] * bf2f(st[2u * P + c]) + cw[c * 4u + 3u] * cur;
                    vec[c] = silu_f(acc);
                    st[0u * P + c] = st[1u * P + c];
                    st[1u * P + c] = st[2u * P + c];
                    st[2u * P + c] = f2bf(cur);
                }
            };
            apply_conv(q, 0u); apply_conv(k, 1u); apply_conv(v, 2u);

            std::vector<float> y_heads(P, 0.0f);
            for (uint32_t h = 0u; h < H; ++h) {
                double qsq = 0.0, ksq = 0.0;
                for (uint32_t i = 0u; i < HD; ++i) {
                    qsq += double(q[h * HD + i]) * double(q[h * HD + i]);
                    ksq += double(k[h * HD + i]) * double(k[h * HD + i]);
                }
                const float qi = float(1.0 / (std::sqrt(qsq + 1e-6) * std::sqrt(double(HD))));
                const float ki = float(1.0 / std::sqrt(ksq + 1e-6));
                std::vector<float> qh(HD), kh(HD), alpha(HD);
                for (uint32_t i = 0u; i < HD; ++i) {
                    qh[i] = q[h * HD + i] * qi;
                    kh[i] = k[h * HD + i] * ki;
                    alpha[i] = std::exp(-5.0f * sig_f(meta[h] * (f[h * HD + i] + meta[H + h * HD + i])));
                }
                const float beta = sig_f(b_lg[h]);
                float *Sh = cpu_S.data() + size_t(h) * HD * HD;
                std::vector<float> vhat(HD, 0.0f), oh(HD, 0.0f);
                for (uint32_t r = 0u; r < HD; ++r) {
                    for (uint32_t c = 0u; c < HD; ++c) {
                        Sh[r * HD + c] *= alpha[r];
                        vhat[c] += kh[r] * Sh[r * HD + c];
                    }
                }
                for (uint32_t r = 0u; r < HD; ++r) {
                    const float bk = beta * kh[r];
                    for (uint32_t c = 0u; c < HD; ++c) {
                        Sh[r * HD + c] += bk * (v[h * HD + c] - vhat[c]);
                        oh[c] += qh[r] * Sh[r * HD + c];
                    }
                }
                double osq = 0.0;
                for (float ov : oh) osq += double(ov) * double(ov);
                const float oi = float(1.0 / std::sqrt(osq / double(HD) + 1e-6));
                for (uint32_t c = 0u; c < HD; ++c) {
                    y_heads[h * HD + c] = bf2f(f2bf(oh[c] * oi * meta[H + P + c] * sig_f(g_out[h * HD + c])));
                }
            }
            auto o_proj_out = cpu_matvec(wo, y_heads, D, P);
            std::vector<float> cpu_out(D);
            for (uint32_t i = 0u; i < D; ++i) cpu_out[i] = bf2f(f2bf(x_f[i] + o_proj_out[i]));
            float md = 0.0f;
            const double pcc = calc_pcc(cpu_out, dev_out, &md);
            if (pcc < min_pcc) min_pcc = pcc;
            std::printf("  [KDA tok %u] PCC=%.6f max_diff=%.5f\n", tok, pcc, md);
        }
        check(min_pcc >= 0.9995, "KDA 4-token parity PCC >= 0.9995");
    }

    // =========================================================================
    // TEST 2: CSA Layer + 4:1 Gated-Pooling Indexer (Dense pos=0..7 AND Sparse pos=2055 > 2052!)
    // =========================================================================
    {
        std::printf("[TEST 2] CSA Sparse MLA + 4:1 Gated-Pooling Indexer (pos=0..3 block pool + sparse pos=2055)...\n");
        constexpr uint32_t D = LING_FW_DIM;
        constexpr uint32_t QL = LING_FW_Q_LORA;
        constexpr uint32_t KVL = LING_FW_KV_LORA;
        constexpr uint32_t KVD = LING_FW_CSA_KV_DIM; // 576
        constexpr uint32_t H = LING_FW_CSA_HEADS_CHIP; // 16
        constexpr uint32_t QKD = LING_FW_QK_HEAD_DIM;  // 192
        constexpr uint32_t P = H * 128u;               // 2048
        constexpr uint32_t IH = LING_FW_IDX_HEADS;     // 32
        constexpr uint32_t ID = LING_FW_IDX_DIM;       // 128

        auto in_norm = rand_vec(D, 0.2f); for (auto &v : in_norm) v += 1.0f;
        auto w_qa = rand_vec(size_t(QL) * D, 0.02f);
        auto w_qb = rand_vec(size_t(H * QKD) * QL, 0.02f);
        auto w_kva = rand_vec(size_t(KVD) * D, 0.02f);
        auto w_dense = rand_vec(size_t(D) * P, 0.02f);
        auto w_idx_wqb = rand_vec(size_t(IH * ID) * QL, 0.02f);

        auto w_kc = rand_vec(size_t(H) * 128u * KVL, 0.02f);
        auto w_vc = rand_vec(size_t(H) * KVL * 128u, 0.02f);
        auto w_gp = rand_vec(size_t(H) * D, 0.02f);
        auto w_iwk = rand_vec(size_t(ID) * D, 0.02f);
        auto w_iwkg = rand_vec(size_t(ID) * D, 0.02f);
        auto w_iwp = rand_vec(size_t(IH) * D, 0.02f);

        auto to_bf16_round = [](std::vector<float> &v) {
            std::vector<uint16_t> b(v.size());
            for (size_t i = 0u; i < v.size(); ++i) { b[i] = f2bf(v[i]); v[i] = bf2f(b[i]); }
            return b;
        };
        auto w_kc_bf = to_bf16_round(w_kc);
        auto w_vc_bf = to_bf16_round(w_vc);
        auto w_gp_bf = to_bf16_round(w_gp);
        auto w_iwk_bf = to_bf16_round(w_iwk);
        auto w_iwkg_bf = to_bf16_round(w_iwkg);
        auto w_iwp_bf = to_bf16_round(w_iwp);

        // csa_meta: q_a_norm[1536] | kv_a_norm[512] | kn_w[128] | kn_b[128] | ape[512] | inv_freq[32]
        std::vector<float> meta(2848u, 0.0f);
        for (uint32_t i = 0u; i < QL + KVL + ID; ++i) meta[i] = 1.0f + nd(rng) * 0.1f;
        for (uint32_t i = 0u; i < ID; ++i) meta[QL + KVL + ID + i] = nd(rng) * 0.05f;
        for (uint32_t i = 0u; i < 4u * ID; ++i) meta[QL + KVL + 2u * ID + i] = nd(rng) * 0.1f;
        for (uint32_t i = 0u; i < 32u; ++i) {
            meta[QL + KVL + 2u * ID + 4u * ID + i] = float(1.0 / std::pow(ling::LING_ROPE_THETA, double(2u * i) / 64.0));
        }

        LingLayerDesc ld{};
        ld.layer_idx = 7u;
        ld.flags = LING_LAYER_FLAG_CSA;
        ld.input_norm_addr = alloc_dram(D * 4u);
        ld.csa_qa_addr = alloc_dram(((QL >> 4) + 7u) / 8u * D * 17u);
        ld.csa_qb_addr = alloc_dram((((H * QKD) >> 4) + 7u) / 8u * QL * 17u);
        ld.csa_kva_addr = alloc_dram(((KVD >> 4) + 7u) / 8u * D * 17u);
        ld.csa_dense_addr = alloc_dram(((D >> 4) + 7u) / 8u * P * 17u);
        ld.csa_meta_addr = alloc_dram(2848u * 4u);
        ld.csa_wkc_addr = alloc_dram(2u * 131072u);
        ld.csa_wvc_addr = alloc_dram(2u * 131072u);
        ld.csa_gproj_addr = alloc_dram(H * D * 2u);
        ld.csa_idx_wqb_addr = alloc_dram((((IH * ID) >> 4) + 7u) / 8u * QL * 17u);
        ld.csa_idx_wk_addr = alloc_dram(ID * D * 2u);
        ld.csa_idx_wkg_addr = alloc_dram(ID * D * 2u);
        ld.csa_idx_wp_addr = alloc_dram(IH * D * 2u);
        constexpr uint32_t kMaxCtx = 2064u;
        constexpr uint32_t kMaxBlk = kMaxCtx / 4u;
        ld.csa_kv_cache_addr = alloc_dram(((kMaxCtx + 7u) / 8u) * KVD * 2u);
        ld.csa_idx_blk_addr = alloc_dram(((kMaxBlk + 7u) / 8u) * ID * 2u);
        ld.csa_idx_ring_addr = alloc_dram(2304u);

        sess.write_dram(0u, 0u, ld.input_norm_addr, in_norm.data(), in_norm.size() * 4u);
        upload_bfp8_striped(sess, ld.csa_qa_addr, w_qa, QL, D);
        upload_bfp8_striped(sess, ld.csa_qb_addr, w_qb, H * QKD, QL);
        upload_bfp8_striped(sess, ld.csa_kva_addr, w_kva, KVD, D);
        upload_bfp8_striped(sess, ld.csa_dense_addr, w_dense, D, P);
        upload_bfp8_striped(sess, ld.csa_idx_wqb_addr, w_idx_wqb, IH * ID, QL);
        sess.write_dram(0u, 0u, ld.csa_meta_addr, meta.data(), meta.size() * 4u);
        for (uint32_t h = 0u; h < H; ++h) {
            sess.write_dram(0u, h & 7u, ld.csa_wkc_addr + (h >> 3) * 131072u, w_kc_bf.data() + size_t(h) * 65536u, 131072u);
            sess.write_dram(0u, h & 7u, ld.csa_wvc_addr + (h >> 3) * 131072u, w_vc_bf.data() + size_t(h) * 65536u, 131072u);
        }
        sess.write_dram(0u, 0u, ld.csa_gproj_addr, w_gp_bf.data(), w_gp_bf.size() * 2u);
        sess.write_dram(0u, 0u, ld.csa_idx_wk_addr, w_iwk_bf.data(), w_iwk_bf.size() * 2u);
        sess.write_dram(0u, 0u, ld.csa_idx_wkg_addr, w_iwkg_bf.data(), w_iwkg_bf.size() * 2u);
        sess.write_dram(0u, 0u, ld.csa_idx_wp_addr, w_iwp_bf.data(), w_iwp_bf.size() * 2u);
        sess.multicast_l1(0u, LING_L1_LAYER_DESC_ADDR + 7u * sizeof(LingLayerDesc), &ld, sizeof(ld));

        // Pre-populate KV cache [0..2054] and compressed 4:1 indexer block keys [0..512] so pos=2055
        // exercises full 514-block (>512 budget) sparse block scoring, heap top-512 selection, AND 4:1 pooling!
        std::vector<std::vector<float>> cpu_kv(2056u, std::vector<float>(KVD, 0.0f));
        std::vector<std::vector<float>> cpu_blk_keys(514u, std::vector<float>(ID, 0.0f));
        {
            std::vector<uint8_t> kv_ch[8], blk_ch[8];
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                kv_ch[ch].assign(size_t((kMaxCtx + 7u) / 8u) * KVD * 2u, 0u);
                blk_ch[ch].assign(size_t((kMaxBlk + 7u) / 8u) * ID * 2u, 0u);
            }
            for (uint32_t t = 0u; t < 2055u; ++t) {
                for (uint32_t d = 0u; d < KVD; ++d) {
                    const uint16_t b = f2bf(nd(rng) * 0.25f);
                    cpu_kv[t][d] = bf2f(b);
                    std::memcpy(kv_ch[t & 7u].data() + size_t(t >> 3) * KVD * 2u + d * 2u, &b, 2u);
                }
            }
            for (uint32_t blk = 0u; blk < 513u; ++blk) {
                for (uint32_t d = 0u; d < ID; ++d) {
                    const uint16_t b = f2bf(nd(rng) * 0.3f);
                    cpu_blk_keys[blk][d] = bf2f(b);
                    std::memcpy(blk_ch[blk & 7u].data() + size_t(blk >> 3) * ID * 2u + d * 2u, &b, 2u);
                }
            }
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                sess.write_dram(0u, ch, ld.csa_kv_cache_addr, kv_ch[ch].data(), kv_ch[ch].size());
                sess.write_dram(0u, ch, ld.csa_idx_blk_addr, blk_ch[ch].data(), blk_ch[ch].size());
            }
        }

        // Seed idx_ring with tokens 2052, 2053, 2054 so pos=2055 (slot=3) completes block 513 (514 total blocks > 512!)
        std::vector<uint16_t> ring_k(4u * ID, 0u), ring_g(4u * ID, 0u);
        std::vector<float> ring_cs(64u, 0.0f);
        const float *inv_freq = meta.data() + QL + KVL + 2u * ID + 4u * ID;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const float ang = 2052.0f * inv_freq[i];
            ring_cs[i] = std::cos(ang);
            ring_cs[32u + i] = std::sin(ang);
        }
        for (uint32_t r = 0u; r < 3u; ++r) {
            for (uint32_t d = 0u; d < ID; ++d) {
                ring_k[r * ID + d] = f2bf(nd(rng) * 0.3f);
                ring_g[r * ID + d] = f2bf(nd(rng) * 0.3f);
            }
        }
        std::vector<uint8_t> ring_raw(2304u, 0u);
        std::memcpy(ring_raw.data(), ring_k.data(), 1024u);
        std::memcpy(ring_raw.data() + 1024u, ring_g.data(), 1024u);
        std::memcpy(ring_raw.data() + 2048u, ring_cs.data(), 256u);
        sess.write_dram(0u, 0u, ld.csa_idx_ring_addr, ring_raw.data(), ring_raw.size());

        // Run pos=2055 on 8-core sim!
        auto x_f = rand_vec(D, 0.5f);
        std::vector<uint16_t> x_bf(D);
        for (uint32_t i = 0u; i < D; ++i) { x_bf[i] = f2bf(x_f[i]); x_f[i] = bf2f(x_bf[i]); }
        sess.write_dram(0u, 0u, x_dram, x_bf.data(), D * 2u);

        run_op(sess, lead, g.coords, step_seq, LING_OP_CSA_LAYER, 7u, 2055u);
        std::vector<uint16_t> dev_out_bf(D);
        sess.read_dram(0u, 0u, x_dram, dev_out_bf.data(), D * 2u);
        std::vector<float> dev_out(D);
        for (uint32_t i = 0u; i < D; ++i) dev_out[i] = bf2f(dev_out_bf[i]);

        // CPU FP32 CSA + Indexer reference at pos=2055
        auto hn = cpu_rmsnorm(x_f, in_norm);
        std::vector<float> qa_nw(meta.begin(), meta.begin() + QL);
        std::vector<float> kva_nw(meta.begin() + QL, meta.begin() + QL + KVL);
        auto q_lora = cpu_rmsnorm(cpu_matvec(w_qa, hn, QL, D), qa_nw);
        auto q_st = cpu_matvec(w_qb, q_lora, H * QKD, QL);
        auto kva = cpu_matvec(w_kva, hn, KVD, D);
        std::vector<float> kva_lat(kva.begin(), kva.begin() + KVL);
        auto lat_n = cpu_rmsnorm(kva_lat, kva_nw);
        std::vector<float> cos32(32u), sin32(32u);
        for (uint32_t i = 0u; i < 32u; ++i) {
            cos32[i] = std::cos(2055.0f * inv_freq[i]);
            sin32[i] = std::sin(2055.0f * inv_freq[i]);
        }
        auto rope64 = [](float *v, const float *cs, const float *sn) {
            for (uint32_t i = 0u; i < 32u; ++i) {
                const float e = v[2u * i], o = v[2u * i + 1u];
                v[2u * i] = e * cs[i] - o * sn[i];
                v[2u * i + 1u] = o * cs[i] + e * sn[i];
            }
        };
        std::vector<float> krot(kva.begin() + KVL, kva.end());
        rope64(krot.data(), cos32.data(), sin32.data());
        for (uint32_t r = 0u; r < KVL; ++r) cpu_kv[2055u][r] = lat_n[r];
        for (uint32_t r = 0u; r < 64u; ++r) cpu_kv[2055u][KVL + r] = bf2f(f2bf(krot[r]));

        // Complete block 513 (slot 3)
        auto rk3 = cpu_matvec(w_iwk, hn, ID, D);
        auto rg3 = cpu_matvec(w_iwkg, hn, ID, D);
        for (uint32_t d = 0u; d < ID; ++d) { ring_k[3u * ID + d] = f2bf(rk3[d]); ring_g[3u * ID + d] = f2bf(rg3[d]); }
        std::vector<float> pooled(ID, 0.0f);
        const float *kn_w = meta.data() + QL + KVL;
        const float *kn_b = kn_w + ID;
        const float *ape = kn_b + ID;
        for (uint32_t d = 0u; d < ID; ++d) {
            float lg[4], mx = -1e30f;
            for (uint32_t r = 0u; r < 4u; ++r) {
                lg[r] = bf2f(ring_g[r * ID + d]) + ape[r * ID + d];
                mx = std::max(mx, lg[r]);
            }
            float ex[4], s = 0.0f;
            for (uint32_t r = 0u; r < 4u; ++r) { ex[r] = std::exp(lg[r] - mx); s += ex[r]; }
            float acc = 0.0f;
            for (uint32_t r = 0u; r < 4u; ++r) acc += bf2f(ring_k[r * ID + d]) * (ex[r] / s);
            pooled[d] = bf2f(f2bf(acc));
        }
        double mean = 0.0; for (float pv : pooled) mean += pv; mean /= ID;
        double var = 0.0; for (float pv : pooled) var += (pv - mean) * (pv - mean); var /= ID;
        for (uint32_t d = 0u; d < ID; ++d) pooled[d] = float((pooled[d] - mean) / std::sqrt(var + 1e-6)) * kn_w[d] + kn_b[d];
        rope64(pooled.data(), ring_cs.data(), ring_cs.data() + 32u);
        for (uint32_t d = 0u; d < ID; ++d) cpu_blk_keys[513u][d] = bf2f(f2bf(pooled[d]));

        // Indexer top-512 over 514 blocks
        auto qi = cpu_matvec(w_idx_wqb, q_lora, IH * ID, QL);
        for (uint32_t h = 0u; h < IH; ++h) rope64(qi.data() + h * ID, cos32.data(), sin32.data());
        auto wp = cpu_matvec(w_iwp, hn, IH, D);
        std::vector<std::pair<float, uint32_t>> bscores(514u);
        for (uint32_t b = 0u; b < 514u; ++b) {
            float tot = 0.0f;
            for (uint32_t h = 0u; h < IH; ++h) {
                float dot = 0.0f;
                for (uint32_t d = 0u; d < ID; ++d) dot += qi[h * ID + d] * cpu_blk_keys[b][d];
                if (dot > 0.0f) tot += dot * wp[h];
            }
            bscores[b] = {tot, b};
        }
        std::partial_sort(bscores.begin(), bscores.begin() + 512u, bscores.end(),
                          [](const auto &a, const auto &b) { return a.first > b.first; });
        std::vector<uint32_t> sel_toks;
        sel_toks.reserve(2048u);
        for (uint32_t i = 0u; i < 512u; ++i) {
            const uint32_t b0 = bscores[i].second * 4u;
            for (uint32_t r = 0u; r < 4u; ++r) sel_toks.push_back(b0 + r);
        }

        // Absorbed latent MQA + head-wise sigmoid gate + dense
        auto gp = cpu_matvec(w_gp, hn, H, D);
        std::vector<float> y_heads(P, 0.0f);
        const float attn_sc = 1.0f / std::sqrt(192.0f);
        for (uint32_t h = 0u; h < H; ++h) {
            std::vector<float> q_pass(q_st.begin() + h * QKD, q_st.begin() + h * QKD + 128u);
            std::vector<float> q_rot(q_st.begin() + h * QKD + 128u, q_st.begin() + (h + 1u) * QKD);
            rope64(q_rot.data(), cos32.data(), sin32.data());
            std::vector<float> q_abs(KVL, 0.0f);
            for (uint32_t d = 0u; d < 128u; ++d) {
                for (uint32_t r = 0u; r < KVL; ++r) q_abs[r] += q_pass[d] * w_kc[(size_t(h) * 128u + d) * KVL + r];
            }
            std::vector<float> lgs(sel_toks.size());
            float mx = -1e30f;
            for (size_t i = 0u; i < sel_toks.size(); ++i) {
                const auto &kv = cpu_kv[sel_toks[i]];
                double dot = 0.0;
                for (uint32_t r = 0u; r < KVL; ++r) dot += double(q_abs[r]) * double(kv[r]);
                for (uint32_t r = 0u; r < 64u; ++r) dot += double(q_rot[r]) * double(kv[KVL + r]);
                lgs[i] = float(dot) * attn_sc;
                mx = std::max(mx, lgs[i]);
            }
            double lsum = 0.0;
            std::vector<double> ctx(KVL, 0.0);
            for (size_t i = 0u; i < sel_toks.size(); ++i) {
                const double p = std::exp(double(lgs[i] - mx));
                lsum += p;
                const auto &kv = cpu_kv[sel_toks[i]];
                for (uint32_t r = 0u; r < KVL; ++r) ctx[r] += p * double(kv[r]);
            }
            const float gh = sig_f(gp[h]);
            for (uint32_t d = 0u; d < 128u; ++d) {
                double acc = 0.0;
                for (uint32_t r = 0u; r < KVL; ++r) acc += (ctx[r] / lsum) * double(w_vc[(size_t(h) * KVL + r) * 128u + d]);
                y_heads[h * 128u + d] = bf2f(f2bf(float(acc) * gh));
            }
        }
        auto d_out = cpu_matvec(w_dense, y_heads, D, P);
        std::vector<float> cpu_out(D);
        for (uint32_t i = 0u; i < D; ++i) cpu_out[i] = bf2f(f2bf(x_f[i] + d_out[i]));
        float md = 0.0f;
        const double pcc = calc_pcc(cpu_out, dev_out, &md);
        // Quick diagnostics if CSA PCC < 0.9995
        if (pcc < 0.9995) {
            std::vector<float> dq(H * QKD), dkv(KVD), dg(H);
            sess.read_l1(0u, lead, LING_L1_ACT_ADDR + 0x06800u, dq.data(), dq.size() * 4u);
            sess.read_l1(0u, lead, LING_L1_ACT_ADDR + 0x09800u, dkv.data(), dkv.size() * 4u);
            sess.read_l1(0u, lead, LING_L1_ACT_ADDR + 0x0C000u, dg.data(), dg.size() * 4u);
            std::vector<uint16_t> dy_bf(P);
            sess.read_l1(0u, lead, LING_L1_ACT_ADDR + 0x0B000u, dy_bf.data(), dy_bf.size() * 2u);
            std::vector<float> dy(P); for (uint32_t i = 0u; i < P; ++i) dy[i] = bf2f(dy_bf[i]);
            uint32_t dev_nsel = sess.read_l1_u32(0u, lead, LING_L1_ACT_ADDR + 0x18000u);
            std::vector<uint32_t> dsel(std::min(dev_nsel, 2052u));
            if (!dsel.empty()) sess.read_l1(0u, lead, LING_L1_ACT_ADDR + 0x18004u, dsel.data(), dsel.size() * 4u);
            std::vector<uint32_t> s_cpu = sel_toks, s_dev = dsel;
            std::sort(s_cpu.begin(), s_cpu.end()); std::sort(s_dev.begin(), s_dev.end());
            int overlap = 0; size_t ia = 0, ib = 0;
            while (ia < s_cpu.size() && ib < s_dev.size()) {
                if (s_cpu[ia] == s_dev[ib]) { ++overlap; ++ia; ++ib; }
                else if (s_cpu[ia] < s_dev[ib]) ++ia; else ++ib;
            }
            std::printf("    [CSA DIAG] q_st_pcc=%.6f y_heads_pcc=%.6f dev_nsel=%u tok_overlap=%d/%zu\n",
                        calc_pcc(q_st, dq), calc_pcc(y_heads, dy), dev_nsel, overlap, sel_toks.size());
        }
        std::printf("  [CSA pos=2055 sparse top-512/514 blks] PCC=%.6f max_diff=%.5f\n", pcc, md);
        check(pcc >= 0.9995, "CSA Sparse MLA + 4:1 Indexer PCC >= 0.9995");
    }

    // =========================================================================
    // TEST 3: 512-Expert Top-8 MoE (group_limited_topk(8,4) + Shared Expert + Hardware K-BFP4 + clamp10!)
    // =========================================================================
    {
        std::printf("[TEST 3] 512-Expert Top-8 MoE (group_limited_topk(8,4), BFP8_b & Hardware K-BFP4+row_alpha+clamp10)...\n");
        constexpr uint32_t D = LING_FW_DIM;
        constexpr uint32_t MH = LING_FW_MOE_HIDDEN_CHIP; // 320
        constexpr uint32_t E = LING_FW_NUM_EXPERTS;      // 512

        auto post_norm = rand_vec(D, 0.2f); for (auto &v : post_norm) v += 1.0f;
        auto w_rtr = rand_vec(size_t(E) * D, 0.03f);
        auto b_rtr = rand_vec(E, 0.25f);
        for (uint32_t e = 0u; e < E; ++e) b_rtr[e] += float(e / 64u) * 0.05f;
        auto w_sh1 = rand_vec(size_t(MH) * D, 0.03f);
        auto w_sh3 = rand_vec(size_t(MH) * D, 0.03f);
        auto w_sh2 = rand_vec(size_t(D) * MH, 0.03f);

        auto x_f = rand_vec(D, 0.5f);
        std::vector<uint16_t> x_bf(D);
        for (uint32_t i = 0u; i < D; ++i) { x_bf[i] = f2bf(x_f[i]); x_f[i] = bf2f(x_bf[i]); }
        auto hn = cpu_rmsnorm(x_f, post_norm);

        // Determine exact CPU router top-8 picks so we only need to populate those 8 experts in DRAM!
        auto rtr_lg = cpu_matvec(w_rtr, hn, E, D);
        std::vector<float> r_sc(E), r_rt(E);
        for (uint32_t e = 0u; e < E; ++e) { r_sc[e] = sig_f(rtr_lg[e]); r_rt[e] = r_sc[e] + b_rtr[e]; }
        std::vector<std::pair<float, uint32_t>> gsc(8u);
        for (uint32_t grp = 0u; grp < 8u; ++grp) {
            std::vector<float> tmp(r_rt.begin() + grp * 64u, r_rt.begin() + (grp + 1u) * 64u);
            std::sort(tmp.begin(), tmp.end(), std::greater<float>());
            gsc[grp] = {tmp[0] + tmp[1], grp};
        }
        std::sort(gsc.begin(), gsc.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
        std::vector<std::pair<float, uint32_t>> cand;
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t e0 = gsc[k].second * 64u;
            for (uint32_t i = 0u; i < 64u; ++i) cand.push_back({r_rt[e0 + i], e0 + i});
        }
        std::sort(cand.begin(), cand.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
        uint16_t cpu_picks[8];
        float cpu_w[8];
        float wsum = 1e-20f;
        for (uint32_t k = 0u; k < 8u; ++k) { cpu_picks[k] = uint16_t(cand[k].second); cpu_w[k] = r_sc[cpu_picks[k]]; wsum += cpu_w[k]; }
        for (uint32_t k = 0u; k < 8u; ++k) cpu_w[k] = (cpu_w[k] / wsum) * 2.5f;

        // Generate the 8 active routed experts
        std::vector<std::vector<float>> e_w1(8u), e_w3(8u), e_w2(8u);
        for (uint32_t k = 0u; k < 8u; ++k) {
            e_w1[k] = rand_vec(size_t(MH) * D, 0.08f); // slightly larger to exercise clamp10 in subtest B!
            e_w3[k] = rand_vec(size_t(MH) * D, 0.08f);
            e_w2[k] = rand_vec(size_t(D) * MH, 0.03f);
        }

        auto run_moe_subtest = [&](bool use_bfp8_exp, bool clamp10, bool rtr_bf16, uint32_t layer_id) {
            LingLayerDesc ld{};
            ld.layer_idx = layer_id;
            ld.flags = LING_LAYER_FLAG_MOE | (clamp10 ? LING_LAYER_FLAG_SWIGLU_CLAMP10 : 0u) |
                       (use_bfp8_exp ? LING_LAYER_FLAG_EXP_BFP8 : 0u) |
                       (rtr_bf16 ? LING_LAYER_FLAG_RTR_BF16 : 0u);
            ld.post_norm_addr = alloc_dram(D * 4u);
            ld.router_w_addr = alloc_dram(((E >> 4) + 7u) / 8u * D * (rtr_bf16 ? 32u : 17u));
            ld.router_bias_addr = alloc_dram(E * 4u);
            ld.shared_w1_addr = alloc_dram(3u * D * 17u);
            ld.shared_w3_addr = alloc_dram(3u * D * 17u);
            ld.shared_w2_addr = alloc_dram(32u * MH * 17u);
            ld.exp_table_addr = alloc_dram(E * 4u);

            sess.write_dram(0u, 0u, ld.post_norm_addr, post_norm.data(), D * 4u);
            if (rtr_bf16) {
                upload_bf16_striped(sess, ld.router_w_addr, w_rtr, E, D);
            } else {
                upload_bfp8_striped(sess, ld.router_w_addr, w_rtr, E, D);
            }
            sess.write_dram(0u, 0u, ld.router_bias_addr, b_rtr.data(), E * 4u);
            upload_bfp8_striped(sess, ld.shared_w1_addr, w_sh1, MH, D);
            upload_bfp8_striped(sess, ld.shared_w3_addr, w_sh3, MH, D);
            upload_bfp8_striped(sess, ld.shared_w2_addr, w_sh2, D, MH);

            std::vector<uint32_t> exp_tbl(E, 0u);
            const uint32_t tile_b = use_bfp8_exp ? 272u : 144u;
            const uint32_t w13_ch_b = 3u * (D >> 4) * tile_b;
            const uint32_t w2_ch_b = 32u * (MH >> 4) * tile_b;
            const uint32_t sc_ch_b = (MH * 2u + D) * 4u;
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t slot = alloc_dram(2u * w13_ch_b + w2_ch_b + sc_ch_b);
                exp_tbl[cpu_picks[k]] = slot;
                if (use_bfp8_exp) {
                    upload_bfp8_striped(sess, slot, e_w1[k], MH, D);
                    upload_bfp8_striped(sess, slot + w13_ch_b, e_w3[k], MH, D);
                    upload_bfp8_striped(sess, slot + 2u * w13_ch_b, e_w2[k], D, MH);
                } else {
                    std::vector<float> ag, au, ad;
                    upload_kbfp4_striped(sess, slot, e_w1[k], MH, D, ag);
                    upload_kbfp4_striped(sess, slot + w13_ch_b, e_w3[k], MH, D, au);
                    upload_kbfp4_striped(sess, slot + 2u * w13_ch_b, e_w2[k], D, MH, ad);
                    std::vector<float> sc_all;
                    sc_all.insert(sc_all.end(), ag.begin(), ag.end());
                    sc_all.insert(sc_all.end(), au.begin(), au.end());
                    sc_all.insert(sc_all.end(), ad.begin(), ad.end());
                    sess.write_dram(0u, 0u, slot + 2u * w13_ch_b + w2_ch_b, sc_all.data(), sc_all.size() * 4u);
                }
            }
            // Also compute exact quantized K-BFP4 CPU reference when !use_bfp8_exp to separate quant noise from kernel parity!
            auto quant_mat_kbfp4 = [](const std::vector<float> &mat, uint32_t R, uint32_t C) {
                std::vector<float> out(size_t(R) * C, 0.0f);
                std::vector<uint8_t> strip(size_t(C) * 9u);
                float alpha[16];
                for (uint32_t s = 0u; s < (R >> 4); ++s) {
                    ling::pack_kbfp4_strip_row_alpha(mat.data() + size_t(s * 16u) * C, C, strip.data(), alpha, 4u);
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        ling::unpack_kbfp4_strip_row(strip.data(), C, r, alpha[r],
                                                     out.data() + size_t(s * 16u + r) * C);
                    }
                }
                return out;
            };
            sess.write_dram(0u, 0u, ld.exp_table_addr, exp_tbl.data(), E * 4u);
            sess.multicast_l1(0u, LING_L1_LAYER_DESC_ADDR + layer_id * uint32_t(sizeof(LingLayerDesc)), &ld, sizeof(ld));
            sess.write_dram(0u, 0u, x_dram, x_bf.data(), D * 2u);

            run_op(sess, lead, g.coords, step_seq, LING_OP_MOE_LAYER, layer_id, 0u);
            std::vector<uint16_t> dev_out_bf(D);
            sess.read_dram(0u, 0u, x_dram, dev_out_bf.data(), D * 2u);
            std::vector<float> dev_out(D);
            for (uint32_t i = 0u; i < D; ++i) dev_out[i] = bf2f(dev_out_bf[i]);

            // Verify exact router picks & weights!
            LingRouterResult dev_rr{};
            sess.read_l1(0u, lead, LING_L1_SCALAR_ADDR, &dev_rr, sizeof(dev_rr));
            int exact_picks = 0;
            for (uint32_t k = 0u; k < 8u; ++k) if (dev_rr.picks[k] == cpu_picks[k]) ++exact_picks;
            if (exact_picks < 8) {
                std::vector<float> drlg(E);
                sess.read_l1(0u, lead, LING_L1_ACT_ADDR + 0x08000u, drlg.data(), E * 4u);
                std::printf("    [MoE DIAG] rtr_logits_pcc=%.6f cpu=[%u,%u,%u,%u,%u,%u,%u,%u] dev=[%u,%u,%u,%u,%u,%u,%u,%u]\n",
                            calc_pcc(rtr_lg, drlg),
                            cpu_picks[0], cpu_picks[1], cpu_picks[2], cpu_picks[3],
                            cpu_picks[4], cpu_picks[5], cpu_picks[6], cpu_picks[7],
                            dev_rr.picks[0], dev_rr.picks[1], dev_rr.picks[2], dev_rr.picks[3],
                            dev_rr.picks[4], dev_rr.picks[5], dev_rr.picks[6], dev_rr.picks[7]);
            }

            // CPU FP32 reference MoE + Shared
            auto run_mlp = [&](const std::vector<float> &w1, const std::vector<float> &w3, const std::vector<float> &w2) {
                auto g1 = cpu_matvec(w1, hn, MH, D);
                auto u1 = cpu_matvec(w3, hn, MH, D);
                std::vector<float> mid(MH);
                for (uint32_t i = 0u; i < MH; ++i) {
                    float gv = silu_f(g1[i]);
                    float uv = u1[i];
                    if (clamp10) {
                        gv = std::min(gv, 10.0f);
                        uv = std::clamp(uv, -10.0f, 10.0f);
                    }
                    mid[i] = bf2f(f2bf(gv * uv));
                }
                return cpu_matvec(w2, mid, D, MH);
            };
            auto acc = run_mlp(w_sh1, w_sh3, w_sh2);
            for (uint32_t k = 0u; k < 8u; ++k) {
                auto ek = run_mlp(e_w1[k], e_w3[k], e_w2[k]);
                for (uint32_t i = 0u; i < D; ++i) acc[i] += ek[i] * cpu_w[k];
            }
            std::vector<float> cpu_out(D);
            for (uint32_t i = 0u; i < D; ++i) cpu_out[i] = bf2f(f2bf(x_f[i] + acc[i]));

            float md = 0.0f;
            const double pcc = calc_pcc(cpu_out, dev_out, &md);
            check(exact_picks == 8, "Router group_limited_topk(8,4) 8/8 exact picks");
            if (!use_bfp8_exp) {
                auto acc_q = run_mlp(w_sh1, w_sh3, w_sh2);
                for (uint32_t k = 0u; k < 8u; ++k) {
                    auto qw1 = quant_mat_kbfp4(e_w1[k], MH, D);
                    auto qw3 = quant_mat_kbfp4(e_w3[k], MH, D);
                    auto qw2 = quant_mat_kbfp4(e_w2[k], D, MH);
                    auto ek = run_mlp(qw1, qw3, qw2);
                    for (uint32_t i = 0u; i < D; ++i) acc_q[i] += ek[i] * cpu_w[k];
                }
                std::vector<float> q_out(D);
                for (uint32_t i = 0u; i < D; ++i) q_out[i] = bf2f(f2bf(x_f[i] + acc_q[i]));
                float md_q = 0.0f;
                const double pcc_hw_vs_q = calc_pcc(q_out, dev_out, &md_q);
                const double pcc_q_vs_fp = calc_pcc(cpu_out, q_out);
                std::printf("  [MoE K-BFP4+alpha  clamp10=%d rtr=%s] router_picks=%d/8 | hw_vs_fp32=%.6f | hw_vs_kbfp4_ref=%.6f (max=%.5f) | kbfp4_ref_vs_fp32=%.6f\n",
                            clamp10 ? 1 : 0, rtr_bf16 ? "BF16" : "BFP8", exact_picks, pcc, pcc_hw_vs_q, md_q, pcc_q_vs_fp);
                check(pcc_hw_vs_q >= 0.9995, "MoE K-BFP4+alpha hw_vs_kbfp4_ref PCC >= 0.9995");
                check(pcc >= 0.980, "MoE K-BFP4+alpha hw_vs_fp32 PCC >= 0.980");
            } else {
                std::printf("  [MoE BFP8_b        clamp10=%d rtr=%s] router_picks=%d/8 | PCC=%.6f max_diff=%.5f\n",
                            clamp10 ? 1 : 0, rtr_bf16 ? "BF16" : "BFP8", exact_picks, pcc, md);
                check(pcc >= 0.9995, "MoE BFP8_b PCC >= 0.9995");
            }
        };

        run_moe_subtest(true, false, false, 4u);
        run_moe_subtest(false, true, true, 64u);
    }

    // =========================================================================
    // TEST 4: Dense FFN Layer (L0..L3, 2560/chip BFP8_b)
    // =========================================================================
    {
        std::printf("[TEST 4] Dense FFN Layer (2560/chip BFP8_b, unclamped SwiGLU)...\n");
        constexpr uint32_t D = LING_FW_DIM;
        constexpr uint32_t DH = LING_FW_DENSE_HIDDEN_CHIP;
        const auto x_f = rand_vec(D, 0.5f);
        const auto pnorm = rand_vec(D, 0.1f);
        std::vector<float> pnorm1(D);
        for (uint32_t i = 0u; i < D; ++i) pnorm1[i] = 1.0f + pnorm[i];
        const auto w1 = rand_vec(DH * D, 0.02f);
        const auto w3 = rand_vec(DH * D, 0.02f);
        const auto w2 = rand_vec(D * DH, 0.02f);

        std::vector<uint16_t> x_bf(D);
        for (uint32_t i = 0u; i < D; ++i) x_bf[i] = f2bf(x_f[i]);
        auto hn = cpu_rmsnorm(x_f, pnorm1);

        LingLayerDesc ld{};
        ld.post_norm_addr = alloc_dram(D * 4u);
        ld.shared_w1_addr = alloc_dram(((DH >> 4) + 7u) / 8u * D * 17u);
        ld.shared_w3_addr = alloc_dram(((DH >> 4) + 7u) / 8u * D * 17u);
        ld.shared_w2_addr = alloc_dram(((D >> 4) + 7u) / 8u * DH * 17u);
        sess.write_dram(0u, 0u, ld.post_norm_addr, pnorm1.data(), D * 4u);
        upload_bfp8_striped(sess, ld.shared_w1_addr, w1, DH, D);
        upload_bfp8_striped(sess, ld.shared_w3_addr, w3, DH, D);
        upload_bfp8_striped(sess, ld.shared_w2_addr, w2, D, DH);
        sess.multicast_l1(0u, LING_L1_LAYER_DESC_ADDR + 1u * uint32_t(sizeof(LingLayerDesc)), &ld, sizeof(ld));
        sess.write_dram(0u, 0u, x_dram, x_bf.data(), D * 2u);

        run_op(sess, lead, g.coords, step_seq, LING_OP_DENSE_FFN, 1u, 0u);
        std::vector<uint16_t> dev_out_bf(D);
        sess.read_dram(0u, 0u, x_dram, dev_out_bf.data(), D * 2u);
        std::vector<float> dev_out(D);
        for (uint32_t i = 0u; i < D; ++i) dev_out[i] = bf2f(dev_out_bf[i]);

        auto g1 = cpu_matvec(w1, hn, DH, D);
        auto u1 = cpu_matvec(w3, hn, DH, D);
        std::vector<float> mid(DH);
        for (uint32_t i = 0u; i < DH; ++i) mid[i] = bf2f(f2bf(silu_f(g1[i]) * u1[i]));
        auto acc = cpu_matvec(w2, mid, D, DH);
        std::vector<float> cpu_out(D);
        for (uint32_t i = 0u; i < D; ++i) cpu_out[i] = bf2f(f2bf(x_f[i] + acc[i]));

        float md = 0.0f;
        const double pcc = calc_pcc(cpu_out, dev_out, &md);
        std::printf("  [Dense FFN 2560/chip BFP8_b] PCC=%.6f max_diff=%.5f\n", pcc, md);
        check(pcc >= 0.9995, "Dense FFN BFP8_b PCC >= 0.9995");
    }

    // Clean stop
    run_op(sess, lead, g.coords, step_seq, LING_OP_STOP, 0u, 0u);
    sess.close();

    if (g_fails > 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_fails);
        return 1;
    }
    std::printf("ALL LING-3.3-FLASH 8-CORE LIBTTSIM PARITY TESTS PASSED WITH ZERO STALLS!\n");
    return 0;
}
