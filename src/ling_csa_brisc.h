// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Bare-metal 4-chip Blackhole Compressed Sparse Attention (CSA / Sparse MLA) kernel
// for Ling-3.3-flash (9 layers: 7, 15, 23, 31, 39, 47, 55, 63, 71).
// Exact match to modeling_bailing_moe_v3_3.py::BailingMoeV3MultiLatentAttention + BailingCSAIndexer:
//   - Interleaved adjacent-pair RoPE (trailing 64 of 192 on main Q/K; leading 64 of 128 on Indexer Q/K)
//   - 4:1 gated-pooling CSA Indexer (wk, wk_gate + wk_gate_ape softmax, LayerNorm, 32-head ReLU*w top-512 blocks)
//   - Absorbed w_kc [16,128,512] & w_vc [16,512,128], head-wise sigmoid g_proj, dense [4096,2048]/chip + AR
#pragma once

namespace {

// L1 layout inside LING_L1_ACT_ADDR (512 KiB) during CSA layer:
//   0x040000..0x042000 ( 8 KiB): x_bf16[4096]
//   0x042000..0x044000 ( 8 KiB): h_norm[4096] BF16
//   0x044000..0x046000 ( 8 KiB): q_lora[1536] FP32 (6 KiB) / BF16 (3 KiB at +0x1800)
//   0x046000..0x049000 (12 KiB): q_states[16*192] FP32 (12,288 B)
//   0x049000..0x04A000 ( 4 KiB): kv_a[576] FP32 (2,304 B) + kv_bf16[576] (1,152 B at +0xA00)
//   0x04A000..0x04C000 ( 8 KiB): csa_meta (q_a_norm[1536]=6K, kv_a_norm[512]=2K -> move to 0x050000)
//   0x04A000..0x04C000 ( 8 KiB): head_out_bf16[2048] (4 KiB) + head_gates[16] FP32 + cos32/sin32[64] FP32
//   0x04C000..0x050000 (16 KiB): q_idx[32*128] FP32 (16,384 B)
//   0x050000..0x054000 (16 KiB): csa_meta (q_a_norm[1536] + kv_a_norm[512] + knorm_w[128] + knorm_b[128] +
//                                          wk_gate_ape[512] + inv_freq[32] = 2,848 floats = 11,392 B)
//   0x054000..0x056000 ( 8 KiB): idx_w_proj[32] FP32 + idx_ring (4*256 BF16 + 64 FP32 = 2,304 B)
//   0x058000..0x078000 (128 KiB): selected token indices uint32_t[2052] (8 KiB) + blk_scores[8192] FP32 (32 KiB)
constexpr uint32_t kCsaL1X       = LING_L1_ACT_ADDR + 0x00000u; //  8 KiB [0x00000..0x02000)
constexpr uint32_t kCsaL1HNorm   = LING_L1_ACT_ADDR + 0x02000u; //  8 KiB [0x02000..0x04000)
constexpr uint32_t kCsaL1QLoraF  = LING_L1_ACT_ADDR + 0x04000u; //  6 KiB [0x04000..0x05800)
constexpr uint32_t kCsaL1QLoraB  = LING_L1_ACT_ADDR + 0x05800u; //  3 KiB [0x05800..0x06400)
constexpr uint32_t kCsaL1QStates = LING_L1_ACT_ADDR + 0x06800u; // 12 KiB [0x06800..0x09800)
constexpr uint32_t kCsaL1KvF     = LING_L1_ACT_ADDR + 0x09800u; // 2.3KiB [0x09800..0x0A100)
constexpr uint32_t kCsaL1KvB     = LING_L1_ACT_ADDR + 0x0A200u; // 1.2KiB [0x0A200..0x0A680)
constexpr uint32_t kCsaL1OutBf   = LING_L1_ACT_ADDR + 0x0B000u; //  4 KiB [0x0B000..0x0C000)
constexpr uint32_t kCsaL1Gates   = LING_L1_ACT_ADDR + 0x0C000u; //  256 B [0x0C000..0x0C100)
constexpr uint32_t kCsaL1CosSin  = LING_L1_ACT_ADDR + 0x0C100u; //  256 B [0x0C100..0x0C200)
constexpr uint32_t kCsaL1QIdx    = LING_L1_ACT_ADDR + 0x0D000u; // 16 KiB [0x0D000..0x11000)
constexpr uint32_t kCsaL1Meta    = LING_L1_ACT_ADDR + 0x11000u; // 16 KiB [0x11000..0x15000)
constexpr uint32_t kCsaL1IdxWp   = LING_L1_ACT_ADDR + 0x15000u; //  128 B [0x15000..0x15100)
constexpr uint32_t kCsaL1IdxRing = LING_L1_ACT_ADDR + 0x15100u; //  4 KiB [0x15100..0x16100)
constexpr uint32_t kCsaL1SelToks = LING_L1_ACT_ADDR + 0x18000u; // 16 KiB [0x18000..0x1C000)
constexpr uint32_t kCsaL1BlkScr  = LING_L1_ACT_ADDR + 0x1C000u; // 128 KiB [0x1C000..0x3C000)
constexpr uint32_t kCsaL1Step3Out = LING_L1_ACT_ADDR + 0x3C000u; // 1,216 B [0x3C000..0x3C500)

[[gnu::noinline, gnu::optimize("O2")]] static void csa_compute_rope_32_o2(
    uint32_t pos, const float *inv_freq32, float *cos32, float *sin32) {
    const float fp = float(pos);
    for (uint32_t i = 0u; i < 32u; ++i) {
        ds_math::fast_sincos(fp * inv_freq32[i], sin32[i], cos32[i]);
    }
}

// Adjacent-pair interleaved RoPE matching apply_rotary_pos_emb_interleave (rotates 64 dims in-place).
[[gnu::noinline, gnu::optimize("O2")]] static void csa_apply_interleave_rope64_o2(
    float *vec64, const float *cos32, const float *sin32) {
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float xe = vec64[2u * i + 0u];
        const float xo = vec64[2u * i + 1u];
        const float c = cos32[i];
        const float s = sin32[i];
        vec64[2u * i + 0u] = xe * c - xo * s;
        vec64[2u * i + 1u] = xo * c + xe * s;
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void csa_layernorm_128_o2(
    float *x, const float *w, const float *b, float eps) {
    float mean = 0.0f;
    for (uint32_t i = 0u; i < 128u; ++i) mean += x[i];
    mean *= (1.0f / 128.0f);
    float var = 0.0f;
    for (uint32_t i = 0u; i < 128u; ++i) {
        const float d = x[i] - mean;
        var += d * d;
    }
    const float inv_std = ds_math::fast_rsqrt(var * (1.0f / 128.0f) + eps);
    for (uint32_t i = 0u; i < 128u; ++i) {
        x[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

// Absorbed Q_nope[128] @ w_kc[128, 512] (BF16) -> q_abs[512] FP32
[[gnu::noinline, gnu::optimize("O2")]] static void csa_absorb_q_o2(
    const float *q_pass128, const uint16_t *w_kc_bf16, float *q_abs512) {
    for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) q_abs512[r] = 0.0f;
    for (uint32_t d = 0u; d < LING_FW_QK_NOPE; ++d) {
        const float qd = q_pass128[d];
        const uint16_t *wr = w_kc_bf16 + d * LING_FW_KV_LORA;
        for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) {
            q_abs512[r] += qd * ds_math::bf16_to_f32(wr[r]);
        }
    }
}

// Absorbed context[512] @ w_vc[512, 128] (BF16) * gate -> head_out[128] BF16
[[gnu::noinline, gnu::optimize("O2")]] static void csa_project_v_gated_o2(
    const float *ctx512, const uint16_t *w_vc_bf16, float gate_val, uint16_t *out128_bf16) {
    float acc[LING_FW_QK_NOPE];
    for (uint32_t d = 0u; d < LING_FW_QK_NOPE; ++d) acc[d] = 0.0f;
    for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) {
        const float cr = ctx512[r];
        const uint16_t *wr = w_vc_bf16 + r * LING_FW_QK_NOPE;
        for (uint32_t d = 0u; d < LING_FW_QK_NOPE; ++d) {
            acc[d] += cr * ds_math::bf16_to_f32(wr[d]);
        }
    }
    for (uint32_t d = 0u; d < LING_FW_QK_NOPE; ++d) {
        out128_bf16[d] = ds_math::f32_to_bf16(acc[d] * gate_val);
    }
}

// Sliced paired-BF16 Q absorption: q_slice[d_rows] @ w_kc_slice[d_rows, 512] -> q_abs_part[512]
[[gnu::noinline, gnu::optimize("O2")]] static void csa_absorb_q_slice_o2(
    const float *__restrict__ q_slice, const uint16_t *__restrict__ w_kc_slice, uint32_t d_rows,
    float *__restrict__ q_abs_part512) {
    constexpr uint32_t kHi = 0xFFFF0000u;
    for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) q_abs_part512[r] = 0.0f;
    for (uint32_t d = 0u; d < d_rows; ++d) {
        const float qd = q_slice[d];
        const auto *w32 = (const uint32_t *)(w_kc_slice + d * LING_FW_KV_LORA);
        for (uint32_t i = 0u; i < (LING_FW_KV_LORA >> 1u); i += 2u) {
            const uint32_t w0 = w32[i + 0u];
            const uint32_t w1 = w32[i + 1u];
            const uint32_t r = i << 1u;
            q_abs_part512[r + 0u] += qd * ds_math::u2f(w0 << 16);
            q_abs_part512[r + 1u] += qd * ds_math::u2f(w0 & kHi);
            q_abs_part512[r + 2u] += qd * ds_math::u2f(w1 << 16);
            q_abs_part512[r + 3u] += qd * ds_math::u2f(w1 & kHi);
        }
    }
}

// Sliced paired-BF16 V projection: ctx_slice[r_rows] @ w_vc_slice[r_rows, 128] -> out_part[128]
[[gnu::noinline, gnu::optimize("O2")]] static void csa_project_v_slice_o2(
    const float *__restrict__ ctx_slice, const uint16_t *__restrict__ w_vc_slice, uint32_t r_rows,
    float *__restrict__ out_part128) {
    constexpr uint32_t kHi = 0xFFFF0000u;
    for (uint32_t d = 0u; d < LING_FW_QK_NOPE; ++d) out_part128[d] = 0.0f;
    for (uint32_t r = 0u; r < r_rows; ++r) {
        const float cr = ctx_slice[r];
        const auto *w32 = (const uint32_t *)(w_vc_slice + r * LING_FW_QK_NOPE);
        for (uint32_t i = 0u; i < (LING_FW_QK_NOPE >> 1u); i += 2u) {
            const uint32_t w0 = w32[i + 0u];
            const uint32_t w1 = w32[i + 1u];
            const uint32_t d = i << 1u;
            out_part128[d + 0u] += cr * ds_math::u2f(w0 << 16);
            out_part128[d + 1u] += cr * ds_math::u2f(w0 & kHi);
            out_part128[d + 2u] += cr * ds_math::u2f(w1 << 16);
            out_part128[d + 3u] += cr * ds_math::u2f(w1 & kHi);
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static float csa_idx_score_blk_o2(
    const float *q_idx_32x128, const float *w_idx32, const uint16_t *k_blk_128) {
    float kf[128];
    for (uint32_t d = 0u; d < 128u; ++d) kf[d] = ds_math::bf16_to_f32(k_blk_128[d]);
    float total = 0.0f;
    for (uint32_t h = 0u; h < LING_FW_IDX_HEADS; ++h) {
        const float *qh = q_idx_32x128 + h * 128u;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < 128u; ++d) dot += qh[d] * kf[d];
        if (dot > 0.0f) total += dot * w_idx32[h];
    }
    return total;
}

struct alignas(16) CsaPartial {
    float m_max;
    float l_sum;
    uint32_t _pad[2];
    float ctx[LING_FW_KV_LORA];
};
static_assert(sizeof(CsaPartial) == 2064u, "CsaPartial must be 2064 B (16B aligned)");

// Hot -O2 paired-BF16 inner online-softmax loop over `sub` KV rows in L1 scratch (16B aligned).
[[gnu::noinline, gnu::optimize("O2")]] static void csa_online_softmax_batch_o2(
    const float *__restrict__ q_abs, const float *__restrict__ q_rot, const uint16_t *__restrict__ kv_batch,
    uint32_t sub, float &m_max, float &l_sum, float *__restrict__ ctx) {
    constexpr float kAttnScale = 0.07216878364870323f; // 1 / sqrt(192)
    constexpr uint32_t kHi = 0xFFFF0000u;
    for (uint32_t j = 0u; j < sub; ++j) {
        const auto *kv32 = (const uint32_t *)(kv_batch + j * LING_FW_CSA_KV_DIM);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint32_t i = 0u; i < (LING_FW_KV_LORA >> 1u); i += 4u) {
            const uint32_t w0 = kv32[i + 0u], w1 = kv32[i + 1u];
            const uint32_t w2 = kv32[i + 2u], w3 = kv32[i + 3u];
            const uint32_t r = i << 1u;
            d0 += q_abs[r + 0u] * ds_math::u2f(w0 << 16) + q_abs[r + 1u] * ds_math::u2f(w0 & kHi);
            d1 += q_abs[r + 2u] * ds_math::u2f(w1 << 16) + q_abs[r + 3u] * ds_math::u2f(w1 & kHi);
            d2 += q_abs[r + 4u] * ds_math::u2f(w2 << 16) + q_abs[r + 5u] * ds_math::u2f(w2 & kHi);
            d3 += q_abs[r + 6u] * ds_math::u2f(w3 << 16) + q_abs[r + 7u] * ds_math::u2f(w3 & kHi);
        }
        const uint32_t *kr32 = kv32 + (LING_FW_KV_LORA >> 1u);
        for (uint32_t i = 0u; i < (LING_FW_QK_ROPE >> 1u); i += 4u) {
            const uint32_t w0 = kr32[i + 0u], w1 = kr32[i + 1u];
            const uint32_t w2 = kr32[i + 2u], w3 = kr32[i + 3u];
            const uint32_t r = i << 1u;
            d0 += q_rot[r + 0u] * ds_math::u2f(w0 << 16) + q_rot[r + 1u] * ds_math::u2f(w0 & kHi);
            d1 += q_rot[r + 2u] * ds_math::u2f(w1 << 16) + q_rot[r + 3u] * ds_math::u2f(w1 & kHi);
            d2 += q_rot[r + 4u] * ds_math::u2f(w2 << 16) + q_rot[r + 5u] * ds_math::u2f(w2 & kHi);
            d3 += q_rot[r + 6u] * ds_math::u2f(w3 << 16) + q_rot[r + 7u] * ds_math::u2f(w3 & kHi);
        }
        const float logit = ((d0 + d1) + (d2 + d3)) * kAttnScale;
        if (logit > m_max) {
            const float corr = (l_sum > 0.0f) ? ds_math::fast_exp(m_max - logit) : 0.0f;
            m_max = logit;
            l_sum = l_sum * corr + 1.0f;
            for (uint32_t i = 0u; i < (LING_FW_KV_LORA >> 1u); i += 2u) {
                const uint32_t w0 = kv32[i + 0u];
                const uint32_t w1 = kv32[i + 1u];
                const uint32_t r = i << 1u;
                ctx[r + 0u] = ctx[r + 0u] * corr + ds_math::u2f(w0 << 16);
                ctx[r + 1u] = ctx[r + 1u] * corr + ds_math::u2f(w0 & kHi);
                ctx[r + 2u] = ctx[r + 2u] * corr + ds_math::u2f(w1 << 16);
                ctx[r + 3u] = ctx[r + 3u] * corr + ds_math::u2f(w1 & kHi);
            }
        } else {
            const float p = ds_math::fast_exp(logit - m_max);
            l_sum += p;
            for (uint32_t i = 0u; i < (LING_FW_KV_LORA >> 1u); i += 2u) {
                const uint32_t w0 = kv32[i + 0u];
                const uint32_t w1 = kv32[i + 1u];
                const uint32_t r = i << 1u;
                ctx[r + 0u] += p * ds_math::u2f(w0 << 16);
                ctx[r + 1u] += p * ds_math::u2f(w0 & kHi);
                ctx[r + 2u] += p * ds_math::u2f(w1 << 16);
                ctx[r + 3u] += p * ds_math::u2f(w1 & kHi);
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void csa_merge_partials_o2(
    const CsaPartial *parts, uint32_t ng, float *ctx_out) {
    float m_all = -1.0e30f;
    for (uint32_t g = 0u; g < ng; ++g) {
        if (parts[g].l_sum > 0.0f && parts[g].m_max > m_all) m_all = parts[g].m_max;
    }
    for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) ctx_out[r] = 0.0f;
    float l_all = 0.0f;
    for (uint32_t g = 0u; g < ng; ++g) {
        if (parts[g].l_sum <= 0.0f) continue;
        const float w = ds_math::fast_exp(parts[g].m_max - m_all);
        l_all += parts[g].l_sum * w;
        const float *cg = parts[g].ctx;
        for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) {
            ctx_out[r] += cg[r] * w;
        }
    }
    const float inv_l = (l_all > 0.0f) ? ds_math::fast_rcp(l_all) : 0.0f;
    for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) ctx_out[r] *= inv_l;
}

// Double-buffered 6-token ping-pong KV cache reader + online softmax (<= 6 in-flight NOC0 reads < 8 NIU limit!).
// Overlaps GDDR6 DRAM reads of next 6 tokens 100% with csa_online_softmax_batch_o2 compute on current 6 tokens,
// preserving exact sequential token order (IEEE-754 bit-exact vs non-overlapped!).
[[gnu::noinline, gnu::optimize("Os")]] static void csa_attend_range_pingpong(
    const volatile LingDecodeConfig &c, const volatile LingLayerDesc &ld, const uint32_t *sel_toks,
    uint32_t t_beg, uint32_t t_end, const float *q_abs, const float *q_rot, uint32_t pp_base,
    float &m_max, float &l_sum, float *ctx) {
    if (t_beg >= t_end) return;
    constexpr uint32_t kPpSub = 6u;
    constexpr uint32_t kRowB = LING_FW_CSA_KV_DIM * 2u; // 1,152 B (6 * 1,152 = 6,912 B <= 8 KiB slot)
    const uint32_t vc = c.core_rank & 3u;

    uint32_t cur = 0u;
    uint32_t i0 = t_beg;
    uint32_t sub_cur = ((t_end - i0) > kPpSub) ? kPpSub : (t_end - i0);
    uint32_t rd_target = PHYS_RD32(kNoc0RdResp);
    for (uint32_t j = 0u; j < sub_cur; ++j) {
        const uint32_t tok = sel_toks[i0 + j];
        noc0_read_raw(c.dram_noc0[tok & 7u], ld.csa_kv_cache_addr + (tok >> 3u) * kRowB,
                      pp_base + cur * 0x2000u + j * kRowB, kRowB, cur, vc);
        ++rd_target;
    }
    while (i0 < t_end) {
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_target) < 0 || !noc_id_idle(kNoc0, cur)) {}
        FENCE();
        const uint32_t next_i0 = i0 + sub_cur;
        const uint32_t nxt = cur ^ 1u;
        uint32_t sub_nxt = 0u;
        if (next_i0 < t_end) {
            sub_nxt = ((t_end - next_i0) > kPpSub) ? kPpSub : (t_end - next_i0);
            rd_target = PHYS_RD32(kNoc0RdResp);
            for (uint32_t j = 0u; j < sub_nxt; ++j) {
                const uint32_t tok = sel_toks[next_i0 + j];
                noc0_read_raw(c.dram_noc0[tok & 7u], ld.csa_kv_cache_addr + (tok >> 3u) * kRowB,
                              pp_base + nxt * 0x2000u + j * kRowB, kRowB, nxt, vc);
                ++rd_target;
            }
        }
        csa_online_softmax_batch_o2(q_abs, q_rot, (const uint16_t *)(pp_base + cur * 0x2000u), sub_cur,
                                    m_max, l_sum, ctx);
        i0 = next_i0;
        sub_cur = sub_nxt;
        cur = nxt;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void ling_run_csa_layer(uint32_t layer_idx, uint32_t pos) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const volatile LingLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;

    // 1. Load residual x[4096], input_norm, csa_meta -> h_norm[4096] BF16 -> mcast
    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], ling_x_dram_addr(), kCsaL1X, LING_FW_DIM * 2u);
        noc0_read_sync(c.dram_noc0[0], ld.input_norm_addr, LING_L1_SCRATCH_ADDR, LING_FW_DIM * 4u);
        ling_rmsnorm_bf16_o2((const uint16_t *)kCsaL1X, (const float *)LING_L1_SCRATCH_ADDR,
                             (uint16_t *)kCsaL1HNorm, LING_FW_DIM, 1.0e-6f);
        noc0_read_sync(c.dram_noc0[0], ld.csa_meta_addr, kCsaL1Meta, 2848u * 4u);
        FENCE();
        noc0_mcast_all(kCsaL1HNorm, kCsaL1HNorm, LING_FW_DIM * 2u, false);
    }
    sync_chip();

    // 2. q_a [1536, 4096] & kv_a [576, 4096] BFP8
    ling_mvmul_generic(ld.csa_qa_addr, LING_FW_Q_LORA, LING_FW_DIM, kCsaL1HNorm, kCsaL1QLoraF, false, false, 0u);
    ling_mvmul_generic(ld.csa_kva_addr, LING_FW_CSA_KV_DIM, LING_FW_DIM, kCsaL1HNorm, kCsaL1KvF, false, false, 0u);

    // 3. Multi-core BF16 projections: g_proj[16], wk[128], wk_gate[128], weights_proj[32] across all nc cores!
    const uint32_t total_toks = pos + 1u;
    const bool no_indexer = (ld.flags & LING_LAYER_FLAG_NO_INDEXER) != 0u;
    const bool run_sparse_idx = (!no_indexer) && (total_toks >= (LING_FW_IDX_BUDGET + 1u) * LING_FW_IDX_RATIO);
    {
        const uint32_t n_s3 = no_indexer ? LING_FW_CSA_HEADS_CHIP : (run_sparse_idx ? 304u : 272u);
        const uint32_t s3_chunk = (n_s3 + nc - 1u) / nc;
        const uint32_t r_beg = (rank * s3_chunk < n_s3) ? (rank * s3_chunk) : n_s3;
        const uint32_t r_end = (r_beg + s3_chunk < n_s3) ? (r_beg + s3_chunk) : n_s3;
        auto *s3_out = (float *)kCsaL1Step3Out;
        for (uint32_t r = r_beg; r < r_end; ++r) {
            uint32_t dram_base = ld.csa_gproj_addr;
            uint32_t sub_r = r;
            if (r >= 272u) {
                dram_base = ld.csa_idx_wp_addr;
                sub_r = r - 272u;
            } else if (r >= 144u) {
                dram_base = ld.csa_idx_wkg_addr;
                sub_r = r - 144u;
            } else if (r >= 16u) {
                dram_base = ld.csa_idx_wk_addr;
                sub_r = r - 16u;
            }
            noc0_read_sync(c.dram_noc0[0], dram_base + sub_r * (LING_FW_DIM * 2u), LING_L1_SCRATCH_ADDR,
                           LING_FW_DIM * 2u);
            ling_bf16_matvec_o2((const uint16_t *)LING_L1_SCRATCH_ADDR, (const uint16_t *)kCsaL1HNorm,
                                s3_out + r, 1u, LING_FW_DIM);
        }
        if (rank > 0u && r_beg < r_end) {
            FENCE();
            noc0_write_sync(c.lead_coord, kCsaL1Step3Out + r_beg * 4u, kCsaL1Step3Out + r_beg * 4u,
                            (r_end - r_beg) * 4u);
        }
    }
    sync_chip();

    // Lead Core 0: q_a_layernorm, kv_a_layernorm, RoPE(pos), write KV cache, update 4:1 CSA indexer cache, head gates
    if (rank == 0u) {
        const auto *qa_nw = (const float *)kCsaL1Meta;
        const auto *kva_nw = qa_nw + LING_FW_Q_LORA;
        const auto *kn_w = kva_nw + LING_FW_KV_LORA;
        const auto *kn_b = kn_w + LING_FW_IDX_DIM;
        const auto *ape = kn_b + LING_FW_IDX_DIM;
        const auto *inv_freq = ape + LING_FW_IDX_RATIO * LING_FW_IDX_DIM;

        auto *cos32 = (float *)kCsaL1CosSin;
        float *sin32 = cos32 + 32u;
        csa_compute_rope_32_o2(pos, inv_freq, cos32, sin32);

        // q_a_layernorm -> BF16
        ling_rmsnorm_f32_to_bf16_o2((const float *)kCsaL1QLoraF, qa_nw, (uint16_t *)kCsaL1QLoraB,
                                    LING_FW_Q_LORA, 1.0e-6f);
        // kv_a_layernorm (512) + k_rot (64) interleaved RoPE -> BF16 [576] -> write csa_kv_cache[pos]
        ling_rmsnorm_f32_to_bf16_o2((const float *)kCsaL1KvF, kva_nw, (uint16_t *)kCsaL1KvB,
                                    LING_FW_KV_LORA, 1.0e-6f);
        auto *krot = (float *)kCsaL1KvF + LING_FW_KV_LORA;
        csa_apply_interleave_rope64_o2(krot, cos32, sin32);
        auto *kv_dst = (uint16_t *)kCsaL1KvB + LING_FW_KV_LORA;
        for (uint32_t d = 0u; d < LING_FW_QK_ROPE; ++d) kv_dst[d] = ds_math::f32_to_bf16(krot[d]);
        FENCE();
        noc0_write_sync(c.dram_noc0[pos & 7u], ld.csa_kv_cache_addr + (pos >> 3) * (LING_FW_CSA_KV_DIM * 2u),
                        kCsaL1KvB, LING_FW_CSA_KV_DIM * 2u);

        // Head-wise sigmoid gate from parallel Step 3 output [0..15]
        const auto *s3_out = (const float *)kCsaL1Step3Out;
        auto *gp = (float *)kCsaL1Gates;
        for (uint32_t h = 0u; h < LING_FW_CSA_HEADS_CHIP; ++h) gp[h] = ds_math::fast_sigmoid(s3_out[h]);

        // 4:1 Gated-Pooling Indexer feature cache (skipped when NO_INDEXER is set, e.g. DSpark MLA layers)
        if (!no_indexer) {
            const uint32_t slot = pos & 3u;
            if (slot > 0u) {
                noc0_read_sync(c.dram_noc0[0], ld.csa_idx_ring_addr, kCsaL1IdxRing, 2304u);
            }
            auto *ring_k = (uint16_t *)kCsaL1IdxRing;
            auto *ring_g = ring_k + 4u * LING_FW_IDX_DIM;
            auto *ring_cs = (float *)(ring_g + 4u * LING_FW_IDX_DIM);
            if (slot == 0u) {
                memcpy((void *)ring_cs, (const void *)cos32, 256u);
            }
            const float *raw_k_f = s3_out + 16u;
            const float *raw_g_f = s3_out + 144u;
            for (uint32_t d = 0u; d < LING_FW_IDX_DIM; ++d) {
                ring_k[slot * LING_FW_IDX_DIM + d] = ds_math::f32_to_bf16(raw_k_f[d]);
                ring_g[slot * LING_FW_IDX_DIM + d] = ds_math::f32_to_bf16(raw_g_f[d]);
            }
            FENCE();
            noc0_write_sync(c.dram_noc0[0], ld.csa_idx_ring_addr, kCsaL1IdxRing, 2304u);

            // If this token completes a 4-token block, pool -> LayerNorm -> leading-64 RoPE -> write idx_blk_keys[blk]!
            if (slot == 3u) {
                float pooled[LING_FW_IDX_DIM];
                for (uint32_t d = 0u; d < LING_FW_IDX_DIM; ++d) {
                    float lg[4];
                    float mx = -1.0e30f;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        lg[r] = ds_math::bf16_to_f32(ring_g[r * LING_FW_IDX_DIM + d]) + ape[r * LING_FW_IDX_DIM + d];
                        if (lg[r] > mx) mx = lg[r];
                    }
                    float ex[4];
                    float s_ex = 0.0f;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        ex[r] = ds_math::fast_exp(lg[r] - mx);
                        s_ex += ex[r];
                    }
                    const float inv_s = ds_math::fast_rcp(s_ex);
                    float p_acc = 0.0f;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        p_acc += ds_math::bf16_to_f32(ring_k[r * LING_FW_IDX_DIM + d]) * (ex[r] * inv_s);
                    }
                    pooled[d] = ds_math::bf16_to_f32(ds_math::f32_to_bf16(p_acc));
                }
                csa_layernorm_128_o2(pooled, kn_w, kn_b, 1.0e-6f);
                csa_apply_interleave_rope64_o2(pooled, ring_cs, ring_cs + 32u);
                auto *blk_bf = (uint16_t *)LING_L1_SCRATCH_ADDR;
                for (uint32_t d = 0u; d < LING_FW_IDX_DIM; ++d) blk_bf[d] = ds_math::f32_to_bf16(pooled[d]);
                FENCE();
                const uint32_t blk = pos >> 2;
                noc0_write_sync(c.dram_noc0[blk & 7u], ld.csa_idx_blk_addr + (blk >> 3) * (LING_FW_IDX_DIM * 2u),
                                LING_L1_SCRATCH_ADDR, LING_FW_IDX_DIM * 2u);
            }

            if (run_sparse_idx) {
                auto *wp = (float *)kCsaL1IdxWp;
                for (uint32_t h = 0u; h < LING_FW_IDX_HEADS; ++h) wp[h] = s3_out[272u + h];
            }
        } // !no_indexer
        FENCE();
        noc0_mcast_all(kCsaL1QLoraB, kCsaL1QLoraB, LING_FW_Q_LORA * 2u, false);
    }
    sync_chip();

    // 4. q_b [3072, 1536]/chip BFP8 -> kCsaL1QStates
    ling_mvmul_generic(ld.csa_qb_addr, LING_FW_CSA_HEADS_CHIP * LING_FW_QK_HEAD_DIM, LING_FW_Q_LORA,
                       kCsaL1QLoraB, kCsaL1QStates, false, false, 0u);

    // 5. Optional Sparse Indexer Top-512 Block Selection (active when total_toks >= 2052!)
    if (run_sparse_idx) {
        ling_mvmul_generic(ld.csa_idx_wqb_addr, LING_FW_IDX_HEADS * LING_FW_IDX_DIM, LING_FW_Q_LORA,
                           kCsaL1QLoraB, kCsaL1QIdx, false, false, 0u);
        if (rank == 0u) {
            const auto *cos32 = (const float *)kCsaL1CosSin;
            const float *sin32 = cos32 + 32u;
            auto *qi = (float *)kCsaL1QIdx;
            for (uint32_t h = 0u; h < LING_FW_IDX_HEADS; ++h) {
                csa_apply_interleave_rope64_o2(qi + h * LING_FW_IDX_DIM, cos32, sin32);
            }
            FENCE();
            noc0_mcast_all(kCsaL1QIdx, kCsaL1QIdx, LING_FW_IDX_HEADS * LING_FW_IDX_DIM * 4u, false);
            noc0_mcast_all(kCsaL1IdxWp, kCsaL1IdxWp, LING_FW_IDX_HEADS * 4u, false);
        }
        sync_chip();

        const uint32_t n_blks = total_toks >> 2;
        const auto *qi = (const float *)kCsaL1QIdx;
        const auto *wp = (const float *)kCsaL1IdxWp;
        auto *scores = (float *)kCsaL1BlkScr;
        for (uint32_t blk = rank; blk < n_blks; blk += nc) {
            noc0_read_sync(c.dram_noc0[blk & 7u], ld.csa_idx_blk_addr + (blk >> 3) * (LING_FW_IDX_DIM * 2u),
                           LING_L1_SCRATCH_ADDR, LING_FW_IDX_DIM * 2u);
            const float sc = csa_idx_score_blk_o2(qi, wp, (const uint16_t *)LING_L1_SCRATCH_ADDR);
            scores[blk] = sc;
            if (rank > 0u) {
                FENCE();
                noc0_write_sync(c.lead_coord, kCsaL1BlkScr + blk * 4u, kCsaL1BlkScr + blk * 4u, 4u);
            }
        }
        sync_chip();

        if (rank == 0u) {
            // Select top-512 blocks via simple O(n_blks) min-heap of size 512 in L1 scratch (0 stack!)
            auto *heap_idx = (uint32_t *)(LING_L1_SCRATCH_ADDR + 0x28000u);
            auto *heap_val = (float *)(LING_L1_SCRATCH_ADDR + 0x28800u);
            for (uint32_t i = 0u; i < LING_FW_IDX_BUDGET; ++i) {
                heap_idx[i] = i;
                heap_val[i] = scores[i];
            }
            auto sift_down = [&](uint32_t i) {
                for (;;) {
                    uint32_t l = (i << 1) + 1u;
                    if (l >= LING_FW_IDX_BUDGET) break;
                    uint32_t sm = l;
                    if (l + 1u < LING_FW_IDX_BUDGET && heap_val[l + 1u] < heap_val[l]) sm = l + 1u;
                    if (heap_val[i] <= heap_val[sm]) break;
                    const float tv = heap_val[i]; heap_val[i] = heap_val[sm]; heap_val[sm] = tv;
                    const uint32_t ti = heap_idx[i]; heap_idx[i] = heap_idx[sm]; heap_idx[sm] = ti;
                    i = sm;
                }
            };
            for (int32_t i = int32_t(LING_FW_IDX_BUDGET / 2u) - 1; i >= 0; --i) sift_down(uint32_t(i));
            for (uint32_t b = LING_FW_IDX_BUDGET; b < n_blks; ++b) {
                if (scores[b] > heap_val[0]) {
                    heap_val[0] = scores[b];
                    heap_idx[0] = b;
                    sift_down(0u);
                }
            }
            auto *sel = (uint32_t *)kCsaL1SelToks;
            uint32_t n_sel = 0u;
            for (uint32_t i = 0u; i < LING_FW_IDX_BUDGET; ++i) {
                const uint32_t b0 = heap_idx[i] << 2;
                sel[1u + n_sel++] = b0 + 0u;
                sel[1u + n_sel++] = b0 + 1u;
                sel[1u + n_sel++] = b0 + 2u;
                sel[1u + n_sel++] = b0 + 3u;
            }
            for (uint32_t t = n_blks << 2; t < total_toks; ++t) {
                sel[1u + n_sel++] = t;
            }
            sel[0] = n_sel;
            FENCE();
            noc0_mcast_all(kCsaL1SelToks, kCsaL1SelToks, (1u + n_sel) * 4u, false);
        }
        sync_chip();
    } else if (rank == 0u) {
        const uint32_t start_t = (ld.swa_window > 0u && total_toks > ld.swa_window) ? (total_toks - ld.swa_window) : 0u;
        const uint32_t n_sel = total_toks - start_t;
        auto *sel = (uint32_t *)kCsaL1SelToks;
        sel[0] = n_sel;
        for (uint32_t i = 0u; i < n_sel; ++i) sel[1u + i] = start_t + i;
        FENCE();
        noc0_mcast_all(kCsaL1SelToks, kCsaL1SelToks, (1u + n_sel) * 4u, false);
    }
    sync_chip();

    // Broadcast q_states, cos32/sin32, and head gates to all cores
    if (rank == 0u) {
        noc0_mcast_all(kCsaL1QStates, kCsaL1QStates, LING_FW_CSA_HEADS_CHIP * LING_FW_QK_HEAD_DIM * 4u, false);
        noc0_mcast_all(kCsaL1Gates, kCsaL1Gates, 512u, false);
    }
    sync_chip();

    // 6. Parallel Per-Head Absorbed Sparse Latent MQA across active cores (16 heads/chip).
    //    On 120-core silicon (nc >= 64): ALWAYS use 64-core 32 KiB w_kc & w_vc slicing for ALL pos >= 0!
    //    When n_sel >= 112 (nc >= 112): 112-core 7-way token-sharded ping-pong online softmax!
    const auto *sel_buf = (const uint32_t *)kCsaL1SelToks;
    const uint32_t n_sel = sel_buf[0];
    const uint32_t *sel_toks = sel_buf + 1u;
    const auto *cos32 = (const float *)kCsaL1CosSin;
    const float *sin32 = cos32 + 32u;
    const auto *gates = (const float *)kCsaL1Gates;
    constexpr uint32_t kCsaQPackAddr = LING_L1_SCRATCH_ADDR + 0x28000u; // [q_abs[512] | q_rot[64]] = 2,304 B
    constexpr uint32_t kCsaPartBase  = LING_L1_SCRATCH_ADDR + 0x2A000u; // 7 * 2,064 B = 14,448 B

    const bool slice_wkvc = (nc >= 64u);
    const bool shard_toks = (nc >= 112u && n_sel >= 112u);
    if (slice_wkvc) {
        // Phase 6a: 64 cores (16 heads x 4 slices of 32 KiB w_kc) absorb q_pass @ w_kc[h],
        // then 16 head-lead cores sum 4 partials + RoPE(q_rot) into kCsaQPackAddr.
        if (rank < 64u) {
            const uint32_t h = rank & 15u;
            const uint32_t g = rank >> 4u;
            const auto *qh_in = (const float *)kCsaL1QStates + h * LING_FW_QK_HEAD_DIM;
            const uint32_t h_ch = h & 7u;
            const uint32_t h_off = (h >> 3) * 131072u + g * 32768u;
            noc0_read_sync(c.dram_noc0[h_ch], ld.csa_wkc_addr + h_off, LING_L1_SCRATCH_ADDR, 32768u);
            auto *qp = (float *)(kCsaPartBase + g * 2048u);
            csa_absorb_q_slice_o2(qh_in + g * 32u, (const uint16_t *)LING_L1_SCRATCH_ADDR, 32u, qp);
            FENCE();
            if (g > 0u) {
                noc0_write_sync(c.all_coords[h], kCsaPartBase + g * 2048u, kCsaPartBase + g * 2048u, 2048u);
            }
        }
        sync_chip();
        if (rank < LING_FW_CSA_HEADS_CHIP) {
            const uint32_t h = rank;
            const auto *qh_in = (const float *)kCsaL1QStates + h * LING_FW_QK_HEAD_DIM;
            auto *q_abs = (float *)kCsaQPackAddr;
            float *q_rot = q_abs + LING_FW_KV_LORA;
            const auto *p0 = (const float *)(kCsaPartBase + 0u * 2048u);
            const auto *p1 = (const float *)(kCsaPartBase + 1u * 2048u);
            const auto *p2 = (const float *)(kCsaPartBase + 2u * 2048u);
            const auto *p3 = (const float *)(kCsaPartBase + 3u * 2048u);
            for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) {
                q_abs[r] = (p0[r] + p1[r]) + (p2[r] + p3[r]);
            }
            for (uint32_t d = 0u; d < LING_FW_QK_ROPE; ++d) q_rot[d] = qh_in[LING_FW_QK_NOPE + d];
            csa_apply_interleave_rope64_o2(q_rot, cos32, sin32);
            FENCE();
            if (shard_toks) {
                for (uint32_t g = 1u; g < 7u; ++g) {
                    noc0_write_sync(c.all_coords[h + 16u * g], kCsaQPackAddr, kCsaQPackAddr,
                                    (LING_FW_KV_LORA + LING_FW_QK_ROPE) * 4u);
                }
            }
        }
        sync_chip();

        // Phase 6b: Ping-pong overlapped online softmax (112-core 7-way when n_sel >= 112, else 16-core direct)
        if (shard_toks) {
            if (rank < 112u) {
                const uint32_t h = rank & 15u;
                const uint32_t g = rank >> 4u;
                const uint32_t chunk = (n_sel + 6u) / 7u;
                const uint32_t t_beg = (g * chunk < n_sel) ? (g * chunk) : n_sel;
                const uint32_t t_end = (t_beg + chunk < n_sel) ? (t_beg + chunk) : n_sel;

                const auto *q_abs = (const float *)kCsaQPackAddr;
                const float *q_rot = q_abs + LING_FW_KV_LORA;
                auto *part = (CsaPartial *)(kCsaPartBase + g * uint32_t(sizeof(CsaPartial)));
                float m_max = -1.0e30f;
                float l_sum = 0.0f;
                for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) part->ctx[r] = 0.0f;
                csa_attend_range_pingpong(c, ld, sel_toks, t_beg, t_end, q_abs, q_rot, LING_L1_SCRATCH_ADDR,
                                          m_max, l_sum, part->ctx);
                part->m_max = m_max;
                part->l_sum = l_sum;
                FENCE();
                if (g > 0u) {
                    const uint32_t dst_p = kCsaPartBase + g * uint32_t(sizeof(CsaPartial));
                    noc0_write_sync(c.all_coords[h], dst_p, dst_p, sizeof(CsaPartial));
                }
            }
            sync_chip();
            if (rank < LING_FW_CSA_HEADS_CHIP) {
                const uint32_t h = rank;
                auto *ctx_merged = (float *)kCsaQPackAddr;
                csa_merge_partials_o2((const CsaPartial *)kCsaPartBase, 7u, ctx_merged);
                FENCE();
                for (uint32_t g = 1u; g < 4u; ++g) {
                    noc0_write_sync(c.all_coords[h + 16u * g], kCsaQPackAddr, kCsaQPackAddr, LING_FW_KV_LORA * 4u);
                }
            }
            sync_chip();
        } else {
            if (rank < LING_FW_CSA_HEADS_CHIP) {
                const uint32_t h = rank;
                const auto *q_abs = (const float *)kCsaQPackAddr;
                const float *q_rot = q_abs + LING_FW_KV_LORA;
                auto *ctx_tmp = (float *)kCsaPartBase;
                float m_max = -1.0e30f;
                float l_sum = 0.0f;
                for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) ctx_tmp[r] = 0.0f;
                csa_attend_range_pingpong(c, ld, sel_toks, 0u, n_sel, q_abs, q_rot, LING_L1_SCRATCH_ADDR,
                                          m_max, l_sum, ctx_tmp);
                const float inv_l = (l_sum > 0.0f) ? ds_math::fast_rcp(l_sum) : 0.0f;
                auto *ctx_out = (float *)kCsaQPackAddr;
                for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) ctx_out[r] = ctx_tmp[r] * inv_l;
                FENCE();
                for (uint32_t g = 1u; g < 4u; ++g) {
                    noc0_write_sync(c.all_coords[h + 16u * g], kCsaQPackAddr, kCsaQPackAddr, LING_FW_KV_LORA * 4u);
                }
            }
            sync_chip();
        }

        // Phase 6c: 64 cores (16 x 4 slices of 32 KiB w_vc) project V -> 16 head-lead cores sum + gate -> Core 0!
        if (rank < 64u) {
            const uint32_t h = rank & 15u;
            const uint32_t g = rank >> 4u;
            const uint32_t h_ch = h & 7u;
            const uint32_t h_off = (h >> 3) * 131072u + g * 32768u;
            noc0_read_sync(c.dram_noc0[h_ch], ld.csa_wvc_addr + h_off, LING_L1_SCRATCH_ADDR, 32768u);
            auto *vp = (float *)(kCsaPartBase + g * 512u);
            csa_project_v_slice_o2((const float *)kCsaQPackAddr + g * 128u, (const uint16_t *)LING_L1_SCRATCH_ADDR,
                                   128u, vp);
            FENCE();
            if (g > 0u) {
                noc0_write_sync(c.all_coords[h], kCsaPartBase + g * 512u, kCsaPartBase + g * 512u, 512u);
            }
        }
        sync_chip();
        if (rank < LING_FW_CSA_HEADS_CHIP) {
            const uint32_t h = rank;
            const auto *p0 = (const float *)(kCsaPartBase + 0u * 512u);
            const auto *p1 = (const float *)(kCsaPartBase + 1u * 512u);
            const auto *p2 = (const float *)(kCsaPartBase + 2u * 512u);
            const auto *p3 = (const float *)(kCsaPartBase + 3u * 512u);
            const float gv = gates[h];
            auto *out_h = (uint16_t *)(kCsaL1OutBf + h * LING_FW_QK_NOPE * 2u);
            for (uint32_t d = 0u; d < LING_FW_QK_NOPE; ++d) {
                out_h[d] = ds_math::f32_to_bf16(((p0[d] + p1[d]) + (p2[d] + p3[d])) * gv);
            }
            FENCE();
            if (rank > 0u) {
                noc0_write_sync(c.lead_coord, kCsaL1OutBf + h * LING_FW_QK_NOPE * 2u,
                                kCsaL1OutBf + h * LING_FW_QK_NOPE * 2u, LING_FW_QK_NOPE * 2u);
            }
        }
        sync_chip();
    } else {
        for (uint32_t h = rank; h < LING_FW_CSA_HEADS_CHIP; h += nc) {
            const auto *qh_in = (const float *)kCsaL1QStates + h * LING_FW_QK_HEAD_DIM;
            float q_rot[LING_FW_QK_ROPE];
            for (uint32_t d = 0u; d < LING_FW_QK_ROPE; ++d) q_rot[d] = qh_in[LING_FW_QK_NOPE + d];
            csa_apply_interleave_rope64_o2(q_rot, cos32, sin32);

            const uint32_t h_ch = h & 7u;
            const uint32_t h_off = (h >> 3) * 131072u;
            noc0_read_sync(c.dram_noc0[h_ch], ld.csa_wkc_addr + h_off, LING_L1_SCRATCH_ADDR, 131072u);
            auto *q_abs = (float *)(LING_L1_SCRATCH_ADDR + 0x28000u);
            csa_absorb_q_o2(qh_in, (const uint16_t *)LING_L1_SCRATCH_ADDR, q_abs);

            float m_max = -1.0e30f;
            float l_sum = 0.0f;
            auto *ctx = (float *)(LING_L1_SCRATCH_ADDR + 0x28800u);
            for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) ctx[r] = 0.0f;
            csa_attend_range_pingpong(c, ld, sel_toks, 0u, n_sel, q_abs, q_rot, LING_L1_SCRATCH_ADDR,
                                      m_max, l_sum, ctx);
            const float inv_l = (l_sum > 0.0f) ? ds_math::fast_rcp(l_sum) : 0.0f;
            for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) ctx[r] *= inv_l;

            noc0_read_sync(c.dram_noc0[h_ch], ld.csa_wvc_addr + h_off, LING_L1_SCRATCH_ADDR, 131072u);
            auto *out_h = (uint16_t *)(kCsaL1OutBf + h * LING_FW_QK_NOPE * 2u);
            csa_project_v_gated_o2(ctx, (const uint16_t *)LING_L1_SCRATCH_ADDR, gates[h], out_h);
            FENCE();
            if (rank > 0u) {
                noc0_write_sync(c.lead_coord, kCsaL1OutBf + h * LING_FW_QK_NOPE * 2u,
                                kCsaL1OutBf + h * LING_FW_QK_NOPE * 2u, LING_FW_QK_NOPE * 2u);
            }
        }
        sync_chip();
    }

    // 7. dense [4096, 2048]/chip BFP8 -> optional ERISC1 AR -> residual add into x_dram_addr!
    ling_mvmul_generic(ld.csa_dense_addr, LING_FW_DIM, LING_FW_KDA_PROJ_CHIP, kCsaL1OutBf, LING_L1_SCRATCH_ADDR,
                       c.num_chips > 1u, true, 0u);
    if (rank == 0u) {
        ling_add_residual_bf16_o2((uint16_t *)kCsaL1X, (const float *)LING_L1_SCRATCH_ADDR, LING_FW_DIM);
        FENCE();
        noc0_write_sync(c.dram_noc0[0], ling_x_dram_addr(), kCsaL1X, LING_FW_DIM * 2u);
    }
    sync_chip();
}

} // namespace
