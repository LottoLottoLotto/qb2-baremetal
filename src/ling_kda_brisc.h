// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Bare-metal 4-chip Blackhole Kimi Delta Attention (KDA) kernel for Ling-3.3-flash (63 layers).
// Included by brisc_ling_dec.cpp.
// Exact match to modeling_bailing_moe_v3_3.py::BailingMoeV3KimiDeltaAttention + fla::naive_recurrent_kda
// + fla::naive_kda_lowerbound_gate (lower_bound = -5.0, safe_gate = true, short_conv k = 4 silu,
// Q/K L2-norm, FP32 [128,128] state per head, FusedRMSNormGated sigmoid).
#pragma once

namespace {

// L1 layout inside LING_L1_ACT_ADDR (512 KiB) during KDA layer:
//   0x040000..0x042000 ( 8 KiB): x_bf16[4096] residual
//   0x042000..0x044000 ( 8 KiB): h_norm[4096] BF16
//   0x044000..0x046000 ( 8 KiB): q_raw[2048] FP32
//   0x046000..0x048000 ( 8 KiB): k_raw[2048] FP32
//   0x048000..0x04A000 ( 8 KiB): v_raw[2048] FP32
//   0x04A000..0x04C000 ( 8 KiB): f_raw[2048] FP32
//   0x04C000..0x04E000 ( 8 KiB): g_raw[2048] FP32
//   0x04E000..0x050000 ( 8 KiB): o_gated[2048] BF16 (4 KiB) + b_raw[16] FP32
//   0x050000..0x054000 (16 KiB): kda_meta (exp_A[16], dt_bias[2048], o_norm[128] FP32 = 8,768 B)
//   0x054000..0x06C000 (96 KiB): conv_w (3*2048*4 FP32 = 98,304 B)
//   0x06C000..0x078000 (48 KiB): conv_st (3*3*2048 BF16 = 36,864 B)
constexpr uint32_t kKdaL1X      = LING_L1_ACT_ADDR + 0x00000u;
constexpr uint32_t kKdaL1HNorm  = LING_L1_ACT_ADDR + 0x02000u;
constexpr uint32_t kKdaL1Q      = LING_L1_ACT_ADDR + 0x04000u;
constexpr uint32_t kKdaL1K      = LING_L1_ACT_ADDR + 0x06000u;
constexpr uint32_t kKdaL1V      = LING_L1_ACT_ADDR + 0x08000u;
constexpr uint32_t kKdaL1F      = LING_L1_ACT_ADDR + 0x0A000u;
constexpr uint32_t kKdaL1G      = LING_L1_ACT_ADDR + 0x0C000u;
constexpr uint32_t kKdaL1OutBf  = LING_L1_ACT_ADDR + 0x0E000u;
constexpr uint32_t kKdaL1B      = LING_L1_ACT_ADDR + 0x0F000u;
constexpr uint32_t kKdaL1Meta   = LING_L1_ACT_ADDR + 0x10000u;
constexpr uint32_t kKdaL1ConvW  = LING_L1_ACT_ADDR + 0x14000u;
constexpr uint32_t kKdaL1ConvSt = LING_L1_ACT_ADDR + 0x2C000u;

[[gnu::noinline, gnu::optimize("O2")]] static void kda_short_conv_silu_head_o2(
    const float *raw_h, const float *conv_w_h, uint16_t *st0, uint16_t *st1, uint16_t *st2, float *out_h) {
    for (uint32_t d = 0u; d < LING_FW_KDA_HEAD_DIM; ++d) {
        const float s0 = ds_math::bf16_to_f32(st0[d]);
        const float s1 = ds_math::bf16_to_f32(st1[d]);
        const float s2 = ds_math::bf16_to_f32(st2[d]);
        const float cur = raw_h[d];
        const float *w = conv_w_h + d * 4u;
        const float acc = w[0] * s0 + w[1] * s1 + w[2] * s2 + w[3] * cur;
        out_h[d] = ds_math::fast_silu(acc);
        st0[d] = st1[d];
        st1[d] = st2[d];
        st2[d] = ds_math::f32_to_bf16(cur);
    }
}

struct alignas(16) KdaHeadPack {
    float q_norm[LING_FW_KDA_HEAD_DIM];
    float k_norm[LING_FW_KDA_HEAD_DIM];
    float v_conv[LING_FW_KDA_HEAD_DIM];
    float alpha[LING_FW_KDA_HEAD_DIM];
    float beta;
    uint32_t _pad[3];
};
static_assert(sizeof(KdaHeadPack) == 2064u, "KdaHeadPack must be 2064 B (16B aligned)");

[[gnu::noinline, gnu::optimize("O2")]] static void kda_prep_head_o2(
    const float *q_c, const float *k_c, const float *v_c, const float *f_h, float b_logit, float exp_A,
    const float *dt_bias_h, KdaHeadPack *out) {
    constexpr uint32_t D = LING_FW_KDA_HEAD_DIM;
    constexpr float kInvSqrtD = 0.08838834764831845f;
    float q_sq = 0.0f, k_sq = 0.0f;
    for (uint32_t i = 0u; i < D; ++i) {
        q_sq += q_c[i] * q_c[i];
        k_sq += k_c[i] * k_c[i];
    }
    const float q_inv = ds_math::fast_rsqrt(q_sq + 1.0e-6f) * kInvSqrtD;
    const float k_inv = ds_math::fast_rsqrt(k_sq + 1.0e-6f);
    for (uint32_t i = 0u; i < D; ++i) {
        out->q_norm[i] = q_c[i] * q_inv;
        out->k_norm[i] = k_c[i] * k_inv;
        out->v_conv[i] = v_c[i];
        const float lg = -5.0f * ds_math::fast_sigmoid(exp_A * (f_h[i] + dt_bias_h[i]));
        out->alpha[i] = ds_math::fast_exp(lg);
    }
    out->beta = ds_math::fast_sigmoid(b_logit);
}

[[gnu::noinline, gnu::optimize("O2")]] static void kda_slice_pass1_o2(
    float *__restrict__ S_slice, const float *__restrict__ alpha_slice, const float *__restrict__ k_slice,
    uint32_t k_rows, float *__restrict__ v_hat_part) {
    constexpr uint32_t D = LING_FW_KDA_HEAD_DIM;
    for (uint32_t v = 0u; v < D; ++v) v_hat_part[v] = 0.0f;
    for (uint32_t k = 0u; k < k_rows; ++k) {
        const float ak = alpha_slice[k];
        const float kk = k_slice[k];
        float *Sk = S_slice + k * D;
        for (uint32_t v = 0u; v < D; ++v) {
            const float sv = Sk[v] * ak;
            Sk[v] = sv;
            v_hat_part[v] += kk * sv;
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void kda_slice_pass2_o2(
    float *__restrict__ S_slice, const float *__restrict__ k_slice, const float *__restrict__ q_slice,
    const float *__restrict__ delta, float beta, uint32_t k_rows, float *__restrict__ o_part) {
    constexpr uint32_t D = LING_FW_KDA_HEAD_DIM;
    for (uint32_t v = 0u; v < D; ++v) o_part[v] = 0.0f;
    for (uint32_t k = 0u; k < k_rows; ++k) {
        const float bk = beta * k_slice[k];
        const float qk = q_slice[k];
        float *Sk = S_slice + k * D;
        for (uint32_t v = 0u; v < D; ++v) {
            const float sv = Sk[v] + bk * delta[v];
            Sk[v] = sv;
            o_part[v] += qk * sv;
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void kda_sum4_norm_gate_o2(
    const float *o_parts, const float *g_out_h, const float *o_norm_w, uint16_t *out_bf16) {
    constexpr uint32_t D = LING_FW_KDA_HEAD_DIM;
    float o_h[D];
    float o_sq = 0.0f;
    for (uint32_t v = 0u; v < D; ++v) {
        const float s = (o_parts[0u * D + v] + o_parts[1u * D + v]) + (o_parts[2u * D + v] + o_parts[3u * D + v]);
        o_h[v] = s;
        o_sq += s * s;
    }
    const float o_inv = ds_math::fast_rsqrt(o_sq * (1.0f / float(D)) + 1.0e-6f);
    for (uint32_t v = 0u; v < D; ++v) {
        const float norm_v = o_h[v] * o_inv * o_norm_w[v];
        out_bf16[v] = ds_math::f32_to_bf16(norm_v * ds_math::fast_sigmoid(g_out_h[v]));
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void kda_head_recurrence_o2(
    float *S, float *q_h, float *k_h, const float *v_h, const float *f_h, const float *g_out_h,
    float b_logit, float exp_A, const float *dt_bias_h, const float *o_norm_w, uint16_t *out_bf16) {
    constexpr uint32_t D = LING_FW_KDA_HEAD_DIM;
    constexpr float kInvSqrtD = 0.08838834764831845f; // 1 / sqrt(128)

    // 1. Per-head L2-norm on q and k (+ scale 1/sqrt(128) on q)
    float q_sq = 0.0f, k_sq = 0.0f;
    for (uint32_t i = 0u; i < D; ++i) {
        q_sq += q_h[i] * q_h[i];
        k_sq += k_h[i] * k_h[i];
    }
    const float q_inv = ds_math::fast_rsqrt(q_sq + 1.0e-6f) * kInvSqrtD;
    const float k_inv = ds_math::fast_rsqrt(k_sq + 1.0e-6f);
    for (uint32_t i = 0u; i < D; ++i) {
        q_h[i] *= q_inv;
        k_h[i] *= k_inv;
    }

    // 2. Lower-bounded safe gate: alpha[k] = exp(-5.0 * sigmoid(exp_A * (f[k] + dt_bias[k]))), beta = sigmoid(b)
    float alpha[D];
    for (uint32_t i = 0u; i < D; ++i) {
        const float lg = -5.0f * ds_math::fast_sigmoid(exp_A * (f_h[i] + dt_bias_h[i]));
        alpha[i] = ds_math::fast_exp(lg);
    }
    const float beta = ds_math::fast_sigmoid(b_logit);

    // 3. Pass 1: S[k, v] *= alpha[k], v_hat[v] = sum_k k[k] * S[k, v]
    float v_hat[D];
    for (uint32_t v = 0u; v < D; ++v) v_hat[v] = 0.0f;
    for (uint32_t k = 0u; k < D; ++k) {
        const float ak = alpha[k];
        const float kk = k_h[k];
        float *Sk = S + k * D;
        for (uint32_t v = 0u; v < D; ++v) {
            const float sv = Sk[v] * ak;
            Sk[v] = sv;
            v_hat[v] += kk * sv;
        }
    }

    // 4. Pass 2: delta[v] = v[v] - v_hat[v]; S[k, v] += (beta * k[k]) * delta[v]; o[v] = sum_k q[k] * S[k, v]
    float delta[D];
    float o_h[D];
    for (uint32_t v = 0u; v < D; ++v) {
        delta[v] = v_h[v] - v_hat[v];
        o_h[v] = 0.0f;
    }
    for (uint32_t k = 0u; k < D; ++k) {
        const float bk = beta * k_h[k];
        const float qk = q_h[k];
        float *Sk = S + k * D;
        for (uint32_t v = 0u; v < D; ++v) {
            const float sv = Sk[v] + bk * delta[v];
            Sk[v] = sv;
            o_h[v] += qk * sv;
        }
    }

    // 5. FusedRMSNormGated(o_h, g_out_h, activation='sigmoid', eps=1e-6) -> BF16
    float o_sq = 0.0f;
    for (uint32_t v = 0u; v < D; ++v) o_sq += o_h[v] * o_h[v];
    const float o_inv = ds_math::fast_rsqrt(o_sq * (1.0f / float(D)) + 1.0e-6f);
    for (uint32_t v = 0u; v < D; ++v) {
        const float norm_v = o_h[v] * o_inv * o_norm_w[v];
        const float gated = norm_v * ds_math::fast_sigmoid(g_out_h[v]);
        out_bf16[v] = ds_math::f32_to_bf16(gated);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void ling_run_kda_layer(uint32_t layer_idx) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const volatile LingLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;

    // 1. Load residual x[4096] BF16 & input_layernorm[4096] FP32 -> h_norm[4096] BF16
    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], ling_x_dram_addr(), kKdaL1X, LING_FW_DIM * 2u);
        noc0_read_sync(c.dram_noc0[0], ld.input_norm_addr, LING_L1_SCRATCH_ADDR, LING_FW_DIM * 4u);
        ling_rmsnorm_bf16_o2((const uint16_t *)kKdaL1X, (const float *)LING_L1_SCRATCH_ADDR,
                             (uint16_t *)kKdaL1HNorm, LING_FW_DIM, 1.0e-6f);
        FENCE();
        noc0_mcast_all(kKdaL1HNorm, kKdaL1HNorm, LING_FW_DIM * 2u, false);
    }
    sync_chip();

    // 2. BFP8 projections q, k, v, f, g ([2048, 4096]/chip) -> lead Core 0 L1
    ling_mvmul_generic(ld.kda_q_addr, LING_FW_KDA_PROJ_CHIP, LING_FW_DIM, kKdaL1HNorm, kKdaL1Q, false, false, 0u);
    ling_mvmul_generic(ld.kda_k_addr, LING_FW_KDA_PROJ_CHIP, LING_FW_DIM, kKdaL1HNorm, kKdaL1K, false, false, 0u);
    ling_mvmul_generic(ld.kda_v_addr, LING_FW_KDA_PROJ_CHIP, LING_FW_DIM, kKdaL1HNorm, kKdaL1V, false, false, 0u);
    ling_mvmul_generic(ld.kda_f_addr, LING_FW_KDA_PROJ_CHIP, LING_FW_DIM, kKdaL1HNorm, kKdaL1F, false, false, 0u);
    ling_mvmul_generic(ld.kda_g_addr, LING_FW_KDA_PROJ_CHIP, LING_FW_DIM, kKdaL1HNorm, kKdaL1G, false, false, 0u);

    // 3. Load metadata & mcast projections.
    //    On 120-core silicon (nc >= 64): only mcast [q,k,v,f,g,meta] (58 KiB vs 208 KiB) and let
    //    each of the 16 head-lead cores read its own b_proj row + conv_w + conv_st in parallel!
    if (nc >= 64u) {
        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], ld.kda_meta_addr, kKdaL1Meta,
                           (LING_FW_KDA_HEADS_CHIP + LING_FW_KDA_PROJ_CHIP + LING_FW_KDA_HEAD_DIM) * 4u);
            FENCE();
            noc0_mcast_all(kKdaL1Q, kKdaL1Q, (kKdaL1Meta - kKdaL1Q) + 0x2400u, false);
        }
        sync_chip();
    } else {
        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], ld.kda_b_addr, LING_L1_SCRATCH_ADDR,
                           LING_FW_KDA_HEADS_CHIP * LING_FW_DIM * 2u);
            ling_bf16_matvec_o2((const uint16_t *)LING_L1_SCRATCH_ADDR, (const uint16_t *)kKdaL1HNorm,
                                (float *)kKdaL1B, LING_FW_KDA_HEADS_CHIP, LING_FW_DIM);
            noc0_read_sync(c.dram_noc0[0], ld.kda_meta_addr, kKdaL1Meta,
                           (LING_FW_KDA_HEADS_CHIP + LING_FW_KDA_PROJ_CHIP + LING_FW_KDA_HEAD_DIM) * 4u);
            noc0_read_sync(c.dram_noc0[0], ld.kda_conv_w_addr, kKdaL1ConvW, 3u * LING_FW_KDA_PROJ_CHIP * 4u * 4u);
            noc0_read_sync(c.dram_noc0[0], ld.kda_conv_st_addr, kKdaL1ConvSt, 3u * 3u * LING_FW_KDA_PROJ_CHIP * 2u);
            FENCE();
            noc0_mcast_all(kKdaL1Q, kKdaL1Q, 0x34000u, false); // [0x044000..0x078000)
        }
        sync_chip();
    }

    // 4. Parallel per-head ShortConv1d + KDA FP32 recurrence + FusedRMSNormGated.
    //    On 120-core silicon (nc >= 64): 64-core k-sharded recurrence (4 x 16 KiB slices per head x 16 heads)!
    const auto *exp_A = (const float *)kKdaL1Meta;
    const auto *dt_bias = exp_A + LING_FW_KDA_HEADS_CHIP;
    const auto *o_norm_w = dt_bias + LING_FW_KDA_PROJ_CHIP;
    const auto *b_logits = (const float *)kKdaL1B;

    if (nc >= 64u) {
        constexpr uint32_t kKdaPackAddr  = LING_L1_SCRATCH_ADDR + 0x10000u; // 2,064 B KdaHeadPack
        constexpr uint32_t kKdaVhatBase  = LING_L1_SCRATCH_ADDR + 0x12000u; // 4 * 512 B = 2 KiB
        constexpr uint32_t kKdaDeltaAddr = LING_L1_SCRATCH_ADDR + 0x13000u; // 512 B
        constexpr uint32_t kKdaOutPBase  = LING_L1_SCRATCH_ADDR + 0x14000u; // 4 * 512 B = 2 KiB

        // Phase 4a: 16 head-lead cores compute own b_proj row, read own conv_w/conv_st, run ShortConv1d,
        //           prep norms/alpha/beta, and push KdaHeadPack to 3 helpers!
        if (rank < LING_FW_KDA_HEADS_CHIP) {
            const uint32_t h = rank;
            const uint32_t h_off = h * LING_FW_KDA_HEAD_DIM;
            noc0_read_sync(c.dram_noc0[0], ld.kda_b_addr + h * (LING_FW_DIM * 2u), LING_L1_SCRATCH_ADDR,
                           LING_FW_DIM * 2u);
            float b_logit_h = 0.0f;
            ling_bf16_matvec_o2((const uint16_t *)LING_L1_SCRATCH_ADDR, (const uint16_t *)kKdaL1HNorm,
                                &b_logit_h, 1u, LING_FW_DIM);
            for (uint32_t kind = 0u; kind < 3u; ++kind) {
                const uint32_t cw_off = kind * LING_FW_KDA_PROJ_CHIP * 16u + h_off * 16u;
                noc0_read_sync(c.dram_noc0[0], ld.kda_conv_w_addr + cw_off, kKdaL1ConvW + cw_off,
                               LING_FW_KDA_HEAD_DIM * 16u);
                const uint32_t kbase = kind * 3u * LING_FW_KDA_PROJ_CHIP * 2u;
                for (uint32_t tap = 0u; tap < 3u; ++tap) {
                    const uint32_t st_off = kbase + tap * LING_FW_KDA_PROJ_CHIP * 2u + h_off * 2u;
                    noc0_read_sync(c.dram_noc0[0], ld.kda_conv_st_addr + st_off, kKdaL1ConvSt + st_off,
                                   LING_FW_KDA_HEAD_DIM * 2u);
                }
            }
            float q_conv[LING_FW_KDA_HEAD_DIM], k_conv[LING_FW_KDA_HEAD_DIM], v_conv[LING_FW_KDA_HEAD_DIM];
            auto *cw_q = (const float *)(kKdaL1ConvW + 0u * LING_FW_KDA_PROJ_CHIP * 16u) + h_off * 4u;
            auto *cw_k = (const float *)(kKdaL1ConvW + 1u * LING_FW_KDA_PROJ_CHIP * 16u) + h_off * 4u;
            auto *cw_v = (const float *)(kKdaL1ConvW + 2u * LING_FW_KDA_PROJ_CHIP * 16u) + h_off * 4u;
            auto *st_q0 = (uint16_t *)(kKdaL1ConvSt + 0u * 3u * LING_FW_KDA_PROJ_CHIP * 2u) + h_off;
            auto *st_k0 = (uint16_t *)(kKdaL1ConvSt + 1u * 3u * LING_FW_KDA_PROJ_CHIP * 2u) + h_off;
            auto *st_v0 = (uint16_t *)(kKdaL1ConvSt + 2u * 3u * LING_FW_KDA_PROJ_CHIP * 2u) + h_off;
            kda_short_conv_silu_head_o2((const float *)kKdaL1Q + h_off, cw_q,
                                        st_q0, st_q0 + LING_FW_KDA_PROJ_CHIP, st_q0 + 2u * LING_FW_KDA_PROJ_CHIP, q_conv);
            kda_short_conv_silu_head_o2((const float *)kKdaL1K + h_off, cw_k,
                                        st_k0, st_k0 + LING_FW_KDA_PROJ_CHIP, st_k0 + 2u * LING_FW_KDA_PROJ_CHIP, k_conv);
            kda_short_conv_silu_head_o2((const float *)kKdaL1V + h_off, cw_v,
                                        st_v0, st_v0 + LING_FW_KDA_PROJ_CHIP, st_v0 + 2u * LING_FW_KDA_PROJ_CHIP, v_conv);
            FENCE();
            for (uint32_t kind = 0u; kind < 3u; ++kind) {
                const uint32_t kbase = kind * 3u * LING_FW_KDA_PROJ_CHIP * 2u;
                for (uint32_t tap = 0u; tap < 3u; ++tap) {
                    const uint32_t off_b = kbase + tap * LING_FW_KDA_PROJ_CHIP * 2u + h_off * 2u;
                    noc0_write_sync(c.dram_noc0[0], ld.kda_conv_st_addr + off_b, kKdaL1ConvSt + off_b,
                                    LING_FW_KDA_HEAD_DIM * 2u);
                }
            }
            kda_prep_head_o2(q_conv, k_conv, v_conv, (const float *)kKdaL1F + h_off,
                             b_logit_h, exp_A[h], dt_bias + h_off, (KdaHeadPack *)kKdaPackAddr);
            FENCE();
            for (uint32_t g = 1u; g < 4u; ++g) {
                noc0_write_sync(c.all_coords[h + 16u * g], kKdaPackAddr, kKdaPackAddr, sizeof(KdaHeadPack));
            }
        }
        sync_chip();

        // Phase 4b: 64 cores read 16 KiB state slice S[g*32..(g+1)*32, 0..127] -> decay + partial v_hat_g[128]
        if (rank < 64u) {
            const uint32_t h = rank & 15u;
            const uint32_t g = rank >> 4u;
            const uint32_t k0 = g * 32u;
            const uint32_t st_ch = h & 7u;
            const uint32_t st_addr = ld.kda_state_addr + (h >> 3) * 65536u + g * 16384u;
            noc0_read_sync(c.dram_noc0[st_ch], st_addr, LING_L1_SCRATCH_ADDR, 16384u);
            const auto *hp = (const KdaHeadPack *)kKdaPackAddr;
            auto *vh_p = (float *)(kKdaVhatBase + g * 512u);
            kda_slice_pass1_o2((float *)LING_L1_SCRATCH_ADDR, hp->alpha + k0, hp->k_norm + k0, 32u, vh_p);
            FENCE();
            if (g > 0u) {
                noc0_write_sync(c.all_coords[h], kKdaVhatBase + g * 512u, kKdaVhatBase + g * 512u, 512u);
            }
        }
        sync_chip();

        // Phase 4c: 16 head-lead cores sum 4 v_hat partials -> delta[128] -> push to 3 helpers
        if (rank < LING_FW_KDA_HEADS_CHIP) {
            const uint32_t h = rank;
            const auto *hp = (const KdaHeadPack *)kKdaPackAddr;
            const auto *vp = (const float *)kKdaVhatBase;
            auto *dl = (float *)kKdaDeltaAddr;
            constexpr uint32_t D = LING_FW_KDA_HEAD_DIM;
            for (uint32_t v = 0u; v < D; ++v) {
                const float vh = (vp[0u * D + v] + vp[1u * D + v]) + (vp[2u * D + v] + vp[3u * D + v]);
                dl[v] = hp->v_conv[v] - vh;
            }
            FENCE();
            for (uint32_t g = 1u; g < 4u; ++g) {
                noc0_write_sync(c.all_coords[h + 16u * g], kKdaDeltaAddr, kKdaDeltaAddr, 512u);
            }
        }
        sync_chip();

        // Phase 4d: 64 cores update 16 KiB state slice -> write back to DRAM + compute partial o_g[128]
        if (rank < 64u) {
            const uint32_t h = rank & 15u;
            const uint32_t g = rank >> 4u;
            const uint32_t k0 = g * 32u;
            const uint32_t st_ch = h & 7u;
            const uint32_t st_addr = ld.kda_state_addr + (h >> 3) * 65536u + g * 16384u;
            const auto *hp = (const KdaHeadPack *)kKdaPackAddr;
            auto *op = (float *)(kKdaOutPBase + g * 512u);
            kda_slice_pass2_o2((float *)LING_L1_SCRATCH_ADDR, hp->k_norm + k0, hp->q_norm + k0,
                               (const float *)kKdaDeltaAddr, hp->beta, 32u, op);
            FENCE();
            noc0_write_sync(c.dram_noc0[st_ch], st_addr, LING_L1_SCRATCH_ADDR, 16384u);
            if (g > 0u) {
                noc0_write_sync(c.all_coords[h], kKdaOutPBase + g * 512u, kKdaOutPBase + g * 512u, 512u);
            }
        }
        sync_chip();

        // Phase 4e: 16 head-lead cores sum o partials -> FusedRMSNormGated -> send 256 B to Core 0
        if (rank < LING_FW_KDA_HEADS_CHIP) {
            const uint32_t h = rank;
            const uint32_t h_off = h * LING_FW_KDA_HEAD_DIM;
            auto *out_h = (uint16_t *)(kKdaL1OutBf + h_off * 2u);
            kda_sum4_norm_gate_o2((const float *)kKdaOutPBase, (const float *)kKdaL1G + h_off, o_norm_w, out_h);
            FENCE();
            if (rank > 0u) {
                noc0_write_sync(c.lead_coord, kKdaL1OutBf + h_off * 2u, kKdaL1OutBf + h_off * 2u,
                                LING_FW_KDA_HEAD_DIM * 2u);
            }
        }
        sync_chip();
    } else {
        for (uint32_t h = rank; h < LING_FW_KDA_HEADS_CHIP; h += nc) {
            const uint32_t h_off = h * LING_FW_KDA_HEAD_DIM;
            float q_conv[LING_FW_KDA_HEAD_DIM];
            float k_conv[LING_FW_KDA_HEAD_DIM];
            float v_conv[LING_FW_KDA_HEAD_DIM];

            auto *cw_q = (const float *)(kKdaL1ConvW + 0u * LING_FW_KDA_PROJ_CHIP * 16u) + h_off * 4u;
            auto *cw_k = (const float *)(kKdaL1ConvW + 1u * LING_FW_KDA_PROJ_CHIP * 16u) + h_off * 4u;
            auto *cw_v = (const float *)(kKdaL1ConvW + 2u * LING_FW_KDA_PROJ_CHIP * 16u) + h_off * 4u;

            auto *st_q0 = (uint16_t *)(kKdaL1ConvSt + 0u * 3u * LING_FW_KDA_PROJ_CHIP * 2u) + h_off;
            auto *st_q1 = st_q0 + LING_FW_KDA_PROJ_CHIP;
            auto *st_q2 = st_q1 + LING_FW_KDA_PROJ_CHIP;
            auto *st_k0 = (uint16_t *)(kKdaL1ConvSt + 1u * 3u * LING_FW_KDA_PROJ_CHIP * 2u) + h_off;
            auto *st_k1 = st_k0 + LING_FW_KDA_PROJ_CHIP;
            auto *st_k2 = st_k1 + LING_FW_KDA_PROJ_CHIP;
            auto *st_v0 = (uint16_t *)(kKdaL1ConvSt + 2u * 3u * LING_FW_KDA_PROJ_CHIP * 2u) + h_off;
            auto *st_v1 = st_v0 + LING_FW_KDA_PROJ_CHIP;
            auto *st_v2 = st_v1 + LING_FW_KDA_PROJ_CHIP;

            kda_short_conv_silu_head_o2((const float *)kKdaL1Q + h_off, cw_q, st_q0, st_q1, st_q2, q_conv);
            kda_short_conv_silu_head_o2((const float *)kKdaL1K + h_off, cw_k, st_k0, st_k1, st_k2, k_conv);
            kda_short_conv_silu_head_o2((const float *)kKdaL1V + h_off, cw_v, st_v0, st_v1, st_v2, v_conv);

            FENCE();
            for (uint32_t kind = 0u; kind < 3u; ++kind) {
                const uint32_t kbase = kind * 3u * LING_FW_KDA_PROJ_CHIP * 2u;
                for (uint32_t tap = 0u; tap < 3u; ++tap) {
                    const uint32_t off_b = kbase + tap * LING_FW_KDA_PROJ_CHIP * 2u + h_off * 2u;
                    noc0_write_sync(c.dram_noc0[0], ld.kda_conv_st_addr + off_b, kKdaL1ConvSt + off_b,
                                    LING_FW_KDA_HEAD_DIM * 2u);
                }
            }

            const uint32_t st_ch = h & 7u;
            const uint32_t st_addr = ld.kda_state_addr + (h >> 3) * 65536u;
            noc0_read_sync(c.dram_noc0[st_ch], st_addr, LING_L1_SCRATCH_ADDR, 65536u);

            auto *out_h = (uint16_t *)(kKdaL1OutBf + h_off * 2u);
            kda_head_recurrence_o2((float *)LING_L1_SCRATCH_ADDR, q_conv, k_conv, v_conv,
                                   (const float *)kKdaL1F + h_off, (const float *)kKdaL1G + h_off,
                                   b_logits[h], exp_A[h], dt_bias + h_off, o_norm_w, out_h);
            FENCE();

            noc0_write_sync(c.dram_noc0[st_ch], st_addr, LING_L1_SCRATCH_ADDR, 65536u);
            if (rank > 0u) {
                noc0_write_sync(c.lead_coord, kKdaL1OutBf + h_off * 2u, kKdaL1OutBf + h_off * 2u,
                                LING_FW_KDA_HEAD_DIM * 2u);
            }
        }
        sync_chip();
    }

    // 5. o_proj [4096, 2048]/chip BFP8 -> optional 4-chip ERISC1 AR -> residual add into x_dram_addr!
    ling_mvmul_generic(ld.kda_o_addr, LING_FW_DIM, LING_FW_KDA_PROJ_CHIP, kKdaL1OutBf, LING_L1_SCRATCH_ADDR,
                       c.num_chips > 1u, true, 0u);
    if (rank == 0u) {
        ling_add_residual_bf16_o2((uint16_t *)kKdaL1X, (const float *)LING_L1_SCRATCH_ADDR, LING_FW_DIM);
        FENCE();
        noc0_write_sync(c.dram_noc0[0], ling_x_dram_addr(), kKdaL1X, LING_FW_DIM * 2u);
    }
    sync_chip();
}

} // namespace
