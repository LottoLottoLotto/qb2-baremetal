// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared 5-RISC (BRISC=0, NCRISC=1, TRISC0=2, TRISC1=3, TRISC2=4) local-L1 compute kernels
// for Ling-3.3-flash KDA state recurrence, CSA w_kc/w_vc projections, CSA streaming online
// softmax, and CSA 4:1 sparse indexer block scoring.
// Included by BOTH brisc_ling_dec.cpp and worker_ling_dec.cpp so all 5 RISCs execute identical
// IEEE-754 operations with zero hardware fdiv/fsqrt and zero NOC writes from workers.
#pragma once

#include <stdint.h>

#include "ling_fw_common.h"

namespace ling_5r {

// 4-RISC column-disjoint KDA Pass 1 (r_id in 0..3 owns v in [r_id*32 .. (r_id+1)*32)):
//   S[k, v] *= alpha[k];  v_hat[v] = sum_k k_norm[k] * S[k, v]
// Exact 0-ULP match to single-RISC execution!
[[gnu::noinline, gnu::optimize("O2")]] static void kda_pass1_cols_o2(
    float *__restrict__ S_slice, const float *__restrict__ alpha_slice, const float *__restrict__ k_slice,
    uint32_t k_rows, float *__restrict__ v_hat_part, uint32_t r_id) {
    if (r_id >= 4u) return;
    constexpr uint32_t D = LING_FW_KDA_HEAD_DIM;
    const uint32_t v0 = r_id * 32u;
    const uint32_t v1 = v0 + 32u;
    for (uint32_t v = v0; v < v1; ++v) v_hat_part[v] = 0.0f;
    for (uint32_t k = 0u; k < k_rows; ++k) {
        const float ak = alpha_slice[k];
        const float kk = k_slice[k];
        float *Sk = S_slice + k * D;
        for (uint32_t v = v0; v < v1; ++v) {
            const float sv = Sk[v] * ak;
            Sk[v] = sv;
            v_hat_part[v] += kk * sv;
        }
    }
}

// 4-RISC column-disjoint KDA Pass 2 (r_id in 0..3 owns v in [r_id*32 .. (r_id+1)*32)):
//   S[k, v] += (beta * k_norm[k]) * delta[v];  o[v] = sum_k q_norm[k] * S[k, v]
// Exact 0-ULP match to single-RISC execution!
[[gnu::noinline, gnu::optimize("O2")]] static void kda_pass2_cols_o2(
    float *__restrict__ S_slice, const float *__restrict__ k_slice, const float *__restrict__ q_slice,
    const float *__restrict__ delta, float beta, uint32_t k_rows, float *__restrict__ o_part, uint32_t r_id) {
    if (r_id >= 4u) return;
    constexpr uint32_t D = LING_FW_KDA_HEAD_DIM;
    const uint32_t v0 = r_id * 32u;
    const uint32_t v1 = v0 + 32u;
    for (uint32_t v = v0; v < v1; ++v) o_part[v] = 0.0f;
    for (uint32_t k = 0u; k < k_rows; ++k) {
        const float bk = beta * k_slice[k];
        const float qk = q_slice[k];
        float *Sk = S_slice + k * D;
        for (uint32_t v = v0; v < v1; ++v) {
            const float sv = Sk[v] + bk * delta[v];
            Sk[v] = sv;
            o_part[v] += qk * sv;
        }
    }
}

// 4-RISC output-column-disjoint paired-BF16 Q absorption (r_id in 0..3 owns r in [r_id*128 .. (r_id+1)*128)):
//   q_abs_part[t][r] = sum_{d=0..d_rows-1} q_slice[t][d] * bf16(w_kc_slice[d, r])
// Exact 0-ULP match to single-RISC execution!
[[gnu::noinline, gnu::optimize("O2")]] static void csa_absorb_q_cols_o2(
    const float *__restrict__ q_base, uint32_t q_stride_f, const uint16_t *__restrict__ w_kc_slice,
    uint32_t d_rows, float *__restrict__ out_base, uint32_t out_stride_f, uint32_t m_rows, uint32_t r_id) {
    if (r_id >= 4u) return;
    constexpr uint32_t kHi = 0xFFFF0000u;
    const uint32_t r0 = r_id * 128u;
    const uint32_t i0 = r0 >> 1u;
    const uint32_t i1 = i0 + 64u;
    for (uint32_t t = 0u; t < m_rows; ++t) {
        const float *q_slice = q_base + t * q_stride_f;
        float *q_abs_part = out_base + t * out_stride_f;
        for (uint32_t r = r0; r < r0 + 128u; ++r) q_abs_part[r] = 0.0f;
        for (uint32_t d = 0u; d < d_rows; ++d) {
            const float qd = q_slice[d];
            const auto *w32 = (const uint32_t *)(w_kc_slice + d * LING_FW_KV_LORA);
            for (uint32_t i = i0; i < i1; i += 2u) {
                const uint32_t w0 = w32[i + 0u];
                const uint32_t w1 = w32[i + 1u];
                const uint32_t r = i << 1u;
                q_abs_part[r + 0u] += qd * ds_math::u2f(w0 << 16);
                q_abs_part[r + 1u] += qd * ds_math::u2f(w0 & kHi);
                q_abs_part[r + 2u] += qd * ds_math::u2f(w1 << 16);
                q_abs_part[r + 3u] += qd * ds_math::u2f(w1 & kHi);
            }
        }
    }
}

// 4-RISC output-column-disjoint paired-BF16 V projection (r_id in 0..3 owns d in [r_id*32 .. (r_id+1)*32)):
//   out_part[t][d] = sum_{r=0..r_rows-1} ctx_slice[t][r] * bf16(w_vc_slice[r, d])
// Exact 0-ULP match to single-RISC execution!
[[gnu::noinline, gnu::optimize("O2")]] static void csa_project_v_cols_o2(
    const float *__restrict__ ctx_base, uint32_t ctx_stride_f, const uint16_t *__restrict__ w_vc_slice,
    uint32_t r_rows, float *__restrict__ out_base, uint32_t out_stride_f, uint32_t m_rows, uint32_t r_id) {
    if (r_id >= 4u) return;
    constexpr uint32_t kHi = 0xFFFF0000u;
    const uint32_t d0 = r_id * 32u;
    const uint32_t i0 = d0 >> 1u;
    const uint32_t i1 = i0 + 16u;
    for (uint32_t t = 0u; t < m_rows; ++t) {
        const float *ctx_slice = ctx_base + t * ctx_stride_f;
        float *out_part = out_base + t * out_stride_f;
        for (uint32_t d = d0; d < d0 + 32u; ++d) out_part[d] = 0.0f;
        for (uint32_t r = 0u; r < r_rows; ++r) {
            const float cr = ctx_slice[r];
            const auto *w32 = (const uint32_t *)(w_vc_slice + r * LING_FW_QK_NOPE);
            for (uint32_t i = i0; i < i1; i += 2u) {
                const uint32_t w0 = w32[i + 0u];
                const uint32_t w1 = w32[i + 1u];
                const uint32_t d = i << 1u;
                out_part[d + 0u] += cr * ds_math::u2f(w0 << 16);
                out_part[d + 1u] += cr * ds_math::u2f(w0 & kHi);
                out_part[d + 2u] += cr * ds_math::u2f(w1 << 16);
                out_part[d + 3u] += cr * ds_math::u2f(w1 & kHi);
            }
        }
    }
}

// Paired-BF16 inner online-softmax kernel over `sub` KV rows in local L1 (16B aligned).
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

// 5-RISC streaming online softmax worker/BRISC slice (r_id in 0..4).
// Workers wait on wmb().w_ready as BRISC streams 6-row KV bursts into `kv_l1_base`.
[[gnu::noinline, gnu::optimize("Os")]] static void csa_attn_5r_slice(
    const volatile Ling5RiscTaskDesc &d, volatile LingWorkerMailbox &m, uint32_t r_id) {
    const uint32_t W = d.n0;
    const uint32_t sub_c = d.n1;
    const uint32_t s_beg = (r_id * sub_c < W) ? (r_id * sub_c) : W;
    const uint32_t s_end = (s_beg + sub_c < W) ? (s_beg + sub_c) : W;
    if (s_beg >= s_end) return;

    const auto *q_abs = (const float *)d.p0;
    const auto *q_rot = (const float *)d.p1;
    const auto *kv_base = (const uint16_t *)d.p2;
    auto *part = (LingCsaPartial *)(d.p3 + r_id * uint32_t(sizeof(LingCsaPartial)));
    float m_max = part->m_max;
    float l_sum = part->l_sum;
    float *ctx = part->ctx;

    uint32_t cur = s_beg;
    while (cur < s_end) {
        if (r_id > 0u) {
            uint32_t rdy = 0u;
            for (;;) {
                FENCE();
                rdy = m.w_ready;
                if (rdy > cur) break;
            }
            const uint32_t step_end = (rdy < s_end) ? rdy : s_end;
            csa_online_softmax_batch_o2(q_abs, q_rot, kv_base + cur * LING_FW_CSA_KV_DIM, step_end - cur,
                                        m_max, l_sum, ctx);
            cur = step_end;
        } else {
            csa_online_softmax_batch_o2(q_abs, q_rot, kv_base + cur * LING_FW_CSA_KV_DIM, s_end - cur,
                                        m_max, l_sum, ctx);
            cur = s_end;
        }
    }
    part->m_max = m_max;
    part->l_sum = l_sum;
}

// 5-RISC CSA 4:1 Indexer multi-token block scorer (exact 0-ULP match to single-RISC!).
// `k_blks_bf16` holds `n_blks` contiguous 128-dim BF16 block keys in L1.
// `r_id` in 0..4 scores contiguous block slice `[sb .. se)` across all `m_rows` active tokens `t`.
[[gnu::noinline, gnu::optimize("O2")]] static void csa_idx_score_5r_o2(
    const uint16_t *__restrict__ k_blks_bf16, uint32_t n_blks, const float *__restrict__ qi_all,
    const float *__restrict__ wp_all, uint32_t m_rows, uint32_t active_mask, float *__restrict__ out_scores,
    uint32_t out_stride_f, uint32_t r_id) {
    const uint32_t sub_c = (n_blks + 4u) / 5u;
    const uint32_t sb = (r_id * sub_c < n_blks) ? (r_id * sub_c) : n_blks;
    const uint32_t se = (sb + sub_c < n_blks) ? (sb + sub_c) : n_blks;
    if (sb >= se) return;
    constexpr uint32_t kHi = 0xFFFF0000u;
    for (uint32_t bi = sb; bi < se; ++bi) {
        float kf[LING_FW_IDX_DIM];
        const auto *k32 = (const uint32_t *)(k_blks_bf16 + bi * LING_FW_IDX_DIM);
        for (uint32_t i = 0u; i < (LING_FW_IDX_DIM >> 1u); ++i) {
            const uint32_t w = k32[i];
            kf[i * 2u + 0u] = ds_math::u2f(w << 16);
            kf[i * 2u + 1u] = ds_math::u2f(w & kHi);
        }
        for (uint32_t t = 0u; t < m_rows; ++t) {
            if ((active_mask & (1u << t)) == 0u) continue;
            const float *qi = qi_all + t * (LING_FW_IDX_HEADS * LING_FW_IDX_DIM);
            const float *wp = wp_all + t * LING_FW_IDX_HEADS;
            float total = 0.0f;
            for (uint32_t h = 0u; h < LING_FW_IDX_HEADS; ++h) {
                const float *qh = qi + h * LING_FW_IDX_DIM;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                for (uint32_t d = 0u; d < LING_FW_IDX_DIM; d += 4u) {
                    d0 += qh[d + 0u] * kf[d + 0u];
                    d1 += qh[d + 1u] * kf[d + 1u];
                    d2 += qh[d + 2u] * kf[d + 2u];
                    d3 += qh[d + 3u] * kf[d + 3u];
                }
                const float dot = (d0 + d1) + (d2 + d3);
                if (dot > 0.0f) total += dot * wp[h];
            }
            out_scores[t * out_stride_f + bi] = total;
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_worker_task(
    uint32_t cmd, const volatile Ling5RiscTaskDesc &d, volatile LingWorkerMailbox &m, uint32_t r_id) {
    if (cmd == LING_WCMD_KDA_PASS1) {
        kda_pass1_cols_o2((float *)d.p0, (const float *)d.p1, (const float *)d.p2, d.n0, (float *)d.p3, r_id);
    } else if (cmd == LING_WCMD_KDA_PASS2) {
        float beta = 0.0f;
        const uint32_t bb = d.f0_bits;
        __builtin_memcpy(&beta, &bb, 4u);
        kda_pass2_cols_o2((float *)d.p0, (const float *)d.p1, (const float *)d.p2, (const float *)d.p3,
                          beta, d.n0, (float *)d.p4, r_id);
    } else if (cmd == LING_WCMD_CSA_WKC) {
        csa_absorb_q_cols_o2((const float *)d.p0, d.n1, (const uint16_t *)d.p1, d.n0,
                             (float *)d.p2, d.n2, d.n3, r_id);
    } else if (cmd == LING_WCMD_CSA_WVC) {
        csa_project_v_cols_o2((const float *)d.p0, d.n1, (const uint16_t *)d.p1, d.n0,
                              (float *)d.p2, d.n2, d.n3, r_id);
    } else if (cmd == LING_WCMD_CSA_ATTN) {
        csa_attn_5r_slice(d, m, r_id);
    } else if (cmd == LING_WCMD_CSA_IDX) {
        csa_idx_score_5r_o2((const uint16_t *)d.p0, d.n0, (const float *)d.p1, (const float *)d.p2,
                            d.n1, d.n2, (float *)d.p3, d.n3, r_id);
    }
}

} // namespace ling_5r
