// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stage-5B Multi-Row (m_rows = 1..6) Batched Helpers & 40-Layer Main-Model Speculative Verify
// (included by brisc_ds_dec.cpp before ds_dspark_brisc.h).
//
// Shared by BOTH DS_OP_STEP_DECODE_40L (m_rows = 2..6) AND DS_OP_STEP_DSPARK (m_rows = 5):
//   - dspark_tile_x_to_l1 / dspark_mvmul_core / dspark_mvmul_generic (B1/B8 BFP8/BFP4 MVMUL)
//   - run_hc_mixes_and_norm_multi (reads fn[24, 20480] ONCE from GDDR6 for all m_rows rows!)
//   - apply_hc_post_multi (parallel 80-core Sinkhorn residual update for all m_rows rows!)
//   - run_mxfp4_batch_multi (batched up to 6 unique MXFP4 experts across all m_rows rows!)
//   - run_decode_layers_multi (full 40L causal MLA + Far-KV + Engram + deduplicated MoE + 129K LM head)
#pragma once

namespace {

constexpr uint32_t kDspScrXStreams = 0x000000u; // ch = r (0..5): 40,960 B (4 x 5120 BF16)
constexpr uint32_t kDspScrFfnAcc   = 0x010000u; // ch = r (0..5): 20,480 B (5120 FP32)
constexpr uint32_t kDspScrOutCol   = 0x020000u; // ch = r (0..5): 10,240 B (5120 BF16)
constexpr uint32_t kDspScrHNorm    = 0x030000u; // ch = r (0..5): 10,240 B (5120 BF16)
constexpr uint32_t kDspScrQAll     = 0x040000u; // ch = (r*16+h)&7, off = ((r*16+h)>>3)*2048 B
constexpr uint32_t kDspScrOAll     = 0x050000u; // ch = r (0..5): 16,384 B (16 x 512 BF16)
constexpr uint32_t kDspScrRemAcc   = 0x060000u; // ch = r (0..5): 20,480 B (5120 FP32)
constexpr uint32_t kDspXUntiledL1       = DS_L1_Y_ADDR + 0x40000u; // 96 KiB untiled staging (0x0A8000..0x0C0000, disjoint from X_ACT/NORM/ATTN_META!)
constexpr uint32_t kDspL1FfnChunkAcc    = DS_L1_Y_ADDR + 0x00000u; // 6 KiB per-core [m_rows][256] FP32 FFN accumulator on cores 0..19 (0x068000..0x069800)
constexpr uint32_t kDspHNormTiledSave   = DS_L1_Y_ADDR + 0x08000u; // 80 KiB saved tiled h_norm[m_rows, 5120] across MXFP4 batches (0x070000..0x084000)
constexpr uint32_t kDspHNormUntiledSave = DS_L1_Y_ADDR + 0x1C000u; // 60 KiB saved untiled h_norm[m_rows, 5120] for B1 single-row MXFP4 fast path (0x084000..0x093000)

[[gnu::noinline, gnu::optimize("O2")]] static void dspark_tile_x_strided_to_l1(const uint16_t *src_rm,
                                                                                uint32_t row_stride_bf16,
                                                                                uint32_t m_rows, uint32_t k_in,
                                                                                uint32_t dst_l1) {
    if (m_rows <= 1u) {
        memcpy((void *)dst_l1, (const void *)src_rm, k_in * 2u);
        FENCE();
        return;
    }
    const uint32_t k_tiles = k_in >> 4;
    auto *dst = (uint16_t *)dst_l1;
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        const uint32_t k0 = kt << 4;
        for (uint32_t r = 0u; r < 8u; ++r) {
            auto *row_d = (uint32_t *)(dst + (kt * 8u + r) * 16u);
            if (r < m_rows) {
                const auto *sr = (const uint32_t *)(src_rm + r * row_stride_bf16 + k0);
                for (uint32_t kc = 0u; kc < 8u; ++kc) {
                    row_d[kc] = sr[kc];
                }
            } else {
                for (uint32_t kc = 0u; kc < 8u; ++kc) {
                    row_d[kc] = 0u;
                }
            }
        }
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("O2")]] static void dspark_tile_x_to_l1(const uint16_t *src_rm, uint32_t m_rows,
                                                                        uint32_t k_in, uint32_t dst_l1) {
    dspark_tile_x_strided_to_l1(src_rm, k_in, m_rows, k_in, dst_l1);
}

// Stage-9D: Collective 16-core parallel X-tiling (16x faster than Lead Core 0 serial tiling for m_rows > 1).
// When `already_mcast` is false, Lead Core 0 multicasts `m_rows * row_stride_bf16 * 2` bytes from `src_lead_l1`
// to all cores first; when `already_mcast` is true, all cores already hold `src_lead_l1` in local L1.
// On exit, ALL cores hold the tiled [k_in/16][8][16] BF16 activation at `dst_l1`.
[[gnu::noinline, gnu::optimize("Os")]] static void dspark_tile_x_strided_parallel(uint32_t src_lead_l1,
                                                                                   uint32_t row_stride_bf16,
                                                                                   uint32_t m_rows, uint32_t k_in,
                                                                                   uint32_t dst_l1,
                                                                                   bool already_mcast = false) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t k_tiles = k_in >> 4;
    if (m_rows <= 1u || nc < 16u || (k_tiles & 15u) != 0u) {
        if (rank == 0u) {
            dspark_tile_x_strided_to_l1((const uint16_t *)src_lead_l1, row_stride_bf16, m_rows, k_in, dst_l1);
            const uint32_t bcast_bytes = (m_rows <= 1u) ? (k_in * 2u) : (k_in * 16u);
            noc0_mcast_all(dst_l1, dst_l1, bcast_bytes, false);
        }
        sync_chip();
        return;
    }

    if (!already_mcast) {
        if (rank == 0u) {
            noc0_mcast_all(src_lead_l1, src_lead_l1, m_rows * row_stride_bf16 * 2u, false);
        }
        sync_chip();
    }

    const uint32_t kt_per = k_tiles >> 4;
    if (rank < 16u) {
        const uint32_t kt_base = rank * kt_per;
        const uint32_t slice_dst = dst_l1 + kt_base * 256u;
        dspark_tile_x_strided_to_l1((const uint16_t *)src_lead_l1 + (kt_base << 4), row_stride_bf16, m_rows,
                                    kt_per << 4, slice_dst);
        if (rank > 0u) {
            if ((rank & 1u) == 0u) {
                noc0_write_sync(c.lead_coord, slice_dst, slice_dst, kt_per * 256u);
            } else {
                noc1_write_sync(c.lead_noc1_coord, slice_dst, slice_dst, kt_per * 256u, rank & 3u);
            }
        }
    }
    sync_chip();

    if (rank == 0u) {
        noc0_mcast_all(dst_l1, dst_l1, k_in * 16u, false);
    }
    sync_chip();
}

[[gnu::noinline, gnu::optimize("O2")]] static void wo_a_strip_to_bf16_row_o2(const float *g0_sm, const float *g1_sm,
                                                                              uint32_t row_idx, uint32_t m_rows,
                                                                              uint16_t *dst_2048) {
    auto *d32_0 = (uint32_t *)dst_2048;
    auto *d32_1 = (uint32_t *)(dst_2048 + 1024u);
    for (uint32_t st = 0u; st < 64u; ++st) {
        const float *s0 = g0_sm + (st * m_rows + row_idx) * 16u;
        const float *s1 = g1_sm + (st * m_rows + row_idx) * 16u;
        uint32_t *o0 = d32_0 + (st << 3);
        uint32_t *o1 = d32_1 + (st << 3);
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t a0 = ds_math::f32_to_bf16(s0[j * 2u + 0u]);
            const uint32_t b0 = ds_math::f32_to_bf16(s0[j * 2u + 1u]);
            const uint32_t a1 = ds_math::f32_to_bf16(s1[j * 2u + 0u]);
            const uint32_t b1 = ds_math::f32_to_bf16(s1[j * 2u + 1u]);
            o0[j] = a0 | (b0 << 16);
            o1[j] = a1 | (b1 << 16);
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static float engram_gate_row_o2(const uint16_t *xs, const float *ws,
                                                                        const float *ks_sm, uint32_t row_idx,
                                                                        uint32_t m_rows) {
    const auto *x32 = (const uint32_t *)xs;
    constexpr uint32_t kHiMask = 0xFFFF0000u;
    constexpr float kInvSqrtDim = 0.013975424859373686f; // 5120^-0.5
    float sq_x = 0.0f;
    float sq_k = 0.0f;
    float dot = 0.0f;
    for (uint32_t st = 0u; st < (DS_DIM >> 4); ++st) {
        const float *kst = ks_sm + (st * m_rows + row_idx) * 16u;
        const float *wst = ws + (st << 4);
        const uint32_t *xst = x32 + (st << 3);
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t px = xst[j];
            const float x0 = ds_math::u2f(px << 16);
            const float x1 = ds_math::u2f(px & kHiMask);
            const float k0 = kst[j * 2u + 0u];
            const float k1 = kst[j * 2u + 1u];
            sq_x += x0 * x0 + x1 * x1;
            sq_k += k0 * k0 + k1 * k1;
            dot += x0 * wst[j * 2u + 0u] * k0 + x1 * wst[j * 2u + 1u] * k1;
        }
    }
    const float rstd_x = ds_math::fast_rsqrt(sq_x * (1.0f / float(DS_DIM)) + 1.0e-20f);
    const float rstd_k = ds_math::fast_rsqrt(sq_k * (1.0f / float(DS_DIM)) + 1.0e-20f);
    const float fit = dot * rstd_x * rstd_k * kInvSqrtDim;
    const float af = (fit >= 0.0f) ? fit : -fit;
    const float clamped = (af > 1.0e-6f) ? af : 1.0e-6f;
    const float sqf = ds_math::fast_sqrt(clamped);
    return ds_math::fast_sigmoid((fit >= 0.0f) ? sqf : -sqf);
}

[[gnu::noinline, gnu::optimize("O2")]] static void engram_add_val_row_o2(uint16_t *x_streams_4, const float *val_sm,
                                                                          const float gates[4], uint32_t row_idx,
                                                                          uint32_t m_rows) {
    auto *w0 = (uint32_t *)(x_streams_4 + 0u * DS_DIM);
    auto *w1 = (uint32_t *)(x_streams_4 + 1u * DS_DIM);
    auto *w2 = (uint32_t *)(x_streams_4 + 2u * DS_DIM);
    auto *w3 = (uint32_t *)(x_streams_4 + 3u * DS_DIM);
    constexpr uint32_t kHiMask = 0xFFFF0000u;
    const float g0 = gates[0], g1 = gates[1], g2 = gates[2], g3 = gates[3];
    for (uint32_t st = 0u; st < (DS_DIM >> 4); ++st) {
        const float *vst = val_sm + (st * m_rows + row_idx) * 16u;
        const uint32_t base = st << 3;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float va = vst[j * 2u + 0u];
            const float vb = vst[j * 2u + 1u];
            const uint32_t idx = base + j;
            const uint32_t p0 = w0[idx], p1 = w1[idx], p2 = w2[idx], p3 = w3[idx];
            w0[idx] = uint32_t(ds_math::f32_to_bf16(ds_math::u2f(p0 << 16) + g0 * va)) |
                      (uint32_t(ds_math::f32_to_bf16(ds_math::u2f(p0 & kHiMask) + g0 * vb)) << 16);
            w1[idx] = uint32_t(ds_math::f32_to_bf16(ds_math::u2f(p1 << 16) + g1 * va)) |
                      (uint32_t(ds_math::f32_to_bf16(ds_math::u2f(p1 & kHiMask) + g1 * vb)) << 16);
            w2[idx] = uint32_t(ds_math::f32_to_bf16(ds_math::u2f(p2 << 16) + g2 * va)) |
                      (uint32_t(ds_math::f32_to_bf16(ds_math::u2f(p2 & kHiMask) + g2 * vb)) << 16);
            w3[idx] = uint32_t(ds_math::f32_to_bf16(ds_math::u2f(p3 << 16) + g3 * va)) |
                      (uint32_t(ds_math::f32_to_bf16(ds_math::u2f(p3 & kHiMask) + g3 * vb)) << 16);
        }
    }
}

using VfyAttnChunkPartial = DsAttnChunkPartial;

static inline uint32_t attn_kick_ncrisc_half(const float *qh, const uint8_t *kv_swa_base, const uint8_t *kv_far_base,
                                             float *scores, uint32_t out_partial_l1_addr, uint32_t swa_r0,
                                             uint32_t swa_r1, uint32_t far_r0, uint32_t far_r1) {
    volatile DsAttnHalfDesc &ad = *(volatile DsAttnHalfDesc *)DS_L1_HC4_DESC_ADDR;
    ad.qh_l1_addr = uint32_t((uintptr_t)qh);
    ad.kv_swa_base_addr = uint32_t((uintptr_t)kv_swa_base);
    ad.kv_far_base_addr = uint32_t((uintptr_t)kv_far_base);
    ad.scores_l1_addr = uint32_t((uintptr_t)scores) + 0x0400u;
    ad.out_partial_l1_addr = out_partial_l1_addr;
    ad.swa_r0 = swa_r0;
    ad.swa_r1 = swa_r1;
    ad.far_r0 = far_r0;
    ad.far_r1 = far_r1;
    FENCE();
    volatile DsWorkerMailbox &m = wmb();
    const uint32_t seq = ++g_worker_seq;
    m.cmd = DS_WCMD_ATTN_HALF;
    FENCE();
    m.go = seq;
    FENCE();
    return seq;
}

static inline void attn_wait_ncrisc_half(uint32_t seq) {
    volatile DsWorkerMailbox &m = wmb();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) {
            FENCE();
        }
    }
    FENCE();
}

static inline uint32_t hc_kick_ncrisc_post_half(uint32_t s_base_addr, uint32_t s_row_stride, uint32_t s_stream_stride,
                                                uint32_t out_base_addr, uint32_t out_row_stride,
                                                uint32_t out_stream_stride, uint32_t y_base_addr,
                                                uint32_t y_row_b_start, uint32_t y_m_rows, uint32_t y_d0,
                                                uint32_t y_row_stride_floats, uint32_t hc_elems, bool y_strip_major,
                                                uint32_t n_rows, uint32_t params_l1_addr) {
    volatile DsHcPostHalfDesc &pd = *(volatile DsHcPostHalfDesc *)DS_L1_HC4_DESC_ADDR;
    pd.s_base_addr = s_base_addr;
    pd.s_row_stride = s_row_stride;
    pd.s_stream_stride = s_stream_stride;
    pd.out_base_addr = out_base_addr;
    pd.out_row_stride = out_row_stride;
    pd.out_stream_stride = out_stream_stride;
    pd.y_base_addr = y_base_addr;
    pd.y_row_b_start = y_row_b_start;
    pd.y_m_rows = y_m_rows;
    pd.y_d0 = y_d0;
    pd.y_row_stride_floats = y_row_stride_floats;
    pd.hc_elems = hc_elems;
    pd.y_strip_major = y_strip_major ? 1u : 0u;
    pd.n_rows = n_rows;
    pd.params_l1_addr = params_l1_addr;
    FENCE();
    volatile DsWorkerMailbox &m = wmb();
    const uint32_t seq = ++g_worker_seq;
    m.cmd = DS_WCMD_HC_POST_HALF;
    FENCE();
    m.go = seq;
    FENCE();
    return seq;
}

[[gnu::noinline, gnu::optimize("O2")]] static void attn_head_compute_o2(float *qh, const uint8_t *kv_swa_base,
                                                                         uint32_t n_swa, const uint8_t *kv_far_base,
                                                                         uint32_t n_far, float sink, const float *cs64,
                                                                         float *scores, float *oh, uint16_t *o_stg) {
    constexpr float kAttnScale = 0.04419417382415922f; // 512^-0.5
    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
        qh[d] = ds_math::bf16_to_f32(ds_math::f32_to_bf16(qh[d]));
    }
    apply_rope_64(qh + 448u, cs64, cs64 + 32u, false);

    const uint32_t n_kv = n_swa + n_far;
    if (n_kv >= 16u) {
        // Stage-6C: Dual-RISC parallel attention! BRISC computes [0, kmid), NCRISC computes [kmid, n_kv).
        constexpr uint32_t kNcPartialAddr = DS_L1_OUT_RING_ADDR + 0x3000u;
        const uint32_t kmid = n_kv >> 1;
        const uint32_t br_swa_b = (kmid < n_swa) ? kmid : n_swa;
        const uint32_t br_far_b = (kmid > n_swa) ? (kmid - n_swa) : 0u;
        const uint32_t nc_swa_a = br_swa_b;
        const uint32_t nc_swa_b = n_swa;
        const uint32_t nc_far_a = br_far_b;
        const uint32_t nc_far_b = n_far;

        const uint32_t seq = attn_kick_ncrisc_half(qh, kv_swa_base, kv_far_base, scores, kNcPartialAddr,
                                                   nc_swa_a, nc_swa_b, nc_far_a, nc_far_b);

        float lmax = sink;
        for (uint32_t j = 0u; j < br_swa_b; ++j) {
            const float sc = dot_bf16_512_o2(qh, (const uint16_t *)(kv_swa_base + j * 1024u)) * kAttnScale;
            scores[j] = sc;
            if (sc > lmax) lmax = sc;
        }
        for (uint32_t j = 0u; j < br_far_b; ++j) {
            const float sc = dot_bf16_512_o2(qh, (const uint16_t *)(kv_far_base + j * 1024u)) * kAttnScale;
            scores[br_swa_b + j] = sc;
            if (sc > lmax) lmax = sc;
        }

        float lsum = ds_math::fast_exp(sink - lmax);
        for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
            oh[d] = 0.0f;
        }
        for (uint32_t j = 0u; j < br_swa_b; ++j) {
            const float pk = ds_math::fast_exp(scores[j] - lmax);
            lsum += pk;
            axpy_bf16_512_o2(oh, pk, (const uint16_t *)(kv_swa_base + j * 1024u));
        }
        for (uint32_t j = 0u; j < br_far_b; ++j) {
            const float pk = ds_math::fast_exp(scores[br_swa_b + j] - lmax);
            lsum += pk;
            axpy_bf16_512_o2(oh, pk, (const uint16_t *)(kv_far_base + j * 1024u));
        }

        attn_wait_ncrisc_half(seq);
        const auto *nc_p = (const DsAttnChunkPartial *)kNcPartialAddr;
        const float gmax = (nc_p->lmax > lmax) ? nc_p->lmax : lmax;
        const float w_br = ds_math::fast_exp(lmax - gmax);
        const float w_nc = ds_math::fast_exp(nc_p->lmax - gmax);
        const float inv = ds_math::fast_rcp(w_br * lsum + w_nc * nc_p->lsum);
        const float s_br = w_br * inv;
        const float s_nc = w_nc * inv;
        for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
            oh[d] = s_br * oh[d] + s_nc * nc_p->o[d];
        }
    } else {
        float lmax = sink;
        for (uint32_t j = 0u; j < n_swa; ++j) {
            const float sc = dot_bf16_512_o2(qh, (const uint16_t *)(kv_swa_base + j * 1024u)) * kAttnScale;
            scores[j] = sc;
            if (sc > lmax) lmax = sc;
        }
        for (uint32_t j = 0u; j < n_far; ++j) {
            const float sc = dot_bf16_512_o2(qh, (const uint16_t *)(kv_far_base + j * 1024u)) * kAttnScale;
            scores[n_swa + j] = sc;
            if (sc > lmax) lmax = sc;
        }

        float lsum = ds_math::fast_exp(sink - lmax);
        for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
            oh[d] = 0.0f;
        }
        for (uint32_t j = 0u; j < n_swa; ++j) {
            const float pk = ds_math::fast_exp(scores[j] - lmax);
            lsum += pk;
            axpy_bf16_512_o2(oh, pk, (const uint16_t *)(kv_swa_base + j * 1024u));
        }
        for (uint32_t j = 0u; j < n_far; ++j) {
            const float pk = ds_math::fast_exp(scores[n_swa + j] - lmax);
            lsum += pk;
            axpy_bf16_512_o2(oh, pk, (const uint16_t *)(kv_far_base + j * 1024u));
        }
        const float inv = ds_math::fast_rcp(lsum);
        for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
            oh[d] *= inv;
        }
    }
    apply_rope_64(oh + 448u, cs64, cs64 + 32u, true);
    auto *o32 = (uint32_t *)o_stg;
    for (uint32_t d = 0u; d < DS_HEAD_DIM; d += 2u) {
        o32[d >> 1] = uint32_t(ds_math::f32_to_bf16(oh[d])) | (uint32_t(ds_math::f32_to_bf16(oh[d + 1u])) << 16);
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void attn_head_chunk_o2(
    float *qh, const uint8_t *kv_swa_base, uint32_t n_swa, const uint8_t *kv_far_base,
    uint32_t k0, uint32_t k1, bool has_sink, float sink, const float *cs64,
    float *scores, VfyAttnChunkPartial *part) {
    constexpr float kAttnScale = 0.04419417382415922f; // 512^-0.5
    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
        qh[d] = ds_math::bf16_to_f32(ds_math::f32_to_bf16(qh[d]));
    }
    apply_rope_64(qh + 448u, cs64, cs64 + 32u, false);

    const uint32_t nk_total = (k1 > k0) ? (k1 - k0) : 0u;
    if (nk_total >= 16u) {
        // Stage-6C: Dual-RISC Split-KV! BRISC computes [k0, kmid), NCRISC computes [kmid, k1).
        constexpr uint32_t kNcPartialAddr = DS_L1_OUT_RING_ADDR + 0x3000u;
        const uint32_t kmid = k0 + (nk_total >> 1);
        const uint32_t br_swa_a = (k0 < n_swa) ? k0 : n_swa;
        const uint32_t br_swa_b = (kmid < n_swa) ? kmid : n_swa;
        const uint32_t br_far_a = (k0 > n_swa) ? (k0 - n_swa) : 0u;
        const uint32_t br_far_b = (kmid > n_swa) ? (kmid - n_swa) : 0u;
        const uint32_t br_nk_swa = br_swa_b - br_swa_a;
        const uint32_t br_nk_far = br_far_b - br_far_a;

        const uint32_t nc_swa_a = (kmid < n_swa) ? kmid : n_swa;
        const uint32_t nc_swa_b = (k1 < n_swa) ? k1 : n_swa;
        const uint32_t nc_far_a = (kmid > n_swa) ? (kmid - n_swa) : 0u;
        const uint32_t nc_far_b = (k1 > n_swa) ? (k1 - n_swa) : 0u;

        const uint32_t seq = attn_kick_ncrisc_half(qh, kv_swa_base, kv_far_base, scores, kNcPartialAddr,
                                                   nc_swa_a, nc_swa_b, nc_far_a, nc_far_b);

        float lmax = has_sink ? sink : -1.0e30f;
        for (uint32_t j = 0u; j < br_nk_swa; ++j) {
            const float sc = dot_bf16_512_o2(qh, (const uint16_t *)(kv_swa_base + (br_swa_a + j) * 1024u)) * kAttnScale;
            scores[j] = sc;
            if (sc > lmax) lmax = sc;
        }
        for (uint32_t j = 0u; j < br_nk_far; ++j) {
            const float sc = dot_bf16_512_o2(qh, (const uint16_t *)(kv_far_base + (br_far_a + j) * 1024u)) * kAttnScale;
            scores[br_nk_swa + j] = sc;
            if (sc > lmax) lmax = sc;
        }

        float lsum = has_sink ? ds_math::fast_exp(sink - lmax) : 0.0f;
        for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
            part->o[d] = 0.0f;
        }
        for (uint32_t j = 0u; j < br_nk_swa; ++j) {
            const float pk = ds_math::fast_exp(scores[j] - lmax);
            lsum += pk;
            axpy_bf16_512_o2(part->o, pk, (const uint16_t *)(kv_swa_base + (br_swa_a + j) * 1024u));
        }
        for (uint32_t j = 0u; j < br_nk_far; ++j) {
            const float pk = ds_math::fast_exp(scores[br_nk_swa + j] - lmax);
            lsum += pk;
            axpy_bf16_512_o2(part->o, pk, (const uint16_t *)(kv_far_base + (br_far_a + j) * 1024u));
        }

        attn_wait_ncrisc_half(seq);
        const auto *nc_p = (const DsAttnChunkPartial *)kNcPartialAddr;
        const float gmax = (nc_p->lmax > lmax) ? nc_p->lmax : lmax;
        const float w_br = ds_math::fast_exp(lmax - gmax);
        const float w_nc = ds_math::fast_exp(nc_p->lmax - gmax);
        for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
            part->o[d] = w_br * part->o[d] + w_nc * nc_p->o[d];
        }
        part->lmax = gmax;
        part->lsum = w_br * lsum + w_nc * nc_p->lsum;
        part->valid = 1u;
        part->_pad = 0u;
        return;
    }

    const uint32_t swa_a = (k0 < n_swa) ? k0 : n_swa;
    const uint32_t swa_b = (k1 < n_swa) ? k1 : n_swa;
    const uint32_t far_a = (k0 > n_swa) ? (k0 - n_swa) : 0u;
    const uint32_t far_b = (k1 > n_swa) ? (k1 - n_swa) : 0u;
    const uint32_t nk_swa = swa_b - swa_a;
    const uint32_t nk_far = far_b - far_a;
    const uint32_t nk = nk_swa + nk_far;

    float lmax = has_sink ? sink : -1.0e30f;
    for (uint32_t j = 0u; j < nk_swa; ++j) {
        const float sc = dot_bf16_512_o2(qh, (const uint16_t *)(kv_swa_base + (swa_a + j) * 1024u)) * kAttnScale;
        scores[j] = sc;
        if (sc > lmax) lmax = sc;
    }
    for (uint32_t j = 0u; j < nk_far; ++j) {
        const float sc = dot_bf16_512_o2(qh, (const uint16_t *)(kv_far_base + (far_a + j) * 1024u)) * kAttnScale;
        scores[nk_swa + j] = sc;
        if (sc > lmax) lmax = sc;
    }

    float lsum = has_sink ? ds_math::fast_exp(sink - lmax) : 0.0f;
    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
        part->o[d] = 0.0f;
    }
    for (uint32_t j = 0u; j < nk_swa; ++j) {
        const float pk = ds_math::fast_exp(scores[j] - lmax);
        lsum += pk;
        axpy_bf16_512_o2(part->o, pk, (const uint16_t *)(kv_swa_base + (swa_a + j) * 1024u));
    }
    for (uint32_t j = 0u; j < nk_far; ++j) {
        const float pk = ds_math::fast_exp(scores[nk_swa + j] - lmax);
        lsum += pk;
        axpy_bf16_512_o2(part->o, pk, (const uint16_t *)(kv_far_base + (far_a + j) * 1024u));
    }
    part->lmax = lmax;
    part->lsum = lsum;
    part->valid = (nk > 0u || has_sink) ? 1u : 0u;
    part->_pad = 0u;
}

[[gnu::noinline, gnu::optimize("O2")]] static void attn_head_merge_o2(
    uint32_t parts_base_addr, uint32_t part_stride, uint32_t cph,
    const float *cs64, float *oh, uint16_t *o_stg) {
    const auto *p0 = (const VfyAttnChunkPartial *)(parts_base_addr + 0u * part_stride);
    const auto *p1 = (const VfyAttnChunkPartial *)(parts_base_addr + 1u * part_stride);
    const auto *p2 = (cph == 3u) ? (const VfyAttnChunkPartial *)(parts_base_addr + 2u * part_stride) : nullptr;

    float gmax = p0->lmax;
    if (p1->valid != 0u && p1->lmax > gmax) gmax = p1->lmax;
    if (p2 != nullptr && p2->valid != 0u && p2->lmax > gmax) gmax = p2->lmax;

    const float w0 = ds_math::fast_exp(p0->lmax - gmax);
    const float w1 = (p1->valid != 0u) ? ds_math::fast_exp(p1->lmax - gmax) : 0.0f;
    const float w2 = (p2 != nullptr && p2->valid != 0u) ? ds_math::fast_exp(p2->lmax - gmax) : 0.0f;
    const float tot = w0 * p0->lsum + w1 * p1->lsum + ((p2 != nullptr) ? (w2 * p2->lsum) : 0.0f);
    const float inv_tot = ds_math::fast_rcp(tot);
    const float s0 = w0 * inv_tot;
    const float s1 = w1 * inv_tot;
    const float s2 = w2 * inv_tot;

    if (p2 != nullptr) {
        for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
            oh[d] = s0 * p0->o[d] + s1 * p1->o[d] + s2 * p2->o[d];
        }
    } else {
        for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
            oh[d] = s0 * p0->o[d] + s1 * p1->o[d];
        }
    }
    apply_rope_64(oh + 448u, cs64, cs64 + 32u, true);
    auto *o32 = (uint32_t *)o_stg;
    for (uint32_t d = 0u; d < DS_HEAD_DIM; d += 2u) {
        o32[d >> 1] = uint32_t(ds_math::f32_to_bf16(oh[d])) | (uint32_t(ds_math::f32_to_bf16(oh[d + 1u])) << 16);
    }
}

// Hot -O2 helpers for Stage-5C (zero fdiv/fsqrt/fcvt.w.s-rtz, zero large stack buffers)
[[gnu::noinline, gnu::optimize("O2")]] static void pack_w2_rows_o2(float *dst, const float *out_ring,
                                                                   uint32_t m_rows) {
    for (uint32_t b = 0u; b < m_rows; ++b) {
        float *row_d = dst + b * 256u;
        for (uint32_t st = 0u; st < 16u; ++st) {
            const float *src = out_ring + st * 128u + b * 16u;
            float *d = row_d + st * 16u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                d[j] = src[j];
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void pack_w2_rows_add_o2(float *dst, const float *out_ring,
                                                                       uint32_t m_rows) {
    for (uint32_t b = 0u; b < m_rows; ++b) {
        float *row_d = dst + b * 256u;
        for (uint32_t st = 0u; st < 16u; ++st) {
            const float *src = out_ring + st * 128u + b * 16u;
            float *d = row_d + st * 16u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                d[j] += src[j];
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void add_f32_256_o2(float *dst, const float *src) {
    for (uint32_t i = 0u; i < 256u; ++i) {
        dst[i] += src[i];
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void accum_w2_chunk_o2(float *acc, const float *src_base,
                                                                     const int8_t *single_row_wave, uint32_t u_wave,
                                                                     uint32_t m_rows) {
    const uint32_t n = m_rows * 256u;
    for (uint32_t u = 0u; u < u_wave; ++u) {
        const float *s = src_base + u * 1536u; // 6,144 B = 1,536 floats
        const int8_t sr = single_row_wave[u];
        if (sr >= 0) {
            float *dst = acc + uint32_t(sr) * 256u;
            for (uint32_t i = 0u; i < 256u; ++i) {
                dst[i] += s[i];
            }
        } else {
            for (uint32_t i = 0u; i < n; ++i) {
                acc[i] += s[i];
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void mxfp4_swiglu_b1_o2(uint16_t *h_stg, const float *s1,
                                                                      const float *s3, float wb) {
    for (uint32_t r = 0u; r < 32u; ++r) {
        float gv = s1[r];
        float uv = s3[r];
        if (gv > 10.0f) gv = 10.0f;
        if (uv > 10.0f) uv = 10.0f;
        else if (uv < -10.0f) uv = -10.0f;
        h_stg[r] = ds_math::f32_to_bf16(ds_math::fast_silu(gv) * uv * wb);
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void mxfp4_swiglu_o2(uint16_t *h_stg, const float *out_ring,
                                                                   const float *weights_u, uint32_t m_rows) {
    for (uint32_t b = 0u; b < m_rows; ++b) {
        const float wb = weights_u[b];
        uint16_t *hb = h_stg + b * 32u;
        if (wb == 0.0f) {
            for (uint32_t r = 0u; r < 32u; ++r) hb[r] = 0u;
        } else {
            for (uint32_t st = 0u; st < 2u; ++st) {
                const float *s1 = out_ring + st * 128u + b * 16u;
                const float *s3 = out_ring + 256u + st * 128u + b * 16u;
                for (uint32_t r = 0u; r < 16u; ++r) {
                    float gv = s1[r];
                    float uv = s3[r];
                    if (gv > 10.0f) gv = 10.0f;
                    if (uv > 10.0f) uv = 10.0f;
                    else if (uv < -10.0f) uv = -10.0f;
                    hb[st * 16u + r] = ds_math::f32_to_bf16(ds_math::fast_silu(gv) * uv * wb);
                }
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void shared_swiglu_row_o2(const float *g_sm, const float *u_sm,
                                                                        uint32_t row_idx, uint32_t m_rows,
                                                                        uint16_t *h_sh, uint32_t n) {
    const uint32_t n_strips = n >> 4;
    for (uint32_t st = 0u; st < n_strips; ++st) {
        const float *g = g_sm + (st * m_rows + row_idx) * 16u;
        const float *u = u_sm + (st * m_rows + row_idx) * 16u;
        uint16_t *dst = h_sh + (st << 4);
        for (uint32_t i = 0u; i < 16u; ++i) {
            float gv = g[i];
            float uv = u[i];
            if (gv > 10.0f) gv = 10.0f;
            if (uv > 10.0f) uv = 10.0f;
            else if (uv < -10.0f) uv = -10.0f;
            dst[i] = ds_math::f32_to_bf16(ds_math::fast_silu(gv) * uv);
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void router_score_row_o2(const float *logits_sm, const float *bias,
                                                                       uint32_t row_idx, uint32_t m_rows,
                                                                       uint32_t n_exp, uint32_t top_k,
                                                                       float *scratch_f32, uint16_t *picks_out,
                                                                       float *weights_out,
                                                                       bool fast_topk4 = false) {
    float *scores = scratch_f32;
    float *ranked = scratch_f32 + n_exp;
    const uint32_t n_strips = n_exp >> 4;
    for (uint32_t st = 0u; st < n_strips; ++st) {
        const float *lg = logits_sm + (st * m_rows + row_idx) * 16u;
        const uint32_t e0 = st << 4;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t e = e0 + j;
            const float sc = ds_math::fast_sqrt(ds_math::fast_softplus(lg[j]));
            scores[e] = sc;
            ranked[e] = sc + bias[e];
        }
    }
    const uint32_t k_sel = (fast_topk4 && top_k > 4u) ? 4u : top_k;
    float wsum = 1.0e-20f;
    for (uint32_t k = 0u; k < k_sel; ++k) {
        uint32_t be = 0u;
        float bv = -1.0e30f;
        for (uint32_t e = 0u; e < n_exp; ++e) {
            if (ranked[e] > bv) {
                bv = ranked[e];
                be = e;
            }
        }
        ranked[be] = -1.0e31f;
        picks_out[k] = uint16_t(be);
        wsum += scores[be];
    }
    const float wscale = ds_math::fast_rcp(wsum) * 1.5f;
    for (uint32_t k = 0u; k < k_sel; ++k) {
        weights_out[k] = scores[picks_out[k]] * wscale;
    }
    for (uint32_t k = k_sel; k < top_k; ++k) {
        picks_out[k] = 0xFFFFu;
        weights_out[k] = 0.0f;
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void q_kv_norm_rope_row_o2(const float *qa_sm, const float *kv_sm,
                                                                         uint32_t row_idx, uint32_t m_rows,
                                                                         const float *qn_w, const float *kvn_w,
                                                                         uint32_t pos, bool use_far_rope,
                                                                         float *kv_tmp_f32, uint16_t *qr_dst,
                                                                         uint16_t *kv_stg, float *cs64_out) {
    float sq_q = 0.0f;
    for (uint32_t st = 0u; st < 80u; ++st) {
        const float *qs = qa_sm + (st * m_rows + row_idx) * 16u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const float v = ds_math::bf16_to_f32(ds_math::f32_to_bf16(qs[j]));
            sq_q += v * v;
        }
    }
    const float inv_q = ds_math::fast_rsqrt(sq_q * (1.0f / 1280.0f) + 1.0e-20f);
    for (uint32_t st = 0u; st < 80u; ++st) {
        const float *qs = qa_sm + (st * m_rows + row_idx) * 16u;
        const uint32_t base = st << 4;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const float v = ds_math::bf16_to_f32(ds_math::f32_to_bf16(qs[j]));
            qr_dst[base + j] = ds_math::f32_to_bf16(v * inv_q * qn_w[base + j]);
        }
    }

    compute_rope_sincos(pos, use_far_rope, cs64_out, cs64_out + 32u);
    float sq_k = 0.0f;
    for (uint32_t st = 0u; st < (DS_HEAD_DIM >> 4); ++st) {
        const float *ks = kv_sm + (st * m_rows + row_idx) * 16u;
        const uint32_t base = st << 4;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const float v = ds_math::bf16_to_f32(ds_math::f32_to_bf16(ks[j]));
            kv_tmp_f32[base + j] = v;
            sq_k += v * v;
        }
    }
    const float inv_k = ds_math::fast_rsqrt(sq_k * (1.0f / float(DS_HEAD_DIM)) + 1.0e-20f);
    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
        kv_tmp_f32[d] = kv_tmp_f32[d] * inv_k * kvn_w[d];
    }
    apply_rope_64(kv_tmp_f32 + 448u, cs64_out, cs64_out + 32u, false);
    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
        kv_stg[d] = ds_math::f32_to_bf16(kv_tmp_f32[d]);
    }
}

// Hot -O2 Stage-5F multi-row Sinkhorn post helper (hc_pre_row_o2 & hc_tile_x_part_o2 live in brisc_ds_dec.cpp)
[[gnu::noinline, gnu::optimize("O2")]] static void hc_post_row_o2(const uint16_t *s0, const uint16_t *s1,
                                                                  const uint16_t *s2, const uint16_t *s3,
                                                                  const float *y_base, uint32_t b, uint32_t m_rows,
                                                                  uint32_t d0, uint32_t hc_elems, bool y_strip_major,
                                                                  const float post_b[4], const float cb[16],
                                                                  uint16_t *o0, uint16_t *o1, uint16_t *o2,
                                                                  uint16_t *o3) {
    const auto *w0 = (const uint32_t *)s0;
    const auto *w1 = (const uint32_t *)s1;
    const auto *w2 = (const uint32_t *)s2;
    const auto *w3 = (const uint32_t *)s3;
    auto *d0_32 = (uint32_t *)o0;
    auto *d1_32 = (uint32_t *)o1;
    auto *d2_32 = (uint32_t *)o2;
    auto *d3_32 = (uint32_t *)o3;
    constexpr uint32_t kHiMask = 0xFFFF0000u;
    const float p0 = post_b[0], p1 = post_b[1], p2 = post_b[2], p3 = post_b[3];
    const float c00 = cb[0], c04 = cb[4], c08 = cb[8], c12 = cb[12];
    const float c01 = cb[1], c05 = cb[5], c09 = cb[9], c13 = cb[13];
    const float c02 = cb[2], c06 = cb[6], c10 = cb[10], c14 = cb[14];
    const float c03 = cb[3], c07 = cb[7], c11 = cb[11], c15 = cb[15];
    const uint32_t n_strips = hc_elems >> 4;
    const uint32_t s_base = d0 >> 4;
    for (uint32_t st = 0u; st < n_strips; ++st) {
        const float *y_st = y_strip_major ? (y_base + ((s_base + st) * m_rows + b) * 16u)
                                          : (y_base + b * DS_DIM + d0 + st * 16u);
        for (uint32_t k = 0u; k < 16u; k += 2u) {
            const uint32_t j = (st << 3) + (k >> 1);
            const uint32_t q0 = w0[j], q1 = w1[j], q2 = w2[j], q3 = w3[j];
            const float r0a = ds_math::u2f(q0 << 16), r0b = ds_math::u2f(q0 & kHiMask);
            const float r1a = ds_math::u2f(q1 << 16), r1b = ds_math::u2f(q1 & kHiMask);
            const float r2a = ds_math::u2f(q2 << 16), r2b = ds_math::u2f(q2 & kHiMask);
            const float r3a = ds_math::u2f(q3 << 16), r3b = ds_math::u2f(q3 & kHiMask);
            const float yda = ds_math::bf16_to_f32(ds_math::f32_to_bf16(y_st[k + 0u]));
            const float ydb = ds_math::bf16_to_f32(ds_math::f32_to_bf16(y_st[k + 1u]));
            const uint32_t a0 = ds_math::f32_to_bf16(p0 * yda + c00 * r0a + c04 * r1a + c08 * r2a + c12 * r3a);
            const uint32_t b0 = ds_math::f32_to_bf16(p0 * ydb + c00 * r0b + c04 * r1b + c08 * r2b + c12 * r3b);
            const uint32_t a1 = ds_math::f32_to_bf16(p1 * yda + c01 * r0a + c05 * r1a + c09 * r2a + c13 * r3a);
            const uint32_t b1 = ds_math::f32_to_bf16(p1 * ydb + c01 * r0b + c05 * r1b + c09 * r2b + c13 * r3b);
            const uint32_t a2 = ds_math::f32_to_bf16(p2 * yda + c02 * r0a + c06 * r1a + c10 * r2a + c14 * r3a);
            const uint32_t b2 = ds_math::f32_to_bf16(p2 * ydb + c02 * r0b + c06 * r1b + c10 * r2b + c14 * r3b);
            const uint32_t a3 = ds_math::f32_to_bf16(p3 * yda + c03 * r0a + c07 * r1a + c11 * r2a + c15 * r3a);
            const uint32_t b3 = ds_math::f32_to_bf16(p3 * ydb + c03 * r0b + c07 * r1b + c11 * r2b + c15 * r3b);
            d0_32[j] = a0 | (b0 << 16);
            d1_32[j] = a1 | (b1 << 16);
            d2_32[j] = a2 | (b2 << 16);
            d3_32[j] = a3 | (b3 << 16);
        }
    }
}

// Initialize per-core in-L1 FFN chunk accumulator (cores 0..19) from Lead Core 0's shared_w2 output,
// or fall back to DRAM scratch on <20-core libttsim.
// When `strip_major_in` is true, Lead Core 0's DS_L1_SCRATCH_ADDR holds [320 strips][m_rows][16] FP32
// so each core 0..19 reads ONE contiguous (16 * m_rows * 64 B) packet instead of m_rows separate reads!
[[gnu::noinline, gnu::optimize("Os")]] static void ffn_chunk_acc_init_from_scratch(uint32_t m_rows,
                                                                                   uint32_t ffn_acc_scr_addr,
                                                                                   bool strip_major_in = false) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    if (c.num_cores >= 20u) {
        if (strip_major_in) {
            const uint32_t chunk_bytes = 16u * m_rows * 64u;
            if (rank < 20u) {
                const float *src_sm = nullptr;
                if (rank == 0u) {
                    src_sm = (const float *)DS_L1_SCRATCH_ADDR;
                } else {
                    noc0_read_sync(c.lead_coord, DS_L1_SCRATCH_ADDR + rank * chunk_bytes, DS_L1_OUT_RING_ADDR,
                                   chunk_bytes);
                    src_sm = (const float *)DS_L1_OUT_RING_ADDR;
                }
                auto *acc = (float *)kDspL1FfnChunkAcc;
                for (uint32_t st = 0u; st < 16u; ++st) {
                    for (uint32_t b = 0u; b < m_rows; ++b) {
                        memcpy((void *)(acc + b * 256u + st * 16u), (const void *)(src_sm + (st * m_rows + b) * 16u),
                               64u);
                    }
                }
                FENCE();
            }
        } else if (rank == 0u) {
            for (uint32_t b = 0u; b < m_rows; ++b) {
                memcpy((void *)(kDspL1FfnChunkAcc + b * 1024u), (const void *)(DS_L1_SCRATCH_ADDR + b * DS_DIM * 4u),
                       1024u);
            }
            FENCE();
        } else if (rank < 20u) {
            const uint32_t vc = rank & 3u;
            uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
            for (uint32_t b = 0u; b < m_rows; ++b) {
                noc0_read_chunked(c.lead_coord, DS_L1_SCRATCH_ADDR + (b * DS_DIM + rank * 256u) * 4u,
                                  kDspL1FfnChunkAcc + b * 1024u, 1024u, 0u, vc, rd_issued);
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
            }
            FENCE();
        }
    } else if (rank == 0u) {
        if (strip_major_in) {
            const auto *src_sm = (const float *)DS_L1_SCRATCH_ADDR;
            auto *row_dst = (float *)DS_L1_Y_ADDR;
            for (uint32_t b = 0u; b < m_rows; ++b) {
                for (uint32_t st = 0u; st < (DS_DIM >> 4); ++st) {
                    memcpy((void *)(row_dst + st * 16u), (const void *)(src_sm + (st * m_rows + b) * 16u), 64u);
                }
                FENCE();
                noc0_write_sync(c.dram_noc0[b], ffn_acc_scr_addr, DS_L1_Y_ADDR, DS_DIM * 4u);
            }
        } else {
            for (uint32_t b = 0u; b < m_rows; ++b) {
                noc0_write_sync(c.dram_noc0[b], ffn_acc_scr_addr, DS_L1_SCRATCH_ADDR + b * DS_DIM * 4u, DS_DIM * 4u);
            }
        }
    }
    sync_chip();
}

// Gather final [m_rows][256] FFN accumulators from cores 0..19 -> Lead Core 0 DS_L1_SCRATCH_ADDR,
// or read from DRAM scratch on <20-core libttsim.
[[gnu::noinline, gnu::optimize("Os")]] static void ffn_chunk_acc_gather_to_scratch(uint32_t m_rows,
                                                                                   uint32_t ffn_acc_scr_addr) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    if (c.num_cores >= 20u) {
        if (rank == 0u) {
            for (uint32_t b = 0u; b < m_rows; ++b) {
                memcpy((void *)(DS_L1_SCRATCH_ADDR + b * DS_DIM * 4u), (const void *)(kDspL1FfnChunkAcc + b * 1024u),
                       1024u);
            }
            FENCE();
        } else if (rank < 20u) {
            FENCE();
            if ((rank & 1u) == 0u) {
                uint32_t wr_issued = PHYS_RD32(kNoc0WrAck);
                for (uint32_t b = 0u; b < m_rows; ++b) {
                    noc0_write_async(c.lead_coord, DS_L1_SCRATCH_ADDR + (b * DS_DIM + rank * 256u) * 4u,
                                     kDspL1FfnChunkAcc + b * 1024u, 1024u, 9u);
                    ++wr_issued;
                }
                noc0_wait_wr_ack(wr_issued, 9u);
            } else {
                uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                for (uint32_t b = 0u; b < m_rows; ++b) {
                    noc1_write_async(c.lead_noc1_coord, DS_L1_SCRATCH_ADDR + (b * DS_DIM + rank * 256u) * 4u,
                                     kDspL1FfnChunkAcc + b * 1024u, 1024u, 9u, rank & 3u);
                    ++wr_issued;
                }
                noc1_wait_wr_ack(wr_issued, 9u);
            }
        }
        sync_chip();
    } else if (rank == 0u) {
        for (uint32_t b = 0u; b < m_rows; ++b) {
            noc0_read_sync(c.dram_noc0[b], ffn_acc_scr_addr, DS_L1_SCRATCH_ADDR + b * DS_DIM * 4u, DS_DIM * 4u);
        }
    }
}

// Per-core async multi-slot BFP8/BFP4 MVMUL for m_rows in [1..6] (B1 or B8).
// If `to_dram_logits` is true, writes each strip's [m_rows][16] FP32 (m_rows*64 B) directly
// to `c.logits_out_dram_addr + (global_s >> 3) * (m_rows * 64u)` on `ch = global_s & 7u`.
// If `strip_major_out` is true, writes ONE contiguous `m_rows * 64 B` packet per strip to
// `out_lead_l1 + global_s * (m_rows * 64u)` (6x fewer NOC0 packets & ACKs!).
[[gnu::noinline, gnu::optimize("Os")]] static void dspark_mvmul_core(uint32_t w_dram_base, uint32_t n_out,
                                                                      uint32_t k_in, uint32_t m_rows, uint32_t wfmt,
                                                                      uint32_t x_l1_addr, uint32_t out_lead_l1,
                                                                      uint32_t local_rank, uint32_t group_cores,
                                                                      bool to_dram_logits = false,
                                                                      bool strip_major_out = false) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t n_strips = n_out >> 4;
    const uint32_t k_tiles = k_in >> 4;
    const uint32_t tile_b = (wfmt == 1u) ? 144u : 272u;
    const uint32_t strip_b = k_tiles * tile_b;
    const uint32_t my_strips = (n_strips > local_rank) ? ((n_strips - 1u - local_rank) / group_cores + 1u) : 0u;
    if (my_strips == 0u) {
        return;
    }

    setup_mvmul_cfg(wfmt, m_rows);
    const uint32_t w_slots = (strip_b <= 57344u) ? 4u : 2u;
    const uint32_t w_stride = (strip_b <= 57344u) ? 57344u : 114688u;
    const uint32_t w_mask = w_slots - 1u;

    volatile DsBfp8MvmulDesc &md = mm_desc();
    md.num_strips = my_strips;
    md.k_tiles = k_tiles;
    md.chunk_tiles = 128u;
    md.x_l1_addr = x_l1_addr;
    md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
    md.w_ring_stride = w_stride;
    md.w_ring_mask = w_mask;
    md.out_ring_base = DS_L1_OUT_RING_ADDR;
    md.out_ring_stride = 4096u;
    md.preloaded_w = 0u;
    md.m_rows = m_rows;
    md.wfmt = wfmt;
    md.row_groups = 1u;
    md.x_grp_bytes = 0u;
    FENCE();

    volatile DsWorkerMailbox &m = wmb();
    const uint32_t seq = ++g_worker_seq;
    m.cmd = DS_WCMD_BFP8_MVMUL;
    m.w_ready = 0u;
    m.w_free = 0u;
    m.out_ready = 0u;
    m.out_free = 0u;
    m.sem_init_done = 0u;
    FENCE();
    m.go = seq;
    FENCE();

    const uint32_t vc = c.core_rank & 3u;
    uint32_t w_issued = 0u;
    uint32_t w_landed = 0u;
    uint32_t out_done = 0u;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    uint32_t slot_rd_target[4]{};

    while (w_landed < my_strips || out_done < my_strips) {
        if (w_issued < my_strips && (w_issued - w_landed) < w_slots && (w_issued - m.w_free) < w_slots) {
            const uint32_t global_s = local_rank + w_issued * group_cores;
            const uint32_t ch = global_s & 7u;
            const uint32_t ch_slot = global_s >> 3;
            const uint32_t slot = w_issued & w_mask;
            noc0_read_chunked(c.dram_noc0[ch], w_dram_base + ch_slot * strip_b,
                              DS_L1_MXFP4_EXP_ADDR + slot * w_stride, strip_b, slot, vc, rd_issued);
            slot_rd_target[slot] = rd_issued;
            ++w_issued;
        }
        while (w_landed < w_issued) {
            const uint32_t lslot = w_landed & w_mask;
            if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[lslot]) < 0 || !noc_id_idle(kNoc0, lslot)) {
                break;
            }
            ++w_landed;
            m.w_ready = w_landed;
            FENCE();
        }
        while (out_done < my_strips && m.out_ready > out_done) {
            const uint32_t global_s = local_rank + out_done * group_cores;
            const uint32_t out_slot = DS_L1_OUT_RING_ADDR + (out_done & (DS_OUT_RING_SLOTS - 1u)) * 4096u;
            if (to_dram_logits) {
                const uint32_t ch = global_s & 7u;
                const uint32_t ch_slot = global_s >> 3;
                noc0_write_sync(c.dram_noc0[ch], c.logits_out_dram_addr + ch_slot * (m_rows * 64u), out_slot,
                                m_rows * 64u);
            } else if (strip_major_out) {
                const uint32_t strip_out_b = m_rows * 64u;
                const uint32_t dst_lead = out_lead_l1 + global_s * strip_out_b;
                if (c.core_rank == 0u) {
                    memcpy((void *)dst_lead, (const void *)out_slot, strip_out_b);
                } else if ((c.core_rank & 1u) == 0u) {
                    noc0_write_sync(c.lead_coord, dst_lead, out_slot, strip_out_b);
                } else {
                    noc1_write_sync(c.lead_noc1_coord, dst_lead, out_slot, strip_out_b, vc);
                }
            } else if (c.core_rank == 0u) {
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const uint32_t src_r = out_slot + r * 64u;
                    const uint32_t dst_lead = out_lead_l1 + (r * n_out + (global_s << 4)) * 4u;
                    memcpy((void *)dst_lead, (const void *)src_r, 64u);
                }
            } else if ((c.core_rank & 1u) == 0u) {
                uint32_t wr_issued = PHYS_RD32(kNoc0WrAck);
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const uint32_t src_r = out_slot + r * 64u;
                    const uint32_t dst_lead = out_lead_l1 + (r * n_out + (global_s << 4)) * 4u;
                    noc0_write_async(c.lead_coord, dst_lead, src_r, 64u, 9u);
                    ++wr_issued;
                }
                noc0_wait_wr_ack(wr_issued, 9u);
            } else {
                uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const uint32_t src_r = out_slot + r * 64u;
                    const uint32_t dst_lead = out_lead_l1 + (r * n_out + (global_s << 4)) * 4u;
                    noc1_write_async(c.lead_noc1_coord, dst_lead, src_r, 64u, 9u, vc);
                    ++wr_issued;
                }
                noc1_wait_wr_ack(wr_issued, 9u);
            }
            ++out_done;
            m.out_free = out_done;
            FENCE();
        }
    }
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) {
            FENCE();
        }
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void dspark_mvmul_generic(uint32_t w_dram_base, uint32_t n_out,
                                                                         uint32_t k_in, uint32_t m_rows, uint32_t wfmt,
                                                                         uint32_t x_rm_lead_l1, uint32_t out_lead_l1,
                                                                         bool do_ar, bool bcast_x,
                                                                         bool strip_major_out = false) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    if (bcast_x) {
        dspark_tile_x_strided_parallel(x_rm_lead_l1, k_in, m_rows, k_in, DS_L1_X_ACT_ADDR);
    }

    dspark_mvmul_core(w_dram_base, n_out, k_in, m_rows, wfmt, DS_L1_X_ACT_ADDR, out_lead_l1, rank, c.num_cores, false,
                      strip_major_out);
    sync_chip();

    if (do_ar && c.num_chips > 1u) {
        erisc_all_reduce_f32_chip(out_lead_l1, m_rows * n_out);
    }
}

// Stage-15B: Single-row 20-iter Sinkhorn + inv_rms helper (compiled at -O2; zero fdiv/fsqrt).
[[gnu::noinline, gnu::optimize("O2")]] static void vfy_sinkhorn_row_o2(uint32_t b, uint32_t active_hc,
                                                                       uint32_t out_task_bytes, const float *hc_meta,
                                                                       uint32_t scratch_addr,
                                                                       volatile uint32_t *row_bc) {
    constexpr uint32_t kSqGatherOff = 0x6000u; // after 40 * 512 B = 20 KiB + 128 B hc_meta at 0x5000
    constexpr uint32_t kSqPackBytes = 2u * DS_MAX_ROWS * 4u; // 64 B: hc_sq[8] + sq_flat[8]
    constexpr float kHcEps = 1.0e-6f;
    const float *scale = hc_meta;
    const float *base = hc_meta + 3u;

    float total_sq_flat = 0.0f;
    for (uint32_t i = 0u; i < active_hc; ++i) {
        total_sq_flat += ds_math::u2f(
            *(const volatile uint32_t *)(scratch_addr + kSqGatherOff + i * kSqPackBytes + (DS_MAX_ROWS + b) * 4u));
    }
    const float rsqrt_flat = ds_math::fast_rsqrt(total_sq_flat * (1.0f / 20480.0f) + 1.0e-20f);

    float mixes[24];
    for (uint32_t r = 0u; r < 24u; ++r) {
        const uint32_t s = r >> 4;
        const uint32_t c_idx = r & 15u;
        float acc = 0.0f;
        for (uint32_t part = 0u; part < 20u; ++part) {
            acc += ds_math::u2f(*(const volatile uint32_t *)(scratch_addr + (s * 20u + part) * out_task_bytes +
                                                             (b * 16u + c_idx) * 4u));
        }
        mixes[r] = acc * rsqrt_flat;
    }

    float pre[4];
    float post[4];
    float comb[16];
    for (uint32_t i = 0u; i < 4u; ++i) {
        pre[i] = ds_math::fast_sigmoid(mixes[i] * scale[0] + base[i]) + kHcEps;
        post[i] = 2.0f * ds_math::fast_sigmoid(mixes[4u + i] * scale[1] + base[4u + i]);
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        float mv[4];
        float mx = -1.0e30f;
        for (uint32_t j = 0u; j < 4u; ++j) {
            mv[j] = mixes[8u + i * 4u + j] * scale[2] + base[8u + i * 4u + j];
            if (mv[j] > mx) mx = mv[j];
        }
        float esum = 0.0f;
        for (uint32_t j = 0u; j < 4u; ++j) {
            mv[j] = ds_math::fast_exp(mv[j] - mx);
            esum += mv[j];
        }
        const float inv_e = ds_math::fast_rcp(esum);
        for (uint32_t j = 0u; j < 4u; ++j) {
            comb[i * 4u + j] = mv[j] * inv_e + kHcEps;
        }
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        const float cs = comb[j] + comb[4u + j] + comb[8u + j] + comb[12u + j] + kHcEps;
        const float inv_c = ds_math::fast_rcp(cs);
        for (uint32_t i = 0u; i < 4u; ++i) comb[i * 4u + j] *= inv_c;
    }
    for (uint32_t iter = 0u; iter < 19u; ++iter) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float rs = comb[i * 4u] + comb[i * 4u + 1u] + comb[i * 4u + 2u] + comb[i * 4u + 3u] + kHcEps;
            const float inv_r = ds_math::fast_rcp(rs);
            for (uint32_t j = 0u; j < 4u; ++j) comb[i * 4u + j] *= inv_r;
        }
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float cs = comb[j] + comb[4u + j] + comb[8u + j] + comb[12u + j] + kHcEps;
            const float inv_c = ds_math::fast_rcp(cs);
            for (uint32_t i = 0u; i < 4u; ++i) comb[i * 4u + j] *= inv_c;
        }
    }

    float sum_sq = 0.0f;
    for (uint32_t i = 0u; i < active_hc; ++i) {
        sum_sq += ds_math::u2f(
            *(const volatile uint32_t *)(scratch_addr + kSqGatherOff + i * kSqPackBytes + b * 4u));
    }
    const float inv_rms = ds_math::fast_rsqrt(sum_sq * (1.0f / float(DS_DIM)) + 1.0e-20f);
    row_bc[0] = ds_math::f2u(inv_rms);
    for (uint32_t i = 0u; i < 4u; ++i) {
        row_bc[1u + i] = ds_math::f2u(pre[i]);
        row_bc[5u + i] = ds_math::f2u(post[i]);
    }
    for (uint32_t i = 0u; i < 16u; ++i) {
        row_bc[9u + i] = ds_math::f2u(comb[i]);
    }
    row_bc[25] = 0u;
    row_bc[26] = 0u;
    row_bc[27] = 0u;
}

// ============================================================================
// Batched Multi-Row Sinkhorn + RMSNorm (reads fn[24, 20480] ONCE from GDDR6!)
//   Slashes Sinkhorn GDDR6 traffic by 5x on DSpark and 6x on 40L verify!
//   Uses DS_L1_Y_ADDR (352 KiB, idle outside ERISC1) to hold x_streams[m_rows][4][5120]
//   (up to 6 x 40 KiB = 240 KiB <= 352 KiB) across all 120 cores!
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_hc_mixes_and_norm_multi(
    uint32_t hc_dram_addr, uint32_t m_rows, uint32_t x_streams_scr_addr, uint32_t h_norm_scr_addr,
    const float pre_in[][4], float pre_out[][4], float post_out[][4], float comb_out[][16]) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t active_hc = (nc >= 80u) ? 80u : nc;
    const uint32_t hc_elems = DS_DIM / active_hc; // 64 on 120c, 640 on 8c ttsim
    constexpr uint32_t kRowBytes = 20480u * 4u;
    constexpr uint32_t kFnChBytes = 3u * kRowBytes; // 245,760 B
    constexpr uint32_t kFnTaskBytes = 64u * 512u;   // 32,768 B (64 K-tiles of BF16 SrcA wfmt=2)
    constexpr uint32_t kStreamRowBytes = 4u * DS_DIM * 2u; // 40,960 B
    constexpr uint32_t kPreInBcast = DS_L1_SCALAR_ADDR + 0x200u; // 128 B
    constexpr uint32_t kXPartTiled = DS_L1_X_ACT_ADDR + 0x4000u; // 16 KiB (disjoint from tmp_f32 <= 15,360 B)
    constexpr uint32_t kHcMetaOff = 0x5000u; // +20 KiB into DS_L1_SCRATCH_ADDR (128 B, right after 40*512 B)
    constexpr uint32_t kSqGatherOff = 0x6000u; // +24 KiB into DS_L1_SCRATCH_ADDR (after 40*512 = 20 KiB)
    constexpr uint32_t kSqPackBytes = 2u * DS_MAX_ROWS * 4u; // 64 B: hc_sq[8] + sq_flat[8]
    constexpr uint32_t kBcastOutAddr = DS_L1_SCRATCH_ADDR + 0x8000u; // 672 B
    const uint32_t out_task_bytes = (m_rows <= 1u) ? 64u : 512u;
    // Stage-5H: Zero-spill h_norm! Gather directly into Lead Core 0's kDspXUntiledL1 (0x0A8000..0x0B7000,
    // strictly disjoint from DS_L1_Y_ADDR x_streams 0x068000..0x0A4000!) and skip DRAM round-trip completely!
    constexpr uint32_t kHNormGatherAddr = kDspXUntiledL1;
    (void)h_norm_scr_addr;

    // 1. Lead Core 0 loads x_streams[0..m_rows-1] in parallel across m_rows DRAM channels -> DS_L1_Y_ADDR & broadcasts ONCE!
    if (rank == 0u) {
        auto *p_bc = (volatile uint32_t *)kPreInBcast;
        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
        for (uint32_t b = 0u; b < m_rows; ++b) {
            noc0_read_chunked(c.dram_noc0[b], x_streams_scr_addr, DS_L1_Y_ADDR + b * kStreamRowBytes, kStreamRowBytes,
                              0u, 0u, rd_issued);
            for (uint32_t i = 0u; i < 4u; ++i) {
                p_bc[b * 4u + i] = ds_math::f2u(pre_in[b][i]);
            }
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
        }
        FENCE();
        noc0_mcast_all(DS_L1_Y_ADDR, DS_L1_Y_ADDR, m_rows * kStreamRowBytes, false);
        noc0_mcast_all(kPreInBcast, kPreInBcast, m_rows * 16u, false);
    }
    sync_chip();

    // 2. Async prefetch first fn BF16 wfmt=2 chunk (32 KiB) + norm weight slice + hc_meta BEFORE hc_pre loop!
    const uint32_t vc = rank & 3u;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    if (rank < 40u) {
        noc0_read_chunked(c.dram_noc0[rank & 7u], hc_dram_addr + (rank >> 3) * kFnTaskBytes, DS_L1_MXFP4_EXP_ADDR,
                          kFnTaskBytes, 0u, vc, rd_issued);
    }
    if (rank < active_hc) {
        const uint32_t nw_bytes = hc_elems * 4u;
        const uint32_t nw_ch = (active_hc == 80u) ? (rank / 10u) : rank;
        const uint32_t nw_off = (active_hc == 80u) ? ((rank - nw_ch * 10u) * 256u) : 0u;
        noc0_read_chunked(c.dram_noc0[nw_ch], hc_dram_addr + kFnChBytes + nw_off, DS_L1_HC4_STREAMS_ADDR, nw_bytes, 1u,
                          vc, rd_issued);
    }
    if (rank == 0u) {
        noc0_read_chunked(c.dram_noc0[0], hc_dram_addr + kFnChBytes + 2560u, DS_L1_SCRATCH_ADDR + kHcMetaOff, 128u, 1u,
                          vc, rd_issued);
    }

    // Overlapped hc_pre + partial sum_sq + sq_flat for ALL m_rows rows (ZERO extra memory reads!)
    float hc_sq[DS_MAX_ROWS]{};
    float sq_flat_part[DS_MAX_ROWS]{};
    if (rank < active_hc) {
        const uint32_t d0 = rank * hc_elems;
        for (uint32_t b = 0u; b < m_rows; ++b) {
            const float p0 = ds_math::u2f(*(const volatile uint32_t *)(kPreInBcast + b * 16u + 0u));
            const float p1 = ds_math::u2f(*(const volatile uint32_t *)(kPreInBcast + b * 16u + 4u));
            const float p2 = ds_math::u2f(*(const volatile uint32_t *)(kPreInBcast + b * 16u + 8u));
            const float p3 = ds_math::u2f(*(const volatile uint32_t *)(kPreInBcast + b * 16u + 12u));
            const uint32_t xbase = DS_L1_Y_ADDR + b * kStreamRowBytes;
            const auto *s0 = (const uint16_t *)(xbase + 0u * DS_DIM * 2u) + d0;
            const auto *s1 = (const uint16_t *)(xbase + 1u * DS_DIM * 2u) + d0;
            const auto *s2 = (const uint16_t *)(xbase + 2u * DS_DIM * 2u) + d0;
            const auto *s3 = (const uint16_t *)(xbase + 3u * DS_DIM * 2u) + d0;
            auto *tmp_f32 = (float *)(DS_L1_X_ACT_ADDR + b * hc_elems * 4u);
            hc_sq[b] = hc_pre_row_o2(s0, s1, s2, s3, p0, p1, p2, p3, tmp_f32, hc_elems, sq_flat_part[b]);
        }
    }

    // Drain both prefetches BEFORE any subsequent noc0_read_sync / noc0_write_sync (Blackhole NOC0 Law!)
    if (rank < 40u || rank < active_hc) {
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u) ||
               !noc_id_idle(kNoc0, 1u)) {
        }
        FENCE();
    }

    if (rank < active_hc) {
        auto *pack = (volatile uint32_t *)DS_L1_SCALAR_ADDR;
        for (uint32_t b = 0u; b < m_rows; ++b) {
            pack[b] = ds_math::f2u(hc_sq[b]);
            pack[DS_MAX_ROWS + b] = ds_math::f2u(sq_flat_part[b]);
        }
        FENCE();
        const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + kSqGatherOff + rank * kSqPackBytes;
        if (rank == 0u) {
            memcpy((void *)dst_lead, (const void *)DS_L1_SCALAR_ADDR, kSqPackBytes);
        } else if ((rank & 1u) == 0u) {
            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_SCALAR_ADDR, kSqPackBytes);
        } else {
            noc1_write_sync(c.lead_noc1_coord, dst_lead, DS_L1_SCALAR_ADDR, kSqPackBytes, vc);
        }
    }

    // 3. Stage-11B: 40-task Tensix FPU wfmt=2 (exact BF16 SrcA, 2-phase HiFi2) hc_fn!
    for (uint32_t task = rank; task < 40u; task += nc) {
        if (task != rank) {
            noc0_read_sync(c.dram_noc0[task & 7u], hc_dram_addr + (task >> 3) * kFnTaskBytes, DS_L1_MXFP4_EXP_ADDR,
                           kFnTaskBytes);
        }
        const uint32_t part = (task >= 20u) ? (task - 20u) : task;
        uint32_t x_addr;
        if (m_rows <= 1u) {
            x_addr = DS_L1_Y_ADDR + part * 2048u;
        } else {
            hc_tile_x_part_o2(DS_L1_Y_ADDR, kStreamRowBytes, part * 2048u, m_rows, (uint16_t *)kXPartTiled);
            x_addr = kXPartTiled;
        }
        setup_mvmul_cfg(2u, m_rows);
        volatile DsBfp8MvmulDesc &md = mm_desc();
        md.num_strips = 1u;
        md.k_tiles = 64u;
        md.chunk_tiles = 64u;
        md.x_l1_addr = x_addr;
        md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
        md.w_ring_stride = kFnTaskBytes;
        md.w_ring_mask = 0xFFFFFFFFu;
        md.out_ring_base = DS_L1_OUT_RING_ADDR;
        md.out_ring_stride = out_task_bytes;
        md.preloaded_w = 1u;
        md.m_rows = m_rows;
        md.wfmt = 2u;
        md.row_groups = 1u;
        md.x_grp_bytes = 0u;
        FENCE();
        run_workers(DS_WCMD_BFP8_MVMUL);

        const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + task * out_task_bytes;
        if (rank == 0u) {
            memcpy((void *)dst_lead, (const void *)DS_L1_OUT_RING_ADDR, out_task_bytes);
        } else if ((rank & 1u) == 0u) {
            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_OUT_RING_ADDR, out_task_bytes);
        } else {
            noc1_write_sync(c.lead_noc1_coord, dst_lead, DS_L1_OUT_RING_ADDR, out_task_bytes, vc);
        }
    }
    sync_chip();

    // 4. Stage-15B: Parallel m_rows-core Sinkhorn (20 iters, -O2) + inv_rms when m_rows > 1 & nc >= m_rows!
    if (m_rows > 1u && nc >= m_rows) {
        if (rank == 0u) {
            // Broadcast hc_fn outputs (0..20 KiB) + prefetched hc_meta (20 KiB) + sq_gather (24..29 KiB) in ONE mcast!
            noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, kSqGatherOff + active_hc * kSqPackBytes, false);
        }
        sync_chip();
        if (rank < m_rows) {
            const uint32_t b = rank;
            vfy_sinkhorn_row_o2(b, active_hc, out_task_bytes, (const float *)(DS_L1_SCRATCH_ADDR + kHcMetaOff),
                                DS_L1_SCRATCH_ADDR, (volatile uint32_t *)(kBcastOutAddr + b * 112u));
            FENCE();
            if (rank > 0u) {
                if ((rank & 1u) == 0u) {
                    noc0_write_sync(c.lead_coord, kBcastOutAddr + b * 112u, kBcastOutAddr + b * 112u, 112u);
                } else {
                    noc1_write_sync(c.lead_noc1_coord, kBcastOutAddr + b * 112u, kBcastOutAddr + b * 112u, 112u, vc);
                }
            }
        }
        sync_chip();
        if (rank == 0u) {
            noc0_mcast_all(kBcastOutAddr, kBcastOutAddr, m_rows * 112u, false);
        }
        sync_chip();
    } else {
        if (rank == 0u) {
            for (uint32_t b = 0u; b < m_rows; ++b) {
                vfy_sinkhorn_row_o2(b, active_hc, out_task_bytes, (const float *)(DS_L1_SCRATCH_ADDR + kHcMetaOff),
                                    DS_L1_SCRATCH_ADDR, (volatile uint32_t *)(kBcastOutAddr + b * 112u));
            }
            FENCE();
            noc0_mcast_all(kBcastOutAddr, kBcastOutAddr, m_rows * 112u, false);
        }
        sync_chip();
    }

    // 5. Unpack broadcast params + 80-core parallel RMSNorm for ALL m_rows rows!
    const auto *bc_ro = (const volatile uint32_t *)kBcastOutAddr;
    for (uint32_t b = 0u; b < m_rows; ++b) {
        const auto *row_bc = bc_ro + b * 28u;
        for (uint32_t i = 0u; i < 4u; ++i) {
            pre_out[b][i] = ds_math::u2f(row_bc[1u + i]);
            post_out[b][i] = ds_math::u2f(row_bc[5u + i]);
        }
        for (uint32_t i = 0u; i < 16u; ++i) {
            comb_out[b][i] = ds_math::u2f(row_bc[9u + i]);
        }
    }
    if (rank < active_hc) {
        const auto *nw = (const float *)DS_L1_HC4_STREAMS_ADDR;
        const bool use_noc1 = ((rank & 1u) != 0u);
        uint32_t wr_issued = use_noc1 ? PHYS_RD32(kNoc1WrAck) : PHYS_RD32(kNoc0WrAck);
        for (uint32_t b = 0u; b < m_rows; ++b) {
            const float inv_rms = ds_math::u2f(bc_ro[b * 28u]);
            const auto *tmp_f32 = (const float *)(DS_L1_X_ACT_ADDR + b * hc_elems * 4u);
            auto *out_stg = (uint16_t *)(DS_L1_X_ACT_ADDR + 0x8000u + b * hc_elems * 2u);
            for (uint32_t i = 0u; i < hc_elems; ++i) {
                out_stg[i] = ds_math::f32_to_bf16(tmp_f32[i] * inv_rms * nw[i]);
            }
            FENCE();
            const uint32_t dst_lead = kHNormGatherAddr + b * DS_DIM * 2u + rank * hc_elems * 2u;
            if (rank == 0u) {
                memcpy((void *)dst_lead, (const void *)out_stg, hc_elems * 2u);
            } else if (!use_noc1) {
                while ((int32_t)(wr_issued - PHYS_RD32(kNoc0WrAck)) >= 6) {
                }
                noc0_write_async(c.lead_coord, dst_lead, DS_L1_X_ACT_ADDR + 0x8000u + b * hc_elems * 2u, hc_elems * 2u,
                                 9u, vc);
                ++wr_issued;
            } else {
                while ((int32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 6) {
                }
                noc1_write_async(c.lead_noc1_coord, dst_lead, DS_L1_X_ACT_ADDR + 0x8000u + b * hc_elems * 2u,
                                 hc_elems * 2u, 9u, vc);
                ++wr_issued;
            }
        }
        if (rank != 0u) {
            if (!use_noc1) {
                noc0_wait_wr_ack(wr_issued, 9u);
            } else {
                noc1_wait_wr_ack(wr_issued, 9u);
            }
        }
    }
    sync_chip();
}

// Stage-15B: Parallel 80-core direct-DRAM Sinkhorn post-residual update for ALL m_rows rows in ONE wave!
// Eliminates Lead Core 0 serial x_streams DRAM read/write, 240 KiB x_streams mcast, 80-to-1 Core 0 gather storm,
// and 1 sync_chip() barrier!
// `y_lead_f32_l1` (typically DS_L1_SCRATCH_ADDR) holds [m_rows, 5120] FP32 (or strip-major [320, m_rows, 16] FP32
// when `y_strip_major == true`) on Lead Core 0.
[[gnu::noinline, gnu::optimize("Os")]] static void apply_hc_post_multi(uint32_t y_lead_f32_l1, uint32_t m_rows,
                                                                        uint32_t x_streams_scr_addr,
                                                                        const float post[][4], const float comb[][16],
                                                                        bool y_strip_major = false) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t active_hc = (nc >= 80u) ? 80u : nc;
    const uint32_t hc_elems = DS_DIM / active_hc;

    if (rank == 0u) {
        noc0_mcast_all(y_lead_f32_l1, y_lead_f32_l1, m_rows * DS_DIM * 4u, false);
    }
    sync_chip();

    if (rank < active_hc) {
        const uint32_t d0 = rank * hc_elems;
        const uint32_t slice_bytes = hc_elems * 2u;
        const uint32_t row_s_stride = 4u * slice_bytes;
        constexpr uint32_t kInSBase = DS_L1_Y_ADDR;           // <= 6 * 5,120 B = 30 KiB (<= 352 KiB)
        constexpr uint32_t kOutOBase = DS_L1_MXFP4_EXP_ADDR;  // <= 6 * 5,120 B = 30 KiB (<= 224 KiB)
        const uint32_t vc = rank & 3u;
        const auto *y_base = (const float *)y_lead_f32_l1;

        // 1. Bulk pipelined direct-DRAM read of this core's slice of x_streams[0..m_rows-1][0..3]
        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
        for (uint32_t b = 0u; b < m_rows; ++b) {
            const uint32_t in_row = kInSBase + b * row_s_stride;
            for (uint32_t s = 0u; s < 4u; ++s) {
                noc0_read_chunked(c.dram_noc0[b], x_streams_scr_addr + s * DS_DIM * 2u + d0 * 2u,
                                  in_row + s * slice_bytes, slice_bytes, 0u, vc, rd_issued);
            }
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
        }
        FENCE();

        // 2. Dual-RISC parallel hc_post_row_o2: BRISC runs [0, mid), NCRISC runs [mid, m_rows)
        if (m_rows >= 2u) {
            const uint32_t mid = m_rows >> 1;
            const uint32_t n_nc = m_rows - mid;
            auto *nc_params = (float *)DS_L1_SCALAR_ADDR;
            for (uint32_t i = 0u; i < n_nc; ++i) {
                const uint32_t b = mid + i;
                for (uint32_t k = 0u; k < 4u; ++k) nc_params[i * 20u + k] = post[b][k];
                for (uint32_t k = 0u; k < 16u; ++k) nc_params[i * 20u + 4u + k] = comb[b][k];
            }
            const uint32_t seq = hc_kick_ncrisc_post_half(
                kInSBase + mid * row_s_stride, row_s_stride, slice_bytes,
                kOutOBase + mid * row_s_stride, row_s_stride, slice_bytes,
                y_strip_major ? y_lead_f32_l1 : (y_lead_f32_l1 + mid * DS_DIM * 4u),
                mid, m_rows, d0, DS_DIM, hc_elems, y_strip_major, n_nc, DS_L1_SCALAR_ADDR);

            for (uint32_t b = 0u; b < mid; ++b) {
                const uint32_t in_row = kInSBase + b * row_s_stride;
                const uint32_t out_row = kOutOBase + b * row_s_stride;
                hc_post_row_o2((const uint16_t *)(in_row + 0u * slice_bytes),
                               (const uint16_t *)(in_row + 1u * slice_bytes),
                               (const uint16_t *)(in_row + 2u * slice_bytes),
                               (const uint16_t *)(in_row + 3u * slice_bytes), y_base, b, m_rows, d0, hc_elems,
                               y_strip_major, post[b], comb[b], (uint16_t *)(out_row + 0u * slice_bytes),
                               (uint16_t *)(out_row + 1u * slice_bytes), (uint16_t *)(out_row + 2u * slice_bytes),
                               (uint16_t *)(out_row + 3u * slice_bytes));
            }
            attn_wait_ncrisc_half(seq);
        } else {
            hc_post_row_o2((const uint16_t *)(kInSBase + 0u * slice_bytes),
                           (const uint16_t *)(kInSBase + 1u * slice_bytes),
                           (const uint16_t *)(kInSBase + 2u * slice_bytes),
                           (const uint16_t *)(kInSBase + 3u * slice_bytes), y_base, 0u, m_rows, d0, hc_elems,
                           y_strip_major, post[0], comb[0], (uint16_t *)(kOutOBase + 0u * slice_bytes),
                           (uint16_t *)(kOutOBase + 1u * slice_bytes), (uint16_t *)(kOutOBase + 2u * slice_bytes),
                           (uint16_t *)(kOutOBase + 3u * slice_bytes));
        }

        // 3. Bulk pipelined direct-DRAM writeback of this core's slice across all m_rows DRAM channels!
        FENCE();
        uint32_t wr_issued = PHYS_RD32(kNoc0WrAck);
        for (uint32_t b = 0u; b < m_rows; ++b) {
            const uint32_t out_row = kOutOBase + b * row_s_stride;
            for (uint32_t s = 0u; s < 4u; ++s) {
                while ((int32_t)(wr_issued - PHYS_RD32(kNoc0WrAck)) >= 8) {
                }
                noc0_write_async(c.dram_noc0[b], x_streams_scr_addr + s * DS_DIM * 2u + d0 * 2u,
                                 out_row + s * slice_bytes, slice_bytes, 9u);
                ++wr_issued;
            }
        }
        noc0_wait_wr_ack(wr_issued, 9u);
    }
    sync_chip();
}

// ============================================================================
// Unified Multi-Row Batched MXFP4 SwiGLU (up to 6 unique experts x m_rows <= 6)
//   Used by BOTH DSpark (m_rows=5) and 40L Speculative Verify (m_rows=6)!
//   Expects tiled h_norm[m_rows, 5120] already broadcast in `h_norm_l1_addr`.
//   When nc >= 20: reduces w2 in-L1 across 20 chunk-owner cores (kDspL1FfnChunkAcc) with ZERO DRAM traffic!
//   When nc <  20 (8-core libttsim): falls back cleanly to Lead-Core-0 DRAM accumulation.
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_mxfp4_batch_multi(
    const uint32_t slot_addrs[6], const float weights[6][DS_MAX_ROWS], uint32_t batch_n, uint32_t m_rows,
    uint32_t ffn_acc_scr_addr, uint32_t h_norm_l1_addr = DS_L1_X_ACT_ADDR,
    uint32_t h_norm_untiled_l1_addr = kDspHNormUntiledSave) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t h_task_bytes = m_rows * 64u; // m_rows * 32 BF16 (<= 384 B)

    // Stage-5D + Stage-15B: detect single-row experts (~65-70% of unique experts in 6-row verify) for B1 fast path,
    // and detect pure-B1 waves (`all_b1`) to skip h_all pack + 1 sync_chip() and shrink mcast 8x (6.9 KiB vs 55 KiB)!
    int8_t single_row[6];
    bool all_b1 = true;
    for (uint32_t u = 0u; u < batch_n; ++u) {
        int8_t sr = -1;
        uint32_t cnt = 0u;
        for (uint32_t b = 0u; b < m_rows; ++b) {
            if (weights[u][b] != 0.0f) {
                sr = int8_t(b);
                ++cnt;
            }
        }
        single_row[u] = (cnt == 1u) ? sr : int8_t(-1);
        if (cnt != 1u) {
            all_b1 = false;
        }
    }
    const uint32_t h_u_stride = all_b1 ? 1152u : 9216u;

    // Phase 1: batch_n x 18 (<= 108) (u, ot) tasks in parallel!
    // Stage-35: When nc >= p1_tasks (every core runs <= 1 task), expand w1 -> DS_L1_MXFP4_EXP_ADDR and
    // w3 -> kVfyL1W3Exp (DS_L1_SCRATCH_ADDR + 0x4000, disjoint from end-of-Phase-1 gather [0..0x1B00))
    // back-to-back, then run both MVMULs back-to-back to eliminate 2x g_tensix_mode thrashing per task!
    constexpr uint32_t kVfyL1W3Exp = DS_L1_SCRATCH_ADDR + 0x4000u; // 0x120000..0x14A800 (< 0x157000 NCRISC)
    const uint32_t p1_tasks = batch_n * DS_MOE_HIDDEN_TILES_CHIP;
    const bool dual_exp_p1 = (nc >= p1_tasks);
    for (uint32_t task = rank; task < p1_tasks; task += nc) {
        const uint32_t u = task / DS_MOE_HIDDEN_TILES_CHIP;
        const uint32_t ot = task - u * DS_MOE_HIDDEN_TILES_CHIP;
        const uint32_t slot_addr = slot_addrs[u];
        const int8_t sr = single_row[u];
        const uint32_t wr_bytes = (sr >= 0) ? 64u : h_task_bytes;
        auto *h_stg = (uint16_t *)(DS_L1_HC4_STREAMS_ADDR + 256u);

        if (slot_addr == 0u) {
            memset((void *)h_stg, 0, wr_bytes);
        } else if (sr >= 0) {
            const uint32_t x_row_l1 = h_norm_untiled_l1_addr + uint32_t(sr) * DS_DIM * 2u;
            if (dual_exp_p1) {
                run_mxfp4_expand_only(slot_addr, ot * 10u, 10u, 0u, DS_L1_MXFP4_EXP_ADDR);
                run_mxfp4_expand_only(slot_addr, 180u + ot * 10u, 10u, 0u, kVfyL1W3Exp);
                run_mxfp4_mm_only(10u, 0u, x_row_l1, DS_L1_OUT_RING_ADDR, 1u, 0u, DS_L1_MXFP4_EXP_ADDR);
                run_mxfp4_mm_only(10u, 0u, x_row_l1, DS_L1_OUT_RING_ADDR + 128u, 1u, 0u, kVfyL1W3Exp);
            } else {
                run_mxfp4_pages_mvmul_batched(slot_addr, ot * 10u, 10u, 0u, x_row_l1, DS_L1_OUT_RING_ADDR, 1u);
                run_mxfp4_pages_mvmul_batched(slot_addr, 180u + ot * 10u, 10u, 0u, x_row_l1,
                                              DS_L1_OUT_RING_ADDR + 128u, 1u);
            }
            mxfp4_swiglu_b1_o2(h_stg, (const float *)DS_L1_OUT_RING_ADDR,
                               (const float *)(DS_L1_OUT_RING_ADDR + 128u), weights[u][uint32_t(sr)]);
        } else {
            if (dual_exp_p1) {
                run_mxfp4_expand_only(slot_addr, ot * 10u, 10u, 0u, DS_L1_MXFP4_EXP_ADDR);
                run_mxfp4_expand_only(slot_addr, 180u + ot * 10u, 10u, 0u, kVfyL1W3Exp);
                run_mxfp4_mm_only(10u, 0u, h_norm_l1_addr, DS_L1_OUT_RING_ADDR, m_rows, 0u, DS_L1_MXFP4_EXP_ADDR);
                run_mxfp4_mm_only(10u, 0u, h_norm_l1_addr, DS_L1_OUT_RING_ADDR + 1024u, m_rows, 0u, kVfyL1W3Exp);
            } else {
                run_mxfp4_pages_mvmul_batched(slot_addr, ot * 10u, 10u, 0u, h_norm_l1_addr, DS_L1_OUT_RING_ADDR,
                                              m_rows);
                run_mxfp4_pages_mvmul_batched(slot_addr, 180u + ot * 10u, 10u, 0u, h_norm_l1_addr,
                                              DS_L1_OUT_RING_ADDR + 1024u, m_rows);
            }
            mxfp4_swiglu_o2(h_stg, (const float *)DS_L1_OUT_RING_ADDR, weights[u], m_rows);
        }
        FENCE();
        const uint32_t vc = rank & 3u;
        if (all_b1) {
            const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + u * 1152u + ot * 64u;
            if (rank == 0u) {
                memcpy((void *)dst_lead, (const void *)h_stg, 64u);
            } else if ((rank & 1u) == 0u) {
                noc0_write_sync(c.lead_coord, dst_lead, DS_L1_HC4_STREAMS_ADDR + 256u, 64u);
            } else {
                noc1_write_sync(c.lead_noc1_coord, dst_lead, DS_L1_HC4_STREAMS_ADDR + 256u, 64u, vc);
            }
        } else if (nc >= batch_n) {
            const uint32_t dst_owner = DS_L1_SCRATCH_ADDR + ot * h_task_bytes;
            if (rank == u) {
                memcpy((void *)dst_owner, (const void *)h_stg, wr_bytes);
            } else if ((rank & 1u) == 0u) {
                noc0_write_sync(c.all_coords[u], dst_owner, DS_L1_HC4_STREAMS_ADDR + 256u, wr_bytes);
            } else {
                noc1_write_sync(c.all_coords[u], dst_owner, DS_L1_HC4_STREAMS_ADDR + 256u, wr_bytes, vc);
            }
        } else {
            const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + task * h_task_bytes;
            if (rank == 0u) {
                memcpy((void *)dst_lead, (const void *)h_stg, wr_bytes);
            } else if ((rank & 1u) == 0u) {
                noc0_write_sync(c.lead_coord, dst_lead, DS_L1_HC4_STREAMS_ADDR + 256u, wr_bytes);
            } else {
                noc1_write_sync(c.lead_noc1_coord, dst_lead, DS_L1_HC4_STREAMS_ADDR + 256u, wr_bytes, vc);
            }
        }
    }
    sync_chip();

    // Stage-15B / Stage-9A: Pure-B1 waves mcast packed 1,152 B/expert directly (zero pack, 1 fewer sync, 8x less mcast!);
    // B8/mixed waves parallel-pack & tile h_all[batch_n] across batch_n cores into DS_L1_X_ACT_ADDR & mcast.
    if (all_b1) {
        if (rank == 0u) {
            noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_SCRATCH_ADDR, batch_n * 1152u, true);
        }
        sync_chip();
    } else if (nc >= batch_n) {
        if (rank < batch_n) {
            const uint32_t u = rank;
            const uint32_t dst_u = DS_L1_X_ACT_ADDR + u * 9216u;
            if (single_row[u] >= 0) {
                for (uint32_t ot = 0u; ot < DS_MOE_HIDDEN_TILES_CHIP; ++ot) {
                    const uint32_t src_addr = DS_L1_SCRATCH_ADDR + ot * h_task_bytes;
                    memcpy((void *)(dst_u + ot * 64u), (const void *)src_addr, 64u);
                }
            } else {
                for (uint32_t ot = 0u; ot < DS_MOE_HIDDEN_TILES_CHIP; ++ot) {
                    const auto *src = (const uint16_t *)(DS_L1_SCRATCH_ADDR + ot * h_task_bytes);
                    for (uint32_t b = 0u; b < m_rows; ++b) {
                        memcpy((void *)(kDspXUntiledL1 + (b * DS_MOE_HIDDEN_CHIP + ot * 32u) * 2u),
                               (const void *)(src + b * 32u), 64u);
                    }
                }
                dspark_tile_x_to_l1((const uint16_t *)kDspXUntiledL1, m_rows, DS_MOE_HIDDEN_CHIP, dst_u);
            }
            FENCE();
            if (rank > 0u) {
                const uint32_t xfer_b = (single_row[u] >= 0) ? 1152u : 9216u;
                if ((rank & 1u) == 0u) {
                    noc0_write_sync(c.lead_coord, dst_u, dst_u, xfer_b);
                } else {
                    noc1_write_sync(c.lead_noc1_coord, dst_u, dst_u, xfer_b, rank & 3u);
                }
            }
        }
        sync_chip();
        if (rank == 0u) {
            noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, batch_n * 9216u, false);
        }
        sync_chip();
    } else {
        if (rank == 0u) {
            for (uint32_t u = 0u; u < batch_n; ++u) {
                if (single_row[u] >= 0) {
                    for (uint32_t ot = 0u; ot < DS_MOE_HIDDEN_TILES_CHIP; ++ot) {
                        const uint32_t src_addr =
                            DS_L1_SCRATCH_ADDR + (u * DS_MOE_HIDDEN_TILES_CHIP + ot) * h_task_bytes;
                        memcpy((void *)(DS_L1_X_ACT_ADDR + u * 9216u + ot * 64u), (const void *)src_addr, 64u);
                    }
                } else {
                    for (uint32_t ot = 0u; ot < DS_MOE_HIDDEN_TILES_CHIP; ++ot) {
                        const auto *src = (const uint16_t *)(DS_L1_SCRATCH_ADDR +
                                                             (u * DS_MOE_HIDDEN_TILES_CHIP + ot) * h_task_bytes);
                        for (uint32_t b = 0u; b < m_rows; ++b) {
                            memcpy((void *)(kDspXUntiledL1 + (b * DS_MOE_HIDDEN_CHIP + ot * 32u) * 2u),
                                   (const void *)(src + b * 32u), 64u);
                        }
                    }
                    dspark_tile_x_to_l1((const uint16_t *)kDspXUntiledL1, m_rows, DS_MOE_HIDDEN_CHIP,
                                        DS_L1_X_ACT_ADDR + u * 9216u);
                }
            }
            FENCE();
            noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, batch_n * 9216u, false);
        }
        sync_chip();
    }

    if (nc >= 20u) {
        // Stage-9A + Stage-35: Fused single-wave Phase-2 with back-to-back dual-expand (w2_main -> EXP_ADDR,
        // w2_tail -> EXP_ADDR + 0x22000) then back-to-back MVMULs to eliminate Tensix mode thrashing!
        constexpr uint32_t kVfyL1W2TailExp = DS_L1_MXFP4_EXP_ADDR + 0x22000u; // 0x0F6000..0x0FA400 (< 0x10C000)
        const uint32_t max_u_wave = nc / 20u; // 6 on 120c -> 1 wave for all batch_n <= 6!
        const uint32_t pack_bytes = m_rows * 1024u;

        for (uint32_t u_base = 0u; u_base < batch_n; u_base += max_u_wave) {
            const uint32_t rem_u = batch_n - u_base;
            const uint32_t u_wave = (rem_u > max_u_wave) ? max_u_wave : rem_u;
            const uint32_t wave_tasks = u_wave * 20u;
            if (rank < wave_tasks) {
                const uint32_t u_local = rank / 20u;
                const uint32_t r = rank - u_local * 20u;
                const uint32_t u = u_base + u_local;
                const bool is_b1 = (single_row[u] >= 0);
                const uint32_t send_bytes = is_b1 ? 1024u : pack_bytes;
                if (slot_addrs[u] == 0u) {
                    memset((void *)DS_L1_SCRATCH_ADDR, 0, send_bytes);
                } else if (is_b1) {
                    run_mxfp4_expand_only(slot_addrs[u], 360u + r * 8u, 8u, 2u, DS_L1_MXFP4_EXP_ADDR);
                    run_mxfp4_expand_only(slot_addrs[u], 520u + r, 1u, 1u, kVfyL1W2TailExp);
                    run_mxfp4_mm_only(8u, 2u, DS_L1_X_ACT_ADDR + u * h_u_stride, DS_L1_OUT_RING_ADDR, 1u, 0u,
                                      DS_L1_MXFP4_EXP_ADDR);
                    memcpy((void *)DS_L1_SCRATCH_ADDR, (const void *)DS_L1_OUT_RING_ADDR, 1024u);
                    run_mxfp4_mm_only(1u, 1u, DS_L1_X_ACT_ADDR + u * h_u_stride + 1024u, DS_L1_OUT_RING_ADDR, 1u, 0u,
                                      kVfyL1W2TailExp);
                    add_f32_256_o2((float *)DS_L1_SCRATCH_ADDR, (const float *)DS_L1_OUT_RING_ADDR);
                } else {
                    run_mxfp4_expand_only(slot_addrs[u], 360u + r * 8u, 8u, 2u, DS_L1_MXFP4_EXP_ADDR);
                    run_mxfp4_expand_only(slot_addrs[u], 520u + r, 1u, 1u, kVfyL1W2TailExp);
                    run_mxfp4_mm_only(8u, 2u, DS_L1_X_ACT_ADDR + u * h_u_stride, DS_L1_OUT_RING_ADDR, m_rows, 0u,
                                      DS_L1_MXFP4_EXP_ADDR);
                    pack_w2_rows_o2((float *)DS_L1_SCRATCH_ADDR, (const float *)DS_L1_OUT_RING_ADDR, m_rows);
                    run_mxfp4_mm_only(1u, 1u, DS_L1_X_ACT_ADDR + u * h_u_stride + 8192u, DS_L1_OUT_RING_ADDR, m_rows,
                                      0u, kVfyL1W2TailExp);
                    pack_w2_rows_add_o2((float *)DS_L1_SCRATCH_ADDR, (const float *)DS_L1_OUT_RING_ADDR, m_rows);
                }
                FENCE();
                if (u_local > 0u) {
                    if ((u_local & 1u) == 0u) {
                        noc0_write_sync(c.all_coords[r], DS_L1_SCRATCH_ADDR + u_local * 6144u, DS_L1_SCRATCH_ADDR,
                                        send_bytes);
                    } else {
                        noc1_write_sync(c.all_coords[r], DS_L1_SCRATCH_ADDR + u_local * 6144u, DS_L1_SCRATCH_ADDR,
                                        send_bytes, rank & 3u);
                    }
                }
            }
            sync_chip();
            if (rank < 20u) {
                accum_w2_chunk_o2((float *)kDspL1FfnChunkAcc, (const float *)DS_L1_SCRATCH_ADDR, single_row + u_base,
                                  u_wave, m_rows);
                FENCE();
            }
            sync_chip();
        }
        return;
    }

    // Fallback for <20-core libttsim (8-core simulator, exercises both B1 & B8 paths!)
    const uint32_t p2_tasks = batch_n * 20u;
    for (uint32_t wbase = 0u; wbase < p2_tasks; wbase += nc) {
        const uint32_t grp = wbase + rank;
        if (grp < p2_tasks) {
            const uint32_t u = grp / 20u;
            const uint32_t q_base = (grp - u * 20u) * 8u;
            if (slot_addrs[u] == 0u) {
                memset((void *)DS_L1_OUT_RING_ADDR, 0, 16u * 512u);
            } else {
                const uint32_t mr = (single_row[u] >= 0) ? 1u : m_rows;
                run_mxfp4_pages_mvmul_batched(slot_addrs[u], 360u + q_base, 8u, 2u, DS_L1_X_ACT_ADDR + u * h_u_stride,
                                              DS_L1_OUT_RING_ADDR, mr);
            }
        }
        sync_chip();
        for (uint32_t b = 0u; b < m_rows; ++b) {
            if (grp < p2_tasks) {
                const uint32_t u = grp / 20u;
                const int8_t sr = single_row[u];
                if (sr < 0 || sr == int8_t(b)) {
                    const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + (grp - wbase) * 1024u;
                    if (sr >= 0) {
                        if (rank == 0u) {
                            memcpy((void *)dst_lead, (const void *)DS_L1_OUT_RING_ADDR, 1024u);
                        } else {
                            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_OUT_RING_ADDR, 1024u);
                        }
                    } else {
                        auto *row_stg = (float *)(DS_L1_HC4_STREAMS_ADDR + 256u);
                        for (uint32_t st = 0u; st < 16u; ++st) {
                            memcpy((void *)(row_stg + st * 16u),
                                   (const void *)(DS_L1_OUT_RING_ADDR + st * 512u + b * 64u), 64u);
                        }
                        FENCE();
                        if (rank == 0u) {
                            memcpy((void *)dst_lead, (const void *)row_stg, 1024u);
                        } else {
                            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_HC4_STREAMS_ADDR + 256u, 1024u);
                        }
                    }
                }
            }
            sync_chip();
            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[b], ffn_acc_scr_addr, DS_L1_Y_ADDR, DS_DIM * 4u);
                auto *acc = (float *)DS_L1_Y_ADDR;
                const uint32_t wend = ((wbase + nc) < p2_tasks) ? (wbase + nc) : p2_tasks;
                for (uint32_t g = wbase; g < wend; ++g) {
                    const uint32_t u = g / 20u;
                    if (single_row[u] >= 0 && single_row[u] != int8_t(b)) continue;
                    const uint32_t q_base = (g - u * 20u) * 8u;
                    const auto *eg = (const float *)(DS_L1_SCRATCH_ADDR + (g - wbase) * 1024u);
                    float *adst = acc + q_base * 32u;
                    for (uint32_t d = 0u; d < 256u; ++d) adst[d] += eg[d];
                }
                FENCE();
                noc0_write_sync(c.dram_noc0[b], ffn_acc_scr_addr, DS_L1_Y_ADDR, DS_DIM * 4u);
            }
            sync_chip();
        }
    }

    for (uint32_t wbase = 0u; wbase < p2_tasks; wbase += nc) {
        const uint32_t task = wbase + rank;
        if (task < p2_tasks) {
            const uint32_t u = task / 20u;
            const uint32_t r = task - u * 20u;
            if (slot_addrs[u] == 0u) {
                memset((void *)DS_L1_OUT_RING_ADDR, 0, 16u * 512u);
            } else {
                const bool is_b1 = (single_row[u] >= 0);
                run_mxfp4_pages_mvmul_batched(slot_addrs[u], 520u + r, 1u, 1u,
                                              DS_L1_X_ACT_ADDR + u * h_u_stride + (is_b1 ? 1024u : 8192u),
                                              DS_L1_OUT_RING_ADDR, is_b1 ? 1u : m_rows);
            }
        }
        sync_chip();
        for (uint32_t b = 0u; b < m_rows; ++b) {
            if (task < p2_tasks) {
                const uint32_t u = task / 20u;
                const int8_t sr = single_row[u];
                if (sr < 0 || sr == int8_t(b)) {
                    const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + (task - wbase) * 1024u;
                    if (sr >= 0) {
                        if (rank == 0u) {
                            memcpy((void *)dst_lead, (const void *)DS_L1_OUT_RING_ADDR, 1024u);
                        } else {
                            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_OUT_RING_ADDR, 1024u);
                        }
                    } else {
                        auto *row_stg = (float *)(DS_L1_HC4_STREAMS_ADDR + 256u);
                        for (uint32_t st = 0u; st < 16u; ++st) {
                            memcpy((void *)(row_stg + st * 16u),
                                   (const void *)(DS_L1_OUT_RING_ADDR + st * 512u + b * 64u), 64u);
                        }
                        FENCE();
                        if (rank == 0u) {
                            memcpy((void *)dst_lead, (const void *)row_stg, 1024u);
                        } else {
                            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_HC4_STREAMS_ADDR + 256u, 1024u);
                        }
                    }
                }
            }
            sync_chip();
            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[b], ffn_acc_scr_addr, DS_L1_Y_ADDR, DS_DIM * 4u);
                auto *acc = (float *)DS_L1_Y_ADDR;
                const uint32_t wend = ((wbase + nc) < p2_tasks) ? (wbase + nc) : p2_tasks;
                for (uint32_t t = wbase; t < wend; ++t) {
                    const uint32_t u = t / 20u;
                    if (single_row[u] >= 0 && single_row[u] != int8_t(b)) continue;
                    const uint32_t r = t - u * 20u;
                    const auto *et = (const float *)(DS_L1_SCRATCH_ADDR + (t - wbase) * 1024u);
                    float *adst = acc + r * 256u;
                    for (uint32_t d = 0u; d < 256u; ++d) adst[d] += et[d];
                }
                FENCE();
                noc0_write_sync(c.dram_noc0[b], ffn_acc_scr_addr, DS_L1_Y_ADDR, DS_DIM * 4u);
            }
            sync_chip();
        }
    }
}

// ============================================================================
// Multi-Row Engram Residual Injection (Layers 1 and 14, m_rows <= 6)
//   Stage-5H: Strip-major MVMUL + parallel m_rows-core -O2 paired-BF16 gate & val injection!
//   Host stages row r's [6144] BF16 lookup row on ch = r at embed_in_dram_addr (+0 L1, +16384 L14).
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_engram_layer_multi(uint32_t layer_idx, uint32_t m_rows) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const volatile DsLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const uint32_t scr = c.scratch_dram_addr;
    constexpr uint32_t kStreamRowBytes = 4u * DS_DIM * 2u;

    if (rank == 0u) {
        const uint32_t row_off = (layer_idx == 14u) ? 16384u : 0u;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            noc0_read_sync(c.dram_noc0[r], c.embed_in_dram_addr + row_off, kDspXUntiledL1 + r * 12288u, 12288u);
        }
    }
    sync_chip();

    const uint32_t dense_wfmt = (ld.flags & DS_LAYER_FLAG_BFP4_DENSE) ? 1u : 0u;
    const uint32_t part_ch_stride = 40u * (6144u / 16u) * ((dense_wfmt == 1u) ? 144u : 272u);
    float my_gates[4]{};

    for (uint32_t s = 0u; s < 4u; ++s) {
        dspark_mvmul_generic(ld.engram_wkv_addr + s * part_ch_stride, DS_DIM, 6144u, m_rows, dense_wfmt, kDspXUntiledL1,
                             DS_L1_SCRATCH_ADDR, false, (s == 0u), true);
        if (rank == 0u) {
            // DS_L1_NORM_W_ADDR (0x058000) is disjoint from DS_L1_X_ACT_ADDR (0x040000..0x058000 for k=6144)!
            noc0_read_sync(c.dram_noc0[0], ld.engram_gate_addr + s * DS_DIM * 4u, DS_L1_NORM_W_ADDR, DS_DIM * 4u);
            noc0_mcast_all(DS_L1_NORM_W_ADDR, DS_L1_NORM_W_ADDR, DS_DIM * 4u, false);
            noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, m_rows * DS_DIM * 4u, false);
        }
        sync_chip();
        if (rank < m_rows) {
            noc0_read_sync(c.dram_noc0[rank], scr + kDspScrXStreams + s * DS_DIM * 2u, DS_L1_Y_ADDR, DS_DIM * 2u);
            my_gates[s] = engram_gate_row_o2((const uint16_t *)DS_L1_Y_ADDR, (const float *)DS_L1_NORM_W_ADDR,
                                             (const float *)DS_L1_SCRATCH_ADDR, rank, m_rows);
        }
        sync_chip();
    }

    // Part 4 (value projection) -> parallel m_rows-core injection across 6 DRAM channels!
    dspark_mvmul_generic(ld.engram_wkv_addr + 4u * part_ch_stride, DS_DIM, 6144u, m_rows, dense_wfmt, kDspXUntiledL1,
                         DS_L1_SCRATCH_ADDR, false, false, true);
    if (rank == 0u) {
        noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, m_rows * DS_DIM * 4u, false);
    }
    sync_chip();
    if (rank < m_rows) {
        noc0_read_sync(c.dram_noc0[rank], scr + kDspScrXStreams, DS_L1_Y_ADDR, kStreamRowBytes);
        engram_add_val_row_o2((uint16_t *)DS_L1_Y_ADDR, (const float *)DS_L1_SCRATCH_ADDR, my_gates, rank, m_rows);
        FENCE();
        noc0_write_sync(c.dram_noc0[rank], scr + kDspScrXStreams, DS_L1_Y_ADDR, kStreamRowBytes);
    }
    sync_chip();
}

// ============================================================================
// Stage-11A / Stage-14A: Shared Tensix FPU Flash-MLA Attention Helpers
//   (BF16 SrcA wfmt=2/3, 2-phase HiFi2 — shared by decode verify & prefill32/256!)
// ============================================================================
// Tile one 16-key strip `st` of K_tiled ([32_kt][16_nn][16_kk] BF16 = 16 KiB) for wfmt=2 (transpose=1).
[[gnu::noinline, gnu::optimize("O2")]] static void pf32_tile_k_strip_o2(const uint16_t *kv_local, uint32_t st,
                                                                        uint32_t n_kv_all, uint16_t *dst) {
    const uint32_t k_base = st << 4;
    for (uint32_t kt = 0u; kt < 32u; ++kt) {
        const uint32_t d0 = kt << 4;
        for (uint32_t nn = 0u; nn < 16u; ++nn) {
            auto *row_d = (uint32_t *)(dst + (kt * 16u + nn) * 16u);
            const uint32_t k_idx = k_base + nn;
            if (k_idx < n_kv_all) {
                const auto *sr = (const uint32_t *)(kv_local + k_idx * DS_HEAD_DIM + d0);
                for (uint32_t c = 0u; c < 8u; ++c) {
                    row_d[c] = sr[c];
                }
            } else {
                for (uint32_t c = 0u; c < 8u; ++c) {
                    row_d[c] = 0u;
                }
            }
        }
    }
    FENCE();
}

// Tile one 16-dim strip `st` of V_tiled ([n_kv_strips][16_kk][16_dd] BF16) for wfmt=3 (transpose=0).
[[gnu::noinline, gnu::optimize("O2")]] static void pf32_tile_v_strip_o2(const uint16_t *kv_local, uint32_t st,
                                                                        uint32_t n_kv_all, uint32_t n_kv_strips,
                                                                        uint16_t *dst) {
    const uint32_t d0 = st << 4;
    for (uint32_t kt = 0u; kt < n_kv_strips; ++kt) {
        const uint32_t k_base = kt << 4;
        for (uint32_t kk = 0u; kk < 16u; ++kk) {
            auto *row_d = (uint32_t *)(dst + (kt * 16u + kk) * 16u);
            const uint32_t k_idx = k_base + kk;
            if (k_idx < n_kv_all) {
                const auto *sr = (const uint32_t *)(kv_local + k_idx * DS_HEAD_DIM + d0);
                for (uint32_t c = 0u; c < 8u; ++c) {
                    row_d[c] = sr[c];
                }
            } else {
                for (uint32_t c = 0u; c < 8u; ++c) {
                    row_d[c] = 0u;
                }
            }
        }
    }
    FENCE();
}

// Prepare B8-tiled Q ([32_kt][8_row][16_k] BF16) from strip-major [32_st][g_rows][16] FP32
// with exact BF16 rounding + RoPE on dims 448..511 (matches attn_head_compute_o2).
[[gnu::noinline, gnu::optimize("O2")]] static void pf32_prep_q_b8_o2(const float *q_strips_f32, uint32_t g_rows,
                                                                     const float cs32[][64], uint32_t r0,
                                                                     float *qh_tmp, uint16_t *q_tiled) {
    for (uint32_t i = 0u; i < g_rows; ++i) {
        for (uint32_t st = 0u; st < 32u; ++st) {
            const float *src = q_strips_f32 + (st * g_rows + i) * 16u;
            float *dst = qh_tmp + (st << 4);
            for (uint32_t j = 0u; j < 16u; ++j) {
                dst[j] = ds_math::bf16_to_f32(ds_math::f32_to_bf16(src[j]));
            }
        }
        const float *cs64 = cs32[r0 + i];
        apply_rope_64(qh_tmp + 448u, cs64, cs64 + 32u, false);
        for (uint32_t kt = 0u; kt < 32u; ++kt) {
            const float *src = qh_tmp + (kt << 4);
            auto *row_d = (uint32_t *)(q_tiled + (kt * 8u + i) * 16u);
            for (uint32_t j = 0u; j < 16u; j += 2u) {
                const uint32_t b0 = ds_math::f32_to_bf16(src[j + 0u]);
                const uint32_t b1 = ds_math::f32_to_bf16(src[j + 1u]);
                row_d[j >> 1] = b0 | (b1 << 16);
            }
        }
    }
    for (uint32_t i = g_rows; i < 8u; ++i) {
        for (uint32_t kt = 0u; kt < 32u; ++kt) {
            auto *row_d = (uint32_t *)(q_tiled + (kt * 8u + i) * 16u);
            for (uint32_t c = 0u; c < 8u; ++c) {
                row_d[c] = 0u;
            }
        }
    }
    FENCE();
}

// Causal SWA + Far masked softmax + sink over FPU Q@K^T output -> B8-tiled P ([n_kv_strips][8][16] BF16).
[[gnu::noinline, gnu::optimize("O2")]] static void pf32_attn_softmax_p_b8_o2(
    const float *scores_fpu, uint32_t g_rows, uint32_t r0, uint32_t pos_base, uint32_t layer_idx, uint32_t t_start_0,
    uint32_t n_swa_all, uint32_t n_kv_strips, float sink, float *pk_row, uint16_t *p_tiled) {
    constexpr float kAttnScale = 0.04419417382415922f; // 512^-0.5
    auto *p32 = (uint32_t *)p_tiled;
    const uint32_t total_u32 = n_kv_strips * 64u; // 128 BF16 = 64 uint32_t per tile
    for (uint32_t idx = 0u; idx < total_u32; ++idx) {
        p32[idx] = 0u;
    }

    for (uint32_t i = 0u; i < g_rows; ++i) {
        const uint32_t r = r0 + i;
        const uint32_t p_r = pos_base + r;
        const uint32_t t_start = (p_r >= (DS_SWA_WINDOW - 1u)) ? (p_r - (DS_SWA_WINDOW - 1u)) : 0u;
        const uint32_t n_swa = p_r - t_start + 1u;
        const uint32_t swa_a = t_start - t_start_0;
        const uint32_t swa_b = swa_a + n_swa;
        uint32_t n_far = 0u;
        if (layer_idx >= 2u) {
            const uint32_t comp_len = (layer_idx < 20u) ? ((p_r + 1u) >> 1) : (p_r + 1u);
            const uint32_t max_far = (160u > n_swa) ? (160u - n_swa) : 0u;
            n_far = (comp_len <= max_far) ? comp_len : max_far;
        }
        const uint32_t far_a = n_swa_all;
        const uint32_t far_b = n_swa_all + n_far;

        float lmax = sink;
        for (uint32_t k = swa_a; k < swa_b; ++k) {
            const float sc = scores_fpu[((k >> 4) * 8u + i) * 16u + (k & 15u)] * kAttnScale;
            pk_row[k] = sc;
            if (sc > lmax) lmax = sc;
        }
        for (uint32_t k = far_a; k < far_b; ++k) {
            const float sc = scores_fpu[((k >> 4) * 8u + i) * 16u + (k & 15u)] * kAttnScale;
            pk_row[k] = sc;
            if (sc > lmax) lmax = sc;
        }

        float lsum = ds_math::fast_exp(sink - lmax);
        for (uint32_t k = swa_a; k < swa_b; ++k) {
            const float pk = ds_math::fast_exp(pk_row[k] - lmax);
            pk_row[k] = pk;
            lsum += pk;
        }
        for (uint32_t k = far_a; k < far_b; ++k) {
            const float pk = ds_math::fast_exp(pk_row[k] - lmax);
            pk_row[k] = pk;
            lsum += pk;
        }

        const float inv = ds_math::fast_rcp(lsum);
        for (uint32_t k = swa_a; k < swa_b; ++k) {
            p_tiled[((k >> 4) * 8u + i) * 16u + (k & 15u)] = ds_math::f32_to_bf16(pk_row[k] * inv);
        }
        for (uint32_t k = far_a; k < far_b; ++k) {
            p_tiled[((k >> 4) * 8u + i) * 16u + (k & 15u)] = ds_math::f32_to_bf16(pk_row[k] * inv);
        }
    }
    FENCE();
}

// Unpack one row `i` from FPU P@V output ([32_st][8_row][16] FP32) -> inverse RoPE on 448..511 -> BF16[512].
[[gnu::noinline, gnu::optimize("O2")]] static void pf32_attn_unpack_o_row_o2(const float *o_fpu, uint32_t i,
                                                                             const float *cs64, float *oh_tmp,
                                                                             uint16_t *o_stg) {
    for (uint32_t st = 0u; st < 32u; ++st) {
        const float *src = o_fpu + (st * 8u + i) * 16u;
        float *dst = oh_tmp + (st << 4);
        for (uint32_t j = 0u; j < 16u; ++j) {
            dst[j] = src[j];
        }
    }
    apply_rope_64(oh_tmp + 448u, cs64, cs64 + 32u, true);
    auto *o32 = (uint32_t *)o_stg;
    for (uint32_t d = 0u; d < DS_HEAD_DIM; d += 2u) {
        const uint32_t b0 = ds_math::f32_to_bf16(oh_tmp[d + 0u]);
        const uint32_t b1 = ds_math::f32_to_bf16(oh_tmp[d + 1u]);
        o32[d >> 1] = b0 | (b1 << 16);
    }
    FENCE();
}

// ============================================================================
// Stage-16B: Multi-Core Flash-Decoding KV-Split Helpers (up to 96 active cores!)
// ============================================================================
struct alignas(16) VfyFpuSplitMeta {
    float lmax[6];
    float lsum[6];
    uint32_t valid[6];
    uint32_t _pad[2]; // 80 B (16B aligned)
};

struct alignas(16) VfyFpuSplitRow {
    float o[DS_HEAD_DIM]; // 2,048 B
    float lmax;           //     4 B
    float lsum;           //     4 B
    uint32_t valid;       //     4 B
    uint32_t _pad;        //     4 B -> 2,064 B (16B aligned)
};

// Tile a sub-chunk [kt0, kt0 + kt_cnt) of K-strip `st` ([kt_cnt][16_nn][16_kk] BF16) for wfmt=2.
[[gnu::noinline, gnu::optimize("O2")]] static void pf32_tile_k_chunk_o2(const uint16_t *kv_local, uint32_t st,
                                                                        uint32_t kt0, uint32_t kt_cnt,
                                                                        uint32_t n_kv_all, uint16_t *dst) {
    const uint32_t k_base = st << 4;
    for (uint32_t lkt = 0u; lkt < kt_cnt; ++lkt) {
        const uint32_t d0 = (kt0 + lkt) << 4;
        for (uint32_t nn = 0u; nn < 16u; ++nn) {
            auto *row_d = (uint32_t *)(dst + (lkt * 16u + nn) * 16u);
            const uint32_t k_idx = k_base + nn;
            if (k_idx < n_kv_all) {
                const auto *sr = (const uint32_t *)(kv_local + k_idx * DS_HEAD_DIM + d0);
                for (uint32_t c = 0u; c < 8u; ++c) {
                    row_d[c] = sr[c];
                }
            } else {
                for (uint32_t c = 0u; c < 8u; ++c) {
                    row_d[c] = 0u;
                }
            }
        }
    }
    FENCE();
}

// Tile K-tiles [kt0, kt1) of V D-strip `st` ([kt1 - kt0][16_kk][16_dd] BF16) for wfmt=3.
[[gnu::noinline, gnu::optimize("O2")]] static void pf32_tile_v_chunk_o2(const uint16_t *kv_local, uint32_t st,
                                                                        uint32_t kt0, uint32_t kt1, uint32_t n_kv_all,
                                                                        uint16_t *dst) {
    const uint32_t d0 = st << 4;
    for (uint32_t kt = kt0; kt < kt1; ++kt) {
        const uint32_t k_base = kt << 4;
        const uint32_t lkt = kt - kt0;
        for (uint32_t kk = 0u; kk < 16u; ++kk) {
            auto *row_d = (uint32_t *)(dst + (lkt * 16u + kk) * 16u);
            const uint32_t k_idx = k_base + kk;
            if (k_idx < n_kv_all) {
                const auto *sr = (const uint32_t *)(kv_local + k_idx * DS_HEAD_DIM + d0);
                for (uint32_t c = 0u; c < 8u; ++c) {
                    row_d[c] = sr[c];
                }
            } else {
                for (uint32_t c = 0u; c < 8u; ++c) {
                    row_d[c] = 0u;
                }
            }
        }
    }
    FENCE();
}

// Split-KV causal masked softmax over strips [strip0, strip0 + my_strips) -> normalized BF16 P_tiled
// ([my_strips_pad][8][16]) + per-row (lmax, lsum, valid) for exact online-softmax Flash-Decoding merge!
[[gnu::noinline, gnu::optimize("O2")]] static void pf32_attn_softmax_split_o2(
    const float *scores_fpu, uint32_t m_rows, uint32_t pos_base, uint32_t layer_idx, uint32_t t_start_0,
    uint32_t n_swa_all, uint32_t strip0, uint32_t my_strips, uint32_t my_strips_pad, bool has_sink, float sink,
    float *pk_row, uint16_t *p_tiled, VfyFpuSplitMeta *smeta) {
    constexpr float kAttnScale = 0.04419417382415922f; // 512^-0.5
    auto *p32 = (uint32_t *)p_tiled;
    const uint32_t total_u32 = my_strips_pad * 64u;
    for (uint32_t idx = 0u; idx < total_u32; ++idx) {
        p32[idx] = 0u;
    }

    const uint32_t k_lo = strip0 << 4;
    const uint32_t k_hi = (strip0 + my_strips) << 4;

    for (uint32_t i = 0u; i < m_rows; ++i) {
        const uint32_t p_r = pos_base + i;
        const uint32_t t_start = (p_r >= (DS_SWA_WINDOW - 1u)) ? (p_r - (DS_SWA_WINDOW - 1u)) : 0u;
        const uint32_t n_swa = p_r - t_start + 1u;
        const uint32_t swa_a = t_start - t_start_0;
        const uint32_t swa_b = swa_a + n_swa;
        uint32_t n_far = 0u;
        if (layer_idx >= 2u) {
            const uint32_t comp_len = (layer_idx < 20u) ? ((p_r + 1u) >> 1) : (p_r + 1u);
            const uint32_t max_far = (160u > n_swa) ? (160u - n_swa) : 0u;
            n_far = (comp_len <= max_far) ? comp_len : max_far;
        }
        const uint32_t far_a = n_swa_all;
        const uint32_t far_b = n_swa_all + n_far;

        const uint32_t s_a = (swa_a > k_lo) ? swa_a : k_lo;
        const uint32_t s_b = (swa_b < k_hi) ? swa_b : k_hi;
        const uint32_t f_a = (far_a > k_lo) ? far_a : k_lo;
        const uint32_t f_b = (far_b < k_hi) ? far_b : k_hi;

        if (!has_sink && s_a >= s_b && f_a >= f_b) {
            smeta->lmax[i] = -1.0e30f;
            smeta->lsum[i] = 0.0f;
            smeta->valid[i] = 0u;
            continue;
        }

        float lmax = has_sink ? sink : -1.0e30f;
        for (uint32_t k = s_a; k < s_b; ++k) {
            const uint32_t lk = k - k_lo;
            const float sc = scores_fpu[((lk >> 4) * 8u + i) * 16u + (lk & 15u)] * kAttnScale;
            pk_row[lk] = sc;
            if (sc > lmax) lmax = sc;
        }
        for (uint32_t k = f_a; k < f_b; ++k) {
            const uint32_t lk = k - k_lo;
            const float sc = scores_fpu[((lk >> 4) * 8u + i) * 16u + (lk & 15u)] * kAttnScale;
            pk_row[lk] = sc;
            if (sc > lmax) lmax = sc;
        }

        float lsum = has_sink ? ds_math::fast_exp(sink - lmax) : 0.0f;
        for (uint32_t k = s_a; k < s_b; ++k) {
            const uint32_t lk = k - k_lo;
            const float pk = ds_math::fast_exp(pk_row[lk] - lmax);
            pk_row[lk] = pk;
            lsum += pk;
        }
        for (uint32_t k = f_a; k < f_b; ++k) {
            const uint32_t lk = k - k_lo;
            const float pk = ds_math::fast_exp(pk_row[lk] - lmax);
            pk_row[lk] = pk;
            lsum += pk;
        }

        smeta->lmax[i] = lmax;
        smeta->lsum[i] = lsum;
        smeta->valid[i] = 1u;

        const float inv = ds_math::fast_rcp(lsum);
        for (uint32_t k = s_a; k < s_b; ++k) {
            const uint32_t lk = k - k_lo;
            p_tiled[((lk >> 4) * 8u + i) * 16u + (lk & 15u)] = ds_math::f32_to_bf16(pk_row[lk] * inv);
        }
        for (uint32_t k = f_a; k < f_b; ++k) {
            const uint32_t lk = k - k_lo;
            p_tiled[((lk >> 4) * 8u + i) * 16u + (lk & 15u)] = ds_math::f32_to_bf16(pk_row[lk] * inv);
        }
    }
    FENCE();
}

// Pack one row `r` from FPU P@V output ([32_st][8_row][16] FP32) into contiguous VfyFpuSplitRow.
[[gnu::noinline, gnu::optimize("O2")]] static void pf32_attn_pack_split_row_o2(const float *o_fpu, uint32_t r,
                                                                               float lmax, float lsum, uint32_t valid,
                                                                               VfyFpuSplitRow *dst) {
    dst->lmax = lmax;
    dst->lsum = lsum;
    dst->valid = valid;
    dst->_pad = 0u;
    if (valid != 0u) {
        for (uint32_t st = 0u; st < 32u; ++st) {
            const float *src = o_fpu + (st * 8u + r) * 16u;
            float *d = dst->o + (st << 4);
            for (uint32_t j = 0u; j < 16u; ++j) {
                d[j] = src[j];
            }
        }
    }
    FENCE();
}

// Exact FP32 online-softmax Flash-Decoding merge of k_splits VfyFpuSplitRow partials -> inv-RoPE -> BF16[512].
[[gnu::noinline, gnu::optimize("O2")]] static void pf32_attn_merge_row_o2(const VfyFpuSplitRow *parts,
                                                                          uint32_t k_splits, const float *cs64,
                                                                          float *oh_tmp, uint16_t *o_stg) {
    float gmax = -1.0e30f;
    for (uint32_t s = 0u; s < k_splits; ++s) {
        if (parts[s].valid != 0u && parts[s].lmax > gmax) {
            gmax = parts[s].lmax;
        }
    }
    float w[6];
    float tot = 0.0f;
    for (uint32_t s = 0u; s < k_splits; ++s) {
        if (parts[s].valid != 0u) {
            const float ws = ds_math::fast_exp(parts[s].lmax - gmax) * parts[s].lsum;
            w[s] = ws;
            tot += ws;
        } else {
            w[s] = 0.0f;
        }
    }
    const float inv_tot = ds_math::fast_rcp(tot);
    bool first = true;
    for (uint32_t s = 0u; s < k_splits; ++s) {
        if (parts[s].valid == 0u) {
            continue;
        }
        const float sc = w[s] * inv_tot;
        const float *po = parts[s].o;
        if (first) {
            for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                oh_tmp[d] = sc * po[d];
            }
            first = false;
        } else {
            for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                oh_tmp[d] += sc * po[d];
            }
        }
    }
    apply_rope_64(oh_tmp + 448u, cs64, cs64 + 32u, true);
    auto *o32 = (uint32_t *)o_stg;
    for (uint32_t d = 0u; d < DS_HEAD_DIM; d += 2u) {
        const uint32_t b0 = ds_math::f32_to_bf16(oh_tmp[d + 0u]);
        const uint32_t b1 = ds_math::f32_to_bf16(oh_tmp[d + 1u]);
        o32[d >> 1] = b0 | (b1 << 16);
    }
    FENCE();
}

// ============================================================================
// Multi-Row Causal MLA Attention + Far-KV Compressors (m_rows <= 6)
//   Outputs [m_rows, 5120] FP32 (post-ERISC1 All-Reduce) at DS_L1_SCRATCH_ADDR.
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_layer_attn_multi(uint32_t layer_idx, uint32_t pos_base,
                                                                         uint32_t m_rows) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const volatile DsLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.scratch_dram_addr;
    const bool use_far_rope = (layer_idx >= 2u);
    const bool is_far_src = (ld.flags & DS_LAYER_FLAG_HAS_FAR_SRC) != 0u;
    const bool is_ratio2 = (ld.flags & DS_LAYER_FLAG_FAR_RATIO2) != 0u;

    struct alignas(16) VfyAttnMeta {
        uint32_t pos_base;
        uint32_t m_rows;
        uint32_t layer_idx;
        uint32_t swa_ring_addr;
        uint32_t far_addr;
        uint32_t q_scr_addr;
        uint32_t _pad[2];
        float sinks[DS_ATTN_HEADS_CHIP];
        float cs32[6][64]; // [0..31] = cos32, [32..63] = sin32
    };
    static_assert(sizeof(VfyAttnMeta) <= 4096u, "VfyAttnMeta fits in DS_L1_HC4_STREAMS_ADDR");

    // 1. Tile h_norm[0..m_rows-1] (ALREADY in Lead Core 0's kDspXUntiledL1!) & mcast ONCE to DS_L1_X_ACT_ADDR (80 KiB)
    const uint32_t t_qa0 = wall_clock();
    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], ld.attn_meta_addr, DS_L1_ATTN_META_ADDR, 7424u);
    }
    dspark_tile_x_strided_parallel(kDspXUntiledL1, DS_DIM, m_rows, DS_DIM, DS_L1_X_ACT_ADDR);

    // 2. Optional Far-KV Compressor (layers 2, 8, 14, 20) in ONE pass for all m_rows rows!
    if (is_far_src) {
        constexpr uint32_t kCompMatCh = 4u * (DS_DIM / 16u) * 272u; // 348,160 B/ch
        dspark_mvmul_generic(ld.far_proj_addr, DS_HEAD_DIM, DS_DIM, m_rows, 0u, kDspXUntiledL1, DS_L1_SCRATCH_ADDR,
                             false, false);
        if (is_ratio2) {
            dspark_mvmul_generic(ld.far_proj_addr + kCompMatCh, DS_HEAD_DIM, DS_DIM, m_rows, 0u, kDspXUntiledL1,
                                 DS_L1_SCRATCH_ADDR + 0x4000u, false, false);
            if (rank == 0u) {
                const uint32_t norm_dram = ld.far_proj_addr + 2u * kCompMatCh;
                noc0_read_sync(c.dram_noc0[0], norm_dram, DS_L1_NORM_W_ADDR, DS_HEAD_DIM * 4u);
                const auto *cnw = (const float *)DS_L1_NORM_W_ADDR;

                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const uint32_t p = pos_base + r;
                    const uint32_t half_dram = far_kv_half_ring_addr(scr, layer_idx, p);
                    const auto *kv_cur = (const float *)(DS_L1_SCRATCH_ADDR + r * DS_HEAD_DIM * 4u);
                    const auto *gt_cur = (const float *)(DS_L1_SCRATCH_ADDR + 0x4000u + r * DS_HEAD_DIM * 4u);
                    if ((p & 1u) == 0u) {
                        memcpy((void *)DS_L1_Y_ADDR, (const void *)kv_cur, DS_HEAD_DIM * 4u);
                        memcpy((void *)(DS_L1_Y_ADDR + DS_HEAD_DIM * 4u), (const void *)gt_cur, DS_HEAD_DIM * 4u);
                        FENCE();
                        noc0_write_sync(c.dram_noc0[0], half_dram, DS_L1_Y_ADDR, DS_HEAD_DIM * 8u);
                    } else {
                        noc0_read_sync(c.dram_noc0[0], half_dram, DS_L1_Y_ADDR, DS_HEAD_DIM * 8u);
                        const auto *kv_prev = (const float *)DS_L1_Y_ADDR;
                        const auto *gt_prev = (const float *)(DS_L1_Y_ADDR + DS_HEAD_DIM * 4u);
                        auto *pooled = (float *)(DS_L1_Y_ADDR + 0x2000u);
                        float sq = 0.0f;
                        for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                            const float sh = ds_math::fast_sigmoid(gt_prev[d] - gt_cur[d]);
                            const float v = ds_math::bf16_to_f32(
                                ds_math::f32_to_bf16(kv_cur[d] + sh * (kv_prev[d] - kv_cur[d])));
                            pooled[d] = v;
                            sq += v * v;
                        }
                        const float inv_rms = ds_math::fast_rsqrt(sq * (1.0f / float(DS_HEAD_DIM)) + 1.0e-20f);
                        for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                            pooled[d] = pooled[d] * inv_rms * cnw[d];
                        }
                        float fc[32], fs[32];
                        compute_rope_sincos(p - 1u, true, fc, fs);
                        apply_rope_64(pooled + 448u, fc, fs, false);
                        auto *stg = (uint16_t *)(DS_L1_Y_ADDR + 0x3000u);
                        for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                            stg[d] = ds_math::f32_to_bf16(pooled[d]);
                        }
                        FENCE();
                        const uint32_t fslot = p >> 1;
                        noc0_write_sync(c.dram_noc0[fslot & 7u], ld.far_kv_addr + (fslot >> 3) * 1024u,
                                        DS_L1_Y_ADDR + 0x3000u, 1024u);
                    }
                }
            }
            sync_chip();
        } else {
            // ratio == 1 (layer 20): norm(wkv(x)) -> Far-RoPE(p) -> far_kv_addr[p]
            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[0], ld.far_proj_addr + kCompMatCh, DS_L1_NORM_W_ADDR, DS_HEAD_DIM * 4u);
                const auto *cnw = (const float *)DS_L1_NORM_W_ADDR;
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const uint32_t p = pos_base + r;
                    const auto *kv_cur = (const float *)(DS_L1_SCRATCH_ADDR + r * DS_HEAD_DIM * 4u);
                    auto *lat = (float *)(DS_L1_Y_ADDR + 0x2000u);
                    float sq = 0.0f;
                    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                        const float v = ds_math::bf16_to_f32(ds_math::f32_to_bf16(kv_cur[d]));
                        lat[d] = v;
                        sq += v * v;
                    }
                    const float inv_rms = ds_math::fast_rsqrt(sq * (1.0f / float(DS_HEAD_DIM)) + 1.0e-20f);
                    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                        lat[d] = lat[d] * inv_rms * cnw[d];
                    }
                    float fc[32], fs[32];
                    compute_rope_sincos(p, true, fc, fs);
                    apply_rope_64(lat + 448u, fc, fs, false);
                    auto *stg = (uint16_t *)(DS_L1_Y_ADDR + 0x3000u);
                    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                        stg[d] = ds_math::f32_to_bf16(lat[d]);
                    }
                    FENCE();
                    noc0_write_sync(c.dram_noc0[p & 7u], ld.far_kv_addr + (p >> 3) * 1024u, DS_L1_Y_ADDR + 0x3000u,
                                    1024u);
                }
            }
            sync_chip();
        }
    }

    // 3. Fused wq_a (80 cores) + wkv (32 cores) in ONE 112-core BFP8 MVMUL pass (strip-major 1-packet gather!)
    if (nc >= 112u) {
        if (rank < 80u) {
            dspark_mvmul_core(ld.attn_wq_a_addr, 1280u, DS_DIM, m_rows, 0u, DS_L1_X_ACT_ADDR, DS_L1_SCRATCH_ADDR, rank,
                              80u, false, true);
        } else if (rank < 112u) {
            dspark_mvmul_core(ld.attn_wkv_addr, DS_HEAD_DIM, DS_DIM, m_rows, 0u, DS_L1_X_ACT_ADDR,
                              DS_L1_SCRATCH_ADDR + 0x8000u, rank - 80u, 32u, false, true);
        }
        sync_chip();
    } else {
        dspark_mvmul_generic(ld.attn_wq_a_addr, 1280u, DS_DIM, m_rows, 0u, kDspXUntiledL1, DS_L1_SCRATCH_ADDR, false,
                             false, true);
        dspark_mvmul_generic(ld.attn_wkv_addr, DS_HEAD_DIM, DS_DIM, m_rows, 0u, kDspXUntiledL1,
                             DS_L1_SCRATCH_ADDR + 0x8000u, false, false, true);
    }

    // 4. Parallel m_rows-core q_norm -> qr[m_rows, 1280] BF16 + kv_norm + RoPE -> swa_ring!
    if (rank == 0u) {
        noc0_mcast_all(DS_L1_ATTN_META_ADDR, DS_L1_ATTN_META_ADDR, (1280u + 512u) * 4u, false);
        noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, m_rows * 1280u * 4u, false);
        noc0_mcast_all(DS_L1_SCRATCH_ADDR + 0x8000u, DS_L1_SCRATCH_ADDR + 0x8000u, m_rows * DS_HEAD_DIM * 4u, false);
    }
    sync_chip();
    if (rank < m_rows) {
        const auto *qn_w = (const float *)DS_L1_ATTN_META_ADDR;
        const auto *kvn_w = (const float *)(DS_L1_ATTN_META_ADDR + 1280u * 4u);
        auto *meta = (VfyAttnMeta *)DS_L1_HC4_STREAMS_ADDR;
        if (rank == 0u) {
            meta->pos_base = pos_base;
            meta->m_rows = m_rows;
            meta->layer_idx = layer_idx;
            meta->swa_ring_addr = ld.swa_ring_addr;
            uint32_t far_addr = 0u;
            if (layer_idx >= 2u) {
                const uint32_t src_l = (layer_idx < 8u) ? 2u : (layer_idx < 14u) ? 8u : (layer_idx < 20u) ? 14u : 20u;
                far_addr = layer_desc(src_l).far_kv_addr;
            }
            meta->far_addr = far_addr;
            meta->q_scr_addr = scr + kDspScrQAll;
            meta->_pad[0] = 0u;
            meta->_pad[1] = 0u;
            const auto *sinks_src = (const float *)(DS_L1_ATTN_META_ADDR + (1280u + 512u) * 4u) + c.chip_rank * 16u;
            for (uint32_t h = 0u; h < DS_ATTN_HEADS_CHIP; ++h) {
                meta->sinks[h] = sinks_src[h];
            }
        }
        auto *qr_dst = (uint16_t *)(kDspXUntiledL1 + rank * 1280u * 2u);
        auto *kv_stg = (uint16_t *)(DS_L1_Y_ADDR + 0x1000u);
        float *cs_dst = meta->cs32[rank];
        q_kv_norm_rope_row_o2((const float *)DS_L1_SCRATCH_ADDR, (const float *)(DS_L1_SCRATCH_ADDR + 0x8000u), rank,
                              m_rows, qn_w, kvn_w, pos_base + rank, use_far_rope, (float *)DS_L1_Y_ADDR, qr_dst, kv_stg,
                              cs_dst);
        FENCE();
        const uint32_t slot = (pos_base + rank) % DS_SWA_RING;
        uint32_t wr0_issued = PHYS_RD32(kNoc0WrAck);
        uint32_t wr1_issued = PHYS_RD32(kNoc1WrAck);
        noc0_write_async(c.dram_noc0[slot & 7u], ld.swa_ring_addr + (slot >> 3) * 1024u, DS_L1_Y_ADDR + 0x1000u, 1024u,
                         9u);
        ++wr0_issued;
        if (rank > 0u) {
            const uint32_t cs_off = uint32_t((uintptr_t)cs_dst - DS_L1_HC4_STREAMS_ADDR);
            if ((rank & 1u) == 0u) {
                noc0_write_async(c.lead_coord, kDspXUntiledL1 + rank * 1280u * 2u, kDspXUntiledL1 + rank * 1280u * 2u,
                                 1280u * 2u, 9u);
                ++wr0_issued;
                noc0_write_async(c.lead_coord, DS_L1_HC4_STREAMS_ADDR + cs_off, DS_L1_HC4_STREAMS_ADDR + cs_off, 256u,
                                 9u);
                ++wr0_issued;
            } else {
                noc1_write_async(c.lead_noc1_coord, kDspXUntiledL1 + rank * 1280u * 2u,
                                 kDspXUntiledL1 + rank * 1280u * 2u, 1280u * 2u, 9u, rank & 3u);
                ++wr1_issued;
                noc1_write_async(c.lead_noc1_coord, DS_L1_HC4_STREAMS_ADDR + cs_off, DS_L1_HC4_STREAMS_ADDR + cs_off,
                                 256u, 9u, rank & 3u);
                ++wr1_issued;
            }
        }
        noc0_wait_wr_ack(wr0_issued, 9u);
        if ((rank & 1u) != 0u) {
            noc1_wait_wr_ack(wr1_issued, 9u);
        }
    }
    sync_chip();
    if (rank == 0u) {
        noc0_mcast_all(DS_L1_HC4_STREAMS_ADDR, DS_L1_HC4_STREAMS_ADDR, sizeof(VfyAttnMeta), false);
    }

    // 5. wq_b ([8192, 1280]/chip) for all m_rows -> DS_L1_SCRATCH_ADDR (<= 192 KiB), strip-major 1-packet gather!
    const uint32_t dense_wfmt = (ld.flags & DS_LAYER_FLAG_BFP4_DENSE) ? 1u : 0u;
    const uint32_t dense_tile_b = (dense_wfmt == 1u) ? 144u : 272u;
    const uint32_t t_qb0 = wall_clock();
    if (rank == 0u) {
        g_attn_qa_cycles += uint64_t(t_qb0 - t_qa0);
    }
    dspark_mvmul_generic(ld.attn_wq_b_addr, 8192u, 1280u, m_rows, dense_wfmt, kDspXUntiledL1, DS_L1_SCRATCH_ADDR, false,
                         true, true);

    const auto &meta = *(const VfyAttnMeta *)DS_L1_HC4_STREAMS_ADDR;
    const uint32_t t_start_0 =
        (meta.pos_base >= (DS_SWA_WINDOW - 1u)) ? (meta.pos_base - (DS_SWA_WINDOW - 1u)) : 0u;
    const uint32_t n_swa_all = (meta.pos_base + meta.m_rows - 1u) - t_start_0 + 1u;
    uint32_t n_far_all = 0u;
    if (meta.layer_idx >= 2u) {
        for (uint32_t r = 0u; r < meta.m_rows; ++r) {
            const uint32_t p_r = meta.pos_base + r;
            const uint32_t ts_r = (p_r >= (DS_SWA_WINDOW - 1u)) ? (p_r - (DS_SWA_WINDOW - 1u)) : 0u;
            const uint32_t ns_r = p_r - ts_r + 1u;
            const uint32_t comp_len = (meta.layer_idx < 20u) ? ((p_r + 1u) >> 1) : (p_r + 1u);
            const uint32_t max_far = (160u > ns_r) ? (160u - ns_r) : 0u;
            const uint32_t nf_r = (comp_len <= max_far) ? comp_len : max_far;
            if (nf_r > n_far_all) n_far_all = nf_r;
        }
    }
    const uint32_t n_kv_all = n_swa_all + n_far_all;
    const bool use_fpu_attn = (m_rows >= 2u && n_kv_all >= 16u && n_kv_all <= 192u);
    const uint32_t n_kv_16 = (n_kv_all + 15u) >> 4; // 1..12 actual 16-key strips

    // Stage-16B: Flash-Decoding KV-Split across 32..96 cores (k_splits in {2, 4, 6})!
    uint32_t k_splits = 1u;
    uint32_t my_strips = 4u;
    if (use_fpu_attn && nc >= 8u) {
        if (n_kv_16 >= 9u) {
            k_splits = 6u;
            my_strips = 2u; // 6 * 2 = 12 strips (192 keys), 96 cores on 120c!
        } else if (n_kv_16 >= 5u) {
            k_splits = 4u;
            my_strips = 2u; // 4 * 2 = 8 strips (128 keys), 64 cores on 120c!
        } else if (n_kv_16 >= 3u) {
            k_splits = 4u;
            my_strips = 1u; // 4 * 1 = 4 strips (64 keys), 64 cores on 120c!
        } else {
            k_splits = 2u;
            my_strips = 1u; // 2 * 1 = 2 strips (32 keys), 32 cores on 120c!
        }
    }
    const uint32_t heads_per_pass =
        (k_splits > 1u) ? (((nc / k_splits) >= DS_ATTN_HEADS_CHIP) ? DS_ATTN_HEADS_CHIP : (nc / k_splits)) : nc;
    const uint32_t num_passes = (k_splits > 1u) ? ((DS_ATTN_HEADS_CHIP + heads_per_pass - 1u) / heads_per_pass) : 1u;

    // Stage-14A / 16B FPU Flash-MLA L1 layout inside DS_L1_X_ACT_ADDR (160 KiB, 100% dead during Step 6!):
    //   +0x00000..+0x08000 (32 KiB): q_tiled[local_h][32][8][16] BF16 (8 KiB/head)
    //   +0x08000..+0x0E000 (24 KiB): p_tiled[pass][4][8][16] BF16 (1 KiB/pass <= 16 KiB, or 3 KiB/head if unsplit)
    //   +0x0E000..+0x10000 ( 8 KiB): VfyFpuSplitMeta[pass] (80 B/pass <= 1,280 B)
    //   +0x10000..+0x14000 (16 KiB): q_raw_tmp (<= 12 KiB single contiguous NOC0 read of head h's 32 strips)
    //   +0x14000..+0x14800 ( 2 KiB): qh_tmp / oh_tmp[512] FP32
    //   +0x15000..+0x15400 ( 1 KiB): pk_row[192] FP32
    //   +0x16000..+0x17800 ( 6 KiB): o_stg[r_slot][512] BF16 (up to 6 rows async writeback!)
    constexpr uint32_t kFpuQTiledAddr = DS_L1_X_ACT_ADDR + 0x00000u;
    constexpr uint32_t kFpuPSavedAddr = DS_L1_X_ACT_ADDR + 0x08000u;
    constexpr uint32_t kFpuSplitMetaAddr = DS_L1_X_ACT_ADDR + 0x0E000u;
    constexpr uint32_t kFpuQRawTmpAddr = DS_L1_X_ACT_ADDR + 0x10000u;
    constexpr uint32_t kFpuQhTmpAddr = DS_L1_X_ACT_ADDR + 0x14000u;
    constexpr uint32_t kFpuPkRowAddr = DS_L1_X_ACT_ADDR + 0x15000u;
    constexpr uint32_t kFpuOStgAddr = DS_L1_X_ACT_ADDR + 0x16000u;
    // Multi-pass Q_tiled staging on Lead Core 0 (ONLY when num_passes > 1, e.g. 8-core sim; 128 KiB disjoint!)
    constexpr uint32_t kFpuQLeadStageAddr = DS_L1_Y_ADDR + 0x20000u;

    const uint32_t total_q_tasks = m_rows * DS_ATTN_HEADS_CHIP;
    const uint32_t cph = (nc >= 96u && m_rows >= 2u && m_rows <= 3u) ? ((m_rows == 2u) ? 3u : 2u) : 1u;
    const uint32_t total_attn_tasks = total_q_tasks * cph;
    const bool direct_q_l1 = (nc >= total_attn_tasks);

    if (use_fpu_attn) {
        // Stage-14A/16B: Head-owner cores read their 32 contiguous strips (<= 12 KiB in ONE NOC0 read!),
        // prep B8-tiled Q (8 KiB) into kFpuQTiledAddr, and distribute to k_splits-1 sibling cores in parallel!
        const uint32_t head_q_bytes = 32u * m_rows * 64u;
        if (k_splits > 1u && num_passes == 1u) {
            // Fast 1-pass 120-core silicon path: rank = h * k_splits (sp == 0) preps & sends Q_tiled to siblings!
            if (rank < DS_ATTN_HEADS_CHIP * k_splits && (rank % k_splits) == 0u) {
                const uint32_t h = rank / k_splits;
                const float *q_src = nullptr;
                if (rank == 0u) {
                    q_src = (const float *)(DS_L1_SCRATCH_ADDR + h * head_q_bytes);
                } else {
                    noc0_read_sync(c.lead_coord, DS_L1_SCRATCH_ADDR + h * head_q_bytes, kFpuQRawTmpAddr, head_q_bytes);
                    q_src = (const float *)kFpuQRawTmpAddr;
                }
                pf32_prep_q_b8_o2(q_src, m_rows, meta.cs32, 0u, (float *)kFpuQhTmpAddr, (uint16_t *)kFpuQTiledAddr);
                const uint32_t wr_start = PHYS_RD32(kNoc0WrAck);
                uint32_t wr_issued = wr_start;
                for (uint32_t s = 1u; s < k_splits; ++s) {
                    noc0_write_async(c.all_coords[rank + s], kFpuQTiledAddr, kFpuQTiledAddr, 8192u, 9u, s & 3u);
                    ++wr_issued;
                }
                if (wr_issued != wr_start) {
                    noc0_wait_wr_ack(wr_issued, 9u);
                }
            }
            sync_chip();
        } else if (k_splits > 1u) {
            // Multi-pass path (8-core libttsim): prep all 16 heads' Q_tiled into Lead Core 0's kFpuQLeadStageAddr!
            for (uint32_t h = rank; h < DS_ATTN_HEADS_CHIP; h += nc) {
                const float *q_src = nullptr;
                if (rank == 0u) {
                    q_src = (const float *)(DS_L1_SCRATCH_ADDR + h * head_q_bytes);
                } else {
                    noc0_read_sync(c.lead_coord, DS_L1_SCRATCH_ADDR + h * head_q_bytes, kFpuQRawTmpAddr, head_q_bytes);
                    q_src = (const float *)kFpuQRawTmpAddr;
                }
                pf32_prep_q_b8_o2(q_src, m_rows, meta.cs32, 0u, (float *)kFpuQhTmpAddr, (uint16_t *)kFpuQTiledAddr);
                if (rank == 0u) {
                    memcpy((void *)(kFpuQLeadStageAddr + h * 8192u), (const void *)kFpuQTiledAddr, 8192u);
                } else {
                    noc0_write_sync(c.lead_coord, kFpuQLeadStageAddr + h * 8192u, kFpuQTiledAddr, 8192u);
                }
            }
            sync_chip();
        } else {
            uint32_t local_h = 0u;
            for (uint32_t h = rank; h < DS_ATTN_HEADS_CHIP; h += nc, ++local_h) {
                const float *q_src = nullptr;
                if (rank == 0u) {
                    q_src = (const float *)(DS_L1_SCRATCH_ADDR + h * head_q_bytes);
                } else {
                    noc0_read_sync(c.lead_coord, DS_L1_SCRATCH_ADDR + h * head_q_bytes, kFpuQRawTmpAddr, head_q_bytes);
                    q_src = (const float *)kFpuQRawTmpAddr;
                }
                pf32_prep_q_b8_o2(q_src, m_rows, meta.cs32, 0u, (float *)kFpuQhTmpAddr,
                                  (uint16_t *)(kFpuQTiledAddr + local_h * 8192u));
            }
            sync_chip();
        }
    } else if (direct_q_l1) {
        if (rank < total_attn_tasks) {
            const uint32_t rh = (cph == 1u) ? rank : (rank / cph);
            const uint32_t r = rh >> 4;
            const uint32_t h = rh & 15u;
            const uint32_t st_base = h * 32u;
            if (rank == 0u) {
                for (uint32_t s = 0u; s < 32u; ++s) {
                    memcpy((void *)(DS_L1_Q_F32_ADDR + s * 64u),
                           (const void *)(DS_L1_SCRATCH_ADDR + ((st_base + s) * m_rows + r) * 64u), 64u);
                }
            } else {
                const uint32_t vc = rank & 3u;
                uint32_t q_rd = PHYS_RD32(kNoc0RdResp);
                for (uint32_t s = 0u; s < 32u; ++s) {
                    noc0_read_chunked(c.lead_coord, DS_L1_SCRATCH_ADDR + ((st_base + s) * m_rows + r) * 64u,
                                      DS_L1_Q_F32_ADDR + s * 64u, 64u, 0u, vc, q_rd);
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - q_rd) < 0 || !noc_id_idle(kNoc0, 0u)) {
                }
            }
        }
        sync_chip();
    } else {
        if (rank == 0u) {
            for (uint32_t r = 0u; r < m_rows; ++r) {
                for (uint32_t h = 0u; h < DS_ATTN_HEADS_CHIP; ++h) {
                    const uint32_t idx = r * DS_ATTN_HEADS_CHIP + h;
                    const uint32_t st_base = h * 32u;
                    for (uint32_t s = 0u; s < 32u; ++s) {
                        memcpy((void *)(DS_L1_Q_F32_ADDR + s * 64u),
                               (const void *)(DS_L1_SCRATCH_ADDR + ((st_base + s) * m_rows + r) * 64u), 64u);
                    }
                    FENCE();
                    noc0_write_sync(c.dram_noc0[idx & 7u], scr + kDspScrQAll + (idx >> 3) * 2048u,
                                    DS_L1_Q_F32_ADDR, 2048u);
                }
            }
        }
        sync_chip();
    }
    if (rank == 0u) {
        g_attn_qb_cycles += uint64_t(wall_clock() - t_qb0);
    }

    // 6. Parallel Causal Attention: Lead Core 0 loads shared MLA KV cache ONCE & mcasts (96x less GDDR6 traffic!),
    //    then runs Stage-14A Tensix FPU Flash-MLA (wfmt=2/3 BF16 SrcA) when m_rows >= 2 && 16 <= n_kv_all <= 192,
    //    or falls back to Dual-RISC scalar attention otherwise!
    const uint32_t t_ac0 = wall_clock();
    {
        auto *qh = (float *)DS_L1_Q_F32_ADDR;
        auto *scores = (float *)(DS_L1_SCRATCH_ADDR + 0x0000u);
        const uint32_t kv_local = DS_L1_SCRATCH_ADDR + 0x1000u; // up to 192 * 1024 = 192 KiB <= 232 KiB!

        if (rank == 0u) {
            uint32_t kv_rd_issued = PHYS_RD32(kNoc0RdResp);
            for (uint32_t j = 0u; j < n_swa_all; ++j) {
                const uint32_t sl = (t_start_0 + j) % DS_SWA_RING;
                noc0_read_chunked(c.dram_noc0[sl & 7u], meta.swa_ring_addr + (sl >> 3) * 1024u,
                                  kv_local + j * 1024u, 1024u, 0u, j & 3u, kv_rd_issued);
            }
            for (uint32_t fk = 0u; fk < n_far_all; ++fk) {
                noc0_read_chunked(c.dram_noc0[fk & 7u], meta.far_addr + (fk >> 3) * 1024u,
                                  kv_local + (n_swa_all + fk) * 1024u, 1024u, 0u, fk & 3u, kv_rd_issued);
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - kv_rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
            }
            FENCE();
            noc0_mcast_all(kv_local, kv_local, n_kv_all * 1024u, false);
        }
        sync_chip();

        if (use_fpu_attn && k_splits > 1u) {
            // Stage-16B: Multi-Core Flash-Decoding KV-Split (32..96 active cores!) + 48-core K-tile + 64-core V-tile!
            const uint32_t k_total_strips = k_splits * my_strips;                      // 2, 4, 8, or 12
            const uint32_t my_strips_pad = (my_strips + 3u) & ~3u;                     // 4
            const uint32_t v_k_tiles = k_total_strips + (my_strips_pad - my_strips);   // 5, 7, 10, or 14 (<= 14 -> 224 KiB!)
            const uint32_t v_strip_b = v_k_tiles * 512u;

            // 6a. Parallel 4x-split K_tiled (k_total_strips * 4 <= 48 cores x 4 KiB) -> DS_L1_MXFP4_EXP_ADDR & mcast!
            const uint32_t k_tasks = k_total_strips << 2;
            {
                const uint32_t wr0_start = PHYS_RD32(kNoc0WrAck);
                const uint32_t wr1_start = PHYS_RD32(kNoc1WrAck);
                uint32_t wr0_issued = wr0_start;
                uint32_t wr1_issued = wr1_start;
                for (uint32_t task = rank; task < k_tasks; task += nc) {
                    const uint32_t st = task >> 2;
                    const uint32_t kt0 = (task & 3u) << 3;
                    const uint32_t dst_ch = DS_L1_MXFP4_EXP_ADDR + st * 16384u + kt0 * 512u;
                    pf32_tile_k_chunk_o2((const uint16_t *)kv_local, st, kt0, 8u, n_kv_all, (uint16_t *)dst_ch);
                    if (rank > 0u) {
                        if ((rank & 1u) == 0u) {
                            noc0_write_async(c.lead_coord, dst_ch, dst_ch, 4096u, 9u, task & 3u);
                            ++wr0_issued;
                        } else {
                            noc1_write_async(c.lead_noc1_coord, dst_ch, dst_ch, 4096u, 9u, task & 3u);
                            ++wr1_issued;
                        }
                    }
                }
                if (wr0_issued != wr0_start) {
                    noc0_wait_wr_ack(wr0_issued, 9u);
                }
                if (wr1_issued != wr1_start) {
                    noc1_wait_wr_ack(wr1_issued, 9u);
                }
            }
            sync_chip();
            if (rank == 0u) {
                noc0_mcast_all(DS_L1_MXFP4_EXP_ADDR, DS_L1_MXFP4_EXP_ADDR, k_total_strips * 16384u, false);
            }
            sync_chip();

            // 6b. Pass 1: Split-KV Q @ K^T (Tensix FPU wfmt=2, my_strips <= 2!) + Split Softmax -> P_tiled + SplitMeta!
            for (uint32_t pass = 0u; pass < num_passes; ++pass) {
                const uint32_t h_base = pass * heads_per_pass;
                const uint32_t rem_h = DS_ATTN_HEADS_CHIP - h_base;
                const uint32_t cur_heads = (rem_h < heads_per_pass) ? rem_h : heads_per_pass;
                if (rank < cur_heads * k_splits) {
                    const uint32_t h_loc = rank / k_splits;
                    const uint32_t sp = rank - h_loc * k_splits;
                    const uint32_t h = h_base + h_loc;
                    const uint32_t strip0 = sp * my_strips;
                    if (num_passes > 1u) {
                        if (rank == 0u) {
                            memcpy((void *)kFpuQTiledAddr, (const void *)(kFpuQLeadStageAddr + h * 8192u), 8192u);
                        } else {
                            noc0_read_sync(c.lead_coord, kFpuQLeadStageAddr + h * 8192u, kFpuQTiledAddr, 8192u);
                        }
                    }
                    setup_mvmul_cfg(2u, 8u);
                    volatile DsBfp8MvmulDesc &md = mm_desc();
                    md.num_strips = my_strips;
                    md.k_tiles = 32u;
                    md.chunk_tiles = 16u;
                    md.x_l1_addr = kFpuQTiledAddr;
                    md.w_ring_base = DS_L1_MXFP4_EXP_ADDR + strip0 * 16384u;
                    md.w_ring_stride = 16384u;
                    md.w_ring_mask = 0xFFFFFFFFu;
                    md.out_ring_base = DS_L1_OUT_RING_ADDR;
                    md.out_ring_stride = 512u;
                    md.preloaded_w = 1u;
                    md.m_rows = 8u;
                    md.wfmt = 2u;
                    md.row_groups = 1u;
                    md.x_grp_bytes = 0u;
                    FENCE();
                    run_workers(DS_WCMD_BFP8_MVMUL);

                    pf32_attn_softmax_split_o2(
                        (const float *)DS_L1_OUT_RING_ADDR, m_rows, meta.pos_base, meta.layer_idx, t_start_0, n_swa_all,
                        strip0, my_strips, my_strips_pad, (sp == 0u), meta.sinks[h], (float *)kFpuPkRowAddr,
                        (uint16_t *)(kFpuPSavedAddr + pass * 1024u),
                        (VfyFpuSplitMeta *)(kFpuSplitMetaAddr + pass * sizeof(VfyFpuSplitMeta)));
                }
            }
            sync_chip();

            // 6c. Parallel 64-core V_tiled (32 D-strips x 2 halves <= 3.5 KiB/core) -> DS_L1_MXFP4_EXP_ADDR & mcast!
            {
                const uint32_t mid_kt = v_k_tiles >> 1;
                const uint32_t wr0_start = PHYS_RD32(kNoc0WrAck);
                const uint32_t wr1_start = PHYS_RD32(kNoc1WrAck);
                uint32_t wr0_issued = wr0_start;
                uint32_t wr1_issued = wr1_start;
                for (uint32_t task = rank; task < 64u; task += nc) {
                    const uint32_t st = task >> 1;
                    const uint32_t kt0 = ((task & 1u) == 0u) ? 0u : mid_kt;
                    const uint32_t kt1 = ((task & 1u) == 0u) ? mid_kt : v_k_tiles;
                    const uint32_t dst_ch = DS_L1_MXFP4_EXP_ADDR + st * v_strip_b + kt0 * 512u;
                    pf32_tile_v_chunk_o2((const uint16_t *)kv_local, st, kt0, kt1, n_kv_all, (uint16_t *)dst_ch);
                    if (rank > 0u) {
                        if ((rank & 1u) == 0u) {
                            noc0_write_async(c.lead_coord, dst_ch, dst_ch, (kt1 - kt0) * 512u, 9u, task & 3u);
                            ++wr0_issued;
                        } else {
                            noc1_write_async(c.lead_noc1_coord, dst_ch, dst_ch, (kt1 - kt0) * 512u, 9u, task & 3u);
                            ++wr1_issued;
                        }
                    }
                }
                if (wr0_issued != wr0_start) {
                    noc0_wait_wr_ack(wr0_issued, 9u);
                }
                if (wr1_issued != wr1_start) {
                    noc1_wait_wr_ack(wr1_issued, 9u);
                }
            }
            sync_chip();
            if (rank == 0u) {
                noc0_mcast_all(DS_L1_MXFP4_EXP_ADDR, DS_L1_MXFP4_EXP_ADDR, 32u * v_strip_b, false);
            }
            sync_chip();

            // 6d. Pass 2: Split-KV P @ V (Tensix FPU wfmt=3, k_tiles=4!) + Row-Parallel Distributed Merge -> Lead L1!
            //     Uses DS_L1_MXFP4_RING_ADDR (80 KiB, 100% idle during attn!) for incoming partials (+0x0000)
            //     and outgoing staging (+0xC000), disjoint from V_tiled so zero extra barrier before send!
            constexpr uint32_t kSplitInBase = DS_L1_MXFP4_RING_ADDR + 0x0000u;
            constexpr uint32_t kSplitOutBase = DS_L1_MXFP4_RING_ADDR + 0xC000u;
            for (uint32_t pass = 0u; pass < num_passes; ++pass) {
                const uint32_t h_base = pass * heads_per_pass;
                const uint32_t rem_h = DS_ATTN_HEADS_CHIP - h_base;
                const uint32_t cur_heads = (rem_h < heads_per_pass) ? rem_h : heads_per_pass;
                const bool active = (rank < cur_heads * k_splits);
                const uint32_t h_loc = active ? (rank / k_splits) : 0u;
                const uint32_t sp = active ? (rank - h_loc * k_splits) : 0u;
                const uint32_t h = h_base + h_loc;

                if (active) {
                    const uint32_t strip0 = sp * my_strips;
                    setup_mvmul_cfg(3u, 8u);
                    volatile DsBfp8MvmulDesc &md = mm_desc();
                    md.num_strips = 32u;
                    md.k_tiles = my_strips_pad;
                    md.chunk_tiles = my_strips_pad;
                    md.x_l1_addr = kFpuPSavedAddr + pass * 1024u;
                    md.w_ring_base = DS_L1_MXFP4_EXP_ADDR + strip0 * 512u;
                    md.w_ring_stride = v_strip_b;
                    md.w_ring_mask = 0xFFFFFFFFu;
                    md.out_ring_base = DS_L1_OUT_RING_ADDR;
                    md.out_ring_stride = 512u;
                    md.preloaded_w = 1u;
                    md.m_rows = 8u;
                    md.wfmt = 3u;
                    md.row_groups = 1u;
                    md.x_grp_bytes = 0u;
                    FENCE();
                    run_workers(DS_WCMD_BFP8_MVMUL);

                    const auto &smeta = *(const VfyFpuSplitMeta *)(kFpuSplitMetaAddr + pass * sizeof(VfyFpuSplitMeta));
                    const uint32_t wr_start = PHYS_RD32(kNoc0WrAck);
                    uint32_t wr_issued = wr_start;
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        const uint32_t owner_sp = r % k_splits;
                        const uint32_t r_slot = r / k_splits;
                        const uint32_t dst_addr = kSplitInBase + (r_slot * k_splits + sp) * sizeof(VfyFpuSplitRow);
                        if (sp == owner_sp) {
                            pf32_attn_pack_split_row_o2((const float *)DS_L1_OUT_RING_ADDR, r, smeta.lmax[r],
                                                        smeta.lsum[r], smeta.valid[r], (VfyFpuSplitRow *)dst_addr);
                        } else {
                            const uint32_t src_addr = kSplitOutBase + r * sizeof(VfyFpuSplitRow);
                            pf32_attn_pack_split_row_o2((const float *)DS_L1_OUT_RING_ADDR, r, smeta.lmax[r],
                                                        smeta.lsum[r], smeta.valid[r], (VfyFpuSplitRow *)src_addr);
                            noc0_write_async(c.all_coords[h_loc * k_splits + owner_sp], dst_addr, src_addr,
                                             sizeof(VfyFpuSplitRow), 9u, r & 3u);
                            ++wr_issued;
                        }
                    }
                    if (wr_issued != wr_start) {
                        noc0_wait_wr_ack(wr_issued, 9u);
                    }
                }
                sync_chip();

                // Row-parallel merge: each core (h_loc, sp) merges its owned rows r = sp, sp + k_splits, ...
                if (active) {
                    const uint32_t wr0_start = PHYS_RD32(kNoc0WrAck);
                    const uint32_t wr1_start = PHYS_RD32(kNoc1WrAck);
                    uint32_t wr0_issued = wr0_start;
                    uint32_t wr1_issued = wr1_start;
                    uint32_t r_slot = 0u;
                    for (uint32_t r = sp; r < m_rows; r += k_splits, ++r_slot) {
                        const auto *parts =
                            (const VfyFpuSplitRow *)(kSplitInBase + (r_slot * k_splits) * sizeof(VfyFpuSplitRow));
                        const uint32_t stg_addr = kFpuOStgAddr + r_slot * 1024u;
                        pf32_attn_merge_row_o2(parts, k_splits, meta.cs32[r], (float *)kFpuQhTmpAddr,
                                               (uint16_t *)stg_addr);
                        const uint32_t dst_lead = DS_L1_Y_ADDR + r * 16384u + h * 1024u;
                        if (rank == 0u) {
                            memcpy((void *)dst_lead, (const void *)stg_addr, 1024u);
                        } else if ((rank & 1u) == 0u) {
                            noc0_write_async(c.lead_coord, dst_lead, stg_addr, 1024u, 9u, r & 3u);
                            ++wr0_issued;
                        } else {
                            noc1_write_async(c.lead_noc1_coord, dst_lead, stg_addr, 1024u, 9u, r & 3u);
                            ++wr1_issued;
                        }
                    }
                    if (wr0_issued != wr0_start) {
                        noc0_wait_wr_ack(wr0_issued, 9u);
                    }
                    if (wr1_issued != wr1_start) {
                        noc1_wait_wr_ack(wr1_issued, 9u);
                    }
                }
                sync_chip();
            }
        } else if (use_fpu_attn) {
            const uint32_t n_kv_pad = (n_kv_all + 63u) & ~63u; // 64, 128, or 192
            const uint32_t n_kv_strips = n_kv_pad >> 4;        // 4, 8, or 12 (multiple of 4)

            // 6a. Parallel tile K_tiled (n_kv_strips <= 12 strips x 16 KiB) -> DS_L1_MXFP4_EXP_ADDR & mcast!
            for (uint32_t st = rank; st < n_kv_strips; st += nc) {
                const uint32_t dst_st = DS_L1_MXFP4_EXP_ADDR + st * 16384u;
                pf32_tile_k_strip_o2((const uint16_t *)kv_local, st, n_kv_all, (uint16_t *)dst_st);
                if (rank > 0u) {
                    if ((rank & 1u) == 0u) {
                        noc0_write_sync(c.lead_coord, dst_st, dst_st, 16384u);
                    } else {
                        noc1_write_sync(c.lead_noc1_coord, dst_st, dst_st, 16384u, rank & 3u);
                    }
                }
            }
            sync_chip();
            if (rank == 0u) {
                noc0_mcast_all(DS_L1_MXFP4_EXP_ADDR, DS_L1_MXFP4_EXP_ADDR, n_kv_strips * 16384u, false);
            }
            sync_chip();

            // 6b. Pass 1: Q @ K^T (Tensix FPU wfmt=2, rg=1) + Masked Softmax -> P_tiled in local L1!
            uint32_t local_h = 0u;
            for (uint32_t h = rank; h < DS_ATTN_HEADS_CHIP; h += nc, ++local_h) {
                setup_mvmul_cfg(2u, 8u);
                volatile DsBfp8MvmulDesc &md = mm_desc();
                md.num_strips = n_kv_strips;
                md.k_tiles = 32u;
                md.chunk_tiles = 16u;
                md.x_l1_addr = kFpuQTiledAddr + local_h * 8192u;
                md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
                md.w_ring_stride = 16384u;
                md.w_ring_mask = 0xFFFFFFFFu;
                md.out_ring_base = DS_L1_OUT_RING_ADDR;
                md.out_ring_stride = 512u;
                md.preloaded_w = 1u;
                md.m_rows = 8u;
                md.wfmt = 2u;
                md.row_groups = 1u;
                md.x_grp_bytes = 0u;
                FENCE();
                run_workers(DS_WCMD_BFP8_MVMUL);

                pf32_attn_softmax_p_b8_o2((const float *)DS_L1_OUT_RING_ADDR, m_rows, 0u, meta.pos_base,
                                          meta.layer_idx, t_start_0, n_swa_all, n_kv_strips, meta.sinks[h],
                                          (float *)kFpuPkRowAddr,
                                          (uint16_t *)(kFpuPSavedAddr + local_h * 3072u));
            }
            sync_chip();

            // 6c. Parallel tile V_tiled (32 strips x n_kv_strips * 512 B) -> DS_L1_MXFP4_EXP_ADDR & mcast!
            const uint32_t v_strip_b = n_kv_strips * 512u;
            for (uint32_t st = rank; st < 32u; st += nc) {
                const uint32_t dst_st = DS_L1_MXFP4_EXP_ADDR + st * v_strip_b;
                pf32_tile_v_strip_o2((const uint16_t *)kv_local, st, n_kv_all, n_kv_strips, (uint16_t *)dst_st);
                if (rank > 0u) {
                    if ((rank & 1u) == 0u) {
                        noc0_write_sync(c.lead_coord, dst_st, dst_st, v_strip_b);
                    } else {
                        noc1_write_sync(c.lead_noc1_coord, dst_st, dst_st, v_strip_b, rank & 3u);
                    }
                }
            }
            sync_chip();
            if (rank == 0u) {
                noc0_mcast_all(DS_L1_MXFP4_EXP_ADDR, DS_L1_MXFP4_EXP_ADDR, 32u * v_strip_b, false);
            }
            sync_chip();

            // 6d. Pass 2: P @ V (Tensix FPU wfmt=3, rg=1) -> inverse RoPE -> BF16 -> Lead Core 0 DS_L1_Y_ADDR!
            local_h = 0u;
            for (uint32_t h = rank; h < DS_ATTN_HEADS_CHIP; h += nc, ++local_h) {
                setup_mvmul_cfg(3u, 8u);
                volatile DsBfp8MvmulDesc &md = mm_desc();
                md.num_strips = 32u;
                md.k_tiles = n_kv_strips;
                md.chunk_tiles = n_kv_strips;
                md.x_l1_addr = kFpuPSavedAddr + local_h * 3072u;
                md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
                md.w_ring_stride = v_strip_b;
                md.w_ring_mask = 0xFFFFFFFFu;
                md.out_ring_base = DS_L1_OUT_RING_ADDR;
                md.out_ring_stride = 512u;
                md.preloaded_w = 1u;
                md.m_rows = 8u;
                md.wfmt = 3u;
                md.row_groups = 1u;
                md.x_grp_bytes = 0u;
                FENCE();
                run_workers(DS_WCMD_BFP8_MVMUL);

                for (uint32_t r = 0u; r < m_rows; ++r) {
                    pf32_attn_unpack_o_row_o2((const float *)DS_L1_OUT_RING_ADDR, r, meta.cs32[r],
                                              (float *)kFpuQhTmpAddr, (uint16_t *)kFpuOStgAddr);
                    const uint32_t dst_lead = DS_L1_Y_ADDR + r * 16384u + h * 1024u;
                    if (rank == 0u) {
                        memcpy((void *)dst_lead, (const void *)kFpuOStgAddr, 1024u);
                    } else if ((rank & 1u) == 0u) {
                        noc0_write_sync(c.lead_coord, dst_lead, kFpuOStgAddr, 1024u);
                    } else {
                        noc1_write_sync(c.lead_noc1_coord, dst_lead, kFpuOStgAddr, 1024u, rank & 3u);
                    }
                }
            }
            sync_chip();
        } else if (cph == 1u) {
            for (uint32_t task = rank; task < total_q_tasks; task += nc) {
                const uint32_t r = task >> 4;
                const uint32_t h = task & 15u;
                const uint32_t p_r = meta.pos_base + r;
                const uint32_t t_start = (p_r >= (DS_SWA_WINDOW - 1u)) ? (p_r - (DS_SWA_WINDOW - 1u)) : 0u;
                const uint32_t n_swa = p_r - t_start + 1u;
                uint32_t n_far = 0u;
                if (meta.layer_idx >= 2u) {
                    const uint32_t comp_len = (meta.layer_idx < 20u) ? ((p_r + 1u) >> 1) : (p_r + 1u);
                    const uint32_t max_far = (160u > n_swa) ? (160u - n_swa) : 0u;
                    n_far = (comp_len <= max_far) ? comp_len : max_far;
                }

                if (!direct_q_l1) {
                    noc0_read_sync(c.dram_noc0[task & 7u], meta.q_scr_addr + (task >> 3) * 2048u, DS_L1_Q_F32_ADDR, 2048u);
                }
                const auto *kv_swa_base = (const uint8_t *)(kv_local + (t_start - t_start_0) * 1024u);
                const auto *kv_far_base = (const uint8_t *)(kv_local + n_swa_all * 1024u);
                attn_head_compute_o2(qh, kv_swa_base, n_swa, kv_far_base, n_far, meta.sinks[h], meta.cs32[r], scores,
                                     (float *)DS_L1_FFN_ACC_ADDR, (uint16_t *)DS_L1_H_NORM_ADDR);
                FENCE();
                const uint32_t dst_lead = DS_L1_Y_ADDR + r * 16384u + h * 1024u;
                if (rank == 0u) {
                    memcpy((void *)dst_lead, (const void *)DS_L1_H_NORM_ADDR, 1024u);
                } else if ((rank & 1u) == 0u) {
                    noc0_write_sync(c.lead_coord, dst_lead, DS_L1_H_NORM_ADDR, 1024u);
                } else {
                    noc1_write_sync(c.lead_noc1_coord, dst_lead, DS_L1_H_NORM_ADDR, 1024u, rank & 3u);
                }
            }
            sync_chip();
        } else {
            // Stage-6A Split-KV Parallel attn_core: cph=3 for m_rows=2 (96 cores), cph=2 for m_rows=3 (96 cores).
            // Uses DS_L1_OUT_RING_ADDR (64 KiB, idle during attn_core) for 3 x 2,304 B = 6,912 B chunk partials!
            constexpr uint32_t kPartStride = 0x900u; // 2,304 B (>= 2,064 B, 16B aligned)
            if (rank < total_attn_tasks) {
                const uint32_t rh = rank / cph;
                const uint32_t chunk = rank - rh * cph;
                const uint32_t r = rh >> 4;
                const uint32_t h = rh & 15u;
                const uint32_t p_r = meta.pos_base + r;
                const uint32_t t_start = (p_r >= (DS_SWA_WINDOW - 1u)) ? (p_r - (DS_SWA_WINDOW - 1u)) : 0u;
                const uint32_t n_swa = p_r - t_start + 1u;
                uint32_t n_far = 0u;
                if (meta.layer_idx >= 2u) {
                    const uint32_t comp_len = (meta.layer_idx < 20u) ? ((p_r + 1u) >> 1) : (p_r + 1u);
                    const uint32_t max_far = (160u > n_swa) ? (160u - n_swa) : 0u;
                    n_far = (comp_len <= max_far) ? comp_len : max_far;
                }
                const uint32_t n_kv = n_swa + n_far;
                const uint32_t k0 = (chunk * n_kv) / cph;
                const uint32_t k1 = ((chunk + 1u) * n_kv) / cph;
                const uint32_t slot_addr = DS_L1_OUT_RING_ADDR + chunk * kPartStride;
                const auto *kv_swa_base = (const uint8_t *)(kv_local + (t_start - t_start_0) * 1024u);
                const auto *kv_far_base = (const uint8_t *)(kv_local + n_swa_all * 1024u);
                attn_head_chunk_o2(qh, kv_swa_base, n_swa, kv_far_base, k0, k1, (chunk == 0u), meta.sinks[h],
                                   meta.cs32[r], scores, (VfyAttnChunkPartial *)slot_addr);
                FENCE();
                if (chunk > 0u) {
                    noc0_write_sync(c.all_coords[rh * cph], slot_addr, slot_addr, sizeof(VfyAttnChunkPartial));
                }
            }
            sync_chip();

            // Phase 2: m_rows * 16 head-owner cores (rank = rh * cph) merge their cph partials in parallel!
            if (rank < total_attn_tasks && (rank % cph) == 0u) {
                const uint32_t rh = rank / cph;
                const uint32_t r = rh >> 4;
                const uint32_t h = rh & 15u;
                attn_head_merge_o2(DS_L1_OUT_RING_ADDR, kPartStride, cph, meta.cs32[r],
                                   (float *)DS_L1_FFN_ACC_ADDR, (uint16_t *)DS_L1_H_NORM_ADDR);
                FENCE();
                const uint32_t dst_lead = DS_L1_Y_ADDR + r * 16384u + h * 1024u;
                if (rank == 0u) {
                    memcpy((void *)dst_lead, (const void *)DS_L1_H_NORM_ADDR, 1024u);
                } else if ((rank & 1u) == 0u) {
                    noc0_write_sync(c.lead_coord, dst_lead, DS_L1_H_NORM_ADDR, 1024u);
                } else {
                    noc1_write_sync(c.lead_noc1_coord, dst_lead, DS_L1_H_NORM_ADDR, 1024u, rank & 3u);
                }
            }
            sync_chip();
        }
    }
    if (rank == 0u) {
        g_attn_core_cycles += uint64_t(wall_clock() - t_ac0);
    }

    // 7. Fused 120-core block-diagonal wo_a (grp 0 on cores 0..59 + grp 1 on cores 60..119 in ONE pass!),
    //    with strip-major gather + parallel m_rows-core -O2 BF16 conversion!
    const uint32_t t_wo0 = wall_clock();
    const uint32_t e_wo0 = g_eth_cycles;
    constexpr uint32_t kWoAOutL1 = kDspXUntiledL1; // 24 KiB <= 96 KiB
    const uint32_t grp1_x_off = (m_rows <= 1u) ? 8192u : 0x10000u;
    if (m_rows > 1u && nc >= 32u) {
        if (rank == 0u) {
            noc0_mcast_all(DS_L1_Y_ADDR, DS_L1_Y_ADDR, m_rows * 16384u, false);
        }
        sync_chip();
        if (rank < 32u) {
            const uint32_t grp = rank >> 4;
            const uint32_t gr = rank & 15u;
            const uint32_t src_addr = DS_L1_Y_ADDR + grp * 8192u;
            const uint32_t dst_addr = DS_L1_X_ACT_ADDR + grp * grp1_x_off + gr * 4096u;
            dspark_tile_x_strided_to_l1((const uint16_t *)src_addr + (gr << 8), 8192u, m_rows, 256u, dst_addr);
            if (rank > 0u) {
                if ((rank & 1u) == 0u) {
                    noc0_write_sync(c.lead_coord, dst_addr, dst_addr, 4096u);
                } else {
                    noc1_write_sync(c.lead_noc1_coord, dst_addr, dst_addr, 4096u, rank & 3u);
                }
            }
        }
        sync_chip();
        if (rank == 0u) {
            noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, 2u * grp1_x_off, false);
        }
        sync_chip();
    } else {
        if (rank == 0u) {
            dspark_tile_x_strided_to_l1((const uint16_t *)DS_L1_Y_ADDR, 8192u, m_rows, 4096u, DS_L1_X_ACT_ADDR);
            dspark_tile_x_strided_to_l1((const uint16_t *)(DS_L1_Y_ADDR + 8192u), 8192u, m_rows, 4096u,
                                        DS_L1_X_ACT_ADDR + grp1_x_off);
            noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, 2u * grp1_x_off, false);
        }
        sync_chip();
    }

    const uint32_t wo_a_grp1_off = 8u * (256u * dense_tile_b);
    if (nc >= 120u) {
        if (rank < 60u) {
            dspark_mvmul_core(ld.attn_wo_a_addr, 1024u, 4096u, m_rows, dense_wfmt, DS_L1_X_ACT_ADDR, DS_L1_SCRATCH_ADDR,
                              rank, 60u, false, true);
        } else if (rank < 120u) {
            dspark_mvmul_core(ld.attn_wo_a_addr + wo_a_grp1_off, 1024u, 4096u, m_rows, dense_wfmt,
                              DS_L1_X_ACT_ADDR + grp1_x_off, DS_L1_SCRATCH_ADDR + 0x8000u, rank - 60u, 60u, false,
                              true);
        }
        sync_chip();
    } else {
        dspark_mvmul_core(ld.attn_wo_a_addr, 1024u, 4096u, m_rows, dense_wfmt, DS_L1_X_ACT_ADDR, DS_L1_SCRATCH_ADDR,
                          rank, nc, false, true);
        sync_chip();
        dspark_mvmul_core(ld.attn_wo_a_addr + wo_a_grp1_off, 1024u, 4096u, m_rows, dense_wfmt,
                          DS_L1_X_ACT_ADDR + grp1_x_off, DS_L1_SCRATCH_ADDR + 0x8000u, rank, nc, false, true);
        sync_chip();
    }

    if (rank == 0u) {
        noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, m_rows * 1024u * 4u, false);
        noc0_mcast_all(DS_L1_SCRATCH_ADDR + 0x8000u, DS_L1_SCRATCH_ADDR + 0x8000u, m_rows * 1024u * 4u, false);
    }
    sync_chip();
    if (rank < m_rows) {
        wo_a_strip_to_bf16_row_o2((const float *)DS_L1_SCRATCH_ADDR, (const float *)(DS_L1_SCRATCH_ADDR + 0x8000u),
                                  rank, m_rows, (uint16_t *)(kWoAOutL1 + rank * 2048u * 2u));
        FENCE();
        if (rank > 0u) {
            if ((rank & 1u) == 0u) {
                noc0_write_sync(c.lead_coord, kWoAOutL1 + rank * 2048u * 2u, kWoAOutL1 + rank * 2048u * 2u, 2048u * 2u);
            } else {
                noc1_write_sync(c.lead_noc1_coord, kWoAOutL1 + rank * 2048u * 2u, kWoAOutL1 + rank * 2048u * 2u,
                                2048u * 2u, rank & 3u);
            }
        }
    }
    sync_chip();

    // 8. wo_b ([5120, 2048] RowParallel, m_rows, strip-major 1-packet gather!) + single 4-chip ERISC1 All-Reduce
    dspark_mvmul_generic(ld.attn_wo_b_addr, DS_DIM, 2048u, m_rows, dense_wfmt, kWoAOutL1, DS_L1_SCRATCH_ADDR, true, true,
                         true);
    if (rank == 0u) {
        const uint32_t dt_wo = wall_clock() - t_wo0;
        const uint32_t de_wo = g_eth_cycles - e_wo0;
        g_attn_wo_cycles += uint64_t((dt_wo > de_wo) ? (dt_wo - de_wo) : 0u);
    }
}

// ============================================================================
// Multi-Row Streaming 4-Chip 129K LM Head (m_rows <= 6, ONE weight read!)
//   Streams [32320, 5120] BFP8 ONCE across all 120 cores, tracks per-row local
//   (best_v[r], best_id[r]), reduces on Lead Core 0, runs ONE 256 B 4-chip
//   ERISC1 All-Gather across all m_rows rows, writes mb.verified_tokens[0..m_rows-1]!
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_lm_head_multi(uint32_t m_rows) {
    const volatile DsDecodeConfig &c = cfg_ro();
    volatile DsStepMailbox &mb = step_mb();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;

    const uint32_t n_strips = DS_VOCAB_CHIP >> 4; // 2,020
    const uint32_t k_tiles = DS_DIM >> 4;         // 320
    const uint32_t strip_b = k_tiles * 272u;      // 87,040 B
    const uint32_t my_strips = (n_strips > rank) ? ((n_strips - 1u - rank) / nc + 1u) : 0u;

    float best_v[DS_MAX_ROWS];
    uint32_t best_id[DS_MAX_ROWS];
    for (uint32_t r = 0u; r < DS_MAX_ROWS; ++r) {
        best_v[r] = -1.0e30f;
        best_id[r] = 0u;
    }

    if (my_strips > 0u) {
        setup_mvmul_cfg(0u, m_rows);
        constexpr uint32_t kSlots = 2u;
        constexpr uint32_t kMask = 1u;
        constexpr uint32_t kStride = 114688u;

        volatile DsBfp8MvmulDesc &md = mm_desc();
        md.num_strips = my_strips;
        md.k_tiles = k_tiles;
        md.chunk_tiles = 128u;
        md.x_l1_addr = DS_L1_X_ACT_ADDR;
        md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
        md.w_ring_stride = kStride;
        md.w_ring_mask = kMask;
        md.out_ring_base = DS_L1_OUT_RING_ADDR;
        md.out_ring_stride = 4096u;
        md.preloaded_w = 0u;
        md.m_rows = m_rows;
        md.wfmt = 0u;
        md.row_groups = 1u;
        md.x_grp_bytes = 0u;
        FENCE();

        volatile DsWorkerMailbox &m = wmb();
        const uint32_t seq = ++g_worker_seq;
        m.cmd = DS_WCMD_BFP8_MVMUL;
        m.w_ready = 0u;
        m.w_free = 0u;
        m.out_ready = 0u;
        m.out_free = 0u;
        m.sem_init_done = 0u;
        FENCE();
        m.go = seq;
        FENCE();

        const uint32_t vc = rank & 3u;
        uint32_t w_issued = 0u, w_landed = 0u, out_done = 0u;
        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
        uint32_t slot_rd_target[2]{};

        while (w_landed < my_strips || out_done < my_strips) {
            if (w_issued < my_strips && (w_issued - w_landed) < kSlots && (w_issued - m.w_free) < kSlots) {
                const uint32_t gs = rank + w_issued * nc;
                const uint32_t slot = w_issued & kMask;
                noc0_read_chunked(c.dram_noc0[gs & 7u], c.lm_head_dram_addr + (gs >> 3) * strip_b,
                                  DS_L1_MXFP4_EXP_ADDR + slot * kStride, strip_b, slot, vc, rd_issued);
                slot_rd_target[slot] = rd_issued;
                ++w_issued;
            }
            while (w_landed < w_issued) {
                const uint32_t lslot = w_landed & kMask;
                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[lslot]) < 0 || !noc_id_idle(kNoc0, lslot)) {
                    break;
                }
                ++w_landed;
                m.w_ready = w_landed;
                FENCE();
            }
            while (out_done < my_strips && m.out_ready > out_done) {
                const uint32_t gs = rank + out_done * nc;
                const uint32_t out_slot = DS_L1_OUT_RING_ADDR + (out_done & (DS_OUT_RING_SLOTS - 1u)) * 4096u;
                const uint32_t base_id = gs << 4;
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const auto *lg = (const float *)(out_slot + r * 64u);
                    float bv = best_v[r];
                    uint32_t bi = best_id[r];
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        if (lg[j] > bv) {
                            bv = lg[j];
                            bi = base_id + j;
                        }
                    }
                    best_v[r] = bv;
                    best_id[r] = bi;
                }
                ++out_done;
                m.out_free = out_done;
                FENCE();
            }
        }
        for (uint32_t r = 1u; r <= 4u; ++r) {
            while (m.done[r] != seq) {
                FENCE();
            }
        }
        FENCE();
    }

    // Pack per-core best (val[8], id[8]) = 64 B -> Lead Core 0 at DS_L1_SCRATCH_ADDR + rank * 64u
    auto *res = (volatile uint32_t *)DS_L1_SCALAR_ADDR;
    for (uint32_t r = 0u; r < DS_MAX_ROWS; ++r) {
        res[r] = ds_math::f2u(best_v[r]);
        res[DS_MAX_ROWS + r] = best_id[r];
    }
    FENCE();
    const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + rank * 64u;
    if (rank == 0u) {
        memcpy((void *)dst_lead, (const void *)DS_L1_SCALAR_ADDR, 64u);
    } else {
        noc0_write_sync(c.lead_coord, dst_lead, DS_L1_SCALAR_ADDR, 64u);
    }
    sync_chip();

    if (rank == 0u) {
        float chip_v[DS_MAX_ROWS];
        uint32_t chip_gid[DS_MAX_ROWS];
        for (uint32_t r = 0u; r < m_rows; ++r) {
            float bv = -1.0e30f;
            uint32_t bi = 0u;
            for (uint32_t cr = 0u; cr < nc; ++cr) {
                const auto *p = (const volatile uint32_t *)(DS_L1_SCRATCH_ADDR + cr * 64u);
                const float v = ds_math::u2f(p[r]);
                if (v > bv) {
                    bv = v;
                    bi = p[DS_MAX_ROWS + r];
                }
            }
            chip_v[r] = bv;
            chip_gid[r] = c.chip_rank * DS_VOCAB_CHIP + bi;
        }

        if (c.num_chips > 1u) {
            const uint32_t my_slot = DS_L1_Y_ADDR + c.chip_rank * 256u;
            auto *sp = (volatile uint32_t *)my_slot;
            for (uint32_t i = 0u; i < 64u; ++i) sp[i] = 0u;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                sp[r] = ds_math::f2u(chip_v[r]);
                sp[DS_MAX_ROWS + r] = chip_gid[r];
            }
            FENCE();
            uint32_t t_e0 = 0u;
            const uint32_t eseq = erisc_all_gather_start(my_slot, DS_L1_Y_ADDR, 256u, 256u, t_e0);
            erisc_all_gather_wait(eseq, t_e0);

            for (uint32_t r = 0u; r < m_rows; ++r) {
                float gv = -1.0e30f;
                uint32_t gid = 0u;
                for (uint32_t chp = 0u; chp < c.num_chips; ++chp) {
                    const auto *cp = (const volatile uint32_t *)(DS_L1_Y_ADDR + chp * 256u);
                    const float cv = ds_math::u2f(cp[r]);
                    if (cv > gv) {
                        gv = cv;
                        gid = cp[DS_MAX_ROWS + r];
                    }
                }
                chip_v[r] = gv;
                chip_gid[r] = gid;
            }
        }

        for (uint32_t r = 0u; r < m_rows; ++r) {
            mb.verified_tokens[r] = chip_gid[r];
            mb.verified_logits[r] = chip_v[r];
        }
        mb.argmax_token_id = chip_gid[0];
        mb.argmax_logit = chip_v[0];
        FENCE();
    }
    sync_chip();
}

// ============================================================================
// Top-Level Multi-Row 40-Layer Speculative Verify (m_rows = 2..6)
//   Host stages [m_rows, 5120] BF16 token embeddings at DS_L1_X_ACT_ADDR on Lead Core 0,
//   and stages Engram L1/L14 rows on ch = 0..m_rows-1 at embed_in_dram_addr (+0 / +16384).
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_decode_layers_multi(const DsStepMailbox &cmd, uint32_t n_layers,
                                                                            bool run_lm_head) {
    const volatile DsDecodeConfig &c = cfg_ro();
    volatile DsStepMailbox &mb = step_mb();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.scratch_dram_addr;
    const uint32_t pos_base = cmd.start_pos;
    const uint32_t m_rows = (cmd.m_rows > 6u) ? 6u : cmd.m_rows;
    const bool bypass_host_dma = (cmd.flags & 2u) != 0u;

    const uint32_t t0 = wall_clock();
    g_eth_cycles = 0u;
    g_attn_core_cycles = 0u;
    g_attn_qa_cycles = 0u;
    g_attn_qb_cycles = 0u;
    g_attn_wo_cycles = 0u;
    g_mxfp4_exp_cycles = 0u;
    g_mxfp4_mm_cycles = 0u;
    uint32_t host_wait_cyc = 0u;
    uint64_t hc_cyc = 0u;
    uint64_t attn_cyc = 0u;
    uint64_t router_cyc = 0u;
    uint64_t shared_cyc = 0u;
    uint64_t mxfp4_cyc = 0u;
    uint64_t engram_cyc = 0u;
    uint64_t lmhead_cyc = 0u;

    // 0. Expand host-staged [m_rows, 5120] BF16 at DS_L1_X_ACT_ADDR -> 4-stream scratch on ch = 0..m_rows-1
    if (rank == 0u) {
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const uint32_t src_r = DS_L1_X_ACT_ADDR + r * DS_DIM * 2u;
            for (uint32_t s = 0u; s < 4u; ++s) {
                memcpy((void *)(DS_L1_Y_ADDR + s * DS_DIM * 2u), (const void *)src_r, DS_DIM * 2u);
            }
            FENCE();
            noc0_write_sync(c.dram_noc0[r], scr + kDspScrXStreams, DS_L1_Y_ADDR, 4u * DS_DIM * 2u);
        }
    }
    sync_chip();

    float cur_pre[6][4];
    for (uint32_t r = 0u; r < m_rows; ++r) {
        cur_pre[r][0] = 1.0f;
        cur_pre[r][1] = 0.0f;
        cur_pre[r][2] = 0.0f;
        cur_pre[r][3] = 0.0f;
    }

    struct alignas(16) VfyRoutePlan {
        uint32_t n_uniq;
        uint32_t has_cpu_miss;
        uint32_t n_b1;
        uint32_t _pad;
        uint32_t slot_addrs[36];
        float weights[36][DS_MAX_ROWS];
    };
    static_assert(sizeof(VfyRoutePlan) <= 1536u, "VfyRoutePlan fits in DS_L1_SCALAR_ADDR");

    for (uint32_t l = 0u; l < n_layers; ++l) {
        const volatile DsLayerDesc &ld = layer_desc(l);

        // 0a. DSpark hook: layers 37, 38, 39 save mean-of-4-streams for ALL m_rows positions!
        if (l >= 37u && l <= 39u && c.dspark_hidden_ring_dram_addr != 0u) {
            if (rank == 0u) {
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    noc0_read_sync(c.dram_noc0[r], scr + kDspScrXStreams, DS_L1_Y_ADDR, 4u * DS_DIM * 2u);
                    const auto *s0 = (const uint16_t *)(DS_L1_Y_ADDR + 0u * DS_DIM * 2u);
                    const auto *s1 = (const uint16_t *)(DS_L1_Y_ADDR + 1u * DS_DIM * 2u);
                    const auto *s2 = (const uint16_t *)(DS_L1_Y_ADDR + 2u * DS_DIM * 2u);
                    const auto *s3 = (const uint16_t *)(DS_L1_Y_ADDR + 3u * DS_DIM * 2u);
                    auto *mean_stg = (uint16_t *)(DS_L1_Y_ADDR + 4u * DS_DIM * 2u);
                    for (uint32_t d = 0u; d < DS_DIM; ++d) {
                        const float mv = 0.25f * ((ds_math::bf16_to_f32(s0[d]) + ds_math::bf16_to_f32(s1[d])) +
                                                  (ds_math::bf16_to_f32(s2[d]) + ds_math::bf16_to_f32(s3[d])));
                        mean_stg[d] = ds_math::f32_to_bf16(mv);
                    }
                    FENCE();
                    const uint32_t hslot = (pos_base + r) % DS_SWA_RING;
                    const uint32_t haddr = c.dspark_hidden_ring_dram_addr + (hslot >> 3) * (3u * DS_DIM * 2u) +
                                           (l - 37u) * (DS_DIM * 2u);
                    noc0_write_sync(c.dram_noc0[hslot & 7u], haddr, DS_L1_Y_ADDR + 4u * DS_DIM * 2u, DS_DIM * 2u);
                }
            }
            sync_chip();
        }

        // 0b. Optional Engram residual injection (layers 1 and 14)
        if ((ld.flags & DS_LAYER_FLAG_HAS_ENGRAM) != 0u) {
            const uint32_t ts = wall_clock();
            run_engram_layer_multi(l, m_rows);
            if (rank == 0u) engram_cyc += uint64_t(wall_clock() - ts);
        }

        // 1. Batched Pre-Attention Sinkhorn + RMSNorm (reads fn[24, 20480] ONCE!)
        float attn_pre[6][4]{};
        float attn_post[6][4]{};
        float attn_comb[6][16]{};
        {
            const uint32_t ts = wall_clock();
            run_hc_mixes_and_norm_multi(ld.hc_attn_addr, m_rows, scr + kDspScrXStreams, scr + kDspScrHNorm, cur_pre,
                                        attn_pre, attn_post, attn_comb);
            if (rank == 0u) hc_cyc += uint64_t(wall_clock() - ts);
        }

        // 2. 6-Row Causal MLA Attention + Far-KV Compressors + ERISC1 AR -> DS_L1_SCRATCH_ADDR
        {
            const uint32_t ts = wall_clock();
            const uint32_t e0 = g_eth_cycles;
            run_layer_attn_multi(l, pos_base, m_rows);
            if (rank == 0u) {
                const uint32_t dt = wall_clock() - ts;
                const uint32_t de = g_eth_cycles - e0;
                attn_cyc += uint64_t((dt > de) ? (dt - de) : 0u);
            }
        }

        // 3. Batched Post-Attention Sinkhorn residual update (reads strip-major wo_b output!)
        {
            const uint32_t ts = wall_clock();
            apply_hc_post_multi(DS_L1_SCRATCH_ADDR, m_rows, scr + kDspScrXStreams, attn_post, attn_comb, true);
            if (rank == 0u) hc_cyc += uint64_t(wall_clock() - ts);
        }

        // 4. Batched Pre-FFN Sinkhorn + RMSNorm (reads fn[24, 20480] ONCE!)
        float ffn_pre[6][4]{};
        float ffn_post[6][4]{};
        float ffn_comb[6][16]{};
        {
            const uint32_t ts = wall_clock();
            run_hc_mixes_and_norm_multi(ld.hc_ffn_addr, m_rows, scr + kDspScrXStreams, scr + kDspScrHNorm, attn_pre,
                                        ffn_pre, ffn_post, ffn_comb);
            if (rank == 0u) hc_cyc += uint64_t(wall_clock() - ts);
        }

        // 5 & 6. Stage-35: Fused 96-Core Router (24c) + Shared w1 (36c) + Shared w3 (36c) + Parallel Score & SwiGLU!
        //   Shared deduplication/mailbox tail keeps BRISC code compact across both nc>=96 and <96 sim paths.
        {
            const uint32_t dense_wfmt = (ld.flags & DS_LAYER_FLAG_BFP4_DENSE) ? 1u : 0u;
            struct alignas(16) RouterRowRes {
                uint16_t picks[DS_TOP_K];
                uint16_t _pad[2];
                float weights[DS_TOP_K];
            };
            static_assert(sizeof(RouterRowRes) == 48u, "RouterRowRes must be 48 B");
            const bool fused_rtr_sh = (nc >= 96u);
            const uint32_t rtr_res_l1 = DS_L1_SCRATCH_ADDR + (fused_rtr_sh ? 0xC000u : 0x4000u);

            // Step 5 (router_cyc):
            {
                const uint32_t ts = wall_clock();
                if (fused_rtr_sh) {
                    if (rank == 0u) {
                        noc0_read_sync(c.dram_noc0[0], ld.router_bias_addr, DS_L1_RTR_BIAS_ADDR, DS_NUM_EXPERTS * 4u);
                        noc0_mcast_all(DS_L1_RTR_BIAS_ADDR, DS_L1_RTR_BIAS_ADDR, DS_NUM_EXPERTS * 4u, false);
                        noc0_mcast_all(kDspHNormUntiledSave, kDspXUntiledL1, m_rows * DS_DIM * 2u, true);
                    }
                    sync_chip();
                    dspark_tile_x_strided_parallel(kDspHNormUntiledSave, DS_DIM, m_rows, DS_DIM, kDspHNormTiledSave,
                                                   true);
                    if (rank < 24u) {
                        dspark_mvmul_core(ld.router_gate_addr, DS_NUM_EXPERTS, DS_DIM, m_rows, 0u, kDspHNormTiledSave,
                                          DS_L1_SCRATCH_ADDR, rank, 24u, false, true);
                    } else if (rank < 60u) {
                        dspark_mvmul_core(ld.shared_w1_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, m_rows, dense_wfmt,
                                          kDspHNormTiledSave, DS_L1_SCRATCH_ADDR + 0x4000u, rank - 24u, 36u, false,
                                          true);
                    } else if (rank < 96u) {
                        dspark_mvmul_core(ld.shared_w3_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, m_rows, dense_wfmt,
                                          kDspHNormTiledSave, DS_L1_SCRATCH_ADDR + 0x8000u, rank - 60u, 36u, false,
                                          true);
                    }
                    sync_chip();
                    if (rank == 0u) {
                        noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, 0xC000u, false);
                    }
                    sync_chip();
                    if (rank < m_rows) {
                        auto *rr = (RouterRowRes *)(rtr_res_l1 + rank * 48u);
                        router_score_row_o2((const float *)DS_L1_SCRATCH_ADDR, (const float *)DS_L1_RTR_BIAS_ADDR, rank,
                                            m_rows, DS_NUM_EXPERTS, DS_TOP_K, (float *)(DS_L1_SCRATCH_ADDR + 0x10000u),
                                            rr->picks, rr->weights);
                        FENCE();
                        if (rank > 0u) {
                            if ((rank & 1u) == 0u) {
                                noc0_write_sync(c.lead_coord, rtr_res_l1 + rank * 48u, rtr_res_l1 + rank * 48u, 48u);
                            } else {
                                noc1_write_sync(c.lead_noc1_coord, rtr_res_l1 + rank * 48u, rtr_res_l1 + rank * 48u,
                                                48u, rank & 3u);
                            }
                        }
                    } else if (rank < 2u * m_rows) {
                        const uint32_t row = rank - m_rows;
                        const uint32_t dst_off = row * DS_MOE_HIDDEN_CHIP * 2u;
                        auto *h_sh = (uint16_t *)(kDspXUntiledL1 + dst_off);
                        shared_swiglu_row_o2((const float *)(DS_L1_SCRATCH_ADDR + 0x4000u),
                                             (const float *)(DS_L1_SCRATCH_ADDR + 0x8000u), row, m_rows, h_sh,
                                             DS_MOE_HIDDEN_CHIP);
                        FENCE();
                        if ((rank & 1u) == 0u) {
                            noc0_write_sync(c.lead_coord, kDspXUntiledL1 + dst_off, kDspXUntiledL1 + dst_off,
                                            DS_MOE_HIDDEN_CHIP * 2u);
                        } else {
                            noc1_write_sync(c.lead_noc1_coord, kDspXUntiledL1 + dst_off, kDspXUntiledL1 + dst_off,
                                            DS_MOE_HIDDEN_CHIP * 2u, rank & 3u);
                        }
                    }
                    sync_chip();
                } else {
                    dspark_tile_x_strided_parallel(kDspXUntiledL1, DS_DIM, m_rows, DS_DIM, DS_L1_X_ACT_ADDR);
                    if (rank == 0u) {
                        noc0_mcast_all(kDspHNormTiledSave, DS_L1_X_ACT_ADDR, DS_DIM * 16u, true);
                        noc0_mcast_all(kDspHNormUntiledSave, kDspXUntiledL1, m_rows * DS_DIM * 2u, true);
                    }
                    sync_chip();
                    dspark_mvmul_generic(ld.router_gate_addr, DS_NUM_EXPERTS, DS_DIM, m_rows, 0u, kDspXUntiledL1,
                                         DS_L1_SCRATCH_ADDR, false, false, true);
                    if (rank < m_rows) {
                        noc0_read_sync(c.dram_noc0[0], ld.router_bias_addr, DS_L1_RTR_BIAS_ADDR, DS_NUM_EXPERTS * 4u);
                        if (rank > 0u) {
                            noc0_read_sync(c.lead_coord, DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR,
                                           m_rows * DS_NUM_EXPERTS * 4u);
                        }
                        auto *rr = (RouterRowRes *)(rtr_res_l1 + rank * 48u);
                        router_score_row_o2((const float *)DS_L1_SCRATCH_ADDR, (const float *)DS_L1_RTR_BIAS_ADDR, rank,
                                            m_rows, DS_NUM_EXPERTS, DS_TOP_K, (float *)(DS_L1_SCRATCH_ADDR + 0x8000u),
                                            rr->picks, rr->weights);
                        FENCE();
                        if (rank > 0u) {
                            if ((rank & 1u) == 0u) {
                                noc0_write_sync(c.lead_coord, rtr_res_l1 + rank * 48u, rtr_res_l1 + rank * 48u, 48u);
                            } else {
                                noc1_write_sync(c.lead_noc1_coord, rtr_res_l1 + rank * 48u, rtr_res_l1 + rank * 48u,
                                                48u, rank & 3u);
                            }
                        }
                    }
                    sync_chip();
                }

                if (rank == 0u) {
                    auto *rp = (VfyRoutePlan *)DS_L1_SCALAR_ADDR;
                    rp->n_uniq = 0u;
                    uint16_t uniq_ids[36]{};
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        const auto *rr = (const RouterRowRes *)(rtr_res_l1 + r * 48u);
                        for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                            const uint16_t eid = rr->picks[k];
                            bool found = false;
                            for (uint32_t u = 0u; u < rp->n_uniq; ++u) {
                                if (uniq_ids[u] == eid) {
                                    found = true;
                                    break;
                                }
                            }
                            if (!found) {
                                uniq_ids[rp->n_uniq++] = eid;
                            }
                        }
                    }
                    for (uint32_t i = 0u; i < rp->n_uniq; ++i) {
                        for (uint32_t j = i + 1u; j < rp->n_uniq; ++j) {
                            if (uniq_ids[j] < uniq_ids[i]) {
                                const uint16_t t = uniq_ids[i];
                                uniq_ids[i] = uniq_ids[j];
                                uniq_ids[j] = t;
                            }
                        }
                    }
                    for (uint32_t u = 0u; u < rp->n_uniq; ++u) {
                        rp->slot_addrs[u] = 0u;
                        for (uint32_t r = 0u; r < DS_MAX_ROWS; ++r) rp->weights[u][r] = 0.0f;
                        mb.unique_expert_ids[u] = uniq_ids[u];
                    }
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        const auto *rr = (const RouterRowRes *)(rtr_res_l1 + r * 48u);
                        for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                            const uint16_t eid = rr->picks[k];
                            mb.router_picks[r][k] = eid;
                            mb.router_weights[r][k] = rr->weights[k];
                            for (uint32_t u = 0u; u < rp->n_uniq; ++u) {
                                if (uniq_ids[u] == eid) {
                                    rp->weights[u][r] = rr->weights[k];
                                    break;
                                }
                            }
                        }
                    }
                    const uint32_t rseq = mb.router_seq + 1u;
                    mb.router_layer = l;
                    mb.num_unique_experts = rp->n_uniq;
                    mb.next_layer_hint_cnt = 0u;
                    FENCE();
                    push_router_host_dma(DS_L1_HNORM_UNTILED_SAVE, m_rows * DS_DIM * 2u);
                    mb.router_seq = rseq;
                    FENCE();
                }
                sync_chip();
                if (rank == 0u) router_cyc += uint64_t(wall_clock() - ts);
            }

            // Step 6 (shared_cyc):
            {
                const uint32_t ts = wall_clock();
                if (!fused_rtr_sh) {
                    dspark_mvmul_generic(ld.shared_w1_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, m_rows, dense_wfmt,
                                         kDspXUntiledL1, DS_L1_SCRATCH_ADDR, false, false, true);
                    dspark_mvmul_generic(ld.shared_w3_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, m_rows, dense_wfmt,
                                         kDspXUntiledL1, DS_L1_SCRATCH_ADDR + 0x4000u, false, false, true);
                    if (rank == 0u) {
                        noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, 0x8000u, false);
                    }
                    sync_chip();
                    if (rank < m_rows) {
                        auto *h_sh = (uint16_t *)(kDspXUntiledL1 + rank * DS_MOE_HIDDEN_CHIP * 2u);
                        shared_swiglu_row_o2((const float *)DS_L1_SCRATCH_ADDR,
                                             (const float *)(DS_L1_SCRATCH_ADDR + 0x4000u), rank, m_rows, h_sh,
                                             DS_MOE_HIDDEN_CHIP);
                        FENCE();
                        if (rank > 0u) {
                            if ((rank & 1u) == 0u) {
                                noc0_write_sync(c.lead_coord, kDspXUntiledL1 + rank * DS_MOE_HIDDEN_CHIP * 2u,
                                                kDspXUntiledL1 + rank * DS_MOE_HIDDEN_CHIP * 2u,
                                                DS_MOE_HIDDEN_CHIP * 2u);
                            } else {
                                noc1_write_sync(c.lead_noc1_coord, kDspXUntiledL1 + rank * DS_MOE_HIDDEN_CHIP * 2u,
                                                kDspXUntiledL1 + rank * DS_MOE_HIDDEN_CHIP * 2u,
                                                DS_MOE_HIDDEN_CHIP * 2u, rank & 3u);
                            }
                        }
                    }
                    sync_chip();
                }
                dspark_mvmul_generic(ld.shared_w2_addr, DS_DIM, DS_MOE_HIDDEN_CHIP, m_rows, dense_wfmt, kDspXUntiledL1,
                                     DS_L1_SCRATCH_ADDR, false, true, true);
                ffn_chunk_acc_init_from_scratch(m_rows, scr + kDspScrFfnAcc, true);
                if (rank == 0u) shared_cyc += uint64_t(wall_clock() - ts);
            }
        }

        // 7. Wait for host slots_ready_seq == router_seq, compact out slot_addrs==0 (Zen-5 cold misses), & broadcast!
        uint32_t target_seq = 0u;
        if (rank == 0u) {
            bool has_cpu_miss = false;
            if (!bypass_host_dma) {
                const uint32_t t_w0 = wall_clock();
                target_seq = mb.router_seq;
                while (mb.slots_ready_seq != target_seq) {
                    FENCE();
                }
                host_wait_cyc += (wall_clock() - t_w0);
                has_cpu_miss = (c.chip_rank == 0u && mb.cpu_miss_active != 0u);
            }
            auto *rp = (VfyRoutePlan *)DS_L1_SCALAR_ADDR;
            uint32_t n_hit = 0u;
            for (uint32_t u = 0u; u < rp->n_uniq; ++u) {
                const bool missing = (u < 32u) ? ((mb.missing_mask & (1u << u)) != 0u)
                                               : ((mb.missing_mask_hi & (1u << (u - 32u))) != 0u);
                const uint32_t addr = missing ? 0u : mb.slot_addrs[u];
                if (addr != 0u) {
                    rp->slot_addrs[n_hit] = addr;
                    if (n_hit != u) {
                        for (uint32_t r = 0u; r < m_rows; ++r) {
                            rp->weights[n_hit][r] = rp->weights[u][r];
                        }
                    }
                    ++n_hit;
                }
            }
            // Stage-15B: Partition compacted hit experts into B1 (na==1) first, then B8 (na>=2),
            // so pure-B1 waves run without B8 stragglers and take the fast all_b1 path!
            uint32_t n_b1 = 0u;
            for (uint32_t i = 0u; i < n_hit; ++i) {
                uint32_t cnt = 0u;
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    if (rp->weights[i][r] != 0.0f) {
                        ++cnt;
                    }
                }
                if (cnt == 1u) {
                    if (i != n_b1) {
                        const uint32_t tmp_addr = rp->slot_addrs[n_b1];
                        rp->slot_addrs[n_b1] = rp->slot_addrs[i];
                        rp->slot_addrs[i] = tmp_addr;
                        for (uint32_t r = 0u; r < m_rows; ++r) {
                            const float tmp_w = rp->weights[n_b1][r];
                            rp->weights[n_b1][r] = rp->weights[i][r];
                            rp->weights[i][r] = tmp_w;
                        }
                    }
                    ++n_b1;
                }
            }
            // Stage-27: In hybrid MXFP4+K-NF2 mode, stable-partition MXFP4 before K-NF2 within [0..n_b1)
            // and [n_b1..n_hit) so pure-MXFP4 6-expert waves avoid K-NF2 sync_chip straggler stalls.
            // Guaranteed zero-swap no-op in lossless mode (all bit-0 flags == 0 -> bit-exact IEEE-754 order).
            auto partition_mxfp4_first = [&](uint32_t begin, uint32_t end) {
                bool has_nf2 = false;
                for (uint32_t i = begin; i < end; ++i) {
                    if ((rp->slot_addrs[i] & DS_SLOT_ADDR_FLAG_NF2) != 0u) {
                        has_nf2 = true;
                        break;
                    }
                }
                if (!has_nf2) {
                    return;
                }
                uint32_t write_pos = begin;
                for (uint32_t i = begin; i < end; ++i) {
                    if ((rp->slot_addrs[i] & DS_SLOT_ADDR_FLAG_NF2) == 0u) {
                        if (i != write_pos) {
                            const uint32_t a = rp->slot_addrs[i];
                            float w[DS_MAX_ROWS];
                            for (uint32_t r = 0u; r < m_rows; ++r) w[r] = rp->weights[i][r];
                            for (uint32_t j = i; j > write_pos; --j) {
                                rp->slot_addrs[j] = rp->slot_addrs[j - 1u];
                                for (uint32_t r = 0u; r < m_rows; ++r) rp->weights[j][r] = rp->weights[j - 1u][r];
                            }
                            rp->slot_addrs[write_pos] = a;
                            for (uint32_t r = 0u; r < m_rows; ++r) rp->weights[write_pos][r] = w[r];
                        }
                        ++write_pos;
                    }
                }
            };
            partition_mxfp4_first(0u, n_b1);
            partition_mxfp4_first(n_b1, n_hit);
            rp->n_uniq = n_hit;
            rp->n_b1 = n_b1;
            rp->has_cpu_miss = has_cpu_miss ? 1u : 0u;
            FENCE();
            noc0_mcast_all(DS_L1_SCALAR_ADDR, DS_L1_SCALAR_ADDR, sizeof(VfyRoutePlan), false);
        }
        sync_chip();

        // 8. Stage-15B: B1/B8 Wave-Grouped Deduplicated Routed MXFP4 Experts (batched up to 6 at a time!)
        //    Tiled h_norm is ALREADY permanently resident on all cores at kDspHNormTiledSave!
        {
            const uint32_t ts = wall_clock();
            const auto *rp = (const VfyRoutePlan *)DS_L1_SCALAR_ADDR;
            const uint32_t n_uniq = rp->n_uniq;
            const uint32_t n_b1 = rp->n_b1;
            const uint32_t n_b8 = n_uniq - n_b1;
            auto launch_range = [&](uint32_t start, uint32_t count) {
                for (uint32_t off = 0u; off < count; off += 6u) {
                    const uint32_t bn = ((count - off) > 6u) ? 6u : (count - off);
                    uint32_t b_slots[6]{};
                    float b_w[6][DS_MAX_ROWS]{};
                    for (uint32_t i = 0u; i < bn; ++i) {
                        b_slots[i] = rp->slot_addrs[start + off + i];
                        for (uint32_t r = 0u; r < m_rows; ++r) {
                            b_w[i][r] = rp->weights[start + off + i][r];
                        }
                    }
                    run_mxfp4_batch_multi(b_slots, b_w, bn, m_rows, scr + kDspScrFfnAcc, kDspHNormTiledSave);
                }
            };
            const uint32_t rem_b1 = n_b1 % 6u;
            const uint32_t rem_b8 = n_b8 % 6u;
            const uint32_t full_b1 = n_b1 - rem_b1;
            if (full_b1 > 0u) {
                launch_range(0u, full_b1);
            }
            if (rem_b1 == 0u || n_b8 == 0u || rem_b8 == 0u || (rem_b1 + rem_b8) > 6u) {
                if (rem_b1 > 0u) {
                    launch_range(full_b1, rem_b1);
                }
                if (n_b8 > 0u) {
                    launch_range(n_b1, n_b8);
                }
            } else {
                const uint32_t full_b8 = n_b8 - rem_b8;
                if (full_b8 > 0u) {
                    launch_range(n_b1, full_b8);
                }
                const uint32_t bn = rem_b1 + rem_b8;
                uint32_t b_slots[6]{};
                float b_w[6][DS_MAX_ROWS]{};
                for (uint32_t i = 0u; i < rem_b1; ++i) {
                    b_slots[i] = rp->slot_addrs[full_b1 + i];
                    for (uint32_t r = 0u; r < m_rows; ++r) b_w[i][r] = rp->weights[full_b1 + i][r];
                }
                for (uint32_t i = 0u; i < rem_b8; ++i) {
                    b_slots[rem_b1 + i] = rp->slot_addrs[n_b1 + full_b8 + i];
                    for (uint32_t r = 0u; r < m_rows; ++r) b_w[rem_b1 + i][r] = rp->weights[n_b1 + full_b8 + i][r];
                }
                run_mxfp4_batch_multi(b_slots, b_w, bn, m_rows, scr + kDspScrFfnAcc, kDspHNormTiledSave);
            }
            if (rank == 0u) mxfp4_cyc += uint64_t(wall_clock() - ts);
        }

        // 9. Fold Zen-5 Cold Misses (Chip 0, 20-core parallel when nc >= 20!) + Gather 20-core FFN accumulators -> Lead Core 0 + Single ERISC1 AR!
        const bool has_cpu_miss = (((const VfyRoutePlan *)DS_L1_SCALAR_ADDR)->has_cpu_miss != 0u);
        if (nc >= 20u) {
            if (has_cpu_miss) {
                if (rank == 0u) {
                    const uint32_t t_w0 = wall_clock();
                    while (mb.cpu_miss_seq != target_seq) {
                        FENCE();
                    }
                    host_wait_cyc += (wall_clock() - t_w0);
                }
                sync_chip();
                if (rank < 20u) {
                    const uint32_t vc = rank & 3u;
                    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        noc0_read_chunked(c.dram_noc0[0], scr + DS_CPU_MISS_OUT_OFF + (r * DS_DIM + rank * 256u) * 4u,
                                          DS_L1_MXFP4_EXP_ADDR + r * 1024u, 1024u, 0u, vc, rd_issued);
                    }
                    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
                    }
                    FENCE();
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        add_f32_256_o2((float *)(kDspL1FfnChunkAcc + r * 1024u),
                                       (const float *)(DS_L1_MXFP4_EXP_ADDR + r * 1024u));
                    }
                    FENCE();
                }
            }
            ffn_chunk_acc_gather_to_scratch(m_rows, scr + kDspScrFfnAcc);
        } else {
            ffn_chunk_acc_gather_to_scratch(m_rows, scr + kDspScrFfnAcc);
            if (rank == 0u && has_cpu_miss) {
                const uint32_t t_w0 = wall_clock();
                while (mb.cpu_miss_seq != target_seq) {
                    FENCE();
                }
                host_wait_cyc += (wall_clock() - t_w0);
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    noc0_read_sync(c.dram_noc0[0], scr + DS_CPU_MISS_OUT_OFF + r * DS_DIM * 4u,
                                   DS_L1_Y_ADDR, DS_DIM * 4u);
                    add_f32_o2((float *)(DS_L1_SCRATCH_ADDR + r * DS_DIM * 4u),
                               (const float *)DS_L1_Y_ADDR, DS_DIM);
                }
                FENCE();
            }
            sync_chip();
        }
        if (c.num_chips > 1u) {
            erisc_all_reduce_f32_chip(DS_L1_SCRATCH_ADDR, m_rows * DS_DIM);
        }
        {
            const uint32_t ts = wall_clock();
            apply_hc_post_multi(DS_L1_SCRATCH_ADDR, m_rows, scr + kDspScrXStreams, ffn_post, ffn_comb);
            for (uint32_t r = 0u; r < m_rows; ++r) {
                for (uint32_t i = 0u; i < 4u; ++i) {
                    cur_pre[r][i] = ffn_pre[r][i];
                }
            }
            if (rank == 0u) hc_cyc += uint64_t(wall_clock() - ts);
        }
    }

    // 10. Stage-31: Parallel m_rows-core Final Collapse + Final RMSNorm + 4-Chip 129K LM Head (m_rows in ONE pass!)
    if (run_lm_head) {
        const uint32_t ts = wall_clock();
        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], c.final_norm_dram_addr, DS_L1_NORM_W_ADDR, DS_DIM * 4u);
            memcpy((void *)(DS_L1_NORM_W_ADDR + DS_DIM * 4u), (const void *)cur_pre, m_rows * 16u);
            FENCE();
            noc0_mcast_all(DS_L1_NORM_W_ADDR, DS_L1_NORM_W_ADDR, DS_DIM * 4u + 128u, false);
        }
        sync_chip();
        if (rank < m_rows) {
            const uint32_t r = rank;
            const auto *fnw = (const float *)DS_L1_NORM_W_ADDR;
            const auto *pre_r = (const float *)(DS_L1_NORM_W_ADDR + DS_DIM * 4u) + r * 4u;
            noc0_read_sync(c.dram_noc0[r], scr + kDspScrXStreams, DS_L1_Y_ADDR, 4u * DS_DIM * 2u);
            const auto *s0 = (const uint16_t *)(DS_L1_Y_ADDR + 0u * DS_DIM * 2u);
            const auto *s1 = (const uint16_t *)(DS_L1_Y_ADDR + 1u * DS_DIM * 2u);
            const auto *s2 = (const uint16_t *)(DS_L1_Y_ADDR + 2u * DS_DIM * 2u);
            const auto *s3 = (const uint16_t *)(DS_L1_Y_ADDR + 3u * DS_DIM * 2u);
            auto *tmp_f32 = (float *)DS_L1_SCRATCH_ADDR;
            float sum_sq = 0.0f;
            for (uint32_t d = 0u; d < DS_DIM; ++d) {
                const float v = pre_r[0] * ds_math::bf16_to_f32(s0[d]) + pre_r[1] * ds_math::bf16_to_f32(s1[d]) +
                                pre_r[2] * ds_math::bf16_to_f32(s2[d]) + pre_r[3] * ds_math::bf16_to_f32(s3[d]);
                const float vb = ds_math::bf16_to_f32(ds_math::f32_to_bf16(v));
                tmp_f32[d] = vb;
                sum_sq += vb * vb;
            }
            const float inv_rms = ds_math::fast_rsqrt(sum_sq * (1.0f / float(DS_DIM)) + 1.0e-20f);
            auto *hn_local = (uint16_t *)DS_L1_H_NORM_ADDR;
            for (uint32_t d = 0u; d < DS_DIM; ++d) {
                hn_local[d] = ds_math::f32_to_bf16(tmp_f32[d] * inv_rms * fnw[d]);
            }
            FENCE();
            const uint32_t dst_lead = kDspXUntiledL1 + r * DS_DIM * 2u;
            if (rank == 0u) {
                memcpy((void *)dst_lead, (const void *)hn_local, DS_DIM * 2u);
            } else {
                noc0_write_sync(c.lead_coord, dst_lead, DS_L1_H_NORM_ADDR, DS_DIM * 2u);
            }
        }
        sync_chip();
        dspark_tile_x_strided_parallel(kDspXUntiledL1, DS_DIM, m_rows, DS_DIM, DS_L1_X_ACT_ADDR);

        run_lm_head_multi(m_rows);
        if (rank == 0u) lmhead_cyc += uint64_t(wall_clock() - ts);
    }

    if (rank == 0u) {
        const uint32_t tot = wall_clock() - t0;
        mb.total_cycles = tot;
        mb.eth_cycles = g_eth_cycles;
        mb.host_wait_cycles = host_wait_cyc;
        mb.compute_cycles = (tot > g_eth_cycles + host_wait_cyc) ? (tot - g_eth_cycles - host_wait_cyc) : 0u;

        volatile DsProfCounters &pr = prof_mb();
        pr.hc_cycles = hc_cyc;
        pr.attn_cycles = attn_cyc;
        pr.attn_core_cycles = g_attn_core_cycles;
        pr.router_cycles = router_cyc;
        pr.shared_cycles = shared_cyc;
        pr.mxfp4_cycles = mxfp4_cyc;
        pr.engram_cycles = engram_cyc;
        pr.lmhead_cycles = lmhead_cyc;
        pr.eth_cycles = uint64_t(g_eth_cycles);
        pr.wait_cycles = uint64_t(host_wait_cyc);
        pr.total_cycles = uint64_t(tot);
        pr.mxfp4_exp_cycles = g_mxfp4_exp_cycles;
        pr.mxfp4_mm_cycles = g_mxfp4_mm_cycles;
        pr.attn_qa_cycles = g_attn_qa_cycles;
        pr.attn_qb_cycles = g_attn_qb_cycles;
        pr.attn_wo_cycles = g_attn_wo_cycles;
        FENCE();
    }
    sync_chip();
}

} // namespace
