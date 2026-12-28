// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Multi-Row (M = 2..8) Batched Prefill & Parallel DSpark Speculative Verification Kernels
// + Sub-Millisecond On-Device GDDR6 KDA/CSA Rollback for Ling-3.3-flash on Blackhole QB2.
// Included by brisc_ling_dec.cpp after ling_moe_brisc.h.
// Guarantees 100% IEEE-754 bit-exact invariance (max_diff == 0.0f) vs M=1 sequential decode!
#pragma once

namespace {

// ============================================================================
// 0. On-Device GDDR6 Rollback Restore (LING_OP_RESTORE_RB)
//    Restores KDA FP32 states, KDA conv states, and CSA indexer rings for
//    rollback slot `slot` across layers [0 .. num_layers - 1] in one op!
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void ling_run_restore_rb(uint32_t num_layers, uint32_t slot) {
    if (slot >= LING_MAX_RB_SLOTS) return;
    const volatile LingDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    constexpr uint32_t kConvB = 3u * 3u * LING_FW_KDA_PROJ_CHIP * 2u; // 36,864 B

    for (uint32_t li = 0u; li < num_layers; ++li) {
        const volatile LingLayerDesc &ld = layer_desc(li);
        if ((ld.flags & LING_LAYER_FLAG_CSA) != 0u) {
            if (ld.csa_ring_rb_addr != 0u && rank == 0u) {
                noc0_read_sync(c.dram_noc0[0], ld.csa_ring_rb_addr + slot * 2304u, LING_L1_SCRATCH_ADDR, 2304u);
                noc0_write_sync(c.dram_noc0[0], ld.csa_idx_ring_addr, LING_L1_SCRATCH_ADDR, 2304u);
            }
        } else {
            if (ld.kda_state_rb_addr != 0u) {
                for (uint32_t h = rank; h < LING_FW_KDA_HEADS_CHIP; h += nc) {
                    const uint32_t ch = h & 7u;
                    const uint32_t h_off = (h >> 3u) * 65536u;
                    noc0_read_sync(c.dram_noc0[ch], ld.kda_state_rb_addr + slot * 131072u + h_off,
                                   LING_L1_SCRATCH_ADDR, 65536u);
                    noc0_write_sync(c.dram_noc0[ch], ld.kda_state_addr + h_off, LING_L1_SCRATCH_ADDR, 65536u);
                }
            }
            if (ld.kda_conv_rb_addr != 0u && rank == 0u) {
                noc0_read_sync(c.dram_noc0[0], ld.kda_conv_rb_addr + slot * kConvB,
                               LING_L1_SCRATCH_ADDR + 0x10000u, kConvB);
                noc0_write_sync(c.dram_noc0[0], ld.kda_conv_st_addr, LING_L1_SCRATCH_ADDR + 0x10000u, kConvB);
            }
        }
    }
    sync_chip();
}

// ============================================================================
// 1. Batched KDA Layer (M = 2..8): streams q,k,v,f,g,b,o ONCE, runs L1-resident
//    causal recurrence across t=0..M-1 with optional per-step GDDR6 rollback saves!
// ============================================================================
constexpr uint32_t kBkX      = LING_L1_ACT_ADDR + 0x00000u; //  64 KiB [M][4096] BF16
constexpr uint32_t kBkXTiled = LING_L1_ACT_ADDR + 0x10000u; //  64 KiB tiled BF16
constexpr uint32_t kBkQ      = LING_L1_ACT_ADDR + 0x20000u; //  64 KiB (h_norm_rm -> q_raw -> o_proj[128K])
constexpr uint32_t kBkK      = LING_L1_ACT_ADDR + 0x30000u; //  64 KiB k_raw[M][2048] FP32
constexpr uint32_t kBkV      = LING_L1_ACT_ADDR + 0x40000u; //  64 KiB v_raw[M][2048] FP32
constexpr uint32_t kBkF      = LING_L1_ACT_ADDR + 0x50000u; //  64 KiB f_raw[M][2048] FP32
constexpr uint32_t kBkG      = LING_L1_ACT_ADDR + 0x60000u; //  64 KiB g_raw[M][2048] FP32
constexpr uint32_t kBkOutBf  = LING_L1_ACT_ADDR + 0x70000u; //  32 KiB o_gated[M][2048] BF16
constexpr uint32_t kBkB      = LING_L1_ACT_ADDR + 0x78000u; // 512 B   b_raw[16][8] FP32 (head-major!)
constexpr uint32_t kBkMeta   = LING_L1_ACT_ADDR + 0x78400u; //   9 KiB kda_meta

[[gnu::noinline, gnu::optimize("Os")]] static void ling_run_kda_layer_batch(uint32_t layer_idx, uint32_t M,
                                                                            bool save_rb) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const volatile LingLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    constexpr uint32_t kConvB = 3u * 3u * LING_FW_KDA_PROJ_CHIP * 2u; // 36,864 B

    // 1. Load x[M][4096], input_norm, kda_meta -> parallel M-row RMSNorm -> h_norm_rm[M][4096] in kBkQ -> mcast
    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], ling_x_dram_addr(), kBkX, M * LING_FW_DIM * 2u);
        noc0_read_sync(c.dram_noc0[0], ld.input_norm_addr, LING_L1_SCRATCH_ADDR, LING_FW_DIM * 4u);
        noc0_read_sync(c.dram_noc0[0], ld.kda_meta_addr, kBkMeta,
                       (LING_FW_KDA_HEADS_CHIP + LING_FW_KDA_PROJ_CHIP + LING_FW_KDA_HEAD_DIM) * 4u);
        FENCE();
        noc0_mcast_all(kBkX, kBkX, M * LING_FW_DIM * 2u, false);
        noc0_mcast_all(LING_L1_SCRATCH_ADDR, LING_L1_SCRATCH_ADDR, LING_FW_DIM * 4u, false);
        noc0_mcast_all(kBkMeta, kBkMeta, 0x2400u, false);
    }
    sync_chip();
    for (uint32_t t = rank; t < M; t += nc) {
        const uint32_t off = t * LING_FW_DIM * 2u;
        ling_rmsnorm_bf16_o2((const uint16_t *)(kBkX + off), (const float *)LING_L1_SCRATCH_ADDR,
                             (uint16_t *)(kBkQ + off), LING_FW_DIM, 1.0e-6f);
        if (rank > 0u) {
            FENCE();
            noc0_write_sync(c.lead_coord, kBkQ + off, kBkQ + off, LING_FW_DIM * 2u);
        }
    }
    sync_chip();
    if (rank == 0u) {
        noc0_mcast_all(kBkQ, kBkQ, M * LING_FW_DIM * 2u, false);
    }
    sync_chip();

    // 1b. Head-owning cores compute b_proj [16, 4096] across all M tokens (reading each row ONCE!)
    //     and every core tiles h_norm_rm -> kBkXTiled in parallel!
    for (uint32_t h = rank; h < LING_FW_KDA_HEADS_CHIP; h += nc) {
        noc0_read_sync(c.dram_noc0[0], ld.kda_b_addr + h * (LING_FW_DIM * 2u), LING_L1_SCRATCH_ADDR,
                       LING_FW_DIM * 2u);
        auto *bh = (float *)(kBkB + h * 32u);
        for (uint32_t t = 0u; t < M; ++t) {
            ling_bf16_matvec_o2((const uint16_t *)LING_L1_SCRATCH_ADDR,
                                (const uint16_t *)(kBkQ + t * LING_FW_DIM * 2u), bh + t, 1u, LING_FW_DIM);
        }
    }
    ling_tile_x_local_o2((const uint16_t *)kBkQ, M, LING_FW_DIM, kBkXTiled);
    sync_chip();

    // 2. 5-Way Fused q, k, v, f, g BFP8 (640 strips across 120 cores in 1 launch, streamed ONCE for all M tokens!)
    {
        const uint32_t wb[5] = {ld.kda_q_addr, ld.kda_k_addr, ld.kda_v_addr, ld.kda_f_addr, ld.kda_g_addr};
        const uint32_t no[5] = {LING_FW_KDA_PROJ_CHIP, LING_FW_KDA_PROJ_CHIP, LING_FW_KDA_PROJ_CHIP,
                                LING_FW_KDA_PROJ_CHIP, LING_FW_KDA_PROJ_CHIP};
        const uint32_t ob[5] = {kBkQ, kBkK, kBkV, kBkF, kBkG};
        ling_mvmul_multi_proj(wb, no, ob, 5u, LING_FW_DIM, M, kBkXTiled, 0u);
    }

    if (rank == 0u) {
        const uint32_t proj_b = M * LING_FW_KDA_PROJ_CHIP * 4u;
        noc0_mcast_all(kBkQ, kBkQ, proj_b, false);
        noc0_mcast_all(kBkK, kBkK, proj_b, false);
        noc0_mcast_all(kBkV, kBkV, proj_b, false);
        noc0_mcast_all(kBkF, kBkF, proj_b, false);
        noc0_mcast_all(kBkG, kBkG, proj_b, false);
    }
    sync_chip();

    // 4. L1-Resident Causal Recurrence across t=0..M-1 (100% bit-exact with M=1 on both nc>=64 and nc<64!)
    const auto *exp_A = (const float *)kBkMeta;
    const auto *dt_bias = exp_A + LING_FW_KDA_HEADS_CHIP;
    const auto *o_norm_w = dt_bias + LING_FW_KDA_PROJ_CHIP;

    if (nc >= 64u) {
        constexpr uint32_t kCwLocal      = LING_L1_SCRATCH_ADDR + 0x04000u; // 3 * 2,048 B = 6 KiB
        constexpr uint32_t kCstLocal     = LING_L1_SCRATCH_ADDR + 0x06000u; // 3 * 3 * 256 B = 2,304 B
        constexpr uint32_t kKdaPackAddr  = LING_L1_SCRATCH_ADDR + 0x10000u; // 2,064 B
        constexpr uint32_t kKdaVhatBase  = LING_L1_SCRATCH_ADDR + 0x12000u; // 4 * 512 B
        constexpr uint32_t kKdaDeltaAddr = LING_L1_SCRATCH_ADDR + 0x13000u; // 512 B
        constexpr uint32_t kKdaOutPBase  = LING_L1_SCRATCH_ADDR + 0x14000u; // 4 * 512 B

        // Load S_slice (16 KiB) and per-head conv_w/conv_st ONCE before the M-token loop!
        if (rank < 64u) {
            const uint32_t h = rank & 15u;
            const uint32_t g = rank >> 4u;
            noc0_read_sync(c.dram_noc0[h & 7u], ld.kda_state_addr + (h >> 3u) * 65536u + g * 16384u,
                           LING_L1_SCRATCH_ADDR, 16384u);
        }
        if (rank < LING_FW_KDA_HEADS_CHIP) {
            const uint32_t h = rank;
            const uint32_t h_off = h * LING_FW_KDA_HEAD_DIM;
            for (uint32_t kind = 0u; kind < 3u; ++kind) {
                const uint32_t cw_off = kind * LING_FW_KDA_PROJ_CHIP * 16u + h_off * 16u;
                noc0_read_sync(c.dram_noc0[0], ld.kda_conv_w_addr + cw_off, kCwLocal + kind * 2048u, 2048u);
                const uint32_t kbase = kind * 3u * LING_FW_KDA_PROJ_CHIP * 2u;
                for (uint32_t tap = 0u; tap < 3u; ++tap) {
                    const uint32_t st_off = kbase + tap * LING_FW_KDA_PROJ_CHIP * 2u + h_off * 2u;
                    noc0_read_sync(c.dram_noc0[0], ld.kda_conv_st_addr + st_off,
                                   kCstLocal + (kind * 3u + tap) * 256u, 256u);
                }
            }
        }
        sync_chip();

        for (uint32_t t = 0u; t < M; ++t) {
            const uint32_t t_proj = t * LING_FW_KDA_PROJ_CHIP;
            const bool do_rb_t = save_rb && (t + 1u < M) && (t < LING_MAX_RB_SLOTS);

            if (rank < LING_FW_KDA_HEADS_CHIP) {
                const uint32_t h = rank;
                const uint32_t h_off = h * LING_FW_KDA_HEAD_DIM;
                float q_conv[LING_FW_KDA_HEAD_DIM], k_conv[LING_FW_KDA_HEAD_DIM], v_conv[LING_FW_KDA_HEAD_DIM];
                auto *st_q = (uint16_t *)(kCstLocal + 0u * 768u);
                auto *st_k = (uint16_t *)(kCstLocal + 1u * 768u);
                auto *st_v = (uint16_t *)(kCstLocal + 2u * 768u);
                kda_short_conv_silu_head_o2((const float *)kBkQ + t_proj + h_off, (const float *)(kCwLocal + 0u),
                                            st_q, st_q + 128u, st_q + 256u, q_conv);
                kda_short_conv_silu_head_o2((const float *)kBkK + t_proj + h_off, (const float *)(kCwLocal + 2048u),
                                            st_k, st_k + 128u, st_k + 256u, k_conv);
                kda_short_conv_silu_head_o2((const float *)kBkV + t_proj + h_off, (const float *)(kCwLocal + 4096u),
                                            st_v, st_v + 128u, st_v + 256u, v_conv);
                if (do_rb_t && ld.kda_conv_rb_addr != 0u) {
                    FENCE();
                    for (uint32_t kind = 0u; kind < 3u; ++kind) {
                        const uint32_t kbase = kind * 3u * LING_FW_KDA_PROJ_CHIP * 2u;
                        for (uint32_t tap = 0u; tap < 3u; ++tap) {
                            const uint32_t st_off = kbase + tap * LING_FW_KDA_PROJ_CHIP * 2u + h_off * 2u;
                            noc0_write_sync(c.dram_noc0[0], ld.kda_conv_rb_addr + t * kConvB + st_off,
                                            kCstLocal + (kind * 3u + tap) * 256u, 256u);
                        }
                    }
                }
                const float b_logit_h = ((const float *)(kBkB + h * 32u))[t];
                kda_prep_head_o2(q_conv, k_conv, v_conv, (const float *)kBkF + t_proj + h_off,
                                 b_logit_h, exp_A[h], dt_bias + h_off, (KdaHeadPack *)kKdaPackAddr);
                FENCE();
                for (uint32_t g = 1u; g < 4u; ++g) {
                    noc0_write_sync(c.all_coords[h + 16u * g], kKdaPackAddr, kKdaPackAddr, sizeof(KdaHeadPack));
                }
            }
            sync_chip();

            if (rank < 64u) {
                const uint32_t h = rank & 15u;
                const uint32_t g = rank >> 4u;
                const uint32_t k0 = g * 32u;
                const auto *hp = (const KdaHeadPack *)kKdaPackAddr;
                kda_slice_pass1_4r(LING_L1_SCRATCH_ADDR, (uint32_t)(uintptr_t)(hp->alpha + k0),
                                   (uint32_t)(uintptr_t)(hp->k_norm + k0), 32u, kKdaVhatBase + g * 512u);
                FENCE();
                if (g > 0u) {
                    noc0_write_sync(c.all_coords[h], kKdaVhatBase + g * 512u, kKdaVhatBase + g * 512u, 512u);
                }
            }
            sync_chip();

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

            if (rank < 64u) {
                const uint32_t h = rank & 15u;
                const uint32_t g = rank >> 4u;
                const uint32_t k0 = g * 32u;
                const auto *hp = (const KdaHeadPack *)kKdaPackAddr;
                kda_slice_pass2_4r(LING_L1_SCRATCH_ADDR, (uint32_t)(uintptr_t)(hp->k_norm + k0),
                                   (uint32_t)(uintptr_t)(hp->q_norm + k0), kKdaDeltaAddr, hp->beta, 32u,
                                   kKdaOutPBase + g * 512u);
                FENCE();
                if (do_rb_t && ld.kda_state_rb_addr != 0u) {
                    noc0_write_sync(c.dram_noc0[h & 7u],
                                    ld.kda_state_rb_addr + t * 131072u + (h >> 3u) * 65536u + g * 16384u,
                                    LING_L1_SCRATCH_ADDR, 16384u);
                }
                if (g > 0u) {
                    noc0_write_sync(c.all_coords[h], kKdaOutPBase + g * 512u, kKdaOutPBase + g * 512u, 512u);
                }
            }
            sync_chip();

            if (rank < LING_FW_KDA_HEADS_CHIP) {
                const uint32_t h = rank;
                const uint32_t h_off = h * LING_FW_KDA_HEAD_DIM;
                const uint32_t out_addr = kBkOutBf + (t_proj + h_off) * 2u;
                kda_sum4_norm_gate_o2((const float *)kKdaOutPBase, (const float *)kBkG + t_proj + h_off, o_norm_w,
                                      (uint16_t *)out_addr);
                FENCE();
                if (rank > 0u) {
                    noc0_write_sync(c.lead_coord, out_addr, out_addr, LING_FW_KDA_HEAD_DIM * 2u);
                }
            }
            sync_chip();
        }

        // Write final S_slice and conv_st back to live DRAM ONCE after all M tokens!
        if (rank < 64u) {
            const uint32_t h = rank & 15u;
            const uint32_t g = rank >> 4u;
            noc0_write_sync(c.dram_noc0[h & 7u], ld.kda_state_addr + (h >> 3u) * 65536u + g * 16384u,
                            LING_L1_SCRATCH_ADDR, 16384u);
        }
        if (rank < LING_FW_KDA_HEADS_CHIP) {
            const uint32_t h = rank;
            const uint32_t h_off = h * LING_FW_KDA_HEAD_DIM;
            for (uint32_t kind = 0u; kind < 3u; ++kind) {
                const uint32_t kbase = kind * 3u * LING_FW_KDA_PROJ_CHIP * 2u;
                for (uint32_t tap = 0u; tap < 3u; ++tap) {
                    const uint32_t st_off = kbase + tap * LING_FW_KDA_PROJ_CHIP * 2u + h_off * 2u;
                    noc0_write_sync(c.dram_noc0[0], ld.kda_conv_st_addr + st_off,
                                    kCstLocal + (kind * 3u + tap) * 256u, 256u);
                }
            }
        }
        sync_chip();
    } else {
        // 8-core simulator path (nc < 64): exact same kda_head_recurrence_o2 as M=1!
        constexpr uint32_t kCwLocal  = LING_L1_SCRATCH_ADDR + 0x10000u; // 6 KiB
        constexpr uint32_t kCstLocal = LING_L1_SCRATCH_ADDR + 0x12000u; // 2,304 B
        for (uint32_t h = rank; h < LING_FW_KDA_HEADS_CHIP; h += nc) {
            const uint32_t h_off = h * LING_FW_KDA_HEAD_DIM;
            const uint32_t st_ch = h & 7u;
            const uint32_t st_off_ch = (h >> 3u) * 65536u;
            noc0_read_sync(c.dram_noc0[st_ch], ld.kda_state_addr + st_off_ch, LING_L1_SCRATCH_ADDR, 65536u);
            for (uint32_t kind = 0u; kind < 3u; ++kind) {
                const uint32_t cw_off = kind * LING_FW_KDA_PROJ_CHIP * 16u + h_off * 16u;
                noc0_read_sync(c.dram_noc0[0], ld.kda_conv_w_addr + cw_off, kCwLocal + kind * 2048u, 2048u);
                const uint32_t kbase = kind * 3u * LING_FW_KDA_PROJ_CHIP * 2u;
                for (uint32_t tap = 0u; tap < 3u; ++tap) {
                    const uint32_t st_off = kbase + tap * LING_FW_KDA_PROJ_CHIP * 2u + h_off * 2u;
                    noc0_read_sync(c.dram_noc0[0], ld.kda_conv_st_addr + st_off,
                                   kCstLocal + (kind * 3u + tap) * 256u, 256u);
                }
            }
            for (uint32_t t = 0u; t < M; ++t) {
                const uint32_t t_proj = t * LING_FW_KDA_PROJ_CHIP;
                float q_conv[LING_FW_KDA_HEAD_DIM], k_conv[LING_FW_KDA_HEAD_DIM], v_conv[LING_FW_KDA_HEAD_DIM];
                auto *st_q = (uint16_t *)(kCstLocal + 0u * 768u);
                auto *st_k = (uint16_t *)(kCstLocal + 1u * 768u);
                auto *st_v = (uint16_t *)(kCstLocal + 2u * 768u);
                kda_short_conv_silu_head_o2((const float *)kBkQ + t_proj + h_off, (const float *)(kCwLocal + 0u),
                                            st_q, st_q + 128u, st_q + 256u, q_conv);
                kda_short_conv_silu_head_o2((const float *)kBkK + t_proj + h_off, (const float *)(kCwLocal + 2048u),
                                            st_k, st_k + 128u, st_k + 256u, k_conv);
                kda_short_conv_silu_head_o2((const float *)kBkV + t_proj + h_off, (const float *)(kCwLocal + 4096u),
                                            st_v, st_v + 128u, st_v + 256u, v_conv);
                const float b_logit_h = ((const float *)(kBkB + h * 32u))[t];
                const uint32_t out_addr = kBkOutBf + (t_proj + h_off) * 2u;
                kda_head_recurrence_o2((float *)LING_L1_SCRATCH_ADDR, q_conv, k_conv, v_conv,
                                       (const float *)kBkF + t_proj + h_off, (const float *)kBkG + t_proj + h_off,
                                       b_logit_h, exp_A[h], dt_bias + h_off, o_norm_w, (uint16_t *)out_addr);
                FENCE();
                if (save_rb && (t + 1u < M) && (t < LING_MAX_RB_SLOTS)) {
                    if (ld.kda_state_rb_addr != 0u) {
                        noc0_write_sync(c.dram_noc0[st_ch], ld.kda_state_rb_addr + t * 131072u + st_off_ch,
                                        LING_L1_SCRATCH_ADDR, 65536u);
                    }
                    if (ld.kda_conv_rb_addr != 0u) {
                        for (uint32_t kind = 0u; kind < 3u; ++kind) {
                            const uint32_t kbase = kind * 3u * LING_FW_KDA_PROJ_CHIP * 2u;
                            for (uint32_t tap = 0u; tap < 3u; ++tap) {
                                const uint32_t st_off = kbase + tap * LING_FW_KDA_PROJ_CHIP * 2u + h_off * 2u;
                                noc0_write_sync(c.dram_noc0[0], ld.kda_conv_rb_addr + t * kConvB + st_off,
                                                kCstLocal + (kind * 3u + tap) * 256u, 256u);
                            }
                        }
                    }
                }
                if (rank > 0u) {
                    noc0_write_sync(c.lead_coord, out_addr, out_addr, LING_FW_KDA_HEAD_DIM * 2u);
                }
            }
            noc0_write_sync(c.dram_noc0[st_ch], ld.kda_state_addr + st_off_ch, LING_L1_SCRATCH_ADDR, 65536u);
            for (uint32_t kind = 0u; kind < 3u; ++kind) {
                const uint32_t kbase = kind * 3u * LING_FW_KDA_PROJ_CHIP * 2u;
                for (uint32_t tap = 0u; tap < 3u; ++tap) {
                    const uint32_t st_off = kbase + tap * LING_FW_KDA_PROJ_CHIP * 2u + h_off * 2u;
                    noc0_write_sync(c.dram_noc0[0], ld.kda_conv_st_addr + st_off,
                                    kCstLocal + (kind * 3u + tap) * 256u, 256u);
                }
            }
        }
        sync_chip();
    }

    // 5. Batched o_proj [4096, 2048]/chip -> chunked ERISC1 AR -> residual add into x_dram_addr!
    if (rank == 0u) {
        noc0_mcast_all(kBkOutBf, kBkOutBf, M * LING_FW_KDA_PROJ_CHIP * 2u, false);
    }
    sync_chip();
    ling_tile_x_local_o2((const uint16_t *)kBkOutBf, M, LING_FW_KDA_PROJ_CHIP, kBkXTiled);
    sync_chip();
    ling_mvmul_batch(ld.kda_o_addr, LING_FW_DIM, LING_FW_KDA_PROJ_CHIP, M, kBkXTiled, kBkQ, c.num_chips > 1u, 0u);
    if (rank == 0u) {
        ling_add_residual_bf16_o2((uint16_t *)kBkX, (const float *)kBkQ, M * LING_FW_DIM);
        FENCE();
        noc0_write_sync(c.dram_noc0[0], ling_x_dram_addr(), kBkX, M * LING_FW_DIM * 2u);
    }
    sync_chip();
}

// ============================================================================
// 2. Batched CSA Sparse MLA Layer (M = 2..8): batches q_a, kv_a, Step 3 BF16
//    projections, q_b, and dense across all M tokens; runs exact causal KV/indexer
//    and attention per t=0..M-1 with optional GDDR6 idx_ring rollback saves!
// ============================================================================
constexpr uint32_t kBcX        = LING_L1_ACT_ADDR + 0x00000u; //  64 KiB [M][4096] BF16
constexpr uint32_t kBcXTiled   = LING_L1_ACT_ADDR + 0x10000u; //  64 KiB tiled BF16
constexpr uint32_t kBcQStates  = LING_L1_ACT_ADDR + 0x20000u; //  96 KiB (h_norm_rm[64K] -> q_states[M][3072] FP32)
constexpr uint32_t kBcQLoraF   = LING_L1_ACT_ADDR + 0x38000u; //  48 KiB q_lora_f[M][1536] FP32
constexpr uint32_t kBcQLoraB   = LING_L1_ACT_ADDR + 0x44000u; //  24 KiB q_lora_b[M][1536] BF16
constexpr uint32_t kBcKvF      = LING_L1_ACT_ADDR + 0x4A000u; //  20 KiB kv_f[M][576] FP32 (18,432 B)
constexpr uint32_t kBcMeta     = LING_L1_ACT_ADDR + 0x4F000u; //  12 KiB csa_meta (11,392 B)
constexpr uint32_t kBcS3Out    = LING_L1_ACT_ADDR + 0x52000u; //  10 KiB s3_out[304][8] FP32 (9,728 B)
constexpr uint32_t kBcOutBf    = LING_L1_ACT_ADDR + 0x54800u; //  32 KiB out_bf16[M][2048] BF16
constexpr uint32_t kBcGates    = LING_L1_ACT_ADDR + 0x5C800u; // 512 B   gates[M][16] FP32
constexpr uint32_t kBcCosSin   = LING_L1_ACT_ADDR + 0x5CA00u; //   2 KiB cossin[M][64] FP32
constexpr uint32_t kBcIdxRing  = LING_L1_ACT_ADDR + 0x5D200u; // 2.5 KiB idx_ring (2,304 B)
constexpr uint32_t kBcIdxWp    = LING_L1_ACT_ADDR + 0x5DC00u; //   1 KiB idx_wp[M][32] FP32
constexpr uint32_t kBcQIdx     = LING_L1_ACT_ADDR + 0x60000u; //  16 KiB q_idx[32*128] FP32 (Step 7: 128K dense_out!)
constexpr uint32_t kBcSelToks  = LING_L1_ACT_ADDR + 0x64000u; //  16 KiB sel_toks[1 + 2052]
constexpr uint32_t kBcBlkScr   = LING_L1_ACT_ADDR + 0x68000u; //  96 KiB blk_scores[24576]

[[gnu::noinline, gnu::optimize("Os")]] static void ling_run_csa_layer_batch(uint32_t layer_idx, uint32_t pos0,
                                                                            uint32_t M, bool save_rb) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const volatile LingLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const bool no_indexer = (ld.flags & LING_LAYER_FLAG_NO_INDEXER) != 0u;
    const bool any_sparse_idx = (!no_indexer) && ((pos0 + M) >= (LING_FW_IDX_BUDGET + 1u) * LING_FW_IDX_RATIO);

    // 1. Load x[M][4096], input_norm, csa_meta -> h_norm_rm in kBcQStates -> mcast + tile
    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], ling_x_dram_addr(), kBcX, M * LING_FW_DIM * 2u);
        noc0_read_sync(c.dram_noc0[0], ld.input_norm_addr, LING_L1_SCRATCH_ADDR, LING_FW_DIM * 4u);
        noc0_read_sync(c.dram_noc0[0], ld.csa_meta_addr, kBcMeta, 2848u * 4u);
        for (uint32_t t = 0u; t < M; ++t) {
            ling_rmsnorm_bf16_o2((const uint16_t *)(kBcX + t * LING_FW_DIM * 2u), (const float *)LING_L1_SCRATCH_ADDR,
                                 (uint16_t *)(kBcQStates + t * LING_FW_DIM * 2u), LING_FW_DIM, 1.0e-6f);
        }
        FENCE();
        noc0_mcast_all(kBcQStates, kBcQStates, M * LING_FW_DIM * 2u, false);
    }
    sync_chip();

    // 1b. Multi-core Step 3 BF16 projections (g_proj, wk, wk_gate, wp) reading each weight row ONCE for all M tokens!
    {
        const uint32_t n_s3 = no_indexer ? LING_FW_CSA_HEADS_CHIP : (any_sparse_idx ? 304u : 272u);
        const uint32_t s3_chunk = (n_s3 + nc - 1u) / nc;
        const uint32_t r_beg = (rank * s3_chunk < n_s3) ? (rank * s3_chunk) : n_s3;
        const uint32_t r_end = (r_beg + s3_chunk < n_s3) ? (r_beg + s3_chunk) : n_s3;
        auto *s3_out = (float *)kBcS3Out;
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
            float *dst_r = s3_out + r * 8u;
            for (uint32_t t = 0u; t < M; ++t) {
                ling_bf16_matvec_o2((const uint16_t *)LING_L1_SCRATCH_ADDR,
                                    (const uint16_t *)(kBcQStates + t * LING_FW_DIM * 2u), dst_r + t, 1u, LING_FW_DIM);
            }
        }
        if (rank > 0u && r_beg < r_end) {
            FENCE();
            noc0_write_sync(c.lead_coord, kBcS3Out + r_beg * 32u, kBcS3Out + r_beg * 32u, (r_end - r_beg) * 32u);
        }
    }
    ling_tile_x_local_o2((const uint16_t *)kBcQStates, M, LING_FW_DIM, kBcXTiled);
    sync_chip();

    // 2. 2-Way Fused Batched q_a (96 strips) + kv_a (36 strips) = 132 strips in 1 launch!
    {
        const uint32_t wb[2] = {ld.csa_qa_addr, ld.csa_kva_addr};
        const uint32_t no[2] = {LING_FW_Q_LORA, LING_FW_CSA_KV_DIM};
        const uint32_t ob[2] = {kBcQLoraF, kBcKvF};
        ling_mvmul_multi_proj(wb, no, ob, 2u, LING_FW_DIM, M, kBcXTiled, 0u);
    }

    // 3. Lead Core 0: causal per-token q_a_ln, kv_a_ln + RoPE -> write KV cache[pos0..pos0+M-1], update 4:1 indexer
    if (rank == 0u) {
        const auto *qa_nw = (const float *)kBcMeta;
        const auto *kva_nw = qa_nw + LING_FW_Q_LORA;
        const auto *kn_w = kva_nw + LING_FW_KV_LORA;
        const auto *kn_b = kn_w + LING_FW_IDX_DIM;
        const auto *ape = kn_b + LING_FW_IDX_DIM;
        const auto *inv_freq = ape + LING_FW_IDX_RATIO * LING_FW_IDX_DIM;
        const auto *s3_out = (const float *)kBcS3Out;

        if (!no_indexer && (pos0 & 3u) > 0u) {
            noc0_read_sync(c.dram_noc0[0], ld.csa_idx_ring_addr, kBcIdxRing, 2304u);
        }
        auto *ring_k = (uint16_t *)kBcIdxRing;
        auto *ring_g = ring_k + 4u * LING_FW_IDX_DIM;
        auto *ring_cs = (float *)(ring_g + 4u * LING_FW_IDX_DIM);

        for (uint32_t t = 0u; t < M; ++t) {
            const uint32_t pos = pos0 + t;
            auto *cos32 = (float *)(kBcCosSin + t * 256u);
            float *sin32 = cos32 + 32u;
            csa_compute_rope_32_o2(pos, inv_freq, cos32, sin32);

            ling_rmsnorm_f32_to_bf16_o2((const float *)kBcQLoraF + t * LING_FW_Q_LORA, qa_nw,
                                        (uint16_t *)kBcQLoraB + t * LING_FW_Q_LORA, LING_FW_Q_LORA, 1.0e-6f);
            auto *kv_f_t = (float *)kBcKvF + t * LING_FW_CSA_KV_DIM;
            auto *kv_b_tmp = (uint16_t *)LING_L1_SCRATCH_ADDR;
            ling_rmsnorm_f32_to_bf16_o2(kv_f_t, kva_nw, kv_b_tmp, LING_FW_KV_LORA, 1.0e-6f);
            float *krot = kv_f_t + LING_FW_KV_LORA;
            csa_apply_interleave_rope64_o2(krot, cos32, sin32);
            for (uint32_t d = 0u; d < LING_FW_QK_ROPE; ++d) kv_b_tmp[LING_FW_KV_LORA + d] = ds_math::f32_to_bf16(krot[d]);
            FENCE();
            noc0_write_sync(c.dram_noc0[pos & 7u], ld.csa_kv_cache_addr + (pos >> 3u) * (LING_FW_CSA_KV_DIM * 2u),
                            LING_L1_SCRATCH_ADDR, LING_FW_CSA_KV_DIM * 2u);

            auto *gp = (float *)(kBcGates + t * 64u);
            for (uint32_t h = 0u; h < LING_FW_CSA_HEADS_CHIP; ++h) gp[h] = ds_math::fast_sigmoid(s3_out[h * 8u + t]);

            if (!no_indexer) {
                const uint32_t slot = pos & 3u;
                if (slot == 0u) memcpy((void *)ring_cs, (const void *)cos32, 256u);
                for (uint32_t d = 0u; d < LING_FW_IDX_DIM; ++d) {
                    ring_k[slot * LING_FW_IDX_DIM + d] = ds_math::f32_to_bf16(s3_out[(16u + d) * 8u + t]);
                    ring_g[slot * LING_FW_IDX_DIM + d] = ds_math::f32_to_bf16(s3_out[(144u + d) * 8u + t]);
                }
                if (save_rb && (t + 1u < M) && (t < LING_MAX_RB_SLOTS) && ld.csa_ring_rb_addr != 0u) {
                    FENCE();
                    noc0_write_sync(c.dram_noc0[0], ld.csa_ring_rb_addr + t * 2304u, kBcIdxRing, 2304u);
                }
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
                    const uint32_t blk = pos >> 2u;
                    noc0_write_sync(c.dram_noc0[blk & 7u], ld.csa_idx_blk_addr + (blk >> 3u) * (LING_FW_IDX_DIM * 2u),
                                    LING_L1_SCRATCH_ADDR, LING_FW_IDX_DIM * 2u);
                }
                if (any_sparse_idx) {
                    auto *wp = (float *)(kBcIdxWp + t * 128u);
                    for (uint32_t h = 0u; h < LING_FW_IDX_HEADS; ++h) wp[h] = s3_out[(272u + h) * 8u + t];
                }
            }
        }
        if (!no_indexer) {
            FENCE();
            noc0_write_sync(c.dram_noc0[0], ld.csa_idx_ring_addr, kBcIdxRing, 2304u);
        }
        FENCE();
        noc0_mcast_all(kBcQLoraB, kBcQLoraB, M * LING_FW_Q_LORA * 2u, false);
        noc0_mcast_all(kBcGates, kBcGates, 2560u, false); // gates[M][16] + cossin[M][64]
        if (any_sparse_idx) noc0_mcast_all(kBcIdxWp, kBcIdxWp, M * 128u, false);
    }
    sync_chip();

    // 4. Batched q_b [3072, 1536]/chip BFP8 -> kBcQStates (streamed ONCE!)
    ling_tile_x_local_o2((const uint16_t *)kBcQLoraB, M, LING_FW_Q_LORA, kBcXTiled);
    sync_chip();
    ling_mvmul_batch(ld.csa_qb_addr, LING_FW_CSA_HEADS_CHIP * LING_FW_QK_HEAD_DIM, LING_FW_Q_LORA, M,
                     kBcXTiled, kBcQStates, false, 0u);
    if (rank == 0u) {
        noc0_mcast_all(kBcQStates, kBcQStates, M * LING_FW_CSA_HEADS_CHIP * LING_FW_QK_HEAD_DIM * 4u, false);
    }
    sync_chip();

    // 5-Batch (up-front): Batch csa_idx_wqb ONCE (reusing kBcXTiled!) + 5-RISC single-read multi-token block scoring,
    // writing all M tokens' selected token lists into kBcSelToksAll (M * 8,256 B <= 66 KiB inside kBcSelToks+kBcBlkScr)
    // BEFORE Phase 6b uses LING_L1_W_RING_ADDR for 5-RISC streaming attention!
    constexpr uint32_t kBcSelStrideB = 2064u * 4u; // 8,256 B per token (1 + 2052 uint32_t, 64B aligned)
    if (any_sparse_idx) {
        constexpr uint32_t kIdxQAllL1 = LING_L1_W_RING_ADDR;            // 128 KiB: q_idx[M][4096] FP32
        constexpr uint32_t kIdxScrL1  = LING_L1_W_RING_ADDR + 0x20000u; // 192 KiB: blk_scores
        // Write MVMUL output to LING_L1_SCRATCH_ADDR (disjoint from LING_L1_W_RING_ADDR weight ring!),
        // then RoPE + copy/mcast into kIdxQAllL1 once MVMUL finishes.
        const uint32_t idx_q_bytes = M * LING_FW_IDX_HEADS * LING_FW_IDX_DIM * 4u;
        ling_mvmul_batch(ld.csa_idx_wqb_addr, LING_FW_IDX_HEADS * LING_FW_IDX_DIM, LING_FW_Q_LORA, M,
                         kBcXTiled, LING_L1_SCRATCH_ADDR, false, 0u);
        uint32_t active_mask = 0u;
        uint32_t max_blks = 0u;
        for (uint32_t t = 0u; t < M; ++t) {
            const uint32_t tot_t = pos0 + t + 1u;
            if (tot_t >= (LING_FW_IDX_BUDGET + 1u) * LING_FW_IDX_RATIO) {
                active_mask |= (1u << t);
                const uint32_t nb = tot_t >> 2u;
                if (nb > max_blks) max_blks = nb;
            }
        }
        if (rank == 0u) {
            for (uint32_t t = 0u; t < M; ++t) {
                if ((active_mask & (1u << t)) == 0u) continue;
                const auto *cos32 = (const float *)(kBcCosSin + t * 256u);
                const float *sin32 = cos32 + 32u;
                auto *qi = (float *)(LING_L1_SCRATCH_ADDR + t * LING_FW_IDX_HEADS * LING_FW_IDX_DIM * 4u);
                for (uint32_t h = 0u; h < LING_FW_IDX_HEADS; ++h) {
                    csa_apply_interleave_rope64_o2(qi + h * LING_FW_IDX_DIM, cos32, sin32);
                }
            }
            memcpy((void *)kIdxQAllL1, (const void *)LING_L1_SCRATCH_ADDR, idx_q_bytes);
            FENCE();
            noc0_mcast_all(kIdxQAllL1, kIdxQAllL1, idx_q_bytes, false);
        }
        sync_chip();

        // Multi-token single-read contiguous block scoring when M * max_blks fits in 192 KiB (<= 6,144 blks @ M=8)!
        const uint32_t score_stride_f = (max_blks + 15u) & ~15u;
        const bool multi_fit = (M * score_stride_f * 4u <= 0x30000u);
        if (multi_fit) {
            const uint32_t b_chunk = (max_blks + nc - 1u) / nc;
            const uint32_t b_beg = (rank * b_chunk < max_blks) ? (rank * b_chunk) : max_blks;
            const uint32_t b_end = (b_beg + b_chunk < max_blks) ? (b_beg + b_chunk) : max_blks;
            if (b_beg < b_end) {
                constexpr uint32_t kIdxWin = 64u; // 64 * 256 B = 16 KiB keys in LING_L1_SCRATCH_ADDR
                for (uint32_t b0 = b_beg; b0 < b_end; b0 += kIdxWin) {
                    const uint32_t bn = ((b_end - b0) > kIdxWin) ? kIdxWin : (b_end - b0);
                    for (uint32_t j0 = 0u; j0 < bn; j0 += 6u) {
                        const uint32_t sub = ((bn - j0) > 6u) ? 6u : (bn - j0);
                        uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                        for (uint32_t j = 0u; j < sub; ++j) {
                            const uint32_t blk = b0 + j0 + j;
                            noc0_read_raw(c.dram_noc0[blk & 7u],
                                          ld.csa_idx_blk_addr + (blk >> 3u) * (LING_FW_IDX_DIM * 2u),
                                          LING_L1_SCRATCH_ADDR + (j0 + j) * (LING_FW_IDX_DIM * 2u),
                                          LING_FW_IDX_DIM * 2u, 0u, rank & 3u);
                            ++rd_t;
                        }
                        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0 || !noc_id_idle(kNoc0, 0u)) {}
                    }
                    FENCE();
                    volatile Ling5RiscTaskDesc &td = task_desc();
                    td.p0 = LING_L1_SCRATCH_ADDR;
                    td.p1 = kIdxQAllL1;
                    td.p2 = kBcIdxWp;
                    td.p3 = kIdxScrL1 + b0 * 4u;
                    td.n0 = bn;
                    td.n1 = M;
                    td.n2 = active_mask;
                    td.n3 = score_stride_f;
                    FENCE();
                    run_5r_task(LING_WCMD_CSA_IDX);
                }
                if (rank > 0u) {
                    FENCE();
                    for (uint32_t t = 0u; t < M; ++t) {
                        if ((active_mask & (1u << t)) == 0u) continue;
                        const uint32_t off = kIdxScrL1 + (t * score_stride_f + b_beg) * 4u;
                        noc0_write_sync(c.lead_coord, off, off, (b_end - b_beg) * 4u);
                    }
                }
            }
            sync_chip();
        }

        // Select top-512 blocks per token t on Core 0 (or score per-t for ultra-long >24K ctx) -> mcast kBcSelToksAll!
        for (uint32_t t = 0u; t < M; ++t) {
            const uint32_t pos = pos0 + t;
            const uint32_t total_toks = pos + 1u;
            const uint32_t sel_dst = kBcSelToks + t * kBcSelStrideB;
            if ((active_mask & (1u << t)) == 0u) {
                if (rank == 0u) {
                    const uint32_t start_t = (ld.swa_window > 0u && total_toks > ld.swa_window) ? (total_toks - ld.swa_window) : 0u;
                    const uint32_t n_sel = total_toks - start_t;
                    auto *sel = (uint32_t *)sel_dst;
                    sel[0] = n_sel;
                    for (uint32_t i = 0u; i < n_sel; ++i) sel[1u + i] = start_t + i;
                }
                continue;
            }
            const uint32_t n_blks = total_toks >> 2u;
            uint32_t scores_addr = kIdxScrL1 + t * score_stride_f * 4u;
            if (!multi_fit) {
                scores_addr = kIdxScrL1;
                const uint32_t b_chunk = (n_blks + nc - 1u) / nc;
                const uint32_t b_beg = (rank * b_chunk < n_blks) ? (rank * b_chunk) : n_blks;
                const uint32_t b_end = (b_beg + b_chunk < n_blks) ? (b_beg + b_chunk) : n_blks;
                if (b_beg < b_end) {
                    constexpr uint32_t kIdxWin = 64u;
                    for (uint32_t b0 = b_beg; b0 < b_end; b0 += kIdxWin) {
                        const uint32_t bn = ((b_end - b0) > kIdxWin) ? kIdxWin : (b_end - b0);
                        for (uint32_t j0 = 0u; j0 < bn; j0 += 6u) {
                            const uint32_t sub = ((bn - j0) > 6u) ? 6u : (bn - j0);
                            uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                            for (uint32_t j = 0u; j < sub; ++j) {
                                const uint32_t blk = b0 + j0 + j;
                                noc0_read_raw(c.dram_noc0[blk & 7u],
                                              ld.csa_idx_blk_addr + (blk >> 3u) * (LING_FW_IDX_DIM * 2u),
                                              LING_L1_SCRATCH_ADDR + (j0 + j) * (LING_FW_IDX_DIM * 2u),
                                              LING_FW_IDX_DIM * 2u, 0u, rank & 3u);
                                ++rd_t;
                            }
                            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0 || !noc_id_idle(kNoc0, 0u)) {}
                        }
                        FENCE();
                        volatile Ling5RiscTaskDesc &td = task_desc();
                        td.p0 = LING_L1_SCRATCH_ADDR;
                        td.p1 = kIdxQAllL1 + t * LING_FW_IDX_HEADS * LING_FW_IDX_DIM * 4u;
                        td.p2 = kBcIdxWp + t * 128u;
                        td.p3 = scores_addr + b0 * 4u;
                        td.n0 = bn;
                        td.n1 = 1u;
                        td.n2 = 1u;
                        td.n3 = bn;
                        FENCE();
                        run_5r_task(LING_WCMD_CSA_IDX);
                    }
                    if (rank > 0u) {
                        FENCE();
                        noc0_write_sync(c.lead_coord, scores_addr + b_beg * 4u, scores_addr + b_beg * 4u,
                                        (b_end - b_beg) * 4u);
                    }
                }
                sync_chip();
            }
            if (rank == 0u) {
                const auto *scores = (const float *)scores_addr;
                auto *heap_idx = (uint32_t *)(LING_L1_SCRATCH_ADDR + 0x28000u);
                auto *heap_val = (float *)(LING_L1_SCRATCH_ADDR + 0x28800u);
                for (uint32_t i = 0u; i < LING_FW_IDX_BUDGET; ++i) {
                    heap_idx[i] = i;
                    heap_val[i] = scores[i];
                }
                auto sift_down = [&](uint32_t i) {
                    for (;;) {
                        uint32_t l = (i << 1u) + 1u;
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
                auto *sel = (uint32_t *)sel_dst;
                uint32_t n_sel = 0u;
                for (uint32_t i = 0u; i < LING_FW_IDX_BUDGET; ++i) {
                    const uint32_t b0 = heap_idx[i] << 2u;
                    sel[1u + n_sel++] = b0 + 0u;
                    sel[1u + n_sel++] = b0 + 1u;
                    sel[1u + n_sel++] = b0 + 2u;
                    sel[1u + n_sel++] = b0 + 3u;
                }
                for (uint32_t tt = n_blks << 2u; tt < total_toks; ++tt) sel[1u + n_sel++] = tt;
                sel[0] = n_sel;
            }
        }
        if (rank == 0u) {
            FENCE();
            noc0_mcast_all(kBcSelToks, kBcSelToks, M * kBcSelStrideB, false);
        }
        sync_chip();
    } else if (rank == 0u) {
        for (uint32_t t = 0u; t < M; ++t) {
            const uint32_t total_toks = pos0 + t + 1u;
            const uint32_t start_t = (ld.swa_window > 0u && total_toks > ld.swa_window) ? (total_toks - ld.swa_window) : 0u;
            const uint32_t n_sel = total_toks - start_t;
            auto *sel = (uint32_t *)(kBcSelToks + t * kBcSelStrideB);
            sel[0] = n_sel;
            for (uint32_t i = 0u; i < n_sel; ++i) sel[1u + i] = start_t + i;
        }
        FENCE();
        noc0_mcast_all(kBcSelToks, kBcSelToks, M * kBcSelStrideB, false);
    }
    sync_chip();

    // 6. Load-Once M-row 4-RISC w_kc (nc>=64) + 5-RISC streaming online softmax + Load-Once M-row 4-RISC w_vc!
    constexpr uint32_t kBatchPartBuf  = LING_L1_SCRATCH_ADDR + 0x08000u; // 64 KiB [4][M][512] w_kc or [4][M][128] w_vc
    constexpr uint32_t kBatchAllQPack = LING_L1_SCRATCH_ADDR + 0x18000u; // 18 KiB [M][576] FP32 on rank<16
    constexpr uint32_t kBatchAllCtx   = LING_L1_SCRATCH_ADDR + 0x1D000u; // 16 KiB [M][512] FP32 on rank<64
    constexpr uint32_t kCsaQPackAddr  = LING_L1_SCRATCH_ADDR + 0x28000u; //  6 KiB single-t QPack
    constexpr uint32_t kCsaPartBase   = LING_L1_SCRATCH_ADDR + 0x2A000u; // 14 KiB 7 * CsaPartial
    const bool slice_wkvc = (nc >= 64u);

    // Phase 6a-Batch (nc >= 64): Load 32 KiB w_kc slice ONCE across 64 cores, 4-RISC parallel across all M tokens!
    if (slice_wkvc) {
        if (rank < 64u) {
            const uint32_t h = rank & 15u;
            const uint32_t g = rank >> 4u;
            noc0_read_sync(c.dram_noc0[h & 7u], ld.csa_wkc_addr + (h >> 3u) * 131072u + g * 32768u,
                           LING_L1_SCRATCH_ADDR, 32768u);
            const uint32_t q_start = kBcQStates + (h * LING_FW_QK_HEAD_DIM + g * 32u) * 4u;
            csa_absorb_q_4r(q_start, LING_FW_CSA_HEADS_CHIP * LING_FW_QK_HEAD_DIM, LING_L1_SCRATCH_ADDR, 32u,
                            kBatchPartBuf + g * M * 2048u, LING_FW_KV_LORA, M);
            FENCE();
            if (g > 0u) {
                const uint32_t off_g = kBatchPartBuf + g * M * 2048u;
                noc0_write_sync(c.all_coords[h], off_g, off_g, M * 2048u);
            }
        }
        sync_chip();
        if (rank < LING_FW_CSA_HEADS_CHIP) {
            const uint32_t h = rank;
            for (uint32_t t = 0u; t < M; ++t) {
                const uint32_t qst_t_addr = kBcQStates + t * LING_FW_CSA_HEADS_CHIP * LING_FW_QK_HEAD_DIM * 4u;
                const auto *qh_in = (const float *)qst_t_addr + h * LING_FW_QK_HEAD_DIM;
                const auto *cos32 = (const float *)(kBcCosSin + t * 256u);
                const float *sin32 = cos32 + 32u;
                auto *q_abs = (float *)(kBatchAllQPack + t * 2304u);
                float *q_rot = q_abs + LING_FW_KV_LORA;
                const auto *p0 = (const float *)(kBatchPartBuf + (0u * M + t) * 2048u);
                const auto *p1 = (const float *)(kBatchPartBuf + (1u * M + t) * 2048u);
                const auto *p2 = (const float *)(kBatchPartBuf + (2u * M + t) * 2048u);
                const auto *p3 = (const float *)(kBatchPartBuf + (3u * M + t) * 2048u);
                for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) q_abs[r] = (p0[r] + p1[r]) + (p2[r] + p3[r]);
                for (uint32_t d = 0u; d < LING_FW_QK_ROPE; ++d) q_rot[d] = qh_in[LING_FW_QK_NOPE + d];
                csa_apply_interleave_rope64_o2(q_rot, cos32, sin32);
            }
            FENCE();
        }
        sync_chip();
    }

    for (uint32_t t = 0u; t < M; ++t) {
        const auto *cos32 = (const float *)(kBcCosSin + t * 256u);
        const float *sin32 = cos32 + 32u;
        const auto *gates = (const float *)(kBcGates + t * 64u);
        const uint32_t qst_t_addr = kBcQStates + t * LING_FW_CSA_HEADS_CHIP * LING_FW_QK_HEAD_DIM * 4u;
        const uint32_t out_t_addr = kBcOutBf + t * LING_FW_KDA_PROJ_CHIP * 2u;

        const auto *sel_buf = (const uint32_t *)(kBcSelToks + t * kBcSelStrideB);
        const uint32_t n_sel = sel_buf[0];
        const uint32_t *sel_toks = sel_buf + 1u;
        const bool shard_toks = (nc >= 112u && n_sel >= 112u);

        if (slice_wkvc) {
            if (shard_toks) {
                if (rank < LING_FW_CSA_HEADS_CHIP) {
                    const uint32_t h = rank;
                    const uint32_t src_qp = kBatchAllQPack + t * 2304u;
                    memcpy((void *)kCsaQPackAddr, (const void *)src_qp, 2304u);
                    FENCE();
                    for (uint32_t g = 1u; g < 7u; ++g) {
                        noc0_write_sync(c.all_coords[h + 16u * g], kCsaQPackAddr, kCsaQPackAddr, 2304u);
                    }
                }
                sync_chip();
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
                    csa_attend_range_5risc(c, ld, sel_toks, t_beg, t_end, q_abs, q_rot, LING_L1_SCRATCH_ADDR,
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
                    csa_merge_partials_o2((const CsaPartial *)kCsaPartBase, 7u, (float *)(kBatchAllCtx + t * 2048u));
                }
                sync_chip();
            } else {
                if (rank < LING_FW_CSA_HEADS_CHIP) {
                    const auto *q_abs = (const float *)(kBatchAllQPack + t * 2304u);
                    const float *q_rot = q_abs + LING_FW_KV_LORA;
                    auto *ctx = (float *)(kBatchAllCtx + t * 2048u);
                    float m_max = -1.0e30f;
                    float l_sum = 0.0f;
                    for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) ctx[r] = 0.0f;
                    csa_attend_range_5risc(c, ld, sel_toks, 0u, n_sel, q_abs, q_rot, LING_L1_SCRATCH_ADDR,
                                           m_max, l_sum, ctx);
                    const float inv_l = (l_sum > 0.0f) ? ds_math::fast_rcp(l_sum) : 0.0f;
                    for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) ctx[r] *= inv_l;
                }
                sync_chip();
            }
        } else {
            for (uint32_t h = rank; h < LING_FW_CSA_HEADS_CHIP; h += nc) {
                const auto *qh_in = (const float *)qst_t_addr + h * LING_FW_QK_HEAD_DIM;
                auto *q_abs = (float *)(LING_L1_SCRATCH_ADDR + 0x28000u);
                auto *q_rot = (float *)(LING_L1_SCRATCH_ADDR + 0x28800u); // Shared L1 for 5-RISC workers!
                for (uint32_t d = 0u; d < LING_FW_QK_ROPE; ++d) q_rot[d] = qh_in[LING_FW_QK_NOPE + d];
                csa_apply_interleave_rope64_o2(q_rot, cos32, sin32);
                const uint32_t h_ch = h & 7u;
                const uint32_t h_off = (h >> 3u) * 131072u;
                noc0_read_sync(c.dram_noc0[h_ch], ld.csa_wkc_addr + h_off, LING_L1_SCRATCH_ADDR, 131072u);
                csa_absorb_q_o2(qh_in, (const uint16_t *)LING_L1_SCRATCH_ADDR, q_abs);
                float m_max = -1.0e30f;
                float l_sum = 0.0f;
                auto *ctx = (float *)(LING_L1_SCRATCH_ADDR + 0x29000u);
                for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) ctx[r] = 0.0f;
                FENCE();
                csa_attend_range_5risc(c, ld, sel_toks, 0u, n_sel, q_abs, q_rot, LING_L1_SCRATCH_ADDR,
                                       m_max, l_sum, ctx);
                const float inv_l = (l_sum > 0.0f) ? ds_math::fast_rcp(l_sum) : 0.0f;
                for (uint32_t r = 0u; r < LING_FW_KV_LORA; ++r) ctx[r] *= inv_l;
                noc0_read_sync(c.dram_noc0[h_ch], ld.csa_wvc_addr + h_off, LING_L1_SCRATCH_ADDR, 131072u);
                const uint32_t h_dst = out_t_addr + h * LING_FW_QK_NOPE * 2u;
                csa_project_v_gated_o2(ctx, (const uint16_t *)LING_L1_SCRATCH_ADDR, gates[h], (uint16_t *)h_dst);
                FENCE();
                if (rank > 0u) noc0_write_sync(c.lead_coord, h_dst, h_dst, LING_FW_QK_NOPE * 2u);
            }
            sync_chip();
        }
    }

    // Phase 6c-Batch (nc >= 64): Load 32 KiB w_vc slice ONCE across 64 cores, 4-RISC parallel across all M tokens!
    if (slice_wkvc) {
        if (rank < LING_FW_CSA_HEADS_CHIP) {
            const uint32_t h = rank;
            FENCE();
            for (uint32_t g = 1u; g < 4u; ++g) {
                noc0_write_sync(c.all_coords[h + 16u * g], kBatchAllCtx, kBatchAllCtx, M * 2048u);
            }
        }
        sync_chip();
        if (rank < 64u) {
            const uint32_t h = rank & 15u;
            const uint32_t g = rank >> 4u;
            noc0_read_sync(c.dram_noc0[h & 7u], ld.csa_wvc_addr + (h >> 3u) * 131072u + g * 32768u,
                           LING_L1_SCRATCH_ADDR, 32768u);
            csa_project_v_4r(kBatchAllCtx + g * 128u * 4u, LING_FW_KV_LORA, LING_L1_SCRATCH_ADDR, 128u,
                             kBatchPartBuf + g * M * 512u, LING_FW_QK_NOPE, M);
            FENCE();
            if (g > 0u) {
                const uint32_t off_g = kBatchPartBuf + g * M * 512u;
                noc0_write_sync(c.all_coords[h], off_g, off_g, M * 512u);
            }
        }
        sync_chip();
        if (rank < LING_FW_CSA_HEADS_CHIP) {
            const uint32_t h = rank;
            for (uint32_t t = 0u; t < M; ++t) {
                const auto *p0 = (const float *)(kBatchPartBuf + (0u * M + t) * 512u);
                const auto *p1 = (const float *)(kBatchPartBuf + (1u * M + t) * 512u);
                const auto *p2 = (const float *)(kBatchPartBuf + (2u * M + t) * 512u);
                const auto *p3 = (const float *)(kBatchPartBuf + (3u * M + t) * 512u);
                const float gv = ((const float *)(kBcGates + t * 64u))[h];
                const uint32_t h_dst = kBcOutBf + (t * LING_FW_KDA_PROJ_CHIP + h * LING_FW_QK_NOPE) * 2u;
                auto *out_h = (uint16_t *)h_dst;
                for (uint32_t d = 0u; d < LING_FW_QK_NOPE; ++d) {
                    out_h[d] = ds_math::f32_to_bf16(((p0[d] + p1[d]) + (p2[d] + p3[d])) * gv);
                }
                FENCE();
                if (rank > 0u) noc0_write_sync(c.lead_coord, h_dst, h_dst, LING_FW_QK_NOPE * 2u);
            }
        }
        sync_chip();
    }

    // 7. Batched dense [4096, 2048]/chip -> chunked ERISC1 AR -> residual add into x_dram_addr!
    if (rank == 0u) {
        noc0_mcast_all(kBcOutBf, kBcOutBf, M * LING_FW_KDA_PROJ_CHIP * 2u, false);
    }
    sync_chip();
    ling_tile_x_local_o2((const uint16_t *)kBcOutBf, M, LING_FW_KDA_PROJ_CHIP, kBcXTiled);
    sync_chip();
    ling_mvmul_batch(ld.csa_dense_addr, LING_FW_DIM, LING_FW_KDA_PROJ_CHIP, M, kBcXTiled, kBcQIdx,
                     c.num_chips > 1u, 0u);
    if (rank == 0u) {
        ling_add_residual_bf16_o2((uint16_t *)kBcX, (const float *)kBcQIdx, M * LING_FW_DIM);
        FENCE();
        noc0_write_sync(c.dram_noc0[0], ling_x_dram_addr(), kBcX, M * LING_FW_DIM * 2u);
    }
    sync_chip();
}

// ============================================================================
// 3. Batched Dense FFN Layer (L0..L3, M = 2..8): streams w1, w3, w2 ONCE!
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void ling_run_dense_ffn_layer_batch(uint32_t layer_idx, uint32_t M) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const volatile LingLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const bool clamp10 = (ld.flags & LING_LAYER_FLAG_SWIGLU_CLAMP10) != 0u;

    constexpr uint32_t kBdX      = LING_L1_ACT_ADDR + 0x00000u; //  64 KiB [M][4096] BF16
    constexpr uint32_t kBdXTiled = LING_L1_ACT_ADDR + 0x10000u; //  64 KiB tiled BF16
    constexpr uint32_t kBdW1Out  = LING_L1_ACT_ADDR + 0x20000u; //  80 KiB (h_norm_rm[64K] -> w1_out[M][2560] FP32)
    constexpr uint32_t kBdW3Out  = LING_L1_ACT_ADDR + 0x34000u; //  80 KiB w3_out[M][2560] FP32
    constexpr uint32_t kBdHMid   = LING_L1_ACT_ADDR + 0x48000u; //  40 KiB h_mid[M][2560] BF16
    constexpr uint32_t kBdAcc    = LING_L1_ACT_ADDR + 0x52000u; // 128 KiB down_out[M][4096] FP32

    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], ling_x_dram_addr(), kBdX, M * LING_FW_DIM * 2u);
        noc0_read_sync(c.dram_noc0[0], ld.post_norm_addr, LING_L1_SCRATCH_ADDR, LING_FW_DIM * 4u);
        FENCE();
        noc0_mcast_all(kBdX, kBdX, M * LING_FW_DIM * 2u, false);
        noc0_mcast_all(LING_L1_SCRATCH_ADDR, LING_L1_SCRATCH_ADDR, LING_FW_DIM * 4u, false);
    }
    sync_chip();
    for (uint32_t t = rank; t < M; t += nc) {
        const uint32_t off = t * LING_FW_DIM * 2u;
        ling_rmsnorm_bf16_o2((const uint16_t *)(kBdX + off), (const float *)LING_L1_SCRATCH_ADDR,
                             (uint16_t *)(kBdW1Out + off), LING_FW_DIM, 1.0e-6f);
        if (rank > 0u) {
            FENCE();
            noc0_write_sync(c.lead_coord, kBdW1Out + off, kBdW1Out + off, LING_FW_DIM * 2u);
        }
    }
    sync_chip();
    if (rank == 0u) {
        noc0_mcast_all(kBdW1Out, kBdW1Out, M * LING_FW_DIM * 2u, false);
    }
    sync_chip();
    ling_tile_x_local_o2((const uint16_t *)kBdW1Out, M, LING_FW_DIM, kBdXTiled);
    sync_chip();

    // 2-Way Fused Batched w1 (160 strips) + w3 (160 strips) = 320 strips in 1 launch!
    {
        const uint32_t wb[2] = {ld.shared_w1_addr, ld.shared_w3_addr};
        const uint32_t no[2] = {LING_FW_DENSE_HIDDEN_CHIP, LING_FW_DENSE_HIDDEN_CHIP};
        const uint32_t ob[2] = {kBdW1Out, kBdW3Out};
        ling_mvmul_multi_proj(wb, no, ob, 2u, LING_FW_DIM, M, kBdXTiled, 0u);
    }
    ling_swiglu_parallel(kBdW1Out, kBdW3Out, nullptr, nullptr, kBdHMid, M, LING_FW_DENSE_HIDDEN_CHIP, clamp10, true);
    ling_tile_x_local_o2((const uint16_t *)kBdHMid, M, LING_FW_DENSE_HIDDEN_CHIP, kBdXTiled);
    sync_chip();

    ling_mvmul_batch(ld.shared_w2_addr, LING_FW_DIM, LING_FW_DENSE_HIDDEN_CHIP, M, kBdXTiled, kBdAcc,
                     c.num_chips > 1u, 0u);
    if (rank == 0u) {
        ling_add_residual_bf16_o2((uint16_t *)kBdX, (const float *)kBdAcc, M * LING_FW_DIM);
        FENCE();
        noc0_write_sync(c.dram_noc0[0], ling_x_dram_addr(), kBdX, M * LING_FW_DIM * 2u);
    }
    sync_chip();
}

// ============================================================================
// 4. Batched 512-Expert Top-8 MoE (M = 2..8) with Cross-Token Deduplication!
//    Unique experts are executed in STRICTLY ASCENDING expert_id order so
//    every token's ffn_acc matches M=1 decode bit-for-bit (max_diff == 0.0f)!
// ============================================================================
constexpr uint32_t kBmX       = LING_L1_ACT_ADDR + 0x00000u; //  64 KiB [M][4096] BF16
constexpr uint32_t kBmHNorm   = LING_L1_ACT_ADDR + 0x10000u; //  64 KiB [M][4096] BF16 (kept intact across MoE!)
constexpr uint32_t kBmXTiled  = LING_L1_ACT_ADDR + 0x20000u; //  64 KiB tiled BF16
constexpr uint32_t kBmAcc     = LING_L1_ACT_ADDR + 0x30000u; // 128 KiB ffn_acc[M][4096] FP32
constexpr uint32_t kBmYTmp    = LING_L1_ACT_ADDR + 0x50000u; // 128 KiB y_tmp[M][4096] FP32 (also router_logits[16K])
constexpr uint32_t kBmW1Out   = LING_L1_ACT_ADDR + 0x70000u; //  10 KiB w1_out[M][320] FP32
constexpr uint32_t kBmW3Out   = LING_L1_ACT_ADDR + 0x72800u; //  10 KiB w3_out[M][320] FP32
constexpr uint32_t kBmHMid    = LING_L1_ACT_ADDR + 0x75000u; //   5 KiB h_mid[M][320] BF16
constexpr uint32_t kBmScales  = LING_L1_ACT_ADDR + 0x76400u; //  19 KiB exp_scales (18,944 B)
constexpr uint32_t kBmRtrBias = LING_L1_ACT_ADDR + 0x7B000u; //   2 KiB router_bias[512] FP32
constexpr uint32_t kBmExpTbl  = LING_L1_ACT_ADDR + 0x7B800u; //   2 KiB exp_slot_table[512] uint32_t

[[gnu::noinline, gnu::optimize("Os")]] static void ling_run_moe_exec_body_batch(uint32_t layer_idx, uint32_t M) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const volatile LingLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const bool clamp10 = (ld.flags & LING_LAYER_FLAG_SWIGLU_CLAMP10) != 0u;
    const bool exp_bfp8 = (ld.flags & LING_LAYER_FLAG_EXP_BFP8) != 0u;
    const uint32_t exp_wfmt = exp_bfp8 ? 0u : 1u;

    // Distributed local_acc ([my_strips][M][16] <= 16 KiB) at LING_L1_SCRATCH_ADDR + cached full-M tiled h_norm (64 KiB)
    // at LING_L1_SCRATCH_ADDR + 0x20000u (completely disjoint from ERISC1 AR staging at +0x10000u..+0x20000u!).
    auto *local_acc = (float *)LING_L1_SCRATCH_ADDR;
    constexpr uint32_t kBmAllXTiled = LING_L1_SCRATCH_ADDR + 0x20000u;

    // 3. Shared Expert (batched M rows) -> initialize distributed local_acc directly (ZERO NOC gather!)
    ling_tile_x_local_o2((const uint16_t *)kBmHNorm, M, LING_FW_DIM, kBmAllXTiled);
    sync_chip();
    ling_mvmul_batch(ld.shared_w1_addr, LING_FW_MOE_HIDDEN_CHIP, LING_FW_DIM, M, kBmAllXTiled, kBmW1Out, false, 0u);
    ling_mvmul_batch(ld.shared_w3_addr, LING_FW_MOE_HIDDEN_CHIP, LING_FW_DIM, M, kBmAllXTiled, kBmW3Out, false, 0u);
    ling_swiglu_parallel(kBmW1Out, kBmW3Out, nullptr, nullptr, kBmHMid, M, LING_FW_MOE_HIDDEN_CHIP, clamp10, true);
    ling_tile_x_local_o2((const uint16_t *)kBmHMid, M, LING_FW_MOE_HIDDEN_CHIP, kBmXTiled);
    sync_chip();
    ling_mvmul_w2_acc_local(ld.shared_w2_addr, LING_FW_DIM, LING_FW_MOE_HIDDEN_CHIP, M, M, kBmXTiled, local_acc,
                            nullptr, nullptr, nullptr, true, false, 0u);

    // 4. Deduplicated Unique Routed Experts in strictly ascending expert_id order!
    // Milestone 3k: Process in windows of U_WIN = 8 consecutive unique experts using kBmAcc+kBmYTmp
    // ([0x070000..0x09D000), 100% free before Step 5 gather!): parallel 8-core scale load + fused 120-core
    // cnt==1 (w1+w3) & SwiGLU + fused pipelined w2 across maximal contiguous cnt==1 runs!
    const uint32_t nc = c.num_cores;
    const uint32_t tile_b = exp_bfp8 ? 272u : 144u;
    const uint32_t w13_ch_b = 3u * LING_FW_DIM_TILES * tile_b;
    const uint32_t w2_ch_b = 32u * LING_FW_MOE_TILES_CHIP * tile_b;
    const auto *br = (const volatile LingBatchRouterResult *)LING_L1_SCALAR_ADDR;
    const uint32_t n_uniq = br->num_unique;

    constexpr uint32_t kUWin = 8u;
    constexpr uint32_t kBmWinW13   = LING_L1_ACT_ADDR + 0x30000u; //  20 KiB [8][640] FP32
    constexpr uint32_t kBmWinHMid1 = LING_L1_ACT_ADDR + 0x36000u; //   5 KiB [8][320] BF16 (640 B stride, 16B aligned)
    constexpr uint32_t kBmWinAdAll = LING_L1_ACT_ADDR + 0x38000u; // 128 KiB [8][4096] FP32
    constexpr uint32_t kBmWinAgAu  = LING_L1_ACT_ADDR + 0x58000u; //  20 KiB [8][640] FP32 (2,560 B/expert)
    constexpr uint32_t kBmScTmp    = LING_L1_SCRATCH_ADDR + 0x10000u; // 18,944 B (disjoint from local_acc & kBmAllXTiled)

    for (uint32_t u0 = 0u; u0 < n_uniq; u0 += kUWin) {
        uint32_t w1_w[kUWin], w3_w[kUWin], w2_w[kUWin], sc_w[kUWin], cnt_w[kUWin];
        uint8_t act_w[kUWin][LING_MAX_BATCH];
        float rw_w[kUWin][LING_MAX_BATCH];
        uint32_t bn = 0u;
        const uint32_t u_lim = (u0 + kUWin < n_uniq) ? (u0 + kUWin) : n_uniq;
        for (uint32_t u = u0; u < u_lim; ++u) {
            const uint32_t slot_addr = br->unique_slots[u];
            const uint8_t mask = br->tok_mask[u];
            if (slot_addr == 0u || mask == 0u) continue;
            const uint16_t eid = br->unique_eids[u];
            uint32_t cnt = 0u;
            for (uint32_t t = 0u; t < M; ++t) {
                if ((mask & (1u << t)) != 0u) {
                    act_w[bn][cnt] = uint8_t(t);
                    float wt = 0.0f;
                    const uint32_t na = br->tok_num_act[t];
                    for (uint32_t k = 0u; k < na; ++k) {
                        if (br->tok_picks[t][k] == eid) { wt = br->tok_weights[t][k]; break; }
                    }
                    rw_w[bn][cnt] = wt;
                    ++cnt;
                }
            }
            if (cnt == 0u) continue;
            w1_w[bn] = slot_addr;
            w3_w[bn] = slot_addr + w13_ch_b;
            w2_w[bn] = slot_addr + 2u * w13_ch_b;
            sc_w[bn] = w2_w[bn] + w2_ch_b;
            cnt_w[bn] = cnt;
            ++bn;
        }
        if (bn == 0u) continue;

        // 4a. Parallel bn-core scale DRAM load + single mcast for all bn experts in this window!
        if (!exp_bfp8) {
            for (uint32_t j = rank; j < bn; j += nc) {
                noc0_read_sync(c.dram_noc0[0], sc_w[j], kBmScTmp,
                               (LING_FW_MOE_HIDDEN_CHIP * 2u + LING_FW_DIM) * 4u);
                const uint32_t agau_dst = kBmWinAgAu + j * (LING_FW_MOE_HIDDEN_CHIP * 2u * 4u);
                const uint32_t ad_src = kBmScTmp + LING_FW_MOE_HIDDEN_CHIP * 2u * 4u;
                const uint32_t ad_dst = kBmWinAdAll + j * (LING_FW_DIM * 4u);
                if (rank == 0u) {
                    memcpy((void *)agau_dst, (const void *)kBmScTmp, LING_FW_MOE_HIDDEN_CHIP * 2u * 4u);
                    memcpy((void *)ad_dst, (const void *)ad_src, LING_FW_DIM * 4u);
                } else {
                    noc0_write_sync(c.lead_coord, agau_dst, kBmScTmp, LING_FW_MOE_HIDDEN_CHIP * 2u * 4u);
                    noc0_write_sync(c.lead_coord, ad_dst, ad_src, LING_FW_DIM * 4u);
                }
            }
            sync_chip();
            if (rank == 0u) {
                noc0_mcast_all(kBmWinAgAu, kBmWinAgAu, bn * (LING_FW_MOE_HIDDEN_CHIP * 2u * 4u), false);
                noc0_mcast_all(kBmWinAdAll, kBmWinAdAll, bn * (LING_FW_DIM * 4u), false);
            }
            sync_chip();
        }

        // 4b. Fused 120-core (w1 + w3) + parallel SwiGLU for ALL cnt==1 experts in this window!
        uint32_t u1_j[kUWin], w1_1[kUWin], w3_1[kUWin], x_1[kUWin], j_to_p[kUWin];
        uint32_t n1 = 0u;
        for (uint32_t j = 0u; j < bn; ++j) {
            j_to_p[j] = kUWin;
            if (cnt_w[j] == 1u) {
                j_to_p[j] = n1;
                u1_j[n1] = j;
                w1_1[n1] = w1_w[j];
                w3_1[n1] = w3_w[j];
                x_1[n1] = kBmHNorm + uint32_t(act_w[j][0]) * (LING_FW_DIM * 2u);
                ++n1;
            }
        }
        if (n1 > 0u) {
            ling_mvmul_moe_w13_row1_multi(w1_1, w3_1, x_1, n1, kBmWinW13, exp_wfmt, false);
            if (rank == 0u) {
                noc0_mcast_all(kBmWinW13, kBmWinW13, n1 * (LING_FW_MOE_HIDDEN_CHIP * 2u * 4u), false);
            }
            sync_chip();
            for (uint32_t p = rank; p < n1; p += nc) {
                const uint32_t j = u1_j[p];
                const float *ag = exp_bfp8 ? nullptr : (const float *)(kBmWinAgAu + j * (LING_FW_MOE_HIDDEN_CHIP * 2u * 4u));
                const float *au = exp_bfp8 ? nullptr : (ag + LING_FW_MOE_HIDDEN_CHIP);
                const auto *w1_p = (const float *)(kBmWinW13 + p * (LING_FW_MOE_HIDDEN_CHIP * 2u * 4u));
                const float *w3_p = w1_p + LING_FW_MOE_HIDDEN_CHIP;
                const uint32_t hm_dst = kBmWinHMid1 + p * (LING_FW_MOE_HIDDEN_CHIP * 2u);
                ling_swiglu_scaled_o2(w1_p, w3_p, ag, au, (uint16_t *)hm_dst, LING_FW_MOE_HIDDEN_CHIP, clamp10);
                FENCE();
                if (rank > 0u) {
                    noc0_write_sync(c.lead_coord, hm_dst, hm_dst, LING_FW_MOE_HIDDEN_CHIP * 2u);
                }
            }
            sync_chip();
            if (rank == 0u) {
                noc0_mcast_all(kBmWinHMid1, kBmWinHMid1, n1 * (LING_FW_MOE_HIDDEN_CHIP * 2u), false);
            }
            sync_chip();
        }

        // 4c. Strictly ascending w2 accumulation (j = 0 .. bn - 1): fuse maximal contiguous cnt==1 runs!
        uint32_t j = 0u;
        while (j < bn) {
            if (cnt_w[j] == 1u) {
                uint32_t w2_r[kUWin], hm_r[kUWin], ad_r[kUWin];
                uint8_t at_r[kUWin];
                float wt_r[kUWin];
                uint32_t nr = 0u;
                while (j < bn && cnt_w[j] == 1u) {
                    const uint32_t p = j_to_p[j];
                    w2_r[nr] = w2_w[j];
                    hm_r[nr] = kBmWinHMid1 + p * (LING_FW_MOE_HIDDEN_CHIP * 2u);
                    ad_r[nr] = exp_bfp8 ? 0u : (kBmWinAdAll + j * (LING_FW_DIM * 4u));
                    at_r[nr] = act_w[j][0];
                    wt_r[nr] = rw_w[j][0];
                    ++nr;
                    ++j;
                }
                ling_mvmul_moe_w2_row1_multi(w2_r, hm_r, at_r, wt_r, exp_bfp8 ? nullptr : ad_r, nr, M,
                                             local_acc, exp_wfmt);
            } else {
                const uint32_t cnt = cnt_w[j];
                uint32_t x_use = kBmAllXTiled;
                if (cnt != M) {
                    ling_tile_x_indexed_o2((const uint16_t *)kBmHNorm, act_w[j], cnt, LING_FW_DIM, kBmXTiled);
                    sync_chip();
                    x_use = kBmXTiled;
                }
                ling_mvmul_batch(w1_w[j], LING_FW_MOE_HIDDEN_CHIP, LING_FW_DIM, cnt, x_use, kBmW1Out, false, exp_wfmt);
                ling_mvmul_batch(w3_w[j], LING_FW_MOE_HIDDEN_CHIP, LING_FW_DIM, cnt, x_use, kBmW3Out, false, exp_wfmt);
                const float *ag = exp_bfp8 ? nullptr : (const float *)(kBmWinAgAu + j * (LING_FW_MOE_HIDDEN_CHIP * 2u * 4u));
                const float *au = exp_bfp8 ? nullptr : (ag + LING_FW_MOE_HIDDEN_CHIP);
                const float *ad = exp_bfp8 ? nullptr : (const float *)(kBmWinAdAll + j * (LING_FW_DIM * 4u));
                ling_swiglu_parallel(kBmW1Out, kBmW3Out, ag, au, kBmHMid, cnt, LING_FW_MOE_HIDDEN_CHIP, clamp10, true);
                ling_tile_x_local_o2((const uint16_t *)kBmHMid, cnt, LING_FW_MOE_HIDDEN_CHIP, kBmXTiled);
                sync_chip();
                ling_mvmul_w2_acc_local(w2_w[j], LING_FW_DIM, LING_FW_MOE_HIDDEN_CHIP, cnt, M, kBmXTiled, local_acc,
                                        act_w[j], rw_w[j], ad, false, false, exp_wfmt);
                ++j;
            }
        }
    }

    // 5. Gather distributed local_acc ONCE -> chunked ERISC1 AR -> residual add into x_dram_addr!
    ling_gather_w2_acc_local(local_acc, LING_FW_DIM, M, kBmAcc);
    if (c.num_chips > 1u) {
        ling_erisc_all_reduce_f32_chunked(kBmAcc, M * LING_FW_DIM);
    }
    if (rank == 0u) {
        ling_add_residual_bf16_o2((uint16_t *)kBmX, (const float *)kBmAcc, M * LING_FW_DIM);
        FENCE();
        noc0_write_sync(c.dram_noc0[0], ling_x_dram_addr(), kBmX, M * LING_FW_DIM * 2u);
    }
    sync_chip();
}

struct alignas(64) LingRtrTokSlot {
    uint16_t picks[LING_FW_TOP_K];
    float weights[LING_FW_TOP_K];
    uint32_t _pad[4];
};
static_assert(sizeof(LingRtrTokSlot) == 64u, "LingRtrTokSlot must be 64 B");

[[gnu::noinline, gnu::optimize("Os")]] static void ling_run_moe_layer_batch(uint32_t layer_idx, uint32_t M) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const volatile LingLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const bool is_dspark = (ld.flags & LING_LAYER_FLAG_DSPARK_MOE) != 0u;
    const uint32_t num_exp = is_dspark ? 128u : LING_FW_NUM_EXPERTS;
    const uint32_t n_group = is_dspark ? 1u : LING_FW_N_GROUP;
    const uint32_t topk_grp = is_dspark ? 1u : LING_FW_TOPK_GROUP;
    const uint32_t top_k = is_dspark ? 4u : LING_FW_TOP_K;

    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], ling_x_dram_addr(), kBmX, M * LING_FW_DIM * 2u);
        noc0_read_sync(c.dram_noc0[0], ld.post_norm_addr, LING_L1_SCRATCH_ADDR, LING_FW_DIM * 4u);
        noc0_read_sync(c.dram_noc0[0], ld.router_bias_addr, kBmRtrBias, num_exp * 4u);
        noc0_read_sync(c.dram_noc0[0], ld.exp_table_addr, kBmExpTbl, num_exp * 4u);
        FENCE();
        noc0_mcast_all(kBmX, kBmX, M * LING_FW_DIM * 2u, false);
        noc0_mcast_all(LING_L1_SCRATCH_ADDR, LING_L1_SCRATCH_ADDR, LING_FW_DIM * 4u, false);
        noc0_mcast_all(kBmRtrBias, kBmRtrBias, num_exp * 4u, false);
    }
    sync_chip();
    for (uint32_t t = rank; t < M; t += nc) {
        const uint32_t off = t * LING_FW_DIM * 2u;
        ling_rmsnorm_bf16_o2((const uint16_t *)(kBmX + off), (const float *)LING_L1_SCRATCH_ADDR,
                             (uint16_t *)(kBmHNorm + off), LING_FW_DIM, 1.0e-6f);
        if (rank > 0u) {
            FENCE();
            noc0_write_sync(c.lead_coord, kBmHNorm + off, kBmHNorm + off, LING_FW_DIM * 2u);
        }
    }
    sync_chip();
    if (rank == 0u) {
        noc0_mcast_all(kBmHNorm, kBmHNorm, M * LING_FW_DIM * 2u, false);
    }
    sync_chip();
    ling_tile_x_local_o2((const uint16_t *)kBmHNorm, M, LING_FW_DIM, kBmXTiled);
    sync_chip();

    const uint32_t rtr_wfmt = (ld.flags & LING_LAYER_FLAG_RTR_BF16) ? 3u : 0u;
    ling_mvmul_batch(ld.router_w_addr, num_exp, LING_FW_DIM, M, kBmXTiled, kBmYTmp, false, rtr_wfmt);

    // Parallel M-row Router Top-K across rank < M!
    constexpr uint32_t kBmRtrPerTok = kBmYTmp + 0x8000u; // 8 x 64 B = 512 B (disjoint from [0..16K) logits!)
    if (rank == 0u) {
        noc0_mcast_all(kBmYTmp, kBmYTmp, M * num_exp * 4u, false);
    }
    sync_chip();
    float rtr_scale = 2.5f;
    if (ld.router_scale_bits != 0u) {
        const uint32_t sb = ld.router_scale_bits;
        memcpy(&rtr_scale, &sb, 4u);
    }
    for (uint32_t t = rank; t < M; t += nc) {
        auto *sl = (LingRtrTokSlot *)(kBmRtrPerTok + t * sizeof(LingRtrTokSlot));
        ling_router_group_topk_o2((const float *)kBmYTmp + t * num_exp, (const float *)kBmRtrBias,
                                  num_exp, n_group, topk_grp, top_k, rtr_scale, sl->picks, sl->weights);
        if (rank > 0u) {
            FENCE();
            noc0_write_sync(c.lead_coord, kBmRtrPerTok + t * sizeof(LingRtrTokSlot),
                            kBmRtrPerTok + t * sizeof(LingRtrTokSlot), sizeof(LingRtrTokSlot));
        }
    }
    sync_chip();

    if (rank == 0u) {
        auto *br = (LingBatchRouterResult *)LING_L1_SCALAR_ADDR;
        memset((void *)br, 0, sizeof(LingBatchRouterResult));
        br->m_rows = M;

        uint32_t n_uniq = 0u;
        for (uint32_t t = 0u; t < M; ++t) {
            const auto *sl = (const LingRtrTokSlot *)(kBmRtrPerTok + t * sizeof(LingRtrTokSlot));
            br->tok_num_act[t] = uint8_t(top_k);
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint16_t eid = sl->picks[k];
                br->tok_picks[t][k] = eid;
                br->tok_weights[t][k] = sl->weights[k];
                uint32_t found = n_uniq;
                for (uint32_t u = 0u; u < n_uniq; ++u) {
                    if (br->unique_eids[u] == eid) { found = u; break; }
                }
                if (found == n_uniq) {
                    br->unique_eids[n_uniq] = eid;
                    br->tok_mask[n_uniq] = uint8_t(1u << t);
                    ++n_uniq;
                } else {
                    br->tok_mask[found] |= uint8_t(1u << t);
                }
            }
        }

        // Sort unique_eids[0..n_uniq-1] in strictly ascending expert_id order for bit-exact M=1 parity!
        for (uint32_t i = 1u; i < n_uniq; ++i) {
            const uint16_t ke = br->unique_eids[i];
            const uint8_t km = br->tok_mask[i];
            uint32_t j = i;
            while (j > 0u && br->unique_eids[j - 1u] > ke) {
                br->unique_eids[j] = br->unique_eids[j - 1u];
                br->tok_mask[j] = br->tok_mask[j - 1u];
                --j;
            }
            br->unique_eids[j] = ke;
            br->tok_mask[j] = km;
        }
        br->num_unique = n_uniq;

        uint32_t miss_lo = 0u, miss_hi = 0u;
        const auto *tbl = (const uint32_t *)kBmExpTbl;
        for (uint32_t u = 0u; u < n_uniq; ++u) {
            const uint32_t sl = tbl[br->unique_eids[u]];
            br->unique_slots[u] = sl;
            if (sl == 0u) {
                if (u < 32u) miss_lo |= (1u << u);
                else miss_hi |= (1u << (u - 32u));
            }
        }
        const uint64_t miss64 = uint64_t(miss_lo) | (uint64_t(miss_hi) << 32u);
        br->miss_mask64 = miss64;
        step_mb().aux0 = ((miss_lo | miss_hi) != 0u) ? 1u : 0u;
        step_mb().aux1 = n_uniq;
        FENCE();
        noc0_mcast_all(LING_L1_SCALAR_ADDR, LING_L1_SCALAR_ADDR, sizeof(LingBatchRouterResult), false);
    }
    sync_chip();

    if (((const volatile LingBatchRouterResult *)LING_L1_SCALAR_ADDR)->miss_mask64 != 0ULL) {
        return;
    }
    ling_run_moe_exec_body_batch(layer_idx, M);
}

[[gnu::noinline, gnu::optimize("Os")]] static void ling_run_moe_exec_batch(uint32_t layer_idx, uint32_t M) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const volatile LingLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const bool reload_x = (step_mb().flags & LING_MB_FLAG_RELOAD_X) != 0u;
    if (reload_x) {
        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], ling_x_dram_addr(), kBmX, M * LING_FW_DIM * 2u);
            noc0_read_sync(c.dram_noc0[0], ld.post_norm_addr, LING_L1_SCRATCH_ADDR, LING_FW_DIM * 4u);
            FENCE();
            noc0_mcast_all(kBmX, kBmX, M * LING_FW_DIM * 2u, false);
            noc0_mcast_all(LING_L1_SCRATCH_ADDR, LING_L1_SCRATCH_ADDR, LING_FW_DIM * 4u, false);
        }
        sync_chip();
        for (uint32_t t = rank; t < M; t += nc) {
            const uint32_t off = t * LING_FW_DIM * 2u;
            ling_rmsnorm_bf16_o2((const uint16_t *)(kBmX + off), (const float *)LING_L1_SCRATCH_ADDR,
                                 (uint16_t *)(kBmHNorm + off), LING_FW_DIM, 1.0e-6f);
            if (rank > 0u) {
                FENCE();
                noc0_write_sync(c.lead_coord, kBmHNorm + off, kBmHNorm + off, LING_FW_DIM * 2u);
            }
        }
        sync_chip();
        if (rank == 0u) {
            noc0_mcast_all(kBmHNorm, kBmHNorm, M * LING_FW_DIM * 2u, false);
        }
        sync_chip();
    }
    if (rank == 0u) {
        noc0_mcast_all(LING_L1_SCALAR_ADDR, LING_L1_SCALAR_ADDR, sizeof(LingBatchRouterResult), false);
        step_mb().aux0 = 0u;
        step_mb().aux1 = 0u;
        FENCE();
    }
    sync_chip();
    ling_run_moe_exec_body_batch(layer_idx, M);
}

// ============================================================================
// 5. Batched Final RMSNorm + TP4 LM Head (M = 2..8): streams 171 MiB/chip ONCE!
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void ling_run_final_lm_head_batch(uint32_t layer_idx, uint32_t M) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const volatile LingLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const uint32_t total_rows = ld.lm_head_rows_chip;
    constexpr uint32_t kChunk = 1024u; // 64 strips = 4 KiB/row x M <= 32 KiB in scratch!
    constexpr uint32_t kStripB = LING_FW_DIM_TILES * 272u; // 69,632 B

    constexpr uint32_t kLmX      = LING_L1_ACT_ADDR + 0x00000u; // 64 KiB
    constexpr uint32_t kLmXTiled = LING_L1_ACT_ADDR + 0x10000u; // 64 KiB
    constexpr uint32_t kLmHNorm  = LING_L1_ACT_ADDR + 0x20000u; // 64 KiB

    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], ling_x_dram_addr(), kLmX, M * LING_FW_DIM * 2u);
        noc0_read_sync(c.dram_noc0[0], ld.input_norm_addr, LING_L1_SCRATCH_ADDR, LING_FW_DIM * 4u);
        for (uint32_t t = 0u; t < M; ++t) {
            ling_rmsnorm_bf16_o2((const uint16_t *)(kLmX + t * LING_FW_DIM * 2u), (const float *)LING_L1_SCRATCH_ADDR,
                                 (uint16_t *)(kLmHNorm + t * LING_FW_DIM * 2u), LING_FW_DIM, 1.0e-6f);
        }
        FENCE();
        noc0_mcast_all(kLmHNorm, kLmHNorm, M * LING_FW_DIM * 2u, false);
    }
    sync_chip();
    ling_tile_x_local_o2((const uint16_t *)kLmHNorm, M, LING_FW_DIM, kLmXTiled);
    sync_chip();

    float best_v[LING_MAX_BATCH];
    uint32_t best_i[LING_MAX_BATCH];
    for (uint32_t t = 0u; t < M; ++t) { best_v[t] = -1.0e30f; best_i[t] = 0u; }

    for (uint32_t r0 = 0u; r0 < total_rows; r0 += kChunk) {
        const uint32_t sub = ((total_rows - r0) > kChunk) ? kChunk : (total_rows - r0);
        const uint32_t ch_off = ((r0 >> 4u) >> 3u) * kStripB;
        ling_mvmul_batch(ld.lm_head_w_addr + ch_off, sub, LING_FW_DIM, M, kLmXTiled, LING_L1_SCRATCH_ADDR, false, 0u);
        if (rank == 0u) {
            for (uint32_t t = 0u; t < M; ++t) {
                const uint32_t src_t = LING_L1_SCRATCH_ADDR + t * sub * 4u;
                noc0_write_sync(c.dram_noc0[0], c.scratch_dram_addr + (t * total_rows + r0) * 4u, src_t, sub * 4u);
                const auto *lg = (const float *)src_t;
                for (uint32_t i = 0u; i < sub; ++i) {
                    if (lg[i] > best_v[t]) {
                        best_v[t] = lg[i];
                        best_i[t] = r0 + i;
                    }
                }
            }
        }
    }
    if (rank == 0u) {
        auto *am = (LingLmHeadBatchArgmax *)LING_L1_SCALAR_ADDR;
        for (uint32_t t = 0u; t < M; ++t) {
            am->best_i[t] = best_i[t];
            uint32_t vb = 0u;
            memcpy(&vb, &best_v[t], 4u);
            am->best_v_bits[t] = vb;
        }
        step_mb().aux0 = am->best_i[M - 1u];
        step_mb().aux1 = am->best_v_bits[M - 1u];
        FENCE();
    }
    sync_chip();
}

} // namespace
