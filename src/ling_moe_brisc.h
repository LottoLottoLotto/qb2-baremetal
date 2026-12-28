// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Bare-metal 4-chip Blackhole 512-Expert Top-8 MoE (with Hardware K-BFP4 + row_alpha OR BFP8_b)
// + Shared Expert + Dense FFN kernel for Ling-3.3-flash.
// Exact match to modeling_bailing_moe_v3_3.py::BailingMoeV3Gate (sigmoid + expert_bias +
// group_limited_topk(n_group=8, topk_group=4, top_k=8) * 2.5) & BailingMoeV3SparseMoeBlock
// (including optional swiglu_limit=10 on layers 64..71 via LING_LAYER_FLAG_SWIGLU_CLAMP10).
#pragma once

namespace {

// L1 layout inside LING_L1_ACT_ADDR (512 KiB) during MoE layer:
//   0x040000..0x042000 ( 8 KiB): x_bf16[4096] residual
//   0x042000..0x044000 ( 8 KiB): h_norm[4096] BF16
//   0x044000..0x048000 (16 KiB): ffn_acc[4096] FP32
//   0x048000..0x049000 ( 4 KiB): router_logits[512] FP32 (2 KiB) + router_bias[512] FP32 (2 KiB)
//   0x049000..0x04A000 ( 4 KiB): w1_out[320] FP32 (1280 B) + w3_out[320] FP32 (1280 B) + h_mid[320] BF16 (640 B)
//   0x04A000..0x04F000 (20 KiB): exp_scales (alpha_gate[320] + alpha_up[320] + alpha_down[4096] = 18,944 B)
//   0x050000..0x054000 (16 KiB): y_tmp[4096] FP32
//   0x054000..0x055000 ( 4 KiB): exp_slot_table[512] uint32_t (2,048 B)
constexpr uint32_t kMoeL1X         = LING_L1_ACT_ADDR + 0x00000u;
constexpr uint32_t kMoeL1HNorm     = LING_L1_ACT_ADDR + 0x02000u;
constexpr uint32_t kMoeL1Acc       = LING_L1_ACT_ADDR + 0x04000u;
constexpr uint32_t kMoeL1RtrLogits = LING_L1_ACT_ADDR + 0x08000u;
constexpr uint32_t kMoeL1RtrBias   = LING_L1_ACT_ADDR + 0x08800u;
constexpr uint32_t kMoeL1W1Out     = LING_L1_ACT_ADDR + 0x09000u;
constexpr uint32_t kMoeL1W3Out     = LING_L1_ACT_ADDR + 0x09600u;
constexpr uint32_t kMoeL1HMid      = LING_L1_ACT_ADDR + 0x09C00u;
constexpr uint32_t kMoeL1Scales    = LING_L1_ACT_ADDR + 0x0A000u;
constexpr uint32_t kMoeL1YTmp      = LING_L1_ACT_ADDR + 0x10000u;
constexpr uint32_t kMoeL1ExpTbl    = LING_L1_ACT_ADDR + 0x14000u;

// Exact BailingMoeV3Gate::forward: sigmoid + bias + group_limited_topk(n_group, topk_group, top_k) + norm * scale
[[gnu::noinline, gnu::optimize("O2")]] static void ling_router_group_topk_o2(
    const float *logits, const float *bias, uint32_t num_exp, uint32_t n_group, uint32_t topk_group,
    uint32_t top_k, float rtr_scale, uint16_t picks[LING_FW_TOP_K], float weights[LING_FW_TOP_K]) {
    auto *scores = (float *)LING_L1_SCRATCH_ADDR;
    auto *routing = (float *)(LING_L1_SCRATCH_ADDR + 2048u);
    for (uint32_t e = 0u; e < num_exp; ++e) {
        const float sc = ds_math::fast_sigmoid(logits[e]);
        scores[e] = sc;
        routing[e] = sc + bias[e];
    }

    // 1. Group scores = sum of top-2 routing scores within each group
    uint8_t grp_ok[LING_FW_N_GROUP]{};
    const uint32_t per_grp = (n_group == 1u) ? num_exp : (num_exp >> 3);
    if (n_group <= 1u) {
        grp_ok[0] = 1u;
    } else {
        float g_scores[LING_FW_N_GROUP];
        for (uint32_t g = 0u; g < n_group; ++g) {
            float m1 = -1.0e30f, m2 = -1.0e30f;
            const uint32_t e0 = g * per_grp;
            for (uint32_t i = 0u; i < per_grp; ++i) {
                const float v = routing[e0 + i];
                if (v > m1) {
                    m2 = m1;
                    m1 = v;
                } else if (v > m2) {
                    m2 = v;
                }
            }
            g_scores[g] = m1 + m2;
        }
        // 2. Select top-k groups
        for (uint32_t k = 0u; k < topk_group; ++k) {
            uint32_t bg = 0u;
            float bv = -1.0e30f;
            for (uint32_t g = 0u; g < n_group; ++g) {
                if (!grp_ok[g] && g_scores[g] > bv) {
                    bv = g_scores[g];
                    bg = g;
                }
            }
            grp_ok[bg] = 1u;
        }
    }

    // 3. Select top-k experts from the winning groups
    float w_sum = 1.0e-20f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        uint32_t be = 0u;
        float bv = -1.0e30f;
        for (uint32_t g = 0u; g < n_group; ++g) {
            if (!grp_ok[g]) continue;
            const uint32_t e0 = g * per_grp;
            for (uint32_t i = 0u; i < per_grp; ++i) {
                const uint32_t e = e0 + i;
                if (routing[e] > bv) {
                    bv = routing[e];
                    be = e;
                }
            }
        }
        picks[k] = uint16_t(be);
        weights[k] = scores[be];
        w_sum += scores[be];
        routing[be] = -1.0e30f;
    }

    // 4. Normalize and multiply by routed_scaling_factor
    const float scale = rtr_scale * ds_math::fast_rcp(w_sum);
    for (uint32_t k = 0u; k < top_k; ++k) {
        weights[k] *= scale;
    }
}

// SwiGLU with optional row-calibration scales (alpha_g, alpha_u) and optional clamp10 (L64..L71).
// Matches modeling_bailing_moe_v3_3.py::BailingMoeV3MLP::forward exactly:
//   gate = silu(gate * alpha_g); if clamp10: gate = min(gate, 10), up = clamp(up, -10, 10); out = bf16(gate * up)
[[gnu::noinline, gnu::optimize("O2")]] static void ling_swiglu_scaled_o2(
    const float *g_in, const float *u_in, const float *alpha_g, const float *alpha_u,
    uint16_t *out_bf16, uint32_t n, bool clamp10) {
    for (uint32_t i = 0u; i < n; ++i) {
        const float ag = alpha_g ? alpha_g[i] : 1.0f;
        const float au = alpha_u ? alpha_u[i] : 1.0f;
        float gv = ds_math::fast_silu(g_in[i] * ag);
        float uv = u_in[i] * au;
        if (clamp10) {
            if (gv > 10.0f) gv = 10.0f;
            if (uv > 10.0f) uv = 10.0f;
            else if (uv < -10.0f) uv = -10.0f;
        }
        out_bf16[i] = ds_math::f32_to_bf16(gv * uv);
    }
}

// Multi-core parallel SwiGLU over [rows, cols_per_row] (cols_per_row multiple of 16: 320 or 2560).
// When total >= 640 and nc > 1: distributes 16-elem (32 B) strips across all active cores!
[[gnu::noinline, gnu::optimize("Os")]] static void ling_swiglu_parallel(
    uint32_t w1_l1, uint32_t w3_l1, const float *alpha_g, const float *alpha_u, uint32_t out_bf16_l1,
    uint32_t rows, uint32_t cols_per_row, bool clamp10, bool bcast_out) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t total = rows * cols_per_row;
    if (total < 640u || nc <= 1u) {
        if (rank == 0u) {
            for (uint32_t r = 0u; r < rows; ++r) {
                ling_swiglu_scaled_o2((const float *)w1_l1 + r * cols_per_row,
                                      (const float *)w3_l1 + r * cols_per_row, alpha_g, alpha_u,
                                      (uint16_t *)out_bf16_l1 + r * cols_per_row, cols_per_row, clamp10);
            }
            FENCE();
            if (bcast_out) noc0_mcast_all(out_bf16_l1, out_bf16_l1, total * 2u, false);
        }
        sync_chip();
        return;
    }

    if (rank == 0u) {
        noc0_mcast_all(w1_l1, w1_l1, total * 4u, false);
        noc0_mcast_all(w3_l1, w3_l1, total * 4u, false);
    }
    sync_chip();

    const uint32_t n_s16 = total >> 4u;
    const uint32_t cols16 = cols_per_row >> 4u;
    const uint32_t chunk = (n_s16 + nc - 1u) / nc;
    const uint32_t s_beg = (rank * chunk < n_s16) ? (rank * chunk) : n_s16;
    const uint32_t s_end = (s_beg + chunk < n_s16) ? (s_beg + chunk) : n_s16;
    if (s_beg < s_end) {
        uint32_t col16 = s_beg;
        while (col16 >= cols16) col16 -= cols16;
        for (uint32_t s = s_beg; s < s_end; ++s) {
            const uint32_t elem0 = s << 4u;
            const uint32_t col0 = col16 << 4u;
            ling_swiglu_scaled_o2((const float *)w1_l1 + elem0, (const float *)w3_l1 + elem0,
                                  alpha_g ? (alpha_g + col0) : nullptr, alpha_u ? (alpha_u + col0) : nullptr,
                                  (uint16_t *)out_bf16_l1 + elem0, 16u, clamp10);
            if (++col16 == cols16) col16 = 0u;
        }
        FENCE();
        if (rank > 0u) {
            const uint32_t off_b = s_beg * 32u;
            const uint32_t len_b = (s_end - s_beg) * 32u;
            if (c.is_silicon != 0u && (rank & 1u) != 0u) {
                const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 1u;
                noc1_write_async(c.lead_noc1_coord, out_bf16_l1 + off_b, out_bf16_l1 + off_b, len_b, 9u, rank & 3u);
                noc1_wait_wr_ack(wr_t, 9u);
            } else {
                noc0_write_sync(c.lead_coord, out_bf16_l1 + off_b, out_bf16_l1 + off_b, len_b);
            }
        }
    }
    sync_chip();
    if (bcast_out) {
        if (rank == 0u) noc0_mcast_all(out_bf16_l1, out_bf16_l1, total * 2u, false);
        sync_chip();
    }
}

// Shared body: executes Shared Expert + Top-K Routed Experts from LingRouterResult::exp_slots[] + AR + residual.
// Milestone 3k: Fused 120-core multi-expert (w1+w3) + parallel 8-core scale/SwiGLU + fused pipelined w2!
[[gnu::noinline, gnu::optimize("Os")]] static void ling_run_moe_exec_body(uint32_t layer_idx) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const volatile LingLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const bool clamp10 = (ld.flags & LING_LAYER_FLAG_SWIGLU_CLAMP10) != 0u;
    const bool exp_bfp8 = (ld.flags & LING_LAYER_FLAG_EXP_BFP8) != 0u;
    const uint32_t exp_wfmt = exp_bfp8 ? 0u : 1u;

    // 3. Shared Expert: fuse (w1 + w3) across 40 cores -> SwiGLU -> w2 into distributed local_acc!
    auto *local_acc = (float *)LING_L1_SCRATCH_ADDR;
    {
        const uint32_t sw1 = ld.shared_w1_addr;
        const uint32_t sw3 = ld.shared_w3_addr;
        const uint32_t sx = kMoeL1HNorm;
        ling_mvmul_moe_w13_row1_multi(&sw1, &sw3, &sx, 1u, kMoeL1W1Out, 0u, true);
    }
    if (rank == 0u) {
        ling_swiglu_scaled_o2((const float *)kMoeL1W1Out, (const float *)kMoeL1W1Out + LING_FW_MOE_HIDDEN_CHIP,
                              nullptr, nullptr, (uint16_t *)kMoeL1HMid, LING_FW_MOE_HIDDEN_CHIP, clamp10);
        FENCE();
    }
    sync_chip();
    ling_mvmul_w2_acc_local(ld.shared_w2_addr, LING_FW_DIM, LING_FW_MOE_HIDDEN_CHIP, 1u, 1u, kMoeL1HMid,
                            local_acc, nullptr, nullptr, nullptr, true, true, 0u);

    // 4. Top-K Routed Experts (Hardware K-BFP4 wfmt=1 + row_alpha, OR BFP8_b wfmt=0 — ZERO software weight unpack!)
    const uint32_t tile_b = exp_bfp8 ? 272u : 144u;
    const uint32_t w13_ch_b = 3u * LING_FW_DIM_TILES * tile_b;       // 110,592 B (BFP4) or 208,896 B (BFP8)
    const uint32_t w2_ch_b = 32u * LING_FW_MOE_TILES_CHIP * tile_b;  //  92,160 B (BFP4) or 174,080 B (BFP8)
    const auto *rr = (const volatile LingRouterResult *)LING_L1_SCALAR_ADDR;
    const uint32_t n_act = rr->num_active;

    // Execute & accumulate in ascending expert_id order (leaving rr->picks[] untouched in LING_L1_SCALAR_ADDR!)
    // so M=1 and M=2..8 deduplicated batches have 100% IEEE-754 bit-exact identical accumulation order!
    uint32_t ord[LING_FW_TOP_K];
    for (uint32_t i = 0u; i < n_act; ++i) ord[i] = i;
    for (uint32_t i = 1u; i < n_act; ++i) {
        const uint32_t key = ord[i];
        const uint16_t ke = rr->picks[key];
        uint32_t j = i;
        while (j > 0u && rr->picks[ord[j - 1u]] > ke) {
            ord[j] = ord[j - 1u];
            --j;
        }
        ord[j] = key;
    }

    // Unused L1 inside LING_L1_ACT_ADDR ([0x056000..0x080000), well below LING_L1_W_RING_ADDR = 0x0C0000)
    constexpr uint32_t kMoeL1W13All  = LING_L1_ACT_ADDR + 0x16000u; //  20 KiB [8][640] FP32
    constexpr uint32_t kMoeL1HMidAll = LING_L1_ACT_ADDR + 0x1B000u; //   5 KiB [8][320] BF16 (640 B stride, 16B aligned)
    constexpr uint32_t kMoeL1AdAll   = LING_L1_ACT_ADDR + 0x20000u; // 128 KiB [8][4096] FP32

    uint32_t w1_arr[LING_FW_TOP_K], w3_arr[LING_FW_TOP_K], w2_arr[LING_FW_TOP_K], sc_arr[LING_FW_TOP_K];
    uint32_t x_arr[LING_FW_TOP_K], hmid_arr[LING_FW_TOP_K], ad_arr[LING_FW_TOP_K];
    float wt_arr[LING_FW_TOP_K];
    uint32_t n_v = 0u;
    for (uint32_t idx = 0u; idx < n_act; ++idx) {
        const uint32_t k = ord[idx];
        const uint32_t slot_addr = rr->exp_slots[k];
        if (slot_addr == 0u) continue;
        w1_arr[n_v] = slot_addr;
        w3_arr[n_v] = slot_addr + w13_ch_b;
        w2_arr[n_v] = slot_addr + 2u * w13_ch_b;
        sc_arr[n_v] = w2_arr[n_v] + w2_ch_b;
        x_arr[n_v] = kMoeL1HNorm;
        hmid_arr[n_v] = kMoeL1HMidAll + n_v * (LING_FW_MOE_HIDDEN_CHIP * 2u);
        ad_arr[n_v] = exp_bfp8 ? 0u : (kMoeL1AdAll + n_v * (LING_FW_DIM * 4u));
        wt_arr[n_v] = rr->weights[k];
        ++n_v;
    }

    if (n_v > 0u) {
        // 4a. Fused 120-core (w1 + w3) across ALL n_v routed experts in 1 launch (320 strips for n_v=8)!
        ling_mvmul_moe_w13_row1_multi(w1_arr, w3_arr, x_arr, n_v, kMoeL1W13All, exp_wfmt, true);
        if (rank == 0u) {
            noc0_mcast_all(kMoeL1W13All, kMoeL1W13All, n_v * (LING_FW_MOE_HIDDEN_CHIP * 2u * 4u), false);
        }
        sync_chip();

        // 4b. Parallel n_v-core scale DRAM read + SwiGLU!
        constexpr uint32_t kScTmp = LING_L1_SCRATCH_ADDR + 0x10000u; // 18,944 B (disjoint from local_acc & kMoeL1XTbl)
        for (uint32_t e = rank; e < n_v; e += nc) {
            const float *ag = nullptr;
            const float *au = nullptr;
            if (!exp_bfp8) {
                noc0_read_sync(c.dram_noc0[0], sc_arr[e], kScTmp,
                               (LING_FW_MOE_HIDDEN_CHIP * 2u + LING_FW_DIM) * 4u);
                ag = (const float *)kScTmp;
                au = ag + LING_FW_MOE_HIDDEN_CHIP;
                const uint32_t ad_src = kScTmp + LING_FW_MOE_HIDDEN_CHIP * 2u * 4u;
                const uint32_t ad_dst = ad_arr[e];
                if (rank == 0u) {
                    memcpy((void *)ad_dst, (const void *)ad_src, LING_FW_DIM * 4u);
                } else {
                    noc0_write_sync(c.lead_coord, ad_dst, ad_src, LING_FW_DIM * 4u);
                }
            }
            const auto *w1_e = (const float *)(kMoeL1W13All + e * (LING_FW_MOE_HIDDEN_CHIP * 2u * 4u));
            const float *w3_e = w1_e + LING_FW_MOE_HIDDEN_CHIP;
            ling_swiglu_scaled_o2(w1_e, w3_e, ag, au, (uint16_t *)hmid_arr[e], LING_FW_MOE_HIDDEN_CHIP, clamp10);
            FENCE();
            if (rank > 0u) {
                noc0_write_sync(c.lead_coord, hmid_arr[e], hmid_arr[e], LING_FW_MOE_HIDDEN_CHIP * 2u);
            }
        }
        sync_chip();
        if (rank == 0u) {
            noc0_mcast_all(kMoeL1HMidAll, kMoeL1HMidAll, n_v * (LING_FW_MOE_HIDDEN_CHIP * 2u), false);
            if (!exp_bfp8) {
                noc0_mcast_all(kMoeL1AdAll, kMoeL1AdAll, n_v * (LING_FW_DIM * 4u), false);
            }
        }
        sync_chip();

        // 4c. Fused 120-core 4-slot pipelined w2 across ALL n_v routed experts in ascending order!
        ling_mvmul_moe_w2_row1_multi(w2_arr, hmid_arr, nullptr, wt_arr, exp_bfp8 ? nullptr : ad_arr, n_v, 1u,
                                     local_acc, exp_wfmt);
    }

    // 5. Gather distributed local_acc ONCE -> optional 4-chip ERISC1 AR -> residual add into x_dram_addr!
    ling_gather_w2_acc_local(local_acc, LING_FW_DIM, 1u, kMoeL1Acc);
    if (c.num_chips > 1u) {
        ling_erisc_all_reduce_f32(kMoeL1Acc, LING_FW_DIM);
    }
    if (rank == 0u) {
        ling_add_residual_bf16_o2((uint16_t *)kMoeL1X, (const float *)kMoeL1Acc, LING_FW_DIM);
        FENCE();
        noc0_write_sync(c.dram_noc0[0], ling_x_dram_addr(), kMoeL1X, LING_FW_DIM * 2u);
    }
    sync_chip();
}

[[gnu::noinline, gnu::optimize("Os")]] static void ling_run_moe_layer(uint32_t layer_idx) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const volatile LingLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const bool is_dspark = (ld.flags & LING_LAYER_FLAG_DSPARK_MOE) != 0u;
    const uint32_t num_exp = is_dspark ? 128u : LING_FW_NUM_EXPERTS;
    const uint32_t n_group = is_dspark ? 1u : LING_FW_N_GROUP;
    const uint32_t topk_grp = is_dspark ? 1u : LING_FW_TOPK_GROUP;
    const uint32_t top_k = is_dspark ? 4u : LING_FW_TOP_K;

    // 1. Load residual x[4096] & post_attention_layernorm -> h_norm[4096] BF16 -> mcast
    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], ling_x_dram_addr(), kMoeL1X, LING_FW_DIM * 2u);
        noc0_read_sync(c.dram_noc0[0], ld.post_norm_addr, LING_L1_SCRATCH_ADDR, LING_FW_DIM * 4u);
        ling_rmsnorm_bf16_o2((const uint16_t *)kMoeL1X, (const float *)LING_L1_SCRATCH_ADDR,
                             (uint16_t *)kMoeL1HNorm, LING_FW_DIM, 1.0e-6f);
        noc0_read_sync(c.dram_noc0[0], ld.router_bias_addr, kMoeL1RtrBias, num_exp * 4u);
        noc0_read_sync(c.dram_noc0[0], ld.exp_table_addr, kMoeL1ExpTbl, num_exp * 4u);
        FENCE();
        noc0_mcast_all(kMoeL1HNorm, kMoeL1HNorm, LING_FW_DIM * 2u, false);
    }
    sync_chip();

    // 2. Router [num_exp, 4096] (Lossless BF16 wfmt=3 when RTR_BF16 set, else BFP8_b wfmt=0) -> group_limited_topk
    const uint32_t rtr_wfmt = (ld.flags & LING_LAYER_FLAG_RTR_BF16) ? 3u : 0u;
    ling_mvmul_generic(ld.router_w_addr, num_exp, LING_FW_DIM, kMoeL1HNorm, kMoeL1RtrLogits,
                       false, false, rtr_wfmt);
    if (rank == 0u) {
        auto *rr = (LingRouterResult *)LING_L1_SCALAR_ADDR;
        float rtr_scale = 2.5f;
        if (ld.router_scale_bits != 0u) {
            const uint32_t sb = ld.router_scale_bits;
            memcpy(&rtr_scale, &sb, 4u);
        }
        ling_router_group_topk_o2((const float *)kMoeL1RtrLogits, (const float *)kMoeL1RtrBias,
                                  num_exp, n_group, topk_grp, top_k, rtr_scale, rr->picks, rr->weights);
        rr->num_active = top_k;
        uint32_t miss = 0u;
        const auto *tbl = (const uint32_t *)kMoeL1ExpTbl;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t sl = tbl[rr->picks[k]];
            rr->exp_slots[k] = sl;
            if (sl == 0u) miss |= (1u << k);
        }
        rr->miss_mask = miss;
        step_mb().aux0 = (miss != 0u) ? 1u : 0u;
        step_mb().aux1 = miss;
        FENCE();
        noc0_mcast_all(LING_L1_SCALAR_ADDR, LING_L1_SCALAR_ADDR, sizeof(LingRouterResult), false);
    }
    sync_chip();

    // Cold-miss handoff: if any picked expert is not resident in GDDR6, return immediately so host
    // uploads only the missing expert(s) into the GDDR6 LRU ring and calls LING_OP_MOE_EXEC!
    if (((const volatile LingRouterResult *)LING_L1_SCALAR_ADDR)->miss_mask != 0u) {
        return;
    }
    ling_run_moe_exec_body(layer_idx);
}

// Phase 2 after host resolves cold-miss expert slots in LingRouterResult::exp_slots[] on Lead Core 0.
[[gnu::noinline, gnu::optimize("Os")]] static void ling_run_moe_exec(uint32_t layer_idx) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const volatile LingLayerDesc &ld = layer_desc(layer_idx);
    const bool reload_x = (step_mb().flags & LING_MB_FLAG_RELOAD_X) != 0u;
    if (c.core_rank == 0u) {
        if (reload_x) {
            noc0_read_sync(c.dram_noc0[0], ling_x_dram_addr(), kMoeL1X, LING_FW_DIM * 2u);
            noc0_read_sync(c.dram_noc0[0], ld.post_norm_addr, LING_L1_SCRATCH_ADDR, LING_FW_DIM * 4u);
            ling_rmsnorm_bf16_o2((const uint16_t *)kMoeL1X, (const float *)LING_L1_SCRATCH_ADDR,
                                 (uint16_t *)kMoeL1HNorm, LING_FW_DIM, 1.0e-6f);
            FENCE();
            noc0_mcast_all(kMoeL1HNorm, kMoeL1HNorm, LING_FW_DIM * 2u, false);
        }
        noc0_mcast_all(LING_L1_SCALAR_ADDR, LING_L1_SCALAR_ADDR, sizeof(LingRouterResult), false);
        step_mb().aux0 = 0u;
        step_mb().aux1 = 0u;
        FENCE();
    }
    sync_chip();
    ling_run_moe_exec_body(layer_idx);
}

// Dense FFN (L0..L3): [2560, 4096]/chip BFP8_b gate/up -> SwiGLU -> [4096, 2560]/chip BFP8_b down -> AR + residual.
[[gnu::noinline, gnu::optimize("Os")]] static void ling_run_dense_ffn_layer(uint32_t layer_idx) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const volatile LingLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const bool clamp10 = (ld.flags & LING_LAYER_FLAG_SWIGLU_CLAMP10) != 0u;
    constexpr uint32_t kDenseW1Out = LING_L1_ACT_ADDR + 0x09000u; // 10,240 B
    constexpr uint32_t kDenseW3Out = LING_L1_ACT_ADDR + 0x0C000u; // 10,240 B
    constexpr uint32_t kDenseHMid  = LING_L1_ACT_ADDR + 0x0F000u; //  5,120 B

    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], ling_x_dram_addr(), kMoeL1X, LING_FW_DIM * 2u);
        noc0_read_sync(c.dram_noc0[0], ld.post_norm_addr, LING_L1_SCRATCH_ADDR, LING_FW_DIM * 4u);
        ling_rmsnorm_bf16_o2((const uint16_t *)kMoeL1X, (const float *)LING_L1_SCRATCH_ADDR,
                             (uint16_t *)kMoeL1HNorm, LING_FW_DIM, 1.0e-6f);
        FENCE();
        noc0_mcast_all(kMoeL1HNorm, kMoeL1HNorm, LING_FW_DIM * 2u, false);
    }
    sync_chip();

    // 2-Way Fused gate_proj (160 strips) + up_proj (160 strips) = 320 strips across 120 cores in 1 launch!
    {
        const uint32_t wb[2] = {ld.shared_w1_addr, ld.shared_w3_addr};
        const uint32_t no[2] = {LING_FW_DENSE_HIDDEN_CHIP, LING_FW_DENSE_HIDDEN_CHIP};
        const uint32_t ob[2] = {kDenseW1Out, kDenseW3Out};
        ling_mvmul_multi_proj(wb, no, ob, 2u, LING_FW_DIM, 1u, kMoeL1HNorm, 0u);
    }
    ling_swiglu_parallel(kDenseW1Out, kDenseW3Out, nullptr, nullptr, kDenseHMid, 1u, LING_FW_DENSE_HIDDEN_CHIP,
                         clamp10, true);

    ling_mvmul_generic(ld.shared_w2_addr, LING_FW_DIM, LING_FW_DENSE_HIDDEN_CHIP, kDenseHMid, kMoeL1Acc,
                       c.num_chips > 1u, false, 0u);
    if (rank == 0u) {
        ling_add_residual_bf16_o2((uint16_t *)kMoeL1X, (const float *)kMoeL1Acc, LING_FW_DIM);
        FENCE();
        noc0_write_sync(c.dram_noc0[0], ling_x_dram_addr(), kMoeL1X, LING_FW_DIM * 2u);
    }
    sync_chip();
}

} // namespace
