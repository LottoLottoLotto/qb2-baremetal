// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stage-5A Bare-Metal 4-Chip DSpark Drafter Overlay (included by brisc_ds_dec.cpp).
// Implements DS_OP_STEP_DSPARK = 2u:
//   - Main-model hidden state projection (`remember` via mtp.0.main_proj + main_norm + 3x wkv)
//   - 3 DSpark layers (mtp.0..2) for BLOCK = 5 tokens (last_tok + 4 x NOISE = 128799)
//     with bidirectional SWA-128 attention (both_ways = true) and 3-expert MXFP4 SwiGLU
//     using all 384 permanently resident DSpark experts in GDDR6 (ZERO PCIe streaming!)
//   - Final collapse + mtp.2.norm + along-K MSE-optimal BFP4_b Draft LM Head (ZERO SFPU unpack!)
//   - 5-step Markov Head + 4-chip ERISC1 global argmax + Confidence Head -> DsStepMailbox
#pragma once

namespace {

// ============================================================================
// DSpark Remember Phase: projects main-model hidden states [h37, h38, h39]
//   from c.dspark_hidden_ring_dram_addr for positions [rem_start .. rem_start + rem_cnt - 1]
//   through mtp.0.main_proj + mtp.0.main_norm -> 3x wkv + kv_norm + SWA RoPE -> swa_ring!
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void dspark_remember_rows(uint32_t rem_start, uint32_t rem_cnt) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t scr = c.scratch_dram_addr;

    for (uint32_t done = 0u; done < rem_cnt; done += DS_DSPARK_BLOCK_SIZE) {
        const uint32_t rem = rem_cnt - done;
        const uint32_t rn = (rem > DS_DSPARK_BLOCK_SIZE) ? DS_DSPARK_BLOCK_SIZE : rem;

        // 1. 3 x [5120, 5120] slices of mtp.0.main_proj accumulated into kDspScrRemAcc
        for (uint32_t part = 0u; part < 3u; ++part) {
            if (rank == 0u) {
                for (uint32_t i = 0u; i < rn; ++i) {
                    const uint32_t hslot = (rem_start + done + i) % DS_SWA_RING;
                    const uint32_t haddr = c.dspark_hidden_ring_dram_addr + (hslot >> 3) * (3u * DS_DIM * 2u) +
                                           part * (DS_DIM * 2u);
                    noc0_read_sync(c.dram_noc0[hslot & 7u], haddr, kDspXUntiledL1 + i * DS_DIM * 2u, DS_DIM * 2u);
                }
            }
            dspark_mvmul_generic(c.dspark_main_proj_dram_addr + part * DS_DSPARK_MAIN_PROJ_PART_CH, DS_DIM, DS_DIM, rn,
                                 0u, kDspXUntiledL1, DS_L1_SCRATCH_ADDR, false, true);
            if (rank == 0u) {
                for (uint32_t i = 0u; i < rn; ++i) {
                    auto *cur = (float *)(DS_L1_SCRATCH_ADDR + i * DS_DIM * 4u);
                    if (part > 0u) {
                        noc0_read_sync(c.dram_noc0[i], scr + kDspScrRemAcc, DS_L1_FFN_ACC_ADDR, DS_DIM * 4u);
                        const auto *prev = (const float *)DS_L1_FFN_ACC_ADDR;
                        for (uint32_t d = 0u; d < DS_DIM; ++d) {
                            cur[d] += prev[d];
                        }
                        FENCE();
                    }
                    noc0_write_sync(c.dram_noc0[i], scr + kDspScrRemAcc, DS_L1_SCRATCH_ADDR + i * DS_DIM * 4u,
                                    DS_DIM * 4u);
                }
            }
            sync_chip();
        }

        // 2. Apply mtp.0.main_norm RMSNorm -> BF16 [rn, 5120] -> tile & mcast ONCE for all 3 DSpark layers
        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], c.dspark_main_proj_dram_addr + 3u * DS_DSPARK_MAIN_PROJ_PART_CH,
                           DS_L1_NORM_W_ADDR, DS_DIM * 4u);
            const auto *mnw = (const float *)DS_L1_NORM_W_ADDR;
            for (uint32_t i = 0u; i < rn; ++i) {
                noc0_read_sync(c.dram_noc0[i], scr + kDspScrRemAcc, DS_L1_FFN_ACC_ADDR, DS_DIM * 4u);
                const auto *pv = (const float *)DS_L1_FFN_ACC_ADDR;
                float sq = 0.0f;
                for (uint32_t d = 0u; d < DS_DIM; ++d) {
                    const float vb = ds_math::bf16_to_f32(ds_math::f32_to_bf16(pv[d]));
                    sq += vb * vb;
                }
                const float inv_rms = ds_math::fast_rsqrt(sq * (1.0f / float(DS_DIM)) + 1.0e-20f);
                auto *dst = (uint16_t *)(kDspXUntiledL1 + i * DS_DIM * 2u);
                for (uint32_t d = 0u; d < DS_DIM; ++d) {
                    const float vb = ds_math::bf16_to_f32(ds_math::f32_to_bf16(pv[d]));
                    dst[d] = ds_math::f32_to_bf16(vb * inv_rms * mnw[d]);
                }
            }
            FENCE();
        }
        dspark_tile_x_strided_parallel(kDspXUntiledL1, DS_DIM, rn, DS_DIM, DS_L1_X_ACT_ADDR);

        // 3. Project keys for all 3 DSpark layers: kv_norm + SWA RoPE(pos) -> swa_ring[pos % 160]
        for (uint32_t m = 0u; m < DS_DSPARK_LAYERS; ++m) {
            const volatile DsLayerDesc &ld = layer_desc(DS_NUM_LAYERS + m);
            dspark_mvmul_generic(ld.attn_wkv_addr, DS_HEAD_DIM, DS_DIM, rn, 0u, kDspXUntiledL1, DS_L1_SCRATCH_ADDR,
                                 false, false);
            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[0], ld.attn_meta_addr + 1280u * 4u, DS_L1_ATTN_META_ADDR, DS_HEAD_DIM * 4u);
                const auto *kvn_w = (const float *)DS_L1_ATTN_META_ADDR;
                for (uint32_t i = 0u; i < rn; ++i) {
                    const uint32_t p = rem_start + done + i;
                    const auto *kv_raw = (const float *)(DS_L1_SCRATCH_ADDR + i * DS_HEAD_DIM * 4u);
                    auto *kv_f32 = (float *)kDspXUntiledL1;
                    float sq = 0.0f;
                    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                        const float v = ds_math::bf16_to_f32(ds_math::f32_to_bf16(kv_raw[d]));
                        kv_f32[d] = v;
                        sq += v * v;
                    }
                    const float inv_rms = ds_math::fast_rsqrt(sq * (1.0f / float(DS_HEAD_DIM)) + 1.0e-20f);
                    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                        kv_f32[d] = kv_f32[d] * inv_rms * kvn_w[d];
                    }
                    float c32[32], s32[32];
                    compute_rope_sincos(p, false, c32, s32);
                    apply_rope_64(kv_f32 + 448u, c32, s32, false);
                    auto *stg = (uint16_t *)(kDspXUntiledL1 + 0x1000u);
                    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                        stg[d] = ds_math::f32_to_bf16(kv_f32[d]);
                    }
                    FENCE();
                    const uint32_t slot = p % DS_SWA_RING;
                    noc0_write_sync(c.dram_noc0[slot & 7u], ld.swa_ring_addr + (slot >> 3) * 1024u,
                                    kDspXUntiledL1 + 0x1000u, 1024u);
                }
            }
            sync_chip();
        }
    }
}

// ============================================================================
// DSpark Bidirectional MLA Attention (BLOCK = 5, both_ways = true, SWA RoPE)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void dspark_run_layer_attn(uint32_t m_idx, uint32_t pos_base) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const volatile DsLayerDesc &ld = layer_desc(DS_NUM_LAYERS + m_idx);
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.scratch_dram_addr;

    struct alignas(16) DsparkAttnMeta {
        uint32_t pos_base;
        uint32_t swa_ring_addr;
        uint32_t q_scr_addr;
        uint32_t _pad;
        float sinks[DS_ATTN_HEADS_CHIP];
        float cs32[DS_DSPARK_BLOCK_SIZE][64]; // [0..31] = cos32, [32..63] = sin32
    };
    static_assert(sizeof(DsparkAttnMeta) <= 1536u, "DsparkAttnMeta fits in DS_L1_SCALAR_ADDR");

    // 1. Stage-35: Parallel 16-core tile of h_norm[0..4] (ALREADY in Lead Core 0's kDspXUntiledL1!)
    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], ld.attn_meta_addr, DS_L1_ATTN_META_ADDR, 7424u);
    }
    dspark_tile_x_strided_parallel(kDspXUntiledL1, DS_DIM, DS_DSPARK_BLOCK_SIZE, DS_DIM, DS_L1_X_ACT_ADDR);

    // 2. Fused wq_a ([1280, 5120] = 80 cores) + wkv ([512, 5120] = 32 cores) in ONE pass (strip-major gather!)
    if (nc >= 112u) {
        if (rank < 80u) {
            dspark_mvmul_core(ld.attn_wq_a_addr, 1280u, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u, DS_L1_X_ACT_ADDR,
                              DS_L1_SCRATCH_ADDR, rank, 80u, false, true);
        } else if (rank < 112u) {
            dspark_mvmul_core(ld.attn_wkv_addr, DS_HEAD_DIM, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u, DS_L1_X_ACT_ADDR,
                              DS_L1_SCRATCH_ADDR + 0x8000u, rank - 80u, 32u, false, true);
        }
        sync_chip();
    } else {
        dspark_mvmul_generic(ld.attn_wq_a_addr, 1280u, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u, kDspXUntiledL1,
                             DS_L1_SCRATCH_ADDR, false, false, true);
        dspark_mvmul_generic(ld.attn_wkv_addr, DS_HEAD_DIM, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u, kDspXUntiledL1,
                             DS_L1_SCRATCH_ADDR + 0x8000u, false, false, true);
    }

    // 3. Parallel 5-core q_norm -> qr[5, 1280] BF16 + kv_norm + SWA RoPE -> swa_ring!
    if (rank == 0u) {
        noc0_mcast_all(DS_L1_ATTN_META_ADDR, DS_L1_ATTN_META_ADDR, (1280u + 512u) * 4u, false);
        noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, DS_DSPARK_BLOCK_SIZE * 1280u * 4u, false);
        noc0_mcast_all(DS_L1_SCRATCH_ADDR + 0x8000u, DS_L1_SCRATCH_ADDR + 0x8000u,
                       DS_DSPARK_BLOCK_SIZE * DS_HEAD_DIM * 4u, false);
    }
    sync_chip();
    if (rank < DS_DSPARK_BLOCK_SIZE) {
        const auto *qn_w = (const float *)DS_L1_ATTN_META_ADDR;
        const auto *kvn_w = (const float *)(DS_L1_ATTN_META_ADDR + 1280u * 4u);
        auto *meta = (DsparkAttnMeta *)DS_L1_SCALAR_ADDR;
        if (rank == 0u) {
            meta->pos_base = pos_base;
            meta->swa_ring_addr = ld.swa_ring_addr;
            meta->q_scr_addr = scr + kDspScrQAll;
            meta->_pad = 0u;
            const auto *sinks_src = (const float *)(DS_L1_ATTN_META_ADDR + (1280u + 512u) * 4u) + c.chip_rank * 16u;
            for (uint32_t h = 0u; h < DS_ATTN_HEADS_CHIP; ++h) {
                meta->sinks[h] = sinks_src[h];
            }
        }
        auto *qr_dst = (uint16_t *)(kDspXUntiledL1 + rank * 1280u * 2u);
        auto *kv_stg = (uint16_t *)(DS_L1_Y_ADDR + 0x1000u);
        float *cs_dst = meta->cs32[rank];
        q_kv_norm_rope_row_o2((const float *)DS_L1_SCRATCH_ADDR, (const float *)(DS_L1_SCRATCH_ADDR + 0x8000u), rank,
                              DS_DSPARK_BLOCK_SIZE, qn_w, kvn_w, pos_base + rank, false, (float *)DS_L1_Y_ADDR, qr_dst,
                              kv_stg, cs_dst);
        FENCE();
        const uint32_t slot = (pos_base + rank) % DS_SWA_RING;
        uint32_t wr0_issued = PHYS_RD32(kNoc0WrAck);
        uint32_t wr1_issued = PHYS_RD32(kNoc1WrAck);
        noc0_write_async(c.dram_noc0[slot & 7u], ld.swa_ring_addr + (slot >> 3) * 1024u, DS_L1_Y_ADDR + 0x1000u, 1024u,
                         9u);
        ++wr0_issued;
        if (rank > 0u) {
            const uint32_t cs_off = uint32_t((uintptr_t)cs_dst - DS_L1_SCALAR_ADDR);
            if ((rank & 1u) == 0u) {
                noc0_write_async(c.lead_coord, kDspXUntiledL1 + rank * 1280u * 2u, kDspXUntiledL1 + rank * 1280u * 2u,
                                 1280u * 2u, 9u);
                ++wr0_issued;
                noc0_write_async(c.lead_coord, DS_L1_SCALAR_ADDR + cs_off, DS_L1_SCALAR_ADDR + cs_off, 256u, 9u);
                ++wr0_issued;
            } else {
                const uint32_t vc = rank & 3u;
                noc1_write_async(c.lead_noc1_coord, kDspXUntiledL1 + rank * 1280u * 2u,
                                 kDspXUntiledL1 + rank * 1280u * 2u, 1280u * 2u, 9u, vc);
                ++wr1_issued;
                noc1_write_async(c.lead_noc1_coord, DS_L1_SCALAR_ADDR + cs_off, DS_L1_SCALAR_ADDR + cs_off, 256u, 9u,
                                 vc);
                ++wr1_issued;
            }
        }
        noc0_wait_wr_ack(wr0_issued, 9u);
        if (rank > 0u && (rank & 1u) != 0u) {
            noc1_wait_wr_ack(wr1_issued, 9u);
        }
    }
    sync_chip();
    if (rank == 0u) {
        noc0_mcast_all(DS_L1_SCALAR_ADDR, DS_L1_SCALAR_ADDR, sizeof(DsparkAttnMeta), false);
    }

    // 4. wq_b ([8192, 1280]/chip) for all 5 rows -> DS_L1_SCRATCH_ADDR (160 KiB).
    //    Stage-5F: On 120-core silicon (nc >= 80), ZERO DRAM spill! Direct L1-to-L1 2048 B read!
    dspark_mvmul_generic(ld.attn_wq_b_addr, 8192u, 1280u, DS_DSPARK_BLOCK_SIZE, 0u, kDspXUntiledL1, DS_L1_SCRATCH_ADDR,
                         false, true);
    constexpr uint32_t kTotalTasks = DS_DSPARK_BLOCK_SIZE * DS_ATTN_HEADS_CHIP; // 80
    const bool direct_q_l1 = (nc >= kTotalTasks);
    if (direct_q_l1) {
        if (rank < kTotalTasks) {
            if (rank == 0u) {
                memcpy((void *)DS_L1_Q_F32_ADDR, (const void *)DS_L1_SCRATCH_ADDR, 2048u);
            } else {
                noc0_read_sync(c.lead_coord, DS_L1_SCRATCH_ADDR + rank * 2048u, DS_L1_Q_F32_ADDR, 2048u);
            }
        }
        sync_chip();
    } else {
        if (rank == 0u) {
            uint32_t wr_issued = PHYS_RD32(kNoc0WrAck);
            for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                for (uint32_t h = 0u; h < DS_ATTN_HEADS_CHIP; ++h) {
                    const uint32_t idx = b * DS_ATTN_HEADS_CHIP + h;
                    while ((int32_t)(wr_issued - PHYS_RD32(kNoc0WrAck)) >= 8) {
                    }
                    noc0_write_async(c.dram_noc0[idx & 7u], scr + kDspScrQAll + (idx >> 3) * 2048u,
                                     DS_L1_SCRATCH_ADDR + idx * 2048u, 2048u, 9u);
                    ++wr_issued;
                }
            }
            noc0_wait_wr_ack(wr_issued, 9u);
        }
        sync_chip();
    }

    // 5. Parallel 80-core Bidirectional SWA-128 Attention: Lead Core 0 loads shared SWA KV ONCE & mcasts (80x less GDDR6!)
    {
        const auto &meta = *(const DsparkAttnMeta *)DS_L1_SCALAR_ADDR;
        auto *qh = (float *)DS_L1_Q_F32_ADDR;
        auto *scores = (float *)(DS_L1_SCRATCH_ADDR + 0x0000u);
        const uint32_t kv_local = DS_L1_SCRATCH_ADDR + 0x1000u; // up to 132 * 1024 = 132 KiB <= 232 KiB!

        const uint32_t t_start_0 =
            (meta.pos_base >= (DS_SWA_WINDOW - 1u)) ? (meta.pos_base - (DS_SWA_WINDOW - 1u)) : 0u;
        const uint32_t t_end = meta.pos_base + DS_DSPARK_BLOCK_SIZE - 1u; // both_ways = true!
        const uint32_t n_kv_all = t_end - t_start_0 + 1u;
        if (rank == 0u) {
            uint32_t kv_rd_issued = PHYS_RD32(kNoc0RdResp);
            for (uint32_t j = 0u; j < n_kv_all; ++j) {
                const uint32_t sl = (t_start_0 + j) % DS_SWA_RING;
                noc0_read_chunked(c.dram_noc0[sl & 7u], meta.swa_ring_addr + (sl >> 3) * 1024u,
                                  kv_local + j * 1024u, 1024u, 0u, 0u, kv_rd_issued);
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - kv_rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
            }
            FENCE();
            noc0_mcast_all(kv_local, kv_local, n_kv_all * 1024u, false);
        }
        sync_chip();

        for (uint32_t task = rank; task < kTotalTasks; task += nc) {
            const uint32_t b = task >> 4;
            const uint32_t h = task & 15u;
            const uint32_t p_b = meta.pos_base + b;
            const uint32_t t_start = (p_b >= (DS_SWA_WINDOW - 1u)) ? (p_b - (DS_SWA_WINDOW - 1u)) : 0u;
            const uint32_t n_kv = t_end - t_start + 1u;

            if (!direct_q_l1) {
                noc0_read_sync(c.dram_noc0[task & 7u], meta.q_scr_addr + (task >> 3) * 2048u, DS_L1_Q_F32_ADDR, 2048u);
            }
            const auto *kv_swa_base = (const uint8_t *)(kv_local + (t_start - t_start_0) * 1024u);
            attn_head_compute_o2(qh, kv_swa_base, n_kv, kv_swa_base, 0u, meta.sinks[h], meta.cs32[b], scores,
                                 (float *)DS_L1_FFN_ACC_ADDR, (uint16_t *)DS_L1_H_NORM_ADDR);
            FENCE();
            const uint32_t dst_lead = DS_L1_Y_ADDR + b * 16384u + h * 1024u;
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

    // 6. Fused 120-core block-diagonal wo_a (grp 0 on 0..59 + grp 1 on 60..119 in ONE pass!) + parallel 5-core BF16!
    constexpr uint32_t kWoAOutL1 = kDspXUntiledL1; // 20 KiB <= 96 KiB
    if (rank == 0u) {
        dspark_tile_x_strided_to_l1((const uint16_t *)DS_L1_Y_ADDR, 8192u, DS_DSPARK_BLOCK_SIZE, 4096u,
                                    DS_L1_X_ACT_ADDR);
        dspark_tile_x_strided_to_l1((const uint16_t *)(DS_L1_Y_ADDR + 8192u), 8192u, DS_DSPARK_BLOCK_SIZE, 4096u,
                                    DS_L1_X_ACT_ADDR + 0x10000u);
        noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, 0x20000u, false);
    }
    sync_chip();

    if (nc >= 120u) {
        if (rank < 60u) {
            dspark_mvmul_core(ld.attn_wo_a_addr, 1024u, 4096u, DS_DSPARK_BLOCK_SIZE, 0u, DS_L1_X_ACT_ADDR,
                              DS_L1_SCRATCH_ADDR, rank, 60u, false, true);
        } else if (rank < 120u) {
            dspark_mvmul_core(ld.attn_wo_a_addr + 8u * (4096u * 17u), 1024u, 4096u, DS_DSPARK_BLOCK_SIZE, 0u,
                              DS_L1_X_ACT_ADDR + 0x10000u, DS_L1_SCRATCH_ADDR + 0x8000u, rank - 60u, 60u, false, true);
        }
        sync_chip();
    } else {
        dspark_mvmul_core(ld.attn_wo_a_addr, 1024u, 4096u, DS_DSPARK_BLOCK_SIZE, 0u, DS_L1_X_ACT_ADDR,
                          DS_L1_SCRATCH_ADDR, rank, nc, false, true);
        sync_chip();
        dspark_mvmul_core(ld.attn_wo_a_addr + 8u * (4096u * 17u), 1024u, 4096u, DS_DSPARK_BLOCK_SIZE, 0u,
                          DS_L1_X_ACT_ADDR + 0x10000u, DS_L1_SCRATCH_ADDR + 0x8000u, rank, nc, false, true);
        sync_chip();
    }

    if (rank == 0u) {
        noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, DS_DSPARK_BLOCK_SIZE * 1024u * 4u, false);
        noc0_mcast_all(DS_L1_SCRATCH_ADDR + 0x8000u, DS_L1_SCRATCH_ADDR + 0x8000u, DS_DSPARK_BLOCK_SIZE * 1024u * 4u,
                       false);
    }
    sync_chip();
    if (rank < DS_DSPARK_BLOCK_SIZE) {
        wo_a_strip_to_bf16_row_o2((const float *)DS_L1_SCRATCH_ADDR, (const float *)(DS_L1_SCRATCH_ADDR + 0x8000u),
                                  rank, DS_DSPARK_BLOCK_SIZE, (uint16_t *)(kWoAOutL1 + rank * 2048u * 2u));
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

    // 7. wo_b ([5120, 2048] RowParallel, m_rows = 5, strip-major 1-packet gather!) + 4-chip ERISC1 All-Reduce
    dspark_mvmul_generic(ld.attn_wo_b_addr, DS_DIM, 2048u, DS_DSPARK_BLOCK_SIZE, 0u, kWoAOutL1,
                         DS_L1_SCRATCH_ADDR, true, true, true);
}

// ============================================================================
// Top-Level DS_OP_STEP_DSPARK Entry Point
//   cmd.start_pos = pos_base (position of draft token 0; draft positions = pos_base..pos_base+4)
//   cmd.unit_arg0 = last_tok (last sure token ID)
//   cmd.unit_arg1 = remember_start (first main-model pos in dspark_hidden_ring to project)
//   cmd.unit_arg2 = remember_count (number of main-model positions to project; 0 to skip)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_dspark_step(const DsStepMailbox &cmd) {
    const volatile DsDecodeConfig &c = cfg_ro();
    volatile DsStepMailbox &mb = step_mb();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.scratch_dram_addr;
    const uint32_t pos_base = cmd.start_pos;
    const uint32_t last_tok = cmd.unit_arg0;
    const uint32_t rem_start = cmd.unit_arg1;
    const uint32_t rem_cnt = cmd.unit_arg2;

    const uint32_t t0 = wall_clock();
    g_eth_cycles = 0u;

    // 1. Optional Remember Phase (project newly accepted main-model hidden states -> 3 DSpark KV windows)
    if (rank == 0u) { mb.host_wait_cycles = 10u; FENCE(); }
    if (rem_cnt > 0u) {
        dspark_remember_rows(rem_start, rem_cnt);
    }
    if (rank == 0u) { mb.host_wait_cycles = 20u; FENCE(); }

    // 2. Initialize 5-token 4-stream state: row 0 = embed[last_tok] (at embed_in_dram_addr),
    //    rows 1..4 = embed[NOISE] (at dspark_markov_dram_addr + DS_DSPARK_META_OFF + 41984)
    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], c.embed_in_dram_addr, DS_L1_H_NORM_ADDR, DS_DIM * 2u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            memcpy((void *)(DS_L1_X_STREAMS_ADDR + s * DS_DIM * 2u), (const void *)DS_L1_H_NORM_ADDR, DS_DIM * 2u);
        }
        FENCE();
        noc0_write_sync(c.dram_noc0[0], scr + kDspScrXStreams, DS_L1_X_STREAMS_ADDR, 4u * DS_DIM * 2u);

        noc0_read_sync(c.dram_noc0[0], c.dspark_markov_dram_addr + DS_DSPARK_META_OFF + (DS_DIM + DS_DIM + DS_DSPARK_MARKOV_RANK) * 4u,
                       DS_L1_H_NORM_ADDR, DS_DIM * 2u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            memcpy((void *)(DS_L1_X_STREAMS_ADDR + s * DS_DIM * 2u), (const void *)DS_L1_H_NORM_ADDR, DS_DIM * 2u);
        }
        FENCE();
        for (uint32_t b = 1u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            noc0_write_sync(c.dram_noc0[b], scr + kDspScrXStreams, DS_L1_X_STREAMS_ADDR, 4u * DS_DIM * 2u);
        }
    }
    sync_chip();

    float cur_pre[DS_DSPARK_BLOCK_SIZE][4];
    for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
        cur_pre[b][0] = 1.0f;
        cur_pre[b][1] = 0.0f;
        cur_pre[b][2] = 0.0f;
        cur_pre[b][3] = 0.0f;
    }

    float dbg_probes[16]{};
    // 3. Execute 3 DSpark Layers (mtp.0, mtp.1, mtp.2)
    for (uint32_t m = 0u; m < DS_DSPARK_LAYERS; ++m) {
        if (rank == 0u) { mb.host_wait_cycles = 30u + m * 10u; FENCE(); }
        const volatile DsLayerDesc &ld = layer_desc(DS_NUM_LAYERS + m);
        float attn_pre[DS_DSPARK_BLOCK_SIZE][4]{};
        float attn_post[DS_DSPARK_BLOCK_SIZE][4]{};
        float attn_comb[DS_DSPARK_BLOCK_SIZE][16]{};
        float ffn_pre[DS_DSPARK_BLOCK_SIZE][4]{};
        float ffn_post[DS_DSPARK_BLOCK_SIZE][4]{};
        float ffn_comb[DS_DSPARK_BLOCK_SIZE][16]{};

        // 3a. Batched Pre-Attention Sinkhorn + RMSNorm (reads fn[24, 20480] ONCE for all 5 tokens!)
        run_hc_mixes_and_norm_multi(ld.hc_attn_addr, DS_DSPARK_BLOCK_SIZE, scr + kDspScrXStreams, scr + kDspScrHNorm,
                                    cur_pre, attn_pre, attn_post, attn_comb);

        // 3b. Bidirectional SWA-128 MLA Attention + 4-chip AR -> DS_L1_SCRATCH_ADDR ([5, 5120] FP32)
        if (rank == 0u && m == 1u) {
            dbg_probes[0] = ds_math::bf16_to_f32(*(const uint16_t *)kDspXUntiledL1);
        }
        if (rank == 0u) { mb.host_wait_cycles = 31u + m * 10u; FENCE(); }
        dspark_run_layer_attn(m, pos_base);
        if (rank == 0u) { mb.host_wait_cycles = 32u + m * 10u; FENCE(); }
        if (rank == 0u && m == 1u) {
            dbg_probes[1] = *(const float *)DS_L1_SCRATCH_ADDR;
        }

        // 3c. Batched Post-Attention Sinkhorn update for all 5 tokens (reads strip-major wo_b output!)
        apply_hc_post_multi(DS_L1_SCRATCH_ADDR, DS_DSPARK_BLOCK_SIZE, scr + kDspScrXStreams, attn_post, attn_comb, true);

        // 3d. Batched Pre-FFN Sinkhorn + RMSNorm (reads fn[24, 20480] ONCE for all 5 tokens!)
        if (rank == 0u && m == 1u) {
            noc0_read_sync(c.dram_noc0[0], scr + kDspScrXStreams, DS_L1_H_NORM_ADDR, 16u);
            dbg_probes[2] = ds_math::bf16_to_f32(*(const uint16_t *)DS_L1_H_NORM_ADDR);
        }
        run_hc_mixes_and_norm_multi(ld.hc_ffn_addr, DS_DSPARK_BLOCK_SIZE, scr + kDspScrXStreams, scr + kDspScrHNorm,
                                    attn_pre, ffn_pre, ffn_post, ffn_comb);

        // 3e-3g. Stage-35: Fused 80-Core Router (8c) + Shared w1 (36c) + Shared w3 (36c) + Parallel 10-Core Score/SwiGLU!
        //   Shared DsparkRoutePlan dedup block keeps BRISC binary compact across nc>=80 and <80 sim paths.
        struct alignas(16) DsparkRoutePlan {
            uint32_t n_uniq;
            uint32_t _pad[3];
            uint32_t slot_addrs[16];
            float weights[16][DS_DSPARK_BLOCK_SIZE];
        };
        static_assert(sizeof(DsparkRoutePlan) <= 1536u, "DsparkRoutePlan fits in DS_L1_SCALAR_ADDR");

        struct alignas(16) DsparkRtrRowRes {
            uint16_t picks[DS_DSPARK_TOP_K];
            uint16_t _pad;
            float weights[DS_DSPARK_TOP_K];
            uint32_t _pad2[3];
        };
        static_assert(sizeof(DsparkRtrRowRes) == 32u, "DsparkRtrRowRes must be 32 B");
        const bool dsp_fused = (nc >= 80u);
        const uint32_t dsp_rtr_res_l1 = DS_L1_SCRATCH_ADDR + (dsp_fused ? 0xC000u : 0x4000u);

        if (dsp_fused) {
            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[0], ld.router_bias_addr, DS_L1_RTR_BIAS_ADDR, DS_DSPARK_EXPERTS * 4u);
                noc0_mcast_all(DS_L1_RTR_BIAS_ADDR, DS_L1_RTR_BIAS_ADDR, DS_DSPARK_EXPERTS * 4u, false);
                noc0_mcast_all(kDspHNormUntiledSave, kDspXUntiledL1, DS_DSPARK_BLOCK_SIZE * DS_DIM * 2u, true);
            }
            sync_chip();
            dspark_tile_x_strided_parallel(kDspHNormUntiledSave, DS_DIM, DS_DSPARK_BLOCK_SIZE, DS_DIM,
                                           kDspHNormTiledSave, true);

            if (rank < 8u) {
                dspark_mvmul_core(ld.router_gate_addr, DS_DSPARK_EXPERTS, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u,
                                  kDspHNormTiledSave, DS_L1_SCRATCH_ADDR, rank, 8u, false, true);
            } else if (rank < 44u) {
                dspark_mvmul_core(ld.shared_w1_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u,
                                  kDspHNormTiledSave, DS_L1_SCRATCH_ADDR + 0x4000u, rank - 8u, 36u, false, true);
            } else if (rank < 80u) {
                dspark_mvmul_core(ld.shared_w3_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u,
                                  kDspHNormTiledSave, DS_L1_SCRATCH_ADDR + 0x8000u, rank - 44u, 36u, false, true);
            }
            sync_chip();

            if (rank == 0u) {
                noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, 0xC000u, false);
            }
            sync_chip();

            if (rank < DS_DSPARK_BLOCK_SIZE) {
                auto *rr = (DsparkRtrRowRes *)(dsp_rtr_res_l1 + rank * 32u);
                router_score_row_o2((const float *)DS_L1_SCRATCH_ADDR, (const float *)DS_L1_RTR_BIAS_ADDR, rank,
                                    DS_DSPARK_BLOCK_SIZE, DS_DSPARK_EXPERTS, DS_DSPARK_TOP_K,
                                    (float *)(DS_L1_SCRATCH_ADDR + 0x10000u), rr->picks, rr->weights);
                FENCE();
                if (rank > 0u) {
                    if ((rank & 1u) == 0u) {
                        noc0_write_sync(c.lead_coord, dsp_rtr_res_l1 + rank * 32u, dsp_rtr_res_l1 + rank * 32u, 32u);
                    } else {
                        noc1_write_sync(c.lead_noc1_coord, dsp_rtr_res_l1 + rank * 32u, dsp_rtr_res_l1 + rank * 32u,
                                        32u, rank & 3u);
                    }
                }
            } else if (rank < 2u * DS_DSPARK_BLOCK_SIZE) {
                const uint32_t row = rank - DS_DSPARK_BLOCK_SIZE;
                const uint32_t dst_off = row * DS_MOE_HIDDEN_CHIP * 2u;
                auto *h_sh = (uint16_t *)(kDspXUntiledL1 + dst_off);
                shared_swiglu_row_o2((const float *)(DS_L1_SCRATCH_ADDR + 0x4000u),
                                     (const float *)(DS_L1_SCRATCH_ADDR + 0x8000u), row, DS_DSPARK_BLOCK_SIZE, h_sh,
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
            if (rank == 0u) {
                noc0_mcast_all(kDspHNormUntiledSave, kDspXUntiledL1, DS_DSPARK_BLOCK_SIZE * DS_DIM * 2u, true);
            }
            sync_chip();
            dspark_tile_x_strided_parallel(kDspHNormUntiledSave, DS_DIM, DS_DSPARK_BLOCK_SIZE, DS_DIM,
                                           DS_L1_X_ACT_ADDR, true);
            if (rank == 0u) {
                noc0_mcast_all(kDspHNormTiledSave, DS_L1_X_ACT_ADDR, DS_DIM * 16u, true);
            }
            sync_chip();

            dspark_mvmul_generic(ld.router_gate_addr, DS_DSPARK_EXPERTS, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u,
                                 kDspXUntiledL1, DS_L1_SCRATCH_ADDR, false, false, true);

            if (rank < DS_DSPARK_BLOCK_SIZE) {
                noc0_read_sync(c.dram_noc0[0], ld.router_bias_addr, DS_L1_RTR_BIAS_ADDR, DS_DSPARK_EXPERTS * 4u);
                if (rank > 0u) {
                    noc0_read_sync(c.lead_coord, DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR,
                                   DS_DSPARK_BLOCK_SIZE * DS_DSPARK_EXPERTS * 4u);
                }
                auto *rr = (DsparkRtrRowRes *)(dsp_rtr_res_l1 + rank * 32u);
                router_score_row_o2((const float *)DS_L1_SCRATCH_ADDR, (const float *)DS_L1_RTR_BIAS_ADDR, rank,
                                    DS_DSPARK_BLOCK_SIZE, DS_DSPARK_EXPERTS, DS_DSPARK_TOP_K,
                                    (float *)(DS_L1_SCRATCH_ADDR + 0x8000u), rr->picks, rr->weights);
                FENCE();
                if (rank > 0u) {
                    if ((rank & 1u) == 0u) {
                        noc0_write_sync(c.lead_coord, dsp_rtr_res_l1 + rank * 32u, dsp_rtr_res_l1 + rank * 32u, 32u);
                    } else {
                        noc1_write_sync(c.lead_noc1_coord, dsp_rtr_res_l1 + rank * 32u, dsp_rtr_res_l1 + rank * 32u,
                                        32u, rank & 3u);
                    }
                }
            }
            sync_chip();
        }

        if (rank == 0u) {
            auto *rp = (DsparkRoutePlan *)DS_L1_SCALAR_ADDR;
            rp->n_uniq = 0u;
            uint16_t uniq_ids[16]{};
            for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                const auto *rr = (const DsparkRtrRowRes *)(dsp_rtr_res_l1 + b * 32u);
                for (uint32_t k = 0u; k < DS_DSPARK_TOP_K; ++k) {
                    const uint16_t eid = rr->picks[k];
                    const float wk = rr->weights[k];
                    uint32_t u_idx = rp->n_uniq;
                    for (uint32_t u = 0u; u < rp->n_uniq; ++u) {
                        if (uniq_ids[u] == eid) {
                            u_idx = u;
                            break;
                        }
                    }
                    if (u_idx == rp->n_uniq) {
                        uniq_ids[u_idx] = eid;
                        rp->slot_addrs[u_idx] = c.dspark_expert_pool_dram_addr +
                                                (m * DS_DSPARK_EXPERTS + eid) * DS_DSPARK_EXPERT_STRIDE;
                        for (uint32_t j = 0u; j < DS_DSPARK_BLOCK_SIZE; ++j) rp->weights[u_idx][j] = 0.0f;
                        rp->n_uniq++;
                    }
                    rp->weights[u_idx][b] = wk;
                }
            }
            FENCE();
            noc0_mcast_all(DS_L1_SCALAR_ADDR, DS_L1_SCALAR_ADDR, sizeof(DsparkRoutePlan), false);
        }
        sync_chip();

        if (!dsp_fused) {
            dspark_mvmul_generic(ld.shared_w1_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u,
                                 kDspXUntiledL1, DS_L1_SCRATCH_ADDR, false, false, true);
            dspark_mvmul_generic(ld.shared_w3_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u,
                                 kDspXUntiledL1, DS_L1_SCRATCH_ADDR + 0x4000u, false, false, true);
            if (rank == 0u) {
                noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, 0x8000u, false);
            }
            sync_chip();
            if (rank < DS_DSPARK_BLOCK_SIZE) {
                auto *h_sh = (uint16_t *)(kDspXUntiledL1 + rank * DS_MOE_HIDDEN_CHIP * 2u);
                shared_swiglu_row_o2((const float *)DS_L1_SCRATCH_ADDR, (const float *)(DS_L1_SCRATCH_ADDR + 0x4000u),
                                     rank, DS_DSPARK_BLOCK_SIZE, h_sh, DS_MOE_HIDDEN_CHIP);
                FENCE();
                if (rank > 0u) {
                    if ((rank & 1u) == 0u) {
                        noc0_write_sync(c.lead_coord, kDspXUntiledL1 + rank * DS_MOE_HIDDEN_CHIP * 2u,
                                        kDspXUntiledL1 + rank * DS_MOE_HIDDEN_CHIP * 2u, DS_MOE_HIDDEN_CHIP * 2u);
                    } else {
                        noc1_write_sync(c.lead_noc1_coord, kDspXUntiledL1 + rank * DS_MOE_HIDDEN_CHIP * 2u,
                                        kDspXUntiledL1 + rank * DS_MOE_HIDDEN_CHIP * 2u, DS_MOE_HIDDEN_CHIP * 2u,
                                        rank & 3u);
                    }
                }
            }
            sync_chip();
        }

        dspark_mvmul_generic(ld.shared_w2_addr, DS_DIM, DS_MOE_HIDDEN_CHIP, DS_DSPARK_BLOCK_SIZE, 0u, kDspXUntiledL1,
                             DS_L1_SCRATCH_ADDR, false, true, true);
        if (rank == 0u && m == 1u) {
            dbg_probes[3] = ds_math::bf16_to_f32(*(const uint16_t *)kDspHNormUntiledSave);
            dbg_probes[4] = *(const float *)DS_L1_SCRATCH_ADDR;
        }
        ffn_chunk_acc_init_from_scratch(DS_DSPARK_BLOCK_SIZE, scr + kDspScrFfnAcc, true);

        // 3h. Routed MXFP4 Experts (all 384 resident in GDDR6! Tiled h_norm already in kDspHNormTiledSave!)
        if (rank == 0u) { mb.host_wait_cycles = 35u + m * 10u; FENCE(); }
        {
            const auto *rp = (const DsparkRoutePlan *)DS_L1_SCALAR_ADDR;
            const uint32_t n_uniq = rp->n_uniq;
            for (uint32_t u0 = 0u; u0 < n_uniq; u0 += 6u) {
                const uint32_t bn = ((n_uniq - u0) > 6u) ? 6u : (n_uniq - u0);
                uint32_t b_slots[6]{};
                float b_w[6][DS_MAX_ROWS]{};
                for (uint32_t i = 0u; i < bn; ++i) {
                    b_slots[i] = rp->slot_addrs[u0 + i];
                    for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                        b_w[i][b] = rp->weights[u0 + i][b];
                    }
                }
                run_mxfp4_batch_multi(b_slots, b_w, bn, DS_DSPARK_BLOCK_SIZE, scr + kDspScrFfnAcc, kDspHNormTiledSave);
            }
        }

        // 3i. Gather 20-core FFN accumulators -> Lead Core 0 + Single 4-chip ERISC1 All-Reduce + Post-FFN Sinkhorn!
        ffn_chunk_acc_gather_to_scratch(DS_DSPARK_BLOCK_SIZE, scr + kDspScrFfnAcc);
        if (rank == 0u && m == 1u) {
            dbg_probes[5] = *(const float *)DS_L1_SCRATCH_ADDR;
        }
        sync_chip();
        if (c.num_chips > 1u) {
            erisc_all_reduce_f32_chip(DS_L1_SCRATCH_ADDR, DS_DSPARK_BLOCK_SIZE * DS_DIM);
        }
        if (rank == 0u && m == 1u) {
            dbg_probes[6] = *(const float *)DS_L1_SCRATCH_ADDR;
        }

        apply_hc_post_multi(DS_L1_SCRATCH_ADDR, DS_DSPARK_BLOCK_SIZE, scr + kDspScrXStreams, ffn_post, ffn_comb);
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            for (uint32_t i = 0u; i < 4u; ++i) {
                cur_pre[b][i] = ffn_pre[b][i];
            }
        }
        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], scr + kDspScrXStreams, DS_L1_H_NORM_ADDR, 16u);
            dbg_probes[7u + m] = ds_math::bf16_to_f32(*(const uint16_t *)DS_L1_H_NORM_ADDR);
        }
    }

    // 4. Stage-31: Parallel 5-core Final Collapse -> kDspScrOutCol + mtp.2.norm -> 16-core parallel tile -> BFP4_b Draft LM Head!
    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], c.dspark_markov_dram_addr + DS_DSPARK_META_OFF, DS_L1_NORM_W_ADDR, DS_DIM * 4u);
        memcpy((void *)(DS_L1_NORM_W_ADDR + DS_DIM * 4u), (const void *)cur_pre, sizeof(cur_pre));
        FENCE();
        noc0_mcast_all(DS_L1_NORM_W_ADDR, DS_L1_NORM_W_ADDR, DS_DIM * 4u + 128u, false);
    }
    sync_chip();
    if (rank < DS_DSPARK_BLOCK_SIZE) {
        const uint32_t b = rank;
        const auto *fnw = (const float *)DS_L1_NORM_W_ADDR;
        const auto *pre_b = (const float *)(DS_L1_NORM_W_ADDR + DS_DIM * 4u) + b * 4u;
        noc0_read_sync(c.dram_noc0[b], scr + kDspScrXStreams, DS_L1_X_STREAMS_ADDR, 4u * DS_DIM * 2u);
        const auto *s0 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 0u * DS_DIM * 2u);
        const auto *s1 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 1u * DS_DIM * 2u);
        const auto *s2 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 2u * DS_DIM * 2u);
        const auto *s3 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 3u * DS_DIM * 2u);
        auto *col_bf16 = (uint16_t *)DS_L1_H_NORM_ADDR;
        auto *tmp_f32 = (float *)DS_L1_FFN_ACC_ADDR;
        float sum_sq = 0.0f;
        for (uint32_t d = 0u; d < DS_DIM; ++d) {
            const float v = pre_b[0] * ds_math::bf16_to_f32(s0[d]) + pre_b[1] * ds_math::bf16_to_f32(s1[d]) +
                            pre_b[2] * ds_math::bf16_to_f32(s2[d]) + pre_b[3] * ds_math::bf16_to_f32(s3[d]);
            const uint16_t b16 = ds_math::f32_to_bf16(v);
            col_bf16[d] = b16;
            const float vb = ds_math::bf16_to_f32(b16);
            tmp_f32[d] = vb;
            sum_sq += vb * vb;
        }
        FENCE();
        noc0_write_sync(c.dram_noc0[b], scr + kDspScrOutCol, DS_L1_H_NORM_ADDR, DS_DIM * 2u);
        const float inv_rms = ds_math::fast_rsqrt(sum_sq * (1.0f / float(DS_DIM)) + 1.0e-20f);
        auto *hn_local = (uint16_t *)DS_L1_H_NORM_ADDR;
        for (uint32_t d = 0u; d < DS_DIM; ++d) {
            hn_local[d] = ds_math::f32_to_bf16(tmp_f32[d] * inv_rms * fnw[d]);
        }
        FENCE();
        const uint32_t dst_lead = kDspXUntiledL1 + b * DS_DIM * 2u;
        if (rank == 0u) {
            memcpy((void *)dst_lead, (const void *)hn_local, DS_DIM * 2u);
        } else if ((rank & 1u) == 0u) {
            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_H_NORM_ADDR, DS_DIM * 2u);
        } else {
            noc1_write_sync(c.lead_noc1_coord, dst_lead, DS_L1_H_NORM_ADDR, DS_DIM * 2u, rank & 3u);
        }
    }
    sync_chip();
    dspark_tile_x_strided_parallel(kDspXUntiledL1, DS_DIM, DS_DSPARK_BLOCK_SIZE, DS_DIM, DS_L1_X_ACT_ADDR);

    // Along-K MSE-optimal BFP4_b Draft LM Head ([32320, 5120]/chip, m_rows = 5, wfmt = 1, ZERO SFPU unpack!)
    if (rank == 0u) { mb.host_wait_cycles = 70u; FENCE(); }
    dspark_mvmul_core(c.draft_lm_head_dram_addr, DS_VOCAB_CHIP, DS_DIM, DS_DSPARK_BLOCK_SIZE, 1u, DS_L1_X_ACT_ADDR, 0u,
                      rank, nc, true);
    sync_chip();
    if (rank == 0u) { mb.host_wait_cycles = 80u; FENCE(); }

    // 5. 5-Step Markov Head + 4-Chip ERISC1 Global Argmax + Confidence Head
    // Stage-33A: When my_strips <= 48 (<= 17 on 120-core silicon), preload ALL markov_head strips
    // (<= 74 KiB) AND all 5 steps of logits_out (<= 5.4 KiB) ONCE via Dual-NOC into DS_L1_MXFP4_EXP_ADDR
    // (224 KiB), cutting markov_head DRAM reads 5x and eliminating 85 sync 64B DRAM reads/core!
    const uint32_t mkv_n_strips = DS_VOCAB_CHIP >> 4; // 2020
    const uint32_t mkv_k_tiles = DS_DSPARK_MARKOV_RANK >> 4; // 16
    const uint32_t mkv_strip_b = mkv_k_tiles * 272u; // 4,352 B
    const uint32_t mkv_my_strips = (mkv_n_strips > rank) ? ((mkv_n_strips - 1u - rank) / nc + 1u) : 0u;
    const bool preload_mkv = (mkv_my_strips > 0u && mkv_my_strips <= 48u);
    constexpr uint32_t kMkvWBase = DS_L1_MXFP4_EXP_ADDR;
    constexpr uint32_t kMkvLogBase = DS_L1_MXFP4_EXP_ADDR + 48u * (16u * 272u); // 0x107000 (< 0x10C000)
    constexpr uint32_t kMkvLogStride = DS_DSPARK_BLOCK_SIZE * 64u; // 320 B

    if (preload_mkv) {
        const uint32_t vc = rank & 3u;
        uint32_t rd0 = PHYS_RD32(kNoc0RdResp);
        for (uint32_t s = 0u; s < mkv_my_strips; ++s) {
            const uint32_t gs = rank + s * nc;
            const uint32_t ch = gs & 7u;
            const uint32_t w_off = c.dspark_markov_dram_addr + (gs >> 3) * mkv_strip_b;
            const uint32_t l_off = c.logits_out_dram_addr + (gs >> 3) * kMkvLogStride;
            noc0_read_chunked(c.dram_noc0[ch], w_off, kMkvWBase + s * mkv_strip_b, mkv_strip_b, 0u, vc, rd0);
            noc0_read_chunked(c.dram_noc0[ch], l_off, kMkvLogBase + s * kMkvLogStride, kMkvLogStride, 0u, vc, rd0);
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0) < 0 || !noc_id_idle(kNoc0, 0u)) {
        }
        FENCE();
    }

    uint32_t prev_tok = last_tok;
    uint32_t draft_toks[DS_DSPARK_BLOCK_SIZE]{};

    for (uint32_t step = 0u; step < DS_DSPARK_BLOCK_SIZE; ++step) {
        // 5a. Lead Core 0 fetches known[step] = markov_embed[prev_tok] (512 B), saves for confidence head, & mcasts!
        if (rank == 0u) {
            const uint32_t ech = prev_tok & 7u;
            const uint32_t eoff = c.dspark_markov_dram_addr + DS_DSPARK_MARKOV_HEAD_CH + (prev_tok >> 3) * 512u;
            noc0_read_sync(c.dram_noc0[ech], eoff, DS_L1_X_ACT_ADDR, 512u);
            memcpy((void *)(DS_L1_ATTN_META_ADDR + step * 512u), (const void *)DS_L1_X_ACT_ADDR, 512u);
            FENCE();
            noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, 512u, false);
        }
        sync_chip();

        // 5b. All 120 cores run markov_head [32320, 256] BFP8 (m_rows=1), add logits[step], & find local argmax!
        {
            float best_v = -1.0e30f;
            uint32_t best_id = 0u;

            if (preload_mkv) {
                setup_mvmul_cfg(0u, 1u);
                volatile DsBfp8MvmulDesc &md = mm_desc();
                md.num_strips = mkv_my_strips;
                md.k_tiles = mkv_k_tiles;
                md.chunk_tiles = 128u;
                md.x_l1_addr = DS_L1_X_ACT_ADDR;
                md.w_ring_base = kMkvWBase;
                md.w_ring_stride = mkv_strip_b;
                md.w_ring_mask = 0xFFFFFFFFu;
                md.out_ring_base = DS_L1_OUT_RING_ADDR;
                md.out_ring_stride = 64u;
                md.preloaded_w = 1u;
                md.m_rows = 1u;
                md.wfmt = 0u;
                md.row_groups = 1u;
                md.x_grp_bytes = 0u;
                FENCE();
                run_workers(DS_WCMD_BFP8_MVMUL);

                for (uint32_t s = 0u; s < mkv_my_strips; ++s) {
                    const uint32_t gs = rank + s * nc;
                    const auto *mk = (const float *)(DS_L1_OUT_RING_ADDR + s * 64u);
                    const auto *lg = (const float *)(kMkvLogBase + s * kMkvLogStride + step * 64u);
                    const uint32_t base_id = gs << 4;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const float tot = lg[j] + mk[j];
                        if (tot > best_v) {
                            best_v = tot;
                            best_id = base_id + j;
                        }
                    }
                }
            } else if (mkv_my_strips > 0u) {
                setup_mvmul_cfg(0u, 1u);
                constexpr uint32_t kSlots = 4u;
                constexpr uint32_t kMask = 3u;
                constexpr uint32_t kStride = 4608u;

                volatile DsBfp8MvmulDesc &md = mm_desc();
                md.num_strips = mkv_my_strips;
                md.k_tiles = mkv_k_tiles;
                md.chunk_tiles = 128u;
                md.x_l1_addr = DS_L1_X_ACT_ADDR;
                md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
                md.w_ring_stride = kStride;
                md.w_ring_mask = kMask;
                md.out_ring_base = DS_L1_OUT_RING_ADDR;
                md.out_ring_stride = 4096u;
                md.preloaded_w = 0u;
                md.m_rows = 1u;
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
                uint32_t slot_rd_target[4]{};

                while (w_landed < mkv_my_strips || out_done < mkv_my_strips) {
                    if (w_issued < mkv_my_strips && (w_issued - w_landed) < kSlots && (w_issued - m.w_free) < kSlots) {
                        const uint32_t gs = rank + w_issued * nc;
                        const uint32_t slot = w_issued & kMask;
                        noc0_read_chunked(c.dram_noc0[gs & 7u], c.dspark_markov_dram_addr + (gs >> 3) * mkv_strip_b,
                                          DS_L1_MXFP4_EXP_ADDR + slot * kStride, mkv_strip_b, slot, vc, rd_issued);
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
                    while (out_done < mkv_my_strips && m.out_ready > out_done) {
                        const uint32_t gs = rank + out_done * nc;
                        const uint32_t out_slot = DS_L1_OUT_RING_ADDR + (out_done & (DS_OUT_RING_SLOTS - 1u)) * 4096u;
                        const uint32_t log_l1 = DS_L1_HC4_STREAMS_ADDR + 256u;
                        noc1_read_sync(c.dram_noc1[gs & 7u],
                                       c.logits_out_dram_addr + (gs >> 3) * kMkvLogStride + step * 64u,
                                       log_l1, 64u);
                        const auto *mk = (const float *)out_slot;
                        const auto *lg = (const float *)log_l1;
                        const uint32_t base_id = gs << 4;
                        for (uint32_t j = 0u; j < 16u; ++j) {
                            const float tot = lg[j] + mk[j];
                            if (tot > best_v) {
                                best_v = tot;
                                best_id = base_id + j;
                            }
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

            auto *res = (volatile uint32_t *)DS_L1_SCALAR_ADDR;
            res[0] = ds_math::f2u(best_v);
            res[1] = best_id;
            res[2] = 0u;
            res[3] = 0u;
            FENCE();
            const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + rank * 16u;
            if (rank == 0u) {
                memcpy((void *)dst_lead, (const void *)DS_L1_SCALAR_ADDR, 16u);
            } else if ((rank & 1u) == 0u) {
                noc0_write_sync(c.lead_coord, dst_lead, DS_L1_SCALAR_ADDR, 16u);
            } else {
                noc1_write_sync(c.lead_noc1_coord, dst_lead, DS_L1_SCALAR_ADDR, 16u, rank & 3u);
            }
        }
        sync_chip();

        // 5c. Lead Core 0 reduces chip argmax + 4-chip ERISC1 All-Gather global argmax!
        if (rank == 0u) {
            float chip_v = -1.0e30f;
            uint32_t chip_id = 0u;
            for (uint32_t r = 0u; r < nc; ++r) {
                const auto *p = (const volatile uint32_t *)(DS_L1_SCRATCH_ADDR + r * 16u);
                const float v = ds_math::u2f(p[0]);
                if (v > chip_v) {
                    chip_v = v;
                    chip_id = p[1];
                }
            }
            const uint32_t global_local_id = c.chip_rank * DS_VOCAB_CHIP + chip_id;
            uint32_t best_global_id = global_local_id;

            if (c.num_chips > 1u) {
                const uint32_t my_slot = DS_L1_Y_ADDR + c.chip_rank * 256u;
                auto *sp = (volatile uint32_t *)my_slot;
                for (uint32_t i = 0u; i < 64u; ++i) sp[i] = 0u;
                sp[0] = ds_math::f2u(chip_v);
                sp[1] = global_local_id;
                FENCE();
                uint32_t t_e0 = 0u;
                const uint32_t eseq = erisc_all_gather_start(my_slot, DS_L1_Y_ADDR, 256u, 256u, t_e0);
                erisc_all_gather_wait(eseq, t_e0);

                float gv = -1.0e30f;
                for (uint32_t chp = 0u; chp < c.num_chips; ++chp) {
                    const auto *cp = (const volatile uint32_t *)(DS_L1_Y_ADDR + chp * 256u);
                    const float cv = ds_math::u2f(cp[0]);
                    if (cv > gv) {
                        gv = cv;
                        best_global_id = cp[1];
                    }
                }
            }
            draft_toks[step] = best_global_id;
            prev_tok = best_global_id;
        }
        sync_chip();
    }

    // 6. Stage-31: Parallel 5-core Confidence Head: sigmoid(dot(collapsed[b], conf_w0) + dot(known[b], conf_w1))
    if (rank == 0u) {
        const uint32_t conf_addr = c.dspark_markov_dram_addr + DS_DSPARK_META_OFF + DS_DIM * 4u;
        noc0_read_sync(c.dram_noc0[0], conf_addr, DS_L1_SCRATCH_ADDR, (DS_DIM + DS_DSPARK_MARKOV_RANK) * 4u);
        noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, (DS_DIM + DS_DSPARK_MARKOV_RANK) * 4u, false);
        noc0_mcast_all(DS_L1_ATTN_META_ADDR, DS_L1_ATTN_META_ADDR, DS_DSPARK_BLOCK_SIZE * 512u, false);
    }
    sync_chip();
    if (rank < DS_DSPARK_BLOCK_SIZE) {
        const uint32_t b = rank;
        const auto *cw0 = (const float *)DS_L1_SCRATCH_ADDR;
        const auto *cw1 = cw0 + DS_DIM;
        noc0_read_sync(c.dram_noc0[b], scr + kDspScrOutCol, DS_L1_H_NORM_ADDR, DS_DIM * 2u);
        const auto *col = (const uint16_t *)DS_L1_H_NORM_ADDR;
        const auto *kn = (const uint16_t *)(DS_L1_ATTN_META_ADDR + b * 512u);
        float acc = 0.0f;
        for (uint32_t d = 0u; d < DS_DIM; ++d) {
            acc += ds_math::bf16_to_f32(col[d]) * cw0[d];
        }
        for (uint32_t r = 0u; r < DS_DSPARK_MARKOV_RANK; ++r) {
            acc += ds_math::bf16_to_f32(kn[r]) * cw1[r];
        }
        const uint32_t slot_addr = DS_L1_SCALAR_ADDR + b * 16u;
        *(volatile uint32_t *)slot_addr = ds_math::f2u(ds_math::fast_sigmoid(acc));
        FENCE();
        if (rank > 0u) {
            if ((rank & 1u) == 0u) {
                noc0_write_sync(c.lead_coord, slot_addr, slot_addr, 16u);
            } else {
                noc1_write_sync(c.lead_noc1_coord, slot_addr, slot_addr, 16u, rank & 3u);
            }
        }
    }
    sync_chip();
    if (rank == 0u) {
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            mb.draft_tokens[b] = draft_toks[b];
            mb.draft_confidences[b] = ds_math::u2f(*(const volatile uint32_t *)(DS_L1_SCALAR_ADDR + b * 16u));
        }
        const uint32_t tot = wall_clock() - t0;
        mb.total_cycles = tot;
        mb.eth_cycles = g_eth_cycles;
        mb.host_wait_cycles = 0u;
        mb.compute_cycles = (tot > g_eth_cycles) ? (tot - g_eth_cycles) : 0u;
        memcpy((void *)DS_L1_H_NORM_ADDR, (const void *)dbg_probes, sizeof(dbg_probes));
        FENCE();
        noc0_write_sync(c.dram_noc0[0], scr + 0x070000u, DS_L1_H_NORM_ADDR, sizeof(dbg_probes));
        FENCE();
    }
    sync_chip();
}

} // namespace
