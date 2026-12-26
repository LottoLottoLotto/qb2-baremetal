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

constexpr uint32_t kDspScrXStreams = 0x000000u; // ch = b (0..4): 40,960 B (4 x 5120 BF16)
constexpr uint32_t kDspScrFfnAcc   = 0x010000u; // ch = b (0..4): 20,480 B (5120 FP32)
constexpr uint32_t kDspScrOutCol   = 0x020000u; // ch = b (0..4): 10,240 B (5120 BF16)
constexpr uint32_t kDspScrHNorm    = 0x030000u; // ch = b (0..4): 10,240 B (5120 BF16)
constexpr uint32_t kDspScrQAll     = 0x040000u; // ch = (b*16+h)&7, off = ((b*16+h)>>3)*2048 B
constexpr uint32_t kDspScrOAll     = 0x050000u; // ch = b (0..4): 16,384 B (16 x 512 BF16)
constexpr uint32_t kDspScrRemAcc   = 0x060000u; // ch = b (0..4): 20,480 B (5120 FP32)
constexpr uint32_t kDspXUntiledL1  = DS_L1_Y_ADDR + 0x40000u; // 80 KiB untiled [5, 5120] BF16 staging (disjoint from X_ACT/NORM/ATTN_META!)

[[gnu::noinline, gnu::optimize("Os")]] static void dspark_tile_x_to_l1(const uint16_t *src_rm, uint32_t m_rows,
                                                                        uint32_t k_in, uint32_t dst_l1) {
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
                const auto *sr = (const uint32_t *)(src_rm + r * k_in + k0);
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

// Per-core async multi-slot BFP8/BFP4 MVMUL for m_rows in [1..5] (B1 or B8).
// If `to_dram_logits` is true, writes each strip's [m_rows][16] FP32 (m_rows*64 B) directly
// to `c.logits_out_dram_addr + (global_s >> 3) * (m_rows * 64u)` on `ch = global_s & 7u`.
[[gnu::noinline, gnu::optimize("Os")]] static void dspark_mvmul_core(uint32_t w_dram_base, uint32_t n_out,
                                                                      uint32_t k_in, uint32_t m_rows, uint32_t wfmt,
                                                                      uint32_t x_l1_addr, uint32_t out_lead_l1,
                                                                      uint32_t local_rank, uint32_t group_cores,
                                                                      bool to_dram_logits = false) {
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
            } else {
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const uint32_t src_r = out_slot + r * 64u;
                    const uint32_t dst_lead = out_lead_l1 + (r * n_out + (global_s << 4)) * 4u;
                    if (c.core_rank == 0u) {
                        memcpy((void *)dst_lead, (const void *)src_r, 64u);
                    } else {
                        noc0_write_sync(c.lead_coord, dst_lead, src_r, 64u);
                    }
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

[[gnu::noinline, gnu::optimize("Os")]] static void dspark_mvmul_generic(uint32_t w_dram_base, uint32_t n_out,
                                                                         uint32_t k_in, uint32_t m_rows, uint32_t wfmt,
                                                                         uint32_t x_rm_lead_l1, uint32_t out_lead_l1,
                                                                         bool do_ar, bool bcast_x) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    if (bcast_x) {
        if (rank == 0u) {
            dspark_tile_x_to_l1((const uint16_t *)x_rm_lead_l1, m_rows, k_in, DS_L1_X_ACT_ADDR);
            const uint32_t bcast_bytes = (m_rows <= 1u) ? (k_in * 2u) : (k_in * 16u);
            noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, bcast_bytes, false);
        }
        sync_chip();
    }

    dspark_mvmul_core(w_dram_base, n_out, k_in, m_rows, wfmt, DS_L1_X_ACT_ADDR, out_lead_l1, rank, c.num_cores, false);
    sync_chip();

    if (do_ar && c.num_chips > 1u) {
        if (rank == 0u) {
            erisc_all_reduce_f32_lead(out_lead_l1, m_rows * n_out);
        }
        sync_chip();
    }
}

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
            dspark_tile_x_to_l1((const uint16_t *)kDspXUntiledL1, rn, DS_DIM, DS_L1_X_ACT_ADDR);
            const uint32_t bcast_bytes = (rn <= 1u) ? (DS_DIM * 2u) : (DS_DIM * 16u);
            noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, bcast_bytes, false);
        }
        sync_chip();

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
        float cos32[DS_DSPARK_BLOCK_SIZE][32];
        float sin32[DS_DSPARK_BLOCK_SIZE][32];
    };
    static_assert(sizeof(DsparkAttnMeta) <= 1536u, "DsparkAttnMeta fits in DS_L1_SCALAR_ADDR");

    // 1. Load h_norm[0..4] from DRAM scratch, tile & mcast ONCE to DS_L1_X_ACT_ADDR (80 KiB)
    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], ld.attn_meta_addr, DS_L1_ATTN_META_ADDR, 7424u);
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            noc0_read_sync(c.dram_noc0[b], scr + kDspScrHNorm, kDspXUntiledL1 + b * DS_DIM * 2u, DS_DIM * 2u);
        }
        dspark_tile_x_to_l1((const uint16_t *)kDspXUntiledL1, DS_DSPARK_BLOCK_SIZE, DS_DIM, DS_L1_X_ACT_ADDR);
        noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, DS_DIM * 16u, false);
    }
    sync_chip();

    // 2. Fused wq_a ([1280, 5120] = 80 cores) + wkv ([512, 5120] = 32 cores) for all 5 rows in ONE pass!
    if (nc >= 112u) {
        if (rank < 80u) {
            dspark_mvmul_core(ld.attn_wq_a_addr, 1280u, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u, DS_L1_X_ACT_ADDR,
                              DS_L1_SCRATCH_ADDR, rank, 80u);
        } else if (rank < 112u) {
            dspark_mvmul_core(ld.attn_wkv_addr, DS_HEAD_DIM, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u, DS_L1_X_ACT_ADDR,
                              DS_L1_SCRATCH_ADDR + 0x8000u, rank - 80u, 32u);
        }
        sync_chip();
    } else {
        dspark_mvmul_generic(ld.attn_wq_a_addr, 1280u, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u, kDspXUntiledL1,
                             DS_L1_SCRATCH_ADDR, false, false);
        dspark_mvmul_generic(ld.attn_wkv_addr, DS_HEAD_DIM, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u, kDspXUntiledL1,
                             DS_L1_SCRATCH_ADDR + 0x8000u, false, false);
    }

    // 3. q_norm -> qr[5, 1280] BF16; kv_norm + SWA RoPE -> write all 5 draft keys to swa_ring!
    if (rank == 0u) {
        const auto *qn_w = (const float *)DS_L1_ATTN_META_ADDR;
        const auto *kvn_w = (const float *)(DS_L1_ATTN_META_ADDR + 1280u * 4u);
        auto *meta = (DsparkAttnMeta *)DS_L1_SCALAR_ADDR;
        meta->pos_base = pos_base;
        meta->swa_ring_addr = ld.swa_ring_addr;
        meta->q_scr_addr = scr + kDspScrQAll;
        meta->_pad = 0u;
        const auto *sinks_src = (const float *)(DS_L1_ATTN_META_ADDR + (1280u + 512u) * 4u) + c.chip_rank * 16u;
        for (uint32_t h = 0u; h < DS_ATTN_HEADS_CHIP; ++h) {
            meta->sinks[h] = sinks_src[h];
        }

        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            // q_norm
            const auto *qa = (const float *)(DS_L1_SCRATCH_ADDR + b * 1280u * 4u);
            auto *qr_dst = (uint16_t *)(kDspXUntiledL1 + b * 1280u * 2u);
            float sq_q = 0.0f;
            for (uint32_t i = 0u; i < 1280u; ++i) {
                const float v = ds_math::bf16_to_f32(ds_math::f32_to_bf16(qa[i]));
                sq_q += v * v;
            }
            const float inv_q = ds_math::fast_rsqrt(sq_q * (1.0f / 1280.0f) + 1.0e-20f);
            for (uint32_t i = 0u; i < 1280u; ++i) {
                const float v = ds_math::bf16_to_f32(ds_math::f32_to_bf16(qa[i]));
                qr_dst[i] = ds_math::f32_to_bf16(v * inv_q * qn_w[i]);
            }

            // kv_norm + SWA RoPE -> write to swa_ring[(pos_base + b) % 160]
            compute_rope_sincos(pos_base + b, false, meta->cos32[b], meta->sin32[b]);
            const auto *kv_raw = (const float *)(DS_L1_SCRATCH_ADDR + 0x8000u + b * DS_HEAD_DIM * 4u);
            auto *kv_f32 = (float *)DS_L1_FFN_ACC_ADDR;
            float sq_k = 0.0f;
            for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                const float v = ds_math::bf16_to_f32(ds_math::f32_to_bf16(kv_raw[d]));
                kv_f32[d] = v;
                sq_k += v * v;
            }
            const float inv_k = ds_math::fast_rsqrt(sq_k * (1.0f / float(DS_HEAD_DIM)) + 1.0e-20f);
            for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                kv_f32[d] = kv_f32[d] * inv_k * kvn_w[d];
            }
            apply_rope_64(kv_f32 + 448u, meta->cos32[b], meta->sin32[b], false);
            auto *kv_stg = (uint16_t *)DS_L1_H_NORM_ADDR;
            for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                kv_stg[d] = ds_math::f32_to_bf16(kv_f32[d]);
            }
            FENCE();
            const uint32_t slot = (pos_base + b) % DS_SWA_RING;
            noc0_write_sync(c.dram_noc0[slot & 7u], ld.swa_ring_addr + (slot >> 3) * 1024u, DS_L1_H_NORM_ADDR, 1024u);
        }
        FENCE();
        noc0_mcast_all(DS_L1_SCALAR_ADDR, DS_L1_SCALAR_ADDR, sizeof(DsparkAttnMeta), false);
    }
    sync_chip();

    // 4. wq_b ([8192, 1280]/chip) for all 5 rows -> DS_L1_SCRATCH_ADDR (160 KiB) -> spill to kDspScrQAll
    dspark_mvmul_generic(ld.attn_wq_b_addr, 8192u, 1280u, DS_DSPARK_BLOCK_SIZE, 0u, kDspXUntiledL1, DS_L1_SCRATCH_ADDR,
                         false, true);
    if (rank == 0u) {
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            for (uint32_t h = 0u; h < DS_ATTN_HEADS_CHIP; ++h) {
                const uint32_t idx = b * DS_ATTN_HEADS_CHIP + h;
                noc0_write_sync(c.dram_noc0[idx & 7u], scr + kDspScrQAll + (idx >> 3) * 2048u,
                                DS_L1_SCRATCH_ADDR + idx * 2048u, 2048u);
            }
        }
    }
    sync_chip();

    // 5. Parallel 80-core Bidirectional SWA-128 Attention (5 tokens x 16 heads = 80 independent tasks!)
    {
        const auto &meta = *(const DsparkAttnMeta *)DS_L1_SCALAR_ADDR;
        constexpr float kAttnScale = 0.04419417382415922f; // 512^-0.5
        constexpr uint32_t kTotalTasks = DS_DSPARK_BLOCK_SIZE * DS_ATTN_HEADS_CHIP; // 80
        auto *qh = (float *)DS_L1_Q_F32_ADDR;
        auto *scores = (float *)(DS_L1_SCRATCH_ADDR + 0x0000u);
        const uint32_t kv_local = DS_L1_SCRATCH_ADDR + 0x1000u; // up to 132 * 1024 = 135 KiB <= 232 KiB!

        for (uint32_t task = rank; task < kTotalTasks; task += nc) {
            const uint32_t b = task >> 4;
            const uint32_t h = task & 15u;
            const uint32_t p_b = meta.pos_base + b;
            const uint32_t t_start = (p_b >= (DS_SWA_WINDOW - 1u)) ? (p_b - (DS_SWA_WINDOW - 1u)) : 0u;
            const uint32_t t_end = meta.pos_base + DS_DSPARK_BLOCK_SIZE - 1u; // both_ways = true!
            const uint32_t n_kv = t_end - t_start + 1u;

            noc0_read_sync(c.dram_noc0[task & 7u], meta.q_scr_addr + (task >> 3) * 2048u, DS_L1_Q_F32_ADDR, 2048u);
            for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                qh[d] = ds_math::bf16_to_f32(ds_math::f32_to_bf16(qh[d]));
            }
            apply_rope_64(qh + 448u, meta.cos32[b], meta.sin32[b], false);

            const uint32_t kv_vc = rank & 3u;
            uint32_t kv_rd_issued = PHYS_RD32(kNoc0RdResp);
            for (uint32_t j = 0u; j < n_kv; ++j) {
                const uint32_t sl = (t_start + j) % DS_SWA_RING;
                noc0_read_chunked(c.dram_noc0[sl & 7u], meta.swa_ring_addr + (sl >> 3) * 1024u,
                                  kv_local + j * 1024u, 1024u, 0u, kv_vc, kv_rd_issued);
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - kv_rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
            }
            FENCE();

            float lmax = meta.sinks[h];
            for (uint32_t j = 0u; j < n_kv; ++j) {
                const float sc = dot_bf16_512_o2(qh, (const uint16_t *)(kv_local + j * 1024u)) * kAttnScale;
                scores[j] = sc;
                if (sc > lmax) lmax = sc;
            }
            auto *oh = (float *)DS_L1_FFN_ACC_ADDR;
            float lsum = ds_math::fast_exp(meta.sinks[h] - lmax);
            for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) oh[d] = 0.0f;
            for (uint32_t j = 0u; j < n_kv; ++j) {
                const float pk = ds_math::fast_exp(scores[j] - lmax);
                lsum += pk;
                axpy_bf16_512_o2(oh, pk, (const uint16_t *)(kv_local + j * 1024u));
            }
            const float inv = ds_math::fast_rcp(lsum);
            for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) oh[d] *= inv;
            apply_rope_64(oh + 448u, meta.cos32[b], meta.sin32[b], true);

            auto *o_stg = (uint16_t *)DS_L1_H_NORM_ADDR;
            for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) o_stg[d] = ds_math::f32_to_bf16(oh[d]);
            FENCE();
            noc0_write_sync(c.dram_noc0[b], scr + kDspScrOAll + h * 1024u, DS_L1_H_NORM_ADDR, 1024u);
        }
        sync_chip();
    }

    // 6. Block-diagonal wo_a (2 groups/chip: [1024, 4096] each, m_rows = 5!)
    constexpr uint32_t kWoAOutL1 = kDspXUntiledL1 + 0xA000u; // 0x05E000..0x063000 (20 KiB, non-overlapping!)
    for (uint32_t grp = 0u; grp < 2u; ++grp) {
        if (rank == 0u) {
            for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                noc0_read_sync(c.dram_noc0[b], scr + kDspScrOAll + grp * 8192u, kDspXUntiledL1 + b * 8192u, 8192u);
            }
        }
        dspark_mvmul_generic(ld.attn_wo_a_addr + grp * 8u * (4096u * 17u), 1024u, 4096u, DS_DSPARK_BLOCK_SIZE, 0u,
                             kDspXUntiledL1, DS_L1_SCRATCH_ADDR, false, true);
        if (rank == 0u) {
            for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                const auto *src = (const float *)(DS_L1_SCRATCH_ADDR + b * 1024u * 4u);
                auto *dst = (uint16_t *)(kWoAOutL1 + b * 2048u * 2u + grp * 1024u * 2u);
                for (uint32_t i = 0u; i < 1024u; ++i) {
                    dst[i] = ds_math::f32_to_bf16(src[i]);
                }
            }
            FENCE();
        }
        sync_chip();
    }

    // 7. wo_b ([5120, 2048] RowParallel, m_rows = 5) + 4-chip ERISC1 All-Reduce -> DS_L1_SCRATCH_ADDR (100 KiB)
    dspark_mvmul_generic(ld.attn_wo_b_addr, DS_DIM, 2048u, DS_DSPARK_BLOCK_SIZE, 0u, kWoAOutL1,
                         DS_L1_SCRATCH_ADDR, true, true);
}

// ============================================================================
// DSpark Routed MXFP4 Experts (100% resident in GDDR6, batched up to 6 unique experts, m_rows = 5!)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void dspark_run_mxfp4_batch(const uint32_t slot_addrs[6],
                                                                           const float weights[6][DS_DSPARK_BLOCK_SIZE],
                                                                           uint32_t batch_n) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.scratch_dram_addr;

    // Phase 1: batch_n x 18 (<= 108) (u, ot) tasks in parallel! DS_L1_X_ACT_ADDR holds tiled h_norm[5, 5120]!
    const uint32_t p1_tasks = batch_n * DS_MOE_HIDDEN_TILES_CHIP;
    for (uint32_t task = rank; task < p1_tasks; task += nc) {
        const uint32_t u = task / DS_MOE_HIDDEN_TILES_CHIP;
        const uint32_t ot = task - u * DS_MOE_HIDDEN_TILES_CHIP;
        const uint32_t slot_addr = slot_addrs[u];

        // w1 (10 pages -> 2 strips x 8 rows x 16 floats = 1,024 B at DS_L1_OUT_RING_ADDR)
        run_mxfp4_pages_mvmul_batched(slot_addr, ot * 10u, 10u, 0u, DS_L1_X_ACT_ADDR, DS_L1_OUT_RING_ADDR,
                                      DS_DSPARK_BLOCK_SIZE);
        // w3 (10 pages -> 1,024 B at DS_L1_OUT_RING_ADDR + 1024)
        run_mxfp4_pages_mvmul_batched(slot_addr, 180u + ot * 10u, 10u, 0u, DS_L1_X_ACT_ADDR,
                                      DS_L1_OUT_RING_ADDR + 1024u, DS_DSPARK_BLOCK_SIZE);

        // Compute SwiGLU(limit=10) * weights[u][b] for all 5 tokens -> 5 * 32 BF16 = 320 B
        auto *h_stg = (uint16_t *)(DS_L1_HC4_STREAMS_ADDR + 256u);
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            const float wb = weights[u][b];
            auto *hb = h_stg + b * 32u;
            if (wb == 0.0f) {
                for (uint32_t r = 0u; r < 32u; ++r) hb[r] = 0u;
            } else {
                for (uint32_t st = 0u; st < 2u; ++st) {
                    const auto *s1 = (const float *)(DS_L1_OUT_RING_ADDR + st * 512u + b * 64u);
                    const auto *s3 = (const float *)(DS_L1_OUT_RING_ADDR + 1024u + st * 512u + b * 64u);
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
        FENCE();
        const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + task * 320u;
        if (rank == 0u) {
            memcpy((void *)dst_lead, (const void *)h_stg, 320u);
        } else {
            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_HC4_STREAMS_ADDR + 256u, 320u);
        }
    }
    sync_chip();

    // Tile h_all[batch_n][5, 576] BF16 -> batch_n x 9,216 B (<= 55,296 B) at DS_L1_X_ACT_ADDR and mcast!
    if (rank == 0u) {
        for (uint32_t u = 0u; u < batch_n; ++u) {
            // Assemble row-major [5, 576] BF16 at kDspXUntiledL1
            for (uint32_t ot = 0u; ot < DS_MOE_HIDDEN_TILES_CHIP; ++ot) {
                const auto *src = (const uint16_t *)(DS_L1_SCRATCH_ADDR + (u * DS_MOE_HIDDEN_TILES_CHIP + ot) * 320u);
                for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                    memcpy((void *)(kDspXUntiledL1 + (b * DS_MOE_HIDDEN_CHIP + ot * 32u) * 2u),
                           (const void *)(src + b * 32u), 64u);
                }
            }
            dspark_tile_x_to_l1((const uint16_t *)kDspXUntiledL1, DS_DSPARK_BLOCK_SIZE, DS_MOE_HIDDEN_CHIP,
                                DS_L1_X_ACT_ADDR + u * 9216u);
        }
        noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, batch_n * 9216u, false);
    }
    sync_chip();

    // Phase 2A: w2[0..511] across batch_n experts = batch_n * 20 groups of 8 out_tiles (1 wave on 120c!)
    const uint32_t p2_tasks = batch_n * 20u;
    for (uint32_t wbase = 0u; wbase < p2_tasks; wbase += nc) {
        const uint32_t grp = wbase + rank;
        if (grp < p2_tasks) {
            const uint32_t u = grp / 20u;
            const uint32_t q_base = (grp - u * 20u) * 8u;
            run_mxfp4_pages_mvmul_batched(slot_addrs[u], 360u + q_base, 8u, 2u, DS_L1_X_ACT_ADDR + u * 9216u,
                                          DS_L1_OUT_RING_ADDR, DS_DSPARK_BLOCK_SIZE);
        }
        sync_chip();
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            if (grp < p2_tasks) {
                auto *row_stg = (float *)(DS_L1_HC4_STREAMS_ADDR + 256u);
                for (uint32_t st = 0u; st < 16u; ++st) {
                    memcpy((void *)(row_stg + st * 16u), (const void *)(DS_L1_OUT_RING_ADDR + st * 512u + b * 64u),
                           64u);
                }
                FENCE();
                const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + (grp - wbase) * 1024u;
                if (rank == 0u) {
                    memcpy((void *)dst_lead, (const void *)row_stg, 1024u);
                } else {
                    noc0_write_sync(c.lead_coord, dst_lead, DS_L1_HC4_STREAMS_ADDR + 256u, 1024u);
                }
            }
            sync_chip();
            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[b], scr + kDspScrFfnAcc, DS_L1_FFN_ACC_ADDR, DS_DIM * 4u);
                auto *acc = (float *)DS_L1_FFN_ACC_ADDR;
                const uint32_t wend = ((wbase + nc) < p2_tasks) ? (wbase + nc) : p2_tasks;
                for (uint32_t g = wbase; g < wend; ++g) {
                    const uint32_t u = g / 20u;
                    const uint32_t q_base = (g - u * 20u) * 8u;
                    const auto *eg = (const float *)(DS_L1_SCRATCH_ADDR + (g - wbase) * 1024u);
                    float *adst = acc + q_base * 32u;
                    for (uint32_t d = 0u; d < 256u; ++d) adst[d] += eg[d];
                }
                FENCE();
                noc0_write_sync(c.dram_noc0[b], scr + kDspScrFfnAcc, DS_L1_FFN_ACC_ADDR, DS_DIM * 4u);
            }
            sync_chip();
        }
    }

    // Phase 2B: w2[512..575] across batch_n experts = batch_n * 20 pages (1 wave on 120c!)
    for (uint32_t wbase = 0u; wbase < p2_tasks; wbase += nc) {
        const uint32_t task = wbase + rank;
        if (task < p2_tasks) {
            const uint32_t u = task / 20u;
            const uint32_t r = task - u * 20u;
            run_mxfp4_pages_mvmul_batched(slot_addrs[u], 520u + r, 1u, 1u, DS_L1_X_ACT_ADDR + u * 9216u + 8192u,
                                          DS_L1_OUT_RING_ADDR, DS_DSPARK_BLOCK_SIZE);
        }
        sync_chip();
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            if (task < p2_tasks) {
                auto *row_stg = (float *)(DS_L1_HC4_STREAMS_ADDR + 256u);
                for (uint32_t st = 0u; st < 16u; ++st) {
                    memcpy((void *)(row_stg + st * 16u), (const void *)(DS_L1_OUT_RING_ADDR + st * 512u + b * 64u),
                           64u);
                }
                FENCE();
                const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + (task - wbase) * 1024u;
                if (rank == 0u) {
                    memcpy((void *)dst_lead, (const void *)row_stg, 1024u);
                } else {
                    noc0_write_sync(c.lead_coord, dst_lead, DS_L1_HC4_STREAMS_ADDR + 256u, 1024u);
                }
            }
            sync_chip();
            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[b], scr + kDspScrFfnAcc, DS_L1_FFN_ACC_ADDR, DS_DIM * 4u);
                auto *acc = (float *)DS_L1_FFN_ACC_ADDR;
                const uint32_t wend = ((wbase + nc) < p2_tasks) ? (wbase + nc) : p2_tasks;
                for (uint32_t t = wbase; t < wend; ++t) {
                    const uint32_t u = t / 20u;
                    const uint32_t r = t - u * 20u;
                    const auto *et = (const float *)(DS_L1_SCRATCH_ADDR + (t - wbase) * 1024u);
                    float *adst = acc + r * 256u;
                    for (uint32_t d = 0u; d < 256u; ++d) adst[d] += et[d];
                }
                FENCE();
                noc0_write_sync(c.dram_noc0[b], scr + kDspScrFfnAcc, DS_L1_FFN_ACC_ADDR, DS_DIM * 4u);
            }
            sync_chip();
        }
    }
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

        // 3a. Pre-Attention Sinkhorn + RMSNorm for all 5 tokens
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[b], scr + kDspScrXStreams, DS_L1_X_STREAMS_ADDR, 4u * DS_DIM * 2u);
            }
            run_hc_mixes_and_norm(ld.hc_attn_addr, cur_pre[b], attn_pre[b], attn_post[b], attn_comb[b],
                                  DS_L1_H_NORM_ADDR);
            if (rank == 0u) {
                noc0_write_sync(c.dram_noc0[b], scr + kDspScrHNorm, DS_L1_H_NORM_ADDR, DS_DIM * 2u);
            }
            sync_chip();
        }

        // 3b. Bidirectional SWA-128 MLA Attention + 4-chip AR -> DS_L1_SCRATCH_ADDR ([5, 5120] FP32)
        if (rank == 0u && m == 1u) {
            noc0_read_sync(c.dram_noc0[0], scr + kDspScrHNorm, DS_L1_H_NORM_ADDR, 16u);
            dbg_probes[0] = ds_math::bf16_to_f32(*(const uint16_t *)DS_L1_H_NORM_ADDR);
        }
        if (rank == 0u) { mb.host_wait_cycles = 31u + m * 10u; FENCE(); }
        dspark_run_layer_attn(m, pos_base);
        if (rank == 0u) { mb.host_wait_cycles = 32u + m * 10u; FENCE(); }
        if (rank == 0u && m == 1u) {
            dbg_probes[1] = *(const float *)DS_L1_SCRATCH_ADDR;
        }

        // 3c. Post-Attention Sinkhorn update for all 5 tokens
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[b], scr + kDspScrXStreams, DS_L1_X_STREAMS_ADDR, 4u * DS_DIM * 2u);
                noc0_mcast_all(DS_L1_X_STREAMS_ADDR, DS_L1_X_STREAMS_ADDR, 4u * DS_DIM * 2u, false);
                memcpy((void *)DS_L1_OUT_RING_ADDR, (const void *)(DS_L1_SCRATCH_ADDR + b * DS_DIM * 4u), DS_DIM * 4u);
                FENCE();
            }
            sync_chip();
            apply_hc_post_parallel(DS_L1_OUT_RING_ADDR, attn_post[b], attn_comb[b]);
            if (rank == 0u) {
                noc0_write_sync(c.dram_noc0[b], scr + kDspScrXStreams, DS_L1_X_STREAMS_ADDR, 4u * DS_DIM * 2u);
            }
            sync_chip();
        }

        // 3d. Pre-FFN Sinkhorn + RMSNorm for all 5 tokens
        if (rank == 0u && m == 1u) {
            noc0_read_sync(c.dram_noc0[0], scr + kDspScrXStreams, DS_L1_H_NORM_ADDR, 16u);
            dbg_probes[2] = ds_math::bf16_to_f32(*(const uint16_t *)DS_L1_H_NORM_ADDR);
        }
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[b], scr + kDspScrXStreams, DS_L1_X_STREAMS_ADDR, 4u * DS_DIM * 2u);
            }
            run_hc_mixes_and_norm(ld.hc_ffn_addr, attn_pre[b], ffn_pre[b], ffn_post[b], ffn_comb[b],
                                  DS_L1_H_NORM_ADDR);
            if (rank == 0u) {
                noc0_write_sync(c.dram_noc0[b], scr + kDspScrHNorm, DS_L1_H_NORM_ADDR, DS_DIM * 2u);
            }
            sync_chip();
        }

        // 3e. Load & tile h_norm[0..4] ONCE for router + shared_w1/w3 + routed MXFP4!
        if (rank == 0u) {
            for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                noc0_read_sync(c.dram_noc0[b], scr + kDspScrHNorm, kDspXUntiledL1 + b * DS_DIM * 2u, DS_DIM * 2u);
            }
            dspark_tile_x_to_l1((const uint16_t *)kDspXUntiledL1, DS_DSPARK_BLOCK_SIZE, DS_DIM, DS_L1_X_ACT_ADDR);
            noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, DS_DIM * 16u, false);
        }
        sync_chip();

        // 3f. Router [128, 5120] (m_rows = 5) -> top-3 per token -> deduplicated unique expert list
        dspark_mvmul_generic(ld.router_gate_addr, DS_DSPARK_EXPERTS, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u, kDspXUntiledL1,
                             DS_L1_SCRATCH_ADDR, false, false);

        struct alignas(16) DsparkRoutePlan {
            uint32_t n_uniq;
            uint32_t _pad[3];
            uint32_t slot_addrs[16];
            float weights[16][DS_DSPARK_BLOCK_SIZE];
        };
        static_assert(sizeof(DsparkRoutePlan) <= 1536u, "DsparkRoutePlan fits in DS_L1_SCALAR_ADDR");

        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], ld.router_bias_addr, DS_L1_RTR_BIAS_ADDR, DS_DSPARK_EXPERTS * 4u);
            const auto *bias = (const float *)DS_L1_RTR_BIAS_ADDR;
            auto *rp = (DsparkRoutePlan *)DS_L1_SCALAR_ADDR;
            rp->n_uniq = 0u;
            uint16_t uniq_ids[16]{};

            for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                const auto *logits = (const float *)(DS_L1_SCRATCH_ADDR + b * DS_DSPARK_EXPERTS * 4u);
                float scores[DS_DSPARK_EXPERTS];
                float ranked[DS_DSPARK_EXPERTS];
                uint8_t used[DS_DSPARK_EXPERTS];
                for (uint32_t e = 0u; e < DS_DSPARK_EXPERTS; ++e) {
                    scores[e] = ds_math::fast_sqrt(ds_math::fast_softplus(logits[e]));
                    ranked[e] = scores[e] + bias[e];
                    used[e] = 0u;
                }
                uint32_t picks[DS_DSPARK_TOP_K]{};
                float wsum = 1.0e-20f;
                for (uint32_t k = 0u; k < DS_DSPARK_TOP_K; ++k) {
                    uint32_t be = 0u;
                    float bv = -1.0e30f;
                    for (uint32_t e = 0u; e < DS_DSPARK_EXPERTS; ++e) {
                        if (used[e] == 0u && ranked[e] > bv) {
                            bv = ranked[e];
                            be = e;
                        }
                    }
                    used[be] = 1u;
                    picks[k] = be;
                    wsum += scores[be];
                }
                const float wscale = ds_math::fast_rcp(wsum) * 1.5f;
                for (uint32_t k = 0u; k < DS_DSPARK_TOP_K; ++k) {
                    const uint16_t eid = uint16_t(picks[k]);
                    const float wk = scores[eid] * wscale;
                    uint32_t u_idx = rp->n_uniq;
                    for (uint32_t u = 0u; u < rp->n_uniq; ++u) {
                        if (uniq_ids[u] == eid) {
                            u_idx = u;
                            break;
                        }
                    }
                    if (u_idx == rp->n_uniq) {
                        uniq_ids[u_idx] = eid;
                        rp->slot_addrs[u_idx] =
                            c.dspark_expert_pool_dram_addr + (m * DS_DSPARK_EXPERTS + eid) * DS_DSPARK_EXPERT_STRIDE;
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

        // 3g. Shared Expert (fused w1 36 cores + w3 36 cores, m_rows = 5!) -> SwiGLU -> w2 -> kDspScrFfnAcc
        if (nc >= 72u) {
            if (rank < 36u) {
                dspark_mvmul_core(ld.shared_w1_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u,
                                  DS_L1_X_ACT_ADDR, DS_L1_SCRATCH_ADDR, rank, 36u);
            } else if (rank < 72u) {
                dspark_mvmul_core(ld.shared_w3_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u,
                                  DS_L1_X_ACT_ADDR, DS_L1_SCRATCH_ADDR + 0x4000u, rank - 36u, 36u);
            }
            sync_chip();
        } else {
            dspark_mvmul_generic(ld.shared_w1_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u,
                                 kDspXUntiledL1, DS_L1_SCRATCH_ADDR, false, false);
            dspark_mvmul_generic(ld.shared_w3_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, DS_DSPARK_BLOCK_SIZE, 0u,
                                 kDspXUntiledL1, DS_L1_SCRATCH_ADDR + 0x4000u, false, false);
        }
        if (rank == 0u) {
            for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                const auto *g = (const float *)(DS_L1_SCRATCH_ADDR + b * DS_MOE_HIDDEN_CHIP * 4u);
                const auto *u = (const float *)(DS_L1_SCRATCH_ADDR + 0x4000u + b * DS_MOE_HIDDEN_CHIP * 4u);
                auto *h_sh = (uint16_t *)(kDspXUntiledL1 + b * DS_MOE_HIDDEN_CHIP * 2u);
                for (uint32_t i = 0u; i < DS_MOE_HIDDEN_CHIP; ++i) {
                    float gv = g[i];
                    float uv = u[i];
                    if (gv > 10.0f) gv = 10.0f;
                    if (uv > 10.0f) uv = 10.0f;
                    else if (uv < -10.0f) uv = -10.0f;
                    h_sh[i] = ds_math::f32_to_bf16(ds_math::fast_silu(gv) * uv);
                }
            }
            FENCE();
        }
        sync_chip();

        dspark_mvmul_generic(ld.shared_w2_addr, DS_DIM, DS_MOE_HIDDEN_CHIP, DS_DSPARK_BLOCK_SIZE, 0u, kDspXUntiledL1,
                             DS_L1_SCRATCH_ADDR, false, true);
        if (rank == 0u) {
            for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                noc0_write_sync(c.dram_noc0[b], scr + kDspScrFfnAcc, DS_L1_SCRATCH_ADDR + b * DS_DIM * 4u, DS_DIM * 4u);
            }
            if (m == 1u) {
                noc0_read_sync(c.dram_noc0[0], scr + kDspScrHNorm, DS_L1_H_NORM_ADDR, 16u);
                dbg_probes[3] = ds_math::bf16_to_f32(*(const uint16_t *)DS_L1_H_NORM_ADDR);
                dbg_probes[4] = *(const float *)DS_L1_SCRATCH_ADDR;
            }
        }
        sync_chip();

        // 3h. Routed MXFP4 Experts (all 384 resident in GDDR6! Batched up to 6 unique experts at a time!)
        if (rank == 0u) { mb.host_wait_cycles = 35u + m * 10u; FENCE(); }
        {
            const auto *rp = (const DsparkRoutePlan *)DS_L1_SCALAR_ADDR;
            const uint32_t n_uniq = rp->n_uniq;
            for (uint32_t u0 = 0u; u0 < n_uniq; u0 += 6u) {
                const uint32_t bn = ((n_uniq - u0) > 6u) ? 6u : (n_uniq - u0);
                // Re-tile & broadcast h_norm[0..4] -> DS_L1_X_ACT_ADDR (shared_w2 or previous batch overwrote it)
                if (rank == 0u) {
                    for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                        noc0_read_sync(c.dram_noc0[b], scr + kDspScrHNorm, kDspXUntiledL1 + b * DS_DIM * 2u,
                                       DS_DIM * 2u);
                    }
                    dspark_tile_x_to_l1((const uint16_t *)kDspXUntiledL1, DS_DSPARK_BLOCK_SIZE, DS_DIM,
                                        DS_L1_X_ACT_ADDR);
                    noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, DS_DIM * 16u, false);
                }
                sync_chip();

                uint32_t b_slots[6]{};
                float b_w[6][DS_DSPARK_BLOCK_SIZE]{};
                for (uint32_t i = 0u; i < bn; ++i) {
                    b_slots[i] = rp->slot_addrs[u0 + i];
                    for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                        b_w[i][b] = rp->weights[u0 + i][b];
                    }
                }
                dspark_run_mxfp4_batch(b_slots, b_w, bn);
            }
        }

        // 3i. Single 4-chip ERISC1 All-Reduce over ffn_acc[5][5120] + Post-FFN Sinkhorn update!
        if (rank == 0u) {
            for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                noc0_read_sync(c.dram_noc0[b], scr + kDspScrFfnAcc, DS_L1_SCRATCH_ADDR + b * DS_DIM * 4u, DS_DIM * 4u);
            }
            if (m == 1u) dbg_probes[5] = *(const float *)DS_L1_SCRATCH_ADDR;
            if (c.num_chips > 1u) {
                erisc_all_reduce_f32_lead(DS_L1_SCRATCH_ADDR, DS_DSPARK_BLOCK_SIZE * DS_DIM);
            }
            if (m == 1u) dbg_probes[6] = *(const float *)DS_L1_SCRATCH_ADDR;
        }
        sync_chip();

        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[b], scr + kDspScrXStreams, DS_L1_X_STREAMS_ADDR, 4u * DS_DIM * 2u);
                noc0_mcast_all(DS_L1_X_STREAMS_ADDR, DS_L1_X_STREAMS_ADDR, 4u * DS_DIM * 2u, false);
                memcpy((void *)DS_L1_OUT_RING_ADDR, (const void *)(DS_L1_SCRATCH_ADDR + b * DS_DIM * 4u), DS_DIM * 4u);
                FENCE();
            }
            sync_chip();
            apply_hc_post_parallel(DS_L1_OUT_RING_ADDR, ffn_post[b], ffn_comb[b]);
            if (rank == 0u) {
                noc0_write_sync(c.dram_noc0[b], scr + kDspScrXStreams, DS_L1_X_STREAMS_ADDR, 4u * DS_DIM * 2u);
            }
            for (uint32_t i = 0u; i < 4u; ++i) {
                cur_pre[b][i] = ffn_pre[b][i];
            }
            sync_chip();
        }
        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], scr + kDspScrXStreams, DS_L1_H_NORM_ADDR, 16u);
            dbg_probes[7u + m] = ds_math::bf16_to_f32(*(const uint16_t *)DS_L1_H_NORM_ADDR);
        }
    }

    // 4. Final Collapse -> save collapsed[5][5120] for confidence head -> mtp.2.norm -> Along-K BFP4_b Draft LM Head!
    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], c.dspark_markov_dram_addr + DS_DSPARK_META_OFF, DS_L1_NORM_W_ADDR, DS_DIM * 4u);
        const auto *fnw = (const float *)DS_L1_NORM_W_ADDR;
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            noc0_read_sync(c.dram_noc0[b], scr + kDspScrXStreams, DS_L1_X_STREAMS_ADDR, 4u * DS_DIM * 2u);
            const auto *s0 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 0u * DS_DIM * 2u);
            const auto *s1 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 1u * DS_DIM * 2u);
            const auto *s2 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 2u * DS_DIM * 2u);
            const auto *s3 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 3u * DS_DIM * 2u);
            auto *col_bf16 = (uint16_t *)DS_L1_H_NORM_ADDR;
            auto *tmp_f32 = (float *)DS_L1_FFN_ACC_ADDR;
            float sum_sq = 0.0f;
            for (uint32_t d = 0u; d < DS_DIM; ++d) {
                const float v = cur_pre[b][0] * ds_math::bf16_to_f32(s0[d]) +
                                cur_pre[b][1] * ds_math::bf16_to_f32(s1[d]) +
                                cur_pre[b][2] * ds_math::bf16_to_f32(s2[d]) +
                                cur_pre[b][3] * ds_math::bf16_to_f32(s3[d]);
                const uint16_t b16 = ds_math::f32_to_bf16(v);
                col_bf16[d] = b16;
                const float vb = ds_math::bf16_to_f32(b16);
                tmp_f32[d] = vb;
                sum_sq += vb * vb;
            }
            FENCE();
            noc0_write_sync(c.dram_noc0[b], scr + kDspScrOutCol, DS_L1_H_NORM_ADDR, DS_DIM * 2u);
            const float inv_rms = ds_math::fast_rsqrt(sum_sq * (1.0f / float(DS_DIM)) + 1.0e-20f);
            auto *hn = (uint16_t *)(kDspXUntiledL1 + b * DS_DIM * 2u);
            for (uint32_t d = 0u; d < DS_DIM; ++d) {
                hn[d] = ds_math::f32_to_bf16(tmp_f32[d] * inv_rms * fnw[d]);
            }
        }
        dspark_tile_x_to_l1((const uint16_t *)kDspXUntiledL1, DS_DSPARK_BLOCK_SIZE, DS_DIM, DS_L1_X_ACT_ADDR);
        noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, DS_DIM * 16u, false);
    }
    sync_chip();

    // Along-K MSE-optimal BFP4_b Draft LM Head ([32320, 5120]/chip, m_rows = 5, wfmt = 1, ZERO SFPU unpack!)
    if (rank == 0u) { mb.host_wait_cycles = 70u; FENCE(); }
    dspark_mvmul_core(c.draft_lm_head_dram_addr, DS_VOCAB_CHIP, DS_DIM, DS_DSPARK_BLOCK_SIZE, 1u, DS_L1_X_ACT_ADDR, 0u,
                      rank, nc, true);
    sync_chip();
    if (rank == 0u) { mb.host_wait_cycles = 80u; FENCE(); }

    // 5. 5-Step Markov Head + 4-Chip ERISC1 Global Argmax + Confidence Head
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

        // 5b. All 120 cores run markov_head [32320, 256] BFP8 (m_rows=1), add DRAM logits[step], & find local argmax!
        {
            const uint32_t n_strips = DS_VOCAB_CHIP >> 4; // 2020
            const uint32_t k_tiles = DS_DSPARK_MARKOV_RANK >> 4; // 16
            const uint32_t strip_b = k_tiles * 272u; // 4,352 B
            const uint32_t my_strips = (n_strips > rank) ? ((n_strips - 1u - rank) / nc + 1u) : 0u;
            float best_v = -1.0e30f;
            uint32_t best_id = 0u;

            if (my_strips > 0u) {
                setup_mvmul_cfg(0u, 1u);
                constexpr uint32_t kSlots = 4u;
                constexpr uint32_t kMask = 3u;
                constexpr uint32_t kStride = 4608u;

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
                md.m_rows = 1u;
                md.wfmt = 0u;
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

                while (w_landed < my_strips || out_done < my_strips) {
                    if (w_issued < my_strips && (w_issued - w_landed) < kSlots && (w_issued - m.w_free) < kSlots) {
                        const uint32_t gs = rank + w_issued * nc;
                        const uint32_t slot = w_issued & kMask;
                        noc0_read_chunked(c.dram_noc0[gs & 7u], c.dspark_markov_dram_addr + (gs >> 3) * strip_b,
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
                        const uint32_t log_l1 = DS_L1_HC4_STREAMS_ADDR + 256u;
                        noc1_read_sync(c.dram_noc1[gs & 7u],
                                       c.logits_out_dram_addr + (gs >> 3) * (DS_DSPARK_BLOCK_SIZE * 64u) + step * 64u,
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
            } else {
                noc0_write_sync(c.lead_coord, dst_lead, DS_L1_SCALAR_ADDR, 16u);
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

    // 6. Confidence Head on Lead Core 0: sigmoid(dot(collapsed[b], conf_w0) + dot(known[b], conf_w1))
    if (rank == 0u) {
        const uint32_t conf_addr = c.dspark_markov_dram_addr + DS_DSPARK_META_OFF + DS_DIM * 4u;
        noc0_read_sync(c.dram_noc0[0], conf_addr, DS_L1_SCRATCH_ADDR, (DS_DIM + DS_DSPARK_MARKOV_RANK) * 4u);
        const auto *cw0 = (const float *)DS_L1_SCRATCH_ADDR;
        const auto *cw1 = cw0 + DS_DIM;
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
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
            mb.draft_tokens[b] = draft_toks[b];
            mb.draft_confidences[b] = ds_math::fast_sigmoid(acc);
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
