// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stage-7B: High-Speed Batched Prefill (DS_OP_STEP_PREFILL_32, m_rows = 1..32, row_groups = 1..4)
// (included by brisc_ds_dec.cpp after ds_verify_brisc.h & ds_dspark_brisc.h).
//
// Keeps DS_OP_STEP_DECODE_40L 100% untouched while accelerating prompt prefill by 4x-6x:
//   - Every dense weight matrix (hc_fn, wq_a, wkv, wq_b, wo_a, wo_b, router, shared w1/w3/w2,
//     engram) is read ONCE from GDDR6 for all m_rows <= 32 via Stage-7A row_groups = 1..4!
//   - Hot MXFP4 experts use active-row compaction: gather ONLY the n_act active rows per expert
//     (B1 fast path for n_act==1, rg=1 for n_act<=8, rg=2..4 for n_act>8) and accumulate w2
//     in-L1 across 20 chunk-owner cores (0x0B0000..0x0B8000, 32 KiB) with ZERO DRAM traffic!
//   - Cold MXFP4 experts are offloaded in parallel to Zen-5 AVX-512 DsCpuExperts (kMaxRows=32)
//     via 512 KiB host_dma VC3 PCIe push + DRAM DS_PF32_CPU_MISS_OUT_OFF!
//   - Causal MLA attention runs all m_rows*16 (<= 512) (row, head) tasks across 120 cores
//     using Stage-6C Dual-RISC (BRISC + NCRISC) attn_head_compute_o2!
#pragma once

namespace {

// L1 layout inside DS_L1_X_ACT_ADDR..DS_L1_MXFP4_RING_ADDR (0x040000..0x0C0000, 512 KiB) during Stage-8 MoE:
//   0x040000..0x090000 (320 KiB): untiled h_norm[32, 5120] BF16 (permanently resident across all MXFP4 batches)
//   0x090000..0x0B0000 (128 KiB): Phase-1 rg=1 active-row tiled X (80 KiB) / Phase-2 expert h_u (<= 36 KiB)
//   0x0B0000..0x0B8000 ( 32 KiB): per-core in-L1 FFN chunk accumulator [32][256] FP32 on cores 0..19
constexpr uint32_t kPf32L1HNormBase   = DS_L1_X_ACT_ADDR;             // 0x040000 (320 KiB)
constexpr uint32_t kPf32L1ActWork     = DS_L1_X_ACT_ADDR + 0x50000u;  // 0x090000 (128 KiB)
constexpr uint32_t kPf32L1FfnChunkAcc = DS_L1_X_ACT_ADDR + 0x70000u;  // 0x0B0000 ( 32 KiB)

// Keep 32-row Sinkhorn/Engram matrices in L1 .bss (not BRISC's 8 KiB local scratchpad stack!)
static float g_pf32_cur_pre[DS_PF32_MAX_ROWS][4];
static float g_pf32_sub_pre[DS_PF32_MAX_ROWS][4];
static float g_pf32_sub_post[DS_PF32_MAX_ROWS][4];
static float g_pf32_sub_comb[DS_PF32_MAX_ROWS][16];
static float g_pf32_engram_gates[DS_PF32_MAX_ROWS][4];

// Tile a single B8 group (1..8 rows, zero-padded to 8 rows) into [k_tiles][8][16] BF16.
// ALWAYS tiles in B8 format (even if g_rows == 1) so row_groups > 1 tail groups (e.g. m_rows=9, g=1) match B8!
[[gnu::noinline, gnu::optimize("O2")]] static void pf32_tile_b8_group_o2(const uint16_t *src_rm,
                                                                         uint32_t row_stride_bf16, uint32_t g_rows,
                                                                         uint32_t k_in, uint32_t dst_l1) {
    const uint32_t k_tiles = k_in >> 4;
    auto *dst = (uint16_t *)dst_l1;
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        const uint32_t k0 = kt << 4;
        for (uint32_t r = 0u; r < 8u; ++r) {
            auto *row_d = (uint32_t *)(dst + (kt * 8u + r) * 16u);
            if (r < g_rows) {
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

// Gather `g_rows` (1..8) active rows indexed by `act_rows[0..g_rows-1]` from untiled `src_base` (row stride `k_in` BF16)
// and tile directly into B8 format [k_tiles][8][16] BF16 at `dst_l1`!
[[gnu::noinline, gnu::optimize("O2")]] static void pf32_gather_tile_b8_group_o2(const uint16_t *src_base,
                                                                                const uint8_t *act_rows,
                                                                                uint32_t g_rows, uint32_t k_in,
                                                                                uint32_t dst_l1) {
    const uint32_t k_tiles = k_in >> 4;
    auto *dst = (uint16_t *)dst_l1;
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        const uint32_t k0 = kt << 4;
        for (uint32_t r = 0u; r < 8u; ++r) {
            auto *row_d = (uint32_t *)(dst + (kt * 8u + r) * 16u);
            if (r < g_rows) {
                const auto *sr = (const uint32_t *)(src_base + uint32_t(act_rows[r]) * k_in + k0);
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

// Parallel tiling of striped DRAM BF16 rows [m_rows, k_in] -> `dst_l1` (broadcast to all cores).
// Each row r lives on ch = r & 7 at `dram_base + (r >> 3) * dram_row_stride + dram_col_byte_off`.
// Stage-12D + Stage-19B: Uses rg x 16 (<= 64) cores with Dual-NOC (NOC0 even rows, NOC1 odd rows)
// for both DRAM reads and L1 gather to Lead Core 0, with Dual-NOC rg-core fallback!
[[gnu::noinline, gnu::optimize("Os")]] static void pf32_tile_x_rg_from_dram(uint32_t dram_base,
                                                                            uint32_t dram_row_stride,
                                                                            uint32_t dram_col_byte_off,
                                                                            uint32_t m_rows, uint32_t k_in,
                                                                            uint32_t dst_l1) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t k_tiles = k_in >> 4;
    const uint32_t rg = (m_rows <= 1u) ? 1u : ((m_rows + 7u) >> 3);
    const uint32_t x_grp_b = (m_rows <= 1u) ? (k_in * 2u) : (k_tiles * 256u);

    if (m_rows > 1u && nc >= rg * 16u && (k_tiles & 15u) == 0u) {
        const uint32_t kt_per = k_tiles >> 4;
        const uint32_t slice_in_b = kt_per * 32u;
        const uint32_t slice_out_b = kt_per * 256u;
        if (rank < rg * 16u) {
            const uint32_t g = rank >> 4;
            const uint32_t sl = rank & 15u;
            const uint32_t r0 = g * 8u;
            const uint32_t g_rows = ((m_rows - r0) > 8u) ? 8u : (m_rows - r0);
            const uint32_t vc = rank & 3u;
            uint32_t rd0 = PHYS_RD32(kNoc0RdResp);
            uint32_t rd1 = PHYS_RD32(kNoc1RdResp);
            for (uint32_t i = 0u; i < g_rows; ++i) {
                const uint32_t r = r0 + i;
                const uint32_t src_addr = dram_base + (r >> 3) * dram_row_stride + dram_col_byte_off + sl * slice_in_b;
                const uint32_t dst_addr = DS_L1_SCRATCH_ADDR + i * slice_in_b;
                if ((i & 1u) == 0u) {
                    noc0_read_chunked(c.dram_noc0[r & 7u], src_addr, dst_addr, slice_in_b, 0u, vc, rd0);
                } else {
                    noc1_read_chunked(c.dram_noc1[r & 7u], src_addr, dst_addr, slice_in_b, 0u, vc, rd1);
                }
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0) < 0 || !noc_id_idle(kNoc0, 0u) ||
                   (int32_t)(PHYS_RD32(kNoc1RdResp) - rd1) < 0 || !noc_id_idle(kNoc1, 0u)) {
            }
            FENCE();
            const uint32_t my_dst = dst_l1 + g * x_grp_b + sl * slice_out_b;
            pf32_tile_b8_group_o2((const uint16_t *)DS_L1_SCRATCH_ADDR, kt_per * 16u, g_rows, kt_per * 16u, my_dst);
            if (rank > 0u) {
                if ((rank & 1u) == 0u) {
                    noc0_write_sync(c.lead_coord, my_dst, my_dst, slice_out_b);
                } else {
                    noc1_write_sync(c.lead_noc1_coord, my_dst, my_dst, slice_out_b, vc);
                }
            }
        }
        sync_chip();
        if (rank == 0u) {
            noc0_mcast_all(dst_l1, dst_l1, rg * x_grp_b, false);
        }
        sync_chip();
        return;
    }

    if (rank < rg) {
        const uint32_t r0 = rank * 8u;
        const uint32_t g_rows = ((m_rows - r0) > 8u) ? 8u : (m_rows - r0);
        const uint32_t row_bytes = k_in * 2u;
        const uint32_t vc = rank & 3u;
        uint32_t rd0 = PHYS_RD32(kNoc0RdResp);
        uint32_t rd1 = PHYS_RD32(kNoc1RdResp);
        for (uint32_t i = 0u; i < g_rows; ++i) {
            const uint32_t r = r0 + i;
            const uint32_t src_addr = dram_base + (r >> 3) * dram_row_stride + dram_col_byte_off;
            const uint32_t dst_addr = DS_L1_SCRATCH_ADDR + i * row_bytes;
            if ((i & 1u) == 0u) {
                noc0_read_chunked(c.dram_noc0[r & 7u], src_addr, dst_addr, row_bytes, 0u, vc, rd0);
            } else {
                noc1_read_chunked(c.dram_noc1[r & 7u], src_addr, dst_addr, row_bytes, 0u, vc, rd1);
            }
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0) < 0 || !noc_id_idle(kNoc0, 0u) ||
               (int32_t)(PHYS_RD32(kNoc1RdResp) - rd1) < 0 || !noc_id_idle(kNoc1, 0u)) {
        }
        FENCE();
        const uint32_t my_dst = dst_l1 + rank * x_grp_b;
        if (m_rows <= 1u) {
            memcpy((void *)my_dst, (const void *)DS_L1_SCRATCH_ADDR, row_bytes);
            FENCE();
        } else {
            pf32_tile_b8_group_o2((const uint16_t *)DS_L1_SCRATCH_ADDR, k_in, g_rows, k_in, my_dst);
        }
        if (rank > 0u) {
            if ((rank & 1u) == 0u) {
                noc0_write_sync(c.lead_coord, my_dst, my_dst, x_grp_b);
            } else {
                noc1_write_sync(c.lead_noc1_coord, my_dst, my_dst, x_grp_b, vc);
            }
        }
    }
    sync_chip();
    if (rank == 0u) {
        noc0_mcast_all(dst_l1, dst_l1, rg * x_grp_b, false);
    }
    sync_chip();
}

// Multi-row-group (m_rows = 1..32, row_groups = 1..4) BFP8 MVMUL kernel.
// Reads each dense weight strip ONCE from GDDR6 and runs all rg groups in L1!
// When `out_to_dram == true`, writes strip-major [m_rows][16] FP32 (m_rows * 64 B) to DRAM ch = gs & 7
// at `out_base + (gs >> 3) * (m_rows * 64u)`.
// When `out_to_dram == false`, writes strip-major [m_rows][16] FP32 to Lead Core 0 at `out_base + gs * (m_rows * 64u)`.
[[gnu::noinline, gnu::optimize("Os")]] static void pf32_mvmul_core(uint32_t w_dram_base, uint32_t n_out, uint32_t k_in,
                                                                   uint32_t m_rows, uint32_t x_l1_addr,
                                                                   uint32_t out_base, uint32_t local_rank,
                                                                   uint32_t group_cores, bool out_to_dram,
                                                                   uint32_t wfmt = 0u) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t n_strips = n_out >> 4;
    const uint32_t k_tiles = k_in >> 4;
    const uint32_t strip_b = k_tiles * ((wfmt == 1u) ? 144u : 272u);
    const uint32_t my_strips = (n_strips > local_rank) ? ((n_strips - 1u - local_rank) / group_cores + 1u) : 0u;
    if (my_strips == 0u) {
        return;
    }

    const uint32_t rg = (m_rows <= 1u) ? 1u : ((m_rows + 7u) >> 3);
    const uint32_t x_grp_b = (m_rows <= 1u) ? 0u : (k_tiles * 256u);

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
    md.out_ring_stride = 4096u; // >= 4 * 512 = 2,048 B
    md.preloaded_w = 0u;
    md.m_rows = m_rows;
    md.wfmt = wfmt;
    md.row_groups = rg;
    md.x_grp_bytes = x_grp_b;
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
    const uint32_t strip_out_b = m_rows * 64u;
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
            if (out_to_dram) {
                noc0_write_sync(c.dram_noc0[global_s & 7u], out_base + (global_s >> 3) * strip_out_b, out_slot,
                                strip_out_b);
            } else {
                const uint32_t dst_lead = out_base + global_s * strip_out_b;
                if (c.core_rank == 0u) {
                    memcpy((void *)dst_lead, (const void *)out_slot, strip_out_b);
                } else if ((c.core_rank & 1u) == 0u) {
                    noc0_write_sync(c.lead_coord, dst_lead, out_slot, strip_out_b);
                } else {
                    noc1_write_sync(c.lead_noc1_coord, dst_lead, out_slot, strip_out_b, vc);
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

// 4-chip ERISC1 All-Reduce over strip-major DRAM tensor [n_strips][m_rows][16] FP32 (ch = st & 7).
[[gnu::noinline, gnu::optimize("Os")]] static void pf32_all_reduce_strip_dram(uint32_t dram_base, uint32_t n_strips,
                                                                              uint32_t m_rows) {
    const volatile DsDecodeConfig &c = cfg_ro();
    if (c.num_chips <= 1u) {
        return;
    }
    const uint32_t rank = c.core_rank;
    const uint32_t strip_b = m_rows * 64u;
    const uint32_t max_st = 81920u / strip_b; // <= 80 KiB per AllReduce chunk (fits 4 x 80 KiB in DS_L1_Y_ADDR!)
    const uint32_t batch_st = (max_st > 40u) ? 40u : ((max_st > 0u) ? max_st : 1u);
    for (uint32_t st0 = 0u; st0 < n_strips; st0 += batch_st) {
        const uint32_t nst = ((n_strips - st0) > batch_st) ? batch_st : (n_strips - st0);
        if (rank == 0u) {
            uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
            for (uint32_t i = 0u; i < nst; ++i) {
                const uint32_t gs = st0 + i;
                noc0_read_chunked(c.dram_noc0[gs & 7u], dram_base + (gs >> 3) * strip_b,
                                  DS_L1_SCRATCH_ADDR + i * strip_b, strip_b, 0u, 0u, rd_issued);
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
            }
            FENCE();
        }
        erisc_all_reduce_f32_chip(DS_L1_SCRATCH_ADDR, nst * m_rows * 16u);
        if (rank == 0u) {
            uint32_t wr_issued = PHYS_RD32(kNoc0WrAck);
            for (uint32_t i = 0u; i < nst; ++i) {
                const uint32_t gs = st0 + i;
                noc0_write_async(c.dram_noc0[gs & 7u], dram_base + (gs >> 3) * strip_b,
                                 DS_L1_SCRATCH_ADDR + i * strip_b, strip_b, 9u);
                ++wr_issued;
            }
            noc0_wait_wr_ack(wr_issued, 9u);
        }
    }
    sync_chip();
}

// 4-chip ERISC1 All-Reduce over row-major DRAM tensor [m_rows, 5120] FP32 (ch = r & 7, stride = 20,480 B).
// Stage-35 Rev2: For m_rows > 32 on 120-core silicon (nc >= 120), uses hardware 8-channel striped ERISC1
// DRAM All-Gather (TT_ETH_FLAG_STRIPED8) in 512-row (1.25 MiB/ch) super-chunks into free scratch [0x3800000..0x3D00000)
// + 120-core parallel Dual-RISC (BRISC+NCRISC) full-duplex (NOC0 4-chip read / NOC1 write) FP32 sum!
// Bit-exact IEEE-754 parenthesization ((p0 + p1) + (p2 + p3)). Falls back to L1 erisc_all_reduce_f32_chip for m_rows<=32.
[[gnu::noinline, gnu::optimize("Os")]] static void pf32_all_reduce_rows_dram(uint32_t dram_base, uint32_t m_rows) {
    const volatile DsDecodeConfig &c = cfg_ro();
    if (c.num_chips <= 1u) {
        return;
    }
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    constexpr uint32_t kRowB = DS_DIM * 4u; // 20,480 B

    if (nc >= 120u && m_rows > 32u) {
        constexpr uint32_t kMaxArRows = 512u; // 64 rows/ch x 20,480 B = 1.25 MiB/ch; 4x = 5.00 MiB/ch <= 8.00 MiB/ch free!
        const uint32_t stage_dram = c.scratch_dram_addr + 0x3800000u;
        const uint32_t vc = rank & 3u;
        constexpr uint32_t kInBase = DS_L1_SCRATCH_ADDR;            // 4 x 20,480 B = 81,920 B
        constexpr uint32_t kOutBase = kInBase + 4u * kRowB;         // 2 x 20,480 B = 40,960 B ping-pong

        for (uint32_t r0 = 0u; r0 < m_rows; r0 += kMaxArRows) {
            const uint32_t nr = ((m_rows - r0) > kMaxArRows) ? kMaxArRows : (m_rows - r0);
            const uint32_t max_slots = (nr + 7u) >> 3;
            const uint32_t ch_bytes = max_slots * kRowB;
            const uint32_t src_dram = dram_base + (r0 >> 3) * kRowB;

            // Drain all Tensix DRAM traffic before ERISC1 touches DRAM on NoC 1!
            sync_chip();
            if (rank == 0u) {
                const uint32_t t0 = wall_clock();
                volatile TtQb2EthTrigger *trig = (volatile TtQb2EthTrigger *)DS_L1_ETH_TRIG_ADDR;
                const uint32_t seq = trig->seq + 1u;
                trig->seq = seq;
                trig->q_bytes = ch_bytes << 1; // erisc_qb2.cpp: striped8 uses ch_bytes = q_bytes >> 1
                trig->src_coord = 0u;
                trig->src_addr = src_dram;
                trig->dst_coord = 0u;
                trig->dst_base = stage_dram;
                trig->dst_stride = ch_bytes;
                trig->flags = TT_ETH_FLAG_STRIPED8 | 1u;
                FENCE();

                const uint32_t wr_t1 = PHYS_RD32(kNoc1WrAck) + 4u;
                for (uint32_t lane = 0u; lane < 4u; ++lane) {
                    noc1_write_async(c.eth_noc1[lane], TT_ETH_TRIGGER_ADDR + 4u, DS_L1_ETH_TRIG_ADDR + 4u, 28u,
                                     10u + lane, 0u);
                }
                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_t1) < 0 || !noc_id_idle(kNoc1, 10u) ||
                       !noc_id_idle(kNoc1, 11u) || !noc_id_idle(kNoc1, 12u) || !noc_id_idle(kNoc1, 13u)) {
                }
                const uint32_t wr_t2 = PHYS_RD32(kNoc1WrAck) + 4u;
                for (uint32_t lane = 0u; lane < 4u; ++lane) {
                    noc1_write_async(c.eth_noc1[lane], TT_ETH_TRIGGER_ADDR + 0u, DS_L1_ETH_TRIG_ADDR + 0u, 4u,
                                     10u + lane, 0u);
                }
                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_t2) < 0 || !noc_id_idle(kNoc1, 10u) ||
                       !noc_id_idle(kNoc1, 11u) || !noc_id_idle(kNoc1, 12u) || !noc_id_idle(kNoc1, 13u)) {
                }
                g_noc1_active &= ~(0xFu << 10u);
                erisc_all_gather_wait(seq, t0);
            }
            sync_chip();

            // 120-core parallel full-duplex (NOC0 4-chip read -> Dual-RISC sum -> NOC1 writeback)!
            uint32_t wr1_issued = PHYS_RD32(kNoc1WrAck);
            uint32_t slot_wr_tgt[2] = {0u, 0u};
            bool slot_wr_pend[2] = {false, false};
            uint32_t ping = 0u;
            for (uint32_t t = rank; t < nr; t += nc) {
                const uint32_t ch = t & 7u;
                const uint32_t off = (t >> 3) * kRowB;
                uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                for (uint32_t chp = 0u; chp < 4u; ++chp) {
                    const uint32_t s_addr =
                        (chp == c.chip_rank) ? (src_dram + off) : (stage_dram + chp * ch_bytes + off);
                    noc0_read_chunked(c.dram_noc0[ch], s_addr, kInBase + chp * kRowB, kRowB, chp, vc, rd_t);
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0 || !noc_id_idle(kNoc0, 0u) ||
                       !noc_id_idle(kNoc0, 1u) || !noc_id_idle(kNoc0, 2u) || !noc_id_idle(kNoc0, 3u)) {
                }
                FENCE();

                if (slot_wr_pend[ping]) {
                    noc1_wait_wr_ack(slot_wr_tgt[ping], 9u + ping);
                    slot_wr_pend[ping] = false;
                }
                const uint32_t out_l1 = kOutBase + ping * kRowB;
                volatile DsWorkerMailbox &wm = wmb();
                const uint32_t wseq = ++g_worker_seq;
                wm.cmd = DS_WCMD_AR_SUM_F32;
                wm.arg0 = kInBase + 10240u;
                wm.arg1 = kRowB;
                wm.arg2 = out_l1 + 10240u;
                wm.arg3 = 2560u;
                FENCE();
                wm.go = wseq;
                FENCE();
                ar_sum4_f32_o2((float *)out_l1, (const float *)(kInBase + 0u * kRowB),
                               (const float *)(kInBase + 1u * kRowB), (const float *)(kInBase + 2u * kRowB),
                               (const float *)(kInBase + 3u * kRowB), 2560u);
                while (wm.done[1] != wseq) {
                    FENCE();
                }
                FENCE();

                noc1_write_chunked(c.dram_noc1[ch], src_dram + off, out_l1, kRowB, 9u + ping, vc, wr1_issued);
                slot_wr_tgt[ping] = wr1_issued;
                slot_wr_pend[ping] = true;
                ping ^= 1u;
            }
            if (slot_wr_pend[0]) {
                noc1_wait_wr_ack(slot_wr_tgt[0], 9u);
            }
            if (slot_wr_pend[1]) {
                noc1_wait_wr_ack(slot_wr_tgt[1], 10u);
            }
            sync_chip();
        }
        return;
    }

    for (uint32_t r0 = 0u; r0 < m_rows; r0 += 4u) {
        const uint32_t nr = ((m_rows - r0) > 4u) ? 4u : (m_rows - r0);
        if (rank == 0u) {
            uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
            for (uint32_t i = 0u; i < nr; ++i) {
                const uint32_t r = r0 + i;
                noc0_read_chunked(c.dram_noc0[r & 7u], dram_base + (r >> 3) * kRowB, DS_L1_SCRATCH_ADDR + i * kRowB,
                                  kRowB, 0u, 0u, rd_issued);
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
            }
            FENCE();
        }
        erisc_all_reduce_f32_chip(DS_L1_SCRATCH_ADDR, nr * DS_DIM);
        if (rank == 0u) {
            uint32_t wr_issued = PHYS_RD32(kNoc0WrAck);
            for (uint32_t i = 0u; i < nr; ++i) {
                const uint32_t r = r0 + i;
                const uint32_t dst_d = dram_base + (r >> 3) * kRowB;
                const uint32_t src_l = DS_L1_SCRATCH_ADDR + i * kRowB;
                noc0_write_async(c.dram_noc0[r & 7u], dst_d, src_l, 16384u, 9u);
                noc0_write_async(c.dram_noc0[r & 7u], dst_d + 16384u, src_l + 16384u, kRowB - 16384u, 9u);
                wr_issued += 2u;
            }
            noc0_wait_wr_ack(wr_issued, 9u);
        }
    }
    sync_chip();
}

// ============================================================================
// Batched 32-Row Sinkhorn + RMSNorm (reads fn[24, 20480] ONCE from GDDR6!)
//   Each task (0..119) owns (r = task/5, part = task%5) and ONLY loads `part`
//   (8 KiB/row x m_rows <= 256 KiB) of x_streams into DS_L1_X_ACT_ADDR!
//   Norm outputs are written directly by 80 cores in parallel to DS_PF32_HNORM_OFF.
// ============================================================================
// Shared 20-iter Sinkhorn + inv_rms core (compiled at -O2; zero fdiv/fsqrt).
[[gnu::noinline, gnu::optimize("O2")]] static void sinkhorn_mixes_to_bc_o2(const float mixes[24], float sum_sq,
                                                                           const float *hc_meta,
                                                                           volatile uint32_t *row_bc) {
    constexpr float kHcEps = 1.0e-6f;
    const float *scale = hc_meta;
    const float *base = hc_meta + 3u;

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

// Single-row 20-iter Sinkhorn + inv_rms helper (compiled at -O2; zero fdiv/fsqrt).
[[gnu::noinline, gnu::optimize("O2")]] static void pf32_sinkhorn_row_o2(uint32_t b, uint32_t active_hc,
                                                                        uint32_t out_task_bytes, const float *hc_meta,
                                                                        uint32_t scratch_addr,
                                                                        volatile uint32_t *row_bc) {
    constexpr uint32_t kSqGatherOff = 0x14000u; // after 40 * 2,048 B = 80 KiB
    constexpr uint32_t kSqPackBytes = 2u * DS_PF32_MAX_ROWS * 4u; // 256 B: hc_sq[32] + sq_flat[32]

    float total_sq_flat = 0.0f;
    float sum_sq = 0.0f;
    for (uint32_t i = 0u; i < active_hc; ++i) {
        sum_sq += ds_math::u2f(
            *(const volatile uint32_t *)(scratch_addr + kSqGatherOff + i * kSqPackBytes + b * 4u));
        total_sq_flat += ds_math::u2f(
            *(const volatile uint32_t *)(scratch_addr + kSqGatherOff + i * kSqPackBytes + (DS_PF32_MAX_ROWS + b) * 4u));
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
    sinkhorn_mixes_to_bc_o2(mixes, sum_sq, hc_meta, row_bc);
}

// Stage-18B / Stage-19C: Shared Dual-RISC (BRISC + NCRISC) helper kick via DsMxHalfDesc at DS_L1_HC4_DESC_ADDR.
static inline uint32_t mx_kick_ncrisc_helper(uint32_t cmd, uint32_t ptr0, uint32_t ptr1, uint32_t ptr2, uint32_t ptr3,
                                             uint32_t arg0, uint32_t arg1, uint32_t arg2 = 0u) {
    volatile DsMxHalfDesc &d = *(volatile DsMxHalfDesc *)DS_L1_HC4_DESC_ADDR;
    d.ptr0 = ptr0;
    d.ptr1 = ptr1;
    d.ptr2 = ptr2;
    d.ptr3 = ptr3;
    d.arg0 = arg0;
    d.arg1 = arg1;
    d.arg2 = arg2;
    FENCE();
    volatile DsWorkerMailbox &m = wmb();
    const uint32_t seq = ++g_worker_seq;
    m.cmd = cmd;
    FENCE();
    m.go = seq;
    FENCE();
    return seq;
}

// Stage-19C: Hot -O2 paired-uint32_t RMSNorm row pack (matches NCRISC DS_WCMD_HC_NORM_HALF bit-for-bit).
[[gnu::noinline, gnu::optimize("O2")]] static void hc_norm_row_o2(const float *tmp_f32, const float *nw,
                                                                  float inv_rms, uint16_t *out_stg) {
    auto *out_32 = (uint32_t *)out_stg;
    for (uint32_t i = 0u; i < 128u; i += 2u) {
        const uint32_t a = ds_math::f32_to_bf16(tmp_f32[i + 0u] * inv_rms * nw[i + 0u]);
        const uint32_t c = ds_math::f32_to_bf16(tmp_f32[i + 1u] * inv_rms * nw[i + 1u]);
        out_32[i >> 1] = a | (c << 16);
    }
}

// Stage-16A: Pack [cm, 1024] BF16 (2,048 B/row) into 8 contiguous sub-blocks [sub=0..7][cm, 128] BF16 (8,192 B stride)
[[gnu::noinline, gnu::optimize("O2")]] static void hc_pack_sub8_o2(uint32_t x_raw_addr, uint32_t cm,
                                                                   uint32_t dst_sub_base) {
    for (uint32_t b = 0u; b < cm; ++b) {
        const auto *src = (const uint32_t *)(x_raw_addr + b * 2048u);
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            auto *dst = (uint32_t *)(dst_sub_base + sub * 8192u + b * 256u);
            const uint32_t *s = src + sub * 64u;
            for (uint32_t i = 0u; i < 64u; i += 4u) {
                dst[i + 0u] = s[i + 0u];
                dst[i + 1u] = s[i + 1u];
                dst[i + 2u] = s[i + 2u];
                dst[i + 3u] = s[i + 3u];
            }
        }
    }
    FENCE();
}

// Stage-16A: Single-row 20-iter Sinkhorn + inv_rms from 40 x 80 B direct-scattered task packets.
[[gnu::noinline, gnu::optimize("O2")]] static void pf256_sinkhorn_row_o2(const float *hc_meta, uint32_t sink_in_addr,
                                                                         volatile uint32_t *row_bc) {
    const auto *in_u32 = (const volatile uint32_t *)sink_in_addr;
    float total_sq_flat = 0.0f;
    float sum_sq = 0.0f;
    for (uint32_t k = 0u; k < 40u; ++k) {
        sum_sq += ds_math::u2f(in_u32[k * 20u + 16u]);
        sum_sq += ds_math::u2f(in_u32[k * 20u + 18u]);
        total_sq_flat += ds_math::u2f(in_u32[k * 20u + 17u]);
        total_sq_flat += ds_math::u2f(in_u32[k * 20u + 19u]);
    }
    const float rsqrt_flat = ds_math::fast_rsqrt(total_sq_flat * (1.0f / 20480.0f) + 1.0e-20f);

    float mixes[24];
    for (uint32_t r = 0u; r < 24u; ++r) {
        const uint32_t s = r >> 4;
        const uint32_t c_idx = r & 15u;
        float acc = 0.0f;
        for (uint32_t part = 0u; part < 20u; ++part) {
            acc += ds_math::u2f(in_u32[(s * 20u + part) * 20u + c_idx]);
        }
        mixes[r] = acc * rsqrt_flat;
    }
    sinkhorn_mixes_to_bc_o2(mixes, sum_sq, hc_meta, row_bc);
}

[[gnu::noinline, gnu::optimize("Os")]] static void pf32_run_hc_mixes_and_norm(
    uint32_t hc_dram_addr, uint32_t m_rows, const float pre_in[][4], float pre_out[][4], float post_out[][4],
    float comb_out[][16], uint32_t x_streams_off = DS_PF32_X_STREAMS_OFF, uint32_t hnorm_off = DS_PF32_HNORM_OFF) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.scratch_dram_addr;
    const uint32_t active_hc = (nc >= 80u) ? 80u : nc;
    const uint32_t hc_elems = DS_DIM / active_hc; // 64 on 120c, 640 on 8c ttsim
    constexpr uint32_t kRowBytes = 20480u * 4u;
    constexpr uint32_t kFnChBytes = 3u * kRowBytes; // 245,760 B
    constexpr uint32_t kFnTaskBytes = 64u * 512u;   // 32,768 B (64 K-tiles of BF16 SrcA wfmt=2)
    constexpr uint32_t kStreamRowBytes = 4u * DS_DIM * 2u; // 40,960 B
    constexpr uint32_t kSqGatherOff = 0x14000u; // after 40 * 2,048 B = 80 KiB
    constexpr uint32_t kSqPackBytes = 2u * DS_PF32_MAX_ROWS * 4u; // 256 B: hc_sq[32] + sq_flat[32]
    constexpr uint32_t kXTiledAddr = DS_L1_X_ACT_ADDR + 0x10000u; // 0x050000 (64 KiB: fits 4 * 16 KiB)
    constexpr uint32_t kTmpF32Base = DS_L1_X_ACT_ADDR + 0x40000u; // 0x080000 (256 KiB: fits 32*640*4 = 80 KiB)
    constexpr uint32_t kBcastOutAddr = DS_L1_SCRATCH_ADDR + 0x1A000u; // 32 * 112 = 3,584 B
    const uint32_t rg = (m_rows <= 1u) ? 1u : ((m_rows + 7u) >> 3);
    const uint32_t out_task_bytes = (m_rows <= 1u) ? 64u : (rg * 512u);

    // 1. Parallel 80-core hc_pre + partial sum_sq + sq_flat for ALL m_rows rows (and prefetch norm weight slice!)
    float hc_sq[DS_PF32_MAX_ROWS]{};
    float sq_flat_part[DS_PF32_MAX_ROWS]{};
    if (rank < active_hc) {
        const uint32_t nw_bytes = hc_elems * 4u;
        const uint32_t nw_ch = (active_hc == 80u) ? (rank / 10u) : rank;
        const uint32_t nw_off = (active_hc == 80u) ? ((rank - nw_ch * 10u) * 256u) : 0u;
        noc0_read_sync(c.dram_noc0[nw_ch], hc_dram_addr + kFnChBytes + nw_off, DS_L1_HC4_STREAMS_ADDR, nw_bytes);

        const uint32_t d0 = rank * hc_elems;
        const uint32_t sl_b = hc_elems * 2u; // 128 B on 120c, 1,280 B on 8c
        const uint32_t vc = rank & 3u;
        if (hc_elems <= 128u) {
            // Stage-12D: Single pipelined DRAM burst of all m_rows x 4 streams (<= 32 * 4 * 256 B = 32 KiB)
            // into DS_L1_MXFP4_EXP_ADDR (224 KiB, 100% dead before Step 2 loads hc_fn!).
            uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
            for (uint32_t b = 0u; b < m_rows; ++b) {
                const uint32_t ch = b & 7u;
                const uint32_t row_off = scr + x_streams_off + (b >> 3) * kStreamRowBytes + d0 * 2u;
                for (uint32_t s = 0u; s < 4u; ++s) {
                    noc0_read_chunked(c.dram_noc0[ch], row_off + s * DS_DIM * 2u,
                                      DS_L1_MXFP4_EXP_ADDR + (b * 4u + s) * sl_b, sl_b, 0u, vc, rd_issued);
                }
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
            }
            FENCE();
            for (uint32_t b = 0u; b < m_rows; ++b) {
                const uint32_t base_b = DS_L1_MXFP4_EXP_ADDR + b * 4u * sl_b;
                const auto *s0 = (const uint16_t *)(base_b + 0u * sl_b);
                const auto *s1 = (const uint16_t *)(base_b + 1u * sl_b);
                const auto *s2 = (const uint16_t *)(base_b + 2u * sl_b);
                const auto *s3 = (const uint16_t *)(base_b + 3u * sl_b);
                auto *tmp_f32 = (float *)(kTmpF32Base + b * hc_elems * 4u);
                hc_sq[b] = hc_pre_row_o2(s0, s1, s2, s3, pre_in[b][0], pre_in[b][1], pre_in[b][2], pre_in[b][3],
                                         tmp_f32, hc_elems, sq_flat_part[b]);
            }
        } else {
            for (uint32_t b = 0u; b < m_rows; ++b) {
                const uint32_t ch = b & 7u;
                const uint32_t row_off = scr + x_streams_off + (b >> 3) * kStreamRowBytes + d0 * 2u;
                uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                for (uint32_t s = 0u; s < 4u; ++s) {
                    noc0_read_chunked(c.dram_noc0[ch], row_off + s * DS_DIM * 2u,
                                      DS_L1_HC4_STREAMS_ADDR + 0x1000u + s * 2048u, sl_b, 0u, vc, rd_issued);
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
                }
                FENCE();
                const auto *s0 = (const uint16_t *)(DS_L1_HC4_STREAMS_ADDR + 0x1000u + 0u * 2048u);
                const auto *s1 = (const uint16_t *)(DS_L1_HC4_STREAMS_ADDR + 0x1000u + 1u * 2048u);
                const auto *s2 = (const uint16_t *)(DS_L1_HC4_STREAMS_ADDR + 0x1000u + 2u * 2048u);
                const auto *s3 = (const uint16_t *)(DS_L1_HC4_STREAMS_ADDR + 0x1000u + 3u * 2048u);
                auto *tmp_f32 = (float *)(kTmpF32Base + b * hc_elems * 4u);
                hc_sq[b] = hc_pre_row_o2(s0, s1, s2, s3, pre_in[b][0], pre_in[b][1], pre_in[b][2], pre_in[b][3],
                                         tmp_f32, hc_elems, sq_flat_part[b]);
            }
        }
        auto *pack = (volatile uint32_t *)DS_L1_SCALAR_ADDR;
        for (uint32_t b = 0u; b < m_rows; ++b) {
            pack[b] = ds_math::f2u(hc_sq[b]);
            pack[DS_PF32_MAX_ROWS + b] = ds_math::f2u(sq_flat_part[b]);
        }
        FENCE();
        const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + kSqGatherOff + rank * kSqPackBytes;
        if (rank == 0u) {
            memcpy((void *)dst_lead, (const void *)DS_L1_SCALAR_ADDR, kSqPackBytes);
        } else {
            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_SCALAR_ADDR, kSqPackBytes);
        }
    }

    // 2. Stage-11B: 40-task Tensix FPU wfmt=2 (exact BF16 SrcA, 2-phase HiFi2) hc_fn!
    //    On nc >= 40 (120-core silicon):
    //      - Cores 0..19 read their 1,024-elem x_part ONCE from DRAM (1.28 MiB total) & tile into kXTiledAddr.
    //      - Cores 0..39 prefetch their 32 KiB BF16 weight chunk in parallel.
    //      - After sync_chip(), cores 20..39 pull the already-tiled x_part from core (rank - 20) over L1 NOC0!
    //      - All 40 cores run DS_WCMD_BFP8_MVMUL in ONE FPU wave (~3 us)!
    const uint32_t vc = rank & 3u;
    const uint32_t x_l1_src = (m_rows <= 1u) ? DS_L1_X_ACT_ADDR : kXTiledAddr;
    const uint32_t x_relay_bytes = (m_rows <= 1u) ? 2048u : (rg * 16384u);
    if (nc >= 40u) {
        if (rank < 40u) {
            uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
            noc0_read_chunked(c.dram_noc0[rank & 7u], hc_dram_addr + (rank >> 3) * kFnTaskBytes, DS_L1_MXFP4_EXP_ADDR,
                              kFnTaskBytes, 0u, vc, rd_issued);
            if (rank < 20u) {
                for (uint32_t b = 0u; b < m_rows; ++b) {
                    noc0_read_chunked(c.dram_noc0[b & 7u],
                                      scr + x_streams_off + (b >> 3) * kStreamRowBytes + rank * 2048u,
                                      DS_L1_X_ACT_ADDR + b * 2048u, 2048u, 1u, vc, rd_issued);
                }
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u) ||
                   !noc_id_idle(kNoc0, 1u)) {
            }
            FENCE();
            if (rank < 20u && m_rows > 1u) {
                hc_tile_x_part_o2(DS_L1_X_ACT_ADDR, 2048u, 0u, m_rows, (uint16_t *)kXTiledAddr);
            }
        }
        sync_chip();
        if (rank < 40u) {
            if (rank >= 20u) {
                uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                noc0_read_chunked(c.all_coords[rank - 20u], x_l1_src, x_l1_src, x_relay_bytes, 0u, vc, rd_issued);
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
                }
                FENCE();
            }
            setup_mvmul_cfg(2u, m_rows);
            volatile DsBfp8MvmulDesc &md = mm_desc();
            md.num_strips = 1u;
            md.k_tiles = 64u;
            md.chunk_tiles = 64u;
            md.x_l1_addr = x_l1_src;
            md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
            md.w_ring_stride = kFnTaskBytes;
            md.w_ring_mask = 0xFFFFFFFFu;
            md.out_ring_base = DS_L1_OUT_RING_ADDR;
            md.out_ring_stride = out_task_bytes;
            md.preloaded_w = 1u;
            md.m_rows = m_rows;
            md.wfmt = 2u;
            md.row_groups = rg;
            md.x_grp_bytes = (m_rows <= 1u) ? 0u : 16384u;
            FENCE();
            run_workers(DS_WCMD_BFP8_MVMUL);

            const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + rank * out_task_bytes;
            if (rank == 0u) {
                memcpy((void *)dst_lead, (const void *)DS_L1_OUT_RING_ADDR, out_task_bytes);
            } else {
                noc0_write_sync(c.lead_coord, dst_lead, DS_L1_OUT_RING_ADDR, out_task_bytes);
            }
        }
    } else {
        for (uint32_t task = rank; task < 40u; task += nc) {
            const uint32_t part = (task >= 20u) ? (task - 20u) : task;
            uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
            noc0_read_chunked(c.dram_noc0[task & 7u], hc_dram_addr + (task >> 3) * kFnTaskBytes, DS_L1_MXFP4_EXP_ADDR,
                              kFnTaskBytes, 0u, vc, rd_issued);
            for (uint32_t b = 0u; b < m_rows; ++b) {
                noc0_read_chunked(c.dram_noc0[b & 7u],
                                  scr + x_streams_off + (b >> 3) * kStreamRowBytes + part * 2048u,
                                  DS_L1_X_ACT_ADDR + b * 2048u, 2048u, 1u, vc, rd_issued);
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u) ||
                   !noc_id_idle(kNoc0, 1u)) {
            }
            FENCE();
            if (m_rows > 1u) {
                hc_tile_x_part_o2(DS_L1_X_ACT_ADDR, 2048u, 0u, m_rows, (uint16_t *)kXTiledAddr);
            }
            setup_mvmul_cfg(2u, m_rows);
            volatile DsBfp8MvmulDesc &md = mm_desc();
            md.num_strips = 1u;
            md.k_tiles = 64u;
            md.chunk_tiles = 64u;
            md.x_l1_addr = x_l1_src;
            md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
            md.w_ring_stride = kFnTaskBytes;
            md.w_ring_mask = 0xFFFFFFFFu;
            md.out_ring_base = DS_L1_OUT_RING_ADDR;
            md.out_ring_stride = out_task_bytes;
            md.preloaded_w = 1u;
            md.m_rows = m_rows;
            md.wfmt = 2u;
            md.row_groups = rg;
            md.x_grp_bytes = (m_rows <= 1u) ? 0u : 16384u;
            FENCE();
            run_workers(DS_WCMD_BFP8_MVMUL);

            const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + task * out_task_bytes;
            if (rank == 0u) {
                memcpy((void *)dst_lead, (const void *)DS_L1_OUT_RING_ADDR, out_task_bytes);
            } else {
                noc0_write_sync(c.lead_coord, dst_lead, DS_L1_OUT_RING_ADDR, out_task_bytes);
            }
        }
    }
    sync_chip();

    // 3. Stage-10B: Parallel m_rows-core Sinkhorn (20 iters) + inv_rms when nc >= m_rows,
    //    with Lead-Core-0 fallback for <m_rows cores (e.g. 8-core libttsim)!
    if (nc >= m_rows) {
        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], hc_dram_addr + kFnChBytes + 2560u, DS_L1_SCALAR_ADDR, 128u);
            noc0_mcast_all(DS_L1_SCALAR_ADDR, DS_L1_SCALAR_ADDR, 128u, false);
            noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, kSqGatherOff + active_hc * kSqPackBytes, false);
        }
        sync_chip();
        if (rank < m_rows) {
            const uint32_t b = rank;
            pf32_sinkhorn_row_o2(b, active_hc, out_task_bytes, (const float *)DS_L1_SCALAR_ADDR, DS_L1_SCRATCH_ADDR,
                                 (volatile uint32_t *)(kBcastOutAddr + b * 112u));
            FENCE();
            if (rank > 0u) {
                noc0_write_sync(c.lead_coord, kBcastOutAddr + b * 112u, kBcastOutAddr + b * 112u, 112u);
            }
        }
        sync_chip();
        if (rank == 0u) {
            noc0_mcast_all(kBcastOutAddr, kBcastOutAddr, m_rows * 112u, false);
        }
        sync_chip();
    } else {
        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], hc_dram_addr + kFnChBytes + 2560u, DS_L1_SCALAR_ADDR, 128u);
            for (uint32_t b = 0u; b < m_rows; ++b) {
                pf32_sinkhorn_row_o2(b, active_hc, out_task_bytes, (const float *)DS_L1_SCALAR_ADDR, DS_L1_SCRATCH_ADDR,
                                     (volatile uint32_t *)(kBcastOutAddr + b * 112u));
            }
            FENCE();
            noc0_mcast_all(kBcastOutAddr, kBcastOutAddr, m_rows * 112u, false);
        }
        sync_chip();
    }

    // 4. Unpack broadcast params + 80-core parallel RMSNorm -> write directly to DS_PF32_HNORM_OFF!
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
        const uint32_t d0 = rank * hc_elems;
        const uint32_t sl_b = hc_elems * 2u;
        uint32_t wr_issued = PHYS_RD32(kNoc0WrAck);
        for (uint32_t b = 0u; b < m_rows; ++b) {
            const float inv_rms = ds_math::u2f(bc_ro[b * 28u]);
            const auto *tmp_f32 = (const float *)(kTmpF32Base + b * hc_elems * 4u);
            auto *out_stg = (uint16_t *)(DS_L1_X_ACT_ADDR + b * sl_b);
            for (uint32_t i = 0u; i < hc_elems; ++i) {
                out_stg[i] = ds_math::f32_to_bf16(tmp_f32[i] * inv_rms * nw[i]);
            }
            FENCE();
            while ((int32_t)(wr_issued - PHYS_RD32(kNoc0WrAck)) >= 8) {
            }
            noc0_write_async(c.dram_noc0[b & 7u], scr + hnorm_off + (b >> 3) * (DS_DIM * 2u) + d0 * 2u,
                             DS_L1_X_ACT_ADDR + b * sl_b, sl_b, 9u);
            ++wr_issued;
        }
        noc0_wait_wr_ack(wr_issued, 9u);
    }
    sync_chip();
}

// Parallel 80-core Sinkhorn post-residual update directly on DRAM x_streams for ALL m_rows <= 32!
// Stage-16A: On nc >= 80 && m_rows >= 4, uses 4 row-groups x 20 col-cores (sl_b = 512 B, 4x larger bursts)
// + Dual-NOC (NOC0 read + NOC1 write) + Dual-RISC (BRISC + NCRISC)!
[[gnu::noinline, gnu::optimize("Os")]] static void pf32_apply_hc_post(uint32_t y_dram_base, uint32_t m_rows,
                                                                      const float post[][4], const float comb[][16],
                                                                      bool y_strip_major,
                                                                      uint32_t x_streams_off = DS_PF32_X_STREAMS_OFF) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.scratch_dram_addr;
    constexpr uint32_t kStreamRowBytes = 4u * DS_DIM * 2u;

    if (nc >= 80u && m_rows >= 4u) {
        if (rank < 80u) {
            const uint32_t r_grp = rank / 20u; // 0..3
            const uint32_t col = rank - r_grp * 20u; // 0..19
            const uint32_t b_start = (r_grp * m_rows) >> 2;
            const uint32_t b_end = ((r_grp + 1u) * m_rows) >> 2;
            const uint32_t tb = b_end - b_start; // 1..8 rows
            constexpr uint32_t kHcElems = 256u; // 5120 / 20
            constexpr uint32_t kSlB = kHcElems * 2u; // 512 B
            constexpr uint32_t kHcStrips = kHcElems >> 4; // 16
            constexpr uint32_t kRowSStride = 4u * kSlB; // 2,048 B
            constexpr uint32_t kInSBase = DS_L1_MXFP4_EXP_ADDR; // <= 8 * 2,048 B = 16 KiB
            constexpr uint32_t kOutOBase = DS_L1_MXFP4_EXP_ADDR + 0x10000u; // <= 16 KiB
            const uint32_t d0 = col * kHcElems;
            const uint32_t vc = rank & 3u;

            uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
            if (y_strip_major) {
                const uint32_t full_strip_b = m_rows * 64u;
                const uint32_t sub_strip_b = tb * 64u;
                const uint32_t st0 = d0 >> 4;
                for (uint32_t s = 0u; s < kHcStrips; ++s) {
                    const uint32_t gs = st0 + s;
                    noc0_read_chunked(c.dram_noc0[gs & 7u],
                                      y_dram_base + (gs >> 3) * full_strip_b + b_start * 64u,
                                      DS_L1_SCRATCH_ADDR + s * sub_strip_b, sub_strip_b, 0u, vc, rd_issued);
                }
            }
            for (uint32_t i = 0u; i < tb; ++i) {
                const uint32_t b = b_start + i;
                const uint32_t ch = b & 7u;
                const uint32_t x_row_off = scr + x_streams_off + (b >> 3) * kStreamRowBytes + d0 * 2u;
                const uint32_t in_row = kInSBase + i * kRowSStride;
                for (uint32_t s = 0u; s < 4u; ++s) {
                    noc0_read_chunked(c.dram_noc0[ch], x_row_off + s * DS_DIM * 2u, in_row + s * kSlB, kSlB, 1u, vc,
                                      rd_issued);
                }
                if (!y_strip_major) {
                    noc0_read_chunked(c.dram_noc0[ch], y_dram_base + (b >> 3) * (DS_DIM * 4u) + d0 * 4u,
                                      DS_L1_SCRATCH_ADDR + i * kHcElems * 4u, kHcElems * 4u, 0u, vc, rd_issued);
                }
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u) ||
                   !noc_id_idle(kNoc0, 1u)) {
            }
            FENCE();

            if (tb >= 2u) {
                const uint32_t mid = tb >> 1;
                const uint32_t n_nc = tb - mid;
                auto *nc_params = (float *)DS_L1_SCALAR_ADDR;
                for (uint32_t i = 0u; i < n_nc; ++i) {
                    const uint32_t b = b_start + mid + i;
                    for (uint32_t k = 0u; k < 4u; ++k) nc_params[i * 20u + k] = post[b][k];
                    for (uint32_t k = 0u; k < 16u; ++k) nc_params[i * 20u + 4u + k] = comb[b][k];
                }
                const uint32_t seq = hc_kick_ncrisc_post_half(
                    kInSBase + mid * kRowSStride, kRowSStride, kSlB,
                    kOutOBase + mid * kRowSStride, kRowSStride, kSlB,
                    y_strip_major ? DS_L1_SCRATCH_ADDR : (DS_L1_SCRATCH_ADDR + mid * kHcElems * 4u),
                    y_strip_major ? mid : 0u, tb, 0u, kHcElems, kHcElems, y_strip_major, n_nc, DS_L1_SCALAR_ADDR);

                for (uint32_t i = 0u; i < mid; ++i) {
                    const uint32_t b = b_start + i;
                    const uint32_t in_row = kInSBase + i * kRowSStride;
                    const uint32_t out_row = kOutOBase + i * kRowSStride;
                    const auto *y_ptr = y_strip_major ? (const float *)DS_L1_SCRATCH_ADDR
                                                      : (const float *)(DS_L1_SCRATCH_ADDR + i * kHcElems * 4u);
                    hc_post_row_o2((const uint16_t *)(in_row + 0u * kSlB), (const uint16_t *)(in_row + 1u * kSlB),
                                   (const uint16_t *)(in_row + 2u * kSlB), (const uint16_t *)(in_row + 3u * kSlB),
                                   y_ptr, y_strip_major ? i : 0u, tb, 0u, kHcElems, y_strip_major, post[b], comb[b],
                                   (uint16_t *)(out_row + 0u * kSlB), (uint16_t *)(out_row + 1u * kSlB),
                                   (uint16_t *)(out_row + 2u * kSlB), (uint16_t *)(out_row + 3u * kSlB));
                }
                attn_wait_ncrisc_half(seq);
            } else {
                const uint32_t b = b_start;
                const auto *y_ptr = (const float *)DS_L1_SCRATCH_ADDR;
                hc_post_row_o2((const uint16_t *)(kInSBase + 0u * kSlB), (const uint16_t *)(kInSBase + 1u * kSlB),
                               (const uint16_t *)(kInSBase + 2u * kSlB), (const uint16_t *)(kInSBase + 3u * kSlB),
                               y_ptr, 0u, 1u, 0u, kHcElems, y_strip_major, post[b], comb[b],
                               (uint16_t *)(kOutOBase + 0u * kSlB), (uint16_t *)(kOutOBase + 1u * kSlB),
                               (uint16_t *)(kOutOBase + 2u * kSlB), (uint16_t *)(kOutOBase + 3u * kSlB));
            }
            FENCE();

            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
            for (uint32_t i = 0u; i < tb; ++i) {
                const uint32_t b = b_start + i;
                const uint32_t ch = b & 7u;
                const uint32_t x_row_off = scr + x_streams_off + (b >> 3) * kStreamRowBytes + d0 * 2u;
                const uint32_t out_row = kOutOBase + i * kRowSStride;
                for (uint32_t s = 0u; s < 4u; ++s) {
                    while ((int32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 6) {
                    }
                    noc1_write_async(c.dram_noc1[ch], x_row_off + s * DS_DIM * 2u, out_row + s * kSlB, kSlB, 9u, vc);
                    ++wr_issued;
                }
            }
            noc1_wait_wr_ack(wr_issued, 9u);
        }
        sync_chip();
        return;
    }

    const uint32_t active_hc = (nc >= 80u) ? 80u : nc;
    const uint32_t hc_elems = DS_DIM / active_hc; // 64 on 120c, 640 on 8c
    const uint32_t hc_strips = hc_elems >> 4;     // 4 on 120c, 40 on 8c

    if (rank < active_hc) {
        const uint32_t d0 = rank * hc_elems;
        const uint32_t sl_b = hc_elems * 2u;
        const uint32_t vc = rank & 3u;
        if (y_strip_major) {
            const uint32_t strip_b = m_rows * 64u;
            const uint32_t st0 = d0 >> 4;
            uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
            for (uint32_t s = 0u; s < hc_strips; ++s) {
                const uint32_t gs = st0 + s;
                noc0_read_chunked(c.dram_noc0[gs & 7u], y_dram_base + (gs >> 3) * strip_b,
                                  DS_L1_SCRATCH_ADDR + s * strip_b, strip_b, 0u, vc, rd_issued);
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
            }
            FENCE();
        }
        // Stage-10C: Sub-batched bulk async DRAM prefetch + Dual-RISC (BRISC + NCRISC) hc_post + bulk async writeback!
        //   120c silicon (hc_elems=64, row_s=512 B): tile_max=32 -> 16 KiB in + 16 KiB out in DS_L1_MXFP4_EXP_ADDR!
        //   8c libttsim (hc_elems=640, row_s=5120 B): tile_max=16 -> 80 KiB in + 80 KiB out in DS_L1_MXFP4_EXP_ADDR!
        const uint32_t tile_max = (hc_elems <= 128u) ? 32u : 16u;
        constexpr uint32_t kInSBase = DS_L1_MXFP4_EXP_ADDR;
        constexpr uint32_t kOutOBase = DS_L1_MXFP4_EXP_ADDR + 0x18000u;
        const uint32_t row_s_stride = 4u * sl_b;

        for (uint32_t b0 = 0u; b0 < m_rows; b0 += tile_max) {
            const uint32_t tb = ((m_rows - b0) > tile_max) ? tile_max : (m_rows - b0);
            // 1. Bulk pipelined DRAM read of s0..s3 (and y when !y_strip_major) for all tb rows
            uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
            for (uint32_t i = 0u; i < tb; ++i) {
                const uint32_t b = b0 + i;
                const uint32_t ch = b & 7u;
                const uint32_t x_row_off = scr + x_streams_off + (b >> 3) * kStreamRowBytes + d0 * 2u;
                const uint32_t in_row = kInSBase + i * row_s_stride;
                for (uint32_t s = 0u; s < 4u; ++s) {
                    noc0_read_chunked(c.dram_noc0[ch], x_row_off + s * DS_DIM * 2u, in_row + s * sl_b, sl_b, 0u, vc,
                                      rd_issued);
                }
                if (!y_strip_major) {
                    noc0_read_chunked(c.dram_noc0[ch], y_dram_base + (b >> 3) * (DS_DIM * 4u) + d0 * 4u,
                                      DS_L1_SCRATCH_ADDR + i * hc_elems * 4u, hc_elems * 4u, 1u, vc, rd_issued);
                }
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u) ||
                   (!y_strip_major && !noc_id_idle(kNoc0, 1u))) {
            }
            FENCE();

            // 2. Dual-RISC hc_post_row_o2: BRISC computes [0, mid), NCRISC computes [mid, tb)
            if (tb >= 2u) {
                const uint32_t mid = tb >> 1;
                const uint32_t n_nc = tb - mid;
                auto *nc_params = (float *)DS_L1_SCALAR_ADDR;
                for (uint32_t i = 0u; i < n_nc; ++i) {
                    const uint32_t b = b0 + mid + i;
                    for (uint32_t k = 0u; k < 4u; ++k) nc_params[i * 20u + k] = post[b][k];
                    for (uint32_t k = 0u; k < 16u; ++k) nc_params[i * 20u + 4u + k] = comb[b][k];
                }
                const uint32_t seq = hc_kick_ncrisc_post_half(
                    kInSBase + mid * row_s_stride, row_s_stride, sl_b,
                    kOutOBase + mid * row_s_stride, row_s_stride, sl_b,
                    y_strip_major ? DS_L1_SCRATCH_ADDR : (DS_L1_SCRATCH_ADDR + mid * hc_elems * 4u),
                    b0 + mid, m_rows, 0u, hc_elems, hc_elems, y_strip_major, n_nc, DS_L1_SCALAR_ADDR);

                for (uint32_t i = 0u; i < mid; ++i) {
                    const uint32_t b = b0 + i;
                    const uint32_t in_row = kInSBase + i * row_s_stride;
                    const uint32_t out_row = kOutOBase + i * row_s_stride;
                    const auto *y_ptr = y_strip_major ? (const float *)DS_L1_SCRATCH_ADDR
                                                      : (const float *)(DS_L1_SCRATCH_ADDR + i * hc_elems * 4u);
                    hc_post_row_o2((const uint16_t *)(in_row + 0u * sl_b), (const uint16_t *)(in_row + 1u * sl_b),
                                   (const uint16_t *)(in_row + 2u * sl_b), (const uint16_t *)(in_row + 3u * sl_b),
                                   y_ptr, y_strip_major ? b : 0u, m_rows, 0u, hc_elems, y_strip_major, post[b],
                                   comb[b], (uint16_t *)(out_row + 0u * sl_b), (uint16_t *)(out_row + 1u * sl_b),
                                   (uint16_t *)(out_row + 2u * sl_b), (uint16_t *)(out_row + 3u * sl_b));
                }
                attn_wait_ncrisc_half(seq);
            } else {
                const uint32_t b = b0;
                const auto *y_ptr = (const float *)DS_L1_SCRATCH_ADDR;
                hc_post_row_o2((const uint16_t *)(kInSBase + 0u * sl_b), (const uint16_t *)(kInSBase + 1u * sl_b),
                               (const uint16_t *)(kInSBase + 2u * sl_b), (const uint16_t *)(kInSBase + 3u * sl_b),
                               y_ptr, y_strip_major ? b : 0u, m_rows, 0u, hc_elems, y_strip_major, post[b], comb[b],
                               (uint16_t *)(kOutOBase + 0u * sl_b), (uint16_t *)(kOutOBase + 1u * sl_b),
                               (uint16_t *)(kOutOBase + 2u * sl_b), (uint16_t *)(kOutOBase + 3u * sl_b));
            }
            FENCE();

            // 3. Bulk pipelined DRAM writeback of o0..o3 for all tb rows
            uint32_t wr_issued = PHYS_RD32(kNoc0WrAck);
            for (uint32_t i = 0u; i < tb; ++i) {
                const uint32_t b = b0 + i;
                const uint32_t ch = b & 7u;
                const uint32_t x_row_off = scr + x_streams_off + (b >> 3) * kStreamRowBytes + d0 * 2u;
                const uint32_t out_row = kOutOBase + i * row_s_stride;
                for (uint32_t s = 0u; s < 4u; ++s) {
                    while ((int32_t)(wr_issued - PHYS_RD32(kNoc0WrAck)) >= 8) {
                    }
                    noc0_write_async(c.dram_noc0[ch], x_row_off + s * DS_DIM * 2u, out_row + s * sl_b, sl_b, 9u);
                    ++wr_issued;
                }
            }
            noc0_wait_wr_ack(wr_issued, 9u);
        }
    }
    sync_chip();
}

// ============================================================================
// Stage-16A: Layer-Batched 120-Core Load-Once pf256 Sinkhorn + RMSNorm
//   Loads hc_fn (32 KiB/core), norm_weight (512 B/core), and hc_meta (128 B)
//   ONCE per layer across all n_chunks, processes 3 chunks in parallel across
//   3 groups of 40 cores (zero redundant x_streams reads, 2 KiB coalesced DRAM
//   reads, 120-core hc_fn + hc_pre + RMSNorm, 96-core parallel Sinkhorn!).
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void pf256_run_hc_all(uint32_t hc_dram_addr, uint32_t total_rows,
                                                                    bool is_layer0, bool use_sub_pre_as_in,
                                                                    bool save_cur_pre) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.scratch_dram_addr;
    const uint32_t n_chunks = (total_rows + 31u) >> 5;
    constexpr uint32_t kRowBytes = 20480u * 4u;
    constexpr uint32_t kFnChBytes = 3u * kRowBytes; // 245,760 B
    constexpr uint32_t kFnTaskBytes = 64u * 512u;   // 32,768 B
    constexpr uint32_t kStreamRowBytes = 4u * DS_DIM * 2u; // 40,960 B

    if (nc < 120u) {
        for (uint32_t ch_idx = 0u; ch_idx < n_chunks; ++ch_idx) {
            const uint32_t r0 = ch_idx << 5;
            const uint32_t cm = ((total_rows - r0) > 32u) ? 32u : (total_rows - r0);
            const uint32_t ch_x_off = DS_PF256_X_STREAMS_OFF + ch_idx * 4u * kStreamRowBytes;
            const uint32_t ch_hn_off = DS_PF256_HNORM_OFF + ch_idx * 4u * (DS_DIM * 2u);
            if (is_layer0) {
                for (uint32_t lr = 0u; lr < cm; ++lr) {
                    g_pf32_cur_pre[lr][0] = 1.0f;
                    g_pf32_cur_pre[lr][1] = 0.0f;
                    g_pf32_cur_pre[lr][2] = 0.0f;
                    g_pf32_cur_pre[lr][3] = 0.0f;
                }
            } else {
                if (rank == 0u) {
                    noc0_read_sync(c.dram_noc0[0],
                                   scr + DS_PF256_STATE_OFF + ch_idx * 4096u + (use_sub_pre_as_in ? 512u : 0u),
                                   DS_L1_SCRATCH_ADDR, 512u);
                    noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, 512u, false);
                }
                sync_chip();
                memcpy((void *)g_pf32_cur_pre, (const void *)DS_L1_SCRATCH_ADDR, 512u);
            }
            pf32_run_hc_mixes_and_norm(hc_dram_addr, cm, g_pf32_cur_pre, g_pf32_sub_pre, g_pf32_sub_post,
                                       g_pf32_sub_comb, ch_x_off, ch_hn_off);
            if (rank == 0u) {
                memcpy((void *)(DS_L1_SCRATCH_ADDR + 0u), (const void *)g_pf32_sub_pre, 512u);
                memcpy((void *)(DS_L1_SCRATCH_ADDR + 512u), (const void *)g_pf32_sub_post, 512u);
                memcpy((void *)(DS_L1_SCRATCH_ADDR + 1024u), (const void *)g_pf32_sub_comb, 2048u);
                FENCE();
                noc0_write_sync(c.dram_noc0[0], scr + DS_PF256_STATE_OFF + ch_idx * 4096u + 512u,
                                DS_L1_SCRATCH_ADDR, 3072u);
                if (save_cur_pre) {
                    noc0_write_sync(c.dram_noc0[0], scr + DS_PF256_STATE_OFF + ch_idx * 4096u,
                                    DS_L1_SCRATCH_ADDR, 512u);
                }
            }
            sync_chip();
        }
        return;
    }

    // 120-core path: 3 groups of 40 cores!
    constexpr uint32_t kMetaAddr = DS_L1_SCALAR_ADDR;               // 128 B: persistent hc_meta
    constexpr uint32_t kPreInAddr = DS_L1_SCALAR_ADDR + 0x100u;     // 512 B: chunk pre_in[32][4]
    constexpr uint32_t kInvRmsAddr = DS_L1_SCALAR_ADDR + 0x300u;    // 128 B: chunk inv_rms[32]
    constexpr uint32_t kXRawAddr = DS_L1_X_ACT_ADDR;                // 64 KiB: raw x_part / h_norm staging
    constexpr uint32_t kXTiledAddr = DS_L1_X_ACT_ADDR + 0x10000u;   // 64 KiB: B8-tiled x_part
    constexpr uint32_t kXSubBase = DS_L1_Y_ADDR;                    // 64 KiB: 8 x 8 KiB packed sub-blocks
    constexpr uint32_t kPreStreamsBase = DS_L1_Y_ADDR + 0x10000u;   // 32 KiB: 4 x 8 KiB gathered streams
    constexpr uint32_t kTmpF32Base = DS_L1_Y_ADDR + 0x18000u;       // 16 KiB: [32][128] FP32
    constexpr uint32_t kRowPackSendAddr = DS_L1_OUT_RING_ADDR + 0x1000u; // 2.56 KiB: 32 x 80 B send packets
    constexpr uint32_t kSinkInAddr = DS_L1_SCRATCH_ADDR;            // 3,200 B: 40 x 80 B recv packets
    constexpr uint32_t kBcastOutAddr = DS_L1_SCRATCH_ADDR + 0x2000u;// 3,584 B: 32 x 112 B Sinkhorn out
    constexpr uint32_t kStateWrAddr = DS_L1_SCRATCH_ADDR + 0x3000u; // 3,072 B: sub_pre/post/comb DRAM write
    constexpr uint32_t kPreDramBuf = DS_L1_SCRATCH_ADDR + 0x4000u;  // 512 B: grp_lead pre_in DRAM read

    const uint32_t vc = rank & 3u;
    const uint32_t grp = rank / 40u;        // 0..2
    const uint32_t t = rank - grp * 40u;    // 0..39
    const uint32_t grp_base = grp * 40u;
    const uint32_t grp_lead = c.all_coords[grp_base];
    const uint32_t d0 = t * 128u;           // 128 BF16 = 256 B per core
    const uint32_t seg = t >> 3;            // 0..4
    const uint32_t sub = t & 7u;            // 0..7

    // Load hc_fn (32 KiB), norm_weight (512 B), and hc_meta (128 B) ONCE across all waves!
    // Stage-19C: Split hc_fn (32 KiB) across NOC0 (even t) and NOC1 (odd t).
    if (rank < 120u) {
        const uint32_t nw_ch = t / 5u;
        const uint32_t nw_off = (t - nw_ch * 5u) * 512u;
        uint32_t rd0_init = PHYS_RD32(kNoc0RdResp);
        uint32_t rd1_init = PHYS_RD32(kNoc1RdResp);
        if ((t & 1u) == 0u) {
            noc0_read_chunked(c.dram_noc0[t & 7u], hc_dram_addr + (t >> 3) * kFnTaskBytes, DS_L1_MXFP4_EXP_ADDR,
                              kFnTaskBytes, 0u, vc, rd0_init);
        } else {
            noc1_read_chunked(c.dram_noc1[t & 7u], hc_dram_addr + (t >> 3) * kFnTaskBytes, DS_L1_MXFP4_EXP_ADDR,
                              kFnTaskBytes, 0u, vc, rd1_init);
        }
        noc0_read_chunked(c.dram_noc0[nw_ch], hc_dram_addr + kFnChBytes + nw_off, DS_L1_HC4_STREAMS_ADDR, 512u, 1u, vc,
                          rd0_init);
        if (t < 32u) {
            noc0_read_chunked(c.dram_noc0[0], hc_dram_addr + kFnChBytes + 2560u, kMetaAddr, 128u, 2u, vc, rd0_init);
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0_init) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u) ||
               (t < 32u && !noc_id_idle(kNoc0, 2u)) || (int32_t)(PHYS_RD32(kNoc1RdResp) - rd1_init) < 0 ||
               !noc_id_idle(kNoc1, 0u)) {
        }
        FENCE();
    }

    for (uint32_t wave_base = 0u; wave_base < n_chunks; wave_base += 3u) {
        const uint32_t ch_idx = wave_base + grp;
        const bool active = (rank < 120u) && (ch_idx < n_chunks);
        const uint32_t r0 = ch_idx << 5;
        const uint32_t cm = active ? (((total_rows - r0) > 32u) ? 32u : (total_rows - r0)) : 0u;
        const uint32_t ch_x_off = DS_PF256_X_STREAMS_OFF + ch_idx * 4u * kStreamRowBytes;
        const uint32_t ch_hn_off = DS_PF256_HNORM_OFF + ch_idx * 4u * (DS_DIM * 2u);
        const uint32_t rg = (cm <= 1u) ? 1u : ((cm + 7u) >> 3);
        const uint32_t out_task_bytes = (cm <= 1u) ? 64u : (rg * 512u);
        const uint32_t x_l1_src = (cm <= 1u) ? kXRawAddr : kXTiledAddr;
        const uint32_t x_relay_bytes = (cm <= 1u) ? 2048u : (rg * 16384u);

        // Phase 1: grp_lead loads pre_in; cores t=0..19 Dual-NOC read x_streams ONCE (even b NOC0, odd b NOC1),
        // then Dual-RISC parallel hc_tile_x_part_o2 (BRISC) || hc_pack_sub8_o2 (NCRISC)!
        if (active) {
            uint32_t rd0_p1 = PHYS_RD32(kNoc0RdResp);
            uint32_t rd1_p1 = PHYS_RD32(kNoc1RdResp);
            if (t == 0u) {
                if (is_layer0) {
                    auto *p = (float *)kPreDramBuf;
                    for (uint32_t b = 0u; b < cm; ++b) {
                        p[b * 4u + 0u] = 1.0f;
                        p[b * 4u + 1u] = 0.0f;
                        p[b * 4u + 2u] = 0.0f;
                        p[b * 4u + 3u] = 0.0f;
                    }
                } else {
                    noc0_read_chunked(c.dram_noc0[0],
                                      scr + DS_PF256_STATE_OFF + ch_idx * 4096u + (use_sub_pre_as_in ? 512u : 0u),
                                      kPreDramBuf, 512u, 0u, vc, rd0_p1);
                }
            }
            if (t < 20u) {
                for (uint32_t b = 0u; b < cm; ++b) {
                    const uint32_t dram_src = scr + ch_x_off + (b >> 3) * kStreamRowBytes + t * 2048u;
                    const uint32_t dst_l1 = kXRawAddr + b * 2048u;
                    if ((b & 1u) == 0u) {
                        noc0_read_chunked(c.dram_noc0[b & 7u], dram_src, dst_l1, 2048u, 1u, vc, rd0_p1);
                    } else {
                        noc1_read_chunked(c.dram_noc1[b & 7u], dram_src, dst_l1, 2048u, 1u, vc, rd1_p1);
                    }
                }
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0_p1) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u) ||
                   (int32_t)(PHYS_RD32(kNoc1RdResp) - rd1_p1) < 0 || !noc_id_idle(kNoc1, 1u)) {
            }
            FENCE();
            if (t < 20u) {
                if (cm > 1u) {
                    const uint32_t seq =
                        mx_kick_ncrisc_helper(DS_WCMD_HC_PACK_SUB8, kXRawAddr, kXSubBase, 0u, 0u, cm, 0u);
                    hc_tile_x_part_o2(kXRawAddr, 2048u, 0u, cm, (uint16_t *)kXTiledAddr);
                    attn_wait_ncrisc_half(seq);
                } else {
                    hc_pack_sub8_o2(kXRawAddr, cm, kXSubBase);
                }
            }
        }
        sync_chip();

        // Phase 2: Dual-NOC L1 inputs -> Tensix FPU hc_fn -> Dual-RISC hc_pre_row_o2 -> Dual-NOC 80B scatter!
        if (active) {
            const uint32_t pre_bytes = cm * 16u;
            const uint32_t sub_bytes = cm * 256u;
            uint32_t rd0_p2 = PHYS_RD32(kNoc0RdResp);
            uint32_t rd1_p2 = PHYS_RD32(kNoc1RdResp);
            if (t == 0u) {
                memcpy((void *)kPreInAddr, (const void *)kPreDramBuf, pre_bytes);
            } else {
                noc0_read_chunked(grp_lead, kPreDramBuf, kPreInAddr, pre_bytes, 0u, vc, rd0_p2);
            }
            if (t >= 20u) {
                const uint32_t src_coord = c.all_coords[grp_base + (t - 20u)];
                if (rg >= 2u) {
                    const uint32_t half_b = (rg >> 1) * 16384u;
                    noc0_read_chunked(src_coord, x_l1_src, x_l1_src, half_b, 1u, vc, rd0_p2);
                    noc1_read_chunked(src_coord, x_l1_src + half_b, x_l1_src + half_b, x_relay_bytes - half_b, 1u, vc,
                                      rd1_p2);
                } else if ((t & 1u) == 0u) {
                    noc0_read_chunked(src_coord, x_l1_src, x_l1_src, x_relay_bytes, 1u, vc, rd0_p2);
                } else {
                    noc1_read_chunked(src_coord, x_l1_src, x_l1_src, x_relay_bytes, 1u, vc, rd1_p2);
                }
            }
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t src_t = s * 5u + seg;
                if (src_t == t) {
                    memcpy((void *)(kPreStreamsBase + s * 8192u), (const void *)(kXSubBase + sub * 8192u), sub_bytes);
                } else if ((s & 1u) == 0u) {
                    noc0_read_chunked(c.all_coords[grp_base + src_t], kXSubBase + sub * 8192u,
                                      kPreStreamsBase + s * 8192u, sub_bytes, 2u, vc, rd0_p2);
                } else {
                    noc1_read_chunked(c.all_coords[grp_base + src_t], kXSubBase + sub * 8192u,
                                      kPreStreamsBase + s * 8192u, sub_bytes, 2u, vc, rd1_p2);
                }
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0_p2) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u) ||
                   !noc_id_idle(kNoc0, 2u) || (int32_t)(PHYS_RD32(kNoc1RdResp) - rd1_p2) < 0 || !noc_id_idle(kNoc1, 1u) ||
                   !noc_id_idle(kNoc1, 2u)) {
            }
            FENCE();

            setup_mvmul_cfg(2u, cm);
            volatile DsBfp8MvmulDesc &md = mm_desc();
            md.num_strips = 1u;
            md.k_tiles = 64u;
            md.chunk_tiles = 64u;
            md.x_l1_addr = x_l1_src;
            md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
            md.w_ring_stride = kFnTaskBytes;
            md.w_ring_mask = 0xFFFFFFFFu;
            md.out_ring_base = DS_L1_OUT_RING_ADDR;
            md.out_ring_stride = out_task_bytes;
            md.preloaded_w = 1u;
            md.m_rows = cm;
            md.wfmt = 2u;
            md.row_groups = rg;
            md.x_grp_bytes = (cm <= 1u) ? 0u : 16384u;
            FENCE();
            run_workers(DS_WCMD_BFP8_MVMUL);

            const auto *pre_in_f = (const float *)kPreInAddr;
            const auto *mm_out_u = (const uint32_t *)DS_L1_OUT_RING_ADDR;
            const uint32_t mid = (cm >= 2u) ? (cm >> 1) : cm;
            uint32_t pre_seq = 0u;
            if (cm >= 2u) {
                pre_seq = mx_kick_ncrisc_helper(DS_WCMD_HC_PRE_HALF, kPreStreamsBase, kPreInAddr, kTmpF32Base,
                                                kRowPackSendAddr, DS_L1_OUT_RING_ADDR, mid, cm);
            }
            uint32_t wr0_p2 = PHYS_RD32(kNoc0WrAck);
            const uint32_t wr1_p2_start = PHYS_RD32(kNoc1WrAck);
            uint32_t wr1_p2 = wr1_p2_start;
            auto scatter_pkt = [&](uint32_t b) {
                if (b == t) {
                    memcpy((void *)(kSinkInAddr + t * 80u), (const void *)(kRowPackSendAddr + b * 80u), 80u);
                } else if ((b & 1u) == 0u) {
                    while ((int32_t)(wr0_p2 - PHYS_RD32(kNoc0WrAck)) >= 8) {
                    }
                    noc0_write_async(c.all_coords[grp_base + b], kSinkInAddr + t * 80u, kRowPackSendAddr + b * 80u,
                                     80u, 9u);
                    ++wr0_p2;
                } else {
                    while ((int32_t)(wr1_p2 - PHYS_RD32(kNoc1WrAck)) >= 6) {
                    }
                    noc1_write_async(c.all_coords[grp_base + b], kSinkInAddr + t * 80u, kRowPackSendAddr + b * 80u,
                                     80u, 9u, vc);
                    ++wr1_p2;
                }
            };
            for (uint32_t b = 0u; b < mid; ++b) {
                const auto *s0 = (const uint16_t *)(kPreStreamsBase + 0u * 8192u + b * 256u);
                const auto *s1 = (const uint16_t *)(kPreStreamsBase + 1u * 8192u + b * 256u);
                const auto *s2 = (const uint16_t *)(kPreStreamsBase + 2u * 8192u + b * 256u);
                const auto *s3 = (const uint16_t *)(kPreStreamsBase + 3u * 8192u + b * 256u);
                auto *tmp_f32 = (float *)(kTmpF32Base + b * 512u);
                float sq_flat_lo = 0.0f, sq_flat_hi = 0.0f;
                const float p0 = pre_in_f[b * 4u + 0u], p1 = pre_in_f[b * 4u + 1u];
                const float p2 = pre_in_f[b * 4u + 2u], p3 = pre_in_f[b * 4u + 3u];
                const float hc_sq_lo = hc_pre_row_o2(s0, s1, s2, s3, p0, p1, p2, p3, tmp_f32, 64u, sq_flat_lo);
                const float hc_sq_hi =
                    hc_pre_row_o2(s0 + 64u, s1 + 64u, s2 + 64u, s3 + 64u, p0, p1, p2, p3, tmp_f32 + 64u, 64u, sq_flat_hi);
                auto *pkt = (uint32_t *)(kRowPackSendAddr + b * 80u);
                for (uint32_t j = 0u; j < 16u; ++j) {
                    pkt[j] = mm_out_u[b * 16u + j];
                }
                pkt[16] = ds_math::f2u(hc_sq_lo);
                pkt[17] = ds_math::f2u(sq_flat_lo);
                pkt[18] = ds_math::f2u(hc_sq_hi);
                pkt[19] = ds_math::f2u(sq_flat_hi);
                FENCE();
                scatter_pkt(b);
            }
            if (cm >= 2u) {
                attn_wait_ncrisc_half(pre_seq);
                FENCE();
                for (uint32_t b = mid; b < cm; ++b) {
                    scatter_pkt(b);
                }
            }
            noc0_wait_wr_ack(wr0_p2, 9u);
            if (wr1_p2 != wr1_p2_start) {
                noc1_wait_wr_ack(wr1_p2, 9u);
            }
        }
        sync_chip();

        // Phase 3: Parallel Sinkhorn on cores t=0..cm-1 (up to 96 cores across 3 groups!) -> Dual-NOC gather to grp_lead.
        if (active && t < cm) {
            pf256_sinkhorn_row_o2((const float *)kMetaAddr, kSinkInAddr,
                                  (volatile uint32_t *)(kBcastOutAddr + t * 112u));
            FENCE();
            if (t > 0u) {
                if ((t & 1u) == 0u) {
                    noc0_write_sync(grp_lead, kBcastOutAddr + t * 112u, kBcastOutAddr + t * 112u, 112u);
                } else {
                    noc1_write_sync(grp_lead, kBcastOutAddr + t * 112u, kBcastOutAddr + t * 112u, 112u, vc);
                }
            }
        }
        sync_chip();

        // Phase 4: grp_lead extracts inv_rms[cm] (128 B) & packs (sub_pre, sub_post, sub_comb) (3,072 B).
        if (active && t == 0u) {
            const auto *bc_ro = (const volatile uint32_t *)kBcastOutAddr;
            auto *inv_out = (uint32_t *)kInvRmsAddr;
            auto *st_pre = (uint32_t *)(kStateWrAddr + 0u);
            auto *st_post = (uint32_t *)(kStateWrAddr + 512u);
            auto *st_comb = (uint32_t *)(kStateWrAddr + 1024u);
            for (uint32_t b = 0u; b < cm; ++b) {
                const auto *row_bc = bc_ro + b * 28u;
                inv_out[b] = row_bc[0];
                for (uint32_t i = 0u; i < 4u; ++i) {
                    st_pre[b * 4u + i] = row_bc[1u + i];
                    st_post[b * 4u + i] = row_bc[5u + i];
                }
                for (uint32_t i = 0u; i < 16u; ++i) {
                    st_comb[b * 16u + i] = row_bc[9u + i];
                }
            }
            FENCE();
        }
        sync_chip();

        // Phase 5: Overlapped NOC1 state writeback (grp_lead) + Dual-RISC 120-core RMSNorm -> Dual-NOC h_norm writeback!
        if (active) {
            const uint32_t wr1_start = PHYS_RD32(kNoc1WrAck);
            uint32_t wr1 = wr1_start;
            if (t == 0u) {
                noc1_write_async(c.dram_noc1[0], scr + DS_PF256_STATE_OFF + ch_idx * 4096u + 512u, kStateWrAddr, 3072u,
                                 9u, vc);
                ++wr1;
                if (save_cur_pre) {
                    noc1_write_async(c.dram_noc1[0], scr + DS_PF256_STATE_OFF + ch_idx * 4096u, kStateWrAddr, 512u, 9u,
                                     vc);
                    ++wr1;
                }
            } else {
                const uint32_t inv_rd_b = (cm * 4u + 15u) & ~15u;
                if ((t & 1u) == 0u) {
                    noc0_read_sync(grp_lead, kInvRmsAddr, kInvRmsAddr, inv_rd_b);
                } else {
                    noc1_read_sync(grp_lead, kInvRmsAddr, kInvRmsAddr, inv_rd_b);
                }
            }
            const auto *nw = (const float *)DS_L1_HC4_STREAMS_ADDR;
            const auto *inv_ro = (const uint32_t *)kInvRmsAddr;
            const uint32_t mid = (cm >= 2u) ? (cm >> 1) : cm;
            uint32_t norm_seq = 0u;
            if (cm >= 2u) {
                norm_seq = mx_kick_ncrisc_helper(DS_WCMD_HC_NORM_HALF, kTmpF32Base, DS_L1_HC4_STREAMS_ADDR, kInvRmsAddr,
                                                 kXRawAddr, mid, cm);
            }
            uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
            auto write_hnorm_row = [&](uint32_t b) {
                const uint32_t dst_dram = scr + ch_hn_off + (b >> 3) * (DS_DIM * 2u) + d0 * 2u;
                const uint32_t src_l1 = kXRawAddr + b * 256u;
                if ((b & 1u) == 0u) {
                    while ((int32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 8) {
                    }
                    noc0_write_async(c.dram_noc0[b & 7u], dst_dram, src_l1, 256u, 9u);
                    ++wr0;
                } else {
                    while ((int32_t)(wr1 - PHYS_RD32(kNoc1WrAck)) >= 6) {
                    }
                    noc1_write_async(c.dram_noc1[b & 7u], dst_dram, src_l1, 256u, 9u, vc);
                    ++wr1;
                }
            };
            for (uint32_t b = 0u; b < mid; ++b) {
                hc_norm_row_o2((const float *)(kTmpF32Base + b * 512u), nw, ds_math::u2f(inv_ro[b]),
                               (uint16_t *)(kXRawAddr + b * 256u));
                FENCE();
                write_hnorm_row(b);
            }
            if (cm >= 2u) {
                attn_wait_ncrisc_half(norm_seq);
                FENCE();
                for (uint32_t b = mid; b < cm; ++b) {
                    write_hnorm_row(b);
                }
            }
            noc0_wait_wr_ack(wr0, 9u);
            if (wr1 != wr1_start) {
                noc1_wait_wr_ack(wr1, 9u);
            }
        }
        sync_chip();
    }
}

// ============================================================================
// Stage-16A: Layer-Batched 120-Core Dual-NOC pf256 Post-FFN Sinkhorn Residual
//   6 groups of 20 cores (sl_b = 512 B coalesced reads/writes, 6 chunks in
//   parallel per wave, Dual-RISC BRISC+NCRISC, double-buffered NOC1 writeback).
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void pf256_apply_hc_post_all(uint32_t y_dram_base, uint32_t total_rows) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.scratch_dram_addr;
    const uint32_t n_chunks = (total_rows + 31u) >> 5;
    constexpr uint32_t kStreamRowBytes = 4u * DS_DIM * 2u;

    if (nc < 120u) {
        for (uint32_t ch_idx = 0u; ch_idx < n_chunks; ++ch_idx) {
            const uint32_t r0 = ch_idx << 5;
            const uint32_t cm = ((total_rows - r0) > 32u) ? 32u : (total_rows - r0);
            const uint32_t ch_x_off = DS_PF256_X_STREAMS_OFF + ch_idx * 4u * kStreamRowBytes;
            const uint32_t ch_y_off = ch_idx * 4u * (DS_DIM * 4u);
            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[0], scr + DS_PF256_STATE_OFF + ch_idx * 4096u + 1024u, DS_L1_SCRATCH_ADDR,
                               2560u);
                noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, 2560u, false);
            }
            sync_chip();
            memcpy((void *)g_pf32_sub_post, (const void *)(DS_L1_SCRATCH_ADDR + 0u), 512u);
            memcpy((void *)g_pf32_sub_comb, (const void *)(DS_L1_SCRATCH_ADDR + 512u), 2048u);
            pf32_apply_hc_post(y_dram_base + ch_y_off, cm, g_pf32_sub_post, g_pf32_sub_comb, false, ch_x_off);
        }
        return;
    }

    // 120-core path: 6 groups of 20 cores (hc_elems = 256, sl_b = 512 B)!
    constexpr uint32_t kHcElems = 256u;
    constexpr uint32_t kSlB = kHcElems * 2u;       // 512 B
    constexpr uint32_t kRowSStride = 4u * kSlB;    // 2,048 B
    constexpr uint32_t kTileMax = 16u;
    constexpr uint32_t kInSBase = DS_L1_MXFP4_EXP_ADDR;             // 32 KiB
    constexpr uint32_t kOutOBase0 = DS_L1_MXFP4_EXP_ADDR + 0x10000u;// 32 KiB (slot 0)
    constexpr uint32_t kOutOBase1 = DS_L1_MXFP4_EXP_ADDR + 0x20000u;// 32 KiB (slot 1)
    constexpr uint32_t kYBase = DS_L1_SCRATCH_ADDR;                 // 16 KiB
    constexpr uint32_t kPostStateBuf = DS_L1_SCRATCH_ADDR + 0x8000u;// 2,560 B

    const uint32_t vc = rank & 3u;
    const uint32_t grp = rank / 20u;        // 0..5
    const uint32_t t = rank - grp * 20u;    // 0..19
    const uint32_t grp_base = grp * 20u;
    const uint32_t grp_lead = c.all_coords[grp_base];
    const uint32_t d0 = t * kHcElems;

    for (uint32_t wave_base = 0u; wave_base < n_chunks; wave_base += 6u) {
        const uint32_t ch_idx = wave_base + grp;
        const bool active = (rank < 120u) && (ch_idx < n_chunks);
        if (active && t == 0u) {
            noc0_read_sync(c.dram_noc0[0], scr + DS_PF256_STATE_OFF + ch_idx * 4096u + 1024u, kPostStateBuf, 2560u);
        }
        sync_chip();

        if (active) {
            if (t > 0u) {
                if ((t & 1u) == 0u) {
                    noc0_read_sync(grp_lead, kPostStateBuf, kPostStateBuf, 2560u);
                } else {
                    noc1_read_sync(grp_lead, kPostStateBuf, kPostStateBuf, 2560u);
                }
            }
            const auto *post_p = (const float *)(kPostStateBuf + 0u);
            const auto *comb_p = (const float *)(kPostStateBuf + 512u);
            const uint32_t r0 = ch_idx << 5;
            const uint32_t cm = ((total_rows - r0) > 32u) ? 32u : (total_rows - r0);
            const uint32_t ch_x_off = DS_PF256_X_STREAMS_OFF + ch_idx * 4u * kStreamRowBytes;
            const uint32_t ch_y_base = y_dram_base + ch_idx * 4u * (DS_DIM * 4u);

            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
            uint32_t slot_wr_target[2] = {0u, 0u};
            bool slot_wr_pending[2] = {false, false};

            for (uint32_t b0 = 0u; b0 < cm; b0 += kTileMax) {
                const uint32_t tb = ((cm - b0) > kTileMax) ? kTileMax : (cm - b0);
                const uint32_t slot = (b0 >> 4) & 1u;
                const uint32_t out_base = (slot == 0u) ? kOutOBase0 : kOutOBase1;

                // 1. Bulk pipelined DRAM read of x_streams (512 B) + y (1,024 B):
                //    Tile 0 (b0 == 0): NOC1 is idle -> Dual-NOC (even i on NOC0, odd i on NOC1) for 2x BW!
                //    Tile 1+ (b0 > 0): NOC1 is busy with async writeback -> NOC0 read || NOC1 write full-duplex!
                uint32_t rd0_issued = PHYS_RD32(kNoc0RdResp);
                uint32_t rd1_issued = PHYS_RD32(kNoc1RdResp);
                const bool dual_rd = (b0 == 0u);
                for (uint32_t i = 0u; i < tb; ++i) {
                    const uint32_t b = b0 + i;
                    const uint32_t ch = b & 7u;
                    const uint32_t x_row_off = scr + ch_x_off + (b >> 3) * kStreamRowBytes + d0 * 2u;
                    const uint32_t in_row = kInSBase + i * kRowSStride;
                    const uint32_t y_src = ch_y_base + (b >> 3) * (DS_DIM * 4u) + d0 * 4u;
                    const uint32_t y_dst = kYBase + i * kHcElems * 4u;
                    if (!dual_rd || ((i & 1u) == 0u)) {
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            noc0_read_chunked(c.dram_noc0[ch], x_row_off + s * DS_DIM * 2u, in_row + s * kSlB, kSlB, 0u,
                                              vc, rd0_issued);
                        }
                        noc0_read_chunked(c.dram_noc0[ch], y_src, y_dst, kHcElems * 4u, 1u, vc, rd0_issued);
                    } else {
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            noc1_read_chunked(c.dram_noc1[ch], x_row_off + s * DS_DIM * 2u, in_row + s * kSlB, kSlB, 0u,
                                              vc, rd1_issued);
                        }
                        noc1_read_chunked(c.dram_noc1[ch], y_src, y_dst, kHcElems * 4u, 1u, vc, rd1_issued);
                    }
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0_issued) < 0 || !noc_id_idle(kNoc0, 0u) ||
                       !noc_id_idle(kNoc0, 1u) ||
                       (dual_rd && ((int32_t)(PHYS_RD32(kNoc1RdResp) - rd1_issued) < 0 || !noc_id_idle(kNoc1, 0u) ||
                                    !noc_id_idle(kNoc1, 1u)))) {
                }
                if (slot_wr_pending[slot]) {
                    noc1_wait_wr_ack(slot_wr_target[slot], 9u + slot);
                    slot_wr_pending[slot] = false;
                }
                FENCE();

                // 2. Dual-RISC BRISC + NCRISC hc_post_row_o2
                if (tb >= 2u) {
                    const uint32_t mid = tb >> 1;
                    const uint32_t n_nc = tb - mid;
                    auto *nc_params = (float *)DS_L1_SCALAR_ADDR;
                    for (uint32_t i = 0u; i < n_nc; ++i) {
                        const uint32_t b = b0 + mid + i;
                        for (uint32_t k = 0u; k < 4u; ++k) nc_params[i * 20u + k] = post_p[b * 4u + k];
                        for (uint32_t k = 0u; k < 16u; ++k) nc_params[i * 20u + 4u + k] = comb_p[b * 16u + k];
                    }
                    const uint32_t seq = hc_kick_ncrisc_post_half(
                        kInSBase + mid * kRowSStride, kRowSStride, kSlB,
                        out_base + mid * kRowSStride, kRowSStride, kSlB,
                        kYBase + mid * kHcElems * 4u, 0u, tb, 0u, kHcElems, kHcElems, false, n_nc, DS_L1_SCALAR_ADDR);

                    for (uint32_t i = 0u; i < mid; ++i) {
                        const uint32_t b = b0 + i;
                        const uint32_t in_row = kInSBase + i * kRowSStride;
                        const uint32_t out_row = out_base + i * kRowSStride;
                        hc_post_row_o2((const uint16_t *)(in_row + 0u * kSlB), (const uint16_t *)(in_row + 1u * kSlB),
                                       (const uint16_t *)(in_row + 2u * kSlB), (const uint16_t *)(in_row + 3u * kSlB),
                                       (const float *)(kYBase + i * kHcElems * 4u), 0u, tb, 0u, kHcElems, false,
                                       post_p + b * 4u, comb_p + b * 16u,
                                       (uint16_t *)(out_row + 0u * kSlB), (uint16_t *)(out_row + 1u * kSlB),
                                       (uint16_t *)(out_row + 2u * kSlB), (uint16_t *)(out_row + 3u * kSlB));
                    }
                    attn_wait_ncrisc_half(seq);
                } else {
                    const uint32_t b = b0;
                    hc_post_row_o2((const uint16_t *)(kInSBase + 0u * kSlB), (const uint16_t *)(kInSBase + 1u * kSlB),
                                   (const uint16_t *)(kInSBase + 2u * kSlB), (const uint16_t *)(kInSBase + 3u * kSlB),
                                   (const float *)kYBase, 0u, 1u, 0u, kHcElems, false, post_p + b * 4u,
                                   comb_p + b * 16u,
                                   (uint16_t *)(out_base + 0u * kSlB), (uint16_t *)(out_base + 1u * kSlB),
                                   (uint16_t *)(out_base + 2u * kSlB), (uint16_t *)(out_base + 3u * kSlB));
                }
                FENCE();

                // 3. Async NOC1 writeback (overlapped with next tile's NOC0 read + compute!)
                for (uint32_t i = 0u; i < tb; ++i) {
                    const uint32_t b = b0 + i;
                    const uint32_t ch = b & 7u;
                    const uint32_t x_row_off = scr + ch_x_off + (b >> 3) * kStreamRowBytes + d0 * 2u;
                    const uint32_t out_row = out_base + i * kRowSStride;
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        while ((int32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 6) {
                        }
                        noc1_write_async(c.dram_noc1[ch], x_row_off + s * DS_DIM * 2u, out_row + s * kSlB, kSlB,
                                         9u + slot, vc);
                        ++wr_issued;
                    }
                }
                slot_wr_target[slot] = wr_issued;
                slot_wr_pending[slot] = true;
            }
            if (slot_wr_pending[0]) {
                noc1_wait_wr_ack(slot_wr_target[0], 9u);
            }
            if (slot_wr_pending[1]) {
                noc1_wait_wr_ack(slot_wr_target[1], 10u);
            }
        }
        sync_chip();
    }
}

// ============================================================================
// Multi-Row Engram Residual Injection (Layers 1 & 14, m_rows = 1..32, row_groups = 1..4)
//   Reads engram_wkv ONCE per part for all m_rows <= 32!
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void pf32_run_engram_layer(
    uint32_t layer_idx, uint32_t m_rows, uint32_t x_streams_off = DS_PF32_X_STREAMS_OFF,
    uint32_t engram_off_override = 0u) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const volatile DsLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.scratch_dram_addr;
    const uint32_t active_hc = (nc >= 80u) ? 80u : nc;
    const uint32_t hc_elems = DS_DIM / active_hc;
    const uint32_t hc_strips = hc_elems >> 4;
    const uint32_t eng_dram =
        scr + ((engram_off_override != 0u) ? engram_off_override
                                           : ((layer_idx == 14u) ? DS_PF32_ENGRAM_L14_OFF : DS_PF32_ENGRAM_L1_OFF));
    const uint32_t dense_wfmt = (ld.flags & DS_LAYER_FLAG_BFP4_DENSE) ? 1u : 0u;
    const uint32_t part_ch_stride = 40u * (6144u / 16u) * ((dense_wfmt == 1u) ? 144u : 272u);
    constexpr uint32_t kStreamRowBytes = 4u * DS_DIM * 2u;
    constexpr uint32_t kRedPackBytes = 3u * DS_PF32_MAX_ROWS * 4u; // 384 B

    // Tile [m_rows, 6144] BF16 -> DS_L1_X_ACT_ADDR (up to 4 * 96 KiB = 384 KiB: 0x040000..0x0A0000)
    pf32_tile_x_rg_from_dram(eng_dram, 12288u, 0u, m_rows, 6144u, DS_L1_X_ACT_ADDR);

    auto &gates = g_pf32_engram_gates;
    const uint32_t strip_b = m_rows * 64u;
    const uint32_t vc = rank & 3u;

    for (uint32_t s = 0u; s < 4u; ++s) {
        pf32_mvmul_core(ld.engram_wkv_addr + s * part_ch_stride, DS_DIM, 6144u, m_rows, DS_L1_X_ACT_ADDR,
                        scr + DS_PF32_MVMUL_OUT_OFF, rank, nc, true, dense_wfmt);
        sync_chip();

        if (rank < active_hc) {
            const uint32_t d0 = rank * hc_elems;
            const uint32_t st0 = d0 >> 4;
            const uint32_t sl_b = hc_elems * 2u;
            // Read gate weight slice + hc_strips of k_s
            noc0_read_sync(c.dram_noc0[0], ld.engram_gate_addr + s * DS_DIM * 4u + d0 * 4u, DS_L1_HC4_STREAMS_ADDR,
                           hc_elems * 4u);
            uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
            for (uint32_t st = 0u; st < hc_strips; ++st) {
                const uint32_t gs = st0 + st;
                noc0_read_chunked(c.dram_noc0[gs & 7u], scr + DS_PF32_MVMUL_OUT_OFF + (gs >> 3) * strip_b,
                                  DS_L1_SCRATCH_ADDR + st * strip_b, strip_b, 0u, vc, rd_issued);
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
            }
            FENCE();

            const auto *ws = (const float *)DS_L1_HC4_STREAMS_ADDR;
            const auto *ks_sm = (const float *)DS_L1_SCRATCH_ADDR;
            auto *pack = (volatile uint32_t *)DS_L1_SCALAR_ADDR;
            for (uint32_t b = 0u; b < m_rows; ++b) {
                noc0_read_sync(c.dram_noc0[b & 7u],
                               scr + x_streams_off + (b >> 3) * kStreamRowBytes + s * DS_DIM * 2u + d0 * 2u,
                               DS_L1_HC4_STREAMS_ADDR + 0x2000u, sl_b);
                const auto *xs = (const uint16_t *)(DS_L1_HC4_STREAMS_ADDR + 0x2000u);
                float sq_x = 0.0f, sq_k = 0.0f, dot = 0.0f;
                for (uint32_t st = 0u; st < hc_strips; ++st) {
                    const float *kst = ks_sm + (st * m_rows + b) * 16u;
                    const uint32_t base = st << 4;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const float xv = ds_math::bf16_to_f32(xs[base + j]);
                        const float kv = kst[j];
                        sq_x += xv * xv;
                        sq_k += kv * kv;
                        dot += xv * ws[base + j] * kv;
                    }
                }
                pack[b] = ds_math::f2u(sq_x);
                pack[DS_PF32_MAX_ROWS + b] = ds_math::f2u(sq_k);
                pack[2u * DS_PF32_MAX_ROWS + b] = ds_math::f2u(dot);
            }
            FENCE();
            const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + 0x20000u + rank * kRedPackBytes;
            if (rank == 0u) {
                memcpy((void *)dst_lead, (const void *)DS_L1_SCALAR_ADDR, kRedPackBytes);
            } else {
                noc0_write_sync(c.lead_coord, dst_lead, DS_L1_SCALAR_ADDR, kRedPackBytes);
            }
        }
        sync_chip();

        if (rank == 0u) {
            constexpr float kInvSqrtDim = 0.013975424859373686f;
            auto *g_out = (volatile uint32_t *)DS_L1_SCALAR_ADDR;
            for (uint32_t b = 0u; b < m_rows; ++b) {
                float sq_x = 0.0f, sq_k = 0.0f, dot = 0.0f;
                for (uint32_t cr = 0u; cr < active_hc; ++cr) {
                    const auto *p = (const volatile uint32_t *)(DS_L1_SCRATCH_ADDR + 0x20000u + cr * kRedPackBytes);
                    sq_x += ds_math::u2f(p[b]);
                    sq_k += ds_math::u2f(p[DS_PF32_MAX_ROWS + b]);
                    dot += ds_math::u2f(p[2u * DS_PF32_MAX_ROWS + b]);
                }
                const float rstd_x = ds_math::fast_rsqrt(sq_x * (1.0f / float(DS_DIM)) + 1.0e-20f);
                const float rstd_k = ds_math::fast_rsqrt(sq_k * (1.0f / float(DS_DIM)) + 1.0e-20f);
                const float fit = dot * rstd_x * rstd_k * kInvSqrtDim;
                const float af = (fit >= 0.0f) ? fit : -fit;
                const float clamped = (af > 1.0e-6f) ? af : 1.0e-6f;
                const float sqf = ds_math::fast_sqrt(clamped);
                const float g = ds_math::fast_sigmoid((fit >= 0.0f) ? sqf : -sqf);
                gates[b][s] = g;
                g_out[b] = ds_math::f2u(g);
            }
            FENCE();
            noc0_mcast_all(DS_L1_SCALAR_ADDR, DS_L1_SCALAR_ADDR, m_rows * 4u, false);
        }
        sync_chip();
        if (rank != 0u) {
            const auto *g_ro = (const volatile uint32_t *)DS_L1_SCALAR_ADDR;
            for (uint32_t b = 0u; b < m_rows; ++b) {
                gates[b][s] = ds_math::u2f(g_ro[b]);
            }
        }
    }

    // Part 4 (value projection) -> parallel 80-core injection into DRAM x_streams!
    pf32_mvmul_core(ld.engram_wkv_addr + 4u * part_ch_stride, DS_DIM, 6144u, m_rows, DS_L1_X_ACT_ADDR,
                    scr + DS_PF32_MVMUL_OUT_OFF, rank, nc, true, dense_wfmt);
    sync_chip();

    if (rank < active_hc) {
        const uint32_t d0 = rank * hc_elems;
        const uint32_t st0 = d0 >> 4;
        const uint32_t sl_b = hc_elems * 2u;
        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
        for (uint32_t st = 0u; st < hc_strips; ++st) {
            const uint32_t gs = st0 + st;
            noc0_read_chunked(c.dram_noc0[gs & 7u], scr + DS_PF32_MVMUL_OUT_OFF + (gs >> 3) * strip_b,
                              DS_L1_SCRATCH_ADDR + st * strip_b, strip_b, 0u, vc, rd_issued);
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
        }
        FENCE();

        const auto *val_sm = (const float *)DS_L1_SCRATCH_ADDR;
        for (uint32_t b = 0u; b < m_rows; ++b) {
            const uint32_t ch = b & 7u;
            const uint32_t x_row_off = scr + x_streams_off + (b >> 3) * kStreamRowBytes + d0 * 2u;
            uint32_t rd2 = PHYS_RD32(kNoc0RdResp);
            for (uint32_t s = 0u; s < 4u; ++s) {
                noc0_read_chunked(c.dram_noc0[ch], x_row_off + s * DS_DIM * 2u, DS_L1_HC4_STREAMS_ADDR + s * 2048u,
                                  sl_b, 0u, vc, rd2);
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd2) < 0 || !noc_id_idle(kNoc0, 0u)) {
            }
            FENCE();

            for (uint32_t s = 0u; s < 4u; ++s) {
                auto *xs = (uint16_t *)(DS_L1_HC4_STREAMS_ADDR + s * 2048u);
                const float gs = gates[b][s];
                for (uint32_t st = 0u; st < hc_strips; ++st) {
                    const float *vst = val_sm + (st * m_rows + b) * 16u;
                    const uint32_t base = st << 4;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        xs[base + j] = ds_math::f32_to_bf16(ds_math::bf16_to_f32(xs[base + j]) + gs * vst[j]);
                    }
                }
            }
            FENCE();
            uint32_t wr_issued = PHYS_RD32(kNoc0WrAck);
            for (uint32_t s = 0u; s < 4u; ++s) {
                noc0_write_async(c.dram_noc0[ch], x_row_off + s * DS_DIM * 2u, DS_L1_HC4_STREAMS_ADDR + s * 2048u, sl_b,
                                 9u);
                ++wr_issued;
            }
            noc0_wait_wr_ack(wr_issued, 9u);
        }
    }
    sync_chip();
}

// Stage-11A / Stage-14A FPU Flash-MLA helpers (pf32_tile_k_strip_o2, pf32_tile_v_strip_o2,
// pf32_prep_q_b8_o2, pf32_attn_softmax_p_b8_o2, pf32_attn_unpack_o_row_o2) live in ds_verify_brisc.h.

struct alignas(16) Pf32AttnMeta {
    uint32_t pos_base;
    uint32_t m_rows;
    uint32_t layer_idx;
    uint32_t swa_ring_addr;
    uint32_t far_addr;
    uint32_t _pad[3];
    float sinks[DS_ATTN_HEADS_CHIP];
    uint32_t _pad_cs[8]; // pad offsetof(cs32) to 128 B (64B-aligned for GDDR6 NOC reads!)
    float cs32[DS_PF32_MAX_ROWS][64]; // 8,192 B
};
static_assert((offsetof(Pf32AttnMeta, cs32) % 64u) == 0u, "Pf32AttnMeta::cs32 must be 64B-aligned");
static_assert(sizeof(Pf32AttnMeta) <= 16384u, "Pf32AttnMeta fits in DS_L1_HC4_STREAMS_ADDR");

// Shared Causal MLA Attention Core (FPU Flash-MLA + Dual-RISC scalar fallback).
// Expects Pf32AttnMeta broadcast in DS_L1_HC4_STREAMS_ADDR, strip-major q_b at `qb_dram_base`,
// and writes [m_rows, 16, 512] BF16 attention outputs to `o_dram_base` (8-ch striped, stride 16,384 B).
[[gnu::noinline, gnu::optimize("Os")]] static void pf32_run_attn_core(uint32_t qb_dram_base, uint32_t o_dram_base,
                                                                      uint32_t m_rows, bool force_scalar_attn) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t t_ac0 = wall_clock();
    {
        const auto &meta = *(const Pf32AttnMeta *)DS_L1_HC4_STREAMS_ADDR;
        auto *qh = (float *)(DS_L1_X_ACT_ADDR + 0x0000u);
        auto *oh = (float *)(DS_L1_X_ACT_ADDR + 0x0800u);
        auto *o_stg = (uint16_t *)(DS_L1_X_ACT_ADDR + 0x1000u);
        auto *scores = (float *)(DS_L1_X_ACT_ADDR + 0x2000u);
        const uint32_t kv_local = DS_L1_X_ACT_ADDR + 0x4000u;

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
        const uint32_t vc = rank & 3u;
        {
            // Stage-19B: Parallel 120-core Dual-NOC KV DRAM Reads + Dual-NOC Gather to Core 0!
            uint32_t rd0 = PHYS_RD32(kNoc0RdResp);
            uint32_t rd1 = PHYS_RD32(kNoc1RdResp);
            for (uint32_t j = rank; j < n_kv_all; j += nc) {
                uint32_t ch, src_addr;
                if (j < n_swa_all) {
                    const uint32_t sl = (t_start_0 + j) % DS_SWA_RING;
                    ch = sl & 7u;
                    src_addr = meta.swa_ring_addr + (sl >> 3) * 1024u;
                } else {
                    const uint32_t fk = j - n_swa_all;
                    ch = fk & 7u;
                    src_addr = meta.far_addr + (fk >> 3) * 1024u;
                }
                const uint32_t dst_addr = kv_local + j * 1024u;
                if ((j & 1u) == 0u) {
                    noc0_read_chunked(c.dram_noc0[ch], src_addr, dst_addr, 1024u, 0u, vc, rd0);
                } else {
                    noc1_read_chunked(c.dram_noc1[ch], src_addr, dst_addr, 1024u, 0u, vc, rd1);
                }
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0) < 0 || !noc_id_idle(kNoc0, 0u) ||
                   (int32_t)(PHYS_RD32(kNoc1RdResp) - rd1) < 0 || !noc_id_idle(kNoc1, 0u)) {
            }
            FENCE();
            if (rank > 0u) {
                uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                uint32_t n0 = 0u, n1 = 0u;
                for (uint32_t j = rank; j < n_kv_all; j += nc) {
                    const uint32_t addr = kv_local + j * 1024u;
                    if ((j & 1u) == 0u) {
                        while ((int32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 6) {
                        }
                        noc0_write_async(c.lead_coord, addr, addr, 1024u, 9u, vc);
                        ++wr0;
                        ++n0;
                    } else {
                        while ((int32_t)(wr1 - PHYS_RD32(kNoc1WrAck)) >= 6) {
                        }
                        noc1_write_async(c.lead_noc1_coord, addr, addr, 1024u, 9u, vc);
                        ++wr1;
                        ++n1;
                    }
                }
                if (n0 > 0u) noc0_wait_wr_ack(wr0, 9u);
                if (n1 > 0u) noc1_wait_wr_ack(wr1, 9u);
            }
        }
        sync_chip();
        if (rank == 0u) {
            noc0_mcast_all(kv_local, kv_local, n_kv_all * 1024u, false);
        }
        sync_chip();

        const uint32_t strip_b = m_rows * 64u;
        if (!force_scalar_attn && m_rows >= 2u && n_kv_all >= 16u && n_kv_all <= 192u) {
            // Stage-11A + Stage-19B: Tensix FPU Flash-MLA (wfmt=2 BF16 Q@K^T + Masked Softmax + wfmt=3 BF16 P@V)!
            const uint32_t n_kv_pad = (n_kv_all + 63u) & ~63u; // 64, 128, or 192
            const uint32_t n_kv_strips = n_kv_pad >> 4;        // 4, 8, or 12 (multiple of 4)
            const uint32_t rg_fpu = (m_rows + 7u) >> 3;        // 1..4
            const uint32_t total_fpu_tasks = DS_ATTN_HEADS_CHIP * rg_fpu; // 16..64
            constexpr uint32_t kQTiledAddr = DS_L1_X_ACT_ADDR + 0x0000u;  // 8 KiB
            constexpr uint32_t kQhTmpAddr = DS_L1_X_ACT_ADDR + 0x2000u;   // 2 KiB
            constexpr uint32_t kPkRowAddr = DS_L1_X_ACT_ADDR + 0x3000u;   // 768 B
            constexpr uint32_t kPSavedAddr = DS_L1_X_ACT_ADDR + 0x34000u; // up to 8 * 3 KiB = 24 KiB

            // 6a. Parallel 4x-split K_tiled (n_kv_strips * 4 <= 48 cores x 4 KiB) -> DS_L1_MXFP4_EXP_ADDR & mcast!
            const uint32_t k_tasks = n_kv_strips << 2;
            {
                uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                uint32_t n0 = 0u, n1 = 0u;
                for (uint32_t task = rank; task < k_tasks; task += nc) {
                    const uint32_t st = task >> 2;
                    const uint32_t kt0 = (task & 3u) << 3;
                    const uint32_t dst_ch = DS_L1_MXFP4_EXP_ADDR + st * 16384u + kt0 * 512u;
                    pf32_tile_k_chunk_o2((const uint16_t *)kv_local, st, kt0, 8u, n_kv_all, (uint16_t *)dst_ch);
                    if (rank > 0u) {
                        if ((task & 1u) == 0u) {
                            while ((int32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 6) {
                            }
                            noc0_write_async(c.lead_coord, dst_ch, dst_ch, 4096u, 9u, task & 3u);
                            ++wr0;
                            ++n0;
                        } else {
                            while ((int32_t)(wr1 - PHYS_RD32(kNoc1WrAck)) >= 6) {
                            }
                            noc1_write_async(c.lead_noc1_coord, dst_ch, dst_ch, 4096u, 9u, task & 3u);
                            ++wr1;
                            ++n1;
                        }
                    }
                }
                if (n0 > 0u) noc0_wait_wr_ack(wr0, 9u);
                if (n1 > 0u) noc1_wait_wr_ack(wr1, 9u);
            }
            sync_chip();
            if (rank == 0u) {
                noc0_mcast_all(DS_L1_MXFP4_EXP_ADDR, DS_L1_MXFP4_EXP_ADDR, n_kv_strips * 16384u, false);
            }
            sync_chip();

            // 6b. Pass 1: Dual-NOC Q DRAM reads + Q @ K^T (Tensix FPU wfmt=2) + Masked Softmax -> P_tiled!
            uint32_t local_idx = 0u;
            for (uint32_t task = rank; task < total_fpu_tasks; task += nc, ++local_idx) {
                const uint32_t h = task & 15u;
                const uint32_t g = task >> 4;
                const uint32_t r0 = g * 8u;
                const uint32_t g_rows = ((m_rows - r0) > 8u) ? 8u : (m_rows - r0);
                const uint32_t q_blk_b = g_rows * 64u;

                const uint32_t st_base = h * 32u;
                uint32_t q_rd0 = PHYS_RD32(kNoc0RdResp);
                uint32_t q_rd1 = PHYS_RD32(kNoc1RdResp);
                for (uint32_t s = 0u; s < 32u; ++s) {
                    const uint32_t gs = st_base + s;
                    const uint32_t src_a = qb_dram_base + (gs >> 3) * strip_b + r0 * 64u;
                    const uint32_t dst_a = DS_L1_SCRATCH_ADDR + s * q_blk_b;
                    if ((s & 1u) == 0u) {
                        noc0_read_chunked(c.dram_noc0[gs & 7u], src_a, dst_a, q_blk_b, 0u, vc, q_rd0);
                    } else {
                        noc1_read_chunked(c.dram_noc1[gs & 7u], src_a, dst_a, q_blk_b, 0u, vc, q_rd1);
                    }
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - q_rd0) < 0 || !noc_id_idle(kNoc0, 0u) ||
                       (int32_t)(PHYS_RD32(kNoc1RdResp) - q_rd1) < 0 || !noc_id_idle(kNoc1, 0u)) {
                }
                FENCE();

                pf32_prep_q_b8_o2((const float *)DS_L1_SCRATCH_ADDR, g_rows, meta.cs32, r0, (float *)kQhTmpAddr,
                                  (uint16_t *)kQTiledAddr);

                setup_mvmul_cfg(2u, 8u);
                volatile DsBfp8MvmulDesc &md = mm_desc();
                md.num_strips = n_kv_strips;
                md.k_tiles = 32u;
                md.chunk_tiles = 16u;
                md.x_l1_addr = kQTiledAddr;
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

                const uint32_t p_dst = kPSavedAddr + local_idx * 3072u;
                pf32_attn_softmax_p_b8_o2((const float *)DS_L1_OUT_RING_ADDR, g_rows, r0, meta.pos_base,
                                          meta.layer_idx, t_start_0, n_swa_all, n_kv_strips, meta.sinks[h],
                                          (float *)kPkRowAddr, (uint16_t *)p_dst);
            }
            sync_chip();

            // 6c. Parallel 64-core V_tiled (32 D-strips x 2 halves) -> DS_L1_MXFP4_EXP_ADDR & mcast!
            const uint32_t v_strip_b = n_kv_strips * 512u;
            const uint32_t mid_kt = n_kv_strips >> 1;
            {
                uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                uint32_t n0 = 0u, n1 = 0u;
                for (uint32_t task = rank; task < 64u; task += nc) {
                    const uint32_t st = task >> 1;
                    const uint32_t kt0 = ((task & 1u) == 0u) ? 0u : mid_kt;
                    const uint32_t kt1 = ((task & 1u) == 0u) ? mid_kt : n_kv_strips;
                    const uint32_t dst_ch = DS_L1_MXFP4_EXP_ADDR + st * v_strip_b + kt0 * 512u;
                    pf32_tile_v_chunk_o2((const uint16_t *)kv_local, st, kt0, kt1, n_kv_all, (uint16_t *)dst_ch);
                    if (rank > 0u) {
                        const uint32_t len_b = (kt1 - kt0) * 512u;
                        if ((task & 1u) == 0u) {
                            while ((int32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 6) {
                            }
                            noc0_write_async(c.lead_coord, dst_ch, dst_ch, len_b, 9u, task & 3u);
                            ++wr0;
                            ++n0;
                        } else {
                            while ((int32_t)(wr1 - PHYS_RD32(kNoc1WrAck)) >= 6) {
                            }
                            noc1_write_async(c.lead_noc1_coord, dst_ch, dst_ch, len_b, 9u, task & 3u);
                            ++wr1;
                            ++n1;
                        }
                    }
                }
                if (n0 > 0u) noc0_wait_wr_ack(wr0, 9u);
                if (n1 > 0u) noc1_wait_wr_ack(wr1, 9u);
            }
            sync_chip();
            if (rank == 0u) {
                noc0_mcast_all(DS_L1_MXFP4_EXP_ADDR, DS_L1_MXFP4_EXP_ADDR, 32u * v_strip_b, false);
            }
            sync_chip();

            // 6d. Pass 2: P @ V (Tensix FPU wfmt=3) -> inverse RoPE -> BF16 -> Async Dual-NOC DRAM `o_dram_base`!
            local_idx = 0u;
            for (uint32_t task = rank; task < total_fpu_tasks; task += nc, ++local_idx) {
                const uint32_t h = task & 15u;
                const uint32_t g = task >> 4;
                const uint32_t r0 = g * 8u;
                const uint32_t g_rows = ((m_rows - r0) > 8u) ? 8u : (m_rows - r0);
                const uint32_t p_src = kPSavedAddr + local_idx * 3072u;

                setup_mvmul_cfg(3u, 8u);
                volatile DsBfp8MvmulDesc &md = mm_desc();
                md.num_strips = 32u;
                md.k_tiles = n_kv_strips;
                md.chunk_tiles = n_kv_strips;
                md.x_l1_addr = p_src;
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

                uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                uint32_t n0 = 0u, n1 = 0u;
                for (uint32_t i = 0u; i < g_rows; ++i) {
                    const uint32_t r = r0 + i;
                    const uint32_t o_buf = DS_L1_SCRATCH_ADDR + i * 1024u;
                    pf32_attn_unpack_o_row_o2((const float *)DS_L1_OUT_RING_ADDR, i, meta.cs32[r], (float *)kQhTmpAddr,
                                              (uint16_t *)o_buf);
                    FENCE();
                    const uint32_t dst_dram = o_dram_base + (r >> 3) * 16384u + h * 1024u;
                    if ((i & 1u) == 0u) {
                        noc0_write_async(c.dram_noc0[r & 7u], dst_dram, o_buf, 1024u, 9u, vc);
                        ++wr0;
                        ++n0;
                    } else {
                        noc1_write_async(c.dram_noc1[r & 7u], dst_dram, o_buf, 1024u, 9u, vc);
                        ++wr1;
                        ++n1;
                    }
                }
                if (n0 > 0u) noc0_wait_wr_ack(wr0, 9u);
                if (n1 > 0u) noc1_wait_wr_ack(wr1, 9u);
            }
            sync_chip();
        } else {
            const uint32_t total_q_tasks = m_rows * DS_ATTN_HEADS_CHIP;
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

                // Read head h's 32 strips for row r from `qb_dram_base` (pipelined across 8 DRAM chs!)
                const uint32_t st_base = h * 32u;
                uint32_t q_rd = PHYS_RD32(kNoc0RdResp);
                for (uint32_t s = 0u; s < 32u; ++s) {
                    const uint32_t gs = st_base + s;
                    noc0_read_chunked(c.dram_noc0[gs & 7u], qb_dram_base + (gs >> 3) * strip_b + r * 64u,
                                      DS_L1_X_ACT_ADDR + s * 64u, 64u, 0u, vc, q_rd);
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - q_rd) < 0 || !noc_id_idle(kNoc0, 0u)) {
                }
                FENCE();

                const auto *kv_swa_base = (const uint8_t *)(kv_local + (t_start - t_start_0) * 1024u);
                const auto *kv_far_base = (const uint8_t *)(kv_local + n_swa_all * 1024u);
                attn_head_compute_o2(qh, kv_swa_base, n_swa, kv_far_base, n_far, meta.sinks[h], meta.cs32[r], scores,
                                     oh, o_stg);
                FENCE();
                noc0_write_sync(c.dram_noc0[r & 7u], o_dram_base + (r >> 3) * 16384u + h * 1024u,
                                DS_L1_X_ACT_ADDR + 0x1000u, 1024u);
            }
            sync_chip();
        }
    }
    if (rank == 0u) {
        g_attn_core_cycles += uint64_t(wall_clock() - t_ac0);
    }
}

// ============================================================================
// Multi-Row Causal MLA Attention + Far-KV Compressors (m_rows = 1..32, row_groups = 1..4)
//   Outputs strip-major [320][m_rows][16] FP32 (post-ERISC1 AR) at DS_PF32_MVMUL_OUT_OFF.
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void pf32_run_layer_attn(
    uint32_t layer_idx, uint32_t pos_base, uint32_t m_rows, uint32_t hnorm_off = DS_PF32_HNORM_OFF,
    bool force_scalar_attn = false) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const volatile DsLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.scratch_dram_addr;
    const bool use_far_rope = (layer_idx >= 2u);
    const bool is_far_src = (ld.flags & DS_LAYER_FLAG_HAS_FAR_SRC) != 0u;
    const bool is_ratio2 = (ld.flags & DS_LAYER_FLAG_FAR_RATIO2) != 0u;

    // 1. Tile h_norm[0..m_rows-1] from hnorm_off -> DS_L1_X_ACT_ADDR (up to 320 KiB)
    pf32_tile_x_rg_from_dram(scr + hnorm_off, DS_DIM * 2u, 0u, m_rows, DS_DIM, DS_L1_X_ACT_ADDR);

    // 2. Optional Far-KV Compressor (layers 2, 8, 14, 20) in ONE pass for all m_rows <= 32!
    if (is_far_src) {
        constexpr uint32_t kCompMatCh = 4u * (DS_DIM / 16u) * 272u;
        pf32_mvmul_core(ld.far_proj_addr, DS_HEAD_DIM, DS_DIM, m_rows, DS_L1_X_ACT_ADDR, DS_L1_SCRATCH_ADDR, rank, nc,
                        false);
        sync_chip();
        if (is_ratio2) {
            pf32_mvmul_core(ld.far_proj_addr + kCompMatCh, DS_HEAD_DIM, DS_DIM, m_rows, DS_L1_X_ACT_ADDR,
                            DS_L1_SCRATCH_ADDR + 0x10000u, rank, nc, false);
            sync_chip();
            if (rank == 0u) {
                const uint32_t norm_dram = ld.far_proj_addr + 2u * kCompMatCh;
                noc0_read_sync(c.dram_noc0[0], norm_dram, DS_L1_SCRATCH_ADDR + 0x20000u, DS_HEAD_DIM * 4u);
                const auto *cnw = (const float *)(DS_L1_SCRATCH_ADDR + 0x20000u);
                const auto *kv_sm = (const float *)DS_L1_SCRATCH_ADDR;
                const auto *gt_sm = (const float *)(DS_L1_SCRATCH_ADDR + 0x10000u);

                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const uint32_t p = pos_base + r;
                    const uint32_t half_dram = far_kv_half_ring_addr(scr, layer_idx, p);
                    auto *kv_cur = (float *)(DS_L1_SCRATCH_ADDR + 0x22000u);
                    auto *gt_cur = (float *)(DS_L1_SCRATCH_ADDR + 0x22800u);
                    for (uint32_t st = 0u; st < (DS_HEAD_DIM >> 4); ++st) {
                        memcpy((void *)(kv_cur + st * 16u), (const void *)(kv_sm + (st * m_rows + r) * 16u), 64u);
                        memcpy((void *)(gt_cur + st * 16u), (const void *)(gt_sm + (st * m_rows + r) * 16u), 64u);
                    }
                    if ((p & 1u) == 0u) {
                        FENCE();
                        noc0_write_sync(c.dram_noc0[0], half_dram, DS_L1_SCRATCH_ADDR + 0x22000u, DS_HEAD_DIM * 8u);
                    } else {
                        noc0_read_sync(c.dram_noc0[0], half_dram, DS_L1_SCRATCH_ADDR + 0x24000u, DS_HEAD_DIM * 8u);
                        const auto *kv_prev = (const float *)(DS_L1_SCRATCH_ADDR + 0x24000u);
                        const auto *gt_prev = (const float *)(DS_L1_SCRATCH_ADDR + 0x24800u);
                        auto *pooled = (float *)(DS_L1_SCRATCH_ADDR + 0x26000u);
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
                        auto *stg = (uint16_t *)(DS_L1_SCRATCH_ADDR + 0x27000u);
                        for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                            stg[d] = ds_math::f32_to_bf16(pooled[d]);
                        }
                        FENCE();
                        const uint32_t fslot = p >> 1;
                        noc0_write_sync(c.dram_noc0[fslot & 7u], ld.far_kv_addr + (fslot >> 3) * 1024u,
                                        DS_L1_SCRATCH_ADDR + 0x27000u, 1024u);
                    }
                }
            }
            sync_chip();
        } else {
            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[0], ld.far_proj_addr + kCompMatCh, DS_L1_SCRATCH_ADDR + 0x20000u,
                               DS_HEAD_DIM * 4u);
                const auto *cnw = (const float *)(DS_L1_SCRATCH_ADDR + 0x20000u);
                const auto *kv_sm = (const float *)DS_L1_SCRATCH_ADDR;
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const uint32_t p = pos_base + r;
                    auto *lat = (float *)(DS_L1_SCRATCH_ADDR + 0x22000u);
                    float sq = 0.0f;
                    for (uint32_t st = 0u; st < (DS_HEAD_DIM >> 4); ++st) {
                        const float *ks = kv_sm + (st * m_rows + r) * 16u;
                        for (uint32_t j = 0u; j < 16u; ++j) {
                            const float v = ds_math::bf16_to_f32(ds_math::f32_to_bf16(ks[j]));
                            lat[st * 16u + j] = v;
                            sq += v * v;
                        }
                    }
                    const float inv_rms = ds_math::fast_rsqrt(sq * (1.0f / float(DS_HEAD_DIM)) + 1.0e-20f);
                    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                        lat[d] = lat[d] * inv_rms * cnw[d];
                    }
                    float fc[32], fs[32];
                    compute_rope_sincos(p, true, fc, fs);
                    apply_rope_64(lat + 448u, fc, fs, false);
                    auto *stg = (uint16_t *)(DS_L1_SCRATCH_ADDR + 0x24000u);
                    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                        stg[d] = ds_math::f32_to_bf16(lat[d]);
                    }
                    FENCE();
                    noc0_write_sync(c.dram_noc0[p & 7u], ld.far_kv_addr + (p >> 3) * 1024u,
                                    DS_L1_SCRATCH_ADDR + 0x24000u, 1024u);
                }
            }
            sync_chip();
        }
    }

    // 3. Fused wq_a (80 cores -> 160 KiB) + wkv (32 cores -> 64 KiB) in DS_L1_SCRATCH_ADDR (224 KiB <= 236 KiB!)
    if (nc >= 112u) {
        if (rank < 80u) {
            pf32_mvmul_core(ld.attn_wq_a_addr, 1280u, DS_DIM, m_rows, DS_L1_X_ACT_ADDR, DS_L1_SCRATCH_ADDR, rank, 80u,
                            false);
        } else if (rank < 112u) {
            pf32_mvmul_core(ld.attn_wkv_addr, DS_HEAD_DIM, DS_DIM, m_rows, DS_L1_X_ACT_ADDR,
                            DS_L1_SCRATCH_ADDR + 0x28000u, rank - 80u, 32u, false);
        }
        sync_chip();
    } else {
        pf32_mvmul_core(ld.attn_wq_a_addr, 1280u, DS_DIM, m_rows, DS_L1_X_ACT_ADDR, DS_L1_SCRATCH_ADDR, rank, nc,
                        false);
        sync_chip();
        pf32_mvmul_core(ld.attn_wkv_addr, DS_HEAD_DIM, DS_DIM, m_rows, DS_L1_X_ACT_ADDR,
                        DS_L1_SCRATCH_ADDR + 0x28000u, rank, nc, false);
        sync_chip();
    }

    // 4. Parallel m_rows-core q_norm -> DS_PF32_AUX_OFF + kv_norm + RoPE -> swa_ring!
    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], ld.attn_meta_addr, DS_L1_X_ACT_ADDR, 7424u);
        noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, 7424u, false);
        noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, m_rows * 1280u * 4u, false);
        noc0_mcast_all(DS_L1_SCRATCH_ADDR + 0x28000u, DS_L1_SCRATCH_ADDR + 0x28000u, m_rows * DS_HEAD_DIM * 4u, false);
    }
    sync_chip();

    {
        auto *meta = (Pf32AttnMeta *)DS_L1_HC4_STREAMS_ADDR;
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
            meta->_pad[0] = 0u;
            meta->_pad[1] = 0u;
            meta->_pad[2] = 0u;
            const auto *sinks_src = (const float *)(DS_L1_X_ACT_ADDR + (1280u + 512u) * 4u) + c.chip_rank * 16u;
            for (uint32_t h = 0u; h < DS_ATTN_HEADS_CHIP; ++h) {
                meta->sinks[h] = sinks_src[h];
            }
        }
        const auto *qn_w = (const float *)DS_L1_X_ACT_ADDR;
        const auto *kvn_w = (const float *)(DS_L1_X_ACT_ADDR + 1280u * 4u);
        for (uint32_t r = rank; r < m_rows; r += nc) {
            auto *qr_dst = (uint16_t *)(DS_L1_X_ACT_ADDR + 0x4000u);
            auto *kv_stg = (uint16_t *)(DS_L1_X_ACT_ADDR + 0x6000u);
            auto *kv_tmp = (float *)(DS_L1_X_ACT_ADDR + 0x7000u);
            float *cs_dst = meta->cs32[r];
            q_kv_norm_rope_row_o2((const float *)DS_L1_SCRATCH_ADDR, (const float *)(DS_L1_SCRATCH_ADDR + 0x28000u), r,
                                  m_rows, qn_w, kvn_w, pos_base + r, use_far_rope, kv_tmp, qr_dst, kv_stg, cs_dst);
            FENCE();
            const uint32_t slot = (pos_base + r) % DS_SWA_RING;
            uint32_t wr_issued = PHYS_RD32(kNoc0WrAck);
            noc0_write_async(c.dram_noc0[slot & 7u], ld.swa_ring_addr + (slot >> 3) * 1024u,
                             DS_L1_X_ACT_ADDR + 0x6000u, 1024u, 9u);
            ++wr_issued;
            noc0_write_async(c.dram_noc0[r & 7u], scr + DS_PF32_AUX_OFF + (r >> 3) * 16384u,
                             DS_L1_X_ACT_ADDR + 0x4000u, 1280u * 2u, 9u);
            ++wr_issued;
            if (rank > 0u) {
                const uint32_t cs_off = uint32_t((uintptr_t)cs_dst - DS_L1_HC4_STREAMS_ADDR);
                noc0_write_async(c.lead_coord, DS_L1_HC4_STREAMS_ADDR + cs_off, DS_L1_HC4_STREAMS_ADDR + cs_off, 256u,
                                 9u);
                ++wr_issued;
            }
            noc0_wait_wr_ack(wr_issued, 9u);
        }
    }
    sync_chip();
    if (rank == 0u) {
        noc0_mcast_all(DS_L1_HC4_STREAMS_ADDR, DS_L1_HC4_STREAMS_ADDR, sizeof(Pf32AttnMeta), false);
    }
    sync_chip();

    // 5. wq_b ([8192, 1280]/chip) for all m_rows <= 32 -> strip-major DRAM DS_PF32_MVMUL_OUT_OFF!
    const uint32_t dense_wfmt = (ld.flags & DS_LAYER_FLAG_BFP4_DENSE) ? 1u : 0u;
    const uint32_t dense_tile_b = (dense_wfmt == 1u) ? 144u : 272u;
    pf32_tile_x_rg_from_dram(scr + DS_PF32_AUX_OFF, 16384u, 0u, m_rows, 1280u, DS_L1_X_ACT_ADDR);
    pf32_mvmul_core(ld.attn_wq_b_addr, 8192u, 1280u, m_rows, DS_L1_X_ACT_ADDR, scr + DS_PF32_MVMUL_OUT_OFF, rank, nc,
                    true, dense_wfmt);
    sync_chip();

    // 6. Parallel Causal MLA Attention (shared FPU Flash-MLA + Dual-RISC scalar fallback)
    pf32_run_attn_core(scr + DS_PF32_MVMUL_OUT_OFF, scr + DS_PF32_O_ALL_OFF, m_rows, force_scalar_attn);

    // 7. Fused 120-core block-diagonal wo_a (grp0: 0x040000..0x080000, grp1: 0x080000..0x0C0000 -> 512 KiB exact!)
    const uint32_t rg = (m_rows <= 1u) ? 1u : ((m_rows + 7u) >> 3);
    const uint32_t grp1_x_off = (m_rows <= 1u) ? 8192u : (rg * 65536u);
    pf32_tile_x_rg_from_dram(scr + DS_PF32_O_ALL_OFF, 16384u, 0u, m_rows, 4096u, DS_L1_X_ACT_ADDR);
    pf32_tile_x_rg_from_dram(scr + DS_PF32_O_ALL_OFF, 16384u, 8192u, m_rows, 4096u, DS_L1_X_ACT_ADDR + grp1_x_off);

    const uint32_t wo_a_grp1_off = 8u * (256u * dense_tile_b);
    if (nc >= 120u) {
        if (rank < 60u) {
            pf32_mvmul_core(ld.attn_wo_a_addr, 1024u, 4096u, m_rows, DS_L1_X_ACT_ADDR, scr + DS_PF32_MVMUL_OUT_OFF,
                            rank, 60u, true, dense_wfmt);
        } else if (rank < 120u) {
            pf32_mvmul_core(ld.attn_wo_a_addr + wo_a_grp1_off, 1024u, 4096u, m_rows,
                            DS_L1_X_ACT_ADDR + grp1_x_off, scr + DS_PF32_MVMUL_OUT2_OFF, rank - 60u, 60u, true,
                            dense_wfmt);
        }
        sync_chip();
    } else {
        pf32_mvmul_core(ld.attn_wo_a_addr, 1024u, 4096u, m_rows, DS_L1_X_ACT_ADDR, scr + DS_PF32_MVMUL_OUT_OFF, rank,
                        nc, true, dense_wfmt);
        sync_chip();
        pf32_mvmul_core(ld.attn_wo_a_addr + wo_a_grp1_off, 1024u, 4096u, m_rows, DS_L1_X_ACT_ADDR + grp1_x_off,
                        scr + DS_PF32_MVMUL_OUT2_OFF, rank, nc, true, dense_wfmt);
        sync_chip();
    }

    // Parallel 32-core BF16 conversion of wo_a (each blk owns 2 consecutive strips = 32 BF16 = 64 B, 64B-aligned!)
    {
        const uint32_t strip_b = m_rows * 64u;
        const uint32_t vc = rank & 3u;
        for (uint32_t blk = rank; blk < 32u; blk += nc) {
            const uint32_t s0 = blk * 2u;
            const uint32_t s1 = s0 + 1u;
            uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
            noc0_read_chunked(c.dram_noc0[s0 & 7u], scr + DS_PF32_MVMUL_OUT_OFF + (s0 >> 3) * strip_b,
                              DS_L1_SCRATCH_ADDR + 0x0000u, strip_b, 0u, vc, rd_issued);
            noc0_read_chunked(c.dram_noc0[s1 & 7u], scr + DS_PF32_MVMUL_OUT_OFF + (s1 >> 3) * strip_b,
                              DS_L1_SCRATCH_ADDR + 0x1000u, strip_b, 0u, vc, rd_issued);
            noc0_read_chunked(c.dram_noc0[s0 & 7u], scr + DS_PF32_MVMUL_OUT2_OFF + (s0 >> 3) * strip_b,
                              DS_L1_SCRATCH_ADDR + 0x2000u, strip_b, 0u, vc, rd_issued);
            noc0_read_chunked(c.dram_noc0[s1 & 7u], scr + DS_PF32_MVMUL_OUT2_OFF + (s1 >> 3) * strip_b,
                              DS_L1_SCRATCH_ADDR + 0x3000u, strip_b, 0u, vc, rd_issued);
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
            }
            FENCE();

            const auto *g0_a = (const float *)(DS_L1_SCRATCH_ADDR + 0x0000u);
            const auto *g0_b = (const float *)(DS_L1_SCRATCH_ADDR + 0x1000u);
            const auto *g1_a = (const float *)(DS_L1_SCRATCH_ADDR + 0x2000u);
            const auto *g1_b = (const float *)(DS_L1_SCRATCH_ADDR + 0x3000u);
            uint32_t wr_issued = PHYS_RD32(kNoc0WrAck);
            for (uint32_t r = 0u; r < m_rows; ++r) {
                auto *d0 = (uint16_t *)(DS_L1_SCRATCH_ADDR + 0x4000u + r * 128u);
                auto *d1 = d0 + 32u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    d0[j] = ds_math::f32_to_bf16(g0_a[r * 16u + j]);
                    d0[16u + j] = ds_math::f32_to_bf16(g0_b[r * 16u + j]);
                    d1[j] = ds_math::f32_to_bf16(g1_a[r * 16u + j]);
                    d1[16u + j] = ds_math::f32_to_bf16(g1_b[r * 16u + j]);
                }
                FENCE();
                while ((int32_t)(wr_issued - PHYS_RD32(kNoc0WrAck)) >= 8) {
                }
                const uint32_t ch = r & 7u;
                const uint32_t row_off = scr + DS_PF32_AUX_OFF + (r >> 3) * 16384u + blk * 64u;
                noc0_write_async(c.dram_noc0[ch], row_off, DS_L1_SCRATCH_ADDR + 0x4000u + r * 128u, 64u, 9u);
                ++wr_issued;
                noc0_write_async(c.dram_noc0[ch], row_off + 2048u, DS_L1_SCRATCH_ADDR + 0x4000u + r * 128u + 64u, 64u,
                                 9u);
                ++wr_issued;
            }
            noc0_wait_wr_ack(wr_issued, 9u);
        }
    }
    sync_chip();

    // 8. wo_b ([5120, 2048] RowParallel) -> strip-major DRAM DS_PF32_MVMUL_OUT_OFF + 4-chip ERISC1 All-Reduce!
    pf32_tile_x_rg_from_dram(scr + DS_PF32_AUX_OFF, 16384u, 0u, m_rows, 2048u, DS_L1_X_ACT_ADDR);
    pf32_mvmul_core(ld.attn_wo_b_addr, DS_DIM, 2048u, m_rows, DS_L1_X_ACT_ADDR, scr + DS_PF32_MVMUL_OUT_OFF, rank, nc,
                    true, dense_wfmt);
    sync_chip();
    pf32_all_reduce_strip_dram(scr + DS_PF32_MVMUL_OUT_OFF, DS_DIM >> 4, m_rows);
}

// ============================================================================
// Stage-17A: Layer-Batched Load-Once Prefill Attention Overhaul (pf256)
//   Reuses dead Phase-B scratch DRAM (0x2600000..0x3600000 = 16 MiB/ch) during
//   Phase A2 so ALL 5 BFP8 attention matrices (far_proj, wq_a+wkv, wq_b, wo_a,
//   wo_b) are read ONCE from GDDR6 per layer across ALL total_rows <= 2048!
//   Outputs row-major [total_rows, 5120] FP32 (post-ERISC1 AR) at
//   kPf256AttnWoBOutOff (0x2800000), ready for pf256_apply_hc_post_all!
// ============================================================================
constexpr uint32_t kPf256AttnQrOff      = 0x2600000u; // striped ch=r&7, stride 2560 B (max 0.625 MiB/ch, ends 0x26A0000)
constexpr uint32_t kPf256AttnKvOff      = 0x26A0000u; // striped ch=r&7, stride 1024 B (max 0.250 MiB/ch, ends 0x26E0000)
constexpr uint32_t kPf256AttnCsOff      = 0x26E0000u; // ch0 linear r*256 B (max 0.500 MiB, ends 0x2760000)
constexpr uint32_t kPf256AttnQbOff      = 0x2780000u; // ch=gs&7, chunk stride 0x20000 B (max 8.0 MiB/ch, ends 0x2F80000)
constexpr uint32_t kPf256AttnOAllOff    = 0x2F80000u; // striped ch=r&7, stride 16384 B (max 4.0 MiB/ch, ends 0x3380000)
constexpr uint32_t kPf256AttnWoABf16Off = 0x2600000u; // reuses 0x2600000 after Stage 2: stride 4096 B (max 1.0 MiB/ch)
constexpr uint32_t kPf256AttnWoBOutOff  = 0x2800000u; // row-major FP32 [total_rows, 5120] (max 5.0 MiB/ch, ends 0x2D00000)

// Stage-21A: 64-Row Super-Chunked Causal MLA Attention Core for pf256.
//   Halves K/V DRAM reads, K_tiled/V_tiled packing, and 256 KiB mcasts per layer
//   while saturating all 120 cores on Q@K^T and P@V (128 tasks = 16 heads x 8 row-groups).
//   SWA-ring wrap-safe: reads historical tokens (t < pos_base) from swa_ring_addr and
//   current super-chunk tokens (t >= pos_base) directly from kPf256AttnKvOff BEFORE
//   committing the 64 KV rows into swa_ring_addr after the attention core returns!
struct alignas(16) Pf256AttnMeta64 {
    uint32_t pos_base;
    uint32_t m_rows;
    uint32_t layer_idx;
    uint32_t swa_ring_addr;
    uint32_t far_addr;
    uint32_t r0_global;
    uint32_t total_rows;
    uint32_t _pad;
    float sinks[DS_ATTN_HEADS_CHIP];
};
static_assert(sizeof(Pf256AttnMeta64) <= 16384u, "Pf256AttnMeta64 fits in DS_L1_HC4_STREAMS_ADDR");

constexpr uint32_t kPf256Attn64QTiledAddr = DS_L1_X_ACT_ADDR + 0x0000u;  // 0x040000..0x042000 (8 KiB)
constexpr uint32_t kPf256Attn64QhTmpAddr  = DS_L1_X_ACT_ADDR + 0x2000u;  // 0x042000..0x042800 (2 KiB)
constexpr uint32_t kPf256Attn64PkRowAddr  = DS_L1_X_ACT_ADDR + 0x3000u;  // 0x043000..0x043400 (1 KiB = 256 f32)
constexpr uint32_t kPf256Attn64KvLocal    = DS_L1_X_ACT_ADDR + 0x4000u;  // 0x044000..0x084000 (256 KiB = 256 KV rows)
constexpr uint32_t kPf256Attn64PSavedAddr = DS_L1_X_ACT_ADDR + 0x44000u; // 0x084000..0x094000 (64 KiB = 16 x 4 KiB)
constexpr uint32_t kPf256Attn64Cs64Addr   = DS_L1_X_ACT_ADDR + 0x54000u; // 0x094000..0x098000 (16 KiB = 64 x 256 B)
constexpr uint32_t kPf256Attn64WTiledBase = DS_L1_MXFP4_RING_ADDR;       // 0x0C0000..0x10C000 (304 KiB >= 256 KiB)
static_assert((kPf256Attn64Cs64Addr % 64u) == 0u, "kPf256Attn64Cs64Addr must be 64B-aligned");
static_assert(kPf256Attn64Cs64Addr + 16384u <= DS_L1_MXFP4_RING_ADDR, "Stage-21A cs64 must not overlap WTiledBase");
static_assert(kPf256Attn64WTiledBase + 262144u <= DS_L1_OUT_RING_ADDR, "Stage-21A 256 KiB K/V tiled must fit");

[[gnu::noinline, gnu::optimize("Os")]] static void pf256_run_attn_core_64(uint32_t qb_all_dram, uint32_t kv_all_dram,
                                                                          uint32_t o_dram_base, uint32_t m_rows,
                                                                          bool force_scalar_attn) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t t_ac0 = wall_clock();
    {
        const auto &meta = *(const Pf256AttnMeta64 *)DS_L1_HC4_STREAMS_ADDR;
        const auto *cs64 = (const float (*)[64])kPf256Attn64Cs64Addr;
        const uint32_t kv_local = kPf256Attn64KvLocal;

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
        const uint32_t vc = rank & 3u;
        {
            // Parallel 120-core Dual-NOC KV DRAM Reads (wrap-safe) + Dual-NOC Gather to Core 0!
            uint32_t rd0 = PHYS_RD32(kNoc0RdResp);
            uint32_t rd1 = PHYS_RD32(kNoc1RdResp);
            for (uint32_t j = rank; j < n_kv_all; j += nc) {
                uint32_t ch, src_addr;
                if (j < n_swa_all) {
                    const uint32_t t = t_start_0 + j;
                    if (t < meta.pos_base) {
                        const uint32_t sl = t % DS_SWA_RING;
                        ch = sl & 7u;
                        src_addr = meta.swa_ring_addr + (sl >> 3) * 1024u;
                    } else {
                        const uint32_t gr = meta.r0_global + (t - meta.pos_base);
                        ch = gr & 7u;
                        src_addr = kv_all_dram + (gr >> 3) * 1024u;
                    }
                } else {
                    const uint32_t fk = j - n_swa_all;
                    ch = fk & 7u;
                    src_addr = meta.far_addr + (fk >> 3) * 1024u;
                }
                const uint32_t dst_addr = kv_local + j * 1024u;
                if ((j & 1u) == 0u) {
                    noc0_read_chunked(c.dram_noc0[ch], src_addr, dst_addr, 1024u, 0u, vc, rd0);
                } else {
                    noc1_read_chunked(c.dram_noc1[ch], src_addr, dst_addr, 1024u, 0u, vc, rd1);
                }
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0) < 0 || !noc_id_idle(kNoc0, 0u) ||
                   (int32_t)(PHYS_RD32(kNoc1RdResp) - rd1) < 0 || !noc_id_idle(kNoc1, 0u)) {
            }
            FENCE();
            if (rank > 0u) {
                uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                uint32_t n0 = 0u, n1 = 0u;
                for (uint32_t j = rank; j < n_kv_all; j += nc) {
                    const uint32_t addr = kv_local + j * 1024u;
                    if ((j & 1u) == 0u) {
                        while ((int32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 6) {
                        }
                        noc0_write_async(c.lead_coord, addr, addr, 1024u, 9u, vc);
                        ++wr0;
                        ++n0;
                    } else {
                        while ((int32_t)(wr1 - PHYS_RD32(kNoc1WrAck)) >= 6) {
                        }
                        noc1_write_async(c.lead_noc1_coord, addr, addr, 1024u, 9u, vc);
                        ++wr1;
                        ++n1;
                    }
                }
                if (n0 > 0u) noc0_wait_wr_ack(wr0, 9u);
                if (n1 > 0u) noc1_wait_wr_ack(wr1, 9u);
            }
        }
        sync_chip();
        if (rank == 0u) {
            noc0_mcast_all(kv_local, kv_local, n_kv_all * 1024u, false);
        }
        sync_chip();

        if (!force_scalar_attn && m_rows >= 2u && n_kv_all >= 16u && n_kv_all <= 256u) {
            const uint32_t n_kv_pad = (n_kv_all + 63u) & ~63u; // 64, 128, 192, or 256
            const uint32_t n_kv_strips = n_kv_pad >> 4;        // 4, 8, 12, or 16 (multiple of 4)
            const uint32_t rg_fpu = (m_rows + 7u) >> 3;        // 1..8
            const uint32_t total_fpu_tasks = DS_ATTN_HEADS_CHIP * rg_fpu; // 16..128
            constexpr uint32_t kPSavedStride = 4096u; // 16 strips x 256 B (16 x 4 KiB = 64 KiB for 8-core sim)

            // 6a. Parallel 4x-split K_tiled (n_kv_strips * 4 <= 64 cores x 4 KiB) -> kPf256Attn64WTiledBase & mcast!
            const uint32_t k_tasks = n_kv_strips << 2;
            {
                uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                uint32_t n0 = 0u, n1 = 0u;
                for (uint32_t task = rank; task < k_tasks; task += nc) {
                    const uint32_t st = task >> 2;
                    const uint32_t kt0 = (task & 3u) << 3;
                    const uint32_t dst_ch = kPf256Attn64WTiledBase + st * 16384u + kt0 * 512u;
                    pf32_tile_k_chunk_o2((const uint16_t *)kv_local, st, kt0, 8u, n_kv_all, (uint16_t *)dst_ch);
                    if (rank > 0u) {
                        if ((task & 1u) == 0u) {
                            while ((int32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 6) {
                            }
                            noc0_write_async(c.lead_coord, dst_ch, dst_ch, 4096u, 9u, task & 3u);
                            ++wr0;
                            ++n0;
                        } else {
                            while ((int32_t)(wr1 - PHYS_RD32(kNoc1WrAck)) >= 6) {
                            }
                            noc1_write_async(c.lead_noc1_coord, dst_ch, dst_ch, 4096u, 9u, task & 3u);
                            ++wr1;
                            ++n1;
                        }
                    }
                }
                if (n0 > 0u) noc0_wait_wr_ack(wr0, 9u);
                if (n1 > 0u) noc1_wait_wr_ack(wr1, 9u);
            }
            sync_chip();
            if (rank == 0u) {
                noc0_mcast_all(kPf256Attn64WTiledBase, kPf256Attn64WTiledBase, n_kv_strips * 16384u, false);
            }
            sync_chip();

            // 6b. Pass 1: Dual-NOC Q DRAM reads (any 8-row-aligned r0_global) + Q@K^T (wfmt=2) + Softmax -> P_tiled!
            uint32_t local_idx = 0u;
            for (uint32_t task = rank; task < total_fpu_tasks; task += nc, ++local_idx) {
                const uint32_t h = task & 15u;
                const uint32_t g = task >> 4;
                const uint32_t r0 = g * 8u;
                const uint32_t gr0 = meta.r0_global + r0;
                const uint32_t g_rows = ((m_rows - r0) > 8u) ? 8u : (m_rows - r0);
                const uint32_t q_blk_b = g_rows * 64u;
                const uint32_t qb_ch = gr0 >> 5;
                const uint32_t qb_base = qb_all_dram + qb_ch * 0x20000u;
                const uint32_t ch_r0 = qb_ch << 5;
                const uint32_t sub_rows = ((meta.total_rows - ch_r0) > 32u) ? 32u : (meta.total_rows - ch_r0);
                const uint32_t sub_strip_b = sub_rows * 64u;
                const uint32_t sub_r0 = gr0 & 31u;

                const uint32_t st_base = h * 32u;
                uint32_t q_rd0 = PHYS_RD32(kNoc0RdResp);
                uint32_t q_rd1 = PHYS_RD32(kNoc1RdResp);
                for (uint32_t s = 0u; s < 32u; ++s) {
                    const uint32_t gs = st_base + s;
                    const uint32_t src_a = qb_base + (gs >> 3) * sub_strip_b + sub_r0 * 64u;
                    const uint32_t dst_a = DS_L1_SCRATCH_ADDR + s * q_blk_b;
                    if ((s & 1u) == 0u) {
                        noc0_read_chunked(c.dram_noc0[gs & 7u], src_a, dst_a, q_blk_b, 0u, vc, q_rd0);
                    } else {
                        noc1_read_chunked(c.dram_noc1[gs & 7u], src_a, dst_a, q_blk_b, 0u, vc, q_rd1);
                    }
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - q_rd0) < 0 || !noc_id_idle(kNoc0, 0u) ||
                       (int32_t)(PHYS_RD32(kNoc1RdResp) - q_rd1) < 0 || !noc_id_idle(kNoc1, 0u)) {
                }
                FENCE();

                pf32_prep_q_b8_o2((const float *)DS_L1_SCRATCH_ADDR, g_rows, cs64, r0, (float *)kPf256Attn64QhTmpAddr,
                                  (uint16_t *)kPf256Attn64QTiledAddr);

                setup_mvmul_cfg(2u, 8u);
                volatile DsBfp8MvmulDesc &md = mm_desc();
                md.num_strips = n_kv_strips;
                md.k_tiles = 32u;
                md.chunk_tiles = 16u;
                md.x_l1_addr = kPf256Attn64QTiledAddr;
                md.w_ring_base = kPf256Attn64WTiledBase;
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

                const uint32_t p_dst = kPf256Attn64PSavedAddr + local_idx * kPSavedStride;
                pf32_attn_softmax_p_b8_o2((const float *)DS_L1_OUT_RING_ADDR, g_rows, r0, meta.pos_base,
                                          meta.layer_idx, t_start_0, n_swa_all, n_kv_strips, meta.sinks[h],
                                          (float *)kPf256Attn64PkRowAddr, (uint16_t *)p_dst);
            }
            sync_chip();

            // 6c. Parallel 64-core V_tiled (32 D-strips x 2 halves) -> kPf256Attn64WTiledBase & mcast!
            const uint32_t v_strip_b = n_kv_strips * 512u;
            const uint32_t mid_kt = n_kv_strips >> 1;
            {
                uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                uint32_t n0 = 0u, n1 = 0u;
                for (uint32_t task = rank; task < 64u; task += nc) {
                    const uint32_t st = task >> 1;
                    const uint32_t kt0 = ((task & 1u) == 0u) ? 0u : mid_kt;
                    const uint32_t kt1 = ((task & 1u) == 0u) ? mid_kt : n_kv_strips;
                    const uint32_t dst_ch = kPf256Attn64WTiledBase + st * v_strip_b + kt0 * 512u;
                    pf32_tile_v_chunk_o2((const uint16_t *)kv_local, st, kt0, kt1, n_kv_all, (uint16_t *)dst_ch);
                    if (rank > 0u) {
                        const uint32_t len_b = (kt1 - kt0) * 512u;
                        if ((task & 1u) == 0u) {
                            while ((int32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 6) {
                            }
                            noc0_write_async(c.lead_coord, dst_ch, dst_ch, len_b, 9u, task & 3u);
                            ++wr0;
                            ++n0;
                        } else {
                            while ((int32_t)(wr1 - PHYS_RD32(kNoc1WrAck)) >= 6) {
                            }
                            noc1_write_async(c.lead_noc1_coord, dst_ch, dst_ch, len_b, 9u, task & 3u);
                            ++wr1;
                            ++n1;
                        }
                    }
                }
                if (n0 > 0u) noc0_wait_wr_ack(wr0, 9u);
                if (n1 > 0u) noc1_wait_wr_ack(wr1, 9u);
            }
            sync_chip();
            if (rank == 0u) {
                noc0_mcast_all(kPf256Attn64WTiledBase, kPf256Attn64WTiledBase, 32u * v_strip_b, false);
            }
            sync_chip();

            // 6d. Pass 2: P @ V (Tensix FPU wfmt=3) -> inverse RoPE -> BF16 -> Async Dual-NOC DRAM `o_dram_base`!
            local_idx = 0u;
            for (uint32_t task = rank; task < total_fpu_tasks; task += nc, ++local_idx) {
                const uint32_t h = task & 15u;
                const uint32_t g = task >> 4;
                const uint32_t r0 = g * 8u;
                const uint32_t g_rows = ((m_rows - r0) > 8u) ? 8u : (m_rows - r0);
                const uint32_t p_src = kPf256Attn64PSavedAddr + local_idx * kPSavedStride;

                setup_mvmul_cfg(3u, 8u);
                volatile DsBfp8MvmulDesc &md = mm_desc();
                md.num_strips = 32u;
                md.k_tiles = n_kv_strips;
                md.chunk_tiles = n_kv_strips;
                md.x_l1_addr = p_src;
                md.w_ring_base = kPf256Attn64WTiledBase;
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

                uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                uint32_t n0 = 0u, n1 = 0u;
                for (uint32_t i = 0u; i < g_rows; ++i) {
                    const uint32_t r = r0 + i;
                    const uint32_t o_buf = DS_L1_SCRATCH_ADDR + i * 1024u;
                    pf32_attn_unpack_o_row_o2((const float *)DS_L1_OUT_RING_ADDR, i, cs64[r],
                                              (float *)kPf256Attn64QhTmpAddr, (uint16_t *)o_buf);
                    FENCE();
                    const uint32_t dst_dram = o_dram_base + (r >> 3) * 16384u + h * 1024u;
                    if ((i & 1u) == 0u) {
                        noc0_write_async(c.dram_noc0[r & 7u], dst_dram, o_buf, 1024u, 9u, vc);
                        ++wr0;
                        ++n0;
                    } else {
                        noc1_write_async(c.dram_noc1[r & 7u], dst_dram, o_buf, 1024u, 9u, vc);
                        ++wr1;
                        ++n1;
                    }
                }
                if (n0 > 0u) noc0_wait_wr_ack(wr0, 9u);
                if (n1 > 0u) noc1_wait_wr_ack(wr1, 9u);
            }
            sync_chip();
        } else {
            auto *qh = (float *)(DS_L1_X_ACT_ADDR + 0x0000u);
            auto *oh = (float *)(DS_L1_X_ACT_ADDR + 0x0800u);
            auto *o_stg = (uint16_t *)(DS_L1_X_ACT_ADDR + 0x1000u);
            auto *scores = (float *)(DS_L1_X_ACT_ADDR + 0x2000u);
            const uint32_t total_q_tasks = m_rows * DS_ATTN_HEADS_CHIP;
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

                const uint32_t gr = meta.r0_global + r;
                const uint32_t qb_ch = gr >> 5;
                const uint32_t qb_base = qb_all_dram + qb_ch * 0x20000u;
                const uint32_t ch_r0 = qb_ch << 5;
                const uint32_t sub_rows = ((meta.total_rows - ch_r0) > 32u) ? 32u : (meta.total_rows - ch_r0);
                const uint32_t sub_strip_b = sub_rows * 64u;
                const uint32_t sub_r = gr & 31u;

                const uint32_t st_base = h * 32u;
                uint32_t q_rd = PHYS_RD32(kNoc0RdResp);
                for (uint32_t s = 0u; s < 32u; ++s) {
                    const uint32_t gs = st_base + s;
                    noc0_read_chunked(c.dram_noc0[gs & 7u], qb_base + (gs >> 3) * sub_strip_b + sub_r * 64u,
                                      DS_L1_X_ACT_ADDR + s * 64u, 64u, 0u, vc, q_rd);
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - q_rd) < 0 || !noc_id_idle(kNoc0, 0u)) {
                }
                FENCE();

                const auto *kv_swa_base = (const uint8_t *)(kv_local + (t_start - t_start_0) * 1024u);
                const auto *kv_far_base = (const uint8_t *)(kv_local + n_swa_all * 1024u);
                attn_head_compute_o2(qh, kv_swa_base, n_swa, kv_far_base, n_far, meta.sinks[h], cs64[r], scores, oh,
                                     o_stg);
                FENCE();
                noc0_write_sync(c.dram_noc0[r & 7u], o_dram_base + (r >> 3) * 16384u + h * 1024u,
                                DS_L1_X_ACT_ADDR + 0x1000u, 1024u);
            }
            sync_chip();
        }
    }
    if (rank == 0u) {
        g_attn_core_cycles += uint64_t(wall_clock() - t_ac0);
    }
}

// Stage-19B: Compact L1 transpose [n_sub, lr_cnt, 64 B] (1 KiB stride/sub) -> [lr_cnt, n_sub * 64 B]
// Used for coalescing wo_a (n_sub=8 -> 512 B/row) and wo_b (n_sub=16 -> 1,024 B/row) before DRAM writes!
[[gnu::noinline, gnu::optimize("O2")]] static void pf256_transpose_coalesce_64b_o2(uint32_t *dst,
                                                                                   const uint32_t *src_base,
                                                                                   uint32_t n_sub, uint32_t lr_cnt) {
    const uint32_t row_words = n_sub * 16u;
    for (uint32_t i = 0u; i < lr_cnt; ++i) {
        uint32_t *d_row = dst + i * row_words;
        for (uint32_t sub = 0u; sub < n_sub; ++sub) {
            const uint32_t *s_ptr = src_base + sub * 256u + i * 16u;
            uint32_t *d_ptr = d_row + sub * 16u;
            for (uint32_t w = 0u; w < 16u; ++w) {
                d_ptr[w] = s_ptr[w];
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void pf256_far_ratio2_pool_write(const float *kv_prev,
                                                                               const float *gt_prev,
                                                                               const float *kv_cur,
                                                                               const float *gt_cur, const float *cnw,
                                                                               uint32_t p_odd, uint32_t far_kv_addr,
                                                                               bool use_noc1) {
    const volatile DsDecodeConfig &c = cfg_ro();
    auto *pooled = (float *)(DS_L1_SCRATCH_ADDR + 0x26000u);
    float sq = 0.0f;
    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
        const float sh = ds_math::fast_sigmoid(gt_prev[d] - gt_cur[d]);
        const float v = ds_math::bf16_to_f32(ds_math::f32_to_bf16(kv_cur[d] + sh * (kv_prev[d] - kv_cur[d])));
        pooled[d] = v;
        sq += v * v;
    }
    const float inv_rms = ds_math::fast_rsqrt(sq * (1.0f / float(DS_HEAD_DIM)) + 1.0e-20f);
    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
        pooled[d] = pooled[d] * inv_rms * cnw[d];
    }
    float fc[32], fs[32];
    compute_rope_sincos(p_odd - 1u, true, fc, fs);
    apply_rope_64(pooled + 448u, fc, fs, false);
    auto *stg = (uint16_t *)(DS_L1_SCRATCH_ADDR + 0x27000u);
    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
        stg[d] = ds_math::f32_to_bf16(pooled[d]);
    }
    FENCE();
    const uint32_t fslot = p_odd >> 1;
    if (use_noc1) {
        noc1_write_sync(c.dram_noc1[fslot & 7u], far_kv_addr + (fslot >> 3) * 1024u, DS_L1_SCRATCH_ADDR + 0x27000u,
                        1024u, c.core_rank & 3u);
    } else {
        noc0_write_sync(c.dram_noc0[fslot & 7u], far_kv_addr + (fslot >> 3) * 1024u, DS_L1_SCRATCH_ADDR + 0x27000u,
                        1024u);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void pf256_run_layer_attn_all(uint32_t layer_idx, uint32_t pos_base,
                                                                            uint32_t total_rows,
                                                                            bool force_scalar_attn) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const volatile DsLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.scratch_dram_addr;
    const uint32_t n_chunks = (total_rows + 31u) >> 5;
    const uint32_t vc = rank & 3u;
    const bool use_far_rope = (layer_idx >= 2u);
    const bool is_far_src = (ld.flags & DS_LAYER_FLAG_HAS_FAR_SRC) != 0u;
    const bool is_ratio2 = (ld.flags & DS_LAYER_FLAG_FAR_RATIO2) != 0u;

    // ------------------------------------------------------------------------
    // Stage 0+1: Parallel Far-KV Compressor (optional) + Fused Load-Once wq_a(80c)+wkv(32c)
    //            + q_kv_norm_rope across ALL n_chunks!
    // ------------------------------------------------------------------------
    const uint32_t t_qa0 = wall_clock();
    if (is_far_src) {
        constexpr uint32_t kCompMatCh = 4u * (DS_DIM / 16u) * 272u;
        constexpr uint32_t kStripB5120 = 320u * 272u; // 87,040 B
        const uint32_t far_tasks = is_ratio2 ? 64u : 32u;
        const bool preload_far = (nc >= far_tasks);
        if (preload_far) {
            if (rank < far_tasks) {
                const bool is_gt = (rank >= 32u);
                const uint32_t s = is_gt ? (rank - 32u) : rank;
                const uint32_t w_base = is_gt ? (ld.far_proj_addr + kCompMatCh) : ld.far_proj_addr;
                if ((rank & 1u) == 0u) {
                    uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
                    noc0_read_chunked(c.dram_noc0[s & 7u], w_base + (s >> 3) * kStripB5120, DS_L1_MXFP4_EXP_ADDR,
                                      kStripB5120, 0u, vc, rd_i);
                    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 0u)) {
                    }
                } else {
                    uint32_t rd_i = PHYS_RD32(kNoc1RdResp);
                    noc1_read_chunked(c.dram_noc1[s & 7u], w_base + (s >> 3) * kStripB5120, DS_L1_MXFP4_EXP_ADDR,
                                      kStripB5120, 0u, vc, rd_i);
                    while ((int32_t)(PHYS_RD32(kNoc1RdResp) - rd_i) < 0 || !noc_id_idle(kNoc1, 0u)) {
                    }
                }
                FENCE();
            }
        }
        if (rank == 0u) {
            const uint32_t norm_dram = ld.far_proj_addr + (is_ratio2 ? 2u : 1u) * kCompMatCh;
            noc0_read_sync(c.dram_noc0[0], norm_dram, DS_L1_HC4_STREAMS_ADDR, DS_HEAD_DIM * 4u);
            noc0_mcast_all(DS_L1_HC4_STREAMS_ADDR, DS_L1_HC4_STREAMS_ADDR, DS_HEAD_DIM * 4u, false);
        }
        sync_chip();

        for (uint32_t ch_idx = 0u; ch_idx < n_chunks; ++ch_idx) {
            const uint32_t r0 = ch_idx << 5;
            const uint32_t cm = ((total_rows - r0) > 32u) ? 32u : (total_rows - r0);
            const uint32_t ch_hn_off = DS_PF256_HNORM_OFF + ch_idx * 4u * (DS_DIM * 2u);
            pf32_tile_x_rg_from_dram(scr + ch_hn_off, DS_DIM * 2u, 0u, cm, DS_DIM, DS_L1_X_ACT_ADDR);

            if (preload_far) {
                if (rank < far_tasks) {
                    const uint32_t rg = (cm <= 1u) ? 1u : ((cm + 7u) >> 3);
                    const uint32_t x_grp_b = (cm <= 1u) ? 0u : (320u * 256u);
                    const uint32_t strip_out_b = cm * 64u;
                    setup_mvmul_cfg(0u, cm);
                    volatile DsBfp8MvmulDesc &md = mm_desc();
                    md.num_strips = 1u;
                    md.k_tiles = 320u;
                    md.chunk_tiles = 128u;
                    md.x_l1_addr = DS_L1_X_ACT_ADDR;
                    md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
                    md.w_ring_stride = kStripB5120;
                    md.w_ring_mask = 0xFFFFFFFFu;
                    md.out_ring_base = DS_L1_OUT_RING_ADDR;
                    md.out_ring_stride = 4096u;
                    md.preloaded_w = 1u;
                    md.m_rows = cm;
                    md.wfmt = 0u;
                    md.row_groups = rg;
                    md.x_grp_bytes = x_grp_b;
                    FENCE();
                    run_workers(DS_WCMD_BFP8_MVMUL);

                    const uint32_t dst_lead =
                        (rank < 32u) ? (DS_L1_SCRATCH_ADDR + rank * strip_out_b)
                                     : (DS_L1_SCRATCH_ADDR + 0x10000u + (rank - 32u) * strip_out_b);
                    if (rank == 0u) {
                        memcpy((void *)dst_lead, (const void *)DS_L1_OUT_RING_ADDR, strip_out_b);
                    } else if ((rank & 1u) == 0u) {
                        noc0_write_sync(c.lead_coord, dst_lead, DS_L1_OUT_RING_ADDR, strip_out_b);
                    } else {
                        noc1_write_sync(c.lead_noc1_coord, dst_lead, DS_L1_OUT_RING_ADDR, strip_out_b, vc);
                    }
                }
                sync_chip();
            } else {
                pf32_mvmul_core(ld.far_proj_addr, DS_HEAD_DIM, DS_DIM, cm, DS_L1_X_ACT_ADDR, DS_L1_SCRATCH_ADDR, rank,
                                nc, false);
                sync_chip();
                if (is_ratio2) {
                    pf32_mvmul_core(ld.far_proj_addr + kCompMatCh, DS_HEAD_DIM, DS_DIM, cm, DS_L1_X_ACT_ADDR,
                                    DS_L1_SCRATCH_ADDR + 0x10000u, rank, nc, false);
                    sync_chip();
                }
            }

            // Stage-19B: Broadcast kv_sm (+ gt_sm) and run far_proj post-processing in parallel across 16..32 cores!
            if (rank == 0u) {
                noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, cm * DS_HEAD_DIM * 4u, false);
                if (is_ratio2) {
                    noc0_mcast_all(DS_L1_SCRATCH_ADDR + 0x10000u, DS_L1_SCRATCH_ADDR + 0x10000u, cm * DS_HEAD_DIM * 4u,
                                   false);
                }
            }
            sync_chip();

            const auto *cnw = (const float *)DS_L1_HC4_STREAMS_ADDR;
            const auto *kv_sm = (const float *)DS_L1_SCRATCH_ADDR;
            if (is_ratio2) {
                const auto *gt_sm = (const float *)(DS_L1_SCRATCH_ADDR + 0x10000u);
                const uint32_t p0 = pos_base + r0;
                const uint32_t pair_start = p0 & 1u;
                const uint32_t n_pairs = (cm > pair_start) ? ((cm - pair_start) >> 1) : 0u;
                auto *kv_cur = (float *)(DS_L1_SCRATCH_ADDR + 0x22000u);
                auto *gt_cur = (float *)(DS_L1_SCRATCH_ADDR + 0x22800u);
                auto *kv_prev = (float *)(DS_L1_SCRATCH_ADDR + 0x24000u);
                auto *gt_prev = (float *)(DS_L1_SCRATCH_ADDR + 0x24800u);

                if (rank == 0u) {
                    if (pair_start != 0u) {
                        for (uint32_t st = 0u; st < (DS_HEAD_DIM >> 4); ++st) {
                            memcpy((void *)(kv_cur + st * 16u), (const void *)(kv_sm + (st * cm) * 16u), 64u);
                            memcpy((void *)(gt_cur + st * 16u), (const void *)(gt_sm + (st * cm) * 16u), 64u);
                        }
                        noc0_read_sync(c.dram_noc0[0], far_kv_half_ring_addr(scr, layer_idx, p0),
                                       DS_L1_SCRATCH_ADDR + 0x24000u, DS_HEAD_DIM * 8u);
                        pf256_far_ratio2_pool_write(kv_prev, gt_prev, kv_cur, gt_cur, cnw, p0, ld.far_kv_addr, false);
                    }
                    if (pair_start + n_pairs * 2u < cm) {
                        const uint32_t r_last = cm - 1u;
                        for (uint32_t st = 0u; st < (DS_HEAD_DIM >> 4); ++st) {
                            memcpy((void *)(kv_cur + st * 16u), (const void *)(kv_sm + (st * cm + r_last) * 16u), 64u);
                            memcpy((void *)(gt_cur + st * 16u), (const void *)(gt_sm + (st * cm + r_last) * 16u), 64u);
                        }
                        FENCE();
                        noc0_write_sync(c.dram_noc0[0], far_kv_half_ring_addr(scr, layer_idx, p0 + r_last),
                                        DS_L1_SCRATCH_ADDR + 0x22000u, DS_HEAD_DIM * 8u);
                    }
                }
                for (uint32_t k = rank; k < n_pairs; k += nc) {
                    const uint32_t r_ev = pair_start + k * 2u;
                    const uint32_t r_od = r_ev + 1u;
                    for (uint32_t st = 0u; st < (DS_HEAD_DIM >> 4); ++st) {
                        memcpy((void *)(kv_prev + st * 16u), (const void *)(kv_sm + (st * cm + r_ev) * 16u), 64u);
                        memcpy((void *)(gt_prev + st * 16u), (const void *)(gt_sm + (st * cm + r_ev) * 16u), 64u);
                        memcpy((void *)(kv_cur + st * 16u), (const void *)(kv_sm + (st * cm + r_od) * 16u), 64u);
                        memcpy((void *)(gt_cur + st * 16u), (const void *)(gt_sm + (st * cm + r_od) * 16u), 64u);
                    }
                    pf256_far_ratio2_pool_write(kv_prev, gt_prev, kv_cur, gt_cur, cnw, p0 + r_od, ld.far_kv_addr,
                                                (k & 1u) != 0u);
                }
            } else {
                for (uint32_t r = rank; r < cm; r += nc) {
                    const uint32_t p = pos_base + r0 + r;
                    auto *lat = (float *)(DS_L1_SCRATCH_ADDR + 0x22000u);
                    float sq = 0.0f;
                    for (uint32_t st = 0u; st < (DS_HEAD_DIM >> 4); ++st) {
                        const float *ks = kv_sm + (st * cm + r) * 16u;
                        for (uint32_t j = 0u; j < 16u; ++j) {
                            const float v = ds_math::bf16_to_f32(ds_math::f32_to_bf16(ks[j]));
                            lat[st * 16u + j] = v;
                            sq += v * v;
                        }
                    }
                    const float inv_rms = ds_math::fast_rsqrt(sq * (1.0f / float(DS_HEAD_DIM)) + 1.0e-20f);
                    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                        lat[d] = lat[d] * inv_rms * cnw[d];
                    }
                    float fc[32], fs[32];
                    compute_rope_sincos(p, true, fc, fs);
                    apply_rope_64(lat + 448u, fc, fs, false);
                    auto *stg = (uint16_t *)(DS_L1_SCRATCH_ADDR + 0x24000u);
                    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                        stg[d] = ds_math::f32_to_bf16(lat[d]);
                    }
                    FENCE();
                    if ((r & 1u) == 0u) {
                        noc0_write_sync(c.dram_noc0[p & 7u], ld.far_kv_addr + (p >> 3) * 1024u,
                                        DS_L1_SCRATCH_ADDR + 0x24000u, 1024u);
                    } else {
                        noc1_write_sync(c.dram_noc1[p & 7u], ld.far_kv_addr + (p >> 3) * 1024u,
                                        DS_L1_SCRATCH_ADDR + 0x24000u, 1024u, vc);
                    }
                }
            }
            sync_chip();
        }
    }

    // Stage 1: Load attn_meta (7,424 B -> DS_L1_HC4_STREAMS_ADDR) + wq_a (80c) + wkv (32c) ONCE (Dual-NOC)!
    {
        constexpr uint32_t kStripB5120 = 320u * 272u; // 87,040 B
        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], ld.attn_meta_addr, DS_L1_HC4_STREAMS_ADDR, 7424u);
            noc0_mcast_all(DS_L1_HC4_STREAMS_ADDR, DS_L1_HC4_STREAMS_ADDR, 7424u, false);
        }
        if (nc >= 112u && rank < 112u) {
            const bool is_kv = (rank >= 80u);
            const uint32_t s = is_kv ? (rank - 80u) : rank;
            const uint32_t w_base = is_kv ? ld.attn_wkv_addr : ld.attn_wq_a_addr;
            if ((rank & 1u) == 0u) {
                uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
                noc0_read_chunked(c.dram_noc0[s & 7u], w_base + (s >> 3) * kStripB5120, DS_L1_MXFP4_EXP_ADDR,
                                  kStripB5120, 0u, vc, rd_i);
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 0u)) {
                }
            } else {
                uint32_t rd_i = PHYS_RD32(kNoc1RdResp);
                noc1_read_chunked(c.dram_noc1[s & 7u], w_base + (s >> 3) * kStripB5120, DS_L1_MXFP4_EXP_ADDR,
                                  kStripB5120, 0u, vc, rd_i);
                while ((int32_t)(PHYS_RD32(kNoc1RdResp) - rd_i) < 0 || !noc_id_idle(kNoc1, 0u)) {
                }
            }
            FENCE();
        }
        sync_chip();

        const auto *qn_w = (const float *)DS_L1_HC4_STREAMS_ADDR;
        const auto *kvn_w = (const float *)(DS_L1_HC4_STREAMS_ADDR + 1280u * 4u);

        for (uint32_t ch_idx = 0u; ch_idx < n_chunks; ++ch_idx) {
            const uint32_t r0 = ch_idx << 5;
            const uint32_t cm = ((total_rows - r0) > 32u) ? 32u : (total_rows - r0);
            const uint32_t ch_hn_off = DS_PF256_HNORM_OFF + ch_idx * 4u * (DS_DIM * 2u);
            pf32_tile_x_rg_from_dram(scr + ch_hn_off, DS_DIM * 2u, 0u, cm, DS_DIM, DS_L1_X_ACT_ADDR);

            if (nc >= 112u) {
                if (rank < 112u) {
                    const uint32_t rg = (cm <= 1u) ? 1u : ((cm + 7u) >> 3);
                    const uint32_t x_grp_b = (cm <= 1u) ? 0u : (320u * 256u);
                    const uint32_t strip_out_b = cm * 64u;
                    setup_mvmul_cfg(0u, cm);
                    volatile DsBfp8MvmulDesc &md = mm_desc();
                    md.num_strips = 1u;
                    md.k_tiles = 320u;
                    md.chunk_tiles = 128u;
                    md.x_l1_addr = DS_L1_X_ACT_ADDR;
                    md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
                    md.w_ring_stride = kStripB5120;
                    md.w_ring_mask = 0xFFFFFFFFu;
                    md.out_ring_base = DS_L1_OUT_RING_ADDR;
                    md.out_ring_stride = 4096u;
                    md.preloaded_w = 1u;
                    md.m_rows = cm;
                    md.wfmt = 0u;
                    md.row_groups = rg;
                    md.x_grp_bytes = x_grp_b;
                    FENCE();
                    run_workers(DS_WCMD_BFP8_MVMUL);

                    const uint32_t dst_lead =
                        (rank < 80u) ? (DS_L1_SCRATCH_ADDR + rank * strip_out_b)
                                     : (DS_L1_SCRATCH_ADDR + 0x28000u + (rank - 80u) * strip_out_b);
                    if (rank == 0u) {
                        memcpy((void *)dst_lead, (const void *)DS_L1_OUT_RING_ADDR, strip_out_b);
                    } else if ((rank & 1u) == 0u) {
                        noc0_write_sync(c.lead_coord, dst_lead, DS_L1_OUT_RING_ADDR, strip_out_b);
                    } else {
                        noc1_write_sync(c.lead_noc1_coord, dst_lead, DS_L1_OUT_RING_ADDR, strip_out_b, vc);
                    }
                }
                sync_chip();
            } else {
                pf32_mvmul_core(ld.attn_wq_a_addr, 1280u, DS_DIM, cm, DS_L1_X_ACT_ADDR, DS_L1_SCRATCH_ADDR, rank, nc,
                                false);
                sync_chip();
                pf32_mvmul_core(ld.attn_wkv_addr, DS_HEAD_DIM, DS_DIM, cm, DS_L1_X_ACT_ADDR,
                                DS_L1_SCRATCH_ADDR + 0x28000u, rank, nc, false);
                sync_chip();
            }

            if (rank == 0u) {
                noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, cm * 1280u * 4u, false);
                noc0_mcast_all(DS_L1_SCRATCH_ADDR + 0x28000u, DS_L1_SCRATCH_ADDR + 0x28000u, cm * DS_HEAD_DIM * 4u,
                               false);
            }
            sync_chip();

            for (uint32_t lr = rank; lr < cm; lr += nc) {
                const uint32_t gr = r0 + lr;
                auto *qr_dst = (uint16_t *)(DS_L1_X_ACT_ADDR + 0x4000u);
                auto *kv_stg = (uint16_t *)(DS_L1_X_ACT_ADDR + 0x6000u);
                auto *kv_tmp = (float *)(DS_L1_X_ACT_ADDR + 0x7000u);
                auto *cs_dst = (float *)(DS_L1_X_ACT_ADDR + 0x8000u);
                q_kv_norm_rope_row_o2((const float *)DS_L1_SCRATCH_ADDR, (const float *)(DS_L1_SCRATCH_ADDR + 0x28000u),
                                      lr, cm, qn_w, kvn_w, pos_base + gr, use_far_rope, kv_tmp, qr_dst, kv_stg, cs_dst);
                FENCE();
                if ((lr & 1u) == 0u) {
                    uint32_t wr_i = PHYS_RD32(kNoc0WrAck);
                    noc0_write_async(c.dram_noc0[gr & 7u], scr + kPf256AttnQrOff + (gr >> 3) * 2560u,
                                     DS_L1_X_ACT_ADDR + 0x4000u, 2560u, 9u, vc);
                    ++wr_i;
                    noc0_write_async(c.dram_noc0[gr & 7u], scr + kPf256AttnKvOff + (gr >> 3) * 1024u,
                                     DS_L1_X_ACT_ADDR + 0x6000u, 1024u, 9u, vc);
                    ++wr_i;
                    noc0_write_async(c.dram_noc0[0], scr + kPf256AttnCsOff + gr * 256u, DS_L1_X_ACT_ADDR + 0x8000u,
                                     256u, 9u, vc);
                    ++wr_i;
                    noc0_wait_wr_ack(wr_i, 9u);
                } else {
                    uint32_t wr_i = PHYS_RD32(kNoc1WrAck);
                    noc1_write_async(c.dram_noc1[gr & 7u], scr + kPf256AttnQrOff + (gr >> 3) * 2560u,
                                     DS_L1_X_ACT_ADDR + 0x4000u, 2560u, 9u, vc);
                    ++wr_i;
                    noc1_write_async(c.dram_noc1[gr & 7u], scr + kPf256AttnKvOff + (gr >> 3) * 1024u,
                                     DS_L1_X_ACT_ADDR + 0x6000u, 1024u, 9u, vc);
                    ++wr_i;
                    noc1_write_async(c.dram_noc1[0], scr + kPf256AttnCsOff + gr * 256u, DS_L1_X_ACT_ADDR + 0x8000u,
                                     256u, 9u, vc);
                    ++wr_i;
                    noc1_wait_wr_ack(wr_i, 9u);
                }
            }
            sync_chip();
        }
    }
    if (rank == 0u) g_attn_qa_cycles += uint64_t(wall_clock() - t_qa0);

    const uint32_t dense_wfmt = (ld.flags & DS_LAYER_FLAG_BFP4_DENSE) ? 1u : 0u;
    const uint32_t dense_tile_b = (dense_wfmt == 1u) ? 144u : 272u;

    // ------------------------------------------------------------------------
    // Stage 2a: Load-Once wq_b ([8192, 1280], 512 strips) across ALL n_chunks (Dual-NOC)!
    //   On 120c: <= 5 strips/core = 108.8 KiB (BFP8) / 57.6 KiB (BFP4) <= 224 KiB -> 1 SINGLE WAVE!
    //   On 8c sim: <= 10 strips/wave (7 waves), exact same preloaded_w=1 path!
    // ------------------------------------------------------------------------
    const uint32_t t_qb0 = wall_clock();
    {
        constexpr uint32_t kQbStrips = 512u;
        constexpr uint32_t kQbKTiles = 80u;
        const uint32_t qb_strip_b = kQbKTiles * dense_tile_b;
        constexpr uint32_t kMaxWaveStrips = 10u; // 10 * 21,760 = 217,600 B <= 224 KiB
        const uint32_t my_total = (kQbStrips > rank) ? ((kQbStrips - 1u - rank) / nc + 1u) : 0u;
        const uint32_t max_total = (kQbStrips + nc - 1u) / nc;

        for (uint32_t w0 = 0u; w0 < max_total; w0 += kMaxWaveStrips) {
            const uint32_t my_n =
                (my_total > w0) ? (((my_total - w0) > kMaxWaveStrips) ? kMaxWaveStrips : (my_total - w0)) : 0u;
            if (my_n > 0u) {
                uint32_t rd0 = PHYS_RD32(kNoc0RdResp);
                uint32_t rd1 = PHYS_RD32(kNoc1RdResp);
                for (uint32_t s = 0u; s < my_n; ++s) {
                    const uint32_t gs = rank + (w0 + s) * nc;
                    const uint32_t src_a = ld.attn_wq_b_addr + (gs >> 3) * qb_strip_b;
                    const uint32_t dst_a = DS_L1_MXFP4_EXP_ADDR + s * qb_strip_b;
                    if ((s & 1u) == 0u) {
                        noc0_read_chunked(c.dram_noc0[gs & 7u], src_a, dst_a, qb_strip_b, 0u, vc, rd0);
                    } else {
                        noc1_read_chunked(c.dram_noc1[gs & 7u], src_a, dst_a, qb_strip_b, 0u, vc, rd1);
                    }
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0) < 0 || !noc_id_idle(kNoc0, 0u) ||
                       (int32_t)(PHYS_RD32(kNoc1RdResp) - rd1) < 0 || !noc_id_idle(kNoc1, 0u)) {
                }
                FENCE();
            }
            sync_chip();

            for (uint32_t ch_idx = 0u; ch_idx < n_chunks; ++ch_idx) {
                const uint32_t r0 = ch_idx << 5;
                const uint32_t cm = ((total_rows - r0) > 32u) ? 32u : (total_rows - r0);
                const uint32_t rg = (cm <= 1u) ? 1u : ((cm + 7u) >> 3);
                const uint32_t x_grp_b = (cm <= 1u) ? 0u : (kQbKTiles * 256u);
                const uint32_t strip_out_b = cm * 64u;

                pf32_tile_x_rg_from_dram(scr + kPf256AttnQrOff + ch_idx * 4u * 2560u, 2560u, 0u, cm, 1280u,
                                         DS_L1_X_ACT_ADDR);

                if (my_n > 0u) {
                    setup_mvmul_cfg(dense_wfmt, cm);
                    volatile DsBfp8MvmulDesc &md = mm_desc();
                    md.num_strips = my_n;
                    md.k_tiles = kQbKTiles;
                    md.chunk_tiles = 128u;
                    md.x_l1_addr = DS_L1_X_ACT_ADDR;
                    md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
                    md.w_ring_stride = qb_strip_b;
                    md.w_ring_mask = 0xFFFFFFFFu;
                    md.out_ring_base = DS_L1_OUT_RING_ADDR;
                    md.out_ring_stride = 2048u;
                    md.preloaded_w = 1u;
                    md.m_rows = cm;
                    md.wfmt = dense_wfmt;
                    md.row_groups = rg;
                    md.x_grp_bytes = x_grp_b;
                    FENCE();
                    run_workers(DS_WCMD_BFP8_MVMUL);

                    const uint32_t qb_ch_base = scr + kPf256AttnQbOff + ch_idx * 0x20000u;
                    uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                    uint32_t n0 = 0u, n1 = 0u;
                    for (uint32_t s = 0u; s < my_n; ++s) {
                        const uint32_t gs = rank + (w0 + s) * nc;
                        const uint32_t dst_a = qb_ch_base + (gs >> 3) * strip_out_b;
                        const uint32_t src_a = DS_L1_OUT_RING_ADDR + s * 2048u;
                        if ((s & 1u) == 0u) {
                            while ((int32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 6) {
                            }
                            noc0_write_async(c.dram_noc0[gs & 7u], dst_a, src_a, strip_out_b, 9u, vc);
                            ++wr0;
                            ++n0;
                        } else {
                            while ((int32_t)(wr1 - PHYS_RD32(kNoc1WrAck)) >= 6) {
                            }
                            noc1_write_async(c.dram_noc1[gs & 7u], dst_a, src_a, strip_out_b, 9u, vc);
                            ++wr1;
                            ++n1;
                        }
                    }
                    if (n0 > 0u) noc0_wait_wr_ack(wr0, 9u);
                    if (n1 > 0u) noc1_wait_wr_ack(wr1, 9u);
                }
                sync_chip();
            }
        }
    }
    if (rank == 0u) g_attn_qb_cycles += uint64_t(wall_clock() - t_qb0);

    // ------------------------------------------------------------------------
    // Stage 2b (Stage-21A): 64-Row Super-Chunked Causal MLA Attention Core +
    //                       Post-Core Chronological SWA-Ring KV Commit (Dual-NOC)!
    // ------------------------------------------------------------------------
    {
        auto *meta = (Pf256AttnMeta64 *)DS_L1_HC4_STREAMS_ADDR;
        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], ld.attn_meta_addr + (1280u + 512u) * 4u + c.chip_rank * 16u * 4u,
                           DS_L1_SCALAR_ADDR, DS_ATTN_HEADS_CHIP * 4u);
            meta->layer_idx = layer_idx;
            meta->swa_ring_addr = ld.swa_ring_addr;
            uint32_t far_addr = 0u;
            if (layer_idx >= 2u) {
                const uint32_t src_l = (layer_idx < 8u) ? 2u : (layer_idx < 14u) ? 8u : (layer_idx < 20u) ? 14u : 20u;
                far_addr = layer_desc(src_l).far_kv_addr;
            }
            meta->far_addr = far_addr;
            meta->total_rows = total_rows;
            meta->_pad = 0u;
            const auto *sinks_src = (const float *)DS_L1_SCALAR_ADDR;
            for (uint32_t h = 0u; h < DS_ATTN_HEADS_CHIP; ++h) {
                meta->sinks[h] = sinks_src[h];
            }
        }
        sync_chip();

        // Stage-35 Rev2: 56-row (7 row-groups x 16 heads = 112 tasks <= 120 cores) single-wave super-chunks,
        // clamped at 256-token Host-RAM KV Prefix Cache page boundaries (56, 56, 56, 56, 32 per 256-tok page)!
        constexpr uint32_t kAttnSuperRows = 56u;
        uint32_t cm = 0u;
        for (uint32_t r0 = 0u; r0 < total_rows; r0 += cm) {
            const uint32_t page_rem = 256u - (r0 & 255u);
            const uint32_t max_cm = (page_rem < kAttnSuperRows) ? page_rem : kAttnSuperRows;
            cm = ((total_rows - r0) > max_cm) ? max_cm : (total_rows - r0);

            if (rank == 0u) {
                meta->pos_base = pos_base + r0;
                meta->m_rows = cm;
                meta->r0_global = r0;
                noc0_read_sync(c.dram_noc0[0], scr + kPf256AttnCsOff + r0 * 256u, kPf256Attn64Cs64Addr, cm * 256u);
                noc0_mcast_all(DS_L1_HC4_STREAMS_ADDR, DS_L1_HC4_STREAMS_ADDR, sizeof(Pf256AttnMeta64), false);
                noc0_mcast_all(kPf256Attn64Cs64Addr, kPf256Attn64Cs64Addr, cm * 256u, false);
            }
            sync_chip();

            pf256_run_attn_core_64(scr + kPf256AttnQbOff, scr + kPf256AttnKvOff,
                                   scr + kPf256AttnOAllOff + (r0 >> 3) * 16384u, cm, force_scalar_attn);

            // Commit this super-chunk's cm <= 64 KV rows into ld.swa_ring_addr AFTER attn core finishes
            // (so lr=33..63 never overwrite historical SWA slots [pos_base-127..pos_base-97] mod 160!).
            for (uint32_t lr = rank; lr < cm; lr += nc) {
                const uint32_t gr = r0 + lr;
                const uint32_t slot = (pos_base + gr) % DS_SWA_RING;
                if ((lr & 1u) == 0u) {
                    noc0_read_sync(c.dram_noc0[gr & 7u], scr + kPf256AttnKvOff + (gr >> 3) * 1024u, DS_L1_SCRATCH_ADDR,
                                   1024u);
                    noc0_write_sync(c.dram_noc0[slot & 7u], ld.swa_ring_addr + (slot >> 3) * 1024u, DS_L1_SCRATCH_ADDR,
                                    1024u);
                } else {
                    noc1_read_sync(c.dram_noc1[gr & 7u], scr + kPf256AttnKvOff + (gr >> 3) * 1024u, DS_L1_SCRATCH_ADDR,
                                   1024u);
                    noc1_write_sync(c.dram_noc1[slot & 7u], ld.swa_ring_addr + (slot >> 3) * 1024u, DS_L1_SCRATCH_ADDR,
                                    1024u, vc);
                }
            }
            sync_chip();
        }
    }

    // ------------------------------------------------------------------------
    // Stage 3: Load-Once 64-Task Consecutive-Pair wo_a (2x[1024, 4096]) with
    //          Stage-19B 8-Task L1 Coalescing -> 512 B Dual-NOC DRAM Writes (8x fewer txns!)
    //   On 120c: 64 cores x 2 strips (136 KiB <= 224 KiB) -> 1 SINGLE WAVE, 16 owner cores!
    //   On 8c sim: 8 waves of 8 cores, EXACT SAME 512 B coalescing path!
    // ------------------------------------------------------------------------
    const uint32_t t_wo0 = wall_clock();
    const uint32_t e_wo0 = g_eth_cycles;
    {
        constexpr uint32_t kWoAKTiles = 256u;
        const uint32_t woa_strip_b = kWoAKTiles * dense_tile_b; // 69,632 B (BFP8) or 36,864 B (BFP4)
        const uint32_t woa_grp1_off = 8u * woa_strip_b;
        const bool coalesce_wo_a = (nc >= 64u) || ((nc & 7u) == 0u);
        for (uint32_t w_base = 0u; w_base < 64u; w_base += nc) {
            const uint32_t task = w_base + rank;
            const bool active = (task < 64u);
            const uint32_t grp = task >> 5;   // 0 or 1
            const uint32_t blk = task & 31u;  // 0..31 (pair of strips 2*blk, 2*blk+1)
            const uint32_t w_end = ((w_base + nc) < 64u) ? (w_base + nc) : 64u;
            const bool need_grp0 = (w_base < 32u);
            const bool need_grp1 = (w_end > 32u);

            if (active) {
                const uint32_t w_dram = ld.attn_wo_a_addr + (grp ? woa_grp1_off : 0u);
                const uint32_t s0 = blk * 2u;
                const uint32_t s1 = s0 + 1u;
                uint32_t rd0 = PHYS_RD32(kNoc0RdResp);
                uint32_t rd1 = PHYS_RD32(kNoc1RdResp);
                noc0_read_chunked(c.dram_noc0[s0 & 7u], w_dram + (s0 >> 3) * woa_strip_b, DS_L1_MXFP4_EXP_ADDR,
                                  woa_strip_b, 0u, vc, rd0);
                noc1_read_chunked(c.dram_noc1[s1 & 7u], w_dram + (s1 >> 3) * woa_strip_b,
                                  DS_L1_MXFP4_EXP_ADDR + woa_strip_b, woa_strip_b, 0u, vc, rd1);
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0) < 0 || !noc_id_idle(kNoc0, 0u) ||
                       (int32_t)(PHYS_RD32(kNoc1RdResp) - rd1) < 0 || !noc_id_idle(kNoc1, 0u)) {
                }
                FENCE();
            }
            sync_chip();

            for (uint32_t ch_idx = 0u; ch_idx < n_chunks; ++ch_idx) {
                const uint32_t r0 = ch_idx << 5;
                const uint32_t cm = ((total_rows - r0) > 32u) ? 32u : (total_rows - r0);
                const uint32_t rg = (cm <= 1u) ? 1u : ((cm + 7u) >> 3);
                const uint32_t x_grp_b = (cm <= 1u) ? 0u : (kWoAKTiles * 256u);
                const uint32_t grp1_x_off = (cm <= 1u) ? 8192u : (rg * 65536u);
                const uint32_t ch_o_dram = scr + kPf256AttnOAllOff + ch_idx * 4u * 16384u;

                if (need_grp0) {
                    pf32_tile_x_rg_from_dram(ch_o_dram, 16384u, 0u, cm, 4096u, DS_L1_X_ACT_ADDR);
                }
                if (need_grp1) {
                    pf32_tile_x_rg_from_dram(ch_o_dram, 16384u, 8192u, cm, 4096u, DS_L1_X_ACT_ADDR + grp1_x_off);
                }

                if (active) {
                    setup_mvmul_cfg(dense_wfmt, cm);
                    volatile DsBfp8MvmulDesc &md = mm_desc();
                    md.num_strips = 2u;
                    md.k_tiles = kWoAKTiles;
                    md.chunk_tiles = 128u;
                    md.x_l1_addr = grp ? (DS_L1_X_ACT_ADDR + grp1_x_off) : DS_L1_X_ACT_ADDR;
                    md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
                    md.w_ring_stride = woa_strip_b;
                    md.w_ring_mask = 0xFFFFFFFFu;
                    md.out_ring_base = DS_L1_OUT_RING_ADDR;
                    md.out_ring_stride = 2048u;
                    md.preloaded_w = 1u;
                    md.m_rows = cm;
                    md.wfmt = dense_wfmt;
                    md.row_groups = rg;
                    md.x_grp_bytes = x_grp_b;
                    FENCE();
                    run_workers(DS_WCMD_BFP8_MVMUL);

                    const auto *p0 = (const float *)DS_L1_OUT_RING_ADDR;
                    const auto *p1 = (const float *)(DS_L1_OUT_RING_ADDR + 2048u);
                    for (uint32_t lr = 0u; lr < cm; ++lr) {
                        auto *dst_bf16 = (uint16_t *)(DS_L1_SCRATCH_ADDR + lr * 64u);
                        for (uint32_t j = 0u; j < 16u; ++j) {
                            dst_bf16[j] = ds_math::f32_to_bf16(p0[lr * 16u + j]);
                            dst_bf16[16u + j] = ds_math::f32_to_bf16(p1[lr * 16u + j]);
                        }
                    }
                    FENCE();

                    if (coalesce_wo_a) {
                        const uint32_t sub = task & 7u;
                        const uint32_t owner0 = (task & ~7u) - w_base;
                        const uint32_t owner1 = owner0 + 1u;
                        const uint32_t cm0 = (cm > 16u) ? 16u : cm;
                        const uint32_t cm1 = (cm > 16u) ? (cm - 16u) : 0u;
                        const uint32_t dst_slot = DS_L1_SCRATCH_ADDR + 0x4000u + sub * 1024u;
                        uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                        uint32_t n0 = 0u, n1 = 0u;
                        if (rank == owner0) {
                            memcpy((void *)dst_slot, (const void *)DS_L1_SCRATCH_ADDR, cm0 * 64u);
                        } else {
                            noc0_write_async(c.all_coords[owner0], dst_slot, DS_L1_SCRATCH_ADDR, cm0 * 64u, 9u, vc);
                            ++wr0;
                            ++n0;
                        }
                        if (cm1 > 0u) {
                            const uint32_t src1 = DS_L1_SCRATCH_ADDR + 16u * 64u;
                            if (rank == owner1) {
                                memcpy((void *)dst_slot, (const void *)src1, cm1 * 64u);
                            } else {
                                noc1_write_async(c.all_coords[owner1], dst_slot, src1, cm1 * 64u, 9u, vc);
                                ++wr1;
                                ++n1;
                            }
                        }
                        if (n0 > 0u) noc0_wait_wr_ack(wr0, 9u);
                        if (n1 > 0u) noc1_wait_wr_ack(wr1, 9u);
                    } else {
                        uint32_t wr_i = PHYS_RD32(kNoc0WrAck);
                        for (uint32_t lr = 0u; lr < cm; ++lr) {
                            const uint32_t gr = r0 + lr;
                            while ((int32_t)(wr_i - PHYS_RD32(kNoc0WrAck)) >= 8) {
                            }
                            noc0_write_async(c.dram_noc0[gr & 7u],
                                             scr + kPf256AttnWoABf16Off + (gr >> 3) * 4096u + grp * 2048u + blk * 64u,
                                             DS_L1_SCRATCH_ADDR + lr * 64u, 64u, 9u);
                            ++wr_i;
                        }
                        noc0_wait_wr_ack(wr_i, 9u);
                    }
                }
                sync_chip();

                if (coalesce_wo_a) {
                    const uint32_t sub = task & 7u;
                    if (active && (sub == 0u || (sub == 1u && cm > 16u))) {
                        const uint32_t lr_start = (sub == 0u) ? 0u : 16u;
                        const uint32_t lr_cnt = (sub == 0u) ? ((cm > 16u) ? 16u : cm) : (cm - 16u);
                        const uint32_t blk_base = blk & ~7u;
                        pf256_transpose_coalesce_64b_o2((uint32_t *)(DS_L1_SCRATCH_ADDR + 0x8000u),
                                                        (const uint32_t *)(DS_L1_SCRATCH_ADDR + 0x4000u), 8u, lr_cnt);
                        FENCE();
                        uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                        uint32_t n0 = 0u, n1 = 0u;
                        for (uint32_t i = 0u; i < lr_cnt; ++i) {
                            const uint32_t gr = r0 + lr_start + i;
                            const uint32_t dram_dst =
                                scr + kPf256AttnWoABf16Off + (gr >> 3) * 4096u + grp * 2048u + blk_base * 64u;
                            const uint32_t l1_src = DS_L1_SCRATCH_ADDR + 0x8000u + i * 512u;
                            if ((i & 1u) == 0u) {
                                while ((int32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 6) {
                                }
                                noc0_write_async(c.dram_noc0[gr & 7u], dram_dst, l1_src, 512u, 9u, vc);
                                ++wr0;
                                ++n0;
                            } else {
                                while ((int32_t)(wr1 - PHYS_RD32(kNoc1WrAck)) >= 6) {
                                }
                                noc1_write_async(c.dram_noc1[gr & 7u], dram_dst, l1_src, 512u, 9u, vc);
                                ++wr1;
                                ++n1;
                            }
                        }
                        if (n0 > 0u) noc0_wait_wr_ack(wr0, 9u);
                        if (n1 > 0u) noc1_wait_wr_ack(wr1, 9u);
                    }
                    sync_chip();
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 4: Load-Once wo_b ([5120, 2048], 320 strips) with Stage-19B 16-Strip
    //          L1 Coalescing -> 1,024 B Dual-NOC DRAM Writes (16x fewer txns!)
    //          + ONE 4-Chip ERISC1 All-Reduce!
    //   On 120c: <= 3 strips/core -> 1 SINGLE WAVE, 40 owner cores (20 grps x 2 row halves)!
    //   On 8c sim: 7 waves of 48/32 strips -> EXACT SAME 1,024 B coalescing path (6/4 owner cores)!
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kWoBStrips = DS_DIM >> 4;       // 320
        constexpr uint32_t kWoBKTiles = 128u;              // 2048 / 16
        const uint32_t wob_strip_b = kWoBKTiles * dense_tile_b; // 34,816 B (BFP8) or 18,432 B (BFP4)
        constexpr uint32_t kMaxWaveStrips = 6u;            // 6 * 34,816 = 208,896 B <= 224 KiB; keep 6 (8c mult-of-16)
        const uint32_t my_total = (kWoBStrips > rank) ? ((kWoBStrips - 1u - rank) / nc + 1u) : 0u;
        const uint32_t max_total = (kWoBStrips + nc - 1u) / nc;
        const bool coalesce_wo_b = (nc >= 40u && max_total <= kMaxWaveStrips) || (nc == 8u);

        for (uint32_t w0 = 0u; w0 < max_total; w0 += kMaxWaveStrips) {
            const uint32_t my_n =
                (my_total > w0) ? (((my_total - w0) > kMaxWaveStrips) ? kMaxWaveStrips : (my_total - w0)) : 0u;
            if (my_n > 0u) {
                uint32_t rd0 = PHYS_RD32(kNoc0RdResp);
                uint32_t rd1 = PHYS_RD32(kNoc1RdResp);
                for (uint32_t s = 0u; s < my_n; ++s) {
                    const uint32_t gs = rank + (w0 + s) * nc;
                    const uint32_t src_a = ld.attn_wo_b_addr + (gs >> 3) * wob_strip_b;
                    const uint32_t dst_a = DS_L1_MXFP4_EXP_ADDR + s * wob_strip_b;
                    if ((s & 1u) == 0u) {
                        noc0_read_chunked(c.dram_noc0[gs & 7u], src_a, dst_a, wob_strip_b, 0u, vc, rd0);
                    } else {
                        noc1_read_chunked(c.dram_noc1[gs & 7u], src_a, dst_a, wob_strip_b, 0u, vc, rd1);
                    }
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0) < 0 || !noc_id_idle(kNoc0, 0u) ||
                       (int32_t)(PHYS_RD32(kNoc1RdResp) - rd1) < 0 || !noc_id_idle(kNoc1, 0u)) {
                }
                FENCE();
            }
            sync_chip();

            const uint32_t gs_wave_base = (nc == 8u) ? (w0 * 8u) : 0u;
            const uint32_t gs_wave_end =
                (nc == 8u) ? (((w0 + kMaxWaveStrips) * 8u < kWoBStrips) ? ((w0 + kMaxWaveStrips) * 8u) : kWoBStrips)
                           : kWoBStrips;
            const uint32_t n_grps_wave = (gs_wave_end - gs_wave_base) >> 4; // 20 on 120c; 3 or 2 on 8c
            const uint32_t owner_stride = (nc == 8u) ? 4u : 20u;

            for (uint32_t ch_idx = 0u; ch_idx < n_chunks; ++ch_idx) {
                const uint32_t r0 = ch_idx << 5;
                const uint32_t cm = ((total_rows - r0) > 32u) ? 32u : (total_rows - r0);
                const uint32_t rg = (cm <= 1u) ? 1u : ((cm + 7u) >> 3);
                const uint32_t x_grp_b = (cm <= 1u) ? 0u : (kWoBKTiles * 256u);

                pf32_tile_x_rg_from_dram(scr + kPf256AttnWoABf16Off + ch_idx * 4u * 4096u, 4096u, 0u, cm, 2048u,
                                         DS_L1_X_ACT_ADDR);

                if (my_n > 0u) {
                    setup_mvmul_cfg(dense_wfmt, cm);
                    volatile DsBfp8MvmulDesc &md = mm_desc();
                    md.num_strips = my_n;
                    md.k_tiles = kWoBKTiles;
                    md.chunk_tiles = 128u;
                    md.x_l1_addr = DS_L1_X_ACT_ADDR;
                    md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
                    md.w_ring_stride = wob_strip_b;
                    md.w_ring_mask = 0xFFFFFFFFu;
                    md.out_ring_base = DS_L1_OUT_RING_ADDR;
                    md.out_ring_stride = 2048u;
                    md.preloaded_w = 1u;
                    md.m_rows = cm;
                    md.wfmt = dense_wfmt;
                    md.row_groups = rg;
                    md.x_grp_bytes = x_grp_b;
                    FENCE();
                    run_workers(DS_WCMD_BFP8_MVMUL);

                    if (coalesce_wo_b) {
                        const uint32_t cm0 = (cm > 16u) ? 16u : cm;
                        const uint32_t cm1 = (cm > 16u) ? (cm - 16u) : 0u;
                        uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                        uint32_t n0 = 0u, n1 = 0u;
                        for (uint32_t s = 0u; s < my_n; ++s) {
                            const uint32_t gs = rank + (w0 + s) * nc;
                            const uint32_t grp_loc = (gs - gs_wave_base) >> 4;
                            const uint32_t sub = gs & 15u;
                            const uint32_t owner0 = grp_loc;
                            const uint32_t owner1 = owner_stride + grp_loc;
                            const uint32_t out_s = DS_L1_OUT_RING_ADDR + s * 2048u;
                            const uint32_t dst_slot = DS_L1_SCRATCH_ADDR + sub * 1024u;
                            if (rank == owner0) {
                                memcpy((void *)dst_slot, (const void *)out_s, cm0 * 64u);
                            } else {
                                while ((int32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 6) {
                                }
                                noc0_write_async(c.all_coords[owner0], dst_slot, out_s, cm0 * 64u, 9u, vc);
                                ++wr0;
                                ++n0;
                            }
                            if (cm1 > 0u) {
                                const uint32_t src1 = out_s + 16u * 64u;
                                if (rank == owner1) {
                                    memcpy((void *)dst_slot, (const void *)src1, cm1 * 64u);
                                } else {
                                    while ((int32_t)(wr1 - PHYS_RD32(kNoc1WrAck)) >= 6) {
                                    }
                                    noc1_write_async(c.all_coords[owner1], dst_slot, src1, cm1 * 64u, 9u, vc);
                                    ++wr1;
                                    ++n1;
                                }
                            }
                        }
                        if (n0 > 0u) noc0_wait_wr_ack(wr0, 9u);
                        if (n1 > 0u) noc1_wait_wr_ack(wr1, 9u);
                    } else {
                        uint32_t wr_i = PHYS_RD32(kNoc0WrAck);
                        for (uint32_t s = 0u; s < my_n; ++s) {
                            const uint32_t gs = rank + (w0 + s) * nc;
                            const uint32_t out_s = DS_L1_OUT_RING_ADDR + s * 2048u;
                            for (uint32_t lr = 0u; lr < cm; ++lr) {
                                const uint32_t gr = r0 + lr;
                                while ((int32_t)(wr_i - PHYS_RD32(kNoc0WrAck)) >= 8) {
                                }
                                noc0_write_async(c.dram_noc0[gr & 7u],
                                                 scr + kPf256AttnWoBOutOff + (gr >> 3) * (DS_DIM * 4u) + gs * 64u,
                                                 out_s + lr * 64u, 64u, 9u);
                                ++wr_i;
                            }
                        }
                        noc0_wait_wr_ack(wr_i, 9u);
                    }
                }
                sync_chip();

                if (coalesce_wo_b) {
                    const bool is_h0 = (rank < n_grps_wave);
                    const bool is_h1 = (cm > 16u) && (rank >= owner_stride) && (rank < owner_stride + n_grps_wave);
                    if (is_h0 || is_h1) {
                        const uint32_t grp_loc = is_h0 ? rank : (rank - owner_stride);
                        const uint32_t grp_global = (gs_wave_base >> 4) + grp_loc;
                        const uint32_t lr_start = is_h0 ? 0u : 16u;
                        const uint32_t lr_cnt = is_h0 ? ((cm > 16u) ? 16u : cm) : (cm - 16u);
                        pf256_transpose_coalesce_64b_o2((uint32_t *)(DS_L1_SCRATCH_ADDR + 0x4000u),
                                                        (const uint32_t *)DS_L1_SCRATCH_ADDR, 16u, lr_cnt);
                        FENCE();
                        uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                        uint32_t n0 = 0u, n1 = 0u;
                        for (uint32_t i = 0u; i < lr_cnt; ++i) {
                            const uint32_t gr = r0 + lr_start + i;
                            const uint32_t dram_dst =
                                scr + kPf256AttnWoBOutOff + (gr >> 3) * (DS_DIM * 4u) + grp_global * 1024u;
                            const uint32_t l1_src = DS_L1_SCRATCH_ADDR + 0x4000u + i * 1024u;
                            if ((i & 1u) == 0u) {
                                while ((int32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 6) {
                                }
                                noc0_write_async(c.dram_noc0[gr & 7u], dram_dst, l1_src, 1024u, 9u, vc);
                                ++wr0;
                                ++n0;
                            } else {
                                while ((int32_t)(wr1 - PHYS_RD32(kNoc1WrAck)) >= 6) {
                                }
                                noc1_write_async(c.dram_noc1[gr & 7u], dram_dst, l1_src, 1024u, 9u, vc);
                                ++wr1;
                                ++n1;
                            }
                        }
                        if (n0 > 0u) noc0_wait_wr_ack(wr0, 9u);
                        if (n1 > 0u) noc1_wait_wr_ack(wr1, 9u);
                    }
                    sync_chip();
                }
            }
        }
    }
    pf32_all_reduce_rows_dram(scr + kPf256AttnWoBOutOff, total_rows);
    if (rank == 0u) {
        const uint32_t dt = wall_clock() - t_wo0;
        const uint32_t de = g_eth_cycles - e_wo0;
        g_attn_wo_cycles += uint64_t((dt > de) ? (dt - de) : 0u);
    }
}

// ============================================================================
// Active-Row-Compacted Batched MXFP4 SwiGLU (up to 6 hit experts x m_rows <= 32)
//   Untiled h_norm[m_rows, 5120] is permanently resident at kPf32L1HNormBase (0x040000..0x090000).
//   In-L1 FFN chunk accumulator [m_rows][256] FP32 lives at kPf32L1FfnChunkAcc (0x0B0000..0x0B8000) on cores 0..19.
// ============================================================================
struct alignas(64) Pf32BatchPlan {
    uint32_t slot_addrs[6];
    uint8_t n_act[6];
    uint8_t _pad[2];
    uint8_t act_rows[6][DS_PF32_MAX_ROWS]; // 192 B
    float act_w[6][DS_PF32_MAX_ROWS];      // 768 B
    uint32_t _pad64[8];                    // pad to 1,024 B (64B-aligned for GDDR6!)
};
static_assert(sizeof(Pf32BatchPlan) == 1024u, "Pf32BatchPlan must be 1,024 B (64B-aligned)");

[[gnu::noinline, gnu::optimize("O2")]] static void pf32_mxfp4_swiglu_active_o2(uint16_t *h_stg, const float *s1_out,
                                                                               const float *s3_out, const float *act_w,
                                                                               uint32_t n_act, uint32_t rg_stride_f32) {
    for (uint32_t n = 0u; n < n_act; ++n) {
        const float wn = act_w[n];
        uint16_t *hn = h_stg + n * 32u;
        for (uint32_t st = 0u; st < 2u; ++st) {
            const float *s1 = s1_out + st * rg_stride_f32 + n * 16u;
            const float *s3 = s3_out + st * rg_stride_f32 + n * 16u;
            for (uint32_t r = 0u; r < 16u; ++r) {
                float gv = s1[r];
                float uv = s3[r];
                if (gv > 10.0f) gv = 10.0f;
                if (uv > 10.0f) uv = 10.0f;
                else if (uv < -10.0f) uv = -10.0f;
                hn[st * 16u + r] = ds_math::f32_to_bf16(ds_math::fast_silu(gv) * uv * wn);
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void pf32_pack_w2_active_o2(float *dst, const float *out_ring,
                                                                          uint32_t n_act, uint32_t rg_stride_f32) {
    for (uint32_t n = 0u; n < n_act; ++n) {
        float *row_d = dst + n * 256u;
        for (uint32_t st = 0u; st < 16u; ++st) {
            const float *src = out_ring + st * rg_stride_f32 + n * 16u;
            float *d = row_d + st * 16u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                d[j] = src[j];
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void pf32_pack_w2_active_add_o2(float *dst, const float *out_ring,
                                                                              uint32_t n_act, uint32_t rg_stride_f32) {
    for (uint32_t n = 0u; n < n_act; ++n) {
        float *row_d = dst + n * 256u;
        for (uint32_t st = 0u; st < 16u; ++st) {
            const float *src = out_ring + st * rg_stride_f32 + n * 16u;
            float *d = row_d + st * 16u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                d[j] += src[j];
            }
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void pf32_run_mxfp4_batch(const Pf32BatchPlan &bp, uint32_t batch_n) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.scratch_dram_addr;

    // Phase 1: batch_n x 18 (<= 108) (u, ot) tasks in parallel!
    //   n_act == 1: B1 fast path directly on untiled kPf32L1HNormBase + act_rows[0] * 10240 (ZERO copy!)
    //   2..8:       gather active rows into 80 KiB B8 group at kPf32L1ActWork (rg=1)
    //   9..32:      process in chunks of <= 16 rows (rg<=2, 160 KiB in DS_L1_SCRATCH_ADDR)
    const uint32_t p1_tasks = batch_n * DS_MOE_HIDDEN_TILES_CHIP;
    for (uint32_t task = rank; task < p1_tasks; task += nc) {
        const uint32_t u = task / DS_MOE_HIDDEN_TILES_CHIP;
        const uint32_t ot = task - u * DS_MOE_HIDDEN_TILES_CHIP;
        const uint32_t slot_addr = bp.slot_addrs[u];
        const uint32_t na = bp.n_act[u];
        auto *h_stg = (uint16_t *)(DS_L1_HC4_STREAMS_ADDR + 0x1000u); // up to 32 * 64 = 2,048 B

        if (slot_addr == 0u || na == 0u) {
            memset((void *)h_stg, 0, na * 64u);
        } else if (na == 1u) {
            const uint32_t x_row_l1 = kPf32L1HNormBase + uint32_t(bp.act_rows[u][0]) * DS_DIM * 2u;
            run_mxfp4_pages_mvmul_batched(slot_addr, ot * 10u, 10u, 0u, x_row_l1, DS_L1_OUT_RING_ADDR, 1u);
            run_mxfp4_pages_mvmul_batched(slot_addr, 180u + ot * 10u, 10u, 0u, x_row_l1, DS_L1_OUT_RING_ADDR + 128u,
                                          1u);
            mxfp4_swiglu_b1_o2(h_stg, (const float *)DS_L1_OUT_RING_ADDR,
                               (const float *)(DS_L1_OUT_RING_ADDR + 128u), bp.act_w[u][0]);
        } else if (na <= 8u) {
            pf32_gather_tile_b8_group_o2((const uint16_t *)kPf32L1HNormBase, bp.act_rows[u], na, DS_DIM,
                                         kPf32L1ActWork);
            run_mxfp4_pages_mvmul_batched(slot_addr, ot * 10u, 10u, 0u, kPf32L1ActWork, DS_L1_OUT_RING_ADDR, na,
                                          81920u);
            run_mxfp4_pages_mvmul_batched(slot_addr, 180u + ot * 10u, 10u, 0u, kPf32L1ActWork,
                                          DS_L1_OUT_RING_ADDR + 1024u, na, 81920u);
            pf32_mxfp4_swiglu_active_o2(h_stg, (const float *)DS_L1_OUT_RING_ADDR,
                                        (const float *)(DS_L1_OUT_RING_ADDR + 1024u), bp.act_w[u], na, 128u);
        } else if (na <= 16u) {
            // 9..16 active rows: single rg=2 pass (160 KiB in DS_L1_SCRATCH_ADDR)
            for (uint32_t g = 0u; g < 2u; ++g) {
                const uint32_t g_rows = ((na - g * 8u) > 8u) ? 8u : (na - g * 8u);
                pf32_gather_tile_b8_group_o2((const uint16_t *)kPf32L1HNormBase, bp.act_rows[u] + g * 8u, g_rows,
                                             DS_DIM, DS_L1_SCRATCH_ADDR + g * 81920u);
            }
            constexpr uint32_t kS3Off = 2048u; // 2 * 2 * 512
            run_mxfp4_pages_mvmul_batched(slot_addr, ot * 10u, 10u, 0u, DS_L1_SCRATCH_ADDR, DS_L1_OUT_RING_ADDR, na,
                                          81920u);
            run_mxfp4_pages_mvmul_batched(slot_addr, 180u + ot * 10u, 10u, 0u, DS_L1_SCRATCH_ADDR,
                                          DS_L1_OUT_RING_ADDR + kS3Off, na, 81920u);
            pf32_mxfp4_swiglu_active_o2(h_stg, (const float *)DS_L1_OUT_RING_ADDR,
                                        (const float *)(DS_L1_OUT_RING_ADDR + kS3Off), bp.act_w[u], na, 256u);
        } else {
            // Stage-9A: 17..32 active rows — expand w1 ONCE and w3 ONCE across both n0=0 and n0=16!
            const uint32_t sub1 = na - 16u;
            const uint32_t sub1_rg = (sub1 + 7u) >> 3;
            for (uint32_t g = 0u; g < 2u; ++g) {
                pf32_gather_tile_b8_group_o2((const uint16_t *)kPf32L1HNormBase, bp.act_rows[u] + g * 8u, 8u, DS_DIM,
                                             DS_L1_SCRATCH_ADDR + g * 81920u);
            }
            // Expand w1 (10 pages) ONCE -> run MM for n0=0 (+0x0000) and n0=16 (+0x2000)
            run_mxfp4_expand_only(slot_addr, ot * 10u, 10u, 0u);
            run_mxfp4_mm_only(10u, 0u, DS_L1_SCRATCH_ADDR, DS_L1_OUT_RING_ADDR, 16u, 81920u);
            if (sub1 == 1u) {
                const uint32_t x_row_l1 = kPf32L1HNormBase + uint32_t(bp.act_rows[u][16]) * DS_DIM * 2u;
                run_mxfp4_mm_only(10u, 0u, x_row_l1, DS_L1_OUT_RING_ADDR + 0x2000u, 1u);
            } else if (sub1 <= 8u) {
                pf32_gather_tile_b8_group_o2((const uint16_t *)kPf32L1HNormBase, bp.act_rows[u] + 16u, sub1, DS_DIM,
                                             kPf32L1ActWork);
                run_mxfp4_mm_only(10u, 0u, kPf32L1ActWork, DS_L1_OUT_RING_ADDR + 0x2000u, sub1, 81920u);
            } else {
                for (uint32_t g = 0u; g < sub1_rg; ++g) {
                    const uint32_t g_rows = ((sub1 - g * 8u) > 8u) ? 8u : (sub1 - g * 8u);
                    pf32_gather_tile_b8_group_o2((const uint16_t *)kPf32L1HNormBase, bp.act_rows[u] + 16u + g * 8u,
                                                 g_rows, DS_DIM, DS_L1_SCRATCH_ADDR + g * 81920u);
                }
                run_mxfp4_mm_only(10u, 0u, DS_L1_SCRATCH_ADDR, DS_L1_OUT_RING_ADDR + 0x2000u, sub1, 81920u);
            }
            // Expand w3 (10 pages) ONCE -> run MM for n0=0 (+0x1000) and n0=16 (+0x3000)
            run_mxfp4_expand_only(slot_addr, 180u + ot * 10u, 10u, 0u);
            if (sub1 > 8u) {
                // sub1 is already tiled in DS_L1_SCRATCH_ADDR! Run sub1 first, then re-tile n0=0.
                run_mxfp4_mm_only(10u, 0u, DS_L1_SCRATCH_ADDR, DS_L1_OUT_RING_ADDR + 0x3000u, sub1, 81920u);
                for (uint32_t g = 0u; g < 2u; ++g) {
                    pf32_gather_tile_b8_group_o2((const uint16_t *)kPf32L1HNormBase, bp.act_rows[u] + g * 8u, 8u,
                                                 DS_DIM, DS_L1_SCRATCH_ADDR + g * 81920u);
                }
                run_mxfp4_mm_only(10u, 0u, DS_L1_SCRATCH_ADDR, DS_L1_OUT_RING_ADDR + 0x1000u, 16u, 81920u);
            } else {
                run_mxfp4_mm_only(10u, 0u, DS_L1_SCRATCH_ADDR, DS_L1_OUT_RING_ADDR + 0x1000u, 16u, 81920u);
                if (sub1 == 1u) {
                    const uint32_t x_row_l1 = kPf32L1HNormBase + uint32_t(bp.act_rows[u][16]) * DS_DIM * 2u;
                    run_mxfp4_mm_only(10u, 0u, x_row_l1, DS_L1_OUT_RING_ADDR + 0x3000u, 1u);
                } else {
                    run_mxfp4_mm_only(10u, 0u, kPf32L1ActWork, DS_L1_OUT_RING_ADDR + 0x3000u, sub1, 81920u);
                }
            }
            // SwiGLU for both n0=0 and n0=16
            pf32_mxfp4_swiglu_active_o2(h_stg, (const float *)DS_L1_OUT_RING_ADDR,
                                        (const float *)(DS_L1_OUT_RING_ADDR + 0x1000u), bp.act_w[u], 16u, 256u);
            if (sub1 == 1u) {
                mxfp4_swiglu_b1_o2(h_stg + 16u * 32u, (const float *)(DS_L1_OUT_RING_ADDR + 0x2000u),
                                   (const float *)(DS_L1_OUT_RING_ADDR + 0x3000u), bp.act_w[u][16]);
            } else {
                pf32_mxfp4_swiglu_active_o2(h_stg + 16u * 32u, (const float *)(DS_L1_OUT_RING_ADDR + 0x2000u),
                                            (const float *)(DS_L1_OUT_RING_ADDR + 0x3000u), bp.act_w[u] + 16u, sub1,
                                            sub1_rg * 128u);
            }
        }
        FENCE();
        if (na > 0u) {
            noc0_write_sync(c.dram_noc0[u], scr + DS_PF32_AUX_OFF + ot * 2048u, DS_L1_HC4_STREAMS_ADDR + 0x1000u,
                            na * 64u);
        }
    }
    sync_chip();

    // Pack & tile h_u[n_act, 576] for each expert u (parallel across batch_n cores!) -> DRAM DS_PF32_MVMUL_OUT2_OFF
    if (rank < batch_n) {
        const uint32_t u = rank;
        const uint32_t na = bp.n_act[u];
        if (na > 0u) {
            const uint32_t vc = rank & 3u;
            uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
            for (uint32_t ot = 0u; ot < DS_MOE_HIDDEN_TILES_CHIP; ++ot) {
                noc0_read_chunked(c.dram_noc0[u], scr + DS_PF32_AUX_OFF + ot * 2048u,
                                  DS_L1_SCRATCH_ADDR + ot * 2048u, na * 64u, 0u, vc, rd_issued);
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
            }
            FENCE();

            if (na == 1u) {
                for (uint32_t ot = 0u; ot < DS_MOE_HIDDEN_TILES_CHIP; ++ot) {
                    memcpy((void *)(kPf32L1ActWork + ot * 64u), (const void *)(DS_L1_SCRATCH_ADDR + ot * 2048u), 64u);
                }
                FENCE();
                noc0_write_sync(c.dram_noc0[u], scr + DS_PF32_MVMUL_OUT2_OFF, kPf32L1ActWork, 1152u);
            } else {
                // Transpose [18][na][32] -> row-major [na][576] at DS_L1_SCRATCH_ADDR + 0x10000u (<= 36 KiB)
                const uint32_t rm_base = DS_L1_SCRATCH_ADDR + 0x10000u;
                for (uint32_t ot = 0u; ot < DS_MOE_HIDDEN_TILES_CHIP; ++ot) {
                    const auto *src = (const uint16_t *)(DS_L1_SCRATCH_ADDR + ot * 2048u);
                    for (uint32_t n = 0u; n < na; ++n) {
                        memcpy((void *)(rm_base + (n * DS_MOE_HIDDEN_CHIP + ot * 32u) * 2u),
                               (const void *)(src + n * 32u), 64u);
                    }
                }
                const uint32_t rg_u = (na + 7u) >> 3;
                for (uint32_t g = 0u; g < rg_u; ++g) {
                    const uint32_t g_rows = ((na - g * 8u) > 8u) ? 8u : (na - g * 8u);
                    pf32_tile_b8_group_o2((const uint16_t *)(rm_base + g * 8u * DS_MOE_HIDDEN_CHIP * 2u),
                                          DS_MOE_HIDDEN_CHIP, g_rows, DS_MOE_HIDDEN_CHIP, kPf32L1ActWork + g * 9216u);
                }
                noc0_write_sync(c.dram_noc0[u], scr + DS_PF32_MVMUL_OUT2_OFF, kPf32L1ActWork, rg_u * 9216u);
            }
        }
    }
    sync_chip();

    // Stage-9A: Fused single-wave Phase-2 (w2[0..511] + w2[512..575] summed in-place before ONE NoC send & sync!)
    if (nc >= 20u) {
        const uint32_t max_u_wave = nc / 20u; // 6 on 120c -> 1 wave for all batch_n <= 6!
        for (uint32_t u_base = 0u; u_base < batch_n; u_base += max_u_wave) {
            const uint32_t rem_u = batch_n - u_base;
            const uint32_t u_wave = (rem_u > max_u_wave) ? max_u_wave : rem_u;
            const uint32_t wave_tasks = u_wave * 20u;
            if (rank < wave_tasks) {
                const uint32_t u_local = rank / 20u;
                const uint32_t r = rank - u_local * 20u;
                const uint32_t u = u_base + u_local;
                const uint32_t na = bp.n_act[u];
                const uint32_t rg_u = (na <= 1u) ? 1u : ((na + 7u) >> 3);
                const uint32_t h_bytes = (na <= 1u) ? 1152u : (rg_u * 9216u);
                const uint32_t send_bytes = na * 1024u;

                if (bp.slot_addrs[u] == 0u || na == 0u) {
                    if (send_bytes > 0u) memset((void *)DS_L1_SCRATCH_ADDR, 0, send_bytes);
                } else {
                    noc0_read_sync(c.dram_noc0[u], scr + DS_PF32_MVMUL_OUT2_OFF, kPf32L1ActWork, h_bytes);
                    if (na == 1u) {
                        run_mxfp4_pages_mvmul_batched(bp.slot_addrs[u], 360u + r * 8u, 8u, 2u, kPf32L1ActWork,
                                                      DS_L1_OUT_RING_ADDR, 1u);
                        memcpy((void *)DS_L1_SCRATCH_ADDR, (const void *)DS_L1_OUT_RING_ADDR, 1024u);
                        run_mxfp4_pages_mvmul_batched(bp.slot_addrs[u], 520u + r, 1u, 1u, kPf32L1ActWork + 1024u,
                                                      DS_L1_OUT_RING_ADDR, 1u);
                        add_f32_256_o2((float *)DS_L1_SCRATCH_ADDR, (const float *)DS_L1_OUT_RING_ADDR);
                    } else {
                        run_mxfp4_pages_mvmul_batched(bp.slot_addrs[u], 360u + r * 8u, 8u, 2u, kPf32L1ActWork,
                                                      DS_L1_OUT_RING_ADDR, na, 9216u);
                        pf32_pack_w2_active_o2((float *)DS_L1_SCRATCH_ADDR, (const float *)DS_L1_OUT_RING_ADDR, na,
                                               rg_u * 128u);
                        run_mxfp4_pages_mvmul_batched(bp.slot_addrs[u], 520u + r, 1u, 1u, kPf32L1ActWork + 8192u,
                                                      DS_L1_OUT_RING_ADDR, na, 9216u);
                        pf32_pack_w2_active_add_o2((float *)DS_L1_SCRATCH_ADDR, (const float *)DS_L1_OUT_RING_ADDR, na,
                                                   rg_u * 128u);
                    }
                }
                FENCE();
                if (u_local > 0u && send_bytes > 0u) {
                    noc0_write_sync(c.all_coords[r], DS_L1_SCRATCH_ADDR + u_local * 32768u, DS_L1_SCRATCH_ADDR,
                                    send_bytes);
                }
            }
            sync_chip();
            if (rank < 20u) {
                auto *acc = (float *)kPf32L1FfnChunkAcc;
                for (uint32_t u_local = 0u; u_local < u_wave; ++u_local) {
                    const uint32_t u = u_base + u_local;
                    const uint32_t na = bp.n_act[u];
                    const auto *s = (const float *)(DS_L1_SCRATCH_ADDR + u_local * 32768u);
                    for (uint32_t n = 0u; n < na; ++n) {
                        float *dst_r = acc + uint32_t(bp.act_rows[u][n]) * 256u;
                        const float *src_n = s + n * 256u;
                        for (uint32_t d = 0u; d < 256u; ++d) {
                            dst_r[d] += src_n[d];
                        }
                    }
                }
                FENCE();
            }
            sync_chip();
        }
        return;
    }

    // Fallback for <20-core libttsim (8-core simulator, exercises B1 + rg=1..4 MXFP4 cleanly!)
    const uint32_t p2_tasks = batch_n * 20u;
    for (uint32_t phase2 = 0u; phase2 < 2u; ++phase2) {
        for (uint32_t wbase = 0u; wbase < p2_tasks; wbase += nc) {
            const uint32_t grp = wbase + rank;
            if (grp < p2_tasks) {
                const uint32_t u = grp / 20u;
                const uint32_t r_chunk = grp - u * 20u;
                const uint32_t na = bp.n_act[u];
                const uint32_t rg_u = (na <= 1u) ? 1u : ((na + 7u) >> 3);
                if (bp.slot_addrs[u] != 0u && na > 0u) {
                    const uint32_t h_bytes = (na <= 1u) ? 1152u : (rg_u * 9216u);
                    noc0_read_sync(c.dram_noc0[u], scr + DS_PF32_MVMUL_OUT2_OFF, kPf32L1ActWork, h_bytes);
                    if (na == 1u) {
                        if (phase2 == 0u) {
                            run_mxfp4_pages_mvmul_batched(bp.slot_addrs[u], 360u + r_chunk * 8u, 8u, 2u,
                                                          kPf32L1ActWork, DS_L1_OUT_RING_ADDR, 1u);
                        } else {
                            run_mxfp4_pages_mvmul_batched(bp.slot_addrs[u], 520u + r_chunk, 1u, 1u,
                                                          kPf32L1ActWork + 1024u, DS_L1_OUT_RING_ADDR, 1u);
                        }
                        memcpy((void *)DS_L1_SCRATCH_ADDR, (const void *)DS_L1_OUT_RING_ADDR, 1024u);
                    } else {
                        if (phase2 == 0u) {
                            run_mxfp4_pages_mvmul_batched(bp.slot_addrs[u], 360u + r_chunk * 8u, 8u, 2u,
                                                          kPf32L1ActWork, DS_L1_OUT_RING_ADDR, na, 9216u);
                        } else {
                            run_mxfp4_pages_mvmul_batched(bp.slot_addrs[u], 520u + r_chunk, 1u, 1u,
                                                          kPf32L1ActWork + 8192u, DS_L1_OUT_RING_ADDR, na, 9216u);
                        }
                        pf32_pack_w2_active_o2((float *)DS_L1_SCRATCH_ADDR, (const float *)DS_L1_OUT_RING_ADDR, na,
                                               rg_u * 128u);
                    }
                    FENCE();
                    // Send packed [na][256] FP32 to Lead Core 0 at DS_L1_SCRATCH_ADDR + (grp-wbase)*32768?
                    // On 8c sim, 8 * 32768 = 256 KiB > 236 KiB; write to DRAM DS_PF32_AUX_OFF instead!
                    noc0_write_sync(c.dram_noc0[rank & 7u], scr + DS_PF32_AUX_OFF + (rank >> 3) * 32768u,
                                    DS_L1_SCRATCH_ADDR, na * 1024u);
                }
            }
            sync_chip();
            if (rank == 0u) {
                const uint32_t wend = ((wbase + nc) < p2_tasks) ? (wbase + nc) : p2_tasks;
                for (uint32_t g = wbase; g < wend; ++g) {
                    const uint32_t u = g / 20u;
                    const uint32_t r_chunk = g - u * 20u;
                    const uint32_t na = bp.n_act[u];
                    if (bp.slot_addrs[u] == 0u || na == 0u) continue;
                    const uint32_t lrank = g - wbase;
                    noc0_read_sync(c.dram_noc0[lrank & 7u], scr + DS_PF32_AUX_OFF + (lrank >> 3) * 32768u,
                                   DS_L1_SCRATCH_ADDR, na * 1024u);
                    for (uint32_t n = 0u; n < na; ++n) {
                        const uint32_t row = bp.act_rows[u][n];
                        const uint32_t ffn_off = scr + DS_PF32_FFN_ACC_OFF + (row >> 3) * (DS_DIM * 4u) + r_chunk * 1024u;
                        noc0_read_sync(c.dram_noc0[row & 7u], ffn_off, DS_L1_SCRATCH_ADDR + 0x10000u, 1024u);
                        auto *dst_c = (float *)(DS_L1_SCRATCH_ADDR + 0x10000u);
                        const auto *src_n = (const float *)(DS_L1_SCRATCH_ADDR + n * 1024u);
                        for (uint32_t d = 0u; d < 256u; ++d) dst_c[d] += src_n[d];
                        FENCE();
                        noc0_write_sync(c.dram_noc0[row & 7u], ffn_off, DS_L1_SCRATCH_ADDR + 0x10000u, 1024u);
                    }
                }
            }
            sync_chip();
        }
    }
}

// ============================================================================
// Top-Level DS_OP_STEP_PREFILL_32 (m_rows = 1..32, row_groups = 1..4)
//   Host stages:
//     - [m_rows, 5120] BF16 token embeddings in scr + DS_PF32_EMBED_IN_OFF (ch = r & 7, off = (r >> 3) * 10240)
//     - Engram L1/L14 [m_rows, 6144] BF16 in scr + DS_PF32_ENGRAM_L1_OFF / L14_OFF (ch = r & 7, off = (r >> 3) * 12288)
//   When flags & 1: runs B=1 LM Head on the FINAL row (r = m_rows - 1) and writes mb.argmax_token_id / mb.argmax_logit!
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_prefill_32(const DsStepMailbox &cmd, uint32_t n_layers,
                                                                  bool run_lm_head) {
    const volatile DsDecodeConfig &c = cfg_ro();
    volatile DsStepMailbox &mb = step_mb();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.scratch_dram_addr;
    const uint32_t pos_base = cmd.start_pos;
    const uint32_t m_rows = (cmd.m_rows == 0u) ? 1u : ((cmd.m_rows > DS_PF32_MAX_ROWS) ? DS_PF32_MAX_ROWS : cmd.m_rows);
    const bool bypass_host_dma = (cmd.flags & 2u) != 0u;
    const bool force_scalar_attn = (cmd.flags & 4u) != 0u;
    const bool fast_topk4 = (cmd.flags & DS_PF_FLAG_FAST_TOPK4) != 0u;

    uint32_t t_prev = wall_clock();
    uint64_t total_cyc = 0u;
    g_eth_cycles = 0u;
    g_attn_core_cycles = 0u;
    g_attn_qa_cycles = 0u;
    g_attn_qb_cycles = 0u;
    g_attn_wo_cycles = 0u;
    g_mxfp4_exp_cycles = 0u;
    g_mxfp4_mm_cycles = 0u;
    uint64_t host_wait_cyc = 0u;
    uint64_t hc_cyc = 0u;
    uint64_t attn_cyc = 0u;
    uint64_t router_cyc = 0u;
    uint64_t shared_cyc = 0u;
    uint64_t mxfp4_cyc = 0u;
    uint64_t engram_cyc = 0u;
    uint64_t lmhead_cyc = 0u;

    // 0. Expand host-staged [m_rows, 5120] BF16 in DS_PF32_EMBED_IN_OFF -> 4-stream DS_PF32_X_STREAMS_OFF (parallel!)
    for (uint32_t r = rank; r < m_rows; r += nc) {
        const uint32_t ch = r & 7u;
        const uint32_t r_ch = r >> 3;
        noc0_read_sync(c.dram_noc0[ch], scr + DS_PF32_EMBED_IN_OFF + r_ch * (DS_DIM * 2u), DS_L1_SCRATCH_ADDR,
                       DS_DIM * 2u);
        for (uint32_t s = 1u; s < 4u; ++s) {
            memcpy((void *)(DS_L1_SCRATCH_ADDR + s * DS_DIM * 2u), (const void *)DS_L1_SCRATCH_ADDR, DS_DIM * 2u);
        }
        FENCE();
        noc0_write_sync(c.dram_noc0[ch], scr + DS_PF32_X_STREAMS_OFF + r_ch * (4u * DS_DIM * 2u), DS_L1_SCRATCH_ADDR,
                        4u * DS_DIM * 2u);
    }
    sync_chip();

    auto &cur_pre = g_pf32_cur_pre;
    for (uint32_t r = 0u; r < m_rows; ++r) {
        cur_pre[r][0] = 1.0f;
        cur_pre[r][1] = 0.0f;
        cur_pre[r][2] = 0.0f;
        cur_pre[r][3] = 0.0f;
    }

    for (uint32_t l = 0u; l < n_layers; ++l) {
        const volatile DsLayerDesc &ld = layer_desc(l);

        // 0a. DSpark hook: layers 37, 38, 39 save mean-of-4-streams for ALL m_rows positions in parallel!
        if (l >= 37u && l <= 39u && c.dspark_hidden_ring_dram_addr != 0u) {
            for (uint32_t r = rank; r < m_rows; r += nc) {
                noc0_read_sync(c.dram_noc0[r & 7u], scr + DS_PF32_X_STREAMS_OFF + (r >> 3) * (4u * DS_DIM * 2u),
                               DS_L1_SCRATCH_ADDR, 4u * DS_DIM * 2u);
                const auto *s0 = (const uint16_t *)(DS_L1_SCRATCH_ADDR + 0u * DS_DIM * 2u);
                const auto *s1 = (const uint16_t *)(DS_L1_SCRATCH_ADDR + 1u * DS_DIM * 2u);
                const auto *s2 = (const uint16_t *)(DS_L1_SCRATCH_ADDR + 2u * DS_DIM * 2u);
                const auto *s3 = (const uint16_t *)(DS_L1_SCRATCH_ADDR + 3u * DS_DIM * 2u);
                auto *mean_stg = (uint16_t *)(DS_L1_SCRATCH_ADDR + 4u * DS_DIM * 2u);
                for (uint32_t d = 0u; d < DS_DIM; ++d) {
                    const float mv = 0.25f * ((ds_math::bf16_to_f32(s0[d]) + ds_math::bf16_to_f32(s1[d])) +
                                              (ds_math::bf16_to_f32(s2[d]) + ds_math::bf16_to_f32(s3[d])));
                    mean_stg[d] = ds_math::f32_to_bf16(mv);
                }
                FENCE();
                const uint32_t hslot = (pos_base + r) % DS_SWA_RING;
                const uint32_t haddr =
                    c.dspark_hidden_ring_dram_addr + (hslot >> 3) * (3u * DS_DIM * 2u) + (l - 37u) * (DS_DIM * 2u);
                noc0_write_sync(c.dram_noc0[hslot & 7u], haddr, DS_L1_SCRATCH_ADDR + 4u * DS_DIM * 2u, DS_DIM * 2u);
            }
            sync_chip();
        }

        // 0b. Optional Engram residual injection (layers 1 & 14)
        if ((ld.flags & DS_LAYER_FLAG_HAS_ENGRAM) != 0u) {
            const uint32_t ts = wall_clock();
            pf32_run_engram_layer(l, m_rows);
            if (rank == 0u) engram_cyc += uint64_t(wall_clock() - ts);
        }

        // 1. Batched Pre-Attention Sinkhorn + RMSNorm (reads fn[24, 20480] ONCE for all m_rows <= 32!)
        {
            const uint32_t ts = wall_clock();
            pf32_run_hc_mixes_and_norm(ld.hc_attn_addr, m_rows, cur_pre, g_pf32_sub_pre, g_pf32_sub_post,
                                       g_pf32_sub_comb);
            if (rank == 0u) hc_cyc += uint64_t(wall_clock() - ts);
        }

        // 2. Causal MLA Attention + Far-KV Compressors + ERISC1 AR -> strip-major DS_PF32_MVMUL_OUT_OFF
        {
            const uint32_t ts = wall_clock();
            const uint32_t e0 = g_eth_cycles;
            pf32_run_layer_attn(l, pos_base, m_rows, DS_PF32_HNORM_OFF, force_scalar_attn);
            if (rank == 0u) {
                const uint32_t dt = wall_clock() - ts;
                const uint32_t de = g_eth_cycles - e0;
                attn_cyc += uint64_t((dt > de) ? (dt - de) : 0u);
            }
        }

        // 3. Batched Post-Attention Sinkhorn residual update (reads strip-major wo_b output!)
        {
            const uint32_t ts = wall_clock();
            pf32_apply_hc_post(scr + DS_PF32_MVMUL_OUT_OFF, m_rows, g_pf32_sub_post, g_pf32_sub_comb, true);
            for (uint32_t r = 0u; r < m_rows; ++r) {
                for (uint32_t i = 0u; i < 4u; ++i) {
                    cur_pre[r][i] = g_pf32_sub_pre[r][i];
                }
            }
            if (rank == 0u) hc_cyc += uint64_t(wall_clock() - ts);
        }

        // 4. Batched Pre-FFN Sinkhorn + RMSNorm (reads fn[24, 20480] ONCE for all m_rows <= 32!)
        {
            const uint32_t ts = wall_clock();
            pf32_run_hc_mixes_and_norm(ld.hc_ffn_addr, m_rows, cur_pre, g_pf32_sub_pre, g_pf32_sub_post,
                                       g_pf32_sub_comb);
            if (rank == 0u) hc_cyc += uint64_t(wall_clock() - ts);
        }

        // 5. Router (tile h_norm ONCE into DS_L1_X_ACT_ADDR for Router + Shared w1/w3!)
        uint32_t n_uniq_layer = 0u;
        {
            const uint32_t ts = wall_clock();
            pf32_tile_x_rg_from_dram(scr + DS_PF32_HNORM_OFF, DS_DIM * 2u, 0u, m_rows, DS_DIM, DS_L1_X_ACT_ADDR);
            pf32_mvmul_core(ld.router_gate_addr, DS_NUM_EXPERTS, DS_DIM, m_rows, DS_L1_X_ACT_ADDR, DS_L1_SCRATCH_ADDR,
                            rank, nc, false);
            sync_chip();

            struct alignas(16) Pf32RouterRowRes {
                uint16_t picks[DS_TOP_K];
                uint16_t _pad[2];
                float weights[DS_TOP_K];
            };
            static_assert(sizeof(Pf32RouterRowRes) == 48u, "Pf32RouterRowRes must be 48 B");
            constexpr uint32_t kRtrResL1 = DS_L1_SCRATCH_ADDR + 0x10000u;

            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[0], ld.router_bias_addr, DS_L1_HC4_STREAMS_ADDR, DS_NUM_EXPERTS * 4u);
                noc0_mcast_all(DS_L1_HC4_STREAMS_ADDR, DS_L1_HC4_STREAMS_ADDR, DS_NUM_EXPERTS * 4u, false);
                noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, m_rows * DS_NUM_EXPERTS * 4u, false);
            }
            sync_chip();

            for (uint32_t r = rank; r < m_rows; r += nc) {
                auto *rr = (Pf32RouterRowRes *)(kRtrResL1 + r * 48u);
                router_score_row_o2((const float *)DS_L1_SCRATCH_ADDR, (const float *)DS_L1_HC4_STREAMS_ADDR, r,
                                    m_rows, DS_NUM_EXPERTS, DS_TOP_K, (float *)(DS_L1_SCRATCH_ADDR + 0x14000u),
                                    rr->picks, rr->weights, fast_topk4);
                FENCE();
                if (rank > 0u) {
                    noc0_write_sync(c.lead_coord, kRtrResL1 + r * 48u, kRtrResL1 + r * 48u, 48u);
                }
            }
            sync_chip();

            if (rank == 0u) {
                auto *rout = (DsPf32RouterOut *)(DS_L1_SCRATCH_ADDR + 0x18000u);
                memset((void *)rout, 0, sizeof(DsPf32RouterOut));
                uint32_t n_u = 0u;
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const auto *rr = (const Pf32RouterRowRes *)(kRtrResL1 + r * 48u);
                    for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                        const uint16_t eid = rr->picks[k];
                        rout->router_picks[r][k] = eid;
                        rout->router_weights[r][k] = rr->weights[k];
                        if (eid >= DS_NUM_EXPERTS || rr->weights[k] == 0.0f) continue;
                        bool found = false;
                        for (uint32_t u = 0u; u < n_u; ++u) {
                            if (rout->unique_experts[u] == eid) {
                                found = true;
                                break;
                            }
                        }
                        if (!found && n_u < DS_PF32_MAX_UNIQ) {
                            rout->unique_experts[n_u++] = eid;
                        }
                    }
                }
                for (uint32_t i = 0u; i < n_u; ++i) {
                    for (uint32_t j = i + 1u; j < n_u; ++j) {
                        if (rout->unique_experts[j] < rout->unique_experts[i]) {
                            const uint16_t tmp = rout->unique_experts[i];
                            rout->unique_experts[i] = rout->unique_experts[j];
                            rout->unique_experts[j] = tmp;
                        }
                    }
                }
                const uint32_t rseq = mb.router_seq + 1u;
                rout->router_seq = rseq;
                rout->router_layer = l;
                rout->num_unique_experts = n_u;
                rout->m_rows = m_rows;
                n_uniq_layer = n_u;
                FENCE();

                // Save router_out to ch0 DRAM (for fallback/ttsim AND for Lead Core 0's own Stage-7 lookup!)
                noc0_write_sync(c.dram_noc0[0], scr + DS_PF32_EXCHANGE_OFF, DS_L1_SCRATCH_ADDR + 0x18000u,
                                sizeof(DsPf32RouterOut));

                // Push h_norm[m_rows, 5120] + DsPf32RouterOut over VC3 PCIe Host DMA on Chip 0 Lead Core 0!
                if (c.chip_rank == 0u && c.host_dma_pcie_noc0 != 0u) {
                    for (uint32_t r0 = 0u; r0 < m_rows; r0 += 8u) {
                        const uint32_t nr = ((m_rows - r0) > 8u) ? 8u : (m_rows - r0);
                        uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
                        for (uint32_t i = 0u; i < nr; ++i) {
                            const uint32_t rr = r0 + i;
                            noc0_read_chunked(c.dram_noc0[rr & 7u], scr + DS_PF32_HNORM_OFF + (rr >> 3) * (DS_DIM * 2u),
                                              DS_L1_SCRATCH_ADDR + 0x20000u + i * (DS_DIM * 2u), DS_DIM * 2u, 0u, 0u,
                                              rd_i);
                        }
                        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 0u)) {
                        }
                        FENCE();
                        const uint32_t off = r0 * DS_DIM * 2u;
                        const uint32_t lo = c.host_dma_noc_lo + off;
                        const uint32_t hi = c.host_dma_noc_hi + ((lo < c.host_dma_noc_lo) ? 1u : 0u);
                        noc0_write_sync_64(c.host_dma_pcie_noc0, lo, hi, DS_L1_SCRATCH_ADDR + 0x20000u,
                                           nr * DS_DIM * 2u);
                    }
                    const uint32_t rtr_lo = c.host_dma_noc_lo + DS_PF32_HOST_DMA_RTR_OFF;
                    const uint32_t rtr_hi = c.host_dma_noc_hi + ((rtr_lo < c.host_dma_noc_lo) ? 1u : 0u);
                    noc0_write_sync_64(c.host_dma_pcie_noc0, rtr_lo, rtr_hi, DS_L1_SCRATCH_ADDR + 0x18000u,
                                       sizeof(DsPf32RouterOut));
                }

                mb.router_layer = l;
                mb.num_unique_experts = n_u;
                mb.next_layer_hint_cnt = 0u;
                FENCE();
                mb.router_seq = rseq;
                FENCE();
            }
            sync_chip();
            if (rank == 0u) router_cyc += uint64_t(wall_clock() - ts);
        }

        // 6. Shared Expert (fused w1/w3 72 cores -> 144 KiB in DS_L1_SCRATCH_ADDR, parallel SwiGLU, w2 -> FFN acc!)
        //    Overlapped with host slot lookup + Zen-5 AVX-512 cold experts!
        {
            const uint32_t ts = wall_clock();
            const uint32_t dense_wfmt = (ld.flags & DS_LAYER_FLAG_BFP4_DENSE) ? 1u : 0u;
            if (nc >= 72u) {
                if (rank < 36u) {
                    pf32_mvmul_core(ld.shared_w1_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, m_rows, DS_L1_X_ACT_ADDR,
                                    DS_L1_SCRATCH_ADDR, rank, 36u, false, dense_wfmt);
                } else if (rank < 72u) {
                    pf32_mvmul_core(ld.shared_w3_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, m_rows, DS_L1_X_ACT_ADDR,
                                    DS_L1_SCRATCH_ADDR + 0x14000u, rank - 36u, 36u, false, dense_wfmt);
                }
                sync_chip();
            } else {
                pf32_mvmul_core(ld.shared_w1_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, m_rows, DS_L1_X_ACT_ADDR,
                                DS_L1_SCRATCH_ADDR, rank, nc, false, dense_wfmt);
                sync_chip();
                pf32_mvmul_core(ld.shared_w3_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, m_rows, DS_L1_X_ACT_ADDR,
                                DS_L1_SCRATCH_ADDR + 0x14000u, rank, nc, false, dense_wfmt);
                sync_chip();
            }
            if (rank == 0u) {
                noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, 0x28000u, false);
            }
            sync_chip();
            for (uint32_t r = rank; r < m_rows; r += nc) {
                auto *h_sh = (uint16_t *)(DS_L1_HC4_STREAMS_ADDR + 0x1000u);
                shared_swiglu_row_o2((const float *)DS_L1_SCRATCH_ADDR,
                                     (const float *)(DS_L1_SCRATCH_ADDR + 0x14000u), r, m_rows, h_sh,
                                     DS_MOE_HIDDEN_CHIP);
                FENCE();
                noc0_write_sync(c.dram_noc0[r & 7u], scr + DS_PF32_AUX_OFF + (r >> 3) * 16384u,
                                DS_L1_HC4_STREAMS_ADDR + 0x1000u, DS_MOE_HIDDEN_CHIP * 2u);
            }
            sync_chip();

            pf32_tile_x_rg_from_dram(scr + DS_PF32_AUX_OFF, 16384u, 0u, m_rows, DS_MOE_HIDDEN_CHIP, DS_L1_X_ACT_ADDR);
            pf32_mvmul_core(ld.shared_w2_addr, DS_DIM, DS_MOE_HIDDEN_CHIP, m_rows, DS_L1_X_ACT_ADDR,
                            scr + DS_PF32_MVMUL_OUT_OFF, rank, nc, true, dense_wfmt);
            sync_chip();

            // Initialize FFN accumulator from strip-major shared_w2 (in-L1 on cores 0..19 if nc>=20, else DRAM)
            const uint32_t strip_b = m_rows * 64u;
            const uint32_t vc = rank & 3u;
            if (nc >= 20u) {
                if (rank < 20u) {
                    const uint32_t st0 = rank * 16u;
                    uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
                    for (uint32_t s = 0u; s < 16u; ++s) {
                        const uint32_t gs = st0 + s;
                        noc0_read_chunked(c.dram_noc0[gs & 7u], scr + DS_PF32_MVMUL_OUT_OFF + (gs >> 3) * strip_b,
                                          DS_L1_SCRATCH_ADDR + s * strip_b, strip_b, 0u, vc, rd_i);
                    }
                    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 0u)) {
                    }
                    FENCE();
                    auto *acc = (float *)kPf32L1FfnChunkAcc;
                    const auto *src_sm = (const float *)DS_L1_SCRATCH_ADDR;
                    for (uint32_t st = 0u; st < 16u; ++st) {
                        for (uint32_t b = 0u; b < m_rows; ++b) {
                            memcpy((void *)(acc + b * 256u + st * 16u), (const void *)(src_sm + (st * m_rows + b) * 16u),
                                   64u);
                        }
                    }
                    FENCE();
                }
            } else {
                for (uint32_t chunk = rank; chunk < 20u; chunk += nc) {
                    const uint32_t st0 = chunk * 16u;
                    uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
                    for (uint32_t s = 0u; s < 16u; ++s) {
                        const uint32_t gs = st0 + s;
                        noc0_read_chunked(c.dram_noc0[gs & 7u], scr + DS_PF32_MVMUL_OUT_OFF + (gs >> 3) * strip_b,
                                          DS_L1_SCRATCH_ADDR + s * strip_b, strip_b, 0u, vc, rd_i);
                    }
                    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 0u)) {
                    }
                    FENCE();
                    const auto *src_sm = (const float *)DS_L1_SCRATCH_ADDR;
                    auto *row_tmp = (float *)(DS_L1_SCRATCH_ADDR + 0x10000u);
                    for (uint32_t b = 0u; b < m_rows; ++b) {
                        for (uint32_t st = 0u; st < 16u; ++st) {
                            memcpy((void *)(row_tmp + st * 16u), (const void *)(src_sm + (st * m_rows + b) * 16u), 64u);
                        }
                        FENCE();
                        noc0_write_sync(c.dram_noc0[b & 7u],
                                        scr + DS_PF32_FFN_ACC_OFF + (b >> 3) * (DS_DIM * 4u) + chunk * 1024u,
                                        DS_L1_SCRATCH_ADDR + 0x10000u, 1024u);
                    }
                }
            }
            sync_chip();
            if (rank == 0u) shared_cyc += uint64_t(wall_clock() - ts);
        }

        // 7. Load untiled h_norm[m_rows, 5120] -> kPf32L1HNormBase (0x040000..0x090000) & wait for slots_ready_seq!
        uint32_t target_seq = 0u;
        bool has_cpu_miss = false;
        uint32_t n_hit_total = 0u;
        if (rank == 0u) {
            // Load untiled h_norm[m_rows, 5120] into kPf32L1HNormBase and mcast ONCE to all cores!
            uint32_t rd_h = PHYS_RD32(kNoc0RdResp);
            for (uint32_t r = 0u; r < m_rows; ++r) {
                noc0_read_chunked(c.dram_noc0[r & 7u], scr + DS_PF32_HNORM_OFF + (r >> 3) * (DS_DIM * 2u),
                                  kPf32L1HNormBase + r * DS_DIM * 2u, DS_DIM * 2u, 0u, 0u, rd_h);
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_h) < 0 || !noc_id_idle(kNoc0, 0u)) {
            }
            FENCE();
            noc0_mcast_all(kPf32L1HNormBase, kPf32L1HNormBase, m_rows * DS_DIM * 2u, false);

            if (!bypass_host_dma) {
                const uint32_t t_w0 = wall_clock();
                target_seq = mb.router_seq;
                while (mb.slots_ready_seq != target_seq) {
                    FENCE();
                }
                host_wait_cyc += (wall_clock() - t_w0);
                has_cpu_miss = (c.chip_rank == 0u && mb.cpu_miss_active != 0u);
            }

            // Read back DsPf32RouterOut & host-written DsPf32SlotsIn from ch0 DRAM!
            noc0_read_sync(c.dram_noc0[0], scr + DS_PF32_EXCHANGE_OFF, DS_L1_SCRATCH_ADDR, sizeof(DsPf32RouterOut));
            noc0_read_sync(c.dram_noc0[0], scr + DS_PF32_SLOTS_IN_OFF, DS_L1_SCRATCH_ADDR + 0x1000u,
                           sizeof(DsPf32SlotsIn));
            const auto *rout = (const DsPf32RouterOut *)DS_L1_SCRATCH_ADDR;
            const auto *sin = (const DsPf32SlotsIn *)(DS_L1_SCRATCH_ADDR + 0x1000u);

            // Compact hit-only experts into DS_L1_SCRATCH_ADDR + 0x2000u (up to 32 Pf32BatchPlans = 32 KiB)
            uint32_t n_hit = 0u;
            uint32_t cur_bn = 0u;
            auto *plans = (Pf32BatchPlan *)(DS_L1_SCRATCH_ADDR + 0x2000u);
            uint32_t n_batches = 0u;
            for (uint32_t u = 0u; u < n_uniq_layer; ++u) {
                const bool missing = ((sin->missing_mask[u >> 5] & (1u << (u & 31u))) != 0u);
                const uint32_t addr = missing ? 0u : sin->slot_addrs[u];
                if (addr == 0u) continue;
                if (cur_bn == 0u) {
                    memset((void *)&plans[n_batches], 0, sizeof(Pf32BatchPlan));
                }
                Pf32BatchPlan &bp = plans[n_batches];
                bp.slot_addrs[cur_bn] = addr;
                const uint16_t eid = rout->unique_experts[u];
                uint8_t na = 0u;
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                        if (rout->router_picks[r][k] == eid && rout->router_weights[r][k] != 0.0f) {
                            bp.act_rows[cur_bn][na] = uint8_t(r);
                            bp.act_w[cur_bn][na] = rout->router_weights[r][k];
                            ++na;
                            break;
                        }
                    }
                }
                bp.n_act[cur_bn] = na;
                ++n_hit;
                ++cur_bn;
                if (cur_bn == 6u) {
                    ++n_batches;
                    cur_bn = 0u;
                }
            }
            if (cur_bn > 0u) {
                ++n_batches;
            }
            n_hit_total = n_hit;
            // Save compacted plans to ch0 DRAM at DS_PF32_EXCHANGE_OFF + 0x2000u so DS_L1_SCRATCH_ADDR is free!
            if (n_batches > 0u) {
                FENCE();
                noc0_write_sync(c.dram_noc0[0], scr + DS_PF32_EXCHANGE_OFF + 0x2000u, DS_L1_SCRATCH_ADDR + 0x2000u,
                                n_batches * sizeof(Pf32BatchPlan));
            }
            *(volatile uint32_t *)DS_L1_SCALAR_ADDR = n_hit_total;
            FENCE();
            noc0_mcast_all(DS_L1_SCALAR_ADDR, DS_L1_SCALAR_ADDR, 16u, false);
        }
        sync_chip();
        n_hit_total = *(const volatile uint32_t *)DS_L1_SCALAR_ADDR;

        // 8. Execute all hit MXFP4 experts in batches of up to 6!
        {
            const uint32_t ts = wall_clock();
            uint32_t b_idx = 0u;
            for (uint32_t u0 = 0u; u0 < n_hit_total; u0 += 6u, ++b_idx) {
                const uint32_t bn = ((n_hit_total - u0) > 6u) ? 6u : (n_hit_total - u0);
                if (rank == 0u) {
                    noc0_read_sync(c.dram_noc0[0], scr + DS_PF32_EXCHANGE_OFF + 0x2000u + b_idx * sizeof(Pf32BatchPlan),
                                   DS_L1_SCALAR_ADDR, sizeof(Pf32BatchPlan));
                    noc0_mcast_all(DS_L1_SCALAR_ADDR, DS_L1_SCALAR_ADDR, sizeof(Pf32BatchPlan), false);
                }
                sync_chip();
                const auto &bp = *(const Pf32BatchPlan *)DS_L1_SCALAR_ADDR;
                pf32_run_mxfp4_batch(bp, bn);
            }
            if (rank == 0u) mxfp4_cyc += uint64_t(wall_clock() - ts);
        }

        // 9. Stage-10A: 20-Core Parallel Zen-5 Cold-Miss Fold directly into kPf32L1FfnChunkAcc + Single Flush!
        if (rank == 0u) {
            if (has_cpu_miss) {
                const uint32_t t_w0 = wall_clock();
                while (mb.cpu_miss_seq != target_seq) {
                    FENCE();
                }
                host_wait_cyc += (wall_clock() - t_w0);
            }
            *(volatile uint32_t *)DS_L1_SCALAR_ADDR = has_cpu_miss ? 1u : 0u;
            FENCE();
            noc0_mcast_all(DS_L1_SCALAR_ADDR, DS_L1_SCALAR_ADDR, 16u, false);
        }
        sync_chip();
        const bool layer_has_cpu_miss = (*(const volatile uint32_t *)DS_L1_SCALAR_ADDR != 0u);

        if (nc >= 20u) {
            if (rank < 20u) {
                if (layer_has_cpu_miss) {
                    const uint32_t vc = rank & 3u;
                    uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        noc0_read_chunked(c.dram_noc0[0],
                                          scr + DS_PF32_CPU_MISS_OUT_OFF + (r * DS_DIM + rank * 256u) * 4u,
                                          DS_L1_MXFP4_EXP_ADDR + r * 1024u, 1024u, 0u, vc, rd_i);
                    }
                    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 0u)) {
                    }
                    FENCE();
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        add_f32_256_o2((float *)(kPf32L1FfnChunkAcc + r * 1024u),
                                       (const float *)(DS_L1_MXFP4_EXP_ADDR + r * 1024u));
                    }
                    FENCE();
                }
                uint32_t wr_i = PHYS_RD32(kNoc0WrAck);
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    while ((int32_t)(wr_i - PHYS_RD32(kNoc0WrAck)) >= 8) {
                    }
                    noc0_write_async(c.dram_noc0[r & 7u],
                                     scr + DS_PF32_FFN_ACC_OFF + (r >> 3) * (DS_DIM * 4u) + rank * 1024u,
                                     kPf32L1FfnChunkAcc + r * 1024u, 1024u, 9u);
                    ++wr_i;
                }
                noc0_wait_wr_ack(wr_i, 9u);
            }
            sync_chip();
        } else {
            if (rank == 0u && layer_has_cpu_miss) {
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const uint32_t ffn_off = scr + DS_PF32_FFN_ACC_OFF + (r >> 3) * (DS_DIM * 4u);
                    noc0_read_sync(c.dram_noc0[r & 7u], ffn_off, DS_L1_SCRATCH_ADDR, DS_DIM * 4u);
                    noc0_read_sync(c.dram_noc0[0], scr + DS_PF32_CPU_MISS_OUT_OFF + r * DS_DIM * 4u,
                                   DS_L1_SCRATCH_ADDR + 0x8000u, DS_DIM * 4u);
                    add_f32_o2((float *)DS_L1_SCRATCH_ADDR, (const float *)(DS_L1_SCRATCH_ADDR + 0x8000u), DS_DIM);
                    FENCE();
                    noc0_write_sync(c.dram_noc0[r & 7u], ffn_off, DS_L1_SCRATCH_ADDR, DS_DIM * 4u);
                }
            }
            sync_chip();
        }

        pf32_all_reduce_rows_dram(scr + DS_PF32_FFN_ACC_OFF, m_rows);
        {
            const uint32_t ts = wall_clock();
            pf32_apply_hc_post(scr + DS_PF32_FFN_ACC_OFF, m_rows, g_pf32_sub_post, g_pf32_sub_comb, false);
            for (uint32_t r = 0u; r < m_rows; ++r) {
                for (uint32_t i = 0u; i < 4u; ++i) {
                    cur_pre[r][i] = g_pf32_sub_pre[r][i];
                }
            }
            if (rank == 0u) hc_cyc += uint64_t(wall_clock() - ts);
        }
        if (rank == 0u) {
            const uint32_t now = wall_clock();
            total_cyc += uint64_t(uint32_t(now - t_prev));
            t_prev = now;
        }
    }

    // 10. Optional Final Collapse + Final RMSNorm + 4-Chip 129K LM Head on LAST row (r = m_rows - 1, B=1 fast!)
    if (run_lm_head) {
        const uint32_t ts = wall_clock();
        if (rank == 0u) {
            const uint32_t last_r = m_rows - 1u;
            noc0_read_sync(c.dram_noc0[0], c.final_norm_dram_addr, DS_L1_NORM_W_ADDR, DS_DIM * 4u);
            noc0_read_sync(c.dram_noc0[last_r & 7u], scr + DS_PF32_X_STREAMS_OFF + (last_r >> 3) * (4u * DS_DIM * 2u),
                           DS_L1_Y_ADDR, 4u * DS_DIM * 2u);
            const auto *fnw = (const float *)DS_L1_NORM_W_ADDR;
            const auto *s0 = (const uint16_t *)(DS_L1_Y_ADDR + 0u * DS_DIM * 2u);
            const auto *s1 = (const uint16_t *)(DS_L1_Y_ADDR + 1u * DS_DIM * 2u);
            const auto *s2 = (const uint16_t *)(DS_L1_Y_ADDR + 2u * DS_DIM * 2u);
            const auto *s3 = (const uint16_t *)(DS_L1_Y_ADDR + 3u * DS_DIM * 2u);
            auto *tmp_f32 = (float *)DS_L1_SCRATCH_ADDR;
            float sum_sq = 0.0f;
            for (uint32_t d = 0u; d < DS_DIM; ++d) {
                const float v = cur_pre[last_r][0] * ds_math::bf16_to_f32(s0[d]) +
                                cur_pre[last_r][1] * ds_math::bf16_to_f32(s1[d]) +
                                cur_pre[last_r][2] * ds_math::bf16_to_f32(s2[d]) +
                                cur_pre[last_r][3] * ds_math::bf16_to_f32(s3[d]);
                const float vb = ds_math::bf16_to_f32(ds_math::f32_to_bf16(v));
                tmp_f32[d] = vb;
                sum_sq += vb * vb;
            }
            const float inv_rms = ds_math::fast_rsqrt(sum_sq * (1.0f / float(DS_DIM)) + 1.0e-20f);
            auto *hn = (uint16_t *)DS_L1_X_ACT_ADDR;
            for (uint32_t d = 0u; d < DS_DIM; ++d) {
                hn[d] = ds_math::f32_to_bf16(tmp_f32[d] * inv_rms * fnw[d]);
            }
            FENCE();
            noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, DS_DIM * 2u, false);
        }
        sync_chip();

        run_lm_head_multi(1u);
        if (rank == 0u) lmhead_cyc += uint64_t(wall_clock() - ts);
    }

    if (rank == 0u) {
        const uint32_t now = wall_clock();
        total_cyc += uint64_t(uint32_t(now - t_prev));
        mb.total_cycles = uint32_t(total_cyc);
        mb.eth_cycles = g_eth_cycles;
        mb.host_wait_cycles = uint32_t(host_wait_cyc);
        const uint64_t overhead = uint64_t(g_eth_cycles) + host_wait_cyc;
        mb.compute_cycles = (total_cyc > overhead) ? uint32_t(total_cyc - overhead) : 0u;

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
        pr.wait_cycles = host_wait_cyc;
        pr.total_cycles = total_cyc;
        pr.mxfp4_exp_cycles = g_mxfp4_exp_cycles;
        pr.mxfp4_mm_cycles = g_mxfp4_mm_cycles;
        pr.attn_qa_cycles = g_attn_qa_cycles;
        pr.attn_qb_cycles = g_attn_qb_cycles;
        pr.attn_wo_cycles = g_attn_wo_cycles;
        FENCE();
    }
    sync_chip();
}

// ============================================================================
// Stage-12A: Layer-by-Layer 1024-Row Batched MoE Prefill (DS_OP_STEP_PREFILL_256)
//   - Dense + Attn + Engram + Router + Shared MLP execute in 32-row chunks
//     (zero-copy slice into 8-ch striped DS_PF256_* DRAM buffers).
//   - Routed MoE (both GDDR6 MXFP4 hits and Zen-5 AVX-512 cold misses) executes
//     ONCE per layer across ALL total_rows (1..1024), cutting hot & cold expert
//     weight reads by up to 32x!
//   - L1 map inside 0x040000..0x0C0000 (512 KiB) during pf256_run_mxfp4_batch:
//       0x040000..0x068000 (160 KiB): kPf256L1ActWork (tiled X <= 16 rows / h_u <= 32 rows)
//       0x068000..0x080000 ( 96 KiB): kPf256L1HStg (SwiGLU BF16 output [1536][32] per super-block; Stage-33D!)
//       0x080000..0x0C0000 (256 KiB): kPf256L1FfnChunkAcc ([256][256] FP32 in-L1 for <=256 rows/shard,
//                                     or 32-row DRAM RMW staging buffer for overflow rows!)
//     Compact CSR batch (Pf256BatchMeta 64 B + act_rows[<=2048] + act_w[<=2048] <= 12,352 B)
//     resides at DS_L1_HC4_STREAMS_ADDR (16 KiB).
// ============================================================================
constexpr uint32_t kPf256L1ActWork     = DS_L1_X_ACT_ADDR;            // 0x040000 (160 KiB)
constexpr uint32_t kPf256L1HStg        = DS_L1_X_ACT_ADDR + 0x28000u; // 0x068000 ( 96 KiB = 1,536 rows * 64 B)
constexpr uint32_t kPf256HStgMaxRows   = 1536u;
constexpr uint32_t kPf256L1FfnChunkAcc = DS_L1_X_ACT_ADDR + 0x40000u; // 0x080000 (256 KiB)

// Stage-35 Rev2: 342-slot/core (6 shards x 342 = 2,052 >= 2,048 rows) in-L1 sharded ffn_acc across 4 disjoint L1 segments:
//   slots   0..255 (256 KiB): [0x080000..0x0C0000) kPf256L1FfnChunkAcc
//   slots 256..287 ( 32 KiB): [0x114000..0x11C000) top half of DS_L1_OUT_RING_ADDR (Phase 1 <= 4K, Phase 2 <= 32K)
//   slots 288..319 ( 32 KiB): [0x177000..0x17F000) reserved L1 gap above TRISC2 (0x177000) and below nc_tramp (0x17F000)
//   slots 320..341 ( 22 KiB): [0x032800..0x038000) reserved L1 gap above kPf256L1BatchRows (0x032800) and below DS_L1_CFG_ADDR
static inline uint32_t pf256_l1_acc_slot_addr(uint32_t slot) {
    if (slot < 256u) return kPf256L1FfnChunkAcc + slot * 1024u;
    if (slot < 288u) return (DS_L1_OUT_RING_ADDR + 0x8000u) + (slot - 256u) * 1024u;
    if (slot < 320u) return 0x177000u + (slot - 288u) * 1024u;
    return 0x032800u + (slot - 320u) * 1024u;
}

constexpr uint32_t kPf256MaxBatchAct   = 6u * DS_PF256_MAX_ROWS;         // 12,288 (never splits 6-expert batches!)
constexpr uint32_t kPf256MaxBatches    = 128u;
constexpr uint32_t kPf256PlansMetaOff  = DS_PF256_PLANS_OFF;            // ch0 +0x00000 ( 8 KiB: Pf256BatchMeta[128])
constexpr uint32_t kPf256PlansRowsOff  = DS_PF256_PLANS_OFF + 0x02000u; // ch0 +0x02000 (32 KiB: uint16_t[16384])
constexpr uint32_t kPf256PlansWOff     = DS_PF256_PLANS_OFF + 0x0A000u; // ch0 +0x0A000 (64 KiB: float[16384])
constexpr uint32_t kPf256L1BatchMeta   = DS_L1_HC4_STREAMS_ADDR;            // 0x03C000 (   64 B)
constexpr uint32_t kPf256L1BatchRows   = 0x02C800u;                         // [0x02C800..0x032800) = 24,576 B (12,288 x u16)
constexpr uint32_t kPf256L1BatchW      = DS_L1_HC4_STREAMS_ADDR + 0x2000u;  // [0x03E000..0x040000) =  8,192 B (per-expert <=2048 f32)

struct alignas(64) Pf256BatchMeta {
    uint32_t slot_addrs[6]; // 24 B
    uint16_t n_act[6];      // 12 B (0..2048)
    uint16_t csr_off[6];    // 12 B (batch-local offset into batch_rows / batch_w)
    uint16_t batch_n;       //  2 B (1..6)
    uint16_t batch_act;     //  2 B (sum of n_act[0..batch_n-1], <= 12288)
    uint32_t csr_base;      //  4 B (32-entry aligned offset in layer CSR -> 64B-aligned DRAM reads)
    uint32_t _pad[2];       //  8 B -> 64 B exact
};
static_assert(sizeof(Pf256BatchMeta) == 64u, "Pf256BatchMeta must be 64 B");
static_assert(kPf256L1BatchRows + kPf256MaxBatchAct * 2u <= 0x032800u,
              "Pf256 batch_rows must fit in [0x02C800..0x032800)");
static_assert(DS_PF256_MAX_ROWS * 4u <= 8192u, "Per-expert u_w must fit in 8 KiB kPf256L1BatchW");

// Stage-12B: Per-strip SwiGLU(w1, w3) directly into B8-tiled [rg_sh][8][16] BF16 (256 B/group, zero-padded).
[[gnu::noinline, gnu::optimize("O2")]] static void pf256_shared_swiglu_strip_b8_o2(const float *w1_f32,
                                                                                   const float *w3_f32, uint32_t cm,
                                                                                   uint32_t rg_sh, uint16_t *dst_b8) {
    const uint32_t padded_rows = rg_sh << 3;
    for (uint32_t r = 0u; r < padded_rows; ++r) {
        uint16_t *d = dst_b8 + r * 16u;
        if (r < cm) {
            const float *g = w1_f32 + r * 16u;
            const float *u = w3_f32 + r * 16u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                float gv = g[j];
                float uv = u[j];
                if (gv > 10.0f) gv = 10.0f;
                if (uv > 10.0f) uv = 10.0f;
                else if (uv < -10.0f) uv = -10.0f;
                d[j] = ds_math::f32_to_bf16(ds_math::fast_silu(gv) * uv);
            }
        } else {
            auto *d32 = (uint32_t *)d;
            for (uint32_t j = 0u; j < 8u; ++j) d32[j] = 0u;
        }
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void pf256_read_hnorm_rows(const uint16_t *act_rows, uint32_t n_rows,
                                                                         uint32_t dst_l1, uint32_t vc) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t scr = c.scratch_dram_addr;
    uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
    for (uint32_t i = 0u; i < n_rows; ++i) {
        const uint32_t r_g = uint32_t(act_rows[i]);
        noc0_read_chunked(c.dram_noc0[r_g & 7u], scr + DS_PF256_HNORM_OFF + (r_g >> 3) * (DS_DIM * 2u),
                          dst_l1 + i * (DS_DIM * 2u), DS_DIM * 2u, 0u, vc, rd_i);
    }
    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 0u)) {
    }
    FENCE();
}

// Stage-15A: L1 dual-resident expanded MXFP4 weight buffers & 8-channel DRAM striping helpers:
//   Phase 1: w1 (10 pages = 174,080 B) -> DS_L1_MXFP4_EXP_ADDR (0x0D4000..0x0FE800)
//            w3 (10 pages = 174,080 B) -> kPf256L1W3Exp (0x120000..0x14A800, disjoint from 0x11C000..0x11E400 slice scratch!)
//   Phase 2: w2[0..511]   (8 pages = 139,264 B) -> DS_L1_MXFP4_EXP_ADDR (0x0D4000..0x0F6000)
//            w2[512..575] (1 page  =  17,408 B) -> kPf256L1W2TailExp    (0x0F6000..0x0FA400)
constexpr uint32_t kPf256L1W3Exp       = DS_L1_SCRATCH_ADDR + 0x4000u;     // 0x120000..0x14A800 (170 KiB < 0x157000)
constexpr uint32_t kPf256L1P2Local     = DS_L1_SCRATCH_ADDR + 0x30000u;    // 0x14C000..0x154000 ( 32 KiB < 0x157000, Phase 2 local w2 out)
constexpr uint32_t kPf256L1W2TailExp   = DS_L1_MXFP4_EXP_ADDR + 0x22000u;  // 0x0F6000..0x0FA400 ( 17 KiB < 0x10C000)
constexpr uint32_t kPf256HuExpChStride = 32u * 9216u;                      // 294,912 B (0x48000) per expert per channel

static inline uint32_t pf256_aux_ch(uint32_t u, uint32_t ot) {
    return (u * DS_MOE_HIDDEN_TILES_CHIP + ot) & 7u;
}
static inline uint32_t pf256_aux_off(uint32_t scr, uint32_t u, uint32_t ot, uint32_t row_off) {
    return scr + DS_PF256_AUX_OFF + ((u * DS_MOE_HIDDEN_TILES_CHIP + ot) >> 3) * 131072u + row_off * 64u;
}
static inline uint32_t pf256_hu_ch(uint32_t u, uint32_t g) {
    return (u + g) & 7u;
}
static inline uint32_t pf256_hu_off(uint32_t scr, uint32_t u, uint32_t g) {
    return scr + DS_PF256_H_U_OFF + u * kPf256HuExpChStride + (g >> 3) * 9216u;
}

// Stage-18B: Dual-RISC (BRISC + NCRISC) helpers for Prefill MXFP4 scalar kernels!
// (mx_kick_ncrisc_helper defined above before pf256_run_hc_all)

[[gnu::noinline, gnu::optimize("O2")]] static void pf32_tile_b8_groups_range_o2(const uint16_t *src_base,
                                                                                uint32_t row_stride_bf16,
                                                                                uint32_t sub_rows, uint32_t dst_base,
                                                                                uint32_t dst_grp_stride,
                                                                                uint32_t kt_beg, uint32_t kt_end) {
    const uint32_t rg = (sub_rows + 7u) >> 3;
    for (uint32_t g = 0u; g < rg; ++g) {
        const uint32_t g_rows = ((sub_rows - g * 8u) > 8u) ? 8u : (sub_rows - g * 8u);
        const uint16_t *src_rm = src_base + g * 8u * row_stride_bf16;
        auto *dst = (uint16_t *)(dst_base + g * dst_grp_stride);
        for (uint32_t kt = kt_beg; kt < kt_end; ++kt) {
            const uint32_t k0 = kt << 4;
            for (uint32_t r = 0u; r < 8u; ++r) {
                auto *row_d = (uint32_t *)(dst + (kt * 8u + r) * 16u);
                if (r < g_rows) {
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
    }
    FENCE();
}

static inline void pf32_tile_b8_groups_dual(const uint16_t *src_base, uint32_t row_stride_bf16, uint32_t sub_rows,
                                            uint32_t k_tiles, uint32_t dst_base, uint32_t dst_grp_stride) {
    if (k_tiles >= 4u) {
        const uint32_t half = k_tiles >> 1;
        const uint32_t seq = mx_kick_ncrisc_helper(DS_WCMD_MX_TILE_HALF, (uint32_t)(uintptr_t)src_base, dst_base,
                                                   row_stride_bf16, dst_grp_stride, sub_rows, half, k_tiles);
        pf32_tile_b8_groups_range_o2(src_base, row_stride_bf16, sub_rows, dst_base, dst_grp_stride, 0u, half);
        attn_wait_ncrisc_half(seq);
    } else {
        pf32_tile_b8_groups_range_o2(src_base, row_stride_bf16, sub_rows, dst_base, dst_grp_stride, 0u, k_tiles);
    }
}

static inline void pf32_mxfp4_swiglu_active_dual(uint16_t *h_stg, const float *s1_out, const float *s3_out,
                                                 const float *act_w, uint32_t n_act, uint32_t rg_stride_f32) {
    if (n_act >= 2u) {
        const uint32_t mid = n_act >> 1;
        const uint32_t seq = mx_kick_ncrisc_helper(
            DS_WCMD_MX_SWIGLU_HALF, (uint32_t)(uintptr_t)(h_stg + mid * 32u), (uint32_t)(uintptr_t)(s1_out + mid * 16u),
            (uint32_t)(uintptr_t)(s3_out + mid * 16u), (uint32_t)(uintptr_t)(act_w + mid), n_act - mid, rg_stride_f32);
        pf32_mxfp4_swiglu_active_o2(h_stg, s1_out, s3_out, act_w, mid, rg_stride_f32);
        attn_wait_ncrisc_half(seq);
    } else {
        pf32_mxfp4_swiglu_active_o2(h_stg, s1_out, s3_out, act_w, n_act, rg_stride_f32);
    }
}

static inline void pf32_pack_w2_active_dual(float *dst, const float *out_ring, uint32_t n_act, uint32_t rg_stride_f32,
                                            bool add_mode) {
    if (n_act >= 2u) {
        const uint32_t mid = n_act >> 1;
        const uint32_t seq = mx_kick_ncrisc_helper(
            DS_WCMD_MX_PACK_W2_HALF, (uint32_t)(uintptr_t)(dst + mid * 256u),
            (uint32_t)(uintptr_t)(out_ring + mid * 16u), add_mode ? 1u : 0u, 0u, n_act - mid, rg_stride_f32);
        if (add_mode) {
            pf32_pack_w2_active_add_o2(dst, out_ring, mid, rg_stride_f32);
        } else {
            pf32_pack_w2_active_o2(dst, out_ring, mid, rg_stride_f32);
        }
        attn_wait_ncrisc_half(seq);
    } else if (add_mode) {
        pf32_pack_w2_active_add_o2(dst, out_ring, n_act, rg_stride_f32);
    } else {
        pf32_pack_w2_active_o2(dst, out_ring, n_act, rg_stride_f32);
    }
}

// Stage-15A + Stage-18B + Stage-34C: 18-core NIU-balanced (3:1 NOC0:NOC1) h_norm read & Dual-RISC local B8 tiling
// for `sub` (2..16) active rows. Matches the 24:8 NOC0:NOC1 DRAM NIU ratio; K-tiles split 50/50 BRISC/NCRISC!
[[gnu::noinline, gnu::optimize("Os")]] static void pf256_parallel_tile_hnorm_slice(const uint16_t *act_rows,
                                                                                   uint32_t sub, uint32_t ot,
                                                                                   uint32_t vc) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t scr = c.scratch_dram_addr;
    const uint32_t kt0 = ((ot * 160u) / DS_MOE_HIDDEN_TILES_CHIP) * 2u;
    const uint32_t kt1 = (((ot + 1u) * 160u) / DS_MOE_HIDDEN_TILES_CHIP) * 2u;
    const uint32_t kt_cnt = kt1 - kt0;
    const uint32_t col_bytes = kt_cnt * 32u;
    const uint32_t k_in_sub = kt_cnt << 4;

    uint32_t rd0 = PHYS_RD32(kNoc0RdResp);
    uint32_t rd1 = PHYS_RD32(kNoc1RdResp);
    for (uint32_t i = 0u; i < sub; ++i) {
        const uint32_t r_g = uint32_t(act_rows[i]);
        const uint32_t src_addr = scr + DS_PF256_HNORM_OFF + (r_g >> 3) * (DS_DIM * 2u) + kt0 * 32u;
        const uint32_t dst_l1 = DS_L1_SCRATCH_ADDR + i * col_bytes;
        if ((i & 3u) != 3u) {
            noc0_read_chunked(c.dram_noc0[r_g & 7u], src_addr, dst_l1, col_bytes, 0u, vc, rd0);
        } else {
            noc1_read_chunked(c.dram_noc1[r_g & 7u], src_addr, dst_l1, col_bytes, 0u, vc, rd1);
        }
    }
    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0) < 0 || !noc_id_idle(kNoc0, 0u) ||
           (int32_t)(PHYS_RD32(kNoc1RdResp) - rd1) < 0 || !noc_id_idle(kNoc1, 0u)) {
    }
    FENCE();

    pf32_tile_b8_groups_dual((const uint16_t *)DS_L1_SCRATCH_ADDR, k_in_sub, sub, kt_cnt,
                             kPf256L1ActWork + kt0 * 256u, 81920u);
}

// Stage-34C: Independent 18-core subgroup barrier for expert u (cores [u*18 .. u*18+17]) using unused L1
// [0x03A900..0x03AA30) (zeroed in boot_workers). Eliminates chip-wide 120-core sync_chip() serialization
// across the 6 independent experts in pf256_run_mxfp4_batch Phase 1!
static uint32_t g_u18_sync_epoch = 0u;
constexpr uint32_t kPf256U18GoAddr = 0x03A900u;   //  16 B: subgroup go epoch
constexpr uint32_t kPf256U18ArrAddr = 0x03A910u;  // 288 B: 18 x 16 B subgroup arrival slots

[[gnu::noinline, gnu::optimize("Os")]] static void pf256_sync_u18(uint32_t u, uint32_t ot) {
    noc_drain_all();
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t epoch = ++g_u18_sync_epoch;
    const uint32_t u_base = u * DS_MOE_HIDDEN_TILES_CHIP;
    volatile uint32_t *go_ptr = (volatile uint32_t *)kPf256U18GoAddr;
    if (ot == 0u) {
        for (uint32_t s = 1u; s < DS_MOE_HIDDEN_TILES_CHIP; ++s) {
            volatile uint32_t *arr = (volatile uint32_t *)(kPf256U18ArrAddr + s * 16u);
            while (*arr != epoch) {
                FENCE();
            }
        }
        *go_ptr = epoch;
        FENCE();
        uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
        for (uint32_t s = 1u; s < DS_MOE_HIDDEN_TILES_CHIP; ++s) {
            const uint32_t dst_coord = c.all_coords[u_base + s];
            if ((s & 1u) == 0u) {
                noc0_write_async(dst_coord, kPf256U18GoAddr, kPf256U18GoAddr, 4u, 9u, s & 3u);
                ++wr0;
            } else {
                noc1_write_async(dst_coord, kPf256U18GoAddr, kPf256U18GoAddr, 4u, 9u, s & 3u);
                ++wr1;
            }
        }
        noc0_wait_wr_ack(wr0, 9u);
        noc1_wait_wr_ack(wr1, 9u);
        g_noc0_active &= ~(1u << 9u);
        g_noc1_active &= ~(1u << 9u);
    } else {
        *(volatile uint32_t *)kPf256U18ArrAddr = epoch;
        FENCE();
        const uint32_t lead_u_coord = c.all_coords[u_base];
        if ((ot & 1u) == 0u) {
            noc0_write_sync(lead_u_coord, kPf256U18ArrAddr + ot * 16u, kPf256U18ArrAddr, 4u);
        } else {
            noc1_write_sync(lead_u_coord, kPf256U18ArrAddr + ot * 16u, kPf256U18ArrAddr, 4u, ot & 3u);
        }
        while (*go_ptr != epoch) {
            FENCE();
        }
    }
    FENCE();
}

// Stage-15A + Stage-18B: Staggered 18-core Dual-NOC L1 all-gather for tiled h_norm!
// Alternating peers on NOC0 (odd s) and NOC1 (even s) using translated c.all_coords (valid on both NOC0 & NOC1).
[[gnu::noinline, gnu::optimize("Os")]] static void pf256_allgather_tiled_hnorm(uint32_t rg, uint32_t u, uint32_t ot,
                                                                               uint32_t vc) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t u_base = u * DS_MOE_HIDDEN_TILES_CHIP;
    uint32_t rd0 = PHYS_RD32(kNoc0RdResp);
    uint32_t rd1 = PHYS_RD32(kNoc1RdResp);
    for (uint32_t s = 1u; s < DS_MOE_HIDDEN_TILES_CHIP; ++s) {
        uint32_t src_ot = ot + s;
        if (src_ot >= DS_MOE_HIDDEN_TILES_CHIP) src_ot -= DS_MOE_HIDDEN_TILES_CHIP;
        const uint32_t src_coord = c.all_coords[u_base + src_ot];
        const uint32_t skt0 = ((src_ot * 160u) / DS_MOE_HIDDEN_TILES_CHIP) * 2u;
        const uint32_t skt1 = (((src_ot + 1u) * 160u) / DS_MOE_HIDDEN_TILES_CHIP) * 2u;
        const uint32_t s_off = skt0 * 256u;
        const uint32_t s_bytes = (skt1 - skt0) * 256u;
        const bool use_noc1 = ((s & 1u) == 0u);
        for (uint32_t g = 0u; g < rg; ++g) {
            const uint32_t addr = kPf256L1ActWork + g * 81920u + s_off;
            if (use_noc1) {
                noc1_read_chunked(src_coord, addr, addr, s_bytes, 0u, vc, rd1);
            } else {
                noc0_read_chunked(src_coord, addr, addr, s_bytes, 0u, vc, rd0);
            }
        }
    }
    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0) < 0 || !noc_id_idle(kNoc0, 0u) ||
           (int32_t)(PHYS_RD32(kNoc1RdResp) - rd1) < 0 || !noc_id_idle(kNoc1, 0u)) {
    }
    FENCE();
}

// Stage-15A + Stage-18B: Pipelined 8-channel Dual-NOC h_u group read (even k on NOC0, odd k on NOC1!).
[[gnu::noinline, gnu::optimize("Os")]] static void pf256_read_hu_groups(uint32_t u, uint32_t g0, uint32_t rg_sub,
                                                                        uint32_t r_stagger, uint32_t dst_l1,
                                                                        uint32_t vc) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t scr = c.scratch_dram_addr;
    const uint32_t start_i = (rg_sub == 4u) ? (r_stagger & 3u) : ((rg_sub == 2u) ? (r_stagger & 1u) : 0u);
    uint32_t rd0 = PHYS_RD32(kNoc0RdResp);
    uint32_t rd1 = PHYS_RD32(kNoc1RdResp);
    for (uint32_t k = 0u; k < rg_sub; ++k) {
        uint32_t i = start_i + k;
        if (i >= rg_sub) i -= rg_sub;
        const uint32_t g = g0 + i;
        const uint32_t ch = pf256_hu_ch(u, g);
        const uint32_t src_addr = pf256_hu_off(scr, u, g);
        const uint32_t id = (k >> 1u) & 3u;
        if ((k & 1u) == 0u) {
            noc0_read_chunked(c.dram_noc0[ch], src_addr, dst_l1 + i * 9216u, 9216u, id, vc, rd0);
        } else {
            noc1_read_chunked(c.dram_noc1[ch], src_addr, dst_l1 + i * 9216u, 9216u, id, vc, rd1);
        }
    }
    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0) < 0 || !noc_id_idle(kNoc0, 0u) ||
           (rg_sub >= 3u && !noc_id_idle(kNoc0, 1u)) ||
           (int32_t)(PHYS_RD32(kNoc1RdResp) - rd1) < 0 || !noc_id_idle(kNoc1, 0u) ||
           (rg_sub >= 4u && !noc_id_idle(kNoc1, 1u))) {
    }
    FENCE();
}

// Stage-35 Rev2: Zero-GDDR6 Dual-NOC L1-direct h_u group read (from owner cores u*18 + (g % 18) kPf256L1HStg)!
[[gnu::noinline, gnu::optimize("Os")]] static void pf256_read_hu_groups_l1(uint32_t u, uint32_t g0, uint32_t rg_sub,
                                                                           uint32_t r_stagger, uint32_t dst_l1,
                                                                           uint32_t vc) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t my_rank = c.core_rank;
    const uint32_t start_i = (rg_sub == 4u) ? (r_stagger & 3u) : ((rg_sub == 2u) ? (r_stagger & 1u) : 0u);
    uint32_t rd0 = PHYS_RD32(kNoc0RdResp);
    uint32_t rd1 = PHYS_RD32(kNoc1RdResp);
    bool any0 = false;
    bool any1 = false;
    for (uint32_t k = 0u; k < rg_sub; ++k) {
        uint32_t i = start_i + k;
        if (i >= rg_sub) i -= rg_sub;
        const uint32_t g = g0 + i;
        const uint32_t q = (g * 3641u) >> 16; // exact g / 18 for all g < 180
        const uint32_t owner_ot = g - q * 18u;
        const uint32_t owner_rank = u * DS_MOE_HIDDEN_TILES_CHIP + owner_ot;
        const uint32_t src_addr = kPf256L1HStg + q * 9216u;
        const uint32_t dst_addr = dst_l1 + i * 9216u;
        if (my_rank == owner_rank) {
            memcpy((void *)dst_addr, (const void *)src_addr, 9216u);
        } else if ((k & 1u) == 0u) {
            noc0_read_chunked(c.all_coords[owner_rank], src_addr, dst_addr, 9216u, 0u, vc, rd0);
            any0 = true;
        } else {
            noc1_read_chunked(c.all_coords[owner_rank], src_addr, dst_addr, 9216u, 0u, vc, rd1);
            any1 = true;
        }
    }
    if (any0) {
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0) < 0 || !noc_id_idle(kNoc0, 0u)) {
        }
    }
    if (any1) {
        while ((int32_t)(PHYS_RD32(kNoc1RdResp) - rd1) < 0 || !noc_id_idle(kNoc1, 0u)) {
        }
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void pf256_run_mxfp4_batch(const Pf256BatchMeta &bp,
                                                                         const uint16_t *batch_rows,
                                                                         bool use_dram_acc,
                                                                         uint32_t l1_acc_rows, uint32_t total_rows) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.scratch_dram_addr;
    const uint32_t vc = rank & 3u;
    const uint32_t batch_n = uint32_t(bp.batch_n);

    // Phase 1: batch_n x 18 (<= 108) (u, ot) tasks in parallel!
    // Stage-35 Rev2:
    //   1. kPf256MaxBatchAct = 12,288 -> full 6-expert batches even on 2048-token high-na experts!
    //   2. Per-expert u_w[0..na-1] (<= 8 KiB) loaded once by ot==0 (64B-aligned DRAM read) -> L1 share across 18 cores.
    //   3. use_l1_hu (max_na_batch <= 1440 && total_rows <= l1_acc_rows): keeps B8-tiled h_u in kPf256L1HStg across
    //      Phase 1 -> Phase 2 (ZERO DS_PF256_H_U_OFF DRAM writes & ZERO 20x GDDR6 reads!).
    const uint32_t p1_tasks = batch_n * DS_MOE_HIDDEN_TILES_CHIP;
    uint32_t max_na_batch = 0u;
    for (uint32_t u = 0u; u < batch_n; ++u) {
        if (bp.slot_addrs[u] != 0u && uint32_t(bp.n_act[u]) > max_na_batch) {
            max_na_batch = uint32_t(bp.n_act[u]);
        }
    }
    const bool use_l1_aux = (nc >= p1_tasks) && (max_na_batch <= kPf256HStgMaxRows);
    const bool use_l1_hu = use_l1_aux && (nc >= 120u) && (total_rows <= l1_acc_rows) && (max_na_batch <= 1440u);

    if (nc >= p1_tasks) {
        const uint32_t u = (rank < p1_tasks) ? (rank / DS_MOE_HIDDEN_TILES_CHIP) : 0u;
        const uint32_t ot = (rank < p1_tasks) ? (rank - u * DS_MOE_HIDDEN_TILES_CHIP) : 0u;
        const uint32_t slot_addr = (rank < p1_tasks) ? bp.slot_addrs[u] : 0u;
        const uint32_t na = (rank < p1_tasks) ? uint32_t(bp.n_act[u]) : 0u;
        const uint16_t *u_rows = (rank < p1_tasks) ? (batch_rows + bp.csr_off[u]) : nullptr;
        const auto *u_w = (const float *)kPf256L1BatchW;
        auto *h_stg = (uint16_t *)kPf256L1HStg;

        // Per-expert weight load: ot==0 does one 64B-aligned DRAM read -> 18-core Dual-NOC L1 read!
        if (rank < p1_tasks && slot_addr != 0u && na > 0u) {
            const uint32_t w_bytes = (na * 4u + 63u) & ~63u;
            if (ot == 0u) {
                const uint32_t src_byte = (bp.csr_base + bp.csr_off[u]) * 4u;
                const uint32_t src_al = src_byte & ~63u;
                const uint32_t lead_pad = src_byte - src_al;
                const uint32_t rd_bytes = (lead_pad + na * 4u + 63u) & ~63u;
                noc0_read_sync(c.dram_noc0[0], scr + kPf256PlansWOff + src_al, DS_L1_SCRATCH_ADDR, rd_bytes);
                memcpy((void *)kPf256L1BatchW, (const void *)(DS_L1_SCRATCH_ADDR + lead_pad), na * 4u);
                FENCE();
            }
            pf256_sync_u18(u, ot);
            if (ot > 0u) {
                const uint32_t u0_coord = c.all_coords[u * DS_MOE_HIDDEN_TILES_CHIP];
                if ((ot & 1u) == 0u) {
                    noc0_read_sync(u0_coord, kPf256L1BatchW, kPf256L1BatchW, w_bytes);
                } else {
                    noc1_read_sync(u0_coord, kPf256L1BatchW, kPf256L1BatchW, w_bytes);
                }
            }
        }

        if (max_na_batch <= 16u) {
            // Fast path: all experts in this batch have na <= 16 -> per-expert 18-core subgroup barrier!
            if (rank < p1_tasks) {
                if (slot_addr == 0u || na == 0u) {
                    if (na > 0u) memset((void *)h_stg, 0, na * 64u);
                } else if (na == 1u) {
                    pf256_read_hnorm_rows(u_rows, 1u, kPf256L1ActWork, vc);
                    run_mxfp4_pages_mvmul_batched(slot_addr, ot * 10u, 10u, 0u, kPf256L1ActWork, DS_L1_OUT_RING_ADDR,
                                                  1u);
                    run_mxfp4_pages_mvmul_batched(slot_addr, 180u + ot * 10u, 10u, 0u, kPf256L1ActWork,
                                                  DS_L1_OUT_RING_ADDR + 128u, 1u);
                    mxfp4_swiglu_b1_o2(h_stg, (const float *)DS_L1_OUT_RING_ADDR,
                                       (const float *)(DS_L1_OUT_RING_ADDR + 128u), u_w[0]);
                } else {
                    pf256_parallel_tile_hnorm_slice(u_rows, na, ot, vc);
                    pf256_sync_u18(u, ot);
                    const uint32_t rg = (na + 7u) >> 3;
                    pf256_allgather_tiled_hnorm(rg, u, ot, vc);
                    const uint32_t s3_off = rg * 1024u;
                    run_mxfp4_pages_mvmul_batched(slot_addr, ot * 10u, 10u, 0u, kPf256L1ActWork, DS_L1_OUT_RING_ADDR,
                                                  na, 81920u);
                    run_mxfp4_pages_mvmul_batched(slot_addr, 180u + ot * 10u, 10u, 0u, kPf256L1ActWork,
                                                  DS_L1_OUT_RING_ADDR + s3_off, na, 81920u);
                    pf32_mxfp4_swiglu_active_dual(h_stg, (const float *)DS_L1_OUT_RING_ADDR,
                                                  (const float *)(DS_L1_OUT_RING_ADDR + s3_off), u_w, na,
                                                  rg * 128u);
                }
                FENCE();
                // Stage-19A: max_na_batch <= 16 <= 256 -> keep h_stg in kPf256L1HStg (no DRAM AUX write!)
            }
            sync_chip();
        } else {
            // Stage-15A + Stage-34C: Each expert u runs its own na loop independently with 18-core pf256_sync_u18!
            if (rank < p1_tasks && na > 0u) {
                if (slot_addr != 0u) {
                    run_mxfp4_expand_only(slot_addr, ot * 10u, 10u, 0u, DS_L1_MXFP4_EXP_ADDR);
                    run_mxfp4_expand_only(slot_addr, 180u + ot * 10u, 10u, 0u, kPf256L1W3Exp);
                }
                for (uint32_t blk0 = 0u; blk0 < na; blk0 += kPf256HStgMaxRows) {
                    const uint32_t blk_na =
                        ((na - blk0) > kPf256HStgMaxRows) ? kPf256HStgMaxRows : (na - blk0);
                    if (slot_addr == 0u) {
                        memset((void *)h_stg, 0, blk_na * 64u);
                    } else {
                        for (uint32_t n0 = 0u; n0 < blk_na; n0 += 16u) {
                            const uint32_t sub = ((blk_na - n0) > 16u) ? 16u : (blk_na - n0);
                            if (sub == 1u) {
                                pf256_read_hnorm_rows(u_rows + blk0 + n0, 1u, kPf256L1ActWork, vc);
                                run_mxfp4_mm_only(10u, 0u, kPf256L1ActWork, DS_L1_OUT_RING_ADDR, 1u, 0u,
                                                  DS_L1_MXFP4_EXP_ADDR);
                                run_mxfp4_mm_only(10u, 0u, kPf256L1ActWork, DS_L1_OUT_RING_ADDR + 128u, 1u, 0u,
                                                  kPf256L1W3Exp);
                                mxfp4_swiglu_b1_o2(h_stg + n0 * 32u, (const float *)DS_L1_OUT_RING_ADDR,
                                                   (const float *)(DS_L1_OUT_RING_ADDR + 128u), u_w[blk0 + n0]);
                            } else {
                                pf256_parallel_tile_hnorm_slice(u_rows + blk0 + n0, sub, ot, vc);
                                pf256_sync_u18(u, ot);
                                const uint32_t sub_rg = (sub + 7u) >> 3;
                                pf256_allgather_tiled_hnorm(sub_rg, u, ot, vc);
                                if (n0 + 16u < blk_na || blk0 + kPf256HStgMaxRows < na) {
                                    pf256_sync_u18(u, ot);
                                }
                                const uint32_t s3_off = sub_rg * 1024u;
                                run_mxfp4_mm_only(10u, 0u, kPf256L1ActWork, DS_L1_OUT_RING_ADDR, sub, 81920u,
                                                  DS_L1_MXFP4_EXP_ADDR);
                                run_mxfp4_mm_only(10u, 0u, kPf256L1ActWork, DS_L1_OUT_RING_ADDR + s3_off, sub, 81920u,
                                                  kPf256L1W3Exp);
                                pf32_mxfp4_swiglu_active_dual(h_stg + n0 * 32u, (const float *)DS_L1_OUT_RING_ADDR,
                                                              (const float *)(DS_L1_OUT_RING_ADDR + s3_off),
                                                              u_w + blk0 + n0, sub, sub_rg * 128u);
                            }
                        }
                    }
                    FENCE();
                    if (!use_l1_aux) {
                        noc1_write_sync(c.dram_noc1[pf256_aux_ch(u, ot)], pf256_aux_off(scr, u, ot, blk0),
                                        kPf256L1HStg, blk_na * 64u, vc);
                    }
                }
            }
            sync_chip();
        }
    } else {
        for (uint32_t task = rank; task < p1_tasks; task += nc) {
            const uint32_t u = task / DS_MOE_HIDDEN_TILES_CHIP;
            const uint32_t ot = task - u * DS_MOE_HIDDEN_TILES_CHIP;
            const uint32_t slot_addr = bp.slot_addrs[u];
            const uint32_t na = uint32_t(bp.n_act[u]);
            const uint16_t *u_rows = batch_rows + bp.csr_off[u];
            const auto *u_w = (const float *)kPf256L1BatchW;
            auto *h_stg = (uint16_t *)kPf256L1HStg;
            if (slot_addr != 0u && na > 0u) {
                const uint32_t src_byte = (bp.csr_base + bp.csr_off[u]) * 4u;
                const uint32_t src_al = src_byte & ~63u;
                const uint32_t lead_pad = src_byte - src_al;
                const uint32_t rd_bytes = (lead_pad + na * 4u + 63u) & ~63u;
                noc0_read_sync(c.dram_noc0[0], scr + kPf256PlansWOff + src_al, DS_L1_SCRATCH_ADDR, rd_bytes);
                memcpy((void *)kPf256L1BatchW, (const void *)(DS_L1_SCRATCH_ADDR + lead_pad), na * 4u);
                FENCE();
            }

            if (slot_addr == 0u || na == 0u) {
                for (uint32_t blk0 = 0u; blk0 < na; blk0 += kPf256HStgMaxRows) {
                    const uint32_t blk_na =
                        ((na - blk0) > kPf256HStgMaxRows) ? kPf256HStgMaxRows : (na - blk0);
                    memset((void *)h_stg, 0, blk_na * 64u);
                    FENCE();
                    noc0_write_sync(c.dram_noc0[pf256_aux_ch(u, ot)], pf256_aux_off(scr, u, ot, blk0), kPf256L1HStg,
                                    blk_na * 64u);
                }
            } else if (na == 1u) {
                pf256_read_hnorm_rows(u_rows, 1u, kPf256L1ActWork, vc);
                run_mxfp4_pages_mvmul_batched(slot_addr, ot * 10u, 10u, 0u, kPf256L1ActWork, DS_L1_OUT_RING_ADDR, 1u);
                run_mxfp4_pages_mvmul_batched(slot_addr, 180u + ot * 10u, 10u, 0u, kPf256L1ActWork,
                                              DS_L1_OUT_RING_ADDR + 128u, 1u);
                mxfp4_swiglu_b1_o2(h_stg, (const float *)DS_L1_OUT_RING_ADDR,
                                   (const float *)(DS_L1_OUT_RING_ADDR + 128u), u_w[0]);
                FENCE();
                noc0_write_sync(c.dram_noc0[pf256_aux_ch(u, ot)], pf256_aux_off(scr, u, ot, 0u), kPf256L1HStg, 64u);
            } else if (na <= 16u) {
                const uint32_t rg = (na + 7u) >> 3;
                pf256_read_hnorm_rows(u_rows, na, DS_L1_SCRATCH_ADDR, vc);
                pf32_tile_b8_groups_dual((const uint16_t *)DS_L1_SCRATCH_ADDR, DS_DIM, na, DS_DIM >> 4,
                                         kPf256L1ActWork, 81920u);
                const uint32_t s3_off = rg * 1024u;
                run_mxfp4_pages_mvmul_batched(slot_addr, ot * 10u, 10u, 0u, kPf256L1ActWork, DS_L1_OUT_RING_ADDR, na,
                                              81920u);
                run_mxfp4_pages_mvmul_batched(slot_addr, 180u + ot * 10u, 10u, 0u, kPf256L1ActWork,
                                              DS_L1_OUT_RING_ADDR + s3_off, na, 81920u);
                pf32_mxfp4_swiglu_active_dual(h_stg, (const float *)DS_L1_OUT_RING_ADDR,
                                              (const float *)(DS_L1_OUT_RING_ADDR + s3_off), u_w, na, rg * 128u);
                FENCE();
                noc0_write_sync(c.dram_noc0[pf256_aux_ch(u, ot)], pf256_aux_off(scr, u, ot, 0u), kPf256L1HStg,
                                na * 64u);
            } else {
                // Stage-15A: Expand w1 and w3 ONCE before blk0/n0 loop (exercises exact dual-resident L1 path in sim!)
                run_mxfp4_expand_only(slot_addr, ot * 10u, 10u, 0u, DS_L1_MXFP4_EXP_ADDR);
                run_mxfp4_expand_only(slot_addr, 180u + ot * 10u, 10u, 0u, kPf256L1W3Exp);
                for (uint32_t blk0 = 0u; blk0 < na; blk0 += kPf256HStgMaxRows) {
                    const uint32_t blk_na =
                        ((na - blk0) > kPf256HStgMaxRows) ? kPf256HStgMaxRows : (na - blk0);
                    for (uint32_t n0 = 0u; n0 < blk_na; n0 += 16u) {
                        const uint32_t sub = ((blk_na - n0) > 16u) ? 16u : (blk_na - n0);
                        if (sub == 1u) {
                            pf256_read_hnorm_rows(u_rows + blk0 + n0, 1u, kPf256L1ActWork, vc);
                            run_mxfp4_mm_only(10u, 0u, kPf256L1ActWork, DS_L1_OUT_RING_ADDR, 1u, 0u,
                                              DS_L1_MXFP4_EXP_ADDR);
                            run_mxfp4_mm_only(10u, 0u, kPf256L1ActWork, DS_L1_OUT_RING_ADDR + 128u, 1u, 0u,
                                              kPf256L1W3Exp);
                            mxfp4_swiglu_b1_o2(h_stg + n0 * 32u, (const float *)DS_L1_OUT_RING_ADDR,
                                               (const float *)(DS_L1_OUT_RING_ADDR + 128u), u_w[blk0 + n0]);
                        } else {
                            const uint32_t sub_rg = (sub + 7u) >> 3;
                            for (uint32_t g = 0u; g < sub_rg; ++g) {
                                const uint32_t g_rows = ((sub - g * 8u) > 8u) ? 8u : (sub - g * 8u);
                                // DS_L1_MXFP4_RING_ADDR (80 KiB) is dead after expand -> exact 8-row h_norm staging!
                                pf256_read_hnorm_rows(u_rows + blk0 + n0 + g * 8u, g_rows, DS_L1_MXFP4_RING_ADDR, vc);
                                pf32_tile_b8_groups_dual((const uint16_t *)DS_L1_MXFP4_RING_ADDR, DS_DIM, g_rows,
                                                         DS_DIM >> 4, kPf256L1ActWork + g * 81920u, 81920u);
                            }
                            const uint32_t s3_off = sub_rg * 1024u;
                            run_mxfp4_mm_only(10u, 0u, kPf256L1ActWork, DS_L1_OUT_RING_ADDR, sub, 81920u,
                                              DS_L1_MXFP4_EXP_ADDR);
                            run_mxfp4_mm_only(10u, 0u, kPf256L1ActWork, DS_L1_OUT_RING_ADDR + s3_off, sub, 81920u,
                                              kPf256L1W3Exp);
                            pf32_mxfp4_swiglu_active_dual(h_stg + n0 * 32u, (const float *)DS_L1_OUT_RING_ADDR,
                                                          (const float *)(DS_L1_OUT_RING_ADDR + s3_off),
                                                          u_w + blk0 + n0, sub, sub_rg * 128u);
                        }
                    }
                    FENCE();
                    noc0_write_sync(c.dram_noc0[pf256_aux_ch(u, ot)], pf256_aux_off(scr, u, ot, blk0), kPf256L1HStg,
                                    blk_na * 64u);
                }
            }
        }
        sync_chip();
    }

    // Stage-15A: Pack & tile h_u[na, 576] in 8-row groups -> 8-ch striped DRAM DS_PF256_H_U_OFF.
    // On >= batch_n*18 cores (120-core silicon), use 18 cores per expert (up to 108 cores) in parallel!
    // Each core (u, ot) handles disjoint groups g = ot, ot + 18, ... reading 8-ch striped AUX & writing 8-ch striped H_U.
    const bool parallel_hu = (nc >= p1_tasks);
    if (parallel_hu ? (rank < p1_tasks) : (rank < batch_n)) {
        const uint32_t u = parallel_hu ? (rank / DS_MOE_HIDDEN_TILES_CHIP) : rank;
        const uint32_t g_start = parallel_hu ? (rank - u * DS_MOE_HIDDEN_TILES_CHIP) : 0u;
        const uint32_t g_step = parallel_hu ? DS_MOE_HIDDEN_TILES_CHIP : 1u;
        const uint32_t na = uint32_t(bp.n_act[u]);
        if (na == 1u) {
            if (g_start == 0u) {
                const uint32_t dst_b = use_l1_hu ? DS_L1_MXFP4_EXP_ADDR : kPf256L1ActWork;
                uint32_t rd0 = PHYS_RD32(kNoc0RdResp);
                uint32_t rd1 = PHYS_RD32(kNoc1RdResp);
                for (uint32_t tile = 0u; tile < DS_MOE_HIDDEN_TILES_CHIP; ++tile) {
                    if (use_l1_aux) {
                        const uint32_t u_base = u * DS_MOE_HIDDEN_TILES_CHIP;
                        if (tile == 0u) {
                            memcpy((void *)dst_b, (const void *)kPf256L1HStg, 64u);
                        } else if ((tile & 1u) == 0u) {
                            noc0_read_chunked(c.all_coords[u_base + tile], kPf256L1HStg, dst_b + tile * 64u, 64u, 0u,
                                              vc, rd0);
                        } else {
                            noc1_read_chunked(c.all_coords[u_base + tile], kPf256L1HStg, dst_b + tile * 64u, 64u, 0u,
                                              vc, rd1);
                        }
                    } else {
                        const uint32_t ch = pf256_aux_ch(u, tile);
                        const uint32_t src_off = pf256_aux_off(scr, u, tile, 0u);
                        if ((tile & 1u) == 0u) {
                            noc0_read_chunked(c.dram_noc0[ch], src_off, dst_b + tile * 64u, 64u, 0u, vc, rd0);
                        } else {
                            noc1_read_chunked(c.dram_noc1[ch], src_off, dst_b + tile * 64u, 64u, 0u, vc, rd1);
                        }
                    }
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0) < 0 || !noc_id_idle(kNoc0, 0u) ||
                       (int32_t)(PHYS_RD32(kNoc1RdResp) - rd1) < 0 || !noc_id_idle(kNoc1, 0u)) {
                }
                FENCE();
                if (use_l1_hu) {
                    memcpy((void *)kPf256L1HStg, (const void *)dst_b, 1152u);
                    FENCE();
                } else {
                    noc0_write_sync(c.dram_noc0[pf256_hu_ch(u, 0u)], pf256_hu_off(scr, u, 0u), dst_b, 1152u);
                }
            }
        } else if (na > 1u) {
            // Stage-17B + Stage-19A + Stage-35 Rev2: Unified L1-direct (use_l1_hu) & DRAM (DS_PF256_H_U_OFF) h_u tile!
            const uint32_t rg_u = (na + 7u) >> 3;
            uint32_t wr1_i = PHYS_RD32(kNoc1WrAck);
            uint32_t slot_wr_tgt[2] = {0u, 0u};
            bool slot_wr_pend[2] = {false, false};
            uint32_t pp = 0u;
            uint32_t q_cnt = 0u;
            for (uint32_t g = g_start; g < rg_u; g += g_step, ++q_cnt) {
                const uint32_t n0 = g << 3;
                const uint32_t g_rows = ((na - n0) > 8u) ? 8u : (na - n0);
                uint32_t rd0 = PHYS_RD32(kNoc0RdResp);
                uint32_t rd1 = PHYS_RD32(kNoc1RdResp);
                if (use_l1_aux) {
                    const uint32_t u_base = u * DS_MOE_HIDDEN_TILES_CHIP;
                    const uint32_t src_off = kPf256L1HStg + n0 * 64u;
                    const uint32_t xfer_bytes = g_rows * 64u;
                    for (uint32_t s = 0u; s < DS_MOE_HIDDEN_TILES_CHIP; ++s) {
                        uint32_t tile = g_start + s;
                        if (tile >= DS_MOE_HIDDEN_TILES_CHIP) tile -= DS_MOE_HIDDEN_TILES_CHIP;
                        const uint32_t dst_addr = DS_L1_SCRATCH_ADDR + tile * 512u;
                        if (tile == g_start) {
                            memcpy((void *)dst_addr, (const void *)src_off, xfer_bytes);
                        } else if ((tile & 1u) == 0u) {
                            noc0_read_chunked(c.all_coords[u_base + tile], src_off, dst_addr, xfer_bytes, 0u, vc, rd0);
                        } else {
                            noc1_read_chunked(c.all_coords[u_base + tile], src_off, dst_addr, xfer_bytes, 0u, vc, rd1);
                        }
                    }
                } else {
                    for (uint32_t tile = 0u; tile < DS_MOE_HIDDEN_TILES_CHIP; ++tile) {
                        const uint32_t ch = pf256_aux_ch(u, tile);
                        const uint32_t src_off = pf256_aux_off(scr, u, tile, n0);
                        if ((tile & 1u) == 0u) {
                            noc0_read_chunked(c.dram_noc0[ch], src_off, DS_L1_SCRATCH_ADDR + tile * 512u, g_rows * 64u,
                                              0u, vc, rd0);
                        } else {
                            noc1_read_chunked(c.dram_noc1[ch], src_off, DS_L1_SCRATCH_ADDR + tile * 512u, g_rows * 64u,
                                              0u, vc, rd1);
                        }
                    }
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0) < 0 || !noc_id_idle(kNoc0, 0u) ||
                       (int32_t)(PHYS_RD32(kNoc1RdResp) - rd1) < 0 || !noc_id_idle(kNoc1, 0u)) {
                }
                FENCE();
                const uint32_t rm_base = DS_L1_SCRATCH_ADDR + 0x4000u;
                for (uint32_t tile = 0u; tile < DS_MOE_HIDDEN_TILES_CHIP; ++tile) {
                    const auto *src = (const uint16_t *)(DS_L1_SCRATCH_ADDR + tile * 512u);
                    for (uint32_t n = 0u; n < g_rows; ++n) {
                        memcpy((void *)(rm_base + (n * DS_MOE_HIDDEN_CHIP + tile * 32u) * 2u),
                               (const void *)(src + n * 32u), 64u);
                    }
                }
                if (use_l1_hu) {
                    pf32_tile_b8_groups_dual((const uint16_t *)rm_base, DS_MOE_HIDDEN_CHIP, g_rows,
                                             DS_MOE_HIDDEN_CHIP >> 4, DS_L1_MXFP4_EXP_ADDR + q_cnt * 9216u, 9216u);
                } else {
                    if (slot_wr_pend[pp]) {
                        noc1_wait_wr_ack(slot_wr_tgt[pp], 9u + pp);
                        slot_wr_pend[pp] = false;
                    }
                    const uint32_t dst_hu = kPf256L1ActWork + pp * 10240u;
                    pf32_tile_b8_groups_dual((const uint16_t *)rm_base, DS_MOE_HIDDEN_CHIP, g_rows,
                                             DS_MOE_HIDDEN_CHIP >> 4, dst_hu, 9216u);
                    noc1_write_async(c.dram_noc1[pf256_hu_ch(u, g)], pf256_hu_off(scr, u, g), dst_hu, 9216u, 9u + pp,
                                     vc);
                    ++wr1_i;
                    slot_wr_tgt[pp] = wr1_i;
                    slot_wr_pend[pp] = true;
                    pp ^= 1u;
                }
            }
            if (use_l1_hu) {
                pf256_sync_u18(u, g_start);
                if (q_cnt > 0u) {
                    memcpy((void *)kPf256L1HStg, (const void *)DS_L1_MXFP4_EXP_ADDR, q_cnt * 9216u);
                    FENCE();
                }
            } else {
                if (slot_wr_pend[0]) {
                    noc1_wait_wr_ack(slot_wr_tgt[0], 9u);
                }
                if (slot_wr_pend[1]) {
                    noc1_wait_wr_ack(slot_wr_tgt[1], 10u);
                }
            }
        }
    }
    sync_chip();

    // Phase 2: Fused single-wave w2[0..511] + w2[512..575]
    // Stage-17B (nc >= 120): 120-Core 6-Way Sharded ffn_acc (owner_s = row % 6, owner_core = owner_s * 20 + r):
    //   - Balanced 6-to-6 async scatter into DS_L1_SCRATCH_ADDR + u_local * 32768u (local w2 out in kPf256L1P2Local).
    //   - row < l1_acc_rows (up to 1,536 rows = 100% of 1K, 75% of 2K): 100% in-L1 kPf256L1FfnChunkAcc[row / 6]!
    //   - row >= l1_acc_rows (only 512 rows on 2K): 120-core Dual-NOC (NOC0 read + NOC1 write) RMW!
    if (nc >= 20u) {
        const bool use_sharded_acc = (nc >= 120u);
        const uint32_t max_u_wave = use_sharded_acc ? 6u : (nc / 20u);
        const uint32_t p2_local_l1 = use_sharded_acc ? kPf256L1P2Local : DS_L1_SCRATCH_ADDR;
        const bool has_overflow = use_sharded_acc ? (total_rows > l1_acc_rows) : use_dram_acc;
        // kPf256L1HStg (16 KiB) is dead during Phase 2; initialize row_slot[2048] = 0xFF once per batch if needed!
        if (has_overflow && (use_sharded_acc ? (rank < 120u) : (rank < 20u))) {
            memset((void *)kPf256L1HStg, 0xFF, DS_PF256_MAX_ROWS);
        }
        for (uint32_t u_base = 0u; u_base < batch_n; u_base += max_u_wave) {
            const uint32_t rem_u = batch_n - u_base;
            const uint32_t u_wave = (rem_u > max_u_wave) ? max_u_wave : rem_u;
            const uint32_t wave_tasks = u_wave * 20u;
            uint32_t max_na_wave = 0u;
            for (uint32_t ul = 0u; ul < u_wave; ++ul) {
                const uint32_t na_u = uint32_t(bp.n_act[u_base + ul]);
                if (na_u > max_na_wave) max_na_wave = na_u;
            }
            // Stage-15A: Expand w2's 8+1 MXFP4 pages ONCE per (u, r) for ALL n0 row chunks!
            if (rank < wave_tasks) {
                const uint32_t u_local = rank / 20u;
                const uint32_t r = rank - u_local * 20u;
                const uint32_t u = u_base + u_local;
                if (bp.slot_addrs[u] != 0u && bp.n_act[u] > 0u) {
                    run_mxfp4_expand_only(bp.slot_addrs[u], 360u + r * 8u, 8u, 2u, DS_L1_MXFP4_EXP_ADDR);
                    run_mxfp4_expand_only(bp.slot_addrs[u], 520u + r, 1u, 1u, kPf256L1W2TailExp);
                }
            }
            for (uint32_t n0 = 0u; n0 < max_na_wave; n0 += 32u) {
                if (rank < wave_tasks) {
                    const uint32_t u_local = rank / 20u;
                    const uint32_t r = rank - u_local * 20u;
                    const uint32_t u = u_base + u_local;
                    const uint32_t na = uint32_t(bp.n_act[u]);
                    if (n0 < na) {
                        const uint32_t sub = ((na - n0) > 32u) ? 32u : (na - n0);
                        const uint32_t send_bytes = sub * 1024u;
                        if (bp.slot_addrs[u] == 0u) {
                            if (!use_sharded_acc) {
                                memset((void *)p2_local_l1, 0, send_bytes);
                            }
                        } else if (na == 1u) {
                            if (use_l1_hu) {
                                const uint32_t owner_rank = u * DS_MOE_HIDDEN_TILES_CHIP;
                                if (rank == owner_rank) {
                                    memcpy((void *)kPf256L1ActWork, (const void *)kPf256L1HStg, 1152u);
                                    FENCE();
                                } else if ((r & 1u) == 0u) {
                                    noc0_read_sync(c.all_coords[owner_rank], kPf256L1HStg, kPf256L1ActWork, 1152u);
                                } else {
                                    noc1_read_sync(c.all_coords[owner_rank], kPf256L1HStg, kPf256L1ActWork, 1152u);
                                }
                            } else {
                                noc0_read_sync(c.dram_noc0[pf256_hu_ch(u, 0u)], pf256_hu_off(scr, u, 0u),
                                               kPf256L1ActWork, 1152u);
                            }
                            run_mxfp4_mm_only(8u, 2u, kPf256L1ActWork, DS_L1_OUT_RING_ADDR, 1u, 0u,
                                              DS_L1_MXFP4_EXP_ADDR);
                            memcpy((void *)p2_local_l1, (const void *)DS_L1_OUT_RING_ADDR, 1024u);
                            run_mxfp4_mm_only(1u, 1u, kPf256L1ActWork + 1024u, DS_L1_OUT_RING_ADDR, 1u, 0u,
                                              kPf256L1W2TailExp);
                            add_f32_256_o2((float *)p2_local_l1, (const float *)DS_L1_OUT_RING_ADDR);
                        } else {
                            // na > 1 => h_u is B8-tiled in 8-row groups; use m_eff >= 2 so B8 path is always selected!
                            const uint32_t m_eff = (sub == 1u) ? 2u : sub;
                            const uint32_t rg_sub = (m_eff + 7u) >> 3;
                            if (use_l1_hu) {
                                pf256_read_hu_groups_l1(u, n0 >> 3, rg_sub, r, kPf256L1ActWork, vc);
                            } else {
                                pf256_read_hu_groups(u, n0 >> 3, rg_sub, r, kPf256L1ActWork, vc);
                            }
                            run_mxfp4_mm_only(8u, 2u, kPf256L1ActWork, DS_L1_OUT_RING_ADDR, m_eff, 9216u,
                                              DS_L1_MXFP4_EXP_ADDR);
                            pf32_pack_w2_active_dual((float *)p2_local_l1, (const float *)DS_L1_OUT_RING_ADDR, sub,
                                                     rg_sub * 128u, false);
                            run_mxfp4_mm_only(1u, 1u, kPf256L1ActWork + 8192u, DS_L1_OUT_RING_ADDR, m_eff, 9216u,
                                              kPf256L1W2TailExp);
                            pf32_pack_w2_active_dual((float *)p2_local_l1, (const float *)DS_L1_OUT_RING_ADDR, sub,
                                                     rg_sub * 128u, true);
                        }
                        FENCE();
                        if (use_sharded_acc) {
                            if (bp.slot_addrs[u] != 0u) {
                                const uint16_t *u_rows = batch_rows + bp.csr_off[u] + n0;
                                uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                                uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                                uint32_t n0_sent = 0u;
                                uint32_t n1_sent = 0u;
                                for (uint32_t n = 0u; n < sub; ++n) {
                                    const uint32_t row = uint32_t(u_rows[n]);
                                    const uint32_t q = (row * 43691u) >> 18;
                                    const uint32_t owner_s = row - q * 6u;
                                    if (owner_s != u_local) {
                                        const uint32_t dst_coord = c.all_coords[owner_s * 20u + r];
                                        const uint32_t dst_addr = DS_L1_SCRATCH_ADDR + u_local * 32768u + n * 1024u;
                                        const uint32_t src_addr = p2_local_l1 + n * 1024u;
                                        if (((n0_sent + n1_sent) & 1u) == 0u) {
                                            while ((int32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 6) {
                                            }
                                            noc0_write_async(dst_coord, dst_addr, src_addr, 1024u, 9u, vc);
                                            ++wr0;
                                            ++n0_sent;
                                        } else {
                                            while ((int32_t)(wr1 - PHYS_RD32(kNoc1WrAck)) >= 6) {
                                            }
                                            noc1_write_async(dst_coord, dst_addr, src_addr, 1024u, 9u, vc);
                                            ++wr1;
                                            ++n1_sent;
                                        }
                                    }
                                }
                                if (n0_sent > 0u) {
                                    noc0_wait_wr_ack(wr0, 9u);
                                }
                                if (n1_sent > 0u) {
                                    noc1_wait_wr_ack(wr1, 9u);
                                }
                            }
                        } else if (u_local > 0u) {
                            noc0_write_sync(c.all_coords[r], DS_L1_SCRATCH_ADDR + u_local * 32768u, p2_local_l1,
                                            send_bytes);
                        }
                    }
                }
                sync_chip();
                if (use_sharded_acc) {
                    if (rank < 120u) {
                        const uint32_t my_s = rank / 20u;
                        const uint32_t my_r = rank - my_s * 20u;
                        auto *row_slot = (uint8_t *)kPf256L1HStg;
                        auto *uniq_rows = (uint16_t *)(kPf256L1HStg + DS_PF256_MAX_ROWS);
                        uint32_t n_uniq = 0u;
                        for (uint32_t u_local = 0u; u_local < u_wave; ++u_local) {
                            const uint32_t u = u_base + u_local;
                            if (bp.slot_addrs[u] == 0u) continue;
                            const uint32_t na = uint32_t(bp.n_act[u]);
                            if (n0 >= na) continue;
                            const uint32_t sub = ((na - n0) > 32u) ? 32u : (na - n0);
                            const auto *s_ptr = (u_local == my_s)
                                                    ? (const float *)p2_local_l1
                                                    : (const float *)(DS_L1_SCRATCH_ADDR + u_local * 32768u);
                            const uint16_t *u_rows = batch_rows + bp.csr_off[u] + n0;
                            for (uint32_t n = 0u; n < sub; ++n) {
                                const uint32_t row = uint32_t(u_rows[n]);
                                const uint32_t q = (row * 43691u) >> 18;
                                if (row - q * 6u != my_s) continue;
                                if (row < l1_acc_rows) {
                                    add_f32_256_o2((float *)pf256_l1_acc_slot_addr(q), s_ptr + n * 256u);
                                } else if (row_slot[row] == 0xFFu) {
                                    row_slot[row] = uint8_t(n_uniq);
                                    uniq_rows[n_uniq++] = uint16_t(row);
                                }
                            }
                        }
                        if (n_uniq > 0u) {
                            uint32_t rd0 = PHYS_RD32(kNoc0RdResp);
                            uint32_t rd1 = PHYS_RD32(kNoc1RdResp);
                            for (uint32_t i = 0u; i < n_uniq; ++i) {
                                const uint32_t row = uint32_t(uniq_rows[i]);
                                const uint32_t dram_addr =
                                    scr + DS_PF256_FFN_ACC_OFF + (row >> 3) * (DS_DIM * 4u) + my_r * 1024u;
                                const uint32_t l1_addr = kPf256L1ActWork + i * 1024u;
                                if ((i & 1u) == 0u) {
                                    noc0_read_chunked(c.dram_noc0[row & 7u], dram_addr, l1_addr, 1024u, 0u, vc, rd0);
                                } else {
                                    noc1_read_chunked(c.dram_noc1[row & 7u], dram_addr, l1_addr, 1024u, 0u, vc, rd1);
                                }
                            }
                            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0) < 0 || !noc_id_idle(kNoc0, 0u) ||
                                   (int32_t)(PHYS_RD32(kNoc1RdResp) - rd1) < 0 || !noc_id_idle(kNoc1, 0u)) {
                            }
                            FENCE();
                            for (uint32_t u_local = 0u; u_local < u_wave; ++u_local) {
                                const uint32_t u = u_base + u_local;
                                if (bp.slot_addrs[u] == 0u) continue;
                                const uint32_t na = uint32_t(bp.n_act[u]);
                                if (n0 >= na) continue;
                                const uint32_t sub = ((na - n0) > 32u) ? 32u : (na - n0);
                                const auto *s_ptr = (u_local == my_s)
                                                        ? (const float *)p2_local_l1
                                                        : (const float *)(DS_L1_SCRATCH_ADDR + u_local * 32768u);
                                const uint16_t *u_rows = batch_rows + bp.csr_off[u] + n0;
                                for (uint32_t n = 0u; n < sub; ++n) {
                                    const uint32_t row = uint32_t(u_rows[n]);
                                    if (row < l1_acc_rows) continue;
                                    const uint32_t q = (row * 43691u) >> 18;
                                    if (row - q * 6u != my_s) continue;
                                    const uint32_t slot = uint32_t(row_slot[row]);
                                    add_f32_256_o2((float *)(kPf256L1ActWork + slot * 1024u), s_ptr + n * 256u);
                                }
                            }
                            FENCE();
                            uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                            uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                            uint32_t n0_wr = 0u;
                            uint32_t n1_wr = 0u;
                            for (uint32_t i = 0u; i < n_uniq; ++i) {
                                const uint32_t row = uint32_t(uniq_rows[i]);
                                const uint32_t dram_addr =
                                    scr + DS_PF256_FFN_ACC_OFF + (row >> 3) * (DS_DIM * 4u) + my_r * 1024u;
                                const uint32_t l1_addr = kPf256L1ActWork + i * 1024u;
                                if ((i & 1u) == 0u) {
                                    while ((int32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 6) {
                                    }
                                    noc0_write_async(c.dram_noc0[row & 7u], dram_addr, l1_addr, 1024u, 9u, vc);
                                    ++wr0;
                                    ++n0_wr;
                                } else {
                                    while ((int32_t)(wr1 - PHYS_RD32(kNoc1WrAck)) >= 6) {
                                    }
                                    noc1_write_async(c.dram_noc1[row & 7u], dram_addr, l1_addr, 1024u, 9u, vc);
                                    ++wr1;
                                    ++n1_wr;
                                }
                                row_slot[row] = 0xFFu;
                            }
                            if (n0_wr > 0u) noc0_wait_wr_ack(wr0, 9u);
                            if (n1_wr > 0u) noc1_wait_wr_ack(wr1, 9u);
                        }
                        FENCE();
                    }
                } else if (rank < 20u) {
                    if (!use_dram_acc) {
                        auto *acc = (float *)kPf256L1FfnChunkAcc;
                        for (uint32_t u_local = 0u; u_local < u_wave; ++u_local) {
                            const uint32_t u = u_base + u_local;
                            const uint32_t na = uint32_t(bp.n_act[u]);
                            if (n0 >= na) continue;
                            const uint32_t sub = ((na - n0) > 32u) ? 32u : (na - n0);
                            const auto *s = (const float *)(DS_L1_SCRATCH_ADDR + u_local * 32768u);
                            const uint16_t *u_rows = batch_rows + bp.csr_off[u] + n0;
                            for (uint32_t n = 0u; n < sub; ++n) {
                                float *dst_r = acc + uint32_t(u_rows[n]) * 256u;
                                const float *src_n = s + n * 256u;
                                add_f32_256_o2(dst_r, src_n);
                            }
                        }
                        FENCE();
                    } else {
                        // Stage-13B: Coalesced wave DRAM RMW! kPf256L1FfnChunkAcc (256 KiB = 256 rows) is free.
                        // Deduplicate unique rows across u_local = 0..u_wave-1 (n_uniq <= 6 * 32 = 192 <= 255):
                        // 1 batched read + 1 wait, all L1 adds, 1 batched throttled write + 1 wait!
                        auto *row_slot = (uint8_t *)kPf256L1HStg;
                        auto *uniq_rows = (uint16_t *)(kPf256L1HStg + DS_PF256_MAX_ROWS);
                        uint32_t n_uniq = 0u;
                        for (uint32_t u_local = 0u; u_local < u_wave; ++u_local) {
                            const uint32_t u = u_base + u_local;
                            const uint32_t na = uint32_t(bp.n_act[u]);
                            if (n0 >= na) continue;
                            const uint32_t sub = ((na - n0) > 32u) ? 32u : (na - n0);
                            const uint16_t *u_rows = batch_rows + bp.csr_off[u] + n0;
                            for (uint32_t n = 0u; n < sub; ++n) {
                                const uint32_t row = uint32_t(u_rows[n]);
                                if (row_slot[row] == 0xFFu) {
                                    row_slot[row] = uint8_t(n_uniq);
                                    uniq_rows[n_uniq++] = uint16_t(row);
                                }
                            }
                        }
                        if (n_uniq > 0u) {
                            uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
                            for (uint32_t i = 0u; i < n_uniq; ++i) {
                                const uint32_t row = uint32_t(uniq_rows[i]);
                                noc0_read_chunked(c.dram_noc0[row & 7u],
                                                  scr + DS_PF256_FFN_ACC_OFF + (row >> 3) * (DS_DIM * 4u) +
                                                      rank * 1024u,
                                                  kPf256L1FfnChunkAcc + i * 1024u, 1024u, 0u, vc, rd_i);
                            }
                            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 0u)) {
                            }
                            FENCE();
                            for (uint32_t u_local = 0u; u_local < u_wave; ++u_local) {
                                const uint32_t u = u_base + u_local;
                                const uint32_t na = uint32_t(bp.n_act[u]);
                                if (n0 >= na) continue;
                                const uint32_t sub = ((na - n0) > 32u) ? 32u : (na - n0);
                                const auto *s = (const float *)(DS_L1_SCRATCH_ADDR + u_local * 32768u);
                                const uint16_t *u_rows = batch_rows + bp.csr_off[u] + n0;
                                for (uint32_t n = 0u; n < sub; ++n) {
                                    const uint32_t slot = uint32_t(row_slot[u_rows[n]]);
                                    add_f32_256_o2((float *)(kPf256L1FfnChunkAcc + slot * 1024u), s + n * 256u);
                                }
                            }
                            FENCE();
                            uint32_t wr_i = PHYS_RD32(kNoc0WrAck);
                            for (uint32_t i = 0u; i < n_uniq; ++i) {
                                while ((int32_t)(wr_i - PHYS_RD32(kNoc0WrAck)) >= 8) {
                                }
                                const uint32_t row = uint32_t(uniq_rows[i]);
                                noc0_write_async(c.dram_noc0[row & 7u],
                                                 scr + DS_PF256_FFN_ACC_OFF + (row >> 3) * (DS_DIM * 4u) + rank * 1024u,
                                                 kPf256L1FfnChunkAcc + i * 1024u, 1024u, 9u);
                                ++wr_i;
                                row_slot[row] = 0xFFu;
                            }
                            noc0_wait_wr_ack(wr_i, 9u);
                        }
                    }
                }
                sync_chip();
            }
        }
        return;
    }

    // Fallback for <20-core libttsim (8-core simulator) — fuses w2[0..511] + w2[512..575] expand-once!
    const uint32_t p2_tasks = batch_n * 20u;
    for (uint32_t wbase = 0u; wbase < p2_tasks; wbase += nc) {
        const uint32_t grp = wbase + rank;
        if (grp < p2_tasks) {
            const uint32_t u = grp / 20u;
            const uint32_t r_chunk = grp - u * 20u;
            const uint32_t na = uint32_t(bp.n_act[u]);
            if (bp.slot_addrs[u] != 0u && na > 0u) {
                run_mxfp4_expand_only(bp.slot_addrs[u], 360u + r_chunk * 8u, 8u, 2u, DS_L1_MXFP4_EXP_ADDR);
                run_mxfp4_expand_only(bp.slot_addrs[u], 520u + r_chunk, 1u, 1u, kPf256L1W2TailExp);
                for (uint32_t n0 = 0u; n0 < na; n0 += 32u) {
                    const uint32_t sub = ((na - n0) > 32u) ? 32u : (na - n0);
                    if (na == 1u) {
                        noc0_read_sync(c.dram_noc0[pf256_hu_ch(u, 0u)], pf256_hu_off(scr, u, 0u), kPf256L1ActWork,
                                       1152u);
                        run_mxfp4_mm_only(8u, 2u, kPf256L1ActWork, DS_L1_OUT_RING_ADDR, 1u, 0u, DS_L1_MXFP4_EXP_ADDR);
                        memcpy((void *)DS_L1_SCRATCH_ADDR, (const void *)DS_L1_OUT_RING_ADDR, 1024u);
                        run_mxfp4_mm_only(1u, 1u, kPf256L1ActWork + 1024u, DS_L1_OUT_RING_ADDR, 1u, 0u,
                                          kPf256L1W2TailExp);
                        add_f32_256_o2((float *)DS_L1_SCRATCH_ADDR, (const float *)DS_L1_OUT_RING_ADDR);
                    } else {
                        const uint32_t m_eff = (sub == 1u) ? 2u : sub;
                        const uint32_t rg_sub = (m_eff + 7u) >> 3;
                        pf256_read_hu_groups(u, n0 >> 3, rg_sub, r_chunk, kPf256L1ActWork, vc);
                        run_mxfp4_mm_only(8u, 2u, kPf256L1ActWork, DS_L1_OUT_RING_ADDR, m_eff, 9216u,
                                          DS_L1_MXFP4_EXP_ADDR);
                        pf32_pack_w2_active_dual((float *)DS_L1_SCRATCH_ADDR, (const float *)DS_L1_OUT_RING_ADDR, sub,
                                                 rg_sub * 128u, false);
                        run_mxfp4_mm_only(1u, 1u, kPf256L1ActWork + 8192u, DS_L1_OUT_RING_ADDR, m_eff, 9216u,
                                          kPf256L1W2TailExp);
                        pf32_pack_w2_active_dual((float *)DS_L1_SCRATCH_ADDR, (const float *)DS_L1_OUT_RING_ADDR, sub,
                                                 rg_sub * 128u, true);
                    }
                    FENCE();
                    noc0_write_sync(c.dram_noc0[rank & 7u],
                                    scr + DS_PF256_AUX_OFF + (rank >> 3) * 1048576u + n0 * 1024u, DS_L1_SCRATCH_ADDR,
                                    sub * 1024u);
                }
            }
        }
        sync_chip();
        if (rank == 0u) {
            const uint32_t wend = ((wbase + nc) < p2_tasks) ? (wbase + nc) : p2_tasks;
            for (uint32_t g = wbase; g < wend; ++g) {
                const uint32_t u = g / 20u;
                const uint32_t r_chunk = g - u * 20u;
                const uint32_t na = uint32_t(bp.n_act[u]);
                if (bp.slot_addrs[u] == 0u || na == 0u) continue;
                const uint16_t *u_rows = batch_rows + bp.csr_off[u];
                const uint32_t lrank = g - wbase;
                for (uint32_t n0 = 0u; n0 < na; n0 += 32u) {
                    const uint32_t sub = ((na - n0) > 32u) ? 32u : (na - n0);
                    noc0_read_sync(c.dram_noc0[lrank & 7u],
                                   scr + DS_PF256_AUX_OFF + (lrank >> 3) * 1048576u + n0 * 1024u, DS_L1_SCRATCH_ADDR,
                                   sub * 1024u);
                    for (uint32_t n = 0u; n < sub; ++n) {
                        const uint32_t row = uint32_t(u_rows[n0 + n]);
                        const uint32_t ffn_off =
                            scr + DS_PF256_FFN_ACC_OFF + (row >> 3) * (DS_DIM * 4u) + r_chunk * 1024u;
                        noc0_read_sync(c.dram_noc0[row & 7u], ffn_off, DS_L1_SCRATCH_ADDR + 0x10000u, 1024u);
                        auto *dst_c = (float *)(DS_L1_SCRATCH_ADDR + 0x10000u);
                        const auto *src_n = (const float *)(DS_L1_SCRATCH_ADDR + n * 1024u);
                        add_f32_256_o2(dst_c, src_n);
                        FENCE();
                        noc0_write_sync(c.dram_noc0[row & 7u], ffn_off, DS_L1_SCRATCH_ADDR + 0x10000u, 1024u);
                    }
                }
            }
        }
        sync_chip();
    }
}

// ============================================================================
// Stage-13C + Stage-15C: Device-Initiated 120-Core Dual-NOC PCIe NOC-DMA Expert Pull
// (Host RAM -> L1 via NOC0 PCIe read, L1 -> GDDR6 via NOC1 DRAM write: full-duplex!)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void pf256_pull_pcie_batch(uint32_t count, uint32_t buf_base_idx,
                                                                          const uint32_t *slot_addrs) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t pcie_noc0 = c.pcie_pull_pcie_noc0;
    if (pcie_noc0 == 0u || count == 0u) {
        return;
    }
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t n_sub = nc >> 3; // 15 cores/ch on 120-core silicon (all 120 cores active!), 1/ch on 8-core sim
    const uint32_t active_cores = 8u * n_sub;
    if (n_sub == 0u || rank >= active_cores) {
        return;
    }

    const uint32_t ch = rank & 7u;
    const uint32_t sub = rank >> 3;
    const uint32_t n_pages = (ch < 4u) ? 68u : 67u;
    const uint32_t dram_noc1 = c.dram_noc1[ch];
    const bool batch_nf2 = (slot_addrs[0] & DS_SLOT_ADDR_FLAG_NF2) != 0u;
    const uint32_t exp_stride = batch_nf2 ? DS_NF2_CHIP_STAGING_FW : DS_EXPERT_CHIP_STAGING_FW;
    const uint32_t bank_stride = batch_nf2 ? DS_NF2_BANK_STRIDE_FW : DS_EXPERT_BANK_STRIDE_FW;
    const uint32_t page_bytes = batch_nf2 ? DS_NF2_PAGE_BYTES : DS_MXFP4_PAGE_BYTES;
    const uint64_t pcie_base64 =
        (uint64_t(c.pcie_pull_noc_lo) | (uint64_t(c.pcie_pull_noc_hi) << 32)) + uint64_t(DS_PF256_PCIE_STREAM_OFF);
    const uint64_t ch_base_off = uint64_t(ch) * uint64_t(bank_stride);
    const uint32_t vc_rd = rank & 3u;
    const uint32_t vc_wr = rank & 3u;

    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    uint32_t slot_rd_target[2] = {0u, 0u};
    uint32_t slot_wr_target[2] = {0u, 0u};
    bool slot_wr_pending[2] = {false, false};

    uint32_t cur_e = 0u;
    uint32_t cur_p = sub;
    if (cur_e >= count) {
        return;
    }

    auto issue_read = [&](uint32_t slot, uint32_t e_idx, uint32_t p_idx) {
        if (slot_wr_pending[slot]) {
            const uint32_t wr_id = 9u + slot;
            noc1_wait_wr_ack(slot_wr_target[slot], wr_id);
            slot_wr_pending[slot] = false;
        }
        const uint64_t host_addr = pcie_base64 +
                                   uint64_t(buf_base_idx + e_idx) * uint64_t(exp_stride) +
                                   ch_base_off + uint64_t(p_idx) * uint64_t(page_bytes);
        const uint32_t dst_l1 = DS_L1_MXFP4_EXP_ADDR + slot * 16384u;
        noc0_read_64_chunked(pcie_noc0, host_addr, dst_l1, page_bytes, slot, vc_rd, rd_issued);
        slot_rd_target[slot] = rd_issued;
    };

    // Prologue: issue first PCIe read into slot 0
    uint32_t cur_slot = 0u;
    issue_read(cur_slot, cur_e, cur_p);

    while (cur_e < count) {
        // Compute next (next_e, next_p) owned by this core (n_sub <= 15 < 67 == min(n_pages))
        uint32_t next_e = cur_e;
        uint32_t next_p = cur_p + n_sub;
        if (next_p >= n_pages) {
            next_p -= n_pages;
            ++next_e;
        }
        const uint32_t next_slot = cur_slot ^ 1u;
        if (next_e < count) {
            issue_read(next_slot, next_e, next_p);
        }

        // Wait for current page PCIe read into cur_slot to land in L1
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[cur_slot]) < 0 || !noc_id_idle(kNoc0, cur_slot)) {
        }
        FENCE();

        // Write page from cur_slot -> GDDR6 channel `ch` via NOC1 (full-duplex with NOC0 PCIe read!)
        const uint32_t src_l1 = DS_L1_MXFP4_EXP_ADDR + cur_slot * 16384u;
        const uint32_t dram_dst = (slot_addrs[cur_e] & DS_SLOT_ADDR_MASK) + cur_p * page_bytes;
        const uint32_t wr_id = 9u + cur_slot;
        noc1_write_async(dram_noc1, dram_dst, src_l1, page_bytes, wr_id, vc_wr);
        ++wr_issued;
        slot_wr_target[cur_slot] = wr_issued;
        slot_wr_pending[cur_slot] = true;

        cur_e = next_e;
        cur_p = next_p;
        cur_slot = next_slot;
    }

    // Drain all in-flight NOC1 DRAM writes before sync_chip()
    if (slot_wr_pending[0]) {
        noc1_wait_wr_ack(slot_wr_target[0], 9u);
    }
    if (slot_wr_pending[1]) {
        noc1_wait_wr_ack(slot_wr_target[1], 10u);
    }
    FENCE();
}

// ============================================================================
// Stage-15C: Device-Initiated 120-Core Dual-NOC Push of h_norm (GDDR6 NOC1 -> HostDmaBuf NOC0)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void pf256_push_hnorm_pcie(uint32_t total_rows) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t pcie_noc0 = c.pcie_pull_pcie_noc0;
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    if (c.chip_rank != 0u || pcie_noc0 == 0u || total_rows == 0u || rank >= total_rows) {
        return;
    }

    constexpr uint32_t kRowBytes = DS_DIM * 2u; // 10,240 B BF16 (<= 16,384 B single NOC1 read)
    const uint32_t scr = c.scratch_dram_addr;
    const uint64_t pcie_base64 =
        (uint64_t(c.pcie_pull_noc_lo) | (uint64_t(c.pcie_pull_noc_hi) << 32)) + uint64_t(DS_PF256_PCIE_HNORM_OFF);
    const uint32_t vc = rank & 3u;

    uint32_t rd_issued = PHYS_RD32(kNoc1RdResp);
    uint32_t wr_issued = PHYS_RD32(kNoc0WrAck);
    uint32_t slot_rd_target[2] = {0u, 0u};
    uint32_t slot_wr_target[2] = {0u, 0u};
    bool slot_wr_pending[2] = {false, false};

    auto issue_read = [&](uint32_t slot, uint32_t row) {
        if (slot_wr_pending[slot]) {
            noc0_wait_wr_ack(slot_wr_target[slot], 9u + slot);
            slot_wr_pending[slot] = false;
        }
        const uint32_t dst_l1 = DS_L1_MXFP4_EXP_ADDR + slot * 16384u;
        const uint32_t dram_src = scr + DS_PF256_HNORM_OFF + (row >> 3) * kRowBytes;
        noc1_read_chunked(c.dram_noc1[row & 7u], dram_src, dst_l1, kRowBytes, slot, vc, rd_issued);
        slot_rd_target[slot] = rd_issued;
    };

    uint32_t cur_r = rank;
    uint32_t cur_slot = 0u;
    issue_read(cur_slot, cur_r);

    while (cur_r < total_rows) {
        const uint32_t next_r = cur_r + nc;
        const uint32_t next_slot = cur_slot ^ 1u;
        if (next_r < total_rows) {
            issue_read(next_slot, next_r);
        }

        while ((int32_t)(PHYS_RD32(kNoc1RdResp) - slot_rd_target[cur_slot]) < 0 || !noc_id_idle(kNoc1, cur_slot)) {
        }
        FENCE();

        const uint32_t src_l1 = DS_L1_MXFP4_EXP_ADDR + cur_slot * 16384u;
        const uint64_t host_dst = pcie_base64 + uint64_t(cur_r) * uint64_t(kRowBytes);
        noc0_write_64_chunked(pcie_noc0, host_dst, src_l1, kRowBytes, 9u + cur_slot, vc, wr_issued);
        slot_wr_target[cur_slot] = wr_issued;
        slot_wr_pending[cur_slot] = true;

        cur_r = next_r;
        cur_slot = next_slot;
    }

    if (slot_wr_pending[0]) {
        noc0_wait_wr_ack(slot_wr_target[0], 9u);
    }
    if (slot_wr_pending[1]) {
        noc0_wait_wr_ack(slot_wr_target[1], 10u);
    }
    FENCE();
}

// ============================================================================
// Stage-15C: Device-Initiated 120-Core Dual-NOC Pull of cpu_miss_out (HostDmaBuf NOC0 -> GDDR6 NOC1)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void pf256_pull_cpu_miss_pcie(uint32_t total_rows) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t pcie_noc0 = c.pcie_pull_pcie_noc0;
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    if (c.chip_rank != 0u || pcie_noc0 == 0u || total_rows == 0u || rank >= total_rows) {
        return;
    }

    constexpr uint32_t kRowBytes = DS_DIM * 4u; // 20,480 B FP32
    constexpr uint32_t kSlotStride = 24576u;    // 24 KiB >= 20,480 B (2 slots = 48 KiB <= 224 KiB)
    const uint32_t scr = c.scratch_dram_addr;
    const uint64_t pcie_base64 =
        (uint64_t(c.pcie_pull_noc_lo) | (uint64_t(c.pcie_pull_noc_hi) << 32)) + uint64_t(DS_PF256_PCIE_CPU_MISS_OUT_OFF);
    const uint32_t vc = rank & 3u;

    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    uint32_t slot_rd_target[2] = {0u, 0u};
    uint32_t slot_wr_target[2] = {0u, 0u};
    bool slot_wr_pending[2] = {false, false};

    auto issue_read = [&](uint32_t slot, uint32_t row) {
        if (slot_wr_pending[slot]) {
            noc1_wait_wr_ack(slot_wr_target[slot], 9u + slot);
            slot_wr_pending[slot] = false;
        }
        const uint32_t dst_l1 = DS_L1_MXFP4_EXP_ADDR + slot * kSlotStride;
        const uint64_t host_src = pcie_base64 + uint64_t(row) * uint64_t(kRowBytes);
        noc0_read_64_chunked(pcie_noc0, host_src, dst_l1, kRowBytes, slot, vc, rd_issued);
        slot_rd_target[slot] = rd_issued;
    };

    uint32_t cur_r = rank;
    uint32_t cur_slot = 0u;
    issue_read(cur_slot, cur_r);

    while (cur_r < total_rows) {
        const uint32_t next_r = cur_r + nc;
        const uint32_t next_slot = cur_slot ^ 1u;
        if (next_r < total_rows) {
            issue_read(next_slot, next_r);
        }

        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[cur_slot]) < 0 || !noc_id_idle(kNoc0, cur_slot)) {
        }
        FENCE();

        const uint32_t src_l1 = DS_L1_MXFP4_EXP_ADDR + cur_slot * kSlotStride;
        const uint32_t dram_dst = scr + DS_PF256_CPU_MISS_OUT_OFF + (cur_r >> 3) * kRowBytes;
        noc1_write_chunked(c.dram_noc1[cur_r & 7u], dram_dst, src_l1, kRowBytes, 9u + cur_slot, vc, wr_issued);
        slot_wr_target[cur_slot] = wr_issued;
        slot_wr_pending[cur_slot] = true;

        cur_r = next_r;
        cur_slot = next_slot;
    }

    if (slot_wr_pending[0]) {
        noc1_wait_wr_ack(slot_wr_target[0], 9u);
    }
    if (slot_wr_pending[1]) {
        noc1_wait_wr_ack(slot_wr_target[1], 10u);
    }
    FENCE();
}

// ============================================================================
// ============================================================================
// Stage-19A: O(total_rows * 6) 2-pass counting-sort CSR builder (compiled -O2!).
// Replaces quadratic O(n_hit * total_rows * 6) Core-0 loop with bit-exact row ordering.
// ============================================================================
[[gnu::noinline, gnu::optimize("O2")]] static uint32_t
pf256_build_csr_o2(const DsPf256RouterOut *rout, const DsPf256SlotsIn *sin, uint32_t n_uniq_layer,
                   uint32_t total_rows, uint32_t &total_csr_len_out) {
    auto *eid_to_hit = (uint16_t *)(DS_L1_SCRATCH_ADDR + 0x14000u);
    auto *hit_u = (uint16_t *)(DS_L1_SCRATCH_ADDR + 0x14400u);
    auto *hit_na = (uint16_t *)(DS_L1_SCRATCH_ADDR + 0x14800u);
    auto *bucket_cnt = (uint16_t *)(DS_L1_SCRATCH_ADDR + 0x14C00u);
    auto *sorted_h = (uint16_t *)(DS_L1_SCRATCH_ADDR + 0x16000u);
    auto *write_pos = (uint16_t *)(DS_L1_SCRATCH_ADDR + 0x16400u);
    auto *metas = (Pf256BatchMeta *)(DS_L1_SCRATCH_ADDR + 0x17000u);
    auto *all_rows = (uint16_t *)(DS_L1_SCRATCH_ADDR + 0x1A000u);
    auto *all_w = (float *)(DS_L1_SCRATCH_ADDR + 0x22000u);

    memset((void *)eid_to_hit, 0xFF, DS_NUM_EXPERTS * sizeof(uint16_t));
    uint32_t n_hit = 0u;
    for (uint32_t u = 0u; u < n_uniq_layer; ++u) {
        const bool missing = ((sin->missing_mask[u >> 5] & (1u << (u & 31u))) != 0u);
        const uint32_t addr = missing ? 0u : sin->slot_addrs[u];
        if (addr == 0u) continue;
        const uint16_t eid = rout->unique_experts[u];
        hit_u[n_hit] = uint16_t(u);
        hit_na[n_hit] = 0u;
        if (eid < DS_NUM_EXPERTS && eid_to_hit[eid] == 0xFFFFu) {
            eid_to_hit[eid] = uint16_t(n_hit);
        }
        ++n_hit;
    }
    if (n_hit == 0u) {
        total_csr_len_out = 0u;
        return 0u;
    }

    // Pass 1: O(total_rows * 6) count active rows per hit expert
    for (uint32_t r = 0u; r < total_rows; ++r) {
        const uint16_t *picks = rout->router_picks[r];
        const float *weights = rout->router_weights[r];
        for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
            const uint16_t eid = picks[k];
            if (eid >= DS_NUM_EXPERTS) continue;
            const uint16_t h = eid_to_hit[eid];
            if (h == 0xFFFFu || weights[k] == 0.0f) continue;
            bool dup = false;
            for (uint32_t pk = 0u; pk < k; ++pk) {
                if (picks[pk] == eid && weights[pk] != 0.0f) {
                    dup = true;
                    break;
                }
            }
            if (!dup) ++hit_na[h];
        }
    }

    // Counting/bucket sort hit experts by hit_na descending (preserving ascending u tie-break)
    memset((void *)bucket_cnt, 0, (total_rows + 1u) * sizeof(uint16_t));
    for (uint32_t h = 0u; h < n_hit; ++h) {
        ++bucket_cnt[hit_na[h]];
    }
    uint16_t pos_sum = 0u;
    for (int32_t na = int32_t(total_rows); na >= 0; --na) {
        const uint16_t c_na = bucket_cnt[na];
        bucket_cnt[na] = pos_sum;
        pos_sum = uint16_t(pos_sum + c_na);
    }
    for (uint32_t h = 0u; h < n_hit; ++h) {
        sorted_h[bucket_cnt[hit_na[h]]++] = uint16_t(h);
    }

    // Pack into compact 64B Pf256BatchMeta + compute exact global write_pos[h] for each hit expert
    Pf256BatchMeta cur_meta{};
    uint32_t cur_bn = 0u;
    uint32_t cur_act = 0u;
    uint32_t b_idx = 0u;
    uint32_t csr_cursor = 0u;
    auto flush_meta = [&]() {
        if (cur_bn == 0u) return;
        cur_meta.batch_n = uint16_t(cur_bn);
        cur_meta.batch_act = uint16_t(cur_act);
        cur_meta.csr_base = csr_cursor;
        metas[b_idx++] = cur_meta;
        csr_cursor = (csr_cursor + cur_act + 31u) & ~31u;
        cur_bn = 0u;
        cur_act = 0u;
    };
    for (uint32_t si = 0u; si < n_hit; ++si) {
        const uint32_t h = uint32_t(sorted_h[si]);
        const uint32_t u = uint32_t(hit_u[h]);
        const uint32_t na = uint32_t(hit_na[h]);
        if (cur_bn > 0u && (cur_bn == 6u || (cur_act + na) > kPf256MaxBatchAct)) {
            flush_meta();
        }
        if (cur_bn == 0u) {
            memset((void *)&cur_meta, 0, sizeof(Pf256BatchMeta));
        }
        cur_meta.slot_addrs[cur_bn] = sin->slot_addrs[u];
        cur_meta.csr_off[cur_bn] = uint16_t(cur_act);
        cur_meta.n_act[cur_bn] = uint16_t(na);
        write_pos[h] = uint16_t(csr_cursor + cur_act);
        cur_act += na;
        ++cur_bn;
    }
    flush_meta();

    // Pass 2: O(total_rows * 6) scatter (r, w) directly into final padded CSR arrays in ascending row order!
    for (uint32_t r = 0u; r < total_rows; ++r) {
        const uint16_t *picks = rout->router_picks[r];
        const float *weights = rout->router_weights[r];
        for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
            const uint16_t eid = picks[k];
            if (eid >= DS_NUM_EXPERTS) continue;
            const uint16_t h = eid_to_hit[eid];
            if (h == 0xFFFFu || weights[k] == 0.0f) continue;
            bool dup = false;
            for (uint32_t pk = 0u; pk < k; ++pk) {
                if (picks[pk] == eid && weights[pk] != 0.0f) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                const uint32_t pos = uint32_t(write_pos[h]++);
                all_rows[pos] = uint16_t(r);
                all_w[pos] = weights[k];
            }
        }
    }

    total_csr_len_out = csr_cursor;
    return b_idx;
}

// Stage-18A: Build compact CSR batch plans for a DsPf256SlotsIn table and execute all MXFP4 batches
// (Used for both Phase B2 hot resident experts and Phase B3 streamed cold experts!)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void
pf256_build_and_run_mxfp4_slots(uint32_t slots_in_off, uint32_t n_uniq_layer, uint32_t total_rows,
                                bool use_dram_acc, uint32_t l1_acc_rows, uint64_t &mxfp4_cyc) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t scr = c.scratch_dram_addr;
    uint32_t n_batches_total = 0u;

    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], scr + DS_PF256_EXCHANGE_OFF, DS_L1_SCRATCH_ADDR, sizeof(DsPf256RouterOut));
        noc0_read_sync(c.dram_noc0[0], scr + slots_in_off, DS_L1_SCRATCH_ADDR + 0x13000u, sizeof(DsPf256SlotsIn));
        const auto *rout = (const DsPf256RouterOut *)DS_L1_SCRATCH_ADDR;
        const auto *sin = (const DsPf256SlotsIn *)(DS_L1_SCRATCH_ADDR + 0x13000u);

        uint32_t total_csr_len = 0u;
        const uint32_t b_idx = pf256_build_csr_o2(rout, sin, n_uniq_layer, total_rows, total_csr_len);
        if (b_idx > 0u) {
            FENCE();
            if (total_csr_len > 0u) {
                noc0_write_sync(c.dram_noc0[0], scr + kPf256PlansRowsOff, DS_L1_SCRATCH_ADDR + 0x1A000u,
                                total_csr_len * 2u);
                noc0_write_sync(c.dram_noc0[0], scr + kPf256PlansWOff, DS_L1_SCRATCH_ADDR + 0x22000u,
                                total_csr_len * 4u);
            }
            noc0_write_sync(c.dram_noc0[0], scr + kPf256PlansMetaOff, DS_L1_SCRATCH_ADDR + 0x17000u,
                            b_idx * sizeof(Pf256BatchMeta));
        }
        n_batches_total = b_idx;
        *(volatile uint32_t *)DS_L1_SCALAR_ADDR = n_batches_total;
        FENCE();
        noc0_mcast_all(DS_L1_SCALAR_ADDR, DS_L1_SCALAR_ADDR, 16u, false);
    }
    sync_chip();
    n_batches_total = *(const volatile uint32_t *)DS_L1_SCALAR_ADDR;

    if (n_batches_total > 0u) {
        const uint32_t ts = wall_clock();
        for (uint32_t b_idx = 0u; b_idx < n_batches_total; ++b_idx) {
            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[0], scr + kPf256PlansMetaOff + b_idx * sizeof(Pf256BatchMeta),
                               kPf256L1BatchMeta, sizeof(Pf256BatchMeta));
                const auto *bm = (const Pf256BatchMeta *)kPf256L1BatchMeta;
                const uint32_t r_bytes = (uint32_t(bm->batch_act) * 2u + 63u) & ~63u;
                noc0_mcast_all(kPf256L1BatchMeta, kPf256L1BatchMeta, sizeof(Pf256BatchMeta), false);
                if (r_bytes > 0u) {
                    noc0_read_sync(c.dram_noc0[0], scr + kPf256PlansRowsOff + bm->csr_base * 2u, kPf256L1BatchRows,
                                   r_bytes);
                    noc0_mcast_all(kPf256L1BatchRows, kPf256L1BatchRows, r_bytes, false);
                }
            }
            sync_chip();
            const auto &bp = *(const Pf256BatchMeta *)kPf256L1BatchMeta;
            pf256_run_mxfp4_batch(bp, (const uint16_t *)kPf256L1BatchRows, use_dram_acc, l1_acc_rows, total_rows);
        }
        if (rank == 0u) mxfp4_cyc += uint64_t(wall_clock() - ts);
    }
}

// ============================================================================
// Top-Level DS_OP_STEP_PREFILL_256 (total_rows = 1..1024, layer-by-layer MoE!)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_prefill_256(const DsStepMailbox &cmd, uint32_t n_layers,
                                                                   bool run_lm_head) {
    const volatile DsDecodeConfig &c = cfg_ro();
    volatile DsStepMailbox &mb = step_mb();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t scr = c.scratch_dram_addr;
    const uint32_t pos_base = cmd.start_pos;
    const uint32_t total_rows =
        (cmd.m_rows == 0u) ? 1u : ((cmd.m_rows > DS_PF256_MAX_ROWS) ? DS_PF256_MAX_ROWS : cmd.m_rows);
    const uint32_t n_chunks = (total_rows + 31u) >> 5;
    const bool bypass_host_dma = (cmd.flags & 2u) != 0u;
    const bool force_scalar_attn = (cmd.flags & 4u) != 0u;
    const bool force_dram_acc = (cmd.flags & 8u) != 0u;
    const bool use_dram_acc = (total_rows > 256u) || force_dram_acc;
    const uint32_t l1_acc_rows =
        (nc >= 120u && !force_dram_acc) ? ((total_rows < DS_PF256_MAX_ROWS) ? total_rows : DS_PF256_MAX_ROWS) : 0u;
    const bool fast_topk4 = (cmd.flags & DS_PF_FLAG_FAST_TOPK4) != 0u;
    const bool use_pcie_cpu_miss =
        ((cmd.flags & DS_PF_FLAG_PCIE_CPU_MISS) != 0u) && (c.chip_rank == 0u) && (c.pcie_pull_pcie_noc0 != 0u);
    const bool use_fused_rtr_sh = (nc >= 96u && n_chunks >= 2u);

    uint32_t t_prev = wall_clock();
    uint64_t total_cyc = 0u;
    g_eth_cycles = 0u;
    g_attn_core_cycles = 0u;
    g_attn_qa_cycles = 0u;
    g_attn_qb_cycles = 0u;
    g_attn_wo_cycles = 0u;
    g_mxfp4_exp_cycles = 0u;
    g_mxfp4_mm_cycles = 0u;
    uint64_t host_wait_cyc = 0u;
    uint64_t hc_cyc = 0u;
    uint64_t attn_cyc = 0u;
    uint64_t router_cyc = 0u;
    uint64_t shared_cyc = 0u;
    uint64_t mxfp4_cyc = 0u;
    uint64_t engram_cyc = 0u;
    uint64_t lmhead_cyc = 0u;

    // 0. Expand host-staged [total_rows, 5120] BF16 in DS_PF256_EMBED_IN_OFF -> 4-stream DS_PF256_X_STREAMS_OFF!
    for (uint32_t r = rank; r < total_rows; r += nc) {
        const uint32_t ch = r & 7u;
        const uint32_t r_ch = r >> 3;
        noc0_read_sync(c.dram_noc0[ch], scr + DS_PF256_EMBED_IN_OFF + r_ch * (DS_DIM * 2u), DS_L1_SCRATCH_ADDR,
                       DS_DIM * 2u);
        for (uint32_t s = 1u; s < 4u; ++s) {
            memcpy((void *)(DS_L1_SCRATCH_ADDR + s * DS_DIM * 2u), (const void *)DS_L1_SCRATCH_ADDR, DS_DIM * 2u);
        }
        FENCE();
        noc0_write_sync(c.dram_noc0[ch], scr + DS_PF256_X_STREAMS_OFF + r_ch * (4u * DS_DIM * 2u), DS_L1_SCRATCH_ADDR,
                        4u * DS_DIM * 2u);
    }
    sync_chip();

    struct alignas(16) Pf256RouterRowRes {
        uint16_t picks[DS_TOP_K];
        uint16_t _pad[2];
        float weights[DS_TOP_K];
    };
    static_assert(sizeof(Pf256RouterRowRes) == 48u, "Pf256RouterRowRes must be 48 B");

    for (uint32_t l = 0u; l < n_layers; ++l) {
        const volatile DsLayerDesc &ld = layer_desc(l);

        // 0a. DSpark hook: layers 37, 38, 39 save mean-of-4-streams for ALL total_rows in parallel!
        if (l >= 37u && l <= 39u && c.dspark_hidden_ring_dram_addr != 0u) {
            for (uint32_t r = rank; r < total_rows; r += nc) {
                noc0_read_sync(c.dram_noc0[r & 7u], scr + DS_PF256_X_STREAMS_OFF + (r >> 3) * (4u * DS_DIM * 2u),
                               DS_L1_SCRATCH_ADDR, 4u * DS_DIM * 2u);
                const auto *s0 = (const uint16_t *)(DS_L1_SCRATCH_ADDR + 0u * DS_DIM * 2u);
                const auto *s1 = (const uint16_t *)(DS_L1_SCRATCH_ADDR + 1u * DS_DIM * 2u);
                const auto *s2 = (const uint16_t *)(DS_L1_SCRATCH_ADDR + 2u * DS_DIM * 2u);
                const auto *s3 = (const uint16_t *)(DS_L1_SCRATCH_ADDR + 3u * DS_DIM * 2u);
                auto *mean_stg = (uint16_t *)(DS_L1_SCRATCH_ADDR + 4u * DS_DIM * 2u);
                for (uint32_t d = 0u; d < DS_DIM; ++d) {
                    const float mv = 0.25f * ((ds_math::bf16_to_f32(s0[d]) + ds_math::bf16_to_f32(s1[d])) +
                                              (ds_math::bf16_to_f32(s2[d]) + ds_math::bf16_to_f32(s3[d])));
                    mean_stg[d] = ds_math::f32_to_bf16(mv);
                }
                FENCE();
                const uint32_t hslot = (pos_base + r) % DS_SWA_RING;
                const uint32_t haddr =
                    c.dspark_hidden_ring_dram_addr + (hslot >> 3) * (3u * DS_DIM * 2u) + (l - 37u) * (DS_DIM * 2u);
                noc0_write_sync(c.dram_noc0[hslot & 7u], haddr, DS_L1_SCRATCH_ADDR + 4u * DS_DIM * 2u, DS_DIM * 2u);
            }
            sync_chip();
        }

        // Phase A0: Optional Engram (layers 1 & 14) across all chunks
        if ((ld.flags & DS_LAYER_FLAG_HAS_ENGRAM) != 0u) {
            const uint32_t ts = wall_clock();
            for (uint32_t ch_idx = 0u; ch_idx < n_chunks; ++ch_idx) {
                const uint32_t r0 = ch_idx << 5;
                const uint32_t cm = ((total_rows - r0) > 32u) ? 32u : (total_rows - r0);
                const uint32_t ch_x_off = DS_PF256_X_STREAMS_OFF + ch_idx * 4u * (4u * DS_DIM * 2u);
                const uint32_t ch_eng_off =
                    ((l == 14u) ? DS_PF256_ENGRAM_L14_OFF : DS_PF256_ENGRAM_L1_OFF) + ch_idx * 4u * 12288u;
                pf32_run_engram_layer(l, cm, ch_x_off, ch_eng_off);
            }
            if (rank == 0u) engram_cyc += uint64_t(wall_clock() - ts);
        }

        // Phase A1 (Stage-16A): Layer-Batched Load-Once Pre-Attention Sinkhorn + RMSNorm across ALL n_chunks!
        {
            const uint32_t ts = wall_clock();
            pf256_run_hc_all(ld.hc_attn_addr, total_rows, l == 0u, false, false);
            if (rank == 0u) hc_cyc += uint64_t(wall_clock() - ts);
        }

        // Phase A2 (Stage-17A): Layer-Batched Load-Once Causal MLA Attention + 120-Core Dual-NOC Post-Attn Sinkhorn!
        {
            const uint32_t ts = wall_clock();
            const uint32_t e0 = g_eth_cycles;
            pf256_run_layer_attn_all(l, pos_base, total_rows, force_scalar_attn);
            if (rank == 0u) {
                const uint32_t dt = wall_clock() - ts;
                const uint32_t de = g_eth_cycles - e0;
                attn_cyc += uint64_t((dt > de) ? (dt - de) : 0u);
            }
        }
        {
            const uint32_t ts = wall_clock();
            pf256_apply_hc_post_all(scr + kPf256AttnWoBOutOff, total_rows);
            if (rank == 0u) hc_cyc += uint64_t(wall_clock() - ts);
        }

        // Phase A3 (Stage-16A): Layer-Batched Load-Once Pre-FFN Sinkhorn + RMSNorm across ALL n_chunks!
        // Reads attn sub_pre from +512u, saves FFN (sub_pre, sub_post, sub_comb) to +512u AND next cur_pre to +0u!
        {
            const uint32_t ts = wall_clock();
            pf256_run_hc_all(ld.hc_ffn_addr, total_rows, false, true, true);
            if (rank == 0u) hc_cyc += uint64_t(wall_clock() - ts);
        }

        // Phase A4: Non-fused Router for all chunks (skipped when use_fused_rtr_sh == true; handled in Phase B0!)
        if (!use_fused_rtr_sh) {
            for (uint32_t ch_idx = 0u; ch_idx < n_chunks; ++ch_idx) {
                const uint32_t r0 = ch_idx << 5;
                const uint32_t cm = ((total_rows - r0) > 32u) ? 32u : (total_rows - r0);
                const uint32_t ch_hn_off = DS_PF256_HNORM_OFF + ch_idx * 4u * (DS_DIM * 2u);
                const uint32_t ts = wall_clock();
                pf32_tile_x_rg_from_dram(scr + ch_hn_off, DS_DIM * 2u, 0u, cm, DS_DIM, DS_L1_X_ACT_ADDR);
                pf32_mvmul_core(ld.router_gate_addr, DS_NUM_EXPERTS, DS_DIM, cm, DS_L1_X_ACT_ADDR, DS_L1_SCRATCH_ADDR,
                                rank, nc, false);
                sync_chip();

                constexpr uint32_t kRtrResL1 = DS_L1_SCRATCH_ADDR + 0x10000u;
                if (rank == 0u) {
                    noc0_read_sync(c.dram_noc0[0], ld.router_bias_addr, DS_L1_HC4_STREAMS_ADDR, DS_NUM_EXPERTS * 4u);
                    noc0_mcast_all(DS_L1_HC4_STREAMS_ADDR, DS_L1_HC4_STREAMS_ADDR, DS_NUM_EXPERTS * 4u, false);
                    noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, cm * DS_NUM_EXPERTS * 4u, false);
                }
                sync_chip();

                for (uint32_t lr = rank; lr < cm; lr += nc) {
                    auto *rr = (Pf256RouterRowRes *)(kRtrResL1 + lr * 48u);
                    router_score_row_o2((const float *)DS_L1_SCRATCH_ADDR, (const float *)DS_L1_HC4_STREAMS_ADDR, lr,
                                        cm, DS_NUM_EXPERTS, DS_TOP_K, (float *)(DS_L1_SCRATCH_ADDR + 0x14000u),
                                        rr->picks, rr->weights, fast_topk4);
                    FENCE();
                    if (rank > 0u) {
                        noc0_write_sync(c.lead_coord, kRtrResL1 + lr * 48u, kRtrResL1 + lr * 48u, 48u);
                    }
                }
                sync_chip();
                if (rank == 0u) {
                    noc0_write_sync(c.dram_noc0[0], scr + DS_PF256_STATE_OFF + 0x40000u + ch_idx * 1536u, kRtrResL1,
                                    1536u);
                    router_cyc += uint64_t(wall_clock() - ts);
                }
                sync_chip();
            }
        }

        const uint32_t dense_wfmt = (ld.flags & DS_LAYER_FLAG_BFP4_DENSE) ? 1u : 0u;
        const uint32_t dense_tile_b = (dense_wfmt == 1u) ? 144u : 272u;

        // Stage-12B: Fused 96-Core Single-Pass router (24) + shared_w1 (36) + shared_w3 (36) across all chunks!
        // Reads all 3 weight matrices ONCE from GDDR6 instead of 32x, and computes SwiGLU directly in L1 -> B8 h_sh!
        if (use_fused_rtr_sh) {
            const uint32_t ts = wall_clock();
            const uint32_t my_wfmt = (rank >= 24u) ? dense_wfmt : 0u;
            const uint32_t my_strip_b = 320u * ((my_wfmt == 1u) ? 144u : 272u); // 46,080 B or 87,040 B <= 224 KiB
            const uint32_t vc = rank & 3u;
            if (rank < 96u) {
                uint32_t w_base = ld.router_gate_addr;
                uint32_t s = rank;
                if (rank >= 60u) {
                    w_base = ld.shared_w3_addr;
                    s = rank - 60u;
                } else if (rank >= 24u) {
                    w_base = ld.shared_w1_addr;
                    s = rank - 24u;
                }
                uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
                noc0_read_chunked(c.dram_noc0[s & 7u], w_base + (s >> 3) * my_strip_b, DS_L1_MXFP4_EXP_ADDR,
                                  my_strip_b, 0u, vc, rd_i);
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 0u)) {
                }
                FENCE();
            }
            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[0], ld.router_bias_addr, DS_L1_HC4_STREAMS_ADDR, DS_NUM_EXPERTS * 4u);
                noc0_mcast_all(DS_L1_HC4_STREAMS_ADDR, DS_L1_HC4_STREAMS_ADDR, DS_NUM_EXPERTS * 4u, false);
            }
            sync_chip();

            for (uint32_t ch_idx = 0u; ch_idx < n_chunks; ++ch_idx) {
                const uint32_t r0 = ch_idx << 5;
                const uint32_t cm = ((total_rows - r0) > 32u) ? 32u : (total_rows - r0);
                const uint32_t ch_hn_off = DS_PF256_HNORM_OFF + ch_idx * 4u * (DS_DIM * 2u);
                const uint32_t rg = (cm <= 1u) ? 1u : ((cm + 7u) >> 3);
                const uint32_t x_grp_b = (cm <= 1u) ? 0u : (320u * 256u);
                const uint32_t strip_out_b = cm * 64u;
                const uint32_t m_eff_sh = (cm == 1u) ? 2u : cm;
                const uint32_t rg_sh = (m_eff_sh + 7u) >> 3;

                pf32_tile_x_rg_from_dram(scr + ch_hn_off, DS_DIM * 2u, 0u, cm, DS_DIM, DS_L1_X_ACT_ADDR);

                if (rank < 96u) {
                    setup_mvmul_cfg(my_wfmt, cm);
                    volatile DsBfp8MvmulDesc &md = mm_desc();
                    md.num_strips = 1u;
                    md.k_tiles = 320u;
                    md.chunk_tiles = 128u;
                    md.x_l1_addr = DS_L1_X_ACT_ADDR;
                    md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
                    md.w_ring_stride = my_strip_b;
                    md.w_ring_mask = 0xFFFFFFFFu;
                    md.out_ring_base = DS_L1_OUT_RING_ADDR;
                    md.out_ring_stride = 4096u;
                    md.preloaded_w = 1u;
                    md.m_rows = cm;
                    md.wfmt = my_wfmt;
                    md.row_groups = rg;
                    md.x_grp_bytes = x_grp_b;
                    FENCE();
                    run_workers(DS_WCMD_BFP8_MVMUL);

                    if (rank < 24u) {
                        // Stage-35 Rev2: Stream router strip directly to dead kPf256AttnQbOff DRAM (8-ch striped)!
                        // Eliminates 64x48 KiB Core-0 gather+mcast, 128 sync_chip()s, and serial 32-core scoring!
                        noc0_write_sync(c.dram_noc0[rank & 7u],
                                        scr + kPf256AttnQbOff + ch_idx * 0x2000u + (rank >> 3) * 2048u,
                                        DS_L1_OUT_RING_ADDR, strip_out_b);
                    } else if (rank < 60u) {
                        // Send shared_w1 strip directly to sibling core (rank + 36) holding shared_w3 for same strip!
                        if ((rank & 1u) == 0u) {
                            noc0_write_sync(c.all_coords[rank + 36u], DS_L1_OUT_RING_ADDR + 4096u, DS_L1_OUT_RING_ADDR,
                                            strip_out_b);
                        } else {
                            noc1_write_sync(c.all_coords[rank + 36u], DS_L1_OUT_RING_ADDR + 4096u, DS_L1_OUT_RING_ADDR,
                                            strip_out_b, vc);
                        }
                    }
                }
                sync_chip();

                if (rank >= 60u && rank < 96u) {
                    const uint32_t s = rank - 60u;
                    auto *dst_b8 = (uint16_t *)(DS_L1_OUT_RING_ADDR + 8192u);
                    pf256_shared_swiglu_strip_b8_o2((const float *)(DS_L1_OUT_RING_ADDR + 4096u),
                                                    (const float *)DS_L1_OUT_RING_ADDR, cm, rg_sh, dst_b8);
                    const uint32_t ch_aux_base = scr + DS_PF256_AUX_OFF + (ch_idx >> 3) * (4u * 9216u) + s * 256u;
                    uint32_t wr_i = PHYS_RD32(kNoc0WrAck);
                    for (uint32_t g = 0u; g < rg_sh; ++g) {
                        noc0_write_async(c.dram_noc0[ch_idx & 7u], ch_aux_base + g * 9216u,
                                         DS_L1_OUT_RING_ADDR + 8192u + g * 256u, 256u, 9u);
                        ++wr_i;
                    }
                    noc0_wait_wr_ack(wr_i, 9u);
                }
            }
            sync_chip();

            // Stage-35 Rev2: 120-Core Parallel Router Scoring + 64-Core Parallel DsPf256RouterOut Assembly!
            if (rank == 0u) {
                auto *rout = (DsPf256RouterOut *)(DS_L1_Y_ADDR + 0x10000u);
                memset((void *)rout, 0, uint32_t(offsetof(DsPf256RouterOut, router_picks)));
                memset((void *)rout->_pad, 0, sizeof(rout->_pad));
                if (n_chunks < (DS_PF256_MAX_ROWS >> 5)) {
                    const uint32_t rem_r = DS_PF256_MAX_ROWS - (n_chunks << 5);
                    memset((void *)rout->router_picks[n_chunks << 5], 0, rem_r * DS_TOP_K * sizeof(uint16_t));
                    memset((void *)rout->router_weights[n_chunks << 5], 0, rem_r * DS_TOP_K * sizeof(float));
                }
            }
            uint32_t seen_mask[12]{};
            for (uint32_t gr = rank; gr < total_rows; gr += nc) {
                const uint32_t ch_idx = gr >> 5;
                const uint32_t lr = gr & 31u;
                uint32_t rd_s = PHYS_RD32(kNoc0RdResp);
                for (uint32_t st = 0u; st < 24u; ++st) {
                    noc0_read_chunked(c.dram_noc0[st & 7u],
                                      scr + kPf256AttnQbOff + ch_idx * 0x2000u + (st >> 3) * 2048u + lr * 64u,
                                      DS_L1_SCRATCH_ADDR + st * 64u, 64u, 0u, vc, rd_s);
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_s) < 0 || !noc_id_idle(kNoc0, 0u)) {
                }
                FENCE();
                auto *rr = (Pf256RouterRowRes *)(DS_L1_SCRATCH_ADDR + 0x1000u);
                rr->_pad[0] = 0u;
                rr->_pad[1] = 0u;
                router_score_row_o2((const float *)DS_L1_SCRATCH_ADDR, (const float *)DS_L1_HC4_STREAMS_ADDR, 0u, 1u,
                                    DS_NUM_EXPERTS, DS_TOP_K, (float *)(DS_L1_SCRATCH_ADDR + 0x2000u), rr->picks,
                                    rr->weights, fast_topk4);
                for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                    const uint16_t eid = rr->picks[k];
                    if (eid < DS_NUM_EXPERTS && rr->weights[k] != 0.0f) {
                        seen_mask[eid >> 5] |= (1u << (eid & 31u));
                    }
                }
                FENCE();
                const uint32_t dst_slot = DS_L1_Y_ADDR + lr * 48u;
                if (rank == ch_idx) {
                    memcpy((void *)dst_slot, (const void *)rr, 48u);
                } else if ((gr & 1u) == 0u) {
                    noc0_write_sync(c.all_coords[ch_idx], dst_slot, DS_L1_SCRATCH_ADDR + 0x1000u, 48u);
                } else {
                    noc1_write_sync(c.all_coords[ch_idx], dst_slot, DS_L1_SCRATCH_ADDR + 0x1000u, 48u, vc);
                }
            }
            if (rank < total_rows) {
                memcpy((void *)DS_L1_OUT_RING_ADDR, (const void *)seen_mask, 48u);
                FENCE();
                const uint32_t dst_m = DS_L1_Y_ADDR + 0x2000u + rank * 48u;
                if (rank == 0u) {
                    memcpy((void *)dst_m, (const void *)DS_L1_OUT_RING_ADDR, 48u);
                } else if ((rank & 1u) == 0u) {
                    noc0_write_sync(c.lead_coord, dst_m, DS_L1_OUT_RING_ADDR, 48u);
                } else {
                    noc1_write_sync(c.lead_noc1_coord, dst_m, DS_L1_OUT_RING_ADDR, 48u, vc);
                }
            }
            sync_chip();

            if (rank < n_chunks) {
                const uint32_t ch_idx = rank;
                const uint32_t r0 = ch_idx << 5;
                const uint32_t cm = ((total_rows - r0) > 32u) ? 32u : (total_rows - r0);
                auto *p_stg = (uint16_t (*)[DS_TOP_K])DS_L1_SCRATCH_ADDR;
                auto *w_stg = (float (*)[DS_TOP_K])(DS_L1_SCRATCH_ADDR + 0x200u);
                for (uint32_t lr = 0u; lr < 32u; ++lr) {
                    if (lr < cm) {
                        const auto *rr = (const Pf256RouterRowRes *)(DS_L1_Y_ADDR + lr * 48u);
                        for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                            p_stg[lr][k] = rr->picks[k];
                            w_stg[lr][k] = rr->weights[k];
                        }
                    } else {
                        for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                            p_stg[lr][k] = 0u;
                            w_stg[lr][k] = 0.0f;
                        }
                    }
                }
                FENCE();
                const uint32_t dst_p =
                    DS_L1_Y_ADDR + 0x10000u + uint32_t(offsetof(DsPf256RouterOut, router_picks)) + ch_idx * 384u;
                const uint32_t dst_w =
                    DS_L1_Y_ADDR + 0x10000u + uint32_t(offsetof(DsPf256RouterOut, router_weights)) + ch_idx * 768u;
                if (rank == 0u) {
                    memcpy((void *)dst_p, (const void *)p_stg, 384u);
                    memcpy((void *)dst_w, (const void *)w_stg, 768u);
                } else if ((rank & 1u) == 0u) {
                    noc0_write_sync(c.lead_coord, dst_p, DS_L1_SCRATCH_ADDR, 384u);
                    noc0_write_sync(c.lead_coord, dst_w, DS_L1_SCRATCH_ADDR + 0x200u, 768u);
                } else {
                    noc1_write_sync(c.lead_noc1_coord, dst_p, DS_L1_SCRATCH_ADDR, 384u, vc);
                    noc1_write_sync(c.lead_noc1_coord, dst_w, DS_L1_SCRATCH_ADDR + 0x200u, 768u, vc);
                }
            }
            sync_chip();
            if (rank == 0u) router_cyc += uint64_t(wall_clock() - ts);
        }

        // Phase B0: Deduplicate ALL total_rows * 6 router picks -> write DsPf256RouterOut & ring router_seq!
        // Rings BEFORE Shared MLP so Host slot lookup + Zen-5 AVX-512 cold misses overlap with Shared MLP!
        // Stage-15C: When use_pcie_cpu_miss (Chip 0), push h_norm (GDDR6 NOC1 -> HostDmaBuf NOC0) across all 120 cores
        // BEFORE ringing router_seq so Host reads h_norm ZERO-COPY!
        uint32_t n_uniq_layer = 0u;
        {
            const uint32_t ts = wall_clock();
            if (use_pcie_cpu_miss) {
                pf256_push_hnorm_pcie(total_rows);
            }
            uint32_t rseq = 0u;
            if (rank == 0u) {
                if (use_fused_rtr_sh) {
                    auto *rout = (DsPf256RouterOut *)(DS_L1_Y_ADDR + 0x10000u);
                    uint32_t agg_mask[12]{};
                    const uint32_t active_r = (total_rows < nc) ? total_rows : nc;
                    for (uint32_t r_c = 0u; r_c < active_r; ++r_c) {
                        const auto *sm = (const uint32_t *)(DS_L1_Y_ADDR + 0x2000u + r_c * 48u);
                        for (uint32_t w = 0u; w < 12u; ++w) {
                            agg_mask[w] |= sm[w];
                        }
                    }
                    uint32_t n_u = 0u;
                    for (uint32_t e = 0u; e < DS_NUM_EXPERTS; ++e) {
                        if ((agg_mask[e >> 5] & (1u << (e & 31u))) != 0u) {
                            rout->unique_experts[n_u++] = uint16_t(e);
                        }
                    }
                    rseq = mb.router_seq + 1u;
                    rout->router_seq = rseq;
                    rout->router_layer = l;
                    rout->num_unique_experts = n_u;
                    rout->total_rows = total_rows;
                    n_uniq_layer = n_u;
                    FENCE();

                    noc0_write_sync(c.dram_noc0[0], scr + DS_PF256_EXCHANGE_OFF, DS_L1_Y_ADDR + 0x10000u,
                                    sizeof(DsPf256RouterOut));
                } else {
                    noc0_read_sync(c.dram_noc0[0], scr + DS_PF256_STATE_OFF + 0x40000u, DS_L1_SCRATCH_ADDR,
                                   n_chunks * 1536u);
                    auto *rout = (DsPf256RouterOut *)(DS_L1_SCRATCH_ADDR + 0x18000u);
                    memset((void *)rout, 0, sizeof(DsPf256RouterOut));
                    uint8_t seen[DS_NUM_EXPERTS];
                    memset((void *)seen, 0, sizeof(seen));
                    for (uint32_t ch_idx = 0u; ch_idx < n_chunks; ++ch_idx) {
                        const uint32_t r0 = ch_idx << 5;
                        const uint32_t cm = ((total_rows - r0) > 32u) ? 32u : (total_rows - r0);
                        const auto *ch_rr = (const Pf256RouterRowRes *)(DS_L1_SCRATCH_ADDR + ch_idx * 1536u);
                        for (uint32_t lr = 0u; lr < cm; ++lr) {
                            const uint32_t gr = r0 + lr;
                            for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                                const uint16_t eid = ch_rr[lr].picks[k];
                                rout->router_picks[gr][k] = eid;
                                rout->router_weights[gr][k] = ch_rr[lr].weights[k];
                                if (eid < DS_NUM_EXPERTS && ch_rr[lr].weights[k] != 0.0f) seen[eid] = 1u;
                            }
                        }
                    }
                    uint32_t n_u = 0u;
                    for (uint32_t e = 0u; e < DS_NUM_EXPERTS; ++e) {
                        if (seen[e] != 0u) {
                            rout->unique_experts[n_u++] = uint16_t(e);
                        }
                    }
                    rseq = mb.router_seq + 1u;
                    rout->router_seq = rseq;
                    rout->router_layer = l;
                    rout->num_unique_experts = n_u;
                    rout->total_rows = total_rows;
                    n_uniq_layer = n_u;
                    FENCE();

                    noc0_write_sync(c.dram_noc0[0], scr + DS_PF256_EXCHANGE_OFF, DS_L1_SCRATCH_ADDR + 0x18000u,
                                    sizeof(DsPf256RouterOut));
                }
                mb.router_layer = l;
                mb.num_unique_experts = n_uniq_layer;
                mb.next_layer_hint_cnt = 0u;
                FENCE();
                if (!use_pcie_cpu_miss) {
                    mb.router_seq = rseq;
                    FENCE();
                }
            }
            sync_chip();
            if (use_pcie_cpu_miss && rank == 0u) {
                mb.router_seq = rseq;
                FENCE();
            }
            if (rank == 0u) router_cyc += uint64_t(wall_clock() - ts);
        }

        // Phase B1: Overlapped Shared Expert MLP -> writes directly to DS_PF256_FFN_ACC_OFF!
        // Stage-12B: When use_fused_rtr_sh == true, shared_w1/w3/SwiGLU are ALREADY done (B8 h_sh in DS_PF256_AUX_OFF);
        // preload ALL strips of shared_w2 (<= 4 strips x 9,792 B = 39 KiB <= 224 KiB) ONCE into L1 and stream all chunks!
        {
            const uint32_t ts = wall_clock();
            if (use_fused_rtr_sh) {
                constexpr uint32_t kW2Strips = DS_DIM >> 4; // 320
                const uint32_t w2_strip_b = 36u * dense_tile_b; // 9,792 B (BFP8) or 5,184 B (BFP4, 64B-aligned)
                const uint32_t my_strips = (kW2Strips > rank) ? ((kW2Strips - 1u - rank) / nc + 1u) : 0u;
                const uint32_t vc = rank & 3u;
                if (my_strips > 0u) {
                    uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
                    for (uint32_t s = 0u; s < my_strips; ++s) {
                        const uint32_t gs = rank + s * nc;
                        noc0_read_chunked(c.dram_noc0[gs & 7u], ld.shared_w2_addr + (gs >> 3) * w2_strip_b,
                                          DS_L1_MXFP4_EXP_ADDR + s * w2_strip_b, w2_strip_b, 0u, vc, rd_i);
                    }
                    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 0u)) {
                    }
                    FENCE();
                }

                for (uint32_t ch_idx = 0u; ch_idx < n_chunks; ++ch_idx) {
                    const uint32_t r0 = ch_idx << 5;
                    const uint32_t cm = ((total_rows - r0) > 32u) ? 32u : (total_rows - r0);
                    const uint32_t m_eff_sh = (cm == 1u) ? 2u : cm;
                    const uint32_t rg_sh = (m_eff_sh + 7u) >> 3;
                    const uint32_t ch_ffn_off = DS_PF256_FFN_ACC_OFF + ch_idx * 4u * (DS_DIM * 4u);

                    if (rank == 0u) {
                        const uint32_t h_bytes = rg_sh * 9216u;
                        uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
                        noc0_read_chunked(c.dram_noc0[ch_idx & 7u],
                                          scr + DS_PF256_AUX_OFF + (ch_idx >> 3) * (4u * 9216u), DS_L1_X_ACT_ADDR,
                                          h_bytes, 0u, 0u, rd_i);
                        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 0u)) {
                        }
                        FENCE();
                        noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, h_bytes, false);
                    }
                    sync_chip();

                    if (my_strips > 0u) {
                        setup_mvmul_cfg(dense_wfmt, m_eff_sh);
                        volatile DsBfp8MvmulDesc &md = mm_desc();
                        md.num_strips = my_strips;
                        md.k_tiles = 36u;
                        md.chunk_tiles = 128u;
                        md.x_l1_addr = DS_L1_X_ACT_ADDR;
                        md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
                        md.w_ring_stride = w2_strip_b;
                        md.w_ring_mask = 0xFFFFFFFFu;
                        md.out_ring_base = DS_L1_OUT_RING_ADDR;
                        md.out_ring_stride = 2048u;
                        md.preloaded_w = 1u;
                        md.m_rows = m_eff_sh;
                        md.wfmt = dense_wfmt;
                        md.row_groups = rg_sh;
                        md.x_grp_bytes = 9216u;
                        FENCE();
                        run_workers(DS_WCMD_BFP8_MVMUL);

                        uint32_t wr_i = PHYS_RD32(kNoc0WrAck);
                        for (uint32_t s = 0u; s < my_strips; ++s) {
                            const uint32_t gs = rank + s * nc;
                            const uint32_t out_s = DS_L1_OUT_RING_ADDR + s * 2048u;
                            for (uint32_t b = 0u; b < cm; ++b) {
                                while ((int32_t)(wr_i - PHYS_RD32(kNoc0WrAck)) >= 8) {
                                }
                                noc0_write_async(c.dram_noc0[b & 7u],
                                                 scr + ch_ffn_off + (b >> 3) * (DS_DIM * 4u) + gs * 64u,
                                                 out_s + b * 64u, 64u, 9u);
                                ++wr_i;
                            }
                        }
                        noc0_wait_wr_ack(wr_i, 9u);
                    }
                    sync_chip();
                }
            } else {
                for (uint32_t ch_idx = 0u; ch_idx < n_chunks; ++ch_idx) {
                    const uint32_t r0 = ch_idx << 5;
                    const uint32_t cm = ((total_rows - r0) > 32u) ? 32u : (total_rows - r0);
                    const uint32_t ch_hn_off = DS_PF256_HNORM_OFF + ch_idx * 4u * (DS_DIM * 2u);
                    const uint32_t ch_ffn_off = DS_PF256_FFN_ACC_OFF + ch_idx * 4u * (DS_DIM * 4u);

                    pf32_tile_x_rg_from_dram(scr + ch_hn_off, DS_DIM * 2u, 0u, cm, DS_DIM, DS_L1_X_ACT_ADDR);
                    if (nc >= 72u) {
                        if (rank < 36u) {
                            pf32_mvmul_core(ld.shared_w1_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, cm, DS_L1_X_ACT_ADDR,
                                            DS_L1_SCRATCH_ADDR, rank, 36u, false, dense_wfmt);
                        } else if (rank < 72u) {
                            pf32_mvmul_core(ld.shared_w3_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, cm, DS_L1_X_ACT_ADDR,
                                            DS_L1_SCRATCH_ADDR + 0x14000u, rank - 36u, 36u, false, dense_wfmt);
                        }
                        sync_chip();
                    } else {
                        pf32_mvmul_core(ld.shared_w1_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, cm, DS_L1_X_ACT_ADDR,
                                        DS_L1_SCRATCH_ADDR, rank, nc, false, dense_wfmt);
                        sync_chip();
                        pf32_mvmul_core(ld.shared_w3_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, cm, DS_L1_X_ACT_ADDR,
                                        DS_L1_SCRATCH_ADDR + 0x14000u, rank, nc, false, dense_wfmt);
                        sync_chip();
                    }
                    if (rank == 0u) {
                        noc0_mcast_all(DS_L1_SCRATCH_ADDR, DS_L1_SCRATCH_ADDR, 0x28000u, false);
                    }
                    sync_chip();
                    for (uint32_t lr = rank; lr < cm; lr += nc) {
                        auto *h_sh = (uint16_t *)(DS_L1_HC4_STREAMS_ADDR + 0x1000u);
                        shared_swiglu_row_o2((const float *)DS_L1_SCRATCH_ADDR,
                                             (const float *)(DS_L1_SCRATCH_ADDR + 0x14000u), lr, cm, h_sh,
                                             DS_MOE_HIDDEN_CHIP);
                        FENCE();
                        noc0_write_sync(c.dram_noc0[lr & 7u], scr + DS_PF32_AUX_OFF + (lr >> 3) * 16384u,
                                        DS_L1_HC4_STREAMS_ADDR + 0x1000u, DS_MOE_HIDDEN_CHIP * 2u);
                    }
                    sync_chip();

                    pf32_tile_x_rg_from_dram(scr + DS_PF32_AUX_OFF, 16384u, 0u, cm, DS_MOE_HIDDEN_CHIP,
                                             DS_L1_X_ACT_ADDR);
                    pf32_mvmul_core(ld.shared_w2_addr, DS_DIM, DS_MOE_HIDDEN_CHIP, cm, DS_L1_X_ACT_ADDR,
                                    scr + DS_PF32_MVMUL_OUT_OFF, rank, nc, true, dense_wfmt);
                    sync_chip();

                    const uint32_t strip_b = cm * 64u;
                    const uint32_t vc = rank & 3u;
                    for (uint32_t chunk = rank; chunk < 20u; chunk += nc) {
                        const uint32_t st0 = chunk * 16u;
                        uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
                        for (uint32_t s = 0u; s < 16u; ++s) {
                            const uint32_t gs = st0 + s;
                            noc0_read_chunked(c.dram_noc0[gs & 7u], scr + DS_PF32_MVMUL_OUT_OFF + (gs >> 3) * strip_b,
                                              DS_L1_SCRATCH_ADDR + s * strip_b, strip_b, 0u, vc, rd_i);
                        }
                        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 0u)) {
                        }
                        FENCE();
                        const auto *src_sm = (const float *)DS_L1_SCRATCH_ADDR;
                        auto *row_tmp = (float *)(DS_L1_SCRATCH_ADDR + 0x10000u);
                        for (uint32_t b = 0u; b < cm; ++b) {
                            for (uint32_t st = 0u; st < 16u; ++st) {
                                memcpy((void *)(row_tmp + st * 16u), (const void *)(src_sm + (st * cm + b) * 16u), 64u);
                            }
                            FENCE();
                            noc0_write_sync(c.dram_noc0[b & 7u],
                                            scr + ch_ffn_off + (b >> 3) * (DS_DIM * 4u) + chunk * 1024u,
                                            DS_L1_SCRATCH_ADDR + 0x10000u, 1024u);
                        }
                    }
                    sync_chip();
                }
            }
            if (rank == 0u) shared_cyc += uint64_t(wall_clock() - ts);
        }

        // Phase B2: Load 4-segment in-L1 sharded ffn_acc (120-core 6-way sharded for <=2048 rows on nc>=120,
        // or 20-core for <=256 rows on 20<=nc<120) + Wait for slots_ready_seq + Compact CSR!
        if (nc >= 120u) {
            if (l1_acc_rows > 0u && rank < 120u) {
                const uint32_t my_s = rank / 20u;
                const uint32_t my_r = rank - my_s * 20u;
                const uint32_t vc = rank & 3u;
                uint32_t rd0 = PHYS_RD32(kNoc0RdResp);
                uint32_t rd1 = PHYS_RD32(kNoc1RdResp);
                for (uint32_t row = my_s, slot = 0u; row < l1_acc_rows; row += 6u, ++slot) {
                    const uint32_t d_addr = scr + DS_PF256_FFN_ACC_OFF + (row >> 3) * (DS_DIM * 4u) + my_r * 1024u;
                    const uint32_t l_addr = pf256_l1_acc_slot_addr(slot);
                    if ((slot & 3u) != 3u) {
                        noc0_read_chunked(c.dram_noc0[row & 7u], d_addr, l_addr, 1024u, 0u, vc, rd0);
                    } else {
                        noc1_read_chunked(c.dram_noc1[row & 7u], d_addr, l_addr, 1024u, 0u, vc, rd1);
                    }
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd0) < 0 || !noc_id_idle(kNoc0, 0u) ||
                       (int32_t)(PHYS_RD32(kNoc1RdResp) - rd1) < 0 || !noc_id_idle(kNoc1, 0u)) {
                }
                FENCE();
            }
            if (l1_acc_rows > 0u) {
                sync_chip();
            }
        } else if (nc >= 20u && !use_dram_acc) {
            if (rank < 20u) {
                const uint32_t vc = rank & 3u;
                uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
                for (uint32_t r = 0u; r < total_rows; ++r) {
                    noc0_read_chunked(c.dram_noc0[r & 7u],
                                      scr + DS_PF256_FFN_ACC_OFF + (r >> 3) * (DS_DIM * 4u) + rank * 1024u,
                                      kPf256L1FfnChunkAcc + r * 1024u, 1024u, 0u, vc, rd_i);
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 0u)) {
                }
                FENCE();
            }
            sync_chip();
        }

        uint32_t target_seq = 0u;
        bool has_cpu_miss = false;
        bool has_pcie_stream = false;

        // Stage-18A: Wait immediately for slots_ready_seq (hot resident slots only -> <0.2 ms!),
        // then run Phase B2 (Hot mx) in 100% overlap with Zen-5 packing <=30 stream experts + starting cpu_miss!
        if (!bypass_host_dma) {
            if (rank == 0u) {
                const uint32_t t_w0 = wall_clock();
                target_seq = mb.router_seq;
                while (mb.slots_ready_seq != target_seq) {
                    FENCE();
                }
                host_wait_cyc += uint64_t(wall_clock() - t_w0);
                has_cpu_miss = (c.chip_rank == 0u && mb.cpu_miss_active != 0u);
                has_pcie_stream = (mb.pcie_pull_active != 0u);
                *(volatile uint32_t *)DS_L1_SCALAR_ADDR = has_pcie_stream ? 1u : 0u;
                FENCE();
                noc0_mcast_all(DS_L1_SCALAR_ADDR, DS_L1_SCALAR_ADDR, 16u, false);
            }
            sync_chip();
            has_pcie_stream = (*(const volatile uint32_t *)DS_L1_SCALAR_ADDR != 0u);
        }

        // Phase B2: Execute ALL HOT resident MXFP4 experts immediately (overlapped with Zen-5 stream pack + cpu_miss)!
        pf256_build_and_run_mxfp4_slots(DS_PF256_SLOTS_IN_OFF, n_uniq_layer, total_rows, use_dram_acc, l1_acc_rows,
                                        mxfp4_cyc);

        // Phase B3 (Stage-18A): Wait for Zen-5 stream pack completion (already done -> ~0 ms pack_wait!),
        // pull ALL <=30 streamed experts in ONE continuous 120-core Dual-NOC sweep, then run streamed MXFP4 experts!
        if (has_pcie_stream) {
            if (rank == 0u) {
                const uint32_t t_w0 = wall_clock();
                while (mb.pcie_pull_seq != target_seq) {
                    FENCE();
                }
                noc0_read_sync(c.dram_noc0[0], scr + DS_PF256_STREAM_DESC_OFF, DS_L1_SCALAR_ADDR,
                               sizeof(DsPf256StreamDesc));
                FENCE();
                noc0_mcast_all(DS_L1_SCALAR_ADDR, DS_L1_SCALAR_ADDR, sizeof(DsPf256StreamDesc), false);
                host_wait_cyc += uint64_t(wall_clock() - t_w0);
            }
            sync_chip();
            const auto *sdesc = (const volatile DsPf256StreamDesc *)DS_L1_SCALAR_ADDR;
            uint32_t pull_cnt = sdesc->count;
            if (pull_cnt > DS_PF256_PCIE_MAX_STREAM_NF2) {
                pull_cnt = DS_PF256_PCIE_MAX_STREAM_NF2;
            }
            if (pull_cnt > 0u) {
                const uint32_t t_p0 = (rank == 0u) ? wall_clock() : 0u;
                uint32_t local_slots[DS_PF256_PCIE_MAX_STREAM_NF2];
                for (uint32_t i = 0u; i < pull_cnt; ++i) {
                    local_slots[i] = sdesc->slot_addrs[i];
                }
                pf256_pull_pcie_batch(pull_cnt, 0u, local_slots);
                sync_chip();
                if (rank == 0u) {
                    mb.pcie_pull_done_seq = target_seq;
                    FENCE();
                    host_wait_cyc += uint64_t(wall_clock() - t_p0);
                }
            }
            pf256_build_and_run_mxfp4_slots(DS_PF256_STREAM_SLOTS_IN_OFF, n_uniq_layer, total_rows, use_dram_acc,
                                            l1_acc_rows, mxfp4_cyc);
        }

        // Phase B4: 20-Core Parallel 8-Ch Striped Zen-5 Cold-Miss Fold + Flush (if !use_dram_acc) + 4-Chip ERISC1 AR!
        if (rank == 0u) {
            if (has_cpu_miss) {
                const uint32_t t_w0 = wall_clock();
                while (mb.cpu_miss_seq != target_seq) {
                    FENCE();
                }
                host_wait_cyc += (wall_clock() - t_w0);
            }
            *(volatile uint32_t *)DS_L1_SCALAR_ADDR = has_cpu_miss ? 1u : 0u;
            FENCE();
            noc0_mcast_all(DS_L1_SCALAR_ADDR, DS_L1_SCALAR_ADDR, 16u, false);
        }
        sync_chip();
        const bool layer_has_cpu_miss = (*(const volatile uint32_t *)DS_L1_SCALAR_ADDR != 0u);

        // Stage-15C: Pull cpu_miss_out from Chip 0 HostDmaBuf (NOC0 PCIe read -> L1 -> NOC1 GDDR6 write) across all 120 cores!
        if (layer_has_cpu_miss && use_pcie_cpu_miss) {
            pf256_pull_cpu_miss_pcie(total_rows);
            sync_chip();
        }

        if (nc >= 120u) {
            if (rank < 120u) {
                const uint32_t my_s = rank / 20u;
                const uint32_t my_r = rank - my_s * 20u;
                const uint32_t vc = rank & 3u;
                // Stage-17B + Stage-35C: 120-Core Parallel cpu_miss Fold + 3:1 NIU-Balanced Flush of 4-segment L1 acc!
                if (l1_acc_rows > 0u) {
                    uint32_t wr0_i = PHYS_RD32(kNoc0WrAck);
                    uint32_t wr1_i = PHYS_RD32(kNoc1WrAck);
                    bool any_wr0 = false;
                    bool any_wr1 = false;
                    if (layer_has_cpu_miss) {
                        uint32_t slot = 0u;
                        uint32_t row = my_s;
                        while (row < l1_acc_rows) {
                            uint32_t batch_rows_l[32];
                            uint32_t batch_slots_l[32];
                            uint32_t nr = 0u;
                            uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
                            while (row < l1_acc_rows && nr < 32u) {
                                batch_rows_l[nr] = row;
                                batch_slots_l[nr] = slot;
                                noc0_read_chunked(c.dram_noc0[row & 7u],
                                                  scr + DS_PF256_CPU_MISS_OUT_OFF + (row >> 3) * (DS_DIM * 4u) +
                                                      my_r * 1024u,
                                                  DS_L1_MXFP4_EXP_ADDR + nr * 1024u, 1024u, 0u, vc, rd_i);
                                ++nr;
                                row += 6u;
                                ++slot;
                            }
                            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 0u)) {
                            }
                            FENCE();
                            for (uint32_t i = 0u; i < nr; ++i) {
                                add_f32_256_o2((float *)pf256_l1_acc_slot_addr(batch_slots_l[i]),
                                               (const float *)(DS_L1_MXFP4_EXP_ADDR + i * 1024u));
                            }
                            FENCE();
                            for (uint32_t i = 0u; i < nr; ++i) {
                                const uint32_t rr = batch_rows_l[i];
                                const uint32_t d_addr =
                                    scr + DS_PF256_FFN_ACC_OFF + (rr >> 3) * (DS_DIM * 4u) + my_r * 1024u;
                                const uint32_t l_addr = pf256_l1_acc_slot_addr(batch_slots_l[i]);
                                if ((i & 3u) != 3u) {
                                    while ((int32_t)(wr0_i - PHYS_RD32(kNoc0WrAck)) >= 8) {
                                    }
                                    noc0_write_async(c.dram_noc0[rr & 7u], d_addr, l_addr, 1024u, 9u, vc);
                                    ++wr0_i;
                                    any_wr0 = true;
                                } else {
                                    while ((int32_t)(wr1_i - PHYS_RD32(kNoc1WrAck)) >= 6) {
                                    }
                                    noc1_write_async(c.dram_noc1[rr & 7u], d_addr, l_addr, 1024u, 9u, vc);
                                    ++wr1_i;
                                    any_wr1 = true;
                                }
                            }
                        }
                    } else {
                        for (uint32_t row = my_s, slot = 0u; row < l1_acc_rows; row += 6u, ++slot) {
                            const uint32_t d_addr =
                                scr + DS_PF256_FFN_ACC_OFF + (row >> 3) * (DS_DIM * 4u) + my_r * 1024u;
                            const uint32_t l_addr = pf256_l1_acc_slot_addr(slot);
                            if ((slot & 3u) != 3u) {
                                while ((int32_t)(wr0_i - PHYS_RD32(kNoc0WrAck)) >= 8) {
                                }
                                noc0_write_async(c.dram_noc0[row & 7u], d_addr, l_addr, 1024u, 9u, vc);
                                ++wr0_i;
                                any_wr0 = true;
                            } else {
                                while ((int32_t)(wr1_i - PHYS_RD32(kNoc1WrAck)) >= 6) {
                                }
                                noc1_write_async(c.dram_noc1[row & 7u], d_addr, l_addr, 1024u, 9u, vc);
                                ++wr1_i;
                                any_wr1 = true;
                            }
                        }
                    }
                    if (any_wr0) {
                        noc0_wait_wr_ack(wr0_i, 9u);
                    }
                    if (any_wr1) {
                        noc1_wait_wr_ack(wr1_i, 9u);
                    }
                }
                if (layer_has_cpu_miss && total_rows > l1_acc_rows) {
                    const uint32_t q0 = (l1_acc_rows * 43691u) >> 18;
                    uint32_t row = q0 * 6u + my_s;
                    if (row < l1_acc_rows) row += 6u;
                    while (row < total_rows) {
                        uint32_t batch_rows_l[32];
                        uint32_t nr = 0u;
                        uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
                        while (row < total_rows && nr < 32u) {
                            batch_rows_l[nr] = row;
                            const uint32_t row_off = (row >> 3) * (DS_DIM * 4u) + my_r * 1024u;
                            noc0_read_chunked(c.dram_noc0[row & 7u], scr + DS_PF256_FFN_ACC_OFF + row_off,
                                              kPf256L1ActWork + nr * 1024u, 1024u, 0u, vc, rd_i);
                            noc0_read_chunked(c.dram_noc0[row & 7u], scr + DS_PF256_CPU_MISS_OUT_OFF + row_off,
                                              DS_L1_MXFP4_EXP_ADDR + nr * 1024u, 1024u, 0u, vc, rd_i);
                            ++nr;
                            row += 6u;
                        }
                        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 0u)) {
                        }
                        FENCE();
                        for (uint32_t i = 0u; i < nr; ++i) {
                            add_f32_256_o2((float *)(kPf256L1ActWork + i * 1024u),
                                           (const float *)(DS_L1_MXFP4_EXP_ADDR + i * 1024u));
                        }
                        FENCE();
                        uint32_t wr1_i = PHYS_RD32(kNoc1WrAck);
                        for (uint32_t i = 0u; i < nr; ++i) {
                            while ((int32_t)(wr1_i - PHYS_RD32(kNoc1WrAck)) >= 6) {
                            }
                            const uint32_t rr = batch_rows_l[i];
                            noc1_write_async(c.dram_noc1[rr & 7u],
                                             scr + DS_PF256_FFN_ACC_OFF + (rr >> 3) * (DS_DIM * 4u) + my_r * 1024u,
                                             kPf256L1ActWork + i * 1024u, 1024u, 9u, vc);
                            ++wr1_i;
                        }
                        noc1_wait_wr_ack(wr1_i, 9u);
                    }
                }
            }
            sync_chip();
        } else if (nc >= 20u) {
            if (rank < 20u) {
                const uint32_t vc = rank & 3u;
                if (!use_dram_acc) {
                    if (layer_has_cpu_miss) {
                        for (uint32_t r0 = 0u; r0 < total_rows; r0 += 32u) {
                            const uint32_t nr = ((total_rows - r0) > 32u) ? 32u : (total_rows - r0);
                            uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
                            for (uint32_t i = 0u; i < nr; ++i) {
                                const uint32_t r = r0 + i;
                                noc0_read_chunked(c.dram_noc0[r & 7u],
                                                  scr + DS_PF256_CPU_MISS_OUT_OFF + (r >> 3) * (DS_DIM * 4u) +
                                                      rank * 1024u,
                                                  DS_L1_MXFP4_EXP_ADDR + i * 1024u, 1024u, 0u, vc, rd_i);
                            }
                            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 0u)) {
                            }
                            FENCE();
                            for (uint32_t i = 0u; i < nr; ++i) {
                                add_f32_256_o2((float *)(kPf256L1FfnChunkAcc + (r0 + i) * 1024u),
                                               (const float *)(DS_L1_MXFP4_EXP_ADDR + i * 1024u));
                            }
                            FENCE();
                        }
                    }
                    uint32_t wr_i = PHYS_RD32(kNoc0WrAck);
                    for (uint32_t r = 0u; r < total_rows; ++r) {
                        while ((int32_t)(wr_i - PHYS_RD32(kNoc0WrAck)) >= 8) {
                        }
                        noc0_write_async(c.dram_noc0[r & 7u],
                                         scr + DS_PF256_FFN_ACC_OFF + (r >> 3) * (DS_DIM * 4u) + rank * 1024u,
                                         kPf256L1FfnChunkAcc + r * 1024u, 1024u, 9u);
                        ++wr_i;
                    }
                    noc0_wait_wr_ack(wr_i, 9u);
                } else if (layer_has_cpu_miss) {
                    for (uint32_t r0 = 0u; r0 < total_rows; r0 += 32u) {
                        const uint32_t nr = ((total_rows - r0) > 32u) ? 32u : (total_rows - r0);
                        uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
                        for (uint32_t i = 0u; i < nr; ++i) {
                            const uint32_t r = r0 + i;
                            const uint32_t row_off = (r >> 3) * (DS_DIM * 4u) + rank * 1024u;
                            noc0_read_chunked(c.dram_noc0[r & 7u], scr + DS_PF256_FFN_ACC_OFF + row_off,
                                              kPf256L1FfnChunkAcc + i * 1024u, 1024u, 0u, vc, rd_i);
                            noc0_read_chunked(c.dram_noc0[r & 7u], scr + DS_PF256_CPU_MISS_OUT_OFF + row_off,
                                              DS_L1_MXFP4_EXP_ADDR + i * 1024u, 1024u, 0u, vc, rd_i);
                        }
                        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 0u)) {
                        }
                        FENCE();
                        for (uint32_t i = 0u; i < nr; ++i) {
                            add_f32_256_o2((float *)(kPf256L1FfnChunkAcc + i * 1024u),
                                           (const float *)(DS_L1_MXFP4_EXP_ADDR + i * 1024u));
                        }
                        FENCE();
                        uint32_t wr_i = PHYS_RD32(kNoc0WrAck);
                        for (uint32_t i = 0u; i < nr; ++i) {
                            while ((int32_t)(wr_i - PHYS_RD32(kNoc0WrAck)) >= 8) {
                            }
                            const uint32_t r = r0 + i;
                            noc0_write_async(c.dram_noc0[r & 7u],
                                             scr + DS_PF256_FFN_ACC_OFF + (r >> 3) * (DS_DIM * 4u) + rank * 1024u,
                                             kPf256L1FfnChunkAcc + i * 1024u, 1024u, 9u);
                            ++wr_i;
                        }
                        noc0_wait_wr_ack(wr_i, 9u);
                    }
                }
            }
            sync_chip();
        } else {
            if (rank == 0u && layer_has_cpu_miss) {
                for (uint32_t r = 0u; r < total_rows; ++r) {
                    const uint32_t row_off = (r >> 3) * (DS_DIM * 4u);
                    noc0_read_sync(c.dram_noc0[r & 7u], scr + DS_PF256_FFN_ACC_OFF + row_off, DS_L1_SCRATCH_ADDR,
                                   DS_DIM * 4u);
                    noc0_read_sync(c.dram_noc0[r & 7u], scr + DS_PF256_CPU_MISS_OUT_OFF + row_off,
                                   DS_L1_SCRATCH_ADDR + 0x8000u, DS_DIM * 4u);
                    add_f32_o2((float *)DS_L1_SCRATCH_ADDR, (const float *)(DS_L1_SCRATCH_ADDR + 0x8000u), DS_DIM);
                    FENCE();
                    noc0_write_sync(c.dram_noc0[r & 7u], scr + DS_PF256_FFN_ACC_OFF + row_off, DS_L1_SCRATCH_ADDR,
                                    DS_DIM * 4u);
                }
            }
            sync_chip();
        }

        pf32_all_reduce_rows_dram(scr + DS_PF256_FFN_ACC_OFF, total_rows);

        // Phase B5 (Stage-16A): Layer-Batched 120-Core Post-FFN Sinkhorn residual update across ALL n_chunks!
        // (Next layer's cur_pre was already saved to DS_PF256_STATE_OFF + ch_idx * 4096u by Phase A3!)
        {
            const uint32_t ts = wall_clock();
            pf256_apply_hc_post_all(scr + DS_PF256_FFN_ACC_OFF, total_rows);
            if (rank == 0u) hc_cyc += uint64_t(wall_clock() - ts);
        }
        if (rank == 0u) {
            const uint32_t now = wall_clock();
            total_cyc += uint64_t(uint32_t(now - t_prev));
            t_prev = now;
        }
    }

    // Optional Final Collapse + Final RMSNorm + 4-Chip 129K LM Head on LAST row (total_rows - 1, B=1 fast!)
    if (run_lm_head) {
        const uint32_t ts = wall_clock();
        if (rank == 0u) {
            const uint32_t last_r = total_rows - 1u;
            const uint32_t last_lr = last_r & 31u;
            noc0_read_sync(c.dram_noc0[0], scr + DS_PF256_STATE_OFF + (n_chunks - 1u) * 4096u, DS_L1_SCRATCH_ADDR, 512u);
            memcpy((void *)g_pf32_cur_pre, (const void *)DS_L1_SCRATCH_ADDR, 512u);
            noc0_read_sync(c.dram_noc0[0], c.final_norm_dram_addr, DS_L1_NORM_W_ADDR, DS_DIM * 4u);
            noc0_read_sync(c.dram_noc0[last_r & 7u], scr + DS_PF256_X_STREAMS_OFF + (last_r >> 3) * (4u * DS_DIM * 2u),
                           DS_L1_Y_ADDR, 4u * DS_DIM * 2u);
            const auto *fnw = (const float *)DS_L1_NORM_W_ADDR;
            const auto *s0 = (const uint16_t *)(DS_L1_Y_ADDR + 0u * DS_DIM * 2u);
            const auto *s1 = (const uint16_t *)(DS_L1_Y_ADDR + 1u * DS_DIM * 2u);
            const auto *s2 = (const uint16_t *)(DS_L1_Y_ADDR + 2u * DS_DIM * 2u);
            const auto *s3 = (const uint16_t *)(DS_L1_Y_ADDR + 3u * DS_DIM * 2u);
            auto *tmp_f32 = (float *)DS_L1_SCRATCH_ADDR;
            float sum_sq = 0.0f;
            for (uint32_t d = 0u; d < DS_DIM; ++d) {
                const float v = g_pf32_cur_pre[last_lr][0] * ds_math::bf16_to_f32(s0[d]) +
                                g_pf32_cur_pre[last_lr][1] * ds_math::bf16_to_f32(s1[d]) +
                                g_pf32_cur_pre[last_lr][2] * ds_math::bf16_to_f32(s2[d]) +
                                g_pf32_cur_pre[last_lr][3] * ds_math::bf16_to_f32(s3[d]);
                const float vb = ds_math::bf16_to_f32(ds_math::f32_to_bf16(v));
                tmp_f32[d] = vb;
                sum_sq += vb * vb;
            }
            const float inv_rms = ds_math::fast_rsqrt(sum_sq * (1.0f / float(DS_DIM)) + 1.0e-20f);
            auto *hn = (uint16_t *)DS_L1_X_ACT_ADDR;
            for (uint32_t d = 0u; d < DS_DIM; ++d) {
                hn[d] = ds_math::f32_to_bf16(tmp_f32[d] * inv_rms * fnw[d]);
            }
            FENCE();
            noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, DS_DIM * 2u, false);
        }
        sync_chip();

        run_lm_head_multi(1u);
        if (rank == 0u) lmhead_cyc += uint64_t(wall_clock() - ts);
    }

    if (rank == 0u) {
        const uint32_t now = wall_clock();
        total_cyc += uint64_t(uint32_t(now - t_prev));
        mb.total_cycles = uint32_t(total_cyc);
        mb.eth_cycles = g_eth_cycles;
        mb.host_wait_cycles = uint32_t(host_wait_cyc);
        const uint64_t overhead = uint64_t(g_eth_cycles) + host_wait_cyc;
        mb.compute_cycles = (total_cyc > overhead) ? uint32_t(total_cyc - overhead) : 0u;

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
        pr.wait_cycles = host_wait_cyc;
        pr.total_cycles = total_cyc;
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
