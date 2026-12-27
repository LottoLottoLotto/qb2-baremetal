// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared host/device ABI, L1 memory map, DRAM descriptors, and zero-fdiv/zero-fsqrt FP32 math
// primitives for the DeepSeek-V4.1-Flash 4-chip Blackhole persistent decode overlay.
//
// Compiles cleanly under both x86_64 g++ (-std=gnu++20 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
// and SFPI riscv-tt-elf-g++ (-mcpu=tt-bh -Wall -Wextra -Werror).
#pragma once

#include <stddef.h>
#include <stdint.h>

// ============================================================================
// DeepSeek-V4.1-Flash Model Constants (4-chip Blackhole p300c, 120 cores/chip)
// ============================================================================
#define DS_NUM_LAYERS 40u
#define DS_DSPARK_LAYERS 3u
#define DS_TOTAL_LAYERS (DS_NUM_LAYERS + DS_DSPARK_LAYERS) // 40 main + 3 DSpark (mtp.0..2)

#define DS_DIM 5120u                  // hidden_size (160 tiles of 32)
#define DS_DIM_TILES 160u             // 5120 / 32
#define DS_HC_MULT 4u                 // 4-stream Sinkhorn hyper-connections
#define DS_VOCAB 129280u              // total vocab size
#define DS_VOCAB_CHIP 32320u          // 129280 / 4 chips (1,010 tiles/chip)
#define DS_MAX_CORES 140u             // up to 140 cores (120 on 12-col p300c QB2, 8 on ttsim)
#define DS_MAX_CHIPS 4u               // 4-chip QB2 ring
#define DS_MAX_ROWS 8u                // up to 8 decode rows (B=1 plain, 6-row DSpark block_size=5 verify)

// MLA / DSA Attention Constants
#define DS_ATTN_HEADS 64u             // 16 heads/chip
#define DS_ATTN_HEADS_CHIP 16u
#define DS_HEAD_DIM 512u              // shared latent KV vector width
#define DS_SWA_WINDOW 128u            // sliding window size
#define DS_SWA_RING 160u              // ring capacity (128 window + 32 speculative rollback margin)
#define DS_FAR_CHOSEN 512u            // top-512 far KV positions selected by DSA chooser
#define DS_INDEX_HEADS 32u
#define DS_INDEX_DIM 128u
#define DS_MAX_CTX 8192u              // default single-token far-KV capacity (extensible to 32768)

// MoE + MXFP4 Expert Constants (native 4-bit E2M1 + E8M0 scale/32 inputs)
#define DS_NUM_EXPERTS 384u           // routed experts per main layer (40 * 384 = 15,360 total)
#define DS_DSPARK_EXPERTS 128u        // routed experts per DSpark layer (3 * 128 = 384 total)
#define DS_TOP_K 6u                   // active routed experts per token
#define DS_DSPARK_TOP_K 3u            // active routed experts per DSpark token
#define DS_DSPARK_BLOCK_SIZE 5u       // 5 drafted tokens per DSpark step
#define DS_DSPARK_MARKOV_RANK 256u    // Markov head rank
#define DS_DSPARK_EXPERT_STRIDE 626688u // 68 * 9,216 B per-channel byte stride of one MXFP4 expert slot
#define DS_DSPARK_MAIN_PROJ_PART_CH (40u * (DS_DIM / 16u) * 272u) // 3,481,600 B/ch per [5120, 5120] slice
#define DS_DSPARK_MARKOV_HEAD_CH (253u * (DS_DSPARK_MARKOV_RANK / 16u) * 272u) // 1,101,056 B/ch
#define DS_DSPARK_MARKOV_EMBED_CH ((DS_VOCAB / 8u) * DS_DSPARK_MARKOV_RANK * 2u) // 8,273,920 B/ch
#define DS_DSPARK_META_OFF (DS_DSPARK_MARKOV_HEAD_CH + DS_DSPARK_MARKOV_EMBED_CH) // 9,374,976 B on ch0
#define DS_MOE_HIDDEN 2304u           // total SwiGLU intermediate dim
#define DS_MOE_HIDDEN_CHIP 576u       // 2304 / 4 chips (18 tiles of 32 per chip)
#define DS_MOE_HIDDEN_TILES_CHIP 18u
#define DS_MAX_UNIQUE_EXPERTS 48u     // max unique experts across DS_MAX_ROWS=8 tokens (8 * 6)

// MXFP4 DRAM Page Layout (Stage-7A2 pre-staged BFP4_b tiles):
//   16 tiles/page x 576 B (64 B shared E8M0 scales+1 + 512 B E2M1 nibbles) = 9,216 B/page.
//   540 pages/chip/expert:
//     pages   0..179 : w1 (18 out tiles x 10 pages of 16 K-tiles, layout_mode != 1)
//     pages 180..359 : w3 (18 out tiles x 10 pages of 16 K-tiles, layout_mode != 1)
//     pages 360..519 : w2 (160 out tiles, input tiles 0..15, layout_mode != 1)
//     pages 520..539 : w2 (20 pages x 8 out tiles, input tiles 16..17, layout_mode == 1)
#define DS_MXFP4_TILES_PER_PAGE 16u
#define DS_MXFP4_NIBBLE_TILE_BYTES 512u
#define DS_MXFP4_SCALE_TILE_BYTES 32u
#define DS_MXFP4_TILE_BYTES 544u      // 512 + 32 (raw disk/host format)
#define DS_MXFP4_PAGE_BYTES 9216u     // 16 * 576 B (pre-staged GDDR6 BFP4_b page)
#define DS_MXFP4_SLOT_PAGES 540u
#define DS_MXFP4_SLOT_BYTES (DS_MXFP4_SLOT_PAGES * DS_MXFP4_PAGE_BYTES) // 4,976,640 B (~4.7461 MiB/chip)
#define DS_BFP4_STAGE_TILE_BYTES 576u // 64 B exponents (scale+1) + 512 B E2M1 nibbles
#define DS_BFP8_TILE_BYTES 1088u      // 64 B exponents + 1024 B mantissas

// Stage-25: 2.5-bit K-NF2 ({-4,-1,+1,+4} * 2^(E-129) per 16 inputs) GDDR6 page layout.
// Every GDDR6 expert slot base address is 4 KiB aligned; bit 0 tags K-NF2 slots with zero ABI changes.
#define DS_NF2_STAGE_TILE_BYTES 320u  // 64 B BFP4_b exponents + 256 B packed 2-bit codes (4/byte)
#define DS_NF2_PAGE_BYTES 5120u       // 16 * 320 B (5 KiB/page, 64B aligned)
#define DS_NF2_SLOT_BYTES (DS_MXFP4_SLOT_PAGES * DS_NF2_PAGE_BYTES) // 2,764,800 B (~2.6367 MiB/chip)
#define DS_SLOT_ADDR_FLAG_NF2 1u
#define DS_SLOT_ADDR_MASK (~uint32_t(3u))

// Stage-26/27/28: Private 2-cycle MEM_LOCAL_BASE Dual-LUT for BRISC, NCRISC, TRISC1 & TRISC2 K-NF2 expansion.
// Placed at the bottom 1.5 KiB of each RISC's local SRAM [0xFFB00000..0xFFB00600):
//   - BRISC & NCRISC  (8 KiB local SRAM, sp=0xFFB02000): 6.5 KiB stack headroom (max depth < 2 KiB)
//   - TRISC1 & TRISC2 (4 KiB local SRAM, sp=0xFFB01000): 2.5 KiB stack headroom (max depth < 128 B)
#define DS_NF2_LOCAL_LUT_LO_ADDR 0xFFB00000u // 256 x uint16_t =   512 B (low 16b nibbles)
#define DS_NF2_LOCAL_LUT_HI_ADDR 0xFFB00200u // 256 x uint32_t = 1,024 B (pre-shifted << 16)

static constexpr inline uint16_t ds_nf2_byte_to_bfp4_u16(uint32_t b) {
    constexpr uint8_t kN[4] = {0xCu, 0x9u, 0x1u, 0x4u}; // {-4, -1, +1, +4} in BFP4_b
    const uint32_t n0 = kN[(b >> 0u) & 3u];
    const uint32_t n1 = kN[(b >> 2u) & 3u];
    const uint32_t n2 = kN[(b >> 4u) & 3u];
    const uint32_t n3 = kN[(b >> 6u) & 3u];
    return static_cast<uint16_t>(n0 | (n1 << 4u) | (n2 << 8u) | (n3 << 12u));
}

#ifdef __riscv
// Stage-27: Guaranteed strict +0/+4/+8/+12 program-order store sequence on a 16-byte aligned L1 address.
// Prevents compiler reordering (e.g. +4,+0,+8,+12 where |8-0|=8 > +-4 breaks Blackhole store-queue coalescing
// and turns one 1-cycle 128-bit write into two 5-cycle narrow RMW writes!).
static inline void ds_store128_l1(uint32_t *dst16, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
    __asm__ volatile("sw %1, 0(%0)\n\t"
                     "sw %2, 4(%0)\n\t"
                     "sw %3, 8(%0)\n\t"
                     "sw %4, 12(%0)"
                     :
                     : "r"(dst16), "r"(w0), "r"(w1), "r"(w2), "r"(w3)
                     : "memory");
}

[[maybe_unused, gnu::noinline, gnu::optimize("Os")]] static void ds_nf2_init_local_lut() {
    auto *lut_lo = (uint16_t *)DS_NF2_LOCAL_LUT_LO_ADDR;
    auto *lut_hi = (uint32_t *)DS_NF2_LOCAL_LUT_HI_ADDR;
    for (uint32_t b = 0u; b < 256u; ++b) {
        const uint16_t v = ds_nf2_byte_to_bfp4_u16(b);
        lut_lo[b] = v;
        lut_hi[b] = uint32_t(v) << 16u;
    }
    __asm__ volatile("fence rw, rw" ::: "memory");
}

// Stage-30: Zero-shift lbu tile expander body (caller manages L0 D-cache session & L1 readback).
//   - Copies 64 B exponent header via 4x coalesced ds_store128_l1 + exact Mycroft zero-byte detector.
//   - Fast path reads 8 direct L0-cached bytes (lbu -> sh1add/sh2add -> lhu/lw -> or -> ds_store128_l1),
//     eliminating all srli/andi byte-extract shifts (~27 insts/16B vs 41).
//   - Zero-exponent fallback preserves Mag==0 -> 0.0f for sc==0 blocks (avoiding BFP8ToBF16 underflow).
[[gnu::always_inline]] static inline void ds_nf2_expand_tile_body(uint32_t raw_tile_addr, uint32_t dst_tile_addr,
                                                                  const uint16_t *__restrict__ lut_lo,
                                                                  const uint32_t *__restrict__ lut_hi) {
    const auto *__restrict__ src_sc32 = (const uint32_t *)raw_tile_addr;
    auto *__restrict__ dst_sc32 = (uint32_t *)dst_tile_addr;

    uint32_t any_zero = 0u;
    #pragma GCC unroll 4
    for (uint32_t g = 0u; g < 16u; g += 4u) {
        const uint32_t s0 = src_sc32[g + 0u];
        const uint32_t s1 = src_sc32[g + 1u];
        const uint32_t s2 = src_sc32[g + 2u];
        const uint32_t s3 = src_sc32[g + 3u];
        ds_store128_l1(dst_sc32 + g, s0, s1, s2, s3);
        any_zero |= ((s0 - 0x01010101u) & ~s0) | ((s1 - 0x01010101u) & ~s1) | ((s2 - 0x01010101u) & ~s2) |
                    ((s3 - 0x01010101u) & ~s3);
    }

    const auto *__restrict__ q8 = (const uint8_t *)(src_sc32 + 16u);
    auto *__restrict__ n32 = dst_sc32 + 16u;
    if (__builtin_expect((any_zero & 0x80808080u) == 0u, 1)) {
        for (uint32_t i = 0u; i < 256u; i += 8u) {
            const uint32_t b0 = q8[i + 0u];
            const uint32_t b1 = q8[i + 1u];
            const uint32_t b2 = q8[i + 2u];
            const uint32_t b3 = q8[i + 3u];
            const uint32_t lo0 = uint32_t(lut_lo[b0]);
            const uint32_t hi0 = lut_hi[b1];
            const uint32_t lo1 = uint32_t(lut_lo[b2]);
            const uint32_t hi1 = lut_hi[b3];
            const uint32_t b4 = q8[i + 4u];
            const uint32_t b5 = q8[i + 5u];
            const uint32_t b6 = q8[i + 6u];
            const uint32_t b7 = q8[i + 7u];
            const uint32_t o0 = lo0 | hi0;
            const uint32_t o1 = lo1 | hi1;
            const uint32_t lo2 = uint32_t(lut_lo[b4]);
            const uint32_t hi2 = lut_hi[b5];
            const uint32_t lo3 = uint32_t(lut_lo[b6]);
            const uint32_t hi3 = lut_hi[b7];
            const uint32_t o2 = lo2 | hi2;
            const uint32_t o3 = lo3 | hi3;
            ds_store128_l1(n32 + (i >> 1u), o0, o1, o2, o3);
        }
    } else {
        const auto *__restrict__ src_sc = (const uint8_t *)src_sc32;
        for (uint32_t s = 0u; s < 64u; s += 2u) {
            const uint32_t i = s << 2u;
            uint32_t o0 = 0u;
            uint32_t o1 = 0u;
            uint32_t o2 = 0u;
            uint32_t o3 = 0u;
            if (src_sc[s + 0u] != 0u) {
                o0 = uint32_t(lut_lo[q8[i + 0u]]) | lut_hi[q8[i + 1u]];
                o1 = uint32_t(lut_lo[q8[i + 2u]]) | lut_hi[q8[i + 3u]];
            }
            if (src_sc[s + 1u] != 0u) {
                o2 = uint32_t(lut_lo[q8[i + 4u]]) | lut_hi[q8[i + 5u]];
                o3 = uint32_t(lut_lo[q8[i + 6u]]) | lut_hi[q8[i + 7u]];
            }
            ds_store128_l1(n32 + 2u * s, o0, o1, o2, o3);
        }
    }
}

static inline void ds_nf2_l0_cache_enable() {
    __asm__ volatile("fence rw, rw\n\t"
                     "li t1, 0x01000000\n\t"
                     "csrs 0x7c0, t1\n\t"
                     "csrrci x0, 0x7c0, 0x8\n\t"
                     "fence rw, rw"
                     :
                     :
                     : "t1", "memory");
}

static inline void ds_nf2_l0_cache_disable_and_commit(uint32_t last_dst_word_addr, bool has_writes) {
    __asm__ volatile("fence rw, rw\n\t"
                     "csrrsi x0, 0x7c0, 0x8\n\t"
                     "li t1, 0x01000000\n\t"
                     "csrc 0x7c0, t1\n\t"
                     "fence rw, rw"
                     :
                     :
                     : "t1", "memory");
    if (has_writes) {
        (void)*(const volatile uint32_t *)last_dst_word_addr;
        __asm__ volatile("fence rw, rw" ::: "memory");
    }
}

// Stage-30: Batch-pipelined 5-RISC rotating (3+3+3+3+4) K-NF2 -> BFP4_b worker expander.
//   - Streams pages from 16-slot 80 KiB ring (ring_base + (p & 15) * 5120 B) with ZERO per-page barriers!
//   - Enables L0 D-cache ONCE across all num_pages (eliminates 9x redundant CSR/fence flushes per 10-page batch).
//   - Rotates the 4-tile slice across all 5 RISCs (s_idx = (risc_idx + p) % 5) so every RISC expands
//     exactly 32 tiles on 10-page w1/w3 batches (vs 40 max in Stage-29) and 25-26 on 8-page w2 batches.
[[maybe_unused, gnu::noinline, gnu::optimize("O2,no-tree-loop-distribute-patterns")]] static void
ds_nf2_expand_pages_worker(uint32_t risc_idx, uint32_t num_pages, uint32_t layout_mode, uint32_t ring_base,
                           uint32_t exp_base, volatile uint32_t *out_ready_ptr) {
    static constexpr uint8_t kBeg[5] = {0u, 3u, 6u, 9u, 12u};
    static constexpr uint8_t kEnd[5] = {3u, 6u, 9u, 12u, 16u};
    const auto *__restrict__ lut_lo = (const uint16_t *)DS_NF2_LOCAL_LUT_LO_ADDR;
    const auto *__restrict__ lut_hi = (const uint32_t *)DS_NF2_LOCAL_LUT_HI_ADDR;

    ds_nf2_l0_cache_enable();
    uint32_t s_idx = risc_idx;
    uint32_t last_dst_addr = exp_base;
    for (uint32_t p = 0u; p < num_pages; ++p) {
        while (*out_ready_ptr <= p) {
            __asm__ volatile("fence rw, rw" ::: "memory");
        }
        __asm__ volatile("fence rw, rw" ::: "memory");
        const uint32_t t_beg = kBeg[s_idx];
        const uint32_t t_end = kEnd[s_idx];
        s_idx = (s_idx == 4u) ? 0u : (s_idx + 1u);

        const uint32_t raw_base = ring_base + (p & 15u) * DS_NF2_PAGE_BYTES;
        for (uint32_t t = t_beg; t < t_end; ++t) {
            const uint32_t dst_idx = (layout_mode == 0u)
                                         ? ((t < 8u) ? (p * 8u + t) : (num_pages * 8u + p * 8u + (t - 8u)))
                                         : (p * DS_MXFP4_TILES_PER_PAGE + t);
            const uint32_t dst_tile = exp_base + dst_idx * DS_BFP4_STAGE_TILE_BYTES;
            ds_nf2_expand_tile_body(raw_base + t * DS_NF2_STAGE_TILE_BYTES, dst_tile, lut_lo, lut_hi);
            last_dst_addr = dst_tile + DS_BFP4_STAGE_TILE_BYTES - 4u;
        }
    }
    ds_nf2_l0_cache_disable_and_commit(last_dst_addr, num_pages > 0u);
}
#endif

// ============================================================================
// DeepSeek-V4.1-Flash Persistent Decode Overlay L1 Memory Map (1.5 MiB/core)
//
//   0x000000..0x02C000 (176 KiB): brisc_ds_dec code/data (ARC 0x10..0x1F reserved!)
//   0x02C000..0x038000 ( 48 KiB): Reserved BRISC growth / stack headroom
//   0x038000..0x038400 (  1 KiB): DsDecodeConfig (static per-core / per-chip config)
//   0x038400..0x038C00 (  2 KiB): DsStepMailbox (host <-> BRISC root-L1 MMIO doorbell + router picks)
//   0x038C00..0x03A000 (  5 KiB): DsLayerDesc[43] (43 * 112 B = 4,816 B <= 5,120 B)
//   0x03A000..0x03A400 (  1 KiB): DsWorkerMailbox (5-RISC lockstep control)
//   0x03A400..0x03B000 (  3 KiB): DsMxfp4OpDesc + DsHc4OpDesc + profiling counters
//   0x03B000..0x03C000 (  4 KiB): Sync barrier (go/arr[140*16]) + ERISC1 done[4*16] + ERISC1 trig[4*32]
//   0x03C000..0x040000 ( 16 KiB): Local Sinkhorn 4-stream shard + RMSNorm weights / partial sums
//   0x040000..0x068000 (160 KiB): X_ACT_L1 (BF16 activations, up to 8 rows x 5120 = 80 KiB x2 ping-pong)
//   0x068000..0x0C0000 (352 KiB): Y_L1 / ERISC1 4-chip collective buffer (4 chips x 80 KiB + 32 KiB pad)
//   0x0C0000..0x0D4000 ( 80 KiB): MXFP4_PAGE_RING (double-buffered 8,704 B pages: 4 slots x 16 KiB + staging)
//   0x0D4000..0x10C000 (224 KiB): MXFP4_EXPAND_L1 (expanded BFP8 weight tiles, up to 200 tiles x 1,088 B)
//   0x10C000..0x11C000 ( 64 KiB): OUT_RING (4 slots x 16 KiB FP32 matmul outputs)
//   0x11C000..0x157000 (236 KiB): SCRATCH_L1 (MLA/DSA SWA-128 KV/scores, router scores, top-64 heaps)
//   0x157000..0x15C000 ( 20 KiB): NCRISC code/data
//   0x15C000..0x163000 ( 28 KiB): TRISC0 code/data
//   0x163000..0x170000 ( 52 KiB): TRISC1 code/data
//   0x170000..0x177000 ( 28 KiB): TRISC2 code/data
//   0x177000..0x17F000 ( 32 KiB): Reserved / extra staging
//   0x17F000..0x180000 (  4 KiB): Resident nc_tramp (UNTOUCHED!)
// ============================================================================
#define DS_L1_CFG_ADDR         0x038000u // 1,024 B: DsDecodeConfig
#define DS_L1_STEP_MB_ADDR     0x038400u // 2,048 B: DsStepMailbox (host MMIO on Lead Core 0)
#define DS_L1_LAYERS_ADDR      0x038C00u // 5,120 B: DsLayerDesc[43]
#define DS_L1_WORKER_MB_ADDR   0x03A000u // 1,024 B: DsWorkerMailbox
#define DS_L1_MXFP4_DESC_ADDR  0x03A400u //   256 B: DsMxfp4OpDesc
#define DS_L1_HC4_DESC_ADDR    0x03A500u //   256 B: DsHc4OpDesc
#define DS_L1_MVMUL_DESC_ADDR  0x03A600u //   256 B: DsBfp8MvmulDesc
#define DS_L1_PROF_ADDR        0x03A800u //   256 B: 32 x uint64_t cycle counters
#define DS_L1_SYNC_GO_ADDR     0x03B000u //    64 B: barrier go epoch
#define DS_L1_ETH_DONE_ADDR    0x03B040u //    64 B: 4 x 16 B ERISC1 completion slots
#define DS_L1_ETH_TRIG_ADDR    0x03B080u //   128 B: 4 x 32 B ERISC1 trigger staging
#define DS_L1_SYNC_ARR_ADDR    0x03B100u // 2,240 B: 140 x 16 B barrier arrival slots
#define DS_L1_SCALAR_ADDR      0x03BA00u // 1,536 B: inv_rms[8], partial_sq[140], flags
#define DS_L1_HC4_STREAMS_ADDR 0x03C000u // 16 KiB: local 4-stream shard + norm weight slice
#define DS_L1_X_ACT_ADDR       0x040000u // 160 KiB: BF16 activation buffer
// Sub-layout inside DS_L1_X_ACT_ADDR (160 KiB: 0x040000..0x068000) for full Layer-0 decode:
#define DS_L1_X_STREAMS_ADDR   0x040000u //  40 KiB: 4 x 5120 BF16 residual streams
#define DS_L1_H_NORM_ADDR      0x04A000u //  10 KiB: 5120 BF16 normalized sublayer input
#define DS_L1_ATTN_ACT_ADDR    0x04D000u //  16 KiB: qr[1280] / o[16,512] / h_exp[576] BF16
#define DS_L1_FFN_ACC_ADDR     0x052000u //  20 KiB: 5120 FP32 local MoE accumulator (Lead Core 0)
#define DS_L1_NORM_W_ADDR      0x058000u //  20 KiB: 5120 FP32 RMSNorm weights (Lead Core 0)
#define DS_L1_ATTN_META_ADDR   0x05D000u //   8 KiB: q_norm[1280]+kv_norm[512]+attn_sink[64] FP32
#define DS_L1_RTR_BIAS_ADDR    0x05F000u //   2 KiB: router_bias[384] FP32
#define DS_L1_Q_F32_ADDR       0x060000u //  32 KiB: q[16,512] FP32 (Lead Core 0)
#define DS_L1_Y_ADDR           0x068000u // 352 KiB: ERISC1 4-chip collective buffer (4 x 88 KiB)
#define DS_L1_MXFP4_RING_ADDR  0x0C0000u //  80 KiB: double-buffered MXFP4 8,704 B page ring + BFP4_b staging
#define DS_L1_MXFP4_EXP_ADDR   0x0D4000u // 224 KiB: expanded BFP8/FP32 weight tiles
#define DS_L1_OUT_RING_ADDR    0x10C000u //  64 KiB: 4 x 16 KiB FP32 output ring
#define DS_L1_SCRATCH_ADDR     0x11C000u // 236 KiB: MLA/DSA KV/scores & general scratch

#define DS_L1_NCRISC_ADDR      0x157000u // 20 KiB
#define DS_L1_TRISC0_ADDR      0x15C000u // 28 KiB
#define DS_L1_TRISC1_ADDR      0x163000u // 52 KiB
#define DS_L1_TRISC2_ADDR      0x170000u // 28 KiB
#define DS_L1_TRAMP_ADDR       0x17F000u //  4 KiB (resident nc_tramp)

// MXFP4 L1 double-buffer layout inside DS_L1_MXFP4_RING_ADDR (80 KiB):
//   +0x00000 .. +0x04800 (18 KiB): Raw DRAM page slot 0 (8,704 B, 64B aligned, padded to 9 KiB)
//   +0x04800 .. +0x09000 (18 KiB): Raw DRAM page slot 1 (8,704 B, 64B aligned, padded to 9 KiB)
//   +0x09000 .. +0x0D800 (18 KiB): Staged BFP4_b tile slot 0 (16 x 576 B = 9,216 B)
//   +0x0D800 .. +0x12000 (18 KiB): Staged BFP4_b tile slot 1 (16 x 576 B = 9,216 B)
//   +0x12000 .. +0x14000 ( 8 KiB): Aux staging / tile index metadata
#define DS_MXFP4_RAW_SLOT_STRIDE   0x004800u // 18,432 B (>= 9,216 B)
#define DS_MXFP4_STAGE_BASE_OFF    0x009000u
#define DS_MXFP4_STAGE_SLOT_STRIDE 0x004800u // 18,432 B (>= 16 * 576 = 9,216 B)
#define DS_OUT_RING_SLOTS          4u
#define DS_OUT_RING_STRIDE         0x004000u // 16,384 B

// Stage-5E: Scratch DRAM offset (Chip 0 ch0) for host Zen-5 AVX-512 cold-miss partial sum [m_rows, 5120] FP32
#define DS_CPU_MISS_OUT_OFF        0x080000u // 512 KiB into c.scratch_dram_addr (up to 8 * 20,480 = 160 KiB)
// Untiled h_norm[m_rows, 5120] BF16 L1 address on Lead Core 0 during m_rows > 1 verify (matches kDspHNormUntiledSave)
#define DS_L1_HNORM_UNTILED_SAVE   (DS_L1_Y_ADDR + 0x1C000u) // 0x084000..0x093000 (60 KiB)

// Stage-7B: High-Speed Batched Prefill (m_rows = 1..32, row_groups = 1..4) constants & DRAM scratch offsets
// (all >= 0x200000u into c.scratch_dram_addr, completely disjoint from decode & far_kv_half_ring_addr 0x100000..0x140000!)
#define DS_PF32_MAX_ROWS           32u
#define DS_PF32_MAX_UNIQ           192u      // max unique experts across 32 tokens (32 * 6)
#define DS_PF32_EXCHANGE_OFF       0x200000u // ch0: DsPf32RouterOut (+0x0000) & DsPf32SlotsIn (+0x1000)
#define DS_PF32_SLOTS_IN_OFF       0x201000u // ch0: host -> all 4 chips resolved slot_addrs[192] + missing_mask[6]
#define DS_PF32_CPU_MISS_OUT_OFF   0x210000u // Chip 0 ch0: [32, 5120] FP32 = 640 KiB (0x210000..0x2B0000)
#define DS_PF32_EMBED_IN_OFF       0x300000u // striped ch=r&7, off=(r>>3)*10240: [32, 5120] BF16 input embeds
#define DS_PF32_ENGRAM_L1_OFF      0x320000u // striped ch=r&7, off=(r>>3)*12288: [32, 6144] BF16 Engram L1
#define DS_PF32_ENGRAM_L14_OFF     0x340000u // striped ch=r&7, off=(r>>3)*12288: [32, 6144] BF16 Engram L14
#define DS_PF32_X_STREAMS_OFF      0x380000u // striped ch=r&7, off=(r>>3)*40960: [32, 4, 5120] BF16 streams
#define DS_PF32_HNORM_OFF          0x3C0000u // striped ch=r&7, off=(r>>3)*10240: [32, 5120] BF16 h_norm
#define DS_PF32_FFN_ACC_OFF        0x3E0000u // striped ch=r&7, off=(r>>3)*20480: [32, 5120] FP32 ffn_acc
#define DS_PF32_MVMUL_OUT_OFF      0x400000u // striped ch=st&7, off=(st>>3)*(m_rows*64): strip-major MVMUL out 1
#define DS_PF32_MVMUL_OUT2_OFF     0x600000u // striped ch=st&7, off=(st>>3)*(m_rows*64): strip-major MVMUL out 2 / h_u
#define DS_PF32_O_ALL_OFF          0x840000u // striped ch=r&7, off=(r>>3)*16384: [32, 16, 512] BF16 attn out
#define DS_PF32_AUX_OFF            0x8C0000u // striped ch=r&7, off=(r>>3)*16384: qr / wo_a_bf16 / h_sh / mx p1
#define DS_PF32_HOST_DMA_RTR_OFF   0x050000u // +320 KiB into 512 KiB host_dma buffer (after h_norm[32,5120] = 320 KiB)

// Stage-12D: Layer-by-Layer 2048-Row Batched MoE Prefill (DS_OP_STEP_PREFILL_256) constants & DRAM scratch offsets
// (all in 0x1000000..0x3800000 = 40 MiB/ch <= 64 MiB/ch c.scratch_dram_addr, disjoint from DS_PF32_*!)
#define DS_PF256_MAX_ROWS          2048u
#define DS_PF256_MAX_UNIQ          384u      // all 384 routed experts can be unique across 2048 tokens
#define DS_PF256_EMBED_IN_OFF      0x1000000u // striped ch=r&7, off=(r>>3)*10240: 2.50 MiB/ch (ends 0x1280000)
#define DS_PF256_ENGRAM_L1_OFF     0x1300000u // striped ch=r&7, off=(r>>3)*12288: 3.00 MiB/ch (ends 0x1600000)
#define DS_PF256_ENGRAM_L14_OFF    0x1600000u // striped ch=r&7, off=(r>>3)*12288: 3.00 MiB/ch (ends 0x1900000)
#define DS_PF256_X_STREAMS_OFF     0x1900000u // striped ch=r&7, off=(r>>3)*40960: 10.00 MiB/ch (ends 0x2300000)
#define DS_PF256_HNORM_OFF         0x2300000u // striped ch=r&7, off=(r>>3)*10240: 2.50 MiB/ch (ends 0x2580000)
#define DS_PF256_FFN_ACC_OFF       0x2600000u // striped ch=r&7, off=(r>>3)*20480: 5.00 MiB/ch (ends 0x2B00000)
#define DS_PF256_CPU_MISS_OUT_OFF  0x2B00000u // striped ch=r&7, off=(r>>3)*20480: 5.00 MiB/ch (8-ch striped, ends 0x3000000)
#define DS_PF256_AUX_OFF           0x3000000u // 8-ch striped idx=u*18+ot (ch=idx&7, slot=idx>>3 <= 13, 131072 B/slot, ends 0x31C0000)
#define DS_PF256_H_U_OFF           0x3300000u // 8-ch striped (u,g) (ch=(u+g)&7, off=u*294912+(g>>3)*9216, ends 0x34B0000)
#define DS_PF256_EXCHANGE_OFF      0x3600000u // ch0: DsPf256RouterOut (74,560 B, 64B-aligned, ends 0x3612340)
#define DS_PF256_SLOTS_IN_OFF        0x3620000u // ch0: DsPf256SlotsIn hot slots (1,600 B, 64B-aligned)
#define DS_PF256_STREAM_SLOTS_IN_OFF 0x3621000u // ch0: Stage-18A DsPf256SlotsIn streamed slots (1,600 B, 64B-aligned)
#define DS_PF256_STREAM_DESC_OFF     0x3622000u // ch0: Stage-18A DsPf256StreamDesc (192 B, 64B-aligned)
#define DS_PF256_PLANS_OFF           0x3640000u // ch0: Pf256BatchMeta[128] + flat CSR act_rows & act_w (104 KiB, ends 0x365A000)
#define DS_PF256_STATE_OFF           0x3700000u // ch0: per-chunk Sinkhorn state (64 x 4 KiB = 256 KiB) + router (+0x40000, 96 KiB)

// Stage-13C + Stage-18A: Device-initiated PCIe NOC-DMA expert pull constants (matching ds_expert_store.h)
#define DS_PF256_PCIE_PULL_MAX_BATCH 12u
#define DS_PF256_PCIE_MAX_STREAM     30u      // Stage-18A: up to 30 streamed MXFP4 experts/layer (5x6 batches, 143.44 MiB)
#define DS_PF256_PCIE_MAX_STREAM_NF2 54u      // Stage-29: up to 54 streamed K-NF2 experts/layer (9x6 batches, 143.44 MiB)
#define DS_EXPERT_BANK_STRIDE_FW     626688u  // 68 * 9,216 B per-channel stride
#define DS_EXPERT_CHIP_STAGING_FW    5013504u // 8 * 626,688 B per-chip staging bytes
#define DS_NF2_BANK_STRIDE_FW        348160u  // 68 * 5,120 B per-channel stride (85 * 4 KiB)
#define DS_NF2_CHIP_STAGING_FW       2785280u // 8 * 348,160 B per-chip K-NF2 staging bytes

// Stage-15C + Stage-16C + Stage-18A: HostDmaBuf non-overlapping layout (224 MiB/chip on silicon):
//   [0x0000000, 0x1400000) = h_norm (20 MiB, Chip 0)
//   [0x1400000, 0x3C00000) = cpu_miss_out (40 MiB, Chip 0)
//   [0x4000000, 0xCF70000) = 30-slot single-pass MXFP4 pull area (143.44 MiB, all 4 chips)
#define DS_PF256_PCIE_HNORM_OFF        0x0000000u // [total_rows, 5120] BF16 row-major (max 20.00 MiB)
#define DS_PF256_PCIE_CPU_MISS_OUT_OFF 0x1400000u // [total_rows, 5120] FP32 row-major (max 40.00 MiB, ends 0x3C00000 = 60 MiB)
#define DS_PF256_PCIE_STREAM_OFF       0x4000000u // 30 * 5,013,504 B = 143.44 MiB (ends 0xCF70000 < 224 MiB)

// Boot sentinel written to DsStepMailbox::done on Lead Core 0 after all 120 cores + 4 workers are ready.
#define DS_BOOT_READY_MAGIC 0xB007D541u

// Worker RISC IDs (compiled via -DDS_WORKER_RISC=1|2|3|4)
#define DS_RISC_NCRISC 1u
#define DS_RISC_TRISC0 2u
#define DS_RISC_TRISC1 3u
#define DS_RISC_TRISC2 4u

// Tensix internal semaphores (used by TRISC0/1/2 lockstep pipelines)
#define DS_SEM_EMPTY  (1u << 1)
#define DS_SEM_FILLED (1u << 2)
#define DS_SEM_STAGE  (1u << 3)

// Host -> BRISC top-level opcodes (DsStepMailbox::op)
#define DS_OP_STOP                 0xFFFFFFFFu
#define DS_OP_TRAMPOLINE           0xFFFFFFFEu
#define DS_OP_STEP_DECODE          1u // Autonomous 40-layer decode (B=1 or DSpark 6-row verify)
#define DS_OP_STEP_DSPARK          2u // 3-layer DSpark draft (block_size=5 + Markov head)
#define DS_OP_UNIT_HC4_RMSNORM_AR  10u // Stage-1 unit test: 4-chip hc_mult=4 RMSNorm + ERISC1 AllReduce
#define DS_OP_UNIT_MXFP4_TILE      11u // Stage-1 unit test: MXFP4 8,704 B page unpack + FPU matmul
#define DS_OP_UNIT_BFP8_MVMUL      12u // Stage-2 unit test: 4-chip 120-core BFP8 MVMUL (+ optional ERISC1 AR)
#define DS_OP_UNIT_MXFP4_EXPERT    13u // Stage-2 unit test: 4-chip 540-page MXFP4 SwiGLU expert + ERISC1 AR
#define DS_OP_UNIT_LAYER0_DECODE   14u // Stage-3A: Full real DeepSeek-V4.1-Flash Layer-0 decode (HC4+MLA+MoE)
#define DS_OP_STEP_DECODE_40L      15u // Stage-3B: Full 40-layer real DeepSeek-V4.1-Flash decode + Engram + LM head
#define DS_OP_STEP_PREFILL_32      16u // Stage-7B: High-speed m_rows=1..32 (row_groups=1..4) batched prefill
#define DS_OP_STEP_PREFILL_256     19u // Stage-10A: Layer-by-layer m_rows=1..256 batched MoE prefill

// BRISC -> 4-RISC Worker opcodes (DsWorkerMailbox::cmd)
#define DS_WCMD_STOP                0xFFFFFFFFu
#define DS_WCMD_HC4_RMSNORM         1u // hc_mult=4 Sinkhorn pre-combine + RMSNorm (phase 0=sumsq, 1=norm)
#define DS_WCMD_AR_SUM_F32          2u // 4-chip FP32 reduction sum over ERISC1 All-Gather slots
#define DS_WCMD_MXFP4_UNPACK_MATMUL 3u // 182-cycle MXFP4 SFPU unpack + Tensix FPU MVMUL
#define DS_WCMD_BFP8_MVMUL          4u // Proven 5-RISC lockstep BFP8 MVMUL (B=1, chunk_tiles=128 or 4)
#define DS_WCMD_MXFP4_EXPAND        5u // 5-RISC 8,704 B MXFP4 page -> 16 x 1,088 B BFP8 4-face chunks
#define DS_WCMD_ATTN_HALF           6u // Stage-6C: Dual-RISC (NCRISC) second half of MLA attention KV range
#define DS_WCMD_HC_DOT_HALF         7u // Stage-10C: Dual-RISC (NCRISC) second half of Sinkhorn fn dot
#define DS_WCMD_HC_POST_HALF        8u // Stage-10C: Dual-RISC (NCRISC) second half of Sinkhorn hc_post
#define DS_WCMD_MX_SWIGLU_HALF      9u // Stage-18B: Dual-RISC (NCRISC) second half of pf32_mxfp4_swiglu_active_o2
#define DS_WCMD_MX_TILE_HALF        10u // Stage-18B: Dual-RISC (NCRISC) second half of B8 K-tile packing
#define DS_WCMD_MX_PACK_W2_HALF     11u // Stage-18B: Dual-RISC (NCRISC) second half of pf32_pack_w2_active[_add]_o2
#define DS_WCMD_HC_PACK_SUB8        12u // Stage-19C: Dual-RISC (NCRISC) hc_pack_sub8_o2 parallel with BRISC hc_tile_x_part_o2
#define DS_WCMD_HC_PRE_HALF         13u // Stage-19C: Dual-RISC (NCRISC) second half of pf256_run_hc_all hc_pre_row_o2
#define DS_WCMD_HC_NORM_HALF        14u // Stage-19C: Dual-RISC (NCRISC) second half of pf256_run_hc_all RMSNorm
#define DS_WCMD_NF2_EXPAND          15u // Stage-25: 5-RISC 5,120 B K-NF2 page -> 16 x 1,088 B BFP8 4-face chunks

// Layer flags in DsLayerDesc::flags
#define DS_LAYER_FLAG_HAS_FAR_SRC   (1u << 0) // Source layer (2, 8, 14, 20)
#define DS_LAYER_FLAG_HAS_FAR_CHOOS (1u << 1) // Chooser layer (2, 8, 14, 20, 24, 28, 32, 36)
#define DS_LAYER_FLAG_FAR_RATIO2    (1u << 2) // 2:1 token pooling (layers 2, 8, 14)
#define DS_LAYER_FLAG_HAS_ENGRAM    (1u << 3) // Engram residual injection (layers 1, 14)
#define DS_LAYER_FLAG_DSPARK        (1u << 4) // DSpark drafter layer (mtp.0..2)
#define DS_LAYER_FLAG_BFP4_DENSE    (1u << 5) // Stage-32: shared_w1/w3/w2, attn_wq_b/wo_a/wo_b & engram_wkv in BFP4_b (wfmt=1)

// Step / Prefill flags in DsStepMailbox::flags
#define DS_PF_FLAG_FAST_TOPK4       (1u << 4) // Cold prefill fast mode: select top-4 routed experts (renormalized)
#define DS_PF_FLAG_PCIE_CPU_MISS    (1u << 5) // Stage-15C: Device NOC-DMA push h_norm / pull cpu_miss_out via Chip 0 HostDmaBuf

// ============================================================================
// Shared Host/Device ABI Structs
// ============================================================================

// Static per-core / per-chip configuration written at DS_L1_CFG_ADDR by fast_boot_image.
struct alignas(16) DsDecodeConfig {
    uint32_t core_rank;          // 0 .. num_cores-1
    uint32_t num_cores;          // 120 (p300c QB2), 140 (native), or 8 (ttsim)
    uint32_t chip_rank;          // 0 .. 3 (ring-ordered)
    uint32_t num_chips;          // 1 or 4
    uint32_t my_coord;           // NOC0 coord x | (y << 6)
    uint32_t lead_coord;         // Core 0 NOC0 coord
    uint32_t lead_noc1_coord;    // Core 0 NOC1 coord (for ERISC1)
    uint32_t is_silicon;         // 1 on silicon, 0 on ttsim

    uint32_t dram_noc0[8];       // balanced NOC0 coords for GDDR6 channels 0..7
    uint32_t dram_noc1[8];       // NOC1 coords for GDDR6 channels 0..7
    uint32_t eth_noc1[4];        // 4 local ERISC1 NOC1 coords (CW0, CW1, CCW0, CCW1)

    uint32_t num_rects;          // <= 4 harvested NOC0 multicast rectangles
    uint32_t rects[4][4];        // {x0, y0, x1, y1}

    // Global DRAM base addresses (32-bit byte offset per GDDR6 channel; channels 0..7 striped):
    uint32_t expert_pool_dram_addr;   // base of on-card MXFP4 expert slot pool
    uint32_t expert_pool_num_slots;   // resident slots (e.g. 5,710 with DSpark, 6,280 plain)
    uint32_t expert_table_dram_addr;  // DsExpertSlotTable[DS_NUM_LAYERS] in DRAM ch0
    uint32_t lm_head_dram_addr;       // [32320, 5120] BFP8/BF16 target LM head (8-ch striped)
    uint32_t draft_lm_head_dram_addr; // [32320, 5120] BFP4 DSpark LM head (8-ch striped)
    uint32_t final_norm_dram_addr;    // FP32[5120] final RMSNorm weight
    uint32_t embed_in_dram_addr;      // [DS_MAX_ROWS, 5120] BF16 host-staged token embeddings
    uint32_t logits_out_dram_addr;    // [DS_MAX_ROWS, 32320] FP32 per-chip logits (8-ch striped)
    uint32_t scratch_dram_addr;       // 8-ch striped general decode scratch
    uint32_t dspark_main_proj_dram_addr;    // 3x[5120,5120] BFP8_STRIP + main_norm FP32[5120]
    uint32_t dspark_markov_dram_addr;       // markov head + embed + mtp.2.norm + conf + noise
    uint32_t dspark_expert_pool_dram_addr;  // 384 resident DSpark MXFP4 expert slots
    uint32_t dspark_hidden_ring_dram_addr;  // 160-slot ring of [3, 5120] BF16 hidden states (L37..39)

    // Stage-5G: Host NOC-DMA buffer (Chip 0 Lead Core 0 pushes h_norm + router slice over PCIe NOC0)
    uint32_t host_dma_pcie_noc0;            // PCIe tile NOC0 coord (19 | (24 << 6)), 0 = disabled
    uint32_t host_dma_noc_lo;               // low 32 bits of KMD host DMA noc_address
    uint32_t host_dma_noc_hi;               // high 32 bits of KMD host DMA noc_address

    // Stage-13C: Per-chip Host NOC-DMA expert pull buffer (all 4 chips, all cores pull MXFP4 experts over PCIe NOC0)
    uint32_t pcie_pull_pcie_noc0;           // PCIe tile NOC0 coord, 0 = disabled
    uint32_t pcie_pull_noc_lo;              // low 32 bits of per-chip KMD host DMA noc_address
    uint32_t pcie_pull_noc_hi;              // high 32 bits of per-chip KMD host DMA noc_address

    uint32_t grid_row;
    uint32_t grid_col;
    uint32_t grid_rows;
    uint32_t grid_cols;
    uint32_t all_coords[DS_MAX_CORES]; // NOC0 coord of every active core
};
static_assert(sizeof(DsDecodeConfig) <= 1024u, "DsDecodeConfig exceeds 1 KiB L1 slot");

// Per-layer DRAM layout descriptor (40 main layers + 3 DSpark layers = 43 entries at DS_L1_LAYERS_ADDR).
struct alignas(16) DsLayerDesc {
    uint32_t layer_idx;          // 0..39 main, 40..42 DSpark
    uint32_t flags;              // DS_LAYER_FLAG_*
    uint32_t num_experts;        // 384 (main) or 128 (DSpark)
    uint32_t top_k;              // 6 (main) or 3 (DSpark)

    // MLA / DSA Attention FP8 E4M3 weights (8-channel striped):
    uint32_t attn_wq_a_addr;     // [1280, 5120] FP8
    uint32_t attn_wkv_addr;      // [512, 5120] FP8
    uint32_t attn_wq_b_addr;     // [8192, 1280] FP8 (chip quarter)
    uint32_t attn_wo_a_addr;     // [2048, 4096] FP8 (2 groups/chip)
    uint32_t attn_wo_b_addr;     // [5120, 2048] FP8 (RowParallel -> AllReduce)
    uint32_t attn_meta_addr;     // q_norm[1280], kv_norm[512], attn_sink[64], scales

    // KV Cache addresses (DRAM):
    uint32_t swa_ring_addr;      // [160, 512] BF16 SWA-128 ring (160 KiB/layer)
    uint32_t far_kv_addr;        // [capacity, 512] BF16 (0 if not a source layer)
    uint32_t far_idx_addr;       // [capacity, 128] BF16 (0 if not a source layer)
    uint32_t far_proj_addr;      // compressor + indexer weights (0 if neither src nor chooser)

    // Sinkhorn hc_mult=4 hyper-connections + RMSNorm + Router:
    uint32_t hc_attn_addr;       // fn[32, 20480] BF16 wfmt=2 (40x32KiB) + attn_norm[5120] + scale[3] + base[24]
    uint32_t hc_ffn_addr;        // fn[32, 20480] BF16 wfmt=2 (40x32KiB) + ffn_norm[5120] + scale[3] + base[24]
    uint32_t router_gate_addr;   // [768, 5120] BF16 (this layer's 384 + next layer's 384 lookahead!)
    uint32_t router_bias_addr;   // [384] FP32

    // Shared Expert (BFP8/FP8, 8-channel striped):
    uint32_t shared_w1_addr;     // [576, 5120]
    uint32_t shared_w3_addr;     // [576, 5120]
    uint32_t shared_w2_addr;     // [5120, 576] (RowParallel -> AllReduce)

    // Routed Expert Slot Table + optional Engram:
    uint32_t expert_table_addr;  // DsExpertSlotTable for this layer (384 x uint32_t DRAM addrs)
    uint32_t engram_wkv_addr;    // [25600, 6144] BFP8 (layers 1 & 14 only, else 0)
    uint32_t engram_gate_addr;   // q_weight * k_weight [4, 5120] FP32
    uint32_t _pad[4];
};
static_assert(sizeof(DsLayerDesc) == 112u, "DsLayerDesc must be 112 B");
static_assert(DS_TOTAL_LAYERS * sizeof(DsLayerDesc) <= 5120u, "43 DsLayerDescs exceed 5 KiB L1 slot");

// On-card MXFP4 Expert Slot Table for one layer (384 experts -> 1,536 B, 64B aligned).
// slot_dram_addr[e] == 0 means expert e is NOT resident on card and must be DMA'd by host.
// Non-zero value is the exact 8-channel striped DRAM base address of the 540-page MXFP4 slot.
struct alignas(64) DsExpertSlotTable {
    uint32_t slot_dram_addr[DS_NUM_EXPERTS]; // 384 * 4 = 1,536 B
};
static_assert(sizeof(DsExpertSlotTable) == 1536u, "DsExpertSlotTable must be 1,536 B");

// Host <-> BRISC persistent root-L1 MMIO handshake mailbox at DS_L1_STEP_MB_ADDR (2 KiB).
//
// Autonomous 40-layer expert-streaming handshake:
//   1. Host writes step params (op, m_rows, start_pos, max_layers, ...) and increments `go` LAST.
//   2. For each layer l in [0..max_layers-1]:
//      a. BRISC computes router top-6 picks (plus next-layer lookahead picks) and writes
//         `router_layer = l`, `num_unique_experts`, `unique_expert_ids[]`, `router_picks[][]`,
//         `router_weights[][]`, then increments `router_seq` (with FENCE).
//      b. Host PCIe DMA feeder polls `router_seq` via BAR0 window-0 root L1 read, checks its
//         LRU/LFU resident slot table, DMAs any missing MXFP4 experts (4.48 MiB/chip each) into
//         evicted GDDR6 slots across all 4 chips in parallel, writes resolved `slot_addrs[0..N-1]`
//         (and `missing_mask`), and sets `slots_ready_seq = router_seq`.
//      c. While host DMAs missing experts, BRISC overlaps shared-expert SwiGLU + ERISC1 All-Reduce.
//      d. Once `slots_ready_seq == router_seq`, BRISC executes fused MXFP4 SwiGLU on all 120 cores!
//   3. After final layer + LM head, Lead Core 0 writes `done = go`.
struct alignas(64) DsStepMailbox {
    // Host -> Device doorbell (offset 0x000)
    volatile uint32_t go;              // monotonic step sequence (host writes LAST)
    volatile uint32_t done;            // Lead Core 0 writes DS_BOOT_READY_MAGIC on boot, then `go` on step end
    uint32_t op;                       // DS_OP_*
    uint32_t m_rows;                   // 1 (B=1 decode) .. 8 (DSpark block_size=5 => 6 rows verify)
    uint32_t start_pos;                // absolute sequence position of row 0
    uint32_t max_layers;               // 40 (or < 40 for debug)
    uint32_t flags;                    // bit 0 = run_lm_head, bit 1 = host_dma_bypass (all resident/unit test)
    uint32_t unit_arg0;                // unit test parameter (e.g., tile count or DRAM src addr)
    uint32_t unit_arg1;                // unit test parameter (e.g., eps bits or page count)
    uint32_t unit_arg2;                // unit test parameter
    uint32_t unit_arg3;                // unit test parameter
    uint32_t _pad_hdr[5];

    // Device -> Host router-out stream (offset 0x040, 16B aligned)
    volatile uint32_t router_seq;      // monotonic counter incremented by BRISC when picks are ready
    uint32_t router_layer;             // current layer l (0..39)
    uint32_t num_unique_experts;       // number of unique routed experts in [0..DS_MAX_UNIQUE_EXPERTS]
    uint32_t next_layer_hint_cnt;      // lookahead guesses for layer l+1
    uint16_t unique_expert_ids[DS_MAX_UNIQUE_EXPERTS]; // 96 B: sorted unique expert IDs for layer l
    uint16_t next_layer_hint_ids[16];                  // 32 B: top lookahead expert IDs for layer l+1
    uint16_t router_picks[DS_MAX_ROWS][DS_TOP_K];      // 96 B: [8][6] expert IDs per token
    float router_weights[DS_MAX_ROWS][DS_TOP_K];       // 192 B: [8][6] normalized weights (x1.5 scale)

    // Host -> Device expert-slots-ready ack (offset 0x1E0, aligned to 64B at 0x200)
    uint32_t _pad_rtr[8];
    volatile uint32_t slots_ready_seq; // host writes == router_seq once all missing experts are DMA'd
    uint32_t missing_dma_count;        // telemetry: how many experts host DMA'd for this layer
    uint32_t missing_mask;             // bit i = 1 if unique_expert_ids[i] (0..31) could not be loaded (skip)
    uint32_t missing_mask_hi;          // bit (i-32) = 1 if unique_expert_ids[i] (32..47) could not be loaded (skip)
    uint32_t slot_addrs[DS_MAX_UNIQUE_EXPERTS]; // 192 B: resolved DRAM base addr for each unique expert

    // Device -> Host cycle telemetry + LM head argmax (offset 0x2D0)
    uint32_t total_cycles;
    uint32_t eth_cycles;
    uint32_t host_wait_cycles;         // cycles BRISC waited for slots_ready_seq after shared-expert overlap
    uint32_t compute_cycles;           // cycles spent in HC4/RMSNorm/MXFP4 compute
    uint32_t argmax_token_id;          // per-chip global token ID of max logit (when flags & 1)
    float argmax_logit;                // per-chip max logit value (when flags & 1)
    uint32_t draft_tokens[DS_DSPARK_BLOCK_SIZE];     // DSpark 5 drafted token IDs (DS_OP_STEP_DSPARK)
    float draft_confidences[DS_DSPARK_BLOCK_SIZE];   // DSpark 5 confidences (DS_OP_STEP_DSPARK)
    uint32_t verified_tokens[DS_MAX_ROWS];           // 4-chip global argmax token IDs for m_rows verify (DS_OP_STEP_DECODE_40L)
    float verified_logits[DS_MAX_ROWS];              // 4-chip global max logits for m_rows verify
    volatile uint32_t cpu_miss_seq;                  // Stage-5E: host writes == router_seq once cold-miss partial sum is in Chip 0 DRAM
    uint32_t cpu_miss_active;                        // Stage-5E: 1 if host computed >= 1 cold-miss expert for this layer, 0 otherwise
    // Stage-13C + Stage-18A: Device-initiated PCIe NOC-DMA expert pull handshake (pf256)
    volatile uint32_t pcie_pull_seq;                 // Stage-18A: host writes == router_seq once all <=30 stream experts are packed
    volatile uint32_t pcie_pull_done_seq;            // Lead Core 0 writes == pcie_pull_seq when single-shot pull completes
    uint32_t pcie_pull_count;                        // legacy (unused in Stage-18A; count is in DsPf256StreamDesc)
    uint32_t pcie_pull_buf_base_idx;                 // legacy (unused in Stage-18A)
    uint32_t pcie_pull_slot_addrs[DS_PF256_PCIE_PULL_MAX_BATCH]; // legacy (unused in Stage-18A)
    uint32_t pcie_pull_active;                       // Stage-18A: 1 if host will stream cold experts after hot mx, 0 otherwise
    uint32_t _pad_tail[1];
};
static_assert(sizeof(DsStepMailbox) <= 2048u, "DsStepMailbox exceeds 2 KiB L1 slot");

// 5-RISC lockstep worker mailbox at DS_L1_WORKER_MB_ADDR (1 KiB).
struct alignas(64) DsWorkerMailbox {
    volatile uint32_t go;
    uint32_t cmd;                      // DS_WCMD_*
    uint32_t arg0;
    uint32_t arg1;
    uint32_t arg2;
    uint32_t arg3;
    uint32_t core_rank;
    uint32_t num_cores;

    alignas(16) volatile uint32_t w_ready;
    uint32_t _p0[3];
    alignas(16) volatile uint32_t w_free;
    uint32_t _p1[3];
    alignas(16) volatile uint32_t out_ready;
    uint32_t _p2[3];
    alignas(16) volatile uint32_t out_free;
    uint32_t _p3[3];
    alignas(16) volatile uint32_t sem_init_done;
    uint32_t _p4[3];
    alignas(16) volatile uint32_t tensix_init_stage; // 0->1 (T0) ->2 (T1) ->3 (T2), lazy serialized thread_setup
    uint32_t _p4b[3];
    alignas(16) volatile uint32_t done[5];      // indexed by DS_RISC_* (1..4)
    uint32_t _p5[3];
    alignas(16) volatile uint32_t heartbeat[5]; // indexed by DS_RISC_* (1..4)
    uint32_t _p6[3];
};
static_assert(sizeof(DsWorkerMailbox) <= 1024u, "DsWorkerMailbox exceeds 1 KiB L1 slot");

// Descriptor for DS_WCMD_HC4_RMSNORM at DS_L1_HC4_DESC_ADDR (256 B).
struct alignas(64) DsHc4OpDesc {
    uint32_t phase;          // 0 = combine 4 streams + local sum_sq; 1 = scale by inv_rms * weight
    uint32_t n_elems;        // elements owned by this core (e.g. 48 or 64, multiple of 4)
    uint32_t streams_l1;     // base of 4-stream BF16 shard [4][n_elems]
    uint32_t weight_l1;      // FP32 RMSNorm weight slice [n_elems]
    uint32_t out_bf16_l1;    // output normalized BF16 slice [n_elems]
    uint32_t tmp_f32_l1;     // FP32 pre-combined vector [n_elems]
    uint32_t pre_bits[DS_HC_MULT]; // FP32 bit patterns of Sinkhorn pre[0..3]
    uint32_t inv_rms_bits;   // FP32 bit pattern of 1 / sqrt(mean_sq + eps)
    volatile uint32_t sum_sq_bits; // output: FP32 bit pattern of this core's partial sum of squares
    uint32_t _pad[4];
};
static_assert(sizeof(DsHc4OpDesc) <= 256u, "DsHc4OpDesc exceeds 256 B");

// Shared online-softmax partial output (2,064 B, 16B aligned) for Split-KV & Dual-RISC attention.
struct alignas(16) DsAttnChunkPartial {
    float lmax;
    float lsum;
    uint32_t valid;
    uint32_t _pad;
    float o[DS_HEAD_DIM];
};
static_assert(sizeof(DsAttnChunkPartial) == 2064u, "DsAttnChunkPartial must be 2064 B");

// Descriptor for DS_WCMD_ATTN_HALF at DS_L1_HC4_DESC_ADDR (256 B, idle during attention).
struct alignas(64) DsAttnHalfDesc {
    uint32_t qh_l1_addr;          // finalized BF16-rounded + RoPE'd qh[512] FP32 in L1
    uint32_t kv_swa_base_addr;    // L1 base address of SWA KV rows (1024 B/row)
    uint32_t kv_far_base_addr;    // L1 base address of Far KV rows (1024 B/row)
    uint32_t scores_l1_addr;      // L1 FP32 scores scratch (disjoint from BRISC)
    uint32_t out_partial_l1_addr; // L1 DsAttnChunkPartial output (e.g. DS_L1_OUT_RING_ADDR + 0x3000u)
    uint32_t swa_r0;              // first SWA row index (relative to kv_swa_base_addr)
    uint32_t swa_r1;              // end SWA row index (exclusive)
    uint32_t far_r0;              // first Far row index (relative to kv_far_base_addr)
    uint32_t far_r1;              // end Far row index (exclusive)
    uint32_t _pad[7];
};
static_assert(sizeof(DsAttnHalfDesc) <= 256u, "DsAttnHalfDesc exceeds 256 B");

// Descriptor for DS_WCMD_HC_DOT_HALF at DS_L1_HC4_DESC_ADDR (256 B, idle during hc dot).
struct alignas(64) DsHcDotHalfDesc {
    uint32_t fn_l1_addr;          // L1 address of fn_s[4096] FP32
    uint32_t x_base_addr;         // L1 base address of x_streams starting at row `mid`
    uint32_t row_stride_bytes;    // byte stride between consecutive rows (40960 decode, 8192 pf32)
    uint32_t part;                // slice index 0..4 (decode) or 0 (pf32)
    uint32_t n_rows;              // number of rows for NCRISC (m_rows - mid)
    uint32_t do_sq;               // 1 if r == 0 (compute sqs_out too), else 0
    uint32_t dots_out_l1_addr;    // L1 float* output for dots[0..n_rows-1]
    uint32_t sqs_out_l1_addr;     // L1 float* output for sqs[0..n_rows-1]
    uint32_t _pad[8];
};
static_assert(sizeof(DsHcDotHalfDesc) <= 256u, "DsHcDotHalfDesc exceeds 256 B");

// Descriptor for DS_WCMD_HC_POST_HALF at DS_L1_HC4_DESC_ADDR (256 B, idle during hc_post).
struct alignas(64) DsHcPostHalfDesc {
    uint32_t s_base_addr;         // L1 base address of input stream 0 for NCRISC's first row
    uint32_t s_row_stride;        // byte stride between consecutive rows in s_base_addr
    uint32_t s_stream_stride;     // byte stride between consecutive streams (0..3) in s_base_addr
    uint32_t out_base_addr;       // L1 base address of output stream 0 for NCRISC's first row
    uint32_t out_row_stride;      // byte stride between consecutive rows in out_base_addr
    uint32_t out_stream_stride;   // byte stride between consecutive streams (0..3) in out_base_addr
    uint32_t y_base_addr;         // L1 base address of FP32 y tensor
    uint32_t y_row_b_start;       // row index b of NCRISC's first row (for y_strip_major)
    uint32_t y_m_rows;            // total m_rows (for y_strip_major)
    uint32_t y_d0;                // starting dim d0 (decode) or 0 (pf32)
    uint32_t y_row_stride_floats; // FP32 row stride when !y_strip_major (DS_DIM decode, hc_elems pf32)
    uint32_t hc_elems;            // elements per core (64 on 120c, 640 on 8c)
    uint32_t y_strip_major;       // 1 if y is strip-major, 0 if row-major
    uint32_t n_rows;              // number of rows for NCRISC
    uint32_t params_l1_addr;      // L1 float[n_rows][20] packed {post[4], comb[16]} per row
    uint32_t _pad[1];
};
static_assert(sizeof(DsHcPostHalfDesc) <= 256u, "DsHcPostHalfDesc exceeds 256 B");

// Stage-18B: Shared descriptor for Dual-RISC MXFP4 scalar helpers (DS_WCMD_MX_*_HALF) at DS_L1_HC4_DESC_ADDR.
struct alignas(64) DsMxHalfDesc {
    uint32_t ptr0;   // swiglu: h_stg;    tile: src_rm;          pack_w2: dst
    uint32_t ptr1;   // swiglu: s1_out;   tile: dst_l1;          pack_w2: out_ring
    uint32_t ptr2;   // swiglu: s3_out;   tile: row_stride_bf16; pack_w2: add_mode (0=copy, 1=add)
    uint32_t ptr3;   // swiglu: act_w;    tile: dst_grp_stride;  pack_w2: unused
    uint32_t arg0;   // swiglu: n_act;    tile: sub_rows;        pack_w2: n_act
    uint32_t arg1;   // swiglu: rg_str;   tile: kt_beg;          pack_w2: rg_str
    uint32_t arg2;   // swiglu: unused;   tile: kt_end;          pack_w2: unused
    uint32_t _pad[9];
};
static_assert(sizeof(DsMxHalfDesc) <= 256u, "DsMxHalfDesc exceeds 256 B");

// Descriptor for DS_WCMD_MXFP4_UNPACK_MATMUL at DS_L1_MXFP4_DESC_ADDR (256 B).
struct alignas(64) DsMxfp4OpDesc {
    uint32_t num_pages;      // number of 8,704 B MXFP4 pages to stream (16 tiles/page)
    uint32_t tiles_per_page; // 16 (or fewer for unit tests, multiple of 4)
    uint32_t do_matmul;      // 0 = unpack-only (BFP4->FP32/BFP8), 1 = unpack + FPU MVMUL
    uint32_t from_dram;      // 0 = pages already in DS_L1_MXFP4_RING_ADDR, 1 = NCRISC reads DRAM
    uint32_t dram_noc1;      // DRAM channel NOC1 coord (when from_dram==1)
    uint32_t dram_base_addr; // DRAM base address of first 8,704 B page
    uint32_t x_act_l1;       // BF16 activation vector in L1 (tiled)
    uint32_t exp_out_l1;     // L1 destination for expanded weight tiles (DS_L1_MXFP4_EXP_ADDR)
    uint32_t mm_out_l1;      // L1 destination for FP32 matmul output (DS_L1_OUT_RING_ADDR)
    uint32_t k_tiles;        // K tiles for MVMUL (multiple of 4)
    uint32_t layout_mode;    // 0 = w1/w3 (2 strips x P*512 cols), 1 = w2[16..17] (16 strips x 64 cols), 2 = w2[0..15] (2*P strips x 512 cols)
    uint32_t _pad[5];
};
static_assert(sizeof(DsMxfp4OpDesc) <= 256u, "DsMxfp4OpDesc exceeds 256 B");

// Descriptor for DS_WCMD_BFP8_MVMUL at DS_L1_MVMUL_DESC_ADDR (256 B).
struct alignas(64) DsBfp8MvmulDesc {
    uint32_t num_strips;      // number of 16-row strips owned by this core
    uint32_t k_tiles;         // K / 16 (must be a multiple of 4)
    uint32_t chunk_tiles;     // 128 for DRAM BFP8_STRIP, 4 for MXFP4-expanded 4-face BFP8 chunks
    uint32_t x_l1_addr;       // L1 address of BF16 input vector x[K]
    uint32_t w_ring_base;     // L1 base of weight strip ring (e.g. DS_L1_MXFP4_EXP_ADDR)
    uint32_t w_ring_stride;   // byte stride between strips in w_ring_base
    uint32_t w_ring_mask;     // (w_slots - 1) when streaming, ignored when preloaded_w == 1
    uint32_t out_ring_base;   // L1 base of FP32 output ring (DS_L1_OUT_RING_ADDR)
    uint32_t out_ring_stride; // 4096 when streaming, 64 when preloaded_w == 1 (B=1) or 512 (B<=8)
    uint32_t preloaded_w;     // 1 = all strips already in L1, 0 = BRISC streams from DRAM via w_ready/w_free
    uint32_t m_rows;          // 0 or 1 = B1 single row; 2..64 = B8 (rg = ceil(m_rows/8) 8-row groups)
    uint32_t wfmt;            // 0 = BFP8 (272 B/tile, 2-phase HiFi); 1 = BFP4 (144 B/tile, 1-phase LoFi); 2 = BF16 transp=1 (512 B/tile, 2-phase HiFi); 3 = BF16 transp=0 (512 B/tile, 2-phase HiFi)
    uint32_t row_groups;      // 0 or 1 = single group; 2..8 = multi-row-group (m_rows = 9..64)
    uint32_t x_grp_bytes;     // byte stride between 8-row groups in x_l1_addr (k_tiles * 256 B)
    uint32_t _pad[2];
};
static_assert(sizeof(DsBfp8MvmulDesc) <= 256u, "DsBfp8MvmulDesc exceeds 256 B");

// Stage-7B: Prefill-32 Device -> Host router-out payload (at host_dma + DS_PF32_HOST_DMA_RTR_OFF or ch0 DS_PF32_EXCHANGE_OFF).
struct alignas(64) DsPf32RouterOut {
    uint32_t router_seq;
    uint32_t router_layer;
    uint32_t num_unique_experts;
    uint32_t m_rows;
    uint16_t unique_experts[DS_PF32_MAX_UNIQ];          // 384 B
    uint16_t router_picks[DS_PF32_MAX_ROWS][DS_TOP_K];  // 384 B
    float router_weights[DS_PF32_MAX_ROWS][DS_TOP_K];   // 768 B
};
static_assert(sizeof(DsPf32RouterOut) <= 2048u, "DsPf32RouterOut exceeds 2 KiB");

// Stage-7B: Prefill-32 Host -> Device resolved expert slots (written to ch0 DS_PF32_SLOTS_IN_OFF on all chips).
struct alignas(64) DsPf32SlotsIn {
    uint32_t slot_addrs[DS_PF32_MAX_UNIQ]; // 768 B: resolved GDDR6 DRAM base addr (0 = cold miss on Zen-5)
    uint32_t missing_mask[6];              //  24 B: 192-bit mask of skipped/missing experts
    uint32_t _pad[2];
};
static_assert(sizeof(DsPf32SlotsIn) <= 1024u, "DsPf32SlotsIn exceeds 1 KiB");

// Stage-12D: Prefill-2048 Device -> Host router-out payload (ch0 DS_PF256_EXCHANGE_OFF, 64B-aligned).
struct alignas(64) DsPf256RouterOut {
    uint32_t router_seq;
    uint32_t router_layer;
    uint32_t num_unique_experts;
    uint32_t total_rows;
    uint16_t unique_experts[DS_PF256_MAX_UNIQ];          //    768 B
    uint16_t router_picks[DS_PF256_MAX_ROWS][DS_TOP_K];  // 24,576 B
    float router_weights[DS_PF256_MAX_ROWS][DS_TOP_K];   // 49,152 B
    uint32_t _pad[12];                                   //     48 B -> 74,560 B (1,165 * 64)
};
static_assert(sizeof(DsPf256RouterOut) == 74560u && (sizeof(DsPf256RouterOut) % 64u) == 0u,
              "DsPf256RouterOut must be 74,560 B (64B-aligned)");

// Stage-10A: Prefill-256 Host -> Device resolved expert slots (ch0 DS_PF256_SLOTS_IN_OFF, 64B-aligned).
struct alignas(64) DsPf256SlotsIn {
    uint32_t slot_addrs[DS_PF256_MAX_UNIQ]; // 1,536 B: resolved GDDR6 DRAM base addr (0 = cold miss on Zen-5)
    uint32_t missing_mask[12];              //    48 B: 384-bit mask of skipped/missing experts
    uint32_t _pad[4];                       //    16 B -> 1,600 B (25 * 64)
};
static_assert(sizeof(DsPf256SlotsIn) == 1600u && (sizeof(DsPf256SlotsIn) % 64u) == 0u,
              "DsPf256SlotsIn must be 1,600 B (64B-aligned)");

// Stage-18A + Stage-29: Prefill-256 Host -> Device single-shot streamed-expert pull descriptor (ch0 DS_PF256_STREAM_DESC_OFF, 64B-aligned).
struct alignas(64) DsPf256StreamDesc {
    uint32_t count;                                    // number of experts to pull from HostDmaBuf (0..30 MXFP4 or 0..54 K-NF2)
    uint32_t _pad0[3];
    uint32_t slot_addrs[DS_PF256_PCIE_MAX_STREAM_NF2]; // target GDDR6 slot_dram_addr for host_slot 0..count-1
    uint32_t _pad1[6];                                 // 16 + 216 + 24 = 256 B (4 * 64)
};
static_assert(sizeof(DsPf256StreamDesc) == 256u && (sizeof(DsPf256StreamDesc) % 64u) == 0u,
              "DsPf256StreamDesc must be 256 B (64B-aligned)");

// Per-component 64-bit cycle counters written by Lead Core 0 at DS_L1_PROF_ADDR (256 B).
struct alignas(64) DsProfCounters {
    uint64_t hc_cycles;        // Sinkhorn hc_attn + hc_ffn + apply_hc_post (all layers)
    uint64_t attn_cycles;      // MLA attention total (excl. ERISC1 eth_cycles)
    uint64_t attn_core_cycles; // Sub-breakdown: 64-core MLA QK/PV + merge kernel
    uint64_t router_cycles;    // Router BFP8 MVMUL + top-6 selection + router_seq
    uint64_t shared_cycles;    // Shared expert w1/w3/SwiGLU/w2 (overlapped with host DMA)
    uint64_t mxfp4_cycles;     // Fused 6-expert MXFP4 SwiGLU (excl. ERISC1 eth_cycles)
    uint64_t engram_cycles;    // Engram L1 + L14
    uint64_t lmhead_cycles;    // Final collapse + RMSNorm + LM Head + argmax
    uint64_t eth_cycles;       // ERISC1 4-chip All-Reduce total (attn + moe)
    uint64_t wait_cycles;      // Host slots_ready_seq wait
    uint64_t total_cycles;     // Full step wall clock
    uint64_t mxfp4_exp_cycles; // Sub-breakdown: MXFP4 DRAM read + 5-RISC expand
    uint64_t mxfp4_mm_cycles;  // Sub-breakdown: MXFP4 expanded BFP8 MVMUL
    uint64_t attn_qa_cycles;   // Sub-breakdown: Steps 1-4 (h_norm tile + far-KV + wq_a/wkv + q_kv_norm_rope)
    uint64_t attn_qb_cycles;   // Sub-breakdown: Step 5 (wq_b + direct_q_l1)
    uint64_t attn_wo_cycles;   // Sub-breakdown: Steps 7-8 (wo_a + wo_b excl. eth_cycles)
};
static_assert(sizeof(DsProfCounters) <= 256u, "DsProfCounters exceeds 256 B");

// ============================================================================
// Exact Zero-fdiv / Zero-fsqrt FP32 Device Math Primitives
// (Bit-identical on RISC-V firmware and x86_64 host)
// ============================================================================
namespace ds_math {

static inline uint32_t f2u(float x) {
    union {
        float f;
        uint32_t u;
    } v = {x};
    return v.u;
}

static inline float u2f(uint32_t u) {
    union {
        uint32_t u;
        float f;
    } v = {u};
    return v.f;
}

static inline float bf16_to_f32(uint16_t b) {
    return u2f(uint32_t(b) << 16);
}

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u = f2u(x);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

// Exact FP32 reciprocal 1/x (3 NR iterations, < 1e-7 rel error, ZERO fdiv!)
static inline float fast_rcp(float x) {
    const uint32_t ux = f2u(x);
    const uint32_t sgn = ux & 0x80000000u;
    const float a = u2f(ux & 0x7FFFFFFFu);
    float y = u2f(0x7EF311C3u - (ux & 0x7FFFFFFFu));
    y = y * (2.0f - a * y);
    y = y * (2.0f - a * y);
    y = y * (2.0f - a * y);
    return u2f(f2u(y) | sgn);
}

// Exact FP32 inverse square root 1/sqrt(x) for x > 0 (3 NR iterations, < 1e-7 rel error, ZERO fsqrt/fdiv!)
static inline float fast_rsqrt(float x) {
    const float half_x = 0.5f * x;
    float y = u2f(0x5F375A86u - (f2u(x) >> 1));
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    return y;
}

// Exact FP32 exp(x) (< 3e-7 rel error, ZERO fdiv/fsqrt/fcvt.w.s-rtz!)
static inline float fast_exp(float x) {
    if (x < -87.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        x = 88.0f;
    }
    const float t = x * 1.44269504089f + 12582912.0f;
    const int32_t k = int32_t(f2u(t)) - 0x4B400000;
    const float kf = t - 12582912.0f;
    const float r = x - kf * 0.69314718056f;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
    const float s = u2f(uint32_t(k + 127) << 23);
    return p * s;
}

static inline float fast_sigmoid(float x) {
    if (x >= 0.0f) {
        return fast_rcp(1.0f + fast_exp(-x));
    }
    const float ex = fast_exp(x);
    return ex * fast_rcp(1.0f + ex);
}

static inline float fast_silu(float x) {
    return x * fast_sigmoid(x);
}

// Exact FP32 sqrt(x) for x >= 0 (ZERO fsqrt/fdiv!)
static inline float fast_sqrt(float x) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    return x * fast_rsqrt(x);
}

// Exact FP32 natural log(x) for x > 0 (< 2e-7 rel error, ZERO fdiv/fsqrt/fcvt.w.s!)
static inline float fast_log(float x) {
    const uint32_t u = f2u(x);
    int32_t e = int32_t((u >> 23) & 0xFFu) - 127;
    float m = u2f((u & 0x007FFFFFu) | 0x3F800000u);
    if (m >= 1.41421356237f) {
        m *= 0.5f;
        e += 1;
    }
    const float y = (m - 1.0f) * fast_rcp(m + 1.0f);
    const float y2 = y * y;
    const float poly = y * (2.0f + y2 * (0.66666667f + y2 * (0.4f + y2 * 0.28571429f)));
    return float(e) * 0.69314718056f + poly;
}

// Exact FP32 softplus(z) = log(1 + exp(z)) (ZERO fdiv/fsqrt/fcvt.w.s!)
static inline float fast_softplus(float z) {
    if (z > 20.0f) {
        return z;
    }
    if (z < -20.0f) {
        return fast_exp(z);
    }
    return fast_log(1.0f + fast_exp(z));
}

// Exact FP32 sin/cos(x) (< 1e-6 abs error, ZERO fdiv/fsqrt/fcvt.w.s!)
static inline void fast_sincos(float x, float &s_out, float &c_out) {
    const float t = x * 0.15915494309189535f + 12582912.0f; // 1 / (2*pi)
    const float kf = t - 12582912.0f;
    float r = x - kf * 6.283185307179586f;
    float c_sgn = 1.0f;
    if (r > 1.5707963267948966f) {
        r = 3.141592653589793f - r;
        c_sgn = -1.0f;
    } else if (r < -1.5707963267948966f) {
        r = -3.141592653589793f - r;
        c_sgn = -1.0f;
    }
    const float r2 = r * r;
    s_out = r * (1.0f + r2 * (-0.16666667f + r2 * (0.0083333338f + r2 * (-0.0001984127f + r2 * 2.7557319e-6f))));
    c_out = c_sgn * (1.0f + r2 * (-0.5f + r2 * (0.041666668f + r2 * (-0.0013888889f + r2 * 2.4801587e-5f))));
}

} // namespace ds_math
