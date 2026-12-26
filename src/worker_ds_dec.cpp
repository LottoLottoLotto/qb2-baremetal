// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Co-resident 4-RISC lockstep workers (NCRISC + TRISC0/1/2) for the DeepSeek-V4.1-Flash
// Blackhole persistent decode overlay (Stage-1).
//
// Compiled 4 times with -DDS_WORKER_RISC=1|2|3|4 using src/worker_5r_entry.S & src/worker_5r_dec.ld:
//   1 = NCRISC (0x157000..0x15C000, 20 KiB): MXFP4 8,704 B page staging (512 B nibbles + 64 B scale+1)
//   2 = TRISC0 (0x15C000..0x163000, 28 KiB): Unpacker (BFP4_b -> SrcA for MXFP4 expand; BF16/BFP8 for MVMUL)
//   3 = TRISC1 (0x163000..0x170000, 52 KiB): FPU/SFPU (182-cycle MXFP4 SFPAND/SFPMUL24/SFPIADD replay + MVMUL)
//   4 = TRISC2 (0x170000..0x177000, 28 KiB): Packer (Dst -> L1 expanded weight tiles & FP32 matmul outputs)
#include <stdint.h>

#include "ckernel_ops.h"
#include "ds_fw_common.h"
#include "fw.h"

#ifndef DS_WORKER_RISC
#error "Compile with -DDS_WORKER_RISC=1|2|3|4"
#endif

namespace {

static inline volatile DsWorkerMailbox &wmb() {
    return *(volatile DsWorkerMailbox *)DS_L1_WORKER_MB_ADDR;
}

static inline volatile DsHc4OpDesc &hc4_desc() {
    return *(volatile DsHc4OpDesc *)DS_L1_HC4_DESC_ADDR;
}

static inline volatile DsMxfp4OpDesc &mx_desc() {
    return *(volatile DsMxfp4OpDesc *)DS_L1_MXFP4_DESC_ADDR;
}

static inline void disable_dcache_and_sg() {
    __asm__ volatile("csrrsi x0, 0x7c0, 0x2\n\t"
                     "fence rw, rw\n\t"
                     "li t1, 0x40008\n\t"
                     "csrs 0x7c0, t1\n\t"
                     "csrrci x0, 0x7c0, 0x2\n\t"
                     "fence rw, rw"
                     :
                     :
                     : "t1", "memory");
}

#if DS_WORKER_RISC != DS_RISC_NCRISC

static inline void set_dma_reg(uint32_t value) {
    tensix_instruction(TT_OP_SETDMAREG(0u, value & 0xFFFFu, 0u, 0u));
    tensix_instruction(TT_OP_SETDMAREG(0u, value >> 16, 0u, 1u));
}

static inline void set_base_pipelined(L1Base base, uint32_t l1_addr) {
    set_dma_reg(l1_addr / 16u - 1u);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, uint32_t(base)));
}

static inline void wait_tensix(uint32_t wait_mask) {
    volatile uint32_t *done = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 63u * sizeof(uint32_t));
    *done = 0u;
    while (*done) {
    }
    tensix_instruction(TT_OP_STALLWAIT(STALL_THCON, wait_mask));
    tensix_instruction(TT_OP_SETDMAREG(0u, 1u, 0u, 126u));
    while (!*done) {
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void thread_setup() {
    static constexpr uint32_t cleared[] = {0u, 1u, 2u, 3u, 5u, 7u, 11u, 41u, 47u, 48u, 49u, 50u, 51u, 52u, 53u, 54u};
    for (const uint32_t reg : cleared) {
        tensix_instruction(TT_OP_SETC16(reg, 0u));
    }
    tensix_instruction(TT_OP_SETRWC(0u, 0u, 0u, 0u, 0u, 15u));
#if DS_WORKER_RISC == DS_RISC_TRISC0
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
#elif DS_WORKER_RISC == DS_RISC_TRISC1
    TTI_SFPENCC(0u, 0u, 0u, 0u);
    TTI_SETC16(12u, 0x0000u);
    TTI_SETC16(28u, 0x0000u);
    TTI_SETC16(14u, 0x0000u);
    TTI_SETC16(30u, 0x0000u);
    TTI_SETC16(15u, 0x0800u);
    TTI_SETC16(31u, 0x0000u);
    TTI_SETC16(18u, 0x4010u);
    TTI_SETC16(34u, 0x0000u);
    TTI_SETC16(16u, 0x8080u);
    TTI_SETC16(32u, 0x2000u);
    TTI_SETC16(19u, 0x8080u);
    TTI_SETC16(35u, 0x8000u);
    TTI_SETC16(17u, 0x8080u);
    TTI_SETC16(33u, 0x8500u);
    TTI_SETC16(13u, 0x8080u);
    TTI_SETC16(29u, 0x8800u);
#elif DS_WORKER_RISC == DS_RISC_TRISC2
    TTI_SETC16(37u, 0x0000u);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0820u);
    TTI_SETC16(40u, 0x0041u);
    TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(4u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(4u, 15u, 0u);
#endif
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
}

#endif

// ============================================================================
// Primitive 1: hc_mult=4 Sinkhorn Pre-Combine + RMSNorm (NCRISC executes slice)
//   phase 0: tmp_f32[i] = sum_{s=0..3} pre[s] * bf16(stream[s][i]); sum_sq = sum(tmp_f32[i]^2)
//   phase 1: out_bf16[i] = f32_to_bf16(tmp_f32[i] * inv_rms * weight[i])
// ============================================================================
#if DS_WORKER_RISC == DS_RISC_NCRISC

static void run_hc4_rmsnorm_ncrisc() {
    volatile DsHc4OpDesc &d = hc4_desc();
    const uint32_t n = d.n_elems;
    auto *tmp = (float *)d.tmp_f32_l1;
    if (d.phase == 0u) {
        const float p0 = ds_math::u2f(d.pre_bits[0]);
        const float p1 = ds_math::u2f(d.pre_bits[1]);
        const float p2 = ds_math::u2f(d.pre_bits[2]);
        const float p3 = ds_math::u2f(d.pre_bits[3]);
        const auto *s0 = (const uint16_t *)(d.streams_l1 + 0u * n * 2u);
        const auto *s1 = (const uint16_t *)(d.streams_l1 + 1u * n * 2u);
        const auto *s2 = (const uint16_t *)(d.streams_l1 + 2u * n * 2u);
        const auto *s3 = (const uint16_t *)(d.streams_l1 + 3u * n * 2u);
        float acc = 0.0f;
        for (uint32_t i = 0u; i < n; ++i) {
            const float v = p0 * ds_math::bf16_to_f32(s0[i]) + p1 * ds_math::bf16_to_f32(s1[i]) +
                            p2 * ds_math::bf16_to_f32(s2[i]) + p3 * ds_math::bf16_to_f32(s3[i]);
            tmp[i] = v;
            acc += v * v;
        }
        d.sum_sq_bits = ds_math::f2u(acc);
        FENCE();
    } else {
        const float inv_rms = ds_math::u2f(d.inv_rms_bits);
        const auto *w = (const float *)d.weight_l1;
        auto *out = (uint16_t *)d.out_bf16_l1;
        for (uint32_t i = 0u; i < n; ++i) {
            out[i] = ds_math::f32_to_bf16(tmp[i] * inv_rms * w[i]);
        }
        FENCE();
    }
}

// ============================================================================
// Primitive 2: 4-Chip FP32 ERISC1 All-Reduce Sum (NCRISC)
//   arg0 = stage_l1 (4 slots of arg1 bytes), arg1 = slot_stride_bytes,
//   arg2 = out_l1 (FP32 destination), arg3 = count (number of FP32 elements)
// ============================================================================
static void run_ar_sum_f32_ncrisc() {
    volatile DsWorkerMailbox &m = wmb();
    const uint32_t base = m.arg0;
    const uint32_t stride = m.arg1;
    auto *out = (float *)m.arg2;
    const uint32_t n = m.arg3;
    const auto *p0 = (const float *)(base + 0u * stride);
    const auto *p1 = (const float *)(base + 1u * stride);
    const auto *p2 = (const float *)(base + 2u * stride);
    const auto *p3 = (const float *)(base + 3u * stride);
    for (uint32_t i = 0u; i < n; ++i) {
        out[i] = (p0[i] + p1[i]) + (p2[i] + p3[i]);
    }
    FENCE();
}

// ============================================================================
// Primitive 3 (NCRISC): MXFP4 8,704 B Page -> BFP4_b Tile Staging
//   Each 8,704 B page has:
//     [0 .. 8192)    : 16 tiles x 512 B E2M1 nibbles (face order, -0 cleared, codes 5<->6 swapped)
//     [8192 .. 8704) : 16 tiles x 32 B E8M0 scales (already +1 by host packer)
//   NCRISC formats each tile into a 576 B BFP4_b staging tile (64 B shared exps + 512 B nibbles)
//   in the double-buffered staging ring and signals TRISC0 via w_ready.
// ============================================================================
static void run_mxfp4_stage_ncrisc() {
    volatile DsWorkerMailbox &m = wmb();
    const volatile DsMxfp4OpDesc &d = mx_desc();
    const uint32_t num_pages = d.num_pages;
    const uint32_t tpp = d.tiles_per_page;

    for (uint32_t p = 0u; p < num_pages; ++p) {
        while (p >= 2u && m.w_free <= (p - 2u)) {
            FENCE();
        }
        const uint32_t slot = p & 1u;
        const uint32_t raw_addr = DS_L1_MXFP4_RING_ADDR + slot * DS_MXFP4_RAW_SLOT_STRIDE;
        const uint32_t stg_addr = DS_L1_MXFP4_RING_ADDR + DS_MXFP4_STAGE_BASE_OFF + slot * DS_MXFP4_STAGE_SLOT_STRIDE;

        const auto *raw_nib = (const uint32_t *)raw_addr;
        const auto *raw_scl = (const uint8_t *)(raw_addr + DS_MXFP4_TILES_PER_PAGE * DS_MXFP4_NIBBLE_TILE_BYTES);

        for (uint32_t t = 0u; t < tpp; ++t) {
            uint8_t *tile_dst = (uint8_t *)(stg_addr + t * DS_BFP4_STAGE_TILE_BYTES);
            const uint8_t *scl = raw_scl + t * DS_MXFP4_SCALE_TILE_BYTES;
            // BFP4_b tile header has 64 exponent bytes: 4 faces x 16 rows.
            // Face 0 (rows 0..15, cols 0..15) & Face 1 (rows 0..15, cols 16..31) share scl[0..15];
            // Face 2 (rows 16..31, cols 0..15) & Face 3 (rows 16..31, cols 16..31) share scl[16..31].
            for (uint32_t r = 0u; r < 16u; ++r) {
                tile_dst[0u + r] = scl[r];
                tile_dst[16u + r] = scl[r];
                tile_dst[32u + r] = scl[16u + r];
                tile_dst[48u + r] = scl[16u + r];
            }
            const uint32_t *src_w = raw_nib + t * (DS_MXFP4_NIBBLE_TILE_BYTES / 4u);
            auto *dst_w = (uint32_t *)(tile_dst + 64u);
            for (uint32_t w = 0u; w < (DS_MXFP4_NIBBLE_TILE_BYTES / 4u); w += 4u) {
                dst_w[w + 0u] = src_w[w + 0u];
                dst_w[w + 1u] = src_w[w + 1u];
                dst_w[w + 2u] = src_w[w + 2u];
                dst_w[w + 3u] = src_w[w + 3u];
            }
        }
        FENCE();
        m.w_ready = p + 1u;
        FENCE();
    }
}

#elif DS_WORKER_RISC == DS_RISC_TRISC0

// ============================================================================
// Primitive 3 (TRISC0): Unpack BFP4_b staging tiles into SrcA (Phase A)
//   and optional BF16 X_ACT + expanded BFP8 weights for MVMUL (Phase B).
// ============================================================================
static void run_mxfp4_trisc0() {
    volatile DsWorkerMailbox &m = wmb();
    const volatile DsMxfp4OpDesc &d = mx_desc();
    const uint32_t num_pages = d.num_pages;
    const uint32_t tpp = d.tiles_per_page;

    tensix_instruction(TT_OP_SEMINIT(15u, 2u, DS_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, DS_SEM_FILLED));
    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    m.sem_init_done = m.go;
    FENCE();

    // Phase A: Stream staged BFP4_b tiles -> SrcA for TRISC1's 182-cycle MXFP4 SFPU fixup
    for (uint32_t p = 0u; p < num_pages; ++p) {
        while (m.w_ready <= p) {
            FENCE();
        }
        const uint32_t slot = p & 1u;
        const uint32_t stg_addr = DS_L1_MXFP4_RING_ADDR + DS_MXFP4_STAGE_BASE_OFF + slot * DS_MXFP4_STAGE_SLOT_STRIDE;

        for (uint32_t t = 0u; t < tpp; ++t) {
            tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0));
            set_base_pipelined(L1Base::Unpack0, stg_addr + t * DS_BFP4_STAGE_TILE_BYTES);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
        wait_tensix(WAIT_UNPACK0);
        m.w_free = p + 1u;
        FENCE();
    }

    // Phase B: Optional FPU MVMUL over expanded BFP8 tiles (SrcA) x BF16 activations (SrcB)
    if (d.do_matmul != 0u && d.k_tiles >= 4u) {
        const uint32_t k_tiles = d.k_tiles;
        tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
        set_base_pipelined(L1Base::Unpack1, d.x_act_l1);
        set_base_pipelined(L1Base::Unpack0, d.exp_out_l1);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
        TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t k = 0u; k < k_tiles; k += 4u) {
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    }
}

#elif DS_WORKER_RISC == DS_RISC_TRISC1

// ============================================================================
// Primitive 3 (TRISC1): Exact 182-cycle MXFP4 SFPU Unpack Replay + FPU MVMUL
//
// Faithful bare-metal port of deepseek_v41/mxfp4.h:
//   After BFP4_b unpack with (scale+1) exponents and host-swapped {3,4} codes,
//   magnitudes {0,1,2,3,4,6} are already exact FP32; only magnitudes {5,7} have
//   mantissa bit 21 set (2.5 -> 4.0 and 3.5 -> 6.0).
//   Adding 3 * (v & (1 << 21)) in integer arithmetic fixes BOTH codes in 5 SFPU
//   instructions per 32-lane vector (4 vectors interleaved = 20-inst replay buffer):
//     SFPLOAD -> SFPAND(MASK=1<<21) -> SFPMUL24(THREE=3) -> SFPIADD -> SFPSTORE
// ============================================================================
static inline void mxfp4_sfpu_record_replay() {
    // Load programmable SFPU constants: LREG12 = (1 << 21), LREG13 = 3
    // Load 0x00200000 into LREG0 via upper-16 imm (0x0020) and copy to const reg 12 (vConstIntPrgm0)
    TTI_SFPLOADI(0u, 2u, 0x0000u); // lo16 = 0
    TTI_SFPLOADI(0u, 8u, 0x0020u); // hi16 = 0x0020 => 1 << 21
    TTI_SFPCONFIG(0u, 12u, 0u);    // write LREG0 -> programmable const LREG12 (MASK)
    TTI_SFPLOADI(0u, 2u, 3u);      // 3
    TTI_SFPCONFIG(0u, 13u, 0u);    // write LREG0 -> programmable const LREG13 (THREE)

    // Record 20-instruction replay program at slot 0 (4 vectors x 5 instructions, zero multiplier stalls!)
    constexpr uint32_t kInt32 = 4u;
    constexpr uint32_t kAndOfTwo = 1u;
    constexpr uint32_t kLow24 = 0u;
    constexpr uint32_t kAdd = 4u;
    constexpr uint32_t kMask = 12u;
    constexpr uint32_t kThree = 13u;
    constexpr uint32_t kZero = 9u;
    constexpr uint32_t kLen = 20u;

    tensix_instruction(TT_OP_REPLAY(0u, kLen, 0u, 1u));
    TTI_SFPLOAD(0u, kInt32, 7u, 0u);
    TTI_SFPLOAD(1u, kInt32, 7u, 2u);
    TTI_SFPLOAD(2u, kInt32, 7u, 4u);
    TTI_SFPLOAD(3u, kInt32, 7u, 6u);
    TTI_SFPAND(kMask, 0u, 4u, kAndOfTwo);
    TTI_SFPAND(kMask, 1u, 5u, kAndOfTwo);
    TTI_SFPAND(kMask, 2u, 6u, kAndOfTwo);
    TTI_SFPAND(kMask, 3u, 7u, kAndOfTwo);
    TTI_SFPMUL24(4u, kThree, kZero, 4u, kLow24);
    TTI_SFPMUL24(5u, kThree, kZero, 5u, kLow24);
    TTI_SFPMUL24(6u, kThree, kZero, 6u, kLow24);
    TTI_SFPMUL24(7u, kThree, kZero, 7u, kLow24);
    TTI_SFPIADD(0u, 4u, 0u, kAdd);
    TTI_SFPIADD(0u, 5u, 1u, kAdd);
    TTI_SFPIADD(0u, 6u, 2u, kAdd);
    TTI_SFPIADD(0u, 7u, 3u, kAdd);
    TTI_SFPSTORE(0u, kInt32, 7u, 0u);
    TTI_SFPSTORE(1u, kInt32, 7u, 2u);
    TTI_SFPSTORE(2u, kInt32, 7u, 4u);
    TTI_SFPSTORE(3u, kInt32, 6u, 6u);
}

static void run_mxfp4_trisc1() {
    volatile DsWorkerMailbox &m = wmb();
    const volatile DsMxfp4OpDesc &d = mx_desc();
    const uint32_t total_tiles = d.num_pages * d.tiles_per_page;

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    mxfp4_sfpu_record_replay();
    wait_tensix(WAIT_FPU | WAIT_SFPU);

    while (m.sem_init_done != m.go) {
        FENCE();
    }

    // Phase A: Expand each BFP4_b tile from SrcA -> Dst -> SFPU fixup -> signal packer
    uint32_t half = 0u;
    for (uint32_t t = 0u; t < total_tiles; ++t) {
        const uint32_t db = half ? 64u : 0u;
        const uint32_t zb = half ? 4u : 0u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, DS_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(DS_SEM_EMPTY));
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, zb));
        // Move SrcA (unpacked BFP4_b tile) into Dst[db..db+63] (4 faces x 16 rows)
        for (uint32_t r = 0u; r < 64u; r += 8u) {
            tensix_instruction(TT_OP_MOVA2D(0u, r, 0u, 1u, db + r));
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        // Replay 20-inst SFPU fixup across all 8 vector groups of 1 tile (8 * 4 * 32 = 1024 elements)
        for (uint32_t g = 0u; g < 8u; ++g) {
            tensix_instruction(TT_OP_REPLAY(0u, 20u, 0u, 0u));
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(DS_SEM_FILLED));
        half ^= 1u;
    }

    // Phase B: Optional FPU MVMUL over expanded BFP8 weights x BF16 activations
    if (d.do_matmul != 0u && d.k_tiles >= 4u) {
        const uint32_t quads = d.k_tiles >> 2;
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, DS_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(DS_SEM_EMPTY));
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, 0u));
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, 1u));
        for (uint32_t q = 0u; q < quads; ++q) {
            TTI_MVMUL(0u, 1u, 2u, 0u);
            TTI_MVMUL(0u, 1u, 2u, 8u);
            TTI_MVMUL(0u, 1u, 2u, 0u);
            TTI_MVMUL(3u, 1u, 7u, 8u);
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        for (uint32_t eo = 0u; eo < 4u; eo += 2u) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, eo));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, 8u + eo));
            TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, eo));
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(DS_SEM_FILLED));
    }

    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

#elif DS_WORKER_RISC == DS_RISC_TRISC2

// ============================================================================
// Primitive 3 (TRISC2): Pack expanded tiles to DS_L1_MXFP4_EXP_ADDR (Phase A)
//   and optional FP32 matmul result to DS_L1_OUT_RING_ADDR (Phase B).
// ============================================================================
static void run_mxfp4_trisc2() {
    volatile DsWorkerMailbox &m = wmb();
    const volatile DsMxfp4OpDesc &d = mx_desc();
    const uint32_t total_tiles = d.num_pages * d.tiles_per_page;

    while (m.sem_init_done != m.go) {
        FENCE();
    }

    uint32_t half = 0u;
    for (uint32_t t = 0u; t < total_tiles; ++t) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, DS_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(DS_SEM_FILLED));
        tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
        set_base_pipelined(L1Base::Pack, d.exp_out_l1 + t * DS_BFP8_TILE_BYTES);
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, half ? 64u : 0u));
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        wait_tensix(WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(DS_SEM_EMPTY));
        half ^= 1u;
    }

    if (d.do_matmul != 0u && d.k_tiles >= 4u) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, DS_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(DS_SEM_FILLED));
        tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
        set_base_pipelined(L1Base::Pack, d.mm_out_l1);
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, 0u));
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
        wait_tensix(WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(DS_SEM_EMPTY));
        m.out_ready = 1u;
        FENCE();
    }
    wait_tensix(WAIT_PACK);
}

#endif

} // namespace

extern "C" [[gnu::optimize("Os")]] void worker_5r_main() {
    disable_dcache_and_sg();
#if DS_WORKER_RISC != DS_RISC_NCRISC
    thread_setup();
#endif
    volatile DsWorkerMailbox &m = wmb();
    m.heartbeat[DS_WORKER_RISC] = 1u;
    FENCE();

    uint32_t seen = 0u;
    for (;;) {
        FENCE();
        const uint32_t go = m.go;
        if (go == seen) {
            continue;
        }
        seen = go;
        if (m.cmd == DS_WCMD_STOP) {
            m.done[DS_WORKER_RISC] = go;
            FENCE();
            for (;;) {
            }
        } else if (m.cmd == DS_WCMD_HC4_RMSNORM) {
#if DS_WORKER_RISC == DS_RISC_NCRISC
            run_hc4_rmsnorm_ncrisc();
#endif
        } else if (m.cmd == DS_WCMD_AR_SUM_F32) {
#if DS_WORKER_RISC == DS_RISC_NCRISC
            run_ar_sum_f32_ncrisc();
#endif
        } else if (m.cmd == DS_WCMD_MXFP4_UNPACK_MATMUL) {
#if DS_WORKER_RISC == DS_RISC_NCRISC
            run_mxfp4_stage_ncrisc();
#elif DS_WORKER_RISC == DS_RISC_TRISC0
            run_mxfp4_trisc0();
#elif DS_WORKER_RISC == DS_RISC_TRISC1
            run_mxfp4_trisc1();
#elif DS_WORKER_RISC == DS_RISC_TRISC2
            run_mxfp4_trisc2();
#endif
        }
        FENCE();
        m.done[DS_WORKER_RISC] = go;
        FENCE();
    }
}
