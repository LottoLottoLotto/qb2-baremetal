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

static inline volatile DsAttnHalfDesc &attn_half_desc() {
    return *(volatile DsAttnHalfDesc *)DS_L1_HC4_DESC_ADDR;
}

static inline volatile DsMxfp4OpDesc &mx_desc() {
    return *(volatile DsMxfp4OpDesc *)DS_L1_MXFP4_DESC_ADDR;
}

static inline volatile DsBfp8MvmulDesc &mm_desc() {
    return *(volatile DsBfp8MvmulDesc *)DS_L1_MVMUL_DESC_ADDR;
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

static inline void wrcfg_reg(uint32_t reg, uint32_t val) {
    set_dma_reg(val);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, reg));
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

[[maybe_unused, gnu::noinline, gnu::optimize("Os")]] static void thread_setup() {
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
#if DS_WORKER_RISC == DS_RISC_TRISC0
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
#elif DS_WORKER_RISC == DS_RISC_TRISC1
    TTI_STALLWAIT(STALL_MATH, WAIT_FPU | WAIT_SFPU);
#elif DS_WORKER_RISC == DS_RISC_TRISC2
    wait_tensix(WAIT_PACK);
#endif
}

// Lazy serialized Tensix init (TRISC0 -> TRISC1 -> TRISC2) on first Tensix op:
// eliminates boot-time THCON contention across 120 cores/chip.
[[gnu::noinline, gnu::optimize("Os")]] static void ensure_tensix_inited() {
    volatile DsWorkerMailbox &m = wmb();
    if (m.tensix_init_stage >= 3u) {
        return;
    }
#if DS_WORKER_RISC == DS_RISC_TRISC0
    thread_setup();
    FENCE();
    m.tensix_init_stage = 1u;
    FENCE();
    while (m.tensix_init_stage < 3u) {
        FENCE();
    }
#elif DS_WORKER_RISC == DS_RISC_TRISC1
    while (m.tensix_init_stage < 1u) {
        FENCE();
    }
    thread_setup();
    FENCE();
    m.tensix_init_stage = 2u;
    FENCE();
    while (m.tensix_init_stage < 3u) {
        FENCE();
    }
#elif DS_WORKER_RISC == DS_RISC_TRISC2
    while (m.tensix_init_stage < 2u) {
        FENCE();
    }
    thread_setup();
    FENCE();
    m.tensix_init_stage = 3u;
    FENCE();
#endif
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

// ============================================================================
// Primitive 5 (NCRISC): MXFP4 8,704 B Page -> 16 x 576 B BFP4_b 4-Face Staging
//   layout_mode == 0 (w1/w3/w2[0..15]):
//     staging[0..7]  = Strip 0 (out[0..15]), 8 chunks x 4 faces (64 cols) = 512 cols
//     staging[8..15] = Strip 1 (out[16..31]), 8 chunks x 4 faces (64 cols) = 512 cols
//   layout_mode == 1 (w2[16..17], pages 520..539):
//     for j = 0..7 (8 out_tiles per page):
//       staging[2*j + 0] = Strip 0 (out[0..15]) of out_tile 8*r+j (in_tiles 16..17 = 4 faces = 64 cols)
//       staging[2*j + 1] = Strip 1 (out[16..31]) of out_tile 8*r+j (in_tiles 16..17 = 4 faces = 64 cols)
// ============================================================================
[[gnu::always_inline]] static inline void stage_mxfp4_pair(uint8_t *tile_dst, const uint32_t *raw_nib,
                                                           const uint8_t *raw_scl, uint32_t tile_a, uint32_t tile_b,
                                                           bool upper_half) {
    const uint32_t scl_off = upper_half ? 16u : 0u;
    const uint32_t nib_word_off = upper_half ? 64u : 0u; // 256 B = 64 uint32_t (Faces 2+3 vs Faces 0+1)
    const auto *sa32 = (const uint32_t *)(raw_scl + tile_a * DS_MXFP4_SCALE_TILE_BYTES + scl_off);
    const auto *sb32 = (const uint32_t *)(raw_scl + tile_b * DS_MXFP4_SCALE_TILE_BYTES + scl_off);
    auto *d32 = (uint32_t *)tile_dst;
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t va = sa32[r];
        const uint32_t vb = sb32[r];
        d32[0u + r] = va;
        d32[4u + r] = va;
        d32[8u + r] = vb;
        d32[12u + r] = vb;
    }
    const uint32_t *src_a = raw_nib + tile_a * 128u + nib_word_off;
    const uint32_t *src_b = raw_nib + tile_b * 128u + nib_word_off;
    auto *dst_w = d32 + 16u;
    for (uint32_t w = 0u; w < 64u; w += 4u) {
        dst_w[w + 0u] = src_a[w + 0u];
        dst_w[w + 1u] = src_a[w + 1u];
        dst_w[w + 2u] = src_a[w + 2u];
        dst_w[w + 3u] = src_a[w + 3u];
    }
    dst_w += 64u;
    for (uint32_t w = 0u; w < 64u; w += 4u) {
        dst_w[w + 0u] = src_b[w + 0u];
        dst_w[w + 1u] = src_b[w + 1u];
        dst_w[w + 2u] = src_b[w + 2u];
        dst_w[w + 3u] = src_b[w + 3u];
    }
}

[[gnu::noinline, gnu::optimize("O2,no-tree-loop-distribute-patterns")]] static void run_mxfp4_expand_ncrisc() {
    volatile DsWorkerMailbox &m = wmb();
    const volatile DsMxfp4OpDesc &d = mx_desc();
    const uint32_t num_pages = d.num_pages;
    const uint32_t layout_mode = d.layout_mode;

    for (uint32_t p = 0u; p < num_pages; ++p) {
        while (m.w_ready <= p) {
            FENCE();
        }
        while (p >= 2u && m.out_free <= (p - 2u)) {
            FENCE();
        }
        const uint32_t slot = p & 1u;
        const uint32_t raw_addr = DS_L1_MXFP4_RING_ADDR + slot * DS_MXFP4_RAW_SLOT_STRIDE;
        const auto *raw_nib = (const uint32_t *)raw_addr;
        const auto *raw_scl = (const uint8_t *)(raw_addr + DS_MXFP4_TILES_PER_PAGE * DS_MXFP4_NIBBLE_TILE_BYTES);
        const uint32_t stg_base =
            DS_L1_MXFP4_RING_ADDR + DS_MXFP4_STAGE_BASE_OFF + slot * DS_MXFP4_STAGE_SLOT_STRIDE;

        if (layout_mode != 1u) {
            for (uint32_t g = 0u; g < 8u; ++g) {
                stage_mxfp4_pair((uint8_t *)(stg_base + g * DS_BFP4_STAGE_TILE_BYTES),
                                 raw_nib, raw_scl, 2u * g, 2u * g + 1u, false);
            }
            for (uint32_t g = 0u; g < 8u; ++g) {
                stage_mxfp4_pair((uint8_t *)(stg_base + (8u + g) * DS_BFP4_STAGE_TILE_BYTES),
                                 raw_nib, raw_scl, 2u * g, 2u * g + 1u, true);
            }
        } else {
            for (uint32_t j = 0u; j < 8u; ++j) {
                stage_mxfp4_pair((uint8_t *)(stg_base + (2u * j + 0u) * DS_BFP4_STAGE_TILE_BYTES),
                                 raw_nib, raw_scl, 2u * j, 2u * j + 1u, false);
                stage_mxfp4_pair((uint8_t *)(stg_base + (2u * j + 1u) * DS_BFP4_STAGE_TILE_BYTES),
                                 raw_nib, raw_scl, 2u * j, 2u * j + 1u, true);
            }
        }
        FENCE();
        m.w_free = p + 1u;
        m.out_ready = p + 1u;
        FENCE();
    }
}

// ============================================================================
// Primitive 6 (NCRISC): Stage-6C Dual-RISC MLA Attention Second Half
//   Executes [kmid, k1) on NCRISC simultaneously while BRISC executes [k0, kmid).
//   Bit-identical paired-uint32_t 8x unrolled dot_bf16_512 + fast_exp + axpy_bf16_512.
// ============================================================================
[[gnu::noinline, gnu::optimize("O2")]] static float dot_bf16_512_nc_o2(const float *qh, const uint16_t *kvk) {
    const auto *kv32 = (const uint32_t *)kvk;
    constexpr uint32_t kHiMask = 0xFFFF0000u;
    float d0 = 0.0f;
    float d1 = 0.0f;
    float d2 = 0.0f;
    float d3 = 0.0f;
    for (uint32_t d = 0u; d < 512u; d += 8u) {
        const uint32_t p0 = kv32[(d >> 1) + 0u];
        const uint32_t p1 = kv32[(d >> 1) + 1u];
        const uint32_t p2 = kv32[(d >> 1) + 2u];
        const uint32_t p3 = kv32[(d >> 1) + 3u];
        d0 += qh[d + 0u] * ds_math::u2f(p0 << 16);
        d1 += qh[d + 1u] * ds_math::u2f(p0 & kHiMask);
        d2 += qh[d + 2u] * ds_math::u2f(p1 << 16);
        d3 += qh[d + 3u] * ds_math::u2f(p1 & kHiMask);
        d0 += qh[d + 4u] * ds_math::u2f(p2 << 16);
        d1 += qh[d + 5u] * ds_math::u2f(p2 & kHiMask);
        d2 += qh[d + 6u] * ds_math::u2f(p3 << 16);
        d3 += qh[d + 7u] * ds_math::u2f(p3 & kHiMask);
    }
    return (d0 + d1) + (d2 + d3);
}

[[gnu::noinline, gnu::optimize("O2")]] static void axpy_bf16_512_nc_o2(float *o_h, float pk, const uint16_t *kvk) {
    const auto *kv32 = (const uint32_t *)kvk;
    constexpr uint32_t kHiMask = 0xFFFF0000u;
    for (uint32_t d = 0u; d < 512u; d += 8u) {
        const uint32_t p0 = kv32[(d >> 1) + 0u];
        const uint32_t p1 = kv32[(d >> 1) + 1u];
        const uint32_t p2 = kv32[(d >> 1) + 2u];
        const uint32_t p3 = kv32[(d >> 1) + 3u];
        o_h[d + 0u] += pk * ds_math::u2f(p0 << 16);
        o_h[d + 1u] += pk * ds_math::u2f(p0 & kHiMask);
        o_h[d + 2u] += pk * ds_math::u2f(p1 << 16);
        o_h[d + 3u] += pk * ds_math::u2f(p1 & kHiMask);
        o_h[d + 4u] += pk * ds_math::u2f(p2 << 16);
        o_h[d + 5u] += pk * ds_math::u2f(p2 & kHiMask);
        o_h[d + 6u] += pk * ds_math::u2f(p3 << 16);
        o_h[d + 7u] += pk * ds_math::u2f(p3 & kHiMask);
    }
}

[[gnu::noinline, gnu::optimize("O2,no-tree-loop-distribute-patterns")]] static void run_attn_half_ncrisc() {
    const volatile DsAttnHalfDesc &ad = attn_half_desc();
    const auto *qh = (const float *)ad.qh_l1_addr;
    const auto *kv_swa = (const uint8_t *)ad.kv_swa_base_addr;
    const auto *kv_far = (const uint8_t *)ad.kv_far_base_addr;
    auto *scores = (float *)ad.scores_l1_addr;
    auto *part = (DsAttnChunkPartial *)ad.out_partial_l1_addr;
    const uint32_t swa_a = ad.swa_r0;
    const uint32_t swa_b = ad.swa_r1;
    const uint32_t far_a = ad.far_r0;
    const uint32_t far_b = ad.far_r1;
    const uint32_t nk_swa = swa_b - swa_a;
    const uint32_t nk_far = far_b - far_a;
    const uint32_t nk = nk_swa + nk_far;

    constexpr float kAttnScale = 0.04419417382415922f; // 512^-0.5
    float lmax = -1.0e30f;
    for (uint32_t j = 0u; j < nk_swa; ++j) {
        const float sc = dot_bf16_512_nc_o2(qh, (const uint16_t *)(kv_swa + (swa_a + j) * 1024u)) * kAttnScale;
        scores[j] = sc;
        if (sc > lmax) lmax = sc;
    }
    for (uint32_t j = 0u; j < nk_far; ++j) {
        const float sc = dot_bf16_512_nc_o2(qh, (const uint16_t *)(kv_far + (far_a + j) * 1024u)) * kAttnScale;
        scores[nk_swa + j] = sc;
        if (sc > lmax) lmax = sc;
    }

    float lsum = 0.0f;
    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
        part->o[d] = 0.0f;
    }
    for (uint32_t j = 0u; j < nk_swa; ++j) {
        const float pk = ds_math::fast_exp(scores[j] - lmax);
        lsum += pk;
        axpy_bf16_512_nc_o2(part->o, pk, (const uint16_t *)(kv_swa + (swa_a + j) * 1024u));
    }
    for (uint32_t j = 0u; j < nk_far; ++j) {
        const float pk = ds_math::fast_exp(scores[nk_swa + j] - lmax);
        lsum += pk;
        axpy_bf16_512_nc_o2(part->o, pk, (const uint16_t *)(kv_far + (far_a + j) * 1024u));
    }
    part->lmax = lmax;
    part->lsum = lsum;
    part->valid = (nk > 0u) ? 1u : 0u;
    part->_pad = 0u;
    FENCE();
}

#elif DS_WORKER_RISC == DS_RISC_TRISC0

// ============================================================================
// Primitive 3 (TRISC0): Unpack BFP4_b staging tiles into SrcA (Phase A)
//   and optional BF16 X_ACT + expanded BFP8 weights for MVMUL (Phase B).
// ============================================================================
static void run_mxfp4_trisc0() {
    ensure_tensix_inited();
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
            TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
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

// ============================================================================
// Primitive 4 (TRISC0): Proven 5-RISC Lockstep BFP8 MVMUL (B=1, chunk_tiles=128 or 4)
//   Exact match to worker_nc_dec.cpp run_trisc0() for m_rows == 1.
// ============================================================================
static void run_bfp8_mvmul_trisc0() {
    ensure_tensix_inited();
    volatile DsWorkerMailbox &m = wmb();
    const volatile DsBfp8MvmulDesc &d = mm_desc();
    const uint32_t total = d.num_strips;
    const uint32_t k_tiles = d.k_tiles;
    const uint32_t chunk_tiles = d.chunk_tiles;
    const uint32_t x_base = d.x_l1_addr;
    const uint32_t w_base = d.w_ring_base;
    const uint32_t w_stride = d.w_ring_stride;
    const uint32_t w_mask = d.w_ring_mask;
    const bool preloaded = (d.preloaded_w != 0u);
    const bool row1 = (d.m_rows <= 1u);
    const uint32_t rg = (d.row_groups > 1u) ? d.row_groups : 1u;
    const uint32_t x_grp_b = d.x_grp_bytes;
    const uint32_t tile_bytes = (d.wfmt == 1u) ? 144u : 272u;
    const bool const_ct = (chunk_tiles == 4u) || (k_tiles <= chunk_tiles);

    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    tensix_instruction(TT_OP_SETADCXX(2u, row1 ? 63u : 511u, 0u));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    tensix_instruction(TT_OP_SEMINIT(15u, 2u, DS_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, DS_SEM_FILLED));
    if (rg == 1u) {
        set_base_pipelined(L1Base::Unpack1, x_base);
    }
    if (const_ct) {
        const uint32_t ct0 = (k_tiles < chunk_tiles) ? k_tiles : chunk_tiles;
        set_dma_reg((ct0 << 16) | 16u);
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
    }
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    m.sem_init_done = m.go;
    FENCE();

    for (uint32_t s = 0u; s < total; ++s) {
        if (!preloaded) {
            while (m.w_ready <= s) {
                FENCE();
            }
        }
        const uint32_t w_addr = preloaded ? (w_base + s * w_stride) : (w_base + (s & w_mask) * w_stride);

        for (uint32_t g = 0u; g < rg; ++g) {
            if (rg > 1u) {
                tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
                set_base_pipelined(L1Base::Unpack1, x_base + g * x_grp_b);
                TTI_NOP;
                TTI_NOP;
                TTI_NOP;
            }
            TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);

            if (const_ct) {
                for (uint32_t first_t = 0u; first_t < k_tiles; first_t += chunk_tiles) {
                    const uint32_t rem = k_tiles - first_t;
                    const uint32_t ct = (rem < chunk_tiles) ? rem : chunk_tiles;
                    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0));
                    set_base_pipelined(L1Base::Unpack0, w_addr + first_t * tile_bytes);
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);

                    for (uint32_t k = 0u; k < ct; k += 4u) {
                        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                        TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                        TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    }
                }
            } else {
                for (uint32_t first_t = 0u; first_t < k_tiles; first_t += chunk_tiles) {
                    const uint32_t rem = k_tiles - first_t;
                    const uint32_t ct = (rem < chunk_tiles) ? rem : chunk_tiles;
                    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
                    set_dma_reg((ct << 16) | 16u);
                    tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
                    set_base_pipelined(L1Base::Unpack0, w_addr + first_t * tile_bytes);
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);

                    for (uint32_t k = 0u; k < ct; k += 4u) {
                        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                        TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                        TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    }
                }
            }
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        if (!preloaded) {
            m.w_free = s + 1u;
            FENCE();
        }
    }
}

// ============================================================================
// Primitive 5 (TRISC0): Batched Double-Buffered Unpack (P x 16 BFP4_b -> SrcA)
// ============================================================================
static void run_mxfp4_expand_trisc0() {
    ensure_tensix_inited();
    volatile DsWorkerMailbox &m = wmb();
    const uint32_t num_pages = mx_desc().num_pages;

    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    tensix_instruction(TT_OP_SEMINIT(15u, 2u, DS_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, DS_SEM_FILLED));
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    m.sem_init_done = m.go;
    FENCE();

    for (uint32_t p = 0u; p < num_pages; ++p) {
        while (m.out_ready <= p) {
            FENCE();
        }
        const uint32_t slot = p & 1u;
        const uint32_t stg_base =
            DS_L1_MXFP4_RING_ADDR + DS_MXFP4_STAGE_BASE_OFF + slot * DS_MXFP4_STAGE_SLOT_STRIDE;

        for (uint32_t t = 0u; t < DS_MXFP4_TILES_PER_PAGE; ++t) {
            tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0));
            set_base_pipelined(L1Base::Unpack0, stg_base + t * DS_BFP4_STAGE_TILE_BYTES);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
        wait_tensix(WAIT_UNPACK0);
        m.out_free = p + 1u;
        FENCE();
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
static inline void sfpu_load_imm32(uint32_t reg, uint32_t bits) {
    tensix_instruction(TT_OP_SFPLOADI(reg, 8u, bits >> 16));
    tensix_instruction(TT_OP_SFPLOADI(reg, 10u, bits & 0xFFFFu));
}

static inline void mxfp4_sfpu_init_consts() {
    sfpu_load_imm32(0u, 0x00200000u); // 1 << 21
    TTI_SFPCONFIG(0u, 12u, 0u);       // LREG12 = MASK
    sfpu_load_imm32(0u, 3u);          // 3
    TTI_SFPCONFIG(0u, 13u, 0u);       // LREG13 = THREE
}

// Exact 20-inst/group MXFP4 SFPU fixup over 64 Dst rows (1024 FP32 elements) at Dst[db..db+63].
// Uses addr_mode=0 (zero increment) and explicit Dst row offsets so SETC16 addr_mods are untouched!
static inline void mxfp4_sfpu_fix_tile(uint32_t db) {
    constexpr uint32_t kInt32 = 4u;
    constexpr uint32_t kAndOfTwo = 1u;
    constexpr uint32_t kLow24 = 0u;
    constexpr uint32_t kAdd = 4u;
    constexpr uint32_t kMask = 12u;
    constexpr uint32_t kThree = 13u;
    constexpr uint32_t kZero = 9u;

    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t r = db + g * 8u;
        tensix_instruction(TT_OP_SFPLOAD(0u, kInt32, 0u, r + 0u));
        tensix_instruction(TT_OP_SFPLOAD(1u, kInt32, 0u, r + 2u));
        tensix_instruction(TT_OP_SFPLOAD(2u, kInt32, 0u, r + 4u));
        tensix_instruction(TT_OP_SFPLOAD(3u, kInt32, 0u, r + 6u));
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
        tensix_instruction(TT_OP_SFPSTORE(0u, kInt32, 0u, r + 0u));
        tensix_instruction(TT_OP_SFPSTORE(1u, kInt32, 0u, r + 2u));
        tensix_instruction(TT_OP_SFPSTORE(2u, kInt32, 0u, r + 4u));
        tensix_instruction(TT_OP_SFPSTORE(3u, kInt32, 0u, r + 6u));
    }
}

static void run_mxfp4_trisc1() {
    ensure_tensix_inited();
    volatile DsWorkerMailbox &m = wmb();
    const volatile DsMxfp4OpDesc &d = mx_desc();
    const uint32_t total_tiles = d.num_pages * d.tiles_per_page;

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    mxfp4_sfpu_init_consts();
    wait_tensix(WAIT_FPU | WAIT_SFPU);

    while (m.sem_init_done != m.go) {
        FENCE();
    }

    // Phase A: Expand each BFP4_b tile from SrcA -> Dst -> SFPU fixup -> signal packer
    uint32_t half = 0u;
    for (uint32_t t = 0u; t < total_tiles; ++t) {
        const uint32_t db = half ? 64u : 0u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, DS_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(DS_SEM_EMPTY));
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t r = 0u; r < 64u; r += 8u) {
            tensix_instruction(TT_OP_MOVA2D(0u, r, 0u, 2u, db + r));
        }
        TTI_CLEARDVALID(1u, 0u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        mxfp4_sfpu_fix_tile(db);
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

// ============================================================================
// Primitive 4 (TRISC1): Proven 5-RISC Lockstep BFP8 MVMUL (B=1, 2-phase HiFi)
//   Exact match to worker_nc_dec.cpp run_trisc1() for BFP8, m_rows == 1.
// ============================================================================
static void run_bfp8_mvmul_trisc1() {
    ensure_tensix_inited();
    volatile DsWorkerMailbox &m = wmb();
    const volatile DsBfp8MvmulDesc &d = mm_desc();
    const uint32_t rg = (d.row_groups > 1u) ? d.row_groups : 1u;
    const uint32_t total = d.num_strips * rg;
    const uint32_t quads = d.k_tiles >> 2;
    const bool row1 = (d.m_rows <= 1u);
    const bool lofi = (d.wfmt == 1u);
    const uint32_t bc = row1 ? 1u : 0u;
    const uint32_t n_ph = lofi ? 1u : 2u;
    const uint32_t rep_len = n_ph * 4u;
    const uint32_t lim = row1 ? 4u : 8u;

    tensix_instruction(TT_OP_SETC16(14u, row1 ? 0x0110u : 0x0810u));
    TTI_SETC16(30u, 0x0000u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    for (uint32_t h = 0u; h < 2u; ++h) {
        const uint32_t db = h ? 64u : 0u;
        tensix_instruction(TT_OP_REPLAY(h ? 8u : 0u, rep_len, 0u, 1u));
        for (uint32_t p = 0u; p < n_ph; ++p) {
            const uint32_t pb = db + p * 32u;
            const bool last = (p + 1u == n_ph);
            tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, pb + 0u));
            tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, pb + 8u));
            tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, pb + 16u));
            tensix_instruction(TT_OP_MVMUL(last ? 3u : 0u, bc, last ? 7u : 4u, pb + 24u));
        }
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);

    while (m.sem_init_done != m.go) {
        FENCE();
    }

    const uint32_t z_cnt = n_ph * 2u;
    uint32_t half = 0u;
    for (uint32_t pass = 0u; pass < total; ++pass) {
        const uint32_t db = half ? 64u : 0u;
        const uint32_t zb = half ? 4u : 0u;
        const uint32_t rep_slot = half ? 8u : 0u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, DS_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(DS_SEM_EMPTY));
        for (uint32_t z = 0u; z < z_cnt; ++z) {
            tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, zb + z));
        }
        for (uint32_t q = 0u; q < quads; ++q) {
            tensix_instruction(TT_OP_REPLAY(rep_slot, rep_len, 0u, 0u));
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        for (uint32_t eo = 0u; eo < lim; eo += 2u) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + eo));
            tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 8u + eo));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, db + 16u + eo));
            tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, db + 24u + eo));
            TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
            if (!lofi) {
                tensix_instruction(TT_OP_SFPLOAD(1u, 3u, 0u, db + 32u + eo));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, db + 40u + eo));
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFPADD(10u, 1u, 3u, 1u, 0u);
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, db + 48u + eo));
                tensix_instruction(TT_OP_SFPLOAD(3u, 3u, 0u, db + 56u + eo));
                TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
                TTI_SFPADD(10u, 1u, 2u, 1u, 0u);
                TTI_SFPADD(10u, 0u, 1u, 0u, 0u);
            } else {
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
            }
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + eo));
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(DS_SEM_FILLED));
        half ^= 1u;
    }
    TTI_SETC16(14u, 0x0000u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// Primitive 5 (TRISC1): Batched Expand (P x 16 4-Face BFP4_b -> MOVA2D + SFPU)
// ============================================================================
static void run_mxfp4_expand_trisc1() {
    ensure_tensix_inited();
    volatile DsWorkerMailbox &m = wmb();
    const uint32_t total_tiles = mx_desc().num_pages * DS_MXFP4_TILES_PER_PAGE;

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETC16(14u, 0x0000u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    mxfp4_sfpu_init_consts();
    wait_tensix(WAIT_FPU | WAIT_SFPU);

    while (m.sem_init_done != m.go) {
        FENCE();
    }

    uint32_t half = 0u;
    for (uint32_t t = 0u; t < total_tiles; ++t) {
        const uint32_t db = half ? 64u : 0u;
        const uint32_t zb = half ? 4u : 0u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, DS_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(DS_SEM_EMPTY));
        for (uint32_t z = 0u; z < 4u; ++z) {
            tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, zb + z));
        }
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        for (uint32_t r = 0u; r < 64u; r += 8u) {
            tensix_instruction(TT_OP_MOVA2D(0u, r, 0u, 2u, db + r));
        }
        TTI_CLEARDVALID(1u, 0u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        mxfp4_sfpu_fix_tile(db);
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(DS_SEM_FILLED));
        half ^= 1u;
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
    ensure_tensix_inited();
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

// ============================================================================
// Primitive 4 (TRISC2): Pack B=1 FP32 MVMUL outputs (16 floats = 64 B / strip)
// ============================================================================
static void run_bfp8_mvmul_trisc2() {
    ensure_tensix_inited();
    volatile DsWorkerMailbox &m = wmb();
    const volatile DsBfp8MvmulDesc &d = mm_desc();
    const uint32_t total = d.num_strips;
    const uint32_t rg = (d.row_groups > 1u) ? d.row_groups : 1u;
    const uint32_t out_base_all = d.out_ring_base;
    const uint32_t out_stride = d.out_ring_stride;
    const bool preloaded = (d.preloaded_w != 0u);
    const bool row1 = (d.m_rows <= 1u);
    const uint32_t g_stride = row1 ? 64u : 512u;

    while (m.sem_init_done != m.go) {
        FENCE();
    }

    uint32_t half = 0u;
    for (uint32_t s = 0u; s < total; ++s) {
        if (!preloaded) {
            while (s >= DS_OUT_RING_SLOTS && m.out_free <= (s - DS_OUT_RING_SLOTS)) {
                FENCE();
            }
        }
        const uint32_t out_base = preloaded ? (out_base_all + s * out_stride)
                                            : (out_base_all + (s & (DS_OUT_RING_SLOTS - 1u)) * out_stride);
        for (uint32_t g = 0u; g < rg; ++g) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, DS_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(DS_SEM_FILLED));
            tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
            set_base_pipelined(L1Base::Pack, out_base + g * g_stride);
            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, half ? 64u : 0u));
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            if (row1) {
                TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
            } else {
                TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
                TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
            }
            tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_PACK));
            tensix_instruction(TT_OP_SEMPOST(DS_SEM_EMPTY));
            half ^= 1u;
        }
        if (!preloaded) {
            wait_tensix(WAIT_PACK);
            m.out_ready = s + 1u;
            FENCE();
        }
    }
    wait_tensix(WAIT_PACK);
}

// ============================================================================
// Primitive 5 (TRISC2): Batched Pack (P x 16 4-Face FP32 Dst -> BFP8_b 1,088 B)
//   layout_mode == 0: K-contiguous per strip (Strip 0: 0..8P-1, Strip 1: 8P..16P-1)
//   layout_mode == 1/2: sequential page-major (p*16 + t)
// ============================================================================
static void run_mxfp4_expand_trisc2() {
    ensure_tensix_inited();
    volatile DsWorkerMailbox &m = wmb();
    const volatile DsMxfp4OpDesc &d = mx_desc();
    const uint32_t num_pages = d.num_pages;
    const uint32_t layout_mode = d.layout_mode;
    const uint32_t exp_base = DS_L1_MXFP4_EXP_ADDR;

    while (m.sem_init_done != m.go) {
        FENCE();
    }

    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    wrcfg_reg(70u, 0x061u);     // In = FP32, Out = BFP8_b (hardware RNE)
    wrcfg_reg(71u, 0u);         // acc = off
    wrcfg_reg(12u, 64u << 16);
    wrcfg_reg(68u, 4u << 16);   // exp_section_size = 4 faces x 16 B = 64 B

    uint32_t half = 0u;
    for (uint32_t p = 0u; p < num_pages; ++p) {
        for (uint32_t t = 0u; t < DS_MXFP4_TILES_PER_PAGE; ++t) {
            const uint32_t dst_idx = (layout_mode == 0u)
                                         ? ((t < 8u) ? (p * 8u + t) : (num_pages * 8u + p * 8u + (t - 8u)))
                                         : (p * DS_MXFP4_TILES_PER_PAGE + t);
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, DS_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(DS_SEM_FILLED));
            tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
            set_base_pipelined(L1Base::Pack, exp_base + dst_idx * DS_BFP8_TILE_BYTES);
            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, half ? 64u : 0u));
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            for (uint32_t b = 1u; b < 16u; ++b) {
                TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
            }
            TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
            tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_PACK));
            tensix_instruction(TT_OP_SEMPOST(DS_SEM_EMPTY));
            half ^= 1u;
        }
    }

    // Restore default FP32 pack format & clear exp_section_size
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    wrcfg_reg(68u, 0u);
    wrcfg_reg(70u, 0x001u);
    wait_tensix(WAIT_PACK);
}

#endif

} // namespace

extern "C" [[gnu::optimize("Os")]] void worker_5r_main() {
    disable_dcache_and_sg();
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
        } else if (m.cmd == DS_WCMD_BFP8_MVMUL) {
#if DS_WORKER_RISC == DS_RISC_TRISC0
            run_bfp8_mvmul_trisc0();
#elif DS_WORKER_RISC == DS_RISC_TRISC1
            run_bfp8_mvmul_trisc1();
#elif DS_WORKER_RISC == DS_RISC_TRISC2
            run_bfp8_mvmul_trisc2();
#endif
        } else if (m.cmd == DS_WCMD_MXFP4_EXPAND) {
#if DS_WORKER_RISC == DS_RISC_NCRISC
            run_mxfp4_expand_ncrisc();
#elif DS_WORKER_RISC == DS_RISC_TRISC0
            run_mxfp4_expand_trisc0();
#elif DS_WORKER_RISC == DS_RISC_TRISC1
            run_mxfp4_expand_trisc1();
#elif DS_WORKER_RISC == DS_RISC_TRISC2
            run_mxfp4_expand_trisc2();
#endif
        } else if (m.cmd == DS_WCMD_ATTN_HALF) {
#if DS_WORKER_RISC == DS_RISC_NCRISC
            run_attn_half_ncrisc();
#endif
        }
        FENCE();
        m.done[DS_WORKER_RISC] = go;
        FENCE();
    }
}
