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

static inline volatile DsHcDotHalfDesc &hc_dot_half_desc() {
    return *(volatile DsHcDotHalfDesc *)DS_L1_HC4_DESC_ADDR;
}

static inline volatile DsHcPostHalfDesc &hc_post_half_desc() {
    return *(volatile DsHcPostHalfDesc *)DS_L1_HC4_DESC_ADDR;
}

static inline volatile DsMxHalfDesc &mx_half_desc() {
    return *(volatile DsMxHalfDesc *)DS_L1_HC4_DESC_ADDR;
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
// Primitive 5 (NCRISC): Stage-7A2 Zero-NCRISC MXFP4 Expand
//   Pages in GDDR6 are already pre-staged at upload time as 16 x 576 B = 9,216 B
//   ready-to-unpack BFP4_b tiles (layout_mode != 1 for pages 0..519, == 1 for 520..539).
//   BRISC DMAs directly into DS_L1_MXFP4_RING_ADDR + slot * DS_MXFP4_RAW_SLOT_STRIDE
//   and hands off directly to TRISC0 via m.w_ready / m.w_free.
// ============================================================================
static inline void run_mxfp4_expand_ncrisc() {}

// ============================================================================
// Primitive 15 (NCRISC): Stage-28 4-RISC Symmetric Dual-Port (4+4+4+4) K-NF2 Expand
//   BRISC [0..4) + NCRISC [4..8) (L1 Port #2) + TRISC1 [8..12) + TRISC2 [12..16) (L1 Port #3)
//   expand each 5,120 B page into 16 x 576 B BFP4_b tiles via MEM_LOCAL_BASE Dual-LUT + ds_store128_l1.
// ============================================================================
[[gnu::noinline, gnu::optimize("O2,no-tree-loop-distribute-patterns")]] static void run_nf2_expand_ncrisc() {
    volatile DsWorkerMailbox &m = wmb();
    const uint32_t num_pages = mx_desc().num_pages;

    for (uint32_t p = 0u; p < num_pages; ++p) {
        while (m.out_ready <= p) {
            FENCE();
        }
        const uint32_t slot = p & 1u;
        const uint32_t raw_base = DS_L1_MXFP4_RING_ADDR + slot * DS_MXFP4_RAW_SLOT_STRIDE;
        const uint32_t stg_base = DS_L1_MXFP4_RING_ADDR + DS_MXFP4_STAGE_BASE_OFF + slot * DS_MXFP4_STAGE_SLOT_STRIDE;

        ds_nf2_expand_tiles_fast(raw_base, stg_base, 4u, 8u);
        m.out_free = p + 1u;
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

// ============================================================================
// Primitive 7 (NCRISC): Stage-10C Dual-RISC Sinkhorn fn Dot Second Half
//   Bit-identical to BRISC dot_fn_slice_o2 / dot_fn_slice_multi_o2!
// ============================================================================
[[gnu::noinline, gnu::optimize("O2")]] static float dot_fn_slice_sq_nc_o2(const float *fn_s, const uint16_t *x_slice,
                                                                          float &sq_out) {
    const auto *x32 = (const uint32_t *)x_slice;
    constexpr uint32_t kHiMask = 0xFFFF0000u;
    float d0 = 0.0f;
    float d1 = 0.0f;
    float d2 = 0.0f;
    float d3 = 0.0f;
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    for (uint32_t i = 0u; i < 4096u; i += 4u) {
        const uint32_t p0 = x32[(i >> 1) + 0u];
        const uint32_t p1 = x32[(i >> 1) + 1u];
        const float x0 = ds_math::u2f(p0 << 16);
        const float x1 = ds_math::u2f(p0 & kHiMask);
        const float x2 = ds_math::u2f(p1 << 16);
        const float x3 = ds_math::u2f(p1 & kHiMask);
        d0 += fn_s[i + 0u] * x0;
        d1 += fn_s[i + 1u] * x1;
        d2 += fn_s[i + 2u] * x2;
        d3 += fn_s[i + 3u] * x3;
        s0 += x0 * x0;
        s1 += x1 * x1;
        s2 += x2 * x2;
        s3 += x3 * x3;
    }
    sq_out = (s0 + s1) + (s2 + s3);
    return (d0 + d1) + (d2 + d3);
}

[[gnu::noinline, gnu::optimize("O2,no-tree-loop-distribute-patterns")]] static void dot_fn_slice_multi_nc_o2(const float *fn_s, uint32_t x_base_addr,
                                                                            uint32_t row_stride_bytes, uint32_t part,
                                                                            uint32_t n_rows, float *dots_out,
                                                                            float *sqs_out, bool do_sq) {
    if (do_sq) {
        for (uint32_t b = 0u; b < n_rows; ++b) {
            const auto *xb = (const uint16_t *)(x_base_addr + b * row_stride_bytes) + part * 4096u;
            float sq = 0.0f;
            dots_out[b] = dot_fn_slice_sq_nc_o2(fn_s, xb, sq);
            sqs_out[b] = sq;
        }
        return;
    }
    constexpr uint32_t kHiMask = 0xFFFF0000u;
    for (uint32_t b0 = 0u; b0 < n_rows; b0 += 6u) {
        const uint32_t nb = ((n_rows - b0) > 6u) ? 6u : (n_rows - b0);
        const uint32_t base = x_base_addr + b0 * row_stride_bytes;
        const uint32_t *x0 = (const uint32_t *)((const uint16_t *)(base + 0u * row_stride_bytes) + part * 4096u);
        const uint32_t *x1 =
            (nb > 1u) ? (const uint32_t *)((const uint16_t *)(base + 1u * row_stride_bytes) + part * 4096u) : x0;
        const uint32_t *x2 =
            (nb > 2u) ? (const uint32_t *)((const uint16_t *)(base + 2u * row_stride_bytes) + part * 4096u) : x0;
        const uint32_t *x3 =
            (nb > 3u) ? (const uint32_t *)((const uint16_t *)(base + 3u * row_stride_bytes) + part * 4096u) : x0;
        const uint32_t *x4 =
            (nb > 4u) ? (const uint32_t *)((const uint16_t *)(base + 4u * row_stride_bytes) + part * 4096u) : x0;
        const uint32_t *x5 =
            (nb > 5u) ? (const uint32_t *)((const uint16_t *)(base + 5u * row_stride_bytes) + part * 4096u) : x0;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f;
        for (uint32_t i = 0u; i < 4096u; i += 2u) {
            const uint32_t j = i >> 1;
            const float f0 = fn_s[i + 0u];
            const float f1 = fn_s[i + 1u];
            const uint32_t p0 = x0[j];
            const uint32_t p1 = x1[j];
            const uint32_t p2 = x2[j];
            const uint32_t p3 = x3[j];
            const uint32_t p4 = x4[j];
            const uint32_t p5 = x5[j];
            d0 += f0 * ds_math::u2f(p0 << 16) + f1 * ds_math::u2f(p0 & kHiMask);
            d1 += f0 * ds_math::u2f(p1 << 16) + f1 * ds_math::u2f(p1 & kHiMask);
            d2 += f0 * ds_math::u2f(p2 << 16) + f1 * ds_math::u2f(p2 & kHiMask);
            d3 += f0 * ds_math::u2f(p3 << 16) + f1 * ds_math::u2f(p3 & kHiMask);
            d4 += f0 * ds_math::u2f(p4 << 16) + f1 * ds_math::u2f(p4 & kHiMask);
            d5 += f0 * ds_math::u2f(p5 << 16) + f1 * ds_math::u2f(p5 & kHiMask);
        }
        const float res[6] = {d0, d1, d2, d3, d4, d5};
        for (uint32_t b = 0u; b < nb; ++b) {
            dots_out[b0 + b] = res[b];
            sqs_out[b0 + b] = 0.0f;
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_hc_dot_half_ncrisc() {
    const volatile DsHcDotHalfDesc &hd = hc_dot_half_desc();
    dot_fn_slice_multi_nc_o2((const float *)hd.fn_l1_addr, hd.x_base_addr, hd.row_stride_bytes, hd.part, hd.n_rows,
                             (float *)hd.dots_out_l1_addr, (float *)hd.sqs_out_l1_addr, hd.do_sq != 0u);
    FENCE();
}

// ============================================================================
// Primitive 8 (NCRISC): Stage-10C Dual-RISC Sinkhorn hc_post Second Half
//   Bit-identical to BRISC hc_post_row_o2!
// ============================================================================
[[gnu::noinline, gnu::optimize("O2")]] static void hc_post_row_nc_o2(
    const uint16_t *s0, const uint16_t *s1, const uint16_t *s2, const uint16_t *s3, const float *y_base,
    uint32_t y_row_b, uint32_t y_m_rows, uint32_t y_d0, uint32_t y_row_stride_floats, uint32_t row_idx,
    uint32_t hc_elems, bool y_strip_major, const float *params_20, uint16_t *o0, uint16_t *o1, uint16_t *o2,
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
    const float p0 = params_20[0], p1 = params_20[1], p2 = params_20[2], p3 = params_20[3];
    const float *cb = params_20 + 4u;
    const float c00 = cb[0], c04 = cb[4], c08 = cb[8], c12 = cb[12];
    const float c01 = cb[1], c05 = cb[5], c09 = cb[9], c13 = cb[13];
    const float c02 = cb[2], c06 = cb[6], c10 = cb[10], c14 = cb[14];
    const float c03 = cb[3], c07 = cb[7], c11 = cb[11], c15 = cb[15];
    const uint32_t n_strips = hc_elems >> 4;
    const uint32_t s_base = y_d0 >> 4;
    for (uint32_t st = 0u; st < n_strips; ++st) {
        const float *y_st = y_strip_major ? (y_base + ((s_base + st) * y_m_rows + y_row_b) * 16u)
                                          : (y_base + row_idx * y_row_stride_floats + y_d0 + st * 16u);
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

[[gnu::noinline, gnu::optimize("Os")]] static void run_hc_post_half_ncrisc() {
    const volatile DsHcPostHalfDesc &pd = hc_post_half_desc();
    const uint32_t s_base = pd.s_base_addr;
    const uint32_t s_rstr = pd.s_row_stride;
    const uint32_t s_sstr = pd.s_stream_stride;
    const uint32_t o_base = pd.out_base_addr;
    const uint32_t o_rstr = pd.out_row_stride;
    const uint32_t o_sstr = pd.out_stream_stride;
    const auto *y_base = (const float *)pd.y_base_addr;
    const uint32_t y_b0 = pd.y_row_b_start;
    const uint32_t y_mr = pd.y_m_rows;
    const uint32_t y_d0 = pd.y_d0;
    const uint32_t y_rstr = pd.y_row_stride_floats;
    const uint32_t hc_elems = pd.hc_elems;
    const bool y_sm = (pd.y_strip_major != 0u);
    const uint32_t n_rows = pd.n_rows;
    const auto *params = (const float *)pd.params_l1_addr;
    for (uint32_t i = 0u; i < n_rows; ++i) {
        const uint32_t sr = s_base + i * s_rstr;
        const uint32_t orow = o_base + i * o_rstr;
        hc_post_row_nc_o2((const uint16_t *)(sr + 0u * s_sstr), (const uint16_t *)(sr + 1u * s_sstr),
                          (const uint16_t *)(sr + 2u * s_sstr), (const uint16_t *)(sr + 3u * s_sstr), y_base,
                          y_b0 + i, y_mr, y_d0, y_rstr, i, hc_elems, y_sm, params + i * 20u,
                          (uint16_t *)(orow + 0u * o_sstr), (uint16_t *)(orow + 1u * o_sstr),
                          (uint16_t *)(orow + 2u * o_sstr), (uint16_t *)(orow + 3u * o_sstr));
    }
    FENCE();
}

// ============================================================================
// Primitive 9-11 (NCRISC): Stage-18B Dual-RISC Prefill MXFP4 Scalar Helpers
//   9  = DS_WCMD_MX_SWIGLU_HALF  (bit-exact second half of pf32_mxfp4_swiglu_active_o2)
//   10 = DS_WCMD_MX_TILE_HALF    (bit-exact second half of B8 K-tile packing)
//   11 = DS_WCMD_MX_PACK_W2_HALF (bit-exact second half of pf32_pack_w2_active[_add]_o2)
// ============================================================================
[[gnu::noinline, gnu::optimize("O2,no-tree-loop-distribute-patterns")]] static void run_mx_swiglu_half_ncrisc() {
    const volatile DsMxHalfDesc &d = mx_half_desc();
    auto *h_stg = (uint16_t *)d.ptr0;
    const auto *s1_out = (const float *)d.ptr1;
    const auto *s3_out = (const float *)d.ptr2;
    const auto *act_w = (const float *)d.ptr3;
    const uint32_t n_act = d.arg0;
    const uint32_t rg_stride_f32 = d.arg1;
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
    FENCE();
}

[[gnu::noinline, gnu::optimize("O2,no-tree-loop-distribute-patterns")]] static void run_mx_tile_half_ncrisc() {
    const volatile DsMxHalfDesc &d = mx_half_desc();
    const auto *src_base = (const uint16_t *)d.ptr0;
    const uint32_t dst_base = d.ptr1;
    const uint32_t row_stride_bf16 = d.ptr2;
    const uint32_t dst_grp_stride = d.ptr3;
    const uint32_t sub_rows = d.arg0;
    const uint32_t kt_beg = d.arg1;
    const uint32_t kt_end = d.arg2;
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

[[gnu::noinline, gnu::optimize("O2,no-tree-loop-distribute-patterns")]] static void run_mx_pack_w2_half_ncrisc() {
    const volatile DsMxHalfDesc &d = mx_half_desc();
    auto *dst = (float *)d.ptr0;
    const auto *out_ring = (const float *)d.ptr1;
    const bool add_mode = (d.ptr2 != 0u);
    const uint32_t n_act = d.arg0;
    const uint32_t rg_stride_f32 = d.arg1;
    if (add_mode) {
        for (uint32_t n = 0u; n < n_act; ++n) {
            float *row_d = dst + n * 256u;
            for (uint32_t st = 0u; st < 16u; ++st) {
                const float *src = out_ring + st * rg_stride_f32 + n * 16u;
                float *dp = row_d + st * 16u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    dp[j] += src[j];
                }
            }
        }
    } else {
        for (uint32_t n = 0u; n < n_act; ++n) {
            float *row_d = dst + n * 256u;
            for (uint32_t st = 0u; st < 16u; ++st) {
                const float *src = out_ring + st * rg_stride_f32 + n * 16u;
                float *dp = row_d + st * 16u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    dp[j] = src[j];
                }
            }
        }
    }
    FENCE();
}

// ============================================================================
// Primitive 12-14 (NCRISC): Stage-19C Dual-RISC Prefill hc Scalar Helpers
//   12 = DS_WCMD_HC_PACK_SUB8 (hc_pack_sub8_o2 in parallel with BRISC hc_tile_x_part_o2)
//   13 = DS_WCMD_HC_PRE_HALF  (bit-exact 64+64 hc_pre_row_o2 + 80B packet pack for [mid, cm))
//   14 = DS_WCMD_HC_NORM_HALF (bit-exact RMSNorm BF16 pack for [mid, cm))
// ============================================================================
[[gnu::noinline, gnu::optimize("O2,no-tree-loop-distribute-patterns")]] static void run_hc_pack_sub8_ncrisc() {
    const volatile DsMxHalfDesc &d = mx_half_desc();
    const uint32_t x_raw_addr = d.ptr0;
    const uint32_t dst_sub_base = d.ptr1;
    const uint32_t cm = d.arg0;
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

[[gnu::noinline, gnu::optimize("O2")]] static float hc_pre_row_nc_o2(const uint16_t *s0, const uint16_t *s1,
                                                                     const uint16_t *s2, const uint16_t *s3,
                                                                     float p0, float p1, float p2, float p3,
                                                                     float *tmp_f32, uint32_t n,
                                                                     float &sq_flat_out) {
    const auto *w0 = (const uint32_t *)s0;
    const auto *w1 = (const uint32_t *)s1;
    const auto *w2 = (const uint32_t *)s2;
    const auto *w3 = (const uint32_t *)s3;
    constexpr uint32_t kHiMask = 0xFFFF0000u;
    float sq = 0.0f;
    float sq_flat = 0.0f;
    for (uint32_t i = 0u; i < n; i += 2u) {
        const uint32_t j = i >> 1;
        const uint32_t q0 = w0[j], q1 = w1[j], q2 = w2[j], q3 = w3[j];
        const float a0 = ds_math::u2f(q0 << 16), b0 = ds_math::u2f(q0 & kHiMask);
        const float a1 = ds_math::u2f(q1 << 16), b1 = ds_math::u2f(q1 & kHiMask);
        const float a2 = ds_math::u2f(q2 << 16), b2 = ds_math::u2f(q2 & kHiMask);
        const float a3 = ds_math::u2f(q3 << 16), b3 = ds_math::u2f(q3 & kHiMask);
        sq_flat += ((a0 * a0 + a1 * a1) + (a2 * a2 + a3 * a3)) + ((b0 * b0 + b1 * b1) + (b2 * b2 + b3 * b3));
        const float va = p0 * a0 + p1 * a1 + p2 * a2 + p3 * a3;
        const float vb = p0 * b0 + p1 * b1 + p2 * b2 + p3 * b3;
        const float ra = ds_math::bf16_to_f32(ds_math::f32_to_bf16(va));
        const float rb = ds_math::bf16_to_f32(ds_math::f32_to_bf16(vb));
        tmp_f32[i + 0u] = ra;
        tmp_f32[i + 1u] = rb;
        sq += ra * ra + rb * rb;
    }
    sq_flat_out = sq_flat;
    return sq;
}

[[gnu::noinline, gnu::optimize("O2,no-tree-loop-distribute-patterns")]] static void run_hc_pre_half_ncrisc() {
    const volatile DsMxHalfDesc &d = mx_half_desc();
    const uint32_t pre_streams_base = d.ptr0;
    const auto *pre_in_f = (const float *)d.ptr1;
    const uint32_t tmp_f32_base = d.ptr2;
    const uint32_t send_base = d.ptr3;
    const auto *mm_out_u = (const uint32_t *)d.arg0;
    const uint32_t b_start = d.arg1;
    const uint32_t b_end = d.arg2;
    for (uint32_t b = b_start; b < b_end; ++b) {
        const auto *s0 = (const uint16_t *)(pre_streams_base + 0u * 8192u + b * 256u);
        const auto *s1 = (const uint16_t *)(pre_streams_base + 1u * 8192u + b * 256u);
        const auto *s2 = (const uint16_t *)(pre_streams_base + 2u * 8192u + b * 256u);
        const auto *s3 = (const uint16_t *)(pre_streams_base + 3u * 8192u + b * 256u);
        auto *tmp_f32 = (float *)(tmp_f32_base + b * 512u);
        float sq_flat_lo = 0.0f, sq_flat_hi = 0.0f;
        const float p0 = pre_in_f[b * 4u + 0u], p1 = pre_in_f[b * 4u + 1u];
        const float p2 = pre_in_f[b * 4u + 2u], p3 = pre_in_f[b * 4u + 3u];
        const float hc_sq_lo = hc_pre_row_nc_o2(s0, s1, s2, s3, p0, p1, p2, p3, tmp_f32, 64u, sq_flat_lo);
        const float hc_sq_hi =
            hc_pre_row_nc_o2(s0 + 64u, s1 + 64u, s2 + 64u, s3 + 64u, p0, p1, p2, p3, tmp_f32 + 64u, 64u, sq_flat_hi);
        auto *pkt = (uint32_t *)(send_base + b * 80u);
        for (uint32_t j = 0u; j < 16u; ++j) {
            pkt[j] = mm_out_u[b * 16u + j];
        }
        pkt[16] = ds_math::f2u(hc_sq_lo);
        pkt[17] = ds_math::f2u(sq_flat_lo);
        pkt[18] = ds_math::f2u(hc_sq_hi);
        pkt[19] = ds_math::f2u(sq_flat_hi);
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("O2,no-tree-loop-distribute-patterns")]] static void run_hc_norm_half_ncrisc() {
    const volatile DsMxHalfDesc &d = mx_half_desc();
    const uint32_t tmp_f32_base = d.ptr0;
    const auto *nw = (const float *)d.ptr1;
    const auto *inv_ro = (const uint32_t *)d.ptr2;
    const uint32_t out_stg_base = d.ptr3;
    const uint32_t b_start = d.arg0;
    const uint32_t b_end = d.arg1;
    for (uint32_t b = b_start; b < b_end; ++b) {
        const float inv_rms = ds_math::u2f(inv_ro[b]);
        const auto *tmp_f32 = (const float *)(tmp_f32_base + b * 512u);
        auto *out_32 = (uint32_t *)(out_stg_base + b * 256u);
        for (uint32_t i = 0u; i < 128u; i += 2u) {
            const uint32_t a = ds_math::f32_to_bf16(tmp_f32[i + 0u] * inv_rms * nw[i + 0u]);
            const uint32_t c = ds_math::f32_to_bf16(tmp_f32[i + 1u] * inv_rms * nw[i + 1u]);
            out_32[i >> 1] = a | (c << 16);
        }
    }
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
    const uint32_t tile_bytes = (d.wfmt == 1u) ? 144u : ((d.wfmt >= 2u) ? 512u : 272u);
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
// Primitive 5 & 15 (TRISC0): Batched Double-Buffered Unpack (P x 16 BFP4_b -> SrcA)
// ============================================================================
static void run_mxfp4_expand_trisc0_ring(uint32_t ring_base) {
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
        while (m.w_ready <= p) {
            FENCE();
        }
        const uint32_t slot = p & 1u;
        const uint32_t stg_base = ring_base + slot * DS_MXFP4_RAW_SLOT_STRIDE;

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
        m.w_free = p + 1u;
        FENCE();
    }
}

static void run_mxfp4_expand_trisc0() {
    run_mxfp4_expand_trisc0_ring(DS_L1_MXFP4_RING_ADDR);
}

static void run_nf2_expand_trisc0() {
    run_mxfp4_expand_trisc0_ring(DS_L1_MXFP4_RING_ADDR + DS_MXFP4_STAGE_BASE_OFF);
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
// Primitive 5 (TRISC1): Stage-7A2 Fast REPLAY Expand (P x 16 BFP4_b -> MOVA2D + SFPU)
//   - Zero ZEROACC (MOVA2D overwrites all 64 Dst rows).
//   - REPLAY(0, 21): 20-inst SFPU fixup (r=0,2,4,6 via rwc_d) + INCRWC(dst+=8).
//   - REPLAY(21, 8): 8-inst MOVA2D(src=r, dst=r via rwc_d) for r=0..56 step 8.
//   - After 8x REPLAY(0, 21) on half=0, rwc_d is ALREADY 64 for half=1!
// ============================================================================
static void run_mxfp4_expand_trisc1() {
    ensure_tensix_inited();
    volatile DsWorkerMailbox &m = wmb();
    const uint32_t total_tiles = mx_desc().num_pages * DS_MXFP4_TILES_PER_PAGE;

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETC16(14u, 0x0000u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    mxfp4_sfpu_init_consts();

    // Record 21-inst SFPU fixup + INCRWC(dst+=8) into REPLAY slots 0..20 ONCE:
    constexpr uint32_t kInt32 = 4u;
    constexpr uint32_t kAndOfTwo = 1u;
    constexpr uint32_t kLow24 = 0u;
    constexpr uint32_t kAdd = 4u;
    constexpr uint32_t kMask = 12u;
    constexpr uint32_t kThree = 13u;
    constexpr uint32_t kZero = 9u;
    TTI_REPLAY(0u, 21u, 0u, 1u);
    TTI_SFPLOAD(0u, kInt32, 0u, 0u);
    TTI_SFPLOAD(1u, kInt32, 0u, 2u);
    TTI_SFPLOAD(2u, kInt32, 0u, 4u);
    TTI_SFPLOAD(3u, kInt32, 0u, 6u);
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
    TTI_SFPSTORE(0u, kInt32, 0u, 0u);
    TTI_SFPSTORE(1u, kInt32, 0u, 2u);
    TTI_SFPSTORE(2u, kInt32, 0u, 4u);
    TTI_SFPSTORE(3u, kInt32, 0u, 6u);
    TTI_INCRWC(0u, 8u, 0u, 0u);

    // Record 8-inst MOVA2D (64 rows, Dst = rwc_d + r) into REPLAY slots 21..28 ONCE:
    TTI_REPLAY(21u, 8u, 0u, 1u);
    TTI_MOVA2D(0u, 0u, 0u, 2u, 0u);
    TTI_MOVA2D(0u, 8u, 0u, 2u, 8u);
    TTI_MOVA2D(0u, 16u, 0u, 2u, 16u);
    TTI_MOVA2D(0u, 24u, 0u, 2u, 24u);
    TTI_MOVA2D(0u, 32u, 0u, 2u, 32u);
    TTI_MOVA2D(0u, 40u, 0u, 2u, 40u);
    TTI_MOVA2D(0u, 48u, 0u, 2u, 48u);
    TTI_MOVA2D(0u, 56u, 0u, 2u, 56u);

    wait_tensix(WAIT_FPU | WAIT_SFPU);

    while (m.sem_init_done != m.go) {
        FENCE();
    }

    uint32_t half = 0u;
    for (uint32_t t = 0u; t < total_tiles; ++t) {
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, DS_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(DS_SEM_EMPTY));
        if (half == 0u) {
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        }
        TTI_REPLAY(21u, 8u, 0u, 0u);
        TTI_CLEARDVALID(1u, 0u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        TTI_REPLAY(0u, 21u, 0u, 0u);
        TTI_REPLAY(0u, 21u, 0u, 0u);
        TTI_REPLAY(0u, 21u, 0u, 0u);
        TTI_REPLAY(0u, 21u, 0u, 0u);
        TTI_REPLAY(0u, 21u, 0u, 0u);
        TTI_REPLAY(0u, 21u, 0u, 0u);
        TTI_REPLAY(0u, 21u, 0u, 0u);
        TTI_REPLAY(0u, 21u, 0u, 0u);
        TTI_STALLWAIT(STALL_MATH | STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(DS_SEM_FILLED));
        half ^= 1u;
    }
    TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// ============================================================================
// Primitive 15 (TRISC1): Stage-25 Zero-SFPU K-NF2 Expand (P x 16 BFP4_b -> MOVA2D only)
//   K-NF2 nibbles {-4, -1, +1, +4} are exact BFP4_b values, so zero SFPU fixup is needed!
//   - REPLAY(0, 8): 8x INCRWC(dst+=8) to advance rwc_d = 64 for half=1.
//   - REPLAY(21, 8): 8x MOVA2D(src=r, dst=r via rwc_d) for r=0..56 step 8.
// ============================================================================
static void run_nf2_expand_trisc1() {
    ensure_tensix_inited();
    volatile DsWorkerMailbox &m = wmb();
    const uint32_t num_pages = mx_desc().num_pages;

    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETC16(14u, 0x0000u);

    TTI_REPLAY(0u, 8u, 0u, 1u);
    TTI_INCRWC(0u, 8u, 0u, 0u);
    TTI_INCRWC(0u, 8u, 0u, 0u);
    TTI_INCRWC(0u, 8u, 0u, 0u);
    TTI_INCRWC(0u, 8u, 0u, 0u);
    TTI_INCRWC(0u, 8u, 0u, 0u);
    TTI_INCRWC(0u, 8u, 0u, 0u);
    TTI_INCRWC(0u, 8u, 0u, 0u);
    TTI_INCRWC(0u, 8u, 0u, 0u);

    TTI_REPLAY(21u, 8u, 0u, 1u);
    TTI_MOVA2D(0u, 0u, 0u, 2u, 0u);
    TTI_MOVA2D(0u, 8u, 0u, 2u, 8u);
    TTI_MOVA2D(0u, 16u, 0u, 2u, 16u);
    TTI_MOVA2D(0u, 24u, 0u, 2u, 24u);
    TTI_MOVA2D(0u, 32u, 0u, 2u, 32u);
    TTI_MOVA2D(0u, 40u, 0u, 2u, 40u);
    TTI_MOVA2D(0u, 48u, 0u, 2u, 48u);
    TTI_MOVA2D(0u, 56u, 0u, 2u, 56u);

    wait_tensix(WAIT_FPU | WAIT_SFPU);

    while (m.sem_init_done != m.go) {
        FENCE();
    }

    uint32_t half = 0u;
    for (uint32_t p = 0u; p < num_pages; ++p) {
        // Stage-28: Expand tiles [8..12) on dedicated L1 Port #3 in parallel with BRISC/NCRISC/TRISC2!
        while (m.out_ready <= p) {
            FENCE();
        }
        const uint32_t slot = p & 1u;
        const uint32_t raw_base = DS_L1_MXFP4_RING_ADDR + slot * DS_MXFP4_RAW_SLOT_STRIDE;
        const uint32_t stg_base =
            DS_L1_MXFP4_RING_ADDR + DS_MXFP4_STAGE_BASE_OFF + slot * DS_MXFP4_STAGE_SLOT_STRIDE;
        ds_nf2_expand_tiles_fast(raw_base, stg_base, 8u, 12u);
        m.arg3 = p + 1u;
        FENCE();

        for (uint32_t t = 0u; t < DS_MXFP4_TILES_PER_PAGE; ++t) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, DS_SEM_EMPTY, 1u));
            tensix_instruction(TT_OP_SEMGET(DS_SEM_EMPTY));
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
            if (half != 0u) {
                TTI_REPLAY(0u, 8u, 0u, 0u);
            }
            TTI_REPLAY(21u, 8u, 0u, 0u);
            TTI_CLEARDVALID(1u, 0u);
            TTI_STALLWAIT(STALL_MATH | STALL_SYNC, WAIT_FPU);
            tensix_instruction(TT_OP_SEMPOST(DS_SEM_FILLED));
            half ^= 1u;
        }
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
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
    const uint32_t exp_base = d.exp_out_l1;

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

// ============================================================================
// Primitive 15 (TRISC2): Stage-28 4-RISC K-NF2 Expand [12..16) + Batched BFP8_b Pack
//   Expands tiles [12..16) on L1 Port #3 in parallel with BRISC [0..4), NCRISC [4..8),
//   and TRISC1 [8..12), publishes m.arg2 = p + 1, then packs all 16 FP32 Dst tiles -> BFP8_b.
// ============================================================================
static void run_nf2_expand_trisc2() {
    ensure_tensix_inited();
    volatile DsWorkerMailbox &m = wmb();
    const volatile DsMxfp4OpDesc &d = mx_desc();
    const uint32_t num_pages = d.num_pages;
    const uint32_t layout_mode = d.layout_mode;
    const uint32_t exp_base = d.exp_out_l1;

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
        while (m.out_ready <= p) {
            FENCE();
        }
        const uint32_t slot = p & 1u;
        const uint32_t raw_base = DS_L1_MXFP4_RING_ADDR + slot * DS_MXFP4_RAW_SLOT_STRIDE;
        const uint32_t stg_base =
            DS_L1_MXFP4_RING_ADDR + DS_MXFP4_STAGE_BASE_OFF + slot * DS_MXFP4_STAGE_SLOT_STRIDE;
        ds_nf2_expand_tiles_fast(raw_base, stg_base, 12u, DS_MXFP4_TILES_PER_PAGE);
        m.arg2 = p + 1u;
        FENCE();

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
#if DS_WORKER_RISC == DS_RISC_NCRISC || DS_WORKER_RISC == DS_RISC_TRISC1 || DS_WORKER_RISC == DS_RISC_TRISC2
    ds_nf2_init_local_lut();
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
        } else if (m.cmd == DS_WCMD_HC_DOT_HALF) {
#if DS_WORKER_RISC == DS_RISC_NCRISC
            run_hc_dot_half_ncrisc();
#endif
        } else if (m.cmd == DS_WCMD_HC_POST_HALF) {
#if DS_WORKER_RISC == DS_RISC_NCRISC
            run_hc_post_half_ncrisc();
#endif
        } else if (m.cmd == DS_WCMD_MX_SWIGLU_HALF) {
#if DS_WORKER_RISC == DS_RISC_NCRISC
            run_mx_swiglu_half_ncrisc();
#endif
        } else if (m.cmd == DS_WCMD_MX_TILE_HALF) {
#if DS_WORKER_RISC == DS_RISC_NCRISC
            run_mx_tile_half_ncrisc();
#endif
        } else if (m.cmd == DS_WCMD_MX_PACK_W2_HALF) {
#if DS_WORKER_RISC == DS_RISC_NCRISC
            run_mx_pack_w2_half_ncrisc();
#endif
        } else if (m.cmd == DS_WCMD_HC_PACK_SUB8) {
#if DS_WORKER_RISC == DS_RISC_NCRISC
            run_hc_pack_sub8_ncrisc();
#endif
        } else if (m.cmd == DS_WCMD_HC_PRE_HALF) {
#if DS_WORKER_RISC == DS_RISC_NCRISC
            run_hc_pre_half_ncrisc();
#endif
        } else if (m.cmd == DS_WCMD_HC_NORM_HALF) {
#if DS_WORKER_RISC == DS_RISC_NCRISC
            run_hc_norm_half_ncrisc();
#endif
        } else if (m.cmd == DS_WCMD_NF2_EXPAND) {
#if DS_WORKER_RISC == DS_RISC_NCRISC
            run_nf2_expand_ncrisc();
#elif DS_WORKER_RISC == DS_RISC_TRISC0
            run_nf2_expand_trisc0();
#elif DS_WORKER_RISC == DS_RISC_TRISC1
            run_nf2_expand_trisc1();
#elif DS_WORKER_RISC == DS_RISC_TRISC2
            run_nf2_expand_trisc2();
#endif
        }
        FENCE();
        m.done[DS_WORKER_RISC] = go;
        FENCE();
    }
}
