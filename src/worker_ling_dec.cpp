// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Co-resident 4-RISC lockstep workers (NCRISC + TRISC0/1/2) for the Ling-3.3-flash
// Blackhole persistent bare-metal overlay.
// Supports hardware wfmt=0 (BFP8_b 272 B/tile, 2-phase HiFi) and wfmt=1 (K-BFP4 BFP4_b
// 144 B/tile, 1-phase LoFi) MVMUL with ZERO software weight unpack overhead!
#include <stddef.h>
#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "ling_fw_common.h"
#include "ling_5risc_kernels.h"

extern "C" [[gnu::optimize("Os")]] void *memset(void *dst, int v, size_t n) {
    const uint8_t b = uint8_t(v);
    if ((((uintptr_t)dst | n) & 3u) == 0u) {
        auto *d = (uint32_t *)dst;
        const uint32_t w = uint32_t(b) | (uint32_t(b) << 8) | (uint32_t(b) << 16) | (uint32_t(b) << 24);
        const size_t nw = n >> 2;
        for (size_t i = 0u; i < nw; ++i) d[i] = w;
    } else {
        auto *p = (uint8_t *)dst;
        for (size_t i = 0u; i < n; ++i) p[i] = b;
    }
    return dst;
}

extern "C" [[gnu::optimize("Os")]] void *memcpy(void *dst, const void *src, size_t n) {
    if ((((uintptr_t)dst | (uintptr_t)src | n) & 3u) == 0u) {
        auto *d = (uint32_t *)dst;
        const auto *s = (const uint32_t *)src;
        const size_t nw = n >> 2;
        for (size_t i = 0u; i < nw; ++i) d[i] = s[i];
    } else {
        auto *d = (uint8_t *)dst;
        const auto *s = (const uint8_t *)src;
        for (size_t i = 0u; i < n; ++i) d[i] = s[i];
    }
    return dst;
}

#ifndef LING_WORKER_RISC
#error "Compile with -DLING_WORKER_RISC=1|2|3|4"
#endif

namespace {

static inline volatile LingWorkerMailbox &wmb() {
    return *(volatile LingWorkerMailbox *)LING_L1_WORKER_MB_ADDR;
}

static inline volatile LingMvmulDesc &mm_desc() {
    return *(volatile LingMvmulDesc *)LING_L1_MVMUL_DESC_ADDR;
}
static inline const volatile Ling5RiscTaskDesc &task_desc() {
    return *(const volatile Ling5RiscTaskDesc *)LING_L1_MVMUL_DESC_ADDR;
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

#if LING_WORKER_RISC != LING_RISC_NCRISC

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
#if LING_WORKER_RISC == LING_RISC_TRISC0
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
#elif LING_WORKER_RISC == LING_RISC_TRISC1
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
    TTI_STALLWAIT(STALL_MATH, WAIT_FPU | WAIT_SFPU);
#elif LING_WORKER_RISC == LING_RISC_TRISC2
    TTI_SETC16(37u, 0x0000u);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0820u);
    TTI_SETC16(40u, 0x0041u);
    TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(4u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(4u, 15u, 0u);
    wait_tensix(WAIT_PACK);
#endif
}

[[gnu::noinline, gnu::optimize("Os")]] static void ensure_tensix_inited() {
    volatile LingWorkerMailbox &m = wmb();
    if (m.tensix_init_stage >= 3u) return;
#if LING_WORKER_RISC == LING_RISC_TRISC0
    thread_setup();
    FENCE();
    m.tensix_init_stage = 1u;
    FENCE();
    while (m.tensix_init_stage < 3u) FENCE();
#elif LING_WORKER_RISC == LING_RISC_TRISC1
    while (m.tensix_init_stage < 1u) FENCE();
    thread_setup();
    FENCE();
    m.tensix_init_stage = 2u;
    FENCE();
    while (m.tensix_init_stage < 3u) FENCE();
#elif LING_WORKER_RISC == LING_RISC_TRISC2
    while (m.tensix_init_stage < 2u) FENCE();
    thread_setup();
    FENCE();
    m.tensix_init_stage = 3u;
    FENCE();
#endif
}

#endif

#if LING_WORKER_RISC == LING_RISC_TRISC0
static void run_mvmul_trisc0() {
    ensure_tensix_inited();
    volatile LingWorkerMailbox &m = wmb();
    const volatile LingMvmulDesc &d = mm_desc();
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
    const uint32_t x_tbl = d.x_addr_tbl;
    const uint32_t tile_bytes = (d.wfmt == 1u) ? 144u : ((d.wfmt >= 2u) ? 512u : 272u);
    const bool const_ct = (chunk_tiles == 4u) || (k_tiles <= chunk_tiles);

    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    tensix_instruction(TT_OP_SETADCXX(2u, row1 ? 63u : 511u, 0u));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    tensix_instruction(TT_OP_SEMINIT(15u, 2u, LING_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, LING_SEM_FILLED));
    if (x_tbl == 0u && rg == 1u) set_base_pipelined(L1Base::Unpack1, x_base);
    if (const_ct) {
        const uint32_t ct0 = (k_tiles < chunk_tiles) ? k_tiles : chunk_tiles;
        set_dma_reg((ct0 << 16) | 16u);
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
    }
    TTI_NOP; TTI_NOP; TTI_NOP;
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    m.sem_init_done = m.go;
    FENCE();

    for (uint32_t s = 0u; s < total; ++s) {
        if (!preloaded) {
            while (m.w_ready <= s) FENCE();
        }
        const uint32_t w_addr = preloaded ? (w_base + s * w_stride) : (w_base + (s & w_mask) * w_stride);
        const uint32_t x_cur = (x_tbl != 0u) ? ((const uint32_t *)x_tbl)[s] : x_base;
        if (x_tbl != 0u && rg == 1u) {
            tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
            set_base_pipelined(L1Base::Unpack1, x_cur);
            TTI_NOP; TTI_NOP; TTI_NOP;
        }
        for (uint32_t g = 0u; g < rg; ++g) {
            if (rg > 1u) {
                tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
                set_base_pipelined(L1Base::Unpack1, x_cur + g * x_grp_b);
                TTI_NOP; TTI_NOP; TTI_NOP;
            }
            TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
            TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
            for (uint32_t first_t = 0u; first_t < k_tiles; first_t += chunk_tiles) {
                const uint32_t rem = k_tiles - first_t;
                const uint32_t ct = (rem < chunk_tiles) ? rem : chunk_tiles;
                if (!const_ct) {
                    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
                    set_dma_reg((ct << 16) | 16u);
                    tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
                } else {
                    tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0));
                }
                set_base_pipelined(L1Base::Unpack0, w_addr + first_t * tile_bytes);
                TTI_NOP; TTI_NOP; TTI_NOP;
                TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);
                for (uint32_t k = 0u; k < ct; k += 4u) {
                    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                    TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                }
            }
        }
        if (!preloaded) {
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
            m.w_free = s + 1u;
            FENCE();
        }
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
}
#elif LING_WORKER_RISC == LING_RISC_TRISC1
static void run_mvmul_trisc1() {
    ensure_tensix_inited();
    volatile LingWorkerMailbox &m = wmb();
    const volatile LingMvmulDesc &d = mm_desc();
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
    while (m.sem_init_done != m.go) FENCE();

    const uint32_t z_cnt = n_ph * 2u;
    uint32_t half = 0u;
    for (uint32_t pass = 0u; pass < total; ++pass) {
        const uint32_t db = half ? 64u : 0u;
        const uint32_t zb = half ? 4u : 0u;
        const uint32_t rep_slot = half ? 8u : 0u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, LING_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(LING_SEM_EMPTY));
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
        tensix_instruction(TT_OP_SEMPOST(LING_SEM_FILLED));
        half ^= 1u;
    }
    TTI_SETC16(14u, 0x0000u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}
#elif LING_WORKER_RISC == LING_RISC_TRISC2
static void run_mvmul_trisc2() {
    ensure_tensix_inited();
    volatile LingWorkerMailbox &m = wmb();
    const volatile LingMvmulDesc &d = mm_desc();
    const uint32_t total = d.num_strips;
    const uint32_t rg = (d.row_groups > 1u) ? d.row_groups : 1u;
    const uint32_t out_base_all = d.out_ring_base;
    const uint32_t out_stride = d.out_ring_stride;
    const bool preloaded = (d.preloaded_w != 0u);
    const bool row1 = (d.m_rows <= 1u);
    const uint32_t g_stride = row1 ? 64u : 512u;

    while (m.sem_init_done != m.go) FENCE();
    uint32_t half = 0u;
    for (uint32_t s = 0u; s < total; ++s) {
        if (!preloaded) {
            while (s >= LING_OUT_RING_SLOTS && m.out_free <= (s - LING_OUT_RING_SLOTS)) FENCE();
        }
        const uint32_t out_base = preloaded ? (out_base_all + s * out_stride)
                                            : (out_base_all + (s & (LING_OUT_RING_SLOTS - 1u)) * out_stride);
        for (uint32_t g = 0u; g < rg; ++g) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, LING_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(LING_SEM_FILLED));
            tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
            set_base_pipelined(L1Base::Pack, out_base + g * g_stride);
            tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, half ? 64u : 0u));
            TTI_NOP; TTI_NOP; TTI_NOP;
            if (row1) {
                TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
            } else {
                TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
                TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
            }
            tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_PACK));
            tensix_instruction(TT_OP_SEMPOST(LING_SEM_EMPTY));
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
#endif

} // namespace

extern "C" [[gnu::optimize("Os")]] void worker_5r_main() {
    disable_dcache_and_sg();
    volatile LingWorkerMailbox &m = wmb();
    m.heartbeat[LING_WORKER_RISC] = 1u;
    FENCE();

    uint32_t last_go = 0u;
    for (;;) {
        uint32_t g = 0u;
        for (;;) {
            FENCE();
            g = m.go;
            if (g != last_go) break;
        }
        last_go = g;
        const uint32_t cmd = m.cmd;
        if (cmd == LING_WCMD_STOP) {
            m.done[LING_WORKER_RISC] = g;
            FENCE();
            for (;;) {}
        } else if (cmd == LING_WCMD_MVMUL) {
#if LING_WORKER_RISC == LING_RISC_TRISC0
            run_mvmul_trisc0();
#elif LING_WORKER_RISC == LING_RISC_TRISC1
            run_mvmul_trisc1();
#elif LING_WORKER_RISC == LING_RISC_TRISC2
            run_mvmul_trisc2();
#endif
        } else if (cmd >= LING_WCMD_KDA_PASS1 && cmd <= LING_WCMD_CSA_IDX) {
            ling_5r::run_worker_task(cmd, task_desc(), m, LING_WORKER_RISC);
        }
        m.done[LING_WORKER_RISC] = g;
        FENCE();
    }
}
