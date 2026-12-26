// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stage-1 Persistent Decode Overlay Firmware (BRISC) for DeepSeek-V4.1-Flash on 4-chip Blackhole QB2.
//
// Boots via TtQb2Session::fast_boot_image (preserving ARC L1 [0x10..0x1F]), brings up all 120 cores
// + 4 co-resident workers (NCRISC/TRISC0/TRISC1/TRISC2) + ERISC1 4-chip bidirectional ring,
// implements the persistent DsStepMailbox host<->BRISC handshake (ready/step/router-out/slots-ready/done),
// and executes the first real DeepSeek compute primitives:
//   1. 4-chip hc_mult=4 Sinkhorn pre-combine + RMSNorm + ERISC1 4-chip ring All-Reduce
//   2. MXFP4 8,704 B page unpack (182-cycle SFPU replay fixup) + Tensix FPU MVMUL
#include <stddef.h>
#include <stdint.h>

#include "ckernel_ops.h"
#include "ds_fw_common.h"
#include "fw.h"
#include "nc_tramp.h"
#include "qb2_eth.h"

extern "C" [[gnu::optimize("Os")]] void *memset(void *dst, int v, size_t n) {
    const uint8_t b = uint8_t(v);
    if ((((uintptr_t)dst | n) & 3u) == 0u) {
        auto *d = (uint32_t *)dst;
        const uint32_t w = uint32_t(b) | (uint32_t(b) << 8) | (uint32_t(b) << 16) | (uint32_t(b) << 24);
        const size_t nw = n >> 2;
        for (size_t i = 0u; i < nw; ++i) {
            d[i] = w;
        }
    } else {
        auto *p = (uint8_t *)dst;
        for (size_t i = 0u; i < n; ++i) {
            p[i] = b;
        }
    }
    return dst;
}

extern "C" [[gnu::optimize("Os")]] void *memcpy(void *dst, const void *src, size_t n) {
    if ((((uintptr_t)dst | (uintptr_t)src | n) & 3u) == 0u) {
        auto *d = (uint32_t *)dst;
        const auto *s = (const uint32_t *)src;
        const size_t nw = n >> 2;
        for (size_t i = 0u; i < nw; ++i) {
            d[i] = s[i];
        }
    } else {
        auto *d = (uint8_t *)dst;
        const auto *s = (const uint8_t *)src;
        for (size_t i = 0u; i < n; ++i) {
            d[i] = s[i];
        }
    }
    return dst;
}

namespace {

constexpr uint32_t kNoc0 = 0xFFB20000u;
constexpr uint32_t kNoc1 = 0xFFB30000u;
constexpr uint32_t kNocOutIdBase = 0x240u;
constexpr uint32_t kNoc0WrAck = kNoc0 + 0x204u;
constexpr uint32_t kNoc0RdResp = kNoc0 + 0x208u;
constexpr uint32_t kNoc0PostedSent = kNoc0 + 0x22Cu;
constexpr uint32_t kNoc1WrAck = kNoc1 + 0x204u;
constexpr uint32_t kSoftReset = 0xFFB121B0u;
constexpr uint32_t kTrisc0Pc = 0xFFB12228u;
constexpr uint32_t kTrisc1Pc = 0xFFB1222Cu;
constexpr uint32_t kTrisc2Pc = 0xFFB12230u;
constexpr uint32_t kTriscPcOvr = 0xFFB12234u;
constexpr uint32_t kNcriscPc = 0xFFB12238u;
constexpr uint32_t kNcriscPcOvr = 0xFFB1223Cu;
constexpr uint32_t kSubResetBits = (1u << 12) | (1u << 13) | (1u << 14) | (1u << 18);

static uint32_t g_sync_epoch = 0u;
static uint32_t g_sync_arr_target = 0u;
static uint32_t g_worker_seq = 0u;
static uint32_t g_eth_cycles = 0u;
static uint32_t g_my_noc0 = 0u;
static uint32_t g_my_noc1 = 0u;
static uint32_t g_noc0_active = 0u;
static uint32_t g_noc1_active = 0u;

static inline const volatile DsDecodeConfig &cfg_ro() {
    return *(const volatile DsDecodeConfig *)DS_L1_CFG_ADDR;
}

static inline volatile DsStepMailbox &step_mb() {
    return *(volatile DsStepMailbox *)DS_L1_STEP_MB_ADDR;
}

static inline const volatile DsLayerDesc &layer_desc(uint32_t li) {
    return ((const volatile DsLayerDesc *)DS_L1_LAYERS_ADDR)[li];
}

static inline volatile DsWorkerMailbox &wmb() {
    return *(volatile DsWorkerMailbox *)DS_L1_WORKER_MB_ADDR;
}

static inline volatile DsHc4OpDesc &hc4_desc() {
    return *(volatile DsHc4OpDesc *)DS_L1_HC4_DESC_ADDR;
}

static inline volatile DsMxfp4OpDesc &mx_desc() {
    return *(volatile DsMxfp4OpDesc *)DS_L1_MXFP4_DESC_ADDR;
}

static inline volatile DsBfp8MvmulDesc &mm_desc() {
    return *(volatile DsBfp8MvmulDesc *)DS_L1_MVMUL_DESC_ADDR;
}

static inline uint32_t wall_clock() {
    return PHYS_RD32(0xFFB121F0u);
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

static inline void ten_cfg(uint32_t reg, uint32_t val) {
    PHYS_WR32(TENSIX_CFG_BASE + reg * 4u, val);
}

static inline bool noc_id_idle(uint32_t base, uint32_t id) {
    return (PHYS_RD32(base + kNocOutIdBase + id * 4u) & 0xFFu) == 0u;
}

static inline void noc_wait_id(uint32_t base, uint32_t id) {
    while (!noc_id_idle(base, id)) {
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_read_sync(uint32_t src_coord, uint32_t src_addr,
                                                                   uint32_t dst_l1, uint32_t bytes) {
    const uint32_t base = kNoc0 + 0u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    g_noc0_active |= (1u << 8u);
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t c = (rem > kMaxChunk) ? kMaxChunk : rem;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        const uint32_t expected = PHYS_RD32(kNoc0RdResp) + 1u;
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_addr + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, src_coord);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1 + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, g_my_noc0);
        PHYS_WR32(base + NOC_PACKET_TAG, 8u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x10u | 0x80u);
        PHYS_WR32(base + NOC_AT_LEN_BE, c);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(kNoc0RdResp) != expected) {
        }
        off += c;
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_write_sync(uint32_t dst_coord, uint32_t dst_addr,
                                                                    uint32_t src_l1, uint32_t bytes) {
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    g_noc0_active |= (1u << 9u);
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t c = (rem > kMaxChunk) ? kMaxChunk : rem;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        const uint32_t expected = PHYS_RD32(kNoc0WrAck) + 1u;
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc0);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
        PHYS_WR32(base + NOC_PACKET_TAG, 9u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | (1u << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, c);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        while (PHYS_RD32(kNoc0WrAck) != expected) {
        }
        off += c;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc1_write_async(uint32_t dst_coord, uint32_t dst_addr,
                                                                     uint32_t src_l1, uint32_t bytes, uint32_t id,
                                                                     uint32_t vc = 0u) {
    const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    g_noc1_active |= (1u << id);
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc1);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc & 3u) << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

[[maybe_unused, gnu::noinline, gnu::optimize("Os")]] static void noc1_write_sync(uint32_t dst_coord, uint32_t dst_addr,
                                                                    uint32_t src_l1, uint32_t bytes, uint32_t vc = 0u) {
    const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    g_noc1_active |= (1u << 9u);
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t c = (rem > kMaxChunk) ? kMaxChunk : rem;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        const uint32_t expected = PHYS_RD32(kNoc1WrAck) + 1u;
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc1);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
        PHYS_WR32(base + NOC_PACKET_TAG, 9u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc & 3u) << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, c);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        while (PHYS_RD32(kNoc1WrAck) != expected) {
        }
        off += c;
    }
    noc_wait_id(kNoc1, 9u);
    g_noc1_active &= ~(1u << 9u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_mcast_rect(uint32_t ri, uint32_t dst_l1, uint32_t src_l1,
                                                                    uint32_t bytes) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t x0 = c.rects[ri][0];
    const uint32_t y0 = c.rects[ri][1];
    const uint32_t x1 = c.rects[ri][2];
    const uint32_t y1 = c.rects[ri][3];
    if (x0 == x1 && y0 == y1) {
        return;
    }
    const uint32_t base = kNoc0 + 3u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    const uint32_t kMcastCtrl = 0x02u | 0x80u | (4u << 13) | 0x20u | (c.is_silicon ? 0u : 0x100u);
    const uint32_t mcast_coord = x1 | (y1 << 6) | (x0 << 12) | (y0 << 18);
    uint32_t posted = PHYS_RD32(kNoc0PostedSent);
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc0);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1 + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, mcast_coord);
        PHYS_WR32(base + NOC_PACKET_TAG, 0u);
        PHYS_WR32(base + NOC_CTRL, kMcastCtrl);
        PHYS_WR32(base + NOC_AT_LEN_BE, ch);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        ++posted;
        off += ch;
    }
    while (PHYS_RD32(kNoc0PostedSent) != posted) {
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_mcast_all(uint32_t dst_l1, uint32_t src_l1, uint32_t bytes,
                                                                   bool copy_self = true) {
    const volatile DsDecodeConfig &c = cfg_ro();
    if (copy_self && dst_l1 != src_l1) {
        noc0_write_sync(c.lead_coord, dst_l1, src_l1, bytes);
        FENCE();
    }
    if (c.num_cores <= 1u) {
        return;
    }
    for (uint32_t r = 0u; r < c.num_rects; ++r) {
        noc0_mcast_rect(r, dst_l1, src_l1, bytes);
    }
}

static inline void noc_drain_all() {
    uint32_t m0 = g_noc0_active;
    if (m0 != 0u) {
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) |
               PHYS_RD32(kNoc0 + 1u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
        }
        while (m0 != 0u) {
            const uint32_t id = (uint32_t)__builtin_ctz(m0);
            noc_wait_id(kNoc0, id);
            m0 &= (m0 - 1u);
        }
        g_noc0_active = 0u;
    }
    uint32_t m1 = g_noc1_active;
    if (m1 != 0u) {
        while (PHYS_RD32(kNoc1 + 1u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) |
               PHYS_RD32(kNoc1 + 2u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
        }
        while (m1 != 0u) {
            const uint32_t id = (uint32_t)__builtin_ctz(m1);
            noc_wait_id(kNoc1, id);
            m1 &= (m1 - 1u);
        }
        g_noc1_active = 0u;
    }
    FENCE();
}

// Race-free 120-core barrier: per-core 16 B arrival slot at Lead Core 0 + VC4 mcast release.
[[gnu::noinline]] static void sync_chip() {
    noc_drain_all();
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t epoch = ++g_sync_epoch;
    if (nc <= 1u) {
        return;
    }
    volatile uint32_t *go_ptr = (volatile uint32_t *)DS_L1_SYNC_GO_ADDR;
    if (rank == 0u) {
        for (uint32_t r = 1u; r < nc; ++r) {
            volatile uint32_t *arr = (volatile uint32_t *)(DS_L1_SYNC_ARR_ADDR + r * 16u);
            while (*arr != epoch) {
                FENCE();
            }
        }
        *go_ptr = epoch;
        FENCE();
        noc0_mcast_all(DS_L1_SYNC_GO_ADDR, DS_L1_SYNC_GO_ADDR, 16u, false);
    } else {
        *(volatile uint32_t *)DS_L1_SYNC_ARR_ADDR = epoch;
        FENCE();
        noc0_write_sync(c.lead_coord, DS_L1_SYNC_ARR_ADDR + rank * 16u, DS_L1_SYNC_ARR_ADDR, 4u);
        while (*go_ptr != epoch) {
            FENCE();
        }
    }
    FENCE();
}

// ============================================================================
// 5-RISC Worker Lifecycle & Lockstep Dispatch
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void boot_workers() {
    // Blackhole Hard Law #1: NIU_CFG_0 bit 16 invariant (NOC0=1, NOC1=0) + packet tag tracking
    PHYS_WR32(kNoc0 + 0x100u, PHYS_RD32(kNoc0 + 0x100u) | (1u << 16));
    PHYS_WR32(kNoc1 + 0x100u, PHYS_RD32(kNoc1 + 0x100u) & ~(1u << 16));
    PHYS_WR32(kNoc0 + 0x060u, 0xFFFFu);
    PHYS_WR32(kNoc1 + 0x060u, 0xFFFFu);
    g_my_noc0 = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    g_my_noc1 = PHYS_RD32(kNoc1 + NOC_ID_LOGICAL) & 0xFFFu;
    g_noc0_active = 0u;
    g_noc1_active = 0u;
    g_sync_arr_target = 0u;

    const volatile DsDecodeConfig &c = cfg_ro();
    {
        const uint32_t at = kNoc0 + 2u * NOC_CMD_BUF_OFFSET;
        while (PHYS_RD32(at + NOC_CMD_CTRL) != 0u) {
        }
        PHYS_WR32(at + NOC_TARG_ADDR_LO, DS_L1_SYNC_ARR_ADDR);
        PHYS_WR32(at + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(at + NOC_TARG_ADDR_HI, c.lead_coord);
        PHYS_WR32(at + NOC_RET_ADDR_LO, DS_L1_SYNC_ARR_ADDR + 16u);
        PHYS_WR32(at + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(at + NOC_RET_ADDR_HI, g_my_noc0);
        PHYS_WR32(at + NOC_PACKET_TAG, 0u);
        PHYS_WR32(at + NOC_CTRL, 0x01u | 0x80u | (1u << 13));
        PHYS_WR32(at + NOC_AT_DATA, 1u);
        PHYS_WR32(at + NOC_AT_LEN_BE, 0x107Cu | ((DS_L1_SYNC_ARR_ADDR >> 2) & 3u));
    }

    // Minimal Tensix base config before releasing TRISC0/1/2
    static constexpr uint32_t cleared[] = {0u, 1u, 2u, 3u, 5u, 7u, 11u, 41u};
    for (const uint32_t reg : cleared) {
        tensix_instruction(TT_OP_SETC16(reg, 0u));
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    ten_cfg(0u, 0u);
    for (uint32_t r = 180u; r < 184u; ++r) {
        ten_cfg(r, 0u);
    }
    ten_cfg(2u, 0x00000000u);
    ten_cfg(13u, 0x00000000u);
    ten_cfg(15u, 0x00000000u);
    ten_cfg(18u, 0x00000001u);
    ten_cfg(20u, 0x00000000u);
    ten_cfg(24u, 0x0000FFFFu);
    ten_cfg(28u, 0x00000100u);
    ten_cfg(50u, 0x00000100u);
    ten_cfg(56u, 0x00100000u);
    ten_cfg(57u, 0u);
    ten_cfg(59u, 0x00000100u);
    ten_cfg(68u, 0x00000000u);
    ten_cfg(84u, 0x00400040u);
    ten_cfg(92u, 0x00000000u);
    ten_cfg(113u, 0x00000008u);
    ten_cfg(119u, 0u);
    ten_cfg(209u, 0u);
    ten_cfg(210u, 0u);
    ten_cfg(211u, 0u);

    auto *mb_w = (volatile uint32_t *)DS_L1_WORKER_MB_ADDR;
    for (uint32_t i = 0u; i < sizeof(DsWorkerMailbox) / 4u; ++i) {
        mb_w[i] = 0u;
    }

    const uint32_t sr0 = PHYS_RD32(kSoftReset);
    PHYS_WR32(kSoftReset, sr0 | kSubResetBits);
    FENCE();

    PHYS_WR32(kNcriscPc, DS_L1_NCRISC_ADDR);
    PHYS_WR32(kTrisc0Pc, DS_L1_TRISC0_ADDR);
    PHYS_WR32(kTrisc1Pc, DS_L1_TRISC1_ADDR);
    PHYS_WR32(kTrisc2Pc, DS_L1_TRISC2_ADDR);
    PHYS_WR32(kTriscPcOvr, 0x7u);
    PHYS_WR32(kNcriscPcOvr, 0x1u);
    ten_cfg(185u, 0x1Eu);
    FENCE();

    PHYS_WR32(kSoftReset, sr0 & ~kSubResetBits);
    FENCE();

    volatile DsWorkerMailbox &m = wmb();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.heartbeat[r] != 1u) {
            FENCE();
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_workers(uint32_t cmd, uint32_t a0 = 0u, uint32_t a1 = 0u,
                                                                uint32_t a2 = 0u, uint32_t a3 = 0u) {
    volatile DsWorkerMailbox &m = wmb();
    const uint32_t seq = ++g_worker_seq;
    m.cmd = cmd;
    m.arg0 = a0;
    m.arg1 = a1;
    m.arg2 = a2;
    m.arg3 = a3;
    m.w_ready = 0u;
    m.w_free = 0u;
    m.out_ready = 0u;
    m.out_free = 0u;
    m.sem_init_done = 0u;
    FENCE();
    m.go = seq;
    FENCE();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) {
            FENCE();
        }
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void park_workers() {
    run_workers(DS_WCMD_STOP);
    const uint32_t sr0 = PHYS_RD32(kSoftReset);
    PHYS_WR32(kSoftReset, sr0 | kSubResetBits);
    FENCE();
}

// ============================================================================
// ERISC1 4-Chip Bidirectional Ring All-Gather & All-Reduce (Lead Core 0)
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static uint32_t erisc_all_gather_start(uint32_t src_l1, uint32_t dst_base_l1,
                                                                               uint32_t dst_stride,
                                                                               uint32_t total_bytes,
                                                                               uint32_t &t0_out) {
    const volatile DsDecodeConfig &c = cfg_ro();
    t0_out = wall_clock();
    if (c.num_chips <= 1u) {
        return 0u;
    }
    volatile TtQb2EthTrigger *trig = (volatile TtQb2EthTrigger *)DS_L1_ETH_TRIG_ADDR;
    const uint32_t seq = trig->seq + 1u;
    trig->seq = seq;
    trig->q_bytes = total_bytes >> 2;
    trig->src_coord = c.lead_noc1_coord;
    trig->src_addr = src_l1;
    trig->dst_coord = c.lead_noc1_coord;
    trig->dst_base = dst_base_l1;
    trig->dst_stride = dst_stride;
    trig->flags = 0u;
    FENCE();

    // 2-step static-VC0 commit: write +4..+31 before writing +0..+3 (seq doorbell)
    const uint32_t wr_t1 = PHYS_RD32(kNoc1WrAck) + 4u;
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        noc1_write_async(c.eth_noc1[lane], TT_ETH_TRIGGER_ADDR + 4u, DS_L1_ETH_TRIG_ADDR + 4u, 28u, 10u + lane, 0u);
    }
    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_t1) < 0 || !noc_id_idle(kNoc1, 10u) || !noc_id_idle(kNoc1, 11u) ||
           !noc_id_idle(kNoc1, 12u) || !noc_id_idle(kNoc1, 13u)) {
    }
    const uint32_t wr_t2 = PHYS_RD32(kNoc1WrAck) + 4u;
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        noc1_write_async(c.eth_noc1[lane], TT_ETH_TRIGGER_ADDR + 0u, DS_L1_ETH_TRIG_ADDR + 0u, 4u, 10u + lane, 0u);
    }
    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_t2) < 0 || !noc_id_idle(kNoc1, 10u) || !noc_id_idle(kNoc1, 11u) ||
           !noc_id_idle(kNoc1, 12u) || !noc_id_idle(kNoc1, 13u)) {
    }
    g_noc1_active &= ~(0xFu << 10u);
    return seq;
}

[[gnu::noinline]] static void erisc_all_gather_wait(uint32_t seq, uint32_t t0) {
    if (seq == 0u) {
        return;
    }
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        volatile uint32_t *done_p = (volatile uint32_t *)(DS_L1_ETH_DONE_ADDR + lane * 16u);
        while (*done_p != seq) {
            FENCE();
        }
    }
    FENCE();
    g_eth_cycles += (wall_clock() - t0);
}

// Lead-core FP32 All-Reduce over 4-chip ERISC1 ring using DS_L1_Y_ADDR (4 x 88 KiB).
[[gnu::noinline, gnu::optimize("Os")]] static void erisc_all_reduce_f32_lead(uint32_t buf_l1, uint32_t count) {
    const volatile DsDecodeConfig &c = cfg_ro();
    if (c.num_chips <= 1u) {
        return;
    }
    constexpr uint32_t kMaxElems = 20480u; // 80 KiB/chip (4 * 80 KiB = 320 KiB <= 352 KiB DS_L1_Y_ADDR)
    uint32_t off = 0u;
    while (off < count) {
        const uint32_t rem = count - off;
        const uint32_t n = (rem > kMaxElems) ? kMaxElems : rem;
        const uint32_t bytes_raw = n * 4u;
        const uint32_t bytes_pad = (bytes_raw + 255u) & ~255u;
        const uint32_t my_slot = DS_L1_Y_ADDR + c.chip_rank * bytes_pad;
        memcpy((void *)my_slot, (const void *)(buf_l1 + off * 4u), bytes_raw);
        auto *pad_p = (uint32_t *)(my_slot + bytes_raw);
        for (uint32_t b = bytes_raw; b < bytes_pad; b += 4u) {
            *pad_p++ = 0u;
        }
        FENCE();
        uint32_t t0 = 0u;
        const uint32_t seq = erisc_all_gather_start(my_slot, DS_L1_Y_ADDR, bytes_pad, bytes_pad, t0);
        erisc_all_gather_wait(seq, t0);
        run_workers(DS_WCMD_AR_SUM_F32, DS_L1_Y_ADDR, bytes_pad, buf_l1 + off * 4u, n);
        off += n;
    }
}

// ============================================================================
// Stage-1 Compute Primitive A: 4-Chip hc_mult=4 RMSNorm + ERISC1 All-Reduce
//   Each of the active cores (e.g. 120 cores on p300c) owns a contiguous slice
//   of DS_DIM (5120) across all 4 Sinkhorn streams in DS_L1_HC4_STREAMS_ADDR.
//   Lead Core 0 gathers partial sum_sq across all cores, computes exact inv_rms
//   via ds_math::fast_rsqrt (zero fdiv/fsqrt!), multicasts inv_rms, runs phase-1
//   normalization, and performs a 4-chip ERISC1 All-Reduce on the output buffer.
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_hc4_rmsnorm_ar(uint32_t eps_bits) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t active_cores = (nc >= 80u) ? 80u : nc; // 80 cores x 64 elems = 5120 exact!
    const uint32_t elems_per_core = DS_DIM / active_cores;

    volatile DsHc4OpDesc &hd = hc4_desc();
    if (rank < active_cores) {
        hd.phase = 0u;
        hd.n_elems = elems_per_core;
        hd.streams_l1 = DS_L1_HC4_STREAMS_ADDR;
        hd.weight_l1 = DS_L1_HC4_STREAMS_ADDR + 4u * elems_per_core * 2u;
        hd.tmp_f32_l1 = DS_L1_HC4_STREAMS_ADDR + 0x2000u;
        hd.out_bf16_l1 = DS_L1_X_ACT_ADDR + rank * elems_per_core * 2u;
        run_workers(DS_WCMD_HC4_RMSNORM);

        // Send this core's partial sum_sq to Lead Core 0 at 16B-aligned slot DS_L1_SCALAR_ADDR + 64 + rank*16
        const uint32_t dst_sq = DS_L1_SCALAR_ADDR + 64u + rank * 16u;
        if (rank == 0u) {
            *(volatile uint32_t *)dst_sq = hd.sum_sq_bits;
        } else {
            *(volatile uint32_t *)DS_L1_SCALAR_ADDR = hd.sum_sq_bits;
            FENCE();
            noc0_write_sync(c.lead_coord, dst_sq, DS_L1_SCALAR_ADDR, 16u);
        }
    }
    sync_chip();

    if (rank == 0u) {
        float total_sq = 0.0f;
        for (uint32_t i = 0u; i < active_cores; ++i) {
            total_sq += ds_math::u2f(*(const volatile uint32_t *)(DS_L1_SCALAR_ADDR + 64u + i * 16u));
        }
        const float eps = (eps_bits != 0u) ? ds_math::u2f(eps_bits) : 1.0e-6f;
        const float inv_dim = 1.0f / float(DS_DIM); // compile-time constant!
        const float inv_rms = ds_math::fast_rsqrt(total_sq * inv_dim + eps);
        *(volatile uint32_t *)DS_L1_SCALAR_ADDR = ds_math::f2u(inv_rms);
        FENCE();
        noc0_mcast_all(DS_L1_SCALAR_ADDR, DS_L1_SCALAR_ADDR, 16u, false);
    }
    sync_chip();

    if (rank < active_cores) {
        hd.phase = 1u;
        hd.inv_rms_bits = *(const volatile uint32_t *)DS_L1_SCALAR_ADDR;
        run_workers(DS_WCMD_HC4_RMSNORM);
        // Gather normalized BF16 slice to Lead Core 0 X_ACT_L1 for broadcast / ERISC1 collective
        if (rank != 0u) {
            noc0_write_sync(c.lead_coord, hd.out_bf16_l1, hd.out_bf16_l1, elems_per_core * 2u);
        }
    }
    sync_chip();

    // 4-chip ERISC1 All-Reduce on Lead Core 0 (reduces DS_DIM FP32 partial output in DS_L1_OUT_RING_ADDR)
    if (rank == 0u && c.num_chips > 1u) {
        erisc_all_reduce_f32_lead(DS_L1_OUT_RING_ADDR, DS_DIM);
    }
    sync_chip();
}

// ============================================================================
// Stage-1 Compute Primitive B: MXFP4 8,704 B Page Unpack + Tensix FPU Matmul
//   Configures Tensix Unpack0 (BFP4_b) / Pack (BFP8/FP32) and dispatches the
//   5-RISC lockstep MXFP4 pipeline (NCRISC stage -> TRISC0 unpack -> TRISC1
//   182-cycle SFPU replay fixup + MVMUL -> TRISC2 pack).
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_mxfp4_tile_op(uint32_t num_pages, uint32_t tiles_per_page,
                                                                      uint32_t do_matmul, uint32_t k_tiles,
                                                                      uint32_t dram_src_addr = 0u) {
    // Configure Unpack0 for BFP4_b -> FP32 Dst, Unpack1 for BF16, Pack for FP32/BFP8
    const uint32_t bfp4 = uint32_t(DataFormat::BFP4);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    ten_cfg(1u, (bfp4 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    ten_cfg(64u, (16u << 16) | 0x10u | bfp4);
    ten_cfg(72u, bfp4 | (1u << 8));
    ten_cfg(70u, 0x001u); // FP32 pack

    if (dram_src_addr != 0u) {
        const volatile DsDecodeConfig &c = cfg_ro();
        const uint32_t ch = c.core_rank & 7u;
        noc0_read_sync(c.dram_noc0[ch], dram_src_addr, DS_L1_MXFP4_RING_ADDR, DS_MXFP4_PAGE_BYTES);
    }

    volatile DsMxfp4OpDesc &md = mx_desc();
    md.num_pages = (num_pages > 0u) ? num_pages : 1u;
    md.tiles_per_page = (tiles_per_page > 0u && tiles_per_page <= DS_MXFP4_TILES_PER_PAGE) ? tiles_per_page
                                                                                            : DS_MXFP4_TILES_PER_PAGE;
    md.do_matmul = do_matmul;
    md.from_dram = 0u;
    md.x_act_l1 = DS_L1_X_ACT_ADDR;
    md.exp_out_l1 = DS_L1_MXFP4_EXP_ADDR;
    md.mm_out_l1 = DS_L1_OUT_RING_ADDR;
    md.k_tiles = k_tiles;
    FENCE();

    run_workers(DS_WCMD_MXFP4_UNPACK_MATMUL);
}

// ============================================================================
// Stage-2 Compute Primitive A: 4-Chip 120-Core BFP8 MVMUL (+ optional ERISC1 AR)
//   Uses the silicon-proven 5-RISC lockstep BFP8 matvec from worker_nc_dec.cpp.
//   Weight matrix W[N_chip, K] is packed in 16-row BFP8_STRIPs (128-tile chunked),
//   striped across GDDR6 channels 0..7 (strip s -> ch = s & 7, offset = (s >> 3) * strip_b).
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void setup_bfp8_mvmul_cfg() {
    const uint32_t wdf = uint32_t(DataFormat::BFP8);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    ten_cfg(1u, (wdf << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    ten_cfg(12u, 64u << 16);
    ten_cfg(18u, 1u);
    ten_cfg(64u, (16u << 16) | 0x10u | wdf);
    ten_cfg(68u, 0u);
    ten_cfg(70u, 0x00000001u); // FP32 output pack
    ten_cfg(71u, 0u);
    ten_cfg(72u, wdf | (1u << 8)); // transpose = 1 for BFP8
    ten_cfg(73u, 0x03u);
    ten_cfg(86u, (16u << 16) | 16u);
    ten_cfg(112u, (64u << 16) | 0x10u | bf16);
    ten_cfg(120u, bf16);
    ten_cfg(121u, 0x03u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 121u * 4u);
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void setup_mxfp4_expand_cfg() {
    const uint32_t bfp4 = uint32_t(DataFormat::BFP4);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    ten_cfg(1u, (bfp4 << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    ten_cfg(12u, 64u << 16);
    ten_cfg(18u, 1u);
    ten_cfg(64u, (16u << 16) | 0x10u | bfp4);
    ten_cfg(65u, (4u << 16) | 16u); // 4 faces x 16 rows = 64 B exponent header
    ten_cfg(68u, 0u);
    ten_cfg(70u, 0x00000001u);
    ten_cfg(71u, 0u);
    ten_cfg(72u, bfp4); // transpose = 0 for MXFP4 -> BFP8 face expansion
    ten_cfg(73u, 0x03u);
    ten_cfg(86u, (16u << 16) | 16u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 86u * 4u);
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_bfp8_mvmul_generic(uint32_t w_dram_base, uint32_t n_out,
                                                                           uint32_t k_in, uint32_t x_l1_addr,
                                                                           uint32_t out_lead_l1, bool do_ar) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t n_strips = n_out >> 4;
    const uint32_t k_tiles = k_in >> 4;
    const uint32_t strip_b = k_tiles * 272u;

    if (rank == 0u) {
        noc0_mcast_all(x_l1_addr, x_l1_addr, k_in * 2u, false);
    }
    sync_chip();

    const uint32_t my_strips = (n_strips > rank) ? ((n_strips - 1u - rank) / nc + 1u) : 0u;
    if (my_strips > 0u) {
        setup_bfp8_mvmul_cfg();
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

        uint32_t w_loaded = 0u;
        uint32_t out_done = 0u;
        while (w_loaded < my_strips || out_done < my_strips) {
            if (w_loaded < my_strips && (w_loaded - m.w_free) < w_slots) {
                const uint32_t global_s = rank + w_loaded * nc;
                const uint32_t ch = global_s & 7u;
                const uint32_t ch_slot = global_s >> 3;
                const uint32_t dst_slot = DS_L1_MXFP4_EXP_ADDR + (w_loaded & w_mask) * w_stride;
                noc0_read_sync(c.dram_noc0[ch], w_dram_base + ch_slot * strip_b, dst_slot, strip_b);
                ++w_loaded;
                m.w_ready = w_loaded;
                FENCE();
            }
            while (out_done < my_strips && m.out_ready > out_done) {
                const uint32_t global_s = rank + out_done * nc;
                const uint32_t out_slot = DS_L1_OUT_RING_ADDR + (out_done & (DS_OUT_RING_SLOTS - 1u)) * 4096u;
                const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + (global_s << 4) * 4u;
                if (rank == 0u) {
                    memcpy((void *)dst_lead, (const void *)out_slot, 64u);
                } else {
                    noc0_write_sync(c.lead_coord, dst_lead, out_slot, 64u);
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
    sync_chip();

    if (rank == 0u) {
        if (out_lead_l1 != DS_L1_SCRATCH_ADDR) {
            memcpy((void *)out_lead_l1, (const void *)DS_L1_SCRATCH_ADDR, n_out * 4u);
            FENCE();
        }
        if (do_ar && c.num_chips > 1u) {
            erisc_all_reduce_f32_lead(out_lead_l1, n_out);
        }
    }
    sync_chip();
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_bfp8_mvmul_unit(uint32_t w_dram_base, uint32_t n_out,
                                                                        uint32_t k_in, uint32_t flags) {
    run_bfp8_mvmul_generic(w_dram_base, n_out, k_in, DS_L1_X_ACT_ADDR, DS_L1_OUT_RING_ADDR, (flags & 1u) != 0u);
}

// ============================================================================
// Stage-2 Compute Primitive B: Full 4-Chip 540-Page MXFP4 SwiGLU Expert + ERISC1 AR
//   Reads the exact 540-page (8,704 B/page, 8-bank striped) slot uploaded by DsExpertStore:
//     pages   0..179 : w1 [576, 5120] (18 out tiles x 10 pages of 16 K-tiles)
//     pages 180..359 : w3 [576, 5120] (18 out tiles x 10 pages of 16 K-tiles)
//     pages 360..519 : w2 [5120, 512] (160 out tiles, input tiles 0..15)
//     pages 520..539 : w2 [5120,  64] (20 pages x 8 out tiles, input tiles 16..17)
//   Computes y = (SiLU(x @ w1^T) * (x @ w3^T)) @ w2^T + 4-chip ERISC1 All-Reduce.
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_mxfp4_page_mvmul(uint32_t slot_dram_addr, uint32_t page_idx,
                                                                         uint32_t layout_mode, uint32_t x_l1_addr) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t ch = page_idx & 7u;
    const uint32_t dram_off = slot_dram_addr + (page_idx >> 3) * DS_MXFP4_PAGE_BYTES;
    noc0_read_sync(c.dram_noc0[ch], dram_off, DS_L1_MXFP4_RING_ADDR, DS_MXFP4_PAGE_BYTES);

    // 1. Expand 8,704 B MXFP4 page -> 16 x 1,088 B BFP8 4-face chunks via Tensix SFPU + Packer
    setup_mxfp4_expand_cfg();
    mx_desc().layout_mode = layout_mode;
    FENCE();
    run_workers(DS_WCMD_MXFP4_EXPAND);

    // 2. Run proven 5-RISC BFP8 MVMUL over expanded chunks (chunk_tiles = 4)
    setup_bfp8_mvmul_cfg();
    volatile DsBfp8MvmulDesc &md = mm_desc();
    if (layout_mode == 0u) {
        md.num_strips = 2u;
        md.k_tiles = 32u;
        md.w_ring_stride = 8u * DS_BFP8_TILE_BYTES; // 8,704 B/strip
    } else {
        md.num_strips = 16u;
        md.k_tiles = 4u;
        md.w_ring_stride = DS_BFP8_TILE_BYTES;      // 1,088 B/strip
    }
    md.chunk_tiles = 4u;
    md.x_l1_addr = x_l1_addr;
    md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
    md.w_ring_mask = 0xFFFFFFFFu;
    md.out_ring_base = DS_L1_OUT_RING_ADDR;
    md.out_ring_stride = 64u;
    md.preloaded_w = 1u;
    FENCE();
    run_workers(DS_WCMD_BFP8_MVMUL);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_mxfp4_expert_unit(uint32_t slot_dram_addr) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;

    // Broadcast BF16 x[5120] from Lead Core 0 to all cores
    if (rank == 0u) {
        noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, DS_DIM * 2u, false);
    }
    sync_chip();

    // Phase 1: w1 (pages 0..179) and w3 (pages 180..359) across all 120 cores (3 pages/core)
    for (uint32_t p = rank; p < 360u; p += nc) {
        const uint32_t lp = (p >= 180u) ? (p - 180u) : p;
        const uint32_t k_chunk = lp % 10u;
        run_mxfp4_page_mvmul(slot_dram_addr, p, 0u, DS_L1_X_ACT_ADDR + k_chunk * 512u * 2u);
        const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + p * 128u;
        if (rank == 0u) {
            memcpy((void *)dst_lead, (const void *)DS_L1_OUT_RING_ADDR, 128u);
        } else {
            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_OUT_RING_ADDR, 128u);
        }
    }
    sync_chip();

    // Reduce 10 K-chunks per out_tile + SwiGLU(w1, w3) -> BF16 h_chip[576] on Lead Core 0, then mcast
    if (rank == 0u) {
        auto *h_bf16 = (uint16_t *)DS_L1_X_ACT_ADDR;
        for (uint32_t ot = 0u; ot < DS_MOE_HIDDEN_TILES_CHIP; ++ot) {
            for (uint32_t r = 0u; r < 32u; ++r) {
                float s1 = 0.0f;
                float s3 = 0.0f;
                for (uint32_t kc = 0u; kc < 10u; ++kc) {
                    const auto *p1 = (const float *)(DS_L1_SCRATCH_ADDR + (ot * 10u + kc) * 128u);
                    const auto *p3 = (const float *)(DS_L1_SCRATCH_ADDR + (180u + ot * 10u + kc) * 128u);
                    s1 += p1[r];
                    s3 += p3[r];
                }
                h_bf16[ot * 32u + r] = ds_math::f32_to_bf16(ds_math::fast_silu(s1) * s3);
            }
        }
        FENCE();
        noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, DS_MOE_HIDDEN_CHIP * 2u, false);
    }
    sync_chip();

    // Phase 2A: w2 pages 360..519 (160 out tiles x input tiles 0..15 = h[0..511])
    for (uint32_t q = rank; q < 160u; q += nc) {
        run_mxfp4_page_mvmul(slot_dram_addr, 360u + q, 0u, DS_L1_X_ACT_ADDR);
        const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + q * 128u;
        if (rank == 0u) {
            memcpy((void *)dst_lead, (const void *)DS_L1_OUT_RING_ADDR, 128u);
        } else {
            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_OUT_RING_ADDR, 128u);
        }
    }

    // Phase 2B: w2 pages 520..539 (20 pages x 8 out tiles x input tiles 16..17 = h[512..575])
    for (uint32_t r = rank; r < 20u; r += nc) {
        run_mxfp4_page_mvmul(slot_dram_addr, 520u + r, 1u, DS_L1_X_ACT_ADDR + 512u * 2u);
        const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + 20480u + r * 1024u;
        if (rank == 0u) {
            memcpy((void *)dst_lead, (const void *)DS_L1_OUT_RING_ADDR, 1024u);
        } else {
            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_OUT_RING_ADDR, 1024u);
        }
    }
    sync_chip();

    // Combine w2[0..511] + w2[512..575] -> DS_L1_OUT_RING_ADDR + 4-chip ERISC1 All-Reduce
    if (rank == 0u) {
        const auto *pa = (const float *)DS_L1_SCRATCH_ADDR;
        const auto *pb = (const float *)(DS_L1_SCRATCH_ADDR + 20480u);
        auto *out = (float *)DS_L1_OUT_RING_ADDR;
        for (uint32_t i = 0u; i < DS_DIM; ++i) {
            out[i] = pa[i] + pb[i];
        }
        FENCE();
        if (c.num_chips > 1u) {
            erisc_all_reduce_f32_lead(DS_L1_OUT_RING_ADDR, DS_DIM);
        }
    }
    sync_chip();
}

// ============================================================================
// Stage-3A/3B: Full Real DeepSeek-V4.1-Flash 1..40-Layer Decode
//   Exact match to DeepSeek-V4.1-Flash-1214/inference/model.py::Block.forward:
//     0. Optional Engram residual injection (layers 1 & 14)
//     1. Pre-Attn Sinkhorn hc_attn (20-iter Sinkhorn-Knopp) + hc_pre + attn_norm
//     2. MLA SWA-128 (+ Far-KV Compressor/Cache for l >= 2) Attention + ERISC1 AR + hc_post
//     3. Pre-FFN Sinkhorn hc_ffn + hc_pre(attn_pre) + ffn_norm
//     4. Router [384, 5120] BFP8 -> sqrt(softplus) + bias -> Top-6 (*1.5) -> router_seq
//     5. Shared Expert (w1/w3/SwiGLU-clamp10/w2) overlapped with host PCIe DMA
//     6. Wait slots_ready_seq -> Fused 6-Expert Parallel MXFP4 SwiGLU (108/120/120 cores!)
//        -> single 4-chip ERISC1 All-Reduce -> hc_post
//     7. Optional Final Collapse + RMSNorm + 4-Chip LM Head ([32320, 5120]/chip) + Argmax
// ============================================================================

[[gnu::noinline, gnu::optimize("Os")]] static void run_hc_mixes_and_norm(uint32_t hc_dram_addr,
                                                                          const float pre_in[4],
                                                                          float pre_out[4],
                                                                          float post_out[4],
                                                                          float comb_out[16],
                                                                          uint32_t out_bf16_l1) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    constexpr uint32_t kRowBytes = 20480u * 4u;     // 81,920 B
    constexpr uint32_t kSliceBytes = 4096u * 4u;    // 16,384 B (5 slices/row)
    constexpr uint32_t kFnChBytes = 3u * kRowBytes; // 245,760 B

    // Broadcast 4-stream BF16 residual x[4][5120] (40 KiB) from Lead Core 0 to all cores
    if (rank == 0u) {
        noc0_mcast_all(DS_L1_X_STREAMS_ADDR, DS_L1_X_STREAMS_ADDR, 4u * DS_DIM * 2u, false);
    }
    sync_chip();

    // Parallel FP32 matvec: 24 rows x 5 slices = 120 tasks (1 task/core on 120-core p300c)
    const auto *x_flat = (const uint16_t *)DS_L1_X_STREAMS_ADDR;
    for (uint32_t task = rank; task < 120u; task += nc) {
        const uint32_t r = task / 5u;
        const uint32_t part = task - r * 5u;
        const uint32_t ch = r & 7u;
        const uint32_t dram_off = hc_dram_addr + (r >> 3) * kRowBytes + part * kSliceBytes;
        noc0_read_sync(c.dram_noc0[ch], dram_off, DS_L1_MXFP4_EXP_ADDR, kSliceBytes);

        const auto *fn_s = (const float *)DS_L1_MXFP4_EXP_ADDR;
        const uint32_t col0 = part * 4096u;
        float dot = 0.0f;
        float sq = 0.0f;
        if (r == 0u) {
            for (uint32_t i = 0u; i < 4096u; ++i) {
                const float xv = ds_math::bf16_to_f32(x_flat[col0 + i]);
                dot += fn_s[i] * xv;
                sq += xv * xv;
            }
        } else {
            for (uint32_t i = 0u; i < 4096u; ++i) {
                dot += fn_s[i] * ds_math::bf16_to_f32(x_flat[col0 + i]);
            }
        }
        auto *tmp16 = (volatile uint32_t *)DS_L1_SCALAR_ADDR;
        tmp16[0] = ds_math::f2u(dot);
        tmp16[1] = ds_math::f2u(sq);
        tmp16[2] = 0u;
        tmp16[3] = 0u;
        FENCE();
        const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + task * 16u;
        if (rank == 0u) {
            memcpy((void *)dst_lead, (const void *)DS_L1_SCALAR_ADDR, 16u);
        } else {
            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_SCALAR_ADDR, 16u);
        }
    }
    sync_chip();

    if (rank == 0u) {
        // Load norm[5120] FP32 (8 x 2,560 B) and scale[3]+base[24] (128 B on ch 0)
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            noc0_read_sync(c.dram_noc0[ch], hc_dram_addr + kFnChBytes, DS_L1_NORM_W_ADDR + ch * 2560u, 2560u);
        }
        noc0_read_sync(c.dram_noc0[0], hc_dram_addr + kFnChBytes + 2560u, DS_L1_SCALAR_ADDR + 128u, 128u);
        const auto *hc_meta = (const float *)(DS_L1_SCALAR_ADDR + 128u);
        const float *scale = hc_meta;
        const float *base = hc_meta + 3u;

        float total_sq_flat = 0.0f;
        for (uint32_t part = 0u; part < 5u; ++part) {
            total_sq_flat += ds_math::u2f(*(const volatile uint32_t *)(DS_L1_SCRATCH_ADDR + part * 16u + 4u));
        }
        const float rsqrt_flat = ds_math::fast_rsqrt(total_sq_flat * (1.0f / 20480.0f) + 1.0e-20f);

        float mixes[24];
        for (uint32_t r = 0u; r < 24u; ++r) {
            float acc = 0.0f;
            for (uint32_t part = 0u; part < 5u; ++part) {
                acc += ds_math::u2f(*(const volatile uint32_t *)(DS_L1_SCRATCH_ADDR + (r * 5u + part) * 16u));
            }
            mixes[r] = acc * rsqrt_flat;
        }

        // Exact hc_split_sinkhorn (20 iterations, hc_eps = 1e-6f)
        constexpr float kHcEps = 1.0e-6f;
        for (uint32_t i = 0u; i < 4u; ++i) {
            pre_out[i] = ds_math::fast_sigmoid(mixes[i] * scale[0] + base[i]) + kHcEps;
            post_out[i] = 2.0f * ds_math::fast_sigmoid(mixes[4u + i] * scale[1] + base[4u + i]);
        }
        for (uint32_t i = 0u; i < 4u; ++i) {
            float m[4];
            float mx = -1.0e30f;
            for (uint32_t j = 0u; j < 4u; ++j) {
                m[j] = mixes[8u + i * 4u + j] * scale[2] + base[8u + i * 4u + j];
                if (m[j] > mx) {
                    mx = m[j];
                }
            }
            float esum = 0.0f;
            for (uint32_t j = 0u; j < 4u; ++j) {
                m[j] = ds_math::fast_exp(m[j] - mx);
                esum += m[j];
            }
            const float inv_e = ds_math::fast_rcp(esum);
            for (uint32_t j = 0u; j < 4u; ++j) {
                comb_out[i * 4u + j] = m[j] * inv_e + kHcEps;
            }
        }
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float cs = comb_out[j] + comb_out[4u + j] + comb_out[8u + j] + comb_out[12u + j] + kHcEps;
            const float inv_c = ds_math::fast_rcp(cs);
            for (uint32_t i = 0u; i < 4u; ++i) {
                comb_out[i * 4u + j] *= inv_c;
            }
        }
        for (uint32_t iter = 0u; iter < 19u; ++iter) {
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float rs = comb_out[i * 4u] + comb_out[i * 4u + 1u] + comb_out[i * 4u + 2u] +
                                 comb_out[i * 4u + 3u] + kHcEps;
                const float inv_r = ds_math::fast_rcp(rs);
                for (uint32_t j = 0u; j < 4u; ++j) {
                    comb_out[i * 4u + j] *= inv_r;
                }
            }
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float cs = comb_out[j] + comb_out[4u + j] + comb_out[8u + j] + comb_out[12u + j] + kHcEps;
                const float inv_c = ds_math::fast_rcp(cs);
                for (uint32_t i = 0u; i < 4u; ++i) {
                    comb_out[i * 4u + j] *= inv_c;
                }
            }
        }

        // hc_pre(x_streams, pre_in) -> BF16 -> RMSNorm(eps=1e-20) -> out_bf16_l1
        const auto *s0 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 0u * DS_DIM * 2u);
        const auto *s1 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 1u * DS_DIM * 2u);
        const auto *s2 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 2u * DS_DIM * 2u);
        const auto *s3 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 3u * DS_DIM * 2u);
        auto *tmp_f32 = (float *)DS_L1_SCRATCH_ADDR;
        float sum_sq = 0.0f;
        for (uint32_t d = 0u; d < DS_DIM; ++d) {
            const float v = pre_in[0] * ds_math::bf16_to_f32(s0[d]) + pre_in[1] * ds_math::bf16_to_f32(s1[d]) +
                            pre_in[2] * ds_math::bf16_to_f32(s2[d]) + pre_in[3] * ds_math::bf16_to_f32(s3[d]);
            const float vb = ds_math::bf16_to_f32(ds_math::f32_to_bf16(v));
            tmp_f32[d] = vb;
            sum_sq += vb * vb;
        }
        const float inv_rms = ds_math::fast_rsqrt(sum_sq * (1.0f / float(DS_DIM)) + 1.0e-20f);
        const auto *nw = (const float *)DS_L1_NORM_W_ADDR;
        auto *out_bf16 = (uint16_t *)out_bf16_l1;
        for (uint32_t d = 0u; d < DS_DIM; ++d) {
            out_bf16[d] = ds_math::f32_to_bf16(tmp_f32[d] * inv_rms * nw[d]);
        }
        FENCE();
    }
    sync_chip();
}

[[gnu::noinline, gnu::optimize("Os")]] static void apply_hc_post_lead(const float *y_sublayer,
                                                                       const float post[4],
                                                                       const float comb[16]) {
    auto *s0 = (uint16_t *)(DS_L1_X_STREAMS_ADDR + 0u * DS_DIM * 2u);
    auto *s1 = (uint16_t *)(DS_L1_X_STREAMS_ADDR + 1u * DS_DIM * 2u);
    auto *s2 = (uint16_t *)(DS_L1_X_STREAMS_ADDR + 2u * DS_DIM * 2u);
    auto *s3 = (uint16_t *)(DS_L1_X_STREAMS_ADDR + 3u * DS_DIM * 2u);
    for (uint32_t d = 0u; d < DS_DIM; ++d) {
        const float r0 = ds_math::bf16_to_f32(s0[d]);
        const float r1 = ds_math::bf16_to_f32(s1[d]);
        const float r2 = ds_math::bf16_to_f32(s2[d]);
        const float r3 = ds_math::bf16_to_f32(s3[d]);
        const float yd = ds_math::bf16_to_f32(ds_math::f32_to_bf16(y_sublayer[d]));
        const float o0 = post[0] * yd + comb[0] * r0 + comb[4] * r1 + comb[8] * r2 + comb[12] * r3;
        const float o1 = post[1] * yd + comb[1] * r0 + comb[5] * r1 + comb[9] * r2 + comb[13] * r3;
        const float o2 = post[2] * yd + comb[2] * r0 + comb[6] * r1 + comb[10] * r2 + comb[14] * r3;
        const float o3 = post[3] * yd + comb[3] * r0 + comb[7] * r1 + comb[11] * r2 + comb[15] * r3;
        s0[d] = ds_math::f32_to_bf16(o0);
        s1[d] = ds_math::f32_to_bf16(o1);
        s2[d] = ds_math::f32_to_bf16(o2);
        s3[d] = ds_math::f32_to_bf16(o3);
    }
    FENCE();
}

static constexpr float kFarInvFreq[32] = {
    1.000000000e+00f, 6.876560450e-01f, 4.728707969e-01f, 3.251724541e-01f,
    2.236067951e-01f, 1.537645608e-01f, 1.057371199e-01f, 7.271077484e-02f,
    5.000000075e-02f, 3.438280150e-02f, 2.364354022e-02f, 1.625862345e-02f,
    1.118034031e-02f, 7.688228041e-03f, 5.286856554e-03f, 3.635538509e-03f,
    2.265624935e-03f, 1.396801323e-03f, 8.496897062e-04f, 5.080819828e-04f,
    2.969777852e-04f, 1.681799768e-04f, 9.086784121e-05f, 4.544423064e-05f,
    1.953125320e-05f, 5.372312444e-06f, 3.694303359e-06f, 2.540409696e-06f,
    1.746928206e-06f, 1.201285613e-06f, 8.260713003e-07f, 5.680529398e-07f,
};

static inline void compute_rope_sincos(uint32_t pos, bool use_far_rope, float cos32[32], float sin32[32]) {
    if (pos == 0u) {
        for (uint32_t j = 0u; j < 32u; ++j) {
            cos32[j] = 1.0f;
            sin32[j] = 0.0f;
        }
        return;
    }
    const float pos_f = float(pos);
    if (use_far_rope) {
        for (uint32_t j = 0u; j < 32u; ++j) {
            ds_math::fast_sincos(pos_f * kFarInvFreq[j], sin32[j], cos32[j]);
        }
    } else {
        float inv_freq = 1.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            ds_math::fast_sincos(pos_f * inv_freq, sin32[j], cos32[j]);
            inv_freq *= 0.7498942093324559f; // 10000^(-1/32)
        }
    }
}

static inline void apply_rope_64(float *vec64, const float cos32[32], const float sin32[32], bool inverse) {
    for (uint32_t j = 0u; j < 32u; ++j) {
        const float x0 = vec64[2u * j];
        const float x1 = vec64[2u * j + 1u];
        const float c = cos32[j];
        const float s = inverse ? -sin32[j] : sin32[j];
        vec64[2u * j] = x0 * c - x1 * s;
        vec64[2u * j + 1u] = x0 * s + x1 * c;
    }
}

// ============================================================================
// Stage-3B Fused 6-Expert MXFP4 Parallel SwiGLU (108/120/120 Core Utilization)
//   Phase 1 : 108 cores each own (expert_k = task/18, out_tile = task%18),
//             running 10 w1 + 10 w3 pages + SwiGLU(limit=10) * weight locally -> 64 B BF16!
//   Phase 2A: 120 cores each run 8 w2[0..511] pages (960/120 = exact 100% balance!).
//   Phase 2B: 120 cores each run 1 w2[512..575] page (120/120 = exact 100% balance!).
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_mxfp4_6experts_fused(uint32_t x_in_l1,
                                                                             uint32_t acc_lead_f32_l1) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const volatile DsStepMailbox &mb = step_mb();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;

    // Phase 1: 6 x 18 = 108 (expert_k, out_tile) tasks in parallel!
    for (uint32_t task = rank; task < 108u; task += nc) {
        const uint32_t k = task / 18u;
        const uint32_t ot = task - k * 18u;
        const uint32_t slot_addr = mb.slot_addrs[k];
        auto *h_stg = (uint16_t *)(DS_L1_HC4_STREAMS_ADDR + 256u);

        if ((mb.missing_mask & (1u << k)) != 0u || slot_addr == 0u) {
            for (uint32_t r = 0u; r < 32u; ++r) {
                h_stg[r] = 0u;
            }
        } else {
            auto *s1 = (float *)(DS_L1_HC4_STREAMS_ADDR + 0u);
            auto *s3 = (float *)(DS_L1_HC4_STREAMS_ADDR + 128u);
            for (uint32_t r = 0u; r < 32u; ++r) {
                s1[r] = 0.0f;
                s3[r] = 0.0f;
            }
            for (uint32_t kc = 0u; kc < 10u; ++kc) {
                run_mxfp4_page_mvmul(slot_addr, ot * 10u + kc, 0u, x_in_l1 + kc * 512u * 2u);
                const auto *o1 = (const float *)DS_L1_OUT_RING_ADDR;
                for (uint32_t r = 0u; r < 32u; ++r) {
                    s1[r] += o1[r];
                }
                run_mxfp4_page_mvmul(slot_addr, 180u + ot * 10u + kc, 0u, x_in_l1 + kc * 512u * 2u);
                const auto *o3 = (const float *)DS_L1_OUT_RING_ADDR;
                for (uint32_t r = 0u; r < 32u; ++r) {
                    s3[r] += o3[r];
                }
            }
            const float w_k = mb.router_weights[0][k];
            for (uint32_t r = 0u; r < 32u; ++r) {
                float gv = s1[r];
                float uv = s3[r];
                if (gv > 10.0f) {
                    gv = 10.0f;
                }
                if (uv > 10.0f) {
                    uv = 10.0f;
                } else if (uv < -10.0f) {
                    uv = -10.0f;
                }
                h_stg[r] = ds_math::f32_to_bf16(ds_math::fast_silu(gv) * uv * w_k);
            }
        }
        FENCE();
        const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + task * 64u;
        if (rank == 0u) {
            memcpy((void *)dst_lead, (const void *)h_stg, 64u);
        } else {
            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_HC4_STREAMS_ADDR + 256u, 64u);
        }
    }
    sync_chip();

    // Broadcast h_all[6][576] BF16 (6,912 B) to DS_L1_ATTN_ACT_ADDR on all cores
    if (rank == 0u) {
        memcpy((void *)DS_L1_ATTN_ACT_ADDR, (const void *)DS_L1_SCRATCH_ADDR, 6912u);
        FENCE();
        noc0_mcast_all(DS_L1_ATTN_ACT_ADDR, DS_L1_ATTN_ACT_ADDR, 6912u, false);
    }
    sync_chip();

    // Phase 2A: w2[0..511] across all 6 experts = 960 pages (8 pages/core on 120 cores!)
    for (uint32_t task = rank; task < 960u; task += nc) {
        const uint32_t k = task / 160u;
        const uint32_t q = task - k * 160u;
        const uint32_t slot_addr = mb.slot_addrs[k];
        if ((mb.missing_mask & (1u << k)) != 0u || slot_addr == 0u) {
            memset((void *)DS_L1_OUT_RING_ADDR, 0, 128u);
        } else {
            run_mxfp4_page_mvmul(slot_addr, 360u + q, 0u, DS_L1_ATTN_ACT_ADDR + k * 1152u);
        }
        const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + task * 128u;
        if (rank == 0u) {
            memcpy((void *)dst_lead, (const void *)DS_L1_OUT_RING_ADDR, 128u);
        } else {
            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_OUT_RING_ADDR, 128u);
        }
    }
    sync_chip();

    if (rank == 0u) {
        auto *acc = (float *)acc_lead_f32_l1;
        for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
            const auto *pa = (const float *)(DS_L1_SCRATCH_ADDR + k * 20480u);
            for (uint32_t i = 0u; i < DS_DIM; ++i) {
                acc[i] += pa[i];
            }
        }
        FENCE();
    }
    sync_chip();

    // Phase 2B: w2[512..575] across all 6 experts = 120 pages (1 page/core on 120 cores!)
    for (uint32_t task = rank; task < 120u; task += nc) {
        const uint32_t k = task / 20u;
        const uint32_t r = task - k * 20u;
        const uint32_t slot_addr = mb.slot_addrs[k];
        if ((mb.missing_mask & (1u << k)) != 0u || slot_addr == 0u) {
            memset((void *)DS_L1_OUT_RING_ADDR, 0, 1024u);
        } else {
            run_mxfp4_page_mvmul(slot_addr, 520u + r, 1u, DS_L1_ATTN_ACT_ADDR + k * 1152u + 512u * 2u);
        }
        const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + task * 1024u;
        if (rank == 0u) {
            memcpy((void *)dst_lead, (const void *)DS_L1_OUT_RING_ADDR, 1024u);
        } else {
            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_OUT_RING_ADDR, 1024u);
        }
    }
    sync_chip();

    if (rank == 0u) {
        auto *acc = (float *)acc_lead_f32_l1;
        for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
            const auto *pb = (const float *)(DS_L1_SCRATCH_ADDR + k * 20480u);
            for (uint32_t i = 0u; i < DS_DIM; ++i) {
                acc[i] += pb[i];
            }
        }
        FENCE();
    }
    sync_chip();
}

// ============================================================================
// Stage-3B Engram Residual Injection (Layers 1 and 14)
//   Reads host-staged [6144] BF16 lookup row from c.embed_in_dram_addr (+0 for L1, +16384 for L14),
//   projects through engram.wkv ([25600, 6144] BFP8_STRIP -> 4 keys + 1 value), computes
//   per-stream signed-sqrt sigmoid gate, and adds gate[s] * value to DS_L1_X_STREAMS_ADDR.
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_engram_layer(uint32_t layer_idx) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const volatile DsLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;

    if (rank == 0u) {
        const uint32_t row_off = (layer_idx == 14u) ? 16384u : 0u;
        noc0_read_sync(c.dram_noc0[0], c.embed_in_dram_addr + row_off, DS_L1_ATTN_ACT_ADDR, 12288u);
    }
    sync_chip();

    constexpr uint32_t kPartChStride = 40u * (6144u / 16u) * 272u; // 40 strips/ch * 104,448 B
    constexpr float kInvSqrtDim = 0.013975424859373686f;           // 5120^-0.5
    float gates[4] = {};

    for (uint32_t s = 0u; s < 4u; ++s) {
        run_bfp8_mvmul_generic(ld.engram_wkv_addr + s * kPartChStride, DS_DIM, 6144u, DS_L1_ATTN_ACT_ADDR,
                               DS_L1_OUT_RING_ADDR, false);
        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], ld.engram_gate_addr + s * DS_DIM * 4u, DS_L1_NORM_W_ADDR, DS_DIM * 4u);
            const auto *xs = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + s * DS_DIM * 2u);
            const auto *ks = (const float *)DS_L1_OUT_RING_ADDR;
            const auto *ws = (const float *)DS_L1_NORM_W_ADDR;
            float sq_x = 0.0f;
            float sq_k = 0.0f;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < DS_DIM; ++d) {
                const float xv = ds_math::bf16_to_f32(xs[d]);
                const float kv = ks[d];
                sq_x += xv * xv;
                sq_k += kv * kv;
                dot += xv * ws[d] * kv;
            }
            const float rstd_x = ds_math::fast_rsqrt(sq_x * (1.0f / float(DS_DIM)) + 1.0e-20f);
            const float rstd_k = ds_math::fast_rsqrt(sq_k * (1.0f / float(DS_DIM)) + 1.0e-20f);
            const float fit = dot * rstd_x * rstd_k * kInvSqrtDim;
            const float af = (fit >= 0.0f) ? fit : -fit;
            const float clamped = (af > 1.0e-6f) ? af : 1.0e-6f;
            const float sqf = ds_math::fast_sqrt(clamped);
            gates[s] = ds_math::fast_sigmoid((fit >= 0.0f) ? sqf : -sqf);
        }
        sync_chip();
    }

    // Value projection (part 4) -> add gate[s] * value to all 4 streams
    run_bfp8_mvmul_generic(ld.engram_wkv_addr + 4u * kPartChStride, DS_DIM, 6144u, DS_L1_ATTN_ACT_ADDR,
                           DS_L1_OUT_RING_ADDR, false);
    if (rank == 0u) {
        const auto *val = (const float *)DS_L1_OUT_RING_ADDR;
        for (uint32_t s = 0u; s < 4u; ++s) {
            auto *xs = (uint16_t *)(DS_L1_X_STREAMS_ADDR + s * DS_DIM * 2u);
            const float gs = gates[s];
            for (uint32_t d = 0u; d < DS_DIM; ++d) {
                xs[d] = ds_math::f32_to_bf16(ds_math::bf16_to_f32(xs[d]) + gs * val[d]);
            }
        }
        FENCE();
    }
    sync_chip();
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_layer_attn(uint32_t layer_idx, uint32_t pos) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const volatile DsLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const bool use_far_rope = (layer_idx >= 2u);
    const bool is_far_src = (ld.flags & DS_LAYER_FLAG_HAS_FAR_SRC) != 0u;
    const bool is_ratio2 = (ld.flags & DS_LAYER_FLAG_FAR_RATIO2) != 0u;

    // 0. Optional Far-KV Compressor (layers 2, 8, 14, 20)
    if (is_far_src) {
        constexpr uint32_t kCompMatCh = 4u * (DS_DIM / 16u) * 272u; // 348,160 B/ch
        run_bfp8_mvmul_generic(ld.far_proj_addr, DS_HEAD_DIM, DS_DIM, DS_L1_H_NORM_ADDR, DS_L1_Q_F32_ADDR, false);
        if (is_ratio2) {
            run_bfp8_mvmul_generic(ld.far_proj_addr + kCompMatCh, DS_HEAD_DIM, DS_DIM, DS_L1_H_NORM_ADDR,
                                   DS_L1_OUT_RING_ADDR, false);
            if (rank == 0u) {
                const uint32_t norm_dram = ld.far_proj_addr + 2u * kCompMatCh;
                const uint32_t half_dram = norm_dram + DS_HEAD_DIM * 4u;
                if ((pos & 1u) == 0u) {
                    memcpy((void *)DS_L1_SCRATCH_ADDR, (const void *)DS_L1_Q_F32_ADDR, DS_HEAD_DIM * 4u);
                    memcpy((void *)(DS_L1_SCRATCH_ADDR + DS_HEAD_DIM * 4u), (const void *)DS_L1_OUT_RING_ADDR,
                           DS_HEAD_DIM * 4u);
                    FENCE();
                    noc0_write_sync(c.dram_noc0[0], half_dram, DS_L1_SCRATCH_ADDR, DS_HEAD_DIM * 8u);
                } else {
                    noc0_read_sync(c.dram_noc0[0], half_dram, DS_L1_SCRATCH_ADDR, DS_HEAD_DIM * 8u);
                    noc0_read_sync(c.dram_noc0[0], norm_dram, DS_L1_NORM_W_ADDR, DS_HEAD_DIM * 4u);
                    const auto *kv_prev = (const float *)DS_L1_SCRATCH_ADDR;
                    const auto *gt_prev = (const float *)(DS_L1_SCRATCH_ADDR + DS_HEAD_DIM * 4u);
                    const auto *kv_cur = (const float *)DS_L1_Q_F32_ADDR;
                    const auto *gt_cur = (const float *)DS_L1_OUT_RING_ADDR;
                    const auto *cnw = (const float *)DS_L1_NORM_W_ADDR;
                    auto *pooled = (float *)(DS_L1_SCRATCH_ADDR + 0x2000u);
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
                    compute_rope_sincos(pos - 1u, true, fc, fs);
                    apply_rope_64(pooled + 448u, fc, fs, false);
                    auto *stg = (uint16_t *)(DS_L1_SCRATCH_ADDR + 0x3000u);
                    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                        stg[d] = ds_math::f32_to_bf16(pooled[d]);
                    }
                    FENCE();
                    const uint32_t fslot = pos >> 1;
                    noc0_write_sync(c.dram_noc0[fslot & 7u], ld.far_kv_addr + (fslot >> 3) * 1024u,
                                    DS_L1_SCRATCH_ADDR + 0x3000u, 1024u);
                }
            }
            sync_chip();
        } else {
            // ratio == 1 (layer 20): norm(wkv(x)) -> Far-RoPE(pos) -> far_kv_addr[pos]
            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[0], ld.far_proj_addr + kCompMatCh, DS_L1_NORM_W_ADDR, DS_HEAD_DIM * 4u);
                const auto *kv_cur = (const float *)DS_L1_Q_F32_ADDR;
                const auto *cnw = (const float *)DS_L1_NORM_W_ADDR;
                auto *lat = (float *)(DS_L1_SCRATCH_ADDR + 0x2000u);
                float sq = 0.0f;
                for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                    const float v = ds_math::bf16_to_f32(ds_math::f32_to_bf16(kv_cur[d]));
                    lat[d] = v;
                    sq += v * v;
                }
                const float inv_rms = ds_math::fast_rsqrt(sq * (1.0f / float(DS_HEAD_DIM)) + 1.0e-20f);
                for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                    lat[d] = lat[d] * inv_rms * cnw[d];
                }
                float fc[32], fs[32];
                compute_rope_sincos(pos, true, fc, fs);
                apply_rope_64(lat + 448u, fc, fs, false);
                auto *stg = (uint16_t *)(DS_L1_SCRATCH_ADDR + 0x3000u);
                for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                    stg[d] = ds_math::f32_to_bf16(lat[d]);
                }
                FENCE();
                noc0_write_sync(c.dram_noc0[pos & 7u], ld.far_kv_addr + (pos >> 3) * 1024u,
                                DS_L1_SCRATCH_ADDR + 0x3000u, 1024u);
            }
            sync_chip();
        }
    }

    // 1. Load attn_meta (q_norm[1280] + kv_norm[512] + attn_sink[64] = 7,424 B) on Lead Core 0
    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], ld.attn_meta_addr, DS_L1_ATTN_META_ADDR, 7424u);
    }

    // 2. q_a = h_attn @ wq_a^T ([1280, 5120]) -> q_norm -> BF16 qr[1280] at DS_L1_ATTN_ACT_ADDR
    run_bfp8_mvmul_generic(ld.attn_wq_a_addr, 1280u, DS_DIM, DS_L1_H_NORM_ADDR, DS_L1_OUT_RING_ADDR, false);
    if (rank == 0u) {
        const auto *qa = (const float *)DS_L1_OUT_RING_ADDR;
        const auto *qn_w = (const float *)DS_L1_ATTN_META_ADDR;
        auto *qr_bf16 = (uint16_t *)DS_L1_ATTN_ACT_ADDR;
        float sq = 0.0f;
        for (uint32_t i = 0u; i < 1280u; ++i) {
            const float v = ds_math::bf16_to_f32(ds_math::f32_to_bf16(qa[i]));
            sq += v * v;
        }
        const float inv_rms = ds_math::fast_rsqrt(sq * (1.0f / 1280.0f) + 1.0e-20f);
        for (uint32_t i = 0u; i < 1280u; ++i) {
            const float v = ds_math::bf16_to_f32(ds_math::f32_to_bf16(qa[i]));
            qr_bf16[i] = ds_math::f32_to_bf16(v * inv_rms * qn_w[i]);
        }
        FENCE();
    }
    sync_chip();

    // 3. q_b = qr @ wq_b^T ([8192, 1280]/chip -> 16 heads x 512) -> DS_L1_Q_F32_ADDR (32 KiB)
    run_bfp8_mvmul_generic(ld.attn_wq_b_addr, 8192u, 1280u, DS_L1_ATTN_ACT_ADDR, DS_L1_Q_F32_ADDR, false);

    // 4. kv = h_attn @ wkv^T ([512, 5120]) -> kv_norm -> RoPE -> SWA-128 (+ Far-KV) -> 16-head Attention
    run_bfp8_mvmul_generic(ld.attn_wkv_addr, 512u, DS_DIM, DS_L1_H_NORM_ADDR, DS_L1_OUT_RING_ADDR, false);

    if (rank == 0u) {
        float cos32[32];
        float sin32[32];
        compute_rope_sincos(pos, use_far_rope, cos32, sin32);

        // kv_norm + RoPE -> write BF16 kv[512] (1,024 B) into DRAM SWA ring slot (pos % 160)
        const auto *kv_raw = (const float *)DS_L1_OUT_RING_ADDR;
        const auto *kvn_w = (const float *)(DS_L1_ATTN_META_ADDR + 1280u * 4u);
        auto *kv_cur = (float *)(DS_L1_SCRATCH_ADDR + 0x1000u);
        float sq = 0.0f;
        for (uint32_t i = 0u; i < 512u; ++i) {
            const float v = ds_math::bf16_to_f32(ds_math::f32_to_bf16(kv_raw[i]));
            kv_cur[i] = v;
            sq += v * v;
        }
        const float inv_rms = ds_math::fast_rsqrt(sq * (1.0f / 512.0f) + 1.0e-20f);
        for (uint32_t i = 0u; i < 512u; ++i) {
            kv_cur[i] = kv_cur[i] * inv_rms * kvn_w[i];
        }
        apply_rope_64(kv_cur + 448u, cos32, sin32, false);

        auto *kv_bf16_stg = (uint16_t *)DS_L1_SCRATCH_ADDR;
        for (uint32_t i = 0u; i < 512u; ++i) {
            kv_bf16_stg[i] = ds_math::f32_to_bf16(kv_cur[i]);
        }
        FENCE();
        const uint32_t cur_slot = pos % DS_SWA_RING;
        noc0_write_sync(c.dram_noc0[cur_slot & 7u], ld.swa_ring_addr + (cur_slot >> 3) * 1024u, DS_L1_SCRATCH_ADDR,
                        1024u);

        // Read valid SWA positions [t_start .. pos] (+ Far-KV positions for layers >= 2) into KV_RING_L1
        const uint32_t t_start = (pos >= (DS_SWA_WINDOW - 1u)) ? (pos - (DS_SWA_WINDOW - 1u)) : 0u;
        const uint32_t n_swa = pos - t_start + 1u;
        const uint32_t kv_ring_l1 = DS_L1_SCRATCH_ADDR + 0x10000u;
        for (uint32_t k = 0u; k < n_swa; ++k) {
            const uint32_t sl = (t_start + k) % DS_SWA_RING;
            noc0_read_sync(c.dram_noc0[sl & 7u], ld.swa_ring_addr + (sl >> 3) * 1024u, kv_ring_l1 + k * 1024u, 1024u);
        }
        uint32_t n_kv = n_swa;
        if (layer_idx >= 2u) {
            const uint32_t src_l = (layer_idx < 8u) ? 2u : (layer_idx < 14u) ? 8u : (layer_idx < 20u) ? 14u : 20u;
            const uint32_t far_addr = layer_desc(src_l).far_kv_addr;
            const uint32_t comp_len = (layer_idx < 20u) ? ((pos + 1u) >> 1) : (pos + 1u);
            const uint32_t max_far = (160u > n_swa) ? (160u - n_swa) : 0u;
            const uint32_t n_far = (comp_len <= max_far) ? comp_len : max_far;
            for (uint32_t fk = 0u; fk < n_far; ++fk) {
                noc0_read_sync(c.dram_noc0[fk & 7u], far_addr + (fk >> 3) * 1024u,
                               kv_ring_l1 + (n_swa + fk) * 1024u, 1024u);
            }
            n_kv += n_far;
        }

        // 16 local heads FP32 SWA-128 (+ Far-KV) attention with attn_sink + inverse RoPE -> BF16 o[16, 512]
        const auto *sinks = (const float *)(DS_L1_ATTN_META_ADDR + (1280u + 512u) * 4u) + c.chip_rank * 16u;
        constexpr float kAttnScale = 0.04419417382415922f; // 512^-0.5
        auto *scores = (float *)(DS_L1_SCRATCH_ADDR + 0x2000u);
        auto *o_h = (float *)(DS_L1_SCRATCH_ADDR + 0x3000u);
        for (uint32_t h = 0u; h < DS_ATTN_HEADS_CHIP; ++h) {
            auto *qh = (float *)(DS_L1_Q_F32_ADDR + h * 512u * 4u);
            for (uint32_t d = 0u; d < 512u; ++d) {
                qh[d] = ds_math::bf16_to_f32(ds_math::f32_to_bf16(qh[d]));
            }
            apply_rope_64(qh + 448u, cos32, sin32, false);

            float top = sinks[h];
            for (uint32_t k = 0u; k < n_kv; ++k) {
                const auto *kvk = (const uint16_t *)(kv_ring_l1 + k * 1024u);
                float dot = 0.0f;
                for (uint32_t d = 0u; d < 512u; ++d) {
                    dot += qh[d] * ds_math::bf16_to_f32(kvk[d]);
                }
                const float sc = dot * kAttnScale;
                scores[k] = sc;
                if (sc > top) {
                    top = sc;
                }
            }
            float total = ds_math::fast_exp(sinks[h] - top);
            for (uint32_t d = 0u; d < 512u; ++d) {
                o_h[d] = 0.0f;
            }
            for (uint32_t k = 0u; k < n_kv; ++k) {
                const float pk = ds_math::fast_exp(scores[k] - top);
                total += pk;
                const auto *kvk = (const uint16_t *)(kv_ring_l1 + k * 1024u);
                for (uint32_t d = 0u; d < 512u; ++d) {
                    o_h[d] += pk * ds_math::bf16_to_f32(kvk[d]);
                }
            }
            const float inv_tot = ds_math::fast_rcp(total);
            for (uint32_t d = 0u; d < 512u; ++d) {
                o_h[d] *= inv_tot;
            }
            apply_rope_64(o_h + 448u, cos32, sin32, true);

            auto *o_dst = (uint16_t *)(DS_L1_ATTN_ACT_ADDR + h * 512u * 2u);
            for (uint32_t d = 0u; d < 512u; ++d) {
                o_dst[d] = ds_math::f32_to_bf16(o_h[d]);
            }
        }
        FENCE();
    }
    sync_chip();

    // 5. Block-diagonal wo_a (2 groups/chip: [1024, 4096] each) -> BF16 o_a[2048] at DS_L1_H_NORM_ADDR
    run_bfp8_mvmul_generic(ld.attn_wo_a_addr, 1024u, 4096u, DS_L1_ATTN_ACT_ADDR, DS_L1_OUT_RING_ADDR, false);
    if (rank == 0u) {
        const auto *src = (const float *)DS_L1_OUT_RING_ADDR;
        auto *dst = (uint16_t *)DS_L1_H_NORM_ADDR;
        for (uint32_t i = 0u; i < 1024u; ++i) {
            dst[i] = ds_math::f32_to_bf16(src[i]);
        }
        FENCE();
    }
    sync_chip();

    run_bfp8_mvmul_generic(ld.attn_wo_a_addr + 8u * (4096u * 17u), 1024u, 4096u, DS_L1_ATTN_ACT_ADDR + 8192u,
                           DS_L1_OUT_RING_ADDR, false);
    if (rank == 0u) {
        const auto *src = (const float *)DS_L1_OUT_RING_ADDR;
        auto *dst = (uint16_t *)(DS_L1_H_NORM_ADDR + 1024u * 2u);
        for (uint32_t i = 0u; i < 1024u; ++i) {
            dst[i] = ds_math::f32_to_bf16(src[i]);
        }
        FENCE();
    }
    sync_chip();

    // 6. wo_b ([5120, 2048] RowParallel) + 4-chip ERISC1 All-Reduce -> DS_L1_OUT_RING_ADDR
    run_bfp8_mvmul_generic(ld.attn_wo_b_addr, DS_DIM, 2048u, DS_L1_H_NORM_ADDR, DS_L1_OUT_RING_ADDR, true);
}

// Unified 1..40-Layer Real DeepSeek-V4.1-Flash Decode Engine (used by both DS_OP_UNIT_LAYER0_DECODE & DS_OP_STEP_DECODE_40L)
[[gnu::noinline, gnu::optimize("Os")]] static void run_decode_layers_real(const DsStepMailbox &cmd, uint32_t n_layers,
                                                                           bool run_lm_head) {
    const volatile DsDecodeConfig &c = cfg_ro();
    volatile DsStepMailbox &mb = step_mb();
    const uint32_t rank = c.core_rank;
    const uint32_t pos = cmd.start_pos;
    const bool bypass_host_dma = (cmd.flags & 2u) != 0u;

    const uint32_t t0 = wall_clock();
    g_eth_cycles = 0u;
    uint32_t host_wait_cyc = 0u;

    float cur_pre[4] = {1.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t l = 0u; l < n_layers; ++l) {
        const volatile DsLayerDesc &ld = layer_desc(l);

        // 0. Optional Engram residual injection (layers 1 and 14)
        if ((ld.flags & DS_LAYER_FLAG_HAS_ENGRAM) != 0u) {
            run_engram_layer(l);
        }

        // 1. Pre-Attention Sinkhorn (hc_attn) + hc_pre(cur_pre) + attn_norm -> DS_L1_H_NORM_ADDR
        float attn_pre[4] = {};
        float attn_post[4] = {};
        float attn_comb[16] = {};
        run_hc_mixes_and_norm(ld.hc_attn_addr, cur_pre, attn_pre, attn_post, attn_comb, DS_L1_H_NORM_ADDR);

        // 2. MLA SWA-128 (+ Far-KV for l >= 2) Attention + 4-chip ERISC1 All-Reduce -> DS_L1_OUT_RING_ADDR
        run_layer_attn(l, pos);

        // 3. Post-Attention Sinkhorn residual update on Lead Core 0
        if (rank == 0u) {
            apply_hc_post_lead((const float *)DS_L1_OUT_RING_ADDR, attn_post, attn_comb);
        }
        sync_chip();

        // 4. Pre-FFN Sinkhorn (hc_ffn) + hc_pre(attn_pre) + ffn_norm -> DS_L1_H_NORM_ADDR
        float ffn_pre[4] = {};
        float ffn_post[4] = {};
        float ffn_comb[16] = {};
        run_hc_mixes_and_norm(ld.hc_ffn_addr, attn_pre, ffn_pre, ffn_post, ffn_comb, DS_L1_H_NORM_ADDR);

        // 5. Router [384, 5120] BFP8 MVMUL -> sqrt(softplus) + router_bias -> Top-6 (*1.5) -> router_seq
        run_bfp8_mvmul_generic(ld.router_gate_addr, DS_NUM_EXPERTS, DS_DIM, DS_L1_H_NORM_ADDR, DS_L1_OUT_RING_ADDR,
                               false);

        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], ld.router_bias_addr, DS_L1_RTR_BIAS_ADDR, DS_NUM_EXPERTS * 4u);
            const auto *logits = (const float *)DS_L1_OUT_RING_ADDR;
            const auto *bias = (const float *)DS_L1_RTR_BIAS_ADDR;

            auto *scores = (float *)(DS_L1_SCRATCH_ADDR + 0x1000u);
            auto *ranked = (float *)(DS_L1_SCRATCH_ADDR + 0x2000u);
            auto *picked = (uint8_t *)(DS_L1_SCRATCH_ADDR + 0x3000u);
            for (uint32_t e = 0u; e < DS_NUM_EXPERTS; ++e) {
                const float sc = ds_math::fast_sqrt(ds_math::fast_softplus(logits[e]));
                scores[e] = sc;
                ranked[e] = sc + bias[e];
                picked[e] = 0u;
            }

            uint16_t top_ids[DS_TOP_K] = {};
            for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                uint32_t best_e = 0u;
                float best_v = -1.0e30f;
                for (uint32_t e = 0u; e < DS_NUM_EXPERTS; ++e) {
                    if (picked[e] == 0u && ranked[e] > best_v) {
                        best_v = ranked[e];
                        best_e = e;
                    }
                }
                picked[best_e] = 1u;
                top_ids[k] = uint16_t(best_e);
            }
            for (uint32_t i = 0u; i < DS_TOP_K; ++i) {
                for (uint32_t j = i + 1u; j < DS_TOP_K; ++j) {
                    if (top_ids[j] < top_ids[i]) {
                        const uint16_t t = top_ids[i];
                        top_ids[i] = top_ids[j];
                        top_ids[j] = t;
                    }
                }
            }

            float top_w[DS_TOP_K] = {};
            float wsum = 1.0e-20f;
            for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                top_w[k] = scores[top_ids[k]];
                wsum += top_w[k];
            }
            const float w_scale = ds_math::fast_rcp(wsum) * 1.5f;
            for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                top_w[k] *= w_scale;
            }

            const uint32_t rseq = mb.router_seq + 1u;
            mb.router_layer = l;
            mb.num_unique_experts = DS_TOP_K;
            mb.next_layer_hint_cnt = 0u;
            for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                mb.unique_expert_ids[k] = top_ids[k];
                mb.router_picks[0][k] = top_ids[k];
                mb.router_weights[0][k] = top_w[k];
            }
            FENCE();
            mb.router_seq = rseq;
            FENCE();
        }
        sync_chip();

        // 6. Shared Expert (overlaps with host PCIe DMA of the 6 routed experts!)
        run_bfp8_mvmul_generic(ld.shared_w1_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, DS_L1_H_NORM_ADDR, DS_L1_Q_F32_ADDR,
                               false);
        run_bfp8_mvmul_generic(ld.shared_w3_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, DS_L1_H_NORM_ADDR, DS_L1_OUT_RING_ADDR,
                               false);
        if (rank == 0u) {
            const auto *g = (const float *)DS_L1_Q_F32_ADDR;
            const auto *u = (const float *)DS_L1_OUT_RING_ADDR;
            auto *h_sh = (uint16_t *)DS_L1_ATTN_ACT_ADDR;
            for (uint32_t i = 0u; i < DS_MOE_HIDDEN_CHIP; ++i) {
                float gv = g[i];
                float uv = u[i];
                if (gv > 10.0f) {
                    gv = 10.0f;
                }
                if (uv > 10.0f) {
                    uv = 10.0f;
                } else if (uv < -10.0f) {
                    uv = -10.0f;
                }
                h_sh[i] = ds_math::f32_to_bf16(ds_math::fast_silu(gv) * uv);
            }
            FENCE();
        }
        sync_chip();
        run_bfp8_mvmul_generic(ld.shared_w2_addr, DS_DIM, DS_MOE_HIDDEN_CHIP, DS_L1_ATTN_ACT_ADDR, DS_L1_FFN_ACC_ADDR,
                               false);

        // 7. Wait for host slots_ready_seq == router_seq and mcast slot_addrs + router_weights + H_NORM_L1
        if (rank == 0u) {
            if (!bypass_host_dma) {
                const uint32_t t_w0 = wall_clock();
                const uint32_t target_seq = mb.router_seq;
                while (mb.slots_ready_seq != target_seq) {
                    FENCE();
                }
                host_wait_cyc += (wall_clock() - t_w0);
            }
            noc0_mcast_all(DS_L1_STEP_MB_ADDR + offsetof(DsStepMailbox, router_weights),
                           DS_L1_STEP_MB_ADDR + offsetof(DsStepMailbox, router_weights), 32u, false);
            noc0_mcast_all(DS_L1_STEP_MB_ADDR + offsetof(DsStepMailbox, slots_ready_seq),
                           DS_L1_STEP_MB_ADDR + offsetof(DsStepMailbox, slots_ready_seq),
                           sizeof(uint32_t) * (4u + DS_MAX_UNIQUE_EXPERTS), false);
            noc0_mcast_all(DS_L1_H_NORM_ADDR, DS_L1_H_NORM_ADDR, DS_DIM * 2u, false);
        }
        sync_chip();

        // 8. Fused 6-Expert Parallel MXFP4 SwiGLU (108/120/120 core utilization!)
        run_mxfp4_6experts_fused(DS_L1_H_NORM_ADDR, DS_L1_FFN_ACC_ADDR);

        // 9. Single 4-chip ERISC1 All-Reduce over shared + 6 routed experts -> post-FFN Sinkhorn update
        if (rank == 0u) {
            memcpy((void *)DS_L1_OUT_RING_ADDR, (const void *)DS_L1_FFN_ACC_ADDR, DS_DIM * 4u);
            FENCE();
            if (c.num_chips > 1u) {
                erisc_all_reduce_f32_lead(DS_L1_OUT_RING_ADDR, DS_DIM);
            }
            apply_hc_post_lead((const float *)DS_L1_OUT_RING_ADDR, ffn_post, ffn_comb);
            for (uint32_t i = 0u; i < 4u; ++i) {
                cur_pre[i] = ffn_pre[i];
            }
        }
        sync_chip();
    }

    // Optional Final Collapse + RMSNorm + 4-Chip LM Head ([32320, 5120]/chip BFP8) + Local Argmax
    if (run_lm_head) {
        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], c.final_norm_dram_addr, DS_L1_NORM_W_ADDR, DS_DIM * 4u);
            const auto *s0 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 0u * DS_DIM * 2u);
            const auto *s1 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 1u * DS_DIM * 2u);
            const auto *s2 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 2u * DS_DIM * 2u);
            const auto *s3 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 3u * DS_DIM * 2u);
            const auto *fnw = (const float *)DS_L1_NORM_W_ADDR;
            auto *tmp_f32 = (float *)DS_L1_SCRATCH_ADDR;
            float sum_sq = 0.0f;
            for (uint32_t d = 0u; d < DS_DIM; ++d) {
                const float v = cur_pre[0] * ds_math::bf16_to_f32(s0[d]) + cur_pre[1] * ds_math::bf16_to_f32(s1[d]) +
                                cur_pre[2] * ds_math::bf16_to_f32(s2[d]) + cur_pre[3] * ds_math::bf16_to_f32(s3[d]);
                const float vb = ds_math::bf16_to_f32(ds_math::f32_to_bf16(v));
                tmp_f32[d] = vb;
                sum_sq += vb * vb;
            }
            const float inv_rms = ds_math::fast_rsqrt(sum_sq * (1.0f / float(DS_DIM)) + 1.0e-20f);
            auto *h_out = (uint16_t *)DS_L1_H_NORM_ADDR;
            for (uint32_t d = 0u; d < DS_DIM; ++d) {
                h_out[d] = ds_math::f32_to_bf16(tmp_f32[d] * inv_rms * fnw[d]);
            }
            FENCE();
        }
        sync_chip();

        run_bfp8_mvmul_generic(c.lm_head_dram_addr, DS_VOCAB_CHIP, DS_DIM, DS_L1_H_NORM_ADDR, DS_L1_SCRATCH_ADDR,
                               false);
        if (rank == 0u) {
            const auto *logits = (const float *)DS_L1_SCRATCH_ADDR;
            uint32_t best_i = 0u;
            float best_v = logits[0];
            for (uint32_t i = 1u; i < DS_VOCAB_CHIP; ++i) {
                if (logits[i] > best_v) {
                    best_v = logits[i];
                    best_i = i;
                }
            }
            mb.argmax_token_id = c.chip_rank * DS_VOCAB_CHIP + best_i;
            mb.argmax_logit = best_v;
            FENCE();
        }
        sync_chip();
    }

    if (rank == 0u) {
        auto *pre_dst = (volatile uint32_t *)(DS_L1_SCALAR_ADDR + 16u);
        for (uint32_t i = 0u; i < 4u; ++i) {
            pre_dst[i] = ds_math::f2u(cur_pre[i]);
        }
        const uint32_t tot = wall_clock() - t0;
        mb.total_cycles = tot;
        mb.eth_cycles = g_eth_cycles;
        mb.host_wait_cycles = host_wait_cyc;
        mb.compute_cycles = (tot > g_eth_cycles + host_wait_cyc) ? (tot - g_eth_cycles - host_wait_cyc) : 0u;
        FENCE();
    }
    sync_chip();
}

// ============================================================================
// Stage-1 Autonomous 40-Layer Persistent Decode Skeleton
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void run_decode_step(const DsStepMailbox &cmd) {
    const volatile DsDecodeConfig &c = cfg_ro();
    volatile DsStepMailbox &mb = step_mb();
    const uint32_t t_step0 = wall_clock();
    const uint32_t max_layers = (cmd.max_layers > 0u && cmd.max_layers <= DS_NUM_LAYERS) ? cmd.max_layers : DS_NUM_LAYERS;
    const bool bypass_host_dma = (cmd.flags & 2u) != 0u;

    g_eth_cycles = 0u;
    uint32_t host_wait_cyc = 0u;
    uint32_t compute_cyc = 0u;

    for (uint32_t l = 0u; l < max_layers; ++l) {
        const volatile DsLayerDesc &ld = layer_desc(l);
        const uint32_t t_c0 = wall_clock();

        // 1. Pre-attention hc_mult=4 Sinkhorn combine + RMSNorm + ERISC1 All-Reduce
        run_hc4_rmsnorm_ar(0u);

        // 2. Stream router top-6 picks to host via Lead Core 0 root-L1 MMIO
        if (c.core_rank == 0u) {
            const uint32_t rseq = mb.router_seq + 1u;
            mb.router_layer = l;
            mb.num_unique_experts = (ld.top_k > 0u && ld.top_k <= DS_TOP_K) ? ld.top_k : DS_TOP_K;
            mb.next_layer_hint_cnt = (l + 1u < max_layers) ? DS_TOP_K : 0u;
            FENCE();
            mb.router_seq = rseq;
            FENCE();
        }
        compute_cyc += (wall_clock() - t_c0);

        // 3. Overlap window: shared expert + ERISC1 collective runs here while host PCIe DMA
        //    streams any missing MXFP4 experts (4.48 MiB/chip) into on-card GDDR6 slots.
        //    Then poll slots_ready_seq == router_seq on Lead Core 0.
        if (c.core_rank == 0u && !bypass_host_dma) {
            const uint32_t t_w0 = wall_clock();
            const uint32_t target_seq = mb.router_seq;
            while (mb.slots_ready_seq != target_seq) {
                FENCE();
            }
            host_wait_cyc += (wall_clock() - t_w0);
            noc0_mcast_all(DS_L1_STEP_MB_ADDR + offsetof(DsStepMailbox, slots_ready_seq),
                           DS_L1_STEP_MB_ADDR + offsetof(DsStepMailbox, slots_ready_seq),
                           sizeof(uint32_t) * (4u + DS_MAX_UNIQUE_EXPERTS), false);
        }
        sync_chip();

        // 4. Execute fused MXFP4 SwiGLU tile unpack + matmul on all active cores
        const uint32_t t_c1 = wall_clock();
        if (cmd.unit_arg0 > 0u) {
            run_mxfp4_tile_op(1u, 4u, 1u, 4u);
        }
        sync_chip();
        compute_cyc += (wall_clock() - t_c1);
    }

    if (c.core_rank == 0u) {
        mb.total_cycles = wall_clock() - t_step0;
        mb.eth_cycles = g_eth_cycles;
        mb.host_wait_cycles = host_wait_cyc;
        mb.compute_cycles = compute_cyc;
        FENCE();
    }
}

} // namespace

extern "C" uint32_t __bss_start[];
extern "C" uint32_t __bss_end[];

extern "C" [[gnu::optimize("Os")]] void brisc_main() {
    disable_dcache_and_sg();
    for (volatile uint32_t *p = __bss_start; p < __bss_end; ++p) {
        *p = 0u;
    }
    FENCE();
    g_sync_epoch = 0u;
    *(volatile uint32_t *)DS_L1_SYNC_GO_ADDR = 0u;
    g_worker_seq = 0u;
    g_eth_cycles = 0u;
    FENCE();

    boot_workers();

    const volatile DsDecodeConfig &c = cfg_ro();
    volatile DsStepMailbox &mb = step_mb();
    uint32_t seen = mb.go;
    sync_chip();
    if (c.core_rank == 0u) {
        mb.done = DS_BOOT_READY_MAGIC;
        FENCE();
    }

    for (;;) {
        if (c.core_rank == 0u) {
            while (mb.go == seen) {
                FENCE();
            }
            seen = mb.go;
            noc0_mcast_all(DS_L1_STEP_MB_ADDR + 8u, DS_L1_STEP_MB_ADDR + 8u, 56u, false);
            noc0_mcast_all(DS_L1_STEP_MB_ADDR, DS_L1_STEP_MB_ADDR, 4u, false);
        } else {
            while (mb.go == seen) {
                FENCE();
            }
            seen = mb.go;
        }
        FENCE();

        DsStepMailbox local_cmd;
        {
            const auto *src = (const volatile uint32_t *)DS_L1_STEP_MB_ADDR;
            auto *dst = (uint32_t *)&local_cmd;
            for (uint32_t i = 0u; i < 16u; ++i) {
                dst[i] = src[i];
            }
        }

        if (local_cmd.op == DS_OP_STOP) {
            park_workers();
            sync_chip();
            if (c.core_rank == 0u) {
                mb.done = seen;
                FENCE();
            }
            for (;;) {
            }
        }

        if (local_cmd.op == DS_OP_TRAMPOLINE) {
            park_workers();
            sync_chip();
            if (c.core_rank == 0u) {
                mb.done = seen;
                FENCE();
            }
            auto tramp_fn = (void (*)())(uintptr_t)NC_TRAMP_REENTER_ADDR;
            tramp_fn();
            for (;;) {
            }
        }

        if (local_cmd.op == DS_OP_STEP_DECODE) {
            run_decode_step(local_cmd);
        } else if (local_cmd.op == DS_OP_UNIT_HC4_RMSNORM_AR) {
            const uint32_t t0 = wall_clock();
            g_eth_cycles = 0u;
            run_hc4_rmsnorm_ar(local_cmd.unit_arg1);
            if (c.core_rank == 0u) {
                mb.total_cycles = wall_clock() - t0;
                mb.eth_cycles = g_eth_cycles;
            }
        } else if (local_cmd.op == DS_OP_UNIT_MXFP4_TILE) {
            const uint32_t t0 = wall_clock();
            run_mxfp4_tile_op(local_cmd.unit_arg0, local_cmd.unit_arg1, local_cmd.unit_arg2, local_cmd.unit_arg3);
            sync_chip();
            if (c.core_rank == 0u) {
                mb.total_cycles = wall_clock() - t0;
            }
        } else if (local_cmd.op == DS_OP_UNIT_BFP8_MVMUL) {
            const uint32_t t0 = wall_clock();
            g_eth_cycles = 0u;
            run_bfp8_mvmul_unit(local_cmd.unit_arg0, local_cmd.unit_arg1, local_cmd.unit_arg2, local_cmd.unit_arg3);
            if (c.core_rank == 0u) {
                mb.total_cycles = wall_clock() - t0;
                mb.eth_cycles = g_eth_cycles;
            }
        } else if (local_cmd.op == DS_OP_UNIT_MXFP4_EXPERT) {
            const uint32_t t0 = wall_clock();
            g_eth_cycles = 0u;
            run_mxfp4_expert_unit(local_cmd.unit_arg0);
            if (c.core_rank == 0u) {
                mb.total_cycles = wall_clock() - t0;
                mb.eth_cycles = g_eth_cycles;
            }
        } else if (local_cmd.op == DS_OP_UNIT_LAYER0_DECODE) {
            run_decode_layers_real(local_cmd, 1u, false);
        } else if (local_cmd.op == DS_OP_STEP_DECODE_40L) {
            const uint32_t nl =
                (local_cmd.max_layers > 0u && local_cmd.max_layers <= DS_NUM_LAYERS) ? local_cmd.max_layers : DS_NUM_LAYERS;
            run_decode_layers_real(local_cmd, nl, (local_cmd.flags & 1u) != 0u);
        }

        sync_chip();
        if (c.core_rank == 0u) {
            mb.done = seen;
            FENCE();
        }
    }
}
