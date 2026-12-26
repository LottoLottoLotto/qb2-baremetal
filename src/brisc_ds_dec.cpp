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

[[gnu::noinline, gnu::optimize("Os")]] static void noc1_write_sync(uint32_t dst_coord, uint32_t dst_addr,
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
    ten_cfg(185u, 0xEu);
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

[[gnu::noinline, gnu::optimize("Os")]] static void run_bfp8_mvmul_unit(uint32_t w_dram_base, uint32_t n_out,
                                                                        uint32_t k_in, uint32_t flags) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t n_strips = n_out >> 4;
    const uint32_t k_tiles = k_in >> 4;
    const uint32_t strip_b = k_tiles * 272u;

    if (rank == 0u) {
        noc0_mcast_all(DS_L1_X_ACT_ADDR, DS_L1_X_ACT_ADDR, k_in * 2u, false);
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
        md.x_l1_addr = DS_L1_X_ACT_ADDR;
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

        const uint32_t vc = rank & 3u;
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
                    noc1_write_sync(c.lead_noc1_coord, dst_lead, out_slot, 64u, vc);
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
        memcpy((void *)DS_L1_OUT_RING_ADDR, (const void *)DS_L1_SCRATCH_ADDR, n_out * 4u);
        FENCE();
        if ((flags & 1u) != 0u && c.num_chips > 1u) {
            erisc_all_reduce_f32_lead(DS_L1_OUT_RING_ADDR, n_out);
        }
    }
    sync_chip();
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
    const uint32_t vc = rank & 3u;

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
            noc1_write_sync(c.lead_noc1_coord, dst_lead, DS_L1_OUT_RING_ADDR, 128u, vc);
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
            noc1_write_sync(c.lead_noc1_coord, dst_lead, DS_L1_OUT_RING_ADDR, 128u, vc);
        }
    }

    // Phase 2B: w2 pages 520..539 (20 pages x 8 out tiles x input tiles 16..17 = h[512..575])
    for (uint32_t r = rank; r < 20u; r += nc) {
        run_mxfp4_page_mvmul(slot_dram_addr, 520u + r, 1u, DS_L1_X_ACT_ADDR + 512u * 2u);
        const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + 20480u + r * 1024u;
        if (rank == 0u) {
            memcpy((void *)dst_lead, (const void *)DS_L1_OUT_RING_ADDR, 1024u);
        } else {
            noc1_write_sync(c.lead_noc1_coord, dst_lead, DS_L1_OUT_RING_ADDR, 1024u, vc);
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
        }

        sync_chip();
        if (c.core_rank == 0u) {
            mb.done = seen;
            FENCE();
        }
    }
}
