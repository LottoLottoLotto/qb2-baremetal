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
constexpr uint32_t kNoc1RdResp = kNoc1 + 0x208u;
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
static uint64_t g_attn_core_cycles = 0u;
static uint64_t g_attn_qa_cycles = 0u;
static uint64_t g_attn_qb_cycles = 0u;
static uint64_t g_attn_wo_cycles = 0u;
static uint64_t g_mxfp4_exp_cycles = 0u;
static uint64_t g_mxfp4_mm_cycles = 0u;
static uint32_t g_my_noc0 = 0u;
static uint32_t g_my_noc1 = 0u;
static uint32_t g_noc0_active = 0u;
static uint32_t g_noc1_active = 0u;
static uint32_t g_tensix_mode = 0u; // 0 = unknown, 1 = BFP8 MVMUL, 2 = MXFP4 expand
static uint32_t g_last_exp_wfmt = 0u; // Stage-29: 0 = BFP8_b (MXFP4 expand), 1 = BFP4_b (Direct K-NF2 expand)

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

static inline volatile DsProfCounters &prof_mb() {
    return *(volatile DsProfCounters *)DS_L1_PROF_ADDR;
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

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_read_raw(uint32_t src_coord, uint32_t src_addr,
                                                                  uint32_t dst_l1, uint32_t bytes, uint32_t id,
                                                                  uint32_t vc) {
    const uint32_t base = kNoc0 + 0u * NOC_CMD_BUF_OFFSET;
    g_noc0_active |= (1u << id);
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_addr);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, src_coord);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, g_my_noc0);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x10u | 0x80u | ((vc & 3u) << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

// Blackhole Hard Law #1: cap in-flight NOC0 read chunks strictly < 6 (< 8) to avoid NIU deadlock.
static inline void noc0_read_chunked(uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes,
                                     uint32_t id, uint32_t vc, uint32_t &rd_issued) {
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        while ((int32_t)(rd_issued - PHYS_RD32(kNoc0RdResp)) >= 6) {
        }
        const uint32_t rem = bytes - off;
        const uint32_t c = (rem > kMaxChunk) ? kMaxChunk : rem;
        noc0_read_raw(src_coord, src_addr + off, dst_l1 + off, c, id, vc);
        ++rd_issued;
        off += c;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_read_sync(uint32_t src_coord, uint32_t src_addr,
                                                                   uint32_t dst_l1, uint32_t bytes) {
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t c = (rem > kMaxChunk) ? kMaxChunk : rem;
        const uint32_t expected = PHYS_RD32(kNoc0RdResp) + 1u;
        noc0_read_raw(src_coord, src_addr + off, dst_l1 + off, c, 8u, 0u);
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - expected) < 0 || !noc_id_idle(kNoc0, 8u)) {
        }
        off += c;
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc1_read_raw(uint32_t src_coord, uint32_t src_addr,
                                                                  uint32_t dst_l1, uint32_t bytes, uint32_t id,
                                                                  uint32_t vc) {
    const uint32_t base = kNoc1 + 0u * NOC_CMD_BUF_OFFSET;
    g_noc1_active |= (1u << id);
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_addr);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, src_coord);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, g_my_noc1);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x10u | 0x80u | ((vc & 3u) << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

static inline void noc1_read_chunked(uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes,
                                     uint32_t id, uint32_t vc, uint32_t &rd_issued) {
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        while ((int32_t)(rd_issued - PHYS_RD32(kNoc1RdResp)) >= 6) {
        }
        const uint32_t rem = bytes - off;
        const uint32_t c = (rem > kMaxChunk) ? kMaxChunk : rem;
        noc1_read_raw(src_coord, src_addr + off, dst_l1 + off, c, id, vc);
        ++rd_issued;
        off += c;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc1_read_sync(uint32_t src_coord, uint32_t src_addr,
                                                                   uint32_t dst_l1, uint32_t bytes) {
    const uint32_t base = kNoc1 + 0u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    g_noc1_active |= (1u << 8u);
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t c = (rem > kMaxChunk) ? kMaxChunk : rem;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        const uint32_t expected = PHYS_RD32(kNoc1RdResp) + 1u;
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_addr + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, src_coord);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1 + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, g_my_noc1);
        PHYS_WR32(base + NOC_PACKET_TAG, 8u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x10u);
        PHYS_WR32(base + NOC_AT_LEN_BE, c);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        while ((int32_t)(PHYS_RD32(kNoc1RdResp) - expected) < 0 || !noc_id_idle(kNoc1, 8u)) {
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
        while ((int32_t)(PHYS_RD32(kNoc0WrAck) - expected) < 0) {
        }
        off += c;
    }
}

// Stage-5G: 64-bit NOC0 Device-to-Host DMA write (non-posted, waits for kNoc0WrAck so Host RAM is visible on return).
[[gnu::noinline, gnu::optimize("Os")]] static void noc0_write_sync_64(uint32_t dst_coord, uint32_t dst_addr_lo,
                                                                       uint32_t dst_addr_hi, uint32_t src_l1,
                                                                       uint32_t bytes) {
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    g_noc0_active |= (1u << 9u);
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t c = (rem > kMaxChunk) ? kMaxChunk : rem;
        const uint32_t lo = dst_addr_lo + off;
        const uint32_t hi = dst_addr_hi + ((lo < dst_addr_lo) ? 1u : 0u);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        const uint32_t expected = PHYS_RD32(kNoc0WrAck) + 1u;
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc0);
        PHYS_WR32(base + NOC_RET_ADDR_LO, lo);
        PHYS_WR32(base + NOC_RET_ADDR_MID, hi);
        PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
        PHYS_WR32(base + NOC_PACKET_TAG, 9u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | (3u << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, c);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        while ((int32_t)(PHYS_RD32(kNoc0WrAck) - expected) < 0) {
        }
        off += c;
    }
    noc_wait_id(kNoc0, 9u);
    FENCE();
}

// Stage-13C: 64-bit NOC0 Host-to-Device PCIe DMA read (reads from PIN_PAGES_NOC_DMA Host RAM into local L1).
[[gnu::noinline, gnu::optimize("Os")]] static void noc0_read_64_raw(uint32_t src_coord, uint64_t src_addr64,
                                                                     uint32_t dst_l1, uint32_t bytes, uint32_t id,
                                                                     uint32_t vc) {
    const uint32_t base = kNoc0 + 0u * NOC_CMD_BUF_OFFSET;
    g_noc0_active |= (1u << id);
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, uint32_t(src_addr64));
    PHYS_WR32(base + NOC_TARG_ADDR_MID, uint32_t(src_addr64 >> 32));
    PHYS_WR32(base + NOC_TARG_ADDR_HI, src_coord);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, g_my_noc0);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x10u | 0x80u | ((vc & 3u) << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

static inline void noc0_read_64_chunked(uint32_t src_coord, uint64_t src_addr64, uint32_t dst_l1, uint32_t bytes,
                                        uint32_t id, uint32_t vc, uint32_t &rd_issued) {
    constexpr uint32_t kMaxPcieRd = 8192u;
    uint32_t off = 0u;
    while (off < bytes) {
        while ((int32_t)(rd_issued - PHYS_RD32(kNoc0RdResp)) >= 6) {
        }
        const uint32_t rem = bytes - off;
        const uint32_t c = (rem > kMaxPcieRd) ? kMaxPcieRd : rem;
        noc0_read_64_raw(src_coord, src_addr64 + uint64_t(off), dst_l1 + off, c, id, vc);
        ++rd_issued;
        off += c;
    }
}

// Stage-15C: 64-bit NOC0 Device-to-Host PCIe DMA write (async chunked, <= 8192 B/chunk, non-posted).
[[gnu::noinline, gnu::optimize("Os")]] static void noc0_write_64_raw(uint32_t dst_coord, uint64_t dst_addr64,
                                                                      uint32_t src_l1, uint32_t bytes, uint32_t id,
                                                                      uint32_t vc) {
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    g_noc0_active |= (1u << id);
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc0);
    PHYS_WR32(base + NOC_RET_ADDR_LO, uint32_t(dst_addr64));
    PHYS_WR32(base + NOC_RET_ADDR_MID, uint32_t(dst_addr64 >> 32));
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc & 3u) << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

static inline void noc0_write_64_chunked(uint32_t dst_coord, uint64_t dst_addr64, uint32_t src_l1, uint32_t bytes,
                                         uint32_t id, uint32_t vc, uint32_t &wr_issued) {
    constexpr uint32_t kMaxPcieWr = 8192u;
    uint32_t off = 0u;
    while (off < bytes) {
        while ((int32_t)(wr_issued - PHYS_RD32(kNoc0WrAck)) >= 6) {
        }
        const uint32_t rem = bytes - off;
        const uint32_t c = (rem > kMaxPcieWr) ? kMaxPcieWr : rem;
        noc0_write_64_raw(dst_coord, dst_addr64 + uint64_t(off), src_l1 + off, c, id, vc);
        ++wr_issued;
        off += c;
    }
}

// Push h_norm (+0x00000) and router mailbox slice (+0x10000) to Host RAM on Chip 0 Lead Core 0 before ringing router_seq.
[[gnu::noinline, gnu::optimize("Os")]] static void push_router_host_dma(uint32_t h_norm_l1, uint32_t h_norm_bytes) {
    const volatile DsDecodeConfig &c = cfg_ro();
    if (c.chip_rank != 0u || c.core_rank != 0u || c.host_dma_pcie_noc0 == 0u) {
        return;
    }
    constexpr uint32_t kRtrOff = uint32_t(offsetof(DsStepMailbox, router_seq));
    constexpr uint32_t kRtrEnd = uint32_t(offsetof(DsStepMailbox, _pad_rtr));
    constexpr uint32_t kRtrBytes = ((kRtrEnd - kRtrOff) + 63u) & ~63u;
    const uint32_t rtr_lo = c.host_dma_noc_lo + 0x10000u;
    const uint32_t rtr_hi = c.host_dma_noc_hi + ((rtr_lo < c.host_dma_noc_lo) ? 1u : 0u);
    noc0_write_sync_64(c.host_dma_pcie_noc0, c.host_dma_noc_lo, c.host_dma_noc_hi, h_norm_l1, h_norm_bytes);
    noc0_write_sync_64(c.host_dma_pcie_noc0, rtr_lo, rtr_hi, DS_L1_STEP_MB_ADDR + kRtrOff, kRtrBytes);
}

static inline void noc0_write_async(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                    uint32_t id = 9u, uint32_t vc = 2u) {
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    g_noc0_active |= (1u << id);
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc0);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc & 3u) << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

static inline void noc0_wait_wr_ack(uint32_t expected_ack, uint32_t id = 9u) {
    while ((int32_t)(PHYS_RD32(kNoc0WrAck) - expected_ack) < 0 || !noc_id_idle(kNoc0, id)) {
    }
}

// Stage-9D: Self-NoC L1-to-L1 DMA copy (replaces slow scalar memcpy for >= 256 B transfers).
[[gnu::noinline, gnu::optimize("Os")]] static void noc0_l1_copy_self(uint32_t dst_l1, uint32_t src_l1, uint32_t bytes) {
    if (bytes == 0u || dst_l1 == src_l1) {
        return;
    }
    if (bytes < 256u) {
        memcpy((void *)dst_l1, (const void *)src_l1, bytes);
        FENCE();
        return;
    }
    FENCE();
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t wr_issued = PHYS_RD32(kNoc0WrAck);
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        noc0_write_async(g_my_noc0, dst_l1 + off, src_l1 + off, ch, 9u);
        ++wr_issued;
        off += ch;
    }
    noc0_wait_wr_ack(wr_issued, 9u);
    FENCE();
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

static inline void noc1_write_chunked(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                      uint32_t id, uint32_t vc, uint32_t &wr_issued) {
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        while ((int32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 6) {
        }
        const uint32_t rem = bytes - off;
        const uint32_t c = (rem > kMaxChunk) ? kMaxChunk : rem;
        noc1_write_async(dst_coord, dst_addr + off, src_l1 + off, c, id, vc);
        ++wr_issued;
        off += c;
    }
}

static inline void noc1_wait_wr_ack(uint32_t expected_ack, uint32_t id = 9u) {
    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - expected_ack) < 0 || !noc_id_idle(kNoc1, id)) {
    }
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
    // Stage-34C: Zero 18-core subgroup barrier slots [0x03A900..0x03AA30) (76 uint32_t = 304 B).
    auto *u18_sync = (volatile uint32_t *)0x03A900u;
    for (uint32_t i = 0u; i < 76u; ++i) {
        u18_sync[i] = 0u;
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

// Stage-9C: Hot -O2 4-chip FP32 All-Reduce sum (bit-exact IEEE-754 parenthesization with run_ar_sum_f32_ncrisc).
[[gnu::noinline, gnu::optimize("O2")]] static void ar_sum4_f32_o2(float *dst, const float *p0, const float *p1,
                                                                  const float *p2, const float *p3, uint32_t n) {
    for (uint32_t i = 0u; i < n; ++i) {
        dst[i] = (p0[i] + p1[i]) + (p2[i] + p3[i]);
    }
}

// Collective 120-core parallel FP32 All-Reduce over 4-chip ERISC1 ring using DS_L1_Y_ADDR (4 x 80 KiB)
// and DS_L1_MXFP4_EXP_ADDR (non-lead staging). Input & output reside at `buf_l1` on Lead Core 0.
[[gnu::noinline, gnu::optimize("Os")]] static void erisc_all_reduce_f32_chip(uint32_t buf_l1, uint32_t count) {
    const volatile DsDecodeConfig &c = cfg_ro();
    if (c.num_chips <= 1u) {
        return;
    }
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    constexpr uint32_t kMaxElems = 20480u; // 80 KiB/chip (4 * 80 KiB = 320 KiB <= 352 KiB DS_L1_Y_ADDR)
    uint32_t off = 0u;
    while (off < count) {
        const uint32_t rem = count - off;
        const uint32_t n = (rem > kMaxElems) ? kMaxElems : rem;
        const uint32_t bytes_raw = n * 4u;
        const uint32_t bytes_pad = (bytes_raw + 255u) & ~255u;
        if (rank == 0u) {
            const uint32_t my_slot = DS_L1_Y_ADDR + c.chip_rank * bytes_pad;
            noc0_l1_copy_self(my_slot, buf_l1 + off * 4u, bytes_raw);
            if (bytes_raw < bytes_pad) {
                auto *pad_p = (uint32_t *)(my_slot + bytes_raw);
                for (uint32_t b = bytes_raw; b < bytes_pad; b += 4u) {
                    *pad_p++ = 0u;
                }
                FENCE();
            }
            uint32_t t0 = 0u;
            const uint32_t seq = erisc_all_gather_start(my_slot, DS_L1_Y_ADDR, bytes_pad, bytes_pad, t0);
            erisc_all_gather_wait(seq, t0);
            noc0_mcast_all(DS_L1_Y_ADDR, DS_L1_Y_ADDR, 4u * bytes_pad, false);
        }
        sync_chip();

        const uint32_t n_vec = (n + 3u) >> 2;
        const uint32_t v0 = (rank * n_vec) / nc;
        const uint32_t v1 = ((rank + 1u) * n_vec) / nc;
        const uint32_t i0 = v0 << 2;
        uint32_t i1 = v1 << 2;
        if (i1 > n) {
            i1 = n;
        }
        if (i1 > i0) {
            const uint32_t slice_n = i1 - i0;
            const auto *p0 = (const float *)(DS_L1_Y_ADDR + 0u * bytes_pad) + i0;
            const auto *p1 = (const float *)(DS_L1_Y_ADDR + 1u * bytes_pad) + i0;
            const auto *p2 = (const float *)(DS_L1_Y_ADDR + 2u * bytes_pad) + i0;
            const auto *p3 = (const float *)(DS_L1_Y_ADDR + 3u * bytes_pad) + i0;
            auto *dst = (rank == 0u) ? (float *)(buf_l1 + (off + i0) * 4u) : (float *)DS_L1_MXFP4_EXP_ADDR;
            ar_sum4_f32_o2(dst, p0, p1, p2, p3, slice_n);
            FENCE();
            if (rank > 0u) {
                if ((rank & 1u) == 0u) {
                    noc0_write_sync(c.lead_coord, buf_l1 + (off + i0) * 4u, DS_L1_MXFP4_EXP_ADDR, slice_n * 4u);
                } else {
                    noc1_write_sync(c.lead_noc1_coord, buf_l1 + (off + i0) * 4u, DS_L1_MXFP4_EXP_ADDR, slice_n * 4u,
                                    rank & 3u);
                }
            }
        }
        sync_chip();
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

    // 4-chip ERISC1 All-Reduce (reduces DS_DIM FP32 partial output in DS_L1_OUT_RING_ADDR)
    if (c.num_chips > 1u) {
        erisc_all_reduce_f32_chip(DS_L1_OUT_RING_ADDR, DS_DIM);
    }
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
    g_tensix_mode = 0u;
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
[[gnu::noinline, gnu::optimize("Os")]] static void setup_mvmul_cfg(uint32_t wfmt, uint32_t m_rows) {
    const uint32_t mode = 10u + (wfmt << 1) + ((m_rows <= 1u) ? 0u : 1u);
    if (g_tensix_mode == mode) {
        return;
    }
    const uint32_t wdf = (wfmt == 1u)   ? uint32_t(DataFormat::BFP4)
                         : (wfmt >= 2u) ? uint32_t(DataFormat::BF16)
                                        : uint32_t(DataFormat::BFP8);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t transp = (wfmt == 3u) ? 0u : 1u;
    ten_cfg(1u, (wdf << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    ten_cfg(12u, 64u << 16);
    ten_cfg(18u, 1u);
    ten_cfg(64u, (16u << 16) | 0x10u | wdf);
    ten_cfg(68u, 0u);
    ten_cfg(70u, 0x00000001u); // FP32 output pack
    ten_cfg(71u, 0u);
    ten_cfg(72u, wdf | (transp << 8)); // transpose = 1 for BFP8/BFP4/BF16(K^T), 0 for BF16(V)
    ten_cfg(73u, 0x03u);
    ten_cfg(86u, (16u << 16) | 16u);
    ten_cfg(112u, (((m_rows <= 1u) ? 64u : 512u) << 16) | 0x10u | bf16);
    ten_cfg(113u, 0x08u);
    ten_cfg(120u, bf16);
    ten_cfg(121u, 0x03u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 121u * 4u);
    FENCE();
    g_tensix_mode = mode;
}

[[gnu::noinline, gnu::optimize("Os")]] static void setup_mxfp4_expand_cfg() {
    if (g_tensix_mode == 2u) {
        return;
    }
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
    g_tensix_mode = 2u;
}

// Per-core async multi-slot BFP8/BFP4 MVMUL kernel (shared by generic & fused dual-matrix passes).
[[gnu::noinline, gnu::optimize("Os")]] static void run_bfp8_mvmul_core(uint32_t w_dram_base, uint32_t n_out,
                                                                        uint32_t k_in, uint32_t x_l1_addr,
                                                                        uint32_t out_lead_l1, uint32_t local_rank,
                                                                        uint32_t group_cores, uint32_t wfmt = 0u) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t n_strips = n_out >> 4;
    const uint32_t k_tiles = k_in >> 4;
    const uint32_t strip_b = k_tiles * ((wfmt == 1u) ? 144u : 272u);
    const uint32_t my_strips = (n_strips > local_rank) ? ((n_strips - 1u - local_rank) / group_cores + 1u) : 0u;
    if (my_strips == 0u) {
        return;
    }

    setup_mvmul_cfg(wfmt, 1u);
    const uint32_t w_slots = (strip_b <= 57344u) ? 4u : 2u;
    const uint32_t w_stride = (strip_b <= 57344u) ? 57344u : 114688u;
    const uint32_t w_mask = w_slots - 1u;
    const uint32_t dst_base = (out_lead_l1 != DS_L1_OUT_RING_ADDR) ? out_lead_l1 : DS_L1_SCRATCH_ADDR;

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
    md.m_rows = 1u;
    md.wfmt = wfmt;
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
            const uint32_t dst_lead = dst_base + (global_s << 4) * 4u;
            if (c.core_rank == 0u) {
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

[[gnu::noinline, gnu::optimize("Os")]] static void run_bfp8_mvmul_generic(uint32_t w_dram_base, uint32_t n_out,
                                                                           uint32_t k_in, uint32_t x_l1_addr,
                                                                           uint32_t out_lead_l1, bool do_ar,
                                                                           bool bcast_x = true, uint32_t wfmt = 0u) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;

    if (bcast_x) {
        if (rank == 0u) {
            noc0_mcast_all(x_l1_addr, x_l1_addr, k_in * 2u, false);
        }
        sync_chip();
    }

    run_bfp8_mvmul_core(w_dram_base, n_out, k_in, x_l1_addr, out_lead_l1, rank, c.num_cores, wfmt);
    sync_chip();

    const bool direct_out = (out_lead_l1 != DS_L1_OUT_RING_ADDR);
    if (!direct_out) {
        if (rank == 0u) {
            memcpy((void *)out_lead_l1, (const void *)DS_L1_SCRATCH_ADDR, n_out * 4u);
            FENCE();
        }
    }
    if (do_ar && c.num_chips > 1u) {
        erisc_all_reduce_f32_chip(out_lead_l1, n_out);
    } else if (!direct_out) {
        sync_chip();
    }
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
// Stage-4B Batched Double-Buffered MXFP4 Expand + BFP8 MVMUL:
//   Streams `num_pages` consecutive 8,704 B MXFP4 pages asynchronously via noc0_read_chunked into
//   the 2-slot raw ring while NCRISC/TRISC0/TRISC1/TRISC2 expand all `num_pages * 16` tiles into
//   DS_L1_MXFP4_EXP_ADDR (224 KiB), then runs ONE DS_WCMD_BFP8_MVMUL pass over the entire batch!
//     layout_mode == 0: K-cat across `num_pages` pages (2 strips x (32*num_pages) K-tiles -> 128 B out)
//     layout_mode == 1: w2[16..17] (16 strips x 4 K-tiles -> 1,024 B out)
//     layout_mode == 2: w2[0..15] across `num_pages` pages (2*num_pages strips x 32 K-tiles -> 128*num_pages B out)
// Stage-35B: Compiled at -O2 matching the 4 workers so BRISC is never the straggler on K-NF2 expansion.
[[gnu::noinline, gnu::optimize("O2,no-tree-loop-distribute-patterns")]] static void
run_nf2_expand_brisc_o2(uint32_t base_addr, uint32_t page_base, uint32_t num_pages, uint32_t layout_mode,
                        uint32_t exp_l1_addr, uint32_t vc, uint32_t &rd_issued) {
    const volatile DsDecodeConfig &c = cfg_ro();
    volatile DsWorkerMailbox &m = wmb();
    static constexpr uint8_t kBeg[5] = {0u, 3u, 6u, 9u, 12u};
    static constexpr uint8_t kEnd[5] = {3u, 6u, 9u, 12u, 16u};
    const auto *__restrict__ lut_lo = (const uint16_t *)DS_NF2_LOCAL_LUT_LO_ADDR;
    const auto *__restrict__ lut_hi = (const uint32_t *)DS_NF2_LOCAL_LUT_HI_ADDR;

    uint32_t nf2_rd_target[4]{};
    uint32_t p_issued = 0u;
    uint32_t p_landed = 0u;
    auto pump_noc = [&]() {
        while (p_issued < num_pages && (p_issued - p_landed) < 4u) {
            const uint32_t id = p_issued & 3u;
            const uint32_t pidx = page_base + p_issued;
            const uint32_t ch = pidx & 7u;
            const uint32_t dram_off = base_addr + (pidx >> 3) * DS_NF2_PAGE_BYTES;
            noc0_read_chunked(c.dram_noc0[ch], dram_off,
                              DS_L1_MXFP4_RING_ADDR + (p_issued & 15u) * DS_NF2_PAGE_BYTES, DS_NF2_PAGE_BYTES, id, vc,
                              rd_issued);
            nf2_rd_target[id] = rd_issued;
            ++p_issued;
        }
        const uint32_t prev_landed = p_landed;
        while (p_landed < p_issued) {
            const uint32_t lid = p_landed & 3u;
            if ((int32_t)(PHYS_RD32(kNoc0RdResp) - nf2_rd_target[lid]) < 0 || !noc_id_idle(kNoc0, lid)) {
                break;
            }
            ++p_landed;
        }
        if (p_landed > prev_landed) {
            FENCE();
            m.out_ready = p_landed;
            FENCE();
        }
    };

    pump_noc();
    ds_nf2_l0_cache_enable();
    uint32_t s_idx = 0u;
    uint32_t last_dst_addr = exp_l1_addr;
    for (uint32_t p = 0u; p < num_pages; ++p) {
        while (p_landed <= p) {
            pump_noc();
        }
        pump_noc();
        const uint32_t t_beg = kBeg[s_idx];
        const uint32_t t_end = kEnd[s_idx];
        s_idx = (s_idx == 4u) ? 0u : (s_idx + 1u);

        const uint32_t raw_base = DS_L1_MXFP4_RING_ADDR + (p & 15u) * DS_NF2_PAGE_BYTES;
        for (uint32_t t = t_beg; t < t_end; ++t) {
            const uint32_t dst_idx = (layout_mode == 0u)
                                         ? ((t < 8u) ? (p * 8u + t) : (num_pages * 8u + p * 8u + (t - 8u)))
                                         : (p * DS_MXFP4_TILES_PER_PAGE + t);
            const uint32_t dst_tile = exp_l1_addr + dst_idx * DS_BFP4_STAGE_TILE_BYTES;
            ds_nf2_expand_tile_body(raw_base + t * DS_NF2_STAGE_TILE_BYTES, dst_tile, lut_lo, lut_hi);
            last_dst_addr = dst_tile + DS_BFP4_STAGE_TILE_BYTES - 4u;
        }
    }
    while (p_landed < num_pages) {
        pump_noc();
    }
    ds_nf2_l0_cache_disable_and_commit(last_dst_addr, num_pages > 0u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_mxfp4_expand_only(uint32_t slot_dram_addr, uint32_t page_base,
                                                                          uint32_t num_pages, uint32_t layout_mode,
                                                                          uint32_t exp_l1_addr = DS_L1_MXFP4_EXP_ADDR) {
    const volatile DsDecodeConfig &c = cfg_ro();
    volatile DsWorkerMailbox &m = wmb();
    const bool is_nf2 = (slot_dram_addr & DS_SLOT_ADDR_FLAG_NF2) != 0u;
    const uint32_t base_addr = slot_dram_addr & DS_SLOT_ADDR_MASK;
    g_last_exp_wfmt = is_nf2 ? 1u : 0u;

    // 1. Batched double-buffered async DRAM read + 5-RISC expand
    //    - MXFP4 (!is_nf2): BFP4_b -> Tensix SFPU -> BFP8_b (1,088 B/tile, wfmt=0)
    //    - K-NF2 (is_nf2):  Stage-29 direct 5-RISC Dual-Port -> BFP4_b (576 B/tile, wfmt=1, ZERO Tensix ops!)
    const uint32_t t_exp0 = (c.core_rank == 0u) ? wall_clock() : 0u;
    if (!is_nf2) {
        setup_mxfp4_expand_cfg();
    }
    mx_desc().num_pages = num_pages;
    mx_desc().layout_mode = layout_mode;
    mx_desc().exp_out_l1 = exp_l1_addr;
    FENCE();

    const uint32_t seq = ++g_worker_seq;
    m.cmd = is_nf2 ? DS_WCMD_NF2_EXPAND : DS_WCMD_MXFP4_EXPAND;
    m.arg2 = 0u;
    m.arg3 = 0u;
    m.w_ready = 0u;
    m.w_free = 0u;
    m.out_ready = 0u;
    m.out_free = 0u;
    m.sem_init_done = 0u;
    FENCE();
    m.go = seq;
    FENCE();

    const uint32_t vc = c.core_rank & 3u;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    uint32_t slot_rd_target[2]{};
    if (is_nf2) {
        run_nf2_expand_brisc_o2(base_addr, page_base, num_pages, layout_mode, exp_l1_addr, vc, rd_issued);
    } else {
        uint32_t p_issued = 0u;
        uint32_t p_landed = 0u;
        while (p_landed < num_pages) {
            while (p_issued < num_pages && (p_issued - p_landed) < 2u && (p_issued - m.w_free) < 2u) {
                const uint32_t slot = p_issued & 1u;
                const uint32_t pidx = page_base + p_issued;
                const uint32_t ch = pidx & 7u;
                const uint32_t dram_off = base_addr + (pidx >> 3) * DS_MXFP4_PAGE_BYTES;
                noc0_read_chunked(c.dram_noc0[ch], dram_off,
                                  DS_L1_MXFP4_RING_ADDR + slot * DS_MXFP4_RAW_SLOT_STRIDE, DS_MXFP4_PAGE_BYTES, slot,
                                  vc, rd_issued);
                slot_rd_target[slot] = rd_issued;
                ++p_issued;
            }
            while (p_landed < p_issued) {
                const uint32_t lslot = p_landed & 1u;
                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[lslot]) < 0 || !noc_id_idle(kNoc0, lslot)) {
                    break;
                }
                ++p_landed;
                m.w_ready = p_landed;
                FENCE();
            }
        }
    }
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) {
            FENCE();
        }
    }
    FENCE();
    if (c.core_rank == 0u) g_mxfp4_exp_cycles += uint64_t(wall_clock() - t_exp0);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_mxfp4_mm_only(uint32_t num_pages, uint32_t layout_mode,
                                                                      uint32_t x_l1_addr, uint32_t out_l1_addr,
                                                                      uint32_t m_rows = 1u, uint32_t x_grp_bytes = 0u,
                                                                      uint32_t exp_l1_addr = DS_L1_MXFP4_EXP_ADDR) {
    const volatile DsDecodeConfig &c = cfg_ro();

    // 2. Single 5-RISC MVMUL pass over expanded weight chunks (chunk_tiles = 4):
    //    - wfmt == 0 (MXFP4): 1,088 B/tile BFP8_b, 2-phase HiFi
    //    - wfmt == 1 (K-NF2):   576 B/tile BFP4_b, 1-phase LoFi (mathematically exact for K-NF2!)
    const uint32_t t_mm0 = (c.core_rank == 0u) ? wall_clock() : 0u;
    const uint32_t wfmt = g_last_exp_wfmt;
    const uint32_t tile_4face_b = (wfmt == 1u) ? DS_BFP4_STAGE_TILE_BYTES : DS_BFP8_TILE_BYTES;
    setup_mvmul_cfg(wfmt, m_rows);
    volatile DsBfp8MvmulDesc &md = mm_desc();
    if (layout_mode == 0u) {
        md.num_strips = 2u;
        md.k_tiles = 32u * num_pages;
        md.w_ring_stride = (8u * num_pages) * tile_4face_b;
    } else if (layout_mode == 2u) {
        md.num_strips = 2u * num_pages;
        md.k_tiles = 32u;
        md.w_ring_stride = 8u * tile_4face_b;
    } else {
        md.num_strips = 16u;
        md.k_tiles = 4u;
        md.w_ring_stride = tile_4face_b;
    }
    const uint32_t rg = (m_rows <= 1u) ? 1u : ((m_rows + 7u) >> 3);
    md.chunk_tiles = 4u;
    md.x_l1_addr = x_l1_addr;
    md.w_ring_base = exp_l1_addr;
    md.w_ring_mask = 0xFFFFFFFFu;
    md.out_ring_base = out_l1_addr;
    md.out_ring_stride = (m_rows <= 1u) ? 64u : (rg * 512u);
    md.preloaded_w = 1u;
    md.m_rows = m_rows;
    md.wfmt = wfmt;
    md.row_groups = rg;
    md.x_grp_bytes = (rg > 1u) ? x_grp_bytes : 0u;
    FENCE();
    run_workers(DS_WCMD_BFP8_MVMUL);
    if (c.core_rank == 0u) g_mxfp4_mm_cycles += uint64_t(wall_clock() - t_mm0);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_mxfp4_pages_mvmul_batched(uint32_t slot_dram_addr,
                                                                                  uint32_t page_base,
                                                                                  uint32_t num_pages,
                                                                                  uint32_t layout_mode,
                                                                                  uint32_t x_l1_addr,
                                                                                  uint32_t out_l1_addr,
                                                                                  uint32_t m_rows = 1u,
                                                                                  uint32_t x_grp_bytes = 0u) {
    run_mxfp4_expand_only(slot_dram_addr, page_base, num_pages, layout_mode);
    run_mxfp4_mm_only(num_pages, layout_mode, x_l1_addr, out_l1_addr, m_rows, x_grp_bytes);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_mxfp4_page_mvmul(uint32_t slot_dram_addr, uint32_t page_idx,
                                                                         uint32_t layout_mode, uint32_t x_l1_addr) {
    run_mxfp4_pages_mvmul_batched(slot_dram_addr, page_idx, 1u, layout_mode, x_l1_addr, DS_L1_OUT_RING_ADDR);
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
    }
    if (c.num_chips > 1u) {
        erisc_all_reduce_f32_chip(DS_L1_OUT_RING_ADDR, DS_DIM);
    } else {
        sync_chip();
    }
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

// ============================================================================
// Stage-4A: Hot -O2 4x-Unrolled FP32 Inner Loops (Zero fdiv/fsqrt/fcvt.w.s!)
// ============================================================================
// Stage-11B: Hot -O2 Sinkhorn hc_pre (also accumulates total_sq_flat with ZERO extra reads!)
// and B8 tiling helper for Tensix FPU wfmt=2 hc_fn (64 K-tiles = 1,024 BF16 elements per part).
[[gnu::noinline, gnu::optimize("O2")]] static float hc_pre_row_o2(const uint16_t *s0, const uint16_t *s1,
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

[[gnu::noinline, gnu::optimize("O2")]] static void hc_tile_x_part_o2(uint32_t x_src_base, uint32_t row_stride_bytes,
                                                                     uint32_t col_byte_off, uint32_t m_rows,
                                                                     uint16_t *dst_base) {
    const uint32_t rg = (m_rows + 7u) >> 3;
    for (uint32_t g = 0u; g < rg; ++g) {
        const uint32_t r0 = g * 8u;
        const uint32_t g_rows = ((m_rows - r0) > 8u) ? 8u : (m_rows - r0);
        uint16_t *dst_g = dst_base + g * (64u * 8u * 16u);
        for (uint32_t kt = 0u; kt < 64u; ++kt) {
            const uint32_t kt_off = col_byte_off + kt * 32u;
            for (uint32_t rr = 0u; rr < 8u; ++rr) {
                auto *d32 = (uint32_t *)(dst_g + (kt * 8u + rr) * 16u);
                if (rr < g_rows) {
                    const auto *s32 = (const uint32_t *)(x_src_base + (r0 + rr) * row_stride_bytes + kt_off);
                    for (uint32_t c = 0u; c < 8u; ++c) {
                        d32[c] = s32[c];
                    }
                } else {
                    for (uint32_t c = 0u; c < 8u; ++c) {
                        d32[c] = 0u;
                    }
                }
            }
        }
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("O2")]] static float dot_bf16_512_o2(const float *qh, const uint16_t *kvk) {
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

[[gnu::noinline, gnu::optimize("O2")]] static void axpy_bf16_512_o2(float *o_h, float pk, const uint16_t *kvk) {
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

[[gnu::noinline, gnu::optimize("O2")]] static void add_f32_o2(float *dst, const float *src, uint32_t n) {
    for (uint32_t i = 0u; i < n; ++i) {
        dst[i] += src[i];
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void accum_6experts_o2(float *acc, const float *scratch_base) {
    const float *p0 = scratch_base + 0u * DS_DIM;
    const float *p1 = scratch_base + 1u * DS_DIM;
    const float *p2 = scratch_base + 2u * DS_DIM;
    const float *p3 = scratch_base + 3u * DS_DIM;
    const float *p4 = scratch_base + 4u * DS_DIM;
    const float *p5 = scratch_base + 5u * DS_DIM;
    for (uint32_t i = 0u; i < DS_DIM; i += 4u) {
        acc[i + 0u] += ((p0[i + 0u] + p1[i + 0u]) + (p2[i + 0u] + p3[i + 0u])) + (p4[i + 0u] + p5[i + 0u]);
        acc[i + 1u] += ((p0[i + 1u] + p1[i + 1u]) + (p2[i + 1u] + p3[i + 1u])) + (p4[i + 1u] + p5[i + 1u]);
        acc[i + 2u] += ((p0[i + 2u] + p1[i + 2u]) + (p2[i + 2u] + p3[i + 2u])) + (p4[i + 2u] + p5[i + 2u]);
        acc[i + 3u] += ((p0[i + 3u] + p1[i + 3u]) + (p2[i + 3u] + p3[i + 3u])) + (p4[i + 3u] + p5[i + 3u]);
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_hc_mixes_and_norm(uint32_t hc_dram_addr,
                                                                          const float pre_in[4],
                                                                          float pre_out[4],
                                                                          float post_out[4],
                                                                          float comb_out[16],
                                                                          uint32_t out_bf16_l1) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t active_hc = (nc >= 80u) ? 80u : nc;
    const uint32_t hc_elems = DS_DIM / active_hc; // 64 on 120-core p300c, 640 on 8-core ttsim
    constexpr uint32_t kRowBytes = 20480u * 4u;     // 81,920 B
    constexpr uint32_t kFnChBytes = 3u * kRowBytes; // 245,760 B
    constexpr uint32_t kFnTaskBytes = 64u * 512u;   // 32,768 B (64 K-tiles of BF16 SrcA wfmt=2)
    constexpr uint32_t kSqGatherOff = 0x1000u;      // +4 KiB into DS_L1_SCRATCH_ADDR (after 40*64=2,560 B)
    constexpr uint32_t kBcastBase = DS_L1_SCALAR_ADDR + 0x200u;

    // Broadcast 4-stream BF16 residual x[4][5120] (40 KiB) + pre_in[4] (16 B) from Lead Core 0
    if (rank == 0u) {
        auto *p_bcast = (volatile uint32_t *)kBcastBase;
        for (uint32_t i = 0u; i < 4u; ++i) {
            p_bcast[i] = ds_math::f2u(pre_in[i]);
        }
        FENCE();
        noc0_mcast_all(DS_L1_X_STREAMS_ADDR, DS_L1_X_STREAMS_ADDR, 4u * DS_DIM * 2u, false);
        noc0_mcast_all(kBcastBase, kBcastBase, 16u, false);
    }
    sync_chip();

    // Stage-11B: Parallel Phase 1:
    //   - Async prefetch first fn BF16 wfmt=2 chunk (32 KiB, 40 tasks) + norm weight slice BEFORE hc_pre loop!
    //   - Cores 0..active_hc-1: hc_pre_row_o2 computes BOTH hc_sq AND sq_flat_part with ZERO extra reads!
    const uint32_t vc = rank & 3u;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    if (rank < 40u) {
        noc0_read_chunked(c.dram_noc0[rank & 7u], hc_dram_addr + (rank >> 3) * kFnTaskBytes, DS_L1_MXFP4_EXP_ADDR,
                          kFnTaskBytes, 0u, vc, rd_issued);
    }
    if (rank < active_hc) {
        const uint32_t nw_bytes = hc_elems * 4u;
        const uint32_t nw_ch = (active_hc == 80u) ? (rank / 10u) : rank;
        const uint32_t nw_off = (active_hc == 80u) ? ((rank - nw_ch * 10u) * 256u) : 0u;
        noc0_read_chunked(c.dram_noc0[nw_ch], hc_dram_addr + kFnChBytes + nw_off,
                          DS_L1_HC4_STREAMS_ADDR + 0x1000u, nw_bytes, 1u, vc, rd_issued);
    }

    float hc_sq = 0.0f;
    float sq_flat_part = 0.0f;
    if (rank < active_hc) {
        const float p0 = ds_math::u2f(*(const volatile uint32_t *)(kBcastBase + 0u));
        const float p1 = ds_math::u2f(*(const volatile uint32_t *)(kBcastBase + 4u));
        const float p2 = ds_math::u2f(*(const volatile uint32_t *)(kBcastBase + 8u));
        const float p3 = ds_math::u2f(*(const volatile uint32_t *)(kBcastBase + 12u));
        const uint32_t d0 = rank * hc_elems;
        const auto *s0 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 0u * DS_DIM * 2u) + d0;
        const auto *s1 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 1u * DS_DIM * 2u) + d0;
        const auto *s2 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 2u * DS_DIM * 2u) + d0;
        const auto *s3 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 3u * DS_DIM * 2u) + d0;
        auto *tmp_f32 = (float *)(DS_L1_HC4_STREAMS_ADDR + 0x2000u);
        hc_sq = hc_pre_row_o2(s0, s1, s2, s3, p0, p1, p2, p3, tmp_f32, hc_elems, sq_flat_part);
    }

    // Drain both prefetches BEFORE any subsequent noc0_read_sync / noc0_write_sync!
    if (rank < 40u || rank < active_hc) {
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 0u) ||
               !noc_id_idle(kNoc0, 1u)) {
        }
        FENCE();
    }

    if (rank < active_hc) {
        auto *tmp16 = (volatile uint32_t *)DS_L1_SCALAR_ADDR;
        tmp16[0] = ds_math::f2u(hc_sq);
        tmp16[1] = ds_math::f2u(sq_flat_part);
        tmp16[2] = 0u;
        tmp16[3] = 0u;
        FENCE();
        const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + kSqGatherOff + rank * 16u;
        if (rank == 0u) {
            memcpy((void *)dst_lead, (const void *)DS_L1_SCALAR_ADDR, 16u);
        } else {
            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_SCALAR_ADDR, 16u);
        }
    }

    // Stage-11B: 40-task Tensix FPU wfmt=2 (exact BF16 SrcA, 2-phase HiFi2) hc_fn!
    for (uint32_t task = rank; task < 40u; task += nc) {
        if (task != rank) {
            noc0_read_sync(c.dram_noc0[task & 7u], hc_dram_addr + (task >> 3) * kFnTaskBytes, DS_L1_MXFP4_EXP_ADDR,
                           kFnTaskBytes);
        }
        const uint32_t part = (task >= 20u) ? (task - 20u) : task;
        setup_mvmul_cfg(2u, 1u);
        volatile DsBfp8MvmulDesc &md = mm_desc();
        md.num_strips = 1u;
        md.k_tiles = 64u;
        md.chunk_tiles = 64u;
        md.x_l1_addr = DS_L1_X_STREAMS_ADDR + part * 2048u;
        md.w_ring_base = DS_L1_MXFP4_EXP_ADDR;
        md.w_ring_stride = kFnTaskBytes;
        md.w_ring_mask = 0xFFFFFFFFu;
        md.out_ring_base = DS_L1_OUT_RING_ADDR;
        md.out_ring_stride = 64u;
        md.preloaded_w = 1u;
        md.m_rows = 1u;
        md.wfmt = 2u;
        md.row_groups = 1u;
        md.x_grp_bytes = 0u;
        FENCE();
        run_workers(DS_WCMD_BFP8_MVMUL);

        const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + task * 64u;
        if (rank == 0u) {
            memcpy((void *)dst_lead, (const void *)DS_L1_OUT_RING_ADDR, 64u);
        } else {
            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_OUT_RING_ADDR, 64u);
        }
    }
    sync_chip();

    if (rank == 0u) {
        // Load scale[3]+base[24] (128 B on ch 0)
        noc0_read_sync(c.dram_noc0[0], hc_dram_addr + kFnChBytes + 2560u, DS_L1_SCALAR_ADDR + 128u, 128u);
        const auto *hc_meta = (const float *)(DS_L1_SCALAR_ADDR + 128u);
        const float *scale = hc_meta;
        const float *base = hc_meta + 3u;

        float total_sq_flat = 0.0f;
        for (uint32_t i = 0u; i < active_hc; ++i) {
            total_sq_flat += ds_math::u2f(*(const volatile uint32_t *)(DS_L1_SCRATCH_ADDR + kSqGatherOff + i * 16u + 4u));
        }
        const float rsqrt_flat = ds_math::fast_rsqrt(total_sq_flat * (1.0f / 20480.0f) + 1.0e-20f);

        float mixes[24];
        for (uint32_t r = 0u; r < 24u; ++r) {
            const uint32_t s = r >> 4;
            const uint32_t c_idx = r & 15u;
            float acc = 0.0f;
            for (uint32_t part = 0u; part < 20u; ++part) {
                acc += ds_math::u2f(*(const volatile uint32_t *)(DS_L1_SCRATCH_ADDR + (s * 20u + part) * 64u + c_idx * 4u));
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

        // Reduce 80-core hc_pre sum_sq and broadcast {inv_rms, pre_out[4], post_out[4], comb_out[16]} (112 B)
        float sum_sq = 0.0f;
        for (uint32_t i = 0u; i < active_hc; ++i) {
            sum_sq += ds_math::u2f(*(const volatile uint32_t *)(DS_L1_SCRATCH_ADDR + kSqGatherOff + i * 16u));
        }
        const float inv_rms = ds_math::fast_rsqrt(sum_sq * (1.0f / float(DS_DIM)) + 1.0e-20f);
        auto *bc = (volatile uint32_t *)kBcastBase;
        bc[0] = ds_math::f2u(inv_rms);
        for (uint32_t i = 0u; i < 4u; ++i) {
            bc[1u + i] = ds_math::f2u(pre_out[i]);
            bc[5u + i] = ds_math::f2u(post_out[i]);
        }
        for (uint32_t i = 0u; i < 16u; ++i) {
            bc[9u + i] = ds_math::f2u(comb_out[i]);
        }
        bc[25] = 0u;
        bc[26] = 0u;
        bc[27] = 0u;
        FENCE();
        noc0_mcast_all(kBcastBase, kBcastBase, 112u, false);
    }
    sync_chip();

    // Unpack broadcast pre_out / post_out / comb_out on non-lead cores & finish 80-core parallel RMSNorm
    const auto *bc_ro = (const volatile uint32_t *)kBcastBase;
    if (rank != 0u) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            pre_out[i] = ds_math::u2f(bc_ro[1u + i]);
            post_out[i] = ds_math::u2f(bc_ro[5u + i]);
        }
        for (uint32_t i = 0u; i < 16u; ++i) {
            comb_out[i] = ds_math::u2f(bc_ro[9u + i]);
        }
    }
    if (rank < active_hc) {
        const float inv_rms = ds_math::u2f(bc_ro[0]);
        const auto *tmp_f32 = (const float *)(DS_L1_HC4_STREAMS_ADDR + 0x2000u);
        const auto *nw = (const float *)(DS_L1_HC4_STREAMS_ADDR + 0x1000u);
        auto *out_stg = (uint16_t *)(DS_L1_HC4_STREAMS_ADDR + 0x3000u);
        for (uint32_t i = 0u; i < hc_elems; ++i) {
            out_stg[i] = ds_math::f32_to_bf16(tmp_f32[i] * inv_rms * nw[i]);
        }
        FENCE();
        const uint32_t dst_lead = out_bf16_l1 + rank * hc_elems * 2u;
        if (rank == 0u) {
            memcpy((void *)dst_lead, (const void *)out_stg, hc_elems * 2u);
        } else {
            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_HC4_STREAMS_ADDR + 0x3000u, hc_elems * 2u);
        }
    }
    sync_chip();
}

// Parallel 80-core Sinkhorn post-residual update (64 elems/core on 120-core p300c)
[[gnu::noinline, gnu::optimize("Os")]] static void apply_hc_post_parallel(uint32_t y_lead_f32_l1,
                                                                           const float post[4],
                                                                           const float comb[16]) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t active_hc = (nc >= 80u) ? 80u : nc;
    const uint32_t hc_elems = DS_DIM / active_hc;

    if (rank == 0u) {
        noc0_mcast_all(y_lead_f32_l1, y_lead_f32_l1, DS_DIM * 4u, false);
    }
    sync_chip();

    if (rank < active_hc) {
        const uint32_t d0 = rank * hc_elems;
        const auto *s0 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 0u * DS_DIM * 2u) + d0;
        const auto *s1 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 1u * DS_DIM * 2u) + d0;
        const auto *s2 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 2u * DS_DIM * 2u) + d0;
        const auto *s3 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 3u * DS_DIM * 2u) + d0;
        const auto *y_sub = (const float *)y_lead_f32_l1 + d0;
        auto *o0_stg = (uint16_t *)(DS_L1_HC4_STREAMS_ADDR + 0u * 1280u);
        auto *o1_stg = (uint16_t *)(DS_L1_HC4_STREAMS_ADDR + 1u * 1280u);
        auto *o2_stg = (uint16_t *)(DS_L1_HC4_STREAMS_ADDR + 2u * 1280u);
        auto *o3_stg = (uint16_t *)(DS_L1_HC4_STREAMS_ADDR + 3u * 1280u);
        for (uint32_t i = 0u; i < hc_elems; ++i) {
            const float r0 = ds_math::bf16_to_f32(s0[i]);
            const float r1 = ds_math::bf16_to_f32(s1[i]);
            const float r2 = ds_math::bf16_to_f32(s2[i]);
            const float r3 = ds_math::bf16_to_f32(s3[i]);
            const float yd = ds_math::bf16_to_f32(ds_math::f32_to_bf16(y_sub[i]));
            o0_stg[i] = ds_math::f32_to_bf16(post[0] * yd + comb[0] * r0 + comb[4] * r1 + comb[8] * r2 + comb[12] * r3);
            o1_stg[i] = ds_math::f32_to_bf16(post[1] * yd + comb[1] * r0 + comb[5] * r1 + comb[9] * r2 + comb[13] * r3);
            o2_stg[i] = ds_math::f32_to_bf16(post[2] * yd + comb[2] * r0 + comb[6] * r1 + comb[10] * r2 + comb[14] * r3);
            o3_stg[i] = ds_math::f32_to_bf16(post[3] * yd + comb[3] * r0 + comb[7] * r1 + comb[11] * r2 + comb[15] * r3);
        }
        FENCE();
        const uint32_t slice_bytes = hc_elems * 2u;
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t src_l1 = DS_L1_HC4_STREAMS_ADDR + s * 1280u;
            const uint32_t dst_lead = DS_L1_X_STREAMS_ADDR + s * DS_DIM * 2u + d0 * 2u;
            if (rank == 0u) {
                memcpy((void *)dst_lead, (const void *)src_l1, slice_bytes);
            } else {
                noc0_write_sync(c.lead_coord, dst_lead, src_l1, slice_bytes);
            }
        }
    }
    sync_chip();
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
// Stage-4B Batched Double-Buffered 6-Expert MXFP4 SwiGLU (108/120/120 Cores!)
//   Phase 1 : 108 cores each own (expert_k = task/18, out_tile = task%18),
//             running ONE 10-page batched w1 + ONE 10-page batched w3 (async double-buffered!)
//             -> SwiGLU(limit=10) * weight locally -> 64 B BF16!
//   Phase 2A: 120 cores each own 1 expert's 8 contiguous out_tiles (grp = k*20 + q_blk),
//             running ONE 8-page batched w2[0..511] (async double-buffered!) -> 1,024 B write!
//   Phase 2B: 120 cores each run 1 w2[512..575] page (120/120 = exact 100% balance!).
//   Cuts worker launches + Tensix reconfigs from 58/layer -> 8/layer!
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
            run_mxfp4_pages_mvmul_batched(slot_addr, ot * 10u, 10u, 0u, x_in_l1, DS_L1_OUT_RING_ADDR);
            run_mxfp4_pages_mvmul_batched(slot_addr, 180u + ot * 10u, 10u, 0u, x_in_l1, DS_L1_OUT_RING_ADDR + 128u);
            const auto *s1 = (const float *)DS_L1_OUT_RING_ADDR;
            const auto *s3 = (const float *)(DS_L1_OUT_RING_ADDR + 128u);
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

    // Phase 2A: w2[0..511] across all 6 experts = 120 groups of 8 contiguous out_tiles (1 batch/core on 120 cores!)
    for (uint32_t grp = rank; grp < 120u; grp += nc) {
        const uint32_t k = grp / 20u;
        const uint32_t q_base = (grp - k * 20u) * 8u;
        const uint32_t slot_addr = mb.slot_addrs[k];
        if ((mb.missing_mask & (1u << k)) != 0u || slot_addr == 0u) {
            memset((void *)DS_L1_OUT_RING_ADDR, 0, 1024u);
        } else {
            run_mxfp4_pages_mvmul_batched(slot_addr, 360u + q_base, 8u, 2u, DS_L1_ATTN_ACT_ADDR + k * 1152u,
                                          DS_L1_OUT_RING_ADDR);
        }
        const uint32_t dst_lead = DS_L1_SCRATCH_ADDR + (k * 160u + q_base) * 128u;
        if (rank == 0u) {
            memcpy((void *)dst_lead, (const void *)DS_L1_OUT_RING_ADDR, 1024u);
        } else {
            noc0_write_sync(c.lead_coord, dst_lead, DS_L1_OUT_RING_ADDR, 1024u);
        }
    }
    sync_chip();

    if (rank == 0u) {
        accum_6experts_o2((float *)acc_lead_f32_l1, (const float *)DS_L1_SCRATCH_ADDR);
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
            run_mxfp4_pages_mvmul_batched(slot_addr, 520u + r, 1u, 1u, DS_L1_ATTN_ACT_ADDR + k * 1152u + 512u * 2u,
                                          DS_L1_OUT_RING_ADDR);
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
        accum_6experts_o2((float *)acc_lead_f32_l1, (const float *)DS_L1_SCRATCH_ADDR);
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

    const uint32_t dense_wfmt = (ld.flags & DS_LAYER_FLAG_BFP4_DENSE) ? 1u : 0u;
    const uint32_t part_ch_stride = 40u * (6144u / 16u) * ((dense_wfmt == 1u) ? 144u : 272u);
    constexpr float kInvSqrtDim = 0.013975424859373686f;           // 5120^-0.5
    float gates[4] = {};

    for (uint32_t s = 0u; s < 4u; ++s) {
        run_bfp8_mvmul_generic(ld.engram_wkv_addr + s * part_ch_stride, DS_DIM, 6144u, DS_L1_ATTN_ACT_ADDR,
                               DS_L1_FFN_ACC_ADDR, false, (s == 0u), dense_wfmt);
        if (rank == 0u) {
            noc0_read_sync(c.dram_noc0[0], ld.engram_gate_addr + s * DS_DIM * 4u, DS_L1_NORM_W_ADDR, DS_DIM * 4u);
            const auto *xs = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + s * DS_DIM * 2u);
            const auto *ks = (const float *)DS_L1_FFN_ACC_ADDR;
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
    run_bfp8_mvmul_generic(ld.engram_wkv_addr + 4u * part_ch_stride, DS_DIM, 6144u, DS_L1_ATTN_ACT_ADDR,
                           DS_L1_FFN_ACC_ADDR, false, false, dense_wfmt);
    if (rank == 0u) {
        const auto *val = (const float *)DS_L1_FFN_ACC_ADDR;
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

static inline uint32_t far_kv_half_ring_addr(uint32_t scratch_dram_addr, uint32_t layer_idx, uint32_t pos) {
    const uint32_t src_idx = (layer_idx == 2u) ? 0u : (layer_idx == 8u) ? 1u : 2u;
    return scratch_dram_addr + 0x100000u + src_idx * 0x10000u + ((pos >> 1) & 15u) * 4096u;
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_layer_attn(uint32_t layer_idx, uint32_t pos) {
    const volatile DsDecodeConfig &c = cfg_ro();
    const volatile DsLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const bool use_far_rope = (layer_idx >= 2u);
    const bool is_far_src = (ld.flags & DS_LAYER_FLAG_HAS_FAR_SRC) != 0u;
    const bool is_ratio2 = (ld.flags & DS_LAYER_FLAG_FAR_RATIO2) != 0u;
    const uint32_t dense_wfmt = (ld.flags & DS_LAYER_FLAG_BFP4_DENSE) ? 1u : 0u;
    const uint32_t dense_tile_b = (dense_wfmt == 1u) ? 144u : 272u;

    // 0. Optional Far-KV Compressor (layers 2, 8, 14, 20)
    if (is_far_src) {
        constexpr uint32_t kCompMatCh = 4u * (DS_DIM / 16u) * 272u; // 348,160 B/ch
        run_bfp8_mvmul_generic(ld.far_proj_addr, DS_HEAD_DIM, DS_DIM, DS_L1_H_NORM_ADDR, DS_L1_Q_F32_ADDR, false, true);
        if (is_ratio2) {
            run_bfp8_mvmul_generic(ld.far_proj_addr + kCompMatCh, DS_HEAD_DIM, DS_DIM, DS_L1_H_NORM_ADDR,
                                   DS_L1_OUT_RING_ADDR, false, false);
            if (rank == 0u) {
                const uint32_t norm_dram = ld.far_proj_addr + 2u * kCompMatCh;
                const uint32_t half_dram = far_kv_half_ring_addr(c.scratch_dram_addr, layer_idx, pos);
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

    struct alignas(16) AttnBcastMeta {
        uint32_t t_start;
        uint32_t n_swa;
        uint32_t n_far;
        uint32_t swa_ring_addr;
        uint32_t far_addr;
        uint32_t _pad[3];
        float sinks[16];
        float cos32[32];
        float sin32[32];
    };
    static_assert(sizeof(AttnBcastMeta) == 352u, "AttnBcastMeta must be 352 B");

    struct alignas(16) AttnChunkPartial {
        float lmax;
        float lsum;
        uint32_t valid;
        uint32_t _pad;
        float o[512];
    };
    static_assert(sizeof(AttnChunkPartial) == 2064u, "AttnChunkPartial must be 2064 B");

    // 1. Load attn_meta (7,424 B) on Lead Core 0 + broadcast H_NORM (if not already broadcast by Far-KV)
    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], ld.attn_meta_addr, DS_L1_ATTN_META_ADDR, 7424u);
        if (!is_far_src) {
            noc0_mcast_all(DS_L1_H_NORM_ADDR, DS_L1_H_NORM_ADDR, DS_DIM * 2u, false);
        }
    }
    if (!is_far_src) {
        sync_chip();
    }

    // 2. Fused wq_a ([1280, 5120] = 80 cores) + wkv ([512, 5120] = 32 cores) in ONE 112-core pass!
    if (c.num_cores >= 112u) {
        if (rank < 80u) {
            run_bfp8_mvmul_core(ld.attn_wq_a_addr, 1280u, DS_DIM, DS_L1_H_NORM_ADDR, DS_L1_SCRATCH_ADDR, rank, 80u);
        } else if (rank < 112u) {
            run_bfp8_mvmul_core(ld.attn_wkv_addr, 512u, DS_DIM, DS_L1_H_NORM_ADDR, DS_L1_SCRATCH_ADDR + 0x2000u,
                                rank - 80u, 32u);
        }
        sync_chip();
    } else {
        run_bfp8_mvmul_generic(ld.attn_wq_a_addr, 1280u, DS_DIM, DS_L1_H_NORM_ADDR, DS_L1_SCRATCH_ADDR, false, false);
        run_bfp8_mvmul_generic(ld.attn_wkv_addr, 512u, DS_DIM, DS_L1_H_NORM_ADDR, DS_L1_SCRATCH_ADDR + 0x2000u, false,
                               false);
    }

    if (rank == 0u) {
        // q_norm -> BF16 qr[1280] at DS_L1_ATTN_ACT_ADDR
        const auto *qa = (const float *)DS_L1_SCRATCH_ADDR;
        const auto *qn_w = (const float *)DS_L1_ATTN_META_ADDR;
        auto *qr_bf16 = (uint16_t *)DS_L1_ATTN_ACT_ADDR;
        float sq_q = 0.0f;
        for (uint32_t i = 0u; i < 1280u; ++i) {
            const float v = ds_math::bf16_to_f32(ds_math::f32_to_bf16(qa[i]));
            sq_q += v * v;
        }
        const float inv_rms_q = ds_math::fast_rsqrt(sq_q * (1.0f / 1280.0f) + 1.0e-20f);
        for (uint32_t i = 0u; i < 1280u; ++i) {
            const float v = ds_math::bf16_to_f32(ds_math::f32_to_bf16(qa[i]));
            qr_bf16[i] = ds_math::f32_to_bf16(v * inv_rms_q * qn_w[i]);
        }

        // kv_norm + RoPE -> write BF16 kv[512] (1,024 B) into DRAM SWA ring slot (pos % 160)
        auto *meta = (AttnBcastMeta *)DS_L1_SCALAR_ADDR;
        compute_rope_sincos(pos, use_far_rope, meta->cos32, meta->sin32);

        const auto *kv_raw = (const float *)(DS_L1_SCRATCH_ADDR + 0x2000u);
        const auto *kvn_w = (const float *)(DS_L1_ATTN_META_ADDR + 1280u * 4u);
        auto *kv_cur = (float *)(DS_L1_SCRATCH_ADDR + 0x3000u);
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
        apply_rope_64(kv_cur + 448u, meta->cos32, meta->sin32, false);

        auto *kv_bf16_stg = (uint16_t *)(DS_L1_SCRATCH_ADDR + 0x4000u);
        for (uint32_t i = 0u; i < 512u; ++i) {
            kv_bf16_stg[i] = ds_math::f32_to_bf16(kv_cur[i]);
        }
        FENCE();
        const uint32_t cur_slot = pos % DS_SWA_RING;
        noc0_write_sync(c.dram_noc0[cur_slot & 7u], ld.swa_ring_addr + (cur_slot >> 3) * 1024u,
                        DS_L1_SCRATCH_ADDR + 0x4000u, 1024u);

        const uint32_t t_start = (pos >= (DS_SWA_WINDOW - 1u)) ? (pos - (DS_SWA_WINDOW - 1u)) : 0u;
        const uint32_t n_swa = pos - t_start + 1u;
        uint32_t n_far = 0u;
        uint32_t far_addr = 0u;
        if (layer_idx >= 2u) {
            const uint32_t src_l = (layer_idx < 8u) ? 2u : (layer_idx < 14u) ? 8u : (layer_idx < 20u) ? 14u : 20u;
            far_addr = layer_desc(src_l).far_kv_addr;
            const uint32_t comp_len = (layer_idx < 20u) ? ((pos + 1u) >> 1) : (pos + 1u);
            const uint32_t max_far = (160u > n_swa) ? (160u - n_swa) : 0u;
            n_far = (comp_len <= max_far) ? comp_len : max_far;
        }

        meta->t_start = t_start;
        meta->n_swa = n_swa;
        meta->n_far = n_far;
        meta->swa_ring_addr = ld.swa_ring_addr;
        meta->far_addr = far_addr;
        const auto *sinks_src = (const float *)(DS_L1_ATTN_META_ADDR + (1280u + 512u) * 4u) + c.chip_rank * 16u;
        for (uint32_t h = 0u; h < DS_ATTN_HEADS_CHIP; ++h) {
            meta->sinks[h] = sinks_src[h];
        }
        FENCE();
        noc0_mcast_all(DS_L1_ATTN_ACT_ADDR, DS_L1_ATTN_ACT_ADDR, 1280u * 2u, false);
        noc0_mcast_all(DS_L1_SCALAR_ADDR, DS_L1_SCALAR_ADDR, sizeof(AttnBcastMeta), false);
    }
    sync_chip();

    // 3. q_b = qr @ wq_b^T ([8192, 1280]/chip -> 16 heads x 512) -> DS_L1_Q_F32_ADDR (32 KiB)
    run_bfp8_mvmul_generic(ld.attn_wq_b_addr, 8192u, 1280u, DS_L1_ATTN_ACT_ADDR, DS_L1_Q_F32_ADDR, false, false,
                           dense_wfmt);
    if (rank == 0u) {
        noc0_mcast_all(DS_L1_Q_F32_ADDR, DS_L1_Q_F32_ADDR, 32768u, false);
    }
    sync_chip();

    // Parallel 64-core MLA Attention: 16 heads x 4 KV-position chunks (16-core fallback if nc < 64)
    const uint32_t t_ac0 = wall_clock();
    {
        const uint32_t nc = c.num_cores;
        const uint32_t cph = (nc >= 64u) ? 4u : 1u;
        const uint32_t total_tasks = DS_ATTN_HEADS_CHIP * cph;
        const auto &meta = *(const AttnBcastMeta *)DS_L1_SCALAR_ADDR;
        const uint32_t n_swa = meta.n_swa;
        const uint32_t n_kv = n_swa + meta.n_far;
        constexpr float kAttnScale = 0.04419417382415922f; // 512^-0.5
        constexpr uint32_t kPartStride = 0x900u;           // 2,304 B (>= 2,064 B, 16B aligned)
        auto *scores = (float *)(DS_L1_SCRATCH_ADDR + 0x3000u);
        const uint32_t kv_local = DS_L1_SCRATCH_ADDR + 0x4000u;

        for (uint32_t task = rank; task < total_tasks; task += nc) {
            const uint32_t h = (cph == 4u) ? (task >> 2) : task;
            const uint32_t chunk = (cph == 4u) ? (task & 3u) : 0u;
            const uint32_t k0 = (cph == 4u) ? ((chunk * n_kv) >> 2) : 0u;
            const uint32_t k1 = (cph == 4u) ? (((chunk + 1u) * n_kv) >> 2) : n_kv;
            const uint32_t nk = k1 - k0;

            auto *qh = (float *)(DS_L1_Q_F32_ADDR + h * 512u * 4u);
            for (uint32_t d = 0u; d < 512u; ++d) {
                qh[d] = ds_math::bf16_to_f32(ds_math::f32_to_bf16(qh[d]));
            }
            apply_rope_64(qh + 448u, meta.cos32, meta.sin32, false);

            // Stream this chunk's KV rows asynchronously from 8-bank striped GDDR6 in parallel across 64 cores
            const uint32_t kv_vc = rank & 3u;
            uint32_t kv_rd_issued = PHYS_RD32(kNoc0RdResp);
            for (uint32_t j = 0u; j < nk; ++j) {
                const uint32_t k = k0 + j;
                if (k < n_swa) {
                    const uint32_t sl = (meta.t_start + k) % DS_SWA_RING;
                    noc0_read_chunked(c.dram_noc0[sl & 7u], meta.swa_ring_addr + (sl >> 3) * 1024u,
                                      kv_local + j * 1024u, 1024u, 0u, kv_vc, kv_rd_issued);
                } else {
                    const uint32_t fk = k - n_swa;
                    noc0_read_chunked(c.dram_noc0[fk & 7u], meta.far_addr + (fk >> 3) * 1024u,
                                      kv_local + j * 1024u, 1024u, 0u, kv_vc, kv_rd_issued);
                }
            }
            if (nk > 0u) {
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - kv_rd_issued) < 0 || !noc_id_idle(kNoc0, 0u)) {
                }
                FENCE();
            }

            const uint32_t slot_addr = DS_L1_SCRATCH_ADDR + chunk * kPartStride;
            auto *part = (AttnChunkPartial *)slot_addr;
            float lmax = (chunk == 0u) ? meta.sinks[h] : -1.0e30f;
            float lsum = 0.0f;
            if (nk >= 16u && nk <= 512u) {
                // Stage-6C: Dual-RISC parallel B=1 attention! BRISC computes [0, kmid), NCRISC computes [kmid, nk).
                constexpr uint32_t kNcPartialAddr = DS_L1_OUT_RING_ADDR + 0x3000u;
                const uint32_t kmid = nk >> 1;
                volatile DsAttnHalfDesc &ad = *(volatile DsAttnHalfDesc *)DS_L1_HC4_DESC_ADDR;
                ad.qh_l1_addr = uint32_t((uintptr_t)qh);
                ad.kv_swa_base_addr = kv_local;
                ad.kv_far_base_addr = kv_local;
                ad.scores_l1_addr = DS_L1_SCRATCH_ADDR + 0x3400u;
                ad.out_partial_l1_addr = kNcPartialAddr;
                ad.swa_r0 = kmid;
                ad.swa_r1 = nk;
                ad.far_r0 = 0u;
                ad.far_r1 = 0u;
                FENCE();
                volatile DsWorkerMailbox &wm = wmb();
                const uint32_t seq = ++g_worker_seq;
                wm.cmd = DS_WCMD_ATTN_HALF;
                FENCE();
                wm.go = seq;
                FENCE();

                for (uint32_t j = 0u; j < kmid; ++j) {
                    const float sc = dot_bf16_512_o2(qh, (const uint16_t *)(kv_local + j * 1024u)) * kAttnScale;
                    scores[j] = sc;
                    if (sc > lmax) {
                        lmax = sc;
                    }
                }
                lsum = (chunk == 0u) ? ds_math::fast_exp(meta.sinks[h] - lmax) : 0.0f;
                for (uint32_t d = 0u; d < 512u; ++d) {
                    part->o[d] = 0.0f;
                }
                for (uint32_t j = 0u; j < kmid; ++j) {
                    const float pk = ds_math::fast_exp(scores[j] - lmax);
                    lsum += pk;
                    axpy_bf16_512_o2(part->o, pk, (const uint16_t *)(kv_local + j * 1024u));
                }

                for (uint32_t r = 1u; r <= 4u; ++r) {
                    while (wm.done[r] != seq) {
                        FENCE();
                    }
                }
                FENCE();
                const auto *nc_p = (const DsAttnChunkPartial *)kNcPartialAddr;
                const float gmax = (nc_p->lmax > lmax) ? nc_p->lmax : lmax;
                const float w_br = ds_math::fast_exp(lmax - gmax);
                const float w_nc = ds_math::fast_exp(nc_p->lmax - gmax);
                for (uint32_t d = 0u; d < 512u; ++d) {
                    part->o[d] = w_br * part->o[d] + w_nc * nc_p->o[d];
                }
                lmax = gmax;
                lsum = w_br * lsum + w_nc * nc_p->lsum;
            } else {
                for (uint32_t j = 0u; j < nk; ++j) {
                    const float sc = dot_bf16_512_o2(qh, (const uint16_t *)(kv_local + j * 1024u)) * kAttnScale;
                    scores[j] = sc;
                    if (sc > lmax) {
                        lmax = sc;
                    }
                }
                lsum = (chunk == 0u) ? ds_math::fast_exp(meta.sinks[h] - lmax) : 0.0f;
                for (uint32_t d = 0u; d < 512u; ++d) {
                    part->o[d] = 0.0f;
                }
                for (uint32_t j = 0u; j < nk; ++j) {
                    const float pk = ds_math::fast_exp(scores[j] - lmax);
                    lsum += pk;
                    axpy_bf16_512_o2(part->o, pk, (const uint16_t *)(kv_local + j * 1024u));
                }
            }

            if (cph == 1u) {
                const float inv_tot = ds_math::fast_rcp(lsum);
                for (uint32_t d = 0u; d < 512u; ++d) {
                    part->o[d] *= inv_tot;
                }
                apply_rope_64(part->o + 448u, meta.cos32, meta.sin32, true);
                auto *o_stg = (uint16_t *)(DS_L1_SCRATCH_ADDR + 0x3800u);
                for (uint32_t d = 0u; d < 512u; ++d) {
                    o_stg[d] = ds_math::f32_to_bf16(part->o[d]);
                }
                FENCE();
                const uint32_t dst_lead = DS_L1_ATTN_ACT_ADDR + h * 1024u;
                if (rank == 0u) {
                    memcpy((void *)dst_lead, (const void *)o_stg, 1024u);
                } else {
                    noc0_write_sync(c.lead_coord, dst_lead, DS_L1_SCRATCH_ADDR + 0x3800u, 1024u);
                }
            } else {
                part->lmax = lmax;
                part->lsum = lsum;
                part->valid = (nk > 0u || chunk == 0u) ? 1u : 0u;
                part->_pad = 0u;
                FENCE();
                if (chunk != 0u) {
                    noc0_write_sync(c.all_coords[h * 4u], slot_addr, slot_addr, sizeof(AttnChunkPartial));
                }
            }
        }
        sync_chip();

        // Phase 2: 16 head-owner cores (rank = h*4) merge their 4 KV chunks in parallel -> Lead Core 0!
        if (cph == 4u) {
            if (rank < 64u && (rank & 3u) == 0u) {
                const uint32_t h = rank >> 2;
                const auto *p0 = (const AttnChunkPartial *)(DS_L1_SCRATCH_ADDR + 0u * kPartStride);
                const auto *p1 = (const AttnChunkPartial *)(DS_L1_SCRATCH_ADDR + 1u * kPartStride);
                const auto *p2 = (const AttnChunkPartial *)(DS_L1_SCRATCH_ADDR + 2u * kPartStride);
                const auto *p3 = (const AttnChunkPartial *)(DS_L1_SCRATCH_ADDR + 3u * kPartStride);
                float gmax = p0->lmax;
                if (p1->valid != 0u && p1->lmax > gmax) gmax = p1->lmax;
                if (p2->valid != 0u && p2->lmax > gmax) gmax = p2->lmax;
                if (p3->valid != 0u && p3->lmax > gmax) gmax = p3->lmax;

                const float w0 = ds_math::fast_exp(p0->lmax - gmax);
                const float w1 = (p1->valid != 0u) ? ds_math::fast_exp(p1->lmax - gmax) : 0.0f;
                const float w2 = (p2->valid != 0u) ? ds_math::fast_exp(p2->lmax - gmax) : 0.0f;
                const float w3 = (p3->valid != 0u) ? ds_math::fast_exp(p3->lmax - gmax) : 0.0f;
                const float inv_tot = ds_math::fast_rcp(w0 * p0->lsum + w1 * p1->lsum + w2 * p2->lsum + w3 * p3->lsum);
                const float s0 = w0 * inv_tot;
                const float s1 = w1 * inv_tot;
                const float s2 = w2 * inv_tot;
                const float s3 = w3 * inv_tot;

                auto *o_m = (float *)(DS_L1_SCRATCH_ADDR + 0x2400u);
                for (uint32_t d = 0u; d < 512u; ++d) {
                    o_m[d] = (s0 * p0->o[d] + s1 * p1->o[d]) + (s2 * p2->o[d] + s3 * p3->o[d]);
                }
                apply_rope_64(o_m + 448u, meta.cos32, meta.sin32, true);
                auto *o_stg = (uint16_t *)(DS_L1_SCRATCH_ADDR + 0x3800u);
                for (uint32_t d = 0u; d < 512u; ++d) {
                    o_stg[d] = ds_math::f32_to_bf16(o_m[d]);
                }
                FENCE();
                const uint32_t dst_lead = DS_L1_ATTN_ACT_ADDR + h * 1024u;
                if (rank == 0u) {
                    memcpy((void *)dst_lead, (const void *)o_stg, 1024u);
                } else {
                    noc0_write_sync(c.lead_coord, dst_lead, DS_L1_SCRATCH_ADDR + 0x3800u, 1024u);
                }
            }
            sync_chip();
        }
    }
    if (rank == 0u) {
        g_attn_core_cycles += uint64_t(wall_clock() - t_ac0);
    }

    // 5. Fused Block-diagonal wo_a (2 groups/chip: [1024, 4096] each -> 60+60=120 cores in ONE pass!)
    const uint32_t wo_a_grp1_off = 8u * (256u * dense_tile_b);
    if (c.num_cores >= 120u) {
        if (rank == 0u) {
            noc0_mcast_all(DS_L1_ATTN_ACT_ADDR, DS_L1_ATTN_ACT_ADDR, 16384u, false);
        }
        sync_chip();
        if (rank < 60u) {
            run_bfp8_mvmul_core(ld.attn_wo_a_addr, 1024u, 4096u, DS_L1_ATTN_ACT_ADDR, DS_L1_SCRATCH_ADDR, rank, 60u,
                                dense_wfmt);
        } else if (rank < 120u) {
            run_bfp8_mvmul_core(ld.attn_wo_a_addr + wo_a_grp1_off, 1024u, 4096u, DS_L1_ATTN_ACT_ADDR + 8192u,
                                DS_L1_SCRATCH_ADDR + 4096u, rank - 60u, 60u, dense_wfmt);
        }
        sync_chip();
        if (rank == 0u) {
            const auto *src = (const float *)DS_L1_SCRATCH_ADDR;
            auto *dst = (uint16_t *)DS_L1_H_NORM_ADDR;
            for (uint32_t i = 0u; i < 2048u; ++i) {
                dst[i] = ds_math::f32_to_bf16(src[i]);
            }
            FENCE();
            noc0_mcast_all(DS_L1_H_NORM_ADDR, DS_L1_H_NORM_ADDR, 2048u * 2u, false);
        }
        sync_chip();
    } else {
        run_bfp8_mvmul_generic(ld.attn_wo_a_addr, 1024u, 4096u, DS_L1_ATTN_ACT_ADDR, DS_L1_SCRATCH_ADDR, false, true,
                               dense_wfmt);
        if (rank == 0u) {
            const auto *src = (const float *)DS_L1_SCRATCH_ADDR;
            auto *dst = (uint16_t *)DS_L1_H_NORM_ADDR;
            for (uint32_t i = 0u; i < 1024u; ++i) {
                dst[i] = ds_math::f32_to_bf16(src[i]);
            }
            FENCE();
        }
        sync_chip();

        run_bfp8_mvmul_generic(ld.attn_wo_a_addr + wo_a_grp1_off, 1024u, 4096u, DS_L1_ATTN_ACT_ADDR + 8192u,
                               DS_L1_SCRATCH_ADDR, false, true, dense_wfmt);
        if (rank == 0u) {
            const auto *src = (const float *)DS_L1_SCRATCH_ADDR;
            auto *dst = (uint16_t *)(DS_L1_H_NORM_ADDR + 1024u * 2u);
            for (uint32_t i = 0u; i < 1024u; ++i) {
                dst[i] = ds_math::f32_to_bf16(src[i]);
            }
            FENCE();
        }
        sync_chip();
    }

    // 6. wo_b ([5120, 2048] RowParallel) + 4-chip ERISC1 All-Reduce -> DS_L1_OUT_RING_ADDR
    run_bfp8_mvmul_generic(ld.attn_wo_b_addr, DS_DIM, 2048u, DS_L1_H_NORM_ADDR, DS_L1_OUT_RING_ADDR, true,
                           (c.num_cores < 120u), dense_wfmt);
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
    g_attn_core_cycles = 0u;
    g_attn_qa_cycles = 0u;
    g_attn_qb_cycles = 0u;
    g_attn_wo_cycles = 0u;
    g_mxfp4_exp_cycles = 0u;
    g_mxfp4_mm_cycles = 0u;
    uint32_t host_wait_cyc = 0u;
    uint64_t hc_cyc = 0u;
    uint64_t attn_cyc = 0u;
    uint64_t router_cyc = 0u;
    uint64_t shared_cyc = 0u;
    uint64_t mxfp4_cyc = 0u;
    uint64_t engram_cyc = 0u;
    uint64_t lmhead_cyc = 0u;

    float cur_pre[4] = {1.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t l = 0u; l < n_layers; ++l) {
        const volatile DsLayerDesc &ld = layer_desc(l);

        // 0a. DSpark hook: at layers 37, 38, 39 save mean of the 4 streams [5120] BF16 into DSpark's 160-row hidden ring
        if (l >= 37u && l <= 39u && c.dspark_hidden_ring_dram_addr != 0u) {
            if (rank == 0u) {
                const auto *s0 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 0u * DS_DIM * 2u);
                const auto *s1 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 1u * DS_DIM * 2u);
                const auto *s2 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 2u * DS_DIM * 2u);
                const auto *s3 = (const uint16_t *)(DS_L1_X_STREAMS_ADDR + 3u * DS_DIM * 2u);
                auto *mean_stg = (uint16_t *)DS_L1_H_NORM_ADDR;
                for (uint32_t d = 0u; d < DS_DIM; ++d) {
                    const float mv = 0.25f * ((ds_math::bf16_to_f32(s0[d]) + ds_math::bf16_to_f32(s1[d])) +
                                              (ds_math::bf16_to_f32(s2[d]) + ds_math::bf16_to_f32(s3[d])));
                    mean_stg[d] = ds_math::f32_to_bf16(mv);
                }
                FENCE();
                const uint32_t hslot = pos % DS_SWA_RING;
                const uint32_t haddr =
                    c.dspark_hidden_ring_dram_addr + (hslot >> 3) * (3u * DS_DIM * 2u) + (l - 37u) * (DS_DIM * 2u);
                noc0_write_sync(c.dram_noc0[hslot & 7u], haddr, DS_L1_H_NORM_ADDR, DS_DIM * 2u);
            }
            sync_chip();
        }

        // 0. Optional Engram residual injection (layers 1 and 14)
        if ((ld.flags & DS_LAYER_FLAG_HAS_ENGRAM) != 0u) {
            const uint32_t ts = wall_clock();
            run_engram_layer(l);
            if (rank == 0u) engram_cyc += uint64_t(wall_clock() - ts);
        }

        // 1. Pre-Attention Sinkhorn (hc_attn) + hc_pre(cur_pre) + attn_norm -> DS_L1_H_NORM_ADDR
        float attn_pre[4] = {};
        float attn_post[4] = {};
        float attn_comb[16] = {};
        {
            const uint32_t ts = wall_clock();
            run_hc_mixes_and_norm(ld.hc_attn_addr, cur_pre, attn_pre, attn_post, attn_comb, DS_L1_H_NORM_ADDR);
            if (rank == 0u) hc_cyc += uint64_t(wall_clock() - ts);
        }

        // 2. MLA SWA-128 (+ Far-KV for l >= 2) Attention + 4-chip ERISC1 All-Reduce -> DS_L1_OUT_RING_ADDR
        {
            const uint32_t ts = wall_clock();
            const uint32_t e0 = g_eth_cycles;
            run_layer_attn(l, pos);
            if (rank == 0u) {
                const uint32_t dt = wall_clock() - ts;
                const uint32_t de = g_eth_cycles - e0;
                attn_cyc += uint64_t((dt > de) ? (dt - de) : 0u);
            }
        }

        // 3. Post-Attention Sinkhorn residual update (parallel across 80 cores!)
        {
            const uint32_t ts = wall_clock();
            apply_hc_post_parallel(DS_L1_OUT_RING_ADDR, attn_post, attn_comb);
            if (rank == 0u) hc_cyc += uint64_t(wall_clock() - ts);
        }

        // 4. Pre-FFN Sinkhorn (hc_ffn) + hc_pre(attn_pre) + ffn_norm -> DS_L1_H_NORM_ADDR
        float ffn_pre[4] = {};
        float ffn_post[4] = {};
        float ffn_comb[16] = {};
        {
            const uint32_t ts = wall_clock();
            run_hc_mixes_and_norm(ld.hc_ffn_addr, attn_pre, ffn_pre, ffn_post, ffn_comb, DS_L1_H_NORM_ADDR);
            if (rank == 0u) hc_cyc += uint64_t(wall_clock() - ts);
        }

        // 5. Router [384, 5120] BFP8 MVMUL -> sqrt(softplus) + router_bias -> Top-6 (*1.5) -> router_seq
        //    Also broadcasts DS_L1_H_NORM_ADDR ONCE for router + shared_w1 + shared_w3 + 6-expert MXFP4!
        {
            const uint32_t ts = wall_clock();
            run_bfp8_mvmul_generic(ld.router_gate_addr, DS_NUM_EXPERTS, DS_DIM, DS_L1_H_NORM_ADDR, DS_L1_SCRATCH_ADDR,
                                   false, true);

            if (rank == 0u) {
                noc0_read_sync(c.dram_noc0[0], ld.router_bias_addr, DS_L1_RTR_BIAS_ADDR, DS_NUM_EXPERTS * 4u);
                const auto *logits = (const float *)DS_L1_SCRATCH_ADDR;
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
                push_router_host_dma(DS_L1_H_NORM_ADDR, DS_DIM * 2u);
                mb.router_seq = rseq;
                FENCE();
            }
            sync_chip();
            if (rank == 0u) router_cyc += uint64_t(wall_clock() - ts);
        }

        // 6. Fused Shared Expert (w1 36 cores + w3 36 cores in ONE 72-core pass! H_NORM already broadcast!)
        {
            const uint32_t ts = wall_clock();
            const uint32_t dense_wfmt = (ld.flags & DS_LAYER_FLAG_BFP4_DENSE) ? 1u : 0u;
            if (c.num_cores >= 72u) {
                if (rank < 36u) {
                    run_bfp8_mvmul_core(ld.shared_w1_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, DS_L1_H_NORM_ADDR,
                                        DS_L1_Q_F32_ADDR, rank, 36u, dense_wfmt);
                } else if (rank < 72u) {
                    run_bfp8_mvmul_core(ld.shared_w3_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, DS_L1_H_NORM_ADDR,
                                        DS_L1_SCRATCH_ADDR, rank - 36u, 36u, dense_wfmt);
                }
                sync_chip();
            } else {
                run_bfp8_mvmul_generic(ld.shared_w1_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, DS_L1_H_NORM_ADDR,
                                       DS_L1_Q_F32_ADDR, false, false, dense_wfmt);
                run_bfp8_mvmul_generic(ld.shared_w3_addr, DS_MOE_HIDDEN_CHIP, DS_DIM, DS_L1_H_NORM_ADDR,
                                       DS_L1_SCRATCH_ADDR, false, false, dense_wfmt);
            }
            if (rank == 0u) {
                const auto *g = (const float *)DS_L1_Q_F32_ADDR;
                const auto *u = (const float *)DS_L1_SCRATCH_ADDR;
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
                noc0_mcast_all(DS_L1_ATTN_ACT_ADDR, DS_L1_ATTN_ACT_ADDR, DS_MOE_HIDDEN_CHIP * 2u, false);
            }
            sync_chip();
            run_bfp8_mvmul_generic(ld.shared_w2_addr, DS_DIM, DS_MOE_HIDDEN_CHIP, DS_L1_ATTN_ACT_ADDR,
                                   DS_L1_FFN_ACC_ADDR, false, false, dense_wfmt);
            if (rank == 0u) shared_cyc += uint64_t(wall_clock() - ts);
        }

        // 7. Wait for host slots_ready_seq == router_seq and mcast slot_addrs + router_weights (H_NORM already on all cores!)
        uint32_t target_seq = 0u;
        bool has_cpu_miss = false;
        if (rank == 0u) {
            if (!bypass_host_dma) {
                const uint32_t t_w0 = wall_clock();
                target_seq = mb.router_seq;
                while (mb.slots_ready_seq != target_seq) {
                    FENCE();
                }
                host_wait_cyc += (wall_clock() - t_w0);
                has_cpu_miss = (c.chip_rank == 0u && mb.cpu_miss_active != 0u);
            }
            noc0_mcast_all(DS_L1_STEP_MB_ADDR + offsetof(DsStepMailbox, router_weights),
                           DS_L1_STEP_MB_ADDR + offsetof(DsStepMailbox, router_weights), 32u, false);
            noc0_mcast_all(DS_L1_STEP_MB_ADDR + offsetof(DsStepMailbox, slots_ready_seq),
                           DS_L1_STEP_MB_ADDR + offsetof(DsStepMailbox, slots_ready_seq),
                           sizeof(uint32_t) * (4u + DS_MAX_UNIQUE_EXPERTS), false);
        }
        sync_chip();

        // 8. Fused 6-Expert Parallel MXFP4 SwiGLU (108/120/120 core utilization!)
        {
            const uint32_t ts = wall_clock();
            run_mxfp4_6experts_fused(DS_L1_H_NORM_ADDR, DS_L1_FFN_ACC_ADDR);
            if (rank == 0u) mxfp4_cyc += uint64_t(wall_clock() - ts);
        }

        // 9. Single 4-chip ERISC1 All-Reduce over shared + hit routed experts (+ Zen-5 cold misses on chip 0)
        if (rank == 0u) {
            if (has_cpu_miss) {
                const uint32_t t_w0 = wall_clock();
                while (mb.cpu_miss_seq != target_seq) {
                    FENCE();
                }
                host_wait_cyc += (wall_clock() - t_w0);
                noc0_read_sync(c.dram_noc0[0], c.scratch_dram_addr + DS_CPU_MISS_OUT_OFF, DS_L1_SCRATCH_ADDR,
                               DS_DIM * 4u);
                add_f32_o2((float *)DS_L1_FFN_ACC_ADDR, (const float *)DS_L1_SCRATCH_ADDR, DS_DIM);
            }
            memcpy((void *)DS_L1_OUT_RING_ADDR, (const void *)DS_L1_FFN_ACC_ADDR, DS_DIM * 4u);
            FENCE();
        }
        if (c.num_chips > 1u) {
            erisc_all_reduce_f32_chip(DS_L1_OUT_RING_ADDR, DS_DIM);
        } else {
            sync_chip();
        }
        {
            const uint32_t ts = wall_clock();
            apply_hc_post_parallel(DS_L1_OUT_RING_ADDR, ffn_post, ffn_comb);
            for (uint32_t i = 0u; i < 4u; ++i) {
                cur_pre[i] = ffn_pre[i];
            }
            if (rank == 0u) hc_cyc += uint64_t(wall_clock() - ts);
        }
    }

    // Optional Final Collapse + RMSNorm + 4-Chip LM Head ([32320, 5120]/chip BFP8) + Local Argmax
    if (run_lm_head) {
        const uint32_t ts = wall_clock();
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
        if (rank == 0u) lmhead_cyc += uint64_t(wall_clock() - ts);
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
        pr.wait_cycles = uint64_t(host_wait_cyc);
        pr.total_cycles = uint64_t(tot);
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

#include "ds_verify_brisc.h"
#include "ds_dspark_brisc.h"
#include "ds_prefill32_brisc.h"

extern "C" uint32_t __bss_start[];
extern "C" uint32_t __bss_end[];

extern "C" [[gnu::optimize("Os")]] void brisc_main() {
    disable_dcache_and_sg();
    ds_nf2_init_local_lut();
    for (volatile uint32_t *p = __bss_start; p < __bss_end; ++p) {
        *p = 0u;
    }
    FENCE();
    g_sync_epoch = 0u;
    *(volatile uint32_t *)DS_L1_SYNC_GO_ADDR = 0u;
    g_worker_seq = 0u;
    g_eth_cycles = 0u;
    g_tensix_mode = 0u;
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
        } else if (local_cmd.op == DS_OP_STEP_DSPARK) {
            run_dspark_step(local_cmd);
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
            if (local_cmd.m_rows > 1u) {
                run_decode_layers_multi(local_cmd, nl, (local_cmd.flags & 1u) != 0u);
            } else {
                run_decode_layers_real(local_cmd, nl, (local_cmd.flags & 1u) != 0u);
            }
        } else if (local_cmd.op == DS_OP_STEP_PREFILL_32) {
            const uint32_t nl =
                (local_cmd.max_layers > 0u && local_cmd.max_layers <= DS_NUM_LAYERS) ? local_cmd.max_layers : DS_NUM_LAYERS;
            run_prefill_32(local_cmd, nl, (local_cmd.flags & 1u) != 0u);
        } else if (local_cmd.op == DS_OP_STEP_PREFILL_256) {
            const uint32_t nl =
                (local_cmd.max_layers > 0u && local_cmd.max_layers <= DS_NUM_LAYERS) ? local_cmd.max_layers : DS_NUM_LAYERS;
            run_prefill_256(local_cmd, nl, (local_cmd.flags & 1u) != 0u);
        }

        sync_chip();
        if (c.core_rank == 0u) {
            mb.done = seen;
            FENCE();
        }
    }
}
