// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Persistent Bare-Metal Decode/Layer Firmware (BRISC) for inclusionAI/Ling-3.3-flash on Blackhole QB2.
// Boots all cores + 4 co-resident workers (NCRISC/TRISC0/1/2) + ERISC1 4-chip ring,
// and dispatches KDA (63L), CSA Sparse MLA (9L), and 512-Expert Top-8 Hardware K-BFP4 MoE (68L).
#include <stddef.h>
#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "ling_fw_common.h"
#include "ling_5risc_kernels.h"
#include "nc_tramp.h"
#include "qb2_eth.h"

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
static uint32_t g_worker_seq = 0u;
static uint32_t g_my_noc0 = 0u;
static uint32_t g_my_noc1 = 0u;
static uint32_t g_tensix_mode = 0u;

static inline const volatile LingDecodeConfig &cfg_ro() {
    return *(const volatile LingDecodeConfig *)LING_L1_CFG_ADDR;
}
static inline volatile LingStepMailbox &step_mb() {
    return *(volatile LingStepMailbox *)LING_L1_STEP_MB_ADDR;
}
static inline uint32_t ling_x_dram_addr() {
    return cfg_ro().x_dram_addr + LING_MB_X_ROW_OFF(step_mb().flags) * (LING_FW_DIM * 2u);
}
static inline const volatile LingLayerDesc &layer_desc(uint32_t li) {
    return ((const volatile LingLayerDesc *)LING_L1_LAYER_DESC_ADDR)[li];
}
static inline volatile LingWorkerMailbox &wmb() {
    return *(volatile LingWorkerMailbox *)LING_L1_WORKER_MB_ADDR;
}
static inline volatile LingMvmulDesc &mm_desc() {
    return *(volatile LingMvmulDesc *)LING_L1_MVMUL_DESC_ADDR;
}
static inline volatile Ling5RiscTaskDesc &task_desc() {
    return *(volatile Ling5RiscTaskDesc *)LING_L1_MVMUL_DESC_ADDR;
}
static inline uint32_t start_5r_workers(uint32_t cmd) {
    volatile LingWorkerMailbox &m = wmb();
    const uint32_t seq = ++g_worker_seq;
    m.cmd = cmd;
    FENCE();
    m.go = seq;
    FENCE();
    return seq;
}
static inline void wait_5r_workers(uint32_t seq) {
    volatile LingWorkerMailbox &m = wmb();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) FENCE();
    }
    FENCE();
}
[[gnu::noinline, gnu::optimize("Os")]] static void run_5r_task(uint32_t cmd) {
    const uint32_t seq = start_5r_workers(cmd);
    ling_5r::run_worker_task(cmd, task_desc(), wmb(), 0u);
    wait_5r_workers(seq);
}
static inline uint32_t wall_clock() {
    return PHYS_RD32(0xFFB121F0u);
}
static inline void ten_cfg(uint32_t reg, uint32_t val) {
    PHYS_WR32(TENSIX_CFG_BASE + reg * 4u, val);
}
static inline bool noc_id_idle(uint32_t base, uint32_t id) {
    return (PHYS_RD32(base + kNocOutIdBase + id * 4u) & 0xFFu) == 0u;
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

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_read_raw(uint32_t src_coord, uint32_t src_addr,
                                                                  uint32_t dst_l1, uint32_t bytes, uint32_t id,
                                                                  uint32_t vc) {
    const uint32_t base = kNoc0;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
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
[[gnu::noinline, gnu::optimize("Os")]] static void noc0_read_chunked(uint32_t src_coord, uint32_t src_addr,
                                                                      uint32_t dst_l1, uint32_t bytes, uint32_t id,
                                                                      uint32_t vc, uint32_t &rd_issued) {
    uint32_t off = 0u;
    while (off < bytes) {
        while ((int32_t)(rd_issued - PHYS_RD32(kNoc0RdResp)) >= 6) {}
        const uint32_t n = ((bytes - off) > 16384u) ? 16384u : (bytes - off);
        noc0_read_raw(src_coord, src_addr + off, dst_l1 + off, n, id, vc);
        ++rd_issued;
        off += n;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_read_sync(uint32_t src_coord, uint32_t src_addr,
                                                                   uint32_t dst_l1, uint32_t bytes) {
    uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
    noc0_read_chunked(src_coord, src_addr, dst_l1, bytes, 8u, 0u, rd_i);
    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_i) < 0 || !noc_id_idle(kNoc0, 8u)) {}
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_write_sync(uint32_t dst_coord, uint32_t dst_addr,
                                                                    uint32_t src_l1, uint32_t bytes) {
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t n = ((bytes - off) > 16384u) ? 16384u : (bytes - off);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
        const uint32_t expected = PHYS_RD32(kNoc0WrAck) + 1u;
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc0);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
        PHYS_WR32(base + NOC_PACKET_TAG, 9u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | (1u << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, n);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
        while ((int32_t)(PHYS_RD32(kNoc0WrAck) - expected) < 0) {}
        off += n;
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_write_async(uint32_t dst_coord, uint32_t dst_addr,
                                                                     uint32_t src_l1, uint32_t bytes, uint32_t id) {
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc0);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | (1u << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

static inline void noc0_wait_wr_ack(uint32_t expected_ack, uint32_t id) {
    while ((int32_t)(PHYS_RD32(kNoc0WrAck) - expected_ack) < 0 || !noc_id_idle(kNoc0, id)) {}
    FENCE();
}

static inline void noc1_wait_wr_ack(uint32_t expected_ack, uint32_t id) {
    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - expected_ack) < 0 || !noc_id_idle(kNoc1, id)) {}
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc1_write_async(uint32_t dst_coord, uint32_t dst_addr,
                                                                     uint32_t src_l1, uint32_t bytes, uint32_t id,
                                                                     uint32_t vc) {
    const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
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

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_mcast_all(uint32_t src_l1, uint32_t dst_l1, uint32_t bytes,
                                                                   bool include_self) {
    const volatile LingDecodeConfig &c = cfg_ro();
    if (c.num_cores <= 1u) {
        if (include_self && dst_l1 != src_l1) {
            memcpy((void *)dst_l1, (const void *)src_l1, bytes);
            FENCE();
        }
        return;
    }
    if (c.num_rects == 0u) {
        // Fallback when no multicast rectangles are configured
        for (uint32_t r = 1u; r < c.num_cores; ++r) {
            noc0_write_sync(c.all_coords[r], dst_l1, src_l1, bytes);
        }
        if (include_self && dst_l1 != src_l1) {
            memcpy((void *)dst_l1, (const void *)src_l1, bytes);
            FENCE();
        }
        return;
    }
    const uint32_t base = kNoc0 + 3u * NOC_CMD_BUF_OFFSET;
    const uint32_t ctrl = 0x02u | 0x80u | (4u << 13) | 0x20u | (c.is_silicon ? 0u : 0x100u);
    uint32_t posted = PHYS_RD32(kNoc0PostedSent);
    for (uint32_t ri = 0u; ri < c.num_rects; ++ri) {
        const uint32_t x0 = c.rects[ri][0];
        const uint32_t y0 = c.rects[ri][1];
        const uint32_t x1 = c.rects[ri][2];
        const uint32_t y1 = c.rects[ri][3];
        if (x0 == x1 && y0 == y1) continue;
        const uint32_t rect_coord = x1 | (y1 << 6) | (x0 << 12) | (y0 << 18);
        uint32_t off = 0u;
        while (off < bytes) {
            const uint32_t n = ((bytes - off) > 16384u) ? 16384u : (bytes - off);
            while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
            PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
            PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
            PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc0);
            PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1 + off);
            PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
            PHYS_WR32(base + NOC_RET_ADDR_HI, rect_coord);
            PHYS_WR32(base + NOC_PACKET_TAG, 0u);
            PHYS_WR32(base + NOC_CTRL, ctrl);
            PHYS_WR32(base + NOC_AT_LEN_BE, n);
            PHYS_WR32(base + NOC_CMD_CTRL, 1u);
            ++posted;
            off += n;
        }
    }
    while ((int32_t)(PHYS_RD32(kNoc0PostedSent) - posted) < 0) {}
    if (include_self && dst_l1 != src_l1) {
        memcpy((void *)dst_l1, (const void *)src_l1, bytes);
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void sync_chip() {
    const volatile LingDecodeConfig &c = cfg_ro();
    if (c.num_cores <= 1u) return;
    const uint32_t ep = ++g_sync_epoch;
    if (c.core_rank == 0u) {
        for (uint32_t r = 1u; r < c.num_cores; ++r) {
            volatile uint32_t *slot = (volatile uint32_t *)(LING_L1_SYNC_ARR_ADDR + r * 16u);
            while (*slot != ep) FENCE();
        }
        *(volatile uint32_t *)LING_L1_SYNC_GO_ADDR = ep;
        FENCE();
        noc0_mcast_all(LING_L1_SYNC_GO_ADDR, LING_L1_SYNC_GO_ADDR, 16u, false);
    } else {
        *(volatile uint32_t *)(LING_L1_SYNC_ARR_ADDR + c.core_rank * 16u) = ep;
        FENCE();
        noc0_write_sync(c.lead_coord, LING_L1_SYNC_ARR_ADDR + c.core_rank * 16u,
                        LING_L1_SYNC_ARR_ADDR + c.core_rank * 16u, 4u);
        while (*(volatile uint32_t *)LING_L1_SYNC_GO_ADDR != ep) FENCE();
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void start_workers() {
    static constexpr uint32_t cleared[] = {0u, 1u, 2u, 3u, 5u, 7u, 11u, 41u};
    for (const uint32_t reg : cleared) {
        tensix_instruction(TT_OP_SETC16(reg, 0u));
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    ten_cfg(0u, 0u);
    for (uint32_t r = 180u; r < 184u; ++r) ten_cfg(r, 0u);
    ten_cfg(2u, 0u); ten_cfg(13u, 0u); ten_cfg(15u, 0u); ten_cfg(18u, 1u);
    ten_cfg(20u, 0u); ten_cfg(24u, 0xFFFFu); ten_cfg(28u, 0x100u); ten_cfg(50u, 0x100u);
    ten_cfg(56u, 0x100000u); ten_cfg(57u, 0u); ten_cfg(59u, 0x100u); ten_cfg(68u, 0u);
    ten_cfg(84u, 0x00400040u); ten_cfg(92u, 0u); ten_cfg(113u, 8u); ten_cfg(119u, 0u);
    ten_cfg(209u, 0u); ten_cfg(210u, 0u); ten_cfg(211u, 0u);

    auto *mb_w = (volatile uint32_t *)LING_L1_WORKER_MB_ADDR;
    for (uint32_t i = 0u; i < sizeof(LingWorkerMailbox) / 4u; ++i) mb_w[i] = 0u;

    const uint32_t sr0 = PHYS_RD32(kSoftReset);
    PHYS_WR32(kSoftReset, sr0 | kSubResetBits);
    FENCE();
    PHYS_WR32(kNcriscPc, LING_L1_NCRISC_ADDR);
    PHYS_WR32(kTrisc0Pc, LING_L1_TRISC0_ADDR);
    PHYS_WR32(kTrisc1Pc, LING_L1_TRISC1_ADDR);
    PHYS_WR32(kTrisc2Pc, LING_L1_TRISC2_ADDR);
    PHYS_WR32(kTriscPcOvr, 0x7u);
    PHYS_WR32(kNcriscPcOvr, 0x1u);
    ten_cfg(185u, 0x1Eu);
    FENCE();
    PHYS_WR32(kSoftReset, sr0 & ~kSubResetBits);
    FENCE();

    volatile LingWorkerMailbox &m = wmb();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.heartbeat[r] != 1u) FENCE();
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void park_workers() {
    volatile LingWorkerMailbox &m = wmb();
    const uint32_t seq = ++g_worker_seq;
    m.cmd = LING_WCMD_STOP;
    FENCE();
    m.go = seq;
    FENCE();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) FENCE();
    }
    const uint32_t sr0 = PHYS_RD32(kSoftReset);
    PHYS_WR32(kSoftReset, sr0 | kSubResetBits);
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void setup_mvmul_cfg(uint32_t wfmt, uint32_t m_rows) {
    const uint32_t mode = 10u + (wfmt << 1) + ((m_rows <= 1u) ? 0u : 1u);
    if (g_tensix_mode == mode) return;
    const uint32_t wdf = (wfmt == 1u) ? uint32_t(DataFormat::BFP4)
                                      : ((wfmt >= 2u) ? uint32_t(DataFormat::BF16) : uint32_t(DataFormat::BFP8));
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t transp = (wfmt == 3u) ? 0u : 1u;
    ten_cfg(1u, (wdf << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    ten_cfg(12u, 64u << 16);
    ten_cfg(18u, 1u);
    ten_cfg(64u, (16u << 16) | 0x10u | wdf);
    ten_cfg(68u, 0u);
    ten_cfg(70u, 0x00000001u);
    ten_cfg(71u, 0u);
    ten_cfg(72u, wdf | (transp << 8));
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

[[gnu::noinline, gnu::optimize("O2")]] static void ling_sum4_f32_o2(
    float *__restrict__ dst, const float *__restrict__ p0, const float *__restrict__ p1,
    const float *__restrict__ p2, const float *__restrict__ p3, uint32_t count) {
    for (uint32_t i = 0u; i < count; ++i) {
        dst[i] = (p0[i] + p1[i]) + (p2[i] + p3[i]);
    }
}

// 4-Chip ERISC1 All-Reduce over FP32 L1 buffer on Core 0 (reuses LING_L1_SCRATCH_ADDR staging).
[[gnu::noinline, gnu::optimize("Os")]] static void ling_erisc_all_reduce_f32(uint32_t buf_l1, uint32_t count) {
    const volatile LingDecodeConfig &c = cfg_ro();
    if (c.num_chips <= 1u) return;
    const uint32_t bytes_pad = (count * 4u + 255u) & ~255u;
    const uint32_t stg = LING_L1_SCRATCH_ADDR + 0x10000u; // 4 * 16 KiB = 64 KiB
    if (c.core_rank == 0u) {
        const uint32_t my_slot = stg + c.chip_rank * bytes_pad;
        memcpy((void *)my_slot, (const void *)buf_l1, count * 4u);
        FENCE();
        volatile TtQb2EthTrigger *trig = (volatile TtQb2EthTrigger *)LING_L1_ETH_TRIG_ADDR;
        const uint32_t seq = trig->seq + 1u;
        trig->seq = seq;
        trig->q_bytes = bytes_pad >> 2;
        trig->src_coord = c.lead_noc1_coord;
        trig->src_addr = my_slot;
        trig->dst_coord = c.lead_noc1_coord;
        trig->dst_base = stg;
        trig->dst_stride = bytes_pad;
        trig->flags = 0u;
        FENCE();
        const uint32_t wr1 = PHYS_RD32(kNoc1WrAck) + 4u;
        for (uint32_t l = 0u; l < 4u; ++l) {
            noc1_write_async(c.eth_noc1[l], TT_ETH_TRIGGER_ADDR + 4u, LING_L1_ETH_TRIG_ADDR + 4u, 28u, 10u + l, 0u);
        }
        while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr1) < 0) {}
        const uint32_t wr2 = PHYS_RD32(kNoc1WrAck) + 4u;
        for (uint32_t l = 0u; l < 4u; ++l) {
            noc1_write_async(c.eth_noc1[l], TT_ETH_TRIGGER_ADDR + 0u, LING_L1_ETH_TRIG_ADDR + 0u, 4u, 10u + l, 0u);
        }
        while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr2) < 0) {}
        for (uint32_t l = 0u; l < 4u; ++l) {
            volatile uint32_t *dp = (volatile uint32_t *)(LING_L1_ETH_DONE_ADDR + l * 16u);
            while (*dp != seq) FENCE();
        }
        FENCE();
        ling_sum4_f32_o2((float *)buf_l1, (const float *)(stg + 0u * bytes_pad),
                         (const float *)(stg + 1u * bytes_pad), (const float *)(stg + 2u * bytes_pad),
                         (const float *)(stg + 3u * bytes_pad), count);
        FENCE();
    }
    sync_chip();
}

// Chunked 4-chip ERISC1 All-Reduce for multi-row FP32 buffers (<= 4096 floats per chunk = <= 64 KiB staging!).
[[gnu::noinline, gnu::optimize("Os")]] static void ling_erisc_all_reduce_f32_chunked(uint32_t buf_l1,
                                                                                     uint32_t total_count) {
    const volatile LingDecodeConfig &c = cfg_ro();
    if (c.num_chips <= 1u) return;
    for (uint32_t off = 0u; off < total_count; off += 4096u) {
        const uint32_t sub = ((total_count - off) > 4096u) ? 4096u : (total_count - off);
        ling_erisc_all_reduce_f32(buf_l1 + off * 4u, sub);
    }
}

// Tile [m_rows, k_in] row-major BF16 into [k_in/16][8][16] BF16 for hardware m_rows>1 Tensix MVMUL.
[[gnu::noinline, gnu::optimize("O2")]] static void ling_tile_x_local_o2(const uint16_t *src_rm, uint32_t m_rows,
                                                                        uint32_t k_in, uint32_t dst_tiled_l1) {
    const uint32_t k_tiles = k_in >> 4u;
    auto *dst = (uint16_t *)dst_tiled_l1;
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        const uint32_t k0 = kt << 4u;
        for (uint32_t r = 0u; r < 8u; ++r) {
            auto *row_d = (uint32_t *)(dst + (kt * 8u + r) * 16u);
            if (r < m_rows) {
                const auto *sr = (const uint32_t *)(src_rm + r * k_in + k0);
                for (uint32_t kc = 0u; kc < 8u; ++kc) row_d[kc] = sr[kc];
            } else {
                for (uint32_t kc = 0u; kc < 8u; ++kc) row_d[kc] = 0u;
            }
        }
    }
    FENCE();
}

// Tile indexed subset act_t[0..cnt-1] of [M, k_in] row-major BF16 into [k_in/16][8][16] BF16.
[[gnu::noinline, gnu::optimize("O2")]] static void ling_tile_x_indexed_o2(const uint16_t *src_rm,
                                                                          const uint8_t *act_t, uint32_t cnt,
                                                                          uint32_t k_in, uint32_t dst_tiled_l1) {
    const uint32_t k_tiles = k_in >> 4u;
    auto *dst = (uint16_t *)dst_tiled_l1;
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        const uint32_t k0 = kt << 4u;
        for (uint32_t r = 0u; r < 8u; ++r) {
            auto *row_d = (uint32_t *)(dst + (kt * 8u + r) * 16u);
            if (r < cnt) {
                const auto *sr = (const uint32_t *)(src_rm + uint32_t(act_t[r]) * k_in + k0);
                for (uint32_t kc = 0u; kc < 8u; ++kc) row_d[kc] = sr[kc];
            } else {
                for (uint32_t kc = 0u; kc < 8u; ++kc) row_d[kc] = 0u;
            }
        }
    }
    FENCE();
}

// Generic hardware BFP8_b (wfmt=0) / K-BFP4 (wfmt=1) MVMUL across all active cores.
// Weight strips are 8-channel striped in GDDR6 (strip s -> ch = s & 7, offset = (s >> 3) * strip_b).
[[gnu::noinline, gnu::optimize("Os")]] static void ling_mvmul_generic(uint32_t w_dram_base, uint32_t n_out,
                                                                      uint32_t k_in, uint32_t x_l1_addr,
                                                                      uint32_t out_lead_l1, bool do_ar,
                                                                      bool bcast_x, uint32_t wfmt) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    if (bcast_x) {
        if (rank == 0u) noc0_mcast_all(x_l1_addr, x_l1_addr, k_in * 2u, false);
        sync_chip();
    }

    const uint32_t n_strips = n_out >> 4;
    const uint32_t k_tiles = k_in >> 4;
    const uint32_t tile_b = (wfmt == 1u) ? 144u : ((wfmt >= 2u) ? 512u : 272u);
    const uint32_t strip_b = k_tiles * tile_b;
    const uint32_t my_strips = (n_strips > rank) ? ((n_strips - 1u - rank) / nc + 1u) : 0u;

    if (my_strips > 0u) {
        setup_mvmul_cfg(wfmt, 1u);
        const uint32_t w_slots = (wfmt >= 2u) ? 2u : 4u;
        const uint32_t w_stride = (wfmt >= 2u) ? 163840u : 81920u; // 2*160K or 4*80K == 320 KiB W_RING window
        const uint32_t w_mask = w_slots - 1u;

        volatile LingMvmulDesc &md = mm_desc();
        md.num_strips = my_strips;
        md.k_tiles = k_tiles;
        md.chunk_tiles = 128u;
        md.x_l1_addr = x_l1_addr;
        md.w_ring_base = LING_L1_W_RING_ADDR;
        md.w_ring_stride = w_stride;
        md.w_ring_mask = w_mask;
        md.out_ring_base = LING_L1_OUT_RING_ADDR;
        md.out_ring_stride = 4096u;
        md.preloaded_w = 0u;
        md.m_rows = 1u;
        md.wfmt = wfmt;
        md.row_groups = 1u;
        md.x_grp_bytes = 0u;
        md.x_addr_tbl = 0u;
        FENCE();

        volatile LingWorkerMailbox &m = wmb();
        const uint32_t seq = ++g_worker_seq;
        m.cmd = LING_WCMD_MVMUL;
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
            if (w_issued < my_strips && (w_issued - w_landed) < w_slots && (w_issued - m.w_free) < w_slots) {
                const uint32_t gs = rank + w_issued * nc;
                const uint32_t slot = w_issued & w_mask;
                noc0_read_chunked(c.dram_noc0[gs & 7u], w_dram_base + (gs >> 3) * strip_b,
                                  LING_L1_W_RING_ADDR + slot * w_stride, strip_b, slot, vc, rd_issued);
                slot_rd_target[slot] = rd_issued;
                ++w_issued;
            }
            while (w_landed < w_issued) {
                const uint32_t ls = w_landed & w_mask;
                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[ls]) < 0 || !noc_id_idle(kNoc0, ls)) break;
                ++w_landed;
                m.w_ready = w_landed;
                FENCE();
            }
            while (out_done < my_strips && m.out_ready > out_done) {
                const uint32_t gs = rank + out_done * nc;
                const uint32_t out_slot = LING_L1_OUT_RING_ADDR + (out_done & (LING_OUT_RING_SLOTS - 1u)) * 4096u;
                const uint32_t dst_lead = out_lead_l1 + (gs << 4) * 4u;
                if (rank == 0u) {
                    memcpy((void *)dst_lead, (const void *)out_slot, 64u);
                } else if (c.is_silicon != 0u && (rank & 1u) != 0u) {
                    const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 1u;
                    noc1_write_async(c.lead_noc1_coord, dst_lead, out_slot, 64u, 9u, vc);
                    noc1_wait_wr_ack(wr_t, 9u);
                } else {
                    noc0_write_sync(c.lead_coord, dst_lead, out_slot, 64u);
                }
                ++out_done;
                m.out_free = out_done;
                FENCE();
            }
        }
        for (uint32_t r = 1u; r <= 4u; ++r) {
            while (m.done[r] != seq) FENCE();
        }
        FENCE();
    }
    sync_chip();
    if (do_ar && c.num_chips > 1u) {
        ling_erisc_all_reduce_f32(out_lead_l1, n_out);
    }
}

// Multi-row (m_rows = 2..8) hardware BFP8_b / K-BFP4 / BF16 MVMUL streaming each weight strip ONCE!
// Expects x_tiled_l1 to already hold [k_in/16][8][16] BF16 on every core; writes row-major [m_rows, n_out] FP32
// to out_lead_l1 on Core 0.
[[gnu::noinline, gnu::optimize("Os")]] static void ling_mvmul_batch(uint32_t w_dram_base, uint32_t n_out,
                                                                    uint32_t k_in, uint32_t m_rows,
                                                                    uint32_t x_tiled_l1, uint32_t out_lead_l1,
                                                                    bool do_ar, uint32_t wfmt) {
    if (m_rows <= 1u) {
        ling_mvmul_generic(w_dram_base, n_out, k_in, x_tiled_l1, out_lead_l1, do_ar, false, wfmt);
        return;
    }
    const volatile LingDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;

    const uint32_t n_strips = n_out >> 4u;
    const uint32_t k_tiles = k_in >> 4u;
    const uint32_t tile_b = (wfmt == 1u) ? 144u : ((wfmt >= 2u) ? 512u : 272u);
    const uint32_t strip_b = k_tiles * tile_b;
    const uint32_t my_strips = (n_strips > rank) ? ((n_strips - 1u - rank) / nc + 1u) : 0u;

    if (my_strips > 0u) {
        setup_mvmul_cfg(wfmt, m_rows);
        const uint32_t w_slots = (wfmt >= 2u) ? 2u : 4u;
        const uint32_t w_stride = (wfmt >= 2u) ? 163840u : 81920u;
        const uint32_t w_mask = w_slots - 1u;

        volatile LingMvmulDesc &md = mm_desc();
        md.num_strips = my_strips;
        md.k_tiles = k_tiles;
        md.chunk_tiles = 128u;
        md.x_l1_addr = x_tiled_l1;
        md.w_ring_base = LING_L1_W_RING_ADDR;
        md.w_ring_stride = w_stride;
        md.w_ring_mask = w_mask;
        md.out_ring_base = LING_L1_OUT_RING_ADDR;
        md.out_ring_stride = 4096u;
        md.preloaded_w = 0u;
        md.m_rows = m_rows;
        md.wfmt = wfmt;
        md.row_groups = 1u;
        md.x_grp_bytes = 0u;
        md.x_addr_tbl = 0u;
        FENCE();

        volatile LingWorkerMailbox &m = wmb();
        const uint32_t seq = ++g_worker_seq;
        m.cmd = LING_WCMD_MVMUL;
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
            if (w_issued < my_strips && (w_issued - w_landed) < w_slots && (w_issued - m.w_free) < w_slots) {
                const uint32_t gs = rank + w_issued * nc;
                const uint32_t slot = w_issued & w_mask;
                noc0_read_chunked(c.dram_noc0[gs & 7u], w_dram_base + (gs >> 3u) * strip_b,
                                  LING_L1_W_RING_ADDR + slot * w_stride, strip_b, slot, vc, rd_issued);
                slot_rd_target[slot] = rd_issued;
                ++w_issued;
            }
            while (w_landed < w_issued) {
                const uint32_t ls = w_landed & w_mask;
                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[ls]) < 0 || !noc_id_idle(kNoc0, ls)) break;
                ++w_landed;
                m.w_ready = w_landed;
                FENCE();
            }
            while (out_done < my_strips && m.out_ready > out_done) {
                const uint32_t gs = rank + out_done * nc;
                const uint32_t out_slot = LING_L1_OUT_RING_ADDR + (out_done & (LING_OUT_RING_SLOTS - 1u)) * 4096u;
                if (rank == 0u) {
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        const uint32_t src_r = out_slot + r * 64u;
                        const uint32_t dst_lead = out_lead_l1 + (r * n_out + (gs << 4u)) * 4u;
                        memcpy((void *)dst_lead, (const void *)src_r, 64u);
                    }
                } else if (c.is_silicon != 0u && (rank & 1u) != 0u) {
                    uint32_t wr_t = PHYS_RD32(kNoc1WrAck);
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        const uint32_t src_r = out_slot + r * 64u;
                        const uint32_t dst_lead = out_lead_l1 + (r * n_out + (gs << 4u)) * 4u;
                        noc1_write_async(c.lead_noc1_coord, dst_lead, src_r, 64u, 9u, vc);
                        ++wr_t;
                    }
                    noc1_wait_wr_ack(wr_t, 9u);
                } else {
                    uint32_t wr_t = PHYS_RD32(kNoc0WrAck);
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        const uint32_t src_r = out_slot + r * 64u;
                        const uint32_t dst_lead = out_lead_l1 + (r * n_out + (gs << 4u)) * 4u;
                        noc0_write_async(c.lead_coord, dst_lead, src_r, 64u, 9u);
                        ++wr_t;
                    }
                    noc0_wait_wr_ack(wr_t, 9u);
                }
                ++out_done;
                m.out_free = out_done;
                FENCE();
            }
        }
        for (uint32_t r = 1u; r <= 4u; ++r) {
            while (m.done[r] != seq) FENCE();
        }
        FENCE();
    }
    sync_chip();
    if (do_ar && c.num_chips > 1u) {
        ling_erisc_all_reduce_f32_chunked(out_lead_l1, m_rows * n_out);
    }
}

// -O2 local 16-col strip accumulator used by BOTH M=1 and M=2..8 MoE w2 (guarantees max_diff==0.0f!).
[[gnu::noinline, gnu::optimize("O2")]] static void ling_acc_strip16_o2(
    float *__restrict__ local_acc, uint32_t s_idx, uint32_t m_total, const float *__restrict__ out_slot,
    const uint8_t *act_t, const float *row_w, uint32_t cnt, const float *ad16, bool init_zero) {
    if (init_zero) {
        for (uint32_t t = 0u; t < m_total; ++t) {
            float *dst16 = local_acc + (s_idx * m_total + t) * 16u;
            const float *src16 = out_slot + t * 16u;
            for (uint32_t c = 0u; c < 16u; ++c) dst16[c] = src16[c];
        }
        return;
    }
    for (uint32_t j = 0u; j < cnt; ++j) {
        const uint32_t tj = act_t ? uint32_t(act_t[j]) : j;
        const float wj = row_w[j];
        float *dst16 = local_acc + (s_idx * m_total + tj) * 16u;
        const float *src16 = out_slot + j * 16u;
        if (ad16) {
            for (uint32_t c = 0u; c < 16u; ++c) dst16[c] += (src16[c] * ad16[c]) * wj;
        } else {
            for (uint32_t c = 0u; c < 16u; ++c) dst16[c] += src16[c] * wj;
        }
    }
}

// Distributed per-core w2 MVMUL: accumulates strips directly in local L1 with ZERO NOC gathers!
[[gnu::noinline, gnu::optimize("Os")]] static void ling_mvmul_w2_acc_local(
    uint32_t w_dram_base, uint32_t n_out, uint32_t k_in, uint32_t cnt, uint32_t m_total, uint32_t x_l1_addr,
    float *local_acc, const uint8_t *act_t, const float *row_w, const float *alpha_down, bool init_zero,
    bool bcast_x_row1, uint32_t wfmt) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    if (bcast_x_row1) {
        if (rank == 0u) noc0_mcast_all(x_l1_addr, x_l1_addr, k_in * 2u, false);
        sync_chip();
    }
    const uint32_t n_strips = n_out >> 4u;
    const uint32_t k_tiles = k_in >> 4u;
    const uint32_t tile_b = (wfmt == 1u) ? 144u : ((wfmt >= 2u) ? 512u : 272u);
    const uint32_t strip_b = k_tiles * tile_b;
    const uint32_t my_strips = (n_strips > rank) ? ((n_strips - 1u - rank) / nc + 1u) : 0u;

    if (my_strips > 0u) {
        setup_mvmul_cfg(wfmt, cnt);
        const uint32_t w_slots = (wfmt >= 2u) ? 2u : 4u;
        const uint32_t w_stride = (wfmt >= 2u) ? 163840u : 81920u;
        const uint32_t w_mask = w_slots - 1u;

        volatile LingMvmulDesc &md = mm_desc();
        md.num_strips = my_strips;
        md.k_tiles = k_tiles;
        md.chunk_tiles = 128u;
        md.x_l1_addr = x_l1_addr;
        md.w_ring_base = LING_L1_W_RING_ADDR;
        md.w_ring_stride = w_stride;
        md.w_ring_mask = w_mask;
        md.out_ring_base = LING_L1_OUT_RING_ADDR;
        md.out_ring_stride = 4096u;
        md.preloaded_w = 0u;
        md.m_rows = cnt;
        md.wfmt = wfmt;
        md.row_groups = 1u;
        md.x_grp_bytes = 0u;
        md.x_addr_tbl = 0u;
        FENCE();

        volatile LingWorkerMailbox &m = wmb();
        const uint32_t seq = ++g_worker_seq;
        m.cmd = LING_WCMD_MVMUL;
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
            if (w_issued < my_strips && (w_issued - w_landed) < w_slots && (w_issued - m.w_free) < w_slots) {
                const uint32_t gs = rank + w_issued * nc;
                const uint32_t slot = w_issued & w_mask;
                noc0_read_chunked(c.dram_noc0[gs & 7u], w_dram_base + (gs >> 3u) * strip_b,
                                  LING_L1_W_RING_ADDR + slot * w_stride, strip_b, slot, vc, rd_issued);
                slot_rd_target[slot] = rd_issued;
                ++w_issued;
            }
            while (w_landed < w_issued) {
                const uint32_t ls = w_landed & w_mask;
                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[ls]) < 0 || !noc_id_idle(kNoc0, ls)) break;
                ++w_landed;
                m.w_ready = w_landed;
                FENCE();
            }
            while (out_done < my_strips && m.out_ready > out_done) {
                const uint32_t gs = rank + out_done * nc;
                const uint32_t out_slot = LING_L1_OUT_RING_ADDR + (out_done & (LING_OUT_RING_SLOTS - 1u)) * 4096u;
                ling_acc_strip16_o2(local_acc, out_done, m_total, (const float *)out_slot, act_t, row_w, cnt,
                                    alpha_down ? (alpha_down + (gs << 4u)) : nullptr, init_zero);
                ++out_done;
                m.out_free = out_done;
                FENCE();
            }
        }
        for (uint32_t r = 1u; r <= 4u; ++r) {
            while (m.done[r] != seq) FENCE();
        }
        FENCE();
    }
    sync_chip();
}

// Milestone 3k: 120-Core Multi-Expert Fused row1 (w1 + w3) MVMUL across n_exp <= 8 experts (up to 320 strips!).
// Writes contiguous [n_exp][640] FP32 (w1[320], w3[320] per expert) to out_w13_lead_l1 on Lead Core 0.
constexpr uint32_t kMoeL1XTbl = LING_L1_SCRATCH_ADDR + 0x30000u; // 2 KiB (up to 512 per-strip x ptrs in shared L1)

[[gnu::noinline, gnu::optimize("Os")]] static void ling_mvmul_moe_w13_row1_multi(
    const uint32_t *w1_addrs, const uint32_t *w3_addrs, const uint32_t *x_addrs, uint32_t n_exp,
    uint32_t out_w13_lead_l1, uint32_t wfmt, bool same_x) {
    if (n_exp == 0u) return;
    const volatile LingDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    constexpr uint32_t kStripsPerExp = LING_FW_MOE_TILES_CHIP * 2u; // 40 (20 w1 + 20 w3)
    const uint32_t n_strips = n_exp * kStripsPerExp;
    const uint32_t k_tiles = LING_FW_DIM_TILES;
    const uint32_t tile_b = (wfmt == 1u) ? 144u : ((wfmt >= 2u) ? 512u : 272u);
    const uint32_t strip_b = k_tiles * tile_b;
    const uint32_t my_strips = (n_strips > rank) ? ((n_strips - 1u - rank) / nc + 1u) : 0u;

    if (my_strips > 0u) {
        const bool use_tbl = (!same_x) && (n_exp > 1u);
        if (use_tbl) {
            auto *xtbl = (uint32_t *)kMoeL1XTbl;
            for (uint32_t s = 0u; s < my_strips; ++s) {
                const uint32_t gs = rank + s * nc;
                xtbl[s] = x_addrs[gs / kStripsPerExp];
            }
            FENCE();
        }
        setup_mvmul_cfg(wfmt, 1u);
        const uint32_t w_slots = (wfmt >= 2u) ? 2u : 4u;
        const uint32_t w_stride = (wfmt >= 2u) ? 163840u : 81920u;
        const uint32_t w_mask = w_slots - 1u;

        volatile LingMvmulDesc &md = mm_desc();
        md.num_strips = my_strips;
        md.k_tiles = k_tiles;
        md.chunk_tiles = 128u;
        md.x_l1_addr = x_addrs[0];
        md.w_ring_base = LING_L1_W_RING_ADDR;
        md.w_ring_stride = w_stride;
        md.w_ring_mask = w_mask;
        md.out_ring_base = LING_L1_OUT_RING_ADDR;
        md.out_ring_stride = 4096u;
        md.preloaded_w = 0u;
        md.m_rows = 1u;
        md.wfmt = wfmt;
        md.row_groups = 1u;
        md.x_grp_bytes = 0u;
        md.x_addr_tbl = use_tbl ? kMoeL1XTbl : 0u;
        FENCE();

        volatile LingWorkerMailbox &m = wmb();
        const uint32_t seq = ++g_worker_seq;
        m.cmd = LING_WCMD_MVMUL;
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
            if (w_issued < my_strips && (w_issued - w_landed) < w_slots && (w_issued - m.w_free) < w_slots) {
                const uint32_t gs = rank + w_issued * nc;
                const uint32_t e_idx = gs / kStripsPerExp;
                const uint32_t rem = gs - e_idx * kStripsPerExp;
                const bool is_w3 = (rem >= LING_FW_MOE_TILES_CHIP);
                const uint32_t sub_s = is_w3 ? (rem - LING_FW_MOE_TILES_CHIP) : rem;
                const uint32_t w_base = is_w3 ? w3_addrs[e_idx] : w1_addrs[e_idx];
                const uint32_t slot = w_issued & w_mask;
                noc0_read_chunked(c.dram_noc0[sub_s & 7u], w_base + (sub_s >> 3u) * strip_b,
                                  LING_L1_W_RING_ADDR + slot * w_stride, strip_b, slot, vc, rd_issued);
                slot_rd_target[slot] = rd_issued;
                ++w_issued;
            }
            while (w_landed < w_issued) {
                const uint32_t ls = w_landed & w_mask;
                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[ls]) < 0 || !noc_id_idle(kNoc0, ls)) break;
                ++w_landed;
                m.w_ready = w_landed;
                FENCE();
            }
            while (out_done < my_strips && m.out_ready > out_done) {
                const uint32_t gs = rank + out_done * nc;
                const uint32_t out_slot = LING_L1_OUT_RING_ADDR + (out_done & (LING_OUT_RING_SLOTS - 1u)) * 4096u;
                const uint32_t dst_lead = out_w13_lead_l1 + (gs << 4u) * 4u;
                if (rank == 0u) {
                    memcpy((void *)dst_lead, (const void *)out_slot, 64u);
                } else if (c.is_silicon != 0u && (rank & 1u) != 0u) {
                    const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 1u;
                    noc1_write_async(c.lead_noc1_coord, dst_lead, out_slot, 64u, 9u, vc);
                    noc1_wait_wr_ack(wr_t, 9u);
                } else {
                    noc0_write_sync(c.lead_coord, dst_lead, out_slot, 64u);
                }
                ++out_done;
                m.out_free = out_done;
                FENCE();
            }
        }
        for (uint32_t r = 1u; r <= 4u; ++r) {
            while (m.done[r] != seq) FENCE();
        }
        FENCE();
    }
    sync_chip();
}

// Milestone 3k: 120-Core Multi-Expert Fused Pipelined row1 w2 MVMUL accumulating in strictly ascending
// e = 0 .. n_exp - 1 order directly into local_acc (0-ULP bit-exact with sequential ling_mvmul_w2_acc_local!).
[[gnu::noinline, gnu::optimize("Os")]] static void ling_mvmul_moe_w2_row1_multi(
    const uint32_t *w2_addrs, const uint32_t *hmid_addrs, const uint8_t *act_ts, const float *weights,
    const uint32_t *ad_l1_addrs, uint32_t n_exp, uint32_t m_total, float *local_acc, uint32_t wfmt) {
    if (n_exp == 0u) return;
    const volatile LingDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t n_col_strips = LING_FW_DIM >> 4u; // 256
    const uint32_t k_tiles = LING_FW_MOE_TILES_CHIP; // 20
    const uint32_t tile_b = (wfmt == 1u) ? 144u : ((wfmt >= 2u) ? 512u : 272u);
    const uint32_t strip_b = k_tiles * tile_b;
    const uint32_t my_col_strips = (n_col_strips > rank) ? ((n_col_strips - 1u - rank) / nc + 1u) : 0u;
    const uint32_t total_strips = n_exp * my_col_strips;

    if (total_strips > 0u) {
        const bool use_tbl = (n_exp > 1u);
        if (use_tbl) {
            auto *xtbl = (uint32_t *)kMoeL1XTbl;
            uint32_t idx = 0u;
            for (uint32_t e = 0u; e < n_exp; ++e) {
                const uint32_t hm = hmid_addrs[e];
                for (uint32_t cs = 0u; cs < my_col_strips; ++cs) xtbl[idx++] = hm;
            }
            FENCE();
        }
        setup_mvmul_cfg(wfmt, 1u);
        const uint32_t w_slots = (wfmt >= 2u) ? 2u : 4u;
        const uint32_t w_stride = (wfmt >= 2u) ? 163840u : 81920u;
        const uint32_t w_mask = w_slots - 1u;

        volatile LingMvmulDesc &md = mm_desc();
        md.num_strips = total_strips;
        md.k_tiles = k_tiles;
        md.chunk_tiles = 128u;
        md.x_l1_addr = hmid_addrs[0];
        md.w_ring_base = LING_L1_W_RING_ADDR;
        md.w_ring_stride = w_stride;
        md.w_ring_mask = w_mask;
        md.out_ring_base = LING_L1_OUT_RING_ADDR;
        md.out_ring_stride = 4096u;
        md.preloaded_w = 0u;
        md.m_rows = 1u;
        md.wfmt = wfmt;
        md.row_groups = 1u;
        md.x_grp_bytes = 0u;
        md.x_addr_tbl = use_tbl ? kMoeL1XTbl : 0u;
        FENCE();

        volatile LingWorkerMailbox &m = wmb();
        const uint32_t seq = ++g_worker_seq;
        m.cmd = LING_WCMD_MVMUL;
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
        uint32_t w_e = 0u, w_cs = 0u, o_e = 0u, o_cs = 0u;
        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
        uint32_t slot_rd_target[4]{};

        while (w_landed < total_strips || out_done < total_strips) {
            if (w_issued < total_strips && (w_issued - w_landed) < w_slots && (w_issued - m.w_free) < w_slots) {
                const uint32_t gs_col = rank + w_cs * nc;
                const uint32_t slot = w_issued & w_mask;
                noc0_read_chunked(c.dram_noc0[gs_col & 7u], w2_addrs[w_e] + (gs_col >> 3u) * strip_b,
                                  LING_L1_W_RING_ADDR + slot * w_stride, strip_b, slot, vc, rd_issued);
                slot_rd_target[slot] = rd_issued;
                ++w_issued;
                if (++w_cs == my_col_strips) { w_cs = 0u; ++w_e; }
            }
            while (w_landed < w_issued) {
                const uint32_t ls = w_landed & w_mask;
                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[ls]) < 0 || !noc_id_idle(kNoc0, ls)) break;
                ++w_landed;
                m.w_ready = w_landed;
                FENCE();
            }
            while (out_done < total_strips && m.out_ready > out_done) {
                const uint32_t gs_col = rank + o_cs * nc;
                const uint32_t out_slot = LING_L1_OUT_RING_ADDR + (out_done & (LING_OUT_RING_SLOTS - 1u)) * 4096u;
                const uint8_t *at_p = act_ts ? (act_ts + o_e) : nullptr;
                const float *ad_p = (ad_l1_addrs && ad_l1_addrs[o_e] != 0u)
                                        ? ((const float *)ad_l1_addrs[o_e] + (gs_col << 4u))
                                        : nullptr;
                ling_acc_strip16_o2(local_acc, o_cs, m_total, (const float *)out_slot, at_p, weights + o_e, 1u,
                                    ad_p, false);
                ++out_done;
                m.out_free = out_done;
                FENCE();
                if (++o_cs == my_col_strips) { o_cs = 0u; ++o_e; }
            }
        }
        for (uint32_t r = 1u; r <= 4u; ++r) {
            while (m.done[r] != seq) FENCE();
        }
        FENCE();
    }
    sync_chip();
}

// Milestone 3l: Multi-Projection Fused MVMUL (n_proj <= 5, m_rows in 1..8) sharing one input x_l1_addr!
// Eliminates tail-strip under-utilization across 120 cores (e.g. KDA 5x128=640 strips vs 5x(120+8),
// CSA q_a+kv_a 96+36=132 strips, DenseFFN w1+w3 160+160=320 strips) with 0-ULP IEEE-754 bit-exactness!
[[gnu::noinline, gnu::optimize("Os")]] static void ling_mvmul_multi_proj(
    const uint32_t *w_bases, const uint32_t *n_outs, const uint32_t *out_bases, uint32_t n_proj,
    uint32_t k_in, uint32_t m_rows, uint32_t x_l1_addr, uint32_t wfmt) {
    if (n_proj == 0u || m_rows == 0u) return;
    const volatile LingDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;

    uint32_t strip_cum[6];
    strip_cum[0] = 0u;
    for (uint32_t p = 0u; p < n_proj; ++p) {
        strip_cum[p + 1u] = strip_cum[p] + (n_outs[p] >> 4u);
    }
    const uint32_t n_strips = strip_cum[n_proj];
    const uint32_t k_tiles = k_in >> 4u;
    const uint32_t tile_b = (wfmt == 1u) ? 144u : ((wfmt >= 2u) ? 512u : 272u);
    const uint32_t strip_b = k_tiles * tile_b;
    const uint32_t my_strips = (n_strips > rank) ? ((n_strips - 1u - rank) / nc + 1u) : 0u;

    if (my_strips > 0u) {
        setup_mvmul_cfg(wfmt, m_rows);
        const uint32_t w_slots = (wfmt >= 2u) ? 2u : 4u;
        const uint32_t w_stride = (wfmt >= 2u) ? 163840u : 81920u;
        const uint32_t w_mask = w_slots - 1u;

        volatile LingMvmulDesc &md = mm_desc();
        md.num_strips = my_strips;
        md.k_tiles = k_tiles;
        md.chunk_tiles = 128u;
        md.x_l1_addr = x_l1_addr;
        md.w_ring_base = LING_L1_W_RING_ADDR;
        md.w_ring_stride = w_stride;
        md.w_ring_mask = w_mask;
        md.out_ring_base = LING_L1_OUT_RING_ADDR;
        md.out_ring_stride = 4096u;
        md.preloaded_w = 0u;
        md.m_rows = m_rows;
        md.wfmt = wfmt;
        md.row_groups = 1u;
        md.x_grp_bytes = 0u;
        md.x_addr_tbl = 0u;
        FENCE();

        volatile LingWorkerMailbox &m = wmb();
        const uint32_t seq = ++g_worker_seq;
        m.cmd = LING_WCMD_MVMUL;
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
            if (w_issued < my_strips && (w_issued - w_landed) < w_slots && (w_issued - m.w_free) < w_slots) {
                const uint32_t gs = rank + w_issued * nc;
                uint32_t p = 0u;
                while (p + 1u < n_proj && gs >= strip_cum[p + 1u]) ++p;
                const uint32_t sub_s = gs - strip_cum[p];
                const uint32_t slot = w_issued & w_mask;
                noc0_read_chunked(c.dram_noc0[sub_s & 7u], w_bases[p] + (sub_s >> 3u) * strip_b,
                                  LING_L1_W_RING_ADDR + slot * w_stride, strip_b, slot, vc, rd_issued);
                slot_rd_target[slot] = rd_issued;
                ++w_issued;
            }
            while (w_landed < w_issued) {
                const uint32_t ls = w_landed & w_mask;
                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[ls]) < 0 || !noc_id_idle(kNoc0, ls)) break;
                ++w_landed;
                m.w_ready = w_landed;
                FENCE();
            }
            while (out_done < my_strips && m.out_ready > out_done) {
                const uint32_t gs = rank + out_done * nc;
                uint32_t p = 0u;
                while (p + 1u < n_proj && gs >= strip_cum[p + 1u]) ++p;
                const uint32_t sub_s = gs - strip_cum[p];
                const uint32_t n_o = n_outs[p];
                const uint32_t ob = out_bases[p];
                const uint32_t out_slot = LING_L1_OUT_RING_ADDR + (out_done & (LING_OUT_RING_SLOTS - 1u)) * 4096u;
                if (rank == 0u) {
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        const uint32_t src_r = out_slot + r * 64u;
                        const uint32_t dst_lead = ob + (r * n_o + (sub_s << 4u)) * 4u;
                        memcpy((void *)dst_lead, (const void *)src_r, 64u);
                    }
                } else if (c.is_silicon != 0u && (rank & 1u) != 0u) {
                    uint32_t wr_t = PHYS_RD32(kNoc1WrAck);
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        const uint32_t src_r = out_slot + r * 64u;
                        const uint32_t dst_lead = ob + (r * n_o + (sub_s << 4u)) * 4u;
                        noc1_write_async(c.lead_noc1_coord, dst_lead, src_r, 64u, 9u, vc);
                        ++wr_t;
                    }
                    noc1_wait_wr_ack(wr_t, 9u);
                } else {
                    uint32_t wr_t = PHYS_RD32(kNoc0WrAck);
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        const uint32_t src_r = out_slot + r * 64u;
                        const uint32_t dst_lead = ob + (r * n_o + (sub_s << 4u)) * 4u;
                        noc0_write_async(c.lead_coord, dst_lead, src_r, 64u, 9u);
                        ++wr_t;
                    }
                    noc0_wait_wr_ack(wr_t, 9u);
                }
                ++out_done;
                m.out_free = out_done;
                FENCE();
            }
        }
        for (uint32_t r = 1u; r <= 4u; ++r) {
            while (m.done[r] != seq) FENCE();
        }
        FENCE();
    }
    sync_chip();
}

// Single end-of-MoE-layer async dual-NOC gather of local_acc[my_strips][m_total][16] -> row-major out_lead_l1!
[[gnu::noinline, gnu::optimize("Os")]] static void ling_gather_w2_acc_local(const float *local_acc, uint32_t n_out,
                                                                            uint32_t m_total, uint32_t out_lead_l1) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t n_strips = n_out >> 4u;
    const uint32_t my_strips = (n_strips > rank) ? ((n_strips - 1u - rank) / nc + 1u) : 0u;
    const uint32_t base_l1 = uint32_t((uintptr_t)local_acc);
    const uint32_t vc = rank & 3u;
    if (my_strips > 0u) {
        if (rank == 0u) {
            for (uint32_t s = 0u; s < my_strips; ++s) {
                const uint32_t gs = rank + s * nc;
                for (uint32_t r = 0u; r < m_total; ++r) {
                    const uint32_t src_r = base_l1 + (s * m_total + r) * 64u;
                    const uint32_t dst_lead = out_lead_l1 + (r * n_out + (gs << 4u)) * 4u;
                    memcpy((void *)dst_lead, (const void *)src_r, 64u);
                }
            }
        } else if (c.is_silicon != 0u && (rank & 1u) != 0u) {
            for (uint32_t s = 0u; s < my_strips; ++s) {
                const uint32_t gs = rank + s * nc;
                uint32_t wr_t = PHYS_RD32(kNoc1WrAck);
                for (uint32_t r = 0u; r < m_total; ++r) {
                    const uint32_t src_r = base_l1 + (s * m_total + r) * 64u;
                    const uint32_t dst_lead = out_lead_l1 + (r * n_out + (gs << 4u)) * 4u;
                    noc1_write_async(c.lead_noc1_coord, dst_lead, src_r, 64u, 9u, vc);
                    ++wr_t;
                }
                noc1_wait_wr_ack(wr_t, 9u);
            }
        } else {
            for (uint32_t s = 0u; s < my_strips; ++s) {
                const uint32_t gs = rank + s * nc;
                uint32_t wr_t = PHYS_RD32(kNoc0WrAck);
                for (uint32_t r = 0u; r < m_total; ++r) {
                    const uint32_t src_r = base_l1 + (s * m_total + r) * 64u;
                    const uint32_t dst_lead = out_lead_l1 + (r * n_out + (gs << 4u)) * 4u;
                    noc0_write_async(c.lead_coord, dst_lead, src_r, 64u, 9u);
                    ++wr_t;
                }
                noc0_wait_wr_ack(wr_t, 9u);
            }
        }
    }
    sync_chip();
}

// Common -O2 scalar helpers (paired-BF16 uint32_t fast paths)
[[gnu::noinline, gnu::optimize("O2")]] static void ling_rmsnorm_bf16_o2(
    const uint16_t *x_bf16, const float *w_f32, uint16_t *out_bf16, uint32_t n, float eps) {
    if ((((uintptr_t)x_bf16 | (uintptr_t)out_bf16) & 3u) == 0u && (n & 7u) == 0u) {
        const auto *x32 = (const uint32_t *)x_bf16;
        auto *o32 = (uint32_t *)out_bf16;
        const uint32_t n32 = n >> 1u;
        constexpr uint32_t kHi = 0xFFFF0000u;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t i = 0u; i < n32; i += 4u) {
            const uint32_t p0 = x32[i + 0u], p1 = x32[i + 1u], p2 = x32[i + 2u], p3 = x32[i + 3u];
            const float a0 = ds_math::u2f(p0 << 16), b0 = ds_math::u2f(p0 & kHi);
            const float a1 = ds_math::u2f(p1 << 16), b1 = ds_math::u2f(p1 & kHi);
            const float a2 = ds_math::u2f(p2 << 16), b2 = ds_math::u2f(p2 & kHi);
            const float a3 = ds_math::u2f(p3 << 16), b3 = ds_math::u2f(p3 & kHi);
            s0 += a0 * a0 + b0 * b0;
            s1 += a1 * a1 + b1 * b1;
            s2 += a2 * a2 + b2 * b2;
            s3 += a3 * a3 + b3 * b3;
        }
        const float sq = (s0 + s1) + (s2 + s3);
        const float inv = ds_math::fast_rsqrt(sq * ds_math::fast_rcp(float(n)) + eps);
        for (uint32_t i = 0u; i < n32; ++i) {
            const uint32_t p = x32[i];
            const uint32_t lo = ds_math::f32_to_bf16(ds_math::u2f(p << 16) * inv * w_f32[i * 2u + 0u]);
            const uint32_t hi = ds_math::f32_to_bf16(ds_math::u2f(p & kHi) * inv * w_f32[i * 2u + 1u]);
            o32[i] = lo | (hi << 16);
        }
        return;
    }
    float sq = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        const float v = ds_math::bf16_to_f32(x_bf16[i]);
        sq += v * v;
    }
    const float inv = ds_math::fast_rsqrt(sq * ds_math::fast_rcp(float(n)) + eps);
    for (uint32_t i = 0u; i < n; ++i) {
        out_bf16[i] = ds_math::f32_to_bf16(ds_math::bf16_to_f32(x_bf16[i]) * inv * w_f32[i]);
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void ling_rmsnorm_f32_to_bf16_o2(
    const float *x_f32, const float *w_f32, uint16_t *out_bf16, uint32_t n, float eps) {
    float sq = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        const float v = x_f32[i];
        sq += v * v;
    }
    const float inv = ds_math::fast_rsqrt(sq * ds_math::fast_rcp(float(n)) + eps);
    for (uint32_t i = 0u; i < n; ++i) {
        out_bf16[i] = ds_math::f32_to_bf16(x_f32[i] * inv * w_f32[i]);
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void ling_bf16_matvec_o2(
    const uint16_t *w_bf16, const uint16_t *x_bf16, float *y_f32, uint32_t rows, uint32_t cols) {
    if ((((uintptr_t)w_bf16 | (uintptr_t)x_bf16) & 3u) == 0u && (cols & 7u) == 0u) {
        const auto *x32 = (const uint32_t *)x_bf16;
        const uint32_t n32 = cols >> 1u;
        constexpr uint32_t kHi = 0xFFFF0000u;
        for (uint32_t r = 0u; r < rows; ++r) {
            const auto *w32 = (const uint32_t *)(w_bf16 + r * cols);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t i = 0u; i < n32; i += 4u) {
                const uint32_t w0 = w32[i + 0u], x0 = x32[i + 0u];
                const uint32_t w1 = w32[i + 1u], x1 = x32[i + 1u];
                const uint32_t w2 = w32[i + 2u], x2 = x32[i + 2u];
                const uint32_t w3 = w32[i + 3u], x3 = x32[i + 3u];
                a0 += ds_math::u2f(w0 << 16) * ds_math::u2f(x0 << 16) +
                      ds_math::u2f(w0 & kHi) * ds_math::u2f(x0 & kHi);
                a1 += ds_math::u2f(w1 << 16) * ds_math::u2f(x1 << 16) +
                      ds_math::u2f(w1 & kHi) * ds_math::u2f(x1 & kHi);
                a2 += ds_math::u2f(w2 << 16) * ds_math::u2f(x2 << 16) +
                      ds_math::u2f(w2 & kHi) * ds_math::u2f(x2 & kHi);
                a3 += ds_math::u2f(w3 << 16) * ds_math::u2f(x3 << 16) +
                      ds_math::u2f(w3 & kHi) * ds_math::u2f(x3 & kHi);
            }
            y_f32[r] = (a0 + a1) + (a2 + a3);
        }
        return;
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint16_t *wr = w_bf16 + r * cols;
        float acc = 0.0f;
        for (uint32_t c = 0u; c < cols; ++c) {
            acc += ds_math::bf16_to_f32(wr[c]) * ds_math::bf16_to_f32(x_bf16[c]);
        }
        y_f32[r] = acc;
    }
}

[[gnu::noinline, gnu::optimize("O2")]] static void ling_add_residual_bf16_o2(
    uint16_t *x_bf16, const float *delta_f32, uint32_t n) {
    if (((uintptr_t)x_bf16 & 3u) == 0u && (n & 3u) == 0u) {
        auto *x32 = (uint32_t *)x_bf16;
        const uint32_t n32 = n >> 1u;
        constexpr uint32_t kHi = 0xFFFF0000u;
        for (uint32_t i = 0u; i < n32; ++i) {
            const uint32_t p = x32[i];
            const uint32_t lo = ds_math::f32_to_bf16(ds_math::u2f(p << 16) + delta_f32[i * 2u + 0u]);
            const uint32_t hi = ds_math::f32_to_bf16(ds_math::u2f(p & kHi) + delta_f32[i * 2u + 1u]);
            x32[i] = lo | (hi << 16);
        }
        return;
    }
    for (uint32_t i = 0u; i < n; ++i) {
        x_bf16[i] = ds_math::f32_to_bf16(ds_math::bf16_to_f32(x_bf16[i]) + delta_f32[i]);
    }
}

// Milestone 3m: 1-Launch 120-Core Distributed Local-Argmax TP4 Final RMSNorm + BFP8_b LM Head!
// Streams all n_strips (2,456 strips/chip = 39,296 rows/chip) ONCE across all 120 cores with 4-slot DRAM
// prefetch; computes per-core local argmax with deterministic smallest-index tie-breaking (0-ULP exact vs
// sequential scan) and skips writing 157 KiB..1.25 MiB logits to DRAM unless need_logits is set!
struct alignas(64) LingLmCoreMax {
    float v[LING_MAX_BATCH];
    uint32_t idx[LING_MAX_BATCH];
};
static_assert(sizeof(LingLmCoreMax) == 64u, "LingLmCoreMax must be 64 B");

[[gnu::noinline, gnu::optimize("Os")]] static void ling_run_final_lm_head_dist(uint32_t layer_idx, uint32_t M,
                                                                               bool need_logits) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const volatile LingLayerDesc &ld = layer_desc(layer_idx);
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t total_rows = ld.lm_head_rows_chip;
    const uint32_t n_strips = total_rows >> 4u;
    constexpr uint32_t kStripB = LING_FW_DIM_TILES * 272u; // 69,632 B

    constexpr uint32_t kLmX      = LING_L1_ACT_ADDR + 0x00000u; // 64 KiB [M][4096] BF16
    constexpr uint32_t kLmXTiled = LING_L1_ACT_ADDR + 0x10000u; // 64 KiB tiled BF16 (M > 1)
    constexpr uint32_t kLmHNorm  = LING_L1_ACT_ADDR + 0x20000u; // 64 KiB [M][4096] BF16
    constexpr uint32_t kLmGather = LING_L1_ACT_ADDR + 0x30000u; // 140 * 64 B = 8,960 B per-core argmax slots

    if (rank == 0u) {
        noc0_read_sync(c.dram_noc0[0], ling_x_dram_addr(), kLmX, M * LING_FW_DIM * 2u);
        noc0_read_sync(c.dram_noc0[0], ld.input_norm_addr, LING_L1_SCRATCH_ADDR, LING_FW_DIM * 4u);
        for (uint32_t t = 0u; t < M; ++t) {
            ling_rmsnorm_bf16_o2((const uint16_t *)(kLmX + t * LING_FW_DIM * 2u), (const float *)LING_L1_SCRATCH_ADDR,
                                 (uint16_t *)(kLmHNorm + t * LING_FW_DIM * 2u), LING_FW_DIM, 1.0e-6f);
        }
        FENCE();
        noc0_mcast_all(kLmHNorm, kLmHNorm, M * LING_FW_DIM * 2u, false);
    }
    sync_chip();

    uint32_t x_use = kLmHNorm;
    if (M > 1u) {
        ling_tile_x_local_o2((const uint16_t *)kLmHNorm, M, LING_FW_DIM, kLmXTiled);
        sync_chip();
        x_use = kLmXTiled;
    }

    float best_v[LING_MAX_BATCH];
    uint32_t best_i[LING_MAX_BATCH];
    for (uint32_t t = 0u; t < M; ++t) {
        best_v[t] = -1.0e30f;
        best_i[t] = 0xFFFFFFFFu;
    }

    const uint32_t my_strips = (n_strips > rank) ? ((n_strips - 1u - rank) / nc + 1u) : 0u;
    const uint32_t vc = rank & 3u;
    if (my_strips > 0u) {
        setup_mvmul_cfg(0u, M);
        volatile LingMvmulDesc &md = mm_desc();
        md.num_strips = my_strips;
        md.k_tiles = LING_FW_DIM_TILES;
        md.chunk_tiles = 128u;
        md.x_l1_addr = x_use;
        md.w_ring_base = LING_L1_W_RING_ADDR;
        md.w_ring_stride = 81920u;
        md.w_ring_mask = 3u;
        md.out_ring_base = LING_L1_OUT_RING_ADDR;
        md.out_ring_stride = 4096u;
        md.preloaded_w = 0u;
        md.m_rows = M;
        md.wfmt = 0u;
        md.row_groups = 1u;
        md.x_grp_bytes = 0u;
        md.x_addr_tbl = 0u;
        FENCE();

        volatile LingWorkerMailbox &m = wmb();
        const uint32_t seq = ++g_worker_seq;
        m.cmd = LING_WCMD_MVMUL;
        m.w_ready = 0u;
        m.w_free = 0u;
        m.out_ready = 0u;
        m.out_free = 0u;
        m.sem_init_done = 0u;
        FENCE();
        m.go = seq;
        FENCE();

        uint32_t w_issued = 0u, w_landed = 0u, out_done = 0u;
        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
        uint32_t slot_rd_target[4]{};

        while (w_landed < my_strips || out_done < my_strips) {
            if (w_issued < my_strips && (w_issued - w_landed) < 4u && (w_issued - m.w_free) < 4u) {
                const uint32_t gs = rank + w_issued * nc;
                const uint32_t slot = w_issued & 3u;
                noc0_read_chunked(c.dram_noc0[gs & 7u], ld.lm_head_w_addr + (gs >> 3u) * kStripB,
                                  LING_L1_W_RING_ADDR + slot * 81920u, kStripB, slot, vc, rd_issued);
                slot_rd_target[slot] = rd_issued;
                ++w_issued;
            }
            while (w_landed < w_issued) {
                const uint32_t ls = w_landed & 3u;
                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[ls]) < 0 || !noc_id_idle(kNoc0, ls)) break;
                ++w_landed;
                m.w_ready = w_landed;
                FENCE();
            }
            while (out_done < my_strips && m.out_ready > out_done) {
                const uint32_t gs = rank + out_done * nc;
                const uint32_t base_row = gs << 4u;
                const uint32_t out_slot = LING_L1_OUT_RING_ADDR + (out_done & (LING_OUT_RING_SLOTS - 1u)) * 4096u;
                for (uint32_t t = 0u; t < M; ++t) {
                    const uint32_t src_t = out_slot + t * 64u;
                    if (need_logits) {
                        noc0_write_sync(c.dram_noc0[0], c.scratch_dram_addr + (t * total_rows + base_row) * 4u,
                                        src_t, 64u);
                    }
                    const auto *lg = (const float *)src_t;
                    float bv = best_v[t];
                    uint32_t bi = best_i[t];
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        const uint32_t idx = base_row + i;
                        if (idx >= total_rows) break;
                        const float v = lg[i];
                        if (v > bv || (v == bv && idx < bi)) {
                            bv = v;
                            bi = idx;
                        }
                    }
                    best_v[t] = bv;
                    best_i[t] = bi;
                }
                ++out_done;
                m.out_free = out_done;
                FENCE();
            }
        }
        for (uint32_t r = 1u; r <= 4u; ++r) {
            while (m.done[r] != seq) FENCE();
        }
        FENCE();
    }

    // Gather just 64 B/core local argmax slots to Lead Core 0 -> deterministic chip-wide argmax!
    const uint32_t my_slot = kLmGather + rank * uint32_t(sizeof(LingLmCoreMax));
    auto *cm = (LingLmCoreMax *)my_slot;
    for (uint32_t t = 0u; t < LING_MAX_BATCH; ++t) {
        cm->v[t] = (t < M) ? best_v[t] : -1.0e30f;
        cm->idx[t] = (t < M) ? best_i[t] : 0xFFFFFFFFu;
    }
    FENCE();
    if (rank > 0u) {
        if (c.is_silicon != 0u && (rank & 1u) != 0u) {
            const uint32_t wr_t = PHYS_RD32(kNoc1WrAck) + 1u;
            noc1_write_async(c.lead_noc1_coord, my_slot, my_slot, sizeof(LingLmCoreMax), 9u, vc);
            noc1_wait_wr_ack(wr_t, 9u);
        } else {
            noc0_write_sync(c.lead_coord, my_slot, my_slot, sizeof(LingLmCoreMax));
        }
    }
    sync_chip();

    if (rank == 0u) {
        float g_v[LING_MAX_BATCH];
        uint32_t g_i[LING_MAX_BATCH];
        for (uint32_t t = 0u; t < M; ++t) {
            g_v[t] = -1.0e30f;
            g_i[t] = 0xFFFFFFFFu;
        }
        for (uint32_t rc = 0u; rc < nc; ++rc) {
            const auto *s = (const LingLmCoreMax *)(kLmGather + rc * uint32_t(sizeof(LingLmCoreMax)));
            for (uint32_t t = 0u; t < M; ++t) {
                const uint32_t idx = s->idx[t];
                const float v = s->v[t];
                if (idx != 0xFFFFFFFFu && (v > g_v[t] || (v == g_v[t] && idx < g_i[t]))) {
                    g_v[t] = v;
                    g_i[t] = idx;
                }
            }
        }
        auto *am = (LingLmHeadBatchArgmax *)LING_L1_SCALAR_ADDR;
        for (uint32_t t = 0u; t < M; ++t) {
            am->best_i[t] = (g_i[t] == 0xFFFFFFFFu) ? 0u : g_i[t];
            uint32_t vb = 0u;
            memcpy(&vb, &g_v[t], 4u);
            am->best_v_bits[t] = vb;
        }
        step_mb().aux0 = am->best_i[M - 1u];
        step_mb().aux1 = am->best_v_bits[M - 1u];
        FENCE();
    }
    sync_chip();
}

} // namespace

#include "ling_kda_brisc.h"
#include "ling_csa_brisc.h"
#include "ling_moe_brisc.h"
#include "ling_batch_brisc.h"

namespace {

// Milestone 3m: On-device multi-layer range execution [l_beg .. l_end).
// Breaks immediately with step_mb().aux0 = 1u, aux1 = li if any MoE layer hits a cold GDDR6 miss!
[[gnu::noinline, gnu::optimize("Os")]] static void ling_run_forward_range(uint32_t range_packed, uint32_t pos,
                                                                          uint32_t m_rows, bool save_rb) {
    const volatile LingDecodeConfig &c = cfg_ro();
    const uint32_t l_beg = range_packed & 0xFFu;
    const uint32_t l_end = (range_packed >> 8u) & 0xFFu;
    if (c.core_rank == 0u) {
        step_mb().aux0 = 0u;
        step_mb().aux1 = l_end;
        FENCE();
    }
    sync_chip();
    for (uint32_t li = l_beg; li < l_end; ++li) {
        const uint32_t fl = layer_desc(li).flags;
        const bool is_csa = (fl & LING_LAYER_FLAG_CSA) != 0u;
        const bool is_moe = (fl & LING_LAYER_FLAG_MOE) != 0u;
        if (m_rows <= 1u) {
            if (is_csa) ling_run_csa_layer(li, pos);
            else ling_run_kda_layer(li);
            if (!is_moe) {
                ling_run_dense_ffn_layer(li);
            } else {
                ling_run_moe_layer(li);
                if (((const volatile LingRouterResult *)LING_L1_SCALAR_ADDR)->miss_mask != 0u) {
                    if (c.core_rank == 0u) {
                        step_mb().aux0 = 1u;
                        step_mb().aux1 = li;
                        FENCE();
                    }
                    sync_chip();
                    return;
                }
            }
        } else {
            if (is_csa) ling_run_csa_layer_batch(li, pos, m_rows, save_rb);
            else ling_run_kda_layer_batch(li, m_rows, save_rb);
            if (!is_moe) {
                ling_run_dense_ffn_layer_batch(li, m_rows);
            } else {
                ling_run_moe_layer_batch(li, m_rows);
                if (((const volatile LingBatchRouterResult *)LING_L1_SCALAR_ADDR)->miss_mask64 != 0ULL) {
                    if (c.core_rank == 0u) {
                        step_mb().aux0 = 1u;
                        step_mb().aux1 = li;
                        FENCE();
                    }
                    sync_chip();
                    return;
                }
            }
        }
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

    // Blackhole Hard Law #1: NIU_CFG_0 bit 16 invariant (NOC0=1 logical, NOC1=0) + packet tag tracking
    PHYS_WR32(kNoc0 + 0x100u, PHYS_RD32(kNoc0 + 0x100u) | (1u << 16));
    PHYS_WR32(kNoc1 + 0x100u, PHYS_RD32(kNoc1 + 0x100u) & ~(1u << 16));
    PHYS_WR32(kNoc0 + 0x060u, 0xFFFFu);
    PHYS_WR32(kNoc1 + 0x060u, 0xFFFFu);
    g_my_noc0 = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    g_my_noc1 = PHYS_RD32(kNoc1 + NOC_ID_LOGICAL) & 0xFFFu;

    const volatile LingDecodeConfig &c = cfg_ro();
    g_sync_epoch = 0u;
    g_worker_seq = 0u;
    g_tensix_mode = 0u;

    *(volatile uint32_t *)LING_L1_SYNC_GO_ADDR = 0u;
    FENCE();

    start_workers();
    sync_chip();

    volatile LingStepMailbox &mb = step_mb();
    if (c.core_rank == 0u) {
        mb.done = 0u;
        mb.ready_magic = LING_BOOT_READY_MAGIC;
        FENCE();
    }

    uint32_t last_go = 0u;
    for (;;) {
        if (c.core_rank == 0u) {
            uint32_t g = 0u;
            for (;;) {
                FENCE();
                g = mb.go;
                if (g != last_go) break;
            }
            last_go = g;
            noc0_mcast_all(LING_L1_STEP_MB_ADDR, LING_L1_STEP_MB_ADDR, sizeof(LingStepMailbox), false);
        }
        sync_chip();

        const uint32_t g = mb.go;
        const uint32_t op = mb.op;
        const uint32_t layer_idx = mb.layer_idx;
        const uint32_t pos = mb.pos;
        const uint32_t fl = mb.flags;
        const uint32_t m_rows = LING_MB_M_ROWS(fl);
        const bool save_rb = (fl & LING_MB_FLAG_SAVE_RB) != 0u;
        const bool need_logits = (fl & LING_MB_FLAG_NEED_LOGITS) != 0u;
        const uint32_t t0 = wall_clock();

        if (op == LING_OP_STOP) {
            park_workers();
            sync_chip();
            if (c.core_rank == 0u) {
                mb.done = g;
                FENCE();
            }
            for (;;) {}
        } else if (op == LING_OP_RESTORE_RB) {
            ling_run_restore_rb(layer_idx, pos);
        } else if (op == LING_OP_FORWARD_RANGE) {
            ling_run_forward_range(layer_idx, pos, m_rows, save_rb);
        } else if (op == LING_OP_FINAL_LM_HEAD) {
            ling_run_final_lm_head_dist(layer_idx, m_rows, need_logits);
        } else if (m_rows <= 1u) {
            if (op == LING_OP_KDA_LAYER) {
                ling_run_kda_layer(layer_idx);
            } else if (op == LING_OP_CSA_LAYER) {
                ling_run_csa_layer(layer_idx, pos);
            } else if (op == LING_OP_MOE_LAYER) {
                ling_run_moe_layer(layer_idx);
            } else if (op == LING_OP_DENSE_FFN) {
                ling_run_dense_ffn_layer(layer_idx);
            } else if (op == LING_OP_MOE_EXEC) {
                ling_run_moe_exec(layer_idx);
            }
        } else {
            if (op == LING_OP_KDA_LAYER) {
                ling_run_kda_layer_batch(layer_idx, m_rows, save_rb);
            } else if (op == LING_OP_CSA_LAYER) {
                ling_run_csa_layer_batch(layer_idx, pos, m_rows, save_rb);
            } else if (op == LING_OP_MOE_LAYER) {
                ling_run_moe_layer_batch(layer_idx, m_rows);
            } else if (op == LING_OP_DENSE_FFN) {
                ling_run_dense_ffn_layer_batch(layer_idx, m_rows);
            } else if (op == LING_OP_MOE_EXEC) {
                ling_run_moe_exec_batch(layer_idx, m_rows);
            }
        }

        sync_chip();
        if (c.core_rank == 0u) {
            mb.total_cycles = wall_clock() - t0;
            FENCE();
            mb.done = g;
            FENCE();
        }
    }
}
