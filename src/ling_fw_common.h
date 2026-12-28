// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared host/device ABI, L1 memory map, and DRAM descriptors for the Ling-3.3-flash
// bare-metal 5-RISC Blackhole persistent overlay.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ds_fw_common.h" // Reuse zero-fdiv/zero-fsqrt ds_math:: primitives

// Model constants (macro form for both host C++20 and freestanding RV32 firmware)
#define LING_FW_DIM             4096u
#define LING_FW_DIM_TILES       256u
#define LING_FW_DENSE_HIDDEN_CHIP 2560u
#define LING_FW_MOE_HIDDEN_CHIP 320u
#define LING_FW_MOE_TILES_CHIP  20u
#define LING_FW_NUM_EXPERTS     512u
#define LING_FW_TOP_K           8u
#define LING_FW_N_GROUP         8u
#define LING_FW_TOPK_GROUP      4u
#define LING_FW_KDA_HEADS_CHIP  16u
#define LING_FW_KDA_HEAD_DIM    128u
#define LING_FW_KDA_PROJ_CHIP   2048u
#define LING_FW_CSA_HEADS_CHIP  16u
#define LING_FW_Q_LORA          1536u
#define LING_FW_KV_LORA         512u
#define LING_FW_QK_NOPE         128u
#define LING_FW_QK_ROPE         64u
#define LING_FW_QK_HEAD_DIM     192u
#define LING_FW_CSA_KV_DIM      576u
#define LING_FW_IDX_HEADS       32u
#define LING_FW_IDX_DIM         128u
#define LING_FW_IDX_RATIO       4u
#define LING_FW_IDX_BUDGET      512u
#define LING_FW_MAX_CORES       140u

// Layer flags
#define LING_LAYER_FLAG_CSA            (1u << 0)
#define LING_LAYER_FLAG_MOE            (1u << 1)
#define LING_LAYER_FLAG_SWIGLU_CLAMP10 (1u << 2)
#define LING_LAYER_FLAG_EXP_BFP8       (1u << 3) // 0 = K-BFP4 + row_alpha (wfmt=1), 1 = BFP8_b (wfmt=0)
#define LING_LAYER_FLAG_RTR_BF16       (1u << 4) // 1 = Lossless native BF16 router (wfmt=3, 512 B/tile)
#define LING_LAYER_FLAG_NO_INDEXER     (1u << 5) // 1 = Dense/SWA MLA without 4:1 CSA indexer (DSpark layers)
#define LING_LAYER_FLAG_DSPARK_MOE     (1u << 6) // 1 = 128-expert top-4 single-group router (DSpark layers)

// Step opcodes
#define LING_OP_NOP           0u
#define LING_OP_KDA_LAYER     1u
#define LING_OP_CSA_LAYER     2u
#define LING_OP_MOE_LAYER     3u
#define LING_OP_DENSE_FFN     4u
#define LING_OP_MOE_EXEC      5u // Execute Shared+Top-K MoE using host-resolved LingRouterResult::exp_slots[]
#define LING_OP_FINAL_LM_HEAD 6u // RMSNorm(x) -> TP4 BFP8_b lm_head logits to scratch_dram_addr + local argmax
#define LING_OP_RESTORE_RB    7u // Restore on-device GDDR6 rollback slot `pos` across layers [0..layer_idx)
#define LING_OP_FORWARD_RANGE 8u // Run layers [l_beg .. l_end) back-to-back on-device; breaks early on cold MoE miss!
#define LING_OP_STOP          0xDEAD0001u

#define LING_MAX_BATCH          8u
#define LING_PREFILL_SUPER_M    32u
#define LING_MAX_RB_SLOTS       5u
#define LING_MB_M_ROWS(fl)      (((fl) & 0xFFu) ? ((fl) & 0xFFu) : 1u)
#define LING_MB_FLAG_SAVE_RB    (1u << 8)
#define LING_MB_FLAG_NEED_LOGITS (1u << 9)
#define LING_MB_FLAG_RELOAD_X   (1u << 10)
#define LING_MB_X_ROW_OFF(fl)   (((fl) >> 16u) & 0xFFFFu)
#define LING_MB_MAKE_X_OFF(r)   (uint32_t(r) << 16u)

// Worker opcodes (NCRISC/TRISC0/1/2)
#define LING_WCMD_NOP        0u
#define LING_WCMD_MVMUL      1u
#define LING_WCMD_KDA_PASS1  2u
#define LING_WCMD_KDA_PASS2  3u
#define LING_WCMD_CSA_WKC    4u
#define LING_WCMD_CSA_WVC    5u
#define LING_WCMD_CSA_ATTN   6u
#define LING_WCMD_CSA_IDX    7u
#define LING_WCMD_STOP       0xFFFFu

#define LING_RISC_NCRISC     1u
#define LING_RISC_TRISC0     2u
#define LING_RISC_TRISC1     3u
#define LING_RISC_TRISC2     4u

#define LING_SEM_EMPTY       1u
#define LING_SEM_FILLED      2u
#define LING_OUT_RING_SLOTS  4u
#define LING_BOOT_READY_MAGIC 0xB0071133u

// ============================================================================
// L1 SRAM Memory Map (1.5 MiB / core, [0x000000 .. 0x180000))
// ============================================================================
#define LING_L1_CFG_ADDR         0x038000u // 2,048 B: LingDecodeConfig
#define LING_L1_STEP_MB_ADDR     0x038800u //   256 B: LingStepMailbox
#define LING_L1_WORKER_MB_ADDR   0x038900u //   256 B: LingWorkerMailbox
#define LING_L1_MVMUL_DESC_ADDR  0x038A00u //   256 B: LingMvmulDesc
#define LING_L1_SYNC_GO_ADDR     0x038B00u //   256 B: barrier go
#define LING_L1_SYNC_ARR_ADDR    0x038C00u // 2,560 B: 160 * 16 B arrival slots
#define LING_L1_ETH_TRIG_ADDR    0x039800u //   256 B: ERISC1 trigger
#define LING_L1_ETH_DONE_ADDR    0x039900u //   256 B: ERISC1 done (4 lanes * 16 B)
#define LING_L1_SCALAR_ADDR      0x039A00u // 1,536 B: broadcast scalars / router top-8 picks
#define LING_L1_LAYER_DESC_ADDR  0x03A000u // 20,480 B: up to 80 x 256 B LingLayerDesc

#define LING_L1_ACT_ADDR         0x040000u // 512 KiB: residual x[4096], h_norm[4096], projections & intermediates
#define LING_L1_W_RING_ADDR      0x0C0000u // 320 KiB: streaming BFP8/BFP4 weight strip ring (4 x 80 KiB)
#define LING_L1_OUT_RING_ADDR    0x110000u //  64 KiB: MVMUL FP32 output ring (4 x 16 KiB)
#define LING_L1_SCRATCH_ADDR     0x120000u // 220 KiB: KDA 64 KiB state, CSA w_kc/w_vc/indexer, MoE acc, AR staging

// 4 co-resident workers (identical windows to worker_5r_dec.ld)
#define LING_L1_NCRISC_ADDR      0x157000u // 20 KiB
#define LING_L1_TRISC0_ADDR      0x15C000u // 28 KiB
#define LING_L1_TRISC1_ADDR      0x163000u // 52 KiB
#define LING_L1_TRISC2_ADDR      0x170000u // 28 KiB

// ============================================================================
// Shared Host/Device Structs
// ============================================================================
struct alignas(64) LingDecodeConfig {
    uint32_t core_rank;
    uint32_t num_cores;
    uint32_t chip_rank;
    uint32_t num_chips;
    uint32_t my_coord;
    uint32_t lead_coord;
    uint32_t lead_noc1_coord;
    uint32_t is_silicon;
    uint32_t dram_noc0[8];
    uint32_t dram_noc1[8];
    uint32_t eth_noc1[4];
    uint32_t num_rects;
    uint32_t rects[4][4];
    uint32_t all_coords[LING_FW_MAX_CORES];
    uint32_t x_dram_addr;       // [4096] BF16 residual input/output on ch0
    uint32_t scratch_dram_addr; // per-chip DRAM scratch
    uint32_t exp_slot_dram_addrs[LING_FW_TOP_K]; // Pre-resolved DRAM addresses for active top-8 experts (sim/test)
    uint32_t _pad[6];
};
static_assert(sizeof(LingDecodeConfig) <= 2048u, "LingDecodeConfig exceeds 2048 B");

struct alignas(64) LingStepMailbox {
    volatile uint32_t go;
    volatile uint32_t done;
    volatile uint32_t op;
    volatile uint32_t layer_idx;
    volatile uint32_t pos;        // 0-indexed token position
    volatile uint32_t flags;
    volatile uint32_t ready_magic;
    volatile uint32_t total_cycles;
    volatile uint32_t aux0;
    volatile uint32_t aux1;
    uint32_t _pad[6];
};
static_assert(sizeof(LingStepMailbox) == 64u, "LingStepMailbox must be 64 B");

struct alignas(64) LingWorkerMailbox {
    volatile uint32_t go;
    volatile uint32_t cmd;
    volatile uint32_t w_ready;
    volatile uint32_t w_free;
    volatile uint32_t out_ready;
    volatile uint32_t out_free;
    volatile uint32_t sem_init_done;
    volatile uint32_t tensix_init_stage;
    volatile uint32_t heartbeat[8];
    volatile uint32_t done[8];
};
static_assert(sizeof(LingWorkerMailbox) <= 256u, "LingWorkerMailbox exceeds 256 B");

struct alignas(64) LingMvmulDesc {
    uint32_t num_strips;
    uint32_t k_tiles;
    uint32_t chunk_tiles;
    uint32_t x_l1_addr;
    uint32_t w_ring_base;
    uint32_t w_ring_stride;
    uint32_t w_ring_mask;
    uint32_t out_ring_base;
    uint32_t out_ring_stride;
    uint32_t preloaded_w;
    uint32_t m_rows;
    uint32_t wfmt;        // 0 = BFP8_b (272 B/tile), 1 = BFP4_b (144 B/tile), 2 = BF16 transp=1, 3 = BF16 transp=0
    uint32_t row_groups;
    uint32_t x_grp_bytes;
    uint32_t x_addr_tbl;  // 0 = use x_l1_addr; non-zero = shared-L1 uint32_t[num_strips] per-strip 16B-aligned x ptrs
    uint32_t _pad[1];
};
static_assert(sizeof(LingMvmulDesc) == 64u, "LingMvmulDesc must be 64 B");

// Overlaid at LING_L1_MVMUL_DESC_ADDR when cmd in [LING_WCMD_KDA_PASS1 .. LING_WCMD_CSA_IDX].
struct alignas(64) Ling5RiscTaskDesc {
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    uint32_t p3;
    uint32_t p4;
    uint32_t p5;
    uint32_t n0;
    uint32_t n1;
    uint32_t n2;
    uint32_t n3;
    uint32_t f0_bits;
    uint32_t flags;
    uint32_t _pad[4];
};
static_assert(sizeof(Ling5RiscTaskDesc) == 64u, "Ling5RiscTaskDesc must be 64 B");

struct alignas(16) LingCsaPartial {
    float m_max;
    float l_sum;
    uint32_t _pad[2];
    float ctx[LING_FW_KV_LORA];
};
static_assert(sizeof(LingCsaPartial) == 2064u, "LingCsaPartial must be 2064 B (16B aligned)");

// Per-layer DRAM address descriptor (256 B exact).
// For KDA layers, fields kda_* are populated; for CSA layers, fields csa_* are populated.
struct alignas(64) LingLayerDesc {
    uint32_t layer_idx;
    uint32_t flags;             // LING_LAYER_FLAG_*
    uint32_t input_norm_addr;   // [4096] FP32 on ch0
    uint32_t post_norm_addr;    // [4096] FP32 on ch0

    // Attention weights (union-style shared slots by layer type)
    // KDA: q/k/v/f/g/o_proj (BFP8 8-ch striped), b_proj [16,4096] BF16 ch0,
    //      conv_w [3][2048][4] FP32 ch0, meta (exp_A[16], dt_bias[2048], o_norm[128] FP32 ch0),
    //      conv_state [3][3][2048] BF16 ch0, kda_state [16][128][128] FP32 8-ch striped (ch=h&7, 64 KiB/head)
    uint32_t kda_q_addr;
    uint32_t kda_k_addr;
    uint32_t kda_v_addr;
    uint32_t kda_f_addr;
    uint32_t kda_g_addr;
    uint32_t kda_o_addr;
    uint32_t kda_b_addr;        // [16, 4096] BF16 on ch0
    uint32_t kda_conv_w_addr;   // 3 * [2048, 4] FP32 on ch0
    uint32_t kda_meta_addr;     // exp_A[16] + dt_bias[2048] + o_norm[128] FP32 on ch0
    uint32_t kda_conv_st_addr;  // 3 * [3, 2048] BF16 on ch0
    uint32_t kda_state_addr;    // 16 heads * 65,536 B FP32 (ch = h & 7, stride = 65,536 B)

    // CSA: q_a [1536,4096] BFP8, q_b [3072,1536] BFP8, kv_a [576,4096] BFP8, dense [4096,2048] BFP8,
    //      meta (q_a_norm[1536], kv_a_norm[512], k_norm_w[128], k_norm_b[128], wk_gate_ape[4*128], inv_freq[32] FP32 ch0),
    //      w_kc [16,128,512] BF16 (ch=h&7), w_vc [16,512,128] BF16 (ch=h&7), g_proj [16,4096] BF16 ch0,
    //      idx_wqb [4096,1536] BFP8, idx_wk [128,4096] BF16 ch0, idx_wkg [128,4096] BF16 ch0, idx_wp [32,4096] BF16 ch0,
    //      kv_cache [max_ctx, 576] BF16 (ch=pos&7, 1152 B/tok), idx_blk_keys [max_blk, 128] BF16 (ch=blk&7, 256 B/blk),
    //      idx_raw_ring [4, 256] BF16 + block_start cos/sin[64] FP32 on ch0
    uint32_t csa_qa_addr;
    uint32_t csa_qb_addr;
    uint32_t csa_kva_addr;
    uint32_t csa_dense_addr;
    uint32_t csa_meta_addr;
    uint32_t csa_wkc_addr;
    uint32_t csa_wvc_addr;
    uint32_t csa_gproj_addr;
    uint32_t csa_idx_wqb_addr;
    uint32_t csa_idx_wk_addr;
    uint32_t csa_idx_wkg_addr;
    uint32_t csa_idx_wp_addr;
    uint32_t csa_kv_cache_addr;
    uint32_t csa_idx_blk_addr;
    uint32_t csa_idx_ring_addr;

    // FFN / MoE weights
    uint32_t router_w_addr;     // [512, 4096] BFP8 (8-ch striped)
    uint32_t router_bias_addr;  // [512] FP32 on ch0
    uint32_t shared_w1_addr;    // [320, 4096] BFP8 (8-ch striped)
    uint32_t shared_w3_addr;    // [320, 4096] BFP8 (8-ch striped)
    uint32_t shared_w2_addr;    // [4096, 320] BFP8 (8-ch striped)
    uint32_t exp_table_addr;    // [512] uint32_t GDDR6 slot_dram_addr on ch0 (for resident MoE experts)
    uint32_t lm_head_w_addr;    // [lm_head_rows_chip, 4096] BFP8_b 8-ch striped (for LING_OP_FINAL_LM_HEAD)
    uint32_t lm_head_rows_chip; // Rows per chip (39296 for full 157184 vocab, multiple of 16)
    uint32_t swa_window;        // Optional sliding-window size when NO_INDEXER is set (e.g. 2048 for DSpark)
    uint32_t router_scale_bits; // Optional IEEE754 float bits for routed_scaling_factor (0 -> default 2.5f)
    uint32_t kda_state_rb_addr; // On-device GDDR6 rollback slots [LING_MAX_RB_SLOTS] x 131,072 B per ch0..7
    uint32_t kda_conv_rb_addr;  // On-device GDDR6 rollback slots [LING_MAX_RB_SLOTS] x 36,864 B on ch0
    uint32_t csa_ring_rb_addr;  // On-device GDDR6 rollback slots [LING_MAX_RB_SLOTS] x 2,304 B on ch0
    uint32_t _pad[21];
};
static_assert(sizeof(LingLayerDesc) == 256u, "LingLayerDesc must be 256 B");

struct alignas(64) LingRouterResult {
    uint16_t picks[LING_FW_TOP_K];
    float weights[LING_FW_TOP_K];
    uint32_t exp_slots[LING_FW_TOP_K]; // Resolved GDDR6 slot_dram_addr for each active expert
    uint32_t num_active;               // 8 for main Ling-3.3-flash, 4 for DSpark
    uint32_t miss_mask;                // Bit k set if picks[k] had slot==0 in exp_table_addr
    uint32_t _pad[10];
};
static_assert(sizeof(LingRouterResult) == 128u, "LingRouterResult must be 128 B");

struct alignas(64) LingBatchRouterResult {
    uint32_t m_rows;
    uint32_t num_unique;
    uint64_t miss_mask64;
    uint16_t unique_eids[64];
    uint32_t unique_slots[64];
    uint8_t  tok_mask[64];
    uint8_t  tok_num_act[LING_MAX_BATCH];
    uint16_t tok_picks[LING_MAX_BATCH][LING_FW_TOP_K];
    float    tok_weights[LING_MAX_BATCH][LING_FW_TOP_K];
};
static_assert(sizeof(LingBatchRouterResult) <= 1024u, "LingBatchRouterResult must fit in LING_L1_SCALAR_ADDR");

struct alignas(16) LingLmHeadBatchArgmax {
    uint32_t best_i[LING_MAX_BATCH];
    uint32_t best_v_bits[LING_MAX_BATCH];
};
static_assert(sizeof(LingLmHeadBatchArgmax) == 64u, "LingLmHeadBatchArgmax must be 64 B");
