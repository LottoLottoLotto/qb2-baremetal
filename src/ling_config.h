// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Exact architecture constants and 4-chip Blackhole (QB2) TP=4 layout definitions
// for inclusionAI/Ling-3.3-flash (BailingMoeV3VLForConditionalGeneration) and
// inclusionAI/Ling-3.3-flash-dspark (LingV3ForCausalLMDSparkMLA).
#pragma once

#include <cstdint>

namespace ling {

// ---------------------------------------------------------------------------
// Hardware Geometry (QuietBox 2: 2x Blackhole p300c = 4 chips, TP=4)
// ---------------------------------------------------------------------------
inline constexpr uint32_t LING_NUM_CHIPS      = 4u;
inline constexpr uint32_t LING_DRAM_CHANNELS  = 8u;
inline constexpr uint32_t LING_TILE_DIM       = 16u;
inline constexpr uint32_t LING_BFP8_TILE_B    = 272u; // 16 E8M0 exp + 256 signed mag7
inline constexpr uint32_t LING_BFP4_TILE_B    = 144u; // 16 E8M0 exp + 128 packed 4b nibbles
inline constexpr uint32_t LING_DRAM_ALIGN     = 64u;

// ---------------------------------------------------------------------------
// Ling-3.3-flash Text Backbone (72L: 63 KDA + 9 CSA, 4 Dense + 68 MoE)
// ---------------------------------------------------------------------------
inline constexpr uint32_t LING_NUM_LAYERS         = 72u;
inline constexpr uint32_t LING_FIRST_K_DENSE      = 4u;
inline constexpr uint32_t LING_NUM_MOE_LAYERS     = LING_NUM_LAYERS - LING_FIRST_K_DENSE; // 68
inline constexpr uint32_t LING_NUM_KDA_LAYERS     = 63u;
inline constexpr uint32_t LING_NUM_CSA_LAYERS     = 9u;

inline constexpr uint32_t LING_DIM                = 4096u;
inline constexpr uint32_t LING_DIM_TILES          = LING_DIM / LING_TILE_DIM; // 256
inline constexpr uint32_t LING_VOCAB              = 157184u;
inline constexpr uint32_t LING_VOCAB_CHIP         = LING_VOCAB / LING_NUM_CHIPS; // 39296 (2456 strips)
inline constexpr uint32_t LING_MAX_CONTEXT        = 1048576u;
inline constexpr float    LING_RMS_NORM_EPS       = 1.0e-6f;
inline constexpr double   LING_ROPE_THETA         = 20000000.0;

// Dense MLP (layers 0..3)
inline constexpr uint32_t LING_DENSE_HIDDEN       = 10240u;
inline constexpr uint32_t LING_DENSE_HIDDEN_CHIP  = LING_DENSE_HIDDEN / LING_NUM_CHIPS; // 2560 (160 strips)

// Sparse MoE + Shared Expert (layers 4..71)
inline constexpr uint32_t LING_MOE_HIDDEN         = 1280u;
inline constexpr uint32_t LING_MOE_HIDDEN_CHIP    = LING_MOE_HIDDEN / LING_NUM_CHIPS; // 320 (20 strips)
inline constexpr uint32_t LING_MOE_HIDDEN_TILES   = LING_MOE_HIDDEN_CHIP / LING_TILE_DIM; // 20
inline constexpr uint32_t LING_SHARED_HIDDEN      = 1280u;
inline constexpr uint32_t LING_SHARED_HIDDEN_CHIP = LING_SHARED_HIDDEN / LING_NUM_CHIPS; // 320
inline constexpr uint32_t LING_NUM_EXPERTS        = 512u;
inline constexpr uint32_t LING_TOP_K              = 8u;
inline constexpr uint32_t LING_N_GROUP            = 8u;
inline constexpr uint32_t LING_TOPK_GROUP         = 4u;
inline constexpr float    LING_ROUTED_SCALE       = 2.5f;
inline constexpr float    LING_SWIGLU_LIMIT       = 10.0f;
inline constexpr uint32_t LING_TOTAL_EXPERTS      = LING_NUM_MOE_LAYERS * LING_NUM_EXPERTS; // 34816

// Kimi Delta Attention (KDA) — 63 layers ((layer_idx % 8) != 7)
inline constexpr uint32_t LING_KDA_HEADS          = 64u;
inline constexpr uint32_t LING_KDA_HEADS_CHIP     = LING_KDA_HEADS / LING_NUM_CHIPS; // 16
inline constexpr uint32_t LING_KDA_HEAD_DIM       = 128u;
inline constexpr uint32_t LING_KDA_PROJ           = LING_KDA_HEADS * LING_KDA_HEAD_DIM; // 8192
inline constexpr uint32_t LING_KDA_PROJ_CHIP      = LING_KDA_HEADS_CHIP * LING_KDA_HEAD_DIM; // 2048 (128 strips)
inline constexpr uint32_t LING_KDA_CONV_K         = 4u;
inline constexpr float    LING_KDA_LOWER_BOUND    = -5.0f;

// Compressed Sparse Attention (CSA / Sparse MLA) — 9 layers (7, 15, 23, 31, 39, 47, 55, 63, 71)
inline constexpr uint32_t LING_CSA_HEADS          = 64u;
inline constexpr uint32_t LING_CSA_HEADS_CHIP     = LING_CSA_HEADS / LING_NUM_CHIPS; // 16
inline constexpr uint32_t LING_Q_LORA_RANK        = 1536u;
inline constexpr uint32_t LING_KV_LORA_RANK       = 512u;
inline constexpr uint32_t LING_QK_NOPE_DIM        = 128u;
inline constexpr uint32_t LING_QK_ROPE_DIM        = 64u;
inline constexpr uint32_t LING_QK_HEAD_DIM        = LING_QK_NOPE_DIM + LING_QK_ROPE_DIM; // 192
inline constexpr uint32_t LING_V_HEAD_DIM         = 128u;
inline constexpr uint32_t LING_CSA_KV_DIM         = LING_KV_LORA_RANK + LING_QK_ROPE_DIM; // 576
inline constexpr uint32_t LING_IDX_HEADS          = 32u;
inline constexpr uint32_t LING_IDX_DIM            = 128u;
inline constexpr uint32_t LING_IDX_RATIO          = 4u;
inline constexpr uint32_t LING_IDX_TOPK_TOK       = 2048u;
inline constexpr uint32_t LING_IDX_BUDGET_BLK     = LING_IDX_TOPK_TOK / LING_IDX_RATIO; // 512
inline constexpr float    LING_IDX_KNORM_EPS      = 1.0e-6f;

// Official Speculative Drafter (inclusionAI/Ling-3.3-flash-dspark)
inline constexpr uint32_t LING_DSPARK_LAYERS      = 3u;
inline constexpr uint32_t LING_DSPARK_TARGETS[3]  = {55u, 63u, 71u};
inline constexpr uint32_t LING_DSPARK_EXPERTS     = 128u;
inline constexpr uint32_t LING_DSPARK_TOP_K       = 4u;
inline constexpr uint32_t LING_DSPARK_BLOCK_SIZE  = 5u;
inline constexpr uint32_t LING_DSPARK_MARKOV_RANK = 256u;
inline constexpr uint32_t LING_DSPARK_SWA         = 2048u;
inline constexpr uint32_t LING_DSPARK_MASK_TOK    = 156894u;

// Vision Tower (qwen3_moe_vit + 2-layer linear_proj)
inline constexpr uint32_t LING_VIS_DEPTH          = 27u;
inline constexpr uint32_t LING_VIS_DIM            = 1152u;
inline constexpr uint32_t LING_VIS_HEADS          = 16u;
inline constexpr uint32_t LING_VIS_HEAD_DIM       = 72u;
inline constexpr uint32_t LING_VIS_HEAD_DIM_PAD   = 80u;
inline constexpr uint32_t LING_VIS_INTERMEDIATE   = 4304u;
inline constexpr uint32_t LING_VIS_OUT_DIM        = 4608u;

// ---------------------------------------------------------------------------
// Layer Classification Helpers
// ---------------------------------------------------------------------------
constexpr bool ling_is_csa_layer(uint32_t l) noexcept {
    return (l < LING_NUM_LAYERS) && ((l & 7u) == 7u);
}
constexpr bool ling_is_kda_layer(uint32_t l) noexcept {
    return (l < LING_NUM_LAYERS) && ((l & 7u) != 7u);
}
constexpr bool ling_is_moe_layer(uint32_t l) noexcept {
    return (l >= LING_FIRST_K_DENSE) && (l < LING_NUM_LAYERS);
}
constexpr bool ling_has_swiglu_clamp10(uint32_t l) noexcept {
    return (l >= 64u) && (l < LING_NUM_LAYERS);
}
constexpr uint32_t ling_expert_global_id(uint32_t layer_idx, uint32_t expert_idx) noexcept {
    return (layer_idx - LING_FIRST_K_DENSE) * LING_NUM_EXPERTS + expert_idx;
}

// ---------------------------------------------------------------------------
// Hardware Row-Calibrated K-BFP4 Routed Expert Byte Geometry (TP=4, 8-ch striped)
//   gate_proj [320, 4096] : 20 strips (ch = s&7 -> max 3 strips/ch) * 256 tiles * 144 B = 737,280 B
//   up_proj   [320, 4096] : 20 strips (ch = s&7 -> max 3 strips/ch) * 256 tiles * 144 B = 737,280 B
//   down_proj [4096, 320] : 256 strips (32 strips/ch exact!)        *  20 tiles * 144 B = 737,280 B
//   row_scales            : alpha_gate[320] + alpha_up[320] + alpha_down[4096] FP32     =  18,944 B
//   Per-channel DRAM stride (8-ch uniform):
//     gate_ch  = 3 * 36,864 = 110,592 B
//     up_ch    = 3 * 36,864 = 110,592 B
//     down_ch  = 32 * 2,880 =  92,160 B
//     scale_ch = align64(18,944) = 18,944 B (stored on ch0 or replicated; compact in file)
// ---------------------------------------------------------------------------
inline constexpr uint32_t LING_EXP_W13_STRIP_B    = LING_DIM_TILES * LING_BFP4_TILE_B;         // 36,864 B
inline constexpr uint32_t LING_EXP_W2_STRIP_B     = LING_MOE_HIDDEN_TILES * LING_BFP4_TILE_B;  //  2,880 B
inline constexpr uint32_t LING_EXP_W13_CHIP_B     = LING_MOE_HIDDEN_TILES * LING_EXP_W13_STRIP_B; // 737,280 B
inline constexpr uint32_t LING_EXP_W2_CHIP_B      = LING_DIM_TILES * LING_EXP_W2_STRIP_B;      // 737,280 B
inline constexpr uint32_t LING_EXP_SCALES_CHIP_B  = (LING_MOE_HIDDEN_CHIP * 2u + LING_DIM) * 4u; // 18,944 B
inline constexpr uint32_t LING_EXP_COMPACT_CHIP_B = LING_EXP_W13_CHIP_B * 2u + LING_EXP_W2_CHIP_B + LING_EXP_SCALES_CHIP_B; // 2,230,784 B
inline constexpr uint64_t LING_EXP_COMPACT_4CHIP_B = uint64_t(LING_EXP_COMPACT_CHIP_B) * LING_NUM_CHIPS; // 8,923,136 B (8.510 MiB)

// Striped 8-channel DRAM slot layout on chip (each ch gets identical offset for fast addressing)
inline constexpr uint32_t LING_EXP_DRAM_W1_CH_B   = 3u * LING_EXP_W13_STRIP_B;  // 110,592 B
inline constexpr uint32_t LING_EXP_DRAM_W3_CH_B   = 3u * LING_EXP_W13_STRIP_B;  // 110,592 B
inline constexpr uint32_t LING_EXP_DRAM_W2_CH_B   = 32u * LING_EXP_W2_STRIP_B;  //  92,160 B
inline constexpr uint32_t LING_EXP_DRAM_SC_CH_B   = LING_EXP_SCALES_CHIP_B;     //  18,944 B (ch0; padded on all ch for uniform stride)
inline constexpr uint32_t LING_EXP_DRAM_SLOT_CH_B = ((LING_EXP_DRAM_W1_CH_B + LING_EXP_DRAM_W3_CH_B +
                                                      LING_EXP_DRAM_W2_CH_B + LING_EXP_DRAM_SC_CH_B + 4095u) & ~4095u); // 335,872 B (328 KiB/ch = 2.5625 MiB/chip)

static_assert((LING_DIM % (LING_NUM_CHIPS * 32u)) == 0u);
static_assert((LING_VOCAB % (LING_NUM_CHIPS * 32u)) == 0u);
static_assert((LING_DENSE_HIDDEN % (LING_NUM_CHIPS * 32u)) == 0u);
static_assert((LING_MOE_HIDDEN % (LING_NUM_CHIPS * 32u)) == 0u);
static_assert((LING_KDA_PROJ % (LING_NUM_CHIPS * 32u)) == 0u);
static_assert((LING_EXP_W13_STRIP_B % LING_DRAM_ALIGN) == 0u);
static_assert((LING_EXP_W2_STRIP_B % LING_DRAM_ALIGN) == 0u);
static_assert((LING_EXP_SCALES_CHIP_B % LING_DRAM_ALIGN) == 0u);
static_assert(LING_EXP_COMPACT_CHIP_B == 2230784u);

} // namespace ling
