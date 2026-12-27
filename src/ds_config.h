// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Compile-time architecture constants and structs for DeepSeek-V4.1-Flash-1214.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace ds {

// Hardware / mesh geometry (QuietBox 2: 4 Blackhole chips, 8 GDDR6 channels/chip).
inline constexpr uint32_t DS_NUM_CHIPS = 4u;
inline constexpr uint32_t DS_DRAM_CHANNELS = 8u;

// Core transformer dimensions.
inline constexpr uint32_t DS_NUM_LAYERS = 40u;
inline constexpr uint32_t DS_WIDTH = 5120u;        // hidden_size
inline constexpr uint32_t DS_COPIES = 4u;          // hc_mult (hyper-connection streams)
inline constexpr uint32_t DS_VOCAB = 129280u;      // vocab_size
inline constexpr uint32_t DS_BOS_TOKEN_ID = 0u;
inline constexpr uint32_t DS_EOS_TOKEN_ID = 1u;
inline constexpr uint32_t DS_PAD_TOKEN_ID = 2u;
inline constexpr uint32_t DS_IMAGE_TOKEN_ID = 129264u;
inline constexpr uint32_t DS_MAX_POSITION_EMBEDDINGS = 1048576u;

// Hyper-connection parameters.
inline constexpr uint32_t DS_HC_SINKHORN_ITERS = 20u;
inline constexpr float DS_HC_EPS = 1e-6f;
inline constexpr uint32_t DS_HC_FN_ROWS = 24u;
inline constexpr uint32_t DS_HC_FN_COLS = DS_COPIES * DS_WIDTH; // 20480
inline constexpr uint32_t DS_HC_SCALE_LEN = 3u;

// Attention & sparse far-context parameters.
inline constexpr uint32_t DS_NUM_ATTN_HEADS = 64u;
inline constexpr uint32_t DS_HEADS_PER_CHIP = DS_NUM_ATTN_HEADS / DS_NUM_CHIPS; // 16
inline constexpr uint32_t DS_NUM_KV_HEADS = 1u;
inline constexpr uint32_t DS_HEAD_DIM = 512u;
inline constexpr uint32_t DS_QK_ROPE_HEAD_DIM = 64u;
inline constexpr uint32_t DS_Q_LORA_RANK = 1280u;
inline constexpr uint32_t DS_O_LORA_RANK = 1024u;
inline constexpr uint32_t DS_O_GROUPS = 8u;
inline constexpr uint32_t DS_WO_A_OUT = DS_O_GROUPS * DS_O_LORA_RANK; // 8192
inline constexpr uint32_t DS_WO_A_IN = (DS_NUM_ATTN_HEADS / DS_O_GROUPS) * DS_HEAD_DIM; // 4096
inline constexpr uint32_t DS_WQ_B_OUT = DS_NUM_ATTN_HEADS * DS_HEAD_DIM; // 32768

inline constexpr uint32_t DS_SWA_WINDOW = 128u;
inline constexpr uint32_t DS_SWA_RING = 160u;

inline constexpr uint32_t DS_NUM_KV_SOURCES = 4u;
inline constexpr std::array<uint32_t, DS_NUM_KV_SOURCES> DS_KV_SOURCE_LAYERS = {2u, 8u, 14u, 20u};

inline constexpr uint32_t DS_NUM_INDEX_SOURCES = 8u;
inline constexpr std::array<uint32_t, DS_NUM_INDEX_SOURCES> DS_INDEX_SOURCE_LAYERS = {
    2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u,
};
inline constexpr uint32_t DS_INDEX_N_HEADS = 32u;
inline constexpr uint32_t DS_INDEX_HEAD_DIM = 128u;
inline constexpr uint32_t DS_INDEX_TOPK = 512u;
inline constexpr uint32_t DS_CANDIDATE_SOURCE_LAYER = 20u;
inline constexpr uint32_t DS_CANDIDATE_TOPK_BLOCKS = 2048u;
inline constexpr uint32_t DS_CANDIDATE_BLOCK_SIZE = 8u;

inline constexpr float DS_ROPE_THETA = 10000.0f;
inline constexpr float DS_COMPRESS_ROPE_THETA = 160000.0f;
inline constexpr float DS_RMS_NORM_EPS = 1e-20f;
inline constexpr float DS_SWIGLU_LIMIT = 10.0f;

// MoE / 4-bit MXFP4 routed expert parameters.
inline constexpr uint32_t DS_NUM_ROUTED_EXPERTS = 384u;
inline constexpr uint32_t DS_NUM_SHARED_EXPERTS = 1u;
inline constexpr uint32_t DS_CHOSEN = 6u;              // num_experts_per_tok
inline constexpr uint32_t DS_MOE_INTERMEDIATE = 2304u; // moe_intermediate_size
inline constexpr float DS_ROUTED_SCALING = 1.5f;

// Packed 4-bit MXFP4 expert page geometry (matches store.py & mxfp4.h).
inline constexpr size_t DS_EXPERT_PAGE = 8704u;       // raw host/disk page: 16 tiles * (512 value bytes + 32 scale bytes)
inline constexpr size_t DS_EXPERT_DRAM_PAGE = 9216u;  // GDDR6 pre-staged page: 16 tiles * 576 B BFP4_b tiles
inline constexpr size_t DS_EXPERT_PAGES = 540u;       // pages per chip per expert
inline constexpr size_t DS_EXPERT_TILES_PER_PAGE = 16u;
inline constexpr size_t DS_EXPERT_PIECE = DS_EXPERT_PAGES * DS_EXPERT_PAGE; // 4,700,160 bytes / chip
inline constexpr size_t DS_EXPERT_BYTES = size_t(DS_NUM_CHIPS) * DS_EXPERT_PIECE; // 18,800,640 bytes / expert
inline constexpr size_t DS_EXPERT_SECTOR = 4096u;
inline constexpr size_t DS_HUGE_PAGE = size_t(2u) << 20; // 2 MiB
inline constexpr size_t DS_EXPERT_STEP = ((DS_EXPERT_PIECE + DS_EXPERT_SECTOR - 1u) / DS_EXPERT_SECTOR) * DS_EXPERT_SECTOR; // 4,702,208
inline constexpr size_t DS_PACKED_HEAD_BYTES = size_t(4u) << 20; // 4 MiB header in experts.bin

// Raw checkpoint expert matrix byte sizes (E2M1 packed 2/byte, UE8M0 scale per 32 inputs).
inline constexpr size_t DS_EXPERT_WEIGHT_BYTES = size_t(DS_WIDTH) * 1152u; // 5,898,240 per matrix (w1, w2, w3)
inline constexpr size_t DS_EXPERT_SCALE_BYTES = size_t(DS_WIDTH) * 72u;    // 368,640 per matrix
inline constexpr uint8_t DS_EXPERT_SCALE_MIN = 111u;
inline constexpr uint8_t DS_EXPERT_SCALE_MAX = 127u;

// Stage-25: Opt-in Hybrid MXFP4 + 2.5-bit K-NF2 ({-4,-1,+1,+4} * 2^(E-129) per 16 inputs) constants.
inline constexpr size_t DS_NF2_STAGE_TILE_BYTES = 320u;                    // 64 B BFP4_b exponents + 256 B 2-bit codes
inline constexpr size_t DS_NF2_DRAM_PAGE = 5120u;                          // 16 tiles * 320 B (80 * 64B, 5 KiB/page)
inline constexpr size_t DS_EXPERT_NF2_WEIGHT_BYTES = size_t(DS_WIDTH) * 576u; // 2,949,120 per matrix (2-bit packed 4/byte)
inline constexpr size_t DS_EXPERT_NF2_SCALE_BYTES = size_t(DS_WIDTH) * 144u;  //   737,280 per matrix (1 B per 16 inputs)
inline constexpr uint32_t DS_DEFAULT_LOSSY_HOT_MXFP4_SLOTS = 512u;         // Stage-30: 512 lossless MXFP4 + 8,830 K-NF2 = 9,342 GDDR6 slots

// Engram parameters.
inline constexpr uint32_t DS_NUM_ENGRAM_LAYERS = 2u;
inline constexpr std::array<uint32_t, DS_NUM_ENGRAM_LAYERS> DS_ENGRAM_LAYERS = {1u, 14u};
inline constexpr std::array<uint64_t, DS_NUM_ENGRAM_LAYERS> DS_ENGRAM_NUM_EMBEDDINGS = {
    384006168ull, 384016682ull,
};
inline constexpr uint32_t DS_ENGRAM_MAX_NGRAM = 4u;
inline constexpr uint32_t DS_ENGRAM_VOCAB_SIZE = 16000000u;
inline constexpr uint32_t DS_ENGRAM_N_HEADS = 8u;
inline constexpr uint32_t DS_ENGRAM_HEAD_DIM = 256u;
inline constexpr uint32_t DS_ENGRAM_PAD_TOKEN_ID = 2u;
inline constexpr uint32_t DS_ENGRAM_COMPRESSED_VOCAB = 99092u;
inline constexpr uint32_t DS_ENGRAM_ROWS_PER_TOKEN = 24u; // 3 ngram lengths (2,3,4) * 8 heads
inline constexpr uint32_t DS_ENGRAM_ROW_WIDTH = DS_ENGRAM_ROWS_PER_TOKEN * DS_ENGRAM_HEAD_DIM; // 6144
inline constexpr uint32_t DS_ENGRAM_WKV_OUT = (DS_COPIES + 1u) * DS_WIDTH; // 25600

// DSpark (MTP speculative drafter) parameters.
inline constexpr uint32_t DS_MTP_LAYERS = 3u;
inline constexpr uint32_t DS_DSPARK_BLOCK_SIZE = 5u;
inline constexpr uint32_t DS_DSPARK_NOISE_TOKEN_ID = 128799u;
inline constexpr std::array<uint32_t, DS_MTP_LAYERS> DS_DSPARK_TARGET_LAYERS = {37u, 38u, 39u};
inline constexpr uint32_t DS_DSPARK_MARKOV_RANK = 256u;
inline constexpr uint32_t DS_DSPARK_ROUTED_EXPERTS = 128u;
inline constexpr uint32_t DS_DSPARK_EXPERTS_PER_TOK = 3u;

// Layer classification helpers.
constexpr bool ds_is_kv_source(uint32_t layer) {
    return layer == 2u || layer == 8u || layer == 14u || layer == 20u;
}

constexpr bool ds_is_index_source(uint32_t layer) {
    return layer == 2u || layer == 8u || layer == 14u || layer == 20u ||
           layer == 24u || layer == 28u || layer == 32u || layer == 36u;
}

constexpr uint32_t ds_compress_ratio(uint32_t layer) {
    if (layer < 2u) return 0u;
    if (layer < 20u) return 2u;
    if (layer < DS_NUM_LAYERS) return 1u;
    return 0u;
}

constexpr bool ds_is_engram_layer(uint32_t layer) {
    return layer == 1u || layer == 14u;
}

constexpr int ds_engram_index(uint32_t layer) {
    return layer == 1u ? 0 : (layer == 14u ? 1 : -1);
}

struct DsExpertKey {
    uint16_t layer = 0u;
    uint16_t expert = 0u;

    constexpr bool operator==(const DsExpertKey &o) const noexcept {
        return layer == o.layer && expert == o.expert;
    }
    constexpr bool operator!=(const DsExpertKey &o) const noexcept { return !(*this == o); }
    constexpr bool operator<(const DsExpertKey &o) const noexcept {
        return layer != o.layer ? layer < o.layer : expert < o.expert;
    }
};

struct DsModelConfig {
    uint32_t num_layers = DS_NUM_LAYERS;
    uint32_t hidden_size = DS_WIDTH;
    uint32_t hc_mult = DS_COPIES;
    uint32_t vocab_size = DS_VOCAB;
    uint32_t num_attention_heads = DS_NUM_ATTN_HEADS;
    uint32_t head_dim = DS_HEAD_DIM;
    uint32_t q_lora_rank = DS_Q_LORA_RANK;
    uint32_t o_lora_rank = DS_O_LORA_RANK;
    uint32_t o_groups = DS_O_GROUPS;
    uint32_t sliding_window = DS_SWA_WINDOW;
    uint32_t swa_ring = DS_SWA_RING;
    uint32_t n_routed_experts = DS_NUM_ROUTED_EXPERTS;
    uint32_t num_experts_per_tok = DS_CHOSEN;
    uint32_t moe_intermediate_size = DS_MOE_INTERMEDIATE;
    uint32_t num_mtp_layers = DS_MTP_LAYERS;
    uint32_t dspark_n_routed_experts = DS_DSPARK_ROUTED_EXPERTS;
    uint32_t dspark_markov_rank = DS_DSPARK_MARKOV_RANK;
    float routed_scaling_factor = DS_ROUTED_SCALING;
    float rms_norm_eps = DS_RMS_NORM_EPS;
    float swiglu_limit = DS_SWIGLU_LIMIT;
};

} // namespace ds
