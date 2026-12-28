// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full 72-Layer Bare-Metal inclusionAI/Ling-3.3-flash + Official DSpark 6-Token Speculative Engine
// for Blackhole QuietBox 2 (4 chips x 120 cores @ 1,350 MHz + 2x400GbE ERISC1 ring) & 8-core libttsim.so.
#pragma once

#include "ling_c_api.h"
#include "ling_config.h"
#include "ling_expert_store.h"
#include "ling_fw_common.h"
#include "tt_qb2_session.h"

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ling {

struct LingIndexEntry {
    std::string kind;
    std::string dtype;
    uint32_t ndim = 0u;
    uint32_t d0 = 0u, d1 = 0u, d2 = 0u;
    uint64_t offset = 0u, bytes = 0u;
};

struct LingKvSnapshot {
    bool valid = false;
    std::vector<int32_t> tokens;
    uint32_t next_pos = 0u;
    // Per chip [0..num_chips-1], per KDA layer: 16 heads * 64 KiB FP32 state + 36,864 B conv state
    std::vector<std::vector<uint8_t>> kda_states;     // [chip * num_kda + kda_i]
    std::vector<std::vector<uint8_t>> kda_conv_st;    // [chip * num_kda + kda_i]
    // Per CSA layer (identical across chips — saved once from chip 0, restored to all chips!):
    std::vector<std::vector<uint8_t>> csa_kv_ch[8];   // [csa_i] active rows [0..next_pos) per DRAM ch
    std::vector<std::vector<uint8_t>> csa_blk_ch[8];  // [csa_i] active blocks [0..next_pos/4) per DRAM ch
    std::vector<std::vector<uint8_t>> csa_rings;      // [csa_i] 2,304 B idx_ring
    // DSpark KV cache & tap hidden-state snapshot (when enabled)
    uint32_t dspark_pos = 0u;
    std::vector<std::vector<uint8_t>> dspark_kv_ch[8];
    bool taps_valid = false;
    uint32_t taps_pos = 0u;
    std::vector<float> tap_hidden[3];
};

class LingEngine {
public:
    LingEngine() = default;
    ~LingEngine();
    LingEngine(const LingEngine &) = delete;
    LingEngine &operator=(const LingEngine &) = delete;

    bool init(const ling_engine_config_t &cfg, std::string *err = nullptr);
    void shutdown();

    // Forward single token at `pos`. Returns greedy next token ID; optionally fills full FP32 logits.
    int32_t decode_step(int32_t token_id, uint32_t pos, float *out_logits = nullptr, size_t logits_cap = 0u);

    // Prefill `num_tokens` starting at `start_pos` (default 0). Returns greedy next token ID.
    int32_t prefill(const int32_t *token_ids, size_t num_tokens, float *out_logits = nullptr, size_t logits_cap = 0u,
                    uint32_t start_pos = 0u);

    // Official DSpark 6-token speculative decode step (bit-exact vs greedy target decode via exact state rollback).
    bool spec_step(int32_t last_token_id, uint32_t pos, float conf_thresh, int32_t *out_tokens, size_t max_out_tokens,
                   size_t *out_num_accepted);

    // Reset all recurrent KDA states, conv states, CSA KV/indexer caches, and DSpark KV cache.
    void reset();

    // Host-RAM KDA+CSA Prefix Cache API
    int kv_save_slot(int slot_id, const int32_t *tokens, int n_tokens);
    int kv_load_slot(int slot_id);
    int kv_clear_slot(int slot_id);
    int prefill_cached(int slot_id, const int32_t *tokens, int n_tokens, int save_after, int *out_cached_tokens,
                       ling_step_stats_t *out_stats);

    uint32_t num_layers() const noexcept { return num_layers_; }
    uint32_t vocab_size() const noexcept { return vocab_size_; }
    uint32_t num_chips() const noexcept { return num_chips_; }
    uint32_t aiclk_mhz() const noexcept { return aiclk_mhz_; }
    bool has_dspark() const noexcept { return has_dspark_; }
    double last_prefill_tps() const noexcept { return last_prefill_tps_; }
    double last_decode_tps() const noexcept { return last_decode_tps_; }
    const LingExpertStoreStats &expert_stats() const noexcept { return expert_store_.stats(); }

private:
    int32_t forward_token_internal(int32_t token_id, uint32_t pos, float *out_logits, size_t logits_cap,
                                   bool capture_taps);
    void forward_batch_internal(const int32_t *token_ids, uint32_t m_rows, uint32_t start_pos, bool save_rb,
                                bool capture_all_taps, int32_t *out_next_tokens, float *out_last_logits = nullptr,
                                size_t logits_cap = 0u);
    int32_t forward_prefill_superchunk(const int32_t *token_ids, uint32_t s_rows, uint32_t start_pos,
                                       bool is_final_superchunk, float *out_last_logits = nullptr,
                                       size_t logits_cap = 0u);
    void run_op_all(uint32_t op, uint32_t layer_idx, uint32_t pos, uint32_t flags = 0u);
    void run_layer_range(uint32_t l_beg, uint32_t l_end, uint32_t pos, uint32_t m_rows, bool save_rb);
    void capture_kda_rollback_state();
    void restore_kda_rollback_state();
    void advance_dspark_batch(const std::vector<float> (*taps)[3], const int32_t *committed_next_toks, uint32_t m_rows,
                              uint32_t start_pos, std::vector<uint16_t> *out_last_ds_x = nullptr);
    void advance_dspark_state(int32_t committed_next_tok, uint32_t pos, std::vector<uint16_t> *out_ds_x = nullptr);
    void run_dspark_draft_block(int32_t seed_token, uint32_t pos, float conf_thresh, std::vector<int32_t> &drafts_out);
    void start_dspark_pool();
    void shutdown_dspark_pool();
    void dspark_target_proj_batch(const float *cats_flat, uint32_t m_rows, float *out_fused_flat);
    int32_t dspark_markov_argmax(const float *m1f);

    TtQb2Session sess_;
    bool opened_ = false;
    bool booted_ = false;
    bool is_silicon_ = false;
    uint32_t num_chips_ = 1u;
    uint32_t max_context_ = 8192u;
    uint32_t aiclk_mhz_ = 0u;
    uint32_t lead_[4]{};
    uint32_t step_seq_ = 0u;

    // Discovered model geometry (supports both 72L full Ling-3.3-flash and mini-models)
    uint32_t num_layers_ = 0u;
    uint32_t num_kda_layers_ = 0u;
    uint32_t num_csa_layers_ = 0u;
    uint32_t num_moe_layers_ = 0u;
    uint32_t vocab_size_ = 0u;
    uint32_t vocab_chip_ = 0u;
    uint32_t lm_head_desc_idx_ = 0u;
    std::vector<uint8_t> is_csa_;
    std::vector<uint8_t> is_moe_;
    std::vector<int32_t> moe_idx_of_layer_;
    std::vector<uint32_t> kda_layers_;
    std::vector<uint32_t> csa_layers_;
    std::vector<LingLayerDesc> layer_descs_;

    // Shared DRAM scratch & embedding file
    uint32_t x_dram_addr_ = 0u;
    uint32_t scratch_dram_addr_ = 0u;
    int embed_fd_ = -1;
    std::vector<uint16_t> embed_row_buf_;

    // Zero-swap Hybrid GDDR6 + DDR5 Expert Store (main backbone + 100% resident DSpark)
    LingExpertStore expert_store_;
    LingExpertStore dspark_expert_store_;

    // Official DSpark 6-token drafter state
    bool has_dspark_ = false;
    uint32_t dspark_num_layers_ = 0u;
    uint32_t dspark_desc_base_ = 0u;
    uint32_t dspark_pos_ = 0u;
    uint32_t tap_layers_[3]{0u, 0u, 0u};
    bool taps_valid_ = false;
    uint32_t taps_pos_ = 0u;
    uint32_t max_batch_m_ = 1u;
    std::vector<float> tap_hidden_[3];                          // 3 x [4096] FP32 captured from tap layers
    std::vector<float> tap_batch_[LING_MAX_BATCH][3];           // [M][3][4096] FP32 for batched verify
    std::vector<float> tap_super_[LING_PREFILL_SUPER_M][3];     // [S][3][4096] FP32 for super-chunk prefill
    std::vector<uint16_t> dspark_target_proj_;  // [4096, 12288] BF16
    std::vector<float> dspark_target_norm_;     // [4096] FP32
    std::vector<float> dspark_final_norm_;      // [4096] FP32
    std::vector<uint16_t> dspark_markov_w1_;    // [V, 256] BF16
    std::vector<uint16_t> dspark_markov_w2_;    // [V, 256] BF16
    std::vector<float> dspark_conf_w_;          // [4352] FP32
    float dspark_conf_b_ = 0.0f;

    // Persistent 8-thread AVX2+FMA host worker pool for DSpark target_proj & markov_w2
    enum class DsPoolOp : uint8_t { None = 0, TargetProj = 1, MarkovArgmax = 2 };
    std::vector<std::thread> ds_workers_;
    std::mutex ds_mu_;
    std::condition_variable ds_cv_;
    std::condition_variable ds_done_cv_;
    bool ds_stop_ = false;
    uint64_t ds_gen_ = 0u;
    size_t ds_done_ = 0u;
    DsPoolOp ds_op_ = DsPoolOp::None;
    const float *ds_in_ = nullptr;
    float *ds_out_ = nullptr;
    uint32_t ds_m_rows_ = 0u;
    float ds_best_s_[16]{};
    int32_t ds_best_v_[16]{};

    // Fast KDA/conv rollback buffer for bit-exact DSpark rejection rollback
    LingKvSnapshot rollback_snap_;

    // Host-RAM Prefix Cache slots
    std::vector<LingKvSnapshot> kv_slots_;
    uint32_t cur_pos_ = 0u;

    // Telemetry
    double last_prefill_tps_ = 0.0;
    double last_decode_tps_ = 0.0;
};

} // namespace ling
