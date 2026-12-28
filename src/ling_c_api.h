// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stable C ABI for serving the bare-metal inclusionAI/Ling-3.3-flash + DSpark engine
// on Blackhole QuietBox 2 (drop-in companion to libds_regen.so for TTMX / vLLM / Python ctypes).
#ifndef LING_C_API_H
#define LING_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ling_engine ling_engine_t;
typedef ling_engine_t LingEngineHandle;

typedef enum ling_status {
    LING_OK = 0,
    LING_ERR_INVALID_ARG = -1,
    LING_ERR_IO = -2,
    LING_ERR_FORMAT = -3,
    LING_ERR_OOM = -4,
    LING_ERR_DEVICE = -5,
} ling_status_t;

typedef struct ling_step_stats {
    double wall_ms;
    double tokens_per_sec;
    int cached_tokens;
    int computed_tokens;
    uint32_t aiclk_mhz;
    uint32_t expert_hits;
    uint32_t expert_misses;
    uint32_t reserved;
} ling_step_stats_t;

typedef struct ling_engine_config {
    const char *packed_dir;        // Directory produced by ling-pack-stream
    const char *sim_path;          // Optional libttsim.so path when use_sim != 0
    uint32_t num_chips;            // 4 for QuietBox 2 silicon, 1 for libttsim.so
    uint32_t max_context;          // Max CSA KV sequence length (default 8192, supports up to 131072)
    uint32_t pinned_expert_slots;  // Hot K-BFP4 experts pinned in GDDR6 (0 = auto-fit ~24 GiB/chip)
    uint32_t lru_expert_slots;     // Dynamic GDDR6 LRU staging ring slots (0 = default 64)
    uint8_t use_sim;               // 0 = silicon, 1 = ttsim
    uint8_t enable_dspark;         // 1 = load & enable Ling-3.3-flash-dspark 6-token drafter
    int max_kv_slots;              // Host-RAM KDA+CSA prefix cache slots (0 = default 8)
} ling_engine_config_t;

const char *ling_status_str(ling_status_t status);

ling_status_t ling_engine_create(const ling_engine_config_t *cfg, ling_engine_t **out_engine);

// Prefill `num_tokens` token IDs; writes last-token FP32 logits into `out_logits` if non-NULL.
ling_status_t ling_engine_prefill(ling_engine_t *engine, const int32_t *token_ids, size_t num_tokens,
                                  float *out_logits, size_t logits_cap);

// Decode one token at position `pos`; writes FP32 logits into `out_logits` if non-NULL.
ling_status_t ling_engine_decode_step(ling_engine_t *engine, int32_t token_id, uint32_t pos,
                                      float *out_logits, size_t logits_cap);

// Run one DSpark 6-token speculative verify step (falls back to 1-token exact greedy when disabled).
// Guaranteed 100% bit-exact vs greedy target decode via exact KDA-state & CSA-KV rollback.
ling_status_t ling_engine_spec_step(ling_engine_t *engine, int32_t last_token_id, uint32_t pos,
                                    float conf_thresh, int32_t *out_tokens, size_t max_out_tokens,
                                    size_t *out_num_accepted);

// Reset all KDA states, rolling ShortConv1d buffers, CSA KV/indexer caches, and DSpark KV cache.
ling_status_t ling_engine_reset(ling_engine_t *engine);

// Query telemetry (any output pointer may be NULL).
ling_status_t ling_engine_get_stats(const ling_engine_t *engine, double *out_last_prefill_tps,
                                    double *out_last_decode_tps, uint32_t *out_aiclk_mhz,
                                    uint64_t *out_expert_hits, uint64_t *out_expert_misses);

// Snapshot/restore all KDA states + CSA KV prefixes + DSpark KV state in Host RAM (bit-exact prefix caching).
int ling_engine_kv_save_slot(ling_engine_t *engine, int slot_id, const int32_t *tokens, int n_tokens);
int ling_engine_kv_load_slot(ling_engine_t *engine, int slot_id);
int ling_engine_kv_clear_slot(ling_engine_t *engine, int slot_id);

// Prefix-cached prefill: restores matching prefix from `slot_id`, prefills only the uncached suffix,
// optionally saves the updated prefix back to `slot_id`, and returns next greedy token ID (>= 0).
int ling_engine_prefill_cached(ling_engine_t *engine, int slot_id, const int32_t *tokens, int n_tokens,
                               int save_after, int *out_cached_tokens, ling_step_stats_t *out_stats);

void ling_engine_destroy(ling_engine_t *engine);

// Native Bailing-V3 HuggingFace tokenizer.json C API (zero Python dependency).
typedef struct ling_tokenizer ling_tokenizer_t;

ling_status_t ling_tokenizer_create(const char *tokenizer_json_path, ling_tokenizer_t **out_tok);
void ling_tokenizer_destroy(ling_tokenizer_t *tok);
int ling_tokenizer_encode(const ling_tokenizer_t *tok, const char *text, size_t text_len,
                          int32_t *out_ids, size_t ids_cap);
int ling_tokenizer_decode(const ling_tokenizer_t *tok, const int32_t *ids, size_t num_ids,
                          int skip_special, char *out_buf, size_t buf_cap);
int ling_tokenizer_is_eos(const ling_tokenizer_t *tok, int32_t token_id);
int ling_format_chat_prompt(const char *system_prompt, const char *user_prompt,
                            int enable_thinking, char *out_buf, size_t buf_cap);

#ifdef __cplusplus
} // extern "C"
#endif

#endif /* LING_C_API_H */
