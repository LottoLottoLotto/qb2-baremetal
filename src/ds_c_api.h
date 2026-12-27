// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stable C ABI for serving the bare-metal DeepSeek-V4.1-Flash engine from Python (ctypes) or C.
#ifndef DS_C_API_H
#define DS_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ds_engine ds_engine_t;
typedef ds_engine_t DsEngine;

typedef enum ds_status {
    DS_OK = 0,
    DS_ERR_INVALID_ARG = -1,
    DS_ERR_IO = -2,
    DS_ERR_FORMAT = -3,
    DS_ERR_OOM = -4,
    DS_ERR_DEVICE = -5,
    DS_ERR_NOT_IMPLEMENTED = -6,
} ds_status_t;

typedef enum ds_prefill_mode {
    DS_PREFILL_MODE_EXACT = 0,
    DS_PREFILL_MODE_FAST_TOPK4 = 1,
} ds_prefill_mode_t;
typedef ds_prefill_mode_t DsPrefillMode;

typedef enum ds_expert_mode {
    DS_EXPERT_MODE_LOSSLESS = 0,   // Default: 100% lossless MXFP4 (bit-exact baseline)
    DS_EXPERT_MODE_LOSSY_NF2 = 1,  // Opt-in Stage-25: Hybrid MXFP4 hot core + 2.5-bit K-NF2 dynamic/DDR5
} ds_expert_mode_t;
typedef ds_expert_mode_t DsExpertMode;

typedef struct ds_step_stats {
    double wall_ms;
    double tokens_per_sec;
    int cached_tokens;
    int computed_tokens;
    uint32_t aiclk_mhz;
    uint32_t reserved;
} ds_step_stats_t;
typedef ds_step_stats_t DsStepStats;

typedef struct ds_engine_config {
    const char *checkpoint_dir;      // Path to DeepSeek-V4.1-Flash-1214 safetensors directory
    const char *packed_experts_path; // Optional path to experts.bin (NULL to disable)
    const char *expert_use_path;     // Optional path to expert_use.npy (NULL for uniform)
    const char *sim_path;            // Optional ttsim shared library path when use_sim != 0
    uint32_t num_chips;              // 4 for QuietBox 2
    uint32_t max_context;            // Maximum sequence length (e.g. 8192)
    uint32_t host_expert_slots;      // Number of experts cached in hugepage host memory
    uint32_t card_expert_slots;      // Number of expert DRAM slots on the cards
    uint32_t hot_expert_slots;       // Fixed hot expert slots on the cards (< card_expert_slots)
    uint8_t use_sim;                 // 0 = silicon, 1 = ttsim
    uint8_t enable_engram;           // 1 = enable Engram layers 1 & 14
    uint8_t enable_dspark;           // 1 = enable DSpark 3-layer MTP drafter
    uint8_t expert_mode;             // DsExpertMode (0 = LOSSLESS default, 1 = LOSSY_NF2 hybrid)
    const char *weight_cache_dir;    // NULL = default NVMe cache (disabled in sim or DS_WEIGHT_CACHE=0); "" = disable
    int prefill_mode;                // DsPrefillMode (0 = EXACT, 1 = FAST_TOPK4 for n_tokens >= 256)
    int max_kv_slots;                // Host-RAM KV prefix cache slots (0 = default 8)
} ds_engine_config_t;
typedef ds_engine_config_t DsEngineConfig;

const char *ds_status_str(ds_status_t status);

ds_status_t ds_engine_create(const ds_engine_config_t *cfg, ds_engine_t **out_engine);

// Prefill a prompt of `num_tokens` token IDs; writes last-token logits (up to `logits_cap` floats,
// normally 129280) into `out_logits` if non-NULL.
ds_status_t ds_engine_prefill(ds_engine_t *engine, const int32_t *token_ids, size_t num_tokens,
                              float *out_logits, size_t logits_cap);

// Run a single decode step at sequence position `pos` for `token_id`; writes logits into `out_logits`.
ds_status_t ds_engine_decode_step(ds_engine_t *engine, int32_t token_id, uint32_t pos,
                                  float *out_logits, size_t logits_cap);

// Reset sequence position & KV/DSpark/Engram history for a new request without reloading weights.
ds_status_t ds_engine_reset(ds_engine_t *engine);

// Run one adaptive DSpark + 4-gram speculative verify step at sequence position `pos` for
// `last_token_id`, returning 1..6 bit-exact accepted greedy tokens in `out_tokens`.
ds_status_t ds_engine_spec_step(ds_engine_t *engine, int32_t last_token_id, uint32_t pos,
                                float conf_thresh, int32_t *out_tokens, size_t max_out_tokens,
                                size_t *out_num_accepted);

// Query runtime telemetry (any output pointer may be NULL).
ds_status_t ds_engine_get_stats(const ds_engine_t *engine, double *out_last_prefill_tps,
                                double *out_last_decode_tps, uint32_t *out_aiclk_mhz);

// Snapshot current 4-chip KV state + token prefix + pos into host-RAM slot [0..max_kv_slots-1].
// Returns 0 on success, negative on error.
int ds_engine_kv_save_slot(DsEngine *eng, int slot_id,
                           const int32_t *tokens, int n_tokens);

// Restore 4-chip KV state + pos from host-RAM slot.
// Returns restored token count (>= 0) on success, negative if slot empty/invalid.
int ds_engine_kv_load_slot(DsEngine *eng, int slot_id);

// Clear/free a host-RAM KV slot (or all slots if slot_id < 0).
int ds_engine_kv_clear_slot(DsEngine *eng, int slot_id);

// Prefix-cached prefill: compares tokens[0..n_tokens-1] against slot_id's stored prefix.
// If the stored prefix is an exact prefix of tokens (with n_cached < n_tokens, or == n_tokens
// keeping at least 1 token to produce next-token logits), restores KV from slot_id and only
// prefills the uncached suffix! Optionally saves the updated prefix back to slot_id when
// save_after != 0. Writes matched prefix length to *out_cached_tokens (if non-NULL).
// Returns next greedy token ID (>= 0) or negative on error.
int ds_engine_prefill_cached(DsEngine *eng, int slot_id,
                             const int32_t *tokens, int n_tokens,
                             int save_after, int *out_cached_tokens,
                             DsStepStats *out_stats);

void ds_engine_destroy(ds_engine_t *engine);

#ifdef __cplusplus
} // extern "C"
#endif

#endif /* DS_C_API_H */
