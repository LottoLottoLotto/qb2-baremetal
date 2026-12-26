// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stable C ABI for serving the bare-metal DeepSeek-V4.1-Flash engine from Python (ctypes) or C.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ds_engine ds_engine_t;

typedef enum ds_status {
    DS_OK = 0,
    DS_ERR_INVALID_ARG = -1,
    DS_ERR_IO = -2,
    DS_ERR_FORMAT = -3,
    DS_ERR_OOM = -4,
    DS_ERR_DEVICE = -5,
    DS_ERR_NOT_IMPLEMENTED = -6,
} ds_status_t;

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
    uint8_t reserved;
} ds_engine_config_t;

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

void ds_engine_destroy(ds_engine_t *engine);

#ifdef __cplusplus
} // extern "C"
#endif
