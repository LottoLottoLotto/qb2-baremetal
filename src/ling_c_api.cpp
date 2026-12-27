// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ling_c_api.h"
#include "ling_engine.h"

#include <cstdio>
#include <exception>
#include <memory>
#include <string>

struct ling_engine {
    std::unique_ptr<ling::LingEngine> impl;
};

extern "C" {

const char *ling_status_str(ling_status_t status) {
    switch (status) {
    case LING_OK: return "LING_OK";
    case LING_ERR_INVALID_ARG: return "LING_ERR_INVALID_ARG";
    case LING_ERR_IO: return "LING_ERR_IO";
    case LING_ERR_FORMAT: return "LING_ERR_FORMAT";
    case LING_ERR_OOM: return "LING_ERR_OOM";
    case LING_ERR_DEVICE: return "LING_ERR_DEVICE";
    }
    return "LING_ERR_UNKNOWN";
}

ling_status_t ling_engine_create(const ling_engine_config_t *cfg, ling_engine_t **out_engine) {
    if (!cfg || !out_engine) return LING_ERR_INVALID_ARG;
    *out_engine = nullptr;
    try {
        auto h = std::make_unique<ling_engine>();
        h->impl = std::make_unique<ling::LingEngine>();
        std::string err;
        if (!h->impl->init(*cfg, &err)) {
            std::fprintf(stderr, "[libling_regen] init failed: %s\n", err.c_str());
            return LING_ERR_DEVICE;
        }
        *out_engine = h.release();
        return LING_OK;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "[libling_regen] exception: %s\n", ex.what());
        return LING_ERR_DEVICE;
    }
}

ling_status_t ling_engine_prefill(ling_engine_t *engine, const int32_t *token_ids, size_t num_tokens,
                                  float *out_logits, size_t logits_cap) {
    if (!engine || !engine->impl || !token_ids || num_tokens == 0u) return LING_ERR_INVALID_ARG;
    try {
        (void)engine->impl->prefill(token_ids, num_tokens, out_logits, logits_cap, 0u);
        return LING_OK;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "[libling_regen] prefill error: %s\n", ex.what());
        return LING_ERR_DEVICE;
    }
}

ling_status_t ling_engine_decode_step(ling_engine_t *engine, int32_t token_id, uint32_t pos,
                                      float *out_logits, size_t logits_cap) {
    if (!engine || !engine->impl) return LING_ERR_INVALID_ARG;
    try {
        (void)engine->impl->decode_step(token_id, pos, out_logits, logits_cap);
        return LING_OK;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "[libling_regen] decode error: %s\n", ex.what());
        return LING_ERR_DEVICE;
    }
}

ling_status_t ling_engine_spec_step(ling_engine_t *engine, int32_t last_token_id, uint32_t pos,
                                    float conf_thresh, int32_t *out_tokens, size_t max_out_tokens,
                                    size_t *out_num_accepted) {
    if (!engine || !engine->impl || !out_tokens || max_out_tokens == 0u || !out_num_accepted) {
        return LING_ERR_INVALID_ARG;
    }
    try {
        return engine->impl->spec_step(last_token_id, pos, conf_thresh, out_tokens, max_out_tokens, out_num_accepted)
                   ? LING_OK
                   : LING_ERR_DEVICE;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "[libling_regen] spec_step error: %s\n", ex.what());
        return LING_ERR_DEVICE;
    }
}

ling_status_t ling_engine_reset(ling_engine_t *engine) {
    if (!engine || !engine->impl) return LING_ERR_INVALID_ARG;
    try {
        engine->impl->reset();
        return LING_OK;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "[libling_regen] reset error: %s\n", ex.what());
        return LING_ERR_DEVICE;
    }
}

ling_status_t ling_engine_get_stats(const ling_engine_t *engine, double *out_last_prefill_tps,
                                    double *out_last_decode_tps, uint32_t *out_aiclk_mhz,
                                    uint64_t *out_expert_hits, uint64_t *out_expert_misses) {
    if (!engine || !engine->impl) return LING_ERR_INVALID_ARG;
    if (out_last_prefill_tps) *out_last_prefill_tps = engine->impl->last_prefill_tps();
    if (out_last_decode_tps) *out_last_decode_tps = engine->impl->last_decode_tps();
    if (out_aiclk_mhz) *out_aiclk_mhz = engine->impl->aiclk_mhz();
    if (out_expert_hits) *out_expert_hits = engine->impl->expert_stats().hits;
    if (out_expert_misses) *out_expert_misses = engine->impl->expert_stats().misses;
    return LING_OK;
}

int ling_engine_kv_save_slot(ling_engine_t *engine, int slot_id, const int32_t *tokens, int n_tokens) {
    if (!engine || !engine->impl) return -1;
    try {
        return engine->impl->kv_save_slot(slot_id, tokens, n_tokens);
    } catch (...) {
        return -5;
    }
}

int ling_engine_kv_load_slot(ling_engine_t *engine, int slot_id) {
    if (!engine || !engine->impl) return -1;
    try {
        return engine->impl->kv_load_slot(slot_id);
    } catch (...) {
        return -5;
    }
}

int ling_engine_kv_clear_slot(ling_engine_t *engine, int slot_id) {
    if (!engine || !engine->impl) return -1;
    return engine->impl->kv_clear_slot(slot_id);
}

int ling_engine_prefill_cached(ling_engine_t *engine, int slot_id, const int32_t *tokens, int n_tokens,
                               int save_after, int *out_cached_tokens, ling_step_stats_t *out_stats) {
    if (!engine || !engine->impl) return -1;
    try {
        return engine->impl->prefill_cached(slot_id, tokens, n_tokens, save_after, out_cached_tokens, out_stats);
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "[libling_regen] prefill_cached error: %s\n", ex.what());
        return -5;
    }
}

void ling_engine_destroy(ling_engine_t *engine) {
    delete engine;
}

} // extern "C"
