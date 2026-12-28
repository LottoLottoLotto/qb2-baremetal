// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ling_c_api.h"
#include "ling_engine.h"
#include "ling_tokenizer.h"

#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

struct ling_engine {
    std::unique_ptr<ling::LingEngine> impl;
};

struct ling_tokenizer {
    std::unique_ptr<ling::LingTokenizer> impl;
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

ling_status_t ling_tokenizer_create(const char *tokenizer_json_path, ling_tokenizer_t **out_tok) {
    if (!tokenizer_json_path || !out_tok) return LING_ERR_INVALID_ARG;
    *out_tok = nullptr;
    try {
        auto h = std::make_unique<ling_tokenizer>();
        h->impl = std::make_unique<ling::LingTokenizer>();
        std::string err;
        if (!h->impl->load(tokenizer_json_path, &err)) {
            std::fprintf(stderr, "[libling_regen] tokenizer load failed: %s\n", err.c_str());
            return LING_ERR_IO;
        }
        *out_tok = h.release();
        return LING_OK;
    } catch (...) {
        return LING_ERR_FORMAT;
    }
}

void ling_tokenizer_destroy(ling_tokenizer_t *tok) { delete tok; }

int ling_tokenizer_encode(const ling_tokenizer_t *tok, const char *text, size_t text_len,
                          int32_t *out_ids, size_t ids_cap) {
    if (!tok || !tok->impl || (!text && text_len > 0u)) return -1;
    try {
        const auto ids = tok->impl->encode(std::string_view(text ? text : "", text_len));
        if (out_ids && ids_cap > 0u) {
            const size_t n = std::min(ids.size(), ids_cap);
            std::memcpy(out_ids, ids.data(), n * sizeof(int32_t));
        }
        return int(ids.size());
    } catch (...) {
        return -1;
    }
}

int ling_tokenizer_decode(const ling_tokenizer_t *tok, const int32_t *ids, size_t num_ids,
                          int skip_special, char *out_buf, size_t buf_cap) {
    if (!tok || !tok->impl || (!ids && num_ids > 0u)) return -1;
    try {
        const std::string s = tok->impl->decode(ids, num_ids, skip_special != 0);
        if (out_buf && buf_cap > 0u) {
            const size_t n = std::min(s.size(), buf_cap - 1u);
            std::memcpy(out_buf, s.data(), n);
            out_buf[n] = '\0';
        }
        return int(s.size());
    } catch (...) {
        return -1;
    }
}

int ling_tokenizer_is_eos(const ling_tokenizer_t *tok, int32_t token_id) {
    if (!tok || !tok->impl) return 0;
    return tok->impl->is_eos(token_id) ? 1 : 0;
}

int ling_format_chat_prompt(const char *system_prompt, const char *user_prompt,
                            int enable_thinking, char *out_buf, size_t buf_cap) {
    if (!user_prompt) return -1;
    std::vector<ling::LingChatMessage> msgs;
    if (system_prompt && system_prompt[0]) msgs.push_back({"system", system_prompt, ""});
    msgs.push_back({"user", user_prompt, ""});
    const std::string formatted = ling::format_bailing_v3_chat(msgs, enable_thinking != 0, true);
    if (out_buf && buf_cap > 0u) {
        const size_t n = std::min(formatted.size(), buf_cap - 1u);
        std::memcpy(out_buf, formatted.data(), n);
        out_buf[n] = '\0';
    }
    return int(formatted.size());
}

} // extern "C"
