// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Bare-metal CLI runner, interactive chat, & LocalMaxxing Speed Matrix benchmark
// for inclusionAI/Ling-3.3-flash + DSpark on Blackhole QB2.
#include "ling_engine.h"
#include "ling_tokenizer.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    ling_engine_config_t cfg{};
    cfg.packed_dir = "/home/ttuser/work/models/Ling-3.3-flash-packed";
    cfg.sim_path = "/home/ttuser/work/bfp4-quant/kernel/sim/libttsim.so";
    cfg.num_chips = 4u;
    cfg.max_context = 8192u;
    cfg.pinned_expert_slots = 0u; // auto-fit (~85% pinned + ~15% pre-warmed adaptive LRU on 4-chip silicon)
    cfg.lru_expert_slots = 0u;
    cfg.use_sim = 0u;
    cfg.enable_dspark = 1u;
    cfg.max_kv_slots = 8;

    int gen_tokens = 16;
    bool use_spec = false;
    float conf_thresh = 0.35f;
    bool enable_thinking = true;
    bool stream_out = false;
    bool bench_matrix = false;
    std::string prompt_text;
    std::string chat_user;
    std::string chat_system;
    std::string tokenizer_path;
    std::vector<int32_t> prompt_ids{1, 100, 200, 300};
    std::vector<uint32_t> matrix_lens{32u, 128u, 512u};

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--packed-dir" && i + 1 < argc) cfg.packed_dir = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc) tokenizer_path = argv[++i];
        else if (a == "--sim") { cfg.use_sim = 1u; cfg.num_chips = 1u; }
        else if (a == "--sim-path" && i + 1 < argc) { cfg.use_sim = 1u; cfg.num_chips = 1u; cfg.sim_path = argv[++i]; }
        else if (a == "--chips" && i + 1 < argc) cfg.num_chips = uint32_t(std::atoi(argv[++i]));
        else if (a == "--max-ctx" && i + 1 < argc) cfg.max_context = uint32_t(std::atoi(argv[++i]));
        else if (a == "--pinned" && i + 1 < argc) cfg.pinned_expert_slots = uint32_t(std::atoi(argv[++i]));
        else if (a == "--lru" && i + 1 < argc) cfg.lru_expert_slots = uint32_t(std::atoi(argv[++i]));
        else if (a == "--no-dspark") cfg.enable_dspark = 0u;
        else if (a == "--spec") use_spec = true;
        else if (a == "--conf" && i + 1 < argc) conf_thresh = float(std::atof(argv[++i]));
        else if (a == "--gen" && i + 1 < argc) gen_tokens = std::atoi(argv[++i]);
        else if (a == "--prompt" && i + 1 < argc) prompt_text = argv[++i];
        else if (a == "--chat" && i + 1 < argc) chat_user = argv[++i];
        else if (a == "--system" && i + 1 < argc) chat_system = argv[++i];
        else if (a == "--no-think") enable_thinking = false;
        else if (a == "--stream") stream_out = true;
        else if (a == "--bench-matrix") bench_matrix = true;
        else if (a == "--matrix-lens" && i + 1 < argc) {
            matrix_lens.clear();
            const char *s = argv[++i];
            while (*s) {
                char *end = nullptr;
                const long v = std::strtol(s, &end, 10);
                if (end == s) break;
                if (v > 0) matrix_lens.push_back(uint32_t(v));
                s = (*end == ',') ? (end + 1) : end;
            }
        } else if (a == "--prompt-ids" && i + 1 < argc) {
            prompt_ids.clear();
            const char *s = argv[++i];
            while (*s) {
                char *end = nullptr;
                const long v = std::strtol(s, &end, 10);
                if (end == s) break;
                prompt_ids.push_back(int32_t(v));
                s = (*end == ',') ? (end + 1) : end;
            }
        }
    }

    ling::LingTokenizer tok;
    bool has_tok = false;
    const bool want_text = !prompt_text.empty() || !chat_user.empty() || stream_out;
    if (want_text) {
        if (tokenizer_path.empty()) tokenizer_path = std::string(cfg.packed_dir) + "/tokenizer.json";
        std::string terr;
        has_tok = tok.load(tokenizer_path, &terr);
        if (!has_tok && (!prompt_text.empty() || !chat_user.empty())) {
            std::fprintf(stderr, "[ling-run] tokenizer load failed (%s): %s\n", tokenizer_path.c_str(), terr.c_str());
            return 1;
        }
    }

    ling::LingEngine eng;
    std::string err;
    const auto t_load0 = std::chrono::steady_clock::now();
    if (!eng.init(cfg, &err)) {
        std::fprintf(stderr, "[ling-run] init failed: %s\n", err.c_str());
        return 1;
    }
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    std::printf("[ling-run] Loaded %uL Ling-3.3-flash (vocab=%u, chips=%u, aiclk=%u MHz, dspark=%d, pinned=%u, lru=%u) in %.2f s\n",
                eng.num_layers(), eng.vocab_size(), eng.num_chips(), eng.aiclk_mhz(), eng.has_dspark() ? 1 : 0,
                eng.expert_stats().pinned_count, eng.expert_stats().lru_capacity, load_s);

    // Automated LocalMaxxing Speed Matrix Mode: prompt lengths x Greedy vs DSpark Speculative + Prefix Cache TTFT
    if (bench_matrix) {
        const int n_gen = std::max(8, gen_tokens);
        std::printf("\n| Prompt Len | Prefill (ms) | Prefill TPS | Prefix-Hit TTFT (ms) | Greedy Dec TPS | DSpark Spec TPS | Mean Acc | Greedy==Spec | Exp Hit%% |\n");
        std::printf("|---:|---:|---:|---:|---:|---:|---:|:---:|---:|\n");
        for (const uint32_t plen : matrix_lens) {
            if (plen + uint32_t(n_gen) + 8u >= cfg.max_context) continue;
            std::vector<int32_t> pids(plen);
            for (uint32_t i = 0u; i < plen; ++i) pids[i] = int32_t(100u + (i * 131u) % (eng.vocab_size() - 200u));

            // 1. Cold prefill + Greedy decode
            eng.reset();
            const uint64_t h0 = eng.expert_stats().hits, m0 = eng.expert_stats().misses;
            const auto tpf0 = std::chrono::steady_clock::now();
            int32_t gcur = eng.prefill(pids.data(), pids.size());
            const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tpf0).count();
            const double pf_tps = (pf_ms > 0.0) ? (double(plen) * 1000.0 / pf_ms) : 0.0;

            // Save prefix of plen-1 tokens to slot 0 for warm prefix-hit TTFT check
            eng.reset();
            int c0 = 0;
            ling_step_stats_t st_save{};
            eng.prefill_cached(0, pids.data(), int(plen - 1u), 1, &c0, &st_save);
            eng.reset();
            int c1 = 0;
            ling_step_stats_t st_hit{};
            const auto thit0 = std::chrono::steady_clock::now();
            const int hit_tok = eng.prefill_cached(0, pids.data(), int(plen), 0, &c1, &st_hit);
            const double hit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - thit0).count();

            // Greedy decode n_gen tokens starting from pos=plen
            std::vector<int32_t> g_ids{int32_t(hit_tok)};
            gcur = int32_t(hit_tok);
            uint32_t pos = plen;
            const auto tg0 = std::chrono::steady_clock::now();
            while (int(g_ids.size()) < n_gen) {
                gcur = eng.decode_step(gcur, pos++);
                g_ids.push_back(gcur);
            }
            const double g_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
            const double g_tps = (g_ms > 0.0) ? (double(g_ids.size() - 1u) * 1000.0 / g_ms) : 0.0;

            // 2. DSpark Speculative Decode on the exact same prompt (restoring slot 0 prefix!)
            double s_tps = 0.0, mean_acc = 1.0;
            bool exact = true;
            if (eng.has_dspark()) {
                eng.reset();
                int c2 = 0;
                ling_step_stats_t st_hit2{};
                int32_t scur = int32_t(eng.prefill_cached(0, pids.data(), int(plen), 0, &c2, &st_hit2));
                std::vector<int32_t> s_ids{scur};
                uint32_t spos = plen;
                size_t steps = 0u, tot_acc = 0u;
                const auto ts0 = std::chrono::steady_clock::now();
                while (int(s_ids.size()) < n_gen) {
                    int32_t acc[6]{};
                    size_t na = 0u;
                    eng.spec_step(scur, spos, conf_thresh, acc, 6u, &na);
                    ++steps;
                    tot_acc += na;
                    for (size_t k = 0u; k < na && int(s_ids.size()) < n_gen; ++k) {
                        s_ids.push_back(acc[k]);
                        scur = acc[k];
                    }
                    spos += uint32_t(na);
                }
                const double s_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                s_tps = (s_ms > 0.0) ? (double(s_ids.size() - 1u) * 1000.0 / s_ms) : 0.0;
                mean_acc = (steps > 0u) ? (double(tot_acc) / double(steps)) : 1.0;
                exact = (s_ids == g_ids);
            }

            const uint64_t dh = eng.expert_stats().hits - h0;
            const uint64_t dm = eng.expert_stats().misses - m0;
            const double hit_pct = (dh + dm > 0u) ? (100.0 * double(dh) / double(dh + dm)) : 100.0;
            std::printf("| %u | %.1f | %.2f | %.1f | %.2f | %.2f | %.2fx | %s | %.1f%% |\n",
                        plen, pf_ms, pf_tps, hit_ms, g_tps, s_tps, mean_acc, exact ? "PASS" : "DIFF", hit_pct);
            std::fflush(stdout);
        }
        return 0;
    }

    if (!chat_user.empty()) {
        std::vector<ling::LingChatMessage> msgs;
        if (!chat_system.empty()) msgs.push_back({"system", chat_system, ""});
        msgs.push_back({"user", chat_user, ""});
        prompt_text = ling::format_bailing_v3_chat(msgs, enable_thinking, true);
    }
    if (!prompt_text.empty() && has_tok) {
        prompt_ids = tok.encode(prompt_text);
        if (prompt_ids.empty()) prompt_ids.push_back(tok.bos_id());
    }

    const auto t_pf0 = std::chrono::steady_clock::now();
    int32_t cur = eng.prefill(prompt_ids.data(), prompt_ids.size());
    const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
    std::printf("[ling-run] Prefill %zu tok in %.2f ms (%.2f tok/s) -> first_tok=%d\n",
                prompt_ids.size(), pf_ms, (pf_ms > 0.0) ? (double(prompt_ids.size()) * 1000.0 / pf_ms) : 0.0, cur);

    std::vector<int32_t> out_ids{cur};
    if (stream_out && has_tok && !tok.is_eos(cur)) {
        const std::string p = tok.decode_piece(cur, false);
        std::fwrite(p.data(), 1u, p.size(), stdout);
        std::fflush(stdout);
    }

    uint32_t pos = uint32_t(prompt_ids.size());
    size_t spec_steps = 0u, spec_acc_total = 0u;
    const auto t_dec0 = std::chrono::steady_clock::now();
    while (int(out_ids.size()) < gen_tokens) {
        if (has_tok && tok.is_eos(cur)) break;
        if (use_spec && eng.has_dspark()) {
            int32_t acc[6]{};
            size_t n_acc = 0u;
            eng.spec_step(cur, pos, conf_thresh, acc, 6u, &n_acc);
            ++spec_steps;
            spec_acc_total += n_acc;
            bool hit_eos = false;
            for (size_t k = 0u; k < n_acc && int(out_ids.size()) < gen_tokens; ++k) {
                out_ids.push_back(acc[k]);
                cur = acc[k];
                if (has_tok && tok.is_eos(cur)) {
                    hit_eos = true;
                    break;
                }
                if (stream_out && has_tok) {
                    const std::string p = tok.decode_piece(cur, false);
                    std::fwrite(p.data(), 1u, p.size(), stdout);
                    std::fflush(stdout);
                }
            }
            pos += uint32_t(n_acc);
            if (hit_eos) break;
        } else {
            cur = eng.decode_step(cur, pos++);
            out_ids.push_back(cur);
            if (has_tok && tok.is_eos(cur)) break;
            if (stream_out && has_tok) {
                const std::string p = tok.decode_piece(cur, false);
                std::fwrite(p.data(), 1u, p.size(), stdout);
                std::fflush(stdout);
            }
        }
    }
    if (stream_out) std::printf("\n");
    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
    const int gen_n = int(out_ids.size()) - 1;
    std::printf("[ling-run] Decode %d tok (%s", gen_n, (use_spec && eng.has_dspark()) ? "dspark-spec" : "greedy");
    if (spec_steps > 0u) {
        std::printf(", mean_acc=%.2fx", double(spec_acc_total) / double(spec_steps));
    }
    std::printf(") in %.2f ms (%.2f tok/s) | exp_hits=%llu exp_misses=%llu (upload=%.1f ms)\n",
                dec_ms, (dec_ms > 0.0 && gen_n > 0) ? (double(gen_n) * 1000.0 / dec_ms) : 0.0,
                static_cast<unsigned long long>(eng.expert_stats().hits),
                static_cast<unsigned long long>(eng.expert_stats().misses),
                eng.expert_stats().upload_ms);
    if (has_tok && !stream_out) {
        const std::string txt = tok.decode(out_ids.data(), out_ids.size(), false);
        std::printf("[ling-run] Generated Text:\n%s\n", txt.c_str());
    }
    std::printf("[ling-run] Generated IDs:");
    for (int32_t id : out_ids) std::printf(" %d", id);
    std::printf("\n");
    return 0;
}
