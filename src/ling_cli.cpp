// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Bare-metal CLI runner & benchmark for inclusionAI/Ling-3.3-flash + DSpark on Blackhole QB2.
#include "ling_engine.h"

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
    cfg.pinned_expert_slots = 0u; // auto-fit 50% static-pinned + 50% pre-warmed adaptive LRU (~26 GiB/chip)
    cfg.lru_expert_slots = 0u;
    cfg.use_sim = 0u;
    cfg.enable_dspark = 1u;
    cfg.max_kv_slots = 8;

    int gen_tokens = 16;
    bool use_spec = false;
    float conf_thresh = 0.5f;
    std::vector<int32_t> prompt_ids{1, 100, 200, 300};

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--packed-dir" && i + 1 < argc) cfg.packed_dir = argv[++i];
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
        else if (a == "--prompt-ids" && i + 1 < argc) {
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

    const auto t_pf0 = std::chrono::steady_clock::now();
    int32_t cur = eng.prefill(prompt_ids.data(), prompt_ids.size());
    const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
    std::printf("[ling-run] Prefill %zu tok in %.2f ms (%.2f tok/s) -> first_tok=%d\n",
                prompt_ids.size(), pf_ms, double(prompt_ids.size()) * 1000.0 / pf_ms, cur);

    std::vector<int32_t> out_ids{cur};
    uint32_t pos = uint32_t(prompt_ids.size());
    const auto t_dec0 = std::chrono::steady_clock::now();
    while (int(out_ids.size()) < gen_tokens) {
        if (use_spec && eng.has_dspark()) {
            int32_t acc[6]{};
            size_t n_acc = 0u;
            eng.spec_step(cur, pos, conf_thresh, acc, 6u, &n_acc);
            for (size_t k = 0u; k < n_acc && int(out_ids.size()) < gen_tokens; ++k) {
                out_ids.push_back(acc[k]);
                cur = acc[k];
            }
            pos += uint32_t(n_acc);
        } else {
            cur = eng.decode_step(cur, pos++);
            out_ids.push_back(cur);
        }
    }
    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
    const int gen_n = int(out_ids.size()) - 1;
    std::printf("[ling-run] Decode %d tok (%s) in %.2f ms (%.2f tok/s) | exp_hits=%llu exp_misses=%llu (upload=%.1f ms)\n",
                gen_n, (use_spec && eng.has_dspark()) ? "dspark-spec" : "greedy", dec_ms,
                (dec_ms > 0.0) ? (double(gen_n) * 1000.0 / dec_ms) : 0.0,
                static_cast<unsigned long long>(eng.expert_stats().hits),
                static_cast<unsigned long long>(eng.expert_stats().misses),
                eng.expert_stats().upload_ms);
    std::printf("[ling-run] Generated IDs:");
    for (int32_t id : out_ids) std::printf(" %d", id);
    std::printf("\n");
    return 0;
}
