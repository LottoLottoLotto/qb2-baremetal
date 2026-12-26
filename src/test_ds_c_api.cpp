// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stage-6B: Smoke & libttsim.so lifecycle test for `_out/libds_regen.so` C11 ABI.

#include "ds_c_api.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char *expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

void test_status_and_invalid_args() {
    CHECK(std::strcmp(ds_status_str(DS_OK), "DS_OK") == 0);
    CHECK(std::strcmp(ds_status_str(DS_ERR_INVALID_ARG), "DS_ERR_INVALID_ARG") == 0);
    CHECK(std::strcmp(ds_status_str(DS_ERR_IO), "DS_ERR_IO") == 0);
    CHECK(std::strcmp(ds_status_str(DS_ERR_FORMAT), "DS_ERR_FORMAT") == 0);
    CHECK(std::strcmp(ds_status_str(DS_ERR_OOM), "DS_ERR_OOM") == 0);
    CHECK(std::strcmp(ds_status_str(DS_ERR_DEVICE), "DS_ERR_DEVICE") == 0);
    CHECK(std::strcmp(ds_status_str(DS_ERR_NOT_IMPLEMENTED), "DS_ERR_NOT_IMPLEMENTED") == 0);
    CHECK(std::strcmp(ds_status_str(static_cast<ds_status_t>(-7)), "DS_ERR_UNKNOWN") == 0);

    ds_engine_t *eng = reinterpret_cast<ds_engine_t *>(0x1);
    ds_engine_config_t cfg{};

    CHECK(ds_engine_create(nullptr, &eng) == DS_ERR_INVALID_ARG);
    CHECK(ds_engine_create(&cfg, nullptr) == DS_ERR_INVALID_ARG);

    // use_sim=1 without sim_path
    cfg.use_sim = 1u;
    cfg.sim_path = nullptr;
    CHECK(ds_engine_create(&cfg, &eng) == DS_ERR_INVALID_ARG);
    CHECK(eng == nullptr);

    // use_sim=0 without checkpoint_dir
    cfg.use_sim = 0u;
    cfg.checkpoint_dir = nullptr;
    CHECK(ds_engine_create(&cfg, &eng) == DS_ERR_INVALID_ARG);
    CHECK(eng == nullptr);

    // Null engine checks
    CHECK(ds_engine_reset(nullptr) == DS_ERR_INVALID_ARG);

    int32_t tok = 0;
    float logits[4]{};
    CHECK(ds_engine_prefill(nullptr, &tok, 1u, logits, 4u) == DS_ERR_INVALID_ARG);
    CHECK(ds_engine_decode_step(nullptr, 0, 0u, logits, 4u) == DS_ERR_INVALID_ARG);

    int32_t out_toks[6]{};
    size_t n_acc = 0u;
    CHECK(ds_engine_spec_step(nullptr, 0, 0u, 0.5f, out_toks, 6u, &n_acc) == DS_ERR_INVALID_ARG);

    double pf_tps = 0.0, dec_tps = 0.0;
    uint32_t aiclk = 0u;
    CHECK(ds_engine_get_stats(nullptr, &pf_tps, &dec_tps, &aiclk) == DS_ERR_INVALID_ARG);

    // Stage-14C: Null engine checks for Host-RAM KV prefix cache API
    int cached_tok = 0;
    DsStepStats stats{};
    CHECK(ds_engine_kv_save_slot(nullptr, 0, &tok, 1) == DS_ERR_INVALID_ARG);
    CHECK(ds_engine_kv_load_slot(nullptr, 0) == DS_ERR_INVALID_ARG);
    CHECK(ds_engine_kv_clear_slot(nullptr, 0) == DS_ERR_INVALID_ARG);
    CHECK(ds_engine_prefill_cached(nullptr, 0, &tok, 1, 0, &cached_tok, &stats) == DS_ERR_INVALID_ARG);

    // Null destroy is a safe no-op
    ds_engine_destroy(nullptr);
    std::printf("[PASS] ds_status_str & invalid-arg error handling\n");
}

void test_sim_lifecycle(const char *sim_path) {
    std::printf("[test-ds-c-api] Running libttsim.so lifecycle test (%s)...\n", sim_path);
    ds_engine_config_t cfg{};
    cfg.sim_path = sim_path;
    cfg.num_chips = 1u;
    cfg.max_context = 8192u;
    cfg.use_sim = 1u;
    cfg.enable_engram = 0u;
    cfg.enable_dspark = 1u;

    ds_engine_t *eng = nullptr;
    ds_status_t st = ds_engine_create(&cfg, &eng);
    CHECK(st == DS_OK);
    CHECK(eng != nullptr);
    if (st != DS_OK || !eng) return;

    // Invalid token / arg checks on a live engine
    CHECK(ds_engine_prefill(eng, nullptr, 1u, nullptr, 0u) == DS_ERR_INVALID_ARG);
    const int32_t bad_tok = -1;
    CHECK(ds_engine_prefill(eng, &bad_tok, 1u, nullptr, 0u) == DS_ERR_INVALID_ARG);
    CHECK(ds_engine_decode_step(eng, -1, 0u, nullptr, 0u) == DS_ERR_INVALID_ARG);
    size_t n_acc = 0u;
    int32_t out_toks[6]{};
    CHECK(ds_engine_spec_step(eng, 0, 0u, 0.5f, out_toks, 0u, &n_acc) == DS_ERR_INVALID_ARG);
    CHECK(ds_engine_spec_step(eng, 0, 0u, 0.5f, out_toks, 6u, nullptr) == DS_ERR_INVALID_ARG);

    // Reset before prefill
    CHECK(ds_engine_reset(eng) == DS_OK);

    // Stage-8: Batched Prefill-32 (10 tokens => row_groups=2, flags=1u with LM head)
    const int32_t prompt10[10] = {0, 128803, 3085, 344, 270, 6102, 12, 99, 405, 777};
    st = ds_engine_prefill(eng, prompt10, 10u, nullptr, 0u);
    CHECK(st == DS_OK);

    // Reset + 11-token prefill with logits readback (10-token PF32 row_groups=2 + B=1 final token logits)
    CHECK(ds_engine_reset(eng) == DS_OK);
    const int32_t prompt11[11] = {0, 128803, 3085, 344, 270, 6102, 12, 99, 405, 777, 1024};
    std::vector<float> logits(64u, 0.0f);
    st = ds_engine_prefill(eng, prompt11, 11u, logits.data(), logits.size());
    CHECK(st == DS_OK);
    for (float v : logits) {
        CHECK(!std::isnan(v));
    }

    // Single B=1 decode step
    st = ds_engine_decode_step(eng, 270, 11u, logits.data(), logits.size());
    CHECK(st == DS_OK);

    // Speculative DSpark + multi-row verify step
    st = ds_engine_spec_step(eng, 6102, 12u, 0.5f, out_toks, 6u, &n_acc);
    CHECK(st == DS_OK);
    CHECK(n_acc >= 1u && n_acc <= 6u);

    // Telemetry stats check
    double pf_tps = 0.0, dec_tps = 0.0;
    uint32_t aiclk = 999u;
    st = ds_engine_get_stats(eng, &pf_tps, &dec_tps, &aiclk);
    CHECK(st == DS_OK);
    CHECK(pf_tps > 0.0);
    CHECK(dec_tps > 0.0);
    CHECK(aiclk == 0u);

    // Reset for next request
    CHECK(ds_engine_reset(eng) == DS_OK);

    // Stage-14C: Host-RAM KV Prefix Cache (FastSlotBuf) bit-exact round-trip test
    {
        const int32_t prompt16[16] = {0,   128803, 3085, 344,  270, 6102, 12,  99,
                                      405, 777,    1024, 2048, 55,  88,   123, 456};
        const int32_t prompt_clobber[12] = {999, 888, 777, 666, 555, 444, 333, 222, 111, 50, 40, 30};

        // 1. Continuous reference (16 tokens on empty slot 1)
        int cached_ref = -1;
        DsStepStats stats_ref{};
        const int ref_tok = ds_engine_prefill_cached(eng, 1, prompt16, 16, 0, &cached_ref, &stats_ref);
        CHECK(ref_tok >= 0);
        CHECK(cached_ref == 0);
        CHECK(stats_ref.cached_tokens == 0);
        CHECK(stats_ref.computed_tokens == 16);

        std::vector<float> ref_logits(64u, 0.0f);
        CHECK(ds_engine_decode_step(eng, ref_tok, 16u, ref_logits.data(), ref_logits.size()) == DS_OK);
        float max_abs_ref = 0.0f;
        for (float v : ref_logits) {
            CHECK(!std::isnan(v));
            if (std::fabs(v) > max_abs_ref) max_abs_ref = std::fabs(v);
        }
        CHECK(max_abs_ref > 1.0e-4f);

        // 2. Prefill 12-token prefix A, save to slot 0, clobber DRAM with different prompt B
        CHECK(ds_engine_reset(eng) == DS_OK);
        CHECK(ds_engine_prefill(eng, prompt16, 12u, nullptr, 0u) == DS_OK);
        CHECK(ds_engine_kv_save_slot(eng, 0, prompt16, 12) == DS_OK);

        CHECK(ds_engine_reset(eng) == DS_OK);
        CHECK(ds_engine_prefill(eng, prompt_clobber, 12u, nullptr, 0u) == DS_OK);

        // 3. Reset & call ds_engine_prefill_cached(slot 0, full 16 tokens, save_after=1)
        CHECK(ds_engine_reset(eng) == DS_OK);
        int cached_hit = -1;
        DsStepStats stats_hit{};
        const int hit_tok = ds_engine_prefill_cached(eng, 0, prompt16, 16, 1, &cached_hit, &stats_hit);
        CHECK(hit_tok == ref_tok);
        CHECK(cached_hit == 12);
        CHECK(stats_hit.cached_tokens == 12);
        CHECK(stats_hit.computed_tokens == 4);

        std::vector<float> hit_logits(64u, 0.0f);
        CHECK(ds_engine_decode_step(eng, hit_tok, 16u, hit_logits.data(), hit_logits.size()) == DS_OK);
        CHECK(std::memcmp(ref_logits.data(), hit_logits.data(), ref_logits.size() * sizeof(float)) == 0);

        // 4. Exact-length cache hit (all 16 tokens saved in slot 0 -> reuses 15, computes 1)
        CHECK(ds_engine_reset(eng) == DS_OK);
        CHECK(ds_engine_prefill(eng, prompt_clobber, 12u, nullptr, 0u) == DS_OK);
        int cached_exact = -1;
        DsStepStats stats_exact{};
        const int exact_tok = ds_engine_prefill_cached(eng, 0, prompt16, 16, 0, &cached_exact, &stats_exact);
        CHECK(exact_tok == ref_tok);
        CHECK(cached_exact == 15);
        CHECK(stats_exact.computed_tokens == 1);

        // 5. Explicit load/clear & invalid slot checks
        CHECK(ds_engine_kv_load_slot(eng, 0) == 16);
        CHECK(ds_engine_kv_clear_slot(eng, 0) == DS_OK);
        CHECK(ds_engine_kv_load_slot(eng, 0) < 0);
        CHECK(ds_engine_kv_clear_slot(eng, -1) == DS_OK);
        CHECK(ds_engine_kv_save_slot(eng, 999, prompt16, 12) < 0);
        CHECK(ds_engine_kv_load_slot(eng, -1) < 0);

        std::printf("[PASS] Stage-14C Host-RAM KV Prefix Cache round-trip (cached=%d/16, exact_tok=%d, "
                    "max_logit=%.4f, 100%% bit-exact logits)\n",
                    cached_hit, hit_tok, double(max_abs_ref));
    }

    // Clean destroy
    CHECK(ds_engine_reset(eng) == DS_OK);
    ds_engine_destroy(eng);

    std::printf("[PASS] libttsim.so C API lifecycle (prefill=%.2f tok/s, spec_accepted=%zu, decode=%.2f tok/s)\n",
                pf_tps, n_acc, dec_tps);
}

void test_silicon_kv_cache() {
    std::printf("[test-ds-c-api] Running 4-chip silicon Host-RAM KV Prefix Cache + Warm Boot test...\n");
    ds_engine_config_t cfg{};
    cfg.checkpoint_dir = "/home/ttuser/work/models/DeepSeek-V4.1-Flash-1214";
    cfg.packed_experts_path = "/home/ttuser/work/scratch/deepseek_packed/experts.bin";
    cfg.expert_use_path = "/home/ttuser/work/nemochonk-ds-fast-int/ttmx/models/deepseek_v41/expert_use.npy";
    cfg.num_chips = 4u;
    cfg.max_context = 4096u;
    cfg.use_sim = 0u;
    cfg.enable_engram = 1u;
    cfg.enable_dspark = 1u;
    cfg.weight_cache_dir = nullptr; // default NVMe warm cache (~24 s)
    cfg.prefill_mode = DS_PREFILL_MODE_EXACT;
    cfg.max_kv_slots = 4;

    ds_engine_t *eng = nullptr;
    CHECK(ds_engine_create(&cfg, &eng) == DS_OK);
    CHECK(eng != nullptr);
    if (eng == nullptr) return;

    // Build a realistic 272-token prompt (256-token repeated "The capital of France is" prefix + 16-token suffix)
    const int n_prefix = 256;
    const int n_suffix = 16;
    const int n_total = n_prefix + n_suffix;
    static const int32_t kSeedToks[16] = {
        0, 671, 6102, 294, 8760, 344, 11111, 16, 671, 6102, 294, 8760, 344, 11111, 16, 294
    };
    std::vector<int32_t> prompt(static_cast<size_t>(n_total));
    prompt[0] = 0; // BOS
    for (int i = 1; i < n_total; ++i) {
        prompt[static_cast<size_t>(i)] = kSeedToks[i % 16];
    }

    // 1. Full continuous 272-token prefill (ground-truth reference) + 1 decode step for full 129280-logit PCC
    std::vector<float> ref_logits(129280u, 0.0f);
    CHECK(ds_engine_prefill(eng, prompt.data(), static_cast<size_t>(n_total),
                            ref_logits.data(), ref_logits.size()) == DS_OK);
    int ref_tok = 0;
    for (size_t i = 1; i < ref_logits.size(); ++i) {
        if (ref_logits[i] > ref_logits[static_cast<size_t>(ref_tok)]) ref_tok = static_cast<int>(i);
    }

    // 2. Reset, cold prefill of 256-token prefix + save to Host-RAM KV slot 0
    CHECK(ds_engine_reset(eng) == DS_OK);
    int cached0 = -1;
    DsStepStats st_cold{};
    int tok_prefix = ds_engine_prefill_cached(eng, 0, prompt.data(), n_prefix, 1, &cached0, &st_cold);
    CHECK(tok_prefix >= 0);
    CHECK(cached0 == 0);
    std::printf("[silicon-kv] Cold 256-tok prefix: tok=%d wall=%.2f ms (%.2f tok/s)\n",
                tok_prefix, st_cold.wall_ms, st_cold.tokens_per_sec);

    // 3. Reset & clobber chip DRAM KV with a completely different prompt
    CHECK(ds_engine_reset(eng) == DS_OK);
    int32_t clobber[8] = {0, 42, 43, 44, 45, 46, 47, 48};
    CHECK(ds_engine_prefill(eng, clobber, 8u, nullptr, 0u) == DS_OK);

    // 4. Warm prefill_cached with full 272-token prompt: should restore 256 tokens from Host-RAM KV slot 0
    //    and only compute the 16-token suffix!
    int cached1 = -1;
    DsStepStats st_warm{};
    int warm_tok = ds_engine_prefill_cached(eng, 0, prompt.data(), n_total, 0, &cached1, &st_warm);
    CHECK(cached1 == n_prefix);
    CHECK(st_warm.computed_tokens == n_suffix);

    // Also run 1 decode step on BOTH paths (at pos = n_total) to measure full 129,280-logit PCC!
    std::vector<float> warm_dec_logits(129280u, 0.0f);
    CHECK(ds_engine_decode_step(eng, warm_tok, static_cast<uint32_t>(n_total),
                                warm_dec_logits.data(), warm_dec_logits.size()) == DS_OK);

    CHECK(ds_engine_reset(eng) == DS_OK);
    CHECK(ds_engine_prefill(eng, prompt.data(), static_cast<size_t>(n_total), nullptr, 0u) == DS_OK);
    std::vector<float> ref_dec_logits(129280u, 0.0f);
    CHECK(ds_engine_decode_step(eng, warm_tok, static_cast<uint32_t>(n_total),
                                ref_dec_logits.data(), ref_dec_logits.size()) == DS_OK);

    double sum_x = 0.0, sum_y = 0.0, sum_xx = 0.0, sum_yy = 0.0, sum_xy = 0.0, max_diff = 0.0;
    for (size_t i = 0; i < ref_dec_logits.size(); ++i) {
        double a = ref_dec_logits[i], b = warm_dec_logits[i];
        sum_x += a; sum_y += b; sum_xx += a * a; sum_yy += b * b; sum_xy += a * b;
        double d = std::fabs(a - b);
        if (d > max_diff) max_diff = d;
    }
    double n = static_cast<double>(ref_dec_logits.size());
    double cov = sum_xy - (sum_x * sum_y) / n;
    double vx = sum_xx - (sum_x * sum_x) / n;
    double vy = sum_yy - (sum_y * sum_y) / n;
    double pcc = (vx > 0.0 && vy > 0.0) ? (cov / std::sqrt(vx * vy)) : 0.0;

    CHECK(warm_tok == ref_tok);
    CHECK(pcc >= 0.9999);
    double eff_tps = (st_warm.wall_ms > 0.0) ? (static_cast<double>(n_total) * 1000.0 / st_warm.wall_ms) : 0.0;
    std::printf("[PASS] Silicon Host-RAM KV Prefix Cache: cached=%d/%d, computed=%d, ref_tok=%d warm_tok=%d | "
                "decode_pcc=%.6f max_diff=%.4e | warm TTFT=%.2f ms (effective %.1f tok/s!)\n",
                cached1, n_total, st_warm.computed_tokens, ref_tok, warm_tok, pcc, max_diff, st_warm.wall_ms, eff_tps);

    ds_engine_destroy(eng);
}

} // namespace

int main(int argc, char **argv) {
    const char *sim_path = nullptr;
    bool run_silicon = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sim") == 0 && i + 1 < argc) {
            sim_path = argv[++i];
        } else if (std::strcmp(argv[i], "--silicon") == 0) {
            run_silicon = true;
        }
    }

    test_status_and_invalid_args();
    if (sim_path != nullptr) {
        test_sim_lifecycle(sim_path);
    }
    if (run_silicon) {
        test_silicon_kv_cache();
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL DS C API TESTS PASSED!\n");
    return 0;
}
