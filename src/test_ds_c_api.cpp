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

    // Reset for next request and clean destroy
    CHECK(ds_engine_reset(eng) == DS_OK);
    ds_engine_destroy(eng);

    std::printf("[PASS] libttsim.so C API lifecycle (prefill=%.2f tok/s, spec_accepted=%zu, decode=%.2f tok/s)\n",
                pf_tps, n_acc, dec_tps);
}

} // namespace

int main(int argc, char **argv) {
    const char *sim_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sim") == 0 && i + 1 < argc) {
            sim_path = argv[++i];
        }
    }

    test_status_and_invalid_args();
    if (sim_path != nullptr) {
        test_sim_lifecycle(sim_path);
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL DS C API TESTS PASSED!\n");
    return 0;
}
