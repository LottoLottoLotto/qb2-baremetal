// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Stage-3B: Full 40-Layer Real DeepSeek-V4.1-Flash End-to-End Bare-Metal Generation on 4 Blackhole Chips
//   - Loads all 40 layers (Sinkhorn hc_attn/hc_ffn, MLA SWA-128 + Far-KV Compressors, Engram L1/L14,
//     Router, Shared Experts) + Final RMSNorm + 4-Chip LM Head ([32320, 5120]/chip BFP8) onto all 4 chips.
//   - Uses DsExpertStore (experts.bin + safetensors fallback) with live 40-layer router_seq -> slots_ready_seq
//     handshake and fused 6-expert parallel MXFP4 SwiGLU (108/120/120 core utilization).
//   - Runs the exact france.pt prompt (17 tokens: "What is the capital of France? Answer in one short sentence.")
//     and generates up to 16 greedy tokens end-to-end, asserting exact token parity with france.pt:
//       [671, 6102, 294, 8760, 344, 11111, 16, 1] -> "The capital of France is Paris.<|end_of_sentence|>"
#include "ds_config.h"
#include "ds_expert_store.h"
#include "ds_fw_common.h"
#include "ds_model_loader.h"
#include "ds_safetensors.h"
#include "tt_qb2_session.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr const char *kCheckpointDir = "/home/ttuser/work/models/DeepSeek-V4.1-Flash-1214";
constexpr const char *kExpertsBinPath = "/home/ttuser/work/scratch/deepseek_packed/experts.bin";
constexpr const char *kExpertUsePath = "/home/ttuser/work/nemochonk-ds-fast-int/ttmx/models/deepseek_v41/expert_use.npy";
constexpr const char *kTablesNpzPath = "/home/ttuser/work/scratch/deepseek_ref/tables.npz";

alignas(16) const uint8_t kBriscDsDecBin[] = {
#include "brisc_ds_dec.inc"
};
alignas(16) const uint8_t kWorkerDsDecNcriscBin[] = {
#include "worker_ds_dec_ncrisc.inc"
};
alignas(16) const uint8_t kWorkerDsDecTrisc0Bin[] = {
#include "worker_ds_dec_trisc0.inc"
};
alignas(16) const uint8_t kWorkerDsDecTrisc1Bin[] = {
#include "worker_ds_dec_trisc1.inc"
};
alignas(16) const uint8_t kWorkerDsDecTrisc2Bin[] = {
#include "worker_ds_dec_trisc2.inc"
};

// Minimal uncompressed ZIP + NPY loader for tables.npz
struct EngramTables {
    int64_t pad = 0;
    std::vector<int64_t> token_map;          // [129280]
    int64_t multipliers[2][4]{};             // [2, 4]
    int64_t primes[2][3][8]{};               // [2, 3, 8]
    int64_t offsets[2][24]{};                // [2, 24]
    std::vector<uint8_t> text;               // vocab UTF-8 bytes
    std::vector<int64_t> ends;               // [129280]

    static uint16_t rd16(const uint8_t *p) {
        uint16_t v = 0u;
        std::memcpy(&v, p, 2u);
        return v;
    }
    static uint32_t rd32(const uint8_t *p) {
        uint32_t v = 0u;
        std::memcpy(&v, p, 4u);
        return v;
    }

    static const uint8_t *npy_payload(const uint8_t *buf, size_t len, size_t &out_bytes) {
        if (len < 12u || std::memcmp(buf, "\x93NUMPY", 6u) != 0) {
            throw std::runtime_error("Invalid .npy entry in tables.npz");
        }
        const uint8_t major = buf[6];
        size_t off = (major == 1u) ? (10u + rd16(buf + 8u)) : (12u + rd32(buf + 8u));
        if (off > len) {
            throw std::runtime_error("Truncated .npy header in tables.npz");
        }
        out_bytes = len - off;
        return buf + off;
    }

    void load(const std::string &path) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            throw std::runtime_error("Failed to open " + path);
        }
        const size_t fsz = size_t(ifs.tellg());
        ifs.seekg(0);
        std::vector<uint8_t> raw(fsz);
        if (!ifs.read(reinterpret_cast<char *>(raw.data()), std::streamsize(fsz))) {
            throw std::runtime_error("Failed to read " + path);
        }

        std::map<std::string, std::pair<const uint8_t *, size_t>> entries;
        size_t pos = 0u;
        while (pos + 30u <= fsz && rd32(raw.data() + pos) == 0x04034B50u) {
            const uint16_t method = rd16(raw.data() + pos + 8u);
            uint64_t csize = rd32(raw.data() + pos + 18u);
            const uint16_t nlen = rd16(raw.data() + pos + 26u);
            const uint16_t elen = rd16(raw.data() + pos + 28u);
            if (method != 0u) {
                throw std::runtime_error("Compressed entry in tables.npz not supported");
            }
            const std::string name(reinterpret_cast<const char *>(raw.data() + pos + 30u), nlen);
            if (csize == 0xFFFFFFFFull && elen >= 12u) {
                const uint8_t *ex = raw.data() + pos + 30u + nlen;
                size_t eo = 0u;
                while (eo + 4u <= elen) {
                    const uint16_t eid = rd16(ex + eo);
                    const uint16_t esz = rd16(ex + eo + 2u);
                    if (eid == 0x0001u && esz >= 8u && eo + 4u + 8u <= elen) {
                        std::memcpy(&csize, ex + eo + 4u, 8u);
                        break;
                    }
                    eo += 4u + esz;
                }
            }
            const size_t data_off = pos + 30u + nlen + elen;
            if (data_off + csize > fsz) {
                throw std::runtime_error("Truncated zip entry in tables.npz");
            }
            entries[name] = {raw.data() + data_off, size_t(csize)};
            pos = data_off + size_t(csize);
        }

        auto copy_arr = [&](const std::string &name, void *dst, size_t expected_bytes) {
            const auto it = entries.find(name);
            if (it == entries.end()) {
                throw std::runtime_error("Missing " + name + " in tables.npz");
            }
            size_t pb = 0u;
            const uint8_t *p = npy_payload(it->second.first, it->second.second, pb);
            if (pb < expected_bytes) {
                throw std::runtime_error("Short payload for " + name + " in tables.npz");
            }
            std::memcpy(dst, p, expected_bytes);
        };

        copy_arr("pad.npy", &pad, sizeof(pad));
        token_map.resize(DS_VOCAB);
        copy_arr("token_map.npy", token_map.data(), DS_VOCAB * sizeof(int64_t));
        copy_arr("multipliers.npy", multipliers, sizeof(multipliers));
        copy_arr("primes.npy", primes, sizeof(primes));
        copy_arr("offsets.npy", offsets, sizeof(offsets));
        ends.resize(DS_VOCAB);
        copy_arr("ends.npy", ends.data(), DS_VOCAB * sizeof(int64_t));
        {
            const auto it = entries.find("text.npy");
            if (it == entries.end()) {
                throw std::runtime_error("Missing text.npy in tables.npz");
            }
            size_t pb = 0u;
            const uint8_t *p = npy_payload(it->second.first, it->second.second, pb);
            text.assign(p, p + pb);
        }
    }

    // Computes the 24 Engram table row indices for token at `pos` in `ids` for engram index `ei` (0=L1, 1=L14).
    void compute_rows(const std::vector<uint32_t> &ids, size_t pos, int ei, uint64_t out_rows[24]) const {
        auto mapped = [&](int64_t idx) -> int64_t {
            if (idx < 0) return pad;
            const uint32_t tid = ids[size_t(idx)];
            return (tid < token_map.size()) ? token_map[tid] : pad;
        };
        int64_t prod[4];
        for (int back = 0; back < 4; ++back) {
            prod[back] = mapped(int64_t(pos) - back) * multipliers[ei][back];
        }
        int64_t rolling = prod[0];
        for (int i = 0; i < 3; ++i) {
            rolling ^= prod[i + 1];
            for (int h = 0; h < 8; ++h) {
                const int64_t pr = primes[ei][i][h];
                int64_t rem = rolling % pr;
                if (rem < 0) rem += pr;
                out_rows[i * 8 + h] = uint64_t(rem + offsets[ei][i * 8 + h]);
            }
        }
    }

    std::string decode_tokens(const std::vector<uint32_t> &ids) const {
        std::string out;
        for (uint32_t id : ids) {
            if (id >= ends.size()) continue;
            const int64_t a = (id == 0u) ? 0 : ends[id - 1u];
            const int64_t b = ends[id];
            if (a >= 0 && b >= a && size_t(b) <= text.size()) {
                out.append(reinterpret_cast<const char *>(text.data() + a), size_t(b - a));
            }
        }
        return out;
    }
};

void stage_engram_rows(TtQb2Session &sess, const ds::DsSafetensors &st, const EngramTables &tables,
                       const ds::DsDramPlan &plan, const std::vector<uint32_t> &ids, size_t pos) {
    static constexpr uint32_t kEngramLayers[2] = {1u, 14u};
    std::vector<uint16_t> row_bf16(ds::DS_ENGRAM_ROW_WIDTH);
    for (int ei = 0; ei < 2; ++ei) {
        uint64_t rows[24];
        tables.compute_rows(ids, pos, ei, rows);
        const std::string p = "layers." + std::to_string(kEngramLayers[ei]) + ".engram.embed.";
        const auto *w = st.find(p + "weight");
        const auto *sc = st.find(p + "scale");
        if (!w || !sc) {
            throw std::runtime_error("Missing engram embed tensors for " + p);
        }
        for (uint32_t r = 0u; r < 24u; ++r) {
            const uint8_t *wr = w->data + rows[r] * 256u;
            const uint8_t *sr = sc->data + rows[r] * 8u;
            uint16_t *dst = row_bf16.data() + r * 256u;
            for (uint32_t b = 0u; b < 8u; ++b) {
                const uint8_t e8 = sr[b];
                const float sf = (e8 == 0u) ? 0.0f : ds_math::u2f(uint32_t(e8) << 23u);
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const float v = ds::DsSafetensors::fp8_e4m3_to_f32(wr[b * 32u + j]) * sf;
                    dst[b * 32u + j] = ds_math::f32_to_bf16(v);
                }
            }
        }
        ds::ds_upload_replicated_ch0_4chip(sess, plan.embed_in_dram_addr + uint32_t(ei) * 16384u,
                                           row_bf16.data(), row_bf16.size() * sizeof(uint16_t));
    }
}

bool wait_done(TtQb2Session &sess, const uint32_t lead[4], uint32_t want, int timeout_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t spins = 0u;
    for (;;) {
        bool all = true;
        for (size_t r = 0; r < 4; ++r) {
            if (sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, done))) != want) {
                all = false;
                break;
            }
        }
        if (all) return true;
        if (++spins > 256u) {
            const auto ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            if (ms > timeout_ms) {
                for (size_t r = 0; r < 4; ++r) {
                    const uint32_t rseq =
                        sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, router_seq)));
                    const uint32_t rlay =
                        sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, router_layer)));
                    const uint32_t sseq = sess.read_l1_u32(
                        r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)));
                    std::fprintf(stderr, "  [timeout] chip %zu router_layer=%u router_seq=%u slots_ready=%u\n",
                                 r, rlay, rseq, sseq);
                }
                return false;
            }
            if (ms >= 5) usleep(20);
        }
    }
}

bool wait_router_seq(TtQb2Session &sess, const uint32_t lead[4], uint32_t want, int timeout_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t spins = 0u;
    for (;;) {
        bool all = true;
        for (size_t r = 0; r < 4; ++r) {
            if (sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, router_seq))) !=
                want) {
                all = false;
                break;
            }
        }
        if (all) return true;
        if (++spins > 256u) {
            const auto ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            if (ms > timeout_ms) return false;
            if (ms >= 5) usleep(10);
        }
    }
}

} // namespace

int main() {
    try {
        std::string err;
        ds::DsSafetensors st;
        if (!st.open(kCheckpointDir, &err)) {
            throw std::runtime_error("DsSafetensors::open failed: " + err);
        }
        ds::DsPackedExpertsFile packed;
        if (!packed.open(kExpertsBinPath, "", &err)) {
            throw std::runtime_error("DsPackedExpertsFile::open failed: " + err);
        }
        EngramTables tables;
        tables.load(kTablesNpzPath);
        std::printf("[ds-stage3b] Opened checkpoint (%zu shards), experts.bin (%zu experts), tables.npz\n",
                    st.shard_count(), packed.num_experts());

        const ds::DsDramPlan plan = ds::compute_dram_plan();
        if (!plan.verify(&err)) {
            throw std::runtime_error("plan.verify failed: " + err);
        }
        std::printf("[ds-stage3b] DRAM plan verified: %u MXFP4 slots, %.2f / 31.00 GiB/chip\n",
                    plan.expert_pool_num_slots, double(plan.total_used_chip_bytes) / double(1ull << 30));

        const ds::DsTensorView *emb = st.find("embed.weight");
        if (!emb || emb->dtype != ds::DsDtype::BF16 || emb->shape[1] != DS_DIM) {
            throw std::runtime_error("Missing or invalid embed.weight");
        }

        TtQb2Session sess;
        sess.open(TtFirmwareBackend::silicon, nullptr, 4u);
        if (sess.num_chips() != 4u) {
            throw std::runtime_error("Expected 4 chips on QB2");
        }
        std::printf("[ds-stage3-full40] AICLK before DVFS: [%u, %u, %u, %u] MHz\n",
                    sess.live_aiclk_mhz(0u), sess.live_aiclk_mhz(1u), sess.live_aiclk_mhz(2u), sess.live_aiclk_mhz(3u));
        sess.apply_dvfs(1350u, true);
        std::printf("[ds-stage3-full40] AICLK after  DVFS: [%u, %u, %u, %u] MHz\n",
                    sess.live_aiclk_mhz(0u), sess.live_aiclk_mhz(1u), sess.live_aiclk_mhz(2u), sess.live_aiclk_mhz(3u));

        uint32_t lead[4]{};
        std::vector<std::vector<uint32_t>> core_coords(4);
        std::vector<std::vector<uint8_t>> per_chip_cfgs(4);

        sess.hold_all_brisc();
        for (size_t r = 0; r < 4; ++r) {
            const auto &g = sess.grid(r);
            lead[r] = g.coords[0];
            core_coords[r] = g.coords;
            per_chip_cfgs[r].resize(g.coords.size() * sizeof(DsDecodeConfig), 0u);

            const uint32_t y0 = g.rows.front();
            const uint32_t y1 = g.rows.back();
            for (size_t ti = 0; ti < g.coords.size(); ++ti) {
                const uint32_t coord = g.coords[ti];
                DsDecodeConfig cfg{};
                plan.apply_to_config(cfg);
                cfg.core_rank = uint32_t(ti);
                cfg.num_cores = uint32_t(g.coords.size());
                cfg.chip_rank = uint32_t(r);
                cfg.num_chips = 4u;
                cfg.my_coord = coord;
                cfg.lead_coord = lead[r];
                cfg.lead_noc1_coord = lead[r];
                cfg.is_silicon = sess.is_silicon() ? 1u : 0u;
                for (uint32_t ch = 0; ch < 8; ++ch) {
                    cfg.dram_noc0[ch] = TtQb2Session::dram_noc0_coord(ch, coord >> 6);
                    cfg.dram_noc1[ch] = TtQb2Session::dram_noc1_coord(ch);
                }
                for (uint32_t lane = 0; lane < 4; ++lane) {
                    cfg.eth_noc1[lane] = g.eth_coords[lane];
                }
                cfg.num_rects = uint32_t(std::min<size_t>(g.col_runs.size(), 4u));
                for (uint32_t ri = 0; ri < cfg.num_rects; ++ri) {
                    cfg.rects[ri][0] = g.col_runs[ri].first;
                    cfg.rects[ri][1] = y0;
                    cfg.rects[ri][2] = g.col_runs[ri].second;
                    cfg.rects[ri][3] = y1;
                }
                cfg.grid_rows = uint32_t(g.rows.size());
                cfg.grid_cols = uint32_t(g.cols.size());
                cfg.grid_row = uint32_t(ti) / cfg.grid_cols;
                cfg.grid_col = uint32_t(ti) % cfg.grid_cols;
                for (size_t cj = 0; cj < g.coords.size() && cj < DS_MAX_CORES; ++cj) {
                    cfg.all_coords[cj] = g.coords[cj];
                }
                std::memcpy(per_chip_cfgs[r].data() + ti * sizeof(DsDecodeConfig), &cfg, sizeof(cfg));
            }

            sess.load_l1_all_cores(r, DS_L1_NCRISC_ADDR, kWorkerDsDecNcriscBin, sizeof(kWorkerDsDecNcriscBin));
            sess.load_l1_all_cores(r, DS_L1_TRISC0_ADDR, kWorkerDsDecTrisc0Bin, sizeof(kWorkerDsDecTrisc0Bin));
            sess.load_l1_all_cores(r, DS_L1_TRISC1_ADDR, kWorkerDsDecTrisc1Bin, sizeof(kWorkerDsDecTrisc1Bin));
            sess.load_l1_all_cores(r, DS_L1_TRISC2_ADDR, kWorkerDsDecTrisc2Bin, sizeof(kWorkerDsDecTrisc2Bin));
            sess.multicast_l1(r, DS_L1_LAYERS_ADDR, plan.layers.data(), DS_NUM_LAYERS * sizeof(DsLayerDesc));
            std::vector<uint8_t> zero_mb(sizeof(DsStepMailbox), 0u);
            sess.multicast_l1(r, DS_L1_STEP_MB_ADDR, zero_mb.data(), zero_mb.size());
        }

        sess.fast_boot_image(kBriscDsDecBin, sizeof(kBriscDsDecBin),
                             DS_L1_SYNC_GO_ADDR, 0x1000u,
                             DS_L1_CFG_ADDR, sizeof(DsDecodeConfig),
                             core_coords, per_chip_cfgs,
                             DS_L1_STEP_MB_ADDR, sizeof(DsStepMailbox), 0u,
                             lead, DS_L1_ETH_DONE_ADDR);

        if (!wait_done(sess, lead, DS_BOOT_READY_MAGIC, 3000)) {
            throw std::runtime_error("Timeout waiting for DS_BOOT_READY_MAGIC");
        }
        std::printf("[PASS] 4-chip persistent decode overlay booted (40 DsLayerDescs loaded)\n");

        // Load all 40 layers + LM head to all 4 chips
        const auto t_load0 = std::chrono::steady_clock::now();
        for (uint32_t l = 0u; l < DS_NUM_LAYERS; ++l) {
            if (!ds::ds_load_layer_weights_decode(sess, st, plan, l, &err)) {
                throw std::runtime_error("ds_load_layer_weights_decode(" + std::to_string(l) + ") failed: " + err);
            }
            if ((l + 1u) % 10u == 0u) {
                const double sec =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
                std::printf("  loaded %u/40 layers (%.1f s)\n", l + 1u, sec);
            }
        }
        if (!ds::ds_load_lm_head_weights_decode(sess, st, plan, &err)) {
            throw std::runtime_error("ds_load_lm_head_weights_decode failed: " + err);
        }
        const double load_sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        std::printf("[PASS] All 40 layers + Engram + Far-KV Compressors + LM Head loaded in %.1f s\n", load_sec);

        // Initialize DsExpertStore with full on-card slot pool + experts.bin + safetensors fallback
        ds::DsExpertStore store;
        if (!store.init(64u, plan.expert_pool_num_slots, plan.expert_pool_dram_addr, plan.expert_slot_stride, false,
                        &err)) {
            throw std::runtime_error("store.init failed: " + err);
        }
        store.attach_packed_file(&packed);
        store.attach_safetensors(&st);
        store.bind_session(sess);

        // Preload all 3,260 hot experts from experts.bin ranked by expert_use.npy into fixed GDDR6 slots
        uint32_t expert_counts[DS_NUM_LAYERS][ds::DS_NUM_ROUTED_EXPERTS]{};
        if (!ds::ds_load_expert_use_npy(kExpertUsePath, expert_counts, nullptr, &err)) {
            throw std::runtime_error("ds_load_expert_use_npy failed: " + err);
        }
        const auto t_pre0 = std::chrono::steady_clock::now();
        const size_t n_preloaded =
            store.preload_hot_experts(expert_counts, packed.num_experts(), /*load_bytes=*/true, &err);
        const double pre_sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre0).count();
        std::printf("[PASS] Preloaded %zu/%zu hot experts into GDDR6 slots in %.1f s (%.1f experts/s)\n",
                    n_preloaded, packed.num_experts(), pre_sec,
                    (pre_sec > 0.0) ? (double(n_preloaded) / pre_sec) : 0.0);

        // Exact france.pt prompt (17 tokens) and expected greedy output (8 tokens)
        const std::vector<uint32_t> prompt_ids = {
            0u, 128803u, 3085u, 344u, 270u, 6102u, 294u, 8760u, 33u,
            9361u, 295u, 834u, 3107u, 10175u, 16u, 128804u, 128822u,
        };
        const std::vector<uint32_t> expected_out = {671u, 6102u, 294u, 8760u, 344u, 11111u, 16u, 1u};

        struct StepProfMs {
            double tot = 0.0;
            double comp = 0.0;
            double hc = 0.0;
            double attn = 0.0;
            double attn_core = 0.0;
            double router = 0.0;
            double shared = 0.0;
            double mxfp4 = 0.0;
            double engram = 0.0;
            double lmhead = 0.0;
            double eth = 0.0;
            double wait = 0.0;
        };

        uint32_t step_seq = 0u;
        uint32_t rseq = 0u;
        std::vector<uint16_t> x_in_bf16(4u * DS_DIM);

        auto run_pass = [&](const char *tag) -> std::vector<uint32_t> {
            std::vector<uint32_t> all_ids = prompt_ids;
            std::vector<uint32_t> generated;
            const auto stats_before = store.stats();

            auto run_token_step = [&](uint32_t pos, uint32_t token_id, bool do_lm_head, StepProfMs &pm) -> uint32_t {
                // 1. Stage Engram rows for layers 1 & 14
                stage_engram_rows(sess, st, tables, plan, all_ids, pos);

                // 2. Stage 4-stream token embedding [4, 5120] BF16 on Lead Core 0 of all 4 chips
                const auto *row = reinterpret_cast<const uint16_t *>(emb->data) + size_t(token_id) * DS_DIM;
                for (uint32_t s = 0u; s < 4u; ++s) {
                    std::memcpy(x_in_bf16.data() + size_t(s) * DS_DIM, row, DS_DIM * sizeof(uint16_t));
                }
                for (size_t r = 0; r < 4; ++r) {
                    sess.write_l1(r, lead[r], DS_L1_X_STREAMS_ADDR, x_in_bf16.data(),
                                  x_in_bf16.size() * sizeof(uint16_t));
                }

                // 3. Launch autonomous 40-layer step
                ++step_seq;
                DsStepMailbox cmd{};
                cmd.op = DS_OP_STEP_DECODE_40L;
                cmd.m_rows = 1u;
                cmd.start_pos = pos;
                cmd.max_layers = DS_NUM_LAYERS;
                cmd.flags = do_lm_head ? 1u : 0u;
                for (size_t r = 0; r < 4; ++r) {
                    sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u,
                                  reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
                    sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
                }

                // 4. Service 40 live router_seq -> slots_ready_seq handshakes
                for (uint32_t l = 0u; l < DS_NUM_LAYERS; ++l) {
                    ++rseq;
                    if (!wait_router_seq(sess, lead, rseq, 10000)) {
                        throw std::runtime_error("Timeout waiting for router_seq at pos=" + std::to_string(pos) +
                                                 " layer=" + std::to_string(l));
                    }
                    uint16_t ids6[DS_TOP_K]{};
                    sess.read_l1(0u, lead[0],
                                 DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, unique_expert_ids)),
                                 ids6, DS_TOP_K * sizeof(uint16_t));
                    uint32_t slots[DS_TOP_K]{};
                    if (!store.require(uint16_t(l), ids6, DS_TOP_K, slots, &err)) {
                        throw std::runtime_error("store.require failed at layer " + std::to_string(l) + ": " + err);
                    }
                    uint32_t slot_addrs[DS_TOP_K]{};
                    for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                        slot_addrs[k] = uint32_t(store.slot_dram_address(slots[k]));
                    }
                    for (size_t r = 0; r < 4; ++r) {
                        sess.write_l1(r, lead[r],
                                      DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slot_addrs)),
                                      slot_addrs, DS_TOP_K * sizeof(uint32_t));
                        sess.write_l1_u32(r, lead[r],
                                          DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask)), 0u);
                        sess.write_l1_u32(r, lead[r],
                                          DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)),
                                          rseq);
                    }
                    store.release(uint16_t(l), ids6, DS_TOP_K);
                }

                if (!wait_done(sess, lead, step_seq, 15000)) {
                    throw std::runtime_error("Timeout waiting for DS_OP_STEP_DECODE_40L at pos=" +
                                             std::to_string(pos));
                }

                DsProfCounters prof{};
                sess.read_l1(0u, lead[0], DS_L1_PROF_ADDR, &prof, sizeof(prof));
                constexpr double kCycPerMs = 1.35e6;
                pm.tot = double(prof.total_cycles) / kCycPerMs;
                pm.hc = double(prof.hc_cycles) / kCycPerMs;
                pm.attn = double(prof.attn_cycles) / kCycPerMs;
                pm.attn_core = double(prof.attn_core_cycles) / kCycPerMs;
                pm.router = double(prof.router_cycles) / kCycPerMs;
                pm.shared = double(prof.shared_cycles) / kCycPerMs;
                pm.mxfp4 = double(prof.mxfp4_cycles) / kCycPerMs;
                pm.engram = double(prof.engram_cycles) / kCycPerMs;
                pm.lmhead = double(prof.lmhead_cycles) / kCycPerMs;
                pm.eth = double(prof.eth_cycles) / kCycPerMs;
                pm.wait = double(prof.wait_cycles) / kCycPerMs;
                pm.comp = (pm.tot > pm.eth + pm.wait) ? (pm.tot - pm.eth - pm.wait) : 0.0;

                if (!do_lm_head) return 0u;

                uint32_t best_tok = 0u;
                float best_val = -1e30f;
                for (size_t r = 0; r < 4; ++r) {
                    const uint32_t tid = sess.read_l1_u32(
                        r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, argmax_token_id)));
                    const uint32_t lbits = sess.read_l1_u32(
                        r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, argmax_logit)));
                    const float lv = ds_math::u2f(lbits);
                    if (lv > best_val) {
                        best_val = lv;
                        best_tok = tid;
                    }
                }
                return best_tok;
            };

            std::printf("\n[ds-stage4a:%s] Running 17-token prompt + greedy decode...\n", tag);
            uint32_t next_tok = 0u;
            for (size_t p = 0u; p < prompt_ids.size(); ++p) {
                StepProfMs pm{};
                const bool last = (p + 1u == prompt_ids.size());
                next_tok = run_token_step(uint32_t(p), prompt_ids[p], last, pm);
                if (last) {
                    std::printf(
                        "  [%s prompt pos=%zu] next_tok=%u | %.2f ms (comp=%.2f eth=%.2f wait=%.2f) | "
                        "hc=%.2f attn=%.2f(core=%.2f) rtr=%.2f sh=%.2f mx=%.2f eng=%.2f lm=%.2f\n",
                        tag, p, next_tok, pm.tot, pm.comp, pm.eth, pm.wait,
                        pm.hc, pm.attn, pm.attn_core, pm.router, pm.shared, pm.mxfp4, pm.engram, pm.lmhead);
                }
            }

            StepProfMs sum{};
            uint32_t n_timed = 0u;
            for (uint32_t step = 0u; step < 16u; ++step) {
                generated.push_back(next_tok);
                if (next_tok == ds::DS_EOS_TOKEN_ID) {
                    break;
                }
                const uint32_t pos = uint32_t(all_ids.size());
                all_ids.push_back(next_tok);
                StepProfMs pm{};
                next_tok = run_token_step(pos, next_tok, true, pm);
                std::printf(
                    "  [%s gen %u pos=%u] tok=%u | %.2f ms [%.2f tok/s] (comp=%.2f eth=%.2f wait=%.2f) | "
                    "hc=%.2f attn=%.2f(core=%.2f) rtr=%.2f sh=%.2f mx=%.2f eng=%.2f lm=%.2f\n",
                    tag, step + 1u, pos, next_tok, pm.tot, 1000.0 / pm.tot, pm.comp, pm.eth, pm.wait,
                    pm.hc, pm.attn, pm.attn_core, pm.router, pm.shared, pm.mxfp4, pm.engram, pm.lmhead);
                sum.tot += pm.tot;
                sum.comp += pm.comp;
                sum.hc += pm.hc;
                sum.attn += pm.attn;
                sum.attn_core += pm.attn_core;
                sum.router += pm.router;
                sum.shared += pm.shared;
                sum.mxfp4 += pm.mxfp4;
                sum.engram += pm.engram;
                sum.lmhead += pm.lmhead;
                sum.eth += pm.eth;
                sum.wait += pm.wait;
                ++n_timed;
            }

            const auto stats_after = store.stats();
            const uint64_t dhits = stats_after.hits - stats_before.hits;
            const uint64_t dmiss = stats_after.misses - stats_before.misses;
            const double hit_pct = (dhits + dmiss > 0u) ? (100.0 * double(dhits) / double(dhits + dmiss)) : 100.0;
            std::printf("[%s] Expert cache: hits=%llu misses=%llu (%.1f%% hit rate)\n", tag,
                        static_cast<unsigned long long>(dhits), static_cast<unsigned long long>(dmiss), hit_pct);
            if (n_timed > 0u) {
                const double inv_n = 1.0 / double(n_timed);
                std::printf(
                    "[%s] Decode avg (%u steps): %.2f ms/tok (%.2f tok/s) | comp=%.2f ms (%.2f tok/s) | "
                    "hc=%.2f attn=%.2f(core=%.2f) router=%.2f shared=%.2f mxfp4=%.2f engram=%.2f lmhead=%.2f "
                    "eth=%.2f wait=%.2f\n",
                    tag, n_timed, sum.tot * inv_n, 1000.0 / (sum.tot * inv_n),
                    sum.comp * inv_n, 1000.0 / (sum.comp * inv_n),
                    sum.hc * inv_n, sum.attn * inv_n, sum.attn_core * inv_n,
                    sum.router * inv_n, sum.shared * inv_n, sum.mxfp4 * inv_n,
                    sum.engram * inv_n, sum.lmhead * inv_n, sum.eth * inv_n, sum.wait * inv_n);
            }
            return generated;
        };

        const std::vector<uint32_t> gen_pass1 = run_pass("pass1-preloaded");
        const std::vector<uint32_t> gen_pass2 = run_pass("pass2-warm");

        // Clean shutdown
        ++step_seq;
        DsStepMailbox stop_cmd{};
        stop_cmd.op = DS_OP_STOP;
        for (size_t r = 0; r < 4; ++r) {
            sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u,
                          reinterpret_cast<const uint8_t *>(&stop_cmd) + 8u, 56u);
            sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
        }
        wait_done(sess, lead, step_seq, 1000);
        sess.stop_erisc1();
        sess.close();

        std::printf("\nPass1 IDs (%zu):", gen_pass1.size());
        for (uint32_t id : gen_pass1) std::printf(" %u", id);
        std::printf("\nPass2 IDs (%zu):", gen_pass2.size());
        for (uint32_t id : gen_pass2) std::printf(" %u", id);
        std::printf("\nExpected  (%zu):", expected_out.size());
        for (uint32_t id : expected_out) std::printf(" %u", id);
        std::printf("\nGenerated text: %s\n", tables.decode_tokens(gen_pass2).c_str());

        if (gen_pass1 != expected_out) {
            throw std::runtime_error("Pass 1 generated tokens did not match france.pt exact greedy reference!");
        }
        if (gen_pass2 != expected_out) {
            throw std::runtime_error("Pass 2 generated tokens did not match france.pt exact greedy reference!");
        }
        std::printf("ALL DS-STAGE4A 40-LAYER FULL-MODEL 4-CHIP SILICON TESTS PASSED (8/8 EXACT TOKEN PARITY x2!)\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
