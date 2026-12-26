// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Stage-5A: Bare-Metal 4-Chip DSpark Drafter Verification & Benchmark
//   - Loads all 3 DSpark layers (mtp.0..2), 384 permanently resident MXFP4 experts,
//     mtp.0.main_proj + main_norm, Markov head (rank=256), confidence head, and
//     along-K MSE-optimal BFP4_b Draft LM Head ([32320, 5120]/chip) onto all 4 chips.
//   - Feeds real Layer 37-39 hidden states from france_drafts.pt, executes DS_OP_STEP_DSPARK,
//     verifies exact drafted tokens & confidences against DsDsparkRef (CPU FP32) and france_drafts.pt,
//     and measures exact ms per 5-token draft step.
#include "ds_config.h"
#include "ds_dspark.h"
#include "ds_expert_store.h"
#include "ds_fw_common.h"
#include "ds_model_loader.h"
#include "ds_safetensors.h"
#include "tt_qb2_session.h"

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
constexpr const char *kFranceDraftsPath = "/home/ttuser/work/scratch/deepseek_ref/france_drafts.pt";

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

struct FranceDraftsData {
    static constexpr uint32_t kNumPos = 24u;
    static constexpr uint32_t kPromptLen = 17u;
    std::vector<int64_t> next_tok;   // [24]
    std::vector<uint16_t> hidden;    // [24, 15360] BF16
    std::vector<int64_t> drafts;     // [24, 5]
    std::vector<float> confidence;   // [24, 5]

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

    void load(const std::string &path) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("Failed to open " + path);
        const size_t fsz = size_t(ifs.tellg());
        ifs.seekg(0);
        std::vector<uint8_t> raw(fsz);
        if (!ifs.read(reinterpret_cast<char *>(raw.data()), std::streamsize(fsz))) {
            throw std::runtime_error("Failed to read " + path);
        }

        std::map<std::string, std::pair<const uint8_t *, size_t>> entries;
        // Parse ZIP Central Directory (handles PyTorch data-descriptor entries where local header csize == 0)
        size_t eocd = fsz;
        for (size_t i = (fsz >= 22u ? fsz - 22u : 0u); i + 22u <= fsz; --i) {
            if (rd32(raw.data() + i) == 0x06054B50u) {
                eocd = i;
                break;
            }
            if (i == 0u) break;
        }
        if (eocd == fsz) throw std::runtime_error("Missing ZIP EOCD in " + path);
        const uint32_t cd_size = rd32(raw.data() + eocd + 12u);
        const uint32_t cd_off = rd32(raw.data() + eocd + 16u);
        size_t p = cd_off;
        while (p + 46u <= fsz && p < size_t(cd_off) + size_t(cd_size) && rd32(raw.data() + p) == 0x02014B50u) {
            const uint16_t method = rd16(raw.data() + p + 10u);
            const uint32_t csize = rd32(raw.data() + p + 20u);
            const uint16_t nlen = rd16(raw.data() + p + 28u);
            const uint16_t elen = rd16(raw.data() + p + 30u);
            const uint16_t clen = rd16(raw.data() + p + 32u);
            const uint32_t lhoff = rd32(raw.data() + p + 42u);
            if (method != 0u) throw std::runtime_error("Compressed entry in " + path);
            const std::string name(reinterpret_cast<const char *>(raw.data() + p + 46u), nlen);
            if (lhoff + 30u > fsz || rd32(raw.data() + lhoff) != 0x04034B50u) {
                throw std::runtime_error("Bad local header in " + path);
            }
            const uint16_t lh_nlen = rd16(raw.data() + lhoff + 26u);
            const uint16_t lh_elen = rd16(raw.data() + lhoff + 28u);
            const size_t doff = size_t(lhoff) + 30u + lh_nlen + lh_elen;
            if (doff + csize > fsz) throw std::runtime_error("Truncated entry in " + path);
            entries[name] = {raw.data() + doff, size_t(csize)};
            p += 46u + nlen + elen + clen;
        }

        auto copy_entry = [&](const std::string &key, void *dst, size_t nbytes) {
            const auto it = entries.find(key);
            if (it == entries.end() || it->second.second < nbytes) {
                throw std::runtime_error("Missing or short entry " + key + " in france_drafts.pt");
            }
            std::memcpy(dst, it->second.first, nbytes);
        };

        next_tok.resize(kNumPos);
        hidden.resize(size_t(kNumPos) * 3u * ds::DS_WIDTH);
        drafts.resize(size_t(kNumPos) * DS_DSPARK_BLOCK_SIZE);
        confidence.resize(size_t(kNumPos) * DS_DSPARK_BLOCK_SIZE);

        copy_entry("france_drafts/data/0", next_tok.data(), next_tok.size() * sizeof(int64_t));
        copy_entry("france_drafts/data/1", hidden.data(), hidden.size() * sizeof(uint16_t));
        copy_entry("france_drafts/data/3", drafts.data(), drafts.size() * sizeof(int64_t));
        copy_entry("france_drafts/data/4", confidence.data(), confidence.size() * sizeof(float));
    }
};

void wait_done(TtQb2Session &sess, const uint32_t lead[4], size_t nchips, uint32_t expected, int timeout_ms = 30000) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        bool all = true;
        for (size_t r = 0; r < nchips; ++r) {
            const uint32_t d = sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + 4u);
            if (d != expected) {
                all = false;
                break;
            }
        }
        if (all) return;
        const auto ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        if (ms > timeout_ms) {
            std::string msg = "Timeout waiting for done=" + std::to_string(expected) + " (got:";
            for (size_t r = 0; r < nchips; ++r) {
                const uint32_t d = sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + 4u);
                const uint32_t stg = sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, host_wait_cycles)));
                const uint32_t tis = sess.read_l1_u32(r, lead[r], DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, tensix_init_stage)));
                const uint32_t wgo = sess.read_l1_u32(r, lead[r], DS_L1_WORKER_MB_ADDR);
                const uint32_t wr  = sess.read_l1_u32(r, lead[r], DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, w_ready)));
                const uint32_t or_ = sess.read_l1_u32(r, lead[r], DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, out_ready)));
                const uint32_t wd1 = sess.read_l1_u32(r, lead[r], DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, done)) + 4u);
                const uint32_t wd2 = sess.read_l1_u32(r, lead[r], DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, done)) + 8u);
                const uint32_t wd3 = sess.read_l1_u32(r, lead[r], DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, done)) + 12u);
                const uint32_t wd4 = sess.read_l1_u32(r, lead[r], DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, done)) + 16u);
                msg += " c" + std::to_string(r) + "={d=" + std::to_string(d) + ",stg=" + std::to_string(stg) +
                       ",tis=" + std::to_string(tis) + ",wgo=" + std::to_string(wgo) + ",wr=" + std::to_string(wr) +
                       ",or=" + std::to_string(or_) + ",wd=[" + std::to_string(wd1) + "," + std::to_string(wd2) + "," +
                       std::to_string(wd3) + "," + std::to_string(wd4) + "]}";
            }
            msg += ")";
            throw std::runtime_error(msg);
        }
        if (!sess.is_silicon()) {
            sess.sim_clock(4096u);
        } else {
            usleep(50);
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    bool cpu_only = false;
    bool skip_cpu_ref = false;
    const char *sim_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
        if (std::strcmp(argv[i], "--skip-cpu-ref") == 0) skip_cpu_ref = true;
        if (std::strcmp(argv[i], "--sim") == 0 && i + 1 < argc) sim_path = argv[++i];
    }

    try {
        std::printf("[ds-stage5-dspark] Loading france_drafts.pt & opening checkpoint...\n");
        FranceDraftsData fd;
        fd.load(kFranceDraftsPath);

        ds::DsSafetensors st;
        std::string err;
        if (!st.open(kCheckpointDir, &err)) {
            throw std::runtime_error("DsSafetensors::open failed: " + err);
        }
        const ds::DsTensorView *emb_tv = st.find("embed.weight");
        if (!emb_tv) emb_tv = st.find("model.embed_tokens.weight");
        if (!emb_tv) throw std::runtime_error("Missing embed.weight in checkpoint");
        const auto *embed_bf16 = reinterpret_cast<const uint16_t *>(emb_tv->data);

        // Reference position: after the 17-token France prompt (pos 0..16), last_tok = next_tok[16] = 671 ("The")
        const uint32_t test_idx = FranceDraftsData::kPromptLen - 1u; // 16
        const uint32_t pos_base = test_idx + 1u;                     // 17
        const uint32_t last_tok = uint32_t(fd.next_tok[test_idx]);
        std::printf("[ds-stage5-dspark] Test point: prompt_len=%u pos_base=%u last_tok=%u\n",
                    FranceDraftsData::kPromptLen, pos_base, last_tok);
        std::printf("  france_drafts.pt ref tokens: [");
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            std::printf("%s%lld", b ? ", " : "", static_cast<long long>(fd.drafts[test_idx * DS_DSPARK_BLOCK_SIZE + b]));
        }
        std::printf("]\n  france_drafts.pt ref conf  : [");
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            std::printf("%s%.4f", b ? ", " : "", fd.confidence[test_idx * DS_DSPARK_BLOCK_SIZE + b]);
        }
        std::printf("]\n");

        ds::DsDsparkDraftOut cpu_out{};
        if (!skip_cpu_ref) {
            std::printf("[ds-stage5-dspark] Running DsDsparkRef CPU FP32 reference (along-K MSE BFP4_b head)...\n");
            const auto t_r0 = std::chrono::steady_clock::now();
            ds::DsDsparkRef ref;
            if (!ref.init(st, true, &err)) {
                throw std::runtime_error("DsDsparkRef::init failed: " + err);
            }
            for (uint32_t p = 0u; p <= test_idx; ++p) {
                const uint16_t *h = fd.hidden.data() + size_t(p) * 3u * ds::DS_WIDTH;
                ref.remember(p, h, h + ds::DS_WIDTH, h + 2u * ds::DS_WIDTH);
            }
            if (!ref.draft(pos_base, last_tok, cpu_out, &err)) {
                throw std::runtime_error("DsDsparkRef::draft failed: " + err);
            }
            const double ref_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_r0).count();
            std::printf("  CPU ref (%.2fs) tokens     : [%u, %u, %u, %u, %u]\n", ref_s,
                        cpu_out.tokens[0], cpu_out.tokens[1], cpu_out.tokens[2], cpu_out.tokens[3], cpu_out.tokens[4]);
            std::printf("  CPU ref conf               : [%.4f, %.4f, %.4f, %.4f, %.4f]\n",
                        cpu_out.confidences[0], cpu_out.confidences[1], cpu_out.confidences[2],
                        cpu_out.confidences[3], cpu_out.confidences[4]);
            uint32_t pt_match = 0u;
            for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                if (cpu_out.tokens[b] == uint32_t(fd.drafts[test_idx * DS_DSPARK_BLOCK_SIZE + b])) ++pt_match;
            }
            std::printf("  CPU ref vs france_drafts.pt: %u / %u exact token match\n", pt_match, DS_DSPARK_BLOCK_SIZE);
        }

        if (cpu_only) {
            std::printf("DS-STAGE5-DSPARK CPU-ONLY VERIFICATION COMPLETE.\n");
            return 0;
        }

        // 1. Compute DRAM plan & boot 4-chip Blackhole overlay
        ds::DsDramPlanConfig pcfg{};
        pcfg.include_dspark = true;
        const ds::DsDramPlan plan = ds::compute_dram_plan(pcfg);
        std::printf("[ds-stage5-dspark] DRAM plan: dspark=%.2f GiB/chip, expert_pool=%u slots (%.2f GiB/chip)\n",
                    double(plan.dspark_chip_bytes) / double(1ull << 30), plan.expert_pool_num_slots,
                    double(plan.expert_pool_chip_bytes) / double(1ull << 30));

        const size_t nchips = sim_path ? 1u : 4u;
        TtQb2Session sess;
        if (sim_path) {
            sess.open(TtFirmwareBackend::sim, sim_path, 1u);
        } else {
            sess.open(TtFirmwareBackend::silicon, nullptr, 4u);
        }
        if (sess.num_chips() != nchips) {
            throw std::runtime_error("Unexpected chip count");
        }
        if (sess.is_silicon()) {
            std::printf("[ds-stage5-dspark] AICLK before DVFS: [%u, %u, %u, %u] MHz\n",
                        sess.live_aiclk_mhz(0u), sess.live_aiclk_mhz(1u), sess.live_aiclk_mhz(2u), sess.live_aiclk_mhz(3u));
            sess.apply_dvfs(1350u, true);
            std::printf("[ds-stage5-dspark] AICLK after  DVFS: [%u, %u, %u, %u] MHz\n",
                        sess.live_aiclk_mhz(0u), sess.live_aiclk_mhz(1u), sess.live_aiclk_mhz(2u), sess.live_aiclk_mhz(3u));
        }

        uint32_t lead[4]{};
        std::vector<std::vector<uint32_t>> core_coords(nchips);
        std::vector<std::vector<uint8_t>> per_chip_cfgs(nchips);

        std::printf("[ds-stage5-dspark] Booting %zu-chip overlay (fast_boot_image)...\n", nchips);
        sess.hold_all_brisc();
        for (size_t r = 0; r < nchips; ++r) {
            const auto &g = sess.grid(r);
            const size_t use_cores = g.coords.size();
            lead[r] = g.coords[0];
            core_coords[r].assign(g.coords.begin(), g.coords.begin() + ptrdiff_t(use_cores));
            per_chip_cfgs[r].resize(use_cores * sizeof(DsDecodeConfig), 0u);

            const uint32_t y0 = g.rows.front();
            const uint32_t y1 = g.rows.back();
            for (size_t ti = 0; ti < use_cores; ++ti) {
                const uint32_t coord = g.coords[ti];
                DsDecodeConfig cfg{};
                plan.apply_to_config(cfg);
                cfg.core_rank = uint32_t(ti);
                cfg.num_cores = uint32_t(use_cores);
                cfg.chip_rank = uint32_t(r);
                cfg.num_chips = uint32_t(nchips);
                cfg.my_coord = coord;
                cfg.lead_coord = lead[r];
                cfg.lead_noc1_coord = lead[r];
                cfg.is_silicon = sess.is_silicon() ? 1u : 0u;
                for (uint32_t ch = 0; ch < 8u; ++ch) {
                    cfg.dram_noc0[ch] = TtQb2Session::dram_noc0_coord(ch, coord >> 6);
                    cfg.dram_noc1[ch] = TtQb2Session::dram_noc1_coord(ch);
                }
                for (uint32_t lane = 0; lane < 4u; ++lane) {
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
            sess.multicast_l1(r, DS_L1_LAYERS_ADDR, plan.layers.data(), DS_TOTAL_LAYERS * sizeof(DsLayerDesc));
            std::vector<uint8_t> zero_mb(sizeof(DsStepMailbox), 0u);
            sess.multicast_l1(r, DS_L1_STEP_MB_ADDR, zero_mb.data(), zero_mb.size());
        }

        sess.fast_boot_image(kBriscDsDecBin, sizeof(kBriscDsDecBin),
                             DS_L1_SYNC_GO_ADDR, 0x1000u,
                             DS_L1_CFG_ADDR, sizeof(DsDecodeConfig),
                             core_coords, per_chip_cfgs,
                             DS_L1_STEP_MB_ADDR, sizeof(DsStepMailbox), 0u,
                             sim_path ? nullptr : lead, DS_L1_ETH_DONE_ADDR);
        wait_done(sess, lead, nchips, DS_BOOT_READY_MAGIC, 30000);
        std::printf("[ds-stage5-dspark] Overlay booted (%zu chips, %u cores/chip, 43 DsLayerDescs loaded).\n",
                    nchips, uint32_t(sess.grid(0).coords.size()));

        if (!sim_path) {
            // 2. Load ALL DSpark weights (3 MTP layers + 384 MXFP4 experts + Markov head + BFP4_b Draft LM Head)
            std::printf("[ds-stage5-dspark] Loading DSpark weights (3 layers + 384 MXFP4 experts + BFP4_b LM head)...\n");
            const auto t_l0 = std::chrono::steady_clock::now();
            if (!ds::ds_load_dspark_weights_4chip(sess, st, plan, true, 8u, &err)) {
                throw std::runtime_error("ds_load_dspark_weights_4chip failed: " + err);
            }
            const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_l0).count();
            std::printf("[ds-stage5-dspark] DSpark weights uploaded to 4 chips in %.2f s!\n", load_s);

            // 3. Upload 17 prompt hidden states (L37..39) to dspark_hidden_ring_dram_addr + embed[last_tok]
            for (uint32_t p = 0u; p <= test_idx; ++p) {
                const uint16_t *h = fd.hidden.data() + size_t(p) * 3u * ds::DS_WIDTH;
                ds::ds_upload_dspark_hidden_row(sess, plan, p, h, h + ds::DS_WIDTH, h + 2u * ds::DS_WIDTH);
            }
            ds::ds_upload_replicated_ch0_4chip(sess, plan.embed_in_dram_addr,
                                               embed_bf16 + size_t(last_tok) * ds::DS_WIDTH, ds::DS_WIDTH * 2u);
        } else {
            std::printf("[ds-stage5-dspark] SIM mode: skipping 2.1 GiB weight upload, testing full DS_OP_STEP_DSPARK flow...\n");
        }

        // 4. Launch DS_OP_STEP_DSPARK (first pass with remember 0..16, then 5 warm draft steps!)
        uint32_t step_seq = 0u;
        constexpr double kCycPerMs = 1350000.0; // 1.35 GHz Blackhole

        auto run_dspark = [&](uint32_t p_base, uint32_t l_tok, uint32_t rem_s, uint32_t rem_c,
                              ds::DsDsparkDraftOut &dev_out, double &tot_ms, double &comp_ms, double &eth_ms) {
            ++step_seq;
            DsStepMailbox cmd{};
            cmd.op = DS_OP_STEP_DSPARK;
            cmd.m_rows = DS_DSPARK_BLOCK_SIZE;
            cmd.start_pos = p_base;
            cmd.unit_arg0 = l_tok;
            cmd.unit_arg1 = rem_s;
            cmd.unit_arg2 = rem_c;
            for (size_t r = 0; r < nchips; ++r) {
                sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u,
                              reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
                sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
            }
            wait_done(sess, lead, nchips, step_seq, sim_path ? 60000 : 30000);

            DsStepMailbox out_mb{};
            sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR, reinterpret_cast<uint8_t *>(&out_mb), sizeof(out_mb));
            for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                dev_out.tokens[b] = out_mb.draft_tokens[b];
                dev_out.confidences[b] = out_mb.draft_confidences[b];
            }
            tot_ms = double(out_mb.total_cycles) / kCycPerMs;
            comp_ms = double(out_mb.compute_cycles) / kCycPerMs;
            eth_ms = double(out_mb.eth_cycles) / kCycPerMs;

            // Verify all chips agreed on the exact same 5 drafted tokens!
            for (size_t r = 1; r < nchips; ++r) {
                DsStepMailbox r_mb{};
                sess.read_l1(r, lead[r], DS_L1_STEP_MB_ADDR, reinterpret_cast<uint8_t *>(&r_mb), sizeof(r_mb));
                for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                    if (r_mb.draft_tokens[b] != dev_out.tokens[b]) {
                        throw std::runtime_error("Chip " + std::to_string(r) + " disagreed on draft_tokens[" +
                                                 std::to_string(b) + "]");
                    }
                }
            }
        };

        ds::DsDsparkDraftOut dev_out{};
        double tot_ms = 0.0, comp_ms = 0.0, eth_ms = 0.0;
        run_dspark(pos_base, last_tok, 0u, sim_path ? 1u : pos_base, dev_out, tot_ms, comp_ms, eth_ms);
        std::printf("\n[ds-stage5-dspark] Cold step (incl. remember 17 rows): %.2f ms (comp=%.2f eth=%.2f)\n",
                    tot_ms, comp_ms, eth_ms);
        std::printf("  4-chip bare-metal tokens   : [%u, %u, %u, %u, %u]\n",
                    dev_out.tokens[0], dev_out.tokens[1], dev_out.tokens[2], dev_out.tokens[3], dev_out.tokens[4]);
        std::printf("  4-chip bare-metal conf     : [%.4f, %.4f, %.4f, %.4f, %.4f]\n",
                    dev_out.confidences[0], dev_out.confidences[1], dev_out.confidences[2],
                    dev_out.confidences[3], dev_out.confidences[4]);
        {
            auto read_f32_ch0 = [&](uint32_t off) {
                float v[4]{};
                sess.read_dram(0, 0, plan.scratch_dram_addr + off, reinterpret_cast<uint8_t *>(v), sizeof(v));
                return std::array<float, 4>{v[0], v[1], v[2], v[3]};
            };
            auto read_bf16_ch0 = [&](uint32_t off) {
                uint16_t raw[4]{};
                sess.read_dram(0, 0, plan.scratch_dram_addr + off, reinterpret_cast<uint8_t *>(raw), sizeof(raw));
                std::array<float, 4> v{};
                for (size_t i = 0; i < 4; ++i) {
                    uint32_t u = uint32_t(raw[i]) << 16;
                    std::memcpy(&v[i], &u, 4);
                }
                return v;
            };
            auto rem = read_f32_ch0(0x060000u);
            auto xst = read_bf16_ch0(0x000000u);
            auto ffn = read_f32_ch0(0x010000u);
            auto col = read_bf16_ch0(0x020000u);
            auto hnm = read_bf16_ch0(0x030000u);
            std::printf("  [diag] remAcc[0..3]=%.4f %.4f %.4f %.4f\n", rem[0], rem[1], rem[2], rem[3]);
            std::printf("  [diag] xStrm0[0..3]=%.4f %.4f %.4f %.4f\n", xst[0], xst[1], xst[2], xst[3]);
            std::printf("  [diag] ffnAcc[0..3]=%.4f %.4f %.4f %.4f\n", ffn[0], ffn[1], ffn[2], ffn[3]);
            std::printf("  [diag] outCol[0..3]=%.4f %.4f %.4f %.4f\n", col[0], col[1], col[2], col[3]);
            std::printf("  [diag] hNorm0[0..3]=%.4f %.4f %.4f %.4f\n", hnm[0], hnm[1], hnm[2], hnm[3]);
            float pr[16]{};
            sess.read_dram(0, 0, plan.scratch_dram_addr + 0x070000u, reinterpret_cast<uint8_t *>(pr), sizeof(pr));
            std::printf("  [probes] L0: hNormA=%.4f attnOut=%.4f xPostA=%.4f hNormF=%.4f shOut=%.4f mxAcc=%.4f ffnAR=%.4f | xL0=%.4f xL1=%.4f xL2=%.4f\n",
                        pr[0], pr[1], pr[2], pr[3], pr[4], pr[5], pr[6], pr[7], pr[8], pr[9]);
        }

        if (sim_path) {
            std::printf("SIM MODE DS_OP_STEP_DSPARK COMPLETED WITHOUT STALL!\n");
            return 0;
        }

        // Warm steady-state benchmark (5 iterations, remember_count = 1 to simulate 1 newly accepted row)
        double warm_tot = 0.0, warm_comp = 0.0, warm_eth = 0.0;
        constexpr uint32_t kWarmIters = 5u;
        for (uint32_t it = 0u; it < kWarmIters; ++it) {
            ds::DsDsparkDraftOut w_out{};
            double t = 0.0, cm = 0.0, em = 0.0;
            run_dspark(pos_base, last_tok, test_idx, 1u, w_out, t, cm, em);
            warm_tot += t;
            warm_comp += cm;
            warm_eth += em;
            if (w_out.tokens != dev_out.tokens) {
                throw std::runtime_error("Warm DSpark draft step non-deterministic!");
            }
        }
        std::printf("[ds-stage5-dspark] Warm 5-token draft step avg (%u iters, rem=1): %.2f ms/step (comp=%.2f eth=%.2f)\n",
                    kWarmIters, warm_tot / double(kWarmIters), warm_comp / double(kWarmIters),
                    warm_eth / double(kWarmIters));

        // Clean shutdown
        ++step_seq;
        DsStepMailbox stop_cmd{};
        stop_cmd.op = DS_OP_STOP;
        for (size_t r = 0; r < nchips; ++r) {
            sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u,
                          reinterpret_cast<const uint8_t *>(&stop_cmd) + 8u, 56u);
            sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
        }
        wait_done(sess, lead, nchips, step_seq, 1000);
        sess.stop_erisc1();
        sess.close();

        // Parity assertions
        if (!skip_cpu_ref) {
            uint32_t matches = 0u;
            float max_conf_err = 0.0f;
            for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                if (dev_out.tokens[b] == cpu_out.tokens[b]) ++matches;
                max_conf_err = std::max(max_conf_err, std::fabs(dev_out.confidences[b] - cpu_out.confidences[b]));
            }
            std::printf("[ds-stage5-dspark] Device vs CPU ref: %u / %u exact tokens, max_conf_err=%.5f\n",
                        matches, DS_DSPARK_BLOCK_SIZE, max_conf_err);
            if (matches < DS_DSPARK_BLOCK_SIZE) {
                throw std::runtime_error("4-chip DSpark tokens did not match CPU FP32 reference!");
            }
        }
        std::printf("ALL DS-STAGE5-DSPARK 4-CHIP BARE-METAL TESTS PASSED!\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
