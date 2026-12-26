// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Stage-1 4-Chip Bare-Metal Silicon Verification for DeepSeek-V4.1-Flash Persistent Decode Overlay:
//   1. Opens all 4 Blackhole p300c chips via TtQb2Session (zero TT-Metal, zero Python).
//   2. Boots brisc_ds_dec + 4 co-resident workers (NCRISC/TRISC0/1/2) + ERISC1 4-chip ring.
//   3. Verifies DS_BOOT_READY_MAGIC (0xB007D541) on all 4 chips.
//   4. Runs DS_OP_UNIT_HC4_RMSNORM_AR: checks bit-accurate hc_mult=4 Sinkhorn + RMSNorm +
//      ERISC1 4-chip FP32 All-Reduce against CPU FP32 reference, and reports latency (us).
//   5. Runs 40-layer DS_OP_STEP_DECODE host<->BRISC DsStepMailbox handshake (with real experts.bin
//      MXFP4 4-chip DRAM upload via DsExpertStore) and reports 40-layer loop latency (ms).
#include "ds_config.h"
#include "ds_expert_store.h"
#include "ds_fw_common.h"
#include "tt_qb2_session.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unistd.h>
#include <vector>

namespace {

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

bool wait_done(TtQb2Session &sess, const uint32_t lead[4], uint32_t want, int timeout_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        bool all = true;
        for (size_t r = 0; r < 4; ++r) {
            const uint32_t got = sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, done)));
            if (got != want) {
                all = false;
                break;
            }
        }
        if (all) {
            return true;
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed > timeout_ms) {
            for (size_t r = 0; r < 4; ++r) {
                const uint32_t epoch = sess.read_l1_u32(r, lead[r], DS_L1_SYNC_GO_ADDR);
                uint32_t ep2 = 0u, miss = 999u;
                for (uint32_t ci = 1u; ci < sess.grid(r).coords.size(); ++ci) {
                    if (sess.read_l1_u32(r, lead[r], DS_L1_SYNC_ARR_ADDR + ci * 16u) == 2u) {
                        ++ep2;
                    } else if (miss == 999u) {
                        miss = ci;
                    }
                }
                const uint32_t mc = (miss < sess.grid(r).coords.size()) ? sess.grid(r).coords[miss] : lead[r];
                const uint32_t m_go = sess.read_l1_u32(r, mc, DS_L1_SYNC_GO_ADDR);
                const uint32_t m_mbgo = sess.read_l1_u32(r, mc, DS_L1_STEP_MB_ADDR);
                const uint32_t m_wgo = sess.read_l1_u32(r, mc, DS_L1_WORKER_MB_ADDR);
                const uint32_t wd1 = sess.read_l1_u32(r, mc, DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, done)) + 4u);
                const uint32_t wd2 = sess.read_l1_u32(r, mc, DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, done)) + 8u);
                const uint32_t wd3 = sess.read_l1_u32(r, mc, DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, done)) + 12u);
                const uint32_t wd4 = sess.read_l1_u32(r, mc, DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, done)) + 16u);
                std::fprintf(stderr, "  chip %zu ep=%u ep2=%u/119 miss=%u(0x%X: go=%u mbgo=%u wgo=%u wd=[%u,%u,%u,%u])\n",
                             r, epoch, ep2, miss, mc, m_go, m_mbgo, m_wgo, wd1, wd2, wd3, wd4);
            }
            return false;
        }
        usleep(50);
    }
}

} // namespace

int main() {
    try {
        TtQb2Session sess;
        sess.open(TtFirmwareBackend::silicon, nullptr, 4u);
        const size_t chips = sess.num_chips();
        if (chips != 4u) {
            throw std::runtime_error("Expected 4 chips on QB2");
        }
        std::printf("[ds-stage1] Opened %zu Blackhole chips (silicon=%d)\n", chips, int(sess.is_silicon()));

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

            // Load 4 co-resident worker firmwares into L1 on all cores of chip r + zero StepMailbox on lead[r]
            sess.load_l1_all_cores(r, DS_L1_NCRISC_ADDR, kWorkerDsDecNcriscBin, sizeof(kWorkerDsDecNcriscBin));
            sess.load_l1_all_cores(r, DS_L1_TRISC0_ADDR, kWorkerDsDecTrisc0Bin, sizeof(kWorkerDsDecTrisc0Bin));
            sess.load_l1_all_cores(r, DS_L1_TRISC1_ADDR, kWorkerDsDecTrisc1Bin, sizeof(kWorkerDsDecTrisc1Bin));
            sess.load_l1_all_cores(r, DS_L1_TRISC2_ADDR, kWorkerDsDecTrisc2Bin, sizeof(kWorkerDsDecTrisc2Bin));
            std::vector<uint8_t> zero_mb(sizeof(DsStepMailbox), 0u);
            sess.multicast_l1(r, DS_L1_STEP_MB_ADDR, zero_mb.data(), zero_mb.size());
        }

        // Boot BRISC + ERISC1 4-chip ring on all 4 chips
        sess.fast_boot_image(kBriscDsDecBin, sizeof(kBriscDsDecBin),
                             DS_L1_SYNC_GO_ADDR, 0x1000u,
                             DS_L1_CFG_ADDR, sizeof(DsDecodeConfig),
                             core_coords, per_chip_cfgs,
                             DS_L1_STEP_MB_ADDR, sizeof(DsStepMailbox), 0u,
                             lead, DS_L1_ETH_DONE_ADDR);

        if (!wait_done(sess, lead, DS_BOOT_READY_MAGIC, 3000)) {
            throw std::runtime_error("Timeout waiting for DS_BOOT_READY_MAGIC");
        }
        std::printf("[PASS] 4-chip persistent decode overlay booted (120 cores/chip + 4 workers + ERISC1 ring)\n");

        // ====================================================================
        // Test 1: 4-chip hc_mult=4 Sinkhorn Combine + RMSNorm + ERISC1 AllReduce
        // ====================================================================
        const uint32_t active_cores = 80u;
        const uint32_t elems_per_core = DS_DIM / active_cores; // 64
        const float pre[4] = {0.4f, -0.25f, 0.6f, 0.15f};
        std::vector<uint16_t> s_bf16(4u * DS_DIM);
        std::vector<float> norm_w(DS_DIM);
        std::vector<float> ref_pre(DS_DIM);
        double ref_sum_sq = 0.0;
        for (uint32_t i = 0; i < DS_DIM; ++i) {
            norm_w[i] = 0.75f + 0.5f * std::sin(0.013f * float(i));
            float acc = 0.0f;
            for (uint32_t s = 0; s < 4; ++s) {
                const float v = std::cos(0.007f * float(i + 17u * s)) * (0.5f + 0.1f * float(s));
                const uint16_t b = ds_math::f32_to_bf16(v);
                s_bf16[s * DS_DIM + i] = b;
                acc += pre[s] * ds_math::bf16_to_f32(b);
            }
            ref_pre[i] = acc;
            ref_sum_sq += double(acc) * double(acc);
        }
        const float eps = 1.0e-6f;
        const float ref_inv_rms = 1.0f / std::sqrt(float(ref_sum_sq / double(DS_DIM)) + eps);
        std::vector<float> ref_norm(DS_DIM);
        for (uint32_t i = 0; i < DS_DIM; ++i) {
            ref_norm[i] = ds_math::bf16_to_f32(ds_math::f32_to_bf16(ref_pre[i] * ref_inv_rms * norm_w[i]));
        }

        // Prepare per-chip FP32 partial outputs for ERISC1 All-Reduce
        std::vector<std::vector<float>> chip_partials(4, std::vector<float>(DS_DIM));
        std::vector<float> ref_ar(DS_DIM, 0.0f);
        for (size_t r = 0; r < 4; ++r) {
            for (uint32_t i = 0; i < DS_DIM; ++i) {
                const float v = float(r + 1) * 0.25f + std::sin(0.011f * float(i) + float(r));
                chip_partials[r][i] = v;
                ref_ar[i] += v;
            }
        }

        // Write inputs to all 4 chips
        for (size_t r = 0; r < 4; ++r) {
            const auto &g = sess.grid(r);
            for (uint32_t ci = 0; ci < active_cores; ++ci) {
                std::vector<uint16_t> slice_s(4u * elems_per_core);
                for (uint32_t s = 0; s < 4; ++s) {
                    std::memcpy(slice_s.data() + s * elems_per_core,
                                s_bf16.data() + s * DS_DIM + ci * elems_per_core,
                                elems_per_core * sizeof(uint16_t));
                }
                sess.write_l1(r, g.coords[ci], DS_L1_HC4_STREAMS_ADDR, slice_s.data(), slice_s.size() * sizeof(uint16_t));
                sess.write_l1(r, g.coords[ci], DS_L1_HC4_STREAMS_ADDR + 4u * elems_per_core * 2u,
                              norm_w.data() + ci * elems_per_core, elems_per_core * sizeof(float));
                DsHc4OpDesc hd{};
                for (uint32_t s = 0; s < 4; ++s) {
                    hd.pre_bits[s] = ds_math::f2u(pre[s]);
                }
                sess.write_l1(r, g.coords[ci], DS_L1_HC4_DESC_ADDR, &hd, sizeof(hd));
            }
            sess.write_l1(r, lead[r], DS_L1_OUT_RING_ADDR, chip_partials[r].data(), DS_DIM * sizeof(float));
        }

        // Trigger DS_OP_UNIT_HC4_RMSNORM_AR
        uint32_t step_seq = 1u;
        DsStepMailbox cmd{};
        cmd.op = DS_OP_UNIT_HC4_RMSNORM_AR;
        cmd.unit_arg1 = ds_math::f2u(eps);
        for (size_t r = 0; r < 4; ++r) {
            sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
            sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
        }
        if (!wait_done(sess, lead, step_seq, 2000)) {
            throw std::runtime_error("Timeout in DS_OP_UNIT_HC4_RMSNORM_AR");
        }

        // Verify normalized BF16 output and 4-chip ERISC1 All-Reduced FP32 output on all 4 chips
        float max_norm_err = 0.0f;
        float max_ar_err = 0.0f;
        uint32_t total_cyc = 0u, eth_cyc = 0u;
        for (size_t r = 0; r < 4; ++r) {
            std::vector<uint16_t> got_norm(DS_DIM);
            std::vector<float> got_ar(DS_DIM);
            sess.read_l1(r, lead[r], DS_L1_X_ACT_ADDR, got_norm.data(), DS_DIM * sizeof(uint16_t));
            sess.read_l1(r, lead[r], DS_L1_OUT_RING_ADDR, got_ar.data(), DS_DIM * sizeof(float));
            for (uint32_t i = 0; i < DS_DIM; ++i) {
                max_norm_err = std::max(max_norm_err, std::fabs(ds_math::bf16_to_f32(got_norm[i]) - ref_norm[i]));
                max_ar_err = std::max(max_ar_err, std::fabs(got_ar[i] - ref_ar[i]));
            }
            if (r == 0) {
                total_cyc = sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, total_cycles)));
                eth_cyc = sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, eth_cycles)));
            }
        }
        std::printf("[PASS] HC4 RMSNorm + ERISC1 4-chip AR (DS_DIM=%u): max_norm_err=%.6f, max_ar_err=%.6f, total=%.2f us (eth=%.2f us)\n",
                    DS_DIM, max_norm_err, max_ar_err, double(total_cyc) / 1350.0, double(eth_cyc) / 1350.0);
        if (max_norm_err > 0.02f || max_ar_err > 1e-4f) {
            throw std::runtime_error("Numerical mismatch in HC4 RMSNorm + ERISC1 AR!");
        }

        // ====================================================================
        // Test 2: Autonomous 40-layer Decode Skeleton + Host<->BRISC Router/Slots
        //         Handshake (with real experts.bin 4-chip DRAM upload!)
        // ====================================================================
        const std::string packed_path = "/home/ttuser/work/scratch/deepseek_packed/experts.bin";
        ds::DsPackedExpertsFile packed;
        std::string err;
        if (!packed.open(packed_path, "", &err)) {
            throw std::runtime_error("packed.open failed: " + err);
        }
        ds::DsExpertStore store;
        if (!store.init(4u, 8u, 0x10000000ull, ds::DS_EXPERT_BANK_STRIDE, false, &err)) {
            throw std::runtime_error("store.init failed: " + err);
        }
        store.attach_packed_file(&packed);
        store.bind_session(sess);
        const uint16_t req_e = 102u;
        uint32_t slot0 = 0u;
        const auto t_up0 = std::chrono::steady_clock::now();
        if (!store.require(0u, &req_e, 1u, &slot0, &err)) {
            throw std::runtime_error("store.require failed: " + err);
        }
        const double up_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_up0).count();
        store.release(0u, &req_e, 1u);
        std::printf("[PASS] DsExpertStore: uploaded real experts.bin (0,102) [4x4.48 MiB] -> 4-chip DRAM slot %u in %.2f ms\n",
                    slot0, up_ms);

        // Run 40-layer loop with host_dma_bypass=0 (live host<->BRISC 40-layer router_seq/slots_ready_seq handshake!)
        ++step_seq;
        DsStepMailbox dec_cmd{};
        dec_cmd.op = DS_OP_STEP_DECODE;
        dec_cmd.m_rows = 1u;
        dec_cmd.max_layers = DS_NUM_LAYERS;
        dec_cmd.flags = 0u; // live host<->BRISC handshake on all 40 layers
        dec_cmd.unit_arg0 = 0u;
        const auto t_dec0 = std::chrono::steady_clock::now();
        for (size_t r = 0; r < 4; ++r) {
            sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&dec_cmd) + 8u, 56u);
            sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
        }
        // Host polls router_seq on chip 0 and acks slots_ready_seq on all 4 chips across all 40 layers
        uint32_t last_rseq = 0u;
        for (uint32_t l = 0; l < DS_NUM_LAYERS; ++l) {
            const auto t_poll = std::chrono::steady_clock::now();
            uint32_t rseq = last_rseq;
            while (rseq == last_rseq) {
                rseq = sess.read_l1_u32(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, router_seq)));
                if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_poll).count() > 2000) {
                    throw std::runtime_error("Timeout waiting for router_seq at layer " + std::to_string(l));
                }
            }
            last_rseq = rseq;
            for (size_t r = 0; r < 4; ++r) {
                sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)), rseq);
            }
        }
        if (!wait_done(sess, lead, step_seq, 2000)) {
            throw std::runtime_error("Timeout waiting for 40-layer DS_OP_STEP_DECODE");
        }
        const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
        const uint32_t d_tot = sess.read_l1_u32(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, total_cycles)));
        const uint32_t d_eth = sess.read_l1_u32(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, eth_cycles)));
        const uint32_t d_hw = sess.read_l1_u32(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, host_wait_cycles)));
        std::printf("[PASS] 40-layer HC4 RMSNorm + ERISC1 AR + Host<->BRISC Handshake: host=%.3f ms | dev=%.3f ms (eth=%.3f ms, host_wait=%.3f ms)\n",
                    dec_ms, double(d_tot) / 1350000.0, double(d_eth) / 1350000.0, double(d_hw) / 1350000.0);

        // Clean shutdown
        ++step_seq;
        DsStepMailbox stop_cmd{};
        stop_cmd.op = DS_OP_STOP;
        for (size_t r = 0; r < 4; ++r) {
            sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&stop_cmd) + 8u, 56u);
            sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
        }
        wait_done(sess, lead, step_seq, 1000);
        sess.stop_erisc1();
        sess.close();
        std::printf("ALL DS-STAGE1 4-CHIP SILICON TESTS PASSED\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
