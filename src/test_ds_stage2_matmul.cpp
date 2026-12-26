// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Stage-2 4-Chip Bare-Metal Silicon Verification for DeepSeek-V4.1-Flash Compute Primitives:
//   1. Boots the 4-chip persistent decode overlay (120 cores/chip + 4 workers + ERISC1 ring).
//   2. Runs DS_OP_UNIT_BFP8_MVMUL (opcode 12) on a [576, 5120] BFP8_STRIP weight matrix
//      per chip (distinct shards across all 4 chips), verifies PCC >= 0.999 vs CPU FP32
//      reference, and reports exact device latency (us).
//   3. Uploads real experts.bin expert (0, 102) via DsExpertStore across all 4 chips
//      (540 pages x 8,704 B, 8-bank striped), runs DS_OP_UNIT_MXFP4_EXPERT (opcode 13:
//      full SwiGLU (SiLU(x @ w1^T) * (x @ w3^T)) @ w2^T + ERISC1 4-chip All-Reduce),
//      verifies PCC >= 0.999 vs exact CPU FP32 reference unpacked from experts.bin,
//      and reports exact device latency (us).
#include "ds_config.h"
#include "ds_expert_store.h"
#include "ds_fw_common.h"
#include "nc_ttq.h"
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

bool wait_done(TtQb2Session &sess, const uint32_t lead[4], size_t nchips, uint32_t want, int timeout_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        bool all = true;
        for (size_t r = 0; r < nchips; ++r) {
            const uint32_t got =
                sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, done)));
            if (got != want) {
                all = false;
                break;
            }
        }
        if (all) {
            return true;
        }
        if (!sess.is_silicon()) {
            sess.sim_clock(4096u);
        }
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed > timeout_ms) {
            for (size_t r = 0; r < nchips; ++r) {
                const uint32_t epoch = sess.read_l1_u32(r, lead[r], DS_L1_SYNC_GO_ADDR);
                const uint32_t wgo = sess.read_l1_u32(r, lead[r], DS_L1_WORKER_MB_ADDR);
                const uint32_t tis = sess.read_l1_u32(
                    r, lead[r], DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, tensix_init_stage)));
                const uint32_t wd1 =
                    sess.read_l1_u32(r, lead[r], DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, done)) + 4u);
                const uint32_t wd2 =
                    sess.read_l1_u32(r, lead[r], DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, done)) + 8u);
                const uint32_t wd3 = sess.read_l1_u32(
                    r, lead[r], DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, done)) + 12u);
                const uint32_t wd4 = sess.read_l1_u32(
                    r, lead[r], DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, done)) + 16u);
                uint32_t ep3 = 0u, miss = 999u;
                for (uint32_t ci = 1u; ci < sess.grid(r).coords.size(); ++ci) {
                    if (sess.read_l1_u32(r, lead[r], DS_L1_SYNC_ARR_ADDR + ci * 16u) == 3u) {
                        ++ep3;
                    } else if (miss == 999u) {
                        miss = ci;
                    }
                }
                const uint32_t mc = (miss < sess.grid(r).coords.size()) ? sess.grid(r).coords[miss] : lead[r];
                const uint32_t mtis = sess.read_l1_u32(r, mc, DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, tensix_init_stage)));
                const uint32_t mwgo = sess.read_l1_u32(r, mc, DS_L1_WORKER_MB_ADDR);
                const uint32_t mwr = sess.read_l1_u32(r, mc, DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, w_ready)));
                const uint32_t mor = sess.read_l1_u32(r, mc, DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, out_ready)));
                const uint32_t mwd1 = sess.read_l1_u32(r, mc, DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, done)) + 4u);
                const uint32_t mwd2 = sess.read_l1_u32(r, mc, DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, done)) + 8u);
                const uint32_t mwd3 = sess.read_l1_u32(r, mc, DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, done)) + 12u);
                const uint32_t mwd4 = sess.read_l1_u32(r, mc, DS_L1_WORKER_MB_ADDR + uint32_t(offsetof(DsWorkerMailbox, done)) + 16u);
                std::fprintf(stderr, "  chip %zu ep=%u ep3=%u/119 miss=%u(0x%X tis=%u wgo=%u wr=%u or=%u wd=[%u,%u,%u,%u]) lead_wd=[%u,%u,%u,%u]\n",
                             r, epoch, ep3, miss, mc, mtis, mwgo, mwr, mor, mwd1, mwd2, mwd3, mwd4, wd1, wd2, wd3, wd4);
                (void)wgo; (void)tis;
            }
            return false;
        }
        usleep(50);
    }
}

double compute_pcc(const float *a, const float *b, size_t n) {
    double mean_a = 0.0, mean_b = 0.0;
    for (size_t i = 0; i < n; ++i) {
        mean_a += double(a[i]);
        mean_b += double(b[i]);
    }
    mean_a /= double(n);
    mean_b /= double(n);
    double num = 0.0, da2 = 0.0, db2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double da = double(a[i]) - mean_a;
        const double db = double(b[i]) - mean_b;
        num += da * db;
        da2 += da * da;
        db2 += db * db;
    }
    if (da2 <= 0.0 || db2 <= 0.0) {
        return 0.0;
    }
    return num / std::sqrt(da2 * db2);
}

// Exact CPU FP32 dequantizer for one 32x32 MXFP4 tile inside an 8,704 B packed page
// (matches deepseek_v41/store.py::unpack bit-for-bit).
void unpack_mxfp4_tile_f32(const uint8_t *page, uint32_t tile_idx, float *dst, uint32_t dst_stride,
                           uint32_t row_base, uint32_t col_base) {
    static constexpr float kSize[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  4.0f,  3.0f,  6.0f,
                                        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -4.0f, -3.0f, -6.0f};
    const uint8_t *nib = page + tile_idx * DS_MXFP4_NIBBLE_TILE_BYTES;
    const uint8_t *scl = page + DS_MXFP4_TILES_PER_PAGE * DS_MXFP4_NIBBLE_TILE_BYTES +
                         tile_idx * DS_MXFP4_SCALE_TILE_BYTES;
    for (uint32_t face = 0u; face < 4u; ++face) {
        const uint32_t f_row = (face >> 1) * 16u;
        const uint32_t f_col = (face & 1u) * 16u;
        const uint8_t *f_nib = nib + face * 128u;
        for (uint32_t r = 0u; r < 16u; ++r) {
            const int exp_shift = int(scl[f_row + r]) - 128;
            const float sf = std::ldexp(1.0f, exp_shift);
            float *out_r = dst + size_t(row_base + f_row + r) * dst_stride + col_base + f_col;
            const uint8_t *row_b = f_nib + r * 8u;
            for (uint32_t b = 0u; b < 8u; ++b) {
                const uint8_t byte = row_b[b];
                out_r[2u * b + 0u] = kSize[byte & 0x0Fu] * sf;
                out_r[2u * b + 1u] = kSize[byte >> 4] * sf;
            }
        }
    }
}

void unpack_expert_4chip_f32(const uint8_t *const chip_ptrs[4], std::vector<float> &w1, std::vector<float> &w3,
                             std::vector<float> &w2) {
    w1.assign(size_t(DS_MOE_HIDDEN) * DS_DIM, 0.0f);
    w3.assign(size_t(DS_MOE_HIDDEN) * DS_DIM, 0.0f);
    w2.assign(size_t(DS_DIM) * DS_MOE_HIDDEN, 0.0f);

    for (uint32_t chip = 0u; chip < 4u; ++chip) {
        const uint8_t *base = chip_ptrs[chip];
        const uint32_t h_off = chip * DS_MOE_HIDDEN_CHIP;
        // w1: pages 0..179
        for (uint32_t p = 0u; p < 180u; ++p) {
            const uint8_t *pg = base + size_t(p) * ds::DS_EXPERT_PAGE;
            const uint32_t ot = p / 10u;
            const uint32_t it0 = (p % 10u) * 16u;
            for (uint32_t t = 0u; t < 16u; ++t) {
                unpack_mxfp4_tile_f32(pg, t, w1.data(), DS_DIM, h_off + ot * 32u, (it0 + t) * 32u);
            }
        }
        // w3: pages 180..359
        for (uint32_t p = 0u; p < 180u; ++p) {
            const uint8_t *pg = base + size_t(180u + p) * ds::DS_EXPERT_PAGE;
            const uint32_t ot = p / 10u;
            const uint32_t it0 = (p % 10u) * 16u;
            for (uint32_t t = 0u; t < 16u; ++t) {
                unpack_mxfp4_tile_f32(pg, t, w3.data(), DS_DIM, h_off + ot * 32u, (it0 + t) * 32u);
            }
        }
        // w2: pages 360..519 (input tiles 0..15)
        for (uint32_t q = 0u; q < 160u; ++q) {
            const uint8_t *pg = base + size_t(360u + q) * ds::DS_EXPERT_PAGE;
            for (uint32_t t = 0u; t < 16u; ++t) {
                unpack_mxfp4_tile_f32(pg, t, w2.data(), DS_MOE_HIDDEN, q * 32u, h_off + t * 32u);
            }
        }
        // w2: pages 520..539 (input tiles 16..17)
        for (uint32_t r = 0u; r < 20u; ++r) {
            const uint8_t *pg = base + size_t(520u + r) * ds::DS_EXPERT_PAGE;
            for (uint32_t t = 0u; t < 16u; ++t) {
                const uint32_t ot = 8u * r + (t >> 1);
                const uint32_t it = 16u + (t & 1u);
                unpack_mxfp4_tile_f32(pg, t, w2.data(), DS_MOE_HIDDEN, ot * 32u, h_off + it * 32u);
            }
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    const char *sim_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sim") == 0 && i + 1 < argc) {
            sim_path = argv[++i];
        }
    }
    try {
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
        std::printf("[ds-stage2] Opened %zu Blackhole chip(s) (silicon=%d)\n", nchips, int(sess.is_silicon()));

        uint32_t lead[4]{};
        std::vector<std::vector<uint32_t>> core_coords(nchips);
        std::vector<std::vector<uint8_t>> per_chip_cfgs(nchips);

        sess.hold_all_brisc();
        for (size_t r = 0; r < nchips; ++r) {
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
                cfg.num_chips = uint32_t(nchips);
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
            std::vector<uint8_t> zero_mb(sizeof(DsStepMailbox), 0u);
            sess.multicast_l1(r, DS_L1_STEP_MB_ADDR, zero_mb.data(), zero_mb.size());
        }

        sess.fast_boot_image(kBriscDsDecBin, sizeof(kBriscDsDecBin),
                             DS_L1_SYNC_GO_ADDR, 0x1000u,
                             DS_L1_CFG_ADDR, sizeof(DsDecodeConfig),
                             core_coords, per_chip_cfgs,
                             DS_L1_STEP_MB_ADDR, sizeof(DsStepMailbox), 0u,
                             sim_path ? nullptr : lead, DS_L1_ETH_DONE_ADDR);

        if (!wait_done(sess, lead, nchips, DS_BOOT_READY_MAGIC, sim_path ? 30000 : 3000)) {
            throw std::runtime_error("Timeout waiting for DS_BOOT_READY_MAGIC");
        }
        std::printf("[PASS] %zu-chip persistent decode overlay booted\n", nchips);

        // Shared deterministic BF16 activation vector x[5120]
        std::vector<uint16_t> x_bf16(DS_DIM);
        std::vector<float> x_f32(DS_DIM);
        for (uint32_t i = 0; i < DS_DIM; ++i) {
            const float v = 0.35f * std::sin(0.017f * float(i) + 0.3f) + 0.2f * std::cos(0.041f * float(i));
            x_bf16[i] = ds_math::f32_to_bf16(v);
            x_f32[i] = ds_math::bf16_to_f32(x_bf16[i]);
        }

        uint32_t step_seq = 0u;

        // ====================================================================
        // Test 1: DS_OP_UNIT_BFP8_MVMUL (opcode 12) on [576, 5120] BFP8_STRIP
        // ====================================================================
        {
            constexpr uint32_t N_CHIP = DS_MOE_HIDDEN_CHIP; // 576
            constexpr uint32_t K = DS_DIM;                  // 5120
            constexpr uint32_t N_STRIPS = N_CHIP / 16u;     // 36
            constexpr uint32_t STRIP_B = K * 17u;           // 87,040 B
            constexpr uint32_t W_DRAM_BASE = 0x08000000u;

            std::vector<std::vector<float>> ref_y(nchips, std::vector<float>(N_CHIP, 0.0f));
            std::vector<float> rows16(size_t(16u) * K);
            std::vector<uint8_t> strip_buf(STRIP_B);

            for (size_t chip = 0; chip < nchips; ++chip) {
                for (uint32_t s = 0; s < N_STRIPS; ++s) {
                    for (uint32_t r = 0; r < 16u; ++r) {
                        const uint32_t row = s * 16u + r;
                        double acc = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            const float wv = 0.05f * std::sin(0.0031f * float(row * 131u + k + uint32_t(chip) * 997u)) +
                                             0.03f * std::cos(0.0073f * float(k * 7u + row));
                            rows16[size_t(r) * K + k] = wv;
                            acc += double(x_f32[k]) * double(wv);
                        }
                        ref_y[chip][row] = float(acc);
                    }
                    nc::pack_bfp8_strip_chunked(rows16.data(), K, strip_buf.data());
                    const uint32_t ch = s & 7u;
                    const uint64_t off = uint64_t(W_DRAM_BASE) + uint64_t(s >> 3) * STRIP_B;
                    sess.write_dram(chip, ch, off, strip_buf.data(), STRIP_B);
                }
                sess.write_l1(chip, lead[chip], DS_L1_X_ACT_ADDR, x_bf16.data(), x_bf16.size() * sizeof(uint16_t));
            }

            // Warmup + timed run (first call triggers lazy serialized TRISC thread_setup)
            uint32_t cyc_bfp8 = 0u;
            const int n_iters = sim_path ? 1 : 2;
            for (int iter = 0; iter < n_iters; ++iter) {
                ++step_seq;
                DsStepMailbox cmd{};
                cmd.op = DS_OP_UNIT_BFP8_MVMUL;
                cmd.unit_arg0 = W_DRAM_BASE;
                cmd.unit_arg1 = N_CHIP;
                cmd.unit_arg2 = K;
                cmd.unit_arg3 = 0u; // no AR
                for (size_t r = 0; r < nchips; ++r) {
                    sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u,
                                  56u);
                    sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
                }
                if (!wait_done(sess, lead, nchips, step_seq, sim_path ? 60000 : 3000)) {
                    throw std::runtime_error("Timeout in DS_OP_UNIT_BFP8_MVMUL");
                }
                cyc_bfp8 = sess.read_l1_u32(0u, lead[0],
                                            DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, total_cycles)));
            }

            double min_pcc = 1.0;
            float max_err = 0.0f;
            for (size_t chip = 0; chip < nchips; ++chip) {
                std::vector<float> got(N_CHIP);
                sess.read_l1(chip, lead[chip], DS_L1_OUT_RING_ADDR, got.data(), N_CHIP * sizeof(float));
                const double pcc = compute_pcc(got.data(), ref_y[chip].data(), N_CHIP);
                min_pcc = std::min(min_pcc, pcc);
                for (uint32_t i = 0; i < N_CHIP; ++i) {
                    max_err = std::max(max_err, std::fabs(got[i] - ref_y[chip][i]));
                }
            }
            std::printf("[PASS] DS_OP_UNIT_BFP8_MVMUL [576, 5120] x %zu chip(s): min_PCC=%.6f max_err=%.5f cycles=%u (%.2f us)\n",
                        nchips, min_pcc, max_err, cyc_bfp8, double(cyc_bfp8) / 1350.0);
            if (min_pcc < 0.9999) {
                throw std::runtime_error("DS_OP_UNIT_BFP8_MVMUL PCC < 0.9999!");
            }
        }

        // ====================================================================
        // Test 2: DS_OP_UNIT_MXFP4_EXPERT (opcode 13) on real experts.bin (0, 102)
        // ====================================================================
        {
            const std::string packed_path = "/home/ttuser/work/scratch/deepseek_packed/experts.bin";
            ds::DsPackedExpertsFile packed;
            std::string err;
            if (!packed.open(packed_path, "", &err)) {
                throw std::runtime_error("packed.open failed: " + err);
            }
            const uint16_t exp_id = 102u;

            // Read 4 chip shards on host and compute exact CPU FP32 reference
            ds::DsHugeBuffer host_ref_buf;
            if (!host_ref_buf.allocate(ds::DS_EXPERT_BYTES, false, &err)) {
                throw std::runtime_error("host_ref_buf.allocate failed: " + err);
            }
            uint8_t *chip_ptrs[4]{};
            for (uint32_t c = 0u; c < 4u; ++c) {
                chip_ptrs[c] = host_ref_buf.data() + size_t(c) * ds::DS_EXPERT_PIECE;
            }
            if (!packed.read_expert(0u, exp_id, chip_ptrs, true, &err)) {
                throw std::runtime_error("packed.read_expert failed: " + err);
            }

            ds::DsExpertStore store;
            uint64_t slot_dram_addr = 0x10000000ull;
            if (sim_path) {
                // 1-chip simulator: pre-stage and upload chip 0's 540 pages directly into DRAM banks 0..7
                std::vector<uint8_t> chip_staging(ds::DS_EXPERT_CHIP_STAGING_BYTES);
                ds::ds_pack_expert_chip_banks(chip_ptrs[0], chip_staging.data());
                for (uint32_t ch = 0u; ch < ds::DS_DRAM_CHANNELS; ++ch) {
                    const size_t bytes = ds::ds_expert_bank_pages(ch) * ds::DS_EXPERT_DRAM_PAGE;
                    sess.write_dram(0u, ch, slot_dram_addr, chip_staging.data() + size_t(ch) * ds::DS_EXPERT_BANK_STRIDE,
                                    bytes);
                }
                std::printf("[ds-stage2] Uploaded real experts.bin (0, 102) chip 0 -> dram=0x%llX (sim)\n",
                            static_cast<unsigned long long>(slot_dram_addr));
            } else {
                if (!store.init(4u, 8u, 0x10000000ull, ds::DS_EXPERT_BANK_STRIDE, false, &err)) {
                    throw std::runtime_error("store.init failed: " + err);
                }
                store.attach_packed_file(&packed);
                store.bind_session(sess);
                uint32_t slot0 = 0u;
                if (!store.require(0u, &exp_id, 1u, &slot0, &err)) {
                    throw std::runtime_error("store.require failed: " + err);
                }
                slot_dram_addr = store.slot_dram_address(slot0);
                std::printf("[ds-stage2] Uploaded real experts.bin (0, 102) -> slot %u (dram=0x%llX)\n", slot0,
                            static_cast<unsigned long long>(slot_dram_addr));
            }

            std::vector<float> w1, w3, w2;
            const uint8_t *const c_ptrs[4] = {chip_ptrs[0], chip_ptrs[1], chip_ptrs[2], chip_ptrs[3]};
            unpack_expert_4chip_f32(c_ptrs, w1, w3, w2);

            const uint32_t h_end = uint32_t(nchips) * DS_MOE_HIDDEN_CHIP;
            std::vector<float> h_ref(h_end, 0.0f);
            for (uint32_t r = 0; r < h_end; ++r) {
                double s1 = 0.0, s3 = 0.0;
                const float *r1 = w1.data() + size_t(r) * DS_DIM;
                const float *r3 = w3.data() + size_t(r) * DS_DIM;
                for (uint32_t k = 0; k < DS_DIM; ++k) {
                    s1 += double(x_f32[k]) * double(r1[k]);
                    s3 += double(x_f32[k]) * double(r3[k]);
                }
                const double silu1 = s1 / (1.0 + std::exp(-s1));
                h_ref[r] = float(silu1 * s3);
            }
            std::vector<float> y_ref(DS_DIM, 0.0f);
            for (uint32_t r = 0; r < DS_DIM; ++r) {
                double acc = 0.0;
                const float *r2 = w2.data() + size_t(r) * DS_MOE_HIDDEN;
                for (uint32_t k = 0; k < h_end; ++k) {
                    acc += double(h_ref[k]) * double(r2[k]);
                }
                y_ref[r] = float(acc);
            }

            // Warmup + timed run of DS_OP_UNIT_MXFP4_EXPERT
            uint32_t cyc_tot = 0u, cyc_eth = 0u;
            const int n_iters = sim_path ? 1 : 2;
            for (int iter = 0; iter < n_iters; ++iter) {
                for (size_t chip = 0; chip < nchips; ++chip) {
                    sess.write_l1(chip, lead[chip], DS_L1_X_ACT_ADDR, x_bf16.data(), x_bf16.size() * sizeof(uint16_t));
                }
                ++step_seq;
                DsStepMailbox cmd{};
                cmd.op = DS_OP_UNIT_MXFP4_EXPERT;
                cmd.unit_arg0 = uint32_t(slot_dram_addr);
                for (size_t r = 0; r < nchips; ++r) {
                    sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u,
                                  56u);
                    sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
                }
                if (!wait_done(sess, lead, nchips, step_seq, sim_path ? 120000 : 5000)) {
                    throw std::runtime_error("Timeout in DS_OP_UNIT_MXFP4_EXPERT");
                }
                cyc_tot = sess.read_l1_u32(0u, lead[0],
                                           DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, total_cycles)));
                cyc_eth = sess.read_l1_u32(0u, lead[0],
                                           DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, eth_cycles)));
            }

            std::vector<std::vector<float>> got(nchips, std::vector<float>(DS_DIM));
            double min_pcc = 1.0;
            float max_err = 0.0f;
            float max_chip_diff = 0.0f;
            for (size_t chip = 0; chip < nchips; ++chip) {
                sess.read_l1(chip, lead[chip], DS_L1_OUT_RING_ADDR, got[chip].data(), DS_DIM * sizeof(float));
                const double pcc = compute_pcc(got[chip].data(), y_ref.data(), DS_DIM);
                min_pcc = std::min(min_pcc, pcc);
                for (uint32_t i = 0; i < DS_DIM; ++i) {
                    max_err = std::max(max_err, std::fabs(got[chip][i] - y_ref[i]));
                    if (chip > 0) {
                        max_chip_diff = std::max(max_chip_diff, std::fabs(got[chip][i] - got[0][i]));
                    }
                }
            }
            if (!sim_path) {
                store.release(0u, &exp_id, 1u);
            }

            std::printf("[PASS] DS_OP_UNIT_MXFP4_EXPERT (0,102) %zu-chip SwiGLU%s: min_PCC=%.6f max_err=%.5f "
                        "chip_diff=%.6f cycles=%u (%.2f us, eth=%.2f us)\n",
                        nchips, sim_path ? "" : "+AR", min_pcc, max_err, max_chip_diff, cyc_tot,
                        double(cyc_tot) / 1350.0, double(cyc_eth) / 1350.0);
            std::printf("  first8 got:");
            for (uint32_t i = 0; i < 8u; ++i) {
                std::printf(" %+.5f", got[0][i]);
            }
            std::printf("\n  first8 ref:");
            for (uint32_t i = 0; i < 8u; ++i) {
                std::printf(" %+.5f", y_ref[i]);
            }
            std::printf("\n");
            if (min_pcc < 0.9999) {
                throw std::runtime_error("DS_OP_UNIT_MXFP4_EXPERT PCC < 0.9999!");
            }
            if (!sim_path && max_chip_diff > 1e-4f) {
                throw std::runtime_error("4-chip ERISC1 All-Reduce mismatch across chips!");
            }
        }

        // Clean shutdown
        ++step_seq;
        DsStepMailbox stop_cmd{};
        stop_cmd.op = DS_OP_STOP;
        for (size_t r = 0; r < nchips; ++r) {
            sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&stop_cmd) + 8u, 56u);
            sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
        }
        wait_done(sess, lead, nchips, step_seq, sim_path ? 10000 : 1000);
        if (!sim_path) {
            sess.stop_erisc1();
        }
        sess.close();
        std::printf("ALL DS-STAGE2 %zu-CHIP %s TESTS PASSED\n", nchips, sim_path ? "LIBTTSIM" : "SILICON");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
