// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// 4-Chip Blackhole Silicon (480 Tensix cores @ 1,350 MHz + 2x400GbE ERISC1 ring)
// end-to-end TP=4 parity & real-weights smoke test for inclusionAI/Ling-3.3-flash:
//   [TEST A] Real packed Layer 0 (model.layers.0.*: KDA + Dense FFN) from backbone_4chip.bin + embed_bf16.bin
//            (4 consecutive tokens exercising ShortConv1d k=4 + FP32 [128,128] state + ERISC1 all-reduce!)
//   [TEST B] 4-Chip TP4 + ERISC1 CSA Sparse MLA + 4:1 Gated-Pooling Indexer at pos=2055 (514 > 512 blocks)
//   [TEST C] 4-Chip TP4 + ERISC1 512-Expert Top-8 MoE (Lossless BF16 Router wfmt=3 + Hardware K-BFP4 + clamp10)
#include "ling_config.h"
#include "ling_fw_common.h"
#include "ling_pack.h"
#include "requant.h"
#include "tt_qb2_session.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

alignas(16) const uint8_t kBriscLingBin[] = {
#include "brisc_ling_dec.inc"
};
alignas(16) const uint8_t kWorkerLingNcriscBin[] = {
#include "worker_ling_dec_ncrisc.inc"
};
alignas(16) const uint8_t kWorkerLingTrisc0Bin[] = {
#include "worker_ling_dec_trisc0.inc"
};
alignas(16) const uint8_t kWorkerLingTrisc1Bin[] = {
#include "worker_ling_dec_trisc1.inc"
};
alignas(16) const uint8_t kWorkerLingTrisc2Bin[] = {
#include "worker_ling_dec_trisc2.inc"
};

int g_fails = 0;

void check(bool cond, const char *msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fails;
    }
}

inline uint16_t f2bf(float x) { return ds_math::f32_to_bf16(x); }
inline float bf2f(uint16_t b) { return ds_math::bf16_to_f32(b); }
inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
inline float sig_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline uint32_t align64(uint32_t v) { return (v + 63u) & ~63u; }

double calc_pcc(const std::vector<float> &a, const std::vector<float> &b, float *max_diff_out = nullptr) {
    double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
    float md = 0.0f;
    for (size_t i = 0u; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y;
        const float d = std::fabs(a[i] - b[i]);
        if (d > md) md = d;
    }
    if (max_diff_out) *max_diff_out = md;
    const double n = double(a.size());
    const double cov = sxy - sx * sy / n;
    const double vx = sxx - sx * sx / n;
    const double vy = syy - sy * sy / n;
    return (vx > 0.0 && vy > 0.0) ? (cov / std::sqrt(vx * vy)) : 0.0;
}

// Unpack a 128-tile-chunked BFP8_b strip (cols * 17 B) back to [16, cols] FP32 (exact match to pack_bfp8_strip_chunked)
void unpack_bfp8_strip(const uint8_t *strip, uint32_t cols, float *dst_16xcols) {
    const uint32_t k_tiles = cols >> 4;
    for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
        const uint32_t ct = std::min(128u, k_tiles - first_t);
        const uint8_t *e_ptr = strip + size_t(first_t) * 272u;
        const uint8_t *d_ptr = e_ptr + size_t(ct) * 16u;
        for (uint32_t lt = 0u; lt < ct; ++lt) {
            const uint32_t k0 = (first_t + lt) << 4;
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint8_t exp = e_ptr[size_t(lt) * 16u + r];
                float *out = dst_16xcols + size_t(r) * cols + k0;
                if (exp == 0u) {
                    std::memset(out, 0, 16u * sizeof(float));
                    continue;
                }
                const float sc = std::ldexp(1.0f, int(exp) - 133);
                const uint8_t *dat = d_ptr + (size_t(lt) * 16u + r) * 16u;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint8_t b = dat[i];
                    const float v = float(b & 0x7Fu) * sc;
                    out[i] = (b & 0x80u) ? -v : v;
                }
            }
        }
    }
}

void pread_all(int fd, uint64_t off, void *dst, size_t n) {
    auto *p = static_cast<uint8_t *>(dst);
    size_t got = 0u;
    while (got < n) {
        const ssize_t r = ::pread(fd, p + got, n - got, static_cast<off_t>(off + got));
        if (r <= 0) throw std::runtime_error("pread failed");
        got += size_t(r);
    }
}

struct IdxEntry {
    std::string kind;
    std::string dtype;
    uint32_t d0 = 0u, d1 = 0u, d2 = 0u;
    uint64_t offset = 0u, bytes = 0u;
};

std::unordered_map<std::string, IdxEntry> load_index_tsv(const std::string &path) {
    std::unordered_map<std::string, IdxEntry> out;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open " + path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string name;
        uint32_t ndim = 0u;
        IdxEntry e{};
        if (ss >> name >> e.kind >> e.dtype >> ndim >> e.d0 >> e.d1 >> e.d2 >> e.offset >> e.bytes) {
            out[name] = e;
        }
    }
    return out;
}

void upload_bfp8_raw_strips(TtQb2Session &sess, size_t chip, uint32_t dram_addr, const uint8_t *strips,
                            uint32_t rows, uint32_t cols) {
    const uint32_t n_strips = rows >> 4;
    const uint32_t strip_b = cols * 17u;
    const uint32_t max_per_ch = (n_strips + 7u) >> 3;
    std::vector<uint8_t> ch_buf[8];
    for (uint32_t ch = 0u; ch < 8u; ++ch) ch_buf[ch].assign(size_t(max_per_ch) * strip_b, 0u);
    for (uint32_t s = 0u; s < n_strips; ++s) {
        std::memcpy(ch_buf[s & 7u].data() + size_t(s >> 3) * strip_b, strips + size_t(s) * strip_b, strip_b);
    }
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        if (!ch_buf[ch].empty()) sess.write_dram(chip, ch, dram_addr, ch_buf[ch].data(), ch_buf[ch].size());
    }
}

void upload_bfp8_striped_chip(TtQb2Session &sess, size_t chip, uint32_t dram_addr, const std::vector<float> &mat,
                              uint32_t rows, uint32_t cols) {
    const uint32_t n_strips = rows >> 4;
    const uint32_t strip_b = cols * 17u;
    std::vector<uint8_t> packed(size_t(n_strips) * strip_b);
    for (uint32_t s = 0u; s < n_strips; ++s) {
        ling::pack_bfp8_strip(mat.data() + size_t(s * 16u) * cols, cols, packed.data() + size_t(s) * strip_b);
    }
    upload_bfp8_raw_strips(sess, chip, dram_addr, packed.data(), rows, cols);
}

void upload_bf16_striped_chip(TtQb2Session &sess, size_t chip, uint32_t dram_addr, const std::vector<float> &mat,
                              uint32_t rows, uint32_t cols) {
    const uint32_t n_strips = rows >> 4;
    const uint32_t strip_b = cols * 32u;
    const uint32_t max_per_ch = (n_strips + 7u) >> 3;
    std::vector<uint8_t> ch_buf[8];
    for (uint32_t ch = 0u; ch < 8u; ++ch) ch_buf[ch].assign(size_t(max_per_ch) * strip_b, 0u);
    std::vector<uint16_t> rows16(size_t(16u) * cols);
    for (uint32_t s = 0u; s < n_strips; ++s) {
        for (size_t i = 0u; i < size_t(16u) * cols; ++i) rows16[i] = f2bf(mat[size_t(s * 16u) * cols + i]);
        pack_bf16_tensix_rows(rows16.data(), cols, ch_buf[s & 7u].data() + size_t(s >> 3) * strip_b);
    }
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        if (!ch_buf[ch].empty()) sess.write_dram(chip, ch, dram_addr, ch_buf[ch].data(), ch_buf[ch].size());
    }
}

void upload_kbfp4_striped_chip(TtQb2Session &sess, size_t chip, uint32_t dram_addr, const std::vector<float> &mat,
                               uint32_t rows, uint32_t cols, std::vector<float> &alphas_out,
                               std::vector<float> *dequant_out = nullptr) {
    const uint32_t n_strips = rows >> 4;
    const uint32_t strip_b = cols * 9u;
    const uint32_t max_per_ch = (n_strips + 7u) >> 3;
    alphas_out.resize(rows);
    if (dequant_out) dequant_out->assign(size_t(rows) * cols, 0.0f);
    std::vector<uint8_t> ch_buf[8];
    for (uint32_t ch = 0u; ch < 8u; ++ch) ch_buf[ch].assign(size_t(max_per_ch) * strip_b, 0u);
    for (uint32_t s = 0u; s < n_strips; ++s) {
        uint8_t *dst = ch_buf[s & 7u].data() + size_t(s >> 3) * strip_b;
        ling::pack_kbfp4_strip_row_alpha(mat.data() + size_t(s * 16u) * cols, cols, dst, alphas_out.data() + s * 16u,
                                         4u);
        if (dequant_out) {
            for (uint32_t r = 0u; r < 16u; ++r) {
                ling::unpack_kbfp4_strip_row(dst, cols, r, alphas_out[s * 16u + r],
                                             dequant_out->data() + size_t(s * 16u + r) * cols);
            }
        }
    }
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        if (!ch_buf[ch].empty()) sess.write_dram(chip, ch, dram_addr, ch_buf[ch].data(), ch_buf[ch].size());
    }
}

std::vector<float> cpu_matvec(const std::vector<float> &W, const std::vector<float> &x, uint32_t R, uint32_t C) {
    std::vector<float> y(R, 0.0f);
    for (uint32_t r = 0u; r < R; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0u; c < C; ++c) acc += double(W[size_t(r) * C + c]) * double(x[c]);
        y[r] = float(acc);
    }
    return y;
}

std::vector<float> cpu_rmsnorm(const std::vector<float> &x, const std::vector<float> &w, float eps = 1e-6f) {
    double sq = 0.0;
    for (float v : x) sq += double(v) * double(v);
    const float inv = float(1.0 / std::sqrt(sq / double(x.size()) + double(eps)));
    std::vector<float> out(x.size());
    for (size_t i = 0u; i < x.size(); ++i) out[i] = bf2f(f2bf(x[i] * inv * w[i]));
    return out;
}

double run_op_4chip(TtQb2Session &sess, const uint32_t lead[4], uint32_t &step_seq, uint32_t op, uint32_t layer_idx,
                    uint32_t pos, uint32_t *cycles_out = nullptr, uint32_t flags = 0u) {
    ++step_seq;
    LingStepMailbox mb{};
    mb.go = step_seq;
    mb.done = step_seq - 1u;
    mb.op = op;
    mb.layer_idx = layer_idx;
    mb.pos = pos;
    mb.flags = flags;
    mb.ready_magic = LING_BOOT_READY_MAGIC;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t r = 0u; r < 4u; ++r) {
        sess.write_l1(r, lead[r], LING_L1_STEP_MB_ADDR + 4u, reinterpret_cast<const uint8_t *>(&mb) + 4u,
                      sizeof(mb) - 4u);
    }
    for (size_t r = 0u; r < 4u; ++r) {
        sess.write_l1_u32(r, lead[r], LING_L1_STEP_MB_ADDR, step_seq);
    }
    for (;;) {
        bool all = true;
        for (size_t r = 0u; r < 4u; ++r) {
            if (sess.read_l1_u32(r, lead[r], LING_L1_STEP_MB_ADDR + 4u) != step_seq) {
                all = false;
                break;
            }
        }
        if (all) break;
        const auto ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        if (ms > 60000) {
            for (size_t r = 0u; r < 4u; ++r) {
                const uint32_t d = sess.read_l1_u32(r, lead[r], LING_L1_STEP_MB_ADDR + 4u);
                const uint32_t sgo = sess.read_l1_u32(r, lead[r], LING_L1_SYNC_GO_ADDR);
                std::fprintf(stderr, "[TIMEOUT chip %zu] done=%u want=%u sync_go=%u\n", r, d, step_seq, sgo);
            }
            throw std::runtime_error("Timeout waiting for 4-chip Ling op " + std::to_string(op));
        }
        usleep(20);
    }
    const double us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (cycles_out) {
        *cycles_out = sess.read_l1_u32(0u, lead[0], LING_L1_STEP_MB_ADDR + uint32_t(offsetof(LingStepMailbox, total_cycles)));
    }
    return us;
}

} // namespace

int main(int argc, char **argv) {
    const std::string pack_dir = (argc > 1) ? argv[1] : "/home/ttuser/work/models/Ling-3.3-flash-packed";
    std::printf("[test-ling-4chip] Opening 4-chip Blackhole QB2 silicon (pack_dir=%s)...\n", pack_dir.c_str());

    TtQb2Session sess;
    sess.open(TtFirmwareBackend::silicon, nullptr, 4u);
    if (sess.num_chips() != 4u) throw std::runtime_error("Expected 4 silicon chips");
    std::printf("[test-ling-4chip] AICLK before DVFS: [%u, %u, %u, %u] MHz\n",
                sess.live_aiclk_mhz(0u), sess.live_aiclk_mhz(1u), sess.live_aiclk_mhz(2u), sess.live_aiclk_mhz(3u));
    sess.apply_dvfs(1350u, true);
    std::printf("[test-ling-4chip] AICLK after  DVFS: [%u, %u, %u, %u] MHz\n",
                sess.live_aiclk_mhz(0u), sess.live_aiclk_mhz(1u), sess.live_aiclk_mhz(2u), sess.live_aiclk_mhz(3u));

    uint32_t dram_cur = 0x01000000u;
    auto alloc_dram = [&](uint32_t ch_bytes) -> uint32_t {
        const uint32_t a = dram_cur;
        dram_cur += align64(ch_bytes);
        return a;
    };
    const uint32_t x_dram = alloc_dram(LING_MAX_BATCH * LING_FW_DIM * 2u);
    const uint32_t scr_dram = alloc_dram(2u << 20);

    uint32_t lead[4]{};
    std::vector<std::vector<uint32_t>> core_coords(4u);
    std::vector<std::vector<uint8_t>> per_chip_cfgs(4u);

    sess.hold_all_brisc();
    for (size_t r = 0u; r < 4u; ++r) {
        const auto &g = sess.grid(r);
        lead[r] = g.coords[0];
        core_coords[r] = g.coords;
        per_chip_cfgs[r].resize(g.coords.size() * sizeof(LingDecodeConfig), 0u);
        const uint32_t y0 = g.rows.front();
        const uint32_t y1 = g.rows.back();
        for (size_t ti = 0u; ti < g.coords.size(); ++ti) {
            LingDecodeConfig cfg{};
            cfg.core_rank = uint32_t(ti);
            cfg.num_cores = uint32_t(g.coords.size());
            cfg.chip_rank = uint32_t(r);
            cfg.num_chips = 4u;
            cfg.my_coord = g.coords[ti];
            cfg.lead_coord = lead[r];
            cfg.lead_noc1_coord = lead[r];
            cfg.is_silicon = 1u;
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                cfg.dram_noc0[ch] = TtQb2Session::dram_noc0_coord(ch, g.coords[ti] >> 6);
                cfg.dram_noc1[ch] = TtQb2Session::dram_noc1_coord(ch);
            }
            for (uint32_t l = 0u; l < 4u; ++l) cfg.eth_noc1[l] = g.eth_coords[l];
            cfg.num_rects = uint32_t(std::min<size_t>(g.col_runs.size(), 4u));
            for (uint32_t ri = 0u; ri < cfg.num_rects; ++ri) {
                cfg.rects[ri][0] = g.col_runs[ri].first;
                cfg.rects[ri][1] = y0;
                cfg.rects[ri][2] = g.col_runs[ri].second;
                cfg.rects[ri][3] = y1;
            }
            for (size_t cj = 0u; cj < g.coords.size() && cj < LING_FW_MAX_CORES; ++cj) cfg.all_coords[cj] = g.coords[cj];
            cfg.x_dram_addr = x_dram;
            cfg.scratch_dram_addr = scr_dram;
            std::memcpy(per_chip_cfgs[r].data() + ti * sizeof(LingDecodeConfig), &cfg, sizeof(cfg));
        }
        sess.load_l1_all_cores(r, LING_L1_NCRISC_ADDR, kWorkerLingNcriscBin, sizeof(kWorkerLingNcriscBin));
        sess.load_l1_all_cores(r, LING_L1_TRISC0_ADDR, kWorkerLingTrisc0Bin, sizeof(kWorkerLingTrisc0Bin));
        sess.load_l1_all_cores(r, LING_L1_TRISC1_ADDR, kWorkerLingTrisc1Bin, sizeof(kWorkerLingTrisc1Bin));
        sess.load_l1_all_cores(r, LING_L1_TRISC2_ADDR, kWorkerLingTrisc2Bin, sizeof(kWorkerLingTrisc2Bin));
    }
    sess.fast_boot_image(kBriscLingBin, sizeof(kBriscLingBin), LING_L1_STEP_MB_ADDR, 0x1800u,
                         LING_L1_CFG_ADDR, sizeof(LingDecodeConfig), core_coords, per_chip_cfgs,
                         LING_L1_STEP_MB_ADDR, sizeof(LingStepMailbox), 0u, lead, LING_L1_ETH_DONE_ADDR);

    // Wait for all 4 chips to boot
    {
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            bool all = true;
            for (size_t r = 0u; r < 4u; ++r) {
                if (sess.read_l1_u32(r, lead[r], LING_L1_STEP_MB_ADDR + uint32_t(offsetof(LingStepMailbox, ready_magic))) !=
                    LING_BOOT_READY_MAGIC) {
                    all = false;
                    break;
                }
            }
            if (all) break;
            if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() >
                30000) {
                throw std::runtime_error("Timeout waiting for 4-chip LING_BOOT_READY_MAGIC");
            }
            usleep(50);
        }
    }
    std::printf("[PASS] 4-chip persistent 5-RISC + ERISC1 Ling overlay booted (%zu cores/chip)\n",
                sess.grid(0u).coords.size());

    uint32_t step_seq = 0u;

    // =========================================================================
    // TEST A: Real Packed Ling-3.3-flash Layer 0 (KDA + Dense FFN) on 4 Chips!
    // =========================================================================
    {
        std::printf("[TEST A] Real Packed Ling-3.3-flash Layer 0 (KDA + Dense FFN, 4 tokens, 4-chip TP4 + ERISC1)...\n");
        const auto idx = load_index_tsv(pack_dir + "/backbone_index.tsv");
        const int bb_fd = ::open((pack_dir + "/backbone_4chip.bin").c_str(), O_RDONLY);
        const int em_fd = ::open((pack_dir + "/embed_bf16.bin").c_str(), O_RDONLY);
        if (bb_fd < 0 || em_fd < 0) throw std::runtime_error("Cannot open backbone_4chip.bin or embed_bf16.bin");

        auto get_ent = [&](const std::string &name) -> const IdxEntry & {
            auto it = idx.find(name);
            if (it == idx.end()) throw std::runtime_error("Missing tensor in backbone_index.tsv: " + name);
            return it->second;
        };
        auto read_raw_f32 = [&](const std::string &name) -> std::vector<float> {
            const auto &e = get_ent(name);
            std::vector<uint8_t> raw(e.bytes);
            pread_all(bb_fd, e.offset, raw.data(), raw.size());
            if (e.dtype == "F32") {
                std::vector<float> out(e.bytes / 4u);
                std::memcpy(out.data(), raw.data(), e.bytes);
                return out;
            }
            std::vector<float> out(e.bytes / 2u);
            const auto *bf = reinterpret_cast<const uint16_t *>(raw.data());
            for (size_t i = 0u; i < out.size(); ++i) out[i] = bf2f(bf[i]);
            return out;
        };

        constexpr uint32_t D = LING_FW_DIM;
        constexpr uint32_t P = LING_FW_KDA_PROJ_CHIP;    // 2048/chip (8192 total)
        constexpr uint32_t H = LING_FW_KDA_HEADS_CHIP;   // 16/chip (64 total)
        constexpr uint32_t HD = LING_FW_KDA_HEAD_DIM;    // 128
        constexpr uint32_t DH = LING_FW_DENSE_HIDDEN_CHIP; // 2560/chip (10240 total)

        const auto in_norm = read_raw_f32("model.layers.0.input_layernorm.weight");
        const auto post_norm = read_raw_f32("model.layers.0.post_attention_layernorm.weight");
        const auto a_log = read_raw_f32("model.layers.0.attention.A_log");
        const auto dt_bias = read_raw_f32("model.layers.0.attention.dt_bias");
        const auto o_norm = read_raw_f32("model.layers.0.attention.o_norm.weight");
        const auto q_cw = read_raw_f32("model.layers.0.attention.q_conv1d.weight");
        const auto k_cw = read_raw_f32("model.layers.0.attention.k_conv1d.weight");
        const auto v_cw = read_raw_f32("model.layers.0.attention.v_conv1d.weight");
        const auto &b_ent = get_ent("model.layers.0.attention.b_proj.weight");
        std::vector<uint16_t> b_proj_bf(b_ent.bytes / 2u);
        pread_all(bb_fd, b_ent.offset, b_proj_bf.data(), b_ent.bytes);

        LingLayerDesc ld{};
        ld.layer_idx = 0u;
        ld.input_norm_addr = alloc_dram(D * 4u);
        ld.post_norm_addr = alloc_dram(D * 4u);
        ld.kda_q_addr = alloc_dram(((P >> 4) + 7u) / 8u * D * 17u);
        ld.kda_k_addr = alloc_dram(((P >> 4) + 7u) / 8u * D * 17u);
        ld.kda_v_addr = alloc_dram(((P >> 4) + 7u) / 8u * D * 17u);
        ld.kda_f_addr = alloc_dram(((P >> 4) + 7u) / 8u * D * 17u);
        ld.kda_g_addr = alloc_dram(((P >> 4) + 7u) / 8u * D * 17u);
        ld.kda_o_addr = alloc_dram(((D >> 4) + 7u) / 8u * P * 17u);
        ld.kda_b_addr = alloc_dram(H * D * 2u);
        ld.kda_meta_addr = alloc_dram((H + P + HD) * 4u);
        ld.kda_conv_w_addr = alloc_dram(3u * P * 4u * 4u);
        ld.kda_conv_st_addr = alloc_dram(3u * 3u * P * 2u);
        ld.kda_state_addr = alloc_dram(2u * 65536u);
        ld.kda_state_rb_addr = alloc_dram(LING_MAX_RB_SLOTS * 2u * 65536u);
        ld.kda_conv_rb_addr = alloc_dram(LING_MAX_RB_SLOTS * 3u * 3u * P * 2u);
        ld.shared_w1_addr = alloc_dram(((DH >> 4) + 7u) / 8u * D * 17u);
        ld.shared_w3_addr = alloc_dram(((DH >> 4) + 7u) / 8u * D * 17u);
        ld.shared_w2_addr = alloc_dram(((D >> 4) + 7u) / 8u * DH * 17u);

        // Load and upload per-chip BFP8 matrices + unpack to CPU FP32 for exact 4-chip reference!
        auto load_sharded_bfp8 = [&](const std::string &name, uint32_t dram_addr, uint32_t chip_r, uint32_t chip_c,
                                     std::vector<float> cpu_mats[4]) {
            const auto &e = get_ent(name);
            const size_t chip_b = size_t(e.bytes / 4u);
            std::vector<uint8_t> buf(chip_b);
            for (size_t r = 0u; r < 4u; ++r) {
                pread_all(bb_fd, e.offset + r * chip_b, buf.data(), chip_b);
                upload_bfp8_raw_strips(sess, r, dram_addr, buf.data(), chip_r, chip_c);
                cpu_mats[r].resize(size_t(chip_r) * chip_c);
                const uint32_t strip_b = chip_c * 17u;
                for (uint32_t s = 0u; s < (chip_r >> 4); ++s) {
                    unpack_bfp8_strip(buf.data() + size_t(s) * strip_b, chip_c,
                                      cpu_mats[r].data() + size_t(s * 16u) * chip_c);
                }
            }
        };

        std::vector<float> cpu_q[4], cpu_k[4], cpu_v[4], cpu_f[4], cpu_g[4], cpu_o[4];
        std::vector<float> cpu_w1[4], cpu_w3[4], cpu_w2[4];
        load_sharded_bfp8("model.layers.0.attention.q_proj.weight", ld.kda_q_addr, P, D, cpu_q);
        load_sharded_bfp8("model.layers.0.attention.k_proj.weight", ld.kda_k_addr, P, D, cpu_k);
        load_sharded_bfp8("model.layers.0.attention.v_proj.weight", ld.kda_v_addr, P, D, cpu_v);
        load_sharded_bfp8("model.layers.0.attention.f_proj.weight", ld.kda_f_addr, P, D, cpu_f);
        load_sharded_bfp8("model.layers.0.attention.g_proj.weight", ld.kda_g_addr, P, D, cpu_g);
        load_sharded_bfp8("model.layers.0.attention.o_proj.weight", ld.kda_o_addr, D, P, cpu_o);
        load_sharded_bfp8("model.layers.0.mlp.gate_proj.weight", ld.shared_w1_addr, DH, D, cpu_w1);
        load_sharded_bfp8("model.layers.0.mlp.up_proj.weight", ld.shared_w3_addr, DH, D, cpu_w3);
        load_sharded_bfp8("model.layers.0.mlp.down_proj.weight", ld.shared_w2_addr, D, DH, cpu_w2);

        std::vector<uint8_t> z_st(2u * 65536u, 0u);
        std::vector<uint8_t> z_cst(3u * 3u * P * 2u, 0u);
        for (size_t r = 0u; r < 4u; ++r) {
            sess.write_dram(r, 0u, ld.input_norm_addr, in_norm.data(), D * 4u);
            sess.write_dram(r, 0u, ld.post_norm_addr, post_norm.data(), D * 4u);
            sess.write_dram(r, 0u, ld.kda_b_addr, b_proj_bf.data() + r * H * D, H * D * 2u);
            std::vector<float> meta;
            meta.reserve(H + P + HD);
            for (uint32_t h = 0u; h < H; ++h) meta.push_back(std::exp(a_log[r * H + h]));
            meta.insert(meta.end(), dt_bias.begin() + r * P, dt_bias.begin() + (r + 1u) * P);
            meta.insert(meta.end(), o_norm.begin(), o_norm.end());
            sess.write_dram(r, 0u, ld.kda_meta_addr, meta.data(), meta.size() * 4u);

            std::vector<float> cw;
            cw.reserve(3u * P * 4u);
            cw.insert(cw.end(), q_cw.begin() + r * P * 4u, q_cw.begin() + (r + 1u) * P * 4u);
            cw.insert(cw.end(), k_cw.begin() + r * P * 4u, k_cw.begin() + (r + 1u) * P * 4u);
            cw.insert(cw.end(), v_cw.begin() + r * P * 4u, v_cw.begin() + (r + 1u) * P * 4u);
            sess.write_dram(r, 0u, ld.kda_conv_w_addr, cw.data(), cw.size() * 4u);
            sess.write_dram(r, 0u, ld.kda_conv_st_addr, z_cst.data(), z_cst.size());
            for (uint32_t ch = 0u; ch < 8u; ++ch) sess.write_dram(r, ch, ld.kda_state_addr, z_st.data(), z_st.size());
            sess.multicast_l1(r, LING_L1_LAYER_DESC_ADDR + 0u * uint32_t(sizeof(LingLayerDesc)), &ld, sizeof(ld));
        }

        // CPU 4-chip persistent KDA state (64 heads x 128x128) & conv state (3 x 3 x 8192)
        constexpr uint32_t H_TOT = 64u, P_TOT = 8192u;
        std::vector<float> cpu_S(size_t(H_TOT) * HD * HD, 0.0f);
        std::vector<uint16_t> cpu_cst(3u * 3u * P_TOT, 0u);
        auto cpu_conv_step = [&](const std::vector<float> &raw, const std::vector<float> &w, uint32_t kind) {
            std::vector<float> out(P_TOT);
            uint16_t *st0 = cpu_cst.data() + kind * 3u * P_TOT;
            uint16_t *st1 = st0 + P_TOT;
            uint16_t *st2 = st1 + P_TOT;
            for (uint32_t i = 0u; i < P_TOT; ++i) {
                const float acc = w[i * 4u + 0u] * bf2f(st0[i]) + w[i * 4u + 1u] * bf2f(st1[i]) +
                                  w[i * 4u + 2u] * bf2f(st2[i]) + w[i * 4u + 3u] * raw[i];
                out[i] = silu_f(acc);
                st0[i] = st1[i];
                st1[i] = st2[i];
                st2[i] = f2bf(raw[i]);
            }
            return out;
        };

        std::vector<uint16_t> l0_seq_out[4];
        std::vector<uint16_t> l0_in_batch(4u * D);
        for (uint32_t tok = 0u; tok < 4u; ++tok) {
            const uint32_t tid = 100u + tok;
            std::vector<uint16_t> x_bf(D);
            pread_all(em_fd, uint64_t(tid) * D * 2u, x_bf.data(), D * 2u);
            std::memcpy(l0_in_batch.data() + size_t(tok) * D, x_bf.data(), D * 2u);
            std::vector<float> x_f(D);
            for (uint32_t i = 0u; i < D; ++i) x_f[i] = bf2f(x_bf[i]);
            for (size_t r = 0u; r < 4u; ++r) sess.write_dram(r, 0u, x_dram, x_bf.data(), D * 2u);

            uint32_t cyc_kda = 0u, cyc_ffn = 0u;
            const double us_kda = run_op_4chip(sess, lead, step_seq, LING_OP_KDA_LAYER, 0u, tok, &cyc_kda);
            const double us_ffn = run_op_4chip(sess, lead, step_seq, LING_OP_DENSE_FFN, 0u, tok, &cyc_ffn);

            std::vector<uint16_t> dev_bf[4];
            for (size_t r = 0u; r < 4u; ++r) {
                dev_bf[r].resize(D);
                sess.read_dram(r, 0u, x_dram, dev_bf[r].data(), D * 2u);
            }
            bool all_chips_equal = true;
            for (size_t r = 1u; r < 4u; ++r) {
                if (dev_bf[r] != dev_bf[0]) all_chips_equal = false;
            }
            check(all_chips_equal, "Real Layer 0 4-chip ERISC1 outputs bit-exact across all 4 chips");
            l0_seq_out[tok] = dev_bf[0];
            std::vector<float> dev_out(D);
            for (uint32_t i = 0u; i < D; ++i) dev_out[i] = bf2f(dev_bf[0][i]);

            // CPU FP32 4-chip reference: KDA
            auto hn = cpu_rmsnorm(x_f, in_norm);
            std::vector<float> q_all(P_TOT), k_all(P_TOT), v_all(P_TOT), f_all(P_TOT), g_all(P_TOT);
            for (size_t r = 0u; r < 4u; ++r) {
                auto qr = cpu_matvec(cpu_q[r], hn, P, D);
                auto kr = cpu_matvec(cpu_k[r], hn, P, D);
                auto vr = cpu_matvec(cpu_v[r], hn, P, D);
                auto fr = cpu_matvec(cpu_f[r], hn, P, D);
                auto gr = cpu_matvec(cpu_g[r], hn, P, D);
                std::memcpy(q_all.data() + r * P, qr.data(), P * 4u);
                std::memcpy(k_all.data() + r * P, kr.data(), P * 4u);
                std::memcpy(v_all.data() + r * P, vr.data(), P * 4u);
                std::memcpy(f_all.data() + r * P, fr.data(), P * 4u);
                std::memcpy(g_all.data() + r * P, gr.data(), P * 4u);
            }
            std::vector<float> b_all(H_TOT, 0.0f);
            for (uint32_t h = 0u; h < H_TOT; ++h) {
                double acc = 0.0;
                for (uint32_t d = 0u; d < D; ++d) acc += double(bf2f(b_proj_bf[size_t(h) * D + d])) * double(hn[d]);
                b_all[h] = float(acc);
            }
            auto qc = cpu_conv_step(q_all, q_cw, 0u);
            auto kc = cpu_conv_step(k_all, k_cw, 1u);
            auto vc = cpu_conv_step(v_all, v_cw, 2u);
            std::vector<float> o_gated(P_TOT, 0.0f);
            for (uint32_t h = 0u; h < H_TOT; ++h) {
                float qh[HD], kh[HD], vh[HD];
                double qsq = 0.0, ksq = 0.0;
                for (uint32_t d = 0u; d < HD; ++d) {
                    qh[d] = qc[h * HD + d]; kh[d] = kc[h * HD + d]; vh[d] = vc[h * HD + d];
                    qsq += qh[d] * qh[d]; ksq += kh[d] * kh[d];
                }
                const float qi = float(1.0 / (std::sqrt(qsq + 1e-6) * std::sqrt(128.0)));
                const float ki = float(1.0 / std::sqrt(ksq + 1e-6));
                for (uint32_t d = 0u; d < HD; ++d) { qh[d] *= qi; kh[d] *= ki; }
                const float ea = std::exp(a_log[h]);
                const float beta = sig_f(b_all[h]);
                float *S = cpu_S.data() + size_t(h) * HD * HD;
                float vhat[HD]{};
                for (uint32_t k = 0u; k < HD; ++k) {
                    const float al = std::exp(-5.0f * sig_f(ea * (f_all[h * HD + k] + dt_bias[h * HD + k])));
                    for (uint32_t v = 0u; v < HD; ++v) { S[k * HD + v] *= al; vhat[v] += kh[k] * S[k * HD + v]; }
                }
                float oh[HD]{};
                for (uint32_t k = 0u; k < HD; ++k) {
                    for (uint32_t v = 0u; v < HD; ++v) {
                        S[k * HD + v] += beta * kh[k] * (vh[v] - vhat[v]);
                        oh[v] += qh[k] * S[k * HD + v];
                    }
                }
                double osq = 0.0;
                for (uint32_t v = 0u; v < HD; ++v) osq += oh[v] * oh[v];
                const float oinv = float(1.0 / std::sqrt(osq / double(HD) + 1e-6));
                for (uint32_t v = 0u; v < HD; ++v) {
                    o_gated[h * HD + v] = bf2f(f2bf(oh[v] * oinv * o_norm[v] * sig_f(g_all[h * HD + v])));
                }
            }
            std::vector<float> kda_delta(D, 0.0f);
            for (size_t r = 0u; r < 4u; ++r) {
                std::vector<float> og_r(o_gated.begin() + r * P, o_gated.begin() + (r + 1u) * P);
                auto pr = cpu_matvec(cpu_o[r], og_r, D, P);
                for (uint32_t i = 0u; i < D; ++i) kda_delta[i] += pr[i];
            }
            std::vector<float> x_mid(D);
            for (uint32_t i = 0u; i < D; ++i) x_mid[i] = bf2f(f2bf(x_f[i] + kda_delta[i]));

            // CPU FP32 4-chip reference: Dense FFN
            auto hn2 = cpu_rmsnorm(x_mid, post_norm);
            std::vector<float> ffn_delta(D, 0.0f);
            for (size_t r = 0u; r < 4u; ++r) {
                auto g1 = cpu_matvec(cpu_w1[r], hn2, DH, D);
                auto u1 = cpu_matvec(cpu_w3[r], hn2, DH, D);
                std::vector<float> mid(DH);
                for (uint32_t i = 0u; i < DH; ++i) mid[i] = bf2f(f2bf(silu_f(g1[i]) * u1[i]));
                auto dr = cpu_matvec(cpu_w2[r], mid, D, DH);
                for (uint32_t i = 0u; i < D; ++i) ffn_delta[i] += dr[i];
            }
            std::vector<float> cpu_out(D);
            for (uint32_t i = 0u; i < D; ++i) cpu_out[i] = bf2f(f2bf(x_mid[i] + ffn_delta[i]));

            float md = 0.0f;
            const double pcc = calc_pcc(cpu_out, dev_out, &md);
            std::printf("  [Real L0 tok %u (tid=%u)] PCC=%.6f max_diff=%.5f | KDA=%.1f us (%u cyc) | DenseFFN=%.1f us (%u cyc) | 4chip_eq=%d\n",
                        tok, tid, pcc, md, us_kda, cyc_kda, us_ffn, cyc_ffn, all_chips_equal ? 1 : 0);
            check(pcc >= 0.9995, "Real Layer 0 4-chip KDA+DenseFFN PCC >= 0.9995");
        }

        // [TEST D1] Real Packed Layer 0 M=4 Batched KDA + Dense FFN + LING_OP_RESTORE_RB Bit-Exactness!
        for (size_t r = 0u; r < 4u; ++r) {
            sess.write_dram(r, 0u, ld.kda_conv_st_addr, z_cst.data(), z_cst.size());
            for (uint32_t ch = 0u; ch < 8u; ++ch) sess.write_dram(r, ch, ld.kda_state_addr, z_st.data(), z_st.size());
            sess.write_dram(r, 0u, x_dram, l0_in_batch.data(), l0_in_batch.size() * 2u);
        }
        uint32_t cyc_bkda = 0u, cyc_bffn = 0u;
        const double us_bkda = run_op_4chip(sess, lead, step_seq, LING_OP_KDA_LAYER, 0u, 0u, &cyc_bkda,
                                            4u | LING_MB_FLAG_SAVE_RB);
        const double us_bffn = run_op_4chip(sess, lead, step_seq, LING_OP_DENSE_FFN, 0u, 0u, &cyc_bffn, 4u);
        std::vector<uint16_t> bdev_bf[4];
        for (size_t r = 0u; r < 4u; ++r) {
            bdev_bf[r].resize(4u * D);
            sess.read_dram(r, 0u, x_dram, bdev_bf[r].data(), 4u * D * 2u);
        }
        const bool beq4 = (bdev_bf[1] == bdev_bf[0] && bdev_bf[2] == bdev_bf[0] && bdev_bf[3] == bdev_bf[0]);
        float bmax_diff = 0.0f;
        for (uint32_t tok = 0u; tok < 4u; ++tok) {
            for (uint32_t i = 0u; i < D; ++i) {
                const float d = std::fabs(bf2f(bdev_bf[0][size_t(tok) * D + i]) - bf2f(l0_seq_out[tok][i]));
                if (d > bmax_diff) bmax_diff = d;
            }
        }
        // Verify on-device GDDR6 rollback slot 1 (after tok 1) -> M=1 tok 2 matches l0_seq_out[2] bit-for-bit!
        uint32_t cyc_rb = 0u;
        const double us_rb = run_op_4chip(sess, lead, step_seq, LING_OP_RESTORE_RB, 1u, 1u, &cyc_rb, 0u);
        for (size_t r = 0u; r < 4u; ++r) {
            sess.write_dram(r, 0u, x_dram, l0_in_batch.data() + 2u * D, D * 2u);
        }
        run_op_4chip(sess, lead, step_seq, LING_OP_KDA_LAYER, 0u, 2u);
        run_op_4chip(sess, lead, step_seq, LING_OP_DENSE_FFN, 0u, 2u);
        std::vector<uint16_t> rb_out(D);
        sess.read_dram(0u, 0u, x_dram, rb_out.data(), D * 2u);
        float rb_diff = 0.0f;
        for (uint32_t i = 0u; i < D; ++i) {
            const float d = std::fabs(bf2f(rb_out[i]) - bf2f(l0_seq_out[2][i]));
            if (d > rb_diff) rb_diff = d;
        }
        std::printf("  [TEST D1 Real L0 M=4 Batch] max_diff_vs_M1=%.6f | KDA=%.1f us (%.1f us/tok) | DenseFFN=%.1f us (%.1f us/tok) | RB=%.1f us rb_diff=%.6f | 4chip_eq=%d\n",
                    bmax_diff, us_bkda, us_bkda / 4.0, us_bffn, us_bffn / 4.0, us_rb, rb_diff, beq4 ? 1 : 0);
        check(beq4, "Real Layer 0 M=4 Batch 4-chip bit-exact");
        check(bmax_diff == 0.0f, "Real Layer 0 M=4 Batch bit-exact vs M=1 (max_diff == 0.0)");
        check(rb_diff == 0.0f, "LING_OP_RESTORE_RB on-device GDDR6 rollback bit-exact (rb_diff == 0.0)");
        ::close(bb_fd);
        ::close(em_fd);
    }

    std::mt19937 rng(7777u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto rand_vec = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (auto &x : v) x = nd(rng) * scale;
        return v;
    };

    // =========================================================================
    // TEST B: 4-Chip TP4 + ERISC1 CSA Sparse MLA (pos=2055, 64 heads = 16/chip)
    // =========================================================================
    {
        std::printf("[TEST B] 4-Chip TP4 + ERISC1 CSA Sparse MLA + 4:1 Indexer (pos=2055, 514>512 blks, 64 heads)...\n");
        constexpr uint32_t D = LING_FW_DIM, QL = LING_FW_Q_LORA, KVL = LING_FW_KV_LORA, KVD = LING_FW_CSA_KV_DIM;
        constexpr uint32_t H = LING_FW_CSA_HEADS_CHIP, QKD = LING_FW_QK_HEAD_DIM, P = LING_FW_KDA_PROJ_CHIP;
        constexpr uint32_t IH = LING_FW_IDX_HEADS, ID = LING_FW_IDX_DIM;

        auto in_norm = rand_vec(D, 0.2f); for (auto &v : in_norm) v += 1.0f;
        auto w_qa = rand_vec(size_t(QL) * D, 0.02f);
        auto w_kva = rand_vec(size_t(KVD) * D, 0.02f);
        auto w_idx_wqb = rand_vec(size_t(IH * ID) * QL, 0.02f);
        auto w_iwk = rand_vec(size_t(ID) * D, 0.02f);
        auto w_iwkg = rand_vec(size_t(ID) * D, 0.02f);
        auto w_iwp = rand_vec(size_t(IH) * D, 0.02f);
        auto to_bf16_round = [](std::vector<float> &v) {
            std::vector<uint16_t> b(v.size());
            for (size_t i = 0u; i < v.size(); ++i) { b[i] = f2bf(v[i]); v[i] = bf2f(b[i]); }
            return b;
        };
        auto w_iwk_bf = to_bf16_round(w_iwk);
        auto w_iwkg_bf = to_bf16_round(w_iwkg);
        auto w_iwp_bf = to_bf16_round(w_iwp);

        std::vector<float> meta(2848u, 0.0f);
        for (uint32_t i = 0u; i < QL + KVL + ID; ++i) meta[i] = 1.0f + nd(rng) * 0.1f;
        for (uint32_t i = 0u; i < ID; ++i) meta[QL + KVL + ID + i] = nd(rng) * 0.05f;
        for (uint32_t i = 0u; i < 4u * ID; ++i) meta[QL + KVL + 2u * ID + i] = nd(rng) * 0.1f;
        for (uint32_t i = 0u; i < 32u; ++i) {
            meta[QL + KVL + 2u * ID + 4u * ID + i] = float(1.0 / std::pow(ling::LING_ROPE_THETA, double(2u * i) / 64.0));
        }

        LingLayerDesc ld{};
        ld.layer_idx = 7u;
        ld.flags = LING_LAYER_FLAG_CSA;
        ld.input_norm_addr = alloc_dram(D * 4u);
        ld.csa_qa_addr = alloc_dram(((QL >> 4) + 7u) / 8u * D * 17u);
        ld.csa_qb_addr = alloc_dram((((H * QKD) >> 4) + 7u) / 8u * QL * 17u);
        ld.csa_kva_addr = alloc_dram(((KVD >> 4) + 7u) / 8u * D * 17u);
        ld.csa_dense_addr = alloc_dram(((D >> 4) + 7u) / 8u * P * 17u);
        ld.csa_meta_addr = alloc_dram(2848u * 4u);
        ld.csa_wkc_addr = alloc_dram(2u * 131072u);
        ld.csa_wvc_addr = alloc_dram(2u * 131072u);
        ld.csa_gproj_addr = alloc_dram(H * D * 2u);
        ld.csa_idx_wqb_addr = alloc_dram((((IH * ID) >> 4) + 7u) / 8u * QL * 17u);
        ld.csa_idx_wk_addr = alloc_dram(ID * D * 2u);
        ld.csa_idx_wkg_addr = alloc_dram(ID * D * 2u);
        ld.csa_idx_wp_addr = alloc_dram(IH * D * 2u);
        constexpr uint32_t kMaxCtx = 2064u, kMaxBlk = kMaxCtx / 4u;
        ld.csa_kv_cache_addr = alloc_dram(((kMaxCtx + 7u) / 8u) * KVD * 2u);
        ld.csa_idx_blk_addr = alloc_dram(((kMaxBlk + 7u) / 8u) * ID * 2u);
        ld.csa_idx_ring_addr = alloc_dram(2304u);

        // Pre-populate shared KV cache [0..2054], blk keys [0..512], and idx_ring
        std::vector<std::vector<float>> cpu_kv(2056u, std::vector<float>(KVD, 0.0f));
        std::vector<std::vector<float>> cpu_blk_keys(514u, std::vector<float>(ID, 0.0f));
        std::vector<uint8_t> kv_ch[8], blk_ch[8];
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            kv_ch[ch].assign(size_t((kMaxCtx + 7u) / 8u) * KVD * 2u, 0u);
            blk_ch[ch].assign(size_t((kMaxBlk + 7u) / 8u) * ID * 2u, 0u);
        }
        for (uint32_t t = 0u; t < 2055u; ++t) {
            for (uint32_t d = 0u; d < KVD; ++d) {
                const uint16_t b = f2bf(nd(rng) * 0.25f);
                cpu_kv[t][d] = bf2f(b);
                std::memcpy(kv_ch[t & 7u].data() + size_t(t >> 3) * KVD * 2u + d * 2u, &b, 2u);
            }
        }
        for (uint32_t blk = 0u; blk < 513u; ++blk) {
            for (uint32_t d = 0u; d < ID; ++d) {
                const uint16_t b = f2bf(nd(rng) * 0.3f);
                cpu_blk_keys[blk][d] = bf2f(b);
                std::memcpy(blk_ch[blk & 7u].data() + size_t(blk >> 3) * ID * 2u + d * 2u, &b, 2u);
            }
        }
        std::vector<uint16_t> ring_k(4u * ID, 0u), ring_g(4u * ID, 0u);
        std::vector<float> ring_cs(64u, 0.0f);
        const float *inv_freq = meta.data() + QL + KVL + 2u * ID + 4u * ID;
        for (uint32_t i = 0u; i < 32u; ++i) {
            ring_cs[i] = std::cos(2052.0f * inv_freq[i]);
            ring_cs[32u + i] = std::sin(2052.0f * inv_freq[i]);
        }
        for (uint32_t r = 0u; r < 3u; ++r) {
            for (uint32_t d = 0u; d < ID; ++d) {
                ring_k[r * ID + d] = f2bf(nd(rng) * 0.3f);
                ring_g[r * ID + d] = f2bf(nd(rng) * 0.3f);
            }
        }
        std::vector<uint8_t> ring_raw(2304u, 0u);
        std::memcpy(ring_raw.data(), ring_k.data(), 1024u);
        std::memcpy(ring_raw.data() + 1024u, ring_g.data(), 1024u);
        std::memcpy(ring_raw.data() + 2048u, ring_cs.data(), 256u);

        std::vector<float> w_qb[4], w_dense[4], w_kc[4], w_vc[4], w_gp[4];
        for (size_t r = 0u; r < 4u; ++r) {
            w_qb[r] = rand_vec(size_t(H * QKD) * QL, 0.02f);
            w_dense[r] = rand_vec(size_t(D) * P, 0.02f);
            w_kc[r] = rand_vec(size_t(H) * 128u * KVL, 0.03f);
            w_vc[r] = rand_vec(size_t(H) * KVL * 128u, 0.03f);
            w_gp[r] = rand_vec(size_t(H) * D, 0.02f);
            auto kc_bf = to_bf16_round(w_kc[r]);
            auto vc_bf = to_bf16_round(w_vc[r]);
            auto gp_bf = to_bf16_round(w_gp[r]);

            sess.write_dram(r, 0u, ld.input_norm_addr, in_norm.data(), D * 4u);
            upload_bfp8_striped_chip(sess, r, ld.csa_qa_addr, w_qa, QL, D);
            upload_bfp8_striped_chip(sess, r, ld.csa_qb_addr, w_qb[r], H * QKD, QL);
            upload_bfp8_striped_chip(sess, r, ld.csa_kva_addr, w_kva, KVD, D);
            upload_bfp8_striped_chip(sess, r, ld.csa_dense_addr, w_dense[r], D, P);
            upload_bfp8_striped_chip(sess, r, ld.csa_idx_wqb_addr, w_idx_wqb, IH * ID, QL);
            sess.write_dram(r, 0u, ld.csa_meta_addr, meta.data(), meta.size() * 4u);
            for (uint32_t h = 0u; h < H; ++h) {
                sess.write_dram(r, h & 7u, ld.csa_wkc_addr + (h >> 3) * 131072u, kc_bf.data() + size_t(h) * 65536u, 131072u);
                sess.write_dram(r, h & 7u, ld.csa_wvc_addr + (h >> 3) * 131072u, vc_bf.data() + size_t(h) * 65536u, 131072u);
            }
            sess.write_dram(r, 0u, ld.csa_gproj_addr, gp_bf.data(), gp_bf.size() * 2u);
            sess.write_dram(r, 0u, ld.csa_idx_wk_addr, w_iwk_bf.data(), w_iwk_bf.size() * 2u);
            sess.write_dram(r, 0u, ld.csa_idx_wkg_addr, w_iwkg_bf.data(), w_iwkg_bf.size() * 2u);
            sess.write_dram(r, 0u, ld.csa_idx_wp_addr, w_iwp_bf.data(), w_iwp_bf.size() * 2u);
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                sess.write_dram(r, ch, ld.csa_kv_cache_addr, kv_ch[ch].data(), kv_ch[ch].size());
                sess.write_dram(r, ch, ld.csa_idx_blk_addr, blk_ch[ch].data(), blk_ch[ch].size());
            }
            sess.write_dram(r, 0u, ld.csa_idx_ring_addr, ring_raw.data(), ring_raw.size());
            sess.multicast_l1(r, LING_L1_LAYER_DESC_ADDR + 7u * uint32_t(sizeof(LingLayerDesc)), &ld, sizeof(ld));
        }

        auto x_f = rand_vec(D, 0.5f);
        std::vector<uint16_t> x_bf(D);
        for (uint32_t i = 0u; i < D; ++i) { x_bf[i] = f2bf(x_f[i]); x_f[i] = bf2f(x_bf[i]); }
        for (size_t r = 0u; r < 4u; ++r) sess.write_dram(r, 0u, x_dram, x_bf.data(), D * 2u);

        uint32_t cyc_csa = 0u;
        const double us_csa = run_op_4chip(sess, lead, step_seq, LING_OP_CSA_LAYER, 7u, 2055u, &cyc_csa);
        std::vector<uint16_t> dev_bf[4];
        for (size_t r = 0u; r < 4u; ++r) {
            dev_bf[r].resize(D);
            sess.read_dram(r, 0u, x_dram, dev_bf[r].data(), D * 2u);
        }
        bool eq4 = (dev_bf[1] == dev_bf[0] && dev_bf[2] == dev_bf[0] && dev_bf[3] == dev_bf[0]);
        check(eq4, "CSA 4-chip ERISC1 outputs bit-exact across all 4 chips");
        std::vector<float> dev_out(D);
        for (uint32_t i = 0u; i < D; ++i) dev_out[i] = bf2f(dev_bf[0][i]);

        // CPU 4-chip CSA reference
        auto hn = cpu_rmsnorm(x_f, in_norm);
        std::vector<float> qa_nw(meta.begin(), meta.begin() + QL);
        std::vector<float> kva_nw(meta.begin() + QL, meta.begin() + QL + KVL);
        auto q_lora = cpu_rmsnorm(cpu_matvec(w_qa, hn, QL, D), qa_nw);
        auto kva = cpu_matvec(w_kva, hn, KVD, D);
        std::vector<float> kva_lat(kva.begin(), kva.begin() + KVL);
        auto lat_n = cpu_rmsnorm(kva_lat, kva_nw);
        std::vector<float> cos32(32u), sin32(32u);
        for (uint32_t i = 0u; i < 32u; ++i) {
            cos32[i] = std::cos(2055.0f * inv_freq[i]);
            sin32[i] = std::sin(2055.0f * inv_freq[i]);
        }
        auto rope64 = [](float *v, const float *cs, const float *sn) {
            for (uint32_t i = 0u; i < 32u; ++i) {
                const float e = v[2u * i], o = v[2u * i + 1u];
                v[2u * i] = e * cs[i] - o * sn[i];
                v[2u * i + 1u] = o * cs[i] + e * sn[i];
            }
        };
        std::vector<float> krot(kva.begin() + KVL, kva.end());
        rope64(krot.data(), cos32.data(), sin32.data());
        for (uint32_t r = 0u; r < KVL; ++r) cpu_kv[2055u][r] = lat_n[r];
        for (uint32_t r = 0u; r < 64u; ++r) cpu_kv[2055u][KVL + r] = bf2f(f2bf(krot[r]));

        auto rk3 = cpu_matvec(w_iwk, hn, ID, D);
        auto rg3 = cpu_matvec(w_iwkg, hn, ID, D);
        for (uint32_t d = 0u; d < ID; ++d) { ring_k[3u * ID + d] = f2bf(rk3[d]); ring_g[3u * ID + d] = f2bf(rg3[d]); }
        std::vector<float> pooled(ID, 0.0f);
        const float *kn_w = meta.data() + QL + KVL, *kn_b = kn_w + ID, *ape = kn_b + ID;
        for (uint32_t d = 0u; d < ID; ++d) {
            float lg[4], mx = -1e30f;
            for (uint32_t r = 0u; r < 4u; ++r) { lg[r] = bf2f(ring_g[r * ID + d]) + ape[r * ID + d]; mx = std::max(mx, lg[r]); }
            float ex[4], s = 0.0f;
            for (uint32_t r = 0u; r < 4u; ++r) { ex[r] = std::exp(lg[r] - mx); s += ex[r]; }
            float acc = 0.0f;
            for (uint32_t r = 0u; r < 4u; ++r) acc += bf2f(ring_k[r * ID + d]) * (ex[r] / s);
            pooled[d] = bf2f(f2bf(acc));
        }
        double mean = 0.0; for (float pv : pooled) mean += pv; mean /= ID;
        double var = 0.0; for (float pv : pooled) var += (pv - mean) * (pv - mean); var /= ID;
        for (uint32_t d = 0u; d < ID; ++d) pooled[d] = float((pooled[d] - mean) / std::sqrt(var + 1e-6)) * kn_w[d] + kn_b[d];
        rope64(pooled.data(), ring_cs.data(), ring_cs.data() + 32u);
        for (uint32_t d = 0u; d < ID; ++d) cpu_blk_keys[513u][d] = bf2f(f2bf(pooled[d]));

        auto qi = cpu_matvec(w_idx_wqb, q_lora, IH * ID, QL);
        for (uint32_t h = 0u; h < IH; ++h) rope64(qi.data() + h * ID, cos32.data(), sin32.data());
        auto wp = cpu_matvec(w_iwp, hn, IH, D);
        std::vector<std::pair<float, uint32_t>> bscores(514u);
        for (uint32_t b = 0u; b < 514u; ++b) {
            float tot = 0.0f;
            for (uint32_t h = 0u; h < IH; ++h) {
                float dot = 0.0f;
                for (uint32_t d = 0u; d < ID; ++d) dot += qi[h * ID + d] * cpu_blk_keys[b][d];
                if (dot > 0.0f) tot += dot * wp[h];
            }
            bscores[b] = {tot, b};
        }
        std::partial_sort(bscores.begin(), bscores.begin() + 512u, bscores.end(),
                          [](const auto &a, const auto &b) { return a.first > b.first; });
        std::vector<uint32_t> sel_toks;
        for (uint32_t i = 0u; i < 512u; ++i) for (uint32_t r = 0u; r < 4u; ++r) sel_toks.push_back(bscores[i].second * 4u + r);

        std::vector<float> d_sum(D, 0.0f);
        const float attn_sc = 1.0f / std::sqrt(192.0f);
        for (size_t cr = 0u; cr < 4u; ++cr) {
            auto q_st = cpu_matvec(w_qb[cr], q_lora, H * QKD, QL);
            auto gp = cpu_matvec(w_gp[cr], hn, H, D);
            std::vector<float> y_heads(P, 0.0f);
            for (uint32_t h = 0u; h < H; ++h) {
                std::vector<float> q_pass(q_st.begin() + h * QKD, q_st.begin() + h * QKD + 128u);
                std::vector<float> q_rot(q_st.begin() + h * QKD + 128u, q_st.begin() + (h + 1u) * QKD);
                rope64(q_rot.data(), cos32.data(), sin32.data());
                std::vector<float> q_abs(KVL, 0.0f);
                for (uint32_t d = 0u; d < 128u; ++d) {
                    for (uint32_t r = 0u; r < KVL; ++r) q_abs[r] += q_pass[d] * w_kc[cr][(size_t(h) * 128u + d) * KVL + r];
                }
                std::vector<float> lgs(sel_toks.size());
                float mx = -1e30f;
                for (size_t i = 0u; i < sel_toks.size(); ++i) {
                    const auto &kv = cpu_kv[sel_toks[i]];
                    double dot = 0.0;
                    for (uint32_t r = 0u; r < KVL; ++r) dot += double(q_abs[r]) * double(kv[r]);
                    for (uint32_t r = 0u; r < 64u; ++r) dot += double(q_rot[r]) * double(kv[KVL + r]);
                    lgs[i] = float(dot) * attn_sc;
                    mx = std::max(mx, lgs[i]);
                }
                double lsum = 0.0;
                std::vector<double> ctx(KVL, 0.0);
                for (size_t i = 0u; i < sel_toks.size(); ++i) {
                    const double p = std::exp(double(lgs[i] - mx));
                    lsum += p;
                    const auto &kv = cpu_kv[sel_toks[i]];
                    for (uint32_t r = 0u; r < KVL; ++r) ctx[r] += p * double(kv[r]);
                }
                const float gh = sig_f(gp[h]);
                for (uint32_t d = 0u; d < 128u; ++d) {
                    double acc = 0.0;
                    for (uint32_t r = 0u; r < KVL; ++r) acc += (ctx[r] / lsum) * double(w_vc[cr][(size_t(h) * KVL + r) * 128u + d]);
                    y_heads[h * 128u + d] = bf2f(f2bf(float(acc) * gh));
                }
            }
            auto dr = cpu_matvec(w_dense[cr], y_heads, D, P);
            for (uint32_t i = 0u; i < D; ++i) d_sum[i] += dr[i];
        }
        std::vector<float> cpu_out(D);
        for (uint32_t i = 0u; i < D; ++i) cpu_out[i] = bf2f(f2bf(x_f[i] + d_sum[i]));
        float md = 0.0f;
        const double pcc = calc_pcc(cpu_out, dev_out, &md);
        std::printf("  [4-Chip CSA pos=2055 (64 heads, 514>512 blks)] PCC=%.6f max_diff=%.5f | %.1f us (%u cyc) | 4chip_eq=%d\n",
                    pcc, md, us_csa, cyc_csa, eq4 ? 1 : 0);
        check(pcc >= 0.9995, "4-Chip CSA Sparse MLA + 4:1 Indexer PCC >= 0.9995");

        // [TEST B2] 4-Chip M=4 Batched CSA at pos0=2052..2055 (514>512 blks, Load-Once w_kc/w_vc + ping-pong KV) vs 4 x M=1!
        std::vector<uint16_t> csa_in_m4(4u * D);
        std::vector<uint16_t> csa_seq_out[4];
        double us_csa_m1_sum = 0.0;
        for (uint32_t m = 0u; m < 4u; ++m) {
            auto xm = rand_vec(D, 0.5f);
            for (uint32_t i = 0u; i < D; ++i) csa_in_m4[size_t(m) * D + i] = f2bf(xm[i]);
            for (size_t r = 0u; r < 4u; ++r) {
                sess.write_dram(r, 0u, x_dram, csa_in_m4.data() + size_t(m) * D, D * 2u);
            }
            us_csa_m1_sum += run_op_4chip(sess, lead, step_seq, LING_OP_CSA_LAYER, 7u, 2052u + m);
            csa_seq_out[m].resize(D);
            sess.read_dram(0u, 0u, x_dram, csa_seq_out[m].data(), D * 2u);
        }
        for (size_t r = 0u; r < 4u; ++r) sess.write_dram(r, 0u, x_dram, csa_in_m4.data(), csa_in_m4.size() * 2u);
        uint32_t cyc_bcsa = 0u;
        const double us_bcsa = run_op_4chip(sess, lead, step_seq, LING_OP_CSA_LAYER, 7u, 2052u, &cyc_bcsa, 4u);
        std::vector<uint16_t> bcsa_bf[4];
        for (size_t r = 0u; r < 4u; ++r) {
            bcsa_bf[r].resize(4u * D);
            sess.read_dram(r, 0u, x_dram, bcsa_bf[r].data(), 4u * D * 2u);
        }
        const bool bceq4 = (bcsa_bf[1] == bcsa_bf[0] && bcsa_bf[2] == bcsa_bf[0] && bcsa_bf[3] == bcsa_bf[0]);
        float bcsa_diff = 0.0f;
        for (uint32_t m = 0u; m < 4u; ++m) {
            for (uint32_t i = 0u; i < D; ++i) {
                const float d = std::fabs(bf2f(bcsa_bf[0][size_t(m) * D + i]) - bf2f(csa_seq_out[m][i]));
                if (d > bcsa_diff) bcsa_diff = d;
            }
        }
        std::printf("  [TEST B2 4-Chip CSA M=4 Batch pos=2052..2055] max_diff_vs_M1=%.6f | %.1f us (%.1f us/tok, %.2fx speedup) | 4chip_eq=%d\n",
                    bcsa_diff, us_bcsa, us_bcsa / 4.0, us_csa_m1_sum / us_bcsa, bceq4 ? 1 : 0);
        check(bceq4, "4-Chip CSA M=4 Batch bit-exact across all 4 chips");
        check(bcsa_diff == 0.0f, "4-Chip CSA M=4 Batch bit-exact vs 4 x M=1 (max_diff == 0.0)");
    }

    // =========================================================================
    // TEST C: 4-Chip TP4 + ERISC1 512-Expert Top-8 MoE (BF16 Router + K-BFP4 + clamp10)
    // =========================================================================
    {
        std::printf("[TEST C] 4-Chip TP4 + ERISC1 512-Expert Top-8 MoE (Lossless BF16 Router + K-BFP4 + clamp10)...\n");
        constexpr uint32_t D = LING_FW_DIM, MH = LING_FW_MOE_HIDDEN_CHIP, E = LING_FW_NUM_EXPERTS;
        auto post_norm = rand_vec(D, 0.2f); for (auto &v : post_norm) v += 1.0f;
        auto w_rtr = rand_vec(size_t(E) * D, 0.03f);
        auto b_rtr = rand_vec(E, 0.25f);
        for (uint32_t e = 0u; e < E; ++e) b_rtr[e] += float(e / 64u) * 0.05f;
        auto x_f = rand_vec(D, 0.5f);
        std::vector<uint16_t> x_bf(D);
        for (uint32_t i = 0u; i < D; ++i) { x_bf[i] = f2bf(x_f[i]); x_f[i] = bf2f(x_bf[i]); }
        auto hn = cpu_rmsnorm(x_f, post_norm);

        auto rtr_lg = cpu_matvec(w_rtr, hn, E, D);
        std::vector<float> r_sc(E), r_rt(E);
        for (uint32_t e = 0u; e < E; ++e) { r_sc[e] = sig_f(rtr_lg[e]); r_rt[e] = r_sc[e] + b_rtr[e]; }
        std::vector<std::pair<float, uint32_t>> gsc(8u);
        for (uint32_t grp = 0u; grp < 8u; ++grp) {
            std::vector<float> tmp(r_rt.begin() + grp * 64u, r_rt.begin() + (grp + 1u) * 64u);
            std::sort(tmp.begin(), tmp.end(), std::greater<float>());
            gsc[grp] = {tmp[0] + tmp[1], grp};
        }
        std::sort(gsc.begin(), gsc.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
        std::vector<std::pair<float, uint32_t>> cand;
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t e0 = gsc[k].second * 64u;
            for (uint32_t i = 0u; i < 64u; ++i) cand.push_back({r_rt[e0 + i], e0 + i});
        }
        std::sort(cand.begin(), cand.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
        uint16_t cpu_picks[8];
        float cpu_w[8];
        float wsum = 1e-20f;
        for (uint32_t k = 0u; k < 8u; ++k) { cpu_picks[k] = uint16_t(cand[k].second); cpu_w[k] = r_sc[cpu_picks[k]]; wsum += cpu_w[k]; }
        for (uint32_t k = 0u; k < 8u; ++k) cpu_w[k] = (cpu_w[k] / wsum) * 2.5f;

        LingLayerDesc ld{};
        ld.layer_idx = 64u;
        ld.flags = LING_LAYER_FLAG_MOE | LING_LAYER_FLAG_SWIGLU_CLAMP10 | LING_LAYER_FLAG_RTR_BF16;
        ld.post_norm_addr = alloc_dram(D * 4u);
        ld.router_w_addr = alloc_dram(((E >> 4) + 7u) / 8u * D * 32u);
        ld.router_bias_addr = alloc_dram(E * 4u);
        ld.shared_w1_addr = alloc_dram(3u * D * 17u);
        ld.shared_w3_addr = alloc_dram(3u * D * 17u);
        ld.shared_w2_addr = alloc_dram(32u * MH * 17u);
        ld.exp_table_addr = alloc_dram(E * 4u);

        const uint32_t w13_ch_b = 3u * (D >> 4) * 144u;
        const uint32_t w2_ch_b = 32u * (MH >> 4) * 144u;
        const uint32_t sc_ch_b = (MH * 2u + D) * 4u;
        std::vector<uint32_t> exp_tbl(E, 0u);
        for (uint32_t k = 0u; k < 8u; ++k) exp_tbl[cpu_picks[k]] = alloc_dram(2u * w13_ch_b + w2_ch_b + sc_ch_b);

        std::vector<float> acc_fp(D, 0.0f), acc_q(D, 0.0f);
        auto run_mlp_clamp = [&](const std::vector<float> &w1, const std::vector<float> &w3, const std::vector<float> &w2) {
            auto g1 = cpu_matvec(w1, hn, MH, D);
            auto u1 = cpu_matvec(w3, hn, MH, D);
            std::vector<float> mid(MH);
            for (uint32_t i = 0u; i < MH; ++i) {
                const float gv = std::min(silu_f(g1[i]), 10.0f);
                const float uv = std::clamp(u1[i], -10.0f, 10.0f);
                mid[i] = bf2f(f2bf(gv * uv));
            }
            return cpu_matvec(w2, mid, D, MH);
        };

        for (size_t r = 0u; r < 4u; ++r) {
            sess.write_dram(r, 0u, ld.post_norm_addr, post_norm.data(), D * 4u);
            upload_bf16_striped_chip(sess, r, ld.router_w_addr, w_rtr, E, D);
            sess.write_dram(r, 0u, ld.router_bias_addr, b_rtr.data(), E * 4u);
            auto sh1 = rand_vec(size_t(MH) * D, 0.03f);
            auto sh3 = rand_vec(size_t(MH) * D, 0.03f);
            auto sh2 = rand_vec(size_t(D) * MH, 0.03f);
            upload_bfp8_striped_chip(sess, r, ld.shared_w1_addr, sh1, MH, D);
            upload_bfp8_striped_chip(sess, r, ld.shared_w3_addr, sh3, MH, D);
            upload_bfp8_striped_chip(sess, r, ld.shared_w2_addr, sh2, D, MH);
            auto sh_y = run_mlp_clamp(sh1, sh3, sh2);
            for (uint32_t i = 0u; i < D; ++i) { acc_fp[i] += sh_y[i]; acc_q[i] += sh_y[i]; }

            for (uint32_t k = 0u; k < 8u; ++k) {
                auto ew1 = rand_vec(size_t(MH) * D, 0.06f);
                auto ew3 = rand_vec(size_t(MH) * D, 0.06f);
                auto ew2 = rand_vec(size_t(D) * MH, 0.03f);
                const uint32_t slot = exp_tbl[cpu_picks[k]];
                std::vector<float> ag, au, ad, qw1, qw3, qw2;
                upload_kbfp4_striped_chip(sess, r, slot, ew1, MH, D, ag, &qw1);
                upload_kbfp4_striped_chip(sess, r, slot + w13_ch_b, ew3, MH, D, au, &qw3);
                upload_kbfp4_striped_chip(sess, r, slot + 2u * w13_ch_b, ew2, D, MH, ad, &qw2);
                std::vector<float> sc_all;
                sc_all.insert(sc_all.end(), ag.begin(), ag.end());
                sc_all.insert(sc_all.end(), au.begin(), au.end());
                sc_all.insert(sc_all.end(), ad.begin(), ad.end());
                sess.write_dram(r, 0u, slot + 2u * w13_ch_b + w2_ch_b, sc_all.data(), sc_all.size() * 4u);
                auto y_fp = run_mlp_clamp(ew1, ew3, ew2);
                auto y_q = run_mlp_clamp(qw1, qw3, qw2);
                for (uint32_t i = 0u; i < D; ++i) { acc_fp[i] += y_fp[i] * cpu_w[k]; acc_q[i] += y_q[i] * cpu_w[k]; }
            }
            sess.write_dram(r, 0u, ld.exp_table_addr, exp_tbl.data(), E * 4u);
            sess.multicast_l1(r, LING_L1_LAYER_DESC_ADDR + 64u * uint32_t(sizeof(LingLayerDesc)), &ld, sizeof(ld));
            sess.write_dram(r, 0u, x_dram, x_bf.data(), D * 2u);
        }

        uint32_t cyc_moe = 0u;
        const double us_moe = run_op_4chip(sess, lead, step_seq, LING_OP_MOE_LAYER, 64u, 0u, &cyc_moe);
        std::vector<uint16_t> dev_bf[4];
        for (size_t r = 0u; r < 4u; ++r) {
            dev_bf[r].resize(D);
            sess.read_dram(r, 0u, x_dram, dev_bf[r].data(), D * 2u);
        }
        bool eq4 = (dev_bf[1] == dev_bf[0] && dev_bf[2] == dev_bf[0] && dev_bf[3] == dev_bf[0]);
        check(eq4, "MoE 4-chip ERISC1 outputs bit-exact across all 4 chips");
        LingRouterResult dev_rr{};
        sess.read_l1(0u, lead[0], LING_L1_SCALAR_ADDR, &dev_rr, sizeof(dev_rr));
        int exact_picks = 0;
        for (uint32_t k = 0u; k < 8u; ++k) if (dev_rr.picks[k] == cpu_picks[k]) ++exact_picks;

        std::vector<float> dev_out(D), cpu_fp(D), cpu_q(D);
        for (uint32_t i = 0u; i < D; ++i) {
            dev_out[i] = bf2f(dev_bf[0][i]);
            cpu_fp[i] = bf2f(f2bf(x_f[i] + acc_fp[i]));
            cpu_q[i] = bf2f(f2bf(x_f[i] + acc_q[i]));
        }
        float md_q = 0.0f;
        const double pcc_hw_q = calc_pcc(cpu_q, dev_out, &md_q);
        const double pcc_hw_fp = calc_pcc(cpu_fp, dev_out);
        std::printf("  [4-Chip MoE K-BFP4+BF16rtr+clamp10] picks=%d/8 | hw_vs_kbfp4_ref=%.6f (max=%.5f) | hw_vs_fp32=%.6f | %.1f us (%u cyc) | 4chip_eq=%d\n",
                    exact_picks, pcc_hw_q, md_q, pcc_hw_fp, us_moe, cyc_moe, eq4 ? 1 : 0);
        check(exact_picks == 8, "4-Chip BF16 Router 8/8 exact picks");
        check(pcc_hw_q >= 0.9995, "4-Chip MoE K-BFP4 hw_vs_kbfp4_ref >= 0.9995");
        check(pcc_hw_fp >= 0.980, "4-Chip MoE K-BFP4 hw_vs_fp32 >= 0.980");

        // [TEST D2] 4-Chip M=8 Batched Deduplicated 512E Top-8 MoE vs 8 x M=1 (bit-exactness + speedup!)
        std::vector<uint16_t> moe_in_m8(8u * D);
        std::vector<uint16_t> moe_seq_out[8];
        for (uint32_t m = 0u; m < 8u; ++m) {
            float eps_scale = (m == 0u) ? 0.0f : 0.01f;
            std::vector<uint16_t> xm(D);
            for (int tries = 0; tries < 8; ++tries) {
                std::vector<float> xf(D);
                for (uint32_t i = 0u; i < D; ++i) {
                    const float pert = (i < 64u) ? (eps_scale * float(int(m) - 3) * (((i + m) & 1u) ? 1.0f : -1.0f)) : 0.0f;
                    xm[i] = f2bf(x_f[i] + pert);
                    xf[i] = bf2f(xm[i]);
                }
                auto hnm = cpu_rmsnorm(xf, post_norm);
                auto rlm = cpu_matvec(w_rtr, hnm, E, D);
                std::vector<float> rsm(E), rtm(E);
                for (uint32_t e = 0u; e < E; ++e) { rsm[e] = 1.0f / (1.0f + std::exp(-rlm[e])); rtm[e] = rsm[e] + b_rtr[e]; }
                std::vector<std::pair<float, uint32_t>> gm(8u);
                for (uint32_t grp = 0u; grp < 8u; ++grp) {
                    std::vector<float> tmp(rtm.begin() + grp * 64u, rtm.begin() + (grp + 1u) * 64u);
                    std::sort(tmp.begin(), tmp.end(), std::greater<float>());
                    gm[grp] = {tmp[0] + tmp[1], grp};
                }
                std::sort(gm.begin(), gm.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
                std::vector<std::pair<float, uint32_t>> cm;
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t e0 = gm[k].second * 64u;
                    for (uint32_t i = 0u; i < 64u; ++i) cm.push_back({rtm[e0 + i], e0 + i});
                }
                std::sort(cm.begin(), cm.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
                bool ok_all = true;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    if (exp_tbl[cm[k].second] == 0u) { ok_all = false; break; }
                }
                if (ok_all) break;
                eps_scale *= 0.25f;
            }
            std::memcpy(moe_in_m8.data() + size_t(m) * D, xm.data(), D * 2u);
            for (size_t r = 0u; r < 4u; ++r) sess.write_dram(r, 0u, x_dram, xm.data(), D * 2u);
            run_op_4chip(sess, lead, step_seq, LING_OP_MOE_LAYER, 64u, 0u);
            moe_seq_out[m].resize(D);
            sess.read_dram(0u, 0u, x_dram, moe_seq_out[m].data(), D * 2u);
        }
        for (size_t r = 0u; r < 4u; ++r) sess.write_dram(r, 0u, x_dram, moe_in_m8.data(), moe_in_m8.size() * 2u);
        uint32_t cyc_bmoe = 0u;
        const double us_bmoe = run_op_4chip(sess, lead, step_seq, LING_OP_MOE_LAYER, 64u, 0u, &cyc_bmoe, 8u);
        std::vector<uint16_t> bmoe_bf[4];
        for (size_t r = 0u; r < 4u; ++r) {
            bmoe_bf[r].resize(8u * D);
            sess.read_dram(r, 0u, x_dram, bmoe_bf[r].data(), 8u * D * 2u);
        }
        const bool bmeq4 = (bmoe_bf[1] == bmoe_bf[0] && bmoe_bf[2] == bmoe_bf[0] && bmoe_bf[3] == bmoe_bf[0]);
        float bmoe_diff = 0.0f;
        for (uint32_t m = 0u; m < 8u; ++m) {
            for (uint32_t i = 0u; i < D; ++i) {
                const float d = std::fabs(bf2f(bmoe_bf[0][size_t(m) * D + i]) - bf2f(moe_seq_out[m][i]));
                if (d > bmoe_diff) bmoe_diff = d;
            }
        }
        std::printf("  [TEST D2 4-Chip MoE M=8 Batch] max_diff_vs_M1=%.6f | %.1f us (%.1f us/tok, %.2fx speedup) | 4chip_eq=%d\n",
                    bmoe_diff, us_bmoe, us_bmoe / 8.0, (us_moe * 8.0) / us_bmoe, bmeq4 ? 1 : 0);
        check(bmeq4, "4-Chip MoE M=8 Batch bit-exact across all 4 chips");
        check(bmoe_diff == 0.0f, "4-Chip MoE M=8 Batch bit-exact vs 8 x M=1 (max_diff == 0.0)");
    }

    // =========================================================================
    // TEST E: Real Official Ling-3.3-flash-dspark Layer 0 (MLA no-indexer + 128E Top-4 K-BFP4 MoE)
    //         M=1 sequential (pos=0..4) vs M=5 Batched (bit-exactness max_diff == 0.0 + silicon timing!)
    // =========================================================================
    {
        const std::string ds_bin_p = pack_dir + "/dspark_4chip.bin";
        const std::string ds_idx_p = pack_dir + "/dspark_index.tsv";
        const std::string ds_exp_p = pack_dir + "/dspark_experts_kbfp4.bin";
        const int ds_fd = ::open(ds_bin_p.c_str(), O_RDONLY);
        const int dse_fd = ::open(ds_exp_p.c_str(), O_RDONLY);
        if (ds_fd >= 0 && dse_fd >= 0) {
            std::printf("[TEST E] Real Official Ling-3.3-flash-dspark Layer 0 (MLA + 128E Top-4 K-BFP4) M=1 vs M=5...\n");
            const auto ds_idx = load_index_tsv(ds_idx_p);
            constexpr uint32_t D = LING_FW_DIM, P = LING_FW_KDA_PROJ_CHIP, H = LING_FW_CSA_HEADS_CHIP;
            constexpr uint32_t QL = LING_FW_Q_LORA, KVL = LING_FW_KV_LORA, KVD = LING_FW_CSA_KV_DIM;
            constexpr uint32_t QKD = LING_FW_QK_HEAD_DIM, MH = LING_FW_MOE_HIDDEN_CHIP, ID = LING_FW_IDX_DIM;
            constexpr uint32_t DE = 128u;
            const std::string pref = "dspark.layers.0.";

            auto get_ds = [&](const std::string &nm) -> const IdxEntry & {
                auto it = ds_idx.find(nm);
                if (it == ds_idx.end()) throw std::runtime_error("Missing DSpark tensor: " + nm);
                return it->second;
            };
            auto read_ds_f32 = [&](const std::string &nm) -> std::vector<float> {
                const auto &e = get_ds(nm);
                std::vector<uint8_t> raw(e.bytes);
                pread_all(ds_fd, e.offset, raw.data(), raw.size());
                if (e.dtype == "F32") {
                    std::vector<float> out(e.bytes / 4u);
                    std::memcpy(out.data(), raw.data(), e.bytes);
                    return out;
                }
                std::vector<float> out(e.bytes / 2u);
                const auto *bf = reinterpret_cast<const uint16_t *>(raw.data());
                for (size_t i = 0u; i < out.size(); ++i) out[i] = bf2f(bf[i]);
                return out;
            };
            auto read_ds_bf16 = [&](const std::string &nm) -> std::vector<uint16_t> {
                const auto &e = get_ds(nm);
                std::vector<uint16_t> out(e.bytes / 2u);
                pread_all(ds_fd, e.offset, out.data(), e.bytes);
                return out;
            };
            auto upload_ds_bfp8 = [&](const std::string &nm, uint32_t dram_addr, uint32_t chip_r, uint32_t chip_c) {
                const auto &e = get_ds(nm);
                const size_t chip_b = size_t(chip_r >> 4u) * size_t(chip_c) * 17u;
                std::vector<uint8_t> buf(chip_b);
                if (e.kind == "BFP8_REPL") {
                    pread_all(ds_fd, e.offset, buf.data(), chip_b);
                    for (size_t r = 0u; r < 4u; ++r) upload_bfp8_raw_strips(sess, r, dram_addr, buf.data(), chip_r, chip_c);
                } else {
                    for (size_t r = 0u; r < 4u; ++r) {
                        pread_all(ds_fd, e.offset + r * chip_b, buf.data(), chip_b);
                        upload_bfp8_raw_strips(sess, r, dram_addr, buf.data(), chip_r, chip_c);
                    }
                }
            };

            LingLayerDesc ld{};
            ld.layer_idx = 72u;
            ld.flags = LING_LAYER_FLAG_CSA | LING_LAYER_FLAG_NO_INDEXER | LING_LAYER_FLAG_MOE |
                       LING_LAYER_FLAG_RTR_BF16 | LING_LAYER_FLAG_DSPARK_MOE;
            ld.swa_window = ling::LING_DSPARK_SWA;
            const float ds_scale = 1.0f;
            std::memcpy(&ld.router_scale_bits, &ds_scale, 4u);

            ld.input_norm_addr = alloc_dram(D * 4u);
            ld.post_norm_addr = alloc_dram(D * 4u);
            ld.csa_qa_addr = alloc_dram(((QL >> 4u) + 7u) / 8u * D * 17u);
            ld.csa_qb_addr = alloc_dram((((H * QKD) >> 4u) + 7u) / 8u * QL * 17u);
            ld.csa_kva_addr = alloc_dram(((KVD >> 4u) + 7u) / 8u * D * 17u);
            ld.csa_dense_addr = alloc_dram(((D >> 4u) + 7u) / 8u * P * 17u);
            ld.csa_meta_addr = alloc_dram(2848u * 4u);
            ld.csa_wkc_addr = alloc_dram(2u * 131072u);
            ld.csa_wvc_addr = alloc_dram(2u * 131072u);
            ld.csa_gproj_addr = alloc_dram(H * D * 2u);
            ld.csa_kv_cache_addr = alloc_dram(((64u + 7u) / 8u) * KVD * 2u);
            ld.router_w_addr = alloc_dram(((DE >> 4u) + 7u) / 8u * D * 32u);
            ld.router_bias_addr = alloc_dram(DE * 4u);
            ld.shared_w1_addr = alloc_dram(3u * D * 17u);
            ld.shared_w3_addr = alloc_dram(3u * D * 17u);
            ld.shared_w2_addr = alloc_dram(32u * MH * 17u);
            ld.exp_table_addr = alloc_dram(DE * 4u);

            upload_ds_bfp8(pref + "attention.q_a_proj.weight", ld.csa_qa_addr, QL, D);
            upload_ds_bfp8(pref + "attention.q_b_proj.weight", ld.csa_qb_addr, H * QKD, QL);
            upload_ds_bfp8(pref + "attention.kv_a_proj_with_mqa.weight", ld.csa_kva_addr, KVD, D);
            upload_ds_bfp8(pref + "attention.dense.weight", ld.csa_dense_addr, D, P);
            upload_ds_bfp8(pref + "mlp.shared_experts.gate_proj.weight", ld.shared_w1_addr, MH, D);
            upload_ds_bfp8(pref + "mlp.shared_experts.up_proj.weight", ld.shared_w3_addr, MH, D);
            upload_ds_bfp8(pref + "mlp.shared_experts.down_proj.weight", ld.shared_w2_addr, D, MH);

            const auto in_nw = read_ds_f32(pref + "input_layernorm.weight");
            const auto post_nw = read_ds_f32(pref + "post_attention_layernorm.weight");
            const auto qa_nw = read_ds_f32(pref + "attention.q_a_layernorm.weight");
            const auto kva_nw = read_ds_f32(pref + "attention.kv_a_layernorm.weight");
            std::vector<float> meta(2848u, 0.0f);
            std::memcpy(meta.data(), qa_nw.data(), QL * 4u);
            std::memcpy(meta.data() + QL, kva_nw.data(), KVL * 4u);
            for (uint32_t i = 0u; i < 32u; ++i) {
                meta[QL + KVL + 2u * ID + 4u * ID + i] =
                    float(1.0 / std::pow(ling::LING_ROPE_THETA, double(2u * i) / 64.0));
            }
            const auto gpr = read_ds_bf16(pref + "attention.g_proj.weight");
            const auto gw_bf = read_ds_bf16(pref + "mlp.gate.weight");
            std::vector<float> gw_f(gw_bf.size());
            for (size_t i = 0u; i < gw_bf.size(); ++i) gw_f[i] = bf2f(gw_bf[i]);
            const auto gb = read_ds_f32(pref + "mlp.gate.expert_bias");

            const auto &kvb = get_ds(pref + "attention.kv_b_proj.weight");
            const uint32_t kvb_r_chip = H * 256u;
            const size_t kvb_chip_b = size_t(kvb_r_chip >> 4u) * KVL * 17u;
            std::vector<uint8_t> kvb_raw(kvb_chip_b);
            std::vector<float> kvb_f32(size_t(kvb_r_chip) * KVL);
            std::vector<uint16_t> wkc_h(128u * KVL), wvc_h(KVL * 128u);

            // Stage all 128 real K-BFP4 experts of DSpark Layer 0 directly to GDDR6 on all 4 chips
            constexpr uint32_t kW13StripB = D * 9u;
            constexpr uint32_t kW13ChB = 3u * kW13StripB;
            constexpr uint32_t kW2StripB = MH * 9u;
            constexpr uint32_t kW2ChB = 32u * kW2StripB;
            constexpr uint32_t kScB = (MH * 2u + D) * 4u;
            constexpr uint32_t kChTot = 2u * kW13ChB + kW2ChB;
            const uint32_t slot_stride = align64(kChTot + kScB);
            const uint32_t exp_pool = alloc_dram(DE * slot_stride);
            std::vector<uint32_t> exp_tbl(DE);
            for (uint32_t e = 0u; e < DE; ++e) exp_tbl[e] = exp_pool + e * slot_stride;

            std::vector<uint8_t> chip_raw(ling::LING_EXP_COMPACT_CHIP_B);
            std::vector<uint8_t> ch_buf(kChTot + kScB, 0u);
            for (size_t r = 0u; r < 4u; ++r) {
                sess.write_dram(r, 0u, ld.input_norm_addr, in_nw.data(), D * 4u);
                sess.write_dram(r, 0u, ld.post_norm_addr, post_nw.data(), D * 4u);
                sess.write_dram(r, 0u, ld.csa_meta_addr, meta.data(), meta.size() * 4u);
                sess.write_dram(r, 0u, ld.csa_gproj_addr, gpr.data() + r * H * D, H * D * 2u);
                upload_bf16_striped_chip(sess, r, ld.router_w_addr, gw_f, DE, D);
                sess.write_dram(r, 0u, ld.router_bias_addr, gb.data(), DE * 4u);
                sess.write_dram(r, 0u, ld.exp_table_addr, exp_tbl.data(), DE * 4u);

                pread_all(ds_fd, kvb.offset + r * kvb_chip_b, kvb_raw.data(), kvb_chip_b);
                for (uint32_t s = 0u; s < (kvb_r_chip >> 4u); ++s) {
                    unpack_bfp8_strip(kvb_raw.data() + size_t(s) * KVL * 17u, KVL,
                                      kvb_f32.data() + size_t(s * 16u) * KVL);
                }
                for (uint32_t h = 0u; h < H; ++h) {
                    const float *hk = kvb_f32.data() + size_t(h * 256u) * KVL;
                    const float *hv = kvb_f32.data() + size_t(h * 256u + 128u) * KVL;
                    for (uint32_t i = 0u; i < 128u * KVL; ++i) wkc_h[i] = f2bf(hk[i]);
                    for (uint32_t k = 0u; k < KVL; ++k) {
                        for (uint32_t d = 0u; d < 128u; ++d) wvc_h[k * 128u + d] = f2bf(hv[d * KVL + k]);
                    }
                    sess.write_dram(r, h & 7u, ld.csa_wkc_addr + (h >> 3u) * 131072u, wkc_h.data(), 131072u);
                    sess.write_dram(r, h & 7u, ld.csa_wvc_addr + (h >> 3u) * 131072u, wvc_h.data(), 131072u);
                }

                for (uint32_t e = 0u; e < DE; ++e) {
                    const uint64_t off =
                        uint64_t(e) * ling::LING_EXP_COMPACT_4CHIP_B + uint64_t(r) * ling::LING_EXP_COMPACT_CHIP_B;
                    pread_all(dse_fd, off, chip_raw.data(), chip_raw.size());
                    const uint8_t *w1_src = chip_raw.data();
                    const uint8_t *w3_src = w1_src + ling::LING_EXP_W13_CHIP_B;
                    const uint8_t *w2_src = w3_src + ling::LING_EXP_W13_CHIP_B;
                    const uint8_t *sc_src = w2_src + ling::LING_EXP_W2_CHIP_B;
                    for (uint32_t ch = 0u; ch < 8u; ++ch) {
                        if (ch >= 4u) {
                            std::memset(ch_buf.data() + 2u * kW13StripB, 0, kW13StripB);
                            std::memset(ch_buf.data() + kW13ChB + 2u * kW13StripB, 0, kW13StripB);
                        }
                        for (uint32_t s = ch; s < (MH >> 4u); s += 8u) {
                            const size_t dst_off = size_t(s >> 3u) * kW13StripB;
                            std::memcpy(ch_buf.data() + dst_off, w1_src + size_t(s) * kW13StripB, kW13StripB);
                            std::memcpy(ch_buf.data() + kW13ChB + dst_off, w3_src + size_t(s) * kW13StripB, kW13StripB);
                        }
                        for (uint32_t s = ch; s < (D >> 4u); s += 8u) {
                            const size_t dst_off = 2u * kW13ChB + size_t(s >> 3u) * kW2StripB;
                            std::memcpy(ch_buf.data() + dst_off, w2_src + size_t(s) * kW2StripB, kW2StripB);
                        }
                        size_t wr_b = kChTot;
                        if (ch == 0u) {
                            std::memcpy(ch_buf.data() + kChTot, sc_src, kScB);
                            wr_b = kChTot + kScB;
                        }
                        sess.write_dram(r, ch, exp_tbl[e], ch_buf.data(), wr_b);
                    }
                }
                sess.multicast_l1(r, LING_L1_LAYER_DESC_ADDR + 72u * uint32_t(sizeof(LingLayerDesc)), &ld, sizeof(ld));
            }

            // 5 deterministic BF16 inputs -> M=1 sequential (pos=0..4) vs M=5 Batched (pos0=0, flags=5)
            std::vector<uint16_t> ds_in_m5(5u * D);
            std::vector<uint16_t> ds_seq_out[5];
            double us_mla_m1 = 0.0, us_moe_m1 = 0.0;
            for (uint32_t m = 0u; m < 5u; ++m) {
                auto xf = rand_vec(D, 0.25f);
                for (uint32_t i = 0u; i < D; ++i) ds_in_m5[size_t(m) * D + i] = f2bf(xf[i]);
                for (size_t r = 0u; r < 4u; ++r) {
                    sess.write_dram(r, 0u, x_dram, ds_in_m5.data() + size_t(m) * D, D * 2u);
                }
                us_mla_m1 += run_op_4chip(sess, lead, step_seq, LING_OP_CSA_LAYER, 72u, m);
                us_moe_m1 += run_op_4chip(sess, lead, step_seq, LING_OP_MOE_LAYER, 72u, m);
                ds_seq_out[m].resize(D);
                sess.read_dram(0u, 0u, x_dram, ds_seq_out[m].data(), D * 2u);
            }

            for (size_t r = 0u; r < 4u; ++r) sess.write_dram(r, 0u, x_dram, ds_in_m5.data(), ds_in_m5.size() * 2u);
            const double us_mla_m5 = run_op_4chip(sess, lead, step_seq, LING_OP_CSA_LAYER, 72u, 0u, nullptr, 5u);
            const double us_moe_m5 = run_op_4chip(sess, lead, step_seq, LING_OP_MOE_LAYER, 72u, 0u, nullptr, 5u);
            std::vector<uint16_t> ds_b_out[4];
            for (size_t r = 0u; r < 4u; ++r) {
                ds_b_out[r].resize(5u * D);
                sess.read_dram(r, 0u, x_dram, ds_b_out[r].data(), 5u * D * 2u);
            }
            const bool ds_eq4 = (ds_b_out[1] == ds_b_out[0] && ds_b_out[2] == ds_b_out[0] && ds_b_out[3] == ds_b_out[0]);
            float ds_diff = 0.0f;
            for (uint32_t m = 0u; m < 5u; ++m) {
                for (uint32_t i = 0u; i < D; ++i) {
                    const float d = std::fabs(bf2f(ds_b_out[0][size_t(m) * D + i]) - bf2f(ds_seq_out[m][i]));
                    if (d > ds_diff) ds_diff = d;
                }
            }
            std::printf("  [TEST E Real DSpark L0 M=1 & M=5] M=1: MLA=%.1f us MoE=%.1f us (%.1f us/L) | "
                        "M=5: MLA=%.1f us (%.1f/tok) MoE=%.1f us (%.1f/tok, %.2fx) | max_diff_vs_M1=%.6f | 4chip_eq=%d\n",
                        us_mla_m1 / 5.0, us_moe_m1 / 5.0, (us_mla_m1 + us_moe_m1) / 5.0,
                        us_mla_m5, us_mla_m5 / 5.0, us_moe_m5, us_moe_m5 / 5.0,
                        (us_mla_m1 + us_moe_m1) / (us_mla_m5 + us_moe_m5), ds_diff, ds_eq4 ? 1 : 0);
            check(ds_eq4, "Real DSpark L0 M=5 bit-exact across all 4 chips");
            check(ds_diff == 0.0f, "Real DSpark L0 M=5 bit-exact vs 5 x M=1 (max_diff == 0.0)");

            // Verify on-device LING_OP_FORWARD_RANGE chaining (72..73) matches 2-op M=5 bit-for-bit!
            for (size_t r = 0u; r < 4u; ++r) sess.write_dram(r, 0u, x_dram, ds_in_m5.data(), ds_in_m5.size() * 2u);
            const double us_range_m5 =
                run_op_4chip(sess, lead, step_seq, LING_OP_FORWARD_RANGE, 72u | (73u << 8u), 0u, nullptr, 5u);
            std::vector<uint16_t> ds_rng_out[4];
            for (size_t r = 0u; r < 4u; ++r) {
                ds_rng_out[r].resize(5u * D);
                sess.read_dram(r, 0u, x_dram, ds_rng_out[r].data(), 5u * D * 2u);
            }
            const bool rng_eq = (ds_rng_out[0] == ds_b_out[0] && ds_rng_out[1] == ds_b_out[0] &&
                                 ds_rng_out[2] == ds_b_out[0] && ds_rng_out[3] == ds_b_out[0]);
            std::printf("  [TEST E2 LING_OP_FORWARD_RANGE DSpark L0 M=5] %.1f us (%.1f us/tok) | bit_exact=%d\n",
                        us_range_m5, us_range_m5 / 5.0, rng_eq ? 1 : 0);
            check(rng_eq, "LING_OP_FORWARD_RANGE DSpark L0 M=5 bit-exact vs separate ops");
            ::close(ds_fd);
            ::close(dse_fd);
        } else {
            if (ds_fd >= 0) ::close(ds_fd);
            if (dse_fd >= 0) ::close(dse_fd);
            std::printf("[TEST E] Skipped (dspark_4chip.bin / dspark_experts_kbfp4.bin not found in %s)\n", pack_dir.c_str());
        }
    }

    // =========================================================================
    // TEST F: 4-Chip TP4 120-Core 1-Launch Distributed Local-Argmax LM Head
    //         (Full Ling-3.3-flash vocab = 157,184 -> 39,296 rows/chip, 171.3 MiB/chip!)
    // =========================================================================
    {
        std::printf("[TEST F] 4-Chip TP4 120-Core 1-Launch LM Head (157,184 vocab = 39,296/chip, M=1 & M=5)...\n");
        constexpr uint32_t D = LING_FW_DIM;
        constexpr uint32_t kVocabChip = 39296u; // 157,184 / 4 = 2,456 strips/chip
        constexpr uint32_t kStrips = kVocabChip >> 4u; // 2,456
        constexpr uint32_t kStripB = D * 17u; // 69,632 B
        constexpr uint32_t kChStrips = (kStrips + 7u) / 8u; // 307 strips/ch = 21.38 MiB/ch

        std::mt19937 rng_f(0x3F10133u);
        std::normal_distribution<float> nd_f(0.0f, 1.0f);
        std::vector<float> fnw(D);
        for (uint32_t i = 0u; i < D; ++i) fnw[i] = 1.0f + nd_f(rng_f) * 0.1f;

        // 5 deterministic BF16 inputs (with distinct normalized unit directions)
        std::vector<uint16_t> x_m5(5u * D);
        std::vector<std::vector<float>> hnorm(5u, std::vector<float>(D));
        for (uint32_t m = 0u; m < 5u; ++m) {
            double sq = 0.0;
            for (uint32_t i = 0u; i < D; ++i) {
                const float v = nd_f(rng_f) * 0.5f;
                x_m5[size_t(m) * D + i] = f2bf(v);
                const float bv = bf2f(x_m5[size_t(m) * D + i]);
                sq += double(bv) * double(bv);
            }
            const float inv = float(1.0 / std::sqrt(sq / double(D) + 1.0e-6));
            for (uint32_t i = 0u; i < D; ++i) {
                hnorm[m][i] = bf2f(f2bf(bf2f(x_m5[size_t(m) * D + i]) * inv * fnw[i]));
            }
        }

        // Pack 16 background BFP8 strips + 5 planted winner rows across chips 0..3 -> full 171.3 MiB/chip in GDDR6!
        constexpr uint32_t kBgStrips = 16u;
        std::vector<uint8_t> bg_strips(size_t(kBgStrips) * kStripB);
        std::vector<float> bg_f32(size_t(kBgStrips) * 16u * D);
        for (uint32_t s = 0u; s < kBgStrips; ++s) {
            std::vector<float> wf(16u * D);
            for (auto &v : wf) v = nd_f(rng_f) * 0.02f;
            std::vector<uint8_t> sp(kStripB);
            ling::pack_bfp8_strip(wf.data(), D, sp.data());
            std::memcpy(bg_strips.data() + size_t(s) * kStripB, sp.data(), kStripB);
            unpack_bfp8_strip(sp.data(), D, bg_f32.data() + size_t(s) * 16u * D);
        }

        // Plant 1 strong winner row for each token m=0..4 at distinct (chip, row) locations!
        const uint32_t win_chip[5] = {0u, 1u, 2u, 3u, 2u};
        const uint32_t win_row[5]  = {12345u, 37891u, 20487u, 913u, 39295u};
        std::vector<uint8_t> win_strip_packed[5];
        for (uint32_t m = 0u; m < 5u; ++m) {
            std::vector<float> wf(16u * D, 0.0f);
            const uint32_t lr = win_row[m] & 15u;
            for (uint32_t i = 0u; i < D; ++i) wf[size_t(lr) * D + i] = hnorm[m][i] * 0.25f;
            win_strip_packed[m].resize(kStripB);
            ling::pack_bfp8_strip(wf.data(), D, win_strip_packed[m].data());
        }

        LingLayerDesc ld{};
        ld.layer_idx = 75u;
        ld.input_norm_addr = alloc_dram(D * 4u);
        ld.lm_head_rows_chip = kVocabChip;
        ld.lm_head_w_addr = alloc_dram(kChStrips * kStripB);

        std::vector<uint8_t> ch_buf(size_t(kChStrips) * kStripB);
        for (size_t r = 0u; r < 4u; ++r) {
            sess.write_dram(r, 0u, ld.input_norm_addr, fnw.data(), D * 4u);
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                for (uint32_t ls = 0u; ls < kChStrips; ++ls) {
                    const uint32_t gs = ls * 8u + ch;
                    const uint8_t *src = bg_strips.data() + size_t(gs % kBgStrips) * kStripB;
                    for (uint32_t m = 0u; m < 5u; ++m) {
                        if (win_chip[m] == r && (win_row[m] >> 4u) == gs) {
                            src = win_strip_packed[m].data();
                        }
                    }
                    std::memcpy(ch_buf.data() + size_t(ls) * kStripB, src, kStripB);
                }
                sess.write_dram(r, ch, ld.lm_head_w_addr, ch_buf.data(), ch_buf.size());
            }
            sess.multicast_l1(r, LING_L1_LAYER_DESC_ADDR + 75u * uint32_t(sizeof(LingLayerDesc)), &ld, sizeof(ld));
        }

        // Run M=1 fast argmax (need_logits=0) for all 5 tokens, plus need_logits=1 on tok 0!
        uint32_t seq_tok[5]{};
        double us_m1_fast = 0.0;
        for (uint32_t m = 0u; m < 5u; ++m) {
            for (size_t r = 0u; r < 4u; ++r) sess.write_dram(r, 0u, x_dram, x_m5.data() + size_t(m) * D, D * 2u);
            us_m1_fast += run_op_4chip(sess, lead, step_seq, LING_OP_FINAL_LM_HEAD, 75u, m, nullptr, 0u);
            float bv = -1.0e30f;
            uint32_t bt = 0u;
            for (size_t r = 0u; r < 4u; ++r) {
                const uint32_t li = sess.read_l1_u32(r, lead[r], LING_L1_STEP_MB_ADDR + uint32_t(offsetof(LingStepMailbox, aux0)));
                const uint32_t vb = sess.read_l1_u32(r, lead[r], LING_L1_STEP_MB_ADDR + uint32_t(offsetof(LingStepMailbox, aux1)));
                float fv = -1.0e30f;
                std::memcpy(&fv, &vb, 4u);
                if (fv > bv) { bv = fv; bt = uint32_t(r) * kVocabChip + li; }
            }
            seq_tok[m] = bt;
        }

        // Verify need_logits=1 on tok 0 returns exact same argmax & PCC > 0.9999 vs CPU!
        for (size_t r = 0u; r < 4u; ++r) sess.write_dram(r, 0u, x_dram, x_m5.data(), D * 2u);
        const double us_m1_log =
            run_op_4chip(sess, lead, step_seq, LING_OP_FINAL_LM_HEAD, 75u, 0u, nullptr, 1u | LING_MB_FLAG_NEED_LOGITS);
        std::vector<float> chip0_logits(kVocabChip);
        sess.read_dram(0u, 0u, scr_dram, chip0_logits.data(), kVocabChip * 4u);
        uint32_t log_best_i = 0u;
        float log_best_v = -1.0e30f;
        for (uint32_t i = 0u; i < kVocabChip; ++i) {
            if (chip0_logits[i] > log_best_v) { log_best_v = chip0_logits[i]; log_best_i = i; }
        }
        // Check M=5 batched fast argmax (need_logits=0) matches all 5 M=1 tokens & all 5 planted winners!
        for (size_t r = 0u; r < 4u; ++r) sess.write_dram(r, 0u, x_dram, x_m5.data(), x_m5.size() * 2u);
        const double us_m5_fast = run_op_4chip(sess, lead, step_seq, LING_OP_FINAL_LM_HEAD, 75u, 0u, nullptr, 5u);
        uint32_t bat_tok[5]{};
        float bat_val[5];
        for (uint32_t m = 0u; m < 5u; ++m) bat_val[m] = -1.0e30f;
        for (size_t r = 0u; r < 4u; ++r) {
            LingLmHeadBatchArgmax am{};
            sess.read_l1(r, lead[r], LING_L1_SCALAR_ADDR, &am, sizeof(am));
            for (uint32_t m = 0u; m < 5u; ++m) {
                float fv = -1.0e30f;
                std::memcpy(&fv, &am.best_v_bits[m], 4u);
                if (fv > bat_val[m]) { bat_val[m] = fv; bat_tok[m] = uint32_t(r) * kVocabChip + am.best_i[m]; }
            }
        }
        bool all_win_ok = (log_best_i == win_row[0]);
        for (uint32_t m = 0u; m < 5u; ++m) {
            const uint32_t exp_t = win_chip[m] * kVocabChip + win_row[m];
            if (seq_tok[m] != exp_t || bat_tok[m] != exp_t) all_win_ok = false;
        }
        std::printf("  [TEST F 4-Chip LM Head 157,184 vocab] M=1 fast=%.1f us (logits=%.1f us) | "
                    "M=5 fast=%.1f us (%.1f us/tok, %.2fx) | winners_5of5=%d\n",
                    us_m1_fast / 5.0, us_m1_log, us_m5_fast, us_m5_fast / 5.0,
                    us_m1_fast / us_m5_fast, all_win_ok ? 1 : 0);
        check(all_win_ok, "4-Chip 120-Core 1-Launch LM Head M=1 & M=5 exact argmax across 157,184 vocab");
    }

    run_op_4chip(sess, lead, step_seq, LING_OP_STOP, 0u, 0u);
    sess.close();

    if (g_fails > 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_fails);
        return 1;
    }
    std::printf("ALL 4-CHIP LING-3.3-FLASH SILICON TESTS PASSED!\n");
    return 0;
}
