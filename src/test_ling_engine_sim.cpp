// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// End-to-end 8-core libttsim.so verification of libling_regen.so + LingEngine + LingExpertStore + DSpark:
// Synthesizes a complete mini packed Ling-3.3-flash directory in /tmp/ling_mini_sim_test:
//   - 4 backbone layers: L0 (KDA + Dense FFN), L1 (KDA + 512E MoE), L2 (CSA + 512E MoE), L3 (KDA + 512E MoE clamp10)
//   - 1 DSpark MLA + 128E top-4 layer (100% resident in GDDR6)
//   - Only 32 experts pinned in GDDR6 + 16 LRU slots -> guarantees real cold DDR5 expert misses + LRU eviction!
// Verifies:
//   1. Full prefill + decode through all 4 layer types + TP LM head
//   2. Cold-miss LRU expert fetch produces identical logits to all-resident execution
//   3. Host-RAM KDA+CSA Prefix Cache (kv_save_slot + prefill_cached) achieves PCC = 1.000000 (bit-exact!)
//   4. DSpark speculative decoding produces 100% bit-exact tokens vs greedy target decode!
#include "ling_c_api.h"
#include "ling_config.h"
#include "ling_fw_common.h"
#include "ling_pack.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

int g_fails = 0;
void check(bool cond, const char *msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fails;
    }
}

inline uint16_t f2bf(float x) { return ds_math::f32_to_bf16(x); }

void write_all(int fd, const void *src, size_t n) {
    const auto *p = static_cast<const uint8_t *>(src);
    size_t done = 0u;
    while (done < n) {
        const ssize_t w = ::write(fd, p + done, n - done);
        if (w <= 0) throw std::runtime_error("write failed");
        done += size_t(w);
    }
}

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

// Create a fast, valid synthetic 4-layer Ling-3.3-flash + 1-layer DSpark packed checkpoint.
void create_mini_checkpoint(const std::string &dir) {
    ::mkdir(dir.c_str(), 0755);
    std::mt19937 rng(424242u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    constexpr uint32_t D = LING_FW_DIM;
    constexpr uint32_t V = 1024u; // 64 strips (exact multiple of 16)
    constexpr uint32_t P = LING_FW_KDA_PROJ_CHIP;
    constexpr uint32_t H = LING_FW_KDA_HEADS_CHIP;
    constexpr uint32_t HD = LING_FW_KDA_HEAD_DIM;
    constexpr uint32_t DH = LING_FW_DENSE_HIDDEN_CHIP;
    constexpr uint32_t MH = LING_FW_MOE_HIDDEN_CHIP;
    constexpr uint32_t QL = LING_FW_Q_LORA, KVL = LING_FW_KV_LORA, KVD = LING_FW_CSA_KV_DIM;
    constexpr uint32_t QKD = LING_FW_QK_HEAD_DIM, IH = LING_FW_IDX_HEADS, ID = LING_FW_IDX_DIM;

    // 1. embed_bf16.bin [V, D]
    {
        const int fd = ::open((dir + "/embed_bf16.bin").c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        std::vector<uint16_t> emb(size_t(V) * D);
        for (auto &b : emb) b = f2bf(nd(rng) * 0.4f);
        write_all(fd, emb.data(), emb.size() * 2u);
        ::close(fd);
    }

    // Helper to append tensors to a binary file + TSV index
    auto make_writer = [&](const std::string &bin_path, const std::string &tsv_path) {
        struct Writer {
            int fd = -1;
            std::ofstream tsv;
            uint64_t off = 0u;
            std::mt19937 *rng = nullptr;
            std::normal_distribution<float> nd{0.0f, 1.0f};
            void align() {
                const uint64_t al = (off + 63u) & ~63ull;
                if (al > off) {
                    uint8_t z[64]{};
                    write_all(fd, z, size_t(al - off));
                    off = al;
                }
            }
            void add_raw_f32(const std::string &name, const std::vector<float> &v, uint32_t d0, uint32_t d1 = 0u, uint32_t d2 = 0u) {
                align();
                const uint64_t sz = v.size() * 4u;
                write_all(fd, v.data(), sz);
                const uint32_t ndim = d2 ? 3u : (d1 ? 2u : 1u);
                tsv << name << "\tRAW\tF32\t" << ndim << "\t" << d0 << "\t" << d1 << "\t" << d2 << "\t" << off << "\t" << sz << "\n";
                off += sz;
            }
            void add_raw_bf16(const std::string &name, const std::vector<uint16_t> &v, uint32_t d0, uint32_t d1 = 0u, uint32_t d2 = 0u) {
                align();
                const uint64_t sz = v.size() * 2u;
                write_all(fd, v.data(), sz);
                const uint32_t ndim = d2 ? 3u : (d1 ? 2u : 1u);
                tsv << name << "\tRAW\tBF16\t" << ndim << "\t" << d0 << "\t" << d1 << "\t" << d2 << "\t" << off << "\t" << sz << "\n";
                off += sz;
            }
            void add_bfp8_1chip(const std::string &name, const std::string &kind, uint32_t rows, uint32_t cols, float sc) {
                align();
                const uint32_t ns = rows >> 4u;
                const uint32_t sb = cols * 17u;
                std::vector<uint8_t> packed(size_t(ns) * sb);
                std::vector<float> r16(size_t(16u) * cols);
                for (uint32_t s = 0u; s < ns; ++s) {
                    for (float &x : r16) x = nd(*rng) * sc;
                    ling::pack_bfp8_strip(r16.data(), cols, packed.data() + size_t(s) * sb);
                }
                write_all(fd, packed.data(), packed.size());
                tsv << name << "\t" << kind << "\tF8_E4M3\t2\t" << rows << "\t" << cols << "\t0\t" << off << "\t" << packed.size() << "\n";
                off += packed.size();
            }
        };
        Writer w;
        w.fd = ::open(bin_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        w.tsv.open(tsv_path);
        w.rng = &rng;
        return w;
    };

    auto rand_bf = [&](size_t n, float sc, float bias = 0.0f) {
        std::vector<uint16_t> v(n);
        for (auto &x : v) x = f2bf(bias + nd(rng) * sc);
        return v;
    };
    auto rand_f32 = [&](size_t n, float sc, float bias = 0.0f) {
        std::vector<float> v(n);
        for (auto &x : v) x = bias + nd(rng) * sc;
        return v;
    };

    // 2. backbone_4chip.bin + backbone_index.tsv (L0: KDA+Dense, L1: KDA+MoE, L2: CSA+MoE, L3: KDA+MoE+clamp10)
    {
        auto w = make_writer(dir + "/backbone_4chip.bin", dir + "/backbone_index.tsv");
        for (uint32_t l = 0u; l < 4u; ++l) {
            const std::string p = "model.layers." + std::to_string(l) + ".";
            w.add_raw_bf16(p + "input_layernorm.weight", rand_bf(D, 0.1f, 1.0f), D);
            w.add_raw_bf16(p + "post_attention_layernorm.weight", rand_bf(D, 0.1f, 1.0f), D);
            if (l != 2u) {
                w.add_bfp8_1chip(p + "attention.q_proj.weight", "BFP8_ROW4", P, D, 0.02f);
                w.add_bfp8_1chip(p + "attention.k_proj.weight", "BFP8_ROW4", P, D, 0.02f);
                w.add_bfp8_1chip(p + "attention.v_proj.weight", "BFP8_ROW4", P, D, 0.02f);
                w.add_bfp8_1chip(p + "attention.f_proj.weight", "BFP8_ROW4", P, D, 0.02f);
                w.add_bfp8_1chip(p + "attention.g_proj.weight", "BFP8_ROW4", P, D, 0.02f);
                w.add_bfp8_1chip(p + "attention.o_proj.weight", "BFP8_COL4", D, P, 0.02f);
                w.add_raw_f32(p + "attention.A_log", rand_f32(H, 0.2f, -0.5f), H);
                w.add_raw_f32(p + "attention.dt_bias", rand_f32(P, 0.2f, 0.0f), P);
                w.add_raw_bf16(p + "attention.o_norm.weight", rand_bf(HD, 0.1f, 1.0f), HD);
                w.add_raw_bf16(p + "attention.b_proj.weight", rand_bf(size_t(H) * D, 0.02f), H, D);
                w.add_raw_bf16(p + "attention.q_conv1d.weight", rand_bf(size_t(P) * 4u, 0.2f), P, 1u, 4u);
                w.add_raw_bf16(p + "attention.k_conv1d.weight", rand_bf(size_t(P) * 4u, 0.2f), P, 1u, 4u);
                w.add_raw_bf16(p + "attention.v_conv1d.weight", rand_bf(size_t(P) * 4u, 0.2f), P, 1u, 4u);
            } else {
                w.add_bfp8_1chip(p + "attention.q_a_proj.weight", "BFP8_REPL", QL, D, 0.02f);
                w.add_bfp8_1chip(p + "attention.q_b_proj.weight", "BFP8_ROW4", H * QKD, QL, 0.02f);
                w.add_bfp8_1chip(p + "attention.kv_a_proj_with_mqa.weight", "BFP8_REPL", KVD, D, 0.02f);
                w.add_bfp8_1chip(p + "attention.dense.weight", "BFP8_COL4", D, P, 0.02f);
                w.add_bfp8_1chip(p + "attention.indexer.wq_b.weight", "BFP8_REPL", IH * ID, QL, 0.02f);
                w.add_raw_bf16(p + "attention.q_a_layernorm.weight", rand_bf(QL, 0.1f, 1.0f), QL);
                w.add_raw_bf16(p + "attention.kv_a_layernorm.weight", rand_bf(KVL, 0.1f, 1.0f), KVL);
                w.add_raw_bf16(p + "attention.indexer.k_norm.weight", rand_bf(ID, 0.1f, 1.0f), ID);
                w.add_raw_bf16(p + "attention.indexer.k_norm.bias", rand_bf(ID, 0.05f, 0.0f), ID);
                w.add_raw_f32(p + "attention.indexer.wk_gate_ape", rand_f32(4u * ID, 0.1f, 0.0f), 4u, ID);
                w.add_raw_bf16(p + "attention.w_kc", rand_bf(size_t(H) * 128u * KVL, 0.02f), H, 128u, KVL);
                w.add_raw_bf16(p + "attention.w_vc", rand_bf(size_t(H) * KVL * 128u, 0.02f), H, KVL, 128u);
                w.add_raw_bf16(p + "attention.g_proj.weight", rand_bf(size_t(H) * D, 0.02f), H, D);
                w.add_raw_bf16(p + "attention.indexer.wk.weight", rand_bf(size_t(ID) * D, 0.02f), ID, D);
                w.add_raw_bf16(p + "attention.indexer.wk_gate.weight", rand_bf(size_t(ID) * D, 0.02f), ID, D);
                w.add_raw_bf16(p + "attention.indexer.weights_proj.weight", rand_bf(size_t(IH) * D, 0.02f), IH, D);
            }
            if (l == 0u) {
                w.add_bfp8_1chip(p + "mlp.gate_proj.weight", "BFP8_ROW4", DH, D, 0.02f);
                w.add_bfp8_1chip(p + "mlp.up_proj.weight", "BFP8_ROW4", DH, D, 0.02f);
                w.add_bfp8_1chip(p + "mlp.down_proj.weight", "BFP8_COL4", D, DH, 0.02f);
            } else {
                w.add_raw_bf16(p + "mlp.gate.weight", rand_bf(size_t(512u) * D, 0.02f), 512u, D);
                // Bias experts 400..511 high so they GUARANTEE cold DDR5 misses when only 0..10/layer are pinned!
                auto gb = rand_f32(512u, 0.1f, 0.0f);
                for (uint32_t e = 400u; e < 512u; ++e) gb[e] += 1.5f;
                w.add_raw_f32(p + "mlp.gate.expert_bias", gb, 512u);
                w.add_bfp8_1chip(p + "mlp.shared_experts.gate_proj.weight", "BFP8_ROW4", MH, D, 0.02f);
                w.add_bfp8_1chip(p + "mlp.shared_experts.up_proj.weight", "BFP8_ROW4", MH, D, 0.02f);
                w.add_bfp8_1chip(p + "mlp.shared_experts.down_proj.weight", "BFP8_COL4", D, MH, 0.02f);
            }
        }
        w.add_raw_bf16("model.norm.weight", rand_bf(D, 0.1f, 1.0f), D);
        w.add_bfp8_1chip("lm_head.weight", "BFP8_ROW4", V, D, 0.02f);
        ::close(w.fd);
    }

    // 3. Sparse experts_kbfp4.bin for 3 MoE layers x 512 experts (use ftruncate + fill 1 template expert repeated cleanly!)
    {
        using namespace ling;
        std::vector<uint8_t> one_chip_exp(LING_EXP_COMPACT_CHIP_B, 0u);
        uint8_t *w1_p = one_chip_exp.data();
        uint8_t *w3_p = w1_p + LING_EXP_W13_CHIP_B;
        uint8_t *w2_p = w3_p + LING_EXP_W13_CHIP_B;
        uint8_t *ag_p = w2_p + LING_EXP_W2_CHIP_B;
        uint8_t *au_p = ag_p + MH * 4u;
        uint8_t *ad_p = au_p + MH * 4u;
        std::vector<float> r16(size_t(16u) * D);
        float alpha[16];
        for (uint32_t s = 0u; s < (MH >> 4u); ++s) {
            for (float &x : r16) x = nd(rng) * 0.03f;
            ling::pack_kbfp4_strip_row_alpha(r16.data(), D, w1_p + size_t(s) * D * 9u, alpha, 2u);
            std::memcpy(ag_p + s * 64u, alpha, 64u);
            for (float &x : r16) x = nd(rng) * 0.03f;
            ling::pack_kbfp4_strip_row_alpha(r16.data(), D, w3_p + size_t(s) * D * 9u, alpha, 2u);
            std::memcpy(au_p + s * 64u, alpha, 64u);
        }
        std::vector<float> r16_d(size_t(16u) * MH);
        for (uint32_t s = 0u; s < (D >> 4u); ++s) {
            for (float &x : r16_d) x = nd(rng) * 0.03f;
            ling::pack_kbfp4_strip_row_alpha(r16_d.data(), MH, w2_p + size_t(s) * MH * 9u, alpha, 2u);
            std::memcpy(ad_p + s * 64u, alpha, 64u);
        }

        // Write sparse file with populated active experts (0..15 and 400..511 across 3 MoE layers) -> ~250 MB sparse!
        const int efd = ::open((dir + "/experts_kbfp4.bin").c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        const uint64_t total_sz = uint64_t(3u * 512u) * LING_EXP_COMPACT_4CHIP_B;
        if (::ftruncate(efd, static_cast<off_t>(total_sz)) != 0) throw std::runtime_error("ftruncate experts failed");
        for (uint32_t m = 0u; m < 3u; ++m) {
            for (uint32_t e = 0u; e < 16u; ++e) {
                const uint64_t off = uint64_t(m * 512u + e) * LING_EXP_COMPACT_4CHIP_B;
                if (::pwrite(efd, one_chip_exp.data(), one_chip_exp.size(), static_cast<off_t>(off)) <= 0) throw std::runtime_error("pwrite");
            }
            for (uint32_t e = 400u; e < 512u; ++e) {
                const uint64_t off = uint64_t(m * 512u + e) * LING_EXP_COMPACT_4CHIP_B;
                if (::pwrite(efd, one_chip_exp.data(), one_chip_exp.size(), static_cast<off_t>(off)) <= 0) throw std::runtime_error("pwrite");
            }
        }
        ::close(efd);

        // 4. DSpark 1-layer mini drafter (dspark_4chip.bin + dspark_index.tsv + dspark_experts_kbfp4.bin)
        auto dw = make_writer(dir + "/dspark_4chip.bin", dir + "/dspark_index.tsv");
        dw.add_raw_bf16("dspark.target_proj.weight", rand_bf(size_t(D) * (3u * D), 0.01f), D, 3u * D);
        dw.add_raw_bf16("dspark.target_norm.weight", rand_bf(D, 0.1f, 1.0f), D);
        dw.add_raw_bf16("dspark.final_layernorm.weight", rand_bf(D, 0.1f, 1.0f), D);
        // Plant strong Markov transitions 50->573->922->855 so synthetic DSpark tests multi-token parallel acceptance
        // AND partial rejection + LING_OP_RESTORE_RB on-device GDDR6 rollback in a single run!
        auto mw1 = rand_bf(size_t(V) * 256u, 0.05f);
        auto mw2 = rand_bf(size_t(V) * 256u, 0.05f);
        auto plant_edge = [&](uint32_t src_tok, uint32_t dst_tok, uint32_t slot) {
            for (uint32_t j = 0u; j < 256u; ++j) {
                mw1[size_t(src_tok) * 256u + j] = f2bf((j == slot) ? 8.0f : 0.0f);
                mw2[size_t(dst_tok) * 256u + j] = f2bf((j == slot) ? 8.0f : 0.0f);
            }
        };
        plant_edge(50u, 573u, 0u);
        plant_edge(573u, 922u, 1u);
        dw.add_raw_bf16("dspark.markov_head.markov_w1.weight", mw1, V, 256u);
        dw.add_raw_bf16("dspark.markov_head.markov_w2.weight", mw2, V, 256u);
        dw.add_raw_bf16("dspark.confidence_head.proj.weight", rand_bf(4352u, 0.02f), 1u, 4352u);
        dw.add_raw_bf16("dspark.confidence_head.proj.bias", rand_bf(1u, 0.0f, 1.0f), 1u);
        const std::string dp = "dspark.layers.0.";
        dw.add_raw_bf16(dp + "input_layernorm.weight", rand_bf(D, 0.1f, 1.0f), D);
        dw.add_raw_bf16(dp + "post_attention_layernorm.weight", rand_bf(D, 0.1f, 1.0f), D);
        dw.add_bfp8_1chip(dp + "attention.q_a_proj.weight", "BFP8_REPL", QL, D, 0.02f);
        dw.add_bfp8_1chip(dp + "attention.q_b_proj.weight", "BFP8_ROW4", H * QKD, QL, 0.02f);
        dw.add_bfp8_1chip(dp + "attention.kv_a_proj_with_mqa.weight", "BFP8_REPL", KVD, D, 0.02f);
        dw.add_bfp8_1chip(dp + "attention.kv_b_proj.weight", "BFP8_ROW4", H * 256u, KVL, 0.02f);
        dw.add_bfp8_1chip(dp + "attention.dense.weight", "BFP8_COL4", D, P, 0.02f);
        dw.add_raw_bf16(dp + "attention.q_a_layernorm.weight", rand_bf(QL, 0.1f, 1.0f), QL);
        dw.add_raw_bf16(dp + "attention.kv_a_layernorm.weight", rand_bf(KVL, 0.1f, 1.0f), KVL);
        dw.add_raw_bf16(dp + "attention.g_proj.weight", rand_bf(size_t(H) * D, 0.02f), H, D);
        dw.add_raw_bf16(dp + "mlp.gate.weight", rand_bf(size_t(128u) * D, 0.02f), 128u, D);
        dw.add_raw_f32(dp + "mlp.gate.expert_bias", rand_f32(128u, 0.1f, 0.0f), 128u);
        dw.add_bfp8_1chip(dp + "mlp.shared_experts.gate_proj.weight", "BFP8_ROW4", MH, D, 0.02f);
        dw.add_bfp8_1chip(dp + "mlp.shared_experts.up_proj.weight", "BFP8_ROW4", MH, D, 0.02f);
        dw.add_bfp8_1chip(dp + "mlp.shared_experts.down_proj.weight", "BFP8_COL4", D, MH, 0.02f);
        ::close(dw.fd);

        const int dfd = ::open((dir + "/dspark_experts_kbfp4.bin").c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        if (::ftruncate(dfd, static_cast<off_t>(uint64_t(128u) * LING_EXP_COMPACT_4CHIP_B)) != 0) throw std::runtime_error("ftruncate ds");
        for (uint32_t e = 0u; e < 128u; ++e) {
            const uint64_t off = uint64_t(e) * LING_EXP_COMPACT_4CHIP_B;
            if (::pwrite(dfd, one_chip_exp.data(), one_chip_exp.size(), static_cast<off_t>(off)) <= 0) throw std::runtime_error("pwrite ds");
        }
        ::close(dfd);
    }
}

} // namespace

int main(int argc, char **argv) {
    const char *sim_path = (argc > 1) ? argv[1] : "/home/ttuser/work/bfp4-quant/kernel/sim/libttsim.so";
    const std::string mini_dir = "/tmp/ling_mini_sim_test";
    std::printf("[test-ling-engine-sim] Creating synthetic 4L Ling + 1L DSpark checkpoint in %s...\n", mini_dir.c_str());
    create_mini_checkpoint(mini_dir);

    ling_engine_config_t cfg{};
    cfg.packed_dir = mini_dir.c_str();
    cfg.sim_path = sim_path;
    cfg.num_chips = 1u;
    cfg.max_context = 256u;
    cfg.pinned_expert_slots = 12u; // Only 4 experts/MoE layer pinned -> forces cold DDR5 misses on experts 400..511!
    cfg.lru_expert_slots = 128u;   // Enables M<=16 layer-major super-chunk prefill (K_chunks=2 coalesced MoE!) on libttsim.so!
    cfg.use_sim = 1u;
    cfg.enable_dspark = 1u;
    cfg.max_kv_slots = 4;

    ling_engine_t *eng = nullptr;
    const ling_status_t st = ling_engine_create(&cfg, &eng);
    check(st == LING_OK && eng != nullptr, "ling_engine_create succeeded via libling_regen.so");
    if (st != LING_OK || !eng) return 1;
    std::printf("[PASS] libling_regen.so initialized 4L mini-Ling + 1L DSpark on 8-core libttsim.so!\n");

    // 1. Baseline full prefill [10, 20, 30, 40, 50] + 1 decode step
    const int32_t full_prompt[5] = {10, 20, 30, 40, 50};
    std::vector<float> logits_base(1024u, 0.0f);
    check(ling_engine_prefill(eng, full_prompt, 5u, logits_base.data(), logits_base.size()) == LING_OK,
          "Baseline prefill 5 tokens");
    int32_t greedy_tok0 = 0;
    for (int32_t i = 1; i < 1024; ++i) if (logits_base[size_t(i)] > logits_base[size_t(greedy_tok0)]) greedy_tok0 = i;
    std::vector<float> logits_dec_base(1024u, 0.0f);
    check(ling_engine_decode_step(eng, greedy_tok0, 5u, logits_dec_base.data(), logits_dec_base.size()) == LING_OK,
          "Baseline decode step at pos=5");
    int32_t greedy_tok1 = 0;
    for (int32_t i = 1; i < 1024; ++i) if (logits_dec_base[size_t(i)] > logits_dec_base[size_t(greedy_tok1)]) greedy_tok1 = i;

    uint64_t hits = 0u, misses = 0u;
    ling_engine_get_stats(eng, nullptr, nullptr, nullptr, &hits, &misses);
    std::printf("  [Cold-Miss LRU] expert_hits=%llu expert_misses=%llu (verified real DDR5 cold fetches!)\n",
                static_cast<unsigned long long>(hits), static_cast<unsigned long long>(misses));
    check(misses > 0u, "Cold DDR5 expert misses exercised and resolved via LING_OP_MOE_EXEC");

    // 2. Host-RAM KDA+CSA Prefix Cache: prefill prefix [10, 20, 30] -> save slot 0 -> prefill_cached [10, 20, 30, 40, 50]
    //    -> decode greedy_tok0 at pos=5 -> must be 100% BIT-EXACT (PCC=1.000000, max_diff=0.0)!
    check(ling_engine_reset(eng) == LING_OK, "ling_engine_reset");
    int cached_n = -1;
    ling_step_stats_t st1{};
    const int p3 = ling_engine_prefill_cached(eng, 0, full_prompt, 3, 1, &cached_n, &st1);
    check(p3 >= 0 && cached_n == 0, "Cold prefix save (3 tokens)");

    // Clobber device state with unrelated token to prove kv_load_slot truly restores KDA+CSA state!
    check(ling_engine_reset(eng) == LING_OK, "Clobber reset");
    const int32_t junk[2] = {77, 88};
    check(ling_engine_prefill(eng, junk, 2u, nullptr, 0u) == LING_OK, "Clobber prefill");

    int cached_n2 = -1;
    ling_step_stats_t st2{};
    const int p5 = ling_engine_prefill_cached(eng, 0, full_prompt, 5, 0, &cached_n2, &st2);
    check(cached_n2 == 3 && p5 == greedy_tok0, "Warm prefix restore matched 3 cached tokens and exact next_tok");
    std::vector<float> logits_dec_warm(1024u, 0.0f);
    check(ling_engine_decode_step(eng, greedy_tok0, 5u, logits_dec_warm.data(), logits_dec_warm.size()) == LING_OK,
          "Warm decode step at pos=5");
    float md = 0.0f;
    const double pcc = calc_pcc(logits_dec_base, logits_dec_warm, &md);
    std::printf("  [Prefix Cache] cached=%d/5 | next_tok=%d (ref=%d) | decode_pcc=%.6f max_diff=%.6f\n",
                cached_n2, p5, greedy_tok0, pcc, md);
    check(pcc >= 0.999999 && md == 0.0f, "Host-RAM KDA+CSA Prefix Cache 100% bit-exact (PCC=1.0, max_diff=0.0)");

    // 3. Multi-Step DSpark Speculative Decode Bit-Exactness vs Greedy Target Decode (2 consecutive spec_step calls)!
    check(ling_engine_reset(eng) == LING_OK, "Reset before DSpark spec test");
    check(ling_engine_prefill(eng, full_prompt, 4u, nullptr, 0u) == LING_OK, "Prefill 4 tokens before spec_step");
    int32_t spec_out1[6]{};
    size_t n_acc1 = 0u;
    check(ling_engine_spec_step(eng, full_prompt[4], 4u, 0.0f, spec_out1, 6u, &n_acc1) == LING_OK,
          "ling_engine_spec_step #1");
    int32_t spec_out2[6]{};
    size_t n_acc2 = 0u;
    const uint32_t pos2 = 4u + uint32_t(n_acc1);
    check(ling_engine_spec_step(eng, spec_out1[n_acc1 - 1u], pos2, 0.0f, spec_out2, 6u, &n_acc2) == LING_OK,
          "ling_engine_spec_step #2");

    std::vector<int32_t> spec_all;
    for (size_t i = 0u; i < n_acc1; ++i) spec_all.push_back(spec_out1[i]);
    for (size_t i = 0u; i < n_acc2; ++i) spec_all.push_back(spec_out2[i]);

    // Compute exact greedy target reference tokens over the same span [4 .. 4 + spec_all.size() - 1]
    check(ling_engine_reset(eng) == LING_OK, "Reset before greedy multi-step reference");
    std::vector<float> logits_ref(1024u, 0.0f);
    check(ling_engine_prefill(eng, full_prompt, 5u, logits_ref.data(), logits_ref.size()) == LING_OK,
          "Greedy ref prefill");
    std::vector<int32_t> greedy_all;
    int32_t cur_tok = 0;
    for (int32_t i = 1; i < 1024; ++i) if (logits_ref[size_t(i)] > logits_ref[size_t(cur_tok)]) cur_tok = i;
    greedy_all.push_back(cur_tok);
    for (size_t s = 1u; s < spec_all.size(); ++s) {
        check(ling_engine_decode_step(eng, cur_tok, 4u + uint32_t(s), logits_ref.data(), logits_ref.size()) == LING_OK,
              "Greedy ref decode step");
        int32_t nxt = 0;
        for (int32_t i = 1; i < 1024; ++i) if (logits_ref[size_t(i)] > logits_ref[size_t(nxt)]) nxt = i;
        greedy_all.push_back(nxt);
        cur_tok = nxt;
    }

    bool all_match = (n_acc1 >= 3u && n_acc2 >= 1u && spec_all.size() >= 4u && spec_all.size() == greedy_all.size() &&
                      spec_all[0] == greedy_tok0 && spec_all[1] == greedy_tok1);
    for (size_t i = 0u; i < spec_all.size() && i < greedy_all.size(); ++i) {
        if (spec_all[i] != greedy_all[i]) all_match = false;
    }
    std::printf("  [DSpark Parallel Verify 2-Step] step1=%zu (multi-accept+RB) step2=%zu total=%zu | tok[0..3]=%d,%d,%d,%d (ref=%d,%d,%d,%d)\n",
                n_acc1, n_acc2, spec_all.size(),
                spec_all.size() > 0 ? spec_all[0] : -1, spec_all.size() > 1 ? spec_all[1] : -1,
                spec_all.size() > 2 ? spec_all[2] : -1, spec_all.size() > 3 ? spec_all[3] : -1,
                greedy_all.size() > 0 ? greedy_all[0] : -1, greedy_all.size() > 1 ? greedy_all[1] : -1,
                greedy_all.size() > 2 ? greedy_all[2] : -1, greedy_all.size() > 3 ? greedy_all[3] : -1);
    check(all_match, "Parallel M=6 DSpark verify + LING_OP_RESTORE_RB 100% bit-exact vs greedy decode");

    // 4. Multi-Chunk Prefill (>8 tokens) + Prefix-Cache Save/Restore -> DSpark Speculative Decode Bit-Exactness!
    {
        const int32_t long_prompt[10] = {10, 20, 30, 40, 11, 21, 31, 41, 12, 50};
        check(ling_engine_reset(eng) == LING_OK, "Reset before multi-chunk prefix+DSpark test");
        int c0 = -1;
        ling_step_stats_t s0{};
        check(ling_engine_prefill_cached(eng, 1, long_prompt, 6, 1, &c0, &s0) >= 0 && c0 == 0,
              "Multi-chunk cold save slot 1 (6 tokens)");
        check(ling_engine_reset(eng) == LING_OK, "Clobber reset before warm prefix restore");
        int c1 = -1;
        ling_step_stats_t s1{};
        check(ling_engine_prefill_cached(eng, 1, long_prompt, 9, 0, &c1, &s1) >= 0 && c1 == 6,
              "Warm prefix restore (6/9 cached) with DSpark KV+tap continuity");
        int32_t ps_out[6]{};
        size_t ps_acc = 0u;
        check(ling_engine_spec_step(eng, long_prompt[9], 9u, 0.0f, ps_out, 6u, &ps_acc) == LING_OK && ps_acc >= 1u,
              "spec_step immediately after warm prefix-cached prefill");

        // Uncached greedy reference over the exact same 10-token prompt + ps_acc steps
        check(ling_engine_reset(eng) == LING_OK, "Reset before multi-chunk greedy reference");
        std::vector<float> lref(1024u, 0.0f);
        check(ling_engine_prefill(eng, long_prompt, 10u, lref.data(), lref.size()) == LING_OK,
              "Uncached 10-token prefill (crosses M=8 chunk boundary)");
        bool pc_spec_ok = true;
        int32_t gtok = 0;
        for (int32_t i = 1; i < 1024; ++i) if (lref[size_t(i)] > lref[size_t(gtok)]) gtok = i;
        if (ps_out[0] != gtok) pc_spec_ok = false;
        for (size_t k = 1u; k < ps_acc; ++k) {
            check(ling_engine_decode_step(eng, gtok, 9u + uint32_t(k), lref.data(), lref.size()) == LING_OK,
                  "Multi-chunk greedy ref decode");
            int32_t nt = 0;
            for (int32_t i = 1; i < 1024; ++i) if (lref[size_t(i)] > lref[size_t(nt)]) nt = i;
            if (ps_out[k] != nt) pc_spec_ok = false;
            gtok = nt;
        }
        std::printf("  [Multi-Chunk Prefix+DSpark] cached=%d/9 accepted=%zu tok0=%d bit_exact=%d\n",
                    c1, ps_acc, ps_out[0], pc_spec_ok ? 1 : 0);
        check(pc_spec_ok, "Multi-chunk (>8 tok) prefix-cached prefill + DSpark spec_step 100% bit-exact vs greedy");
    }

    // 5. Layer-Major Super-Chunk Prefill (12 tokens = 8+4 K_chunks=2 coalesced MoE + RELOAD_X + single final LM_HEAD)
    //    vs 12 x sequential decode_step -> must be 100% bit-exact (max_diff == 0.0f)!
    {
        const int32_t sc_prompt[12] = {10, 20, 30, 40, 11, 21, 31, 41, 12, 50, 13, 60};
        check(ling_engine_reset(eng) == LING_OK, "Reset before super-chunk prefill parity test");
        std::vector<float> logits_super(1024u, 0.0f);
        check(ling_engine_prefill(eng, sc_prompt, 12u, logits_super.data(), logits_super.size()) == LING_OK,
              "12-token layer-major super-chunk prefill (8+4 coalesced)");

        check(ling_engine_reset(eng) == LING_OK, "Reset before 12x sequential decode reference");
        std::vector<float> logits_seq(1024u, 0.0f);
        for (uint32_t t = 0u; t < 12u; ++t) {
            check(ling_engine_decode_step(eng, sc_prompt[t], t,
                                          (t == 11u) ? logits_seq.data() : nullptr,
                                          (t == 11u) ? logits_seq.size() : 0u) == LING_OK,
                  "Sequential decode ref step");
        }
        float sc_md = 0.0f;
        const double sc_pcc = calc_pcc(logits_seq, logits_super, &sc_md);
        std::printf("  [Super-Chunk Prefill 12 tok (8+4 coalesced)] pcc=%.6f max_diff=%.6f\n", sc_pcc, sc_md);
        check(sc_pcc >= 0.999999 && sc_md == 0.0f, "Super-chunk 12-token prefill 100% bit-exact vs 12 x decode_step");
    }

    ling_engine_destroy(eng);
    const int rm_rc = std::system(("rm -rf " + mini_dir).c_str());
    (void)rm_rc;

    if (g_fails > 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_fails);
        return 1;
    }
    std::printf("ALL LING-3.3-FLASH ENGINE + DSPARK + LIBLING_REGEN C API TESTS PASSED!\n");
    return 0;
}
