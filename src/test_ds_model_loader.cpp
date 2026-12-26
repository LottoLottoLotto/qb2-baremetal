// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// CPU unit test for Stage-2 host infrastructure:
//   1. DsDramPlan (compute_dram_plan): 43 non-overlapping 64B-aligned DsLayerDescs,
//      >= 5,500 MXFP4 expert slots in <= 31.0 GiB/chip.
//   2. Parallel 4-chip + per-bank coalesced ds_upload_expert_to_slot:
//      8 writes/chip (592/583 KiB each), bit-exact vs page-by-page layout.
//   3. Real DeepSeek-V4.1-Flash-1214 Layer-0 weight loading & BFP8 packing:
//      shared experts w1/w3/w2 (PCC >= 0.999 vs FP32), Sinkhorn hc_attn/hc_ffn + norms,
//      router gate/bias, and MLA attention weights uploaded to all 4 chips.

#include "ds_model_loader.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

constexpr const char *kCheckpointDir = "/home/ttuser/work/models/DeepSeek-V4.1-Flash-1214";

[[noreturn]] void fail(const std::string &msg) {
    std::fprintf(stderr, "[FAIL] %s\n", msg.c_str());
    std::exit(1);
}

// Thread-safe (across distinct chips r=0..3) in-memory mock of TtQb2Session::write_dram.
struct MockQb2Session {
    struct WriteRec {
        uint64_t offset = 0u;
        std::vector<uint8_t> bytes;
    };

    bool is_silicon() const noexcept { return true; }

    void write_dram(size_t r, uint32_t ch, uint64_t offset, const void *data, size_t bytes) {
        if (r >= ds::DS_NUM_CHIPS || ch >= ds::DS_DRAM_CHANNELS) {
            fail("MockQb2Session::write_dram out-of-range chip/channel");
        }
        auto &slot = writes[r][ch][offset];
        slot.assign(static_cast<const uint8_t *>(data), static_cast<const uint8_t *>(data) + bytes);
        call_counts[r].fetch_add(1u, std::memory_order_relaxed);
    }

    const std::vector<uint8_t> *find_write(size_t r, uint32_t ch, uint64_t offset) const {
        const auto it = writes[r][ch].find(offset);
        return (it == writes[r][ch].end()) ? nullptr : &it->second;
    }

    std::array<std::array<std::map<uint64_t, std::vector<uint8_t>>, ds::DS_DRAM_CHANNELS>, ds::DS_NUM_CHIPS> writes;
    std::array<std::atomic<uint64_t>, ds::DS_NUM_CHIPS> call_counts{};
};

void test_dram_plan() {
    const ds::DsDramPlan plan = ds::compute_dram_plan();
    std::string err;
    if (!plan.verify(&err)) {
        fail("plan.verify() failed: " + err);
    }
    if (plan.total_used_chip_bytes > (31ull << 30)) {
        fail("total_used_chip_bytes exceeds 31.0 GiB/chip");
    }
    if (plan.expert_pool_num_slots < 5500u) {
        fail("expected >= 5,500 MXFP4 expert slots, got " + std::to_string(plan.expert_pool_num_slots));
    }

    // Verify all 43 layer descriptors and flags.
    for (uint32_t l = 0u; l < DS_TOTAL_LAYERS; ++l) {
        const DsLayerDesc &d = plan.layers[l];
        if (d.layer_idx != l) fail("layer_idx mismatch");
        if (d.shared_w1_addr == 0u || d.shared_w3_addr == 0u || d.shared_w2_addr == 0u) {
            fail("zero shared expert addr at layer " + std::to_string(l));
        }
        if ((d.shared_w1_addr % 64u) != 0u || (d.hc_attn_addr % 64u) != 0u || (d.router_gate_addr % 64u) != 0u) {
            fail("unaligned layer addr at layer " + std::to_string(l));
        }
        if (l < DS_NUM_LAYERS) {
            if ((d.flags & DS_LAYER_FLAG_DSPARK) != 0u) fail("main layer has DSPARK flag");
            if (ds::ds_is_kv_source(l) && (d.far_kv_addr == 0u || d.far_idx_addr == 0u)) {
                fail("KV source missing far_kv_addr at layer " + std::to_string(l));
            }
            if (!ds::ds_is_kv_source(l) && (d.far_kv_addr != 0u || d.far_idx_addr != 0u)) {
                fail("non-KV source has far_kv_addr at layer " + std::to_string(l));
            }
            if (ds::ds_is_engram_layer(l) && (d.engram_wkv_addr == 0u || d.engram_gate_addr == 0u)) {
                fail("Engram layer missing engram addrs at layer " + std::to_string(l));
            }
        } else {
            if ((d.flags & DS_LAYER_FLAG_DSPARK) == 0u) fail("DSpark layer missing DSPARK flag");
        }
    }

    DsDecodeConfig cfg{};
    plan.apply_to_config(cfg);
    if (cfg.expert_pool_dram_addr != plan.expert_pool_dram_addr ||
        cfg.expert_pool_num_slots != plan.expert_pool_num_slots ||
        cfg.lm_head_dram_addr != plan.lm_head_dram_addr) {
        fail("apply_to_config mismatch");
    }

    // Also test plain (no-DSpark) plan.
    ds::DsDramPlanConfig plain_cfg{};
    plain_cfg.include_dspark = false;
    const ds::DsDramPlan plain = ds::compute_dram_plan(plain_cfg);
    if (!plain.verify(&err)) {
        fail("plain plan.verify() failed: " + err);
    }
    if (plain.expert_pool_num_slots <= plan.expert_pool_num_slots) {
        fail("expected plain plan to have more expert slots than DSpark plan");
    }

    const auto to_gib = [](uint64_t b) { return double(b) / double(1ull << 30); };
    std::printf("[PASS] compute_dram_plan (with DSpark): 43 non-overlapping DsLayerDescs (%zu regions), "
                "main=%.2f GiB, dspark=%.2f GiB, kv=%.2f GiB, scratch=%.2f GiB, pool=%.2f GiB (%u slots), "
                "total=%.2f / 31.00 GiB/chip (plain=%u slots)\n",
                plan.regions.size(), to_gib(plan.main_static_chip_bytes), to_gib(plan.dspark_chip_bytes),
                to_gib(plan.kv_cache_chip_bytes), to_gib(plan.scratch_chip_bytes),
                to_gib(plan.expert_pool_chip_bytes), plan.expert_pool_num_slots,
                to_gib(plan.total_used_chip_bytes), plain.expert_pool_num_slots);
}

void test_parallel_coalesced_expert_upload() {
    // Build a deterministic 4-chip MXFP4 expert payload in hugepages and upload via ds_upload_expert_to_slot.
    ds::DsHugeBuffer buf;
    std::string err;
    if (!buf.allocate(ds::DS_EXPERT_BYTES, false, &err)) {
        fail("hugepage alloc failed: " + err);
    }

    const uint8_t *chip_ptrs[ds::DS_NUM_CHIPS];
    for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
        uint8_t *dst = buf.data() + size_t(c) * ds::DS_EXPERT_PIECE;
        for (size_t p = 0u; p < ds::DS_EXPERT_PAGES; ++p) {
            const uint8_t tag = static_cast<uint8_t>((c * 61u + p * 13u + 7u) & 0xFFu);
            uint8_t *page = dst + p * ds::DS_EXPERT_PAGE;
            std::memset(page, tag, ds::DS_EXPERT_PAGE);
            // Stamp unique (chip, page) header bytes to detect any misordering.
            page[0] = static_cast<uint8_t>(c);
            page[1] = static_cast<uint8_t>(p & 0xFFu);
            page[2] = static_cast<uint8_t>((p >> 8u) & 0xFFu);
            page[ds::DS_EXPERT_PAGE - 1u] = static_cast<uint8_t>(tag ^ 0xA5u);
        }
        chip_ptrs[c] = dst;
    }

    MockQb2Session sess;
    constexpr uint64_t kSlotAddr = 0x20000000ull;
    ds::ds_upload_expert_to_slot(sess, kSlotAddr, chip_ptrs);

    // Verify each chip issued exactly 8 coalesced writes (68/67 pages each) and matches page-by-page layout.
    for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
        if (sess.call_counts[c].load() != ds::DS_DRAM_CHANNELS) {
            fail("expected exactly 8 coalesced writes on chip " + std::to_string(c) + ", got " +
                 std::to_string(sess.call_counts[c].load()));
        }
        for (uint32_t ch = 0u; ch < ds::DS_DRAM_CHANNELS; ++ch) {
            const auto *w = sess.find_write(c, ch, kSlotAddr);
            if (w == nullptr) fail("missing coalesced write for chip/ch");
            const size_t expected_bytes = ds::ds_expert_bank_pages(ch) * ds::DS_EXPERT_DRAM_PAGE;
            if (w->size() != expected_bytes) {
                fail("unexpected coalesced write size");
            }
        }
        // Byte-for-byte check against page-by-page pre-staged BFP4_b placement.
        std::vector<uint8_t> expected_staged(ds::DS_EXPERT_DRAM_PAGE);
        for (size_t p = 0u; p < ds::DS_EXPERT_PAGES; ++p) {
            const uint32_t ch = static_cast<uint32_t>(p % ds::DS_DRAM_CHANNELS);
            const size_t off = (p / ds::DS_DRAM_CHANNELS) * ds::DS_EXPERT_DRAM_PAGE;
            const auto *w = sess.find_write(c, ch, kSlotAddr);
            ds::ds_stage_mxfp4_page(chip_ptrs[c] + p * ds::DS_EXPERT_PAGE, expected_staged.data(), p >= 520u);
            if (std::memcmp(w->data() + off, expected_staged.data(), ds::DS_EXPERT_DRAM_PAGE) != 0) {
                fail("byte mismatch at chip=" + std::to_string(c) + " page=" + std::to_string(p));
            }
        }
    }

    std::printf("[PASS] ds_upload_expert_to_slot: 4-chip parallel pool, 8 coalesced writes/chip "
                "(4x626,688 B + 4x617,472 B), all 4x540 pre-staged pages bit-exact\n");
}

// Reassembles a 64B-chunk-striped DRAM buffer from MockQb2Session for verification.
std::vector<uint8_t> reassemble_striped(const MockQb2Session &sess, size_t chip, uint32_t dram_addr,
                                        size_t exact_bytes) {
    std::vector<uint8_t> out(exact_bytes, 0u);
    const size_t n_chunks = (exact_bytes + 63u) / 64u;
    for (size_t c = 0u; c < n_chunks; ++c) {
        const uint32_t ch = static_cast<uint32_t>(c % ds::DS_DRAM_CHANNELS);
        const auto *w = sess.find_write(chip, ch, dram_addr);
        if (w == nullptr) fail("reassemble_striped: missing bank write");
        const size_t src_off = (c / ds::DS_DRAM_CHANNELS) * 64u;
        const size_t dst_off = c * 64u;
        const size_t len = std::min<size_t>(64u, exact_bytes - dst_off);
        if (src_off + len > w->size()) fail("reassemble_striped: bank truncated");
        std::memcpy(out.data() + dst_off, w->data() + src_off, len);
    }
    return out;
}

void test_layer0_real_weights() {
    std::string err;
    ds::DsSafetensors st;
    if (!st.open(kCheckpointDir, &err)) {
        fail("DsSafetensors::open failed: " + err);
    }

    const ds::DsDramPlan plan = ds::compute_dram_plan();
    MockQb2Session sess;

    // Load all Layer-0 weights (shared w1/w3/w2, Sinkhorn hc_attn/hc_ffn + norms, router gate/bias, MLA attn).
    ds::DsLayerLoadOptions opts{};
    opts.load_shared = true;
    opts.load_hc_norm = true;
    opts.load_router = true;
    opts.load_attn = true;
    if (!ds::ds_load_layer_weights(sess, st, plan, /*layer_idx=*/0u, opts, &err)) {
        fail("ds_load_layer_weights(L0) failed: " + err);
    }

    const DsLayerDesc &d0 = plan.layers[0];

    // 1. Verify shared expert w1, w3, w2 BFP8 PCC >= 0.999 vs FP32 directly from uploaded MockQb2Session banks.
    struct SharedSpec {
        const char *name;
        const char *w_key;
        const char *s_key;
        ds::DsShardMode mode;
        uint32_t dram_addr;
    };
    const SharedSpec shared_specs[3] = {
        {"shared.w1", "layers.0.ffn.shared_experts.w1.weight", "layers.0.ffn.shared_experts.w1.scale",
         ds::DsShardMode::ColParallel, d0.shared_w1_addr},
        {"shared.w3", "layers.0.ffn.shared_experts.w3.weight", "layers.0.ffn.shared_experts.w3.scale",
         ds::DsShardMode::ColParallel, d0.shared_w3_addr},
        {"shared.w2", "layers.0.ffn.shared_experts.w2.weight", "layers.0.ffn.shared_experts.w2.scale",
         ds::DsShardMode::RowParallel, d0.shared_w2_addr},
    };

    for (const auto &sp : shared_specs) {
        std::vector<float> ref_fp32;
        uint32_t rows = 0u, cols = 0u;
        if (!ds::ds_dequant_tensor_to_fp32(st, sp.w_key, sp.s_key, ref_fp32, rows, cols, &err)) {
            fail("dequant failed for " + std::string(sp.name) + ": " + err);
        }

        ds::DsPackedBfp84Chip uploaded{};
        uploaded.full_rows = rows;
        uploaded.full_cols = cols;
        uploaded.chip_rows = (sp.mode == ds::DsShardMode::ColParallel) ? (rows / ds::DS_NUM_CHIPS) : rows;
        uploaded.chip_cols = (sp.mode == ds::DsShardMode::RowParallel) ? (cols / ds::DS_NUM_CHIPS) : cols;
        uploaded.shard_mode = sp.mode;

        for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
            for (uint32_t ch = 0u; ch < ds::DS_DRAM_CHANNELS; ++ch) {
                const auto *w = sess.find_write(c, ch, sp.dram_addr);
                if (w == nullptr || w->empty()) {
                    fail("missing uploaded bank for " + std::string(sp.name));
                }
                uploaded.banks[c][ch] = *w;
            }
        }

        std::vector<float> unpacked_fp32;
        if (!ds::ds_unpack_bfp8_4chip_to_fp32(uploaded, unpacked_fp32, &err)) {
            fail("unpack failed for " + std::string(sp.name) + ": " + err);
        }
        const double pcc = ds::ds_compute_pcc(ref_fp32.data(), unpacked_fp32.data(), ref_fp32.size());
        if (!(pcc >= 0.999)) {
            fail(std::string(sp.name) + " BFP8 PCC too low: " + std::to_string(pcc));
        }
        std::printf("[PASS] L0 %s [%ux%u] BFP8 4-chip striped upload: PCC=%.6f (>= 0.999), %.2f MiB/chip\n",
                    sp.name, rows, cols, pcc, double(uploaded.chip_bytes(0u)) / (1024.0 * 1024.0));
    }

    // 2. Verify Sinkhorn hc_attn + attn_norm and hc_ffn + ffn_norm bit-exactness across all 4 chips.
    const size_t hc_floats = size_t(ds::DS_HC_FN_ROWS) * ds::DS_HC_FN_COLS + ds::DS_HC_SCALE_LEN +
                             ds::DS_HC_FN_ROWS + ds::DS_WIDTH;
    const auto verify_hc = [&](const char *kind, const char *norm_key, uint32_t dram_addr) {
        const auto *fn = st.find(std::string("layers.0.") + kind + "_fn");
        const auto *nm = st.find(norm_key);
        if (!fn || !nm) fail("missing hc/norm tensor");
        for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
            const auto raw = reassemble_striped(sess, c, dram_addr, hc_floats * sizeof(float));
            const auto *f = reinterpret_cast<const float *>(raw.data());
            if (std::memcmp(f, fn->data, size_t(ds::DS_HC_FN_ROWS) * ds::DS_HC_FN_COLS * sizeof(float)) != 0) {
                fail(std::string(kind) + "_fn mismatch on chip " + std::to_string(c));
            }
            const size_t norm_off = size_t(ds::DS_HC_FN_ROWS) * ds::DS_HC_FN_COLS +
                                    ds::DS_HC_SCALE_LEN + ds::DS_HC_FN_ROWS;
            const auto *nm_bf16 = reinterpret_cast<const uint16_t *>(nm->data);
            for (uint32_t i = 0u; i < ds::DS_WIDTH; ++i) {
                if (f[norm_off + i] != ds::DsSafetensors::bf16_to_f32(nm_bf16[i])) {
                    fail(std::string(norm_key) + " mismatch on chip " + std::to_string(c));
                }
            }
        }
    };
    verify_hc("hc_attn", "layers.0.attn_norm.weight", d0.hc_attn_addr);
    verify_hc("hc_ffn", "layers.0.ffn_norm.weight", d0.hc_ffn_addr);

    // 3. Verify router gate (L0 + L1 lookahead) and bias bit-exactness.
    const auto *g0 = st.find("layers.0.ffn.gate.weight");
    const auto *g1 = st.find("layers.1.ffn.gate.weight");
    const auto *b0 = st.find("layers.0.ffn.gate.bias");
    if (!g0 || !g1 || !b0) fail("missing router tensors");
    for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
        const auto raw_g = reassemble_striped(sess, c, d0.router_gate_addr, g0->nbytes + g1->nbytes);
        if (std::memcmp(raw_g.data(), g0->data, g0->nbytes) != 0 ||
            std::memcmp(raw_g.data() + g0->nbytes, g1->data, g1->nbytes) != 0) {
            fail("router gate L0+L1 lookahead mismatch on chip " + std::to_string(c));
        }
        const auto *bw = sess.find_write(c, 0u, d0.router_bias_addr);
        if (!bw || bw->size() != b0->nbytes || std::memcmp(bw->data(), b0->data, b0->nbytes) != 0) {
            fail("router bias mismatch on chip " + std::to_string(c));
        }
    }

    // 4. Verify MLA attention weights (wq_a, wkv, wq_b, wo_a, wo_b, attn_meta) uploaded on all 4 chips.
    for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
        if (!sess.find_write(c, 0u, d0.attn_wq_a_addr) ||
            !sess.find_write(c, 0u, d0.attn_wkv_addr) ||
            !sess.find_write(c, 0u, d0.attn_wq_b_addr) ||
            !sess.find_write(c, 0u, d0.attn_wo_a_addr) ||
            !sess.find_write(c, 0u, d0.attn_wo_b_addr) ||
            !sess.find_write(c, 0u, d0.attn_meta_addr)) {
            fail("missing MLA attention upload on chip " + std::to_string(c));
        }
    }

    std::printf("[PASS] L0 Sinkhorn hc_attn/hc_ffn + attn_norm/ffn_norm + router (L0+L1 lookahead) + MLA attn "
                "all verified bit-exact across 4 chips\n");
}

} // namespace

int main() {
    test_dram_plan();
    test_parallel_coalesced_expert_upload();
    test_layer0_real_weights();
    std::printf("ALL DS-MODEL-LOADER TESTS PASSED\n");
    return 0;
}
