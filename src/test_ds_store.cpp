// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host unit test for DeepSeek-V4.1-Flash safetensors loader, packed 4-bit MXFP4 expert store,
// hugepage memory, checksums (ds_ttmx_sum), expert_use.npy, and LRU slot management.

#include "ds_c_api.h"
#include "ds_config.h"
#include "ds_cpu_experts.h"
#include "ds_expert_store.h"
#include "ds_fw_common.h"
#include "ds_model_loader.h"
#include "ds_safetensors.h"
#include "ds_weight_cache.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr const char *kCheckpointDir = "/home/ttuser/work/models/DeepSeek-V4.1-Flash-1214";
constexpr const char *kPackedPath = "/home/ttuser/work/scratch/deepseek_packed/experts.bin";
constexpr const char *kExpertUsePath =
    "/home/ttuser/work/nemochonk-ds-fast-int/ttmx/models/deepseek_v41/expert_use.npy";

[[noreturn]] void fail(const std::string &msg) {
    std::fprintf(stderr, "[FAIL] %s\n", msg.c_str());
    std::exit(1);
}

void require_tensor(const ds::DsSafetensors &st, const std::string &name, ds::DsDtype dt,
                    std::initializer_list<uint64_t> shape, size_t &checked) {
    std::string err;
    if (!st.check_tensor(name, dt, shape, &err)) {
        fail(err);
    }
    ++checked;
}

void test_safetensors_schema(const ds::DsSafetensors &st) {
    if (st.shard_count() != 48u) {
        fail("expected 48 safetensors shards, got " + std::to_string(st.shard_count()));
    }

    size_t checked = 0u;
    using DT = ds::DsDtype;

    // Top-level tensors.
    require_tensor(st, "embed.weight", DT::BF16, {DS_VOCAB, ds::DS_WIDTH}, checked);
    require_tensor(st, "norm.weight", DT::BF16, {ds::DS_WIDTH}, checked);
    require_tensor(st, "head.weight", DT::BF16, {DS_VOCAB, ds::DS_WIDTH}, checked);

    // All 40 transformer layers (non-expert weights + KV/Index sources + Engram).
    for (uint32_t l = 0u; l < DS_NUM_LAYERS; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";

        // Hyper-connections.
        require_tensor(st, p + "hc_attn_fn", DT::F32, {ds::DS_HC_FN_ROWS, ds::DS_HC_FN_COLS}, checked);
        require_tensor(st, p + "hc_attn_scale", DT::F32, {ds::DS_HC_SCALE_LEN}, checked);
        require_tensor(st, p + "hc_attn_base", DT::F32, {ds::DS_HC_FN_ROWS}, checked);
        require_tensor(st, p + "hc_ffn_fn", DT::F32, {ds::DS_HC_FN_ROWS, ds::DS_HC_FN_COLS}, checked);
        require_tensor(st, p + "hc_ffn_scale", DT::F32, {ds::DS_HC_SCALE_LEN}, checked);
        require_tensor(st, p + "hc_ffn_base", DT::F32, {ds::DS_HC_FN_ROWS}, checked);

        // Layer norms.
        require_tensor(st, p + "attn_norm.weight", DT::BF16, {ds::DS_WIDTH}, checked);
        require_tensor(st, p + "ffn_norm.weight", DT::BF16, {ds::DS_WIDTH}, checked);

        // Attention.
        require_tensor(st, p + "attn.attn_sink", DT::F32, {ds::DS_NUM_ATTN_HEADS}, checked);
        require_tensor(st, p + "attn.q_norm.weight", DT::BF16, {ds::DS_Q_LORA_RANK}, checked);
        require_tensor(st, p + "attn.kv_norm.weight", DT::BF16, {DS_HEAD_DIM}, checked);
        require_tensor(st, p + "attn.wq_a.weight", DT::F8_E4M3, {ds::DS_Q_LORA_RANK, ds::DS_WIDTH}, checked);
        require_tensor(st, p + "attn.wq_a.scale", DT::F8_E8M0, {ds::DS_Q_LORA_RANK / 32u, ds::DS_WIDTH / 32u}, checked);
        require_tensor(st, p + "attn.wq_b.weight", DT::F8_E4M3, {ds::DS_WQ_B_OUT, ds::DS_Q_LORA_RANK}, checked);
        require_tensor(st, p + "attn.wq_b.scale", DT::F8_E8M0, {ds::DS_WQ_B_OUT / 32u, ds::DS_Q_LORA_RANK / 32u}, checked);
        require_tensor(st, p + "attn.wkv.weight", DT::F8_E4M3, {DS_HEAD_DIM, ds::DS_WIDTH}, checked);
        require_tensor(st, p + "attn.wkv.scale", DT::F8_E8M0, {DS_HEAD_DIM / 32u, ds::DS_WIDTH / 32u}, checked);
        require_tensor(st, p + "attn.wo_a.weight", DT::F8_E4M3, {ds::DS_WO_A_OUT, ds::DS_WO_A_IN}, checked);
        require_tensor(st, p + "attn.wo_a.scale", DT::F8_E8M0, {ds::DS_WO_A_OUT / 32u, ds::DS_WO_A_IN / 32u}, checked);
        require_tensor(st, p + "attn.wo_b.weight", DT::F8_E4M3, {ds::DS_WIDTH, ds::DS_WO_A_OUT}, checked);
        require_tensor(st, p + "attn.wo_b.scale", DT::F8_E8M0, {ds::DS_WIDTH / 32u, ds::DS_WO_A_OUT / 32u}, checked);

        // KV source layers (2, 8, 14, 20).
        if (ds::ds_is_kv_source(l)) {
            require_tensor(st, p + "attn.compressor.norm.weight", DT::BF16, {DS_HEAD_DIM}, checked);
            require_tensor(st, p + "attn.compressor.wkv.weight", DT::BF16, {DS_HEAD_DIM, ds::DS_WIDTH}, checked);
            if (ds::ds_compress_ratio(l) == 2u) {
                require_tensor(st, p + "attn.compressor.wgate.weight", DT::BF16, {DS_HEAD_DIM, ds::DS_WIDTH}, checked);
            }
            require_tensor(st, p + "attn.indexer.k_norm.weight", DT::BF16, {ds::DS_INDEX_HEAD_DIM}, checked);
            require_tensor(st, p + "attn.indexer.wk.weight", DT::BF16, {ds::DS_INDEX_HEAD_DIM, DS_HEAD_DIM}, checked);
        }

        // Index chooser layers (2, 8, 14, 20, 24, 28, 32, 36).
        if (ds::ds_is_index_source(l)) {
            require_tensor(st, p + "attn.indexer.weights_proj.weight", DT::BF16, {ds::DS_INDEX_N_HEADS, ds::DS_WIDTH}, checked);
            require_tensor(st, p + "attn.indexer.wq_b.weight", DT::F8_E4M3,
                           {ds::DS_INDEX_N_HEADS * ds::DS_INDEX_HEAD_DIM, ds::DS_Q_LORA_RANK}, checked);
            require_tensor(st, p + "attn.indexer.wq_b.scale", DT::F8_E8M0,
                           {(ds::DS_INDEX_N_HEADS * ds::DS_INDEX_HEAD_DIM) / 32u, ds::DS_Q_LORA_RANK / 32u}, checked);
        }

        // MoE router & shared expert.
        require_tensor(st, p + "ffn.gate.weight", DT::BF16, {ds::DS_NUM_ROUTED_EXPERTS, ds::DS_WIDTH}, checked);
        require_tensor(st, p + "ffn.gate.bias", DT::F32, {ds::DS_NUM_ROUTED_EXPERTS}, checked);
        require_tensor(st, p + "ffn.shared_experts.w1.weight", DT::F8_E4M3, {ds::DS_MOE_INTERMEDIATE, ds::DS_WIDTH}, checked);
        require_tensor(st, p + "ffn.shared_experts.w1.scale", DT::F8_E8M0,
                       {ds::DS_MOE_INTERMEDIATE / 32u, ds::DS_WIDTH / 32u}, checked);
        require_tensor(st, p + "ffn.shared_experts.w2.weight", DT::F8_E4M3, {ds::DS_WIDTH, ds::DS_MOE_INTERMEDIATE}, checked);
        require_tensor(st, p + "ffn.shared_experts.w2.scale", DT::F8_E8M0,
                       {ds::DS_WIDTH / 32u, ds::DS_MOE_INTERMEDIATE / 32u}, checked);
        require_tensor(st, p + "ffn.shared_experts.w3.weight", DT::F8_E4M3, {ds::DS_MOE_INTERMEDIATE, ds::DS_WIDTH}, checked);
        require_tensor(st, p + "ffn.shared_experts.w3.scale", DT::F8_E8M0,
                       {ds::DS_MOE_INTERMEDIATE / 32u, ds::DS_WIDTH / 32u}, checked);

        // Engram layers (1 and 14).
        if (ds::ds_is_engram_layer(l)) {
            const uint64_t rows = ds::DS_ENGRAM_NUM_EMBEDDINGS[static_cast<size_t>(ds::ds_engram_index(l))];
            require_tensor(st, p + "engram.embed.weight", DT::F8_E4M3, {rows, ds::DS_ENGRAM_HEAD_DIM}, checked);
            require_tensor(st, p + "engram.embed.scale", DT::F8_E8M0, {rows, ds::DS_ENGRAM_N_HEADS}, checked);
            require_tensor(st, p + "engram.q_weight", DT::BF16, {ds::DS_COPIES, ds::DS_WIDTH}, checked);
            require_tensor(st, p + "engram.k_weight", DT::BF16, {ds::DS_COPIES, ds::DS_WIDTH}, checked);
            require_tensor(st, p + "engram.wkv.weight", DT::F8_E4M3, {ds::DS_ENGRAM_WKV_OUT, ds::DS_ENGRAM_ROW_WIDTH}, checked);
            require_tensor(st, p + "engram.wkv.scale", DT::F8_E8M0,
                           {ds::DS_ENGRAM_WKV_OUT / 32u, ds::DS_ENGRAM_ROW_WIDTH / 32u}, checked);
        }
    }

    // DSpark (3 MTP layers).
    require_tensor(st, "mtp.0.main_norm.weight", DT::BF16, {ds::DS_WIDTH}, checked);
    require_tensor(st, "mtp.0.main_proj.weight", DT::F8_E4M3, {ds::DS_WIDTH, 3u * ds::DS_WIDTH}, checked);
    require_tensor(st, "mtp.0.main_proj.scale", DT::F8_E8M0, {ds::DS_WIDTH / 32u, (3u * ds::DS_WIDTH) / 32u}, checked);

    for (uint32_t m = 0u; m < ds::DS_MTP_LAYERS; ++m) {
        const std::string p = "mtp." + std::to_string(m) + ".";
        require_tensor(st, p + "hc_attn_fn", DT::F32, {ds::DS_HC_FN_ROWS, ds::DS_HC_FN_COLS}, checked);
        require_tensor(st, p + "hc_attn_scale", DT::F32, {ds::DS_HC_SCALE_LEN}, checked);
        require_tensor(st, p + "hc_attn_base", DT::F32, {ds::DS_HC_FN_ROWS}, checked);
        require_tensor(st, p + "hc_ffn_fn", DT::F32, {ds::DS_HC_FN_ROWS, ds::DS_HC_FN_COLS}, checked);
        require_tensor(st, p + "hc_ffn_scale", DT::F32, {ds::DS_HC_SCALE_LEN}, checked);
        require_tensor(st, p + "hc_ffn_base", DT::F32, {ds::DS_HC_FN_ROWS}, checked);
        require_tensor(st, p + "attn_norm.weight", DT::BF16, {ds::DS_WIDTH}, checked);
        require_tensor(st, p + "ffn_norm.weight", DT::BF16, {ds::DS_WIDTH}, checked);
        require_tensor(st, p + "attn.attn_sink", DT::F32, {ds::DS_NUM_ATTN_HEADS}, checked);
        require_tensor(st, p + "attn.q_norm.weight", DT::BF16, {ds::DS_Q_LORA_RANK}, checked);
        require_tensor(st, p + "attn.kv_norm.weight", DT::BF16, {DS_HEAD_DIM}, checked);
        require_tensor(st, p + "attn.wq_a.weight", DT::F8_E4M3, {ds::DS_Q_LORA_RANK, ds::DS_WIDTH}, checked);
        require_tensor(st, p + "attn.wq_b.weight", DT::F8_E4M3, {ds::DS_WQ_B_OUT, ds::DS_Q_LORA_RANK}, checked);
        require_tensor(st, p + "attn.wkv.weight", DT::F8_E4M3, {DS_HEAD_DIM, ds::DS_WIDTH}, checked);
        require_tensor(st, p + "attn.wo_a.weight", DT::F8_E4M3, {ds::DS_WO_A_OUT, ds::DS_WO_A_IN}, checked);
        require_tensor(st, p + "attn.wo_b.weight", DT::F8_E4M3, {ds::DS_WIDTH, ds::DS_WO_A_OUT}, checked);
        require_tensor(st, p + "ffn.gate.weight", DT::BF16, {ds::DS_DSPARK_ROUTED_EXPERTS, ds::DS_WIDTH}, checked);
        require_tensor(st, p + "ffn.gate.bias", DT::F32, {ds::DS_DSPARK_ROUTED_EXPERTS}, checked);
        require_tensor(st, p + "ffn.shared_experts.w1.weight", DT::F8_E4M3, {ds::DS_MOE_INTERMEDIATE, ds::DS_WIDTH}, checked);
        require_tensor(st, p + "ffn.shared_experts.w2.weight", DT::F8_E4M3, {ds::DS_WIDTH, ds::DS_MOE_INTERMEDIATE}, checked);
        require_tensor(st, p + "ffn.shared_experts.w3.weight", DT::F8_E4M3, {ds::DS_MOE_INTERMEDIATE, ds::DS_WIDTH}, checked);
    }

    require_tensor(st, "mtp.2.norm.weight", DT::BF16, {ds::DS_WIDTH}, checked);
    require_tensor(st, "mtp.2.markov_head.embed.weight", DT::BF16, {DS_VOCAB, DS_DSPARK_MARKOV_RANK}, checked);
    require_tensor(st, "mtp.2.markov_head.head.weight", DT::BF16, {DS_VOCAB, DS_DSPARK_MARKOV_RANK}, checked);
    require_tensor(st, "mtp.2.confidence_head.proj.weight", DT::BF16, {1u, ds::DS_WIDTH + DS_DSPARK_MARKOV_RANK}, checked);

    std::printf("[PASS] safetensors: %zu shards, %zu total tensors, %zu non-expert/Engram/DSpark tensors verified, id=%s\n",
                st.shard_count(), st.tensor_count(), checked, st.checkpoint_identity().c_str());
}

void test_packed_experts_and_store(const ds::DsSafetensors &st) {
    std::string err;
    ds::DsPackedExpertsFile packed;
    if (!packed.open(kPackedPath, st.checkpoint_identity(), &err)) {
        fail("packed.open failed: " + err);
    }
    if (packed.num_experts() < 2u) {
        fail("expected at least 2 experts in packed file");
    }

    // Read 2 experts (first and last) into 2 MiB hugepage-aligned host memory and verify 64-bit ttmx_sum checksums.
    ds::DsHugeBuffer buf;
    if (!buf.allocate(2u * ds::DS_EXPERT_BYTES, false, &err)) {
        fail("hugepage allocate failed: " + err);
    }
    if (!buf.is_hugepage_aligned()) {
        fail("DsHugeBuffer is not 2 MiB aligned");
    }

    const ds::DsPackedEntry &e0 = packed.entries().front();
    const ds::DsPackedEntry &e1 = packed.entries().back();
    const ds::DsPackedEntry *targets[2] = {&e0, &e1};

    for (size_t idx = 0u; idx < 2u; ++idx) {
        uint8_t *chip_ptrs[ds::DS_NUM_CHIPS];
        uint8_t *base = buf.data() + idx * ds::DS_EXPERT_BYTES;
        for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
            chip_ptrs[c] = base + c * ds::DS_EXPERT_PIECE;
        }
        if (!packed.read_expert(targets[idx]->key.layer, targets[idx]->key.expert, chip_ptrs, true, &err)) {
            fail("read_expert failed: " + err);
        }
        // Double-check checksums explicitly against header sums.
        const size_t words = ds::DS_EXPERT_PIECE / sizeof(uint64_t);
        for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
            const uint64_t s = ds::ds_ttmx_sum(reinterpret_cast<const uint64_t *>(chip_ptrs[c]), words);
            if (s != targets[idx]->sums[c]) {
                fail("explicit ds_ttmx_sum mismatch");
            }
        }
    }

    std::printf("[PASS] experts.bin: %zu packed experts, identity matched, 2 experts read into 2 MiB hugepages "
                "((%u,%u) & (%u,%u)) with all 8 chip checksums verified\n",
                packed.num_experts(), e0.key.layer, e0.key.expert, e1.key.layer, e1.key.expert);

    // Verify ds_pack_expert_from_safetensors is bit-exact with experts.bin on e0 (e.g. (0, 102)).
    {
        ds::DsHugeBuffer sf_buf;
        if (!sf_buf.allocate(ds::DS_EXPERT_BYTES, false, &err)) {
            fail("sf_buf allocate failed: " + err);
        }
        uint8_t *sf_ptrs[ds::DS_NUM_CHIPS];
        for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
            sf_ptrs[c] = sf_buf.data() + c * ds::DS_EXPERT_PIECE;
        }
        if (!ds::ds_pack_expert_from_safetensors(st, e0.key.layer, e0.key.expert, sf_ptrs, &err)) {
            fail("ds_pack_expert_from_safetensors failed: " + err);
        }
        const size_t words = ds::DS_EXPERT_PIECE / sizeof(uint64_t);
        for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
            const uint64_t s = ds::ds_ttmx_sum(reinterpret_cast<const uint64_t *>(sf_ptrs[c]), words);
            if (s != e0.sums[c]) {
                fail("ds_pack_expert_from_safetensors checksum mismatch on chip " + std::to_string(c));
            }
        }
        std::printf("[PASS] ds_pack_expert_from_safetensors(%u,%u): all 4 chip 64-bit ds_ttmx_sum checksums "
                    "bit-exact with experts.bin\n", e0.key.layer, e0.key.expert);
    }

    // Load expert_use.npy and test DsExpertStore LRU + hot preload + upload hook (CPU-only, no cards touched).
    uint32_t counts[DS_NUM_LAYERS][ds::DS_NUM_ROUTED_EXPERTS];
    float share[DS_NUM_LAYERS][ds::DS_NUM_ROUTED_EXPERTS];
    if (!ds::ds_load_expert_use_npy(kExpertUsePath, counts, share, &err)) {
        fail("ds_load_expert_use_npy failed: " + err);
    }

    ds::DsExpertStore store;
    if (!store.init(/*host_slots=*/4u, /*card_slots=*/8u, /*slot_dram_base=*/0x10000000ull,
                    /*slot_dram_stride=*/ds::DS_EXPERT_BANK_STRIDE, /*populate_write=*/false, &err)) {
        fail("store.init failed: " + err);
    }
    store.attach_packed_file(&packed);
    store.attach_safetensors(&st);

    size_t mock_uploads = 0u;
    store.set_upload_callback([&](uint32_t /*slot*/, uint64_t dram_addr,
                                  const uint8_t *const chip_ptrs[ds::DS_NUM_CHIPS]) {
        if (dram_addr == 0u || chip_ptrs[0] == nullptr) fail("invalid upload callback args");
        ++mock_uploads;
    });

    const size_t hot = store.preload_hot_experts(counts, /*hot_slots=*/2u, /*load_bytes=*/false, &err);
    if (hot != 2u || store.fixed_count() != 2u) {
        fail("preload_hot_experts did not fix 2 slots");
    }

    // Require 2 packed experts through the store (triggers disk read + host hugepage cache + mock upload).
    uint16_t req_e[1] = {e0.key.expert};
    uint32_t req_slots[1] = {0u};
    if (!store.require(e0.key.layer, req_e, 1u, req_slots, &err)) {
        fail("store.require(e0) failed: " + err);
    }
    if (store.slot_table()[e0.key.layer][e0.key.expert] == 0u) {
        fail("ds_slot_table not updated after require");
    }
    store.release(e0.key.layer, req_e, 1u);

    // Require again -> must hit.
    const uint64_t hits_before = store.stats().hits;
    if (!store.require(e0.key.layer, req_e, 1u, req_slots, &err)) {
        fail("store.require(e0) second time failed: " + err);
    }
    if (store.stats().hits != hits_before + 1u) {
        fail("expected cache hit on second require");
    }
    store.release(e0.key.layer, req_e, 1u);

    // Fill remaining 5 evictable slots + 1 more to trigger LRU eviction (without evicting fixed slots).
    uint16_t batch[6] = {0u, 1u, 2u, 3u, 4u, 5u};
    uint32_t batch_slots[6]{};
    if (!store.require(39u, batch, 6u, batch_slots, &err)) {
        fail("store.require(batch 6) failed: " + err);
    }
    store.release(39u, batch, 6u);
    if (store.stats().evictions == 0u || mock_uploads < 1u) {
        fail("expected >=1 eviction and >=1 mock upload");
    }

    std::printf("[PASS] expert_store: expert_use.npy loaded, 2 hot fixed slots, LRU eviction verified "
                "(hits=%llu, misses=%llu, evictions=%llu, disk_reads=%llu, uploads=%zu)\n",
                static_cast<unsigned long long>(store.stats().hits),
                static_cast<unsigned long long>(store.stats().misses),
                static_cast<unsigned long long>(store.stats().evictions),
                static_cast<unsigned long long>(store.stats().disk_reads),
                mock_uploads);
}

void test_cpu_experts_avx512(const ds::DsSafetensors &st) {
    std::string err;
    ds::DsCpuExperts cpu;
    const auto t_init0 = std::chrono::steady_clock::now();
    if (!cpu.init(st, 0u, &err)) {
        fail("DsCpuExperts::init failed: " + err);
    }
    const double init_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_init0).count();

    // Deterministic synthetic BF16 input for 6 rows
    constexpr uint32_t kRows = 6u;
    std::vector<uint16_t> x_bf16(kRows * ds::DS_WIDTH);
    for (uint32_t r = 0u; r < kRows; ++r) {
        for (uint32_t i = 0u; i < ds::DS_WIDTH; ++i) {
            const float v = std::sin(float((r + 1u) * (i + 1u)) * 0.0137f) * 0.75f;
            uint32_t u = 0u;
            std::memcpy(&u, &v, sizeof(u));
            u += 0x7FFFu + ((u >> 16u) & 1u);
            x_bf16[size_t(r) * ds::DS_WIDTH + i] = static_cast<uint16_t>(u >> 16u);
        }
    }

    // 1. Verify PCC >= 0.9999 on real expert (0, 102) vs scalar FP32 reference
    constexpr uint32_t kLayer = 0u;
    constexpr uint16_t kExpert = 102u;
    constexpr float kWeight = 0.42f;
    std::vector<float> ref_out(ds::DS_WIDTH, 0.0f);
    if (!cpu.compute_expert_ref_fp32(kLayer, kExpert, x_bf16.data(), kWeight, ref_out.data())) {
        fail("compute_expert_ref_fp32 failed");
    }

    ds::DsCpuExpertTask task{};
    task.expert_id = kExpert;
    task.weights[0] = kWeight;
    std::vector<float> avx_out(ds::DS_WIDTH, 0.0f);
    cpu.compute_layer(kLayer, x_bf16.data(), 1u, &task, 1u, avx_out.data());

    double mean_a = 0.0, mean_b = 0.0;
    for (uint32_t i = 0u; i < ds::DS_WIDTH; ++i) {
        mean_a += double(ref_out[i]);
        mean_b += double(avx_out[i]);
    }
    mean_a /= double(ds::DS_WIDTH);
    mean_b /= double(ds::DS_WIDTH);
    double num = 0.0, da = 0.0, db = 0.0, max_abs = 0.0;
    for (uint32_t i = 0u; i < ds::DS_WIDTH; ++i) {
        const double a = double(ref_out[i]) - mean_a;
        const double b = double(avx_out[i]) - mean_b;
        num += a * b;
        da += a * a;
        db += b * b;
        max_abs = std::max(max_abs, std::abs(double(ref_out[i]) - double(avx_out[i])));
    }
    const double pcc = (da > 0.0 && db > 0.0) ? (num / std::sqrt(da * db)) : 0.0;
    if (pcc < 0.9999) {
        fail("DsCpuExperts AVX-512 PCC too low on expert (0, 102): " + std::to_string(pcc));
    }

    // 2. Verify multi-row (6-row) multi-expert (3 cold experts) accumulation matches sum of refs!
    ds::DsCpuExpertTask batch[3]{};
    batch[0].expert_id = 102u;
    batch[0].weights[0] = 0.35f;
    batch[0].weights[3] = 0.25f;
    batch[1].expert_id = 17u;
    batch[1].weights[0] = 0.40f;
    batch[1].weights[5] = 0.30f;
    batch[2].expert_id = 255u;
    batch[2].weights[2] = 0.50f;

    std::vector<float> multi_avx(kRows * ds::DS_WIDTH, 0.0f);
    cpu.compute_layer(kLayer, x_bf16.data(), kRows, batch, 3u, multi_avx.data());

    std::vector<float> multi_ref(kRows * ds::DS_WIDTH, 0.0f);
    std::vector<float> tmp_ref(ds::DS_WIDTH, 0.0f);
    for (int t = 0; t < 3; ++t) {
        for (uint32_t r = 0u; r < kRows; ++r) {
            if (batch[t].weights[r] == 0.0f) continue;
            cpu.compute_expert_ref_fp32(kLayer, batch[t].expert_id, x_bf16.data() + size_t(r) * ds::DS_WIDTH,
                                        batch[t].weights[r], tmp_ref.data());
            for (uint32_t i = 0u; i < ds::DS_WIDTH; ++i) {
                multi_ref[size_t(r) * ds::DS_WIDTH + i] += tmp_ref[i];
            }
        }
    }
    double m_num = 0.0, m_da = 0.0, m_db = 0.0;
    for (size_t i = 0u; i < multi_ref.size(); ++i) {
        m_num += double(multi_ref[i]) * double(multi_avx[i]);
        m_da += double(multi_ref[i]) * double(multi_ref[i]);
        m_db += double(multi_avx[i]) * double(multi_avx[i]);
    }
    const double multi_pcc = (m_da > 0.0 && m_db > 0.0) ? (m_num / std::sqrt(m_da * m_db)) : 0.0;
    if (multi_pcc < 0.9999) {
        fail("DsCpuExperts 6-row multi-expert PCC too low: " + std::to_string(multi_pcc));
    }

    // 3. Benchmark latency on Ryzen 7 9700X (1 cold expert x 1 row, and 3 cold experts x 6 rows)
    for (int w = 0; w < 3; ++w) {
        cpu.compute_layer(kLayer, x_bf16.data(), 1u, &task, 1u, avx_out.data());
    }
    constexpr int kIters = 20;
    const auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        cpu.compute_layer(kLayer, x_bf16.data(), 1u, &task, 1u, avx_out.data());
    }
    const double ms_1exp =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / double(kIters);

    const auto t2 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        cpu.compute_layer(kLayer, x_bf16.data(), kRows, batch, 3u, multi_avx.data());
    }
    const double ms_3exp =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count() / double(kIters);

    std::printf("[PASS] cpu_experts (Zen-5 AVX-512, %u threads, init=%.1f ms): "
                "expert(0,102) PCC=%.6f (max_abs=%.6f), 6-row 3-exp PCC=%.6f | "
                "1-exp=%.3f ms, 3-exp(6-row)=%.3f ms (%.3f ms/exp)\n",
                cpu.num_threads(), init_ms, pcc, max_abs, multi_pcc, ms_1exp, ms_3exp, ms_3exp / 3.0);

    // 4. Verify pin_cold_experts_in_ram on 20 experts (376 MiB DDR5 hugepage arena, >> 32 MiB L3!) -> PCC = 1.000000!
    constexpr size_t kPinCount = 20u;
    std::vector<std::pair<uint16_t, uint16_t>> pin_list = {
        {0u, 102u}, {0u, 17u},  {0u, 255u}, {0u, 1u},   {0u, 12u},
        {0u, 33u},  {0u, 48u},  {0u, 64u},  {0u, 79u},  {0u, 91u},
        {0u, 115u}, {0u, 130u}, {0u, 147u}, {0u, 162u}, {0u, 188u},
        {0u, 204u}, {0u, 221u}, {0u, 270u}, {0u, 311u}, {0u, 350u},
    };
    const auto t_pin0 = std::chrono::steady_clock::now();
    if (!cpu.pin_cold_experts_in_ram(pin_list, kPinCount, 8u, &err)) {
        fail("pin_cold_experts_in_ram failed: " + err);
    }
    const double pin_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pin0).count();
    if (cpu.pinned_expert_count() != kPinCount || cpu.pinned_arena_bytes() < kPinCount * 18800640u) {
        fail("pin_cold_experts_in_ram count/bytes mismatch");
    }

    std::vector<float> pinned_out(kRows * ds::DS_WIDTH, 0.0f);
    cpu.compute_layer(kLayer, x_bf16.data(), kRows, batch, 3u, pinned_out.data());
    double p_num = 0.0, p_da = 0.0, p_db = 0.0, p_max_diff = 0.0;
    for (size_t i = 0u; i < multi_avx.size(); ++i) {
        p_num += double(multi_avx[i]) * double(pinned_out[i]);
        p_da += double(multi_avx[i]) * double(multi_avx[i]);
        p_db += double(pinned_out[i]) * double(pinned_out[i]);
        p_max_diff = std::max(p_max_diff, std::abs(double(multi_avx[i]) - double(pinned_out[i])));
    }
    const double pinned_pcc = (p_da > 0.0 && p_db > 0.0) ? (p_num / std::sqrt(p_da * p_db)) : 0.0;
    if (pinned_pcc < 0.999999 || p_max_diff > 0.0) {
        fail("pin_cold_experts_in_ram output diverged: PCC=" + std::to_string(pinned_pcc) +
             " max_diff=" + std::to_string(p_max_diff));
    }

    // 5. Realistic uncached DDR5-pinned 20-expert (6-row) streaming benchmark (376 MiB >> 32 MiB L3)
    ds::DsCpuExpertTask batch20[kPinCount]{};
    for (size_t i = 0u; i < kPinCount; ++i) {
        batch20[i].expert_id = pin_list[i].second;
        // Mix of 1-row (~60%) and 2-3 row (~40%) experts matching real 6-row speculative verify
        batch20[i].weights[i % kRows] = 0.35f;
        if (i % 3u == 0u) {
            batch20[i].weights[(i + 2u) % kRows] = 0.25f;
        }
        if (i % 5u == 0u) {
            batch20[i].weights[(i + 4u) % kRows] = 0.20f;
        }
    }
    // Warmup 1 pass
    cpu.compute_layer(kLayer, x_bf16.data(), kRows, batch20, uint32_t(kPinCount), pinned_out.data());
    constexpr int kDdrIters = 10;
    const auto t_ddr0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kDdrIters; ++it) {
        cpu.compute_layer(kLayer, x_bf16.data(), kRows, batch20, uint32_t(kPinCount), pinned_out.data());
    }
    const double ms_20exp =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ddr0).count() /
        double(kDdrIters);
    const double ms_per_exp = ms_20exp / double(kPinCount);
    const double gbps = (double(kPinCount) * 18800640.0 / 1.0e9) / (ms_20exp / 1000.0);

    std::printf("[PASS] pin_cold_experts_in_ram: %zu experts (%.1f MiB DDR5 arena) pinned in %.1f ms | "
                "bit-exact PCC=%.6f (max_diff=%.6f) | 20-exp DDR5(6-row)=%.3f ms (%.3f ms/exp, %.1f GB/s)\n",
                kPinCount, double(cpu.pinned_arena_bytes()) / double(1ull << 20), pin_ms, pinned_pcc, p_max_diff,
                ms_20exp, ms_per_exp, gbps);

    // 5b. Stage-20A/20B: Verify expert-parallel decode vs chunk-parallel FP32 parity across m_rows = {1,2,4,6}
    //     and num_cold = {1,3,4,5,8,9,10,11,12,17} (including hybrid EP+CP waves and stale output buffer),
    //     plus 200-iter rapid alternating stress test (m=22 CP <-> m=6 hybrid EP+CP) and DDR5 streaming speedup!
    {
        const uint32_t test_rows[] = {1u, 2u, 4u, 6u};
        const uint32_t test_cold[] = {1u, 3u, 4u, 5u, 8u, 9u, 10u, 11u, 12u, 17u};
        double worst_abs_diff = 0.0;
        std::vector<float> out_ep(kRows * ds::DS_WIDTH, 0.0f);
        std::vector<float> out_cp(kRows * ds::DS_WIDTH, 0.0f);
        for (uint32_t mr : test_rows) {
            for (uint32_t nc : test_cold) {
                ds::DsCpuExpertTask sub[20]{};
                for (uint32_t i = 0u; i < nc; ++i) {
                    sub[i].expert_id = pin_list[i].second;
                    sub[i].weights[i % mr] = 0.35f;
                    if (mr > 1u && (i % 3u) == 0u) sub[i].weights[(i + 1u) % mr] = 0.25f;
                    if (mr > 2u && (i % 5u) == 0u) sub[i].weights[(i + 2u) % mr] = 0.20f;
                }
                std::fill(out_ep.begin(), out_ep.end(), 12345.0f);
                std::fill(out_cp.begin(), out_cp.end(), -54321.0f);
                cpu.compute_layer(kLayer, x_bf16.data(), mr, sub, nc, out_ep.data());
                cpu.compute_layer_chunk_parallel(kLayer, x_bf16.data(), mr, sub, nc, out_cp.data());
                for (size_t idx = 0u; idx < size_t(mr) * ds::DS_WIDTH; ++idx) {
                    const double d = std::abs(double(out_ep[idx]) - double(out_cp[idx]));
                    if (d > worst_abs_diff) worst_abs_diff = d;
                }
            }
        }
        if (worst_abs_diff > 5e-6) {
            fail("Stage-20B expert-parallel vs chunk-parallel FP32 parity failed: worst_abs_diff=" +
                 std::to_string(worst_abs_diff));
        }

        // Stage-20B: 200-iteration rapid back-to-back stress loop alternating m_rows=22 (nc=15 CP) and m_rows=6 (nc=9 hybrid EP+CP)
        constexpr uint32_t kStressRows = 22u;
        std::vector<uint16_t> x_stress(size_t(kStressRows) * ds::DS_WIDTH);
        for (uint32_t r = 0u; r < kStressRows; ++r) {
            std::memcpy(x_stress.data() + size_t(r) * ds::DS_WIDTH,
                        x_bf16.data() + size_t(r % kRows) * ds::DS_WIDTH, ds::DS_WIDTH * sizeof(uint16_t));
        }
        ds::DsCpuExpertTask stress_cp[15]{};
        for (uint32_t i = 0u; i < 15u; ++i) {
            stress_cp[i].expert_id = pin_list[i].second;
            stress_cp[i].weights[i % kStressRows] = 0.30f;
            stress_cp[i].weights[(i * 3u + 1u) % kStressRows] = 0.25f;
        }
        ds::DsCpuExpertTask stress_hyb[9]{};
        for (uint32_t i = 0u; i < 9u; ++i) {
            stress_hyb[i].expert_id = pin_list[i].second;
            stress_hyb[i].weights[i % kRows] = 0.40f;
            if ((i % 2u) == 0u) stress_hyb[i].weights[(i + 1u) % kRows] = 0.15f;
        }
        std::vector<float> ref_cp22(size_t(kStressRows) * ds::DS_WIDTH, 0.0f);
        std::vector<float> ref_hyb6(size_t(kRows) * ds::DS_WIDTH, 0.0f);
        cpu.compute_layer_chunk_parallel(kLayer, x_stress.data(), kStressRows, stress_cp, 15u, ref_cp22.data());
        cpu.compute_layer_chunk_parallel(kLayer, x_bf16.data(), kRows, stress_hyb, 9u, ref_hyb6.data());
        std::vector<float> cur_cp22(size_t(kStressRows) * ds::DS_WIDTH, 0.0f);
        std::vector<float> cur_hyb6(size_t(kRows) * ds::DS_WIDTH, 0.0f);
        double stress_worst = 0.0;
        for (int iter = 0; iter < 200; ++iter) {
            std::fill(cur_cp22.begin(), cur_cp22.end(), 999.0f);
            cpu.compute_layer(kLayer, x_stress.data(), kStressRows, stress_cp, 15u, cur_cp22.data());
            for (size_t idx = 0u; idx < cur_cp22.size(); ++idx) {
                const double d = std::abs(double(cur_cp22[idx]) - double(ref_cp22[idx]));
                if (d > stress_worst) stress_worst = d;
            }
            std::fill(cur_hyb6.begin(), cur_hyb6.end(), -999.0f);
            cpu.compute_layer(kLayer, x_bf16.data(), kRows, stress_hyb, 9u, cur_hyb6.data());
            for (size_t idx = 0u; idx < cur_hyb6.size(); ++idx) {
                const double d = std::abs(double(cur_hyb6[idx]) - double(ref_hyb6[idx]));
                if (d > stress_worst) stress_worst = d;
            }
        }
        if (stress_worst > 5e-6) {
            fail("Stage-20B 200-iter alternating epoch stress test failed: stress_worst=" +
                 std::to_string(stress_worst));
        }

        // Benchmark 8-expert and 7-expert (realistic decode layer!) EP vs CP DDR5 streaming
        auto bench_nc = [&](uint32_t nc, double &ep_ms_out, double &cp_ms_out) {
            constexpr int kReps = 16;
            const auto te0 = std::chrono::steady_clock::now();
            for (int r = 0; r < kReps; ++r) {
                cpu.compute_layer(kLayer, x_bf16.data(), kRows, batch20, nc, out_ep.data());
            }
            ep_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count() /
                        double(kReps);
            const auto tc0 = std::chrono::steady_clock::now();
            for (int r = 0; r < kReps; ++r) {
                cpu.compute_layer_chunk_parallel(kLayer, x_bf16.data(), kRows, batch20, nc, out_cp.data());
            }
            cp_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count() /
                        double(kReps);
        };
        double ep7 = 0.0, cp7 = 0.0, ep8 = 0.0, cp8 = 0.0, ep12 = 0.0, cp12 = 0.0;
        bench_nc(7u, ep7, cp7);
        bench_nc(8u, ep8, cp8);
        bench_nc(12u, ep12, cp12);
        std::printf("[PASS] Stage-20B expert-parallel decode parity (m=1..6 x nc=1..17 + 200-iter stress): "
                    "max_abs_diff=%.2e stress=%.2e (<=5e-6) | 7-exp: EP=%.3f vs CP=%.3f ms | "
                    "8-exp: EP=%.3f vs CP=%.3f ms | 12-exp: EP=%.3f vs CP=%.3f ms\n",
                    worst_abs_diff, stress_worst, ep7, cp7, ep8, cp8, ep12, cp12);
    }

    // 5c. Stage-22A/22B: Verify DsAdaptivePromoter 8-thread (expert, chip) bank packing bit-exactness,
    //     stop_pred early exit, ds_build_exclusive_ddr5_pin_order, and dynamic DDR5 slot recycling on GDDR6 eviction!
    {
        ds::DsExpertStore astore;
        if (!astore.init(0u, 6u, 0x10000000ull, ds::DS_EXPERT_BANK_STRIDE, false, &err)) {
            fail("Stage-22 astore.init failed: " + err);
        }
        // Seed 2 fixed + 4 dynamic slots: slot 0 holds pin_list[0]=(0,100) (so it is BOTH GDDR6-resident and DDR5-pinned!),
        // while slots 1..5 hold unpinned experts (0,1)..(0,5) with (0,2) at the LRU head.
        const std::vector<ds::DsCachedExpertSlot> seed = {
            {0u, pin_list[0].second, 0u, 1u}, // fixed, already in cpu's DDR5 arena -> recyclable!
            {0u, 1u, 1u, 1u},                 // fixed
            {0u, 2u, 2u, 0u},                 // dynamic LRU head (unpinned!)
            {0u, 3u, 3u, 0u},                 // dynamic
            {0u, 4u, 4u, 0u},                 // dynamic
            {0u, 5u, 5u, 0u},                 // dynamic MRU tail
        };
        if (!astore.restore_cached_slots(seed, &err)) {
            fail("Stage-22 restore_cached_slots failed: " + err);
        }
        if (cpu.is_expert_pinned(0u, 2u) || !cpu.is_expert_pinned(0u, pin_list[0].second)) {
            fail("Stage-22 initial pin state unexpected");
        }

        // Verify ds_build_exclusive_ddr5_pin_order places all non-resident experts first and coldest dynamic second.
        std::vector<ds::DsExpertKey> fake_ranked;
        fake_ranked.reserve(10u);
        for (uint16_t e = 0u; e < 10u; ++e) {
            fake_ranked.push_back(ds::DsExpertKey{0u, e});
        }
        const auto ex_order = ds::ds_build_exclusive_ddr5_pin_order(fake_ranked, astore, 8u);
        // Non-resident among 0..9 are: 0, 6, 7, 8, 9 (5 experts). Remaining 3 slots take coldest dynamic: 5, 4, 3!
        if (ex_order.size() != 8u || ex_order[0].second != 0u || ex_order[4].second != 9u ||
            ex_order[5].second != 5u || ex_order[6].second != 4u || ex_order[7].second != 3u) {
            fail("Stage-22 ds_build_exclusive_ddr5_pin_order produced unexpected order");
        }

        // Capture uploaded bank buffers and wire eviction repin callback!
        constexpr size_t kAllBanksBytes = size_t(ds::DS_NUM_CHIPS) * ds::DS_EXPERT_CHIP_STAGING_BYTES;
        std::vector<uint8_t> captured_banks(kAllBanksBytes, 0u);
        std::vector<uint32_t> uploaded_slots;
        astore.set_upload_banks_callback([&](uint32_t slot, uint64_t /*addr*/, const uint8_t *banks) {
            uploaded_slots.push_back(slot);
            std::memcpy(captured_banks.data(), banks, kAllBanksBytes);
        });
        astore.set_evict_prepare_callback([&](uint16_t vl, uint16_t ve) {
            if (!cpu.ensure_expert_pinned(vl, ve, astore.slot_table())) {
                fail("Stage-22 ensure_expert_pinned failed during eviction of (" + std::to_string(vl) + "," +
                     std::to_string(ve) + ")");
            }
        });

        ds::DsAdaptivePromoter promoter;
        if (!promoter.init(&cpu, 8u, 8u, &err)) {
            fail("Stage-22 DsAdaptivePromoter::init failed: " + err);
        }
        // Score 4 cold experts: e5=7 (top), e3=5 (2nd), e4=3 (3rd), e2=1 (below min_score=2)
        const uint16_t e2 = pin_list[2].second;
        const uint16_t e3 = pin_list[3].second;
        const uint16_t e4 = pin_list[4].second;
        const uint16_t e5 = pin_list[5].second;
        promoter.record_miss(0u, e2, 1u); // score = 1
        promoter.record_miss(0u, e3, 2u); // score = 2
        promoter.record_miss(0u, e3, 1u); // score = 2 + 1 + 2 = 5
        promoter.record_miss(0u, e4, 3u); // score = 3
        promoter.record_miss(0u, e5, 7u); // score = 7

        // Stage-24: Verify pin-aware LRU eviction prefers a DDR5-pinned slot ((0,101) behind unpinned (0,2))
        // with 0 dynamic repins, then falls back cleanly to dynamic pread repinning when no LRU slot is pinned!
        {
            ds::DsExpertStore pstore;
            if (!pstore.init(0u, 4u, 0x10000000ull, ds::DS_EXPERT_BANK_STRIDE, false, &err)) {
                fail("Stage-24 pstore.init failed: " + err);
            }
            const std::vector<ds::DsCachedExpertSlot> pseed = {
                {0u, pin_list[0].second, 0u, 1u}, // fixed + DDR5-pinned
                {0u, 2u, 1u, 0u},                 // LRU head (unpinned!)
                {0u, pin_list[1].second, 2u, 0u}, // LRU #2 (DDR5-pinned!)
                {0u, 3u, 3u, 0u},                 // MRU (unpinned)
            };
            if (!pstore.restore_cached_slots(pseed, &err)) {
                fail("Stage-24 pstore.restore_cached_slots failed: " + err);
            }
            pstore.set_is_ddr5_pinned_callback([&](uint16_t l, uint16_t e) { return cpu.is_expert_pinned(l, e); });
            pstore.set_evict_prepare_callback([&](uint16_t vl, uint16_t ve) {
                (void)cpu.ensure_expert_pinned(vl, ve, pstore.slot_table());
            });
            uint16_t ul = 0u, ue = 0u;
            if (!pstore.peek_first_unpinned_lru(ul, ue, 8u) || ul != 0u || ue != 2u) {
                fail("Stage-24 peek_first_unpinned_lru did not find (0,2)");
            }
            std::vector<uint8_t> dummy_banks(kAllBanksBytes, 0u);
            if (!pstore.upload_prepacked_banks(0u, pin_list[6].second, dummy_banks.data(), &err)) {
                fail("Stage-24 pin-aware upload failed: " + err);
            }
            // Must have evicted pin_list[1] (already DDR5-pinned) and kept (0,2) with 0 dynamic repins!
            if (pstore.slot_table()[0u][2u] == 0u || pstore.slot_table()[0u][pin_list[1].second] != 0u ||
                cpu.dynamic_repin_count() != 0u) {
                fail("Stage-24 pin-aware card_evict_lru did not prefer DDR5-pinned slot with 0 repins");
            }
        }

        // Poll predicate stops right after 2 micro-batches (kMaxMicroBatch=1 => 2 experts: e5 and e3)!
        uint32_t poll_calls = 0u;
        ds::DsAdaptivePromoteStats pstats{};
        const uint32_t n_packed = promoter.pack_top_candidates_until(
            astore, 4u, 2u, [&]() { return (poll_calls++ >= 2u); }, &pstats);
        if (n_packed != 2u || promoter.ready_count() != 2u) {
            fail("Stage-22 stop_pred micro-batch count mismatch: packed=" + std::to_string(n_packed));
        }

        // Flush only 1st expert (e5, highest score!) -> evicts (0,2), triggering dynamic DDR5 repin of (0,2)!
        if (!promoter.flush_ready_to_store(astore, 1u, &pstats, &err)) {
            fail("Stage-22 flush_ready_to_store failed: " + err);
        }
        if (astore.slot_table()[0u][e5] == 0u || astore.slot_table()[0u][2u] != 0u || !promoter.was_promoted(0u, e5)) {
            fail("Stage-22 flush did not promote highest-scored candidate e5 or evict (0,2)");
        }
        if (!cpu.is_expert_pinned(0u, 2u) || cpu.is_expert_pinned(0u, pin_list[0].second) ||
            cpu.dynamic_repin_count() != 1u) {
            fail("Stage-22 dynamic DDR5 slot recycle invariant failed");
        }

        // Verify byte-exact bank staging match vs ds_prepack_expert_all_chips_banks!
        ds::DsCpuExpertRawPtrs raw_e5{};
        if (!cpu.get_expert_raw_ptrs(0u, e5, raw_e5)) {
            fail("Stage-22 get_expert_raw_ptrs(0, e5) failed");
        }
        std::vector<uint8_t> ref_banks(kAllBanksBytes, 0u);
        if (!ds::ds_prepack_expert_all_chips_banks(raw_e5.w1_nib, raw_e5.w1_sc, raw_e5.w3_nib, raw_e5.w3_sc,
                                                   raw_e5.w2_nib, raw_e5.w2_sc, nullptr, ref_banks.data())) {
            fail("Stage-22 ds_prepack_expert_all_chips_banks ref failed");
        }
        if (std::memcmp(captured_banks.data(), ref_banks.data(), kAllBanksBytes) != 0) {
            fail("Stage-22 DsAdaptivePromoter 8-thread bank pack mismatch vs reference!");
        }

        // Verify newly dynamically repinned expert (0,2) computes bit-exact output!
        ds::DsCpuExpertTask t_ev{};
        t_ev.expert_id = 2u;
        t_ev.weights[0] = 0.75f;
        std::vector<float> out_repin(ds::DS_WIDTH, 0.0f);
        std::vector<float> ref_repin(ds::DS_WIDTH, 0.0f);
        cpu.compute_layer(0u, x_bf16.data(), 1u, &t_ev, 1u, out_repin.data());
        if (!cpu.compute_expert_ref_fp32(0u, 2u, x_bf16.data(), 0.75f, ref_repin.data())) {
            fail("Stage-22 compute_expert_ref_fp32(0, 2) failed");
        }
        double repin_diff = 0.0;
        for (uint32_t d = 0u; d < ds::DS_WIDTH; ++d) {
            repin_diff = std::max(repin_diff, std::abs(double(out_repin[d]) - double(ref_repin[d])));
        }
        if (repin_diff > 5e-4) {
            fail("Stage-22 dynamically repinned expert (0,2) accuracy mismatch: max_diff=" +
                 std::to_string(repin_diff));
        }

        // Restore pin_list[0] back into cpu arena for downstream Section 6 tests
        if (!cpu.pin_cold_experts_in_ram(pin_list, kPinCount, 4u, &err)) {
            fail("Stage-22 restore pin_cold_experts_in_ram failed: " + err);
        }
        std::printf("[PASS] Stage-22 DsAdaptivePromoter (8-thread pack=%.2f ms/2exp, memcmp=0, stop_pred OK) + "
                    "exclusive DDR5 dynamic repin (repin_cnt=1, max_diff=%.2e)\n",
                    pstats.pack_ms, repin_diff);
    }

    // 6. Stage-7C: Verify ds_pack_expert_from_raw_ptrs is bit-identical to ds_pack_expert_from_safetensors,
    //    and verify DsExpertStore::promote_from_raw_ptrs + touch_lru + is_fixed!
    {
        ds::DsCpuExpertRawPtrs raw{};
        if (!cpu.get_expert_raw_ptrs(0u, 102u, raw)) {
            fail("get_expert_raw_ptrs(0, 102) failed");
        }
        ds::DsHugeBuffer sf_buf, raw_buf;
        if (!sf_buf.allocate(ds::DS_EXPERT_BYTES, false, &err) ||
            !raw_buf.allocate(ds::DS_EXPERT_BYTES, false, &err)) {
            fail("allocate failed for raw_ptrs bit-exactness test: " + err);
        }
        uint8_t *sf_ptrs[ds::DS_NUM_CHIPS];
        uint8_t *raw_ptrs[ds::DS_NUM_CHIPS];
        for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
            sf_ptrs[c] = sf_buf.data() + c * ds::DS_EXPERT_PIECE;
            raw_ptrs[c] = raw_buf.data() + c * ds::DS_EXPERT_PIECE;
        }
        if (!ds::ds_pack_expert_from_safetensors(st, 0u, 102u, sf_ptrs, &err)) {
            fail("ds_pack_expert_from_safetensors(0, 102) failed: " + err);
        }
        if (!ds::ds_pack_expert_from_raw_ptrs(raw.w1_nib, raw.w1_sc, raw.w3_nib, raw.w3_sc,
                                              raw.w2_nib, raw.w2_sc, raw_ptrs)) {
            fail("ds_pack_expert_from_raw_ptrs(0, 102) failed");
        }
        for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
            if (std::memcmp(sf_ptrs[c], raw_ptrs[c], ds::DS_EXPERT_PIECE) != 0) {
                fail("ds_pack_expert_from_raw_ptrs diverged from ds_pack_expert_from_safetensors on chip " +
                     std::to_string(c));
            }
        }

        // Test promote_from_raw_ptrs with 2 fixed + 2 dynamic LRU slots
        uint32_t counts[DS_NUM_LAYERS][ds::DS_NUM_ROUTED_EXPERTS]{};
        counts[1][10] = 1000u; // fixed #1
        counts[1][11] = 900u;  // fixed #2
        counts[1][12] = 800u;  // dynamic LRU (MRU)
        counts[1][13] = 700u;  // dynamic LRU (LRU -> evicted first unless touched)

        ds::DsExpertStore pstore;
        if (!pstore.init(/*host_slots=*/0u, /*card_slots=*/4u, /*slot_dram_base=*/0x10000000ull,
                         /*slot_dram_stride=*/ds::DS_EXPERT_BANK_STRIDE, false, &err)) {
            fail("pstore.init failed: " + err);
        }
        size_t p_uploads = 0u;
        bool upload_bit_exact = false;
        pstore.set_upload_callback([&](uint32_t /*slot*/, uint64_t dram_addr,
                                       const uint8_t *const chip_ptrs[ds::DS_NUM_CHIPS]) {
            if (dram_addr == 0u) fail("promote_from_raw_ptrs passed zero dram_addr");
            ++p_uploads;
            upload_bit_exact = true;
            for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
                if (std::memcmp(chip_ptrs[c], sf_ptrs[c], ds::DS_EXPERT_PIECE) != 0) {
                    upload_bit_exact = false;
                }
            }
        });

        const size_t n_pre = pstore.preload_hot_experts(counts, /*hot_slots=*/2u, /*load_bytes=*/false, &err,
                                                        /*fill_total_slots=*/4u);
        if (n_pre != 4u || pstore.fixed_count() != 2u ||
            !pstore.is_fixed(1u, 10u) || !pstore.is_fixed(1u, 11u) ||
            pstore.is_fixed(1u, 12u) || pstore.is_fixed(1u, 13u)) {
            fail("pstore preload fixed/dynamic split mismatch");
        }

        // Touch (1, 13) so (1, 12) becomes the LRU victim!
        pstore.touch_lru(1u, 13u);
        if (!pstore.promote_from_raw_ptrs(0u, 102u, raw.w1_nib, raw.w1_sc, raw.w3_nib, raw.w3_sc,
                                          raw.w2_nib, raw.w2_sc, &err)) {
            fail("promote_from_raw_ptrs(0, 102) failed: " + err);
        }
        if (p_uploads != 1u || !upload_bit_exact) {
            fail("promote_from_raw_ptrs upload count or bit-exactness check failed");
        }
        if (pstore.slot_table()[0][102] == 0u || pstore.slot_of(0u, 102u) < 0) {
            fail("promote_from_raw_ptrs did not publish (0, 102) in slot_table");
        }
        if (pstore.slot_table()[1][12] != 0u || pstore.slot_of(1u, 12u) >= 0) {
            fail("promote_from_raw_ptrs did not evict untouched LRU victim (1, 12)");
        }
        if (pstore.slot_table()[1][13] == 0u || !pstore.is_fixed(1u, 10u) || !pstore.is_fixed(1u, 11u)) {
            fail("promote_from_raw_ptrs evicted touched or fixed slot!");
        }
        // Re-promoting already resident (0, 102) must be a fast no-op (no extra upload/eviction).
        const uint64_t ev_before = pstore.stats().evictions;
        if (!pstore.promote_from_raw_ptrs(0u, 102u, raw.w1_nib, raw.w1_sc, raw.w3_nib, raw.w3_sc,
                                          raw.w2_nib, raw.w2_sc, &err)) {
            fail("promote_from_raw_ptrs(0, 102) second call failed: " + err);
        }
        if (p_uploads != 1u || pstore.stats().evictions != ev_before) {
            fail("promote_from_raw_ptrs re-uploaded already resident expert");
        }
        std::printf("[PASS] Stage-7C raw_ptrs packer & promote_from_raw_ptrs: bit-exact across all 4 chips, "
                    "LRU touch/evict & fixed-slot protection verified\n");

        // Stage-13B: Verify 1-pass AVX2 ds_prepack_expert_all_chips_banks is 100% bit-exact with
        // 2-pass (ds_pack_expert_from_raw_ptrs + ds_pack_expert_chip_banks) across all 4 chips x 8 banks!
        const size_t all_banks_bytes = size_t(ds::DS_NUM_CHIPS) * ds::DS_EXPERT_CHIP_STAGING_BYTES;
        ds::DsHugeBuffer ref_banks, fast_banks;
        if (!ref_banks.allocate(all_banks_bytes, false, &err) ||
            !fast_banks.allocate(all_banks_bytes, false, &err)) {
            fail("allocate failed for Stage-13B 1-pass bank prepack test: " + err);
        }
        std::memset(ref_banks.data(), 0xA5, all_banks_bytes);
        std::memset(fast_banks.data(), 0xA5, all_banks_bytes);
        for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
            ds::ds_pack_expert_chip_banks(sf_ptrs[c], ref_banks.data() + size_t(c) * ds::DS_EXPERT_CHIP_STAGING_BYTES);
        }
        const auto t_p0 = std::chrono::steady_clock::now();
        if (!ds::ds_prepack_expert_all_chips_banks(raw.w1_nib, raw.w1_sc, raw.w3_nib, raw.w3_sc,
                                                   raw.w2_nib, raw.w2_sc, nullptr, fast_banks.data())) {
            fail("ds_prepack_expert_all_chips_banks(0, 102) failed");
        }
        const double prepack_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p0).count();
        for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
            const uint8_t *rb = ref_banks.data() + size_t(c) * ds::DS_EXPERT_CHIP_STAGING_BYTES;
            const uint8_t *fb = fast_banks.data() + size_t(c) * ds::DS_EXPERT_CHIP_STAGING_BYTES;
            for (uint32_t ch = 0u; ch < ds::DS_DRAM_CHANNELS; ++ch) {
                const size_t bytes = ds::ds_expert_bank_pages(ch) * ds::DS_EXPERT_DRAM_PAGE;
                if (std::memcmp(rb + size_t(ch) * ds::DS_EXPERT_BANK_STRIDE,
                                fb + size_t(ch) * ds::DS_EXPERT_BANK_STRIDE, bytes) != 0) {
                    fail("Stage-13B ds_prepack_expert_all_chips_banks mismatch on chip " + std::to_string(c) +
                         " ch " + std::to_string(ch));
                }
            }
        }
        std::printf("[PASS] Stage-13B 1-pass AVX2 ds_prepack_expert_all_chips_banks: bit-exact across all "
                    "4 chips x 8 banks (%.3f ms/expert)\n", prepack_ms);
    }
}

void test_weight_cache_roundtrip() {
    const std::string cache_root = "/tmp/ds_wcache_test";
    std::error_code ec;
    std::filesystem::remove_all(cache_root, ec);

    std::string err;
    ds::DsDramPlanConfig pcfg{};
    pcfg.include_dspark = true;
    const ds::DsDramPlan plan = ds::compute_dram_plan(pcfg);
    if (!plan.verify(&err)) {
        fail("weight_cache: plan.verify failed: " + err);
    }

    // Build a synthetic DsExpertStore (4 fixed + 4 dynamic LRU slots), touch one dynamic slot.
    uint32_t counts[DS_NUM_LAYERS][ds::DS_NUM_ROUTED_EXPERTS]{};
    for (uint16_t e = 0u; e < 8u; ++e) {
        counts[2][e] = 1000u - uint32_t(e) * 50u;
    }
    ds::DsExpertStore orig_store;
    if (!orig_store.init(0u, 8u, plan.expert_pool_dram_addr, plan.expert_slot_stride, false, &err)) {
        fail("weight_cache: orig_store.init failed: " + err);
    }
    if (orig_store.preload_hot_experts(counts, 4u, false, &err, 8u) != 8u) {
        fail("weight_cache: orig_store.preload_hot_experts failed");
    }
    // Touch (2, 7) (the least-hot dynamic slot) so (2, 6) becomes the LRU victim.
    orig_store.touch_lru(2u, 7u);
    const auto exported_slots = orig_store.export_resident_slots();
    if (exported_slots.size() != 8u) {
        fail("weight_cache: expected 8 exported slots");
    }

    ds::DsWeightCacheKey key{};
    key.checkpoint_dir = "/synthetic/checkpoint";
    key.experts_bin_path = "/synthetic/experts.bin";
    key.expert_use_path = "/synthetic/expert_use.npy";
    key.num_chips = ds::DS_NUM_CHIPS;
    key.expert_pool_num_slots = plan.expert_pool_num_slots;
    key.fixed_count = 4u;
    key.dynamic_slots = 4u;

    // Generate deterministic synthetic records across 4 chips x 8 channels, including a >4 MiB blob
    // to exercise both buffered and direct-flush writer paths.
    struct SyntheticWrite {
        uint32_t ch = 0u;
        uint64_t dram_offset = 0u;
        std::vector<uint8_t> data;
    };
    std::array<std::vector<SyntheticWrite>, ds::DS_NUM_CHIPS> expected{};
    const std::array<size_t, 4> sizes = {64u, 4096u, 65536u, (5u << 20) + 123u};
    for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
        uint64_t base_off = 0x00100000ull + uint64_t(c) * 0x10000ull;
        for (uint32_t ch = 0u; ch < ds::DS_DRAM_CHANNELS; ++ch) {
            const size_t nbytes = (ch == 3u) ? sizes[3] : sizes[ch % 3u];
            SyntheticWrite sw{};
            sw.ch = ch;
            sw.dram_offset = base_off + uint64_t(ch) * 0x01000000ull;
            sw.data.resize(nbytes);
            uint32_t seed = 0x9E3779B9u ^ (c * 131u + ch * 17u);
            for (size_t i = 0u; i < nbytes; ++i) {
                seed = seed * 1664525u + 1013904223u;
                sw.data[i] = static_cast<uint8_t>(seed >> 24u);
            }
            expected[c].push_back(std::move(sw));
        }
    }

    ds::DsWeightCacheWriter writer;
    if (!writer.open(cache_root, key, &err)) {
        fail("weight_cache: writer.open failed: " + err);
    }

    // Record concurrently from 4 chip threads (verifies lock-free per-chip thread safety).
    std::vector<std::thread> rec_threads;
    for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
        rec_threads.emplace_back([&, c]() {
            for (const auto &sw : expected[c]) {
                writer.record(c, sw.ch, sw.dram_offset, sw.data.data(), sw.data.size());
            }
        });
    }
    for (auto &t : rec_threads) t.join();

    if (!writer.finalize(plan.layers, plan, exported_slots, &err)) {
        fail("weight_cache: writer.finalize failed: " + err);
    }

    // Validate negative key mismatch check.
    {
        ds::DsWeightCacheKey bad_key = key;
        bad_key.fixed_count = 5u;
        ds::DsWeightCacheReader bad_reader;
        if (bad_reader.open_and_validate(cache_root, bad_key, &plan, &err)) {
            fail("weight_cache: mismatched key unexpectedly succeeded");
        }
    }

    // Open & validate with matching key + plan.
    ds::DsWeightCacheReader reader;
    if (!reader.open_and_validate(cache_root, key, &plan, &err)) {
        fail("weight_cache: reader.open_and_validate failed: " + err);
    }
    if (!reader.plan_fields().matches_plan(plan) ||
        std::memcmp(reader.layer_descs().data(), plan.layers.data(),
                    plan.layers.size() * sizeof(DsLayerDesc)) != 0) {
        fail("weight_cache: manifest plan/descs mismatch");
    }

    // Replay in parallel across 4 chip threads into a thread-safe mock session.
    struct MockReplaySession {
        std::array<std::vector<SyntheticWrite>, ds::DS_NUM_CHIPS> got{};
        std::array<uint32_t, ds::DS_NUM_CHIPS> fences{};
        void write_dram(size_t r, uint32_t ch, uint64_t offset, const void *data, size_t bytes) {
            SyntheticWrite sw{};
            sw.ch = ch;
            sw.dram_offset = offset;
            const auto *p = static_cast<const uint8_t *>(data);
            sw.data.assign(p, p + bytes);
            got[r].push_back(std::move(sw));
        }
        void read_dram(size_t r, uint32_t /*ch*/, uint64_t /*offset*/, void *data, size_t bytes) {
            std::memset(data, 0, bytes);
            fences[r]++;
        }
    } mock_sess;

    if (!reader.replay_to_session(mock_sess, true, &err)) {
        fail("weight_cache: replay_to_session failed: " + err);
    }

    size_t total_records = 0u;
    for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
        if (mock_sess.fences[c] != 1u) {
            fail("weight_cache: missing read_dram fence on chip " + std::to_string(c));
        }
        if (mock_sess.got[c].size() != expected[c].size()) {
            fail("weight_cache: record count mismatch on chip " + std::to_string(c));
        }
        for (size_t i = 0u; i < expected[c].size(); ++i) {
            const auto &e = expected[c][i];
            const auto &g = mock_sess.got[c][i];
            if (g.ch != e.ch || g.dram_offset != e.dram_offset || g.data != e.data) {
                fail("weight_cache: byte mismatch on chip " + std::to_string(c) + " rec " + std::to_string(i));
            }
            ++total_records;
        }
    }

    // Verify DsExpertStore::restore_cached_slots restores fixed flags, slot_table, and exact LRU order.
    ds::DsExpertStore restored_store;
    if (!restored_store.init(0u, 8u, plan.expert_pool_dram_addr, plan.expert_slot_stride, false, &err)) {
        fail("weight_cache: restored_store.init failed: " + err);
    }
    if (!restored_store.restore_cached_slots(reader.hot_experts(), &err)) {
        fail("weight_cache: restore_cached_slots failed: " + err);
    }
    if (restored_store.fixed_count() != orig_store.fixed_count()) {
        fail("weight_cache: restored fixed_count mismatch");
    }
    for (uint16_t e = 0u; e < 8u; ++e) {
        if (restored_store.slot_of(2u, e) != orig_store.slot_of(2u, e) ||
            restored_store.slot_table()[2][e] != orig_store.slot_table()[2][e] ||
            restored_store.is_fixed(2u, e) != orig_store.is_fixed(2u, e)) {
            fail("weight_cache: restored slot mapping mismatch for expert " + std::to_string(e));
        }
    }
    // Allocating one new dynamic slot must evict (2, 6), NOT (2, 7) (which was touched) and NOT fixed 0..3.
    uint32_t new_addr = 0u;
    bool already_res = false;
    if (!restored_store.allocate_slot_for_device_pull(2u, 99u, new_addr, &already_res, &err) || already_res) {
        fail("weight_cache: allocate_slot_for_device_pull after restore failed");
    }
    if (restored_store.slot_of(2u, 6u) >= 0 || restored_store.slot_of(2u, 7u) < 0) {
        fail("weight_cache: restored LRU eviction order mismatch (expected (2,6) evicted and (2,7) kept)");
    }

    // Stage-20A: Verify unlock_tail_fixed_to_dynamic converts least-hot fixed slots (2,3) to dynamic LRU
    // while preserving warm GDDR6 slot_table mappings and monotonic eviction order (dynamic before unlocked fixed).
    const uint32_t slot2_before = restored_store.slot_table()[2][2];
    const uint32_t slot3_before = restored_store.slot_table()[2][3];
    const uint32_t unlocked = restored_store.unlock_tail_fixed_to_dynamic(2u);
    if (unlocked != 2u || restored_store.fixed_count() != 2u ||
        !restored_store.is_fixed(2u, 0u) || !restored_store.is_fixed(2u, 1u) ||
        restored_store.is_fixed(2u, 2u) || restored_store.is_fixed(2u, 3u) ||
        restored_store.slot_table()[2][2] != slot2_before ||
        restored_store.slot_table()[2][3] != slot3_before) {
        fail("Stage-20A unlock_tail_fixed_to_dynamic state/mapping verification failed");
    }
    // Current dynamic LRU order (head -> tail): (2,5), (2,4), (2,7), (2,99), (2,3), (2,2).
    // Allocating 5 more experts must evict (2,5), (2,4), (2,7), (2,99), then (2,3) -- keeping (2,2) and fixed (2,0..1).
    for (uint16_t e = 100u; e < 105u; ++e) {
        if (!restored_store.allocate_slot_for_device_pull(2u, e, new_addr, &already_res, &err) || already_res) {
            fail("Stage-20A unlock_tail_fixed_to_dynamic eviction allocation failed");
        }
    }
    if (restored_store.slot_of(2u, 3u) >= 0 || restored_store.slot_of(2u, 2u) < 0 ||
        restored_store.slot_of(2u, 0u) < 0 || restored_store.slot_of(2u, 1u) < 0) {
        fail("Stage-20A unlock_tail_fixed_to_dynamic eviction order mismatch");
    }
    std::printf("[PASS] Stage-20A unlock_tail_fixed_to_dynamic: warm mapping + monotonic LRU eviction verified\n");

    // Stage-20B: Verify DsWeightCacheReader::open_and_validate rejects a cache whose expert-pool records
    // are incomplete (missing any resident hot_experts slot, e.g. from a truncated or skipped upload).
    {
        const std::string bad_pool_root = "/tmp/ds_wcache_bad_pool_test";
        std::filesystem::remove_all(bad_pool_root, ec);
        ds::DsWeightCacheWriter bw;
        if (!bw.open(bad_pool_root, key, &err)) {
            fail("Stage-20B bad_pool writer.open failed: " + err);
        }
        std::vector<uint8_t> bank_dummy(ds::DS_EXPERT_BANK_STRIDE, 0x3Cu);
        const uint64_t slot0_addr = plan.expert_pool_dram_addr +
                                    uint64_t(exported_slots[0].slot_idx) * uint64_t(plan.expert_slot_stride);
        for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
            for (uint32_t ch = 0u; ch < ds::DS_DRAM_CHANNELS; ++ch) {
                const size_t nbytes = ds::ds_expert_bank_pages(ch) * ds::DS_EXPERT_DRAM_PAGE;
                bw.record(c, ch, slot0_addr, bank_dummy.data(), nbytes);
            }
        }
        if (!bw.finalize(plan.layers, plan, exported_slots, &err)) {
            fail("Stage-20B bad_pool writer.finalize failed: " + err);
        }
        ds::DsWeightCacheReader bad_pool_reader;
        std::string bad_err;
        if (bad_pool_reader.open_and_validate(bad_pool_root, key, &plan, &bad_err)) {
            fail("Stage-20B open_and_validate unexpectedly accepted cache missing resident expert slots!");
        }
        std::filesystem::remove_all(bad_pool_root, ec);
        std::printf("[PASS] Stage-20B DsWeightCacheReader slot completeness validation rejected partial cache (%s)\n",
                    bad_err.c_str());
    }

    std::filesystem::remove_all(cache_root, ec);
    std::printf("[PASS] Stage-14B DsWeightCache round-trip: %zu records (%.2f MiB across 4 chips x 8 ch) "
                "byte-exact + DsExpertStore LRU restore verified\n",
                total_records, double(reader.total_bytes()) / double(1ull << 20));
}

void test_nf2_stage25(const ds::DsSafetensors &st) {
    std::string err;

    // 0. Stage-26: Verify ds_nf2_byte_to_bfp4_u16 Dual-LUT assembly & exact Mycroft zero-byte detection.
    {
        static constexpr uint8_t kN[4] = {0xCu, 0x9u, 0x1u, 0x4u};
        uint16_t lut_lo[256];
        uint32_t lut_hi[256];
        for (uint32_t b = 0u; b < 256u; ++b) {
            const uint16_t v = ds_nf2_byte_to_bfp4_u16(b);
            const uint16_t exp = static_cast<uint16_t>(kN[b & 3u] | (kN[(b >> 2u) & 3u] << 4u) |
                                                       (kN[(b >> 4u) & 3u] << 8u) | (kN[(b >> 6u) & 3u] << 12u));
            if (v != exp) {
                fail("Stage-26 ds_nf2_byte_to_bfp4_u16 mismatch at b=" + std::to_string(b));
            }
            lut_lo[b] = v;
            lut_hi[b] = uint32_t(v) << 16u;
        }
        for (uint32_t b0 = 0u; b0 < 256u; ++b0) {
            const uint32_t b1 = (b0 * 73u + 19u) & 0xFFu;
            const uint32_t b2 = (b0 * 131u + 7u) & 0xFFu;
            const uint32_t b3 = (b0 * 211u + 53u) & 0xFFu;
            const uint32_t w = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            const uint32_t o0 = uint32_t(lut_lo[w & 0xFFu]) | lut_hi[(w >> 8u) & 0xFFu];
            const uint32_t o1 = uint32_t(lut_lo[(w >> 16u) & 0xFFu]) | lut_hi[w >> 24u];
            if (o0 != (uint32_t(lut_lo[b0]) | (uint32_t(lut_lo[b1]) << 16u)) ||
                o1 != (uint32_t(lut_lo[b2]) | (uint32_t(lut_lo[b3]) << 16u))) {
                fail("Stage-26 Dual-LUT 32-bit word assembly mismatch");
            }
        }
        static constexpr uint8_t kEdge[7] = {0x00u, 0x01u, 0x7Fu, 0x80u, 0x81u, 0xFEu, 0xFFu};
        for (uint8_t a : kEdge) {
            for (uint8_t b : kEdge) {
                for (uint8_t c : kEdge) {
                    for (uint8_t d : kEdge) {
                        const uint32_t s = uint32_t(a) | (uint32_t(b) << 8u) | (uint32_t(c) << 16u) |
                                           (uint32_t(d) << 24u);
                        const bool has_zero_ref = (a == 0u || b == 0u || c == 0u || d == 0u);
                        const bool has_zero_mycroft = (((s - 0x01010101u) & ~s) & 0x80808080u) != 0u;
                        if (has_zero_mycroft != has_zero_ref) {
                            fail("Stage-26 Mycroft zero-byte detector mismatch at s=" + std::to_string(s));
                        }
                    }
                }
            }
        }
    }

    // 1. Pin 20 real experts in 2.5-bit K-NF2 DDR5 arena and verify AVX-512 EP/CP parity vs FP32 ref!
    ds::DsCpuExperts cpu_mx;
    ds::DsCpuExperts cpu_nf2;
    if (!cpu_mx.init(st, 8u, &err) || !cpu_nf2.init(st, 8u, &err)) {
        fail("Stage-25 DsCpuExperts::init failed: " + err);
    }

    std::vector<std::pair<uint16_t, uint16_t>> pin20;
    pin20.reserve(20u);
    pin20.emplace_back(0u, 102u);
    for (uint16_t e = 0u; pin20.size() < 20u; ++e) {
        if (e == 102u) continue;
        pin20.emplace_back(0u, e);
    }
    if (!cpu_mx.pin_cold_experts_in_ram(pin20, 20u, 8u, &err)) {
        fail("Stage-25 cpu_mx.pin_cold_experts_in_ram failed: " + err);
    }
    const auto t_q0 = std::chrono::steady_clock::now();
    if (!cpu_nf2.pin_cold_experts_nf2_in_ram(pin20, 20u, 8u, &err)) {
        fail("Stage-25 cpu_nf2.pin_cold_experts_nf2_in_ram failed: " + err);
    }
    const double q_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_q0).count();
    if (!cpu_nf2.is_nf2_mode() || cpu_nf2.pinned_expert_count() != 20u) {
        fail("Stage-25 cpu_nf2 mode or pinned count mismatch");
    }
    ds::DsCpuExpertRawPtrs raw102{};
    if (!cpu_nf2.get_expert_raw_ptrs(0u, 102u, raw102) || !raw102.is_nf2) {
        fail("Stage-25 get_expert_raw_ptrs(0, 102) expected is_nf2=true");
    }

    // Build deterministic BF16 inputs [4, 5120]
    constexpr uint32_t kRows = 4u;
    std::vector<uint16_t> x_bf16(size_t(kRows) * ds::DS_WIDTH);
    for (uint32_t r = 0u; r < kRows; ++r) {
        for (uint32_t d = 0u; d < ds::DS_WIDTH; ++d) {
            const float v = 0.25f * std::sin(float((r + 1u) * 37u + (d + 1u) * 13u) * 0.017f);
            uint32_t u = 0u;
            std::memcpy(&u, &v, sizeof(u));
            u += 0x7FFFu + ((u >> 16u) & 1u);
            x_bf16[size_t(r) * ds::DS_WIDTH + d] = static_cast<uint16_t>(u >> 16u);
        }
    }

    // 2. Compare AVX-512 K-NF2 (EP & CP) vs scalar FP32 K-NF2 ref, and check real expert SwiGLU cos vs MXFP4!
    std::vector<float> ref_nf2(ds::DS_WIDTH), ref_mx(ds::DS_WIDTH);
    if (!cpu_nf2.compute_expert_ref_fp32(0u, 102u, x_bf16.data(), 1.5f, ref_nf2.data()) ||
        !cpu_mx.compute_expert_ref_fp32(0u, 102u, x_bf16.data(), 1.5f, ref_mx.data())) {
        fail("Stage-25 compute_expert_ref_fp32(0, 102) failed");
    }

    ds::DsCpuExpertTask t_single{};
    t_single.expert_id = 102u;
    t_single.weights[0] = 1.5f;
    std::vector<float> out_cp(ds::DS_WIDTH);
    cpu_nf2.compute_layer_chunk_parallel(0u, x_bf16.data(), 1u, &t_single, 1u, out_cp.data());

    double max_diff_cp = 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t d = 0u; d < ds::DS_WIDTH; ++d) {
        max_diff_cp = std::max(max_diff_cp, std::abs(double(out_cp[d]) - double(ref_nf2[d])));
        dot += double(ref_nf2[d]) * double(ref_mx[d]);
        na += double(ref_nf2[d]) * double(ref_nf2[d]);
        nb += double(ref_mx[d]) * double(ref_mx[d]);
    }
    const double swiglu_cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    if (max_diff_cp > 5e-4) {
        fail("Stage-25 K-NF2 AVX-512 CP vs FP32 ref mismatch: max_diff=" + std::to_string(max_diff_cp));
    }
    if (swiglu_cos < 0.80) {
        fail("Stage-25 real expert (0,102) K-NF2 vs MXFP4 SwiGLU cos too low: " + std::to_string(swiglu_cos));
    }

    // 3. Compare EP vs CP parity across 8 K-NF2 experts (m_rows = 4) and benchmark 20-expert DDR5 ms/exp!
    std::vector<ds::DsCpuExpertTask> tasks20(20u);
    for (uint32_t i = 0u; i < 20u; ++i) {
        tasks20[i].expert_id = pin20[i].second;
        for (uint32_t r = 0u; r < kRows; ++r) {
            tasks20[i].weights[r] = 0.25f * float((i + r) % 4u + 1u);
        }
    }
    std::vector<float> out_ep_nf2(size_t(kRows) * ds::DS_WIDTH);
    std::vector<float> out_cp_nf2(size_t(kRows) * ds::DS_WIDTH);
    cpu_nf2.compute_layer(0u, x_bf16.data(), kRows, tasks20.data(), 8u, out_ep_nf2.data());
    cpu_nf2.compute_layer_chunk_parallel(0u, x_bf16.data(), kRows, tasks20.data(), 8u, out_cp_nf2.data());
    double max_ep_cp = 0.0;
    for (size_t i = 0u; i < out_ep_nf2.size(); ++i) {
        max_ep_cp = std::max(max_ep_cp, std::abs(double(out_ep_nf2[i]) - double(out_cp_nf2[i])));
    }
    if (max_ep_cp > 5e-4) {
        fail("Stage-25 K-NF2 EP vs CP mismatch: max_diff=" + std::to_string(max_ep_cp));
    }

    // Warm up + time 20-expert DDR5 MXFP4 vs K-NF2 (m_rows=4, 8 threads)
    std::vector<float> out_mx(size_t(kRows) * ds::DS_WIDTH);
    cpu_mx.compute_layer(0u, x_bf16.data(), kRows, tasks20.data(), 20u, out_mx.data());
    cpu_nf2.compute_layer(0u, x_bf16.data(), kRows, tasks20.data(), 20u, out_ep_nf2.data());
    constexpr int kBenchIters = 5;
    const auto t_mx0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kBenchIters; ++it) {
        cpu_mx.compute_layer(0u, x_bf16.data(), kRows, tasks20.data(), 20u, out_mx.data());
    }
    const double mx_ms_exp =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mx0).count() /
        double(kBenchIters * 20);
    const auto t_nf0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kBenchIters; ++it) {
        cpu_nf2.compute_layer(0u, x_bf16.data(), kRows, tasks20.data(), 20u, out_ep_nf2.data());
    }
    const double nf2_ms_exp =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_nf0).count() /
        double(kBenchIters * 20);
    std::printf("[PASS] Stage-25 K-NF2 Zen-5 AVX-512: quant(20)=%.1f ms, EP/CP max_diff=%.2e, "
                "real (0,102) SwiGLU cos=%.4f | DDR5 ms/exp: MXFP4=%.3f vs K-NF2=%.3f (%.2fx speedup)\n",
                q_ms, std::max(max_diff_cp, max_ep_cp), swiglu_cos, mx_ms_exp, nf2_ms_exp,
                (nf2_ms_exp > 0.0) ? (mx_ms_exp / nf2_ms_exp) : 0.0);

    // 4. Verify DsExpertStore::init_hybrid_nf2 dual-pool geometry + DsAdaptivePromoter K-NF2 flush!
    ds::DsDramPlanConfig pcfg{};
    pcfg.include_dspark = true;
    const ds::DsDramPlan plan = ds::compute_dram_plan(pcfg);
    const uint64_t total_pool_bytes =
        uint64_t(plan.expert_pool_num_slots) * uint64_t(plan.expert_slot_stride);

    ds::DsExpertStore hstore;
    if (!hstore.init_hybrid_nf2(ds::DS_DEFAULT_LOSSY_HOT_MXFP4_SLOTS, plan.expert_pool_dram_addr,
                                total_pool_bytes, &err)) {
        fail("Stage-30 init_hybrid_nf2(512) failed: " + err);
    }
    if (!hstore.is_hybrid_nf2() || hstore.hybrid_mxfp4_slots() != 512u || hstore.card_slots() != 9342u) {
        fail("Stage-30 hybrid store slot geometry unexpected: card_slots=" + std::to_string(hstore.card_slots()));
    }
    if ((hstore.slot_dram_address(0u) & 1ull) != 0ull || (hstore.slot_dram_address(511u) & 1ull) != 0ull ||
        (hstore.slot_dram_address(512u) & 1ull) != 1ull || (hstore.slot_dram_address(9341u) & 1ull) != 1ull) {
        fail("Stage-30 hybrid slot_dram_address bit-0 tagging mismatch");
    }
    const uint32_t scratch_base = hstore.reserve_stream_scratch_slots(DS_PF256_PCIE_MAX_STREAM);
    if (scratch_base != 9312u) {
        fail("Stage-30 hybrid reserve_stream_scratch_slots(30) expected 9312, got " + std::to_string(scratch_base));
    }
    const uint32_t scratch_base_nf2 = hstore.reserve_stream_scratch_slots(DS_PF256_PCIE_MAX_STREAM_NF2);
    if (scratch_base_nf2 != 9288u) {
        fail("Stage-30 hybrid reserve_stream_scratch_slots(54) expected 9288, got " + std::to_string(scratch_base_nf2));
    }
    ds::DsExpertStore hstore_2048;
    if (!hstore_2048.init_hybrid_nf2(2048u, plan.expert_pool_dram_addr, total_pool_bytes, &err) ||
        hstore_2048.card_slots() != 8114u) {
        fail("Stage-30 hybrid init_hybrid_nf2(2048) regression check failed");
    }

    // Verify DsAdaptivePromoter with K-NF2 cpu_nf2 flushes bit-exact K-NF2 banks into a small hybrid store
    ds::DsExpertStore small_hstore;
    const uint64_t small_bytes = 2ull * ds::DS_EXPERT_BANK_STRIDE + 4ull * ds::DS_NF2_BANK_STRIDE;
    if (!small_hstore.init_hybrid_nf2(2u, plan.expert_pool_dram_addr, small_bytes, &err)) {
        fail("Stage-25 small_hstore.init_hybrid_nf2 failed: " + err);
    }
    uint32_t hcounts[DS_NUM_LAYERS][ds::DS_NUM_ROUTED_EXPERTS]{};
    hcounts[1][0] = 1000u; hcounts[1][1] = 900u; // fixed MXFP4 slots 0..1
    hcounts[1][2] = 800u; hcounts[1][3] = 700u; hcounts[1][4] = 600u; hcounts[1][5] = 500u; // dynamic K-NF2 slots 2..5
    if (small_hstore.preload_hot_experts(hcounts, 2u, false, &err, 6u) != 6u) {
        fail("Stage-25 small_hstore.preload_hot_experts failed");
    }

    std::vector<uint8_t> ref_nf2_banks(size_t(ds::DS_NUM_CHIPS) * ds::DS_NF2_CHIP_STAGING_BYTES);
    const auto t_pk0 = std::chrono::steady_clock::now();
    if (!ds::ds_prepack_nf2_expert_all_chips_banks(raw102.w1_nib, raw102.w1_sc, raw102.w3_nib, raw102.w3_sc,
                                                   raw102.w2_nib, raw102.w2_sc, ref_nf2_banks.data())) {
        fail("Stage-25 ds_prepack_nf2_expert_all_chips_banks(0, 102) failed");
    }
    const double pk_nf2_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pk0).count();
    // Stage-28: Verify AVX2 pack_nf2_pair_direct matches scalar reference layout on w1 page 0, w3 page 180, w2 page 360 & 520!
    {
        auto check_nf2_tile = [&](const uint8_t *w_q2, const uint8_t *w_sc, uint32_t line0, uint32_t in_tile_a,
                                  uint32_t q2_w, uint32_t sc_cols, const uint8_t *got) {
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint8_t *sp = w_sc + size_t(line0 + r) * sc_cols + size_t(in_tile_a) * 2u;
                const uint8_t *qp = w_q2 + size_t(line0 + r) * q2_w + size_t(in_tile_a) * 8u;
                for (uint32_t f = 0u; f < 4u; ++f) {
                    if (got[f * 16u + r] != sp[f]) {
                        fail("Stage-28 AVX2 pack_nf2_pair_direct scale mismatch");
                    }
                    if (std::memcmp(got + 64u + f * 64u + r * 4u, qp + f * 4u, 4u) != 0) {
                        fail("Stage-28 AVX2 pack_nf2_pair_direct code mismatch");
                    }
                }
            }
        };
        check_nf2_tile(raw102.w1_nib, raw102.w1_sc, 0u, 0u, 1280u, 320u, ref_nf2_banks.data());
        check_nf2_tile(raw102.w3_nib, raw102.w3_sc, 0u, 0u, 1280u, 320u,
                       ref_nf2_banks.data() + (180u & 7u) * ds::DS_NF2_BANK_STRIDE + (180u >> 3u) * ds::DS_NF2_DRAM_PAGE);
        check_nf2_tile(raw102.w2_nib, raw102.w2_sc, 0u, 0u, 576u, 144u,
                       ref_nf2_banks.data() + (360u & 7u) * ds::DS_NF2_BANK_STRIDE + (360u >> 3u) * ds::DS_NF2_DRAM_PAGE);
        check_nf2_tile(raw102.w2_nib, raw102.w2_sc, 0u, 16u, 576u, 144u,
                       ref_nf2_banks.data() + (520u & 7u) * ds::DS_NF2_BANK_STRIDE + (520u >> 3u) * ds::DS_NF2_DRAM_PAGE);
        std::printf("[PASS] Stage-28 AVX2 ds_prepack_nf2_expert_all_chips_banks: 1-thread=%.3f ms/exp (byte-exact)\n",
                    pk_nf2_ms);
    }
    size_t nf2_uploads = 0u;
    small_hstore.set_upload_banks_callback([&](uint32_t slot, uint64_t dram_addr, const uint8_t *banks) {
        if (slot < 2u || (dram_addr & 1ull) == 0ull) {
            fail("Stage-25 K-NF2 upload did not target a tagged K-NF2 slot");
        }
        if (std::memcmp(banks, ref_nf2_banks.data(), ref_nf2_banks.size()) != 0) {
            fail("Stage-25 DsAdaptivePromoter K-NF2 packed banks mismatch");
        }
        ++nf2_uploads;
    });
    ds::DsAdaptivePromoter hprom;
    if (!hprom.init(&cpu_nf2, 8u, 4u, &err)) {
        fail("Stage-25 hprom.init failed: " + err);
    }
    hprom.record_miss(0u, 102u, 2u);
    ds::DsAdaptivePromoteStats hps{};
    const uint32_t hpacked = hprom.pack_top_candidates_until(small_hstore, 1u, 1u, nullptr, &hps);
    if (hpacked != 1u || !hprom.flush_ready_to_store(small_hstore, 1u, &hps, &err) || nf2_uploads != 1u) {
        fail("Stage-25 DsAdaptivePromoter K-NF2 pack/flush failed: " + err);
    }
    if ((small_hstore.slot_table()[0][102] & 1u) == 0u) {
        fail("Stage-25 promoted K-NF2 expert missing bit-0 tag in slot_table");
    }

    // Stage-27: Verify flush_ready_to_store stop_pred interrupts cleanly without losing remaining ready entries!
    size_t stop_uploads = 0u;
    small_hstore.set_upload_banks_callback([&](uint32_t slot, uint64_t dram_addr, const uint8_t * /*banks*/) {
        if (slot < 2u || (dram_addr & 1ull) == 0ull) {
            fail("Stage-27 stop_pred K-NF2 upload did not target a tagged K-NF2 slot");
        }
        ++stop_uploads;
    });
    hprom.record_miss(0u, 0u, 3u);
    hprom.record_miss(0u, 1u, 2u);
    const uint32_t hpacked2 = hprom.pack_top_candidates_until(small_hstore, 2u, 1u, nullptr, &hps);
    if (hpacked2 != 2u || hprom.ready_count() != 2u) {
        fail("Stage-27 expected 2 packed candidates, got " + std::to_string(hpacked2));
    }
    uint32_t pred_calls = 0u;
    ds::DsAdaptivePromoteStats stop_ps{};
    if (!hprom.flush_ready_to_store(small_hstore, 2u, &stop_ps, &err, [&]() { return (pred_calls++ >= 1u); })) {
        fail("Stage-27 flush_ready_to_store(stop_pred) failed: " + err);
    }
    if (stop_ps.promoted_count != 1u || stop_uploads != 1u || hprom.ready_count() != 1u) {
        fail("Stage-27 stop_pred did not stop cleanly after 1 upload (promoted=" +
             std::to_string(stop_ps.promoted_count) + " ready=" + std::to_string(hprom.ready_count()) + ")");
    }
    ds::DsAdaptivePromoteStats rem_ps{};
    if (!hprom.flush_ready_to_store(small_hstore, 1u, &rem_ps, &err) || rem_ps.promoted_count != 1u ||
        stop_uploads != 2u || hprom.ready_count() != 0u) {
        fail("Stage-27 remainder flush_ready_to_store failed");
    }

    // 5. Verify DsWeightCache hybrid key isolation + hybrid MXFP4/K-NF2 completeness validation!
    const std::string hcache_root = "/tmp/ds_wcache_hybrid_test";
    std::error_code ec;
    std::filesystem::remove_all(hcache_root, ec);

    ds::DsWeightCacheKey key_lossless{};
    key_lossless.checkpoint_dir = "/synthetic/checkpoint";
    key_lossless.experts_bin_path = "/synthetic/experts.bin";
    key_lossless.expert_use_path = "/synthetic/expert_use.npy";
    key_lossless.num_chips = ds::DS_NUM_CHIPS;
    key_lossless.expert_pool_num_slots = 6u;
    key_lossless.fixed_count = 2u;
    key_lossless.dynamic_slots = 4u;
    key_lossless.hybrid_nf2 = false;

    ds::DsWeightCacheKey key_hybrid = key_lossless;
    key_hybrid.hybrid_nf2 = true;
    if (key_hybrid.hash() == key_lossless.hash()) {
        fail("Stage-25 hybrid_nf2 cache key hash collided with lossless hash");
    }

    const auto hexp = small_hstore.export_resident_slots();
    ds::DsWeightCacheWriter hw;
    if (!hw.open(hcache_root, key_hybrid, &err)) {
        fail("Stage-25 hybrid cache writer.open failed: " + err);
    }
    std::vector<uint8_t> dummy_mx(ds::DS_EXPERT_BANK_STRIDE, 0x11u);
    std::vector<uint8_t> dummy_nf2(ds::DS_NF2_BANK_STRIDE, 0x22u);
    for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
        for (const auto &entry : hexp) {
            const uint64_t tagged = small_hstore.slot_dram_address(entry.slot_idx);
            const bool is_nf2 = (tagged & 1ull) != 0ull;
            const uint64_t raw_off = tagged & ~3ull;
            const size_t pbytes = is_nf2 ? ds::DS_NF2_DRAM_PAGE : ds::DS_EXPERT_DRAM_PAGE;
            const uint8_t *src = is_nf2 ? dummy_nf2.data() : dummy_mx.data();
            for (uint32_t ch = 0u; ch < ds::DS_DRAM_CHANNELS; ++ch) {
                hw.record(c, ch, raw_off, src, ds::ds_expert_bank_pages(ch) * pbytes);
            }
        }
    }
    if (!hw.finalize(plan.layers, plan, hexp, &err)) {
        fail("Stage-25 hybrid cache writer.finalize failed: " + err);
    }
    ds::DsWeightCacheReader hr;
    if (!hr.open_and_validate(hcache_root, key_hybrid, &plan, &err)) {
        fail("Stage-25 hybrid cache open_and_validate failed: " + err);
    }
    std::filesystem::remove_all(hcache_root, ec);

    std::printf("[PASS] Stage-25 Hybrid MXFP4+K-NF2 store (8,114 slots: 2,048 MXFP4 + 6,036 LRU + 30 scratch), "
                "promoter, and DsWeightCache completeness validation verified\n");

    // 6. Stage-32: Verify lossy_bfp4_dense DRAM plan (+334 extra K-NF2 slots -> 9,676), cache key isolation,
    //    and adaptive physical-core (<=8) vs on-demand SMT (12) DsCpuExperts parity!
    {
        ds::DsDramPlanConfig pcfg32{};
        pcfg32.include_dspark = true;
        pcfg32.lossy_bfp4_dense = true;
        const ds::DsDramPlan plan32 = ds::compute_dram_plan(pcfg32);
        if (!plan32.verify(&err)) {
            fail("Stage-32 lossy_bfp4_dense plan.verify failed: " + err);
        }
        for (uint32_t l = 0u; l < DS_NUM_LAYERS; ++l) {
            if ((plan32.layers[l].flags & DS_LAYER_FLAG_BFP4_DENSE) == 0u) {
                fail("Stage-32 main layer " + std::to_string(l) + " missing DS_LAYER_FLAG_BFP4_DENSE");
            }
        }
        for (uint32_t l = DS_NUM_LAYERS; l < DS_TOTAL_LAYERS; ++l) {
            if ((plan32.layers[l].flags & DS_LAYER_FLAG_BFP4_DENSE) != 0u) {
                fail("Stage-32 DSpark layer " + std::to_string(l) + " unexpectedly set DS_LAYER_FLAG_BFP4_DENSE");
            }
        }
        if (plan32.expert_pool_num_slots <= plan.expert_pool_num_slots) {
            fail("Stage-32 lossy_bfp4_dense did not expand expert_pool_num_slots");
        }
        const uint64_t pool32_bytes =
            uint64_t(plan32.expert_pool_num_slots) * uint64_t(plan32.expert_slot_stride);
        ds::DsExpertStore hstore32;
        if (!hstore32.init_hybrid_nf2(ds::DS_DEFAULT_LOSSY_HOT_MXFP4_SLOTS, plan32.expert_pool_dram_addr,
                                      pool32_bytes, &err)) {
            fail("Stage-32 init_hybrid_nf2(512) failed: " + err);
        }
        if (hstore32.card_slots() <= hstore.card_slots() + 300u) {
            fail("Stage-32 expected >300 extra K-NF2 GDDR6 slots, got " +
                 std::to_string(hstore32.card_slots()) + " vs " + std::to_string(hstore.card_slots()));
        }

        ds::DsWeightCacheKey key_stage30 = key_hybrid;
        ds::DsWeightCacheKey key_stage32 = key_hybrid;
        key_stage32.lossy_bfp4_dense = true;
        if (key_stage32.hash() == key_stage30.hash() || key_stage32.hash() == key_lossless.hash()) {
            fail("Stage-32 lossy_bfp4_dense cache key hash collision");
        }

        // Verify DsCpuExperts on-demand SMT (n_act=4 decode -> 8 physical cores, n_act=12 decode & m_rows=16 prefill -> 12 SMT,
        // then back to n_act=4 decode -> 8 physical cores) matches single-thread reference bit-for-bit!
        ds::DsCpuExperts cpu_ref_1t;
        if (!cpu_ref_1t.init(st, 1u, &err)) {
            fail("Stage-32 cpu_ref_1t.init failed: " + err);
        }
        std::vector<std::pair<uint16_t, uint16_t>> smt_pin;
        for (uint16_t e = 0u; e < 12u; ++e) smt_pin.emplace_back(0u, e);
        if (!cpu_ref_1t.pin_cold_experts_nf2_in_ram(smt_pin, 12u, 4u, &err)) {
            fail("Stage-32 cpu_ref_1t.pin_cold_experts_nf2_in_ram failed: " + err);
        }
        ds::DsCpuExperts cpu_smt_auto;
        if (!cpu_smt_auto.init(st, 0u, &err) ||
            !cpu_smt_auto.pin_cold_experts_nf2_in_ram(smt_pin, 12u, 4u, &err)) {
            fail("Stage-32 cpu_smt_auto init/pin failed: " + err);
        }

        constexpr uint32_t kMaxTestRows = 16u;
        std::vector<uint16_t> h_test(size_t(kMaxTestRows) * ds::DS_WIDTH);
        for (size_t i = 0u; i < h_test.size(); ++i) {
            h_test[i] = ds_math::f32_to_bf16(0.25f * std::sin(float(i + 1u) * 0.013f));
        }

        auto check_smt_case = [&](uint32_t mr, uint32_t n_exp, const char *label) {
            std::vector<ds::DsCpuExpertTask> tks(n_exp);
            for (uint32_t i = 0u; i < n_exp; ++i) {
                tks[i].expert_id = uint16_t(i);
                for (uint32_t r = 0u; r < mr; ++r) {
                    tks[i].weights[r] = ((r + i) % 2u == 0u) ? (0.15f + 0.03f * float(i)) : 0.0f;
                }
                tks[i].weights[i % mr] = 0.25f;
            }
            std::vector<float> out_ref(size_t(mr) * ds::DS_WIDTH, 0.0f);
            std::vector<float> out_got(size_t(mr) * ds::DS_WIDTH, 0.0f);
            cpu_ref_1t.compute_layer(0u, h_test.data(), mr, tks.data(), n_exp, out_ref.data());
            cpu_smt_auto.compute_layer(0u, h_test.data(), mr, tks.data(), n_exp, out_got.data());
            float max_diff = 0.0f;
            for (size_t i = 0u; i < out_ref.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(out_ref[i] - out_got[i]));
            }
            if (max_diff > 1.0e-4f) {
                fail(std::string("Stage-32 adaptive SMT parity failed on ") + label +
                     " max_diff=" + std::to_string(max_diff));
            }
        };
        check_smt_case(6u, 4u, "decode_4exp_8phys");
        check_smt_case(6u, 12u, "decode_12exp_12smt");
        check_smt_case(16u, 4u, "prefill_16r_12smt");
        check_smt_case(6u, 4u, "decode_4exp_8phys_return");

        std::printf("[PASS] Stage-32 lossy_bfp4_dense DRAM plan (%u MXFP4-eq -> %u GDDR6 slots: 512 MXFP4 + %u K-NF2, "
                    "+%u slots), cache key isolation, and adaptive Zen-5 physical/SMT pool (%u threads) verified\n",
                    plan32.expert_pool_num_slots, hstore32.card_slots(),
                    hstore32.card_slots() - hstore32.hybrid_mxfp4_slots(),
                    hstore32.card_slots() - hstore.card_slots(), cpu_smt_auto.num_threads());
    }
}

} // namespace

int main() {
    std::string err;
    ds::DsSafetensors st;
    if (!st.open(kCheckpointDir, &err)) {
        fail("DsSafetensors::open failed: " + err);
    }
    test_safetensors_schema(st);
    test_packed_experts_and_store(st);
    test_cpu_experts_avx512(st);
    test_weight_cache_roundtrip();
    test_nf2_stage25(st);
    std::printf("ALL DS-STORE TESTS PASSED\n");
    return 0;
}
