// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host unit test for DeepSeek-V4.1-Flash safetensors loader, packed 4-bit MXFP4 expert store,
// hugepage memory, checksums (ds_ttmx_sum), expert_use.npy, and LRU slot management.

#include "ds_c_api.h"
#include "ds_config.h"
#include "ds_expert_store.h"
#include "ds_safetensors.h"

#include <cstdio>
#include <cstdlib>
#include <string>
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
    require_tensor(st, "embed.weight", DT::BF16, {ds::DS_VOCAB, ds::DS_WIDTH}, checked);
    require_tensor(st, "norm.weight", DT::BF16, {ds::DS_WIDTH}, checked);
    require_tensor(st, "head.weight", DT::BF16, {ds::DS_VOCAB, ds::DS_WIDTH}, checked);

    // All 40 transformer layers (non-expert weights + KV/Index sources + Engram).
    for (uint32_t l = 0u; l < ds::DS_NUM_LAYERS; ++l) {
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
        require_tensor(st, p + "attn.kv_norm.weight", DT::BF16, {ds::DS_HEAD_DIM}, checked);
        require_tensor(st, p + "attn.wq_a.weight", DT::F8_E4M3, {ds::DS_Q_LORA_RANK, ds::DS_WIDTH}, checked);
        require_tensor(st, p + "attn.wq_a.scale", DT::F8_E8M0, {ds::DS_Q_LORA_RANK / 32u, ds::DS_WIDTH / 32u}, checked);
        require_tensor(st, p + "attn.wq_b.weight", DT::F8_E4M3, {ds::DS_WQ_B_OUT, ds::DS_Q_LORA_RANK}, checked);
        require_tensor(st, p + "attn.wq_b.scale", DT::F8_E8M0, {ds::DS_WQ_B_OUT / 32u, ds::DS_Q_LORA_RANK / 32u}, checked);
        require_tensor(st, p + "attn.wkv.weight", DT::F8_E4M3, {ds::DS_HEAD_DIM, ds::DS_WIDTH}, checked);
        require_tensor(st, p + "attn.wkv.scale", DT::F8_E8M0, {ds::DS_HEAD_DIM / 32u, ds::DS_WIDTH / 32u}, checked);
        require_tensor(st, p + "attn.wo_a.weight", DT::F8_E4M3, {ds::DS_WO_A_OUT, ds::DS_WO_A_IN}, checked);
        require_tensor(st, p + "attn.wo_a.scale", DT::F8_E8M0, {ds::DS_WO_A_OUT / 32u, ds::DS_WO_A_IN / 32u}, checked);
        require_tensor(st, p + "attn.wo_b.weight", DT::F8_E4M3, {ds::DS_WIDTH, ds::DS_WO_A_OUT}, checked);
        require_tensor(st, p + "attn.wo_b.scale", DT::F8_E8M0, {ds::DS_WIDTH / 32u, ds::DS_WO_A_OUT / 32u}, checked);

        // KV source layers (2, 8, 14, 20).
        if (ds::ds_is_kv_source(l)) {
            require_tensor(st, p + "attn.compressor.norm.weight", DT::BF16, {ds::DS_HEAD_DIM}, checked);
            require_tensor(st, p + "attn.compressor.wkv.weight", DT::BF16, {ds::DS_HEAD_DIM, ds::DS_WIDTH}, checked);
            if (ds::ds_compress_ratio(l) == 2u) {
                require_tensor(st, p + "attn.compressor.wgate.weight", DT::BF16, {ds::DS_HEAD_DIM, ds::DS_WIDTH}, checked);
            }
            require_tensor(st, p + "attn.indexer.k_norm.weight", DT::BF16, {ds::DS_INDEX_HEAD_DIM}, checked);
            require_tensor(st, p + "attn.indexer.wk.weight", DT::BF16, {ds::DS_INDEX_HEAD_DIM, ds::DS_HEAD_DIM}, checked);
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
        require_tensor(st, p + "attn.kv_norm.weight", DT::BF16, {ds::DS_HEAD_DIM}, checked);
        require_tensor(st, p + "attn.wq_a.weight", DT::F8_E4M3, {ds::DS_Q_LORA_RANK, ds::DS_WIDTH}, checked);
        require_tensor(st, p + "attn.wq_b.weight", DT::F8_E4M3, {ds::DS_WQ_B_OUT, ds::DS_Q_LORA_RANK}, checked);
        require_tensor(st, p + "attn.wkv.weight", DT::F8_E4M3, {ds::DS_HEAD_DIM, ds::DS_WIDTH}, checked);
        require_tensor(st, p + "attn.wo_a.weight", DT::F8_E4M3, {ds::DS_WO_A_OUT, ds::DS_WO_A_IN}, checked);
        require_tensor(st, p + "attn.wo_b.weight", DT::F8_E4M3, {ds::DS_WIDTH, ds::DS_WO_A_OUT}, checked);
        require_tensor(st, p + "ffn.gate.weight", DT::BF16, {ds::DS_DSPARK_ROUTED_EXPERTS, ds::DS_WIDTH}, checked);
        require_tensor(st, p + "ffn.gate.bias", DT::F32, {ds::DS_DSPARK_ROUTED_EXPERTS}, checked);
        require_tensor(st, p + "ffn.shared_experts.w1.weight", DT::F8_E4M3, {ds::DS_MOE_INTERMEDIATE, ds::DS_WIDTH}, checked);
        require_tensor(st, p + "ffn.shared_experts.w2.weight", DT::F8_E4M3, {ds::DS_WIDTH, ds::DS_MOE_INTERMEDIATE}, checked);
        require_tensor(st, p + "ffn.shared_experts.w3.weight", DT::F8_E4M3, {ds::DS_MOE_INTERMEDIATE, ds::DS_WIDTH}, checked);
    }

    require_tensor(st, "mtp.2.norm.weight", DT::BF16, {ds::DS_WIDTH}, checked);
    require_tensor(st, "mtp.2.markov_head.embed.weight", DT::BF16, {ds::DS_VOCAB, ds::DS_DSPARK_MARKOV_RANK}, checked);
    require_tensor(st, "mtp.2.markov_head.head.weight", DT::BF16, {ds::DS_VOCAB, ds::DS_DSPARK_MARKOV_RANK}, checked);
    require_tensor(st, "mtp.2.confidence_head.proj.weight", DT::BF16, {1u, ds::DS_WIDTH + ds::DS_DSPARK_MARKOV_RANK}, checked);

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
    uint32_t counts[ds::DS_NUM_LAYERS][ds::DS_NUM_ROUTED_EXPERTS];
    float share[ds::DS_NUM_LAYERS][ds::DS_NUM_ROUTED_EXPERTS];
    if (!ds::ds_load_expert_use_npy(kExpertUsePath, counts, share, &err)) {
        fail("ds_load_expert_use_npy failed: " + err);
    }

    ds::DsExpertStore store;
    if (!store.init(/*host_slots=*/4u, /*card_slots=*/8u, /*slot_dram_base=*/0x10000000ull,
                    /*slot_dram_stride=*/593920ull, /*populate_write=*/false, &err)) {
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

} // namespace

int main() {
    std::string err;
    ds::DsSafetensors st;
    if (!st.open(kCheckpointDir, &err)) {
        fail("DsSafetensors::open failed: " + err);
    }
    test_safetensors_schema(st);
    test_packed_experts_and_store(st);
    std::printf("ALL DS-STORE TESTS PASSED\n");
    return 0;
}
