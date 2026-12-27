// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek-V4.1-Flash 4-chip Blackhole DRAM memory planner (31.0 GiB/chip, 43 DsLayerDescs,
// 5,710+ MXFP4 expert slots) and BFP8/FP8/FP32 weight packer + 4-chip parallel uploader.
#pragma once

#include "ds_config.h"
#include "ds_expert_store.h"
#include "ds_safetensors.h"
#include "requant.h"
#include "ds_fw_common.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ds {

using DsSafetensorsReader = DsSafetensors;

// Single 64B-aligned DRAM allocation record (in per-channel byte offset space; 8 channels/chip).
struct DsDramRegionInfo {
    std::string name;
    uint32_t ch_offset = 0u; // 64B-aligned byte offset per GDDR6 channel
    uint32_t ch_bytes = 0u;  // 64B-aligned bytes reserved per GDDR6 channel

    uint64_t chip_bytes() const noexcept { return uint64_t(ch_bytes) * DS_DRAM_CHANNELS; }
};

struct DsDramPlanConfig {
    bool include_dspark = true;
    bool lossy_bfp4_dense = false;            // Stage-32: opt-in BFP4_b main dense (shared/wq_b/wo_a/wo_b/engram_wkv)
    uint32_t far_kv_max_ctx = 32768u;         // 32K ctx (16K pooled for 2:1 sources, 32K for 1:1)
    uint64_t usable_chip_bytes = 31ull << 30; // 31.0 GiB/chip = 3.875 GiB/channel (0xF8000000 B/ch)
    uint32_t scratch_ch_bytes = 64u << 20;    // 64 MiB/ch = 512 MiB/chip (0.50 GiB)
    uint32_t expert_slot_stride = uint32_t(DS_EXPERT_BANK_STRIDE); // 68 * 9,216 = 626,688 B/ch (4 KiB aligned)
    uint32_t base_ch_offset = 0x00100000u;    // 1 MiB/ch reserved so every valid addr is non-zero
};

// Deterministic 4-chip per-chip GDDR6 DRAM plan covering all 43 layers (40 main + 3 DSpark),
// KV caches, scratch/slot tables, and the on-card MXFP4 expert slot pool.
struct DsDramPlan {
    std::array<DsLayerDesc, DS_TOTAL_LAYERS> layers{};

    // Global DRAM base addresses (32-bit byte offset per GDDR6 channel, 64B-aligned):
    uint32_t expert_pool_dram_addr = 0u;
    uint32_t expert_pool_num_slots = 0u;
    uint32_t expert_slot_stride = 0u;
    uint32_t expert_table_dram_addr = 0u;
    uint32_t lm_head_dram_addr = 0u;
    uint32_t draft_lm_head_dram_addr = 0u;
    uint32_t final_norm_dram_addr = 0u;
    uint32_t embed_in_dram_addr = 0u;
    uint32_t logits_out_dram_addr = 0u;
    uint32_t scratch_dram_addr = 0u;

    // Additional DSpark global regions (non-zero when include_dspark == true):
    uint32_t dspark_main_proj_dram_addr = 0u;
    uint32_t dspark_markov_dram_addr = 0u;
    uint32_t dspark_expert_pool_dram_addr = 0u;
    uint32_t dspark_hidden_ring_dram_addr = 0u;

    // Exact per-chip byte accounting (sum across all 8 GDDR6 channels):
    uint64_t main_static_chip_bytes = 0u;
    uint64_t dspark_chip_bytes = 0u;
    uint64_t kv_cache_chip_bytes = 0u;
    uint64_t scratch_chip_bytes = 0u;
    uint64_t expert_pool_chip_bytes = 0u;
    uint64_t total_used_chip_bytes = 0u;
    uint64_t usable_chip_bytes = 0u;

    std::vector<DsDramRegionInfo> regions;

    void apply_to_config(DsDecodeConfig &cfg) const noexcept;
    bool verify(std::string *err = nullptr) const;
};

// Deterministically lays out all 43 DsLayerDesc structs + globals + MXFP4 expert slot pool
// within cfg.usable_chip_bytes (default 31.0 GiB/chip), asserting zero overlaps.
DsDramPlan compute_dram_plan(const DsDramPlanConfig &cfg = DsDramPlanConfig{});

// 4-chip tensor-parallel sharding mode.
enum class DsShardMode : uint8_t {
    Replicated = 0,  // Full [M, K] replicated on all 4 chips
    ColParallel = 1, // Output rows M split evenly across 4 chips: [M/4, K] per chip
    RowParallel = 2, // Input cols K split evenly across 4 chips: [M, K/4] per chip
};

// 8-channel striped BFP8 weight matrix for 4 chips.
// Each 32x32 tile (4 x 16x16 faces, 64 B exponents + 1,024 B mantissas = 1,088 B = DS_BFP8_TILE_BYTES)
// at row-major tile index t = mt * k_tiles + kt is placed in channel (t % 8) at offset (t / 8) * 1,088 B.
struct DsPackedBfp84Chip {
    uint32_t full_rows = 0u;
    uint32_t full_cols = 0u;
    uint32_t chip_rows = 0u;
    uint32_t chip_cols = 0u;
    DsShardMode shard_mode = DsShardMode::Replicated;
    std::array<std::array<std::vector<uint8_t>, DS_DRAM_CHANNELS>, DS_NUM_CHIPS> banks;

    size_t chip_bytes(uint32_t chip = 0u) const noexcept;
    size_t total_bytes() const noexcept;
};

// Generic 8-channel striped byte payload across 4 chips (used for Sinkhorn FP32, router BF16, MLA FP8).
struct DsStriped4Chip {
    std::array<std::array<std::vector<uint8_t>, DS_DRAM_CHANNELS>, DS_NUM_CHIPS> banks;

    size_t chip_bytes(uint32_t chip = 0u) const noexcept;
};

// Dequantizes a 2D tensor from DsSafetensors (F8_E4M3 + F8_E8M0 scale, BF16, or F32) to row-major FP32.
bool ds_dequant_tensor_to_fp32(const DsSafetensors &st, std::string_view weight_name,
                               std::string_view scale_name, std::vector<float> &out_fp32,
                               uint32_t &out_rows, uint32_t &out_cols, std::string *err = nullptr);

// Packs a row-major FP32 matrix [rows, cols] into 4-chip 8-channel striped BFP8 tiles via pack_bfp8_section.
bool ds_pack_bfp8_weight_4chip(const float *fp32_data, uint32_t rows, uint32_t cols,
                               DsShardMode mode, DsPackedBfp84Chip &out, std::string *err = nullptr);

// Loads, dequantizes, and packs a safetensors weight (FP8+E8M0, BF16, or F32) into 4-chip striped BFP8.
bool ds_pack_bfp8_weight_4chip(const DsSafetensors &st, std::string_view weight_name,
                               std::string_view scale_name, DsShardMode mode,
                               DsPackedBfp84Chip &out, std::string *err = nullptr);

// Unpacks a DsPackedBfp84Chip back to full row-major FP32 [full_rows, full_cols] for CPU verification.
bool ds_unpack_bfp8_4chip_to_fp32(const DsPackedBfp84Chip &packed, std::vector<float> &out_fp32,
                                  std::string *err = nullptr);

// Computes Pearson Correlation Coefficient (PCC) between two FP32 vectors.
double ds_compute_pcc(const float *a, const float *b, size_t n) noexcept;

// Packs Sinkhorn hyper-connection (fn[24, 20480] + scale[3] + base[24] FP32) + RMSNorm weight[5120] (BF16->FP32)
// into 8-channel striped FP32 banks replicated across all 4 chips.
bool ds_pack_hc_and_norm_4chip(const DsSafetensors &st, std::string_view prefix,
                               std::string_view hc_kind, std::string_view norm_name,
                               DsStriped4Chip &out, std::string *err = nullptr);

// Packs router gate BF16 weight (with next-layer lookahead for main layers 0..38) into 8-channel striped banks,
// and router bias FP32 into `out_bias`.
bool ds_pack_router_4chip(const DsSafetensors &st, uint32_t layer_idx,
                          DsStriped4Chip &out_gate, std::vector<float> &out_bias,
                          std::string *err = nullptr);

// Packs raw FP8 E4M3 weight + E8M0 scale into 4-chip 8-channel striped banks.
bool ds_pack_fp8_weight_4chip(const DsSafetensors &st, std::string_view weight_name,
                              std::string_view scale_name, DsShardMode mode,
                              DsStriped4Chip &out, std::string *err = nullptr);

// Packs attention metadata: q_norm[1280] FP32 + kv_norm[512] FP32 + attn_sink[64] FP32.
bool ds_pack_attn_meta(const DsSafetensors &st, std::string_view prefix,
                       std::vector<float> &out_meta, std::string *err = nullptr);

// Converts a 1D BF16 norm weight tensor to FP32.
bool ds_pack_norm_fp32(const DsSafetensors &st, std::string_view name, uint32_t expected_len,
                       std::vector<float> &out_fp32, std::string *err = nullptr);

// Parallel 4-chip 8-channel striped DRAM upload helper.
template <typename SessionT>
inline void ds_upload_striped_4chip(
    SessionT &session, uint32_t dram_addr,
    const std::array<std::array<std::vector<uint8_t>, DS_DRAM_CHANNELS>, DS_NUM_CHIPS> &banks) {
    const bool parallel = ds_session_parallel_dram_safe(session);
    ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
        for (uint32_t ch = 0u; ch < DS_DRAM_CHANNELS; ++ch) {
            const auto &buf = banks[chip][ch];
            if (!buf.empty()) {
                session.write_dram(chip, ch, dram_addr, buf.data(), buf.size());
            }
        }
    });
}

// Parallel 4-chip replicated metadata upload helper (writes identical bytes to ch 0 on all 4 chips).
template <typename SessionT>
inline void ds_upload_replicated_ch0_4chip(SessionT &session, uint32_t dram_addr,
                                           const void *data, size_t bytes) {
    if (bytes == 0u) return;
    const bool parallel = ds_session_parallel_dram_safe(session);
    ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
        session.write_dram(chip, 0u, dram_addr, data, bytes);
    });
}

struct DsLayerLoadOptions {
    bool load_shared = true;
    bool load_hc_norm = true;
    bool load_router = true;
    bool load_attn = true;
};

// Loads, packs, and uploads all non-expert weights for layer `layer_idx` (0..39 main or 40..42 DSpark)
// from `st` into all 4 chips using the DRAM addresses from `plan.layers[layer_idx]`.
template <typename SessionT>
inline bool ds_load_layer_weights(SessionT &session, const DsSafetensors &st, const DsDramPlan &plan,
                                  uint32_t layer_idx, const DsLayerLoadOptions &opts = DsLayerLoadOptions{},
                                  std::string *err = nullptr) {
    if (layer_idx >= DS_TOTAL_LAYERS) {
        if (err) *err = "ds_load_layer_weights: layer_idx out of range";
        return false;
    }
    const DsLayerDesc &desc = plan.layers[layer_idx];
    const std::string prefix = (layer_idx < DS_NUM_LAYERS)
                                   ? ("layers." + std::to_string(layer_idx) + ".")
                                   : ("mtp." + std::to_string(layer_idx - DS_NUM_LAYERS) + ".");

    if (opts.load_shared) {
        DsPackedBfp84Chip w1, w3, w2;
        if (!ds_pack_bfp8_weight_4chip(st, prefix + "ffn.shared_experts.w1.weight",
                                       prefix + "ffn.shared_experts.w1.scale",
                                       DsShardMode::ColParallel, w1, err) ||
            !ds_pack_bfp8_weight_4chip(st, prefix + "ffn.shared_experts.w3.weight",
                                       prefix + "ffn.shared_experts.w3.scale",
                                       DsShardMode::ColParallel, w3, err) ||
            !ds_pack_bfp8_weight_4chip(st, prefix + "ffn.shared_experts.w2.weight",
                                       prefix + "ffn.shared_experts.w2.scale",
                                       DsShardMode::RowParallel, w2, err)) {
            return false;
        }
        ds_upload_striped_4chip(session, desc.shared_w1_addr, w1.banks);
        ds_upload_striped_4chip(session, desc.shared_w3_addr, w3.banks);
        ds_upload_striped_4chip(session, desc.shared_w2_addr, w2.banks);
    }

    if (opts.load_hc_norm) {
        DsStriped4Chip hc_attn, hc_ffn;
        if (!ds_pack_hc_and_norm_4chip(st, prefix, "hc_attn", prefix + "attn_norm.weight", hc_attn, err) ||
            !ds_pack_hc_and_norm_4chip(st, prefix, "hc_ffn", prefix + "ffn_norm.weight", hc_ffn, err)) {
            return false;
        }
        ds_upload_striped_4chip(session, desc.hc_attn_addr, hc_attn.banks);
        ds_upload_striped_4chip(session, desc.hc_ffn_addr, hc_ffn.banks);
    }

    if (opts.load_router) {
        DsStriped4Chip gate;
        std::vector<float> bias;
        if (!ds_pack_router_4chip(st, layer_idx, gate, bias, err)) {
            return false;
        }
        ds_upload_striped_4chip(session, desc.router_gate_addr, gate.banks);
        ds_upload_replicated_ch0_4chip(session, desc.router_bias_addr, bias.data(), bias.size() * sizeof(float));
    }

    if (opts.load_attn) {
        DsStriped4Chip wq_a, wkv, wq_b, wo_a, wo_b;
        std::vector<float> meta;
        if (!ds_pack_fp8_weight_4chip(st, prefix + "attn.wq_a.weight", prefix + "attn.wq_a.scale",
                                      DsShardMode::Replicated, wq_a, err) ||
            !ds_pack_fp8_weight_4chip(st, prefix + "attn.wkv.weight", prefix + "attn.wkv.scale",
                                      DsShardMode::Replicated, wkv, err) ||
            !ds_pack_fp8_weight_4chip(st, prefix + "attn.wq_b.weight", prefix + "attn.wq_b.scale",
                                      DsShardMode::ColParallel, wq_b, err) ||
            !ds_pack_fp8_weight_4chip(st, prefix + "attn.wo_a.weight", prefix + "attn.wo_a.scale",
                                      DsShardMode::ColParallel, wo_a, err) ||
            !ds_pack_fp8_weight_4chip(st, prefix + "attn.wo_b.weight", prefix + "attn.wo_b.scale",
                                      DsShardMode::RowParallel, wo_b, err) ||
            !ds_pack_attn_meta(st, prefix, meta, err)) {
            return false;
        }
        ds_upload_striped_4chip(session, desc.attn_wq_a_addr, wq_a.banks);
        ds_upload_striped_4chip(session, desc.attn_wkv_addr, wkv.banks);
        ds_upload_striped_4chip(session, desc.attn_wq_b_addr, wq_b.banks);
        ds_upload_striped_4chip(session, desc.attn_wo_a_addr, wo_a.banks);
        ds_upload_striped_4chip(session, desc.attn_wo_b_addr, wo_b.banks);
        ds_upload_replicated_ch0_4chip(session, desc.attn_meta_addr, meta.data(), meta.size() * sizeof(float));
    }

    return true;
}

// Packs a 2D safetensors weight (FP8+E8M0, BF16, or F32) into 4-chip 8-channel striped
// 16-row BFP8_STRIPs (nc::pack_bfp8_strip_chunked) for DS_WCMD_BFP8_MVMUL.
bool ds_pack_bfp8_strip_4chip(const DsSafetensors &st, std::string_view weight_name,
                              std::string_view scale_name, DsShardMode mode,
                              DsStriped4Chip &out, std::string *err = nullptr);

// Packs a 2D safetensors weight into 4-chip 8-channel striped along-K MSE-optimal BFP4_STRIP
// (16-row strips, 128-tile chunked, 9 B/col = 46,080 B/strip for K=5120, ZERO SFPU unpack on Tensix).
bool ds_pack_bfp4_mse_strip_4chip(const DsSafetensors &st, std::string_view weight_name,
                                  std::string_view scale_name, DsShardMode mode,
                                  DsStriped4Chip &out, std::string *err = nullptr);

// Packs Sinkhorn hyper-connection (row-striped fn[24, 20480] on ch = r & 7 + norm[5120] across
// ch 0..7 + scale[3]+base[24] on ch 0) for instant 1-read/core execution on BRISC.
bool ds_pack_hc_and_norm_decode_4chip(const DsSafetensors &st, std::string_view prefix,
                                      std::string_view hc_kind, std::string_view norm_name,
                                      DsStriped4Chip &out, std::string *err = nullptr);

// Loads, packs (in BFP8_STRIP + row-striped HC4 decode format), and uploads all non-expert
// weights for layer `layer_idx` (0..39) to all 4 chips at `plan.layers[layer_idx]`.
template <typename SessionT>
inline bool ds_load_layer_weights_decode(SessionT &session, const DsSafetensors &st, const DsDramPlan &plan,
                                         uint32_t layer_idx, std::string *err = nullptr) {
    if (layer_idx >= DS_NUM_LAYERS) {
        if (err) *err = "ds_load_layer_weights_decode: layer_idx out of range";
        return false;
    }
    const DsLayerDesc &desc = plan.layers[layer_idx];
    const std::string prefix = "layers." + std::to_string(layer_idx) + ".";
    const bool bfp4_dense = (desc.flags & DS_LAYER_FLAG_BFP4_DENSE) != 0u;
    auto pack_dense = [&](std::string_view weight_name, std::string_view scale_name,
                          DsShardMode mode, DsStriped4Chip &out) -> bool {
        return bfp4_dense ? ds_pack_bfp4_mse_strip_4chip(st, weight_name, scale_name, mode, out, err)
                          : ds_pack_bfp8_strip_4chip(st, weight_name, scale_name, mode, out, err);
    };

    // 1. Shared experts (BFP8_STRIP or Stage-32 lossy BFP4_STRIP)
    {
        DsStriped4Chip w1, w3, w2;
        if (!pack_dense(prefix + "ffn.shared_experts.w1.weight",
                        prefix + "ffn.shared_experts.w1.scale",
                        DsShardMode::ColParallel, w1) ||
            !pack_dense(prefix + "ffn.shared_experts.w3.weight",
                        prefix + "ffn.shared_experts.w3.scale",
                        DsShardMode::ColParallel, w3) ||
            !pack_dense(prefix + "ffn.shared_experts.w2.weight",
                        prefix + "ffn.shared_experts.w2.scale",
                        DsShardMode::RowParallel, w2)) {
            return false;
        }
        ds_upload_striped_4chip(session, desc.shared_w1_addr, w1.banks);
        ds_upload_striped_4chip(session, desc.shared_w3_addr, w3.banks);
        ds_upload_striped_4chip(session, desc.shared_w2_addr, w2.banks);
    }

    // 2. Sinkhorn hc_attn / hc_ffn + RMSNorm (row-striped FP32)
    {
        DsStriped4Chip hc_attn, hc_ffn;
        if (!ds_pack_hc_and_norm_decode_4chip(st, prefix, "hc_attn", prefix + "attn_norm.weight", hc_attn, err) ||
            !ds_pack_hc_and_norm_decode_4chip(st, prefix, "hc_ffn", prefix + "ffn_norm.weight", hc_ffn, err)) {
            return false;
        }
        ds_upload_striped_4chip(session, desc.hc_attn_addr, hc_attn.banks);
        ds_upload_striped_4chip(session, desc.hc_ffn_addr, hc_ffn.banks);
    }

    // 3. Router gate (BFP8_STRIP [384, 5120] replicated) + bias (FP32 [384] ch0)
    {
        DsStriped4Chip rtr_gate;
        if (!ds_pack_bfp8_strip_4chip(st, prefix + "ffn.gate.weight", "",
                                      DsShardMode::Replicated, rtr_gate, err)) {
            return false;
        }
        const DsTensorView *bias = st.find(prefix + "ffn.gate.bias");
        if (!bias || bias->dtype != DsDtype::F32) {
            if (err) *err = "ds_load_layer_weights_decode: missing router bias";
            return false;
        }
        ds_upload_striped_4chip(session, desc.router_gate_addr, rtr_gate.banks);
        ds_upload_replicated_ch0_4chip(session, desc.router_bias_addr, bias->data, bias->nbytes);
    }

    // 4. MLA Attention projections (wq_a/wkv always BFP8_STRIP; wq_b/wo_a/wo_b BFP8 or Stage-32 lossy BFP4) + attn_meta
    {
        DsStriped4Chip wq_a, wkv, wq_b, wo_a, wo_b;
        std::vector<float> meta;
        if (!ds_pack_bfp8_strip_4chip(st, prefix + "attn.wq_a.weight", prefix + "attn.wq_a.scale",
                                      DsShardMode::Replicated, wq_a, err) ||
            !ds_pack_bfp8_strip_4chip(st, prefix + "attn.wkv.weight", prefix + "attn.wkv.scale",
                                      DsShardMode::Replicated, wkv, err) ||
            !pack_dense(prefix + "attn.wq_b.weight", prefix + "attn.wq_b.scale",
                        DsShardMode::ColParallel, wq_b) ||
            !pack_dense(prefix + "attn.wo_a.weight", prefix + "attn.wo_a.scale",
                        DsShardMode::ColParallel, wo_a) ||
            !pack_dense(prefix + "attn.wo_b.weight", prefix + "attn.wo_b.scale",
                        DsShardMode::RowParallel, wo_b) ||
            !ds_pack_attn_meta(st, prefix, meta, err)) {
            return false;
        }
        ds_upload_striped_4chip(session, desc.attn_wq_a_addr, wq_a.banks);
        ds_upload_striped_4chip(session, desc.attn_wkv_addr, wkv.banks);
        ds_upload_striped_4chip(session, desc.attn_wq_b_addr, wq_b.banks);
        ds_upload_striped_4chip(session, desc.attn_wo_a_addr, wo_a.banks);
        ds_upload_striped_4chip(session, desc.attn_wo_b_addr, wo_b.banks);
        ds_upload_replicated_ch0_4chip(session, desc.attn_meta_addr, meta.data(), meta.size() * sizeof(float));
    }

    // 5. Optional Far-KV Compressor (layers 2, 8, 14, 20)
    if (ds_is_kv_source(layer_idx)) {
        const uint32_t ratio = ds_compress_ratio(layer_idx);
        constexpr uint32_t kCompMatCh = 4u * (DS_WIDTH / 16u) * 272u; // 348,160 B/ch
        DsStriped4Chip cwkv;
        if (!ds_pack_bfp8_strip_4chip(st, prefix + "attn.compressor.wkv.weight", "",
                                      DsShardMode::Replicated, cwkv, err)) {
            return false;
        }
        ds_upload_striped_4chip(session, desc.far_proj_addr, cwkv.banks);
        uint32_t norm_off = kCompMatCh;
        if (ratio == 2u) {
            DsStriped4Chip cwgate;
            if (!ds_pack_bfp8_strip_4chip(st, prefix + "attn.compressor.wgate.weight", "",
                                          DsShardMode::Replicated, cwgate, err)) {
                return false;
            }
            ds_upload_striped_4chip(session, desc.far_proj_addr + kCompMatCh, cwgate.banks);
            norm_off = 2u * kCompMatCh;
        }
        std::vector<float> cnorm;
        if (!ds_pack_norm_fp32(st, prefix + "attn.compressor.norm.weight", DS_HEAD_DIM, cnorm, err)) {
            return false;
        }
        ds_upload_replicated_ch0_4chip(session, desc.far_proj_addr + norm_off, cnorm.data(),
                                       cnorm.size() * sizeof(float));
    }

    // 6. Optional Engram wkv (BFP8_STRIP or Stage-32 lossy BFP4_STRIP [25600, 6144]) + q_weight * k_weight (FP32 [4, 5120] ch0)
    if (ds_is_engram_layer(layer_idx)) {
        DsStriped4Chip ewkv;
        if (!pack_dense(prefix + "engram.wkv.weight", prefix + "engram.wkv.scale",
                        DsShardMode::Replicated, ewkv)) {
            return false;
        }
        ds_upload_striped_4chip(session, desc.engram_wkv_addr, ewkv.banks);

        const DsTensorView *qw = st.find(prefix + "engram.q_weight");
        const DsTensorView *kw = st.find(prefix + "engram.k_weight");
        if (!qw || !kw || qw->dtype != DsDtype::BF16 || kw->dtype != DsDtype::BF16 ||
            qw->numel() != DS_COPIES * DS_WIDTH || kw->numel() != DS_COPIES * DS_WIDTH) {
            if (err) *err = "ds_load_layer_weights_decode: missing or invalid engram q/k weights";
            return false;
        }
        std::vector<float> gate_w(DS_COPIES * DS_WIDTH);
        const auto *qb = reinterpret_cast<const uint16_t *>(qw->data);
        const auto *kb = reinterpret_cast<const uint16_t *>(kw->data);
        for (size_t i = 0u; i < gate_w.size(); ++i) {
            gate_w[i] = DsSafetensors::bf16_to_f32(qb[i]) * DsSafetensors::bf16_to_f32(kb[i]);
        }
        ds_upload_replicated_ch0_4chip(session, desc.engram_gate_addr, gate_w.data(), gate_w.size() * sizeof(float));
    }

    return true;
}

// Loads, packs (BFP8_STRIP ColParallel [32320, 5120]/chip), and uploads the target LM head + final norm.
template <typename SessionT>
inline bool ds_load_lm_head_weights_decode(SessionT &session, const DsSafetensors &st, const DsDramPlan &plan,
                                           std::string *err = nullptr) {
    DsStriped4Chip lm_head;
    std::vector<float> final_norm;
    if (!ds_pack_bfp8_strip_4chip(st, "head.weight", "", DsShardMode::ColParallel, lm_head, err) ||
        !ds_pack_norm_fp32(st, "norm.weight", DS_WIDTH, final_norm, err)) {
        return false;
    }
    ds_upload_striped_4chip(session, plan.lm_head_dram_addr, lm_head.banks);
    ds_upload_replicated_ch0_4chip(session, plan.final_norm_dram_addr, final_norm.data(),
                                   final_norm.size() * sizeof(float));
    return true;
}

// Loads, packs, and uploads the target LM head (BFP8 ColParallel [32320, 5120]/chip)
// and final RMSNorm weight (FP32 [5120]) to all 4 chips.
template <typename SessionT>
inline bool ds_load_lm_head_weights(SessionT &session, const DsSafetensors &st, const DsDramPlan &plan,
                                    std::string *err = nullptr) {
    DsPackedBfp84Chip lm_head;
    std::vector<float> final_norm;
    if (!ds_pack_bfp8_weight_4chip(st, "head.weight", "", DsShardMode::ColParallel, lm_head, err) ||
        !ds_pack_norm_fp32(st, "norm.weight", DS_WIDTH, final_norm, err)) {
        return false;
    }
    ds_upload_striped_4chip(session, plan.lm_head_dram_addr, lm_head.banks);
    ds_upload_replicated_ch0_4chip(session, plan.final_norm_dram_addr, final_norm.data(),
                                   final_norm.size() * sizeof(float));
    return true;
}

} // namespace ds
