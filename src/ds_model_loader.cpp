// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ds_model_loader.h"
#include "nc_ttq.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace ds {

namespace {

constexpr uint32_t kDramAlign = 64u;
constexpr uint32_t kSlotAlign = 4096u;
constexpr uint32_t kTileDim = 32u;
constexpr uint32_t kFaceDim = 16u;

inline uint32_t align_up_u32(uint32_t v, uint32_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

inline uint32_t striped_ch_bytes(uint64_t total_chip_bytes) noexcept {
    const uint64_t per_ch = (total_chip_bytes + DS_DRAM_CHANNELS - 1u) / DS_DRAM_CHANNELS;
    return static_cast<uint32_t>(align_up_u64(per_ch, kDramAlign));
}

inline uint32_t bfp8_matrix_chip_bytes(uint32_t rows, uint32_t cols) noexcept {
    const uint64_t tiles = uint64_t(rows / kTileDim) * uint64_t(cols / kTileDim);
    return static_cast<uint32_t>(tiles * DS_BFP8_TILE_BYTES);
}

inline uint32_t bfp8_strip_ch_bytes(uint32_t rows, uint32_t cols) noexcept {
    const uint32_t n_strips = rows / kFaceDim;
    const uint32_t max_per_ch = (n_strips + DS_DRAM_CHANNELS - 1u) / DS_DRAM_CHANNELS;
    const uint32_t strip_b = (cols / kFaceDim) * 272u;
    return align_up_u32(max_per_ch * strip_b, kDramAlign);
}

inline uint32_t bfp4_strip_ch_bytes(uint32_t rows, uint32_t cols) noexcept {
    const uint32_t n_strips = rows / kFaceDim;
    const uint32_t max_per_ch = (n_strips + DS_DRAM_CHANNELS - 1u) / DS_DRAM_CHANNELS;
    const uint32_t strip_b = (cols / kFaceDim) * 144u;
    return align_up_u32(max_per_ch * strip_b, kDramAlign);
}

inline uint64_t fp8_matrix_chip_bytes(uint32_t rows, uint32_t cols) noexcept {
    const uint64_t w_bytes = uint64_t(rows) * uint64_t(cols);
    const uint64_t s_bytes = uint64_t(rows / 32u) * uint64_t(cols / 32u);
    return w_bytes + s_bytes;
}

inline float e8m0_to_f32(uint8_t s) noexcept {
    if (s == 0u) return 0.0f;
    return std::bit_cast<float>(uint32_t(s) << 23u);
}

// Stripes a flat byte buffer across 8 DRAM channels in 64-byte chunks (replicated across 4 chips).
void stripe_bytes_replicated(const uint8_t *src, size_t total_bytes, DsStriped4Chip &out) {
    const size_t n_chunks = (total_bytes + kDramAlign - 1u) / kDramAlign;
    std::array<std::vector<uint8_t>, DS_DRAM_CHANNELS> ch_bufs;
    for (uint32_t ch = 0u; ch < DS_DRAM_CHANNELS; ++ch) {
        const size_t ch_chunks = (n_chunks + DS_DRAM_CHANNELS - 1u - ch) / DS_DRAM_CHANNELS;
        ch_bufs[ch].assign(ch_chunks * kDramAlign, 0u);
    }
    for (size_t c = 0u; c < n_chunks; ++c) {
        const uint32_t ch = static_cast<uint32_t>(c % DS_DRAM_CHANNELS);
        const size_t dst_off = (c / DS_DRAM_CHANNELS) * kDramAlign;
        const size_t src_off = c * kDramAlign;
        const size_t len = std::min<size_t>(kDramAlign, total_bytes - src_off);
        std::memcpy(ch_bufs[ch].data() + dst_off, src + src_off, len);
    }
    for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
        out.banks[chip] = ch_bufs;
    }
}

void stripe_bytes_single_chip(const uint8_t *src, size_t total_bytes,
                              std::array<std::vector<uint8_t>, DS_DRAM_CHANNELS> &dst_banks) {
    const size_t n_chunks = (total_bytes + kDramAlign - 1u) / kDramAlign;
    for (uint32_t ch = 0u; ch < DS_DRAM_CHANNELS; ++ch) {
        const size_t ch_chunks = (n_chunks + DS_DRAM_CHANNELS - 1u - ch) / DS_DRAM_CHANNELS;
        dst_banks[ch].assign(ch_chunks * kDramAlign, 0u);
    }
    for (size_t c = 0u; c < n_chunks; ++c) {
        const uint32_t ch = static_cast<uint32_t>(c % DS_DRAM_CHANNELS);
        const size_t dst_off = (c / DS_DRAM_CHANNELS) * kDramAlign;
        const size_t src_off = c * kDramAlign;
        const size_t len = std::min<size_t>(kDramAlign, total_bytes - src_off);
        std::memcpy(dst_banks[ch].data() + dst_off, src + src_off, len);
    }
}

} // namespace

// --- DsDramPlan ---

void DsDramPlan::apply_to_config(DsDecodeConfig &cfg) const noexcept {
    cfg.expert_pool_dram_addr = expert_pool_dram_addr;
    cfg.expert_pool_num_slots = expert_pool_num_slots;
    cfg.expert_table_dram_addr = expert_table_dram_addr;
    cfg.lm_head_dram_addr = lm_head_dram_addr;
    cfg.draft_lm_head_dram_addr = draft_lm_head_dram_addr;
    cfg.final_norm_dram_addr = final_norm_dram_addr;
    cfg.embed_in_dram_addr = embed_in_dram_addr;
    cfg.logits_out_dram_addr = logits_out_dram_addr;
    cfg.scratch_dram_addr = scratch_dram_addr;
    cfg.dspark_main_proj_dram_addr = dspark_main_proj_dram_addr;
    cfg.dspark_markov_dram_addr = dspark_markov_dram_addr;
    cfg.dspark_expert_pool_dram_addr = dspark_expert_pool_dram_addr;
    cfg.dspark_hidden_ring_dram_addr = dspark_hidden_ring_dram_addr;
}

bool DsDramPlan::verify(std::string *err) const {
    const uint64_t max_ch_bytes = usable_chip_bytes / DS_DRAM_CHANNELS;
    if (regions.empty()) {
        if (err) *err = "DsDramPlan::verify: no regions allocated";
        return false;
    }

    std::vector<DsDramRegionInfo> sorted = regions;
    std::sort(sorted.begin(), sorted.end(), [](const DsDramRegionInfo &a, const DsDramRegionInfo &b) {
        return a.ch_offset < b.ch_offset;
    });

    for (size_t i = 0u; i < sorted.size(); ++i) {
        const auto &r = sorted[i];
        if ((r.ch_offset % kDramAlign) != 0u || (r.ch_bytes % kDramAlign) != 0u || r.ch_bytes == 0u) {
            if (err) *err = "DsDramPlan::verify: misaligned or empty region " + r.name;
            return false;
        }
        const uint64_t end = uint64_t(r.ch_offset) + uint64_t(r.ch_bytes);
        if (end > max_ch_bytes) {
            if (err) *err = "DsDramPlan::verify: region " + r.name + " exceeds usable DRAM per channel";
            return false;
        }
        if (i + 1u < sorted.size()) {
            const auto &next = sorted[i + 1u];
            if (end > uint64_t(next.ch_offset)) {
                if (err) *err = "DsDramPlan::verify: overlap between " + r.name + " and " + next.name;
                return false;
            }
        }
    }

    if (total_used_chip_bytes > usable_chip_bytes) {
        if (err) *err = "DsDramPlan::verify: total_used_chip_bytes exceeds usable_chip_bytes";
        return false;
    }

    for (uint32_t l = 0u; l < DS_TOTAL_LAYERS; ++l) {
        if (layers[l].layer_idx != l) {
            if (err) *err = "DsDramPlan::verify: layer_idx mismatch at " + std::to_string(l);
            return false;
        }
        if (l >= DS_NUM_LAYERS && (layers[l].flags & DS_LAYER_FLAG_DSPARK) == 0u) {
            if (err) *err = "DsDramPlan::verify: DSpark layer missing DS_LAYER_FLAG_DSPARK";
            return false;
        }
    }
    return true;
}

DsDramPlan compute_dram_plan(const DsDramPlanConfig &cfg) {
    DsDramPlan plan{};
    plan.usable_chip_bytes = cfg.usable_chip_bytes;
    plan.expert_slot_stride = cfg.expert_slot_stride;

    const uint64_t max_ch_bytes = cfg.usable_chip_bytes / DS_DRAM_CHANNELS;
    uint64_t cursor = align_up_u64(cfg.base_ch_offset, kDramAlign);

    auto alloc = [&](const std::string &name, uint32_t ch_bytes, uint64_t &bucket,
                     uint32_t align = kDramAlign) -> uint32_t {
        const uint64_t off = align_up_u64(cursor, align);
        const uint32_t sz = align_up_u32(ch_bytes, kDramAlign);
        if (off + uint64_t(sz) > max_ch_bytes || off > UINT32_MAX) {
            throw std::runtime_error("compute_dram_plan: out of DRAM allocating " + name);
        }
        plan.regions.push_back(DsDramRegionInfo{name, static_cast<uint32_t>(off), sz});
        cursor = off + uint64_t(sz);
        bucket += uint64_t(sz) * DS_DRAM_CHANNELS;
        return static_cast<uint32_t>(off);
    };

    // Common per-layer byte sizes (per chip, sized for both raw FP8 and 16-row BFP8_STRIP):
    const uint32_t wq_a_ch = bfp8_strip_ch_bytes(DS_Q_LORA_RANK, DS_WIDTH);
    const uint32_t wkv_ch = bfp8_strip_ch_bytes(DS_HEAD_DIM, DS_WIDTH);
    const uint32_t wq_b_ch = bfp8_strip_ch_bytes(DS_WQ_B_OUT / DS_NUM_CHIPS, DS_Q_LORA_RANK);
    const uint32_t wo_a_ch = bfp8_strip_ch_bytes(DS_WO_A_OUT / DS_NUM_CHIPS, DS_WO_A_IN);
    const uint32_t wo_b_ch = bfp8_strip_ch_bytes(DS_WIDTH, DS_WO_A_OUT / DS_NUM_CHIPS);
    const uint32_t attn_meta_ch = align_up_u32((DS_Q_LORA_RANK + DS_HEAD_DIM + DS_NUM_ATTN_HEADS) * 4u, kDramAlign);

    // Sinkhorn hc_{attn,ffn}: 3 rows/ch x 81,920 B + 2,560 B norm slice + 128 B scale/base = 248,448 B/ch.
    const uint32_t hc_ch = align_up_u32(3u * DS_HC_FN_COLS * sizeof(float) +
                                        (DS_WIDTH / DS_DRAM_CHANNELS) * sizeof(float) + 128u,
                                        kDramAlign);

    // Shared experts w1, w3 ([576, 5120] BFP8_STRIP: 36 strips -> max 5/ch) and w2 ([5120, 576]: 40/ch).
    const uint32_t shared_w13_ch = bfp8_strip_ch_bytes(DS_MOE_HIDDEN_CHIP, DS_WIDTH);
    const uint32_t shared_w2_ch = bfp8_strip_ch_bytes(DS_WIDTH, DS_MOE_HIDDEN_CHIP);

    // Stage-32: Opt-in lossy BFP4_STRIP byte sizes for main layers 0..39 only (DSpark 40..42 stays BFP8_STRIP).
    auto main_dense_ch = [&](uint32_t r_chip, uint32_t c_chip) noexcept -> uint32_t {
        return cfg.lossy_bfp4_dense ? bfp4_strip_ch_bytes(r_chip, c_chip) : bfp8_strip_ch_bytes(r_chip, c_chip);
    };
    const uint32_t main_wq_b_ch = main_dense_ch(DS_WQ_B_OUT / DS_NUM_CHIPS, DS_Q_LORA_RANK);
    const uint32_t main_wo_a_ch = main_dense_ch(DS_WO_A_OUT / DS_NUM_CHIPS, DS_WO_A_IN);
    const uint32_t main_wo_b_ch = main_dense_ch(DS_WIDTH, DS_WO_A_OUT / DS_NUM_CHIPS);
    const uint32_t main_shared_w13_ch = main_dense_ch(DS_MOE_HIDDEN_CHIP, DS_WIDTH);
    const uint32_t main_shared_w2_ch = main_dense_ch(DS_WIDTH, DS_MOE_HIDDEN_CHIP);
    const uint32_t main_engram_wkv_ch = main_dense_ch(DS_ENGRAM_WKV_OUT, DS_ENGRAM_ROW_WIDTH);

    // SWA-128 ring: [160, 512] BF16 = 163,840 B/chip, 8-ch striped.
    const uint32_t swa_ch = striped_ch_bytes(uint64_t(DS_SWA_RING) * DS_HEAD_DIM * sizeof(uint16_t));

    // ------------------------------------------------------------------------
    // 1. Main 40-Layer Static Weights + Slot Tables
    // ------------------------------------------------------------------------
    plan.expert_table_dram_addr = alloc("expert_slot_tables_40L",
                                        DS_NUM_LAYERS * static_cast<uint32_t>(sizeof(DsExpertSlotTable)),
                                        plan.scratch_chip_bytes);

    for (uint32_t l = 0u; l < DS_NUM_LAYERS; ++l) {
        DsLayerDesc &d = plan.layers[l];
        d.layer_idx = l;
        d.num_experts = DS_NUM_EXPERTS;
        d.top_k = DS_TOP_K;
        d.flags = 0u;
        if (ds_is_kv_source(l)) d.flags |= DS_LAYER_FLAG_HAS_FAR_SRC;
        if (ds_is_index_source(l)) d.flags |= DS_LAYER_FLAG_HAS_FAR_CHOOS;
        if (ds_compress_ratio(l) == 2u) d.flags |= DS_LAYER_FLAG_FAR_RATIO2;
        if (ds_is_engram_layer(l)) d.flags |= DS_LAYER_FLAG_HAS_ENGRAM;
        if (cfg.lossy_bfp4_dense) d.flags |= DS_LAYER_FLAG_BFP4_DENSE;

        const std::string p = "L" + std::to_string(l) + ".";
        d.attn_wq_a_addr = alloc(p + "attn_wq_a", wq_a_ch, plan.main_static_chip_bytes);
        d.attn_wkv_addr = alloc(p + "attn_wkv", wkv_ch, plan.main_static_chip_bytes);
        d.attn_wq_b_addr = alloc(p + "attn_wq_b", main_wq_b_ch, plan.main_static_chip_bytes);
        d.attn_wo_a_addr = alloc(p + "attn_wo_a", main_wo_a_ch, plan.main_static_chip_bytes);
        d.attn_wo_b_addr = alloc(p + "attn_wo_b", main_wo_b_ch, plan.main_static_chip_bytes);
        d.attn_meta_addr = alloc(p + "attn_meta", attn_meta_ch, plan.main_static_chip_bytes);

        d.hc_attn_addr = alloc(p + "hc_attn", hc_ch, plan.main_static_chip_bytes);
        d.hc_ffn_addr = alloc(p + "hc_ffn", hc_ch, plan.main_static_chip_bytes);

        // Router gate: [768, 5120] BF16 (current layer 384 + next layer 384 lookahead), 8-ch striped.
        const uint32_t rtr_gate_ch = striped_ch_bytes(uint64_t(2u * DS_NUM_EXPERTS) * DS_WIDTH * sizeof(uint16_t));
        const uint32_t rtr_bias_ch = align_up_u32(DS_NUM_EXPERTS * sizeof(float), kDramAlign);
        d.router_gate_addr = alloc(p + "router_gate", rtr_gate_ch, plan.main_static_chip_bytes);
        d.router_bias_addr = alloc(p + "router_bias", rtr_bias_ch, plan.main_static_chip_bytes);

        d.shared_w1_addr = alloc(p + "shared_w1", main_shared_w13_ch, plan.main_static_chip_bytes);
        d.shared_w3_addr = alloc(p + "shared_w3", main_shared_w13_ch, plan.main_static_chip_bytes);
        d.shared_w2_addr = alloc(p + "shared_w2", main_shared_w2_ch, plan.main_static_chip_bytes);

        d.expert_table_addr = plan.expert_table_dram_addr + l * static_cast<uint32_t>(sizeof(DsExpertSlotTable));

        // Optional Far-KV compressor + DSA indexer chooser weights.
        if (ds_is_kv_source(l) || ds_is_index_source(l)) {
            uint64_t far_proj_bytes = 0u;
            if (ds_is_kv_source(l)) {
                far_proj_bytes += uint64_t(DS_HEAD_DIM) * sizeof(uint16_t);
                far_proj_bytes += uint64_t(DS_HEAD_DIM) * DS_WIDTH * sizeof(uint16_t);
                if (ds_compress_ratio(l) == 2u) {
                    far_proj_bytes += uint64_t(DS_HEAD_DIM) * DS_WIDTH * sizeof(uint16_t);
                }
                far_proj_bytes += uint64_t(DS_INDEX_HEAD_DIM) * sizeof(uint16_t);
                far_proj_bytes += uint64_t(DS_INDEX_HEAD_DIM) * DS_HEAD_DIM * sizeof(uint16_t);
            }
            if (ds_is_index_source(l)) {
                far_proj_bytes += uint64_t(DS_INDEX_N_HEADS) * DS_WIDTH * sizeof(uint16_t);
                far_proj_bytes += fp8_matrix_chip_bytes(DS_INDEX_N_HEADS * DS_INDEX_HEAD_DIM, DS_Q_LORA_RANK);
            }
            d.far_proj_addr = alloc(p + "far_proj", striped_ch_bytes(far_proj_bytes), plan.main_static_chip_bytes);
        }

        // Optional Engram wkv + gates (layers 1 and 14).
        if (ds_is_engram_layer(l)) {
            d.engram_wkv_addr = alloc(p + "engram_wkv", main_engram_wkv_ch, plan.main_static_chip_bytes);
            const uint32_t gate_ch = align_up_u32(DS_COPIES * DS_WIDTH * sizeof(float), kDramAlign);
            d.engram_gate_addr = alloc(p + "engram_gate", gate_ch, plan.main_static_chip_bytes);
        }
    }

    // Target LM Head ([32320, 5120] BFP8_STRIP, 8-ch striped) + Final Norm ([5120] FP32).
    plan.lm_head_dram_addr = alloc("lm_head", bfp8_strip_ch_bytes(DS_VOCAB_CHIP, DS_WIDTH),
                                   plan.main_static_chip_bytes);
    plan.final_norm_dram_addr = alloc("final_norm", align_up_u32(DS_WIDTH * sizeof(float), kDramAlign),
                                      plan.main_static_chip_bytes);

    // ------------------------------------------------------------------------
    // 2. DSpark 3-Layer Drafter (mtp.0..2 = layers 40..42)
    // ------------------------------------------------------------------------
    for (uint32_t m = 0u; m < DS_DSPARK_LAYERS; ++m) {
        const uint32_t l = DS_NUM_LAYERS + m;
        DsLayerDesc &d = plan.layers[l];
        d.layer_idx = l;
        d.flags = DS_LAYER_FLAG_DSPARK;
        d.num_experts = DS_DSPARK_EXPERTS;
        d.top_k = DS_DSPARK_TOP_K;

        if (!cfg.include_dspark) continue;

        const std::string p = "mtp" + std::to_string(m) + ".";
        d.attn_wq_a_addr = alloc(p + "attn_wq_a", wq_a_ch, plan.dspark_chip_bytes);
        d.attn_wkv_addr = alloc(p + "attn_wkv", wkv_ch, plan.dspark_chip_bytes);
        d.attn_wq_b_addr = alloc(p + "attn_wq_b", wq_b_ch, plan.dspark_chip_bytes);
        d.attn_wo_a_addr = alloc(p + "attn_wo_a", wo_a_ch, plan.dspark_chip_bytes);
        d.attn_wo_b_addr = alloc(p + "attn_wo_b", wo_b_ch, plan.dspark_chip_bytes);
        d.attn_meta_addr = alloc(p + "attn_meta", attn_meta_ch, plan.dspark_chip_bytes);

        d.hc_attn_addr = alloc(p + "hc_attn", hc_ch, plan.dspark_chip_bytes);
        d.hc_ffn_addr = alloc(p + "hc_ffn", hc_ch, plan.dspark_chip_bytes);

        const uint32_t dspark_rtr_ch = striped_ch_bytes(uint64_t(DS_DSPARK_EXPERTS) * DS_WIDTH * sizeof(uint16_t));
        const uint32_t dspark_bias_ch = align_up_u32(DS_DSPARK_EXPERTS * sizeof(float), kDramAlign);
        d.router_gate_addr = alloc(p + "router_gate", dspark_rtr_ch, plan.dspark_chip_bytes);
        d.router_bias_addr = alloc(p + "router_bias", dspark_bias_ch, plan.dspark_chip_bytes);

        d.shared_w1_addr = alloc(p + "shared_w1", shared_w13_ch, plan.dspark_chip_bytes);
        d.shared_w3_addr = alloc(p + "shared_w3", shared_w13_ch, plan.dspark_chip_bytes);
        d.shared_w2_addr = alloc(p + "shared_w2", shared_w2_ch, plan.dspark_chip_bytes);
    }

    if (cfg.include_dspark) {
        // mtp.0.main_proj (3 x [5120, 5120] BFP8_STRIP) + main_norm (FP32[5120] on ch0).
        const uint32_t main_proj_ch =
            3u * bfp8_strip_ch_bytes(DS_WIDTH, DS_WIDTH) + align_up_u32(DS_WIDTH * sizeof(float), kDramAlign);
        plan.dspark_main_proj_dram_addr = alloc("dspark_main_proj", main_proj_ch, plan.dspark_chip_bytes);
        // mtp.2.markov_head (head [32320, 256] BFP8_STRIP + embed [129280, 256] BF16 row-striped)
        // + ch0 meta (mtp.2.norm FP32[5120] + confidence_head FP32[5376] + embed[NOISE] BF16[5120]).
        const uint32_t markov_meta_ch =
            align_up_u32((DS_WIDTH + DS_WIDTH + DS_DSPARK_MARKOV_RANK) * sizeof(float) + DS_WIDTH * sizeof(uint16_t),
                         kDramAlign);
        const uint32_t markov_ch = DS_DSPARK_MARKOV_HEAD_CH + DS_DSPARK_MARKOV_EMBED_CH + markov_meta_ch;
        plan.dspark_markov_dram_addr = alloc("dspark_markov", markov_ch, plan.dspark_chip_bytes);
        // Draft LM head: [32320, 5120] along-K MSE-optimal BFP4_STRIP (46,080 B/strip, 253 strips/ch = 93.27 MB/chip).
        plan.draft_lm_head_dram_addr = alloc("draft_lm_head", bfp4_strip_ch_bytes(DS_VOCAB_CHIP, DS_WIDTH),
                                             plan.dspark_chip_bytes);
        // 160-row hidden ring for main-model layers 37, 38, 39 (slot s -> ch s&7, [3, 5120] BF16 = 30,720 B/slot).
        const uint32_t hidden_ring_ch = align_up_u32((DS_SWA_RING / DS_DRAM_CHANNELS) * 3u * DS_WIDTH * sizeof(uint16_t),
                                                     kDramAlign);
        plan.dspark_hidden_ring_dram_addr = alloc("dspark_hidden_ring", hidden_ring_ch, plan.dspark_chip_bytes);
        // All 384 DSpark MXFP4 experts permanently resident (3 * 128 slots).
        const uint32_t dspark_exp_slots = DS_DSPARK_LAYERS * DS_DSPARK_EXPERTS;
        plan.dspark_expert_pool_dram_addr = alloc("dspark_mxfp4_experts_384",
                                                  dspark_exp_slots * cfg.expert_slot_stride,
                                                  plan.dspark_chip_bytes, kSlotAlign);
    }

    // ------------------------------------------------------------------------
    // 3. KV Cache (40L SWA-128 + 3L DSpark SWA-128 + 4L Far-KV @ far_kv_max_ctx)
    // ------------------------------------------------------------------------
    for (uint32_t l = 0u; l < DS_NUM_LAYERS; ++l) {
        DsLayerDesc &d = plan.layers[l];
        d.swa_ring_addr = alloc("L" + std::to_string(l) + ".swa_ring", swa_ch, plan.kv_cache_chip_bytes);
        if (ds_is_kv_source(l)) {
            const uint32_t ratio = ds_compress_ratio(l);
            const uint32_t cap = (ratio == 2u) ? (cfg.far_kv_max_ctx / 2u) : cfg.far_kv_max_ctx;
            const uint32_t far_kv_ch = striped_ch_bytes(uint64_t(cap) * DS_HEAD_DIM * sizeof(uint16_t));
            const uint32_t far_idx_ch = striped_ch_bytes(uint64_t(cap) * DS_INDEX_HEAD_DIM * sizeof(uint16_t));
            d.far_kv_addr = alloc("L" + std::to_string(l) + ".far_kv", far_kv_ch, plan.kv_cache_chip_bytes);
            d.far_idx_addr = alloc("L" + std::to_string(l) + ".far_idx", far_idx_ch, plan.kv_cache_chip_bytes);
        }
    }
    if (cfg.include_dspark) {
        for (uint32_t m = 0u; m < DS_DSPARK_LAYERS; ++m) {
            plan.layers[DS_NUM_LAYERS + m].swa_ring_addr =
                alloc("mtp" + std::to_string(m) + ".swa_ring", swa_ch, plan.kv_cache_chip_bytes);
        }
    }

    // ------------------------------------------------------------------------
    // 4. Scratch / Embeddings / Logits
    // ------------------------------------------------------------------------
    plan.embed_in_dram_addr = alloc("embed_in", align_up_u32(32768u, kDramAlign), plan.scratch_chip_bytes);
    plan.logits_out_dram_addr = alloc("logits_out",
                                      striped_ch_bytes(uint64_t(DS_MAX_ROWS) * DS_VOCAB_CHIP * sizeof(float)),
                                      plan.scratch_chip_bytes);
    plan.scratch_dram_addr = alloc("decode_scratch", cfg.scratch_ch_bytes, plan.scratch_chip_bytes);

    // ------------------------------------------------------------------------
    // 5. On-Card MXFP4 Expert Slot Pool (fills remaining budget up to usable_chip_bytes)
    // ------------------------------------------------------------------------
    const uint64_t pool_base = align_up_u64(cursor, kSlotAlign);
    if (pool_base >= max_ch_bytes) {
        throw std::runtime_error("compute_dram_plan: fixed allocations leave no room for MXFP4 expert pool");
    }
    const uint64_t remaining_ch = max_ch_bytes - pool_base;
    const uint32_t num_slots = static_cast<uint32_t>(remaining_ch / uint64_t(cfg.expert_slot_stride));
    if (num_slots == 0u) {
        throw std::runtime_error("compute_dram_plan: zero MXFP4 expert slots fit");
    }
    plan.expert_pool_num_slots = num_slots;
    plan.expert_pool_dram_addr = alloc("mxfp4_expert_pool", num_slots * cfg.expert_slot_stride,
                                       plan.expert_pool_chip_bytes, kSlotAlign);

    plan.total_used_chip_bytes = plan.main_static_chip_bytes + plan.dspark_chip_bytes +
                                 plan.kv_cache_chip_bytes + plan.scratch_chip_bytes +
                                 plan.expert_pool_chip_bytes;

    std::string err;
    if (!plan.verify(&err)) {
        throw std::runtime_error(err);
    }
    return plan;
}

// --- DsPackedBfp84Chip / DsStriped4Chip ---

size_t DsPackedBfp84Chip::chip_bytes(uint32_t chip) const noexcept {
    if (chip >= DS_NUM_CHIPS) return 0u;
    size_t sum = 0u;
    for (uint32_t ch = 0u; ch < DS_DRAM_CHANNELS; ++ch) {
        sum += banks[chip][ch].size();
    }
    return sum;
}

size_t DsPackedBfp84Chip::total_bytes() const noexcept {
    size_t sum = 0u;
    for (uint32_t c = 0u; c < DS_NUM_CHIPS; ++c) {
        sum += chip_bytes(c);
    }
    return sum;
}

size_t DsStriped4Chip::chip_bytes(uint32_t chip) const noexcept {
    if (chip >= DS_NUM_CHIPS) return 0u;
    size_t sum = 0u;
    for (uint32_t ch = 0u; ch < DS_DRAM_CHANNELS; ++ch) {
        sum += banks[chip][ch].size();
    }
    return sum;
}

// --- Weight Dequantization & BFP8 Packing ---

bool ds_dequant_tensor_to_fp32(const DsSafetensors &st, std::string_view weight_name,
                               std::string_view scale_name, std::vector<float> &out_fp32,
                               uint32_t &out_rows, uint32_t &out_cols, std::string *err) {
    const DsTensorView *w = st.find(weight_name);
    if (w == nullptr) {
        if (err) *err = "ds_dequant_tensor_to_fp32: missing tensor " + std::string(weight_name);
        return false;
    }
    if (w->ndim != 2u) {
        if (err) *err = "ds_dequant_tensor_to_fp32: expected 2D tensor for " + std::string(weight_name);
        return false;
    }
    const uint32_t rows = static_cast<uint32_t>(w->shape[0]);
    const uint32_t cols = static_cast<uint32_t>(w->shape[1]);
    const size_t n = size_t(rows) * size_t(cols);
    out_rows = rows;
    out_cols = cols;
    out_fp32.resize(n);

    if (w->dtype == DsDtype::F32) {
        std::memcpy(out_fp32.data(), w->data, n * sizeof(float));
        return true;
    }
    if (w->dtype == DsDtype::BF16) {
        const auto *src = reinterpret_cast<const uint16_t *>(w->data);
        for (size_t i = 0u; i < n; ++i) {
            out_fp32[i] = DsSafetensors::bf16_to_f32(src[i]);
        }
        return true;
    }
    if (w->dtype == DsDtype::F8_E4M3) {
        if (scale_name.empty()) {
            if (err) *err = "ds_dequant_tensor_to_fp32: F8_E4M3 requires scale tensor for " + std::string(weight_name);
            return false;
        }
        const DsTensorView *sc = st.find(scale_name);
        if (sc == nullptr || sc->dtype != DsDtype::F8_E8M0 || sc->ndim != 2u) {
            if (err) *err = "ds_dequant_tensor_to_fp32: missing or invalid F8_E8M0 scale " + std::string(scale_name);
            return false;
        }
        const uint32_t s_rows = static_cast<uint32_t>(sc->shape[0]);
        const uint32_t s_cols = static_cast<uint32_t>(sc->shape[1]);
        if (s_rows * 32u != rows || s_cols * 32u != cols) {
            if (err) *err = "ds_dequant_tensor_to_fp32: scale shape mismatch for " + std::string(weight_name);
            return false;
        }
        const uint8_t *w_data = w->data;
        const uint8_t *s_data = sc->data;
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint8_t *s_row = s_data + size_t(r / 32u) * s_cols;
            const uint8_t *w_row = w_data + size_t(r) * cols;
            float *dst_row = out_fp32.data() + size_t(r) * cols;
            for (uint32_t cb = 0u; cb < s_cols; ++cb) {
                const float scale = e8m0_to_f32(s_row[cb]);
                const uint32_t c0 = cb * 32u;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    dst_row[c0 + j] = DsSafetensors::fp8_e4m3_to_f32(w_row[c0 + j]) * scale;
                }
            }
        }
        return true;
    }

    if (err) *err = "ds_dequant_tensor_to_fp32: unsupported dtype for " + std::string(weight_name);
    return false;
}

bool ds_pack_bfp8_weight_4chip(const float *fp32_data, uint32_t rows, uint32_t cols,
                               DsShardMode mode, DsPackedBfp84Chip &out, std::string *err) {
    if (fp32_data == nullptr || rows == 0u || cols == 0u) {
        if (err) *err = "ds_pack_bfp8_weight_4chip: null or empty input";
        return false;
    }

    uint32_t chip_rows = rows;
    uint32_t chip_cols = cols;
    if (mode == DsShardMode::ColParallel) {
        if ((rows % DS_NUM_CHIPS) != 0u) {
            if (err) *err = "ds_pack_bfp8_weight_4chip: rows not divisible by 4 for ColParallel";
            return false;
        }
        chip_rows = rows / DS_NUM_CHIPS;
    } else if (mode == DsShardMode::RowParallel) {
        if ((cols % DS_NUM_CHIPS) != 0u) {
            if (err) *err = "ds_pack_bfp8_weight_4chip: cols not divisible by 4 for RowParallel";
            return false;
        }
        chip_cols = cols / DS_NUM_CHIPS;
    }

    if ((chip_rows % kTileDim) != 0u || (chip_cols % kTileDim) != 0u) {
        if (err) *err = "ds_pack_bfp8_weight_4chip: chip shape must be a multiple of 32x32 tiles";
        return false;
    }

    out.full_rows = rows;
    out.full_cols = cols;
    out.chip_rows = chip_rows;
    out.chip_cols = chip_cols;
    out.shard_mode = mode;

    const uint32_t m_tiles = chip_rows / kTileDim;
    const uint32_t k_tiles = chip_cols / kTileDim;
    const size_t total_tiles = size_t(m_tiles) * size_t(k_tiles);

    auto pack_one_chip = [&](uint32_t chip, uint32_t r_base, uint32_t c_base) {
        auto &banks = out.banks[chip];
        for (uint32_t ch = 0u; ch < DS_DRAM_CHANNELS; ++ch) {
            const size_t ch_tiles = (total_tiles + DS_DRAM_CHANNELS - 1u - ch) / DS_DRAM_CHANNELS;
            banks[ch].resize(ch_tiles * DS_BFP8_TILE_BYTES);
        }

        for (uint32_t mt = 0u; mt < m_tiles; ++mt) {
            for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                const size_t tile_idx = size_t(mt) * k_tiles + kt;
                const uint32_t ch = static_cast<uint32_t>(tile_idx % DS_DRAM_CHANNELS);
                const size_t bank_slot = tile_idx / DS_DRAM_CHANNELS;
                uint8_t *tile = banks[ch].data() + bank_slot * DS_BFP8_TILE_BYTES;
                uint8_t *exps = tile;
                uint8_t *mants = tile + 64u;

                // 4 x 16x16 faces: f0 (0,0), f1 (0,16), f2 (16,0), f3 (16,16)
                for (uint32_t f = 0u; f < 4u; ++f) {
                    const uint32_t fr0 = (f >= 2u) ? kFaceDim : 0u;
                    const uint32_t fc0 = (f & 1u) ? kFaceDim : 0u;
                    for (uint32_t r = 0u; r < kFaceDim; ++r) {
                        const uint32_t src_r = r_base + mt * kTileDim + fr0 + r;
                        const uint32_t src_c = c_base + kt * kTileDim + fc0;
                        const float *src_ptr = fp32_data + size_t(src_r) * cols + src_c;
                        pack_bfp8_section(src_ptr, exps + f * kFaceDim + r,
                                          mants + f * 256u + r * kFaceDim);
                    }
                }
            }
        }
    };

    if (mode == DsShardMode::Replicated) {
        pack_one_chip(0u, 0u, 0u);
        for (uint32_t c = 1u; c < DS_NUM_CHIPS; ++c) {
            out.banks[c] = out.banks[0];
        }
    } else {
        for (uint32_t c = 0u; c < DS_NUM_CHIPS; ++c) {
            const uint32_t r_base = (mode == DsShardMode::ColParallel) ? (c * chip_rows) : 0u;
            const uint32_t c_base = (mode == DsShardMode::RowParallel) ? (c * chip_cols) : 0u;
            pack_one_chip(c, r_base, c_base);
        }
    }
    return true;
}

bool ds_pack_bfp8_weight_4chip(const DsSafetensors &st, std::string_view weight_name,
                               std::string_view scale_name, DsShardMode mode,
                               DsPackedBfp84Chip &out, std::string *err) {
    std::vector<float> fp32;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    if (!ds_dequant_tensor_to_fp32(st, weight_name, scale_name, fp32, rows, cols, err)) {
        return false;
    }
    return ds_pack_bfp8_weight_4chip(fp32.data(), rows, cols, mode, out, err);
}

bool ds_unpack_bfp8_4chip_to_fp32(const DsPackedBfp84Chip &packed, std::vector<float> &out_fp32,
                                  std::string *err) {
    if (packed.full_rows == 0u || packed.full_cols == 0u ||
        (packed.chip_rows % kTileDim) != 0u || (packed.chip_cols % kTileDim) != 0u) {
        if (err) *err = "ds_unpack_bfp8_4chip_to_fp32: invalid packed geometry";
        return false;
    }

    out_fp32.assign(size_t(packed.full_rows) * size_t(packed.full_cols), 0.0f);
    const uint32_t m_tiles = packed.chip_rows / kTileDim;
    const uint32_t k_tiles = packed.chip_cols / kTileDim;
    const uint32_t chips_to_read = (packed.shard_mode == DsShardMode::Replicated) ? 1u : DS_NUM_CHIPS;

    for (uint32_t chip = 0u; chip < chips_to_read; ++chip) {
        const uint32_t r_base = (packed.shard_mode == DsShardMode::ColParallel) ? (chip * packed.chip_rows) : 0u;
        const uint32_t c_base = (packed.shard_mode == DsShardMode::RowParallel) ? (chip * packed.chip_cols) : 0u;
        const auto &banks = packed.banks[chip];

        for (uint32_t mt = 0u; mt < m_tiles; ++mt) {
            for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                const size_t tile_idx = size_t(mt) * k_tiles + kt;
                const uint32_t ch = static_cast<uint32_t>(tile_idx % DS_DRAM_CHANNELS);
                const size_t bank_slot = tile_idx / DS_DRAM_CHANNELS;
                const uint8_t *tile = banks[ch].data() + bank_slot * DS_BFP8_TILE_BYTES;
                const uint8_t *exps = tile;
                const uint8_t *mants = tile + 64u;

                for (uint32_t f = 0u; f < 4u; ++f) {
                    const uint32_t fr0 = (f >= 2u) ? kFaceDim : 0u;
                    const uint32_t fc0 = (f & 1u) ? kFaceDim : 0u;
                    for (uint32_t r = 0u; r < kFaceDim; ++r) {
                        const uint8_t exp = exps[f * kFaceDim + r];
                        const float scale = std::ldexp(1.0f, int(exp) - 127 - 6);
                        const uint8_t *m_row = mants + f * 256u + r * kFaceDim;
                        float *dst = out_fp32.data() + size_t(r_base + mt * kTileDim + fr0 + r) * packed.full_cols +
                                     (c_base + kt * kTileDim + fc0);
                        for (uint32_t c = 0u; c < kFaceDim; ++c) {
                            const uint8_t q = m_row[c];
                            const float mag = float(q & 0x7Fu) * scale;
                            dst[c] = (q & 0x80u) ? -mag : mag;
                        }
                    }
                }
            }
        }
    }
    return true;
}

double ds_compute_pcc(const float *a, const float *b, size_t n) noexcept {
    if (n == 0u) return 0.0;
    double mean_a = 0.0;
    double mean_b = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        mean_a += double(a[i]);
        mean_b += double(b[i]);
    }
    mean_a /= double(n);
    mean_b /= double(n);

    double cov = 0.0;
    double var_a = 0.0;
    double var_b = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double da = double(a[i]) - mean_a;
        const double db = double(b[i]) - mean_b;
        cov += da * db;
        var_a += da * da;
        var_b += db * db;
    }
    if (var_a <= 0.0 || var_b <= 0.0) return (var_a == var_b) ? 1.0 : 0.0;
    return cov / std::sqrt(var_a * var_b);
}

// --- Sinkhorn, Norm, Router, MLA Packing ---

bool ds_pack_hc_and_norm_4chip(const DsSafetensors &st, std::string_view prefix,
                               std::string_view hc_kind, std::string_view norm_name,
                               DsStriped4Chip &out, std::string *err) {
    const std::string p(prefix);
    const std::string hk(hc_kind);
    const DsTensorView *fn = st.find(p + hk + "_fn");
    const DsTensorView *sc = st.find(p + hk + "_scale");
    const DsTensorView *bs = st.find(p + hk + "_base");
    const DsTensorView *nm = st.find(norm_name);
    if (!fn || !sc || !bs || !nm) {
        if (err) *err = "ds_pack_hc_and_norm_4chip: missing tensor under " + p + hk;
        return false;
    }
    if (fn->dtype != DsDtype::F32 || sc->dtype != DsDtype::F32 ||
        bs->dtype != DsDtype::F32 || nm->dtype != DsDtype::BF16) {
        if (err) *err = "ds_pack_hc_and_norm_4chip: unexpected dtype under " + p + hk;
        return false;
    }

    const size_t total_floats = size_t(DS_HC_FN_ROWS) * DS_HC_FN_COLS + DS_HC_SCALE_LEN +
                                DS_HC_FN_ROWS + DS_WIDTH;
    std::vector<float> flat(total_floats);
    size_t off = 0u;
    std::memcpy(flat.data() + off, fn->data, size_t(DS_HC_FN_ROWS) * DS_HC_FN_COLS * sizeof(float));
    off += size_t(DS_HC_FN_ROWS) * DS_HC_FN_COLS;
    std::memcpy(flat.data() + off, sc->data, DS_HC_SCALE_LEN * sizeof(float));
    off += DS_HC_SCALE_LEN;
    std::memcpy(flat.data() + off, bs->data, DS_HC_FN_ROWS * sizeof(float));
    off += DS_HC_FN_ROWS;
    const auto *nm_bf16 = reinterpret_cast<const uint16_t *>(nm->data);
    for (uint32_t i = 0u; i < DS_WIDTH; ++i) {
        flat[off + i] = DsSafetensors::bf16_to_f32(nm_bf16[i]);
    }

    stripe_bytes_replicated(reinterpret_cast<const uint8_t *>(flat.data()),
                            flat.size() * sizeof(float), out);
    return true;
}

bool ds_pack_router_4chip(const DsSafetensors &st, uint32_t layer_idx,
                          DsStriped4Chip &out_gate, std::vector<float> &out_bias,
                          std::string *err) {
    const bool is_main = (layer_idx < DS_NUM_LAYERS);
    const std::string p = is_main ? ("layers." + std::to_string(layer_idx) + ".")
                                  : ("mtp." + std::to_string(layer_idx - DS_NUM_LAYERS) + ".");
    const DsTensorView *gate = st.find(p + "ffn.gate.weight");
    const DsTensorView *bias = st.find(p + "ffn.gate.bias");
    if (!gate || !bias || gate->dtype != DsDtype::BF16 || bias->dtype != DsDtype::F32) {
        if (err) *err = "ds_pack_router_4chip: missing or invalid router tensors for " + p;
        return false;
    }

    const uint32_t n_exp = is_main ? DS_NUM_EXPERTS : DS_DSPARK_EXPERTS;
    out_bias.resize(n_exp);
    std::memcpy(out_bias.data(), bias->data, n_exp * sizeof(float));

    const size_t one_gate_bytes = size_t(n_exp) * DS_WIDTH * sizeof(uint16_t);
    if (is_main) {
        std::vector<uint8_t> combined(2u * one_gate_bytes, 0u);
        std::memcpy(combined.data(), gate->data, one_gate_bytes);
        if (layer_idx + 1u < DS_NUM_LAYERS) {
            const std::string np = "layers." + std::to_string(layer_idx + 1u) + ".ffn.gate.weight";
            const DsTensorView *next_gate = st.find(np);
            if (next_gate != nullptr && next_gate->nbytes == one_gate_bytes) {
                std::memcpy(combined.data() + one_gate_bytes, next_gate->data, one_gate_bytes);
            }
        }
        stripe_bytes_replicated(combined.data(), combined.size(), out_gate);
    } else {
        stripe_bytes_replicated(gate->data, one_gate_bytes, out_gate);
    }
    return true;
}

bool ds_pack_fp8_weight_4chip(const DsSafetensors &st, std::string_view weight_name,
                              std::string_view scale_name, DsShardMode mode,
                              DsStriped4Chip &out, std::string *err) {
    const DsTensorView *w = st.find(weight_name);
    const DsTensorView *sc = st.find(scale_name);
    if (!w || !sc || w->dtype != DsDtype::F8_E4M3 || sc->dtype != DsDtype::F8_E8M0 ||
        w->ndim != 2u || sc->ndim != 2u) {
        if (err) *err = "ds_pack_fp8_weight_4chip: missing or invalid FP8/E8M0 tensors for " + std::string(weight_name);
        return false;
    }

    const uint32_t rows = static_cast<uint32_t>(w->shape[0]);
    const uint32_t cols = static_cast<uint32_t>(w->shape[1]);
    const uint32_t s_rows = static_cast<uint32_t>(sc->shape[0]);
    const uint32_t s_cols = static_cast<uint32_t>(sc->shape[1]);

    if (mode == DsShardMode::Replicated) {
        std::vector<uint8_t> flat(w->nbytes + sc->nbytes);
        std::memcpy(flat.data(), w->data, w->nbytes);
        std::memcpy(flat.data() + w->nbytes, sc->data, sc->nbytes);
        stripe_bytes_replicated(flat.data(), flat.size(), out);
        return true;
    }

    if (mode == DsShardMode::ColParallel) {
        const uint32_t c_rows = rows / DS_NUM_CHIPS;
        const uint32_t cs_rows = s_rows / DS_NUM_CHIPS;
        const size_t cw_bytes = size_t(c_rows) * cols;
        const size_t cs_bytes = size_t(cs_rows) * s_cols;
        std::vector<uint8_t> flat(cw_bytes + cs_bytes);
        for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
            std::memcpy(flat.data(), w->data + size_t(chip) * cw_bytes, cw_bytes);
            std::memcpy(flat.data() + cw_bytes, sc->data + size_t(chip) * cs_bytes, cs_bytes);
            stripe_bytes_single_chip(flat.data(), flat.size(), out.banks[chip]);
        }
        return true;
    }

    // RowParallel: shard columns across 4 chips.
    const uint32_t c_cols = cols / DS_NUM_CHIPS;
    const uint32_t cs_cols = s_cols / DS_NUM_CHIPS;
    const size_t cw_bytes = size_t(rows) * c_cols;
    const size_t cs_bytes = size_t(s_rows) * cs_cols;
    std::vector<uint8_t> flat(cw_bytes + cs_bytes);
    for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
        for (uint32_t r = 0u; r < rows; ++r) {
            std::memcpy(flat.data() + size_t(r) * c_cols,
                        w->data + size_t(r) * cols + size_t(chip) * c_cols, c_cols);
        }
        uint8_t *sc_dst = flat.data() + cw_bytes;
        for (uint32_t sr = 0u; sr < s_rows; ++sr) {
            std::memcpy(sc_dst + size_t(sr) * cs_cols,
                        sc->data + size_t(sr) * s_cols + size_t(chip) * cs_cols, cs_cols);
        }
        stripe_bytes_single_chip(flat.data(), flat.size(), out.banks[chip]);
    }
    return true;
}

bool ds_pack_attn_meta(const DsSafetensors &st, std::string_view prefix,
                       std::vector<float> &out_meta, std::string *err) {
    const std::string p(prefix);
    const DsTensorView *qn = st.find(p + "attn.q_norm.weight");
    const DsTensorView *kvn = st.find(p + "attn.kv_norm.weight");
    const DsTensorView *sink = st.find(p + "attn.attn_sink");
    if (!qn || !kvn || !sink || qn->dtype != DsDtype::BF16 ||
        kvn->dtype != DsDtype::BF16 || sink->dtype != DsDtype::F32) {
        if (err) *err = "ds_pack_attn_meta: missing or invalid attn meta tensors for " + p;
        return false;
    }

    out_meta.resize(DS_Q_LORA_RANK + DS_HEAD_DIM + DS_NUM_ATTN_HEADS);
    const auto *qn_src = reinterpret_cast<const uint16_t *>(qn->data);
    for (uint32_t i = 0u; i < DS_Q_LORA_RANK; ++i) {
        out_meta[i] = DsSafetensors::bf16_to_f32(qn_src[i]);
    }
    const auto *kvn_src = reinterpret_cast<const uint16_t *>(kvn->data);
    for (uint32_t i = 0u; i < DS_HEAD_DIM; ++i) {
        out_meta[DS_Q_LORA_RANK + i] = DsSafetensors::bf16_to_f32(kvn_src[i]);
    }
    std::memcpy(out_meta.data() + DS_Q_LORA_RANK + DS_HEAD_DIM, sink->data, DS_NUM_ATTN_HEADS * sizeof(float));
    return true;
}

bool ds_pack_norm_fp32(const DsSafetensors &st, std::string_view name, uint32_t expected_len,
                       std::vector<float> &out_fp32, std::string *err) {
    const DsTensorView *t = st.find(name);
    if (!t || t->dtype != DsDtype::BF16 || t->numel() != expected_len) {
        if (err) *err = "ds_pack_norm_fp32: missing or invalid BF16 norm tensor " + std::string(name);
        return false;
    }
    out_fp32.resize(expected_len);
    const auto *src = reinterpret_cast<const uint16_t *>(t->data);
    for (uint32_t i = 0u; i < expected_len; ++i) {
        out_fp32[i] = DsSafetensors::bf16_to_f32(src[i]);
    }
    return true;
}

bool ds_pack_bfp8_strip_4chip(const DsSafetensors &st, std::string_view weight_name,
                              std::string_view scale_name, DsShardMode mode,
                              DsStriped4Chip &out, std::string *err) {
    std::vector<float> fp32;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    if (!ds_dequant_tensor_to_fp32(st, weight_name, scale_name, fp32, rows, cols, err)) {
        return false;
    }

    uint32_t chip_rows = rows;
    uint32_t chip_cols = cols;
    if (mode == DsShardMode::ColParallel) {
        if ((rows % DS_NUM_CHIPS) != 0u) {
            if (err) *err = "ds_pack_bfp8_strip_4chip: rows not divisible by 4 for ColParallel";
            return false;
        }
        chip_rows = rows / DS_NUM_CHIPS;
    } else if (mode == DsShardMode::RowParallel) {
        if ((cols % DS_NUM_CHIPS) != 0u) {
            if (err) *err = "ds_pack_bfp8_strip_4chip: cols not divisible by 4 for RowParallel";
            return false;
        }
        chip_cols = cols / DS_NUM_CHIPS;
    }
    if ((chip_rows % 16u) != 0u || (chip_cols % 64u) != 0u) {
        if (err) *err = "ds_pack_bfp8_strip_4chip: chip shape must be 16-row x 64-col aligned";
        return false;
    }

    const uint32_t n_strips = chip_rows / 16u;
    const size_t strip_b = size_t(chip_cols / 16u) * 272u;
    std::vector<float> rows16;
    if (mode == DsShardMode::RowParallel) {
        rows16.resize(size_t(16u) * chip_cols);
    }

    auto pack_one_chip = [&](uint32_t chip, uint32_t r_base, uint32_t c_base) {
        auto &banks = out.banks[chip];
        for (uint32_t ch = 0u; ch < DS_DRAM_CHANNELS; ++ch) {
            const size_t ch_strips = (n_strips > ch) ? ((n_strips - 1u - ch) / DS_DRAM_CHANNELS + 1u) : 0u;
            banks[ch].assign(ch_strips * strip_b, 0u);
        }
        for (uint32_t s = 0u; s < n_strips; ++s) {
            const float *src16 = nullptr;
            if (mode == DsShardMode::RowParallel) {
                for (uint32_t r = 0u; r < 16u; ++r) {
                    std::memcpy(rows16.data() + size_t(r) * chip_cols,
                                fp32.data() + size_t(r_base + s * 16u + r) * cols + c_base,
                                size_t(chip_cols) * sizeof(float));
                }
                src16 = rows16.data();
            } else {
                src16 = fp32.data() + size_t(r_base + s * 16u) * cols;
            }
            const uint32_t ch = s & 7u;
            const size_t off = size_t(s >> 3) * strip_b;
            nc::pack_bfp8_strip_chunked(src16, chip_cols, banks[ch].data() + off);
        }
    };

    if (mode == DsShardMode::Replicated) {
        pack_one_chip(0u, 0u, 0u);
        for (uint32_t c = 1u; c < DS_NUM_CHIPS; ++c) {
            out.banks[c] = out.banks[0];
        }
    } else {
        for (uint32_t c = 0u; c < DS_NUM_CHIPS; ++c) {
            const uint32_t r_base = (mode == DsShardMode::ColParallel) ? (c * chip_rows) : 0u;
            const uint32_t c_base = (mode == DsShardMode::RowParallel) ? (c * chip_cols) : 0u;
            pack_one_chip(c, r_base, c_base);
        }
    }
    return true;
}

bool ds_pack_bfp4_mse_strip_4chip(const DsSafetensors &st, std::string_view weight_name,
                                  std::string_view scale_name, DsShardMode mode,
                                  DsStriped4Chip &out, std::string *err) {
    const DsTensorView *w = st.find(weight_name);
    if (!w || w->ndim != 2u) {
        if (err) *err = "ds_pack_bfp4_mse_strip_4chip: missing 2D tensor " + std::string(weight_name);
        return false;
    }
    const uint32_t rows = uint32_t(w->shape[0]);
    const uint32_t cols = uint32_t(w->shape[1]);

    // Fast path for BF16 ColParallel (e.g., head.weight [129280, 5120]) — avoids 2.6 GiB FP32 temp!
    if (w->dtype == DsDtype::BF16 && mode == DsShardMode::ColParallel && (rows % DS_NUM_CHIPS) == 0u) {
        const uint32_t chip_rows = rows / DS_NUM_CHIPS;
        if ((chip_rows % 16u) != 0u || (cols % 64u) != 0u) {
            if (err) *err = "ds_pack_bfp4_mse_strip_4chip: shape not 16x64 aligned";
            return false;
        }
        const uint32_t n_strips = chip_rows / 16u;
        const size_t strip_b = size_t(cols / 16u) * 144u;
        const auto *src_bf16 = reinterpret_cast<const uint16_t *>(w->data);

        for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
            for (uint32_t ch = 0u; ch < DS_DRAM_CHANNELS; ++ch) {
                const uint32_t ch_strips = (n_strips + DS_DRAM_CHANNELS - 1u - ch) / DS_DRAM_CHANNELS;
                out.banks[chip][ch].assign(size_t(ch_strips) * strip_b, 0u);
            }
        }

        // Parallelize across 4 chips x 2 threads = 8 threads
        std::vector<std::thread> ts;
        ts.reserve(8u);
        for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
            for (uint32_t half = 0u; half < 2u; ++half) {
                ts.emplace_back([&, chip, half]() {
                    std::vector<float> rows16(size_t(16u) * cols);
                    const uint32_t s0 = (half == 0u) ? 0u : (n_strips / 2u);
                    const uint32_t s1 = (half == 0u) ? (n_strips / 2u) : n_strips;
                    for (uint32_t s = s0; s < s1; ++s) {
                        const uint32_t r0 = chip * chip_rows + s * 16u;
                        for (uint32_t r = 0u; r < 16u; ++r) {
                            const uint16_t *sr = src_bf16 + size_t(r0 + r) * cols;
                            float *dr = rows16.data() + size_t(r) * cols;
                            for (uint32_t c = 0u; c < cols; ++c) {
                                dr[c] = DsSafetensors::bf16_to_f32(sr[c]);
                            }
                        }
                        const uint32_t ch = s & 7u;
                        const size_t dst_off = size_t(s >> 3) * strip_b;
                        nc::pack_bfp4_strip_chunked(rows16.data(), cols, out.banks[chip][ch].data() + dst_off);
                    }
                });
            }
        }
        for (auto &t : ts) t.join();
        return true;
    }

    // Generic path via FP32 dequant, parallelized across 8 threads (disjoint strip ranges per bank).
    std::vector<float> fp32;
    uint32_t r_chk = 0u, c_chk = 0u;
    if (!ds_dequant_tensor_to_fp32(st, weight_name, scale_name, fp32, r_chk, c_chk, err)) {
        return false;
    }
    if ((mode == DsShardMode::ColParallel && (rows % DS_NUM_CHIPS) != 0u) ||
        (mode == DsShardMode::RowParallel && (cols % DS_NUM_CHIPS) != 0u)) {
        if (err) *err = "ds_pack_bfp4_mse_strip_4chip: tensor not divisible by 4 chips";
        return false;
    }
    const uint32_t chip_rows = (mode == DsShardMode::ColParallel) ? (rows / DS_NUM_CHIPS) : rows;
    const uint32_t chip_cols = (mode == DsShardMode::RowParallel) ? (cols / DS_NUM_CHIPS) : cols;
    if ((chip_rows % 16u) != 0u || (chip_cols % 64u) != 0u) {
        if (err) *err = "ds_pack_bfp4_mse_strip_4chip: chip shape must be 16x64 aligned";
        return false;
    }
    const uint32_t n_strips = chip_rows / 16u;
    const size_t strip_b = size_t(chip_cols / 16u) * 144u;

    const uint32_t pack_chips = (mode == DsShardMode::Replicated) ? 1u : DS_NUM_CHIPS;
    for (uint32_t chip = 0u; chip < pack_chips; ++chip) {
        for (uint32_t ch = 0u; ch < DS_DRAM_CHANNELS; ++ch) {
            const uint32_t ch_strips = (n_strips + DS_DRAM_CHANNELS - 1u - ch) / DS_DRAM_CHANNELS;
            out.banks[chip][ch].assign(size_t(ch_strips) * strip_b, 0u);
        }
    }

    auto pack_strip_range = [&](uint32_t chip, uint32_t s0, uint32_t s1) {
        std::vector<float> rows16;
        if (mode == DsShardMode::RowParallel) rows16.resize(size_t(16u) * chip_cols);
        for (uint32_t s = s0; s < s1; ++s) {
            const uint32_t r0 = (mode == DsShardMode::ColParallel) ? (chip * chip_rows + s * 16u) : (s * 16u);
            const float *src_ptr = nullptr;
            if (mode == DsShardMode::RowParallel) {
                for (uint32_t r = 0u; r < 16u; ++r) {
                    std::memcpy(rows16.data() + size_t(r) * chip_cols,
                                fp32.data() + size_t(r0 + r) * cols + size_t(chip) * chip_cols,
                                size_t(chip_cols) * sizeof(float));
                }
                src_ptr = rows16.data();
            } else {
                src_ptr = fp32.data() + size_t(r0) * cols;
            }
            const uint32_t ch = s & 7u;
            const size_t dst_off = size_t(s >> 3) * strip_b;
            nc::pack_bfp4_strip_chunked(src_ptr, chip_cols, out.banks[chip][ch].data() + dst_off);
        }
    };

    const uint32_t threads_per_chip = (mode == DsShardMode::Replicated) ? 8u : 2u;
    std::vector<std::thread> ts;
    ts.reserve(size_t(pack_chips) * threads_per_chip);
    for (uint32_t chip = 0u; chip < pack_chips; ++chip) {
        for (uint32_t ti = 0u; ti < threads_per_chip; ++ti) {
            const uint32_t s0 = (n_strips * ti) / threads_per_chip;
            const uint32_t s1 = (n_strips * (ti + 1u)) / threads_per_chip;
            if (s0 < s1) {
                ts.emplace_back([&, chip, s0, s1]() { pack_strip_range(chip, s0, s1); });
            }
        }
    }
    for (auto &t : ts) t.join();

    if (mode == DsShardMode::Replicated) {
        for (uint32_t chip = 1u; chip < DS_NUM_CHIPS; ++chip) {
            out.banks[chip] = out.banks[0];
        }
    }
    return true;
}

bool ds_pack_hc_and_norm_decode_4chip(const DsSafetensors &st, std::string_view prefix,
                                      std::string_view hc_kind, std::string_view norm_name,
                                      DsStriped4Chip &out, std::string *err) {
    const std::string p(prefix);
    const std::string hk(hc_kind);
    const DsTensorView *fn = st.find(p + hk + "_fn");
    const DsTensorView *sc = st.find(p + hk + "_scale");
    const DsTensorView *bs = st.find(p + hk + "_base");
    const DsTensorView *nm = st.find(norm_name);
    if (!fn || !sc || !bs || !nm) {
        if (err) *err = "ds_pack_hc_and_norm_decode_4chip: missing tensor under " + p + hk;
        return false;
    }
    if (fn->dtype != DsDtype::F32 || sc->dtype != DsDtype::F32 ||
        bs->dtype != DsDtype::F32 || nm->dtype != DsDtype::BF16) {
        if (err) *err = "ds_pack_hc_and_norm_decode_4chip: unexpected dtype under " + p + hk;
        return false;
    }

    constexpr size_t kRowBytes = size_t(DS_HC_FN_COLS) * sizeof(float); // 81,920 B
    constexpr size_t kFnChBytes = 3u * kRowBytes;                       // 245,760 B
    constexpr size_t kNormPerCh = (DS_WIDTH / DS_DRAM_CHANNELS) * sizeof(float); // 2,560 B

    std::array<std::vector<uint8_t>, DS_DRAM_CHANNELS> ch_bufs;
    for (uint32_t ch = 0u; ch < DS_DRAM_CHANNELS; ++ch) {
        const size_t sz = kFnChBytes + kNormPerCh + ((ch == 0u) ? 128u : 0u);
        ch_bufs[ch].assign(sz, 0u);
    }

    // Stage-11B: Pack fn[24, 20480] FP32 -> exact BF16 SrcA (wfmt=2, transpose=1, 512 B/tile)
    // in 40 tasks: s in 0..1 (16-row strip, rows 24..31 zero-padded), p in 0..19 (64 K-tiles = 1,024 cols).
    // Task id = s * 20 + p -> ch = task & 7, offset = (task >> 3) * 32,768 B (5 * 32 KiB = 163,840 B/ch <= kFnChBytes).
    constexpr uint32_t kFnStrips = 2u;
    constexpr uint32_t kFnParts = 20u;
    constexpr uint32_t kPartKTiles = 64u;
    constexpr size_t kTaskBytes = size_t(kPartKTiles) * 512u; // 32,768 B
    const auto *fn_f32 = reinterpret_cast<const float *>(fn->data);
    auto f32_to_bf16_rne = [](float v) noexcept -> uint16_t {
        uint32_t u = 0u;
        std::memcpy(&u, &v, sizeof(u));
        u += 0x7FFFu + ((u >> 16u) & 1u);
        return static_cast<uint16_t>(u >> 16u);
    };
    for (uint32_t s = 0u; s < kFnStrips; ++s) {
        for (uint32_t part = 0u; part < kFnParts; ++part) {
            const uint32_t task = s * kFnParts + part;
            const uint32_t ch = task & 7u;
            const size_t off = size_t(task >> 3) * kTaskBytes;
            auto *dst = reinterpret_cast<uint16_t *>(ch_bufs[ch].data() + off);
            const uint32_t k_base = part * (kPartKTiles * 16u);
            for (uint32_t kt = 0u; kt < kPartKTiles; ++kt) {
                const uint32_t d0 = k_base + (kt << 4);
                for (uint32_t nn = 0u; nn < 16u; ++nn) {
                    const uint32_t gr = (s << 4) + nn;
                    uint16_t *row_d = dst + (size_t(kt) * 16u + nn) * 16u;
                    if (gr < DS_HC_FN_ROWS) {
                        const float *src_row = fn_f32 + size_t(gr) * DS_HC_FN_COLS + d0;
                        for (uint32_t kk = 0u; kk < 16u; ++kk) {
                            row_d[kk] = f32_to_bf16_rne(src_row[kk]);
                        }
                    } else {
                        std::memset(row_d, 0, 16u * sizeof(uint16_t));
                    }
                }
            }
        }
    }

    // norm[5120] BF16 -> FP32, 640 floats (2,560 B) per channel at offset kFnChBytes
    const auto *nm_bf16 = reinterpret_cast<const uint16_t *>(nm->data);
    for (uint32_t ch = 0u; ch < DS_DRAM_CHANNELS; ++ch) {
        auto *dst = reinterpret_cast<float *>(ch_bufs[ch].data() + kFnChBytes);
        for (uint32_t i = 0u; i < DS_WIDTH / DS_DRAM_CHANNELS; ++i) {
            dst[i] = DsSafetensors::bf16_to_f32(nm_bf16[ch * (DS_WIDTH / DS_DRAM_CHANNELS) + i]);
        }
    }

    // scale[3] + base[24] FP32 on channel 0 at offset kFnChBytes + kNormPerCh
    auto *meta = reinterpret_cast<float *>(ch_bufs[0].data() + kFnChBytes + kNormPerCh);
    std::memcpy(meta, sc->data, DS_HC_SCALE_LEN * sizeof(float));
    std::memcpy(meta + DS_HC_SCALE_LEN, bs->data, DS_HC_FN_ROWS * sizeof(float));

    for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
        out.banks[chip] = ch_bufs;
    }
    return true;
}

} // namespace ds
