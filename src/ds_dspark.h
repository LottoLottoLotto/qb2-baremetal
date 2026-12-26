// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stage-5A DSpark Drafter: 4-chip weight packer/uploader (3 MTP layers + 384 permanently resident
// MXFP4 experts + Markov head + along-K MSE-optimal BFP4_b Draft LM Head) and CPU FP32 reference.
#pragma once

#include "ds_config.h"
#include "ds_expert_store.h"
#include "ds_fw_common.h"
#include "ds_model_loader.h"
#include "ds_safetensors.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace ds {

struct DsDsparkDraftOut {
    std::array<uint32_t, DS_DSPARK_BLOCK_SIZE> tokens{};
    std::array<float, DS_DSPARK_BLOCK_SIZE> confidences{};
};

// Packs a 2D safetensors weight into 4-chip 8-channel striped along-K MSE-optimal BFP4_STRIP
// (16-row strips, 128-tile chunked, 9 B/col = 46,080 B/strip for K=5120, ZERO SFPU unpack on Tensix).
bool ds_pack_bfp4_mse_strip_4chip(const DsSafetensors &st, std::string_view weight_name,
                                  std::string_view scale_name, DsShardMode mode,
                                  DsStriped4Chip &out, std::string *err = nullptr);

// Packs a column slice [col_start, col_start + slice_cols) of a 2D safetensors weight into
// 4-chip 8-channel striped BFP8_STRIP (used to split mtp.0.main_proj [5120, 15360] into 3 x [5120, 5120]).
bool ds_pack_bfp8_strip_col_slice_4chip(const DsSafetensors &st, std::string_view weight_name,
                                        std::string_view scale_name, uint32_t col_start, uint32_t slice_cols,
                                        DsStriped4Chip &out, std::string *err = nullptr);

// Packs mtp.2.markov_head.embed [129280, 256] BF16 replicated across 4 chips, row-striped across 8 DRAM banks
// (row tid -> ch = tid & 7, offset = (tid >> 3) * 512 B).
bool ds_pack_markov_embed_4chip(const DsSafetensors &st, DsStriped4Chip &out, std::string *err = nullptr);

// Packs DSpark ch0 metadata block: mtp.2.norm FP32[5120] + confidence_head FP32[5376] + embed[NOISE] BF16[5120].
bool ds_pack_dspark_meta_ch0(const DsSafetensors &st, std::vector<uint8_t> &out_bytes, std::string *err = nullptr);

// Uploads a main-model hidden state triple (h37, h38, h39: each [5120] BF16) into DSpark's 160-row hidden ring
// at slot (pos % 160) on all 4 chips (ch = slot & 7, offset = (slot >> 3) * 30720).
template <typename SessionT>
inline void ds_upload_dspark_hidden_row(SessionT &session, const DsDramPlan &plan, uint32_t pos,
                                        const uint16_t *h37_bf16, const uint16_t *h38_bf16,
                                        const uint16_t *h39_bf16) {
    std::vector<uint8_t> row(3u * DS_WIDTH * sizeof(uint16_t));
    std::memcpy(row.data() + 0u * DS_WIDTH * 2u, h37_bf16, DS_WIDTH * 2u);
    std::memcpy(row.data() + 1u * DS_WIDTH * 2u, h38_bf16, DS_WIDTH * 2u);
    std::memcpy(row.data() + 2u * DS_WIDTH * 2u, h39_bf16, DS_WIDTH * 2u);
    const uint32_t slot = pos % DS_SWA_RING;
    const uint32_t ch = slot & 7u;
    const uint32_t addr = plan.dspark_hidden_ring_dram_addr + (slot >> 3) * uint32_t(row.size());
    const bool parallel = ds_session_parallel_dram_safe(session);
    ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
        session.write_dram(chip, ch, addr, row.data(), row.size());
    });
}

// Loads, packs, and uploads ALL DSpark drafter weights onto all 4 chips:
//   - mtp.{0,1,2}: Sinkhorn hc_attn/hc_ffn + norms, MLA wq_a/wkv/wq_b/wo_a/wo_b + attn_meta,
//     router gate/bias (128 experts), shared experts w1/w3/w2.
//   - mtp.0.main_proj (3 x [5120, 5120] BFP8_STRIP) + mtp.0.main_norm.
//   - mtp.2.markov_head (head + embed) + mtp.2.norm + confidence_head + embed[NOISE].
//   - Along-K MSE-optimal BFP4_b Draft LM Head ([32320, 5120]/chip).
//   - All 3 x 128 = 384 DSpark MXFP4 routed experts permanently resident in dspark_expert_pool_dram_addr!
template <typename SessionT>
inline bool ds_load_dspark_weights_4chip(SessionT &session, const DsSafetensors &st, const DsDramPlan &plan,
                                         bool load_draft_lm_head = true, uint32_t pack_threads = 8u,
                                         std::string *err = nullptr) {
    if (plan.dspark_main_proj_dram_addr == 0u || plan.dspark_markov_dram_addr == 0u ||
        plan.dspark_expert_pool_dram_addr == 0u || plan.draft_lm_head_dram_addr == 0u) {
        if (err) *err = "ds_load_dspark_weights_4chip: DsDramPlan was built with include_dspark=false";
        return false;
    }

    // 1. 3 DSpark layers (mtp.0..2 -> plan.layers[40..42])
    for (uint32_t m = 0u; m < DS_DSPARK_LAYERS; ++m) {
        const DsLayerDesc &desc = plan.layers[DS_NUM_LAYERS + m];
        const std::string prefix = "mtp." + std::to_string(m) + ".";

        // Shared experts (BFP8_STRIP)
        {
            DsStriped4Chip w1, w3, w2;
            if (!ds_pack_bfp8_strip_4chip(st, prefix + "ffn.shared_experts.w1.weight",
                                          prefix + "ffn.shared_experts.w1.scale",
                                          DsShardMode::ColParallel, w1, err) ||
                !ds_pack_bfp8_strip_4chip(st, prefix + "ffn.shared_experts.w3.weight",
                                          prefix + "ffn.shared_experts.w3.scale",
                                          DsShardMode::ColParallel, w3, err) ||
                !ds_pack_bfp8_strip_4chip(st, prefix + "ffn.shared_experts.w2.weight",
                                          prefix + "ffn.shared_experts.w2.scale",
                                          DsShardMode::RowParallel, w2, err)) {
                return false;
            }
            ds_upload_striped_4chip(session, desc.shared_w1_addr, w1.banks);
            ds_upload_striped_4chip(session, desc.shared_w3_addr, w3.banks);
            ds_upload_striped_4chip(session, desc.shared_w2_addr, w2.banks);
        }

        // Sinkhorn hc_attn / hc_ffn + RMSNorm (row-striped FP32)
        {
            DsStriped4Chip hc_attn, hc_ffn;
            if (!ds_pack_hc_and_norm_decode_4chip(st, prefix, "hc_attn", prefix + "attn_norm.weight", hc_attn, err) ||
                !ds_pack_hc_and_norm_decode_4chip(st, prefix, "hc_ffn", prefix + "ffn_norm.weight", hc_ffn, err)) {
                return false;
            }
            ds_upload_striped_4chip(session, desc.hc_attn_addr, hc_attn.banks);
            ds_upload_striped_4chip(session, desc.hc_ffn_addr, hc_ffn.banks);
        }

        // Router gate ([128, 5120] BFP8_STRIP replicated) + bias ([128] FP32 ch0)
        {
            DsStriped4Chip rtr_gate;
            if (!ds_pack_bfp8_strip_4chip(st, prefix + "ffn.gate.weight", "",
                                          DsShardMode::Replicated, rtr_gate, err)) {
                return false;
            }
            const DsTensorView *bias = st.find(prefix + "ffn.gate.bias");
            if (!bias || bias->dtype != DsDtype::F32 || bias->numel() != DS_DSPARK_EXPERTS) {
                if (err) *err = "ds_load_dspark_weights_4chip: missing or invalid router bias for " + prefix;
                return false;
            }
            ds_upload_striped_4chip(session, desc.router_gate_addr, rtr_gate.banks);
            ds_upload_replicated_ch0_4chip(session, desc.router_bias_addr, bias->data, bias->nbytes);
        }

        // MLA Attention projections (BFP8_STRIP) + attn_meta (FP32 ch0)
        {
            DsStriped4Chip wq_a, wkv, wq_b, wo_a, wo_b;
            std::vector<float> meta;
            if (!ds_pack_bfp8_strip_4chip(st, prefix + "attn.wq_a.weight", prefix + "attn.wq_a.scale",
                                          DsShardMode::Replicated, wq_a, err) ||
                !ds_pack_bfp8_strip_4chip(st, prefix + "attn.wkv.weight", prefix + "attn.wkv.scale",
                                          DsShardMode::Replicated, wkv, err) ||
                !ds_pack_bfp8_strip_4chip(st, prefix + "attn.wq_b.weight", prefix + "attn.wq_b.scale",
                                          DsShardMode::ColParallel, wq_b, err) ||
                !ds_pack_bfp8_strip_4chip(st, prefix + "attn.wo_a.weight", prefix + "attn.wo_a.scale",
                                          DsShardMode::ColParallel, wo_a, err) ||
                !ds_pack_bfp8_strip_4chip(st, prefix + "attn.wo_b.weight", prefix + "attn.wo_b.scale",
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
    }

    // 2. mtp.0.main_proj (3 x [5120, 5120] BFP8_STRIP) + mtp.0.main_norm (FP32[5120] ch0)
    {
        for (uint32_t part = 0u; part < 3u; ++part) {
            DsStriped4Chip mp;
            if (!ds_pack_bfp8_strip_col_slice_4chip(st, "mtp.0.main_proj.weight", "mtp.0.main_proj.scale",
                                                    part * DS_WIDTH, DS_WIDTH, mp, err)) {
                return false;
            }
            ds_upload_striped_4chip(session, plan.dspark_main_proj_dram_addr + part * DS_DSPARK_MAIN_PROJ_PART_CH,
                                    mp.banks);
        }
        std::vector<float> main_norm;
        if (!ds_pack_norm_fp32(st, "mtp.0.main_norm.weight", DS_WIDTH, main_norm, err)) {
            return false;
        }
        ds_upload_replicated_ch0_4chip(session, plan.dspark_main_proj_dram_addr + 3u * DS_DSPARK_MAIN_PROJ_PART_CH,
                                       main_norm.data(), main_norm.size() * sizeof(float));
    }

    // 3. mtp.2.markov_head (head BFP8_STRIP + embed BF16 row-striped) + ch0 meta (norm + conf + noise)
    {
        DsStriped4Chip mhead, membed;
        std::vector<uint8_t> meta_ch0;
        if (!ds_pack_bfp8_strip_4chip(st, "mtp.2.markov_head.head.weight", "",
                                      DsShardMode::ColParallel, mhead, err) ||
            !ds_pack_markov_embed_4chip(st, membed, err) ||
            !ds_pack_dspark_meta_ch0(st, meta_ch0, err)) {
            return false;
        }
        ds_upload_striped_4chip(session, plan.dspark_markov_dram_addr, mhead.banks);
        ds_upload_striped_4chip(session, plan.dspark_markov_dram_addr + DS_DSPARK_MARKOV_HEAD_CH, membed.banks);
        ds_upload_replicated_ch0_4chip(session, plan.dspark_markov_dram_addr + DS_DSPARK_META_OFF,
                                       meta_ch0.data(), meta_ch0.size());
    }

    // 4. Along-K MSE-optimal BFP4_b Draft LM Head ([32320, 5120]/chip ColParallel)
    if (load_draft_lm_head) {
        DsStriped4Chip draft_head;
        if (!ds_pack_bfp4_mse_strip_4chip(st, "head.weight", "", DsShardMode::ColParallel, draft_head, err)) {
            return false;
        }
        ds_upload_striped_4chip(session, plan.draft_lm_head_dram_addr, draft_head.banks);
    }

    // 5. All 3 x 128 = 384 DSpark MXFP4 routed experts (parallel CPU pack + 4-chip parallel upload)
    {
        const uint32_t total_exp = DS_DSPARK_LAYERS * DS_DSPARK_EXPERTS; // 384
        const uint32_t batch = std::max(1u, std::min(pack_threads, 16u));
        std::vector<std::vector<uint8_t>> batch_bufs(batch);
        for (uint32_t i = 0u; i < batch; ++i) {
            batch_bufs[i].resize(DS_EXPERT_BYTES);
        }

        for (uint32_t base = 0u; base < total_exp; base += batch) {
            const uint32_t count = std::min(batch, total_exp - base);
            std::vector<std::string> errs(count);
            std::vector<uint8_t> ok(count, 1u);
            std::vector<std::thread> workers;
            workers.reserve(count);
            for (uint32_t i = 0u; i < count; ++i) {
                workers.emplace_back([&, i]() {
                    const uint32_t idx = base + i;
                    const uint16_t m = uint16_t(idx / DS_DSPARK_EXPERTS);
                    const uint16_t e = uint16_t(idx % DS_DSPARK_EXPERTS);
                    uint8_t *ptrs[DS_NUM_CHIPS];
                    for (uint32_t c = 0u; c < DS_NUM_CHIPS; ++c) {
                        ptrs[c] = batch_bufs[i].data() + size_t(c) * DS_EXPERT_PIECE;
                    }
                    if (!ds_pack_expert_from_safetensors(st, m, e, ptrs, &errs[i], "mtp")) {
                        ok[i] = 0u;
                    }
                });
            }
            for (auto &t : workers) {
                t.join();
            }
            for (uint32_t i = 0u; i < count; ++i) {
                if (ok[i] == 0u) {
                    if (err) *err = errs[i];
                    return false;
                }
                const uint32_t idx = base + i;
                const uint64_t slot_addr =
                    uint64_t(plan.dspark_expert_pool_dram_addr) + uint64_t(idx) * uint64_t(plan.expert_slot_stride);
                const uint8_t *ptrs[DS_NUM_CHIPS];
                for (uint32_t c = 0u; c < DS_NUM_CHIPS; ++c) {
                    ptrs[c] = batch_bufs[i].data() + size_t(c) * DS_EXPERT_PIECE;
                }
                ds_upload_expert_to_slot(session, slot_addr, ptrs);
            }
        }
    }

    return true;
}

// Clean C++ CPU FP32 reference for DSpark (3 MTP layers + bidirectional SWA-128 attention +
// 3-expert MXFP4 SwiGLU + along-K MSE BFP4_b Draft LM Head + Markov head + confidence head).
class DsDsparkRef {
  public:
    bool init(const DsSafetensors &st, bool use_bfp4_head = true, std::string *err = nullptr);
    void reset();

    // Projects main-model layers 37, 38, 39 mean-of-4-streams [5120] BF16 into all 3 DSpark KV windows at `pos`.
    void remember(uint32_t pos, const uint16_t *h37_bf16, const uint16_t *h38_bf16, const uint16_t *h39_bf16);

    // Runs 1 DSpark draft step behind `last_tok` for positions [pos_base .. pos_base + 4].
    bool draft(uint32_t pos_base, uint32_t last_tok, DsDsparkDraftOut &out, std::string *err = nullptr);

  private:
    struct LayerWeights {
        std::vector<float> hc_attn_fn;    // [24, 20480]
        float hc_attn_scale[3]{};
        float hc_attn_base[24]{};
        std::vector<float> attn_norm;     // [5120]
        std::vector<float> hc_ffn_fn;     // [24, 20480]
        float hc_ffn_scale[3]{};
        float hc_ffn_base[24]{};
        std::vector<float> ffn_norm;      // [5120]

        std::vector<float> wq_a;          // [1280, 5120]
        std::vector<float> wkv;           // [512, 5120]
        std::vector<float> wq_b;          // [32768, 1280]
        std::vector<float> wo_a;          // [8192, 4096]
        std::vector<float> wo_b;          // [5120, 8192]
        std::vector<float> q_norm;        // [1280]
        std::vector<float> kv_norm;       // [512]
        float attn_sink[DS_NUM_ATTN_HEADS]{};

        std::vector<float> rtr_gate;      // [128, 5120]
        float rtr_bias[DS_DSPARK_EXPERTS]{};

        std::vector<float> sh_w1;         // [2304, 5120]
        std::vector<float> sh_w3;         // [2304, 5120]
        std::vector<float> sh_w2;         // [5120, 2304]

        // SWA-128 KV ring: [160, 512] BF16
        std::vector<uint16_t> window;
    };

    const DsSafetensors *st_ = nullptr;
    bool use_bfp4_head_ = true;
    std::array<LayerWeights, DS_DSPARK_LAYERS> layers_{};
    std::vector<float> main_proj_;        // [5120, 15360]
    std::vector<float> main_norm_;        // [5120]
    std::vector<float> final_norm_;       // [5120]
    std::vector<float> conf_w0_;          // [5120]
    std::vector<float> conf_w1_;          // [256]
    const uint16_t *embed_bf16_ = nullptr;        // [129280, 5120]
    const uint16_t *markov_embed_bf16_ = nullptr; // [129280, 256]
    const uint16_t *markov_head_bf16_ = nullptr;  // [129280, 256]
    const uint16_t *lm_head_bf16_ = nullptr;      // [129280, 5120]
};

} // namespace ds
