// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Near-lossless streaming FP8_E4M3 (block 128x128) & BF16 -> Blackhole QB2 packer for Ling-3.3-flash:
//   - Non-routed FP8 linear projections -> Hardware BFP8_b (8.50 bpw, 272 B/tile, PCC ~0.999975 vs FP8)
//   - Native BF16 / FP32 tensors        -> Unquantized BF16 / FP32 preserved bit-for-bit
//   - 34,816 routed experts (+ DSpark)  -> Row-calibrated MSE-optimal Hardware K-BFP4
//                                          (DataFormat::BFP4 144 B/tile + per-row FP32 alpha_r, 4.502 bpw,
//                                           PCC ~0.9944 vs FP8, 0.0 ms software unpack on Blackhole Unpack0)
#pragma once

#include "ds_safetensors.h"
#include "ling_config.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ling {

// Exact OCP FP8 E4M3FN -> FP32 lookup (0x7F and 0xFF decode to quiet NaN; all others exact).
float fp8_e4m3fn_to_f32(uint8_t code) noexcept;

// Dequantizes rows [r0 .. r0+rn) of a [rows, cols] F8_E4M3 matrix with [ceil(rows/128), ceil(cols/128)]
// FP32 weight_scale_inv into row-major FP32 `dst_f32[rn * cols]`.
void dequant_fp8_block128_rows(const uint8_t *w_fp8, const float *scale_inv, uint32_t rows, uint32_t cols,
                               uint32_t r0, uint32_t rn, float *dst_f32) noexcept;

// Packs 16 rows x `cols` (multiple of 16) FP32 into hardware 128-tile-chunked BFP8_b strip (`cols * 17 B`).
void pack_bfp8_strip(const float *rows16, uint32_t cols, uint8_t *dst_strip) noexcept;

// Packs 16 rows x `cols` (multiple of 16) FP32 into row-calibrated MSE-optimal hardware K-BFP4 strip
// (`cols * 9 B`, matching nc::pack_bfp4_strip_chunked bit layout) + per-row FP32 post-scale `alpha_out[16]`.
// `num_phases` controls fractional power-of-2 phase search per row (default 4 -> 19.45 dB SNR).
void pack_kbfp4_strip_row_alpha(const float *rows16, uint32_t cols, uint8_t *dst_strip, float alpha_out[16],
                                uint32_t num_phases = 4u) noexcept;

// Unpacks one row `row_in_strip` (0..15) of a hardware K-BFP4 strip multiplied by `alpha` for verification/CPU offload.
void unpack_kbfp4_strip_row(const uint8_t *strip, uint32_t cols, uint32_t row_in_strip, float alpha,
                            float *dst_f32) noexcept;

// Unpacks one row `row_in_strip` (0..15) of a hardware BFP8_b strip for verification.
void unpack_bfp8_strip_row(const uint8_t *strip, uint32_t cols, uint32_t row_in_strip, float *dst_f32) noexcept;

// Packs one complete Ling-3.3-flash routed expert (gate_proj [1280,4096], up_proj [1280,4096], down_proj [4096,1280])
// into 4 contiguous TP=4 per-chip blocks of `LING_EXP_COMPACT_CHIP_B` (total `LING_EXP_COMPACT_4CHIP_B` = 8,923,136 B):
//   For each chip c in 0..3:
//     [0 .. 737,280)         : gate_proj [320, 4096] K-BFP4 strips (20 strips x 36,864 B)
//     [737,280 .. 1,474,560) : up_proj   [320, 4096] K-BFP4 strips (20 strips x 36,864 B)
//     [1,474,560 .. 2,211,840): down_proj [4096, 320] K-BFP4 strips (256 strips x 2,880 B)
//     [2,211,840 .. 2,230,784): FP32 alpha_gate[320] | alpha_up[320] | alpha_down[4096]
// Supports both FP8_E4M3 (+ block-128 scale_inv) and BF16 inputs.
bool pack_routed_expert_4chip(const ds::DsTensorView &gate_w, const ds::DsTensorView *gate_s,
                              const ds::DsTensorView &up_w, const ds::DsTensorView *up_s,
                              const ds::DsTensorView &down_w, const ds::DsTensorView *down_s,
                              uint8_t *dst_4chip, std::string *err = nullptr, uint32_t num_phases = 4u);

struct ShardPackStats {
    uint32_t experts_packed = 0u;
    uint32_t backbone_tensors = 0u;
    uint32_t vit_tensors = 0u;
    bool wrote_embed = false;
    uint64_t bytes_written = 0u;
    double elapsed_sec = 0.0;
};

// Packs every tensor inside a single open safetensors shard into `out_dir`:
//   - Routed experts -> pre-positioned pwrite into `<out_dir>/experts_kbfp4.bin`
//   - Word embeddings -> `<out_dir>/embed_bf16.bin`
//   - Backbone non-routed weights -> appended to `<out_dir>/backbone_4chip.bin` + `<out_dir>/backbone_index.tsv`
//   - Vision weights -> appended to `<out_dir>/vit_bf16.bin` + `<out_dir>/vit_index.tsv`
bool pack_ling_shard_file(const std::string &shard_path, const std::string &out_dir, uint32_t num_threads,
                          ShardPackStats *stats = nullptr, std::string *err = nullptr, uint32_t num_phases = 4u);

// Packs official `inclusionAI/Ling-3.3-flash-dspark/draft_model.safetensors` into
// `<out_dir>/dspark_4chip.bin` + `<out_dir>/dspark_index.tsv` + `<out_dir>/dspark_experts_kbfp4.bin`.
bool pack_ling_dspark_file(const std::string &draft_path, const std::string &out_dir, uint32_t num_threads,
                           ShardPackStats *stats = nullptr, std::string *err = nullptr, uint32_t num_phases = 4u);

} // namespace ling
