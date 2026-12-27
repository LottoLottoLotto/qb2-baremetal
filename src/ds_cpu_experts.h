// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stage-5E: Zero-Wait Zen-5 AVX-512 Direct-Safetensors MXFP4 CPU Expert Engine.
// Computes cold-miss routed experts directly from row-major mmapped safetensors
// (`layers.L.ffn.experts.E.w{1,3,2}.{weight,scale}`) using AVX-512 BF16 (`vdpbf16ps`)
// in parallel on host CPU while the 4 Blackhole chips execute shared + hot GDDR6 experts.
#pragma once

#include "ds_config.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ds {

class DsSafetensors;

constexpr uint32_t DS_CPU_MAX_ROWS = 2048u;

struct DsCpuExpertTask {
    uint16_t expert_id = 0u;
    float weights[DS_CPU_MAX_ROWS]{}; // per-row routing weights (0.0f => row inactive for this expert)
};

// Read-only view of one routed MXFP4 or K-NF2 expert's DDR5-pinned (or safetensors) weight & scale pointers.
struct DsCpuExpertRawPtrs {
    const uint8_t *w1_nib = nullptr;
    const uint8_t *w1_sc = nullptr;
    const uint8_t *w3_nib = nullptr;
    const uint8_t *w3_sc = nullptr;
    const uint8_t *w2_nib = nullptr;
    const uint8_t *w2_sc = nullptr;
    bool is_nf2 = false; // true => 2.5-bit K-NF2 (cols/4 weight bytes, cols/16 BFP4_b scale bytes)
};

// Stage-25: Exact integer MSE-optimal quantizer from row-major MXFP4 (4-bit E2M1 + UE8M0/32)
// to row-major 2.5-bit K-NF2 ({-4,-1,+1,+4} * 2^(E-129) per 16 inputs; E=0 for all-zero blocks).
void ds_quantize_mxfp4_matrix_to_nf2(const uint8_t *src_nib, const uint8_t *src_sc,
                                     uint32_t rows, uint32_t cols,
                                     uint8_t *dst_q2, uint8_t *dst_sc) noexcept;

class DsCpuExperts {
  public:
    DsCpuExperts();
    ~DsCpuExperts();
    DsCpuExperts(const DsCpuExperts &) = delete;
    DsCpuExperts &operator=(const DsCpuExperts &) = delete;

    // Pre-indexes all 40 x 384 = 15,360 routed expert safetensors pointers and spawns
    // a persistent worker pool (0 => auto-select optimal thread count for Zen 5).
    bool init(const DsSafetensors &sf, uint32_t num_threads = 0u, std::string *err = nullptr);
    void shutdown() noexcept;

    // Copies up to `max_experts` cold experts (in `cold_order` = (layer, expert_id)) into a single
    // contiguous DDR5-pinned anonymous hugepage arena and repoints internal expert pointers to it,
    // eliminating NVMe page faults during inference.
    bool pin_cold_experts_in_ram(const std::vector<std::pair<uint16_t, uint16_t>> &cold_order,
                                 size_t max_experts, uint32_t copy_threads = 12u,
                                 std::string *err = nullptr);

    // Stage-25: Quantizes and pins up to `max_experts` cold experts in 2.5-bit K-NF2 format
    // (10.55 MiB/expert -> all 13,312 non-fixed experts fit in 137.1 GiB DDR5 with 1.8x faster AVX-512).
    bool pin_cold_experts_nf2_in_ram(const std::vector<std::pair<uint16_t, uint16_t>> &cold_order,
                                     size_t max_experts, uint32_t copy_threads = 12u,
                                     std::string *err = nullptr);

    bool is_ready() const noexcept;
    bool is_nf2_mode() const noexcept;
    uint32_t num_threads() const noexcept;
    size_t pinned_expert_count() const noexcept;
    size_t pinned_arena_bytes() const noexcept;
    bool is_expert_pinned(uint32_t layer, uint32_t expert_id) const noexcept;
    uint64_t dynamic_repin_count() const noexcept;

    // Stage-22A: Guarantees (layer, expert_id) is pinned in the DDR5 hugepage arena before GDDR6 eviction.
    // Fast path is O(1) when already pinned; slow path recycles a DDR5 arena slot whose current owner is
    // resident in GDDR6 (slot_table[ol][oe] != 0) and copies the victim from safetensors with MADV_DONTNEED.
    bool ensure_expert_pinned(uint16_t layer, uint16_t expert_id,
                              const uint32_t slot_table[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS]) noexcept;

    // Returns the internal (DDR5-pinned or mmapped) raw MXFP4 pointers for (layer, expert_id) with zero I/O.
    bool get_expert_raw_ptrs(uint32_t layer, uint32_t expert_id, DsCpuExpertRawPtrs &out) const noexcept;

    // Computes the sum of `num_tasks` cold-miss routed experts in `layer` for `m_rows` (1..8) rows:
    //   h = bf16(silu(min(x @ w1^T, 10)) * clamp(x @ w3^T, -10, 10) * weight)
    //   out_f32[r] = sum_{t: weights[r] != 0} (h @ w2^T)
    // `h_norm_bf16` is [m_rows, 5120] row-major BF16.
    // `out_f32` is [m_rows, 5120] row-major FP32 (overwritten with the cold-miss partial sum).
    void compute_layer(uint32_t layer, const uint16_t *h_norm_bf16, uint32_t m_rows,
                       const DsCpuExpertTask *tasks, uint32_t num_tasks, float *out_f32) const;

    // Chunk-parallel-only compute_layer path (for unit-testing FP32 parity against expert-parallel decode).
    void compute_layer_chunk_parallel(uint32_t layer, const uint16_t *h_norm_bf16, uint32_t m_rows,
                                      const DsCpuExpertTask *tasks, uint32_t num_tasks, float *out_f32) const;

    // Scalar FP32 reference implementation for one expert on one BF16 input row (for unit tests).
    bool compute_expert_ref_fp32(uint32_t layer, uint32_t expert_id, const uint16_t *x_bf16,
                                 float weight, float *out_f32) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ds
