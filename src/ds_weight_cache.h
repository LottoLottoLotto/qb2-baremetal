// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stage-14B: Persistent NVMe 4-Chip Pre-Packed Weight Cache.
// Records the exact (chip, ch, dram_offset, bytes) pre-packed GDDR6 weight writes on cold boot
// into per-chip sequential files (`chip0.bin`..`chip3.bin`) plus an atomically committed
// `manifest.bin`, and replays them in parallel across 4 chip threads on warm boot (~6x faster).
#pragma once

#include "ds_config.h"
#include "ds_expert_store.h"
#include "ds_fw_common.h"
#include "ds_model_loader.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ds {

// Bump whenever on-device weight packing format changes (includes Stage-11B wfmt=2 hc_fn &
// Stage-7A2 9,216 B BFP4_b expert pages).
inline constexpr uint32_t DS_WEIGHT_CACHE_FORMAT_VERSION = 1u;
inline constexpr uint64_t DS_WEIGHT_CACHE_MAGIC = 0x4453574356313030ull; // "DSWCV100"
inline constexpr const char *DS_DEFAULT_WEIGHT_CACHE_DIR = "/home/ttuser/.cache/ds-regen/v1";

// Returns the default weight cache directory (honoring DS_WEIGHT_CACHE_DIR; empty string if disabled).
std::string ds_default_weight_cache_dir();

struct DsWeightCacheKey {
    uint32_t format_version = DS_WEIGHT_CACHE_FORMAT_VERSION;
    std::string checkpoint_dir;
    std::string experts_bin_path;
    std::string expert_use_path;
    uint32_t num_chips = DS_NUM_CHIPS;
    uint32_t expert_pool_num_slots = 0u;
    uint32_t fixed_count = 0u;
    uint32_t dynamic_slots = 0u;
    bool hybrid_nf2 = false; // Stage-25: only folded into hash() when true (keeps lossless hash unchanged!)
    bool lossy_bfp4_dense = false; // Stage-32: only folded into hash() when true (keeps lossless hash unchanged!)

    uint64_t hash() const noexcept;
    std::string hex_key() const;
};

struct DsWeightCachePlanFields {
    uint32_t scratch_dram_addr = 0u;
    uint32_t expert_pool_dram_addr = 0u;
    uint32_t expert_pool_num_slots = 0u;
    uint32_t expert_slot_stride = 0u;
    uint32_t expert_table_dram_addr = 0u;
    uint32_t final_norm_dram_addr = 0u;
    uint32_t lm_head_dram_addr = 0u;
    uint32_t draft_lm_head_dram_addr = 0u;
    uint32_t embed_in_dram_addr = 0u;
    uint32_t logits_out_dram_addr = 0u;
    uint32_t dspark_main_proj_dram_addr = 0u;
    uint32_t dspark_markov_dram_addr = 0u;
    uint32_t dspark_expert_pool_dram_addr = 0u;
    uint32_t dspark_hidden_ring_dram_addr = 0u;

    static DsWeightCachePlanFields from_plan(const DsDramPlan &plan) noexcept;
    bool matches_plan(const DsDramPlan &plan) const noexcept;
};

struct DsWeightCacheRec {
    uint32_t ch = 0u;
    uint32_t bytes = 0u;
    uint64_t dram_offset = 0u;
    uint64_t file_offset = 0u;
};

struct DsWeightCacheManifestHeader {
    uint64_t magic = DS_WEIGHT_CACHE_MAGIC;
    uint32_t version = DS_WEIGHT_CACHE_FORMAT_VERSION;
    uint32_t num_chips = 0u;
    uint64_t key_hash = 0u;
    uint32_t num_layer_descs = DS_TOTAL_LAYERS;
    uint32_t num_hot_experts = 0u;
    uint64_t num_records[DS_NUM_CHIPS]{};
    uint64_t chip_file_bytes[DS_NUM_CHIPS]{};
    DsWeightCachePlanFields plan_fields{};
};

// Lock-free per-chip writer that records write_dram() calls into chip{0..N-1}.bin.tmp and
// atomically commits manifest.bin on finalize().
class DsWeightCacheWriter {
  public:
    DsWeightCacheWriter();
    ~DsWeightCacheWriter();
    DsWeightCacheWriter(const DsWeightCacheWriter &) = delete;
    DsWeightCacheWriter &operator=(const DsWeightCacheWriter &) = delete;

    bool open(const std::string &cache_root, const DsWeightCacheKey &key, std::string *err = nullptr);

    // Thread-safe across distinct chips r in [0 .. num_chips-1] (zero cross-chip locks).
    void record(size_t chip, uint32_t ch, uint64_t dram_offset, const void *data, size_t bytes);

    // Flushes + fsyncs all chip files, atomically renames chip{r}.bin.tmp -> chip{r}.bin,
    // writes + fsyncs manifest.bin.tmp, and atomically renames manifest.bin.tmp -> manifest.bin.
    bool finalize(const std::array<DsLayerDesc, DS_TOTAL_LAYERS> &descs, const DsDramPlan &plan,
                  const std::vector<DsCachedExpertSlot> &hot_experts, std::string *err = nullptr);

    // Closes fds and deletes any uncommitted .tmp files.
    void abort() noexcept;

    bool is_open() const noexcept { return open_; }
    const std::string &entry_dir() const noexcept { return entry_dir_; }
    uint64_t total_bytes_written() const noexcept;

  private:
    struct ChipStream {
        int fd = -1;
        std::string tmp_path;
        std::string final_path;
        std::vector<uint8_t> buf;
        size_t buf_used = 0u;
        uint64_t file_offset = 0u;
        std::vector<DsWeightCacheRec> records;
        bool io_error = false;
        std::string io_err_msg;
    };

    bool flush_chip(ChipStream &cs);

    bool open_ = false;
    bool finalized_ = false;
    uint32_t num_chips_ = 0u;
    uint64_t key_hash_ = 0u;
    std::string entry_dir_;
    std::array<ChipStream, DS_NUM_CHIPS> chips_{};
};

// Validating reader that replays chip{0..N-1}.bin in parallel across chip threads using 16 MiB
// sequential read buffers.
class DsWeightCacheReader {
  public:
    DsWeightCacheReader() = default;
    ~DsWeightCacheReader() = default;
    DsWeightCacheReader(const DsWeightCacheReader &) = delete;
    DsWeightCacheReader &operator=(const DsWeightCacheReader &) = delete;

    // Validates manifest.bin (magic, version, key hash, optional DsDramPlan + DsLayerDesc match)
    // and checks that all chip{r}.bin files exist with exact expected byte sizes.
    bool open_and_validate(const std::string &cache_root, const DsWeightCacheKey &key,
                           const DsDramPlan *expected_plan = nullptr, std::string *err = nullptr);

    using WriteCallback =
        std::function<void(size_t chip, uint32_t ch, uint64_t dram_offset, const void *data, size_t bytes)>;
    using FenceCallback = std::function<void(size_t chip, uint32_t ch, uint64_t dram_offset)>;

    // Streams all chip{r}.bin files (in parallel across chips when `parallel == true`) into `write_cb`.
    bool replay_chips(bool parallel, const WriteCallback &write_cb, const FenceCallback &fence_cb = nullptr,
                      std::string *err = nullptr) const;

    template <typename SessionT>
    bool replay_to_session(SessionT &session, bool parallel, std::string *err = nullptr) const {
        auto write_cb = [&session](size_t chip, uint32_t ch, uint64_t dram_offset, const void *data, size_t bytes) {
            session.write_dram(chip, ch, dram_offset, data, bytes);
        };
        FenceCallback fence_cb;
        if constexpr (requires(uint32_t &v) { session.read_dram(size_t(0), uint32_t(0), uint64_t(0), &v, sizeof(v)); }) {
            fence_cb = [&session](size_t chip, uint32_t ch, uint64_t dram_offset) {
                uint32_t fence_u32 = 0u;
                session.read_dram(chip, ch, dram_offset, &fence_u32, sizeof(fence_u32));
            };
        }
        return replay_chips(parallel, write_cb, fence_cb, err);
    }

    bool is_valid() const noexcept { return valid_; }
    const std::string &entry_dir() const noexcept { return entry_dir_; }
    const DsWeightCacheManifestHeader &header() const noexcept { return header_; }
    const std::array<DsLayerDesc, DS_TOTAL_LAYERS> &layer_descs() const noexcept { return layer_descs_; }
    const DsWeightCachePlanFields &plan_fields() const noexcept { return header_.plan_fields; }
    const std::vector<DsCachedExpertSlot> &hot_experts() const noexcept { return hot_experts_; }
    uint64_t total_bytes() const noexcept;

  private:
    bool valid_ = false;
    std::string entry_dir_;
    DsWeightCacheManifestHeader header_{};
    std::array<DsLayerDesc, DS_TOTAL_LAYERS> layer_descs_{};
    std::vector<DsCachedExpertSlot> hot_experts_;
    std::array<std::vector<DsWeightCacheRec>, DS_NUM_CHIPS> records_{};
};

} // namespace ds
