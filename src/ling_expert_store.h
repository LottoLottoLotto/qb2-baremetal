// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Zero-Swap Hybrid GDDR6 + Host DDR5 Page-Cache Expert Store for Ling-3.3-flash.
// Pins hot K-BFP4 + row_alpha experts (~24 GiB/chip = ~11,500 experts) directly in GDDR6
// and calls posix_fadvise(POSIX_FADV_DONTNEED) on GDDR6-pinned byte ranges so the remaining
// cold experts (~189 GiB) stay resident in 249.3 GiB host DDR5 page cache with zero swap.
#pragma once

#include "ling_config.h"
#include "tt_qb2_session.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ling {

struct LingExpertStoreConfig {
    std::string experts_bin_path;
    uint32_t num_chips = 4u;
    uint32_t num_moe_layers = LING_NUM_MOE_LAYERS;    // 68 for full Ling-3.3-flash
    uint32_t experts_per_layer = LING_NUM_EXPERTS;    // 512 for main, 128 for DSpark
    uint32_t dram_pool_base = 0u;                     // Start of expert GDDR6 pool per chip
    uint32_t pinned_slots = 0u;                       // Hot experts pinned permanently in GDDR6
    uint32_t lru_slots = 64u;                         // Dynamic GDDR6 LRU staging ring for cold misses
    bool exp_bfp8 = false;                            // false = Hardware K-BFP4+row_alpha (default)
    bool prewarm_lru = false;                         // Pre-populate LRU ring at init() + update exp_table
};

struct LingExpertStoreStats {
    uint64_t hits = 0u;
    uint64_t misses = 0u;
    double upload_ms = 0.0;
    uint32_t pinned_count = 0u;
    uint32_t lru_capacity = 0u;
};

class LingExpertStore {
public:
    LingExpertStore() = default;
    ~LingExpertStore();
    LingExpertStore(const LingExpertStore &) = delete;
    LingExpertStore &operator=(const LingExpertStore &) = delete;

    // Per-channel DRAM byte stride of one expert slot on a chip (ch0 holds scales after w2).
    static uint32_t expert_slot_ch_stride(bool exp_bfp8 = false) noexcept;

    // Initialize store, open experts_bin_path, pin `pinned_slots` experts into GDDR6 across all chips,
    // and populate per-layer [experts_per_layer] exp_table DRAM addresses.
    bool init(TtQb2Session &sess, const LingExpertStoreConfig &cfg,
              const std::vector<uint32_t> &layer_exp_table_dram_addrs, std::string *err = nullptr);

    // Resolve `picks[0..num_picks-1]` for MoE layer index `moe_idx` (0..num_moe_layers-1).
    // Uploads any cold misses into the GDDR6 LRU staging ring across all chips in parallel,
    // updates live GDDR6 exp_table entries, writes resolved addresses into `out_slots`, and returns miss count.
    uint32_t resolve_and_fetch(TtQb2Session &sess, uint32_t moe_idx, const uint16_t *picks, uint32_t num_picks,
                               uint32_t *out_slots);

    // Query current GDDR6 slot address for (moe_idx, expert_id), or 0 if not currently resident.
    uint32_t lookup_slot(uint32_t moe_idx, uint32_t expert_id) const noexcept;

    const LingExpertStoreStats &stats() const noexcept { return stats_; }
    void reset_stats() noexcept {
        stats_.hits = 0u;
        stats_.misses = 0u;
        stats_.upload_ms = 0.0;
    }

private:
    struct UploadJob {
        uint32_t global_eid = 0u;
        uint32_t dram_addr = 0u;
    };

    void start_pool(bool is_silicon);
    void shutdown_pool();
    void upload_batch(TtQb2Session &sess, const UploadJob *jobs, size_t n_jobs, bool drop_host_cache);

    LingExpertStoreConfig cfg_{};
    int fd_ = -1;
    uint32_t slot_ch_stride_ = 0u;
    uint32_t lru_dram_base_ = 0u;
    uint32_t total_experts_ = 0u;
    std::vector<uint32_t> layer_exp_table_dram_addrs_;

    // Static pinned table: pinned_addr_[global_eid] = non-zero GDDR6 slot_dram_addr if pinned
    std::vector<uint32_t> pinned_addr_;

    // Dynamic LRU staging ring: maps global_eid -> {slot_index, list iterator}
    struct LruEntry {
        uint32_t global_eid = 0xFFFFFFFFu;
        uint32_t slot_idx = 0u;
        uint32_t dram_addr = 0u;
    };
    std::list<LruEntry> lru_list_;
    std::unordered_map<uint32_t, std::list<LruEntry>::iterator> lru_map_;
    LingExpertStoreStats stats_{};

    // Single-chip reusable staging buffers (zero per-miss heap allocs or per-expert memsets)
    std::vector<uint8_t> raw1_;
    std::vector<uint8_t> ch_buf1_03_;
    std::vector<uint8_t> ch_buf1_47_;

    // Persistent multi-chip worker pool (zero per-miss thread spawns or heap allocs)
    std::vector<std::thread> workers_;
    std::mutex pool_mu_;
    std::condition_variable pool_cv_;
    std::condition_variable pool_done_cv_;
    bool pool_stop_ = false;
    bool pool_work_steal_ = false;
    uint64_t pool_gen_ = 0u;
    uint32_t pool_done_ = 0u;
    std::atomic<size_t> pool_next_item_{0u};
    TtQb2Session *pool_sess_ = nullptr;
    const UploadJob *pool_jobs_ = nullptr;
    size_t pool_njobs_ = 0u;
    std::string pool_err_;
};

} // namespace ling
