// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ling_expert_store.h"
#include "ling_fw_common.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace ling {

namespace {

constexpr uint32_t kExpD = LING_FW_DIM;
constexpr uint32_t kExpMH = LING_FW_MOE_HIDDEN_CHIP;
constexpr uint32_t kExpW13Strips = kExpMH >> 4u;          // 20
constexpr uint32_t kExpW13StripB = kExpD * 9u;            // 36,864 B
constexpr uint32_t kExpW13ChB = 3u * kExpW13StripB;       // 110,592 B
constexpr uint32_t kExpW2Strips = kExpD >> 4u;            // 256
constexpr uint32_t kExpW2StripB = kExpMH * 9u;            // 2,880 B
constexpr uint32_t kExpW2ChB = 32u * kExpW2StripB;        // 92,160 B
constexpr uint32_t kExpScB = (kExpMH * 2u + kExpD) * 4u;  // 18,944 B
constexpr uint32_t kExpChTotal = 2u * kExpW13ChB + kExpW2ChB; // 313,344 B

bool pread_exact(int fd, uint64_t off, void *dst, size_t nbytes, std::string *err) {
    auto *p = static_cast<uint8_t *>(dst);
    size_t got = 0u;
    while (got < nbytes) {
        const ssize_t r = ::pread(fd, p + got, nbytes - got, static_cast<off_t>(off + got));
        if (r <= 0) {
            if (err) *err = std::string("pread failed: ") + std::strerror(errno);
            return false;
        }
        got += size_t(r);
    }
    return true;
}

uint32_t align64(uint32_t v) noexcept { return (v + 63u) & ~63u; }

uint64_t read_host_mem_available_bytes() {
    std::ifstream ifs("/proc/meminfo");
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            unsigned long long kib = 0ULL;
            if (std::sscanf(line.c_str(), "MemAvailable: %llu kB", &kib) == 1) {
                return uint64_t(kib) * 1024ULL;
            }
        }
    }
    return 0ULL;
}

// Striped per-channel layout for one K-BFP4 expert on one chip (matches ling_moe_brisc.h!):
//   w1_off = 0, w3_off = w13_ch_b, w2_off = 2 * w13_ch_b, scales_off (ch0) = 2 * w13_ch_b + w2_ch_b.
// Uses pre-zeroed ch_buf_03 (ch 0..3) and ch_buf_47 (ch 4..7) so zero per-expert memset is needed!
void stage_kbfp4_expert_chip(TtQb2Session &sess, size_t chip, uint32_t slot_dram_addr, const uint8_t *chip_raw,
                             std::vector<uint8_t> &ch_buf_03, std::vector<uint8_t> &ch_buf_47) {
    const uint8_t *w1_src = chip_raw;
    const uint8_t *w3_src = w1_src + LING_EXP_W13_CHIP_B;
    const uint8_t *w2_src = w3_src + LING_EXP_W13_CHIP_B;
    const uint8_t *ag_src = w2_src + LING_EXP_W2_CHIP_B;
    const uint8_t *au_src = ag_src + kExpMH * 4u;
    const uint8_t *ad_src = au_src + kExpMH * 4u;

    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        uint8_t *dst = (ch < 4u) ? ch_buf_03.data() : ch_buf_47.data();
        for (uint32_t s = ch; s < kExpW13Strips; s += 8u) {
            const size_t dst_off = size_t(s >> 3u) * kExpW13StripB;
            std::memcpy(dst + dst_off, w1_src + size_t(s) * kExpW13StripB, kExpW13StripB);
            std::memcpy(dst + kExpW13ChB + dst_off, w3_src + size_t(s) * kExpW13StripB, kExpW13StripB);
        }
        for (uint32_t s = ch; s < kExpW2Strips; s += 8u) {
            const size_t dst_off = 2u * kExpW13ChB + size_t(s >> 3u) * kExpW2StripB;
            std::memcpy(dst + dst_off, w2_src + size_t(s) * kExpW2StripB, kExpW2StripB);
        }
        size_t wr_bytes = kExpChTotal;
        if (ch == 0u) {
            uint8_t *sc = dst + kExpChTotal;
            std::memcpy(sc, ag_src, kExpMH * 4u);
            std::memcpy(sc + kExpMH * 4u, au_src, kExpMH * 4u);
            std::memcpy(sc + kExpMH * 8u, ad_src, kExpD * 4u);
            wr_bytes = kExpChTotal + kExpScB;
        }
        sess.write_dram(chip, ch, slot_dram_addr, dst, wr_bytes);
    }
}

} // namespace

LingExpertStore::~LingExpertStore() {
    shutdown_pool();
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

void LingExpertStore::start_pool(bool is_silicon) {
    shutdown_pool();
    if (cfg_.num_chips <= 1u) {
        raw1_.resize(LING_EXP_COMPACT_CHIP_B);
        ch_buf1_03_.assign(kExpChTotal + kExpScB, 0u);
        ch_buf1_47_.assign(kExpChTotal, 0u);
        return;
    }
    pool_stop_ = false;
    pool_work_steal_ = is_silicon;
    pool_gen_ = 0u;
    pool_done_ = 0u;
    const uint32_t n_thr =
        is_silicon ? std::min<uint32_t>(8u, std::max<uint32_t>(cfg_.num_chips, std::thread::hardware_concurrency()))
                   : cfg_.num_chips;
    workers_.reserve(n_thr);
    for (uint32_t tid = 0u; tid < n_thr; ++tid) {
        workers_.emplace_back([this, tid]() {
            std::vector<uint8_t> chip_raw(LING_EXP_COMPACT_CHIP_B);
            std::vector<uint8_t> ch_buf_03(kExpChTotal + kExpScB, 0u);
            std::vector<uint8_t> ch_buf_47(kExpChTotal, 0u);
            uint64_t seen_gen = 0u;
            for (;;) {
                const UploadJob *jobs = nullptr;
                size_t njobs = 0u;
                TtQb2Session *sess = nullptr;
                {
                    std::unique_lock<std::mutex> lk(pool_mu_);
                    pool_cv_.wait(lk, [&]() { return pool_stop_ || pool_gen_ != seen_gen; });
                    if (pool_stop_) return;
                    seen_gen = pool_gen_;
                    jobs = pool_jobs_;
                    njobs = pool_njobs_;
                    sess = pool_sess_;
                }
                std::string local_err;
                if (pool_work_steal_) {
                    const size_t total_items = njobs * cfg_.num_chips;
                    for (;;) {
                        const size_t item = pool_next_item_.fetch_add(1u, std::memory_order_relaxed);
                        if (item >= total_items) break;
                        const size_t j = item / cfg_.num_chips;
                        const size_t r = item % cfg_.num_chips;
                        const uint64_t off = uint64_t(jobs[j].global_eid) * LING_EXP_COMPACT_4CHIP_B +
                                             uint64_t(r) * LING_EXP_COMPACT_CHIP_B;
                        if (!pread_exact(fd_, off, chip_raw.data(), chip_raw.size(), &local_err)) break;
                        try {
                            stage_kbfp4_expert_chip(*sess, r, jobs[j].dram_addr, chip_raw.data(), ch_buf_03, ch_buf_47);
                        } catch (const std::exception &ex) {
                            local_err = ex.what();
                            break;
                        }
                    }
                } else {
                    const size_t r = tid;
                    for (size_t j = 0u; j < njobs; ++j) {
                        const uint64_t off = uint64_t(jobs[j].global_eid) * LING_EXP_COMPACT_4CHIP_B +
                                             uint64_t(r) * LING_EXP_COMPACT_CHIP_B;
                        if (!pread_exact(fd_, off, chip_raw.data(), chip_raw.size(), &local_err)) break;
                        try {
                            stage_kbfp4_expert_chip(*sess, r, jobs[j].dram_addr, chip_raw.data(), ch_buf_03, ch_buf_47);
                        } catch (const std::exception &ex) {
                            local_err = ex.what();
                            break;
                        }
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(pool_mu_);
                    if (!local_err.empty() && pool_err_.empty()) pool_err_ = std::move(local_err);
                    ++pool_done_;
                    if (pool_done_ == workers_.size()) pool_done_cv_.notify_one();
                }
            }
        });
    }
}

void LingExpertStore::shutdown_pool() {
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            pool_stop_ = true;
        }
        pool_cv_.notify_all();
        for (auto &t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }
    pool_stop_ = false;
}

void LingExpertStore::upload_batch(TtQb2Session &sess, const UploadJob *jobs, size_t n_jobs, bool drop_host_cache) {
    if (n_jobs == 0u) return;
    if (cfg_.num_chips == 1u) {
        std::string err;
        for (size_t j = 0u; j < n_jobs; ++j) {
            const uint64_t off = uint64_t(jobs[j].global_eid) * LING_EXP_COMPACT_4CHIP_B;
            if (!pread_exact(fd_, off, raw1_.data(), raw1_.size(), &err)) {
                throw std::runtime_error("LingExpertStore: " + err);
            }
            stage_kbfp4_expert_chip(sess, 0u, jobs[j].dram_addr, raw1_.data(), ch_buf1_03_, ch_buf1_47_);
            if (drop_host_cache) {
                (void)::posix_fadvise(fd_, static_cast<off_t>(off), static_cast<off_t>(LING_EXP_COMPACT_4CHIP_B),
                                      POSIX_FADV_DONTNEED);
            }
        }
        return;
    }

    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        pool_sess_ = &sess;
        pool_jobs_ = jobs;
        pool_njobs_ = n_jobs;
        pool_done_ = 0u;
        pool_next_item_.store(0u, std::memory_order_relaxed);
        pool_err_.clear();
        ++pool_gen_;
    }
    pool_cv_.notify_all();
    {
        std::unique_lock<std::mutex> lk(pool_mu_);
        pool_done_cv_.wait(lk, [&]() { return pool_done_ == workers_.size(); });
        if (!pool_err_.empty()) throw std::runtime_error("LingExpertStore: " + pool_err_);
    }
    // Only drop permanently GDDR6-pinned experts from host DDR5 page cache; keep unpinned experts hot in DDR5 RAM!
    if (drop_host_cache) {
        for (size_t j = 0u; j < n_jobs; ++j) {
            const off_t off = static_cast<off_t>(uint64_t(jobs[j].global_eid) * LING_EXP_COMPACT_4CHIP_B);
            (void)::posix_fadvise(fd_, off, static_cast<off_t>(LING_EXP_COMPACT_4CHIP_B), POSIX_FADV_DONTNEED);
        }
    }
}

uint32_t LingExpertStore::expert_slot_ch_stride(bool exp_bfp8) noexcept {
    const uint32_t tile_b = exp_bfp8 ? 272u : 144u;
    const uint32_t w13_ch_b = 3u * LING_FW_DIM_TILES * tile_b;
    const uint32_t w2_ch_b = 32u * LING_FW_MOE_TILES_CHIP * tile_b;
    const uint32_t sc_b = exp_bfp8 ? 0u : ((LING_FW_MOE_HIDDEN_CHIP * 2u + LING_FW_DIM) * 4u);
    return align64(2u * w13_ch_b + w2_ch_b + sc_b); // 332,288 B (~324.5 KiB/ch -> ~2.53 MiB/slot/chip across 8 ch)
}

bool LingExpertStore::init(TtQb2Session &sess, const LingExpertStoreConfig &cfg,
                           const std::vector<uint32_t> &layer_exp_table_dram_addrs, std::string *err) {
    shutdown_pool();
    cfg_ = cfg;
    slot_ch_stride_ = expert_slot_ch_stride(cfg_.exp_bfp8);
    total_experts_ = cfg_.num_moe_layers * cfg_.experts_per_layer;
    layer_exp_table_dram_addrs_ = layer_exp_table_dram_addrs;
    if (layer_exp_table_dram_addrs_.size() != cfg_.num_moe_layers) {
        if (err) *err = "LingExpertStore::init: layer_exp_table_dram_addrs size mismatch";
        return false;
    }

    if (fd_ >= 0) ::close(fd_);
    fd_ = ::open(cfg_.experts_bin_path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        if (err) *err = "LingExpertStore::init: cannot open " + cfg_.experts_bin_path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    const uint64_t file_bytes = (::fstat(fd_, &st) == 0 && st.st_size > 0) ? uint64_t(st.st_size) : 0u;
    start_pool(sess.is_silicon());

    pinned_addr_.assign(total_experts_, 0u);
    const uint32_t n_pin = std::min(cfg_.pinned_slots, total_experts_);
    // Distribute pinned slots evenly across all MoE layers
    const uint32_t per_layer = (cfg_.num_moe_layers > 0u) ? (n_pin / cfg_.num_moe_layers) : 0u;
    uint32_t rem = (cfg_.num_moe_layers > 0u) ? (n_pin % cfg_.num_moe_layers) : 0u;
    std::vector<uint32_t> layer_next_e(cfg_.num_moe_layers, 0u);
    std::vector<UploadJob> pending;
    pending.reserve(256u);
    uint32_t cur_slot = 0u;
    for (uint32_t m = 0u; m < cfg_.num_moe_layers; ++m) {
        const uint32_t take = std::min(cfg_.experts_per_layer, per_layer + (rem > 0u ? 1u : 0u));
        if (rem > 0u) --rem;
        layer_next_e[m] = take;
        for (uint32_t e = 0u; e < take; ++e) {
            const uint32_t geid = m * cfg_.experts_per_layer + e;
            const uint32_t addr = cfg_.dram_pool_base + cur_slot * slot_ch_stride_;
            pinned_addr_[geid] = addr;
            pending.push_back(UploadJob{geid, addr});
            ++cur_slot;
            if (pending.size() >= 256u) {
                upload_batch(sess, pending.data(), pending.size(), true);
                pending.clear();
            }
        }
    }
    if (!pending.empty()) {
        upload_batch(sess, pending.data(), pending.size(), true);
        pending.clear();
    }

    lru_dram_base_ = cfg_.dram_pool_base + cur_slot * slot_ch_stride_;
    lru_list_.clear();
    lru_map_.clear();
    for (uint32_t i = 0u; i < cfg_.lru_slots; ++i) {
        lru_list_.push_back(LruEntry{0xFFFFFFFFu, i, lru_dram_base_ + i * slot_ch_stride_});
    }

    // Optional LRU pre-warming: evenly populate adaptive LRU slots from unpinned experts across all MoE layers
    if (cfg_.prewarm_lru && cfg_.lru_slots > 0u && cfg_.num_moe_layers > 0u) {
        const uint32_t lru_per_layer = cfg_.lru_slots / cfg_.num_moe_layers;
        uint32_t lru_rem = cfg_.lru_slots % cfg_.num_moe_layers;
        auto it = lru_list_.begin();
        for (uint32_t m = 0u; m < cfg_.num_moe_layers && it != lru_list_.end(); ++m) {
            const uint32_t start_e = layer_next_e[m];
            const uint32_t avail_e = (cfg_.experts_per_layer > start_e) ? (cfg_.experts_per_layer - start_e) : 0u;
            const uint32_t take = std::min(avail_e, lru_per_layer + (lru_rem > 0u ? 1u : 0u));
            if (lru_rem > 0u) --lru_rem;
            for (uint32_t k = 0u; k < take && it != lru_list_.end(); ++k) {
                const uint32_t geid = m * cfg_.experts_per_layer + start_e + k;
                const uint64_t end_off = uint64_t(geid + 1u) * LING_EXP_COMPACT_4CHIP_B;
                if (end_off > file_bytes) break;
                it->global_eid = geid;
                lru_map_[geid] = it;
                pending.push_back(UploadJob{geid, it->dram_addr});
                ++it;
                if (pending.size() >= 256u) {
                    upload_batch(sess, pending.data(), pending.size(), false);
                    pending.clear();
                }
            }
        }
        if (!pending.empty()) {
            upload_batch(sess, pending.data(), pending.size(), false);
            pending.clear();
        }
    }

    // Safe Parallel 8-Thread DDR5 Page-Cache Warmup for unpinned experts on silicon:
    // Only executes when unpinned_bytes + 32 GiB <= MemAvailable (guarantees pswpout_delta == 0!).
    if (sess.is_silicon() && file_bytes > 0u) {
        std::vector<uint32_t> unpinned;
        unpinned.reserve(total_experts_);
        for (uint32_t geid = 0u; geid < total_experts_; ++geid) {
            if (pinned_addr_[geid] != 0u) continue;
            if (lru_map_.find(geid) != lru_map_.end()) continue;
            if (uint64_t(geid + 1u) * LING_EXP_COMPACT_4CHIP_B > file_bytes) continue;
            unpinned.push_back(geid);
        }
        const uint64_t unpinned_bytes = uint64_t(unpinned.size()) * LING_EXP_COMPACT_4CHIP_B;
        const uint64_t avail_bytes = read_host_mem_available_bytes();
        constexpr uint64_t kRamHeadroom = 32ULL << 30; // Keep >= 32 GiB free RAM at all times!
        if (!unpinned.empty() && avail_bytes > kRamHeadroom && unpinned_bytes <= (avail_bytes - kRamHeadroom)) {
            const uint32_t n_thr = std::min<uint32_t>(8u, std::max<uint32_t>(1u, uint32_t(unpinned.size())));
            std::atomic<size_t> next_idx{0u};
            std::vector<std::thread> warmers;
            warmers.reserve(n_thr);
            for (uint32_t ti = 0u; ti < n_thr; ++ti) {
                warmers.emplace_back([&]() {
                    std::vector<uint8_t> tmp(LING_EXP_COMPACT_4CHIP_B);
                    for (;;) {
                        const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                        if (idx >= unpinned.size()) break;
                        const uint64_t off = uint64_t(unpinned[idx]) * LING_EXP_COMPACT_4CHIP_B;
                        std::string dummy_err;
                        (void)pread_exact(fd_, off, tmp.data(), tmp.size(), &dummy_err);
                    }
                });
            }
            for (auto &t : warmers) t.join();
        }
    }
    (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);

    // Upload per-layer exp_table[experts_per_layer] (pinned + any pre-warmed LRU slots) to ch0 on every chip
    for (uint32_t m = 0u; m < cfg_.num_moe_layers; ++m) {
        std::vector<uint32_t> tbl(cfg_.experts_per_layer, 0u);
        for (uint32_t e = 0u; e < cfg_.experts_per_layer; ++e) {
            tbl[e] = lookup_slot(m, e);
        }
        for (size_t r = 0u; r < cfg_.num_chips; ++r) {
            sess.write_dram(r, 0u, layer_exp_table_dram_addrs_[m], tbl.data(), tbl.size() * 4u);
        }
    }

    stats_ = LingExpertStoreStats{};
    stats_.pinned_count = cur_slot;
    stats_.lru_capacity = cfg_.lru_slots;
    return true;
}

uint32_t LingExpertStore::lookup_slot(uint32_t moe_idx, uint32_t expert_id) const noexcept {
    const uint32_t geid = moe_idx * cfg_.experts_per_layer + expert_id;
    if (geid >= total_experts_) return 0u;
    if (pinned_addr_[geid] != 0u) return pinned_addr_[geid];
    auto it = lru_map_.find(geid);
    return (it != lru_map_.end()) ? it->second->dram_addr : 0u;
}

uint32_t LingExpertStore::resolve_and_fetch(TtQb2Session &sess, uint32_t moe_idx, const uint16_t *picks,
                                            uint32_t num_picks, uint32_t *out_slots) {
    constexpr uint32_t kMaxPicks = LING_PREFILL_SUPER_M * LING_FW_TOP_K; // 256
    if (num_picks > kMaxPicks) {
        throw std::runtime_error("LingExpertStore::resolve_and_fetch: num_picks exceeds 256");
    }
    // First pass: mark all hits (touch LRU to prevent evicting any expert in the same batch!)
    uint32_t miss_indices[kMaxPicks];
    uint32_t n_miss = 0u;
    for (uint32_t k = 0u; k < num_picks; ++k) {
        const uint32_t geid = moe_idx * cfg_.experts_per_layer + uint32_t(picks[k]);
        if (geid < total_experts_ && pinned_addr_[geid] != 0u) {
            out_slots[k] = pinned_addr_[geid];
            ++stats_.hits;
            continue;
        }
        auto it = lru_map_.find(geid);
        if (it != lru_map_.end()) {
            lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
            out_slots[k] = it->second->dram_addr;
            ++stats_.hits;
            continue;
        }
        out_slots[k] = 0u;
        miss_indices[n_miss++] = k;
    }

    if (n_miss == 0u) return 0u;
    const auto t0 = std::chrono::steady_clock::now();
    UploadJob jobs[kMaxPicks];
    uint32_t evicted_geids[kMaxPicks];
    for (uint32_t m = 0u; m < n_miss; ++m) {
        const uint32_t k = miss_indices[m];
        const uint32_t geid = moe_idx * cfg_.experts_per_layer + uint32_t(picks[k]);
        if (lru_list_.empty()) {
            throw std::runtime_error("LingExpertStore: lru_slots == 0 on cold expert miss");
        }
        auto victim = std::prev(lru_list_.end());
        evicted_geids[m] = victim->global_eid;
        if (victim->global_eid != 0xFFFFFFFFu) {
            lru_map_.erase(victim->global_eid);
        }
        victim->global_eid = geid;
        lru_list_.splice(lru_list_.begin(), lru_list_, victim);
        lru_map_[geid] = lru_list_.begin();
        jobs[m] = UploadJob{geid, victim->dram_addr};
        out_slots[k] = victim->dram_addr;
        ++stats_.misses;
    }

    upload_batch(sess, jobs, n_miss, false);

    // Live GDDR6 exp_table synchronization so future hits on LRU-cached experts run 100% on-device!
    const uint32_t zero = 0u;
    for (uint32_t m = 0u; m < n_miss; ++m) {
        const uint32_t old_g = evicted_geids[m];
        if (old_g != 0xFFFFFFFFu && lru_map_.find(old_g) == lru_map_.end()) {
            const uint32_t old_m = old_g / cfg_.experts_per_layer;
            const uint32_t old_e = old_g % cfg_.experts_per_layer;
            const uint32_t tbl_off = layer_exp_table_dram_addrs_[old_m] + old_e * 4u;
            for (size_t r = 0u; r < cfg_.num_chips; ++r) {
                sess.write_dram(r, 0u, tbl_off, &zero, 4u);
            }
        }
    }
    uint32_t last_tbl_off = 0u;
    for (uint32_t m = 0u; m < n_miss; ++m) {
        const uint32_t k = miss_indices[m];
        const uint32_t tbl_off = layer_exp_table_dram_addrs_[moe_idx] + uint32_t(picks[k]) * 4u;
        const uint32_t addr = jobs[m].dram_addr;
        last_tbl_off = tbl_off;
        for (size_t r = 0u; r < cfg_.num_chips; ++r) {
            sess.write_dram(r, 0u, tbl_off, &addr, 4u);
        }
    }
    // BAR4 WC -> BAR0 UC PCIe ordering readback fence: guarantee all posted expert + exp_table writes
    // have landed in GDDR6 before host issues BAR0 UC LING_OP_MOE_EXEC doorbell!
    if (sess.is_silicon()) {
        for (size_t r = 0u; r < cfg_.num_chips; ++r) {
            uint32_t fence_u32 = 0u;
            sess.read_dram(r, 0u, last_tbl_off, &fence_u32, sizeof(fence_u32));
        }
    }

    stats_.upload_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return n_miss;
}

} // namespace ling
