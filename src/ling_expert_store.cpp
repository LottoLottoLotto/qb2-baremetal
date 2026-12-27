// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ling_expert_store.h"
#include "ling_fw_common.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace ling {

namespace {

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

// Striped per-channel layout for one K-BFP4 expert on one chip (matches ling_moe_brisc.h!):
//   w1_off = 0, w3_off = w13_ch_b, w2_off = 2 * w13_ch_b, scales_off (ch0) = 2 * w13_ch_b + w2_ch_b.
void stage_kbfp4_expert_chip(TtQb2Session &sess, size_t chip, uint32_t slot_dram_addr, const uint8_t *chip_raw) {
    constexpr uint32_t kD = LING_FW_DIM;
    constexpr uint32_t kMH = LING_FW_MOE_HIDDEN_CHIP;
    constexpr uint32_t kW13Strips = kMH >> 4u;             // 20
    constexpr uint32_t kW13StripB = kD * 9u;               // 36,864 B
    constexpr uint32_t kW13ChB = 3u * kW13StripB;          // 110,592 B
    constexpr uint32_t kW2Strips = kD >> 4u;               // 256
    constexpr uint32_t kW2StripB = kMH * 9u;               // 2,880 B
    constexpr uint32_t kW2ChB = 32u * kW2StripB;           // 92,160 B
    constexpr uint32_t kScB = (kMH * 2u + kD) * 4u;        // 18,944 B
    constexpr uint32_t kChTotal = 2u * kW13ChB + kW2ChB;   // 313,344 B

    const uint8_t *w1_src = chip_raw;
    const uint8_t *w3_src = w1_src + LING_EXP_W13_CHIP_B;
    const uint8_t *w2_src = w3_src + LING_EXP_W13_CHIP_B;
    const uint8_t *ag_src = w2_src + LING_EXP_W2_CHIP_B;
    const uint8_t *au_src = ag_src + kMH * 4u;
    const uint8_t *ad_src = au_src + kMH * 4u;

    std::vector<uint8_t> ch_buf(kChTotal + kScB, 0u);
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        std::memset(ch_buf.data(), 0, kChTotal);
        for (uint32_t s = ch; s < kW13Strips; s += 8u) {
            const size_t dst_off = size_t(s >> 3u) * kW13StripB;
            std::memcpy(ch_buf.data() + dst_off, w1_src + size_t(s) * kW13StripB, kW13StripB);
            std::memcpy(ch_buf.data() + kW13ChB + dst_off, w3_src + size_t(s) * kW13StripB, kW13StripB);
        }
        for (uint32_t s = ch; s < kW2Strips; s += 8u) {
            const size_t dst_off = 2u * kW13ChB + size_t(s >> 3u) * kW2StripB;
            std::memcpy(ch_buf.data() + dst_off, w2_src + size_t(s) * kW2StripB, kW2StripB);
        }
        size_t wr_bytes = kChTotal;
        if (ch == 0u) {
            uint8_t *sc = ch_buf.data() + kChTotal;
            std::memcpy(sc, ag_src, kMH * 4u);
            std::memcpy(sc + kMH * 4u, au_src, kMH * 4u);
            std::memcpy(sc + kMH * 8u, ad_src, kD * 4u);
            wr_bytes = kChTotal + kScB;
        }
        sess.write_dram(chip, ch, slot_dram_addr, ch_buf.data(), wr_bytes);
    }
}

} // namespace

LingExpertStore::~LingExpertStore() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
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
    cfg_ = cfg;
    slot_ch_stride_ = expert_slot_ch_stride(cfg_.exp_bfp8);
    total_experts_ = cfg_.num_moe_layers * cfg_.experts_per_layer;
    if (layer_exp_table_dram_addrs.size() != cfg_.num_moe_layers) {
        if (err) *err = "LingExpertStore::init: layer_exp_table_dram_addrs size mismatch";
        return false;
    }

    if (fd_ >= 0) ::close(fd_);
    fd_ = ::open(cfg_.experts_bin_path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        if (err) *err = "LingExpertStore::init: cannot open " + cfg_.experts_bin_path + ": " + std::strerror(errno);
        return false;
    }
    (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);

    pinned_addr_.assign(total_experts_, 0u);
    const uint32_t n_pin = std::min(cfg_.pinned_slots, total_experts_);
    // Distribute pinned slots evenly across all MoE layers (first `per_layer` experts of each layer,
    // plus remainder on earliest layers).
    const uint32_t per_layer = (cfg_.num_moe_layers > 0u) ? (n_pin / cfg_.num_moe_layers) : 0u;
    uint32_t rem = (cfg_.num_moe_layers > 0u) ? (n_pin % cfg_.num_moe_layers) : 0u;
    uint32_t cur_slot = 0u;
    for (uint32_t m = 0u; m < cfg_.num_moe_layers; ++m) {
        const uint32_t take = std::min(cfg_.experts_per_layer, per_layer + (rem > 0u ? 1u : 0u));
        if (rem > 0u) --rem;
        for (uint32_t e = 0u; e < take; ++e) {
            const uint32_t geid = m * cfg_.experts_per_layer + e;
            const uint32_t addr = cfg_.dram_pool_base + cur_slot * slot_ch_stride_;
            pinned_addr_[geid] = addr;
            upload_expert_to_slot(sess, geid, addr);
            // Zero-swap invariant: drop GDDR6-pinned expert bytes from host DDR5 page cache immediately!
            const off_t file_off = static_cast<off_t>(uint64_t(geid) * LING_EXP_COMPACT_4CHIP_B);
            (void)::posix_fadvise(fd_, file_off, static_cast<off_t>(LING_EXP_COMPACT_4CHIP_B), POSIX_FADV_DONTNEED);
            ++cur_slot;
        }
    }

    lru_dram_base_ = cfg_.dram_pool_base + cur_slot * slot_ch_stride_;
    lru_list_.clear();
    lru_map_.clear();
    for (uint32_t i = 0u; i < cfg_.lru_slots; ++i) {
        lru_list_.push_back(LruEntry{0xFFFFFFFFu, i, lru_dram_base_ + i * slot_ch_stride_});
    }

    // Upload per-layer exp_table[experts_per_layer] to ch0 on every chip
    for (uint32_t m = 0u; m < cfg_.num_moe_layers; ++m) {
        std::vector<uint32_t> tbl(cfg_.experts_per_layer, 0u);
        for (uint32_t e = 0u; e < cfg_.experts_per_layer; ++e) {
            tbl[e] = pinned_addr_[m * cfg_.experts_per_layer + e];
        }
        for (size_t r = 0u; r < cfg_.num_chips; ++r) {
            sess.write_dram(r, 0u, layer_exp_table_dram_addrs[m], tbl.data(), tbl.size() * 4u);
        }
    }

    stats_ = LingExpertStoreStats{};
    stats_.pinned_count = cur_slot;
    stats_.lru_capacity = cfg_.lru_slots;
    return true;
}

void LingExpertStore::upload_expert_to_slot(TtQb2Session &sess, uint32_t global_eid, uint32_t slot_dram_addr) {
    const uint64_t base_off = uint64_t(global_eid) * LING_EXP_COMPACT_4CHIP_B;
    const size_t nc = cfg_.num_chips;
    if (nc == 1u) {
        std::vector<uint8_t> raw(LING_EXP_COMPACT_CHIP_B);
        std::string err;
        if (!pread_exact(fd_, base_off, raw.data(), raw.size(), &err)) {
            throw std::runtime_error("LingExpertStore: " + err);
        }
        stage_kbfp4_expert_chip(sess, 0u, slot_dram_addr, raw.data());
        return;
    }

    std::vector<uint8_t> all_raw(nc * LING_EXP_COMPACT_CHIP_B);
    std::string err;
    if (!pread_exact(fd_, base_off, all_raw.data(), all_raw.size(), &err)) {
        throw std::runtime_error("LingExpertStore: " + err);
    }
    std::vector<std::thread> threads;
    threads.reserve(nc);
    for (size_t r = 0u; r < nc; ++r) {
        threads.emplace_back([&, r]() {
            stage_kbfp4_expert_chip(sess, r, slot_dram_addr, all_raw.data() + r * LING_EXP_COMPACT_CHIP_B);
        });
    }
    for (auto &t : threads) t.join();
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
    // First pass: mark all hits (touch LRU to prevent evicting any expert in the same top-K batch!)
    uint32_t miss_indices[LING_FW_TOP_K];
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
    for (uint32_t m = 0u; m < n_miss; ++m) {
        const uint32_t k = miss_indices[m];
        const uint32_t geid = moe_idx * cfg_.experts_per_layer + uint32_t(picks[k]);
        if (lru_list_.empty()) {
            throw std::runtime_error("LingExpertStore: lru_slots == 0 on cold expert miss");
        }
        auto victim = std::prev(lru_list_.end());
        if (victim->global_eid != 0xFFFFFFFFu) {
            lru_map_.erase(victim->global_eid);
        }
        victim->global_eid = geid;
        lru_list_.splice(lru_list_.begin(), lru_list_, victim);
        lru_map_[geid] = lru_list_.begin();
        upload_expert_to_slot(sess, geid, victim->dram_addr);
        out_slots[k] = victim->dram_addr;
        ++stats_.misses;
    }
    stats_.upload_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return n_miss;
}

} // namespace ling
