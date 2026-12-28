// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Unified CoW Paged KV Allocator + 64-Slot On-Device Hybrid Prefix Cache + Bounded Host DDR5 CoW Tier
// for NemoChonk-Nano-95B on QB2:
//   - Single unified 9-layer (8 backbone DSA + 1 MTP DSA) 256-tok BFP8 physical page pool (`num_kv_pages()`,
//     decoupled from per-slot L1 page-table ceiling `max_pages_per_user()` <= 6,144 pages = 1.57M tok/slot).
//   - 64 on-device GDDR6 snapshot slots (32 GDP SSM+conv + 9 DSA live tails + h_{M-1}) copied in ~0.04 ms
//     by 120 cores in parallel (`NC_OP_CACHE_COPY`).
//   - Strict multi-tenant isolation (`X-EMX-Tenant`): snapshots are scoped by `tenant` and never shared
//     across tenants; `evict_tenant(tenant)` purges both GDDR6 and host DDR5 entries immediately.
//   - Optional bounded Host DDR5 CoW spill tier (`--ddr5-cache-gib`): evicted immutable 256-tok KV pages
//     (1.494 MiB/page canonical chip-0 copy) + GDP/DSA snap state spill to DDR5 LRU and restore via BAR4 WC.
#pragma once

#include "nc_runtime.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace nc {

struct ImageSpanTag {
    uint32_t offset = 0u; // Token index of first [IMG] in prompt
    uint32_t count = 0u;  // Number of [IMG] tokens in span
    uint64_t hash_lo = 0u;
    uint64_t hash_hi = 0u;
    bool operator==(const ImageSpanTag &o) const {
        return offset == o.offset && count == o.count && hash_lo == o.hash_lo && hash_hi == o.hash_hi;
    }
};

struct TenantEvictStats {
    uint32_t gddr_evicted = 0u;
    uint32_t ddr5_evicted = 0u;
};

namespace detail {
template <typename T>
concept HasMaxPagesPerUser = requires(const T &t) {
    { t.max_pages_per_user() } -> std::convertible_to<uint32_t>;
};

template <typename T>
concept HasHostTransfer = requires(T &t, const T &ct, uint32_t u, uint8_t *dst, const uint8_t *src) {
    { ct.host_kv_page_bytes() } -> std::convertible_to<size_t>;
    { ct.host_gdp_snap_bytes() } -> std::convertible_to<size_t>;
    { ct.host_dsa_snap_bytes() } -> std::convertible_to<size_t>;
    ct.read_kv_page_host(u, dst);
    t.write_kv_page_host(u, src);
    ct.read_snap_state_host(u, dst, dst);
    t.write_snap_state_host(u, src, src);
};
} // namespace detail

template <typename RuntimeT> class NcPrefixCacheT {
  public:
    struct Snapshot {
        bool valid = false;
        bool retired = false;
        uint32_t snap_slot = 0u; // 0 .. num_snaps_ - 1
        std::string tenant = "default";
        std::vector<uint32_t> tokens;
        std::vector<ImageSpanTag> images;
        std::vector<uint32_t> pages; // unified physical page IDs [0 .. ((M-1)/256)]
        uint64_t last_use = 0u;
        uint64_t gen = 0u;
        uint32_t hit_count = 0u;
        uint32_t pinned_count = 0u;
        bool is_sys_ckpt = false;
        int parent_idx = -1;
    };

    struct MatchResult {
        int snap_idx = -1;
        uint32_t matched_tokens = 0u;
        bool from_ddr5 = false;
    };

    explicit NcPrefixCacheT(RuntimeT &rt, uint32_t max_pages_override = 0u)
        : rt_(rt),
          num_snaps_(rt.num_prefix_snap_slots()),
          num_pages_((max_pages_override > 0u && max_pages_override < rt.num_kv_pages()) ? max_pages_override
                                                                                         : rt.num_kv_pages()),
          max_slot_pages_(compute_max_slot_pages(rt, num_pages_)),
          active_refs_(num_pages_, 0u),
          cache_refs_(num_pages_, 0u),
          snaps_(num_snaps_) {
        free_stack_.reserve(num_pages_);
        for (uint32_t p = num_pages_; p > 0u; --p) {
            free_stack_.push_back(p - 1u);
        }
        for (uint32_t i = 0u; i < num_snaps_; ++i) {
            snaps_[i].snap_slot = i;
        }
    }

    uint32_t num_pages() const { return num_pages_; }
    uint32_t max_slot_pages() const { return max_slot_pages_; }
    uint32_t num_snaps() const { return num_snaps_; }
    uint32_t free_pages() const { return uint32_t(free_stack_.size()); }
    uint32_t max_sys_ckpts() const { return std::max<uint32_t>(4u, num_snaps_ / 4u); }
    uint32_t page_active_refs(uint32_t pid) const { return (pid < num_pages_) ? active_refs_[pid] : 0u; }
    uint32_t page_cache_refs(uint32_t pid) const { return (pid < num_pages_) ? cache_refs_[pid] : 0u; }
    uint32_t slot_page_id(uint32_t slot, uint32_t lp) const {
        return (slot < NC_MAX_BATCH && lp < slot_pages_[slot].size()) ? slot_pages_[slot][lp] : UINT32_MAX;
    }

    void set_ddr5_budget_bytes(uint64_t bytes) {
        ddr5_budget_bytes_ = bytes;
        trim_ddr5_to_budget(0u);
    }
    uint64_t ddr5_budget_bytes() const { return ddr5_budget_bytes_; }
    uint64_t ddr5_used_bytes() const { return ddr5_used_bytes_; }
    uint32_t ddr5_cached_snaps() const { return uint32_t(ddr5_snaps_.size()); }
    uint64_t ddr5_hits() const { return ddr5_hits_; }

    // Maximum admissible prompt length guaranteeing zero cold OR cached-prefix FIFO deadlock on an idle server,
    // bounded by both total pool pages and per-slot L1 page-table ceiling (`max_slot_pages()`).
    static uint32_t max_admissible_prompt_tokens(uint32_t num_pages) {
        return (num_pages > 3u) ? ((num_pages - 3u) * NC_DSA_PAGE_TOKS - 1u) : 0u;
    }

    uint32_t max_admissible_prompt_tokens() const {
        const uint32_t lim = std::min(num_pages_, max_slot_pages_);
        return max_admissible_prompt_tokens(lim);
    }

    uint32_t active_pages_count() const {
        uint32_t n = 0u;
        for (uint32_t r : active_refs_) {
            if (r > 0u) {
                ++n;
            }
        }
        return n;
    }

    uint32_t cached_only_pages_count() const {
        uint32_t n = 0u;
        for (uint32_t i = 0u; i < num_pages_; ++i) {
            if (active_refs_[i] == 0u && cache_refs_[i] > 0u) {
                ++n;
            }
        }
        return n;
    }

    uint32_t valid_snapshot_count() const {
        uint32_t n = 0u;
        for (const auto &s : snaps_) {
            if (s.valid && !s.retired) {
                ++n;
            }
        }
        return n;
    }

    uint32_t slot_allocated_pages(uint32_t slot) const {
        return (slot < NC_MAX_BATCH) ? uint32_t(slot_pages_[slot].size()) : 0u;
    }

    uint64_t snapshot_gen(int snap_idx) const {
        if (snap_idx >= 0 && uint32_t(snap_idx) < num_snaps_ && snaps_[size_t(snap_idx)].valid &&
            !snaps_[size_t(snap_idx)].retired) {
            return snaps_[size_t(snap_idx)].gen;
        }
        return 0u;
    }

    // Total physical pages available right now (free + evictable unpinned cached-only pages, excluding `exclude_snap`).
    uint32_t available_pages_with_eviction(int exclude_snap = -1) const {
        uint32_t evictable = 0u;
        std::vector<uint32_t> tmp = cache_refs_;
        for (uint32_t si = 0u; si < num_snaps_; ++si) {
            const Snapshot &s = snaps_[si];
            if (!s.valid || s.pinned_count > 0u || int(si) == exclude_snap) {
                continue;
            }
            for (uint32_t pid : s.pages) {
                if (tmp[pid] > 0u && --tmp[pid] == 0u && active_refs_[pid] == 0u) {
                    ++evictable;
                }
            }
        }
        return free_pages() + evictable;
    }

    // Estimate new physical pages needed for a prompt of `total_tokens` with `matched_tokens` cache hit.
    static uint32_t estimate_new_pages(uint32_t total_tokens, uint32_t matched_tokens) {
        const uint32_t tot_lp = (total_tokens + NC_DSA_PAGE_TOKS - 1u) / NC_DSA_PAGE_TOKS;
        const uint32_t shared_lp = (matched_tokens > 0u) ? ((matched_tokens - 1u) / NC_DSA_PAGE_TOKS) : 0u;
        return (tot_lp > shared_lp) ? (tot_lp - shared_lp) : 0u;
    }

    bool can_ensure_slot_capacity(uint32_t slot, uint32_t max_pos) const {
        if (slot >= NC_MAX_BATCH) {
            return false;
        }
        const uint32_t need_lp = (max_pos / NC_DSA_PAGE_TOKS) + 1u;
        if (need_lp > max_slot_pages_ || need_lp > num_pages_) {
            return false;
        }
        const uint32_t have_lp = uint32_t(slot_pages_[slot].size());
        if (need_lp <= have_lp) {
            return true;
        }
        return available_pages_with_eviction(-1) >= (need_lp - have_lp);
    }

    // Longest exact GDDR6 snapshot match strictly `< tokens.size()` for `tenant` (read-only peek).
    MatchResult find_longest_match(const std::vector<uint32_t> &tokens, const std::vector<ImageSpanTag> &images,
                                   const std::string &tenant = "default") const {
        MatchResult best{};
        if (tokens.size() <= 1u || num_snaps_ == 0u) {
            return best;
        }
        const uint32_t max_match = uint32_t(tokens.size() - 1u);
        for (uint32_t i = 0u; i < num_snaps_; ++i) {
            const Snapshot &s = snaps_[i];
            if (!s.valid || s.retired || s.tokens.empty() || s.tenant != tenant) {
                continue;
            }
            const uint32_t slen = uint32_t(s.tokens.size());
            if (slen > max_match || slen <= best.matched_tokens) {
                continue;
            }
            if (std::memcmp(s.tokens.data(), tokens.data(), size_t(slen) * sizeof(uint32_t)) != 0) {
                continue;
            }
            if (!images_match_prefix(s.images, images, slen)) {
                continue;
            }
            best.snap_idx = int(i);
            best.matched_tokens = slen;
        }
        return best;
    }

    // Longest match across GDDR6 AND host DDR5 tier for `tenant`; if DDR5 has a strictly longer match,
    // materializes it back into a GDDR6 snapshot slot + pages via BAR4 WC and returns that GDDR6 snap_idx!
    MatchResult find_or_restore_longest_match(const std::vector<uint32_t> &tokens,
                                              const std::vector<ImageSpanTag> &images,
                                              const std::string &tenant = "default") {
        MatchResult best = find_longest_match(tokens, images, tenant);
        if constexpr (!detail::HasHostTransfer<RuntimeT>) {
            return best;
        } else {
            if (tokens.size() <= 1u || num_snaps_ == 0u || ddr5_snaps_.empty()) {
                return best;
            }
            const uint32_t max_match = uint32_t(tokens.size() - 1u);
            int ddr_idx = -1;
            uint32_t best_ddr_len = best.matched_tokens;
            for (size_t i = 0u; i < ddr5_snaps_.size(); ++i) {
                const auto &ds = ddr5_snaps_[i];
                if (ds.tenant != tenant || ds.tokens.empty()) {
                    continue;
                }
                const uint32_t slen = uint32_t(ds.tokens.size());
                if (slen > max_match || slen <= best_ddr_len) {
                    continue;
                }
                if (std::memcmp(ds.tokens.data(), tokens.data(), size_t(slen) * sizeof(uint32_t)) != 0) {
                    continue;
                }
                if (!images_match_prefix(ds.images, images, slen)) {
                    continue;
                }
                best_ddr_len = slen;
                ddr_idx = int(i);
            }
            if (ddr_idx < 0) {
                return best;
            }
            const uint32_t need_pages = uint32_t(ddr5_snaps_[size_t(ddr_idx)].page_keys.size());
            // Need enough free/evictable pages for restored pages + 1 boundary clone page.
            if (need_pages == 0u || need_pages + 1u > available_pages_with_eviction(-1)) {
                return best;
            }
            const int restored_idx = materialize_ddr5_snapshot(size_t(ddr_idx));
            if (restored_idx >= 0) {
                ++ddr5_hits_;
                return MatchResult{restored_idx, best_ddr_len, true};
            }
            return best;
        }
    }

    void pin_snapshot(int snap_idx) {
        if (snap_idx >= 0 && uint32_t(snap_idx) < num_snaps_ && snaps_[size_t(snap_idx)].valid) {
            ++snaps_[size_t(snap_idx)].pinned_count;
            snaps_[size_t(snap_idx)].last_use = ++clock_;
        }
    }

    void unpin_snapshot(int snap_idx) {
        if (snap_idx >= 0 && uint32_t(snap_idx) < num_snaps_) {
            Snapshot &s = snaps_[size_t(snap_idx)];
            if (s.pinned_count > 0u) {
                --s.pinned_count;
            }
            if (s.valid && s.retired && s.pinned_count == 0u) {
                evict_snapshot(uint32_t(snap_idx), /*allow_spill=*/false);
            }
        }
    }

    void release_snapshot_if_unpinned(int snap_idx, uint64_t expected_gen) {
        if (snap_idx < 0 || uint32_t(snap_idx) >= num_snaps_) {
            return;
        }
        const Snapshot &s = snaps_[size_t(snap_idx)];
        if (s.valid && !s.is_sys_ckpt && s.pinned_count == 0u && s.hit_count == 0u &&
            (expected_gen == 0u || s.gen == expected_gen)) {
            evict_snapshot(uint32_t(snap_idx), /*allow_spill=*/!s.retired);
        }
    }

    // Immediately evict all GDDR6 and host DDR5 prefix snapshots belonging to `tenant`.
    TenantEvictStats evict_tenant(std::string_view tenant) {
        TenantEvictStats stats{};
        for (uint32_t i = 0u; i < num_snaps_; ++i) {
            Snapshot &s = snaps_[i];
            if (!s.valid || s.tenant != tenant) {
                continue;
            }
            ++stats.gddr_evicted;
            if (s.pinned_count == 0u) {
                evict_snapshot(i, /*allow_spill=*/false);
            } else {
                s.retired = true;
            }
        }
        for (size_t i = 0u; i < ddr5_snaps_.size();) {
            if (ddr5_snaps_[i].tenant == tenant) {
                erase_ddr5_snapshot(i);
                ++stats.ddr5_evicted;
            } else {
                ++i;
            }
        }
        return stats;
    }

    // Release an active slot's physical KV pages cleanly (decrements active refcounts, frees 0-ref pages).
    void release_slot(uint32_t slot) {
        if (slot >= NC_MAX_BATCH) {
            return;
        }
        for (uint32_t pid : slot_pages_[slot]) {
            if (active_refs_[pid] > 0u) {
                --active_refs_[pid];
            }
            if (active_refs_[pid] == 0u && cache_refs_[pid] == 0u) {
                free_stack_.push_back(pid);
            }
        }
        slot_pages_[slot].clear();
        rt_.write_page_table_slot(slot, nullptr, 0u);
    }

    // Ensure active `slot` has physical KV pages allocated for positions `0 .. max_pos` and sync page table to device.
    void ensure_slot_capacity(uint32_t slot, uint32_t max_pos, int exclude_snap = -1) {
        if (slot >= NC_MAX_BATCH) {
            throw std::runtime_error("NcPrefixCache::ensure_slot_capacity: slot out of range");
        }
        const uint32_t need_lp = (max_pos / NC_DSA_PAGE_TOKS) + 1u;
        if (need_lp > max_slot_pages_ || need_lp > num_pages_) {
            throw std::runtime_error("NcPrefixCache::ensure_slot_capacity: exceeds max KV pages per slot");
        }
        auto &sp = slot_pages_[slot];
        if (sp.size() >= need_lp) {
            return;
        }
        sp.reserve(need_lp);
        while (sp.size() < need_lp) {
            const uint32_t pid = alloc_page_or_evict(exclude_snap);
            ++active_refs_[pid];
            sp.push_back(pid);
        }
        rt_.write_page_table_slot(slot, sp.data(), uint32_t(sp.size()));
    }

    // Restore snapshot `snap_idx` into active `slot` (with live `gdp_phys_slot = slot`).
    uint32_t restore_snapshot_to_slot(uint32_t slot, int snap_idx) {
        release_slot(slot);
        if (snap_idx < 0 || uint32_t(snap_idx) >= num_snaps_ || !snaps_[size_t(snap_idx)].valid ||
            snaps_[size_t(snap_idx)].retired) {
            rt_.zero_slot_fast(slot, slot, NC_PF_MTP_H_ROW);
            return 0u;
        }
        Snapshot &s = snaps_[size_t(snap_idx)];
        s.last_use = ++clock_;
        ++s.hit_count;
        const uint32_t mlen = uint32_t(s.tokens.size());
        if (mlen == 0u || s.pages.empty()) {
            rt_.zero_slot_fast(slot, slot, NC_PF_MTP_H_ROW);
            return 0u;
        }
        const uint32_t shared_lp = (mlen - 1u) / NC_DSA_PAGE_TOKS;
        auto &sp = slot_pages_[slot];
        sp.reserve(shared_lp + 1u);
        for (uint32_t lp = 0u; lp < shared_lp; ++lp) {
            const uint32_t pid = s.pages[lp];
            ++active_refs_[pid];
            sp.push_back(pid);
        }
        const uint32_t src_pid = s.pages[shared_lp];
        const uint32_t dst_pid = alloc_page_or_evict(snap_idx);
        ++active_refs_[dst_pid];
        rt_.page_clone(src_pid, dst_pid);
        sp.push_back(dst_pid);
        rt_.write_page_table_slot(slot, sp.data(), uint32_t(sp.size()));

        rt_.cache_copy(1u, s.snap_slot, slot, slot, NC_PF_MTP_H_ROW);
        return mlen;
    }

    // Save active `slot` after `prefix_len` tokens into a cache slot scoped to `tenant`.
    int save_slot_snapshot(uint32_t slot, uint32_t live_gdp_phys_slot, const uint32_t *tok_data, uint32_t prefix_len,
                           const std::vector<ImageSpanTag> &images, bool is_sys_ckpt = false, int parent_idx = -1,
                           const std::string &tenant = "default") {
        if (slot >= NC_MAX_BATCH || prefix_len == 0u || num_snaps_ == 0u) {
            return -1;
        }
        const uint32_t need_pages = ((prefix_len - 1u) / NC_DSA_PAGE_TOKS) + 1u;
        if (slot_pages_[slot].size() < need_pages) {
            return -1;
        }
        // 1. Deduplicate identical existing snapshot for the SAME tenant!
        for (uint32_t i = 0u; i < num_snaps_; ++i) {
            Snapshot &s = snaps_[i];
            if (s.valid && !s.retired && s.tenant == tenant && s.tokens.size() == prefix_len &&
                std::memcmp(s.tokens.data(), tok_data, size_t(prefix_len) * sizeof(uint32_t)) == 0 &&
                images_match_prefix(s.images, images, prefix_len)) {
                s.last_use = ++clock_;
                if (is_sys_ckpt) {
                    s.is_sys_ckpt = true;
                }
                return int(i);
            }
        }

        if (available_pages_with_eviction(-1) == 0u) {
            return -1;
        }

        // 2. If linear continuation of an unpinned non-branching parent of the SAME tenant, supersede parent cleanly!
        int dst_idx = -1;
        if (parent_idx >= 0 && uint32_t(parent_idx) < num_snaps_) {
            const Snapshot &p = snaps_[size_t(parent_idx)];
            if (p.valid && !p.retired && p.tenant == tenant && !p.is_sys_ckpt && p.pinned_count == 0u &&
                p.hit_count < 2u && p.tokens.size() < prefix_len) {
                dst_idx = parent_idx;
            }
        }
        if (dst_idx < 0) {
            dst_idx = choose_victim_slot(is_sys_ckpt);
        }
        if (dst_idx < 0) {
            return -1;
        }

        if (snaps_[size_t(dst_idx)].valid) {
            evict_snapshot(uint32_t(dst_idx), /*allow_spill=*/true);
        }

        Snapshot &dst = snaps_[size_t(dst_idx)];
        dst.valid = true;
        dst.retired = false;
        dst.tenant = tenant;
        dst.tokens.assign(tok_data, tok_data + prefix_len);
        dst.images.clear();
        for (const auto &im : images) {
            if (im.offset + im.count <= prefix_len) {
                dst.images.push_back(im);
            }
        }
        dst.pages.assign(slot_pages_[slot].begin(), slot_pages_[slot].begin() + ptrdiff_t(need_pages));
        for (uint32_t pid : dst.pages) {
            ++cache_refs_[pid];
        }
        dst.last_use = ++clock_;
        dst.gen = ++gen_seq_;
        dst.hit_count = 0u;
        dst.pinned_count = 0u;
        dst.is_sys_ckpt = is_sys_ckpt;
        dst.parent_idx = (parent_idx == dst_idx) ? -1 : parent_idx;

        rt_.cache_copy(0u, dst.snap_slot, slot, live_gdp_phys_slot, NC_PF_MTP_H_ROW);
        return dst_idx;
    }

    // After saving an intermediate snapshot at `prefix_len`, CoW-clone boundary page `(prefix_len - 1) / 256`
    // before the active slot writes further Target or MTP tokens into it, keeping cached pages 100% immutable.
    void cow_clone_boundary_if_shared(uint32_t slot, uint32_t prefix_len, int exclude_snap = -1) {
        if (slot >= NC_MAX_BATCH || prefix_len == 0u) {
            return;
        }
        const uint32_t lp = (prefix_len - 1u) / NC_DSA_PAGE_TOKS;
        auto &sp = slot_pages_[slot];
        if (lp >= sp.size()) {
            return;
        }
        const uint32_t src_pid = sp[lp];
        if (cache_refs_[src_pid] == 0u) {
            return;
        }
        if (available_pages_with_eviction(exclude_snap) == 0u) {
            if (exclude_snap >= 0 && uint32_t(exclude_snap) < num_snaps_ && snaps_[size_t(exclude_snap)].valid &&
                snaps_[size_t(exclude_snap)].pinned_count == 0u) {
                evict_snapshot(uint32_t(exclude_snap), /*allow_spill=*/true);
            }
            if (cache_refs_[src_pid] == 0u) {
                return;
            }
            if (available_pages_with_eviction(-1) == 0u) {
                for (uint32_t i = 0u; i < num_snaps_; ++i) {
                    const Snapshot &s = snaps_[i];
                    if (!s.valid || s.pinned_count > 0u) {
                        continue;
                    }
                    if (std::find(s.pages.begin(), s.pages.end(), src_pid) != s.pages.end()) {
                        evict_snapshot(i, /*allow_spill=*/true);
                    }
                }
                if (cache_refs_[src_pid] == 0u) {
                    return;
                }
                if (available_pages_with_eviction(-1) == 0u) {
                    throw std::runtime_error(
                        "NcPrefixCache::cow_clone_boundary_if_shared: boundary page pinned with no free pages");
                }
            }
        }
        const uint32_t dst_pid = alloc_page_or_evict(exclude_snap);
        ++active_refs_[dst_pid];
        rt_.page_clone(src_pid, dst_pid);
        if (active_refs_[src_pid] > 0u) {
            --active_refs_[src_pid];
        }
        if (active_refs_[src_pid] == 0u && cache_refs_[src_pid] == 0u) {
            free_stack_.push_back(src_pid);
        }
        sp[lp] = dst_pid;
        rt_.write_page_table_slot(slot, sp.data(), uint32_t(sp.size()));
    }

  private:
    struct Ddr5PageKey {
        std::string tenant;
        uint32_t page_idx = 0u;
        uint32_t tok_count = 0u;
        uint64_t h1 = 0u;
        uint64_t h2 = 0u;
        bool operator<(const Ddr5PageKey &o) const {
            if (h1 != o.h1) return h1 < o.h1;
            if (h2 != o.h2) return h2 < o.h2;
            if (page_idx != o.page_idx) return page_idx < o.page_idx;
            if (tok_count != o.tok_count) return tok_count < o.tok_count;
            return tenant < o.tenant;
        }
    };

    struct Ddr5Page {
        uint32_t refcount = 0u;
        std::vector<uint8_t> data;
    };

    struct Ddr5Snapshot {
        std::string tenant;
        std::vector<uint32_t> tokens;
        std::vector<ImageSpanTag> images;
        bool is_sys_ckpt = false;
        uint64_t last_use = 0u;
        std::vector<Ddr5PageKey> page_keys;
        std::vector<uint8_t> gdp_bytes;
        std::vector<uint8_t> dsa_bytes;
    };

    static uint32_t compute_max_slot_pages(const RuntimeT &rt, uint32_t num_pages) {
        if constexpr (detail::HasMaxPagesPerUser<RuntimeT>) {
            return std::min<uint32_t>(num_pages, rt.max_pages_per_user());
        } else {
            return num_pages;
        }
    }

    static uint64_t mix64(uint64_t x) {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    static std::vector<Ddr5PageKey> compute_page_keys(const Snapshot &s) {
        std::vector<Ddr5PageKey> keys;
        keys.reserve(s.pages.size());
        uint64_t h1 = 0xCBF29CE484222325ULL;
        uint64_t h2 = 0x243F6A8885A308D3ULL;
        for (unsigned char c : s.tenant) {
            h1 = mix64(h1 ^ uint64_t(c));
            h2 = mix64(h2 ^ (uint64_t(c) * 1315423911ULL));
        }
        const uint32_t n_toks = uint32_t(s.tokens.size());
        for (uint32_t lp = 0u; lp < uint32_t(s.pages.size()); ++lp) {
            const uint32_t p_start = lp * NC_DSA_PAGE_TOKS;
            const uint32_t p_end = std::min<uint32_t>(n_toks, (lp + 1u) * NC_DSA_PAGE_TOKS);
            for (uint32_t p = p_start; p < p_end; ++p) {
                h1 = mix64(h1 ^ (uint64_t(s.tokens[p]) + (uint64_t(p) << 32)));
                h2 = mix64(h2 ^ (uint64_t(s.tokens[p]) * 0x9E3779B97F4A7C15ULL));
            }
            for (const auto &im : s.images) {
                if (im.offset + im.count > p_start && im.offset < p_end) {
                    h1 = mix64(h1 ^ im.hash_lo ^ (uint64_t(im.offset) << 32));
                    h2 = mix64(h2 ^ im.hash_hi ^ uint64_t(im.count));
                }
            }
            Ddr5PageKey k{};
            k.tenant = s.tenant;
            k.page_idx = lp;
            k.tok_count = (p_end > p_start) ? (p_end - p_start) : 0u;
            k.h1 = h1;
            k.h2 = h2;
            keys.push_back(std::move(k));
        }
        return keys;
    }

    void erase_ddr5_snapshot(size_t idx) {
        Ddr5Snapshot &ds = ddr5_snaps_[idx];
        const uint64_t state_b = uint64_t(ds.gdp_bytes.size()) + uint64_t(ds.dsa_bytes.size());
        if (ddr5_used_bytes_ >= state_b) {
            ddr5_used_bytes_ -= state_b;
        } else {
            ddr5_used_bytes_ = 0u;
        }
        for (const auto &k : ds.page_keys) {
            auto it = ddr5_pages_.find(k);
            if (it != ddr5_pages_.end()) {
                if (it->second.refcount > 0u) {
                    --it->second.refcount;
                }
                if (it->second.refcount == 0u) {
                    const uint64_t pb = uint64_t(it->second.data.size());
                    if (ddr5_used_bytes_ >= pb) {
                        ddr5_used_bytes_ -= pb;
                    } else {
                        ddr5_used_bytes_ = 0u;
                    }
                    ddr5_pages_.erase(it);
                }
            }
        }
        ddr5_snaps_.erase(ddr5_snaps_.begin() + ptrdiff_t(idx));
    }

    bool trim_ddr5_to_budget(uint64_t reserve_bytes) {
        if (reserve_bytes > ddr5_budget_bytes_) {
            return false;
        }
        while (!ddr5_snaps_.empty() && (ddr5_used_bytes_ + reserve_bytes > ddr5_budget_bytes_)) {
            size_t victim = 0u;
            for (size_t i = 1u; i < ddr5_snaps_.size(); ++i) {
                if (ddr5_snaps_[i].last_use < ddr5_snaps_[victim].last_use) {
                    victim = i;
                }
            }
            erase_ddr5_snapshot(victim);
        }
        return (ddr5_used_bytes_ + reserve_bytes <= ddr5_budget_bytes_);
    }

    void spill_snapshot_to_ddr5(const Snapshot &s) {
        if constexpr (!detail::HasHostTransfer<RuntimeT>) {
            (void)s;
            return;
        } else {
            if (ddr5_budget_bytes_ == 0u || !s.valid || s.retired || s.tokens.empty() || s.pages.empty()) {
                return;
            }
            // Deduplicate if already present in DDR5 for the same tenant!
            for (auto &ds : ddr5_snaps_) {
                if (ds.tenant == s.tenant && ds.tokens == s.tokens && ds.images == s.images) {
                    ds.last_use = ++clock_;
                    return;
                }
            }
            const size_t page_b = rt_.host_kv_page_bytes();
            const size_t gdp_b = rt_.host_gdp_snap_bytes();
            const size_t dsa_b = rt_.host_dsa_snap_bytes();
            auto keys = compute_page_keys(s);
            uint64_t add_bytes = uint64_t(gdp_b) + uint64_t(dsa_b);
            for (const auto &k : keys) {
                if (ddr5_pages_.find(k) == ddr5_pages_.end()) {
                    add_bytes += uint64_t(page_b);
                }
            }
            if (!trim_ddr5_to_budget(add_bytes)) {
                return;
            }
            Ddr5Snapshot ds{};
            ds.tenant = s.tenant;
            ds.tokens = s.tokens;
            ds.images = s.images;
            ds.is_sys_ckpt = s.is_sys_ckpt;
            ds.last_use = s.last_use;
            ds.gdp_bytes.resize(gdp_b);
            ds.dsa_bytes.resize(dsa_b);
            rt_.read_snap_state_host(s.snap_slot, ds.gdp_bytes.data(), ds.dsa_bytes.data());
            ddr5_used_bytes_ += uint64_t(gdp_b) + uint64_t(dsa_b);

            ds.page_keys.reserve(keys.size());
            for (size_t lp = 0u; lp < keys.size(); ++lp) {
                auto it = ddr5_pages_.find(keys[lp]);
                if (it == ddr5_pages_.end()) {
                    Ddr5Page dp{};
                    dp.refcount = 1u;
                    dp.data.resize(page_b);
                    rt_.read_kv_page_host(s.pages[lp], dp.data.data());
                    ddr5_used_bytes_ += uint64_t(page_b);
                    ddr5_pages_.emplace(keys[lp], std::move(dp));
                } else {
                    ++it->second.refcount;
                }
                ds.page_keys.push_back(std::move(keys[lp]));
            }
            ddr5_snaps_.push_back(std::move(ds));
        }
    }

    int materialize_ddr5_snapshot(size_t ddr_idx) {
        if constexpr (!detail::HasHostTransfer<RuntimeT>) {
            (void)ddr_idx;
            return -1;
        } else {
            if (ddr_idx >= ddr5_snaps_.size()) {
                return -1;
            }
            // Extract entry and its raw page blobs before mutating GDDR6 (prevents LRU eviction during restore).
            Ddr5Snapshot entry = std::move(ddr5_snaps_[ddr_idx]);
            std::vector<std::vector<uint8_t>> page_blobs;
            page_blobs.reserve(entry.page_keys.size());
            for (const auto &k : entry.page_keys) {
                auto it = ddr5_pages_.find(k);
                if (it == ddr5_pages_.end()) {
                    return -1;
                }
                page_blobs.push_back(it->second.data);
            }
            // Move entry back temporarily so erase_ddr5_snapshot accounts for refcounts & used_bytes cleanly.
            ddr5_snaps_[ddr_idx] = std::move(entry);
            Ddr5Snapshot copy_meta{};
            copy_meta.tenant = ddr5_snaps_[ddr_idx].tenant;
            copy_meta.tokens = ddr5_snaps_[ddr_idx].tokens;
            copy_meta.images = ddr5_snaps_[ddr_idx].images;
            copy_meta.is_sys_ckpt = ddr5_snaps_[ddr_idx].is_sys_ckpt;
            copy_meta.gdp_bytes = std::move(ddr5_snaps_[ddr_idx].gdp_bytes);
            copy_meta.dsa_bytes = std::move(ddr5_snaps_[ddr_idx].dsa_bytes);
            // Put empty vectors back before erase adjusts accounting cleanly
            const uint64_t meta_state_b = uint64_t(copy_meta.gdp_bytes.size()) + uint64_t(copy_meta.dsa_bytes.size());
            if (ddr5_used_bytes_ >= meta_state_b) {
                ddr5_used_bytes_ -= meta_state_b;
            } else {
                ddr5_used_bytes_ = 0u;
            }
            erase_ddr5_snapshot(ddr_idx);

            const int dst_idx = choose_victim_slot(copy_meta.is_sys_ckpt);
            if (dst_idx < 0) {
                return -1;
            }
            if (snaps_[size_t(dst_idx)].valid) {
                evict_snapshot(uint32_t(dst_idx), /*allow_spill=*/true);
            }
            std::vector<uint32_t> new_pids;
            new_pids.reserve(page_blobs.size());
            for (size_t lp = 0u; lp < page_blobs.size(); ++lp) {
                const uint32_t pid = alloc_page_or_evict(dst_idx);
                ++cache_refs_[pid];
                rt_.write_kv_page_host(pid, page_blobs[lp].data());
                new_pids.push_back(pid);
            }
            Snapshot &dst = snaps_[size_t(dst_idx)];
            dst.valid = true;
            dst.retired = false;
            dst.tenant = std::move(copy_meta.tenant);
            dst.tokens = std::move(copy_meta.tokens);
            dst.images = std::move(copy_meta.images);
            dst.pages = std::move(new_pids);
            dst.last_use = ++clock_;
            dst.gen = ++gen_seq_;
            dst.hit_count = 0u;
            dst.pinned_count = 0u;
            dst.is_sys_ckpt = copy_meta.is_sys_ckpt;
            dst.parent_idx = -1;
            rt_.write_snap_state_host(dst.snap_slot, copy_meta.gdp_bytes.data(), copy_meta.dsa_bytes.data());
            return dst_idx;
        }
    }

    static bool images_match_prefix(const std::vector<ImageSpanTag> &a, const std::vector<ImageSpanTag> &b,
                                    uint32_t prefix_len) {
        size_t ia = 0u, ib = 0u;
        while (true) {
            while (ia < a.size() && a[ia].offset >= prefix_len) {
                ++ia;
            }
            while (ib < b.size() && b[ib].offset >= prefix_len) {
                ++ib;
            }
            const bool da = (ia >= a.size());
            const bool db = (ib >= b.size());
            if (da && db) {
                return true;
            }
            if (da != db) {
                return false;
            }
            if (a[ia].offset + a[ia].count > prefix_len || b[ib].offset + b[ib].count > prefix_len) {
                return false;
            }
            if (!(a[ia] == b[ib])) {
                return false;
            }
            ++ia;
            ++ib;
        }
    }

    void evict_snapshot(uint32_t idx, bool allow_spill = true) {
        Snapshot &s = snaps_[idx];
        if (!s.valid) {
            return;
        }
        if (allow_spill && !s.retired && ddr5_budget_bytes_ > 0u) {
            spill_snapshot_to_ddr5(s);
        }
        for (uint32_t pid : s.pages) {
            if (cache_refs_[pid] > 0u) {
                --cache_refs_[pid];
            }
            if (active_refs_[pid] == 0u && cache_refs_[pid] == 0u) {
                free_stack_.push_back(pid);
            }
        }
        s.valid = false;
        s.retired = false;
        s.tenant = "default";
        s.tokens.clear();
        s.images.clear();
        s.pages.clear();
        s.hit_count = 0u;
        s.pinned_count = 0u;
        s.is_sys_ckpt = false;
        s.parent_idx = -1;
    }

    int choose_victim_slot(bool incoming_is_sys) const {
        for (uint32_t i = 0u; i < num_snaps_; ++i) {
            if (!snaps_[i].valid) {
                return int(i);
            }
        }
        uint32_t sys_cnt = 0u;
        for (const auto &s : snaps_) {
            if (s.valid && s.is_sys_ckpt) {
                ++sys_cnt;
            }
        }
        int best = -1;
        uint64_t best_ts = UINT64_MAX;
        const bool evict_sys = incoming_is_sys && (sys_cnt >= max_sys_ckpts());
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t i = 0u; i < num_snaps_; ++i) {
                const Snapshot &s = snaps_[i];
                if (!s.valid || s.pinned_count > 0u) {
                    continue;
                }
                if (pass == 0 && (s.is_sys_ckpt != evict_sys)) {
                    continue;
                }
                if (s.last_use < best_ts) {
                    best_ts = s.last_use;
                    best = int(i);
                }
            }
            if (best >= 0) {
                return best;
            }
        }
        return -1;
    }

    uint32_t alloc_page_or_evict(int exclude_snap) {
        while (free_stack_.empty()) {
            int victim = -1;
            uint64_t best_ts = UINT64_MAX;
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t i = 0u; i < num_snaps_; ++i) {
                    const Snapshot &s = snaps_[i];
                    if (!s.valid || s.pinned_count > 0u || int(i) == exclude_snap) {
                        continue;
                    }
                    if (pass == 0 && s.is_sys_ckpt) {
                        continue;
                    }
                    if (s.last_use < best_ts) {
                        best_ts = s.last_use;
                        victim = int(i);
                    }
                }
                if (victim >= 0) {
                    break;
                }
            }
            if (victim < 0) {
                throw std::runtime_error("NcPrefixCache: KV page pool exhausted");
            }
            evict_snapshot(uint32_t(victim), /*allow_spill=*/true);
        }
        const uint32_t pid = free_stack_.back();
        free_stack_.pop_back();
        return pid;
    }

    RuntimeT &rt_;
    uint32_t num_snaps_ = 0u;
    uint32_t num_pages_ = 0u;
    uint32_t max_slot_pages_ = 0u;
    std::vector<uint32_t> free_stack_;
    std::vector<uint32_t> active_refs_;
    std::vector<uint32_t> cache_refs_;
    std::array<std::vector<uint32_t>, NC_MAX_BATCH> slot_pages_;
    std::vector<Snapshot> snaps_;
    uint64_t clock_ = 0u;
    uint64_t gen_seq_ = 0u;

    uint64_t ddr5_budget_bytes_ = 0u;
    uint64_t ddr5_used_bytes_ = 0u;
    uint64_t ddr5_hits_ = 0u;
    std::map<Ddr5PageKey, Ddr5Page> ddr5_pages_;
    std::vector<Ddr5Snapshot> ddr5_snaps_;
};

using NcPrefixCache = NcPrefixCacheT<NcRuntime>;

} // namespace nc
