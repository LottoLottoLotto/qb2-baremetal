// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// 4-bit MXFP4 expert store: hugepage-aligned host memory, packed experts.bin reader,
// expert_use.npy loader, LRU on-card slot manager, KMD PIN_PAGES DMA, and TtQb2Session DRAM upload hooks.
#pragma once

#include "ds_config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

class TtQb2Session;

namespace ds {

// Exact 64-bit checksum matching ttmx/models/deepseek_v41/expert_pack.c:ttmx_sum.
// `words` must be a multiple of 8 (for one chip shard: DS_EXPERT_PIECE / 8 == 587,520).
uint64_t ds_ttmx_sum(const uint64_t *data, size_t words) noexcept;

// Exact 4-bit MXFP4 page packer matching expert_pack.c:ttmx_pack.
void ds_ttmx_pack(const uint64_t *weights, const uint8_t *scales, const int32_t *from,
                  const int32_t *scale_from, uint8_t *to, size_t pages) noexcept;

// 2 MiB hugepage-aligned anonymous host memory (MAP_PRIVATE | MAP_ANONYMOUS, MADV_HUGEPAGE, MADV_DONTFORK).
// Never backed by a file (avoids kernel 7.0 KMD pin hang on file-backed pages).
class DsHugeBuffer {
  public:
    DsHugeBuffer() = default;
    ~DsHugeBuffer();
    DsHugeBuffer(const DsHugeBuffer &) = delete;
    DsHugeBuffer &operator=(const DsHugeBuffer &) = delete;
    DsHugeBuffer(DsHugeBuffer &&other) noexcept;
    DsHugeBuffer &operator=(DsHugeBuffer &&other) noexcept;

    bool allocate(size_t bytes, bool populate_write = false, std::string *err = nullptr);
    void release() noexcept;

    uint8_t *data() noexcept { return aligned_; }
    const uint8_t *data() const noexcept { return aligned_; }
    size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return aligned_ == nullptr || size_ == 0u; }
    bool is_hugepage_aligned() const noexcept {
        return aligned_ != nullptr && (reinterpret_cast<uintptr_t>(aligned_) % DS_HUGE_PAGE) == 0u;
    }

    // Pin/unpin this buffer for PCIe NOC DMA via TENSTORRENT_IOCTL_PIN_PAGES / UNPIN_PAGES.
    bool pin_dma(int kmd_fd, bool read_only, uint64_t *out_iova, uint64_t *out_noc_addr,
                 std::string *err = nullptr);
    bool unpin_dma(int kmd_fd, std::string *err = nullptr);
    bool is_pinned() const noexcept { return pinned_; }
    uint64_t dma_iova() const noexcept { return dma_iova_; }
    uint64_t dma_noc_addr() const noexcept { return dma_noc_addr_; }

  private:
    uint8_t *raw_ = nullptr;
    size_t raw_size_ = 0u;
    uint8_t *aligned_ = nullptr;
    size_t size_ = 0u;
    bool pinned_ = false;
    uint64_t dma_iova_ = 0u;
    uint64_t dma_noc_addr_ = 0u;
};

struct DsPackedEntry {
    DsExpertKey key{};
    uint32_t file_index = 0u;
    std::array<uint64_t, DS_NUM_CHIPS> sums{};
};

// Direct-I/O reader for /home/ttuser/work/scratch/deepseek_packed/experts.bin.
// Layout: [0..8) uint64 json_len, [8..40) sha256(json), [40..40+json_len) JSON metadata,
// followed at offset 4 MiB by N experts of 4 * 540 * 8704 = 18,800,640 bytes each.
class DsPackedExpertsFile {
  public:
    DsPackedExpertsFile();
    ~DsPackedExpertsFile();
    DsPackedExpertsFile(const DsPackedExpertsFile &) = delete;
    DsPackedExpertsFile &operator=(const DsPackedExpertsFile &) = delete;

    // Opens and validates header SHA-256, JSON index, file length, and (if non-empty) checkpoint identity.
    bool open(const std::string &path, const std::string &expected_identity = "", std::string *err = nullptr);
    void close() noexcept;

    bool is_open() const noexcept { return fd_ >= 0; }
    const std::string &path() const noexcept { return path_; }
    const std::string &checkpoint_identity() const noexcept { return identity_; }
    size_t num_experts() const noexcept { return entries_.size(); }
    const std::vector<DsPackedEntry> &entries() const noexcept { return entries_; }

    const DsPackedEntry *find(uint16_t layer, uint16_t expert) const noexcept;
    bool contains(uint16_t layer, uint16_t expert) const noexcept { return find(layer, expert) != nullptr; }

    // Reads one expert's 4 chip shards (each DS_EXPERT_PIECE bytes) into `chip_dsts[0..3]`.
    // Each pointer should be at least 512-byte aligned (4 KiB or 2 MiB recommended for O_DIRECT).
    // If `verify_checksum` is true, verifies all 4 chip 64-bit sums with `ds_ttmx_sum`.
    bool read_expert(uint16_t layer, uint16_t expert, uint8_t *chip_dsts[DS_NUM_CHIPS],
                     bool verify_checksum = true, std::string *err = nullptr) const;

  private:
    std::string path_;
    std::string identity_;
    int fd_ = -1;
    bool direct_io_ = false;
    std::vector<DsPackedEntry> entries_;
    int32_t lookup_[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS];
};

// Loads expert_use.npy ([40, 384] uint32) and computes per-expert selection probabilities.
bool ds_load_expert_use_npy(const std::string &path,
                            uint32_t out_counts[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS],
                            float out_share[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS] = nullptr,
                            std::string *err = nullptr);

// Returns all 40 * 384 = 15,360 expert keys sorted by descending usage count (tie-broken by (layer, expert)).
std::vector<DsExpertKey> ds_rank_experts_by_use(const uint32_t counts[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS]);

// Direct TtQb2Session::write_dram upload hook for one 4-bit MXFP4 expert across 4 chips x 8 DRAM channels.
// Page p (0..539) of chip c is written to channel (p % 8) at slot_dram_addr + (p / 8) * DS_EXPERT_PAGE.
template <typename SessionT>
inline void ds_upload_expert_to_slot(SessionT &session, uint64_t slot_dram_addr,
                                     const uint8_t *const chip_ptrs[DS_NUM_CHIPS]) {
    for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
        const uint8_t *base = chip_ptrs[chip];
        for (size_t p = 0u; p < DS_EXPERT_PAGES; ++p) {
            const uint32_t ch = static_cast<uint32_t>(p % DS_DRAM_CHANNELS);
            const uint64_t off = slot_dram_addr + uint64_t(p / DS_DRAM_CHANNELS) * DS_EXPERT_PAGE;
            session.write_dram(chip, ch, off, base + p * DS_EXPERT_PAGE, DS_EXPERT_PAGE);
        }
    }
}

struct DsExpertStoreStats {
    uint64_t hits = 0u;
    uint64_t misses = 0u;
    uint64_t evictions = 0u;
    uint64_t disk_reads = 0u;
    uint64_t uploads = 0u;
};

// Host hugepage expert cache + on-card LRU slot manager with ds_slot_table[40][384].
class DsExpertStore {
  public:
    // Optional upload callback: (slot_index, slot_dram_addr, chip_ptrs[4]).
    using UploadFn = std::function<void(uint32_t, uint64_t, const uint8_t *const[DS_NUM_CHIPS])>;

    DsExpertStore();
    ~DsExpertStore() = default;
    DsExpertStore(const DsExpertStore &) = delete;
    DsExpertStore &operator=(const DsExpertStore &) = delete;

    // Initializes host hugepage pool (`host_slots` experts) and on-card slot table (`card_slots` slots).
    // `slot_dram_base`: base GDDR6 offset of slot 0; each slot occupies `slot_dram_stride` bytes per DRAM bank
    // (default: ceil(540 / 8) * 8704 = 68 * 8704 = 591,872 bytes per bank, aligned to 4 KiB = 593,920).
    bool init(uint32_t host_slots, uint32_t card_slots, uint64_t slot_dram_base = 0x10000000ull,
              uint64_t slot_dram_stride = 593920ull, bool populate_write = false, std::string *err = nullptr);

    void attach_packed_file(const DsPackedExpertsFile *packed) noexcept { packed_ = packed; }
    void set_upload_callback(UploadFn fn) { upload_fn_ = std::move(fn); }

    // Convenience: bind directly to a TtQb2Session via ds_upload_expert_to_slot.
    template <typename SessionT>
    void bind_session(SessionT &session) {
        upload_fn_ = [&session](uint32_t /*slot*/, uint64_t dram_addr,
                                const uint8_t *const chip_ptrs[DS_NUM_CHIPS]) {
            ds_upload_expert_to_slot(session, dram_addr, chip_ptrs);
        };
    }

    // Preloads up to `hot_slots` most-used experts (from expert_use.npy counts) into fixed on-card slots.
    // If `packed_` is attached and an expert is present in it, loads from packed file and invokes upload_fn_.
    // Returns number of hot experts pinned into fixed slots.
    size_t preload_hot_experts(const uint32_t counts[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS],
                               size_t hot_slots, bool load_bytes = false, std::string *err = nullptr);

    // Ensures all requested experts in `layer` are resident in on-card slots and increments their lease count.
    // Writes assigned slot indices to `out_slots[0..count-1]`.
    bool require(uint16_t layer, const uint16_t *experts, size_t count, uint32_t *out_slots,
                 std::string *err = nullptr);

    // Releases leases acquired by `require`.
    void release(uint16_t layer, const uint16_t *experts, size_t count) noexcept;

    // Direct access to the [40][384] DRAM address table (0 = not on cards; non-zero = slot DRAM address).
    const uint32_t (&slot_table() const noexcept)[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS] {
        return ds_slot_table_;
    }
    int32_t slot_of(uint16_t layer, uint16_t expert) const noexcept { return slot_of_[layer][expert]; }
    uint64_t slot_dram_address(uint32_t slot) const noexcept {
        return slot_dram_base_ + uint64_t(slot) * slot_dram_stride_;
    }

    // Host hugepage buffer access (for DMA pinning or direct inspection).
    DsHugeBuffer &host_pool() noexcept { return host_pool_; }
    const DsHugeBuffer &host_pool() const noexcept { return host_pool_; }
    void host_slot_ptrs(uint32_t host_slot, uint8_t *out_ptrs[DS_NUM_CHIPS]) noexcept;

    uint32_t host_slots() const noexcept { return host_slots_; }
    uint32_t card_slots() const noexcept { return card_slots_; }
    uint32_t fixed_count() const noexcept { return fixed_count_; }
    const DsExpertStoreStats &stats() const noexcept { return stats_; }

  private:
    struct CardSlotMeta {
        DsExpertKey key{};
        bool occupied = false;
        bool fixed = false;
        uint32_t lease_count = 0u;
        int32_t lru_prev = -1;
        int32_t lru_next = -1;
    };

    struct HostSlotMeta {
        DsExpertKey key{};
        bool occupied = false;
        int32_t lru_prev = -1;
        int32_t lru_next = -1;
    };

    void card_lru_remove(uint32_t slot) noexcept;
    void card_lru_push_mru(uint32_t slot) noexcept;
    int32_t card_evict_lru() noexcept;

    void host_lru_remove(uint32_t hslot) noexcept;
    void host_lru_push_mru(uint32_t hslot) noexcept;
    int32_t ensure_in_host(uint16_t layer, uint16_t expert, std::string *err);

    uint32_t host_slots_ = 0u;
    uint32_t card_slots_ = 0u;
    uint32_t fixed_count_ = 0u;
    uint64_t slot_dram_base_ = 0u;
    uint64_t slot_dram_stride_ = 0u;

    DsHugeBuffer host_pool_;
    size_t host_chip_stride_ = 0u;

    const DsPackedExpertsFile *packed_ = nullptr;
    UploadFn upload_fn_;

    uint32_t ds_slot_table_[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS];
    int32_t slot_of_[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS];
    int32_t host_of_[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS];

    std::vector<CardSlotMeta> card_meta_;
    std::vector<uint32_t> card_free_;
    int32_t card_lru_head_ = -1; // LRU (oldest)
    int32_t card_lru_tail_ = -1; // MRU (newest)

    std::vector<HostSlotMeta> host_meta_;
    std::vector<uint32_t> host_free_;
    int32_t host_lru_head_ = -1;
    int32_t host_lru_tail_ = -1;

    DsExpertStoreStats stats_{};
};

} // namespace ds
