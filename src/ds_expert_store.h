// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// 4-bit MXFP4 expert store: hugepage-aligned host memory, packed experts.bin reader,
// expert_use.npy loader, LRU on-card slot manager, KMD PIN_PAGES DMA, and TtQb2Session DRAM upload hooks.
#pragma once

#include "ds_config.h"

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

class TtQb2Session;

namespace ds {

class DsSafetensors;
class DsCpuExperts;

// Exact 64-bit checksum matching ttmx/models/deepseek_v41/expert_pack.c:ttmx_sum.
// `words` must be a multiple of 8 (for one chip shard: DS_EXPERT_PIECE / 8 == 587,520).
uint64_t ds_ttmx_sum(const uint64_t *data, size_t words) noexcept;

// Exact 4-bit MXFP4 page packer matching expert_pack.c:ttmx_pack.
void ds_ttmx_pack(const uint64_t *weights, const uint8_t *scales, const int32_t *from,
                  const int32_t *scale_from, uint8_t *to, size_t pages) noexcept;

// Packs one routed MXFP4 expert directly from checkpoint safetensors into 4 chip shards
// (540 * 8,704 B each), bit-exact with experts.bin / store.py::Packer.pack.
// `stack` is "layers" (main model: 40 layers x 384 experts) or "mtp" (DSpark: 3 layers x 128 experts).
bool ds_pack_expert_from_safetensors(const DsSafetensors &sf, uint16_t layer, uint16_t expert,
                                     uint8_t *chip_dsts[DS_NUM_CHIPS], std::string *err = nullptr,
                                     const char *stack = "layers");

// Packs one routed MXFP4 expert directly from 6 raw DDR5-pinned weight/scale pointers into 4 chip shards
// (540 * 8,704 B each), bit-exact with ds_pack_expert_from_safetensors / experts.bin (zero NVMe I/O).
bool ds_pack_expert_from_raw_ptrs(const uint8_t *w1_nib, const uint8_t *w1_sc,
                                  const uint8_t *w3_nib, const uint8_t *w3_sc,
                                  const uint8_t *w2_nib, const uint8_t *w2_sc,
                                  uint8_t *chip_dsts[DS_NUM_CHIPS]) noexcept;

// Stage-9B: Packs all 4 chips from DDR5 raw pointers (using `raw_scratch_4chip` of 4 * DS_EXPERT_STEP bytes)
// AND stages all 4 chips into `banks_out_4chip` (4 * DS_EXPERT_CHIP_STAGING_BYTES bytes, ready for zero-CPU upload).
bool ds_prepack_expert_all_chips_banks(const uint8_t *w1_nib, const uint8_t *w1_sc,
                                       const uint8_t *w3_nib, const uint8_t *w3_sc,
                                       const uint8_t *w2_nib, const uint8_t *w2_sc,
                                       uint8_t *raw_scratch_4chip,
                                       uint8_t *banks_out_4chip) noexcept;

// Stage-13C: 1-pass AVX2 pack directly into 4 separate per-chip staging buffers (e.g. per-chip HostDmaBuf).
bool ds_prepack_expert_to_chip_ptrs(const uint8_t *w1_nib, const uint8_t *w1_sc,
                                    const uint8_t *w3_nib, const uint8_t *w3_sc,
                                    const uint8_t *w2_nib, const uint8_t *w2_sc,
                                    uint8_t *const chip_banks_out[DS_NUM_CHIPS]) noexcept;

// Stage-25: 1-pass K-NF2 packers from row-major DDR5 K-NF2 weight/scale pointers into 8-channel
// bank-striped 5,120 B/page K-NF2 staging buffers (2,785,280 B/chip).
bool ds_prepack_nf2_expert_all_chips_banks(const uint8_t *w1_q2, const uint8_t *w1_sc,
                                           const uint8_t *w3_q2, const uint8_t *w3_sc,
                                           const uint8_t *w2_q2, const uint8_t *w2_sc,
                                           uint8_t *banks_out_4chip) noexcept;

bool ds_prepack_nf2_expert_to_chip_ptrs(const uint8_t *w1_q2, const uint8_t *w1_sc,
                                        const uint8_t *w3_q2, const uint8_t *w3_sc,
                                        const uint8_t *w2_q2, const uint8_t *w2_sc,
                                        uint8_t *const chip_banks_out[DS_NUM_CHIPS]) noexcept;

// Stage-25: Reads one routed MXFP4 expert from safetensors (via ::pread + POSIX_FADV_DONTNEED),
// quantizes to 2.5-bit K-NF2, and packs all 4 chips into `banks_out_4chip` (4 * DS_NF2_CHIP_STAGING_BYTES).
bool ds_pack_nf2_expert_banks_from_safetensors(const DsSafetensors &sf, uint16_t layer, uint16_t expert,
                                               uint8_t *banks_out_4chip, std::string *err = nullptr);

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

// Per-bank coalescing geometry for 8-channel striped MXFP4 expert upload (Stage-7A2 pre-staged BFP4_b):
//   ch = 0..3 receive 68 pages (68 * 9,216 = 626,688 B, already 4 KiB aligned)
//   ch = 4..7 receive 67 pages (67 * 9,216 = 617,472 B)
inline constexpr size_t DS_EXPERT_BANK_MAX_PAGES =
    (DS_EXPERT_PAGES + DS_DRAM_CHANNELS - 1u) / DS_DRAM_CHANNELS; // 68
inline constexpr size_t DS_EXPERT_BANK_STRIDE = DS_EXPERT_BANK_MAX_PAGES * DS_EXPERT_DRAM_PAGE; // 626,688 B
inline constexpr size_t DS_EXPERT_CHIP_STAGING_BYTES = DS_DRAM_CHANNELS * DS_EXPERT_BANK_STRIDE; // 5,013,504 B

// Stage-25: Per-bank coalescing geometry for 2.5-bit K-NF2 expert slots (5,120 B/page):
//   ch = 0..3 receive 68 pages (68 * 5,120 = 348,160 B = 85 * 4 KiB, already 4 KiB aligned)
//   ch = 4..7 receive 67 pages (67 * 5,120 = 343,040 B)
inline constexpr size_t DS_NF2_BANK_STRIDE = DS_EXPERT_BANK_MAX_PAGES * DS_NF2_DRAM_PAGE; // 348,160 B
inline constexpr size_t DS_NF2_CHIP_STAGING_BYTES = DS_DRAM_CHANNELS * DS_NF2_BANK_STRIDE; // 2,785,280 B

constexpr size_t ds_expert_bank_pages(uint32_t ch) noexcept {
    return (ch < (DS_EXPERT_PAGES % DS_DRAM_CHANNELS)) ? DS_EXPERT_BANK_MAX_PAGES : (DS_EXPERT_BANK_MAX_PAGES - 1u);
}

// Pre-stages one raw 8,704 B MXFP4 page ([8192 B nibbles | 512 B scales]) into a 9,216 B
// ready-to-unpack 16 x 576 B BFP4_b page (layout_mode1=false for pages 0..519, true for pages 520..539).
void ds_stage_mxfp4_page(const uint8_t *raw_page, uint8_t *staged_page, bool layout_mode1) noexcept;

// Reorders and pre-stages one chip's 540 raw 8,704 B MXFP4 pages into 8 contiguous per-bank slices of
// 9,216 B BFP4_b pages at `chip_bank_buf`, where bank `ch` starts at `chip_bank_buf + ch * DS_EXPERT_BANK_STRIDE`.
void ds_pack_expert_chip_banks(const uint8_t *chip_src, uint8_t *chip_bank_buf) noexcept;

// Persistent 4-thread chip worker pool (1 thread per chip r=0..3) with 2 MiB hugepage staging buffers.
// Avoids thread-spawn overhead on hot decode/upload paths while parallelizing across all 4 PCIe links.
class DsChipUploadPool {
  public:
    DsChipUploadPool();
    ~DsChipUploadPool();
    DsChipUploadPool(const DsChipUploadPool &) = delete;
    DsChipUploadPool &operator=(const DsChipUploadPool &) = delete;

    // Runs `fn(chip, chip_staging_buf)` across chips 0..3 in parallel (when `parallel == true`) or sequentially.
    // `chip_staging_buf` points to a 2 MiB-aligned hugepage region of at least DS_EXPERT_CHIP_STAGING_BYTES.
    // Any exception thrown on a worker thread is captured and rethrown on the caller thread.
    void run_4chip(bool parallel, const std::function<void(uint32_t chip, uint8_t *chip_staging)> &fn);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Process-wide persistent 4-chip upload pool (lazily initialized on first use).
DsChipUploadPool &ds_chip_upload_pool();

// Returns true when `session.write_dram(r, ...)` is safe to invoke concurrently across chips r=0..3.
// On silicon (TtQb2Session::is_silicon() == true), each chip has an independent BAR4 WC mapping;
// on ttsim (is_silicon() == false), libttsim.so calls are serialized for safety.
template <typename SessionT>
inline bool ds_session_parallel_dram_safe(const SessionT &session) noexcept {
    if constexpr (requires { { session.is_silicon() } -> std::convertible_to<bool>; }) {
        return static_cast<bool>(session.is_silicon());
    } else {
        return true;
    }
}

// Accelerated 4-chip parallel + per-bank coalesced TtQb2Session::write_dram upload hook for one
// 4-bit MXFP4 expert across 4 chips x 8 DRAM channels.
// Each chip worker packs its 540 pages into 8 contiguous hugepage bank buffers (68/67 pages = 592/583 KiB)
// and issues only 8 large write_dram calls (32 total across 4 chips in parallel, vs 2,160 tiny serial writes).
template <typename SessionT>
inline void ds_upload_expert_to_slot(SessionT &session, uint64_t slot_dram_addr,
                                     const uint8_t *const chip_ptrs[DS_NUM_CHIPS]) {
    const bool parallel = ds_session_parallel_dram_safe(session);
    ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t *chip_staging) {
        ds_pack_expert_chip_banks(chip_ptrs[chip], chip_staging);
        for (uint32_t ch = 0u; ch < DS_DRAM_CHANNELS; ++ch) {
            const size_t bytes = ds_expert_bank_pages(ch) * DS_EXPERT_DRAM_PAGE;
            session.write_dram(chip, ch, slot_dram_addr, chip_staging + size_t(ch) * DS_EXPERT_BANK_STRIDE, bytes);
        }
        if constexpr (requires(uint32_t &f) { session.read_dram(chip, 0u, slot_dram_addr, &f, sizeof(f)); }) {
            uint32_t fence_u32 = 0u;
            session.read_dram(chip, 0u, slot_dram_addr, &fence_u32, sizeof(fence_u32));
        }
    });
}

// Stage-9B + Stage-25: Zero-CPU-packing 4-chip parallel DRAM upload from a pre-staged 4-chip bank buffer.
// Automatically handles both lossless MXFP4 (bit 0 == 0, 5,013,504 B/chip) and K-NF2 (bit 0 == 1, 2,785,280 B/chip).
template <typename SessionT>
inline void ds_upload_prepacked_banks_to_slot(SessionT &session, uint64_t slot_dram_addr,
                                              const uint8_t *all_chips_banks) {
    const bool is_nf2 = (slot_dram_addr & 1ull) != 0ull;
    const uint64_t raw_addr = slot_dram_addr & ~3ull;
    const size_t chip_bytes = is_nf2 ? DS_NF2_CHIP_STAGING_BYTES : DS_EXPERT_CHIP_STAGING_BYTES;
    const size_t bank_stride = is_nf2 ? DS_NF2_BANK_STRIDE : DS_EXPERT_BANK_STRIDE;
    const size_t page_bytes = is_nf2 ? DS_NF2_DRAM_PAGE : DS_EXPERT_DRAM_PAGE;
    const bool parallel = ds_session_parallel_dram_safe(session);
    ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*chip_staging*/) {
        const uint8_t *chip_banks = all_chips_banks + size_t(chip) * chip_bytes;
        for (uint32_t ch = 0u; ch < DS_DRAM_CHANNELS; ++ch) {
            const size_t bytes = ds_expert_bank_pages(ch) * page_bytes;
            session.write_dram(chip, ch, raw_addr, chip_banks + size_t(ch) * bank_stride, bytes);
        }
        if constexpr (requires(uint32_t &f) { session.read_dram(chip, 0u, raw_addr, &f, sizeof(f)); }) {
            uint32_t fence_u32 = 0u;
            session.read_dram(chip, 0u, raw_addr, &fence_u32, sizeof(fence_u32));
        }
    });
}

struct DsExpertStoreStats {
    uint64_t hits = 0u;
    uint64_t misses = 0u;
    uint64_t host_hits = 0u;
    uint64_t evictions = 0u;
    uint64_t disk_reads = 0u;
    uint64_t uploads = 0u;
    uint64_t pack_ns = 0u;
    uint64_t dma_ns = 0u;
};

// Serialized resident slot mapping for Stage-14B persistent NVMe weight cache.
struct DsCachedExpertSlot {
    uint16_t layer = 0u;
    uint16_t expert = 0u;
    uint32_t slot_idx = 0u;
    uint32_t is_fixed = 0u; // 1 = fixed/pinned slot, 0 = dynamic LRU slot (ordered LRU -> MRU)
};

// Host hugepage expert cache + on-card LRU slot manager with ds_slot_table[40][384].
class DsExpertStore {
  public:
    // Optional upload callback: (slot_index, slot_dram_addr, chip_ptrs[4]).
    using UploadFn = std::function<void(uint32_t, uint64_t, const uint8_t *const[DS_NUM_CHIPS])>;
    // Optional pre-staged banks upload callback: (slot_index, slot_dram_addr, all_chips_banks).
    using UploadBanksFn = std::function<void(uint32_t, uint64_t, const uint8_t *)>;
    // Stage-22A: Optional pre-eviction callback invoked BEFORE clearing ds_slot_table_[layer][expert] = 0
    // (e.g. to guarantee the evicted GDDR6 expert is pinned in the exclusive DDR5 hugepage arena).
    using EvictPrepareFn = std::function<void(uint16_t layer, uint16_t expert)>;
    // Stage-24: Optional predicate reporting whether (layer, expert) already has a DDR5-pinned copy,
    // allowing card_evict_lru() to prefer zero-cost evictions over NVMe repin stalls!
    using IsDdr5PinnedFn = std::function<bool(uint16_t layer, uint16_t expert)>;

    DsExpertStore();
    ~DsExpertStore() = default;
    DsExpertStore(const DsExpertStore &) = delete;
    DsExpertStore &operator=(const DsExpertStore &) = delete;

    // Initializes host hugepage pool (`host_slots` experts) and on-card slot table (`card_slots` slots).
    // `slot_dram_base`: base GDDR6 offset of slot 0; each slot occupies `slot_dram_stride` bytes per DRAM bank
    // (default: ceil(540 / 8) * 9216 = 68 * 9216 = 626,688 bytes per bank, already 4 KiB aligned).
    bool init(uint32_t host_slots, uint32_t card_slots, uint64_t slot_dram_base = 0x10000000ull,
              uint64_t slot_dram_stride = DS_EXPERT_BANK_STRIDE, bool populate_write = false,
              std::string *err = nullptr);

    // Stage-25: Initializes a dual-pool GDDR6 expert store inside `total_pool_bank_bytes`:
    //   slots [0 .. fixed_mxfp4_slots - 1]         : lossless MXFP4 (626,688 B/bank, bit 0 == 0)
    //   slots [fixed_mxfp4_slots .. card_slots - 1]: 2.5-bit K-NF2 (348,160 B/bank, bit 0 == 1)
    bool init_hybrid_nf2(uint32_t fixed_mxfp4_slots, uint64_t pool_dram_base, uint64_t total_pool_bank_bytes,
                         std::string *err = nullptr);

    bool is_hybrid_nf2() const noexcept { return hybrid_nf2_; }
    uint32_t hybrid_mxfp4_slots() const noexcept { return hybrid_mxfp4_slots_; }

    void attach_packed_file(const DsPackedExpertsFile *packed) noexcept { packed_ = packed; }
    void attach_safetensors(const DsSafetensors *sf) noexcept { sf_ = sf; }
    void set_upload_callback(UploadFn fn) { upload_fn_ = std::move(fn); }
    void set_upload_banks_callback(UploadBanksFn fn) { upload_banks_fn_ = std::move(fn); }
    void set_evict_prepare_callback(EvictPrepareFn fn) { evict_prepare_fn_ = std::move(fn); }
    void set_is_ddr5_pinned_callback(IsDdr5PinnedFn fn) { is_ddr5_pinned_fn_ = std::move(fn); }

    // Stage-24: Peeks the oldest unpinned dynamic LRU expert within `max_scan` entries of card_lru_head_
    // so spare DSpark dead-window milliseconds can pre-repin it in DDR5 off the critical path.
    bool peek_first_unpinned_lru(uint16_t &out_layer, uint16_t &out_expert, uint32_t max_scan = 128u) const noexcept;

    // Convenience: bind directly to a TtQb2Session via ds_upload_expert_to_slot + ds_upload_prepacked_banks_to_slot.
    template <typename SessionT>
    void bind_session(SessionT &session) {
        upload_fn_ = [&session](uint32_t /*slot*/, uint64_t dram_addr,
                                const uint8_t *const chip_ptrs[DS_NUM_CHIPS]) {
            ds_upload_expert_to_slot(session, dram_addr, chip_ptrs);
        };
        upload_banks_fn_ = [&session](uint32_t /*slot*/, uint64_t dram_addr,
                                      const uint8_t *all_chips_banks) {
            ds_upload_prepacked_banks_to_slot(session, dram_addr, all_chips_banks);
        };
    }

    // Preloads up to `hot_slots` most-used experts (from expert_use.npy counts) into fixed on-card slots.
    // If `fill_total_slots > hot_slots`, also preloads the next `(fill_total_slots - hot_slots)` hottest
    // experts into non-fixed (evictable LRU) on-card slots so 100% of the GDDR6 pool is warm at startup.
    // When `load_bytes` is true, reads from `packed_` or packs from `sf_` in parallel across up to 16 CPU threads.
    // Returns total number of experts placed into on-card slots.
    size_t preload_hot_experts(const uint32_t counts[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS],
                               size_t hot_slots, bool load_bytes = false, std::string *err = nullptr,
                               size_t fill_total_slots = 0u);

    // Ensures all requested experts in `layer` are resident in on-card slots and increments their lease count.
    // Writes assigned slot indices to `out_slots[0..count-1]`.
    bool require(uint16_t layer, const uint16_t *experts, size_t count, uint32_t *out_slots,
                 std::string *err = nullptr);

    // Releases leases acquired by `require`.
    void release(uint16_t layer, const uint16_t *experts, size_t count) noexcept;

    // Stage-7C: Promotes a DDR5-pinned cold expert directly into a dynamic (non-fixed) GDDR6 LRU slot.
    // Packs all 4 chips in parallel from raw pointers into a persistent staging buffer and uploads via upload_fn_.
    // If already resident in GDDR6, touches its LRU position (if non-fixed) and returns true immediately.
    bool promote_from_raw_ptrs(uint16_t layer, uint16_t expert,
                               const uint8_t *w1_nib, const uint8_t *w1_sc,
                               const uint8_t *w3_nib, const uint8_t *w3_sc,
                               const uint8_t *w2_nib, const uint8_t *w2_sc,
                               std::string *err = nullptr);

    // Stage-9B: Uploads a pre-packed, pre-staged 4-chip bank buffer (`4 * DS_EXPERT_CHIP_STAGING_BYTES`) into a
    // dynamic (non-fixed) GDDR6 LRU slot with ZERO CPU packing on the caller thread (~0.8-1.0 ms total!).
    // If already resident in GDDR6, touches its LRU position (if non-fixed) and returns true immediately.
    bool upload_prepacked_banks(uint16_t layer, uint16_t expert, const uint8_t *all_chips_banks,
                                std::string *err = nullptr);

    // Stage-13C: Allocates/evicts a dynamic (non-fixed) GDDR6 LRU slot for (layer, expert) without host-side
    // write_dram, returning the target GDDR6 slot_dram_addr for device-initiated PCIe NOC-DMA pull.
    // If already resident in GDDR6, touches its LRU position and sets `already_resident_out = true`.
    bool allocate_slot_for_device_pull(uint16_t layer, uint16_t expert, uint32_t &slot_dram_addr_out,
                                       bool *already_resident_out = nullptr, std::string *err = nullptr);

    // Stage-19A: Permanently reserves the top `count` dynamic (non-fixed) slots [card_slots_ - count .. card_slots_ - 1]
    // as a dedicated scratch ring for ColdExpertStreamer, detaching them from card_lru_, card_free_, slot_of_, and
    // ds_slot_table_ so the remaining resident LRU pool stays 100% warm and un-thrashed.
    // Returns the base slot index (`card_slots_ - count`), or `UINT32_MAX` on failure.
    uint32_t reserve_stream_scratch_slots(uint32_t count) noexcept;

    // Stage-20A: Converts up to `unlock_count` least-frequently-used fixed slots (highest fixed slot indices,
    // keeping their already-loaded GDDR6 weights warm in place!) into dynamic LRU slots at the MRU tail of
    // card_lru_ (preserving monotonic hotness order from LRU head -> MRU tail without invalidating NVMe weight cache).
    // Returns the number of fixed slots converted to dynamic LRU.
    uint32_t unlock_tail_fixed_to_dynamic(uint32_t unlock_count) noexcept;

    // Moves a non-fixed resident expert to the MRU end of the card LRU list (no-op if fixed or absent).
    void touch_lru(uint16_t layer, uint16_t expert) noexcept;

    // Returns true if (layer, expert) is currently pinned in a fixed (non-evictable) on-card slot.
    bool is_fixed(uint16_t layer, uint16_t expert) const noexcept;

    // Stage-14B: Export all resident on-card expert slots (fixed slots first, then dynamic slots in LRU->MRU order)
    // and restore them on warm boot without re-reading experts.bin or re-packing.
    std::vector<DsCachedExpertSlot> export_resident_slots() const;
    bool restore_cached_slots(const std::vector<DsCachedExpertSlot> &slots, std::string *err = nullptr);

    // Direct access to the [40][384] DRAM address table (0 = not on cards; non-zero = slot DRAM address).
    const uint32_t (&slot_table() const noexcept)[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS] {
        return ds_slot_table_;
    }
    int32_t slot_of(uint16_t layer, uint16_t expert) const noexcept { return slot_of_[layer][expert]; }
    uint64_t slot_dram_address(uint32_t slot) const noexcept {
        if (hybrid_nf2_ && slot >= hybrid_mxfp4_slots_) {
            return (hybrid_nf2_base_ + uint64_t(slot - hybrid_mxfp4_slots_) * DS_NF2_BANK_STRIDE) | 1ull;
        }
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
    bool hybrid_nf2_ = false;
    uint32_t hybrid_mxfp4_slots_ = 0u;
    uint64_t hybrid_nf2_base_ = 0u;

    DsHugeBuffer host_pool_;
    size_t host_chip_stride_ = 0u;
    DsHugeBuffer promote_buf_;

    const DsPackedExpertsFile *packed_ = nullptr;
    const DsSafetensors *sf_ = nullptr;
    UploadFn upload_fn_;
    UploadBanksFn upload_banks_fn_;
    EvictPrepareFn evict_prepare_fn_;
    IsDdr5PinnedFn is_ddr5_pinned_fn_;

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

// Stage-24: Default DDR5 hugepage arena capacity (10,624 experts = 186.02 GiB < 198.9 GiB MemFree => 0 swap!).
// Covers 100% of the ~9,972 non-resident experts plus a ~652-slot pre-pinned eviction cushion.
inline constexpr size_t DS_DEFAULT_DDR5_EXPERT_SLOTS = 10624u;

// Builds an exclusive-aware DDR5 pin order:
//   Pass 1: ALL non-resident experts (store.slot_table()[l][e] == 0) in descending hotness order.
//   Pass 2: Coldest evictable GDDR6 dynamic experts (reverse ranked order) up to `target_ddr5_slots`.
std::vector<std::pair<uint16_t, uint16_t>> ds_build_exclusive_ddr5_pin_order(
    const std::vector<DsExpertKey> &ranked, const DsExpertStore &store,
    size_t target_ddr5_slots = DS_DEFAULT_DDR5_EXPERT_SLOTS);

// Stage-22B: Zero-Contention Dead-Window Multi-Threaded Adaptive Expert Promoter.
// Records cold misses lock-free on the main thread, NEVER runs during DsCpuExperts::compute_layer(),
// and packs top-scored candidates in synchronous 2-expert x 4-chip (8-task) AVX2 micro-batches
// overlapped inside DSpark draft's 11-59 ms dead DDR5 window!
struct DsAdaptivePromoteStats {
    uint64_t packed_count = 0u;
    uint64_t promoted_count = 0u;
    double pack_ms = 0.0;
    double upload_ms = 0.0;
};

class DsAdaptivePromoter {
  public:
    DsAdaptivePromoter();
    ~DsAdaptivePromoter();
    DsAdaptivePromoter(const DsAdaptivePromoter &) = delete;
    DsAdaptivePromoter &operator=(const DsAdaptivePromoter &) = delete;

    bool init(const DsCpuExperts *cpu, uint32_t ready_cap = 48u, uint32_t num_threads = 8u,
              std::string *err = nullptr);
    void shutdown() noexcept;

    void set_disabled(bool disabled) noexcept;
    bool is_disabled() const noexcept;
    bool is_ready() const noexcept;
    size_t ready_buf_bytes() const noexcept;

    void reset_session() noexcept;
    void record_miss(uint16_t layer, uint16_t expert, uint32_t active_rows = 1u) noexcept;

    uint32_t ready_count() const noexcept;
    uint32_t candidate_count() const noexcept;
    bool was_promoted(uint16_t layer, uint16_t expert) const noexcept;

    // Packs up to `max_experts` highest-scored non-resident candidates (`miss_score >= min_score`)
    // in synchronous micro-batches of 2 experts (4 or 8 parallel (expert, chip) tasks across worker pool),
    // polling `stop_pred()` on the caller thread before each micro-batch so it stops immediately when
    // DSpark draft finishes on silicon. All workers are parked before returning (0 DDR5 contention!).
    uint32_t pack_top_candidates_until(const DsExpertStore &store, uint32_t max_experts, uint32_t min_score,
                                       const std::function<bool()> &stop_pred,
                                       DsAdaptivePromoteStats *stats_out = nullptr);

    // Uploads up to `max_uploads` ready pre-packed experts into `store` across all 4 PCIe links in parallel.
    // Stage-27: Optional `stop_pred` lets callers overlap promotion uploads inside DSpark's dead host window,
    // stopping cleanly before popping the next ready item as soon as DSpark finishes on silicon.
    bool flush_ready_to_store(DsExpertStore &store, uint32_t max_uploads,
                              DsAdaptivePromoteStats *stats_out = nullptr, std::string *err = nullptr,
                              const std::function<bool()> &stop_pred = {});

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ds
