// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ds_expert_store.h"
#include "ds_safetensors.h"

#include "../third_party/yyjson/yyjson.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#include "ioctl.h"
#pragma GCC diagnostic pop

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>

namespace ds {

namespace {

constexpr int kMadvPopulateWrite = 23; // Linux 5.14+ MADV_POPULATE_WRITE

inline uint64_t each_nibble(uint64_t n) noexcept {
    return 0x1111111111111111ull * n;
}

inline uint64_t pack_codes(uint64_t v) noexcept {
    v &= ((v & each_nibble(7u)) + each_nibble(7u)) | each_nibble(7u);
    const uint64_t swap = (v ^ (v >> 1u)) & (v >> 2u) & each_nibble(1u);
    return v ^ (swap * 3u);
}

inline uint64_t load_le64(const uint8_t *p) noexcept {
    uint64_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint16_t load_le16(const uint8_t *p) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t load_le32(const uint8_t *p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

size_t align_up(size_t x, size_t a) noexcept {
    return ((x + a - 1u) / a) * a;
}

} // namespace

uint64_t ds_ttmx_sum(const uint64_t *data, size_t words) noexcept {
    uint64_t sum[8]{};
    uint64_t sums[8]{};
    uint64_t all = words;
    for (size_t i = 0u; i < words; i += 8u) {
        for (int j = 0; j < 8; ++j) {
            sum[j] += data[i + size_t(j)];
            sums[j] += sum[j];
        }
    }
    for (int j = 0; j < 8; ++j) {
        all = (all ^ sum[j]) * 0x9E3779B97F4A7C15ull;
        all = ((all ^ (all >> 32u)) ^ sums[j]) * 0xD6E8FEB86659FD93ull;
        all ^= all >> 32u;
    }
    return all;
}

void ds_ttmx_pack(const uint64_t *weights, const uint8_t *scales, const int32_t *from,
                  const int32_t *scale_from, uint8_t *to, size_t pages) noexcept {
    for (size_t p = 0u; p < pages; ++p, from += 1024, scale_from += 512, to += DS_EXPERT_PAGE) {
        auto *values = reinterpret_cast<uint64_t *>(to);
        for (int i = 0; i < 1024; ++i) {
            values[i] = pack_codes(weights[from[i]]);
        }
        for (int i = 0; i < 512; ++i) {
            to[8192 + i] = static_cast<uint8_t>(scales[scale_from[i]] + 1u);
        }
    }
}

namespace {

// Cached exact store.py::layout() index tables (per-matrix offsets starting at 0 so each matrix
// can be packed directly from its safetensors mmap view with zero extra 18 MiB concatenation).
struct DsMxfp4PackLayout {
    std::array<std::vector<int32_t>, DS_NUM_CHIPS> w13_from;  // 180 * 1024
    std::array<std::vector<int32_t>, DS_NUM_CHIPS> w13_sfrom; // 180 * 512
    std::array<std::vector<int32_t>, DS_NUM_CHIPS> w2_from;   // 180 * 1024 (160 + 20)
    std::array<std::vector<int32_t>, DS_NUM_CHIPS> w2_sfrom;  // 180 * 512

    DsMxfp4PackLayout() {
        auto fill_tile = [](std::vector<int32_t> &vf, std::vector<int32_t> &sf, size_t page, uint32_t t,
                            uint32_t out_tile, uint32_t in_tile, uint32_t width_bytes, uint32_t scale_cols) {
            const size_t vbase = page * 1024u + size_t(t) * 64u;
            for (uint32_t face = 0u; face < 4u; ++face) {
                for (uint32_t row = 0u; row < 16u; ++row) {
                    const uint32_t line = 32u * out_tile + 16u * (face >> 1u) + row;
                    const uint32_t byte_off = line * width_bytes + 16u * in_tile + 8u * (face & 1u);
                    vf[vbase + size_t(face) * 16u + row] = static_cast<int32_t>(byte_off / 8u);
                }
            }
            const size_t sbase = page * 512u + size_t(t) * 32u;
            for (uint32_t row32 = 0u; row32 < 32u; ++row32) {
                sf[sbase + row32] = static_cast<int32_t>((32u * out_tile + row32) * scale_cols + in_tile);
            }
        };

        for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
            w13_from[chip].resize(180u * 1024u);
            w13_sfrom[chip].resize(180u * 512u);
            w2_from[chip].resize(180u * 1024u);
            w2_sfrom[chip].resize(180u * 512u);

            // w1 / w3: 180 pages (18 out_tiles x 10 pages of 16 in_tiles), shape [2304, 2560] B, scale [2304, 160]
            for (uint32_t p = 0u; p < 180u; ++p) {
                const uint32_t out_tile = 18u * chip + (p / 10u);
                const uint32_t in_base = 16u * (p % 10u);
                for (uint32_t t = 0u; t < 16u; ++t) {
                    fill_tile(w13_from[chip], w13_sfrom[chip], p, t, out_tile, in_base + t, 2560u, 160u);
                }
            }

            // w2 part 1: 160 pages (out_tile = q, in_tile = 18*chip + t), shape [5120, 1152] B, scale [5120, 72]
            for (uint32_t q = 0u; q < 160u; ++q) {
                for (uint32_t t = 0u; t < 16u; ++t) {
                    fill_tile(w2_from[chip], w2_sfrom[chip], q, t, q, 18u * chip + t, 1152u, 72u);
                }
            }

            // w2 part 2: 20 pages (out_tile = 8*r + t/2, in_tile = 18*chip + 16 + t%2)
            for (uint32_t r = 0u; r < 20u; ++r) {
                for (uint32_t t = 0u; t < 16u; ++t) {
                    fill_tile(w2_from[chip], w2_sfrom[chip], 160u + r, t, 8u * r + (t >> 1u),
                              18u * chip + 16u + (t & 1u), 1152u, 72u);
                }
            }
        }
    }
};

const DsMxfp4PackLayout &mxfp4_pack_layout() {
    static const DsMxfp4PackLayout layout;
    return layout;
}

} // namespace

bool ds_pack_expert_from_safetensors(const DsSafetensors &sf, uint16_t layer, uint16_t expert,
                                     uint8_t *chip_dsts[DS_NUM_CHIPS], std::string *err, const char *stack) {
    const bool is_mtp = (stack != nullptr && std::strcmp(stack, "mtp") == 0);
    const uint32_t max_layers = is_mtp ? DS_MTP_LAYERS : DS_NUM_LAYERS;
    const uint32_t max_experts = is_mtp ? DS_DSPARK_ROUTED_EXPERTS : DS_NUM_ROUTED_EXPERTS;
    if (stack == nullptr || layer >= max_layers || expert >= max_experts || chip_dsts == nullptr) {
        if (err) *err = "ds_pack_expert_from_safetensors: invalid arguments";
        return false;
    }
    const std::string base =
        std::string(stack) + "." + std::to_string(layer) + ".ffn.experts." + std::to_string(expert) + ".";
    const DsTensorView *w1 = sf.find(base + "w1.weight");
    const DsTensorView *s1 = sf.find(base + "w1.scale");
    const DsTensorView *w2 = sf.find(base + "w2.weight");
    const DsTensorView *s2 = sf.find(base + "w2.scale");
    const DsTensorView *w3 = sf.find(base + "w3.weight");
    const DsTensorView *s3 = sf.find(base + "w3.scale");
    if (!w1 || !s1 || !w2 || !s2 || !w3 || !s3) {
        if (err) *err = "ds_pack_expert_from_safetensors: missing tensor(s) under " + base;
        return false;
    }
    if (w1->nbytes != DS_EXPERT_WEIGHT_BYTES || w2->nbytes != DS_EXPERT_WEIGHT_BYTES ||
        w3->nbytes != DS_EXPERT_WEIGHT_BYTES || s1->nbytes != DS_EXPERT_SCALE_BYTES ||
        s2->nbytes != DS_EXPERT_SCALE_BYTES || s3->nbytes != DS_EXPERT_SCALE_BYTES) {
        if (err) *err = "ds_pack_expert_from_safetensors: unexpected tensor size under " + base;
        return false;
    }

    const DsMxfp4PackLayout &lay = mxfp4_pack_layout();
    const auto *w1_u64 = reinterpret_cast<const uint64_t *>(w1->data);
    const auto *w2_u64 = reinterpret_cast<const uint64_t *>(w2->data);
    const auto *w3_u64 = reinterpret_cast<const uint64_t *>(w3->data);

    for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
        if (chip_dsts[chip] == nullptr) {
            if (err) *err = "ds_pack_expert_from_safetensors: null chip_dsts entry";
            return false;
        }
        ds_ttmx_pack(w1_u64, s1->data, lay.w13_from[chip].data(), lay.w13_sfrom[chip].data(),
                     chip_dsts[chip] + 0u * DS_EXPERT_PAGE, 180u);
        ds_ttmx_pack(w3_u64, s3->data, lay.w13_from[chip].data(), lay.w13_sfrom[chip].data(),
                     chip_dsts[chip] + 180u * DS_EXPERT_PAGE, 180u);
        ds_ttmx_pack(w2_u64, s2->data, lay.w2_from[chip].data(), lay.w2_sfrom[chip].data(),
                     chip_dsts[chip] + 360u * DS_EXPERT_PAGE, 180u);
    }
    return true;
}

// --- DsHugeBuffer ---

DsHugeBuffer::~DsHugeBuffer() {
    release();
}

DsHugeBuffer::DsHugeBuffer(DsHugeBuffer &&other) noexcept
    : raw_(other.raw_),
      raw_size_(other.raw_size_),
      aligned_(other.aligned_),
      size_(other.size_),
      pinned_(other.pinned_),
      dma_iova_(other.dma_iova_),
      dma_noc_addr_(other.dma_noc_addr_) {
    other.raw_ = nullptr;
    other.raw_size_ = 0u;
    other.aligned_ = nullptr;
    other.size_ = 0u;
    other.pinned_ = false;
    other.dma_iova_ = 0u;
    other.dma_noc_addr_ = 0u;
}

DsHugeBuffer &DsHugeBuffer::operator=(DsHugeBuffer &&other) noexcept {
    if (this != &other) {
        release();
        raw_ = other.raw_;
        raw_size_ = other.raw_size_;
        aligned_ = other.aligned_;
        size_ = other.size_;
        pinned_ = other.pinned_;
        dma_iova_ = other.dma_iova_;
        dma_noc_addr_ = other.dma_noc_addr_;
        other.raw_ = nullptr;
        other.raw_size_ = 0u;
        other.aligned_ = nullptr;
        other.size_ = 0u;
        other.pinned_ = false;
        other.dma_iova_ = 0u;
        other.dma_noc_addr_ = 0u;
    }
    return *this;
}

bool DsHugeBuffer::allocate(size_t bytes, bool populate_write, std::string *err) {
    release();
    if (bytes == 0u) return true;

    const size_t alloc_size = bytes + DS_HUGE_PAGE;
    void *ptr = ::mmap(nullptr, alloc_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        if (err) *err = "mmap(MAP_ANONYMOUS) failed: " + std::string(std::strerror(errno));
        return false;
    }

    (void)::madvise(ptr, alloc_size, MADV_HUGEPAGE);
    (void)::madvise(ptr, alloc_size, MADV_DONTFORK);

    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned_addr = (addr + DS_HUGE_PAGE - 1u) & ~(uintptr_t(DS_HUGE_PAGE) - 1u);

    raw_ = static_cast<uint8_t *>(ptr);
    raw_size_ = alloc_size;
    aligned_ = reinterpret_cast<uint8_t *>(aligned_addr);
    size_ = bytes;

    if (populate_write) {
        if (::madvise(aligned_, size_, kMadvPopulateWrite) != 0 && errno != EINVAL) {
            if (err) *err = "madvise(MADV_POPULATE_WRITE) failed: " + std::string(std::strerror(errno));
            release();
            return false;
        }
    }
    return true;
}

void DsHugeBuffer::release() noexcept {
    if (raw_ != nullptr && raw_size_ > 0u) {
        (void)::madvise(raw_, raw_size_, MADV_DONTNEED);
        (void)::munmap(raw_, raw_size_);
    }
    raw_ = nullptr;
    raw_size_ = 0u;
    aligned_ = nullptr;
    size_ = 0u;
    pinned_ = false;
    dma_iova_ = 0u;
    dma_noc_addr_ = 0u;
}

bool DsHugeBuffer::pin_dma(int kmd_fd, bool read_only, uint64_t *out_iova, uint64_t *out_noc_addr,
                           std::string *err) {
    if (kmd_fd < 0 || aligned_ == nullptr || size_ == 0u) {
        if (err) *err = "pin_dma: invalid fd or empty buffer";
        return false;
    }
    if (pinned_) {
        if (out_iova) *out_iova = dma_iova_;
        if (out_noc_addr) *out_noc_addr = dma_noc_addr_;
        return true;
    }

    struct {
        struct tenstorrent_pin_pages_in in;
        struct tenstorrent_pin_pages_out_extended out;
    } req{};
    req.in.output_size_bytes = sizeof(req.out);
    req.in.flags = TENSTORRENT_PIN_PAGES_NOC_DMA | (read_only ? TENSTORRENT_PIN_PAGES_READ_ONLY : 0u);
    req.in.virtual_address = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(aligned_));
    req.in.size = static_cast<uint64_t>(size_);

    if (::ioctl(kmd_fd, TENSTORRENT_IOCTL_PIN_PAGES, &req) != 0) {
        if (err) *err = "TENSTORRENT_IOCTL_PIN_PAGES failed: " + std::string(std::strerror(errno));
        return false;
    }

    pinned_ = true;
    dma_iova_ = req.out.physical_address;
    dma_noc_addr_ = req.out.noc_address;
    if (out_iova) *out_iova = dma_iova_;
    if (out_noc_addr) *out_noc_addr = dma_noc_addr_;
    return true;
}

bool DsHugeBuffer::unpin_dma(int kmd_fd, std::string *err) {
    if (!pinned_) return true;
    if (kmd_fd < 0 || aligned_ == nullptr) {
        if (err) *err = "unpin_dma: invalid fd or buffer";
        return false;
    }

    struct tenstorrent_unpin_pages_in req{};
    req.virtual_address = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(aligned_));
    req.size = static_cast<uint64_t>(size_);

    if (::ioctl(kmd_fd, TENSTORRENT_IOCTL_UNPIN_PAGES, &req) != 0) {
        if (err) *err = "TENSTORRENT_IOCTL_UNPIN_PAGES failed: " + std::string(std::strerror(errno));
        return false;
    }
    pinned_ = false;
    dma_iova_ = 0u;
    dma_noc_addr_ = 0u;
    return true;
}

// --- DsPackedExpertsFile ---

DsPackedExpertsFile::DsPackedExpertsFile() {
    std::memset(lookup_, -1, sizeof(lookup_));
}

DsPackedExpertsFile::~DsPackedExpertsFile() {
    close();
}

void DsPackedExpertsFile::close() noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    direct_io_ = false;
    path_.clear();
    identity_.clear();
    entries_.clear();
    std::memset(lookup_, -1, sizeof(lookup_));
}

bool DsPackedExpertsFile::open(const std::string &path, const std::string &expected_identity, std::string *err) {
    close();

    int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    bool direct = true;
    if (fd < 0 && (errno == EINVAL || errno == EOPNOTSUPP)) {
        fd = ::open(path.c_str(), O_RDONLY);
        direct = false;
    }
    if (fd < 0) {
        if (err) *err = "open(" + path + ") failed: " + std::strerror(errno);
        return false;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0 || static_cast<uint64_t>(st.st_size) < DS_PACKED_HEAD_BYTES) {
        if (err) *err = "fstat(" + path + ") failed or file smaller than 4 MiB header";
        ::close(fd);
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);

    DsHugeBuffer head;
    if (!head.allocate(DS_PACKED_HEAD_BYTES, false, err)) {
        ::close(fd);
        return false;
    }

    const ssize_t got = ::pread(fd, head.data(), DS_PACKED_HEAD_BYTES, 0);
    if (got != static_cast<ssize_t>(DS_PACKED_HEAD_BYTES)) {
        if (err) *err = "pread header from " + path + " failed: " + std::strerror(errno);
        ::close(fd);
        return false;
    }

    const uint64_t json_len = load_le64(head.data());
    if (json_len == 0u || json_len > DS_PACKED_HEAD_BYTES - 40u) {
        if (err) *err = "invalid header json_len in " + path;
        ::close(fd);
        return false;
    }

    uint8_t digest[32];
    DsSha256 sha;
    sha.update(head.data() + 40u, static_cast<size_t>(json_len));
    sha.finish(digest);
    if (std::memcmp(digest, head.data() + 8u, 32u) != 0) {
        if (err) *err = "header SHA-256 mismatch in " + path + " (damaged or unfinished)";
        ::close(fd);
        return false;
    }

    yyjson_doc *doc = yyjson_read(reinterpret_cast<const char *>(head.data() + 40u), static_cast<size_t>(json_len), 0);
    if (doc == nullptr) {
        if (err) *err = "yyjson_read failed on experts.bin header";
        ::close(fd);
        return false;
    }

    yyjson_val *root = yyjson_doc_get_root(doc);
    yyjson_val *vckpt = yyjson_obj_get(root, "checkpoint");
    yyjson_val *vexp = yyjson_obj_get(root, "experts");
    yyjson_val *vsums = yyjson_obj_get(root, "sums");
    if (!yyjson_is_str(vckpt) || !yyjson_is_arr(vexp) || !yyjson_is_arr(vsums)) {
        yyjson_doc_free(doc);
        ::close(fd);
        if (err) *err = "missing checkpoint/experts/sums keys in experts.bin header";
        return false;
    }

    const std::string ckpt_id = yyjson_get_str(vckpt);
    if (!expected_identity.empty() && ckpt_id != expected_identity) {
        yyjson_doc_free(doc);
        ::close(fd);
        if (err) *err = "experts.bin checkpoint identity mismatch: got " + ckpt_id + ", expected " + expected_identity;
        return false;
    }

    const size_t n_exp = yyjson_arr_size(vexp);
    const size_t n_sums = yyjson_arr_size(vsums);
    if (n_exp != n_sums) {
        yyjson_doc_free(doc);
        ::close(fd);
        if (err) *err = "experts/sums array length mismatch in experts.bin";
        return false;
    }

    const uint64_t expected_size = uint64_t(DS_PACKED_HEAD_BYTES) + uint64_t(n_exp) * uint64_t(DS_EXPERT_BYTES);
    if (file_size != expected_size) {
        yyjson_doc_free(doc);
        ::close(fd);
        if (err) {
            *err = "experts.bin size mismatch: got " + std::to_string(file_size) +
                   ", expected " + std::to_string(expected_size);
        }
        return false;
    }

    entries_.reserve(n_exp);
    yyjson_arr_iter eit = yyjson_arr_iter_with(vexp);
    yyjson_arr_iter sit = yyjson_arr_iter_with(vsums);
    for (size_t i = 0u; i < n_exp; ++i) {
        yyjson_val *ek = yyjson_arr_iter_next(&eit);
        yyjson_val *sv = yyjson_arr_iter_next(&sit);
        if (!yyjson_is_arr(ek) || yyjson_arr_size(ek) != 2u ||
            !yyjson_is_arr(sv) || yyjson_arr_size(sv) != DS_NUM_CHIPS) {
            yyjson_doc_free(doc);
            ::close(fd);
            close();
            if (err) *err = "malformed expert entry at index " + std::to_string(i);
            return false;
        }
        const uint64_t layer = yyjson_get_uint(yyjson_arr_get(ek, 0u));
        const uint64_t expert = yyjson_get_uint(yyjson_arr_get(ek, 1u));
        if (layer >= DS_NUM_LAYERS || expert >= DS_NUM_ROUTED_EXPERTS) {
            yyjson_doc_free(doc);
            ::close(fd);
            close();
            if (err) *err = "out-of-range expert key at index " + std::to_string(i);
            return false;
        }

        DsPackedEntry entry;
        entry.key.layer = static_cast<uint16_t>(layer);
        entry.key.expert = static_cast<uint16_t>(expert);
        entry.file_index = static_cast<uint32_t>(i);
        for (uint32_t c = 0u; c < DS_NUM_CHIPS; ++c) {
            entry.sums[c] = yyjson_get_uint(yyjson_arr_get(sv, c));
        }
        lookup_[layer][expert] = static_cast<int32_t>(i);
        entries_.push_back(entry);
    }

    yyjson_doc_free(doc);
    fd_ = fd;
    direct_io_ = direct;
    path_ = path;
    identity_ = ckpt_id;
    return true;
}

const DsPackedEntry *DsPackedExpertsFile::find(uint16_t layer, uint16_t expert) const noexcept {
    if (layer >= DS_NUM_LAYERS || expert >= DS_NUM_ROUTED_EXPERTS) return nullptr;
    const int32_t idx = lookup_[layer][expert];
    return idx < 0 ? nullptr : &entries_[static_cast<size_t>(idx)];
}

bool DsPackedExpertsFile::read_expert(uint16_t layer, uint16_t expert, uint8_t *chip_dsts[DS_NUM_CHIPS],
                                      bool verify_checksum, std::string *err) const {
    if (fd_ < 0) {
        if (err) *err = "packed experts file is not open";
        return false;
    }
    const DsPackedEntry *entry = find(layer, expert);
    if (entry == nullptr) {
        if (err) *err = "expert (" + std::to_string(layer) + ", " + std::to_string(expert) + ") not in packed file";
        return false;
    }

    const off_t offset = static_cast<off_t>(uint64_t(DS_PACKED_HEAD_BYTES) +
                                            uint64_t(entry->file_index) * uint64_t(DS_EXPERT_BYTES));

    // If the 4 chip buffers are contiguous, a single pread is 4096-byte aligned in both length and offset.
    const bool contiguous = (chip_dsts[1] == chip_dsts[0] + DS_EXPERT_PIECE) &&
                            (chip_dsts[2] == chip_dsts[0] + 2u * DS_EXPERT_PIECE) &&
                            (chip_dsts[3] == chip_dsts[0] + 3u * DS_EXPERT_PIECE);

    ssize_t got = -1;
    if (contiguous) {
        got = ::pread(fd_, chip_dsts[0], DS_EXPERT_BYTES, offset);
    } else {
        struct iovec iov[DS_NUM_CHIPS];
        for (uint32_t c = 0u; c < DS_NUM_CHIPS; ++c) {
            iov[c].iov_base = chip_dsts[c];
            iov[c].iov_len = DS_EXPERT_PIECE;
        }
        got = ::preadv(fd_, iov, static_cast<int>(DS_NUM_CHIPS), offset);
    }

    if (got != static_cast<ssize_t>(DS_EXPERT_BYTES)) {
        if (err) {
            *err = "preadv expert (" + std::to_string(layer) + ", " + std::to_string(expert) +
                   ") returned " + std::to_string(got) + " (errno=" + std::strerror(errno) + ")";
        }
        return false;
    }

    if (verify_checksum) {
        static_assert((DS_EXPERT_PIECE % 64u) == 0u, "DS_EXPERT_PIECE must be a multiple of 8 uint64 words");
        const size_t words = DS_EXPERT_PIECE / sizeof(uint64_t);
        for (uint32_t c = 0u; c < DS_NUM_CHIPS; ++c) {
            const uint64_t actual = ds_ttmx_sum(reinterpret_cast<const uint64_t *>(chip_dsts[c]), words);
            if (actual != entry->sums[c]) {
                if (err) {
                    *err = "checksum mismatch for expert (" + std::to_string(layer) + ", " +
                           std::to_string(expert) + ") chip " + std::to_string(c) + ": got " +
                           std::to_string(actual) + ", expected " + std::to_string(entry->sums[c]);
                }
                return false;
            }
        }
    }

    return true;
}

// --- expert_use.npy loader ---

bool ds_load_expert_use_npy(const std::string &path,
                            uint32_t out_counts[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS],
                            float out_share[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS],
                            std::string *err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "open(" + path + ") failed: " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 16) {
        ::close(fd);
        if (err) *err = "fstat(" + path + ") failed or file too small";
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(st.st_size));
    const ssize_t n = ::pread(fd, buf.data(), buf.size(), 0);
    ::close(fd);
    if (n != static_cast<ssize_t>(buf.size())) {
        if (err) *err = "short read on " + path;
        return false;
    }

    static constexpr uint8_t kMagic[6] = {0x93u, 'N', 'U', 'M', 'P', 'Y'};
    if (std::memcmp(buf.data(), kMagic, 6u) != 0) {
        if (err) *err = "invalid .npy magic in " + path;
        return false;
    }
    const uint8_t major = buf[6];
    size_t hdr_len = 0u;
    size_t data_off = 0u;
    if (major == 1u) {
        hdr_len = load_le16(buf.data() + 8u);
        data_off = 10u + hdr_len;
    } else if (major == 2u || major == 3u) {
        hdr_len = load_le32(buf.data() + 8u);
        data_off = 12u + hdr_len;
    } else {
        if (err) *err = "unsupported .npy version in " + path;
        return false;
    }
    if (data_off > buf.size()) {
        if (err) *err = "truncated .npy header in " + path;
        return false;
    }

    const std::string_view hdr(reinterpret_cast<const char *>(buf.data() + (data_off - hdr_len)), hdr_len);
    if (hdr.find("'<u4'") == std::string_view::npos && hdr.find("\"<u4\"") == std::string_view::npos) {
        if (err) *err = "expected <u4 dtype in " + path;
        return false;
    }
    if (hdr.find("(40, 384)") == std::string_view::npos) {
        if (err) *err = "expected shape (40, 384) in " + path;
        return false;
    }

    constexpr size_t kExpectedBytes = size_t(DS_NUM_LAYERS) * size_t(DS_NUM_ROUTED_EXPERTS) * sizeof(uint32_t);
    if (buf.size() - data_off < kExpectedBytes) {
        if (err) *err = "truncated payload in " + path;
        return false;
    }

    std::memcpy(out_counts, buf.data() + data_off, kExpectedBytes);
    if (out_share != nullptr) {
        for (uint32_t l = 0u; l < DS_NUM_LAYERS; ++l) {
            double row_sum = 0.0;
            for (uint32_t e = 0u; e < DS_NUM_ROUTED_EXPERTS; ++e) {
                row_sum += double(out_counts[l][e]);
            }
            const double scale = (row_sum > 0.0) ? (double(DS_CHOSEN) / row_sum) : 0.0;
            for (uint32_t e = 0u; e < DS_NUM_ROUTED_EXPERTS; ++e) {
                out_share[l][e] = static_cast<float>(double(out_counts[l][e]) * scale);
            }
        }
    }
    return true;
}

std::vector<DsExpertKey> ds_rank_experts_by_use(const uint32_t counts[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS]) {
    std::vector<DsExpertKey> keys;
    keys.reserve(size_t(DS_NUM_LAYERS) * size_t(DS_NUM_ROUTED_EXPERTS));
    for (uint16_t l = 0u; l < DS_NUM_LAYERS; ++l) {
        for (uint16_t e = 0u; e < DS_NUM_ROUTED_EXPERTS; ++e) {
            keys.push_back(DsExpertKey{l, e});
        }
    }
    std::sort(keys.begin(), keys.end(), [&](const DsExpertKey &a, const DsExpertKey &b) {
        const uint32_t ca = counts[a.layer][a.expert];
        const uint32_t cb = counts[b.layer][b.expert];
        if (ca != cb) return ca > cb;
        return a < b;
    });
    return keys;
}

// --- Per-bank coalescing + Persistent 4-Chip Upload Pool ---

void ds_pack_expert_chip_banks(const uint8_t *chip_src, uint8_t *chip_bank_buf) noexcept {
    // Page p in [0..539] maps to bank ch = p % 8 at bank offset (p / 8) * DS_EXPERT_PAGE.
    // Iterating p sequentially keeps reads completely linear in host hugepage memory while
    // writing to 8 independent bank streams.
    for (size_t p = 0u; p < DS_EXPERT_PAGES; ++p) {
        const size_t ch = p & (DS_DRAM_CHANNELS - 1u);
        const size_t bank_idx = p / DS_DRAM_CHANNELS;
        uint8_t *dst = chip_bank_buf + ch * DS_EXPERT_BANK_STRIDE + bank_idx * DS_EXPERT_PAGE;
        std::memcpy(dst, chip_src + p * DS_EXPERT_PAGE, DS_EXPERT_PAGE);
    }
}

struct DsChipUploadPool::Impl {
    DsHugeBuffer staging;
    size_t chip_stride = 0u;

    std::mutex call_mu;   // serializes concurrent callers to run_4chip
    std::mutex work_mu;   // synchronizes dispatcher <-> 4 worker threads
    std::condition_variable cv_work;
    std::condition_variable cv_done;

    const std::function<void(uint32_t, uint8_t *)> *current_fn = nullptr;
    std::array<std::exception_ptr, DS_NUM_CHIPS> excs{};
    uint64_t epoch = 0u;
    uint32_t pending = 0u;
    bool stop = false;
    std::array<std::thread, DS_NUM_CHIPS> workers;

    Impl() {
        chip_stride = align_up(DS_EXPERT_CHIP_STAGING_BYTES, DS_HUGE_PAGE);
        std::string err;
        if (!staging.allocate(size_t(DS_NUM_CHIPS) * chip_stride, false, &err)) {
            throw std::runtime_error("DsChipUploadPool: hugepage staging allocate failed: " + err);
        }
        for (uint32_t c = 0u; c < DS_NUM_CHIPS; ++c) {
            workers[c] = std::thread([this, c]() { worker_loop(c); });
        }
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> lk(work_mu);
            stop = true;
            ++epoch;
        }
        cv_work.notify_all();
        for (auto &t : workers) {
            if (t.joinable()) t.join();
        }
    }

    uint8_t *chip_buf(uint32_t chip) noexcept {
        return staging.data() + size_t(chip) * chip_stride;
    }

    void worker_loop(uint32_t chip) {
        uint64_t seen_epoch = 0u;
        for (;;) {
            const std::function<void(uint32_t, uint8_t *)> *fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(work_mu);
                cv_work.wait(lk, [&]() { return stop || epoch != seen_epoch; });
                if (stop) return;
                seen_epoch = epoch;
                fn = current_fn;
            }
            try {
                if (fn != nullptr) {
                    (*fn)(chip, chip_buf(chip));
                }
            } catch (...) {
                excs[chip] = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(work_mu);
                if (--pending == 0u) {
                    cv_done.notify_one();
                }
            }
        }
    }
};

DsChipUploadPool::DsChipUploadPool() : impl_(std::make_unique<Impl>()) {}
DsChipUploadPool::~DsChipUploadPool() = default;

void DsChipUploadPool::run_4chip(bool parallel,
                                 const std::function<void(uint32_t chip, uint8_t *chip_staging)> &fn) {
    std::lock_guard<std::mutex> call_lk(impl_->call_mu);
    if (!parallel) {
        for (uint32_t c = 0u; c < DS_NUM_CHIPS; ++c) {
            fn(c, impl_->chip_buf(c));
        }
        return;
    }

    for (auto &e : impl_->excs) e = nullptr;
    {
        std::lock_guard<std::mutex> lk(impl_->work_mu);
        impl_->current_fn = &fn;
        impl_->pending = DS_NUM_CHIPS;
        ++impl_->epoch;
    }
    impl_->cv_work.notify_all();

    {
        std::unique_lock<std::mutex> lk(impl_->work_mu);
        impl_->cv_done.wait(lk, [&]() { return impl_->pending == 0u; });
        impl_->current_fn = nullptr;
    }

    for (uint32_t c = 0u; c < DS_NUM_CHIPS; ++c) {
        if (impl_->excs[c]) {
            std::rethrow_exception(impl_->excs[c]);
        }
    }
}

DsChipUploadPool &ds_chip_upload_pool() {
    static DsChipUploadPool pool;
    return pool;
}

// --- DsExpertStore ---

DsExpertStore::DsExpertStore() {
    std::memset(ds_slot_table_, 0, sizeof(ds_slot_table_));
    std::memset(slot_of_, -1, sizeof(slot_of_));
    std::memset(host_of_, -1, sizeof(host_of_));
}

bool DsExpertStore::init(uint32_t host_slots, uint32_t card_slots, uint64_t slot_dram_base,
                         uint64_t slot_dram_stride, bool populate_write, std::string *err) {
    if (card_slots == 0u || slot_dram_base == 0u || slot_dram_stride < DS_EXPERT_PAGE) {
        if (err) *err = "invalid DsExpertStore geometry";
        return false;
    }

    host_slots_ = host_slots;
    card_slots_ = card_slots;
    fixed_count_ = 0u;
    slot_dram_base_ = slot_dram_base;
    slot_dram_stride_ = slot_dram_stride;

    std::memset(ds_slot_table_, 0, sizeof(ds_slot_table_));
    std::memset(slot_of_, -1, sizeof(slot_of_));
    std::memset(host_of_, -1, sizeof(host_of_));
    stats_ = {};

    // Allocate hugepage host pool: each chip's region is 2 MiB aligned, matching store.py::Block.
    if (host_slots_ > 0u) {
        const size_t part_bytes = align_up(size_t(host_slots_) * DS_EXPERT_STEP, DS_EXPERT_PAGE);
        host_chip_stride_ = align_up(part_bytes, DS_HUGE_PAGE);
        if (!host_pool_.allocate(size_t(DS_NUM_CHIPS) * host_chip_stride_, populate_write, err)) {
            return false;
        }
    } else {
        host_chip_stride_ = 0u;
        host_pool_.release();
    }

    card_meta_.assign(card_slots_, CardSlotMeta{});
    card_free_.resize(card_slots_);
    for (uint32_t i = 0u; i < card_slots_; ++i) {
        card_free_[i] = card_slots_ - 1u - i;
    }
    card_lru_head_ = -1;
    card_lru_tail_ = -1;

    host_meta_.assign(host_slots_, HostSlotMeta{});
    host_free_.resize(host_slots_);
    for (uint32_t i = 0u; i < host_slots_; ++i) {
        host_free_[i] = host_slots_ - 1u - i;
    }
    host_lru_head_ = -1;
    host_lru_tail_ = -1;

    return true;
}

void DsExpertStore::host_slot_ptrs(uint32_t host_slot, uint8_t *out_ptrs[DS_NUM_CHIPS]) noexcept {
    uint8_t *base = host_pool_.data();
    for (uint32_t c = 0u; c < DS_NUM_CHIPS; ++c) {
        out_ptrs[c] = base + size_t(c) * host_chip_stride_ + size_t(host_slot) * DS_EXPERT_STEP;
    }
}

void DsExpertStore::card_lru_remove(uint32_t slot) noexcept {
    auto &m = card_meta_[slot];
    if (m.lru_prev >= 0) {
        card_meta_[static_cast<size_t>(m.lru_prev)].lru_next = m.lru_next;
    } else if (card_lru_head_ == static_cast<int32_t>(slot)) {
        card_lru_head_ = m.lru_next;
    }
    if (m.lru_next >= 0) {
        card_meta_[static_cast<size_t>(m.lru_next)].lru_prev = m.lru_prev;
    } else if (card_lru_tail_ == static_cast<int32_t>(slot)) {
        card_lru_tail_ = m.lru_prev;
    }
    m.lru_prev = -1;
    m.lru_next = -1;
}

void DsExpertStore::card_lru_push_mru(uint32_t slot) noexcept {
    auto &m = card_meta_[slot];
    m.lru_prev = card_lru_tail_;
    m.lru_next = -1;
    if (card_lru_tail_ >= 0) {
        card_meta_[static_cast<size_t>(card_lru_tail_)].lru_next = static_cast<int32_t>(slot);
    } else {
        card_lru_head_ = static_cast<int32_t>(slot);
    }
    card_lru_tail_ = static_cast<int32_t>(slot);
}

int32_t DsExpertStore::card_evict_lru() noexcept {
    int32_t cur = card_lru_head_;
    while (cur >= 0) {
        auto &m = card_meta_[static_cast<size_t>(cur)];
        if (!m.fixed && m.lease_count == 0u) {
            card_lru_remove(static_cast<uint32_t>(cur));
            slot_of_[m.key.layer][m.key.expert] = -1;
            ds_slot_table_[m.key.layer][m.key.expert] = 0u;
            m.occupied = false;
            stats_.evictions++;
            return cur;
        }
        cur = m.lru_next;
    }
    return -1;
}

void DsExpertStore::host_lru_remove(uint32_t hslot) noexcept {
    auto &m = host_meta_[hslot];
    if (m.lru_prev >= 0) {
        host_meta_[static_cast<size_t>(m.lru_prev)].lru_next = m.lru_next;
    } else if (host_lru_head_ == static_cast<int32_t>(hslot)) {
        host_lru_head_ = m.lru_next;
    }
    if (m.lru_next >= 0) {
        host_meta_[static_cast<size_t>(m.lru_next)].lru_prev = m.lru_prev;
    } else if (host_lru_tail_ == static_cast<int32_t>(hslot)) {
        host_lru_tail_ = m.lru_prev;
    }
    m.lru_prev = -1;
    m.lru_next = -1;
}

void DsExpertStore::host_lru_push_mru(uint32_t hslot) noexcept {
    auto &m = host_meta_[hslot];
    m.lru_prev = host_lru_tail_;
    m.lru_next = -1;
    if (host_lru_tail_ >= 0) {
        host_meta_[static_cast<size_t>(host_lru_tail_)].lru_next = static_cast<int32_t>(hslot);
    } else {
        host_lru_head_ = static_cast<int32_t>(hslot);
    }
    host_lru_tail_ = static_cast<int32_t>(hslot);
}

int32_t DsExpertStore::ensure_in_host(uint16_t layer, uint16_t expert, std::string *err) {
    if (host_slots_ == 0u) return -1;

    const int32_t existing = host_of_[layer][expert];
    if (existing >= 0) {
        host_lru_remove(static_cast<uint32_t>(existing));
        host_lru_push_mru(static_cast<uint32_t>(existing));
        return existing;
    }

    uint32_t hslot = 0u;
    if (!host_free_.empty()) {
        hslot = host_free_.back();
        host_free_.pop_back();
    } else if (host_lru_head_ >= 0) {
        hslot = static_cast<uint32_t>(host_lru_head_);
        host_lru_remove(hslot);
        const DsExpertKey old_key = host_meta_[hslot].key;
        host_of_[old_key.layer][old_key.expert] = -1;
    } else {
        return -1;
    }

    if (packed_ != nullptr && packed_->contains(layer, expert)) {
        uint8_t *ptrs[DS_NUM_CHIPS];
        host_slot_ptrs(hslot, ptrs);
        if (!packed_->read_expert(layer, expert, ptrs, true, err)) {
            host_free_.push_back(hslot);
            return -1;
        }
        stats_.disk_reads++;
    } else if (sf_ != nullptr) {
        uint8_t *ptrs[DS_NUM_CHIPS];
        host_slot_ptrs(hslot, ptrs);
        if (!ds_pack_expert_from_safetensors(*sf_, layer, expert, ptrs, err)) {
            host_free_.push_back(hslot);
            return -1;
        }
        stats_.disk_reads++;
    }

    host_meta_[hslot].key = DsExpertKey{layer, expert};
    host_meta_[hslot].occupied = true;
    host_of_[layer][expert] = static_cast<int32_t>(hslot);
    host_lru_push_mru(hslot);
    return static_cast<int32_t>(hslot);
}

size_t DsExpertStore::preload_hot_experts(const uint32_t counts[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS],
                                          size_t hot_slots, bool load_bytes, std::string *err) {
    if (hot_slots >= card_slots_) {
        hot_slots = card_slots_ > 0u ? (card_slots_ - 1u) : 0u;
    }
    const auto ranked = ds_rank_experts_by_use(counts);
    size_t placed = 0u;

    for (const DsExpertKey &k : ranked) {
        if (placed >= hot_slots || card_free_.empty()) break;
        if (slot_of_[k.layer][k.expert] >= 0) continue;

        const uint32_t slot = card_free_.back();
        card_free_.pop_back();

        const bool have_source = (packed_ != nullptr && packed_->contains(k.layer, k.expert)) || (sf_ != nullptr);
        if (load_bytes && have_source) {
            const int32_t hslot = ensure_in_host(k.layer, k.expert, err);
            if (hslot < 0) {
                card_free_.push_back(slot);
                return placed;
            }
            if (upload_fn_) {
                uint8_t *ptrs[DS_NUM_CHIPS];
                host_slot_ptrs(static_cast<uint32_t>(hslot), ptrs);
                const uint8_t *cptrs[DS_NUM_CHIPS] = {ptrs[0], ptrs[1], ptrs[2], ptrs[3]};
                upload_fn_(slot, slot_dram_address(slot), cptrs);
                stats_.uploads++;
            }
        }

        card_meta_[slot].key = k;
        card_meta_[slot].occupied = true;
        card_meta_[slot].fixed = true;
        card_meta_[slot].lease_count = 0u;
        slot_of_[k.layer][k.expert] = static_cast<int32_t>(slot);
        ds_slot_table_[k.layer][k.expert] = static_cast<uint32_t>(slot_dram_address(slot));
        fixed_count_++;
        placed++;
    }
    return placed;
}

bool DsExpertStore::require(uint16_t layer, const uint16_t *experts, size_t count, uint32_t *out_slots,
                            std::string *err) {
    if (layer >= DS_NUM_LAYERS || (count > 0u && (experts == nullptr || out_slots == nullptr))) {
        if (err) *err = "require: invalid layer or null pointer";
        return false;
    }

    // First pin leases for any already-resident experts so they cannot be evicted during this call.
    for (size_t i = 0u; i < count; ++i) {
        const uint16_t e = experts[i];
        if (e >= DS_NUM_ROUTED_EXPERTS) {
            if (err) *err = "require: expert id out of range";
            return false;
        }
        const int32_t s = slot_of_[layer][e];
        if (s >= 0) {
            card_meta_[static_cast<size_t>(s)].lease_count++;
        }
    }

    for (size_t i = 0u; i < count; ++i) {
        const uint16_t e = experts[i];
        int32_t s = slot_of_[layer][e];
        if (s >= 0) {
            stats_.hits++;
            if (!card_meta_[static_cast<size_t>(s)].fixed) {
                card_lru_remove(static_cast<uint32_t>(s));
                card_lru_push_mru(static_cast<uint32_t>(s));
            }
            out_slots[i] = static_cast<uint32_t>(s);
            continue;
        }

        stats_.misses++;
        uint32_t slot = 0u;
        if (!card_free_.empty()) {
            slot = card_free_.back();
            card_free_.pop_back();
        } else {
            const int32_t victim = card_evict_lru();
            if (victim < 0) {
                if (err) *err = "require: no evictable card slots (all fixed or leased)";
                return false;
            }
            slot = static_cast<uint32_t>(victim);
        }

        const bool have_source = (packed_ != nullptr && packed_->contains(layer, e)) || (sf_ != nullptr);
        if (host_slots_ > 0u && have_source) {
            const int32_t hslot = ensure_in_host(layer, e, err);
            if (hslot < 0) {
                card_free_.push_back(slot);
                return false;
            }
            if (upload_fn_) {
                uint8_t *ptrs[DS_NUM_CHIPS];
                host_slot_ptrs(static_cast<uint32_t>(hslot), ptrs);
                const uint8_t *cptrs[DS_NUM_CHIPS] = {ptrs[0], ptrs[1], ptrs[2], ptrs[3]};
                upload_fn_(slot, slot_dram_address(slot), cptrs);
                stats_.uploads++;
            }
        }

        card_meta_[slot].key = DsExpertKey{layer, e};
        card_meta_[slot].occupied = true;
        card_meta_[slot].fixed = false;
        card_meta_[slot].lease_count = 1u;
        slot_of_[layer][e] = static_cast<int32_t>(slot);
        ds_slot_table_[layer][e] = static_cast<uint32_t>(slot_dram_address(slot));
        card_lru_push_mru(slot);
        out_slots[i] = slot;
    }

    return true;
}

void DsExpertStore::release(uint16_t layer, const uint16_t *experts, size_t count) noexcept {
    if (layer >= DS_NUM_LAYERS || experts == nullptr) return;
    for (size_t i = 0u; i < count; ++i) {
        const uint16_t e = experts[i];
        if (e >= DS_NUM_ROUTED_EXPERTS) continue;
        const int32_t s = slot_of_[layer][e];
        if (s >= 0 && card_meta_[static_cast<size_t>(s)].lease_count > 0u) {
            card_meta_[static_cast<size_t>(s)].lease_count--;
        }
    }
}

} // namespace ds
