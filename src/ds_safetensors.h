// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Zero-copy mmap multi-shard safetensors reader for DeepSeek-V4.1-Flash checkpoints.
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ds {

enum class DsDtype : uint8_t {
    Unknown = 0,
    BF16,
    F16,
    F32,
    F8_E4M3,
    F8_E8M0,
    I8,
    U8,
    I32,
    U32,
    I64,
    U64,
};

const char *ds_dtype_name(DsDtype dt) noexcept;
DsDtype ds_dtype_from_str(std::string_view s) noexcept;
size_t ds_dtype_elem_size(DsDtype dt) noexcept;

struct DsTensorView {
    static constexpr uint32_t kMaxDims = 8u;

    const uint8_t *data = nullptr; // Zero-copy pointer into mmap'd shard
    size_t nbytes = 0u;
    uint64_t file_offset = 0u;     // Absolute byte offset in shard file
    uint32_t shard_index = 0u;
    DsDtype dtype = DsDtype::Unknown;
    uint32_t ndim = 0u;
    uint64_t shape[kMaxDims]{};

    uint64_t numel() const noexcept;
    bool matches_shape(std::initializer_list<uint64_t> expected) const noexcept;
};

// Self-contained SHA-256 helper (used for checkpoint identity and experts.bin header verification).
struct DsSha256 {
    uint32_t state[8]{};
    uint64_t total_bits = 0u;
    uint8_t buf[64]{};
    size_t buf_len = 0u;

    DsSha256() noexcept { reset(); }
    void reset() noexcept;
    void update(const void *data, size_t len) noexcept;
    void finish(uint8_t out_digest[32]) noexcept;
    std::string finish_hex() noexcept;
};

class DsSafetensors {
  public:
    DsSafetensors() = default;
    ~DsSafetensors();
    DsSafetensors(const DsSafetensors &) = delete;
    DsSafetensors &operator=(const DsSafetensors &) = delete;
    DsSafetensors(DsSafetensors &&other) noexcept;
    DsSafetensors &operator=(DsSafetensors &&other) noexcept;

    // Opens all `model-*-of-*.safetensors` shards in `checkpoint_dir` in sorted order.
    // Returns false and populates `err` on failure.
    bool open(const std::string &checkpoint_dir, std::string *err = nullptr);
    // Opens a single `.safetensors` file (e.g. a streamed shard or DSpark draft_model.safetensors).
    bool open_file(const std::string &file_path, std::string *err = nullptr);
    void close() noexcept;

    bool is_open() const noexcept { return !shards_.empty(); }
    size_t shard_count() const noexcept { return shards_.size(); }
    size_t tensor_count() const noexcept { return tensors_.size(); }
    const std::string &checkpoint_identity() const noexcept { return identity_; }
    const std::string &shard_path(size_t shard_idx) const { return shards_.at(shard_idx).path; }
    int shard_fd(size_t shard_idx) const { return shards_.at(shard_idx).fd; }

    const DsTensorView *find(std::string_view name) const noexcept;
    bool has(std::string_view name) const noexcept { return find(name) != nullptr; }
    std::vector<std::string> tensor_names() const;

    // Verifies tensor exists, has exact dtype and exact shape.
    bool check_tensor(std::string_view name, DsDtype expected_dtype,
                      std::initializer_list<uint64_t> expected_shape,
                      std::string *err = nullptr) const;

    // Issue MADV_RANDOM (once per table) + MADV_WILLNEED for Engram table rows.
    bool expect_engram_rows(uint32_t layer, const uint64_t *rows, size_t count) const;

    // Releases Linux page cache for all mmapped safetensors shards via MADV_DONTNEED.
    void release_page_cache() const noexcept;

    // Exact FP8 E4M3 lookup table (256 entries) and BF16 -> FP32 helper.
    static float fp8_e4m3_to_f32(uint8_t code) noexcept;
    static float bf16_to_f32(uint16_t bits) noexcept;

  private:
    struct Shard {
        std::string path;
        int fd = -1;
        uint8_t *base = nullptr;
        size_t file_size = 0u;
    };

    struct StringHash {
        using is_transparent = void;
        size_t operator()(std::string_view sv) const noexcept {
            return std::hash<std::string_view>{}(sv);
        }
    };

    std::vector<Shard> shards_;
    std::unordered_map<std::string, DsTensorView, StringHash, std::equal_to<>> tensors_;
    std::string identity_;
    mutable bool engram_random_set_[2]{false, false};
};

} // namespace ds
