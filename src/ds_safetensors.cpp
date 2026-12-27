// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ds_safetensors.h"
#include "ds_config.h"

#include "../third_party/yyjson/yyjson.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ds {

namespace {

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline uint32_t load_be32(const uint8_t *p) noexcept {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

inline void store_be32(uint8_t *p, uint32_t v) noexcept {
    p[0] = uint8_t(v >> 24);
    p[1] = uint8_t(v >> 16);
    p[2] = uint8_t(v >> 8);
    p[3] = uint8_t(v);
}

inline uint64_t load_le64(const uint8_t *p) noexcept {
    uint64_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

void sha256_transform(uint32_t state[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = load_be32(block + size_t(i) * 4u);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
        const uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
        const uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

bool is_model_shard_name(const char *name) noexcept {
    // Matches "model-*-of-*.safetensors".
    const std::string_view sv(name);
    if (sv.size() <= 22u) return false;
    if (sv.substr(0u, 6u) != "model-") return false;
    if (sv.substr(sv.size() - 12u) != ".safetensors") return false;
    return sv.find("-of-", 6u) != std::string_view::npos;
}

std::array<float, 256> build_fp8_e4m3_lut() noexcept {
    std::array<float, 256> lut{};
    for (uint32_t code = 0u; code < 256u; ++code) {
        const uint32_t exp = (code >> 3u) & 0xFu;
        const uint32_t man = code & 0x7u;
        float val = 0.0f;
        if (exp == 0u) {
            val = (float(man) / 8.0f) * (1.0f / 64.0f);
        } else {
            const int shift = int(exp) - 7;
            const float scale = (shift >= 0) ? float(1u << uint32_t(shift)) : (1.0f / float(1u << uint32_t(-shift)));
            val = (1.0f + float(man) / 8.0f) * scale;
        }
        lut[code] = (code & 0x80u) ? -val : val;
    }
    return lut;
}

} // namespace

void DsSha256::reset() noexcept {
    state[0] = 0x6a09e667u;
    state[1] = 0xbb67ae85u;
    state[2] = 0x3c6ef372u;
    state[3] = 0xa54ff53au;
    state[4] = 0x510e527fu;
    state[5] = 0x9b05688cu;
    state[6] = 0x1f83d9abu;
    state[7] = 0x5be0cd19u;
    total_bits = 0u;
    buf_len = 0u;
}

void DsSha256::update(const void *data, size_t len) noexcept {
    const auto *p = static_cast<const uint8_t *>(data);
    total_bits += uint64_t(len) * 8u;
    if (buf_len > 0u) {
        const size_t take = std::min(len, size_t(64u) - buf_len);
        std::memcpy(buf + buf_len, p, take);
        buf_len += take;
        p += take;
        len -= take;
        if (buf_len == 64u) {
            sha256_transform(state, buf);
            buf_len = 0u;
        }
    }
    while (len >= 64u) {
        sha256_transform(state, p);
        p += 64u;
        len -= 64u;
    }
    if (len > 0u) {
        std::memcpy(buf, p, len);
        buf_len = len;
    }
}

void DsSha256::finish(uint8_t out_digest[32]) noexcept {
    buf[buf_len++] = 0x80u;
    if (buf_len > 56u) {
        std::memset(buf + buf_len, 0, 64u - buf_len);
        sha256_transform(state, buf);
        buf_len = 0u;
    }
    std::memset(buf + buf_len, 0, 56u - buf_len);
    for (int i = 0; i < 8; ++i) {
        buf[56u + size_t(i)] = uint8_t(total_bits >> uint32_t((7 - i) * 8));
    }
    sha256_transform(state, buf);
    for (int i = 0; i < 8; ++i) {
        store_be32(out_digest + size_t(i) * 4u, state[i]);
    }
}

std::string DsSha256::finish_hex() noexcept {
    static constexpr char kHex[] = "0123456789abcdef";
    uint8_t digest[32];
    finish(digest);
    std::string out(64u, '0');
    for (size_t i = 0u; i < 32u; ++i) {
        out[2u * i] = kHex[digest[i] >> 4u];
        out[2u * i + 1u] = kHex[digest[i] & 0xFu];
    }
    return out;
}

const char *ds_dtype_name(DsDtype dt) noexcept {
    switch (dt) {
    case DsDtype::BF16: return "BF16";
    case DsDtype::F16: return "F16";
    case DsDtype::F32: return "F32";
    case DsDtype::F8_E4M3: return "F8_E4M3";
    case DsDtype::F8_E8M0: return "F8_E8M0";
    case DsDtype::I8: return "I8";
    case DsDtype::U8: return "U8";
    case DsDtype::I32: return "I32";
    case DsDtype::U32: return "U32";
    case DsDtype::I64: return "I64";
    case DsDtype::U64: return "U64";
    case DsDtype::Unknown: break;
    }
    return "UNKNOWN";
}

DsDtype ds_dtype_from_str(std::string_view s) noexcept {
    if (s == "BF16") return DsDtype::BF16;
    if (s == "F16") return DsDtype::F16;
    if (s == "F32") return DsDtype::F32;
    if (s == "F8_E4M3") return DsDtype::F8_E4M3;
    if (s == "F8_E8M0") return DsDtype::F8_E8M0;
    if (s == "I8") return DsDtype::I8;
    if (s == "U8") return DsDtype::U8;
    if (s == "I32") return DsDtype::I32;
    if (s == "U32") return DsDtype::U32;
    if (s == "I64") return DsDtype::I64;
    if (s == "U64") return DsDtype::U64;
    return DsDtype::Unknown;
}

size_t ds_dtype_elem_size(DsDtype dt) noexcept {
    switch (dt) {
    case DsDtype::F8_E4M3:
    case DsDtype::F8_E8M0:
    case DsDtype::I8:
    case DsDtype::U8: return 1u;
    case DsDtype::BF16:
    case DsDtype::F16: return 2u;
    case DsDtype::F32:
    case DsDtype::I32:
    case DsDtype::U32: return 4u;
    case DsDtype::I64:
    case DsDtype::U64: return 8u;
    case DsDtype::Unknown: break;
    }
    return 0u;
}

uint64_t DsTensorView::numel() const noexcept {
    if (ndim == 0u) return 0u;
    uint64_t n = 1u;
    for (uint32_t i = 0u; i < ndim; ++i) {
        n *= shape[i];
    }
    return n;
}

bool DsTensorView::matches_shape(std::initializer_list<uint64_t> expected) const noexcept {
    if (ndim != expected.size()) return false;
    uint32_t idx = 0u;
    for (uint64_t dim : expected) {
        if (shape[idx++] != dim) return false;
    }
    return true;
}

DsSafetensors::~DsSafetensors() {
    close();
}

DsSafetensors::DsSafetensors(DsSafetensors &&other) noexcept
    : shards_(std::move(other.shards_)),
      tensors_(std::move(other.tensors_)),
      identity_(std::move(other.identity_)) {
    engram_random_set_[0] = other.engram_random_set_[0];
    engram_random_set_[1] = other.engram_random_set_[1];
    other.engram_random_set_[0] = false;
    other.engram_random_set_[1] = false;
}

DsSafetensors &DsSafetensors::operator=(DsSafetensors &&other) noexcept {
    if (this != &other) {
        close();
        shards_ = std::move(other.shards_);
        tensors_ = std::move(other.tensors_);
        identity_ = std::move(other.identity_);
        engram_random_set_[0] = other.engram_random_set_[0];
        engram_random_set_[1] = other.engram_random_set_[1];
        other.engram_random_set_[0] = false;
        other.engram_random_set_[1] = false;
    }
    return *this;
}

void DsSafetensors::close() noexcept {
    for (auto &sh : shards_) {
        if (sh.base != nullptr && sh.file_size > 0u) {
            ::munmap(sh.base, sh.file_size);
        }
        if (sh.fd >= 0) {
            ::close(sh.fd);
        }
    }
    shards_.clear();
    tensors_.clear();
    identity_.clear();
    engram_random_set_[0] = false;
    engram_random_set_[1] = false;
}

bool DsSafetensors::open(const std::string &checkpoint_dir, std::string *err) {
    close();

    DIR *dir = ::opendir(checkpoint_dir.c_str());
    if (dir == nullptr) {
        if (err) *err = "opendir(" + checkpoint_dir + ") failed: " + std::strerror(errno);
        return false;
    }

    std::vector<std::string> names;
    while (struct dirent *ent = ::readdir(dir)) {
        if (is_model_shard_name(ent->d_name)) {
            names.emplace_back(ent->d_name);
        }
    }
    ::closedir(dir);

    if (names.empty()) {
        if (err) *err = "no model-*-of-*.safetensors shards found in " + checkpoint_dir;
        return false;
    }
    std::sort(names.begin(), names.end());

    DsSha256 id_hash;
    shards_.reserve(names.size());
    tensors_.reserve(100000u);

    for (size_t s_idx = 0u; s_idx < names.size(); ++s_idx) {
        const std::string &fname = names[s_idx];
        const std::string full_path =
            (!checkpoint_dir.empty() && checkpoint_dir.back() == '/') ? (checkpoint_dir + fname)
                                                                      : (checkpoint_dir + "/" + fname);

        const int fd = ::open(full_path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (err) *err = "open(" + full_path + ") failed: " + std::strerror(errno);
            close();
            return false;
        }

        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 8) {
            if (err) *err = "fstat(" + full_path + ") failed or file too small";
            ::close(fd);
            close();
            return false;
        }
        const size_t file_size = static_cast<size_t>(st.st_size);

        void *mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) {
            if (err) *err = "mmap(" + full_path + ") failed: " + std::strerror(errno);
            ::close(fd);
            close();
            return false;
        }

        Shard sh;
        sh.path = full_path;
        sh.fd = fd;
        sh.base = static_cast<uint8_t *>(mapped);
        sh.file_size = file_size;
        shards_.push_back(sh);

        const uint64_t hdr_len = load_le64(sh.base);
        if (hdr_len > file_size - 8u) {
            if (err) *err = "invalid safetensors header length in " + full_path;
            close();
            return false;
        }

        // Update checkpoint identity hash identically to store.py's Reader:
        // f"{Path(path).name} {os.path.getsize(path)} ".encode() + text
        const std::string prefix = fname + " " + std::to_string(file_size) + " ";
        id_hash.update(prefix.data(), prefix.size());
        id_hash.update(sh.base + 8u, static_cast<size_t>(hdr_len));

        yyjson_doc *doc = yyjson_read(reinterpret_cast<const char *>(sh.base + 8u), static_cast<size_t>(hdr_len), 0);
        if (doc == nullptr) {
            if (err) *err = "yyjson_read failed on safetensors header of " + full_path;
            close();
            return false;
        }

        yyjson_val *root = yyjson_doc_get_root(doc);
        if (!yyjson_is_obj(root)) {
            yyjson_doc_free(doc);
            if (err) *err = "safetensors header root is not a JSON object in " + full_path;
            close();
            return false;
        }

        const uint64_t data_base = 8u + hdr_len;
        yyjson_obj_iter it = yyjson_obj_iter_with(root);
        yyjson_val *key = nullptr;
        while ((key = yyjson_obj_iter_next(&it)) != nullptr) {
            const char *kstr = yyjson_get_str(key);
            if (kstr == nullptr || std::strcmp(kstr, "__metadata__") == 0) continue;

            yyjson_val *val = yyjson_obj_iter_get_val(key);
            yyjson_val *vdtype = yyjson_obj_get(val, "dtype");
            yyjson_val *vshape = yyjson_obj_get(val, "shape");
            yyjson_val *voffs = yyjson_obj_get(val, "data_offsets");
            if (!yyjson_is_str(vdtype) || !yyjson_is_arr(vshape) || !yyjson_is_arr(voffs) ||
                yyjson_arr_size(voffs) != 2u) {
                yyjson_doc_free(doc);
                if (err) *err = "malformed tensor metadata for '" + std::string(kstr) + "' in " + full_path;
                close();
                return false;
            }

            const uint64_t off0 = yyjson_get_uint(yyjson_arr_get(voffs, 0u));
            const uint64_t off1 = yyjson_get_uint(yyjson_arr_get(voffs, 1u));
            if (off1 < off0 || data_base + off1 > file_size) {
                yyjson_doc_free(doc);
                if (err) *err = "out-of-bounds data_offsets for '" + std::string(kstr) + "' in " + full_path;
                close();
                return false;
            }

            DsTensorView tv;
            tv.data = sh.base + data_base + off0;
            tv.nbytes = static_cast<size_t>(off1 - off0);
            tv.file_offset = data_base + off0;
            tv.shard_index = static_cast<uint32_t>(s_idx);
            tv.dtype = ds_dtype_from_str(yyjson_get_str(vdtype));

            const size_t shape_len = yyjson_arr_size(vshape);
            if (shape_len > DsTensorView::kMaxDims) {
                yyjson_doc_free(doc);
                if (err) *err = "tensor rank exceeds kMaxDims for '" + std::string(kstr) + "'";
                close();
                return false;
            }
            tv.ndim = static_cast<uint32_t>(shape_len);
            yyjson_arr_iter sit = yyjson_arr_iter_with(vshape);
            yyjson_val *sv = nullptr;
            uint32_t d = 0u;
            while ((sv = yyjson_arr_iter_next(&sit)) != nullptr) {
                tv.shape[d++] = yyjson_get_uint(sv);
            }

            tensors_.emplace(kstr, tv);
        }

        yyjson_doc_free(doc);
    }

    identity_ = id_hash.finish_hex();
    return true;
}

const DsTensorView *DsSafetensors::find(std::string_view name) const noexcept {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

std::vector<std::string> DsSafetensors::tensor_names() const {
    std::vector<std::string> out;
    out.reserve(tensors_.size());
    for (const auto &kv : tensors_) {
        out.push_back(kv.first);
    }
    std::sort(out.begin(), out.end());
    return out;
}

bool DsSafetensors::open_file(const std::string &file_path, std::string *err) {
    close();
    const int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "open(" + file_path + ") failed: " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 8) {
        if (err) *err = "fstat(" + file_path + ") failed or file too small";
        ::close(fd);
        return false;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    void *mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        if (err) *err = "mmap(" + file_path + ") failed: " + std::strerror(errno);
        ::close(fd);
        return false;
    }

    Shard sh;
    sh.path = file_path;
    sh.fd = fd;
    sh.base = static_cast<uint8_t *>(mapped);
    sh.file_size = file_size;
    shards_.push_back(sh);

    const uint64_t hdr_len = load_le64(sh.base);
    if (hdr_len > file_size - 8u) {
        if (err) *err = "invalid safetensors header length in " + file_path;
        close();
        return false;
    }

    DsSha256 id_hash;
    id_hash.update(sh.base + 8u, static_cast<size_t>(hdr_len));
    yyjson_doc *doc = yyjson_read(reinterpret_cast<const char *>(sh.base + 8u), static_cast<size_t>(hdr_len), 0);
    if (doc == nullptr) {
        if (err) *err = "yyjson_read failed on safetensors header of " + file_path;
        close();
        return false;
    }
    yyjson_val *root = yyjson_doc_get_root(doc);
    if (!yyjson_is_obj(root)) {
        yyjson_doc_free(doc);
        if (err) *err = "safetensors header root is not a JSON object in " + file_path;
        close();
        return false;
    }

    const uint64_t data_base = 8u + hdr_len;
    yyjson_obj_iter it = yyjson_obj_iter_with(root);
    yyjson_val *key = nullptr;
    while ((key = yyjson_obj_iter_next(&it)) != nullptr) {
        const char *kstr = yyjson_get_str(key);
        if (kstr == nullptr || std::strcmp(kstr, "__metadata__") == 0) continue;
        yyjson_val *val = yyjson_obj_iter_get_val(key);
        yyjson_val *vdtype = yyjson_obj_get(val, "dtype");
        yyjson_val *vshape = yyjson_obj_get(val, "shape");
        yyjson_val *voffs = yyjson_obj_get(val, "data_offsets");
        if (!yyjson_is_str(vdtype) || !yyjson_is_arr(vshape) || !yyjson_is_arr(voffs) ||
            yyjson_arr_size(voffs) != 2u) {
            yyjson_doc_free(doc);
            if (err) *err = "malformed tensor metadata for '" + std::string(kstr) + "' in " + file_path;
            close();
            return false;
        }
        const uint64_t off0 = yyjson_get_uint(yyjson_arr_get(voffs, 0u));
        const uint64_t off1 = yyjson_get_uint(yyjson_arr_get(voffs, 1u));
        if (off1 < off0 || data_base + off1 > file_size) {
            yyjson_doc_free(doc);
            if (err) *err = "out-of-bounds data_offsets for '" + std::string(kstr) + "' in " + file_path;
            close();
            return false;
        }
        DsTensorView tv;
        tv.data = sh.base + data_base + off0;
        tv.nbytes = static_cast<size_t>(off1 - off0);
        tv.file_offset = data_base + off0;
        tv.shard_index = 0u;
        tv.dtype = ds_dtype_from_str(yyjson_get_str(vdtype));
        const size_t shape_len = yyjson_arr_size(vshape);
        if (shape_len > DsTensorView::kMaxDims) {
            yyjson_doc_free(doc);
            if (err) *err = "tensor rank exceeds kMaxDims for '" + std::string(kstr) + "'";
            close();
            return false;
        }
        tv.ndim = static_cast<uint32_t>(shape_len);
        yyjson_arr_iter sit = yyjson_arr_iter_with(vshape);
        yyjson_val *sv = nullptr;
        uint32_t d = 0u;
        while ((sv = yyjson_arr_iter_next(&sit)) != nullptr) {
            tv.shape[d++] = yyjson_get_uint(sv);
        }
        tensors_.emplace(kstr, tv);
    }
    yyjson_doc_free(doc);
    identity_ = id_hash.finish_hex();
    return true;
}

bool DsSafetensors::check_tensor(std::string_view name, DsDtype expected_dtype,
                                 std::initializer_list<uint64_t> expected_shape,
                                 std::string *err) const {
    const DsTensorView *tv = find(name);
    if (tv == nullptr) {
        if (err) *err = "missing tensor: " + std::string(name);
        return false;
    }
    if (tv->dtype != expected_dtype) {
        if (err) {
            *err = "dtype mismatch for " + std::string(name) + ": got " + ds_dtype_name(tv->dtype) +
                   ", expected " + ds_dtype_name(expected_dtype);
        }
        return false;
    }
    if (!tv->matches_shape(expected_shape)) {
        if (err) {
            std::string got = "[";
            for (uint32_t i = 0u; i < tv->ndim; ++i) {
                if (i > 0u) got += ", ";
                got += std::to_string(tv->shape[i]);
            }
            got += "]";
            std::string exp = "[";
            bool first = true;
            for (uint64_t dim : expected_shape) {
                if (!first) exp += ", ";
                first = false;
                exp += std::to_string(dim);
            }
            exp += "]";
            *err = "shape mismatch for " + std::string(name) + ": got " + got + ", expected " + exp;
        }
        return false;
    }
    const size_t elem_sz = ds_dtype_elem_size(tv->dtype);
    if (elem_sz > 0u && tv->nbytes != static_cast<size_t>(tv->numel()) * elem_sz) {
        if (err) *err = "byte size mismatch for " + std::string(name);
        return false;
    }
    return true;
}

bool DsSafetensors::expect_engram_rows(uint32_t layer, const uint64_t *rows, size_t count) const {
    const int eidx = ds_engram_index(layer);
    if (eidx < 0 || rows == nullptr) return false;

    const std::string base_name = "layers." + std::to_string(layer) + ".engram.embed.";
    const DsTensorView *w = find(base_name + "weight");
    const DsTensorView *s = find(base_name + "scale");
    if (w == nullptr || s == nullptr) return false;

    const size_t page_sz = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    const uintptr_t page_mask = ~(uintptr_t(page_sz) - 1u);

    auto advise_part = [&](const DsTensorView *tv, size_t row_bytes) {
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(tv->data);
        if (!engram_random_set_[eidx]) {
            const uintptr_t aligned = base_addr & page_mask;
            const size_t span = static_cast<size_t>((base_addr + tv->nbytes) - aligned);
            (void)::madvise(reinterpret_cast<void *>(aligned), span, MADV_RANDOM);
        }
        for (size_t i = 0u; i < count; ++i) {
            const uintptr_t at = base_addr + static_cast<uintptr_t>(rows[i] * row_bytes);
            const uintptr_t aligned = at & page_mask;
            const size_t len = static_cast<size_t>(at - aligned) + row_bytes;
            (void)::madvise(reinterpret_cast<void *>(aligned), len, MADV_WILLNEED);
        }
    };

    advise_part(w, DS_ENGRAM_HEAD_DIM);
    advise_part(s, DS_ENGRAM_N_HEADS);
    engram_random_set_[eidx] = true;
    return true;
}

void DsSafetensors::release_page_cache() const noexcept {
    for (const auto &sh : shards_) {
        if (sh.base != nullptr && sh.file_size > 0u) {
            (void)::madvise(sh.base, sh.file_size, MADV_DONTNEED);
        }
        if (sh.fd >= 0) {
            (void)::posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED);
        }
    }
}

float DsSafetensors::fp8_e4m3_to_f32(uint8_t code) noexcept {
    static const std::array<float, 256> kLut = build_fp8_e4m3_lut();
    return kLut[code];
}

float DsSafetensors::bf16_to_f32(uint16_t bits) noexcept {
    const uint32_t u = uint32_t(bits) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

} // namespace ds
