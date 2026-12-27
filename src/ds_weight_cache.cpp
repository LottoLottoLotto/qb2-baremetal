// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ds_weight_cache.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace ds {

namespace {

constexpr size_t kWriteBufBytes = 4u << 20;  // 4 MiB per-chip write buffer
constexpr size_t kReadBufBytes = 16u << 20;  // 16 MiB per-chip sequential read buffer
constexpr size_t kMaxSingleRecBytes = 1u << 30; // 1 GiB cap so uint32_t bytes never overflows

uint64_t fnv1a_update(uint64_t h, const void *data, size_t bytes) noexcept {
    const auto *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0u; i < bytes; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

template <typename T>
uint64_t fnv1a_pod(uint64_t h, const T &v) noexcept {
    return fnv1a_update(h, &v, sizeof(T));
}

uint64_t fnv1a_str(uint64_t h, const std::string &s) noexcept {
    const uint64_t len = uint64_t(s.size());
    h = fnv1a_pod(h, len);
    return fnv1a_update(h, s.data(), s.size());
}

bool mkdir_p(const std::string &path, std::string *err) {
    if (path.empty()) {
        if (err) *err = "mkdir_p: empty path";
        return false;
    }
    std::string cur;
    cur.reserve(path.size());
    for (size_t i = 0u; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' && cur.size() > 1u) {
            if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                if (err) *err = "mkdir(" + cur + ") failed: " + std::strerror(errno);
                return false;
            }
        }
    }
    if (::mkdir(path.c_str(), 0755) != 0 && errno != EEXIST) {
        if (err) *err = "mkdir(" + path + ") failed: " + std::strerror(errno);
        return false;
    }
    return true;
}

bool write_all(int fd, const void *data, size_t bytes, std::string *err) {
    const auto *p = static_cast<const uint8_t *>(data);
    size_t done = 0u;
    while (done < bytes) {
        const ssize_t n = ::write(fd, p + done, bytes - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = std::string("write failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            if (err) *err = "write returned 0 bytes";
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

bool read_exact(int fd, void *data, size_t bytes, std::string *err) {
    auto *p = static_cast<uint8_t *>(data);
    size_t done = 0u;
    while (done < bytes) {
        const ssize_t n = ::read(fd, p + done, bytes - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = std::string("read failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            if (err) *err = "unexpected EOF while reading cache file";
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

void fsync_dir_best_effort(const std::string &dir_path) noexcept {
    const int dfd = ::open(dir_path.c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
}

} // namespace

std::string ds_default_weight_cache_dir() {
    const char *env = std::getenv("DS_WEIGHT_CACHE_DIR");
    if (env == nullptr) {
        return DS_DEFAULT_WEIGHT_CACHE_DIR;
    }
    if (env[0] == '\0' || std::strcmp(env, "off") == 0 || std::strcmp(env, "OFF") == 0 ||
        std::strcmp(env, "0") == 0 || std::strcmp(env, "none") == 0) {
        return "";
    }
    return std::string(env);
}

uint64_t DsWeightCacheKey::hash() const noexcept {
    uint64_t h = 14695981039346656037ull; // FNV-1a 64-bit offset basis
    h = fnv1a_pod(h, format_version);
    h = fnv1a_str(h, checkpoint_dir);
    h = fnv1a_str(h, experts_bin_path);
    h = fnv1a_str(h, expert_use_path);
    h = fnv1a_pod(h, num_chips);
    h = fnv1a_pod(h, expert_pool_num_slots);
    h = fnv1a_pod(h, fixed_count);
    h = fnv1a_pod(h, dynamic_slots);
    const uint64_t desc_size = uint64_t(sizeof(DsLayerDesc));
    const uint64_t total_layers = uint64_t(DS_TOTAL_LAYERS);
    const uint64_t expert_page = uint64_t(DS_EXPERT_DRAM_PAGE);
    const uint64_t expert_stride = uint64_t(DS_EXPERT_BANK_STRIDE);
    h = fnv1a_pod(h, desc_size);
    h = fnv1a_pod(h, total_layers);
    h = fnv1a_pod(h, expert_page);
    h = fnv1a_pod(h, expert_stride);
    if (hybrid_nf2) {
        const uint64_t nf2_tag = 0x4E46325631ull; // "NF2V1"
        const uint64_t nf2_page = uint64_t(DS_NF2_DRAM_PAGE);
        const uint64_t nf2_stride = uint64_t(DS_NF2_BANK_STRIDE);
        h = fnv1a_pod(h, nf2_tag);
        h = fnv1a_pod(h, nf2_page);
        h = fnv1a_pod(h, nf2_stride);
    }
    if (lossy_bfp4_dense) {
        const uint64_t bfp4_dense_tag = 0x42465034444E5331ull; // "BFP4DNS1"
        h = fnv1a_pod(h, bfp4_dense_tag);
    }
    return h;
}

std::string DsWeightCacheKey::hex_key() const {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(hash()));
    return std::string(buf);
}

DsWeightCachePlanFields DsWeightCachePlanFields::from_plan(const DsDramPlan &plan) noexcept {
    DsWeightCachePlanFields f{};
    f.scratch_dram_addr = plan.scratch_dram_addr;
    f.expert_pool_dram_addr = plan.expert_pool_dram_addr;
    f.expert_pool_num_slots = plan.expert_pool_num_slots;
    f.expert_slot_stride = plan.expert_slot_stride;
    f.expert_table_dram_addr = plan.expert_table_dram_addr;
    f.final_norm_dram_addr = plan.final_norm_dram_addr;
    f.lm_head_dram_addr = plan.lm_head_dram_addr;
    f.draft_lm_head_dram_addr = plan.draft_lm_head_dram_addr;
    f.embed_in_dram_addr = plan.embed_in_dram_addr;
    f.logits_out_dram_addr = plan.logits_out_dram_addr;
    f.dspark_main_proj_dram_addr = plan.dspark_main_proj_dram_addr;
    f.dspark_markov_dram_addr = plan.dspark_markov_dram_addr;
    f.dspark_expert_pool_dram_addr = plan.dspark_expert_pool_dram_addr;
    f.dspark_hidden_ring_dram_addr = plan.dspark_hidden_ring_dram_addr;
    return f;
}

bool DsWeightCachePlanFields::matches_plan(const DsDramPlan &plan) const noexcept {
    const DsWeightCachePlanFields other = from_plan(plan);
    return std::memcmp(this, &other, sizeof(DsWeightCachePlanFields)) == 0;
}

DsWeightCacheWriter::DsWeightCacheWriter() = default;

DsWeightCacheWriter::~DsWeightCacheWriter() {
    if (open_ && !finalized_) {
        abort();
    }
}

bool DsWeightCacheWriter::open(const std::string &cache_root, const DsWeightCacheKey &key, std::string *err) {
    abort();
    if (cache_root.empty() || key.num_chips == 0u || key.num_chips > DS_NUM_CHIPS) {
        if (err) *err = "DsWeightCacheWriter::open: invalid cache_root or num_chips";
        return false;
    }

    entry_dir_ = cache_root + "/" + key.hex_key();
    if (!mkdir_p(entry_dir_, err)) {
        return false;
    }

    // Remove any pre-existing manifest.bin so an interrupted rebuild cannot leave a stale manifest.
    const std::string manifest_path = entry_dir_ + "/manifest.bin";
    (void)::unlink(manifest_path.c_str());

    num_chips_ = key.num_chips;
    key_hash_ = key.hash();
    finalized_ = false;

    for (uint32_t r = 0u; r < num_chips_; ++r) {
        auto &cs = chips_[r];
        cs.final_path = entry_dir_ + "/chip" + std::to_string(r) + ".bin";
        cs.tmp_path = cs.final_path + ".tmp";
        cs.fd = ::open(cs.tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (cs.fd < 0) {
            if (err) *err = "open(" + cs.tmp_path + ") failed: " + std::strerror(errno);
            open_ = true;
            abort();
            return false;
        }
        cs.buf.resize(kWriteBufBytes);
        cs.buf_used = 0u;
        cs.file_offset = 0u;
        cs.records.clear();
        cs.records.reserve(65536u);
        cs.io_error = false;
        cs.io_err_msg.clear();
    }

    open_ = true;
    return true;
}

bool DsWeightCacheWriter::flush_chip(ChipStream &cs) {
    if (cs.buf_used == 0u) return !cs.io_error;
    std::string io_err;
    if (!write_all(cs.fd, cs.buf.data(), cs.buf_used, &io_err)) {
        cs.io_error = true;
        cs.io_err_msg = io_err;
        return false;
    }
    cs.buf_used = 0u;
    return true;
}

void DsWeightCacheWriter::record(size_t chip, uint32_t ch, uint64_t dram_offset, const void *data, size_t bytes) {
    if (!open_ || bytes == 0u || chip >= num_chips_) return;
    auto &cs = chips_[chip];
    if (cs.io_error) return;

    const auto *src = static_cast<const uint8_t *>(data);
    size_t remaining = bytes;
    uint64_t cur_dram = dram_offset;

    while (remaining > 0u) {
        const size_t chunk = std::min(remaining, kMaxSingleRecBytes);
        DsWeightCacheRec rec{};
        rec.ch = ch;
        rec.bytes = static_cast<uint32_t>(chunk);
        rec.dram_offset = cur_dram;
        rec.file_offset = cs.file_offset;
        cs.records.push_back(rec);

        if (chunk >= cs.buf.size()) {
            if (!flush_chip(cs)) return;
            std::string io_err;
            if (!write_all(cs.fd, src, chunk, &io_err)) {
                cs.io_error = true;
                cs.io_err_msg = io_err;
                return;
            }
        } else {
            if (cs.buf_used + chunk > cs.buf.size()) {
                if (!flush_chip(cs)) return;
            }
            std::memcpy(cs.buf.data() + cs.buf_used, src, chunk);
            cs.buf_used += chunk;
        }

        cs.file_offset += uint64_t(chunk);
        cur_dram += uint64_t(chunk);
        src += chunk;
        remaining -= chunk;
    }
}

bool DsWeightCacheWriter::finalize(const std::array<DsLayerDesc, DS_TOTAL_LAYERS> &descs, const DsDramPlan &plan,
                                   const std::vector<DsCachedExpertSlot> &hot_experts, std::string *err) {
    if (!open_ || finalized_) {
        if (err) *err = "DsWeightCacheWriter::finalize: writer is not open";
        return false;
    }

    // 1. Flush, fsync, and close all chip{r}.bin.tmp files.
    for (uint32_t r = 0u; r < num_chips_; ++r) {
        auto &cs = chips_[r];
        if (!flush_chip(cs) || cs.io_error) {
            if (err) *err = "chip" + std::to_string(r) + " write error: " + cs.io_err_msg;
            abort();
            return false;
        }
        if (::fsync(cs.fd) != 0) {
            if (err) *err = "fsync(" + cs.tmp_path + ") failed: " + std::strerror(errno);
            abort();
            return false;
        }
        (void)::posix_fadvise(cs.fd, 0, 0, POSIX_FADV_DONTNEED);
        if (::close(cs.fd) != 0) {
            cs.fd = -1;
            if (err) *err = "close(" + cs.tmp_path + ") failed: " + std::strerror(errno);
            abort();
            return false;
        }
        cs.fd = -1;
    }

    // 2. Atomically rename chip{r}.bin.tmp -> chip{r}.bin.
    for (uint32_t r = 0u; r < num_chips_; ++r) {
        auto &cs = chips_[r];
        if (::rename(cs.tmp_path.c_str(), cs.final_path.c_str()) != 0) {
            if (err) *err = "rename(" + cs.tmp_path + " -> " + cs.final_path + ") failed: " + std::strerror(errno);
            abort();
            return false;
        }
    }

    // 3. Build and write manifest.bin.tmp, fsync, close, and atomically rename -> manifest.bin.
    DsWeightCacheManifestHeader hdr{};
    hdr.magic = DS_WEIGHT_CACHE_MAGIC;
    hdr.version = DS_WEIGHT_CACHE_FORMAT_VERSION;
    hdr.num_chips = num_chips_;
    hdr.key_hash = key_hash_;
    hdr.num_layer_descs = DS_TOTAL_LAYERS;
    hdr.num_hot_experts = static_cast<uint32_t>(hot_experts.size());
    for (uint32_t r = 0u; r < num_chips_; ++r) {
        hdr.num_records[r] = uint64_t(chips_[r].records.size());
        hdr.chip_file_bytes[r] = chips_[r].file_offset;
    }
    hdr.plan_fields = DsWeightCachePlanFields::from_plan(plan);

    const std::string manifest_final = entry_dir_ + "/manifest.bin";
    const std::string manifest_tmp = manifest_final + ".tmp";
    const int mfd = ::open(manifest_tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (mfd < 0) {
        if (err) *err = "open(" + manifest_tmp + ") failed: " + std::strerror(errno);
        abort();
        return false;
    }

    bool ok = write_all(mfd, &hdr, sizeof(hdr), err) &&
              write_all(mfd, descs.data(), descs.size() * sizeof(DsLayerDesc), err);
    if (ok && !hot_experts.empty()) {
        ok = write_all(mfd, hot_experts.data(), hot_experts.size() * sizeof(DsCachedExpertSlot), err);
    }
    for (uint32_t r = 0u; ok && r < num_chips_; ++r) {
        if (!chips_[r].records.empty()) {
            ok = write_all(mfd, chips_[r].records.data(),
                           chips_[r].records.size() * sizeof(DsWeightCacheRec), err);
        }
    }
    if (ok && ::fsync(mfd) != 0) {
        if (err) *err = "fsync(" + manifest_tmp + ") failed: " + std::strerror(errno);
        ok = false;
    }
    if (::close(mfd) != 0 && ok) {
        if (err) *err = "close(" + manifest_tmp + ") failed: " + std::strerror(errno);
        ok = false;
    }
    if (!ok) {
        (void)::unlink(manifest_tmp.c_str());
        abort();
        return false;
    }
    if (::rename(manifest_tmp.c_str(), manifest_final.c_str()) != 0) {
        if (err) *err = "rename(" + manifest_tmp + " -> " + manifest_final + ") failed: " + std::strerror(errno);
        (void)::unlink(manifest_tmp.c_str());
        abort();
        return false;
    }
    fsync_dir_best_effort(entry_dir_);

    finalized_ = true;
    open_ = false;
    for (uint32_t r = 0u; r < num_chips_; ++r) {
        chips_[r].buf.clear();
        chips_[r].buf.shrink_to_fit();
    }
    return true;
}

void DsWeightCacheWriter::abort() noexcept {
    for (uint32_t r = 0u; r < DS_NUM_CHIPS; ++r) {
        auto &cs = chips_[r];
        if (cs.fd >= 0) {
            ::close(cs.fd);
            cs.fd = -1;
        }
        if (!cs.tmp_path.empty()) {
            (void)::unlink(cs.tmp_path.c_str());
            cs.tmp_path.clear();
        }
        cs.buf.clear();
        cs.buf_used = 0u;
        cs.records.clear();
        cs.io_error = false;
        cs.io_err_msg.clear();
    }
    open_ = false;
    finalized_ = false;
}

uint64_t DsWeightCacheWriter::total_bytes_written() const noexcept {
    uint64_t sum = 0u;
    for (uint32_t r = 0u; r < num_chips_; ++r) {
        sum += chips_[r].file_offset;
    }
    return sum;
}

bool DsWeightCacheReader::open_and_validate(const std::string &cache_root, const DsWeightCacheKey &key,
                                            const DsDramPlan *expected_plan, std::string *err) {
    valid_ = false;
    entry_dir_.clear();
    hot_experts_.clear();
    for (auto &rv : records_) rv.clear();

    if (cache_root.empty() || key.num_chips == 0u || key.num_chips > DS_NUM_CHIPS) {
        if (err) *err = "invalid cache_root or num_chips";
        return false;
    }

    const std::string dir = cache_root + "/" + key.hex_key();
    const std::string manifest_path = dir + "/manifest.bin";
    const int mfd = ::open(manifest_path.c_str(), O_RDONLY);
    if (mfd < 0) {
        if (err) *err = "manifest not found (" + manifest_path + ")";
        return false;
    }

    struct stat mst{};
    if (::fstat(mfd, &mst) != 0 || mst.st_size < static_cast<off_t>(sizeof(DsWeightCacheManifestHeader))) {
        ::close(mfd);
        if (err) *err = "manifest stat failed or truncated";
        return false;
    }

    DsWeightCacheManifestHeader hdr{};
    if (!read_exact(mfd, &hdr, sizeof(hdr), err)) {
        ::close(mfd);
        return false;
    }
    if (hdr.magic != DS_WEIGHT_CACHE_MAGIC) {
        ::close(mfd);
        if (err) *err = "manifest magic mismatch";
        return false;
    }
    if (hdr.version != DS_WEIGHT_CACHE_FORMAT_VERSION) {
        ::close(mfd);
        if (err) *err = "manifest format version mismatch";
        return false;
    }
    if (hdr.key_hash != key.hash()) {
        ::close(mfd);
        if (err) *err = "manifest key_hash mismatch";
        return false;
    }
    if (hdr.num_chips != key.num_chips || hdr.num_layer_descs != DS_TOTAL_LAYERS) {
        ::close(mfd);
        if (err) *err = "manifest chip count or layer desc count mismatch";
        return false;
    }
    if (expected_plan != nullptr && !hdr.plan_fields.matches_plan(*expected_plan)) {
        ::close(mfd);
        if (err) *err = "manifest DsDramPlan addresses mismatch";
        return false;
    }

    uint64_t expected_manifest_bytes =
        uint64_t(sizeof(DsWeightCacheManifestHeader)) +
        uint64_t(DS_TOTAL_LAYERS) * uint64_t(sizeof(DsLayerDesc)) +
        uint64_t(hdr.num_hot_experts) * uint64_t(sizeof(DsCachedExpertSlot));
    for (uint32_t r = 0u; r < hdr.num_chips; ++r) {
        expected_manifest_bytes += hdr.num_records[r] * uint64_t(sizeof(DsWeightCacheRec));
    }
    if (static_cast<uint64_t>(mst.st_size) != expected_manifest_bytes) {
        ::close(mfd);
        if (err) *err = "manifest file size mismatch";
        return false;
    }

    if (!read_exact(mfd, layer_descs_.data(), layer_descs_.size() * sizeof(DsLayerDesc), err)) {
        ::close(mfd);
        return false;
    }
    if (expected_plan != nullptr &&
        std::memcmp(layer_descs_.data(), expected_plan->layers.data(),
                    layer_descs_.size() * sizeof(DsLayerDesc)) != 0) {
        ::close(mfd);
        if (err) *err = "manifest DsLayerDesc array mismatch";
        return false;
    }

    hot_experts_.resize(hdr.num_hot_experts);
    if (!hot_experts_.empty() &&
        !read_exact(mfd, hot_experts_.data(), hot_experts_.size() * sizeof(DsCachedExpertSlot), err)) {
        ::close(mfd);
        return false;
    }

    for (uint32_t r = 0u; r < hdr.num_chips; ++r) {
        records_[r].resize(static_cast<size_t>(hdr.num_records[r]));
        if (!records_[r].empty() &&
            !read_exact(mfd, records_[r].data(), records_[r].size() * sizeof(DsWeightCacheRec), err)) {
            ::close(mfd);
            return false;
        }
    }
    ::close(mfd);

    // Validate all chip{r}.bin file sizes and record bounds.
    for (uint32_t r = 0u; r < hdr.num_chips; ++r) {
        const std::string cpath = dir + "/chip" + std::to_string(r) + ".bin";
        struct stat cst{};
        if (::stat(cpath.c_str(), &cst) != 0) {
            if (err) *err = "missing " + cpath;
            return false;
        }
        if (static_cast<uint64_t>(cst.st_size) != hdr.chip_file_bytes[r]) {
            if (err) *err = cpath + " size mismatch";
            return false;
        }
        for (const auto &rec : records_[r]) {
            if (rec.ch >= DS_DRAM_CHANNELS ||
                rec.file_offset > hdr.chip_file_bytes[r] ||
                uint64_t(rec.bytes) > hdr.chip_file_bytes[r] - rec.file_offset) {
                if (err) *err = "corrupt record in " + cpath;
                return false;
            }
        }
    }

    // Stage-20B + Stage-25: Verify resident hot-expert slot completeness whenever the cache contains expert-pool records.
    const uint64_t pool_base = uint64_t(hdr.plan_fields.expert_pool_dram_addr);
    const uint64_t pool_stride = uint64_t(hdr.plan_fields.expert_slot_stride);
    const uint32_t pool_slots = key.hybrid_nf2 ? key.expert_pool_num_slots : hdr.plan_fields.expert_pool_num_slots;
    if (!hot_experts_.empty() && pool_stride > 0u && pool_slots > 0u) {
        const uint32_t mxfp4_slots = key.hybrid_nf2 ? key.fixed_count : pool_slots;
        const uint64_t nf2_base = pool_base + uint64_t(mxfp4_slots) * pool_stride;
        const uint64_t nf2_slots =
            (key.hybrid_nf2 && pool_slots > mxfp4_slots) ? uint64_t(pool_slots - mxfp4_slots) : 0ull;
        const uint64_t pool_end =
            key.hybrid_nf2 ? (nf2_base + nf2_slots * uint64_t(DS_NF2_BANK_STRIDE))
                           : (pool_base + uint64_t(pool_slots) * pool_stride);
        bool has_pool_records = false;
        for (const auto &rec : records_[0]) {
            if (rec.dram_offset >= pool_base && rec.dram_offset < pool_end) {
                has_pool_records = true;
                break;
            }
        }
        if (has_pool_records) {
            std::vector<uint8_t> slot_ch_mask(pool_slots, 0u);
            for (uint32_t r = 0u; r < hdr.num_chips; ++r) {
                std::fill(slot_ch_mask.begin(), slot_ch_mask.end(), uint8_t(0u));
                for (const auto &rec : records_[r]) {
                    if (rec.dram_offset < pool_base || rec.dram_offset >= pool_end) continue;
                    if (!key.hybrid_nf2 || rec.dram_offset < nf2_base) {
                        const uint64_t rel = rec.dram_offset - pool_base;
                        if ((rel % pool_stride) != 0u) continue;
                        const uint32_t s = static_cast<uint32_t>(rel / pool_stride);
                        const size_t want_bytes = ds_expert_bank_pages(rec.ch) * DS_EXPERT_DRAM_PAGE;
                        if (s < mxfp4_slots && size_t(rec.bytes) == want_bytes) {
                            slot_ch_mask[s] |= static_cast<uint8_t>(1u << rec.ch);
                        }
                    } else {
                        const uint64_t rel = rec.dram_offset - nf2_base;
                        if ((rel % uint64_t(DS_NF2_BANK_STRIDE)) != 0u) continue;
                        const uint32_t s = mxfp4_slots + static_cast<uint32_t>(rel / uint64_t(DS_NF2_BANK_STRIDE));
                        const size_t want_bytes = ds_expert_bank_pages(rec.ch) * DS_NF2_DRAM_PAGE;
                        if (s < pool_slots && size_t(rec.bytes) == want_bytes) {
                            slot_ch_mask[s] |= static_cast<uint8_t>(1u << rec.ch);
                        }
                    }
                }
                for (const auto &entry : hot_experts_) {
                    if (entry.slot_idx >= pool_slots || slot_ch_mask[entry.slot_idx] != 0xFFu) {
                        if (err) {
                            *err = "corrupt weight cache: missing bank records on chip " + std::to_string(r) +
                                   " for resident expert slot " + std::to_string(entry.slot_idx) +
                                   " (L" + std::to_string(entry.layer) + ", E" + std::to_string(entry.expert) + ")";
                        }
                        return false;
                    }
                }
            }
        }
    }

    header_ = hdr;
    entry_dir_ = dir;
    valid_ = true;
    return true;
}

bool DsWeightCacheReader::replay_chips(bool parallel, const WriteCallback &write_cb,
                                       const FenceCallback &fence_cb, std::string *err) const {
    if (!valid_ || !write_cb) {
        if (err) *err = "DsWeightCacheReader::replay_chips: reader not valid or null callback";
        return false;
    }

    const uint32_t nchips = header_.num_chips;
    std::array<std::string, DS_NUM_CHIPS> chip_errs{};
    std::array<uint8_t, DS_NUM_CHIPS> chip_ok{};
    chip_ok.fill(1u);

    auto replay_one = [&](uint32_t r) {
        try {
            const auto &recs = records_[r];
            if (recs.empty()) return;

            const std::string cpath = entry_dir_ + "/chip" + std::to_string(r) + ".bin";
            const int fd = ::open(cpath.c_str(), O_RDONLY);
            if (fd < 0) {
                chip_errs[r] = "open(" + cpath + ") failed: " + std::strerror(errno);
                chip_ok[r] = 0u;
                return;
            }
            struct FdDropGuard {
                int fd_val = -1;
                ~FdDropGuard() {
                    if (fd_val >= 0) {
                        (void)::posix_fadvise(fd_val, 0, 0, POSIX_FADV_DONTNEED);
                        ::close(fd_val);
                    }
                }
            } fd_guard{fd};
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);

            std::vector<uint8_t> buf(kReadBufBytes);
            size_t buf_pos = 0u;
            size_t buf_len = 0u;
            uint64_t buf_file_off = 0u; // file offset corresponding to buf[buf_pos]
            uint64_t last_dropped_off = 0u;
            constexpr uint64_t kDropChunkBytes = 256ull << 20;

            auto maybe_drop_cache = [&]() {
                if (buf_file_off >= last_dropped_off + kDropChunkBytes) {
                    const uint64_t drop_to = buf_file_off & ~uint64_t(4095u);
                    if (drop_to > last_dropped_off) {
                        (void)::posix_fadvise(fd, 0, static_cast<off_t>(drop_to), POSIX_FADV_DONTNEED);
                        last_dropped_off = drop_to;
                    }
                }
            };

            auto refill_at_least = [&](size_t needed, std::string &io_err) -> bool {
                if (buf_len - buf_pos >= needed) return true;
                const size_t rem = buf_len - buf_pos;
                if (rem > 0u && buf_pos > 0u) {
                    std::memmove(buf.data(), buf.data() + buf_pos, rem);
                }
                buf_pos = 0u;
                buf_len = rem;
                while (buf_len < needed) {
                    const ssize_t n = ::read(fd, buf.data() + buf_len, buf.size() - buf_len);
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        io_err = std::string("read(") + cpath + ") failed: " + std::strerror(errno);
                        return false;
                    }
                    if (n == 0) {
                        io_err = "unexpected EOF reading " + cpath;
                        return false;
                    }
                    buf_len += static_cast<size_t>(n);
                }
                return true;
            };

            for (const auto &rec : recs) {
                if (rec.bytes == 0u) continue;
                if (buf_file_off != rec.file_offset) {
                    if (::lseek(fd, static_cast<off_t>(rec.file_offset), SEEK_SET) < 0) {
                        chip_errs[r] = "lseek(" + cpath + ") failed: " + std::strerror(errno);
                        chip_ok[r] = 0u;
                        return;
                    }
                    buf_pos = 0u;
                    buf_len = 0u;
                    buf_file_off = rec.file_offset;
                }

                if (rec.bytes <= buf.size()) {
                    if (!refill_at_least(rec.bytes, chip_errs[r])) {
                        chip_ok[r] = 0u;
                        return;
                    }
                    write_cb(r, rec.ch, rec.dram_offset, buf.data() + buf_pos, rec.bytes);
                    buf_pos += rec.bytes;
                    buf_file_off += uint64_t(rec.bytes);
                    maybe_drop_cache();
                } else {
                    // Stream oversized record (> 16 MiB) in 16 MiB chunks.
                    size_t done = 0u;
                    while (done < rec.bytes) {
                        const size_t want = std::min(buf.size(), size_t(rec.bytes) - done);
                        if (!refill_at_least(want, chip_errs[r])) {
                            chip_ok[r] = 0u;
                            return;
                        }
                        write_cb(r, rec.ch, rec.dram_offset + uint64_t(done), buf.data() + buf_pos, want);
                        buf_pos += want;
                        buf_file_off += uint64_t(want);
                        done += want;
                        maybe_drop_cache();
                    }
                }
            }

            if (fence_cb) {
                const auto &last = recs.back();
                fence_cb(r, last.ch, last.dram_offset);
            }
        } catch (const std::exception &ex) {
            chip_errs[r] = ex.what();
            chip_ok[r] = 0u;
        }
    };

    if (parallel && nchips > 1u) {
        std::vector<std::thread> threads;
        threads.reserve(nchips);
        for (uint32_t r = 0u; r < nchips; ++r) {
            threads.emplace_back(replay_one, r);
        }
        for (auto &t : threads) {
            t.join();
        }
    } else {
        for (uint32_t r = 0u; r < nchips; ++r) {
            replay_one(r);
        }
    }

    for (uint32_t r = 0u; r < nchips; ++r) {
        if (chip_ok[r] == 0u) {
            if (err) *err = "chip " + std::to_string(r) + ": " + chip_errs[r];
            return false;
        }
    }
    return true;
}

uint64_t DsWeightCacheReader::total_bytes() const noexcept {
    uint64_t sum = 0u;
    for (uint32_t r = 0u; r < header_.num_chips; ++r) {
        sum += header_.chip_file_bytes[r];
    }
    return sum;
}

} // namespace ds
