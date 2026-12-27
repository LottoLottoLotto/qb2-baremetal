// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stage-14C: Servable C11 shared library implementation (`_out/libds_regen.so`) for the
// bare-metal DeepSeek-V4.1-Flash 4-chip Blackhole + Zen-5 CPU-expert speculative engine
// with Stage-14B NVMe Weight Cache, Stage-15C DS_OP_STEP_PREFILL_256 (up to 2,048 rows,
// zero-copy PCIe HostDmaBuf cpu_miss, optional FAST_TOPK4), and Host-RAM KV Prefix Cache.

#include "ds_c_api.h"

#include "ds_config.h"
#include "ds_cpu_experts.h"
#include "ds_dspark.h"
#include "ds_expert_store.h"
#include "ds_fw_common.h"
#include "ds_model_loader.h"
#include "ds_safetensors.h"
#include "ds_weight_cache.h"
#include "nc_ttq.h"
#include "tt_qb2_session.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <immintrin.h>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

alignas(16) const uint8_t kBriscDsDecBin[] = {
#include "brisc_ds_dec.inc"
};
alignas(16) const uint8_t kWorkerDsDecNcriscBin[] = {
#include "worker_ds_dec_ncrisc.inc"
};
alignas(16) const uint8_t kWorkerDsDecTrisc0Bin[] = {
#include "worker_ds_dec_trisc0.inc"
};
alignas(16) const uint8_t kWorkerDsDecTrisc1Bin[] = {
#include "worker_ds_dec_trisc1.inc"
};
alignas(16) const uint8_t kWorkerDsDecTrisc2Bin[] = {
#include "worker_ds_dec_trisc2.inc"
};

struct DsApiError : public std::runtime_error {
    ds_status_t code;
    DsApiError(ds_status_t c, const std::string &msg) : std::runtime_error(msg), code(c) {}
};

struct EngramTables {
    bool loaded = false;
    int64_t pad = 0;
    std::vector<int64_t> token_map;          // [129280]
    int64_t multipliers[2][4]{};             // [2, 4]
    int64_t primes[2][3][8]{};               // [2, 3, 8]
    int64_t offsets[2][24]{};                // [2, 24]

    static uint16_t rd16(const uint8_t *p) {
        uint16_t v = 0u;
        std::memcpy(&v, p, 2u);
        return v;
    }
    static uint32_t rd32(const uint8_t *p) {
        uint32_t v = 0u;
        std::memcpy(&v, p, 4u);
        return v;
    }

    static const uint8_t *npy_payload(const uint8_t *buf, size_t len, size_t &out_bytes) {
        if (len < 12u || std::memcmp(buf, "\x93NUMPY", 6u) != 0) {
            throw DsApiError(DS_ERR_FORMAT, "Invalid .npy entry in tables.npz");
        }
        const uint8_t major = buf[6];
        const size_t off = (major == 1u) ? (10u + rd16(buf + 8u)) : (12u + rd32(buf + 8u));
        if (off > len) {
            throw DsApiError(DS_ERR_FORMAT, "Truncated .npy header in tables.npz");
        }
        out_bytes = len - off;
        return buf + off;
    }

    bool try_load(const std::string &path) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) return false;
        const std::streamoff tell = ifs.tellg();
        if (tell <= 0) return false;
        const size_t fsz = size_t(tell);
        ifs.seekg(0);
        std::vector<uint8_t> raw(fsz);
        if (!ifs.read(reinterpret_cast<char *>(raw.data()), std::streamsize(fsz))) {
            throw DsApiError(DS_ERR_IO, "Failed to read " + path);
        }

        std::map<std::string, std::pair<const uint8_t *, size_t>> entries;
        size_t pos = 0u;
        while (pos + 30u <= fsz && rd32(raw.data() + pos) == 0x04034B50u) {
            const uint16_t method = rd16(raw.data() + pos + 8u);
            uint64_t csize = rd32(raw.data() + pos + 18u);
            const uint16_t nlen = rd16(raw.data() + pos + 26u);
            const uint16_t elen = rd16(raw.data() + pos + 28u);
            if (method != 0u) {
                throw DsApiError(DS_ERR_FORMAT, "Compressed entry in tables.npz not supported");
            }
            const std::string name(reinterpret_cast<const char *>(raw.data() + pos + 30u), nlen);
            if (csize == 0xFFFFFFFFull && elen >= 12u) {
                const uint8_t *ex = raw.data() + pos + 30u + nlen;
                size_t eo = 0u;
                while (eo + 4u <= elen) {
                    const uint16_t eid = rd16(ex + eo);
                    const uint16_t esz = rd16(ex + eo + 2u);
                    if (eid == 0x0001u && esz >= 8u && eo + 4u + 8u <= elen) {
                        std::memcpy(&csize, ex + eo + 4u, 8u);
                        break;
                    }
                    eo += 4u + esz;
                }
            }
            const size_t data_off = pos + 30u + nlen + elen;
            if (data_off + csize > fsz) {
                throw DsApiError(DS_ERR_FORMAT, "Truncated zip entry in tables.npz");
            }
            entries[name] = {raw.data() + data_off, size_t(csize)};
            pos = data_off + size_t(csize);
        }

        auto copy_arr = [&](const std::string &name, void *dst, size_t expected_bytes) {
            const auto it = entries.find(name);
            if (it == entries.end()) {
                throw DsApiError(DS_ERR_FORMAT, "Missing " + name + " in tables.npz");
            }
            size_t pb = 0u;
            const uint8_t *p = npy_payload(it->second.first, it->second.second, pb);
            if (pb < expected_bytes) {
                throw DsApiError(DS_ERR_FORMAT, "Short payload for " + name + " in tables.npz");
            }
            std::memcpy(dst, p, expected_bytes);
        };

        copy_arr("pad.npy", &pad, sizeof(pad));
        token_map.resize(DS_VOCAB);
        copy_arr("token_map.npy", token_map.data(), DS_VOCAB * sizeof(int64_t));
        copy_arr("multipliers.npy", multipliers, sizeof(multipliers));
        copy_arr("primes.npy", primes, sizeof(primes));
        copy_arr("offsets.npy", offsets, sizeof(offsets));
        loaded = true;
        return true;
    }

    void compute_rows(const std::vector<uint32_t> &ids, size_t pos, int ei, uint64_t out_rows[24]) const {
        auto mapped = [&](int64_t idx) -> int64_t {
            if (idx < 0 || size_t(idx) >= ids.size()) return pad;
            const uint32_t tid = ids[size_t(idx)];
            return (tid < token_map.size()) ? token_map[tid] : pad;
        };
        int64_t prod[4];
        for (int back = 0; back < 4; ++back) {
            prod[back] = mapped(int64_t(pos) - back) * multipliers[ei][back];
        }
        int64_t rolling = prod[0];
        for (int i = 0; i < 3; ++i) {
            rolling ^= prod[i + 1];
            for (int h = 0; h < 8; ++h) {
                const int64_t pr = primes[ei][i][h];
                int64_t rem = rolling % pr;
                if (rem < 0) rem += pr;
                out_rows[i * 8 + h] = uint64_t(rem + offsets[ei][i * 8 + h]);
            }
        }
    }
};

bool wait_done(TtQb2Session &sess, const uint32_t lead[4], size_t nchips, uint32_t want, int timeout_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t spins = 0u;
    const uint32_t mask = sess.is_silicon() ? 255u : 3u;
    for (;;) {
        bool all = true;
        for (size_t r = 0; r < nchips; ++r) {
            if (sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, done))) != want) {
                all = false;
                break;
            }
        }
        if (all) return true;
        if (!sess.is_silicon()) {
            sess.sim_clock(4096u);
        } else {
            for (int p = 0; p < 8; ++p) _mm_pause();
        }
        if ((++spins & mask) == 0u) {
            const auto ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            if (ms > timeout_ms) return false;
            if (sess.is_silicon() && ms >= 50) usleep(20);
        }
    }
}

bool wait_router_seq(TtQb2Session &sess, const uint32_t lead[4], size_t nchips, uint32_t want, int timeout_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t spins = 0u;
    const uint32_t mask = sess.is_silicon() ? 255u : 3u;
    for (;;) {
        bool all = true;
        for (size_t r = 0; r < nchips; ++r) {
            if (sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, router_seq))) !=
                want) {
                all = false;
                break;
            }
        }
        if (all) return true;
        if (!sess.is_silicon()) {
            sess.sim_clock(4096u);
        } else {
            for (int p = 0; p < 8; ++p) _mm_pause();
        }
        if ((++spins & mask) == 0u) {
            const auto ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            if (ms > timeout_ms) return false;
            if (sess.is_silicon() && ms >= 50) usleep(10);
        }
    }
}

// Stage-24: Parallel QD=32 ::pread NVMe Engram Gather + POSIX_FADV_RANDOM/MADV_RANDOM +
//           256-Slot Exact Position Cache + 16 MiB Direct-Mapped Sub-Row BF16 Cache +
//           Single Coalesced 4-Chip DRAM Upload.
struct FastEngramStager {
    static constexpr size_t kCacheSlots = 16384u;
    static constexpr size_t kPosCacheSlots = 256u;
    static constexpr uint64_t kEmptyRow = UINT64_MAX;

    struct MissTask {
        uint8_t ei = 0u;
        uint64_t row_id = 0u;
        uint16_t *dst = nullptr;
    };

    struct PosCacheSlot {
        bool valid = false;
        uint64_t rows[24]{};
        uint16_t bf16[ds::DS_ENGRAM_ROW_WIDTH]{};
    };

    struct PosFill {
        uint8_t ei = 0u;
        size_t slot = 0u;
        uint64_t rows[24]{};
        const uint16_t *src = nullptr;
    };

    const uint8_t *w_data[2]{};
    const uint8_t *sc_data[2]{};
    int w_fd[2]{-1, -1};
    int sc_fd[2]{-1, -1};
    uint64_t w_off[2]{};
    uint64_t sc_off[2]{};
    size_t sc_nbytes[2]{0u, 0u};
    uint8_t *sc_pinned[2]{nullptr, nullptr};
    float fp8_lut[256]{};
    bool ready = false;
    std::vector<uint64_t> cache_tags[2];
    std::vector<uint16_t> cache_vals[2];
    std::vector<PosCacheSlot> pos_cache[2];
    std::vector<MissTask> misses;
    std::vector<uint16_t> stage_multi_buf;
    std::vector<uint16_t> stage_ch[2][8];

    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    bool stop = false;
    uint64_t epoch = 0u;
    size_t num_tasks = 0u;
    std::atomic<size_t> next_task{0u};
    uint32_t pending_workers = 0u;
    std::vector<std::thread> workers;

    FastEngramStager() = default;
    ~FastEngramStager() { shutdown(); }
    FastEngramStager(const FastEngramStager &) = delete;
    FastEngramStager &operator=(const FastEngramStager &) = delete;

    static inline size_t hash_pos_rows(const uint64_t rows[24]) noexcept {
        uint64_t h = 0xCBF29CE484222325ull;
        for (uint32_t k = 0u; k < 24u; ++k) {
            h ^= rows[k];
            h *= 0x100000001B3ull;
        }
        return static_cast<size_t>((h ^ (h >> 32u)) & (kPosCacheSlots - 1u));
    }

    static bool pread_exact(int fd, uint64_t off, uint8_t *dst, size_t n) noexcept {
        if (fd < 0) return false;
        size_t done = 0u;
        while (done < n) {
            const ssize_t r = ::pread(fd, dst + done, n - done, static_cast<off_t>(off + done));
            if (r > 0) {
                done += static_cast<size_t>(r);
            } else if (r < 0 && errno == EINTR) {
                continue;
            } else {
                return false;
            }
        }
        return true;
    }

    void init(const ds::DsSafetensors &st, uint32_t io_threads = 32u) {
        shutdown();
        static constexpr uint32_t kEngramLayers[2] = {1u, 14u};
        auto advise_random = [](const uint8_t *p, size_t n) {
            if (!p || n == 0u) return;
            const uintptr_t base = reinterpret_cast<uintptr_t>(p) & ~uintptr_t(4095u);
            const uintptr_t end = (reinterpret_cast<uintptr_t>(p) + n + 4095u) & ~uintptr_t(4095u);
            if (end > base) {
                (void)::madvise(reinterpret_cast<void *>(base), end - base, MADV_RANDOM);
            }
        };
        for (int ei = 0; ei < 2; ++ei) {
            const std::string p = "layers." + std::to_string(kEngramLayers[ei]) + ".engram.embed.";
            const auto *w = st.find(p + "weight");
            const auto *sc = st.find(p + "scale");
            if (!w || !sc) {
                throw DsApiError(DS_ERR_FORMAT, "Missing engram embed tensors for " + p);
            }
            w_data[ei] = w->data;
            sc_data[ei] = sc->data;
            w_fd[ei] = st.shard_fd(w->shard_index);
            sc_fd[ei] = st.shard_fd(sc->shard_index);
            w_off[ei] = w->file_offset;
            sc_off[ei] = sc->file_offset;
            sc_nbytes[ei] = sc->nbytes;
            if (w_fd[ei] >= 0) (void)::posix_fadvise(w_fd[ei], 0, 0, POSIX_FADV_RANDOM);
            if (sc_fd[ei] >= 0) (void)::posix_fadvise(sc_fd[ei], 0, 0, POSIX_FADV_RANDOM);
            advise_random(w->data, w->nbytes);
            advise_random(sc->data, sc->nbytes);
            cache_tags[ei].assign(kCacheSlots, kEmptyRow);
            cache_vals[ei].assign(kCacheSlots * 256u, 0u);
            pos_cache[ei].assign(kPosCacheSlots, PosCacheSlot{});
        }
        for (uint32_t b = 0u; b < 256u; ++b) {
            fp8_lut[b] = ds::DsSafetensors::fp8_e4m3_to_f32(static_cast<uint8_t>(b));
        }
        stage_multi_buf.resize(size_t(DS_MAX_ROWS) * 2u * ds::DS_ENGRAM_ROW_WIDTH);
        misses.reserve(1024u);
        stop = false;
        epoch = 0u;
        const uint32_t n_th = std::max(1u, io_threads);
        workers.reserve(n_th > 1u ? (n_th - 1u) : 0u);
        for (uint32_t t = 1u; t < n_th; ++t) {
            workers.emplace_back([this]() { worker_loop(); });
        }
        ready = true;
    }

    void pin_scales_in_ram(uint32_t copy_threads = 14u) noexcept {
        constexpr size_t kChunk = 16u * 1024u * 1024u;
        const uint32_t n_th = std::max(1u, copy_threads);
        for (int ei = 0; ei < 2; ++ei) {
            if (sc_nbytes[ei] == 0u || sc_pinned[ei] != nullptr) continue;
            void *mapped =
                ::mmap(nullptr, sc_nbytes[ei], PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mapped == MAP_FAILED) {
                return;
            }
            (void)::madvise(mapped, sc_nbytes[ei], MADV_HUGEPAGE);
            auto *dst = static_cast<uint8_t *>(mapped);
            const size_t total = sc_nbytes[ei];
            const size_t n_chunks = (total + kChunk - 1u) / kChunk;
            std::atomic<size_t> next_c{0u};
            auto copy_fn = [&]() {
                for (;;) {
                    const size_t c = next_c.fetch_add(1u, std::memory_order_relaxed);
                    if (c >= n_chunks) break;
                    const size_t off = c * kChunk;
                    const size_t len = std::min(kChunk, total - off);
                    if (!pread_exact(sc_fd[ei], sc_off[ei] + off, dst + off, len)) {
                        std::memcpy(dst + off, sc_data[ei] + off, len);
                    }
                }
            };
            std::vector<std::thread> ths;
            ths.reserve(n_th > 1u ? (n_th - 1u) : 0u);
            for (uint32_t t = 1u; t < n_th; ++t) {
                ths.emplace_back(copy_fn);
            }
            copy_fn();
            for (auto &t : ths) {
                if (t.joinable()) t.join();
            }
            if (sc_fd[ei] >= 0) {
                (void)::posix_fadvise(sc_fd[ei], static_cast<off_t>(sc_off[ei]), static_cast<off_t>(total),
                                      POSIX_FADV_DONTNEED);
            }
            sc_pinned[ei] = dst;
        }
    }

    void shutdown() noexcept {
        ready = false;
        if (!workers.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
                ++epoch;
            }
            cv_work.notify_all();
            for (auto &t : workers) {
                if (t.joinable()) t.join();
            }
            workers.clear();
        }
        for (int ei = 0; ei < 2; ++ei) {
            if (sc_pinned[ei] != nullptr && sc_nbytes[ei] > 0u) {
                ::munmap(sc_pinned[ei], sc_nbytes[ei]);
            }
            sc_pinned[ei] = nullptr;
        }
    }

    inline void convert_row(uint8_t ei, uint64_t row_id, uint16_t *dst) const noexcept {
        uint8_t wr_buf[256];
        uint8_t sr_buf[8];
        const uint8_t *wr = pread_exact(w_fd[ei], w_off[ei] + row_id * 256u, wr_buf, sizeof(wr_buf))
                                ? wr_buf
                                : (w_data[ei] + row_id * 256u);
        const uint8_t *sr = (sc_pinned[ei] != nullptr && (row_id + 1u) * 8u <= sc_nbytes[ei])
                                ? (sc_pinned[ei] + row_id * 8u)
                                : (pread_exact(sc_fd[ei], sc_off[ei] + row_id * 8u, sr_buf, sizeof(sr_buf))
                                       ? sr_buf
                                       : (sc_data[ei] + row_id * 8u));
        for (uint32_t b = 0u; b < 8u; ++b) {
            const uint8_t e8 = sr[b];
            const float sf = (e8 == 0u) ? 0.0f : ds_math::u2f(uint32_t(e8) << 23u);
            for (uint32_t j = 0u; j < 32u; ++j) {
                const float v = fp8_lut[wr[b * 32u + j]] * sf;
                dst[b * 32u + j] = ds_math::f32_to_bf16(v);
            }
        }
    }

    void run_tasks() noexcept {
        for (;;) {
            const size_t idx = next_task.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= num_tasks) break;
            const MissTask &mt = misses[idx];
            convert_row(mt.ei, mt.row_id, mt.dst);
        }
    }

    void worker_loop() noexcept {
        uint64_t seen = 0u;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&]() { return stop || epoch != seen; });
                if (stop) return;
                seen = epoch;
            }
            run_tasks();
            {
                std::lock_guard<std::mutex> lk(mu);
                --pending_workers;
                if (pending_workers == 0u) cv_done.notify_one();
            }
        }
    }

    void gather_misses() noexcept {
        if (misses.empty()) return;
        if (workers.empty() || misses.size() <= 1u) {
            num_tasks = misses.size();
            next_task.store(0u, std::memory_order_relaxed);
            run_tasks();
        } else {
            {
                std::lock_guard<std::mutex> lk(mu);
                num_tasks = misses.size();
                next_task.store(0u, std::memory_order_relaxed);
                pending_workers = static_cast<uint32_t>(workers.size());
                ++epoch;
            }
            cv_work.notify_all();
            run_tasks();
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return pending_workers == 0u; });
        }
        for (const auto &mt : misses) {
            const size_t slot = static_cast<size_t>((mt.row_id * 0x9E3779B97F4A7C15ull) >> 50u) & (kCacheSlots - 1u);
            cache_tags[mt.ei][slot] = mt.row_id;
            std::memcpy(cache_vals[mt.ei].data() + slot * 256u, mt.dst, 256u * sizeof(uint16_t));
        }
    }

    inline void lookup_or_queue(uint8_t ei, uint64_t row_id, uint16_t *dst) {
        const size_t slot = static_cast<size_t>((row_id * 0x9E3779B97F4A7C15ull) >> 50u) & (kCacheSlots - 1u);
        if (cache_tags[ei][slot] == row_id) {
            std::memcpy(dst, cache_vals[ei].data() + slot * 256u, 256u * sizeof(uint16_t));
        } else {
            misses.push_back(MissTask{ei, row_id, dst});
        }
    }

    void prewarm_pos(const EngramTables &tables, const std::vector<uint32_t> &ids, size_t pos) {
        if (!ready || pos >= ids.size()) return;
        misses.clear();
        PosFill pos_fills[2]{};
        uint32_t n_pos_fills = 0u;
        for (int ei = 0; ei < 2; ++ei) {
            uint64_t rows[24];
            tables.compute_rows(ids, pos, ei, rows);
            const size_t pslot = hash_pos_rows(rows);
            const PosCacheSlot &pc = pos_cache[ei][pslot];
            if (pc.valid && std::memcmp(pc.rows, rows, sizeof(rows)) == 0) {
                continue;
            }
            uint16_t *row_dst = stage_multi_buf.data() + size_t(ei) * ds::DS_ENGRAM_ROW_WIDTH;
            for (uint32_t k = 0u; k < 24u; ++k) {
                lookup_or_queue(uint8_t(ei), rows[k], row_dst + k * 256u);
            }
            PosFill &pf = pos_fills[n_pos_fills++];
            pf.ei = uint8_t(ei);
            pf.slot = pslot;
            std::memcpy(pf.rows, rows, sizeof(rows));
            pf.src = row_dst;
        }
        if (n_pos_fills == 0u) return;
        gather_misses();
        for (uint32_t i = 0u; i < n_pos_fills; ++i) {
            PosCacheSlot &pc = pos_cache[pos_fills[i].ei][pos_fills[i].slot];
            pc.valid = true;
            std::memcpy(pc.rows, pos_fills[i].rows, sizeof(pc.rows));
            std::memcpy(pc.bf16, pos_fills[i].src, ds::DS_ENGRAM_ROW_WIDTH * sizeof(uint16_t));
        }
    }

    void stage_multi_ei(TtQb2Session &sess, size_t nchips, const EngramTables &tables, const ds::DsDramPlan &plan,
                        const std::vector<uint32_t> &ids, size_t start_pos, uint32_t m_rows, uint8_t ei) {
        if (m_rows == 0u) return;
        misses.clear();
        PosFill pos_fills[DS_MAX_ROWS]{};
        uint32_t n_pos_fills = 0u;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            uint64_t rows[24];
            tables.compute_rows(ids, start_pos + r, int(ei), rows);
            uint16_t *row_dst = stage_multi_buf.data() + (size_t(r) * 2u + size_t(ei)) * ds::DS_ENGRAM_ROW_WIDTH;
            const size_t pslot = hash_pos_rows(rows);
            const PosCacheSlot &pc = pos_cache[ei][pslot];
            if (pc.valid && std::memcmp(pc.rows, rows, sizeof(rows)) == 0) {
                std::memcpy(row_dst, pc.bf16, ds::DS_ENGRAM_ROW_WIDTH * sizeof(uint16_t));
            } else {
                for (uint32_t k = 0u; k < 24u; ++k) {
                    lookup_or_queue(ei, rows[k], row_dst + k * 256u);
                }
                PosFill &pf = pos_fills[n_pos_fills++];
                pf.ei = ei;
                pf.slot = pslot;
                std::memcpy(pf.rows, rows, sizeof(rows));
                pf.src = row_dst;
            }
        }
        gather_misses();
        for (uint32_t i = 0u; i < n_pos_fills; ++i) {
            PosCacheSlot &pc = pos_cache[pos_fills[i].ei][pos_fills[i].slot];
            pc.valid = true;
            std::memcpy(pc.rows, pos_fills[i].rows, sizeof(pc.rows));
            std::memcpy(pc.bf16, pos_fills[i].src, ds::DS_ENGRAM_ROW_WIDTH * sizeof(uint16_t));
        }

        const bool parallel = ds::ds_session_parallel_dram_safe(sess);
        constexpr size_t kRowBytes = ds::DS_ENGRAM_ROW_WIDTH * sizeof(uint16_t);
        const uint32_t dram_addr = plan.embed_in_dram_addr + uint32_t(ei) * 16384u;
        const uint32_t fence_ch = m_rows - 1u;
        auto upload_chip = [&](uint32_t chip) {
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const uint16_t *src = stage_multi_buf.data() + (size_t(r) * 2u + size_t(ei)) * ds::DS_ENGRAM_ROW_WIDTH;
                sess.write_dram(chip, r, dram_addr, src, kRowBytes);
            }
            uint32_t fence_u32 = 0u;
            sess.read_dram(chip, fence_ch, dram_addr, &fence_u32, sizeof(fence_u32));
        };
        if (nchips == 4u) {
            ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
                upload_chip(chip);
            });
        } else {
            for (size_t chip = 0u; chip < nchips; ++chip) upload_chip(uint32_t(chip));
        }
    }

    void stage_multi(TtQb2Session &sess, size_t nchips, const EngramTables &tables, const ds::DsDramPlan &plan,
                     const std::vector<uint32_t> &ids, size_t start_pos, uint32_t m_rows) {
        stage_multi_ei(sess, nchips, tables, plan, ids, start_pos, m_rows, 0u);
        stage_multi_ei(sess, nchips, tables, plan, ids, start_pos, m_rows, 1u);
    }

    void stage_striped(TtQb2Session &sess, size_t nchips, const EngramTables &tables, const ds::DsDramPlan &plan,
                       const std::vector<uint32_t> &ids, size_t start_pos, uint32_t total_rows,
                       uint32_t off_l1, uint32_t off_l14) {
        const uint32_t offs[2] = {off_l1, off_l14};
        misses.clear();
        const bool use_pos_cache = (total_rows <= 64u);
        PosFill pos_fills[128u]{};
        uint32_t n_pos_fills = 0u;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            const uint32_t n_ch = (total_rows > ch) ? ((total_rows - 1u - ch) / 8u + 1u) : 0u;
            stage_ch[0][ch].resize(size_t(n_ch) * ds::DS_ENGRAM_ROW_WIDTH);
            stage_ch[1][ch].resize(size_t(n_ch) * ds::DS_ENGRAM_ROW_WIDTH);
        }
        for (uint32_t r = 0u; r < total_rows; ++r) {
            const uint32_t ch = r & 7u;
            const size_t ch_off = size_t(r >> 3) * ds::DS_ENGRAM_ROW_WIDTH;
            for (int ei = 0; ei < 2; ++ei) {
                uint64_t rows[24];
                tables.compute_rows(ids, start_pos + r, ei, rows);
                uint16_t *row_dst = stage_ch[ei][ch].data() + ch_off;
                if (use_pos_cache) {
                    const size_t pslot = hash_pos_rows(rows);
                    const PosCacheSlot &pc = pos_cache[ei][pslot];
                    if (pc.valid && std::memcmp(pc.rows, rows, sizeof(rows)) == 0) {
                        std::memcpy(row_dst, pc.bf16, ds::DS_ENGRAM_ROW_WIDTH * sizeof(uint16_t));
                        continue;
                    }
                    PosFill &pf = pos_fills[n_pos_fills++];
                    pf.ei = uint8_t(ei);
                    pf.slot = pslot;
                    std::memcpy(pf.rows, rows, sizeof(rows));
                    pf.src = row_dst;
                }
                for (uint32_t k = 0u; k < 24u; ++k) {
                    lookup_or_queue(uint8_t(ei), rows[k], row_dst + k * 256u);
                }
            }
        }
        gather_misses();
        for (uint32_t i = 0u; i < n_pos_fills; ++i) {
            PosCacheSlot &pc = pos_cache[pos_fills[i].ei][pos_fills[i].slot];
            pc.valid = true;
            std::memcpy(pc.rows, pos_fills[i].rows, sizeof(pc.rows));
            std::memcpy(pc.bf16, pos_fills[i].src, ds::DS_ENGRAM_ROW_WIDTH * sizeof(uint16_t));
        }

        const bool parallel = ds::ds_session_parallel_dram_safe(sess);
        auto upload_chip = [&](uint32_t chip) {
            for (uint32_t ei = 0u; ei < 2u; ++ei) {
                const uint32_t dram_addr = plan.scratch_dram_addr + offs[ei];
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    if (stage_ch[ei][ch].empty()) continue;
                    sess.write_dram(chip, ch, dram_addr, stage_ch[ei][ch].data(),
                                    stage_ch[ei][ch].size() * sizeof(uint16_t));
                }
            }
            if (total_rows > 0u) {
                uint32_t fence_u32 = 0u;
                sess.read_dram(chip, 0u, plan.scratch_dram_addr + offs[1], &fence_u32, sizeof(fence_u32));
            }
        };
        if (nchips == 4u) {
            ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
                upload_chip(chip);
            });
        } else {
            for (size_t chip = 0u; chip < nchips; ++chip) upload_chip(uint32_t(chip));
        }
    }
};

} // namespace

struct ds_engine {
    struct FastSlotBuf {
        struct StripedRegion {
            uint32_t dram_addr = 0u;
            std::array<std::vector<uint8_t>, 8> ch_data;
        };
        struct Ch0Region {
            uint32_t dram_addr = 0u;
            std::vector<uint8_t> data;
        };

        bool valid = false;
        uint32_t pos = 0u;
        uint32_t dspark_rem_pos = 0u;
        uint32_t saved_layers = 0u;
        bool saved_dspark = false;
        std::vector<uint32_t> tokens;

        std::vector<StripedRegion> swa_rings;
        std::vector<StripedRegion> far_kv;
        std::vector<Ch0Region> far_half_rings;
        StripedRegion dspark_hidden_ring;
        std::vector<StripedRegion> dspark_swa_rings;

        void clear() {
            valid = false;
            pos = 0u;
            dspark_rem_pos = 0u;
            saved_layers = 0u;
            saved_dspark = false;
            tokens.clear();
            swa_rings.clear();
            far_kv.clear();
            far_half_rings.clear();
            dspark_hidden_ring = StripedRegion{};
            dspark_swa_rings.clear();
        }
    };

    TtQb2Session sess;
    TtQb2Session::HostDmaBuf host_dma{};
    TtQb2Session::HostDmaBuf pcie_cpu_miss_dma{};
    bool pcie_cpu_miss_ready = false;

    ds::DsDramPlan plan{};
    ds::DsSafetensors st;
    ds::DsPackedExpertsFile packed;
    ds::DsExpertStore store;
    ds::DsCpuExperts cpu_experts;
    ds::DsAdaptivePromoter promoter;
    bool need_prewarm_step = false;
    EngramTables engram_tables;
    FastEngramStager engram_stager;
    ds::DsHugeBuffer embed_pinned;
    std::vector<ds::DsCpuExpertTask> dec_cold_tasks;
    std::vector<ds::DsCpuExpertTask> pf32_cold_tasks;

    const uint16_t *embed_bf16 = nullptr;
    size_t nchips = 0u;
    uint32_t lead[4]{};
    uint32_t step_seq = 0u;
    uint32_t rseq = 0u;
    uint32_t active_layers = DS_NUM_LAYERS;
    uint32_t far_kv_max_ctx = 32768u;
    int prefill_mode = DS_PREFILL_MODE_EXACT;

    bool has_weights = false;
    bool sim_synthetic = false;
    bool enable_engram = false;
    bool enable_dspark = false;
    bool lossy_nf2 = false;

    // Request-scoped state (cleared by ds_engine_reset)
    std::vector<uint32_t> history_tokens;
    uint32_t dspark_rem_pos = 0u;
    uint32_t cur_pos = 0u;

    // Stage-14C: Host-RAM KV Prefix Cache slots
    std::vector<FastSlotBuf> kv_slots;

    // Reusable host scratch buffers
    std::vector<uint16_t> x_in_b1;
    std::vector<uint16_t> x_in_multi;
    std::vector<uint16_t> h_norm_cpu;
    std::vector<float> cpu_out_f32;
    std::vector<uint16_t> pf256_ch_hnorm;
    std::vector<float> pf256_ch_cpu_out;
    std::vector<ds::DsCpuExpertTask> pf256_cold_tasks;
    std::vector<uint16_t> engram_row_bf16;
    std::vector<uint16_t> sim_embed_row_buf;

    // Telemetry
    double last_prefill_tps = 0.0;
    double last_decode_tps = 0.0;

    static uint32_t active_ch_slots(uint32_t total_slots, uint32_t ch) noexcept {
        return (total_slots > ch) ? ((total_slots - 1u - ch) / 8u + 1u) : 0u;
    }

    const uint16_t *get_embed_row(uint32_t tok) {
        if (embed_bf16 != nullptr) {
            return embed_bf16 + size_t(tok) * DS_DIM;
        }
        if (sim_synthetic) {
            const uint32_t seed = (tok % 997u) + 1u;
            for (uint32_t d = 0u; d < DS_DIM; ++d) {
                const uint32_t h = (seed * 2654435761u) ^ ((d + 1u) * 2246822519u);
                const float v = float(int32_t((h >> 16) & 0xFFFFu) - 32768) * (0.35f / 32768.0f);
                sim_embed_row_buf[d] = ds_math::f32_to_bf16(v);
            }
            return sim_embed_row_buf.data();
        }
        std::fill(sim_embed_row_buf.begin(), sim_embed_row_buf.end(), uint16_t(0u));
        return sim_embed_row_buf.data();
    }

    void seed_sim_synthetic_weights() {
        const DsLayerDesc &ld0 = plan.layers[0];
        constexpr uint32_t kFnChBytes = 3u * 20480u * 4u;
        std::vector<float> norm_w(640u, 1.0f);
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            sess.write_dram(0u, ch, ld0.hc_attn_addr + kFnChBytes, norm_w.data(), norm_w.size() * sizeof(float));
            sess.write_dram(0u, ch, ld0.hc_ffn_addr + kFnChBytes, norm_w.data(), norm_w.size() * sizeof(float));
        }
        float hc_meta[32]{};
        hc_meta[0] = 0.5f;
        hc_meta[1] = 0.5f;
        hc_meta[2] = 0.5f;
        for (uint32_t i = 0u; i < 24u; ++i) {
            hc_meta[3u + i] = 0.1f * std::cos(float(i + 1u));
        }
        sess.write_dram(0u, 0u, ld0.hc_attn_addr + kFnChBytes + 2560u, hc_meta, sizeof(hc_meta));
        sess.write_dram(0u, 0u, ld0.hc_ffn_addr + kFnChBytes + 2560u, hc_meta, sizeof(hc_meta));

        std::vector<float> attn_meta(1280u + 512u + 64u, 1.0f);
        for (uint32_t h = 0u; h < 64u; ++h) {
            attn_meta[1280u + 512u + h] = -0.5f + 0.1f * float(h & 15u);
        }
        sess.write_dram(0u, 0u, ld0.attn_meta_addr, attn_meta.data(), attn_meta.size() * sizeof(float));

        auto seed_bfp8 = [&](uint32_t dram_base, uint32_t n_strips, uint32_t K, uint32_t seed_mul) {
            const uint32_t strip_b = (K >> 4) * 272u;
            std::vector<float> rows16(size_t(16u) * K);
            std::vector<uint8_t> strip(strip_b);
            for (uint32_t s = 0u; s < n_strips; ++s) {
                for (uint32_t r = 0u; r < 16u; ++r) {
                    const uint32_t gr = s * 16u + r + 1u;
                    for (uint32_t k = 0u; k < K; ++k) {
                        const uint32_t h = (gr * seed_mul * 2654435761u) ^ ((k + 1u) * 2246822519u);
                        rows16[size_t(r) * K + k] =
                            float(int32_t((h >> 16) & 0xFFFFu) - 32768) * (0.08f / 32768.0f);
                    }
                }
                nc::pack_bfp8_strip_chunked(rows16.data(), K, strip.data());
                sess.write_dram(0u, s & 7u, dram_base + (s >> 3) * strip_b, strip.data(), strip.size());
            }
        };
        seed_bfp8(ld0.attn_wq_a_addr, 1280u >> 4, DS_DIM, 7u);
        seed_bfp8(ld0.attn_wkv_addr, DS_HEAD_DIM >> 4, DS_DIM, 11u);
        seed_bfp8(ld0.attn_wq_b_addr, 8192u >> 4, 1280u, 19u);
        seed_bfp8(ld0.attn_wo_a_addr, 2048u >> 4, 4096u, 23u);
        seed_bfp8(ld0.attn_wo_b_addr, DS_DIM >> 4, 2048u, 29u);

        std::vector<float> final_norm(DS_DIM, 1.0f);
        sess.write_dram(0u, 0u, plan.final_norm_dram_addr, final_norm.data(), final_norm.size() * sizeof(float));
        // First 4 strips (64 vocab tokens) of LM head so logits[0..63] and argmax are non-trivial.
        seed_bfp8(plan.lm_head_dram_addr, 4u, DS_DIM, 37u);
        sim_synthetic = true;
    }

    void snapshot_striped(FastSlotBuf::StripedRegion &reg, uint32_t dram_addr, uint32_t total_slots,
                          uint32_t slot_bytes) {
        reg.dram_addr = dram_addr;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            const uint32_t n_ch = active_ch_slots(total_slots, ch);
            const size_t nbytes = size_t(n_ch) * size_t(slot_bytes);
            reg.ch_data[ch].resize(nbytes);
            if (nbytes > 0u) {
                sess.read_dram(0u, ch, dram_addr, reg.ch_data[ch].data(), nbytes);
            }
        }
    }

    void restore_striped_on_chip(size_t chip, const FastSlotBuf::StripedRegion &reg) {
        if (reg.dram_addr == 0u) return;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            if (!reg.ch_data[ch].empty()) {
                sess.write_dram(chip, ch, reg.dram_addr, reg.ch_data[ch].data(), reg.ch_data[ch].size());
            }
        }
    }

    int save_kv_slot(int slot_id, const int32_t *tokens, int n_tokens) {
        if (slot_id < 0 || size_t(slot_id) >= kv_slots.size() || !tokens || n_tokens <= 0) {
            return DS_ERR_INVALID_ARG;
        }
        const uint32_t pos = uint32_t(n_tokens);
        if (pos > cur_pos) {
            return DS_ERR_INVALID_ARG;
        }
        for (int i = 0; i < n_tokens; ++i) {
            if (tokens[i] < 0 || uint32_t(tokens[i]) >= DS_VOCAB) {
                return DS_ERR_INVALID_ARG;
            }
        }

        FastSlotBuf tmp;
        tmp.pos = pos;
        tmp.dspark_rem_pos = std::min<uint32_t>(dspark_rem_pos, pos);
        tmp.saved_layers = active_layers;
        tmp.saved_dspark = enable_dspark;
        tmp.tokens.resize(size_t(n_tokens));
        for (int i = 0; i < n_tokens; ++i) {
            tmp.tokens[size_t(i)] = uint32_t(tokens[i]);
        }

        const uint32_t swa_slots = std::min<uint32_t>(pos, DS_SWA_RING);
        constexpr uint32_t kKvRowBytes = DS_HEAD_DIM * uint32_t(sizeof(uint16_t)); // 1024 B

        tmp.swa_rings.resize(active_layers);
        for (uint32_t l = 0u; l < active_layers; ++l) {
            const DsLayerDesc &ld = plan.layers[l];
            snapshot_striped(tmp.swa_rings[l], ld.swa_ring_addr, swa_slots, kKvRowBytes);

            if ((ld.flags & DS_LAYER_FLAG_HAS_FAR_SRC) != 0u && ld.far_kv_addr != 0u) {
                const bool is_ratio2 = (ld.flags & DS_LAYER_FLAG_FAR_RATIO2) != 0u;
                const uint32_t cap = is_ratio2 ? (far_kv_max_ctx / 2u) : far_kv_max_ctx;
                const uint32_t fslots = std::min<uint32_t>(is_ratio2 ? (pos / 2u) : pos, cap);
                FastSlotBuf::StripedRegion fkv;
                snapshot_striped(fkv, ld.far_kv_addr, fslots, kKvRowBytes);
                tmp.far_kv.push_back(std::move(fkv));

                if (is_ratio2) {
                    const uint32_t src_idx = (l == 2u) ? 0u : (l == 8u) ? 1u : 2u;
                    const uint32_t n_half = std::min<uint32_t>((pos + 1u) / 2u, 16u);
                    if (n_half > 0u) {
                        FastSlotBuf::Ch0Region hr;
                        hr.dram_addr = plan.scratch_dram_addr + 0x100000u + src_idx * 0x10000u;
                        hr.data.resize(size_t(n_half) * 4096u);
                        sess.read_dram(0u, 0u, hr.dram_addr, hr.data.data(), hr.data.size());
                        tmp.far_half_rings.push_back(std::move(hr));
                    }
                }
            }
        }

        if (enable_dspark) {
            if (active_layers >= 38u && plan.dspark_hidden_ring_dram_addr != 0u) {
                constexpr uint32_t kHiddenRowBytes = 3u * DS_DIM * uint32_t(sizeof(uint16_t)); // 30,720 B
                snapshot_striped(tmp.dspark_hidden_ring, plan.dspark_hidden_ring_dram_addr, swa_slots, kHiddenRowBytes);
            }
            for (uint32_t m = 0u; m < DS_DSPARK_LAYERS; ++m) {
                const uint32_t addr = plan.layers[DS_NUM_LAYERS + m].swa_ring_addr;
                if (addr != 0u) {
                    FastSlotBuf::StripedRegion reg;
                    snapshot_striped(reg, addr, swa_slots, kKvRowBytes);
                    tmp.dspark_swa_rings.push_back(std::move(reg));
                }
            }
        }

        tmp.valid = true;
        kv_slots[size_t(slot_id)] = std::move(tmp);
        return DS_OK;
    }

    int load_kv_slot(int slot_id) {
        if (slot_id < 0 || size_t(slot_id) >= kv_slots.size()) {
            return DS_ERR_INVALID_ARG;
        }
        const FastSlotBuf &slot = kv_slots[size_t(slot_id)];
        if (!slot.valid || slot.pos == 0u) {
            return DS_ERR_INVALID_ARG;
        }

        const bool parallel = ds::ds_session_parallel_dram_safe(sess);
        auto restore_chip = [&](uint32_t chip) {
            for (const auto &reg : slot.swa_rings) {
                restore_striped_on_chip(chip, reg);
            }
            for (const auto &reg : slot.far_kv) {
                restore_striped_on_chip(chip, reg);
            }
            for (const auto &hr : slot.far_half_rings) {
                if (!hr.data.empty()) {
                    sess.write_dram(chip, 0u, hr.dram_addr, hr.data.data(), hr.data.size());
                }
            }
            restore_striped_on_chip(chip, slot.dspark_hidden_ring);
            for (const auto &reg : slot.dspark_swa_rings) {
                restore_striped_on_chip(chip, reg);
            }
            uint32_t fence_u32 = 0u;
            sess.read_dram(chip, 0u, plan.layers[0].swa_ring_addr, &fence_u32, sizeof(fence_u32));
        };

        if (nchips == 4u) {
            ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
                restore_chip(chip);
            });
        } else {
            for (size_t chip = 0u; chip < nchips; ++chip) {
                restore_chip(uint32_t(chip));
            }
        }

        history_tokens = slot.tokens;
        cur_pos = slot.pos;
        dspark_rem_pos = slot.dspark_rem_pos;
        return int(slot.pos);
    }

    int clear_kv_slot(int slot_id) {
        if (slot_id < 0) {
            for (auto &s : kv_slots) s.clear();
            return DS_OK;
        }
        if (size_t(slot_id) >= kv_slots.size()) {
            return DS_ERR_INVALID_ARG;
        }
        kv_slots[size_t(slot_id)].clear();
        return DS_OK;
    }

    void stage_engram_rows_multi_ei(const std::vector<uint32_t> &ids, size_t start_pos, uint32_t m_rows, uint8_t ei) {
        if (!enable_engram || !engram_tables.loaded || !has_weights || !engram_stager.ready) return;
        if (ei == 0u && active_layers <= 1u) return;
        if (ei == 1u && active_layers <= 14u) return;
        engram_stager.stage_multi_ei(sess, nchips, engram_tables, plan, ids, start_pos, m_rows, ei);
    }

    void stage_engram_rows_pf32(const std::vector<uint32_t> &ids, size_t start_pos, uint32_t m_rows) {
        if (!enable_engram || !engram_tables.loaded || !has_weights || !engram_stager.ready || active_layers <= 1u) {
            return;
        }
        engram_stager.stage_striped(sess, nchips, engram_tables, plan, ids, start_pos, m_rows,
                                    DS_PF32_ENGRAM_L1_OFF, DS_PF32_ENGRAM_L14_OFF);
    }

    void service_router_handshakes_pf32(uint32_t m_rows, uint32_t num_layers) {
        const int timeout_ms = sess.is_silicon() ? 15000 : 120000;
        const bool parallel = ds::ds_session_parallel_dram_safe(sess);

        for (uint32_t l = 0u; l < num_layers; ++l) {
            ++rseq;
            if (!wait_router_seq(sess, lead, nchips, rseq, timeout_ms)) {
                throw DsApiError(DS_ERR_DEVICE, "Timeout waiting for pf32 router_seq at layer " + std::to_string(l));
            }
            DsPf32RouterOut rout{};
            if (host_dma.ptr != nullptr) {
                std::atomic_thread_fence(std::memory_order_acquire);
                std::memcpy(&rout, static_cast<const uint8_t *>(host_dma.ptr) + DS_PF32_HOST_DMA_RTR_OFF,
                            sizeof(rout));
            } else {
                sess.read_dram(0u, 0u, plan.scratch_dram_addr + DS_PF32_EXCHANGE_OFF, &rout, sizeof(rout));
            }
            const uint32_t n_uniq = rout.num_unique_experts;
            if (n_uniq == 0u || n_uniq > DS_PF32_MAX_UNIQ) {
                throw DsApiError(DS_ERR_DEVICE, "Invalid pf32 num_unique_experts=" + std::to_string(n_uniq));
            }

            DsPf32SlotsIn sin{};
            if (pf32_cold_tasks.size() < DS_PF32_MAX_UNIQ) {
                pf32_cold_tasks.resize(DS_PF32_MAX_UNIQ);
            }
            uint32_t num_cold = 0u;

            if (has_weights) {
                const auto &slot_tbl = store.slot_table();
                for (uint32_t u = 0u; u < n_uniq; ++u) {
                    const uint16_t eid = rout.unique_experts[u];
                    const uint32_t addr = (eid < ds::DS_NUM_ROUTED_EXPERTS) ? slot_tbl[l][eid] : 0u;
                    sin.slot_addrs[u] = addr;
                    if (addr != 0u) {
                        store.touch_lru(uint16_t(l), eid);
                    } else if (cpu_experts.is_ready()) {
                        ds::DsCpuExpertTask &ct = pf32_cold_tasks[num_cold++];
                        ct.expert_id = eid;
                        uint32_t act_rows = 0u;
                        for (uint32_t r = 0u; r < m_rows; ++r) {
                            float w = 0.0f;
                            for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                                if (rout.router_picks[r][k] == eid) {
                                    w = rout.router_weights[r][k];
                                    break;
                                }
                            }
                            if (w != 0.0f) ++act_rows;
                            ct.weights[r] = w;
                        }
                        promoter.record_miss(uint16_t(l), eid, act_rows);
                    }
                }
            } else {
                const uint32_t pool_slots = (plan.expert_pool_num_slots > 0u) ? plan.expert_pool_num_slots : 1u;
                for (uint32_t u = 0u; u < n_uniq; ++u) {
                    sin.slot_addrs[u] = plan.expert_pool_dram_addr + (u % pool_slots) * plan.expert_slot_stride;
                }
            }

            // Write DsPf32SlotsIn to ch0 DRAM on all chips + PCIe read fence before ringing slots_ready_seq
            if (nchips == 4u) {
                ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
                    sess.write_dram(chip, 0u, plan.scratch_dram_addr + DS_PF32_SLOTS_IN_OFF, &sin, sizeof(sin));
                    uint32_t fence_u32 = 0u;
                    sess.read_dram(chip, 0u, plan.scratch_dram_addr + DS_PF32_SLOTS_IN_OFF, &fence_u32,
                                   sizeof(fence_u32));
                });
            } else {
                for (size_t chip = 0; chip < nchips; ++chip) {
                    sess.write_dram(chip, 0u, plan.scratch_dram_addr + DS_PF32_SLOTS_IN_OFF, &sin, sizeof(sin));
                    uint32_t fence_u32 = 0u;
                    sess.read_dram(chip, 0u, plan.scratch_dram_addr + DS_PF32_SLOTS_IN_OFF, &fence_u32,
                                   sizeof(fence_u32));
                }
            }

            sess.write_l1_u32(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)),
                              (num_cold > 0u) ? 1u : 0u);
            if (num_cold == 0u) {
                sess.write_l1_u32(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)),
                                  rseq);
            }
            for (size_t chp = 0; chp < nchips; ++chp) {
                sess.write_l1_u32(chp, lead[chp],
                                  DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)), rseq);
            }

            if (num_cold > 0u) {
                if (host_dma.ptr != nullptr) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    std::memcpy(h_norm_cpu.data(), host_dma.ptr, size_t(m_rows) * DS_DIM * sizeof(uint16_t));
                } else {
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        sess.read_dram(0u, r & 7u,
                                       plan.scratch_dram_addr + DS_PF32_HNORM_OFF + (r >> 3) * (DS_DIM * 2u),
                                       h_norm_cpu.data() + size_t(r) * DS_DIM, DS_DIM * sizeof(uint16_t));
                    }
                }
                cpu_experts.compute_layer(l, h_norm_cpu.data(), m_rows, pf32_cold_tasks.data(), num_cold,
                                          cpu_out_f32.data());
                const uint32_t out_bytes = m_rows * DS_DIM * uint32_t(sizeof(float));
                sess.write_dram(0u, 0u, plan.scratch_dram_addr + DS_PF32_CPU_MISS_OUT_OFF, cpu_out_f32.data(),
                                out_bytes);
                uint32_t dram_fence = 0u;
                sess.read_dram(0u, 0u, plan.scratch_dram_addr + DS_PF32_CPU_MISS_OUT_OFF, &dram_fence,
                               sizeof(dram_fence));
                sess.write_l1_u32(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)),
                                  rseq);
            }
        }
    }

    uint32_t run_prefill_32_chunk(const std::vector<uint32_t> &all_ids, uint32_t pos_base, uint32_t m_rows,
                                  bool do_lm, uint32_t extra_pf_flags = 0u) {
        const bool parallel = ds::ds_session_parallel_dram_safe(sess);
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const uint32_t tok = all_ids[pos_base + r];
            const uint16_t *emb_row = get_embed_row(tok);
            const uint32_t ch = r & 7u;
            const uint32_t addr = plan.scratch_dram_addr + DS_PF32_EMBED_IN_OFF + (r >> 3) * (DS_DIM * 2u);
            if (nchips == 4u) {
                ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
                    sess.write_dram(chip, ch, addr, emb_row, DS_DIM * sizeof(uint16_t));
                });
            } else {
                for (size_t chip = 0; chip < nchips; ++chip) {
                    sess.write_dram(chip, ch, addr, emb_row, DS_DIM * sizeof(uint16_t));
                }
            }
        }
        if (nchips == 4u) {
            ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
                uint32_t fence_u32 = 0u;
                sess.read_dram(chip, 0u, plan.scratch_dram_addr + DS_PF32_EMBED_IN_OFF, &fence_u32, sizeof(fence_u32));
            });
        } else {
            for (size_t chip = 0; chip < nchips; ++chip) {
                uint32_t fence_u32 = 0u;
                sess.read_dram(chip, 0u, plan.scratch_dram_addr + DS_PF32_EMBED_IN_OFF, &fence_u32, sizeof(fence_u32));
            }
        }
        ++step_seq;
        DsStepMailbox cmd{};
        cmd.op = DS_OP_STEP_PREFILL_32;
        cmd.m_rows = m_rows;
        cmd.start_pos = pos_base;
        cmd.max_layers = active_layers;
        cmd.flags = (do_lm ? 1u : 0u) | extra_pf_flags;
        for (size_t chp = 0; chp < nchips; ++chp) {
            sess.write_l1(chp, lead[chp], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
            sess.write_l1_u32(chp, lead[chp], DS_L1_STEP_MB_ADDR, step_seq);
        }
        // Stage-34A: Overlap striped L1+L14 Engram staging with Layer 0 execution!
        stage_engram_rows_pf32(all_ids, pos_base, m_rows);
        service_router_handshakes_pf32(m_rows, active_layers);
        if (!wait_done(sess, lead, nchips, step_seq, sess.is_silicon() ? 60000 : 120000)) {
            throw DsApiError(DS_ERR_DEVICE, "Timeout waiting for DS_OP_STEP_PREFILL_32");
        }
        if (!do_lm) return 0u;
        DsStepMailbox out_mb{};
        sess.read_l1(0u, lead[0], DS_L1_STEP_MB_ADDR, &out_mb, sizeof(out_mb));
        return out_mb.argmax_token_id;
    }

    void stage_engram_rows_pf256(const std::vector<uint32_t> &ids, size_t start_pos, uint32_t total_rows) {
        if (!enable_engram || !engram_tables.loaded || !has_weights || !engram_stager.ready || active_layers <= 1u) {
            return;
        }
        engram_stager.stage_striped(sess, nchips, engram_tables, plan, ids, start_pos, total_rows,
                                    DS_PF256_ENGRAM_L1_OFF, DS_PF256_ENGRAM_L14_OFF);
    }

    void service_router_handshakes_pf256(uint32_t total_rows, uint32_t num_layers, bool use_pcie_cpu_miss) {
        const int timeout_ms = sess.is_silicon() ? 30000 : 180000;
        const bool parallel = ds::ds_session_parallel_dram_safe(sess);

        if (pf256_cold_tasks.size() < DS_PF256_MAX_UNIQ) {
            pf256_cold_tasks.resize(DS_PF256_MAX_UNIQ);
        }

        for (uint32_t l = 0u; l < num_layers; ++l) {
            ++rseq;
            if (!wait_router_seq(sess, lead, nchips, rseq, timeout_ms)) {
                throw DsApiError(DS_ERR_DEVICE, "Timeout waiting for pf256 router_seq at layer " + std::to_string(l));
            }
            DsPf256RouterOut rout{};
            sess.read_dram(0u, 0u, plan.scratch_dram_addr + DS_PF256_EXCHANGE_OFF, &rout, sizeof(rout));
            const uint32_t n_uniq = rout.num_unique_experts;
            if (n_uniq == 0u || n_uniq > DS_PF256_MAX_UNIQ) {
                throw DsApiError(DS_ERR_DEVICE, "Invalid pf256 num_unique_experts=" + std::to_string(n_uniq));
            }

            DsPf256SlotsIn sin{};
            uint32_t num_cold = 0u;
            if (has_weights) {
                const auto &slot_tbl = store.slot_table();
                for (uint32_t u = 0u; u < n_uniq; ++u) {
                    const uint16_t eid = rout.unique_experts[u];
                    const uint32_t addr = (eid < ds::DS_NUM_ROUTED_EXPERTS) ? slot_tbl[l][eid] : 0u;
                    sin.slot_addrs[u] = addr;
                    if (addr != 0u) {
                        store.touch_lru(uint16_t(l), eid);
                    } else if (cpu_experts.is_ready()) {
                        ds::DsCpuExpertTask &ct = pf256_cold_tasks[num_cold++];
                        ct.expert_id = eid;
                        uint32_t act_rows = 0u;
                        for (uint32_t r = 0u; r < total_rows; ++r) {
                            float w = 0.0f;
                            for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                                if (rout.router_picks[r][k] == eid) {
                                    w = rout.router_weights[r][k];
                                    break;
                                }
                            }
                            if (w != 0.0f) ++act_rows;
                            ct.weights[r] = w;
                        }
                        promoter.record_miss(uint16_t(l), eid, act_rows);
                    }
                }
            } else {
                const uint32_t pool_slots = (plan.expert_pool_num_slots > 0u) ? plan.expert_pool_num_slots : 1u;
                for (uint32_t u = 0u; u < n_uniq; ++u) {
                    const uint16_t eid = rout.unique_experts[u];
                    sin.slot_addrs[u] = plan.expert_pool_dram_addr + (eid % pool_slots) * plan.expert_slot_stride;
                }
            }

            if (nchips == 4u) {
                ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
                    sess.write_dram(chip, 0u, plan.scratch_dram_addr + DS_PF256_SLOTS_IN_OFF, &sin, sizeof(sin));
                    uint32_t fence_u32 = 0u;
                    sess.read_dram(chip, 0u, plan.scratch_dram_addr + DS_PF256_SLOTS_IN_OFF, &fence_u32,
                                   sizeof(fence_u32));
                });
            } else {
                for (size_t chip = 0; chip < nchips; ++chip) {
                    sess.write_dram(chip, 0u, plan.scratch_dram_addr + DS_PF256_SLOTS_IN_OFF, &sin, sizeof(sin));
                    uint32_t fence_u32 = 0u;
                    sess.read_dram(chip, 0u, plan.scratch_dram_addr + DS_PF256_SLOTS_IN_OFF, &fence_u32,
                                   sizeof(fence_u32));
                }
            }

            sess.write_l1_u32(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)),
                              (num_cold > 0u) ? 1u : 0u);
            if (num_cold == 0u) {
                sess.write_l1_u32(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)),
                                  rseq);
            }
            for (size_t chp = 0; chp < nchips; ++chp) {
                sess.write_l1_u32(chp, lead[chp],
                                  DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)), rseq);
            }

            if (num_cold > 0u) {
                if (use_pcie_cpu_miss && pcie_cpu_miss_dma.ptr != nullptr) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    const auto *h_norm_dma = reinterpret_cast<const uint16_t *>(
                        static_cast<const uint8_t *>(pcie_cpu_miss_dma.ptr) + DS_PF256_PCIE_HNORM_OFF);
                    auto *cpu_out_dma = reinterpret_cast<float *>(
                        static_cast<uint8_t *>(pcie_cpu_miss_dma.ptr) + DS_PF256_PCIE_CPU_MISS_OUT_OFF);
                    cpu_experts.compute_layer(l, h_norm_dma, total_rows, pf256_cold_tasks.data(), num_cold,
                                              cpu_out_dma);
                    std::atomic_thread_fence(std::memory_order_release);
                    sess.write_l1_u32(0u, lead[0],
                                      DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), rseq);
                } else {
                    if (h_norm_cpu.size() < size_t(total_rows) * DS_DIM) {
                        h_norm_cpu.resize(size_t(total_rows) * DS_DIM);
                    }
                    if (cpu_out_f32.size() < size_t(total_rows) * DS_DIM) {
                        cpu_out_f32.resize(size_t(total_rows) * DS_DIM);
                    }
                    const size_t max_per_ch = (size_t(total_rows) + 7u) / 8u;
                    if (pf256_ch_hnorm.size() < max_per_ch * DS_DIM) {
                        pf256_ch_hnorm.resize(max_per_ch * DS_DIM);
                    }
                    if (pf256_ch_cpu_out.size() < max_per_ch * DS_DIM) {
                        pf256_ch_cpu_out.resize(max_per_ch * DS_DIM);
                    }
                    for (uint32_t ch = 0u; ch < 8u; ++ch) {
                        const uint32_t n_ch = active_ch_slots(total_rows, ch);
                        if (n_ch == 0u) continue;
                        sess.read_dram(0u, ch, plan.scratch_dram_addr + DS_PF256_HNORM_OFF, pf256_ch_hnorm.data(),
                                       size_t(n_ch) * DS_DIM * sizeof(uint16_t));
                        for (uint32_t i = 0u; i < n_ch; ++i) {
                            const uint32_t r = (i << 3) | ch;
                            std::memcpy(h_norm_cpu.data() + size_t(r) * DS_DIM,
                                        pf256_ch_hnorm.data() + size_t(i) * DS_DIM, DS_DIM * sizeof(uint16_t));
                        }
                    }
                    cpu_experts.compute_layer(l, h_norm_cpu.data(), total_rows, pf256_cold_tasks.data(), num_cold,
                                              cpu_out_f32.data());
                    for (uint32_t ch = 0u; ch < 8u; ++ch) {
                        const uint32_t n_ch = active_ch_slots(total_rows, ch);
                        if (n_ch == 0u) continue;
                        for (uint32_t i = 0u; i < n_ch; ++i) {
                            const uint32_t r = (i << 3) | ch;
                            std::memcpy(pf256_ch_cpu_out.data() + size_t(i) * DS_DIM,
                                        cpu_out_f32.data() + size_t(r) * DS_DIM, DS_DIM * sizeof(float));
                        }
                        sess.write_dram(0u, ch, plan.scratch_dram_addr + DS_PF256_CPU_MISS_OUT_OFF,
                                        pf256_ch_cpu_out.data(), size_t(n_ch) * DS_DIM * sizeof(float));
                    }
                    for (uint32_t ch = 0u; ch < 8u; ++ch) {
                        if (total_rows <= ch) continue;
                        uint32_t dram_fence = 0u;
                        sess.read_dram(0u, ch, plan.scratch_dram_addr + DS_PF256_CPU_MISS_OUT_OFF, &dram_fence,
                                       sizeof(dram_fence));
                    }
                    sess.write_l1_u32(0u, lead[0],
                                      DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), rseq);
                }
            }
        }
    }

    uint32_t run_prefill_256_chunk(const std::vector<uint32_t> &all_ids, uint32_t pos_base, uint32_t total_rows,
                                   bool do_lm, uint32_t extra_pf_flags = 0u) {
        const bool parallel = ds::ds_session_parallel_dram_safe(sess);

        std::vector<uint16_t> ch_emb[8];
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            const uint32_t n_ch = active_ch_slots(total_rows, ch);
            ch_emb[ch].resize(size_t(n_ch) * DS_DIM);
        }
        for (uint32_t r = 0u; r < total_rows; ++r) {
            const uint32_t tok = all_ids[pos_base + r];
            const uint16_t *emb_row = get_embed_row(tok);
            std::memcpy(ch_emb[r & 7u].data() + size_t(r >> 3) * DS_DIM, emb_row, DS_DIM * sizeof(uint16_t));
        }
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            if (ch_emb[ch].empty()) continue;
            const uint32_t addr = plan.scratch_dram_addr + DS_PF256_EMBED_IN_OFF;
            const size_t nbytes = ch_emb[ch].size() * sizeof(uint16_t);
            if (nchips == 4u) {
                ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
                    sess.write_dram(chip, ch, addr, ch_emb[ch].data(), nbytes);
                });
            } else {
                for (size_t chip = 0; chip < nchips; ++chip) {
                    sess.write_dram(chip, ch, addr, ch_emb[ch].data(), nbytes);
                }
            }
        }
        if (nchips == 4u) {
            ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
                uint32_t fence_u32 = 0u;
                sess.read_dram(chip, 0u, plan.scratch_dram_addr + DS_PF256_EMBED_IN_OFF, &fence_u32, sizeof(fence_u32));
            });
        } else {
            for (size_t chip = 0; chip < nchips; ++chip) {
                uint32_t fence_u32 = 0u;
                sess.read_dram(chip, 0u, plan.scratch_dram_addr + DS_PF256_EMBED_IN_OFF, &fence_u32, sizeof(fence_u32));
            }
        }

        const bool use_pcie_cpu_miss = pcie_cpu_miss_ready && (total_rows <= DS_PF256_MAX_ROWS);
        ++step_seq;
        DsStepMailbox cmd{};
        cmd.op = DS_OP_STEP_PREFILL_256;
        cmd.m_rows = total_rows;
        cmd.start_pos = pos_base;
        cmd.max_layers = active_layers;
        cmd.flags = (do_lm ? 1u : 0u) | extra_pf_flags | (use_pcie_cpu_miss ? DS_PF_FLAG_PCIE_CPU_MISS : 0u);
        for (size_t chp = 0; chp < nchips; ++chp) {
            sess.write_l1(chp, lead[chp], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
            sess.write_l1_u32(chp, lead[chp], DS_L1_STEP_MB_ADDR, step_seq);
        }
        // Stage-34A: Overlap striped L1+L14 Engram staging with Layer 0 execution!
        stage_engram_rows_pf256(all_ids, pos_base, total_rows);
        service_router_handshakes_pf256(total_rows, active_layers, use_pcie_cpu_miss);
        if (!wait_done(sess, lead, nchips, step_seq, sess.is_silicon() ? 120000 : 240000)) {
            throw DsApiError(DS_ERR_DEVICE, "Timeout waiting for DS_OP_STEP_PREFILL_256");
        }
        if (!do_lm) return 0u;
        DsStepMailbox out_mb{};
        sess.read_l1(0u, lead[0], DS_L1_STEP_MB_ADDR, &out_mb, sizeof(out_mb));
        return out_mb.argmax_token_id;
    }

    uint32_t prefill_range(size_t start_pos, size_t total_tokens, bool want_logits, float *out_logits,
                           size_t logits_cap) {
        const size_t batch_end = want_logits ? (total_tokens - 1u) : total_tokens;
        const size_t batch_len = (batch_end > start_pos) ? (batch_end - start_pos) : 0u;
        const bool use_pf256 = (batch_len > DS_PF32_MAX_ROWS);
        const uint32_t extra_pf_flags =
            (prefill_mode == DS_PREFILL_MODE_FAST_TOPK4 && batch_len >= 256u) ? DS_PF_FLAG_FAST_TOPK4 : 0u;

        uint32_t last_tok = 0u;
        size_t pos = start_pos;
        while (pos < batch_end) {
            const uint32_t rem = uint32_t(batch_end - pos);
            const uint32_t max_chunk = use_pf256 ? DS_PF256_MAX_ROWS : DS_PF32_MAX_ROWS;
            const uint32_t chunk_m = (rem >= max_chunk) ? max_chunk : rem;
            const bool is_last = (!want_logits && (pos + chunk_m == total_tokens));
            if (use_pf256) {
                last_tok = run_prefill_256_chunk(history_tokens, uint32_t(pos), chunk_m, is_last, extra_pf_flags);
            } else {
                last_tok = run_prefill_32_chunk(history_tokens, uint32_t(pos), chunk_m, is_last, extra_pf_flags);
            }
            pos += chunk_m;

            // 300W TDP live_aiclk_mhz pacing between prefill chunks
            if (sess.is_silicon() && pos < total_tokens) {
                const uint32_t clk = sess.live_aiclk_mhz(0u);
                if (clk > 0u && clk < 950u) {
                    usleep(50000);
                }
            }
        }

        if (want_logits) {
            const size_t last_pos = total_tokens - 1u;
            last_tok = run_b1_step(history_tokens, uint32_t(last_pos), history_tokens[last_pos], true, out_logits,
                                   logits_cap);
        }
        cur_pos = uint32_t(total_tokens);
        return last_tok;
    }

    void service_router_handshakes(uint32_t m_rows, uint32_t num_layers,
                                   const std::function<void()> &stage_l14_fn = nullptr) {
        constexpr uint32_t kRtrOff = uint32_t(offsetof(DsStepMailbox, router_seq));
        constexpr uint32_t kRtrEnd = uint32_t(offsetof(DsStepMailbox, _pad_rtr));
        alignas(16) uint8_t rtr_buf[kRtrEnd - kRtrOff]{};
        const int timeout_ms = sess.is_silicon() ? 10000 : 120000;
        if (dec_cold_tasks.size() < DS_MAX_UNIQUE_EXPERTS) {
            dec_cold_tasks.resize(DS_MAX_UNIQUE_EXPERTS);
        }
        uint32_t ack_buf[2u + DS_MAX_UNIQUE_EXPERTS]{};
        bool l14_staged = !static_cast<bool>(stage_l14_fn);

        for (uint32_t l = 0u; l < num_layers; ++l) {
            if (l == 13u && !l14_staged) {
                stage_l14_fn();
                l14_staged = true;
            }
            ++rseq;
            if (!wait_router_seq(sess, lead, nchips, rseq, timeout_ms)) {
                throw DsApiError(DS_ERR_DEVICE, "Timeout waiting for router_seq at layer " + std::to_string(l));
            }
            if (host_dma.ptr != nullptr) {
                std::atomic_thread_fence(std::memory_order_acquire);
                std::memcpy(rtr_buf, static_cast<const uint8_t *>(host_dma.ptr) + 0x10000u, sizeof(rtr_buf));
            } else {
                sess.read_l1(0u, lead[0], DS_L1_STEP_MB_ADDR + kRtrOff, rtr_buf, sizeof(rtr_buf));
            }
            DsStepMailbox rtr_mb{};
            std::memcpy(reinterpret_cast<uint8_t *>(&rtr_mb) + kRtrOff, rtr_buf, sizeof(rtr_buf));
            const uint32_t n_uniq = rtr_mb.num_unique_experts;
            if (n_uniq == 0u || n_uniq > DS_MAX_UNIQUE_EXPERTS) {
                throw DsApiError(DS_ERR_DEVICE, "Invalid num_unique_experts=" + std::to_string(n_uniq));
            }

            ack_buf[0] = 0u; // missing_mask
            ack_buf[1] = 0u; // missing_mask_hi
            uint32_t num_cold = 0u;

            if (has_weights) {
                const auto &slot_tbl = store.slot_table();
                for (uint32_t u = 0u; u < n_uniq; ++u) {
                    const uint16_t eid = rtr_mb.unique_expert_ids[u];
                    const uint32_t addr = (eid < ds::DS_NUM_ROUTED_EXPERTS) ? slot_tbl[l][eid] : 0u;
                    ack_buf[2u + u] = addr;
                    if (addr != 0u) {
                        store.touch_lru(uint16_t(l), eid);
                    } else if (cpu_experts.is_ready()) {
                        ds::DsCpuExpertTask &ct = dec_cold_tasks[num_cold++];
                        ct.expert_id = eid;
                        uint32_t act_rows = 0u;
                        for (uint32_t r = 0u; r < m_rows; ++r) {
                            float w = 0.0f;
                            for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                                if (rtr_mb.router_picks[r][k] == eid) {
                                    w = rtr_mb.router_weights[r][k];
                                    break;
                                }
                            }
                            if (w != 0.0f) ++act_rows;
                            ct.weights[r] = w;
                        }
                        promoter.record_miss(uint16_t(l), eid, act_rows);
                    }
                }
            } else {
                for (uint32_t u = 0u; u < n_uniq; ++u) {
                    ack_buf[2u + u] = plan.expert_pool_dram_addr + u * plan.expert_slot_stride;
                }
            }

            // Unblock chips immediately (coalesced missing_mask..slot_addrs write, THEN slots_ready_seq LAST!)
            sess.write_l1_u32(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)),
                              (num_cold > 0u) ? 1u : 0u);
            if (num_cold == 0u) {
                sess.write_l1_u32(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)),
                                  rseq);
            }
            const size_t ack_bytes = size_t(2u + n_uniq) * sizeof(uint32_t);
            for (size_t r = 0; r < nchips; ++r) {
                sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask)),
                              ack_buf, ack_bytes);
                sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)),
                                  rseq);
            }

            if (num_cold == 0u && l < 13u && !l14_staged) {
                stage_l14_fn();
                l14_staged = true;
            }

            if (num_cold > 0u) {
                if (host_dma.ptr != nullptr) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    std::memcpy(h_norm_cpu.data(), host_dma.ptr, size_t(m_rows) * DS_DIM * sizeof(uint16_t));
                } else {
                    const uint32_t h_l1 = (m_rows > 1u) ? DS_L1_HNORM_UNTILED_SAVE : DS_L1_H_NORM_ADDR;
                    sess.read_l1(0u, lead[0], h_l1, h_norm_cpu.data(), size_t(m_rows) * DS_DIM * sizeof(uint16_t));
                }
                cpu_experts.compute_layer(l, h_norm_cpu.data(), m_rows, dec_cold_tasks.data(), num_cold,
                                          cpu_out_f32.data());
                const uint32_t out_bytes = m_rows * DS_DIM * uint32_t(sizeof(float));
                sess.write_dram(0u, 0u, plan.scratch_dram_addr + DS_CPU_MISS_OUT_OFF, cpu_out_f32.data(), out_bytes);
                uint32_t dram_fence = 0u;
                sess.read_dram(0u, 0u, plan.scratch_dram_addr + DS_CPU_MISS_OUT_OFF, &dram_fence, sizeof(dram_fence));
                sess.write_l1_u32(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)),
                                  rseq);
            }
        }
    }

    uint32_t run_b1_step(const std::vector<uint32_t> &all_ids, uint32_t pos, uint32_t tok, bool do_lm,
                         float *out_logits, size_t logits_cap) {
        const uint16_t *row = get_embed_row(tok);
        for (uint32_t s = 0u; s < 4u; ++s) {
            std::memcpy(x_in_b1.data() + size_t(s) * DS_DIM, row, DS_DIM * sizeof(uint16_t));
        }
        for (size_t r = 0; r < nchips; ++r) {
            sess.write_l1(r, lead[r], DS_L1_X_STREAMS_ADDR, x_in_b1.data(), x_in_b1.size() * sizeof(uint16_t));
        }
        ++step_seq;
        DsStepMailbox cmd{};
        cmd.op = DS_OP_STEP_DECODE_40L;
        cmd.m_rows = 1u;
        cmd.start_pos = pos;
        cmd.max_layers = active_layers;
        cmd.flags = do_lm ? 1u : 0u;
        for (size_t r = 0; r < nchips; ++r) {
            sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
            sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
        }
        stage_engram_rows_multi_ei(all_ids, pos, 1u, 0u);
        service_router_handshakes(1u, active_layers,
                                  [&]() { stage_engram_rows_multi_ei(all_ids, pos, 1u, 1u); });
        if (!wait_done(sess, lead, nchips, step_seq, sess.is_silicon() ? 15000 : 120000)) {
            throw DsApiError(DS_ERR_DEVICE, "Timeout waiting for B=1 decode step");
        }
        if (!do_lm) return 0u;

        if (out_logits != nullptr && logits_cap > 0u) {
            size_t written = 0u;
            for (size_t r = 0; r < nchips && written < logits_cap; ++r) {
                const size_t take = std::min<size_t>(DS_VOCAB_CHIP, logits_cap - written);
                sess.read_l1(r, lead[r], DS_L1_SCRATCH_ADDR, out_logits + written, take * sizeof(float));
                written += take;
            }
        }

        uint32_t best_tok = 0u;
        float best_val = -1e30f;
        for (size_t r = 0; r < nchips; ++r) {
            const uint32_t tid = sess.read_l1_u32(
                r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, argmax_token_id)));
            const float lv = ds_math::u2f(
                sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, argmax_logit))));
            if (lv > best_val) {
                best_val = lv;
                best_tok = tid;
            }
        }
        return best_tok;
    }

    void run_dspark_draft(uint32_t pos_base, uint32_t last_tok, uint32_t rem_start, uint32_t rem_cnt,
                          std::array<uint32_t, DS_DSPARK_BLOCK_SIZE> &draft_out,
                          std::array<float, DS_DSPARK_BLOCK_SIZE> &conf_out,
                          uint32_t flush_cap = 0u, uint32_t *flushed_in_draft_out = nullptr) {
        if (flushed_in_draft_out != nullptr) *flushed_in_draft_out = 0u;
        if (embed_bf16 != nullptr) {
            if (nchips == 4u) {
                ds::ds_upload_replicated_ch0_4chip(sess, plan.embed_in_dram_addr,
                                                   embed_bf16 + size_t(last_tok) * DS_DIM, DS_DIM * 2u);
            } else {
                for (size_t r = 0; r < nchips; ++r) {
                    sess.write_dram(r, 0u, plan.embed_in_dram_addr, embed_bf16 + size_t(last_tok) * DS_DIM,
                                    DS_DIM * 2u);
                }
            }
        }
        ++step_seq;
        DsStepMailbox cmd{};
        cmd.op = DS_OP_STEP_DSPARK;
        cmd.m_rows = DS_DSPARK_BLOCK_SIZE;
        cmd.start_pos = pos_base;
        cmd.unit_arg0 = last_tok;
        cmd.unit_arg1 = rem_start;
        cmd.unit_arg2 = rem_cnt;
        for (size_t r = 0; r < nchips; ++r) {
            sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
            sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
        }
        if (has_weights && sess.is_silicon()) {
            auto dspark_done = [&]() {
                return sess.read_l1_u32(0u, lead[0],
                                        DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, done))) == step_seq;
            };
            if (enable_engram && engram_tables.loaded && engram_stager.ready && pos_base > 0u &&
                pos_base <= history_tokens.size() && !dspark_done()) {
                engram_stager.prewarm_pos(engram_tables, history_tokens, size_t(pos_base - 1u));
            }
            if (promoter.is_ready() && !promoter.is_disabled()) {
                uint32_t flushed_so_far = 0u;
                if (flush_cap > 0u && promoter.ready_count() > 0u && !dspark_done()) {
                    ds::DsAdaptivePromoteStats ps0{};
                    std::string perr;
                    if (!promoter.flush_ready_to_store(store, flush_cap, &ps0, &perr, dspark_done)) {
                        throw DsApiError(DS_ERR_DEVICE, "DsAdaptivePromoter::flush_ready_to_store(dspark0) failed: " + perr);
                    }
                    flushed_so_far += uint32_t(ps0.promoted_count);
                }
                const uint32_t max_pack = need_prewarm_step ? 32u : 12u;
                const uint32_t min_sc = need_prewarm_step ? 2u : 3u;
                uint32_t packed_so_far = 0u;
                while (packed_so_far < max_pack && !dspark_done()) {
                    const uint32_t step_pack = std::min<uint32_t>(2u, max_pack - packed_so_far);
                    const uint32_t got = promoter.pack_top_candidates_until(store, step_pack, min_sc, dspark_done);
                    if (got == 0u) break;
                    packed_so_far += got;
                    if (flushed_so_far < flush_cap && promoter.ready_count() > 0u && !dspark_done()) {
                        ds::DsAdaptivePromoteStats ps1{};
                        std::string perr;
                        if (!promoter.flush_ready_to_store(store, flush_cap - flushed_so_far, &ps1, &perr, dspark_done)) {
                            throw DsApiError(DS_ERR_DEVICE,
                                             "DsAdaptivePromoter::flush_ready_to_store(dspark1) failed: " + perr);
                        }
                        flushed_so_far += uint32_t(ps1.promoted_count);
                    }
                }
                if (flushed_in_draft_out != nullptr) {
                    *flushed_in_draft_out = flushed_so_far;
                }
            }
            if (promoter.is_ready() && !promoter.is_disabled() && !dspark_done()) {
                uint16_t ul = 0u;
                uint16_t ue = 0u;
                if (store.peek_first_unpinned_lru(ul, ue, 64u)) {
                    (void)cpu_experts.ensure_expert_pinned(ul, ue, store.slot_table());
                }
            }
        }
        if (!wait_done(sess, lead, nchips, step_seq, sess.is_silicon() ? 30000 : 120000)) {
            throw DsApiError(DS_ERR_DEVICE, "Timeout waiting for DS_OP_STEP_DSPARK");
        }
        constexpr uint32_t kDspOff = uint32_t(offsetof(DsStepMailbox, draft_tokens));
        constexpr uint32_t kDspEnd = uint32_t(offsetof(DsStepMailbox, draft_confidences) +
                                              sizeof(DsStepMailbox::draft_confidences));
        DsStepMailbox out_mb{};
        sess.read_l1(0u, lead[0], DS_L1_STEP_MB_ADDR + kDspOff,
                     reinterpret_cast<uint8_t *>(&out_mb) + kDspOff, kDspEnd - kDspOff);
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            draft_out[b] = out_mb.draft_tokens[b];
            conf_out[b] = out_mb.draft_confidences[b];
        }
    }

    void run_verify_multi(const std::vector<uint32_t> &ctx_with_batch, uint32_t pos_base,
                          const std::array<uint32_t, 6> &batch_toks, uint32_t m_rows, bool do_lm,
                          std::array<uint32_t, 6> &verified_out) {
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const uint16_t *row = get_embed_row(batch_toks[r]);
            std::memcpy(x_in_multi.data() + size_t(r) * DS_DIM, row, DS_DIM * sizeof(uint16_t));
        }
        for (size_t chp = 0; chp < nchips; ++chp) {
            sess.write_l1(chp, lead[chp], DS_L1_X_ACT_ADDR, x_in_multi.data(),
                          size_t(m_rows) * DS_DIM * sizeof(uint16_t));
        }
        ++step_seq;
        DsStepMailbox cmd{};
        cmd.op = DS_OP_STEP_DECODE_40L;
        cmd.m_rows = m_rows;
        cmd.start_pos = pos_base;
        cmd.max_layers = active_layers;
        cmd.flags = do_lm ? 1u : 0u;
        for (size_t chp = 0; chp < nchips; ++chp) {
            sess.write_l1(chp, lead[chp], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
            sess.write_l1_u32(chp, lead[chp], DS_L1_STEP_MB_ADDR, step_seq);
        }
        // Stage-34A: Overlap L1 Engram (ei=0) with Layer 0, and L14 Engram (ei=1) inside L0..L13!
        stage_engram_rows_multi_ei(ctx_with_batch, pos_base, m_rows, 0u);
        service_router_handshakes(m_rows, active_layers,
                                  [&]() { stage_engram_rows_multi_ei(ctx_with_batch, pos_base, m_rows, 1u); });
        if (!wait_done(sess, lead, nchips, step_seq, sess.is_silicon() ? 30000 : 120000)) {
            throw DsApiError(DS_ERR_DEVICE, "Timeout waiting for multi-row verify");
        }
        if (!do_lm) return;
        constexpr uint32_t kVtokOff = uint32_t(offsetof(DsStepMailbox, verified_tokens));
        uint32_t vtok[DS_MAX_ROWS]{};
        sess.read_l1(0u, lead[0], DS_L1_STEP_MB_ADDR + kVtokOff, vtok, m_rows * sizeof(uint32_t));
        for (uint32_t r = 0u; r < m_rows; ++r) {
            verified_out[r] = vtok[r];
        }
    }
};

extern "C" {

const char *ds_status_str(ds_status_t status) {
    switch (status) {
        case DS_OK: return "DS_OK";
        case DS_ERR_INVALID_ARG: return "DS_ERR_INVALID_ARG";
        case DS_ERR_IO: return "DS_ERR_IO";
        case DS_ERR_FORMAT: return "DS_ERR_FORMAT";
        case DS_ERR_OOM: return "DS_ERR_OOM";
        case DS_ERR_DEVICE: return "DS_ERR_DEVICE";
        case DS_ERR_NOT_IMPLEMENTED: return "DS_ERR_NOT_IMPLEMENTED";
    }
    return "DS_ERR_UNKNOWN";
}

ds_status_t ds_engine_create(const ds_engine_config_t *cfg, ds_engine_t **out_engine) {
    if (!cfg || !out_engine) return DS_ERR_INVALID_ARG;
    *out_engine = nullptr;

    try {
        const bool use_sim = (cfg->use_sim != 0u);
        const size_t nchips = (cfg->num_chips == 0u) ? (use_sim ? 1u : 4u) : size_t(cfg->num_chips);
        if (use_sim) {
            if (!cfg->sim_path || cfg->sim_path[0] == '\0' || nchips != 1u) {
                return DS_ERR_INVALID_ARG;
            }
        } else {
            if (!cfg->checkpoint_dir || cfg->checkpoint_dir[0] == '\0' || nchips != 4u) {
                return DS_ERR_INVALID_ARG;
            }
        }

        auto eng = std::make_unique<ds_engine>();
        eng->nchips = nchips;
        eng->enable_engram = (cfg->enable_engram != 0u);
        eng->enable_dspark = (cfg->enable_dspark != 0u);
        eng->prefill_mode = cfg->prefill_mode;
        const size_t n_kv_slots = (cfg->max_kv_slots > 0) ? size_t(cfg->max_kv_slots) : 8u;
        eng->kv_slots.resize(n_kv_slots);

        eng->x_in_b1.resize(4u * DS_DIM, 0u);
        eng->x_in_multi.resize(DS_MAX_ROWS * DS_DIM, 0u);
        eng->h_norm_cpu.resize(DS_PF32_MAX_ROWS * DS_DIM, 0u);
        eng->cpu_out_f32.resize(DS_PF32_MAX_ROWS * DS_DIM, 0.0f);
        eng->engram_row_bf16.resize(ds::DS_ENGRAM_ROW_WIDTH, 0u);
        eng->sim_embed_row_buf.resize(DS_DIM, 0u);

        eng->lossy_nf2 = (cfg->expert_mode == DS_EXPERT_MODE_LOSSY_NF2);
        if (!eng->lossy_nf2 && cfg->expert_mode == DS_EXPERT_MODE_LOSSLESS) {
            if (const char *em_env = std::getenv("DS_EXPERT_MODE");
                em_env != nullptr && (std::strcmp(em_env, "lossy") == 0 || std::strcmp(em_env, "nf2") == 0)) {
                eng->lossy_nf2 = true;
            }
        }

        std::string err;
        ds::DsDramPlanConfig pcfg{};
        pcfg.include_dspark = eng->enable_dspark;
        pcfg.lossy_bfp4_dense = eng->lossy_nf2;
        if (cfg->max_context > 32768u) {
            pcfg.far_kv_max_ctx = cfg->max_context;
        }
        eng->far_kv_max_ctx = pcfg.far_kv_max_ctx;
        eng->plan = ds::compute_dram_plan(pcfg);
        if (!eng->plan.verify(&err)) {
            throw DsApiError(DS_ERR_INVALID_ARG, "DRAM plan verify failed: " + err);
        }

        eng->sess.open(use_sim ? TtFirmwareBackend::sim : TtFirmwareBackend::silicon,
                       use_sim ? cfg->sim_path : nullptr, nchips);
        if (eng->sess.num_chips() != nchips) {
            throw DsApiError(DS_ERR_DEVICE, "Unexpected chip count");
        }
        if (eng->sess.is_silicon()) {
            eng->sess.apply_dvfs(1350u, true);
        }

        eng->host_dma = eng->sess.alloc_host_dma_buf(0u, 524288u);

        // Stage-15C: Pin 64 MiB HostDmaBuf on Chip 0 for zero-copy prefill cpu_miss (h_norm 20 MiB + cpu_miss_out 40 MiB).
        constexpr uint32_t kPcieCpuMissMinBytes =
            DS_PF256_PCIE_CPU_MISS_OUT_OFF + DS_PF256_MAX_ROWS * DS_DIM * uint32_t(sizeof(float));
        constexpr uint32_t kPcieCpuMissBufBytes = 64u * 1024u * 1024u;
        if (eng->sess.is_silicon()) {
            eng->pcie_cpu_miss_dma = eng->sess.alloc_host_dma_buf(0u, kPcieCpuMissBufBytes);
            eng->pcie_cpu_miss_ready = (eng->pcie_cpu_miss_dma.ptr != nullptr &&
                                        eng->pcie_cpu_miss_dma.noc_addr != 0ull &&
                                        eng->pcie_cpu_miss_dma.pcie_noc0_coord != 0u &&
                                        eng->pcie_cpu_miss_dma.size >= kPcieCpuMissMinBytes);
            if (!eng->pcie_cpu_miss_ready && eng->pcie_cpu_miss_dma.ptr != nullptr) {
                eng->sess.free_host_dma_buf(eng->pcie_cpu_miss_dma);
                eng->pcie_cpu_miss_dma = TtQb2Session::HostDmaBuf{};
            }
        }

        std::vector<std::vector<uint32_t>> core_coords(nchips);
        std::vector<std::vector<uint8_t>> per_chip_cfgs(nchips);

        eng->sess.hold_all_brisc();
        for (size_t r = 0; r < nchips; ++r) {
            const auto &g = eng->sess.grid(r);
            eng->lead[r] = g.coords[0];
            core_coords[r] = g.coords;
            per_chip_cfgs[r].resize(g.coords.size() * sizeof(DsDecodeConfig), 0u);

            const uint32_t y0 = g.rows.front();
            const uint32_t y1 = g.rows.back();
            for (size_t ti = 0; ti < g.coords.size(); ++ti) {
                const uint32_t coord = g.coords[ti];
                DsDecodeConfig dcfg{};
                eng->plan.apply_to_config(dcfg);
                dcfg.core_rank = uint32_t(ti);
                dcfg.num_cores = uint32_t(g.coords.size());
                dcfg.chip_rank = uint32_t(r);
                dcfg.num_chips = uint32_t(nchips);
                dcfg.my_coord = coord;
                dcfg.lead_coord = eng->lead[r];
                dcfg.lead_noc1_coord = eng->lead[r];
                dcfg.is_silicon = eng->sess.is_silicon() ? 1u : 0u;
                if (r == 0u && ti == 0u && eng->host_dma.ptr != nullptr) {
                    dcfg.host_dma_pcie_noc0 = eng->host_dma.pcie_noc0_coord;
                    dcfg.host_dma_noc_lo = uint32_t(eng->host_dma.noc_addr & 0xFFFFFFFFull);
                    dcfg.host_dma_noc_hi = uint32_t(eng->host_dma.noc_addr >> 32);
                }
                if (r == 0u && eng->pcie_cpu_miss_ready) {
                    dcfg.pcie_pull_pcie_noc0 = eng->pcie_cpu_miss_dma.pcie_noc0_coord;
                    dcfg.pcie_pull_noc_lo = uint32_t(eng->pcie_cpu_miss_dma.noc_addr & 0xFFFFFFFFull);
                    dcfg.pcie_pull_noc_hi = uint32_t(eng->pcie_cpu_miss_dma.noc_addr >> 32);
                }
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    dcfg.dram_noc0[ch] = TtQb2Session::dram_noc0_coord(ch, coord >> 6);
                    dcfg.dram_noc1[ch] = TtQb2Session::dram_noc1_coord(ch);
                }
                for (uint32_t lane = 0u; lane < 4u; ++lane) {
                    dcfg.eth_noc1[lane] = g.eth_coords[lane];
                }
                dcfg.num_rects = uint32_t(std::min<size_t>(g.col_runs.size(), 4u));
                for (uint32_t ri = 0u; ri < dcfg.num_rects; ++ri) {
                    dcfg.rects[ri][0] = g.col_runs[ri].first;
                    dcfg.rects[ri][1] = y0;
                    dcfg.rects[ri][2] = g.col_runs[ri].second;
                    dcfg.rects[ri][3] = y1;
                }
                dcfg.grid_rows = uint32_t(g.rows.size());
                dcfg.grid_cols = uint32_t(g.cols.size());
                dcfg.grid_row = uint32_t(ti) / dcfg.grid_cols;
                dcfg.grid_col = uint32_t(ti) % dcfg.grid_cols;
                for (size_t cj = 0; cj < g.coords.size() && cj < DS_MAX_CORES; ++cj) {
                    dcfg.all_coords[cj] = g.coords[cj];
                }
                std::memcpy(per_chip_cfgs[r].data() + ti * sizeof(DsDecodeConfig), &dcfg, sizeof(dcfg));
            }

            eng->sess.load_l1_all_cores(r, DS_L1_NCRISC_ADDR, kWorkerDsDecNcriscBin, sizeof(kWorkerDsDecNcriscBin));
            eng->sess.load_l1_all_cores(r, DS_L1_TRISC0_ADDR, kWorkerDsDecTrisc0Bin, sizeof(kWorkerDsDecTrisc0Bin));
            eng->sess.load_l1_all_cores(r, DS_L1_TRISC1_ADDR, kWorkerDsDecTrisc1Bin, sizeof(kWorkerDsDecTrisc1Bin));
            eng->sess.load_l1_all_cores(r, DS_L1_TRISC2_ADDR, kWorkerDsDecTrisc2Bin, sizeof(kWorkerDsDecTrisc2Bin));
            eng->sess.multicast_l1(r, DS_L1_LAYERS_ADDR, eng->plan.layers.data(),
                                   DS_TOTAL_LAYERS * sizeof(DsLayerDesc));
            std::vector<uint8_t> zero_mb(sizeof(DsStepMailbox), 0u);
            eng->sess.multicast_l1(r, DS_L1_STEP_MB_ADDR, zero_mb.data(), zero_mb.size());
        }

        eng->sess.fast_boot_image(kBriscDsDecBin, sizeof(kBriscDsDecBin),
                                  DS_L1_SYNC_GO_ADDR, 0x1000u,
                                  DS_L1_CFG_ADDR, sizeof(DsDecodeConfig),
                                  core_coords, per_chip_cfgs,
                                  DS_L1_STEP_MB_ADDR, sizeof(DsStepMailbox), 0u,
                                  use_sim ? nullptr : eng->lead, DS_L1_ETH_DONE_ADDR);
        if (!wait_done(eng->sess, eng->lead, nchips, DS_BOOT_READY_MAGIC, 30000)) {
            throw DsApiError(DS_ERR_DEVICE, "Timeout waiting for DS_BOOT_READY_MAGIC");
        }

        if (use_sim && (!cfg->checkpoint_dir || cfg->checkpoint_dir[0] == '\0')) {
            // Lightweight libttsim.so mode (no 476 GB checkpoint required): run 1 layer with
            // deterministic synthetic non-zero weights & embeddings for real KV/logits verification.
            eng->has_weights = false;
            eng->active_layers = 1u;
            eng->seed_sim_synthetic_weights();
            *out_engine = eng.release();
            return DS_OK;
        }

        // Full checkpoint load (4-chip silicon)
        if (!eng->st.open(cfg->checkpoint_dir, &err)) {
            throw DsApiError(DS_ERR_IO, "DsSafetensors::open failed: " + err);
        }
        const ds::DsTensorView *emb = eng->st.find("embed.weight");
        if (!emb || emb->dtype != ds::DsDtype::BF16 || emb->shape[1] != DS_DIM) {
            throw DsApiError(DS_ERR_FORMAT, "Missing or invalid embed.weight");
        }
        if (!eng->embed_pinned.allocate(emb->nbytes, false, &err)) {
            throw DsApiError(DS_ERR_OOM, "embed_pinned.allocate failed: " + err);
        }
        std::memcpy(eng->embed_pinned.data(), emb->data, emb->nbytes);
        eng->embed_bf16 = reinterpret_cast<const uint16_t *>(eng->embed_pinned.data());

        if (cfg->packed_experts_path && cfg->packed_experts_path[0] != '\0') {
            if (!eng->packed.open(cfg->packed_experts_path, "", &err)) {
                throw DsApiError(DS_ERR_IO, "DsPackedExpertsFile::open failed: " + err);
            }
        }

        if (eng->enable_engram) {
            const char *env_tables = std::getenv("DS_TABLES_NPZ");
            bool ok = false;
            if (env_tables && env_tables[0] != '\0') {
                ok = eng->engram_tables.try_load(env_tables);
            }
            if (!ok) {
                ok = eng->engram_tables.try_load(std::string(cfg->checkpoint_dir) + "/tables.npz");
            }
            if (!ok) {
                ok = eng->engram_tables.try_load("/home/ttuser/work/scratch/deepseek_ref/tables.npz");
            }
            if (!ok) {
                throw DsApiError(DS_ERR_IO, "enable_engram=1 but tables.npz not found");
            }
            eng->engram_stager.init(eng->st, 32u);
        }

        if (!eng->cpu_experts.init(eng->st, 0u, &err)) {
            throw DsApiError(DS_ERR_DEVICE, "DsCpuExperts::init failed: " + err);
        }

        uint32_t card_slots = 0u;
        uint32_t default_hot = 0u;
        uint32_t hot_slots = 0u;
        uint32_t dynamic_slots = 0u;
        if (eng->lossy_nf2) {
            const uint64_t total_pool_bank_bytes =
                uint64_t(eng->plan.expert_pool_num_slots) * uint64_t(eng->plan.expert_slot_stride);
            hot_slots = (cfg->hot_expert_slots > 0u) ? cfg->hot_expert_slots : ds::DS_DEFAULT_LOSSY_HOT_MXFP4_SLOTS;
            if (!eng->store.init_hybrid_nf2(hot_slots, eng->plan.expert_pool_dram_addr, total_pool_bank_bytes, &err)) {
                throw DsApiError(DS_ERR_DEVICE, "DsExpertStore::init_hybrid_nf2 failed: " + err);
            }
            card_slots = eng->store.card_slots();
            default_hot = hot_slots;
            dynamic_slots = card_slots - hot_slots;
        } else {
            card_slots =
                (cfg->card_expert_slots > 0u && cfg->card_expert_slots <= eng->plan.expert_pool_num_slots)
                    ? cfg->card_expert_slots
                    : eng->plan.expert_pool_num_slots;
            default_hot = (card_slots > 1024u) ? (card_slots - 1024u) : card_slots;
            hot_slots =
                (cfg->hot_expert_slots > 0u && cfg->hot_expert_slots <= card_slots) ? cfg->hot_expert_slots : default_hot;
            dynamic_slots = card_slots - hot_slots;

            if (!eng->store.init(uint32_t(nchips), card_slots, eng->plan.expert_pool_dram_addr,
                                 eng->plan.expert_slot_stride, false, &err)) {
                throw DsApiError(DS_ERR_DEVICE, "DsExpertStore::init failed: " + err);
            }
        }
        if (eng->packed.is_open()) {
            eng->store.attach_packed_file(&eng->packed);
        }
        eng->store.attach_safetensors(&eng->st);
        eng->store.bind_session(eng->sess);

        uint32_t expert_counts[DS_NUM_LAYERS][ds::DS_NUM_ROUTED_EXPERTS]{};
        if (cfg->expert_use_path && cfg->expert_use_path[0] != '\0') {
            if (!ds::ds_load_expert_use_npy(cfg->expert_use_path, expert_counts, nullptr, &err)) {
                throw DsApiError(DS_ERR_IO, "ds_load_expert_use_npy failed: " + err);
            }
        } else {
            for (uint32_t l = 0u; l < DS_NUM_LAYERS; ++l) {
                for (uint32_t e = 0u; e < ds::DS_NUM_ROUTED_EXPERTS; ++e) {
                    expert_counts[l][e] = 1u;
                }
            }
        }

        // Stage-14B: Persistent NVMe 4-chip pre-packed weight cache (~24 s warm boot)
        std::string weight_cache_dir;
        if (!use_sim) {
            if (cfg->weight_cache_dir != nullptr) {
                weight_cache_dir = cfg->weight_cache_dir; // "" disables cache
            } else {
                const char *env_wc = std::getenv("DS_WEIGHT_CACHE");
                if (env_wc != nullptr && (env_wc[0] == '\0' || std::strcmp(env_wc, "0") == 0 ||
                                          std::strcmp(env_wc, "off") == 0 || std::strcmp(env_wc, "OFF") == 0)) {
                    weight_cache_dir.clear();
                } else {
                    weight_cache_dir = ds::ds_default_weight_cache_dir();
                }
            }
        }

        ds::DsWeightCacheKey wckey{};
        wckey.checkpoint_dir = cfg->checkpoint_dir ? cfg->checkpoint_dir : "";
        wckey.experts_bin_path = cfg->packed_experts_path ? cfg->packed_experts_path : "";
        wckey.expert_use_path = cfg->expert_use_path ? cfg->expert_use_path : "";
        wckey.num_chips = uint32_t(nchips);
        wckey.expert_pool_num_slots = card_slots;
        wckey.fixed_count = hot_slots;
        wckey.dynamic_slots = dynamic_slots;
        wckey.hybrid_nf2 = eng->lossy_nf2;
        wckey.lossy_bfp4_dense = eng->lossy_nf2;

        bool warm_loaded = false;
        if (!weight_cache_dir.empty()) {
            ds::DsWeightCacheReader reader;
            std::string cache_err;
            if (reader.open_and_validate(weight_cache_dir, wckey, &eng->plan, &cache_err)) {
                if (!reader.replay_to_session(eng->sess, ds::ds_session_parallel_dram_safe(eng->sess), &err)) {
                    throw DsApiError(DS_ERR_DEVICE, "DsWeightCacheReader::replay_to_session failed: " + err);
                }
                if (!eng->store.restore_cached_slots(reader.hot_experts(), &err)) {
                    throw DsApiError(DS_ERR_DEVICE, "DsExpertStore::restore_cached_slots failed: " + err);
                }
                warm_loaded = true;
            }
        }

        if (!warm_loaded) {
            ds::DsWeightCacheWriter writer;
            bool recording_cache = false;
            if (!weight_cache_dir.empty()) {
                std::string cache_err;
                if (writer.open(weight_cache_dir, wckey, &cache_err)) {
                    recording_cache = true;
                    eng->sess.set_write_dram_tap([&writer](size_t r, uint32_t ch, uint64_t offset, const void *data,
                                                           size_t bytes) {
                        writer.record(r, ch, offset, data, bytes);
                    });
                }
            }
            struct TapResetGuard {
                TtQb2Session &s;
                ~TapResetGuard() { s.set_write_dram_tap(nullptr); }
            } tap_guard{eng->sess};

            for (uint32_t l = 0u; l < DS_NUM_LAYERS; ++l) {
                if (!ds::ds_load_layer_weights_decode(eng->sess, eng->st, eng->plan, l, &err)) {
                    throw DsApiError(DS_ERR_DEVICE, "ds_load_layer_weights_decode failed: " + err);
                }
            }
            if (!ds::ds_load_lm_head_weights_decode(eng->sess, eng->st, eng->plan, &err)) {
                throw DsApiError(DS_ERR_DEVICE, "ds_load_lm_head_weights_decode failed: " + err);
            }
            if (eng->enable_dspark) {
                if (!ds::ds_load_dspark_weights_4chip(eng->sess, eng->st, eng->plan, true, 8u, &err)) {
                    throw DsApiError(DS_ERR_DEVICE, "ds_load_dspark_weights_4chip failed: " + err);
                }
            }

            eng->store.preload_hot_experts(expert_counts, hot_slots, true, &err, card_slots);
            eng->sess.set_write_dram_tap(nullptr);
            if (recording_cache) {
                std::string cache_err;
                (void)writer.finalize(eng->plan.layers, eng->plan, eng->store.export_resident_slots(), &cache_err);
            }
        }

        // Stage-21B: Zero runtime KV rings + PF32/decode scratch across all chips x 8 channels (<30 ms)
        // so stale GDDR6 bytes from previous workloads never leak into KV/scratch buffers.
        {
            constexpr uint32_t kZeroScratchChBytes =
                10u * 1024u * 1024u; // 0x000000..0xA00000 (decode + half_ring + PF32)
            constexpr uint32_t kZeroSwaChBytes = (DS_SWA_RING / ds::DS_DRAM_CHANNELS) * DS_HEAD_DIM * 2u; // 20,480 B
            constexpr uint32_t kZeroFarChBytes = 512u * 1024u; // first 4,096 Far-KV slots across 8 ch
            constexpr uint32_t kZeroHiddenChBytes =
                (DS_SWA_RING / ds::DS_DRAM_CHANNELS) * 3u * DS_DIM * 2u; // 614,400 B
            std::vector<uint8_t> zbuf(kZeroScratchChBytes, 0u);
            auto zero_chip = [&](uint32_t chip) {
                for (uint32_t ch = 0u; ch < ds::DS_DRAM_CHANNELS; ++ch) {
                    eng->sess.write_dram(chip, ch, eng->plan.scratch_dram_addr, zbuf.data(), kZeroScratchChBytes);
                    eng->sess.write_dram(chip, ch, eng->plan.embed_in_dram_addr, zbuf.data(), 32768u);
                    if (eng->plan.dspark_hidden_ring_dram_addr != 0u) {
                        eng->sess.write_dram(chip, ch, eng->plan.dspark_hidden_ring_dram_addr, zbuf.data(),
                                             kZeroHiddenChBytes);
                    }
                    for (uint32_t l = 0u; l < DS_TOTAL_LAYERS; ++l) {
                        if (eng->plan.layers[l].swa_ring_addr != 0u) {
                            eng->sess.write_dram(chip, ch, eng->plan.layers[l].swa_ring_addr, zbuf.data(),
                                                 kZeroSwaChBytes);
                        }
                        if (eng->plan.layers[l].far_kv_addr != 0u) {
                            eng->sess.write_dram(chip, ch, eng->plan.layers[l].far_kv_addr, zbuf.data(),
                                                 kZeroFarChBytes);
                        }
                    }
                }
                uint32_t fence_u32 = 0u;
                eng->sess.read_dram(chip, 0u, eng->plan.scratch_dram_addr, &fence_u32, sizeof(fence_u32));
            };
            if (nchips == 4u) {
                ds::ds_chip_upload_pool().run_4chip(ds::ds_session_parallel_dram_safe(eng->sess),
                                                    [&](uint32_t chip, uint8_t *) { zero_chip(chip); });
            } else {
                for (uint32_t chip = 0u; chip < uint32_t(nchips); ++chip) {
                    zero_chip(chip);
                }
            }
        }

        // Stage-22: Unlock 3,370 tail fixed slots into dynamic LRU AFTER warm-load / cache finalize
        // (preserving DsWeightCacheKey!), expanding adaptive GDDR6 working set to 4,394 slots!
        // (Skipped in Stage-25 hybrid K-NF2 mode where all 6,066 K-NF2 slots are already dynamic LRU.)
        if (!eng->lossy_nf2 && card_slots == eng->plan.expert_pool_num_slots && hot_slots == default_hot &&
            eng->store.fixed_count() > 1024u) {
            uint32_t unlock_tail_fixed = 3370u;
            if (const char *uenv = std::getenv("DS_UNLOCK_FIXED"); uenv != nullptr && *uenv != '\0') {
                unlock_tail_fixed = static_cast<uint32_t>(std::strtoul(uenv, nullptr, 10));
            }
            if (unlock_tail_fixed > 0u && eng->store.fixed_count() > unlock_tail_fixed) {
                (void)eng->store.unlock_tail_fixed_to_dynamic(unlock_tail_fixed);
            }
        }

        eng->st.release_page_cache();

        const auto ranked = ds::ds_rank_experts_by_use(expert_counts);
        size_t target_ddr5_slots =
            (cfg->host_expert_slots > 0u)
                ? size_t(cfg->host_expert_slots)
                : (eng->lossy_nf2 ? (size_t(DS_NUM_LAYERS) * ds::DS_NUM_ROUTED_EXPERTS - eng->store.fixed_count())
                                  : ds::DS_DEFAULT_DDR5_EXPERT_SLOTS);
        if (cfg->host_expert_slots == 0u) {
            if (const char *denv = std::getenv("DS_DDR5_EXPERT_SLOTS"); denv != nullptr && *denv != '\0') {
                target_ddr5_slots = static_cast<size_t>(std::strtoull(denv, nullptr, 10));
            }
        }
        const auto cold_order = ds::ds_build_exclusive_ddr5_pin_order(ranked, eng->store, target_ddr5_slots);
        if (!cold_order.empty()) {
            const bool pin_ok = eng->lossy_nf2
                                    ? eng->cpu_experts.pin_cold_experts_nf2_in_ram(cold_order, cold_order.size(), 14u,
                                                                                   &err)
                                    : eng->cpu_experts.pin_cold_experts_in_ram(cold_order, cold_order.size(), 14u, &err);
            if (!pin_ok) {
                throw DsApiError(DS_ERR_OOM, "pin_cold_experts failed: " + err);
            }
            eng->st.release_page_cache();
        }
        if (eng->sess.is_silicon()) {
            eng->engram_stager.pin_scales_in_ram(14u);
        }
        DsEngine *eng_raw = eng.get();
        eng->store.set_evict_prepare_callback([eng_raw](uint16_t vl, uint16_t ve) {
            (void)eng_raw->cpu_experts.ensure_expert_pinned(vl, ve, eng_raw->store.slot_table());
        });
        eng->store.set_is_ddr5_pinned_callback([eng_raw](uint16_t l, uint16_t e) {
            return eng_raw->cpu_experts.is_expert_pinned(l, e);
        });
        if (!eng->promoter.init(&eng->cpu_experts, 48u, 8u, &err)) {
            throw DsApiError(DS_ERR_OOM, "DsAdaptivePromoter::init failed: " + err);
        }
        if (const char *dp_env = std::getenv("DS_DISABLE_PREPACKER");
            dp_env != nullptr && dp_env[0] != '\0' && std::strcmp(dp_env, "0") != 0) {
            eng->promoter.set_disabled(true);
        }

        eng->has_weights = true;
        eng->active_layers = DS_NUM_LAYERS;
        *out_engine = eng.release();
        return DS_OK;
    } catch (const DsApiError &e) {
        return e.code;
    } catch (const std::bad_alloc &) {
        return DS_ERR_OOM;
    } catch (const std::invalid_argument &) {
        return DS_ERR_INVALID_ARG;
    } catch (const std::exception &) {
        return DS_ERR_DEVICE;
    } catch (...) {
        return DS_ERR_DEVICE;
    }
}

ds_status_t ds_engine_reset(ds_engine_t *engine) {
    if (!engine) return DS_ERR_INVALID_ARG;
    try {
        engine->history_tokens.clear();
        engine->dspark_rem_pos = 0u;
        engine->cur_pos = 0u;
        engine->promoter.reset_session();
        engine->need_prewarm_step = true;
        return DS_OK;
    } catch (...) {
        return DS_ERR_DEVICE;
    }
}

ds_status_t ds_engine_prefill(ds_engine_t *engine, const int32_t *token_ids, size_t num_tokens,
                              float *out_logits, size_t logits_cap) {
    if (!engine || !token_ids || num_tokens == 0u) return DS_ERR_INVALID_ARG;

    try {
        engine->history_tokens.clear();
        engine->history_tokens.reserve(num_tokens + 64u);
        for (size_t i = 0u; i < num_tokens; ++i) {
            if (token_ids[i] < 0 || uint32_t(token_ids[i]) >= DS_VOCAB) {
                return DS_ERR_INVALID_ARG;
            }
            engine->history_tokens.push_back(uint32_t(token_ids[i]));
        }
        engine->dspark_rem_pos = 0u;
        engine->promoter.reset_session();
        engine->need_prewarm_step = true;

        const bool want_logits = (out_logits != nullptr && logits_cap > 0u);
        const auto t_pf0 = std::chrono::steady_clock::now();
        (void)engine->prefill_range(0u, num_tokens, want_logits, out_logits, logits_cap);
        const double wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
        engine->last_prefill_tps = (wall_ms > 0.0) ? (double(num_tokens) * 1000.0 / wall_ms) : 0.0;
        return DS_OK;
    } catch (const DsApiError &e) {
        return e.code;
    } catch (const std::bad_alloc &) {
        return DS_ERR_OOM;
    } catch (const std::exception &) {
        return DS_ERR_DEVICE;
    } catch (...) {
        return DS_ERR_DEVICE;
    }
}

ds_status_t ds_engine_decode_step(ds_engine_t *engine, int32_t token_id, uint32_t pos,
                                  float *out_logits, size_t logits_cap) {
    if (!engine || token_id < 0 || uint32_t(token_id) >= DS_VOCAB) return DS_ERR_INVALID_ARG;

    try {
        if (engine->history_tokens.size() <= size_t(pos)) {
            engine->history_tokens.resize(size_t(pos) + 1u, ds::DS_PAD_TOKEN_ID);
        }
        engine->history_tokens[pos] = uint32_t(token_id);

        const auto t0 = std::chrono::steady_clock::now();
        engine->run_b1_step(engine->history_tokens, pos, uint32_t(token_id), true, out_logits, logits_cap);
        const double wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        engine->cur_pos = pos + 1u;
        engine->last_decode_tps = (wall_ms > 0.0) ? (1000.0 / wall_ms) : 0.0;
        return DS_OK;
    } catch (const DsApiError &e) {
        return e.code;
    } catch (const std::bad_alloc &) {
        return DS_ERR_OOM;
    } catch (const std::exception &) {
        return DS_ERR_DEVICE;
    } catch (...) {
        return DS_ERR_DEVICE;
    }
}

ds_status_t ds_engine_spec_step(ds_engine_t *engine, int32_t last_token_id, uint32_t pos,
                                float conf_thresh, int32_t *out_tokens, size_t max_out_tokens,
                                size_t *out_num_accepted) {
    if (!engine || !out_tokens || !out_num_accepted || max_out_tokens == 0u ||
        last_token_id < 0 || uint32_t(last_token_id) >= DS_VOCAB) {
        return DS_ERR_INVALID_ARG;
    }
    *out_num_accepted = 0u;

    try {
        if (engine->history_tokens.size() <= size_t(pos)) {
            engine->history_tokens.resize(size_t(pos) + 1u, ds::DS_PAD_TOKEN_ID);
        } else {
            engine->history_tokens.resize(size_t(pos) + 1u);
        }
        engine->history_tokens[pos] = uint32_t(last_token_id);

        const auto t0 = std::chrono::steady_clock::now();

        if (!engine->enable_dspark || max_out_tokens == 1u) {
            const uint32_t tok = engine->run_b1_step(engine->history_tokens, pos, uint32_t(last_token_id), true,
                                                     nullptr, 0u);
            engine->history_tokens.push_back(tok);
            out_tokens[0] = int32_t(tok);
            *out_num_accepted = 1u;
            const double wall_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            engine->cur_pos = pos + 2u;
            engine->last_decode_tps = (wall_ms > 0.0) ? (1000.0 / wall_ms) : 0.0;
            return DS_OK;
        }

        std::array<uint32_t, DS_DSPARK_BLOCK_SIZE> draft{};
        std::array<float, DS_DSPARK_BLOCK_SIZE> draft_conf{};

        // 1. Prompt-Copy 4-Gram Drafting (0.00 ms, lossless)
        bool ngram_hit = false;
        if (engine->history_tokens.size() >= 9u) {
            const size_t n = engine->history_tokens.size();
            const uint32_t t0_id = engine->history_tokens[n - 4u];
            const uint32_t t1_id = engine->history_tokens[n - 3u];
            const uint32_t t2_id = engine->history_tokens[n - 2u];
            const uint32_t t3_id = engine->history_tokens[n - 1u];
            for (size_t i = n - 9u;; --i) {
                if (engine->history_tokens[i] == t0_id && engine->history_tokens[i + 1u] == t1_id &&
                    engine->history_tokens[i + 2u] == t2_id && engine->history_tokens[i + 3u] == t3_id) {
                    for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                        draft[b] = engine->history_tokens[i + 4u + b];
                        draft_conf[b] = 0.90f;
                    }
                    ngram_hit = true;
                    break;
                }
                if (i == 0u) break;
            }
        }

        // 2. DSpark 3-layer MTP Drafter (Stage-27: overlaps pre-pack + GDDR6 promotion flush inside DSpark!)
        const uint32_t flush_cap = engine->need_prewarm_step ? 16u : (engine->lossy_nf2 ? 10u : 6u);
        uint32_t flushed_in_draft = 0u;
        if (!ngram_hit) {
            uint32_t rem_start = engine->dspark_rem_pos;
            uint32_t rem_cnt = (pos > engine->dspark_rem_pos) ? (pos - engine->dspark_rem_pos) : 0u;
            if (rem_cnt > 128u) {
                rem_start = pos - 128u;
                rem_cnt = 128u;
            }
            engine->run_dspark_draft(pos + 1u, uint32_t(last_token_id), rem_start, rem_cnt, draft, draft_conf,
                                     flush_cap, &flushed_in_draft);
            engine->dspark_rem_pos = pos;
        }

        // 3. Confidence-Guided Adaptive Verify Depth (m_rows = 2..6)
        uint32_t k_use = DS_DSPARK_BLOCK_SIZE;
        if (conf_thresh > 0.0f) {
            k_use = 0u;
            for (uint32_t k = 0u; k < DS_DSPARK_BLOCK_SIZE; ++k) {
                if (draft_conf[k] >= conf_thresh) {
                    k_use = k + 1u;
                } else {
                    break;
                }
            }
            if (k_use < 1u) k_use = 1u;
        }
        if (size_t(k_use) + 1u > max_out_tokens) {
            k_use = uint32_t(max_out_tokens - 1u);
        }
        const uint32_t m_rows = k_use + 1u;

        std::array<uint32_t, 6> batch{};
        batch[0] = uint32_t(last_token_id);
        std::vector<uint32_t> ctx_batch = engine->history_tokens;
        for (uint32_t b = 0u; b < k_use; ++b) {
            batch[b + 1u] = draft[b];
            ctx_batch.push_back(draft[b]);
        }

        std::array<uint32_t, 6> verified{};
        const uint32_t rem_flush = (flush_cap > flushed_in_draft) ? (flush_cap - flushed_in_draft) : 0u;
        if (engine->has_weights && engine->sess.is_silicon() && engine->promoter.is_ready() &&
            !engine->promoter.is_disabled() && rem_flush > 0u && engine->promoter.ready_count() > 0u) {
            std::string perr;
            if (!engine->promoter.flush_ready_to_store(engine->store, rem_flush, nullptr, &perr)) {
                throw DsApiError(DS_ERR_DEVICE, "DsAdaptivePromoter::flush_ready_to_store failed: " + perr);
            }
        }
        engine->need_prewarm_step = false;
        engine->run_verify_multi(ctx_batch, pos, batch, m_rows, true, verified);

        // 4. Bit-exact greedy acceptance
        size_t emitted = 0u;
        bool hit_eos = false;
        while (emitted < k_use && verified[emitted] == draft[emitted]) {
            const uint32_t tok = draft[emitted];
            out_tokens[emitted] = int32_t(tok);
            engine->history_tokens.push_back(tok);
            ++emitted;
            if (tok == ds::DS_EOS_TOKEN_ID || emitted >= max_out_tokens) {
                hit_eos = true;
                break;
            }
        }
        if (!hit_eos && emitted < max_out_tokens) {
            const uint32_t bonus = verified[emitted];
            out_tokens[emitted] = int32_t(bonus);
            engine->history_tokens.push_back(bonus);
            ++emitted;
        }

        const double wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        *out_num_accepted = emitted;
        engine->cur_pos = pos + 1u + uint32_t(emitted);
        engine->last_decode_tps = (wall_ms > 0.0) ? (double(emitted) * 1000.0 / wall_ms) : 0.0;
        return DS_OK;
    } catch (const DsApiError &e) {
        return e.code;
    } catch (const std::bad_alloc &) {
        return DS_ERR_OOM;
    } catch (const std::exception &) {
        return DS_ERR_DEVICE;
    } catch (...) {
        return DS_ERR_DEVICE;
    }
}

ds_status_t ds_engine_get_stats(const ds_engine_t *engine, double *out_last_prefill_tps,
                                double *out_last_decode_tps, uint32_t *out_aiclk_mhz) {
    if (!engine) return DS_ERR_INVALID_ARG;
    try {
        if (out_last_prefill_tps) *out_last_prefill_tps = engine->last_prefill_tps;
        if (out_last_decode_tps) *out_last_decode_tps = engine->last_decode_tps;
        if (out_aiclk_mhz) {
            *out_aiclk_mhz = engine->sess.is_silicon() ? engine->sess.live_aiclk_mhz(0u) : 0u;
        }
        return DS_OK;
    } catch (...) {
        return DS_ERR_DEVICE;
    }
}

int ds_engine_kv_save_slot(DsEngine *eng, int slot_id, const int32_t *tokens, int n_tokens) {
    if (!eng) return DS_ERR_INVALID_ARG;
    try {
        return eng->save_kv_slot(slot_id, tokens, n_tokens);
    } catch (const DsApiError &e) {
        return e.code;
    } catch (const std::bad_alloc &) {
        return DS_ERR_OOM;
    } catch (...) {
        return DS_ERR_DEVICE;
    }
}

int ds_engine_kv_load_slot(DsEngine *eng, int slot_id) {
    if (!eng) return DS_ERR_INVALID_ARG;
    try {
        return eng->load_kv_slot(slot_id);
    } catch (const DsApiError &e) {
        return e.code;
    } catch (const std::bad_alloc &) {
        return DS_ERR_OOM;
    } catch (...) {
        return DS_ERR_DEVICE;
    }
}

int ds_engine_kv_clear_slot(DsEngine *eng, int slot_id) {
    if (!eng) return DS_ERR_INVALID_ARG;
    try {
        return eng->clear_kv_slot(slot_id);
    } catch (...) {
        return DS_ERR_DEVICE;
    }
}

int ds_engine_prefill_cached(DsEngine *eng, int slot_id, const int32_t *tokens, int n_tokens,
                             int save_after, int *out_cached_tokens, DsStepStats *out_stats) {
    if (!eng || !tokens || n_tokens <= 0 || slot_id < 0 || size_t(slot_id) >= eng->kv_slots.size()) {
        return DS_ERR_INVALID_ARG;
    }
    for (int i = 0; i < n_tokens; ++i) {
        if (tokens[i] < 0 || uint32_t(tokens[i]) >= DS_VOCAB) {
            return DS_ERR_INVALID_ARG;
        }
    }

    try {
        const auto t_pf0 = std::chrono::steady_clock::now();
        int cached = 0;
        const auto &slot = eng->kv_slots[size_t(slot_id)];
        if (slot.valid && !slot.tokens.empty() && slot.tokens.size() <= size_t(n_tokens)) {
            bool exact_prefix = true;
            for (size_t i = 0u; i < slot.tokens.size(); ++i) {
                if (slot.tokens[i] != uint32_t(tokens[i])) {
                    exact_prefix = false;
                    break;
                }
            }
            if (exact_prefix) {
                const int loaded = eng->load_kv_slot(slot_id);
                if (loaded < 0) return loaded;
                cached = (slot.tokens.size() == size_t(n_tokens)) ? (n_tokens - 1) : int(slot.tokens.size());
            }
        }

        if (cached == 0) {
            eng->history_tokens.clear();
            eng->dspark_rem_pos = 0u;
            eng->cur_pos = 0u;
            eng->promoter.reset_session();
        }
        eng->need_prewarm_step = true;

        eng->history_tokens.resize(size_t(n_tokens));
        for (int i = 0; i < n_tokens; ++i) {
            eng->history_tokens[size_t(i)] = uint32_t(tokens[i]);
        }

        const uint32_t next_tok = eng->prefill_range(size_t(cached), size_t(n_tokens), false, nullptr, 0u);

        if (save_after != 0) {
            const int save_rc = eng->save_kv_slot(slot_id, tokens, n_tokens);
            if (save_rc < 0) return save_rc;
        }

        const double wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
        const double tps = (wall_ms > 0.0) ? (double(n_tokens) * 1000.0 / wall_ms) : 0.0;
        eng->last_prefill_tps = tps;

        if (out_cached_tokens != nullptr) {
            *out_cached_tokens = cached;
        }
        if (out_stats != nullptr) {
            out_stats->wall_ms = wall_ms;
            out_stats->tokens_per_sec = tps;
            out_stats->cached_tokens = cached;
            out_stats->computed_tokens = n_tokens - cached;
            out_stats->aiclk_mhz = eng->sess.is_silicon() ? eng->sess.live_aiclk_mhz(0u) : 0u;
            out_stats->reserved = 0u;
        }
        return int(next_tok);
    } catch (const DsApiError &e) {
        return e.code;
    } catch (const std::bad_alloc &) {
        return DS_ERR_OOM;
    } catch (const std::exception &) {
        return DS_ERR_DEVICE;
    } catch (...) {
        return DS_ERR_DEVICE;
    }
}

void ds_engine_destroy(ds_engine_t *engine) {
    if (!engine) return;
    try {
        ++engine->step_seq;
        DsStepMailbox stop_cmd{};
        stop_cmd.op = DS_OP_STOP;
        for (size_t r = 0; r < engine->nchips; ++r) {
            engine->sess.write_l1(r, engine->lead[r], DS_L1_STEP_MB_ADDR + 8u,
                                  reinterpret_cast<const uint8_t *>(&stop_cmd) + 8u, 56u);
            engine->sess.write_l1_u32(r, engine->lead[r], DS_L1_STEP_MB_ADDR, engine->step_seq);
        }
        wait_done(engine->sess, engine->lead, engine->nchips, engine->step_seq, 2000);
        engine->sess.free_host_dma_buf(engine->host_dma);
        if (engine->pcie_cpu_miss_dma.ptr != nullptr) {
            engine->sess.free_host_dma_buf(engine->pcie_cpu_miss_dma);
        }
        if (engine->sess.is_silicon()) {
            engine->sess.stop_erisc1();
        }
        engine->engram_stager.shutdown();
        engine->promoter.shutdown();
        engine->cpu_experts.shutdown();
        engine->sess.close();
    } catch (...) {
        // Never throw across extern "C" boundary.
    }
    delete engine;
}

} // extern "C"
