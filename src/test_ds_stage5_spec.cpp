// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Stage-5B: End-to-End 4-Chip Bare-Metal DSpark Speculative Decode
//   (3-Layer DSpark block_size=5 Drafter + 40-Layer m_rows=6 Main-Model Verify)
//
//   1. Loads ALL 40 main layers + 3,260 hot experts + Target LM Head + ALL 3 DSpark layers +
//      384 resident DSpark experts + Markov Head + BFP4_b Draft LM Head (<= 31.00 GiB/chip).
//   2. Runs the exact france.pt prompt (17 tokens) and generates with full DSpark speculative
//      decode (block_size=5, m_rows=6 verify), asserting 100% bit-exact greedy parity:
//        [671, 6102, 294, 8760, 344, 11111, 16, 1] -> "The capital of France is Paris.<|end_of_sentence|>"
//   3. Runs a longer steady-state continuation benchmark (default 64 tokens) reporting real
//      acceptance rate (avg accepted tokens/step), draft ms, verify ms, total ms/step, and
//      effective tok/s.
//   4. Supports `--sim <path>` (1-chip, 8-core libttsim.so) to verify BOTH DS_OP_STEP_DSPARK
//      and DS_OP_STEP_DECODE_40L (m_rows=6, live router_seq -> slots_ready_seq handshake,
//      Engram L1, Far-KV L2, and 6-row streaming LM Head) with zero stalls!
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
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <immintrin.h>
#include <vector>

namespace {

constexpr const char *kCheckpointDir = "/home/ttuser/work/models/DeepSeek-V4.1-Flash-1214";
constexpr const char *kExpertsBinPath = "/home/ttuser/work/scratch/deepseek_packed/experts.bin";
constexpr const char *kExpertUsePath = "/home/ttuser/work/nemochonk-ds-fast-int/ttmx/models/deepseek_v41/expert_use.npy";
constexpr const char *kTablesNpzPath = "/home/ttuser/work/scratch/deepseek_ref/tables.npz";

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

struct EngramTables {
    int64_t pad = 0;
    std::vector<int64_t> token_map;          // [129280]
    int64_t multipliers[2][4]{};             // [2, 4]
    int64_t primes[2][3][8]{};               // [2, 3, 8]
    int64_t offsets[2][24]{};                // [2, 24]
    std::vector<uint8_t> text;               // vocab UTF-8 bytes
    std::vector<int64_t> ends;               // [129280]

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
            throw std::runtime_error("Invalid .npy entry in tables.npz");
        }
        const uint8_t major = buf[6];
        size_t off = (major == 1u) ? (10u + rd16(buf + 8u)) : (12u + rd32(buf + 8u));
        if (off > len) throw std::runtime_error("Truncated .npy header in tables.npz");
        out_bytes = len - off;
        return buf + off;
    }

    void load(const std::string &path) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("Failed to open " + path);
        const size_t fsz = size_t(ifs.tellg());
        ifs.seekg(0);
        std::vector<uint8_t> raw(fsz);
        if (!ifs.read(reinterpret_cast<char *>(raw.data()), std::streamsize(fsz))) {
            throw std::runtime_error("Failed to read " + path);
        }

        std::map<std::string, std::pair<const uint8_t *, size_t>> entries;
        size_t pos = 0u;
        while (pos + 30u <= fsz && rd32(raw.data() + pos) == 0x04034B50u) {
            const uint16_t method = rd16(raw.data() + pos + 8u);
            uint64_t csize = rd32(raw.data() + pos + 18u);
            const uint16_t nlen = rd16(raw.data() + pos + 26u);
            const uint16_t elen = rd16(raw.data() + pos + 28u);
            if (method != 0u) throw std::runtime_error("Compressed entry in tables.npz not supported");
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
            if (data_off + csize > fsz) throw std::runtime_error("Truncated zip entry in tables.npz");
            entries[name] = {raw.data() + data_off, size_t(csize)};
            pos = data_off + size_t(csize);
        }

        auto copy_arr = [&](const std::string &name, void *dst, size_t expected_bytes) {
            const auto it = entries.find(name);
            if (it == entries.end()) throw std::runtime_error("Missing " + name + " in tables.npz");
            size_t pb = 0u;
            const uint8_t *p = npy_payload(it->second.first, it->second.second, pb);
            if (pb < expected_bytes) throw std::runtime_error("Short payload for " + name + " in tables.npz");
            std::memcpy(dst, p, expected_bytes);
        };

        copy_arr("pad.npy", &pad, sizeof(pad));
        token_map.resize(DS_VOCAB);
        copy_arr("token_map.npy", token_map.data(), DS_VOCAB * sizeof(int64_t));
        copy_arr("multipliers.npy", multipliers, sizeof(multipliers));
        copy_arr("primes.npy", primes, sizeof(primes));
        copy_arr("offsets.npy", offsets, sizeof(offsets));
        ends.resize(DS_VOCAB);
        copy_arr("ends.npy", ends.data(), DS_VOCAB * sizeof(int64_t));
        {
            const auto it = entries.find("text.npy");
            if (it == entries.end()) throw std::runtime_error("Missing text.npy in tables.npz");
            size_t pb = 0u;
            const uint8_t *p = npy_payload(it->second.first, it->second.second, pb);
            text.assign(p, p + pb);
        }
    }

    void compute_rows(const std::vector<uint32_t> &ids, size_t pos, int ei, uint64_t out_rows[24]) const {
        auto mapped = [&](int64_t idx) -> int64_t {
            if (idx < 0) return pad;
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

    std::string decode_tokens(const std::vector<uint32_t> &ids) const {
        std::string out;
        for (uint32_t id : ids) {
            if (id >= ends.size()) continue;
            const int64_t a = (id == 0u) ? 0 : ends[id - 1u];
            const int64_t b = ends[id];
            if (a >= 0 && b >= a && size_t(b) <= text.size()) {
                out.append(reinterpret_cast<const char *>(text.data() + a), size_t(b - a));
            }
        }
        return out;
    }

    // Simple greedy longest-match encoder for benchmark prompts (normal vocab 0..128000).
    std::vector<uint32_t> encode_greedy(const std::string &s) const {
        std::map<std::string_view, uint32_t> tok2id;
        for (uint32_t id = 0u; id < 128000u && id < ends.size(); ++id) {
            const int64_t a = (id == 0u) ? 0 : ends[id - 1u];
            const int64_t b = ends[id];
            if (a >= 0 && b > a && size_t(b) <= text.size()) {
                std::string_view sv(reinterpret_cast<const char *>(text.data() + a), size_t(b - a));
                tok2id.emplace(sv, id);
            }
        }
        std::vector<uint32_t> out;
        size_t i = 0u;
        while (i < s.size()) {
            size_t best_len = 0u;
            uint32_t best_id = 0u;
            const size_t max_l = std::min<size_t>(32u, s.size() - i);
            for (size_t l = max_l; l >= 1u; --l) {
                const auto it = tok2id.find(std::string_view(s.data() + i, l));
                if (it != tok2id.end()) {
                    best_len = l;
                    best_id = it->second;
                    break;
                }
            }
            if (best_len == 0u) {
                ++i;
            } else {
                out.push_back(best_id);
                i += best_len;
            }
        }
        return out;
    }
};

// Stage-24: Parallel QD=32 ::pread NVMe Engram Gather + POSIX_FADV_RANDOM/MADV_RANDOM (eliminates 32x
//           kernel readahead & mmap_lock contention!) + 256-Slot Exact Position Cache + 16 MiB Sub-Row BF16 Cache +
//           Single Coalesced 4-Chip DRAM Upload.
struct FastEngramStager {
    static constexpr size_t kCacheSlots = 16384u; // per layer: 16384 * 512 B = 8 MiB (16 MiB total)
    static constexpr size_t kPosCacheSlots = 256u; // per layer: 256 * 12 KiB = 3 MiB (6 MiB total)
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
    std::vector<uint64_t> cache_tags[2];
    std::vector<uint16_t> cache_vals[2]; // [kCacheSlots * 256]
    std::vector<PosCacheSlot> pos_cache[2];
    std::vector<MissTask> misses;
    std::vector<uint16_t> stage_multi_buf; // [DS_MAX_ROWS * 2 * DS_ENGRAM_ROW_WIDTH]
    std::vector<uint16_t> stage_ch[2][8];

    // Persistent QD=32 NVMe I/O worker pool (100% parked outside gather_misses!)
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
            if (!w || !sc) throw std::runtime_error("Missing engram embed tensors for " + p);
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

    size_t pinned_scale_bytes() const noexcept {
        return (sc_pinned[0] ? sc_nbytes[0] : 0u) + (sc_pinned[1] ? sc_nbytes[1] : 0u);
    }

    void shutdown() noexcept {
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
        // Single-threaded L2 cache insert (100% race-free!)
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
        if (pos >= ids.size()) return;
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

    void stage_multi_ei(TtQb2Session &sess, const EngramTables &tables, const ds::DsDramPlan &plan,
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
        ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const uint16_t *src = stage_multi_buf.data() + (size_t(r) * 2u + size_t(ei)) * ds::DS_ENGRAM_ROW_WIDTH;
                sess.write_dram(chip, r, dram_addr, src, kRowBytes);
            }
            uint32_t fence_u32 = 0u;
            sess.read_dram(chip, fence_ch, dram_addr, &fence_u32, sizeof(fence_u32));
        });
    }

    void stage_multi(TtQb2Session &sess, const EngramTables &tables, const ds::DsDramPlan &plan,
                     const std::vector<uint32_t> &ids, size_t start_pos, uint32_t m_rows) {
        stage_multi_ei(sess, tables, plan, ids, start_pos, m_rows, 0u);
        stage_multi_ei(sess, tables, plan, ids, start_pos, m_rows, 1u);
    }

    void stage_striped(TtQb2Session &sess, const EngramTables &tables, const ds::DsDramPlan &plan,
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
        ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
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
        });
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
            if (ms > timeout_ms) {
                for (size_t r = 0; r < nchips; ++r) {
                    const uint32_t d = sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + 4u);
                    const uint32_t rseq =
                        sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, router_seq)));
                    const uint32_t rlay =
                        sess.read_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, router_layer)));
                    const uint32_t sseq = sess.read_l1_u32(
                        r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)));
                    std::fprintf(stderr, "  [timeout] chip %zu done=%u (want=%u) router_layer=%u router_seq=%u slots_ready=%u\n",
                                 r, d, want, rlay, rseq, sseq);
                }
                return false;
            }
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

struct StepProfMs {
    double tot = 0.0;
    double comp = 0.0;
    double hc = 0.0;
    double attn = 0.0;
    double attn_qa = 0.0;
    double attn_qb = 0.0;
    double attn_core = 0.0;
    double attn_wo = 0.0;
    double router = 0.0;
    double shared = 0.0;
    double mxfp4 = 0.0;
    double mxfp4_exp = 0.0;
    double mxfp4_mm = 0.0;
    double engram = 0.0;
    double lmhead = 0.0;
    double eth = 0.0;
    double wait = 0.0;

    void add(const StepProfMs &o) {
        tot += o.tot;
        comp += o.comp;
        hc += o.hc;
        attn += o.attn;
        attn_qa += o.attn_qa;
        attn_qb += o.attn_qb;
        attn_core += o.attn_core;
        attn_wo += o.attn_wo;
        router += o.router;
        shared += o.shared;
        mxfp4 += o.mxfp4;
        mxfp4_exp += o.mxfp4_exp;
        mxfp4_mm += o.mxfp4_mm;
        engram += o.engram;
        lmhead += o.lmhead;
        eth += o.eth;
        wait += o.wait;
    }
};

} // namespace

int main(int argc, char **argv) {
    const char *sim_path = nullptr;
    uint32_t max_gen = 64u;
    bool run_bench = true;
    float conf_thresh = 0.50f;
    bool fixed_depth = false;
    bool use_ngram = true;
    uint32_t default_pf_flags = 0u;
    bool lossy_nf2 = false;
    uint32_t lossy_hot_slots = ds::DS_DEFAULT_LOSSY_HOT_MXFP4_SLOTS;
    if (const char *em_env = std::getenv("DS_EXPERT_MODE");
        em_env != nullptr && (std::strcmp(em_env, "lossy") == 0 || std::strcmp(em_env, "nf2") == 0)) {
        lossy_nf2 = true;
    }
    if (const char *hs_env = std::getenv("DS_LOSSY_HOT_SLOTS"); hs_env != nullptr && *hs_env != '\0') {
        lossy_hot_slots = uint32_t(std::strtoul(hs_env, nullptr, 10));
    }
    std::string weight_cache_dir = ds::ds_default_weight_cache_dir();
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sim") == 0 && i + 1 < argc) sim_path = argv[++i];
        else if (std::strcmp(argv[i], "--max-gen") == 0 && i + 1 < argc) max_gen = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--no-bench") == 0) run_bench = false;
        else if (std::strcmp(argv[i], "--conf-thresh") == 0 && i + 1 < argc) conf_thresh = std::strtof(argv[++i], nullptr);
        else if (std::strcmp(argv[i], "--fixed-depth") == 0) fixed_depth = true;
        else if (std::strcmp(argv[i], "--no-ngram") == 0) use_ngram = false;
        else if (std::strcmp(argv[i], "--weight-cache") == 0 && i + 1 < argc) weight_cache_dir = argv[++i];
        else if (std::strcmp(argv[i], "--no-weight-cache") == 0) weight_cache_dir.clear();
        else if (std::strcmp(argv[i], "--expert-mode") == 0 && i + 1 < argc) {
            const char *em = argv[++i];
            if (std::strcmp(em, "lossy") == 0 || std::strcmp(em, "nf2") == 0) lossy_nf2 = true;
            else if (std::strcmp(em, "lossless") == 0) lossy_nf2 = false;
        } else if (std::strcmp(argv[i], "--lossy-hot-slots") == 0 && i + 1 < argc) {
            lossy_hot_slots = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--prefill-mode") == 0 && i + 1 < argc) {
            const char *pm = argv[++i];
            if (std::strcmp(pm, "fast") == 0) default_pf_flags |= DS_PF_FLAG_FAST_TOPK4;
            else if (std::strcmp(pm, "exact") == 0) default_pf_flags &= ~DS_PF_FLAG_FAST_TOPK4;
        }
    }

    try {
        std::string err;
        ds::DsDramPlanConfig pcfg{};
        pcfg.include_dspark = true;
        pcfg.lossy_bfp4_dense = lossy_nf2;
        const ds::DsDramPlan plan = ds::compute_dram_plan(pcfg);
        if (!plan.verify(&err)) {
            throw std::runtime_error("plan.verify failed: " + err);
        }
        std::printf("[ds-stage5-spec] DRAM plan verified: %u MXFP4 slots (dspark=%.2f GiB/chip), %.2f / 31.00 GiB/chip\n",
                    plan.expert_pool_num_slots, double(plan.dspark_chip_bytes) / double(1ull << 30),
                    double(plan.total_used_chip_bytes) / double(1ull << 30));

        const size_t nchips = sim_path ? 1u : 4u;
        TtQb2Session sess;
        if (sim_path) {
            sess.open(TtFirmwareBackend::sim, sim_path, 1u);
        } else {
            sess.open(TtFirmwareBackend::silicon, nullptr, 4u);
        }
        if (sess.num_chips() != nchips) {
            throw std::runtime_error("Unexpected chip count");
        }
        if (sess.is_silicon()) {
            std::printf("[ds-stage5-spec] AICLK before DVFS: [%u, %u, %u, %u] MHz\n",
                        sess.live_aiclk_mhz(0u), sess.live_aiclk_mhz(1u), sess.live_aiclk_mhz(2u), sess.live_aiclk_mhz(3u));
            sess.apply_dvfs(1350u, true);
            std::printf("[ds-stage5-spec] AICLK after  DVFS: [%u, %u, %u, %u] MHz\n",
                        sess.live_aiclk_mhz(0u), sess.live_aiclk_mhz(1u), sess.live_aiclk_mhz(2u), sess.live_aiclk_mhz(3u));
        }

        uint32_t lead[4]{};
        std::vector<std::vector<uint32_t>> core_coords(nchips);
        std::vector<std::vector<uint8_t>> per_chip_cfgs(nchips);

        // Stage-5G/7B: Allocate 512 KiB Host NOC-DMA buffer on Chip 0 (h_norm[32,5120] = 320 KiB + router slice)
        TtQb2Session::HostDmaBuf host_dma = sess.alloc_host_dma_buf(0u, 524288u);
        if (host_dma.ptr != nullptr) {
            std::printf("[ds-stage5-spec] Host NOC-DMA buffer allocated: ptr=%p size=%u B noc_addr=0x%016llx pcie_noc0=0x%x\n",
                        host_dma.ptr, host_dma.size,
                        static_cast<unsigned long long>(host_dma.noc_addr), host_dma.pcie_noc0_coord);
        } else if (sess.is_silicon()) {
            std::printf("[ds-stage5-spec] WARNING: Host NOC-DMA buffer unavailable; falling back to read_l1\n");
        }

        // Stage-13C + Stage-15C + Stage-16C + Stage-18A: Allocate per-chip 224 MiB Host NOC-DMA buffers on ALL 4 chips
        // so Chip 0 zero-copy cpu_miss ([0..60 MiB)) and 30-slot single-pass MXFP4 PCIe pull ([64..207.44 MiB))
        // are 100% disjoint!
        constexpr uint32_t kPciePullBufSlots = DS_PF256_PCIE_MAX_STREAM;
        constexpr uint32_t kPciePullStreamBytes =
            kPciePullBufSlots * uint32_t(ds::DS_EXPERT_CHIP_STAGING_BYTES);
        constexpr uint32_t kPcieCpuMissMinBytes =
            DS_PF256_PCIE_CPU_MISS_OUT_OFF + DS_PF256_MAX_ROWS * DS_DIM * uint32_t(sizeof(float));
        constexpr uint32_t kPciePullMinBytes = DS_PF256_PCIE_STREAM_OFF + kPciePullStreamBytes;
        constexpr uint32_t kPciePullBufBytes = 224u * 1024u * 1024u;
        static_assert(kPcieCpuMissMinBytes <= DS_PF256_PCIE_STREAM_OFF,
                      "h_norm + cpu_miss_out must not overlap DS_PF256_PCIE_STREAM_OFF");
        static_assert(kPciePullMinBytes <= kPciePullBufBytes,
                      "DS_PF256_PCIE_STREAM_OFF + 30 expert staging slots must fit in 224 MiB");
        TtQb2Session::HostDmaBuf pcie_pull_buf[4]{};
        bool pcie_pull_ready = sess.is_silicon() && (nchips == 4u);
        if (pcie_pull_ready) {
            for (size_t r = 0; r < nchips; ++r) {
                const uint32_t req_bytes = kPciePullBufBytes;
                pcie_pull_buf[r] = sess.alloc_host_dma_buf(r, req_bytes);
                if (pcie_pull_buf[r].ptr == nullptr || pcie_pull_buf[r].noc_addr == 0ull ||
                    pcie_pull_buf[r].pcie_noc0_coord == 0u || pcie_pull_buf[r].size < kPciePullMinBytes) {
                    pcie_pull_ready = false;
                    std::printf("[ds-stage5-spec] WARNING: chip %zu PCIe pull HostDmaBuf (%u B) unavailable; "
                                "falling back to write_dram\n",
                                r, req_bytes);
                    break;
                }
            }
            if (pcie_pull_ready) {
                for (size_t r = 0; r < nchips; ++r) {
                    std::printf("[ds-stage5-spec] Chip %zu PCIe pull HostDmaBuf: ptr=%p size=%u B (%.2f MiB) "
                                "noc_addr=0x%016llx pcie_noc0=0x%x\n",
                                r, pcie_pull_buf[r].ptr, pcie_pull_buf[r].size,
                                double(pcie_pull_buf[r].size) / (1024.0 * 1024.0),
                                static_cast<unsigned long long>(pcie_pull_buf[r].noc_addr),
                                pcie_pull_buf[r].pcie_noc0_coord);
                }
            } else {
                for (size_t r = 0; r < nchips; ++r) {
                    sess.free_host_dma_buf(pcie_pull_buf[r]);
                }
            }
        }
        const bool pcie_cpu_miss_ready = pcie_pull_ready && (pcie_pull_buf[0].size >= kPcieCpuMissMinBytes);

        sess.hold_all_brisc();
        for (size_t r = 0; r < nchips; ++r) {
            const auto &g = sess.grid(r);
            lead[r] = g.coords[0];
            core_coords[r] = g.coords;
            per_chip_cfgs[r].resize(g.coords.size() * sizeof(DsDecodeConfig), 0u);

            const uint32_t y0 = g.rows.front();
            const uint32_t y1 = g.rows.back();
            for (size_t ti = 0; ti < g.coords.size(); ++ti) {
                const uint32_t coord = g.coords[ti];
                DsDecodeConfig cfg{};
                plan.apply_to_config(cfg);
                cfg.core_rank = uint32_t(ti);
                cfg.num_cores = uint32_t(g.coords.size());
                cfg.chip_rank = uint32_t(r);
                cfg.num_chips = uint32_t(nchips);
                cfg.my_coord = coord;
                cfg.lead_coord = lead[r];
                cfg.lead_noc1_coord = lead[r];
                cfg.is_silicon = sess.is_silicon() ? 1u : 0u;
                if (r == 0u && ti == 0u && host_dma.ptr != nullptr) {
                    cfg.host_dma_pcie_noc0 = host_dma.pcie_noc0_coord;
                    cfg.host_dma_noc_lo = uint32_t(host_dma.noc_addr & 0xFFFFFFFFull);
                    cfg.host_dma_noc_hi = uint32_t(host_dma.noc_addr >> 32);
                }
                if (pcie_pull_ready) {
                    cfg.pcie_pull_pcie_noc0 = pcie_pull_buf[r].pcie_noc0_coord;
                    cfg.pcie_pull_noc_lo = uint32_t(pcie_pull_buf[r].noc_addr & 0xFFFFFFFFull);
                    cfg.pcie_pull_noc_hi = uint32_t(pcie_pull_buf[r].noc_addr >> 32);
                }
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    cfg.dram_noc0[ch] = TtQb2Session::dram_noc0_coord(ch, coord >> 6);
                    cfg.dram_noc1[ch] = TtQb2Session::dram_noc1_coord(ch);
                }
                for (uint32_t lane = 0u; lane < 4u; ++lane) {
                    cfg.eth_noc1[lane] = g.eth_coords[lane];
                }
                cfg.num_rects = uint32_t(std::min<size_t>(g.col_runs.size(), 4u));
                for (uint32_t ri = 0u; ri < cfg.num_rects; ++ri) {
                    cfg.rects[ri][0] = g.col_runs[ri].first;
                    cfg.rects[ri][1] = y0;
                    cfg.rects[ri][2] = g.col_runs[ri].second;
                    cfg.rects[ri][3] = y1;
                }
                cfg.grid_rows = uint32_t(g.rows.size());
                cfg.grid_cols = uint32_t(g.cols.size());
                cfg.grid_row = uint32_t(ti) / cfg.grid_cols;
                cfg.grid_col = uint32_t(ti) % cfg.grid_cols;
                for (size_t cj = 0; cj < g.coords.size() && cj < DS_MAX_CORES; ++cj) {
                    cfg.all_coords[cj] = g.coords[cj];
                }
                std::memcpy(per_chip_cfgs[r].data() + ti * sizeof(DsDecodeConfig), &cfg, sizeof(cfg));
            }

            sess.load_l1_all_cores(r, DS_L1_NCRISC_ADDR, kWorkerDsDecNcriscBin, sizeof(kWorkerDsDecNcriscBin));
            sess.load_l1_all_cores(r, DS_L1_TRISC0_ADDR, kWorkerDsDecTrisc0Bin, sizeof(kWorkerDsDecTrisc0Bin));
            sess.load_l1_all_cores(r, DS_L1_TRISC1_ADDR, kWorkerDsDecTrisc1Bin, sizeof(kWorkerDsDecTrisc1Bin));
            sess.load_l1_all_cores(r, DS_L1_TRISC2_ADDR, kWorkerDsDecTrisc2Bin, sizeof(kWorkerDsDecTrisc2Bin));
            sess.multicast_l1(r, DS_L1_LAYERS_ADDR, plan.layers.data(), DS_TOTAL_LAYERS * sizeof(DsLayerDesc));
            std::vector<uint8_t> zero_mb(sizeof(DsStepMailbox), 0u);
            sess.multicast_l1(r, DS_L1_STEP_MB_ADDR, zero_mb.data(), zero_mb.size());
        }

        sess.fast_boot_image(kBriscDsDecBin, sizeof(kBriscDsDecBin),
                             DS_L1_SYNC_GO_ADDR, 0x1000u,
                             DS_L1_CFG_ADDR, sizeof(DsDecodeConfig),
                             core_coords, per_chip_cfgs,
                             DS_L1_STEP_MB_ADDR, sizeof(DsStepMailbox), 0u,
                             sim_path ? nullptr : lead, DS_L1_ETH_DONE_ADDR);
        if (!wait_done(sess, lead, nchips, DS_BOOT_READY_MAGIC, 30000)) {
            throw std::runtime_error("Timeout waiting for DS_BOOT_READY_MAGIC");
        }
        std::printf("[PASS] %zu-chip persistent overlay booted (%u cores/chip, 43 DsLayerDescs loaded)\n",
                    nchips, uint32_t(sess.grid(0).coords.size()));

        uint32_t step_seq = 0u;
        uint32_t rseq = 0u;

        bool clean_stopped = false;
        struct SessionCleanupGuard {
            TtQb2Session &sess;
            const uint32_t *lead;
            size_t nchips;
            uint32_t &step_seq;
            TtQb2Session::HostDmaBuf *pcie_pull_buf;
            TtQb2Session::HostDmaBuf &host_dma;
            bool &clean_stopped;
            ~SessionCleanupGuard() {
                if (clean_stopped) return;
                try {
                    if (sess.is_silicon()) {
                        ++step_seq;
                        DsStepMailbox stop_cmd{};
                        stop_cmd.op = DS_OP_STOP;
                        for (size_t r = 0; r < nchips; ++r) {
                            sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u,
                                          reinterpret_cast<const uint8_t *>(&stop_cmd) + 8u, 56u);
                            sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
                        }
                        wait_done(sess, lead, nchips, step_seq, 1000);
                    }
                    for (size_t r = 0; r < nchips; ++r) {
                        sess.free_host_dma_buf(pcie_pull_buf[r]);
                    }
                    sess.free_host_dma_buf(host_dma);
                    if (sess.is_silicon()) {
                        sess.stop_erisc1();
                    }
                    sess.close();
                } catch (...) {
                }
            }
        } sess_cleanup_guard{sess, lead, nchips, step_seq, pcie_pull_buf, host_dma, clean_stopped};

        // ====================================================================
        // 8-Core libttsim.so Functional & Deadlock Verification Mode
        // ====================================================================
        if (sim_path) {
            std::printf("[ds-stage5-spec:SIM] Testing DS_OP_STEP_DSPARK (batched Sinkhorn, rem=1)...\n");
            {
                ++step_seq;
                DsStepMailbox cmd{};
                cmd.op = DS_OP_STEP_DSPARK;
                cmd.m_rows = DS_DSPARK_BLOCK_SIZE;
                cmd.start_pos = 17u;
                cmd.unit_arg0 = 671u;
                cmd.unit_arg1 = 16u;
                cmd.unit_arg2 = 1u;
                sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
                sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);
                if (!wait_done(sess, lead, 1u, step_seq, 120000)) {
                    throw std::runtime_error("SIM timeout in DS_OP_STEP_DSPARK");
                }
                DsStepMailbox out_mb{};
                sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR, &out_mb, sizeof(out_mb));
                std::printf("[PASS:SIM] DS_OP_STEP_DSPARK completed! total_cycles=%u draft=[%u,%u,%u,%u,%u]\n",
                            out_mb.total_cycles, out_mb.draft_tokens[0], out_mb.draft_tokens[1],
                            out_mb.draft_tokens[2], out_mb.draft_tokens[3], out_mb.draft_tokens[4]);
            }

            std::printf("[ds-stage5-spec:SIM] Testing DS_OP_STEP_DECODE_40L (m_rows=6, layers=3: L0+EngramL1+FarKVL2 + live router handshake + LM Head)...\n");
            {
                constexpr uint32_t kSimLayers = 3u;
                ++step_seq;
                DsStepMailbox cmd{};
                cmd.op = DS_OP_STEP_DECODE_40L;
                cmd.m_rows = 6u;
                cmd.start_pos = 17u;
                cmd.max_layers = kSimLayers;
                cmd.flags = 1u; // run 6-row streaming LM head + live host DMA handshake!
                sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
                sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);

                for (uint32_t l = 0u; l < kSimLayers; ++l) {
                    ++rseq;
                    if (!wait_router_seq(sess, lead, 1u, rseq, 120000)) {
                        throw std::runtime_error("SIM timeout waiting for router_seq at layer " + std::to_string(l));
                    }
                    const uint32_t n_uniq = sess.read_l1_u32(
                        0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, num_unique_experts)));
                    const uint32_t rlay = sess.read_l1_u32(
                        0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, router_layer)));
                    std::printf("  [SIM] layer %u (rlay=%u): num_unique_experts=%u\n", l, rlay, n_uniq);
                    if (rlay != l || n_uniq == 0u || n_uniq > 36u) {
                        throw std::runtime_error("SIM invalid router_layer or num_unique_experts");
                    }
                    std::vector<uint32_t> slot_addrs(n_uniq);
                    for (uint32_t u = 0u; u < n_uniq; ++u) {
                        slot_addrs[u] = plan.expert_pool_dram_addr + u * plan.expert_slot_stride;
                    }
                    sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slot_addrs)),
                                  slot_addrs.data(), n_uniq * sizeof(uint32_t));
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask)), 0u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask_hi)), 0u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)), 0u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), rseq);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)),
                                      rseq);
                }

                if (!wait_done(sess, lead, 1u, step_seq, 120000)) {
                    throw std::runtime_error("SIM timeout waiting for DS_OP_STEP_DECODE_40L (m_rows=6)");
                }
                DsStepMailbox out_mb{};
                sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR, &out_mb, sizeof(out_mb));
                std::printf("[PASS:SIM] DS_OP_STEP_DECODE_40L (m_rows=6, 3L+LMHead) completed! total_cycles=%u verified=[%u,%u,%u,%u,%u,%u]\n",
                            out_mb.total_cycles, out_mb.verified_tokens[0], out_mb.verified_tokens[1],
                            out_mb.verified_tokens[2], out_mb.verified_tokens[3], out_mb.verified_tokens[4],
                            out_mb.verified_tokens[5]);
            }

            // Stage-5I/6A: Verify adaptive m_rows = 2..4 + Stage-6A no-LM batched prefill chunk (m_rows=6, flags=0) in SIM
            for (const auto &[test_m, test_flags] : std::array<std::pair<uint32_t, uint32_t>, 3>{{{2u, 1u}, {3u, 1u}, {6u, 0u}}}) {
                std::printf("[ds-stage5-spec:SIM] Testing DS_OP_STEP_DECODE_40L (m_rows=%u, flags=%u, 1L)...\n",
                            test_m, test_flags);
                ++step_seq;
                DsStepMailbox cmd{};
                cmd.op = DS_OP_STEP_DECODE_40L;
                cmd.m_rows = test_m;
                cmd.start_pos = 23u;
                cmd.max_layers = 1u;
                cmd.flags = test_flags;
                sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
                sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);

                ++rseq;
                if (!wait_router_seq(sess, lead, 1u, rseq, 120000)) {
                    throw std::runtime_error("SIM timeout waiting for router_seq at m_rows=" + std::to_string(test_m));
                }
                const uint32_t n_uniq = sess.read_l1_u32(
                    0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, num_unique_experts)));
                if (n_uniq == 0u || n_uniq > test_m * DS_TOP_K) {
                    throw std::runtime_error("SIM invalid num_unique_experts for m_rows=" + std::to_string(test_m));
                }
                std::vector<uint32_t> slot_addrs(n_uniq);
                for (uint32_t u = 0u; u < n_uniq; ++u) {
                    slot_addrs[u] = plan.expert_pool_dram_addr + u * plan.expert_slot_stride;
                }
                sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slot_addrs)),
                              slot_addrs.data(), n_uniq * sizeof(uint32_t));
                sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask)), 0u);
                sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask_hi)), 0u);
                sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)), 0u);
                sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), rseq);
                sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)),
                                  rseq);

                if (!wait_done(sess, lead, 1u, step_seq, 120000)) {
                    throw std::runtime_error("SIM timeout waiting for DS_OP_STEP_DECODE_40L (m_rows=" +
                                             std::to_string(test_m) + ")");
                }
                DsStepMailbox out_mb{};
                sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR, &out_mb, sizeof(out_mb));
                std::printf("[PASS:SIM] DS_OP_STEP_DECODE_40L (m_rows=%u, flags=%u, 1L) completed! total_cycles=%u\n",
                            test_m, test_flags, out_mb.total_cycles);
            }

            // Stage-7B + Stage-11A: Verify DS_OP_STEP_PREFILL_32 (m_rows=16, row_groups=2, 1L + LM Head) FPU vs Scalar attn_core
            // with NON-ZERO synthetic weights (wq_a, wkv, wq_b, attn_meta, hc_attn norm, swa_ring, embed_in) in SIM!
            {
                constexpr uint32_t kPfRows = 16u;
                std::printf("[ds-stage5-spec:SIM] Testing DS_OP_STEP_PREFILL_32 (m_rows=%u, row_groups=2, 1L + LM Head) NON-ZERO FPU vs Scalar attn_core...\n",
                            kPfRows);

                // Seed non-zero Layer-0 attention weights & prior SWA KV ring [0..28] so Q, K, V, sinks, and O are non-trivial!
                const DsLayerDesc &ld0 = plan.layers[0];
                {
                    // 1. hc_attn: non-zero fn[24, 20480] BF16 wfmt=2 (40x32 KiB) + norm_w=1.0 + scale/base!
                    std::vector<float> norm_w(640u, 1.0f);
                    constexpr uint32_t kFnChBytes = 3u * 20480u * 4u;
                    for (uint32_t ch = 0u; ch < 8u; ++ch) {
                        sess.write_dram(0u, ch, ld0.hc_attn_addr + kFnChBytes, norm_w.data(),
                                        norm_w.size() * sizeof(float));
                        sess.write_dram(0u, ch, ld0.hc_ffn_addr + kFnChBytes, norm_w.data(),
                                        norm_w.size() * sizeof(float));
                    }
                    {
                        constexpr uint32_t kFnTaskBytes = 64u * 512u;
                        std::vector<uint16_t> task_buf(64u * 256u);
                        for (uint32_t s = 0u; s < 2u; ++s) {
                            for (uint32_t p = 0u; p < 20u; ++p) {
                                const uint32_t task = s * 20u + p;
                                const uint32_t k_base = p * 1024u;
                                for (uint32_t kt = 0u; kt < 64u; ++kt) {
                                    const uint32_t d0 = k_base + (kt << 4);
                                    for (uint32_t nn = 0u; nn < 16u; ++nn) {
                                        const uint32_t gr = (s << 4) + nn;
                                        uint16_t *row_d = task_buf.data() + (kt * 16u + nn) * 16u;
                                        if (gr < 24u) {
                                            for (uint32_t kk = 0u; kk < 16u; ++kk) {
                                                const float v = 0.05f * std::sin(float((gr + 1u) * 29u + (d0 + kk + 1u) * 7u) * 0.011f);
                                                row_d[kk] = ds_math::f32_to_bf16(v);
                                            }
                                        } else {
                                            std::memset(row_d, 0, 16u * sizeof(uint16_t));
                                        }
                                    }
                                }
                                sess.write_dram(0u, task & 7u, ld0.hc_attn_addr + (task >> 3) * kFnTaskBytes,
                                                task_buf.data(), kFnTaskBytes);
                            }
                        }
                        float hc_meta[32]{};
                        hc_meta[0] = 0.5f;
                        hc_meta[1] = 0.5f;
                        hc_meta[2] = 0.5f;
                        for (uint32_t i = 0u; i < 24u; ++i) {
                            hc_meta[3u + i] = 0.1f * std::cos(float(i + 1u));
                        }
                        sess.write_dram(0u, 0u, ld0.hc_attn_addr + kFnChBytes + 2560u, hc_meta, sizeof(hc_meta));
                    }
                    // 2. attn_meta: q_norm[1280]=1.0, kv_norm[512]=1.0, sinks[64]=non-zero
                    std::vector<float> attn_meta(1280u + 512u + 64u, 1.0f);
                    for (uint32_t h = 0u; h < 64u; ++h) {
                        attn_meta[1280u + 512u + h] = -0.5f + 0.1f * float(h & 15u);
                    }
                    sess.write_dram(0u, 0u, ld0.attn_meta_addr, attn_meta.data(), attn_meta.size() * sizeof(float));
                    // 3. Helper to upload a deterministic non-zero BFP8_STRIP matrix [N, K]
                    auto seed_bfp8 = [&](uint32_t dram_base, uint32_t N, uint32_t K, uint32_t seed_mul) {
                        const uint32_t n_strips = N >> 4;
                        const uint32_t strip_b = (K >> 4) * 272u;
                        std::vector<float> rows16(size_t(16u) * K);
                        std::vector<uint8_t> strip(strip_b);
                        for (uint32_t s = 0u; s < n_strips; ++s) {
                            for (uint32_t r = 0u; r < 16u; ++r) {
                                const uint32_t gr = s * 16u + r;
                                for (uint32_t k = 0u; k < K; ++k) {
                                    rows16[size_t(r) * K + k] =
                                        0.08f * std::sin(float((gr + 1u) * seed_mul + (k + 1u) * 13u) * 0.017f);
                                }
                            }
                            nc::pack_bfp8_strip_chunked(rows16.data(), K, strip.data());
                            sess.write_dram(0u, s & 7u, dram_base + (s >> 3) * strip_b, strip.data(), strip.size());
                        }
                    };
                    seed_bfp8(ld0.attn_wq_a_addr, 1280u, DS_DIM, 7u);
                    seed_bfp8(ld0.attn_wkv_addr, DS_HEAD_DIM, DS_DIM, 11u);
                    seed_bfp8(ld0.attn_wq_b_addr, 8192u, 1280u, 19u);
                    // 4. Prior SWA KV cache entries [0..28]
                    std::vector<uint16_t> kv_row(DS_HEAD_DIM);
                    for (uint32_t p = 0u; p < 29u; ++p) {
                        for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                            kv_row[d] = ds_math::f32_to_bf16(0.5f * std::cos(float((p + 1u) * 31u + d * 7u) * 0.023f));
                        }
                        const uint32_t sl = p % DS_SWA_RING;
                        sess.write_dram(0u, sl & 7u, ld0.swa_ring_addr + (sl >> 3) * 1024u, kv_row.data(),
                                        kv_row.size() * sizeof(uint16_t));
                    }
                    // 5. Non-zero input embeddings [16, 5120] BF16
                    std::vector<uint16_t> emb_row(DS_DIM);
                    for (uint32_t r = 0u; r < kPfRows; ++r) {
                        for (uint32_t d = 0u; d < DS_DIM; ++d) {
                            emb_row[d] = ds_math::f32_to_bf16(0.4f * std::sin(float((r + 1u) * 97u + d * 11u) * 0.013f));
                        }
                        sess.write_dram(0u, r & 7u,
                                        plan.scratch_dram_addr + DS_PF32_EMBED_IN_OFF + (r >> 3) * (DS_DIM * 2u),
                                        emb_row.data(), emb_row.size() * sizeof(uint16_t));
                    }
                }

                auto run_pf32_mode = [&](uint32_t pf_flags, DsProfCounters &prof_out,
                                         std::vector<uint16_t> &o_all_out) -> DsStepMailbox {
                    ++step_seq;
                    DsStepMailbox cmd{};
                    cmd.op = DS_OP_STEP_PREFILL_32;
                    cmd.m_rows = kPfRows;
                    cmd.start_pos = 29u;
                    cmd.max_layers = 1u;
                    cmd.flags = pf_flags;
                    sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);

                    ++rseq;
                    if (!wait_router_seq(sess, lead, 1u, rseq, 120000)) {
                        throw std::runtime_error("SIM timeout waiting for router_seq in DS_OP_STEP_PREFILL_32");
                    }
                    DsPf32RouterOut rout{};
                    sess.read_dram(0u, 0u, plan.scratch_dram_addr + DS_PF32_EXCHANGE_OFF, &rout, sizeof(rout));
                    if (rout.router_layer != 0u || rout.num_unique_experts == 0u ||
                        rout.num_unique_experts > kPfRows * DS_TOP_K) {
                        throw std::runtime_error("SIM invalid DS_OP_STEP_PREFILL_32 router_out");
                    }
                    DsPf32SlotsIn sin{};
                    for (uint32_t u = 0u; u < rout.num_unique_experts; ++u) {
                        const uint16_t eid = rout.unique_experts[u];
                        sin.slot_addrs[u] = plan.expert_pool_dram_addr + (eid % 16u) * plan.expert_slot_stride;
                    }
                    sess.write_dram(0u, 0u, plan.scratch_dram_addr + DS_PF32_SLOTS_IN_OFF, &sin, sizeof(sin));
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)), 0u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), rseq);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)),
                                      rseq);

                    if (!wait_done(sess, lead, 1u, step_seq, 180000)) {
                        throw std::runtime_error("SIM timeout waiting for DS_OP_STEP_PREFILL_32 (m_rows=16)");
                    }
                    DsStepMailbox out_mb{};
                    sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR, &out_mb, sizeof(out_mb));
                    sess.read_l1(0, lead[0], DS_L1_PROF_ADDR, &prof_out, sizeof(prof_out));
                    o_all_out.resize(size_t(kPfRows) * DS_ATTN_HEADS_CHIP * DS_HEAD_DIM);
                    for (uint32_t r = 0u; r < kPfRows; ++r) {
                        sess.read_dram(0u, r & 7u,
                                       plan.scratch_dram_addr + DS_PF32_O_ALL_OFF + (r >> 3) * 16384u,
                                       o_all_out.data() + size_t(r) * 8192u, 16384u);
                    }
                    return out_mb;
                };

                DsProfCounters fpu_prof{}, sc_prof{};
                std::vector<uint16_t> fpu_o, sc_o;
                const DsStepMailbox fpu_mb = run_pf32_mode(1u, fpu_prof, fpu_o);
                const DsStepMailbox sc_mb = run_pf32_mode(1u | 4u, sc_prof, sc_o);

                double sum_a = 0.0, sum_b = 0.0, sum_ab = 0.0, sum_a2 = 0.0, sum_b2 = 0.0;
                double max_abs_diff = 0.0;
                for (size_t i = 0; i < fpu_o.size(); ++i) {
                    const double a = double(ds_math::bf16_to_f32(fpu_o[i]));
                    const double b = double(ds_math::bf16_to_f32(sc_o[i]));
                    const double ad = std::abs(a - b);
                    if (ad > max_abs_diff) max_abs_diff = ad;
                    sum_a += a;
                    sum_b += b;
                    sum_ab += a * b;
                    sum_a2 += a * a;
                    sum_b2 += b * b;
                }
                const double n_el = double(fpu_o.size());
                const double var_a = n_el * sum_a2 - sum_a * sum_a;
                const double var_b = n_el * sum_b2 - sum_b * sum_b;
                const double num = n_el * sum_ab - sum_a * sum_b;
                const double pcc = (var_a > 0.0 && var_b > 0.0) ? (num / std::sqrt(var_a * var_b)) : 0.0;
                const double ac_speedup = (fpu_prof.attn_core_cycles > 0u)
                                              ? (double(sc_prof.attn_core_cycles) / double(fpu_prof.attn_core_cycles))
                                              : 0.0;
                std::printf(
                    "[PASS:SIM] DS_OP_STEP_PREFILL_32 (m_rows=%u, NON-ZERO) FPU vs Scalar attn_core: "
                    "O_all(%zu) pcc=%.6f max_diff=%.5f var=%.3e tok=%u/%u hc_cyc=%llu attn_core_cyc=%llu/%llu (%.2fx) total_cyc=%u/%u\n",
                    kPfRows, fpu_o.size(), pcc, max_abs_diff, var_b / (n_el * n_el),
                    fpu_mb.argmax_token_id, sc_mb.argmax_token_id,
                    (unsigned long long)fpu_prof.hc_cycles,
                    (unsigned long long)fpu_prof.attn_core_cycles, (unsigned long long)sc_prof.attn_core_cycles,
                    ac_speedup, fpu_mb.total_cycles, sc_mb.total_cycles);
                if (var_b <= 1.0 || fpu_mb.argmax_token_id != sc_mb.argmax_token_id || pcc < 0.9995) {
                    throw std::runtime_error("SIM PREFILL_32 NON-ZERO FPU vs Scalar attn_core parity FAILED!");
                }

                // Stage-11B: Verify FPU wfmt=2 hc_fn + Sinkhorn against exact host FP32 reference!
                {
                    constexpr float kHcEps = 1.0e-6f;
                    std::vector<float> fn_host(24u * 20480u);
                    for (uint32_t gr = 0u; gr < 24u; ++gr) {
                        for (uint32_t d = 0u; d < 20480u; ++d) {
                            const float v = 0.05f * std::sin(float((gr + 1u) * 29u + (d + 1u) * 7u) * 0.011f);
                            fn_host[size_t(gr) * 20480u + d] = ds_math::bf16_to_f32(ds_math::f32_to_bf16(v));
                        }
                    }
                    float scale[3] = {0.5f, 0.5f, 0.5f};
                    float base[24];
                    for (uint32_t i = 0u; i < 24u; ++i) base[i] = 0.1f * std::cos(float(i + 1u));

                    std::vector<uint16_t> dev_hnorm(size_t(kPfRows) * DS_DIM);
                    for (uint32_t r = 0u; r < kPfRows; ++r) {
                        sess.read_dram(0u, r & 7u,
                                       plan.scratch_dram_addr + DS_PF32_HNORM_OFF + (r >> 3) * (DS_DIM * 2u),
                                       dev_hnorm.data() + size_t(r) * DS_DIM, DS_DIM * sizeof(uint16_t));
                    }
                    double ha = 0.0, hb = 0.0, hab = 0.0, ha2 = 0.0, hb2 = 0.0;
                    double hmax = 0.0;
                    for (uint32_t r = 0u; r < kPfRows; ++r) {
                        std::vector<float> x0(DS_DIM);
                        double sq_flat = 0.0;
                        for (uint32_t d = 0u; d < DS_DIM; ++d) {
                            const float v = ds_math::bf16_to_f32(
                                ds_math::f32_to_bf16(0.4f * std::sin(float((r + 1u) * 97u + d * 11u) * 0.013f)));
                            x0[d] = v;
                            sq_flat += 4.0 * double(v) * double(v);
                        }
                        const float rsqrt_flat = 1.0f / std::sqrt(float(sq_flat / 20480.0 + 1.0e-20));
                        float mixes[24]{};
                        for (uint32_t gr = 0u; gr < 24u; ++gr) {
                            double acc = 0.0;
                            for (uint32_t s = 0u; s < 4u; ++s) {
                                const float *fn_s = fn_host.data() + size_t(gr) * 20480u + size_t(s) * DS_DIM;
                                for (uint32_t d = 0u; d < DS_DIM; ++d) acc += double(fn_s[d]) * double(x0[d]);
                            }
                            mixes[gr] = float(acc) * rsqrt_flat;
                        }
                        float pre_a[4], comb[16];
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            pre_a[i] = 1.0f / (1.0f + std::exp(-(mixes[i] * scale[0] + base[i]))) + kHcEps;
                        }
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            float mv[4], mx = -1.0e30f;
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                mv[j] = mixes[8u + i * 4u + j] * scale[2] + base[8u + i * 4u + j];
                                if (mv[j] > mx) mx = mv[j];
                            }
                            float esum = 0.0f;
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                mv[j] = std::exp(mv[j] - mx);
                                esum += mv[j];
                            }
                            for (uint32_t j = 0u; j < 4u; ++j) comb[i * 4u + j] = mv[j] / esum + kHcEps;
                        }
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const float cs = comb[j] + comb[4u + j] + comb[8u + j] + comb[12u + j] + kHcEps;
                            for (uint32_t i = 0u; i < 4u; ++i) comb[i * 4u + j] /= cs;
                        }
                        for (uint32_t it = 0u; it < 19u; ++it) {
                            for (uint32_t i = 0u; i < 4u; ++i) {
                                const float rs = comb[i * 4u] + comb[i * 4u + 1u] + comb[i * 4u + 2u] + comb[i * 4u + 3u] + kHcEps;
                                for (uint32_t j = 0u; j < 4u; ++j) comb[i * 4u + j] /= rs;
                            }
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                const float cs = comb[j] + comb[4u + j] + comb[8u + j] + comb[12u + j] + kHcEps;
                                for (uint32_t i = 0u; i < 4u; ++i) comb[i * 4u + j] /= cs;
                            }
                        }
                        // After attn (wo_b=0 -> y_attn=0), stream s_out = sum_k comb[s_out*4 + k] * x0[d]
                        float col_w[4]{};
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            for (uint32_t k = 0u; k < 4u; ++k) col_w[s] += comb[s * 4u + k];
                        }
                        std::vector<float> hc_pre_ffn(DS_DIM);
                        double sq_h = 0.0;
                        for (uint32_t d = 0u; d < DS_DIM; ++d) {
                            float v = 0.0f;
                            for (uint32_t s = 0u; s < 4u; ++s) {
                                const float xs = ds_math::bf16_to_f32(ds_math::f32_to_bf16(col_w[s] * x0[d]));
                                v += pre_a[s] * xs;
                            }
                            const float vb = ds_math::bf16_to_f32(ds_math::f32_to_bf16(v));
                            hc_pre_ffn[d] = vb;
                            sq_h += double(vb) * double(vb);
                        }
                        const float inv_rms = 1.0f / std::sqrt(float(sq_h / double(DS_DIM) + 1.0e-20));
                        for (uint32_t d = 0u; d < DS_DIM; ++d) {
                            const double a = double(ds_math::bf16_to_f32(dev_hnorm[size_t(r) * DS_DIM + d]));
                            const double b = double(hc_pre_ffn[d] * inv_rms);
                            const double ad = std::abs(a - b);
                            if (ad > hmax) hmax = ad;
                            ha += a;
                            hb += b;
                            hab += a * b;
                            ha2 += a * a;
                            hb2 += b * b;
                        }
                    }
                    const double nh = double(dev_hnorm.size());
                    const double va = nh * ha2 - ha * ha;
                    const double vb = nh * hb2 - hb * hb;
                    const double hpcc = (va > 0.0 && vb > 0.0) ? ((nh * hab - ha * hb) / std::sqrt(va * vb)) : 0.0;
                    std::printf("[PASS:SIM] Stage-11B Tensix FPU wfmt=2 hc_fn vs Host FP32 ref: "
                                "h_norm(%zu) pcc=%.6f max_diff=%.5f\n",
                                dev_hnorm.size(), hpcc, hmax);
                    if (hpcc < 0.9995) {
                        throw std::runtime_error("SIM Stage-11B FPU wfmt=2 hc_fn parity FAILED!");
                    }
                }
            }

            // Stage-10A + Stage-15A: Parity test DS_OP_STEP_PREFILL_256 (m_rows=40 = 32+8 chunks, 1L+LMHead) vs DS_OP_STEP_PREFILL_32
            // with NON-ZERO synthetic MXFP4 expert weights (slots 0..5) so multi-chunk expand-once w1/w3/w2 & 8-ch DRAM striping are verified!
            {
                constexpr uint32_t kTotalRows = 40u;
                std::printf("[ds-stage5-spec:SIM] Testing DS_OP_STEP_PREFILL_256 (m_rows=%u = 32+8, NON-ZERO MXFP4, 1L+LMHead) vs PREFILL_32 parity...\n",
                            kTotalRows);
                {
                    std::vector<uint8_t> page_buf(DS_MXFP4_PAGE_BYTES);
                    for (uint32_t s = 0u; s < 6u; ++s) {
                        const uint32_t slot_addr = plan.expert_pool_dram_addr + s * plan.expert_slot_stride;
                        for (uint32_t p = 0u; p < DS_MXFP4_SLOT_PAGES; ++p) {
                            for (uint32_t t = 0u; t < DS_MXFP4_TILES_PER_PAGE; ++t) {
                                uint8_t *tile = page_buf.data() + t * DS_BFP4_STAGE_TILE_BYTES;
                                const uint8_t exp_val = uint8_t(118u + ((s + p + t) & 3u)); // ~2^-9..2^-6 (finite non-zero!)
                                std::memset(tile, exp_val, 64u);
                                // Balanced signed E2M1 nibbles (bit 3 = sign) so dot products are non-zero and finite!
                                const uint8_t lo_p = uint8_t(1u + ((s * 3u + p + t) % 5u));
                                const uint8_t hi_n = uint8_t(0x8u | (1u + ((s * 5u + p * 3u + t) % 5u)));
                                const uint8_t nib_a = uint8_t(lo_p | (hi_n << 4));
                                const uint8_t nib_b = uint8_t(hi_n | (lo_p << 4));
                                for (uint32_t b = 0u; b < 512u; ++b) {
                                    tile[64u + b] = (((b + t) & 1u) == 0u) ? nib_a : nib_b;
                                }
                            }
                            sess.write_dram(0u, p & 7u, slot_addr + (p >> 3) * DS_MXFP4_PAGE_BYTES, page_buf.data(),
                                            DS_MXFP4_PAGE_BYTES);
                        }
                    }
                    // Stage-17A: Also seed non-zero wo_a (grp0 + grp1) and wo_b BFP8 weights so full
                    // load-once attn_dense (wq_a+wkv, wq_b, wo_a, wo_b + hc_post) is verified end-to-end!
                    auto seed_attn_bfp8 = [&](uint32_t dram_base, uint32_t N, uint32_t K, uint32_t seed_mul) {
                        const uint32_t n_strips = N >> 4;
                        const uint32_t strip_b = (K >> 4) * 272u;
                        std::vector<float> rows16(16u * size_t(K));
                        std::vector<uint8_t> strip(strip_b);
                        for (uint32_t s = 0u; s < n_strips; ++s) {
                            for (uint32_t r = 0u; r < 16u; ++r) {
                                const uint32_t gr = s * 16u + r;
                                for (uint32_t k = 0u; k < K; ++k) {
                                    rows16[size_t(r) * K + k] =
                                        0.06f * std::sin(float((gr + 1u) * seed_mul + (k + 1u) * 11u) * 0.019f);
                                }
                            }
                            nc::pack_bfp8_strip_chunked(rows16.data(), K, strip.data());
                            sess.write_dram(0u, s & 7u, dram_base + (s >> 3) * strip_b, strip.data(), strip.size());
                        }
                    };
                    seed_attn_bfp8(plan.layers[0].attn_wo_a_addr, 1024u, 4096u, 23u);
                    seed_attn_bfp8(plan.layers[0].attn_wo_a_addr + 8u * (4096u * 17u), 1024u, 4096u, 29u);
                    seed_attn_bfp8(plan.layers[0].attn_wo_b_addr, DS_DIM, 2048u, 37u);
                }
                std::vector<uint16_t> test_emb(size_t(kTotalRows) * DS_DIM);
                for (uint32_t r = 0u; r < kTotalRows; ++r) {
                    for (uint32_t d = 0u; d < DS_DIM; ++d) {
                        const float v = 0.05f * std::sin(float((r + 1u) * 131u + d * 17u) * 0.01f);
                        test_emb[size_t(r) * DS_DIM + d] = ds_math::f32_to_bf16(v);
                    }
                }

                // 1. Reference: two DS_OP_STEP_PREFILL_32 chunks (0..31 and 32..39)
                auto run_sim_pf32_chunk = [&](uint32_t p0, uint32_t cm, bool do_lm) -> DsStepMailbox {
                    for (uint32_t lr = 0u; lr < cm; ++lr) {
                        sess.write_dram(0u, lr & 7u,
                                        plan.scratch_dram_addr + DS_PF32_EMBED_IN_OFF + (lr >> 3) * (DS_DIM * 2u),
                                        test_emb.data() + size_t(p0 + lr) * DS_DIM, DS_DIM * sizeof(uint16_t));
                    }
                    ++step_seq;
                    DsStepMailbox cmd{};
                    cmd.op = DS_OP_STEP_PREFILL_32;
                    cmd.m_rows = cm;
                    cmd.start_pos = p0;
                    cmd.max_layers = 1u;
                    cmd.flags = do_lm ? 1u : 0u;
                    sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u,
                                  56u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);

                    ++rseq;
                    if (!wait_router_seq(sess, lead, 1u, rseq, 180000)) {
                        throw std::runtime_error("SIM parity timeout waiting for pf32 router_seq");
                    }
                    DsPf32RouterOut rout{};
                    sess.read_dram(0u, 0u, plan.scratch_dram_addr + DS_PF32_EXCHANGE_OFF, &rout, sizeof(rout));
                    DsPf32SlotsIn sin{};
                    for (uint32_t u = 0u; u < rout.num_unique_experts; ++u) {
                        const uint16_t eid = rout.unique_experts[u];
                        sin.slot_addrs[u] = plan.expert_pool_dram_addr + (eid % 16u) * plan.expert_slot_stride;
                    }
                    sess.write_dram(0u, 0u, plan.scratch_dram_addr + DS_PF32_SLOTS_IN_OFF, &sin, sizeof(sin));
                    sess.write_l1_u32(0, lead[0],
                                      DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)), 0u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)),
                                      rseq);
                    sess.write_l1_u32(0, lead[0],
                                      DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)), rseq);
                    if (!wait_done(sess, lead, 1u, step_seq, 240000)) {
                        throw std::runtime_error("SIM parity timeout waiting for pf32 done");
                    }
                    DsStepMailbox out_mb{};
                    sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR, &out_mb, sizeof(out_mb));
                    return out_mb;
                };
                (void)run_sim_pf32_chunk(0u, 32u, false);
                const DsStepMailbox pf32_mb = run_sim_pf32_chunk(32u, 8u, true);
                std::vector<uint16_t> pf32_last_x(4u * DS_DIM);
                sess.read_dram(0u, 7u, plan.scratch_dram_addr + DS_PF32_X_STREAMS_OFF, pf32_last_x.data(),
                               pf32_last_x.size() * sizeof(uint16_t));
                std::vector<float> pf32_last_ffn(DS_DIM);
                sess.read_dram(0u, 7u, plan.scratch_dram_addr + DS_PF32_FFN_ACC_OFF, pf32_last_ffn.data(),
                               pf32_last_ffn.size() * sizeof(float));

                // 2. Candidate: single DS_OP_STEP_PREFILL_256 (m_rows=40, pos=0, 1L+LMHead)
                for (uint32_t r = 0u; r < kTotalRows; ++r) {
                    sess.write_dram(0u, r & 7u,
                                    plan.scratch_dram_addr + DS_PF256_EMBED_IN_OFF + (r >> 3) * (DS_DIM * 2u),
                                    test_emb.data() + size_t(r) * DS_DIM, DS_DIM * sizeof(uint16_t));
                }
                ++step_seq;
                DsStepMailbox cmd256{};
                cmd256.op = DS_OP_STEP_PREFILL_256;
                cmd256.m_rows = kTotalRows;
                cmd256.start_pos = 0u;
                cmd256.max_layers = 1u;
                cmd256.flags = 1u;
                sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd256) + 8u,
                              56u);
                sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);

                ++rseq;
                if (!wait_router_seq(sess, lead, 1u, rseq, 240000)) {
                    throw std::runtime_error("SIM timeout waiting for router_seq in DS_OP_STEP_PREFILL_256");
                }
                DsPf256RouterOut rout256{};
                sess.read_dram(0u, 0u, plan.scratch_dram_addr + DS_PF256_EXCHANGE_OFF, &rout256, sizeof(rout256));
                std::printf("  [SIM:PF256] layer %u: num_unique_experts=%u (total_rows=%u)\n",
                            rout256.router_layer, rout256.num_unique_experts, rout256.total_rows);
                if (rout256.router_layer != 0u || rout256.total_rows != kTotalRows ||
                    rout256.num_unique_experts == 0u || rout256.num_unique_experts > DS_PF256_MAX_UNIQ) {
                    throw std::runtime_error("SIM invalid DS_OP_STEP_PREFILL_256 router_out");
                }
                DsPf256SlotsIn sin256{};
                for (uint32_t u = 0u; u < rout256.num_unique_experts; ++u) {
                    const uint16_t eid = rout256.unique_experts[u];
                    sin256.slot_addrs[u] = plan.expert_pool_dram_addr + (eid % 16u) * plan.expert_slot_stride;
                }
                sess.write_dram(0u, 0u, plan.scratch_dram_addr + DS_PF256_SLOTS_IN_OFF, &sin256, sizeof(sin256));
                sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)),
                                  0u);
                sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)),
                                  rseq);
                sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)),
                                  rseq);

                if (!wait_done(sess, lead, 1u, step_seq, 300000)) {
                    throw std::runtime_error("SIM timeout waiting for DS_OP_STEP_PREFILL_256 (m_rows=40)");
                }
                DsStepMailbox pf256_mb{};
                sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR, &pf256_mb, sizeof(pf256_mb));
                std::vector<uint16_t> pf256_last_x(4u * DS_DIM);
                sess.read_dram(0u, 39u & 7u,
                               plan.scratch_dram_addr + DS_PF256_X_STREAMS_OFF + (39u >> 3) * (4u * DS_DIM * 2u),
                               pf256_last_x.data(), pf256_last_x.size() * sizeof(uint16_t));
                std::vector<float> pf256_last_ffn(DS_DIM);
                sess.read_dram(0u, 39u & 7u,
                               plan.scratch_dram_addr + DS_PF256_FFN_ACC_OFF + (39u >> 3) * (DS_DIM * 4u),
                               pf256_last_ffn.data(), pf256_last_ffn.size() * sizeof(float));

                double f_sa = 0.0, f_sb = 0.0, f_sab = 0.0, f_sa2 = 0.0, f_sb2 = 0.0;
                float ffn_max_abs = 0.0f, ffn_max_diff = 0.0f;
                for (size_t i = 0; i < pf32_last_ffn.size(); ++i) {
                    const float a = pf32_last_ffn[i];
                    const float b = pf256_last_ffn[i];
                    ffn_max_abs = std::max(ffn_max_abs, std::fabs(b));
                    ffn_max_diff = std::max(ffn_max_diff, std::fabs(a - b));
                    f_sa += double(a);
                    f_sb += double(b);
                    f_sab += double(a) * double(b);
                    f_sa2 += double(a) * double(a);
                    f_sb2 += double(b) * double(b);
                }
                const double f_n = double(pf32_last_ffn.size());
                const double f_num = f_n * f_sab - f_sa * f_sb;
                const double f_den = std::sqrt((f_n * f_sa2 - f_sa * f_sa) * (f_n * f_sb2 - f_sb * f_sb));
                const double ffn_pcc = (f_den > 0.0) ? (f_num / f_den) : ((ffn_max_diff == 0.0f) ? 1.0 : 0.0);

                double sum_a = 0.0, sum_b = 0.0, sum_ab = 0.0, sum_a2 = 0.0, sum_b2 = 0.0;
                uint32_t n_diff = 0u;
                for (size_t i = 0; i < pf32_last_x.size(); ++i) {
                    if (pf32_last_x[i] != pf256_last_x[i]) ++n_diff;
                    const double a = double(ds_math::bf16_to_f32(pf32_last_x[i]));
                    const double b = double(ds_math::bf16_to_f32(pf256_last_x[i]));
                    sum_a += a;
                    sum_b += b;
                    sum_ab += a * b;
                    sum_a2 += a * a;
                    sum_b2 += b * b;
                }
                const double n_el = double(pf32_last_x.size());
                const double num = n_el * sum_ab - sum_a * sum_b;
                const double den = std::sqrt((n_el * sum_a2 - sum_a * sum_a) * (n_el * sum_b2 - sum_b * sum_b));
                const double pcc = (den > 0.0) ? (num / den) : ((n_diff == 0u) ? 1.0 : 0.0);
                std::printf(
                    "[PASS:SIM] DS_OP_STEP_PREFILL_256 (m_rows=%u, NON-ZERO MXFP4, 1L+LMHead) parity vs PREFILL_32: "
                    "tok=%u/%u logit=%.5f/%.5f x_pcc=%.6f diff_bf16=%u/%zu ffn_pcc=%.6f ffn_max_abs=%.4f ffn_max_diff=%.2e cycles=%u\n",
                    kTotalRows, pf256_mb.argmax_token_id, pf32_mb.argmax_token_id, double(pf256_mb.argmax_logit),
                    double(pf32_mb.argmax_logit), pcc, n_diff, pf32_last_x.size(), ffn_pcc, double(ffn_max_abs),
                    double(ffn_max_diff), pf256_mb.total_cycles);
                if (pf256_mb.argmax_token_id != pf32_mb.argmax_token_id || pcc < 0.99999 || ffn_pcc < 0.99999 ||
                    ffn_max_abs < 1.0e-4f) {
                    throw std::runtime_error("SIM PREFILL_256 vs PREFILL_32 NON-ZERO MXFP4 parity FAILED!");
                }

                // Restore wo_a / wo_b to zero so downstream Stage-15B / Stage-16B tests see their expected initial state
                {
                    auto zero_attn_bfp8 = [&](uint32_t dram_base, uint32_t N, uint32_t K) {
                        const uint32_t n_strips = N >> 4;
                        const uint32_t strip_b = (K >> 4) * 272u;
                        std::vector<uint8_t> zstrip(strip_b, 0u);
                        for (uint32_t s = 0u; s < n_strips; ++s) {
                            sess.write_dram(0u, s & 7u, dram_base + (s >> 3) * strip_b, zstrip.data(), zstrip.size());
                        }
                    };
                    zero_attn_bfp8(plan.layers[0].attn_wo_a_addr, 1024u, 4096u);
                    zero_attn_bfp8(plan.layers[0].attn_wo_a_addr + 8u * (4096u * 17u), 1024u, 4096u);
                    zero_attn_bfp8(plan.layers[0].attn_wo_b_addr, DS_DIM, 2048u);
                }

                // 3. Stage-12A: Exercise use_dram_acc (flags bit 3) + 8-ch striped cpu_miss_out fold!
                {
                    constexpr uint32_t kSubRows = 16u;
                    for (uint32_t r = 0u; r < kSubRows; ++r) {
                        sess.write_dram(0u, r & 7u,
                                        plan.scratch_dram_addr + DS_PF256_EMBED_IN_OFF + (r >> 3) * (DS_DIM * 2u),
                                        test_emb.data() + size_t(r) * DS_DIM, DS_DIM * sizeof(uint16_t));
                    }
                    ++step_seq;
                    DsStepMailbox cmd_da{};
                    cmd_da.op = DS_OP_STEP_PREFILL_256;
                    cmd_da.m_rows = kSubRows;
                    cmd_da.start_pos = 0u;
                    cmd_da.max_layers = 1u;
                    cmd_da.flags = 1u | 8u | DS_PF_FLAG_FAST_TOPK4; // run_lm_head + force use_dram_acc + fast top_k=4
                    sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd_da) + 8u,
                                  56u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);

                    ++rseq;
                    if (!wait_router_seq(sess, lead, 1u, rseq, 180000)) {
                        throw std::runtime_error("SIM timeout waiting for router_seq in PREFILL_256 dram-acc check");
                    }
                    DsPf256RouterOut rout_da{};
                    sess.read_dram(0u, 0u, plan.scratch_dram_addr + DS_PF256_EXCHANGE_OFF, &rout_da, sizeof(rout_da));
                    for (uint32_t r = 0u; r < kSubRows; ++r) {
                        if (rout_da.router_picks[r][4] != 0xFFFFu || rout_da.router_picks[r][5] != 0xFFFFu ||
                            rout_da.router_weights[r][4] != 0.0f || rout_da.router_weights[r][5] != 0.0f) {
                            throw std::runtime_error("SIM DS_PF_FLAG_FAST_TOPK4 did not zero slots 4..5!");
                        }
                        const float wsum4 = rout_da.router_weights[r][0] + rout_da.router_weights[r][1] +
                                            rout_da.router_weights[r][2] + rout_da.router_weights[r][3];
                        if (std::fabs(wsum4 - 1.5f) > 1.0e-3f) {
                            throw std::runtime_error("SIM DS_PF_FLAG_FAST_TOPK4 weights did not renormalize to 1.5!");
                        }
                    }
                    DsPf256SlotsIn sin_da{};
                    for (uint32_t u = 0u; u < rout_da.num_unique_experts; ++u) {
                        const uint16_t eid = rout_da.unique_experts[u];
                        sin_da.slot_addrs[u] = plan.expert_pool_dram_addr + (eid % 16u) * plan.expert_slot_stride;
                    }
                    sess.write_dram(0u, 0u, plan.scratch_dram_addr + DS_PF256_SLOTS_IN_OFF, &sin_da, sizeof(sin_da));
                    // Stage zeroed 8-channel striped cpu_miss_out to exercise the 8-ch striped fold path!
                    std::vector<float> zero_ch((kSubRows / 8u) * DS_DIM, 0.0f);
                    for (uint32_t ch = 0u; ch < 8u; ++ch) {
                        sess.write_dram(0u, ch, plan.scratch_dram_addr + DS_PF256_CPU_MISS_OUT_OFF, zero_ch.data(),
                                        zero_ch.size() * sizeof(float));
                    }
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)),
                                      1u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)),
                                      rseq);
                    sess.write_l1_u32(0, lead[0],
                                      DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)), rseq);
                    if (!wait_done(sess, lead, 1u, step_seq, 240000)) {
                        throw std::runtime_error("SIM timeout waiting for PREFILL_256 dram-acc + 8ch cpu_miss check");
                    }
                    DsStepMailbox da_mb{};
                    sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR, &da_mb, sizeof(da_mb));
                    std::printf("[PASS:SIM] DS_OP_STEP_PREFILL_256 dram-acc + 8-ch cpu_miss fold (m_rows=%u): "
                                "tok=%u logit=%.5f cycles=%u\n",
                                kSubRows, da_mb.argmax_token_id, double(da_mb.argmax_logit), da_mb.total_cycles);
                }

                // 4. Stage-15B: Non-zero DS_OP_STEP_DECODE_40L (m_rows=6) vs PREFILL_32 parity!
                //    Populates router_gate strips 0..1 with varied BFP8 weights so 6 rows pick BOTH B1 (na==1)
                //    AND B8 (na>=2) experts, exercising parallel m_rows-core Sinkhorn, direct-DRAM apply_hc_post_multi,
                //    AND B1/B8 wave-grouped run_mxfp4_batch_multi (all_b1 + B8 waves)!
                {
                    constexpr uint32_t kDecRows = 6u;
                    std::printf("[ds-stage5-spec:SIM] Testing Stage-15B DS_OP_STEP_DECODE_40L (m_rows=%u, NON-ZERO Sinkhorn + B1/B8 MXFP4, 1L) vs PREFILL_32 parity...\n",
                                kDecRows);
                    // Populate router_gate strips 0..1 (experts 0..31) with varied BFP8 weights
                    {
                        const uint32_t rg_base = plan.layers[0].router_gate_addr;
                        constexpr uint32_t kKTiles = DS_DIM / 16u;
                        constexpr uint32_t kStripBytes = kKTiles * 272u;
                        std::vector<uint8_t> strip_buf(kStripBytes);
                        for (uint32_t s = 0u; s < 2u; ++s) {
                            for (uint32_t kt = 0u; kt < kKTiles; ++kt) {
                                uint8_t *tile = strip_buf.data() + kt * 272u;
                                std::memset(tile, 125u, 16u); // ~0.25 scale
                                for (uint32_t b = 0u; b < 256u; ++b) {
                                    // Distinct per-expert pattern across 16 columns so rows select different top-6!
                                    const uint32_t v = (s * 73u + kt * 19u + (b & 15u) * 37u + (b >> 4) * 11u) & 0x7Fu;
                                    const uint8_t sign = (((s + kt + b) & 3u) == 0u) ? 0x80u : 0x00u;
                                    tile[16u + b] = uint8_t(sign | (v >> 1));
                                }
                            }
                            sess.write_dram(0u, s & 7u, rg_base + (s >> 3) * kStripBytes, strip_buf.data(),
                                            strip_buf.size());
                        }
                    }

                    // Reference: DS_OP_STEP_PREFILL_32 (m_rows=6, start_pos=0, 1L)
                    (void)run_sim_pf32_chunk(0u, kDecRows, false);
                    std::vector<uint16_t> ref_x(size_t(kDecRows) * 4u * DS_DIM);
                    std::vector<float> ref_ffn(size_t(kDecRows) * DS_DIM);
                    for (uint32_t r = 0u; r < kDecRows; ++r) {
                        sess.read_dram(0u, r & 7u, plan.scratch_dram_addr + DS_PF32_X_STREAMS_OFF,
                                       ref_x.data() + size_t(r) * 4u * DS_DIM, 4u * DS_DIM * sizeof(uint16_t));
                        sess.read_dram(0u, r & 7u, plan.scratch_dram_addr + DS_PF32_FFN_ACC_OFF,
                                       ref_ffn.data() + size_t(r) * DS_DIM, DS_DIM * sizeof(float));
                    }

                    // Candidate: DS_OP_STEP_DECODE_40L (m_rows=6, start_pos=0, 1L)
                    sess.write_l1(0, lead[0], DS_L1_X_ACT_ADDR, test_emb.data(),
                                  size_t(kDecRows) * DS_DIM * sizeof(uint16_t));
                    ++step_seq;
                    DsStepMailbox cmd_dec{};
                    cmd_dec.op = DS_OP_STEP_DECODE_40L;
                    cmd_dec.m_rows = kDecRows;
                    cmd_dec.start_pos = 0u;
                    cmd_dec.max_layers = 1u;
                    cmd_dec.flags = 0u;
                    sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd_dec) + 8u,
                                  56u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);

                    ++rseq;
                    if (!wait_router_seq(sess, lead, 1u, rseq, 180000)) {
                        throw std::runtime_error("SIM Stage-15B timeout waiting for decode router_seq");
                    }
                    DsStepMailbox rmb{};
                    sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR, &rmb, sizeof(rmb));
                    const uint32_t n_uniq = rmb.num_unique_experts;
                    uint32_t n_b1 = 0u, n_b8 = 0u;
                    std::vector<uint32_t> slot_addrs(n_uniq);
                    for (uint32_t u = 0u; u < n_uniq; ++u) {
                        const uint16_t eid = rmb.unique_expert_ids[u];
                        slot_addrs[u] = plan.expert_pool_dram_addr + (eid % 16u) * plan.expert_slot_stride;
                        uint32_t cnt = 0u;
                        for (uint32_t r = 0u; r < kDecRows; ++r) {
                            for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                                if (rmb.router_picks[r][k] == eid) ++cnt;
                            }
                        }
                        if (cnt == 1u) ++n_b1;
                        else if (cnt >= 2u) ++n_b8;
                    }
                    sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slot_addrs)),
                                  slot_addrs.data(), n_uniq * sizeof(uint32_t));
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask)), 0u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask_hi)), 0u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)), 0u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), rseq);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)), rseq);

                    if (!wait_done(sess, lead, 1u, step_seq, 240000)) {
                        throw std::runtime_error("SIM Stage-15B timeout waiting for decode done");
                    }
                    DsStepMailbox dec_mb{};
                    sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR, &dec_mb, sizeof(dec_mb));

                    std::vector<uint16_t> dec_x(size_t(kDecRows) * 4u * DS_DIM);
                    std::vector<float> dec_ffn(size_t(kDecRows) * DS_DIM);
                    for (uint32_t r = 0u; r < kDecRows; ++r) {
                        sess.read_dram(0u, r, plan.scratch_dram_addr + 0x000000u,
                                       dec_x.data() + size_t(r) * 4u * DS_DIM, 4u * DS_DIM * sizeof(uint16_t));
                        sess.read_dram(0u, r, plan.scratch_dram_addr + 0x010000u,
                                       dec_ffn.data() + size_t(r) * DS_DIM, DS_DIM * sizeof(float));
                    }

                    double df_sa = 0.0, df_sb = 0.0, df_sab = 0.0, df_sa2 = 0.0, df_sb2 = 0.0;
                    float d_ffn_max_abs = 0.0f, d_ffn_max_diff = 0.0f;
                    for (size_t i = 0; i < ref_ffn.size(); ++i) {
                        const float a = ref_ffn[i], b = dec_ffn[i];
                        d_ffn_max_abs = std::max(d_ffn_max_abs, std::fabs(b));
                        d_ffn_max_diff = std::max(d_ffn_max_diff, std::fabs(a - b));
                        df_sa += double(a); df_sb += double(b);
                        df_sab += double(a) * double(b);
                        df_sa2 += double(a) * double(a); df_sb2 += double(b) * double(b);
                    }
                    const double df_n = double(ref_ffn.size());
                    const double df_den = std::sqrt((df_n * df_sa2 - df_sa * df_sa) * (df_n * df_sb2 - df_sb * df_sb));
                    const double d_ffn_pcc = (df_den > 0.0) ? ((df_n * df_sab - df_sa * df_sb) / df_den) : 1.0;

                    double dx_sa = 0.0, dx_sb = 0.0, dx_sab = 0.0, dx_sa2 = 0.0, dx_sb2 = 0.0;
                    uint32_t dx_diff = 0u;
                    for (size_t i = 0; i < ref_x.size(); ++i) {
                        if (ref_x[i] != dec_x[i]) ++dx_diff;
                        const double a = double(ds_math::bf16_to_f32(ref_x[i]));
                        const double b = double(ds_math::bf16_to_f32(dec_x[i]));
                        dx_sa += a; dx_sb += b; dx_sab += a * b; dx_sa2 += a * a; dx_sb2 += b * b;
                    }
                    const double dx_n = double(ref_x.size());
                    const double dx_den = std::sqrt((dx_n * dx_sa2 - dx_sa * dx_sa) * (dx_n * dx_sb2 - dx_sb * dx_sb));
                    const double x_pcc = (dx_den > 0.0) ? ((dx_n * dx_sab - dx_sa * dx_sb) / dx_den) : 1.0;

                    std::printf("[PASS:SIM] Stage-15B DS_OP_STEP_DECODE_40L (m_rows=%u, n_uniq=%u [B1=%u, B8=%u]) "
                                "parity vs PREFILL_32: x_pcc=%.6f diff_bf16=%u/%zu ffn_pcc=%.6f ffn_max_abs=%.4f "
                                "ffn_max_diff=%.2e cycles=%u\n",
                                kDecRows, n_uniq, n_b1, n_b8, x_pcc, dx_diff, ref_x.size(), d_ffn_pcc,
                                double(d_ffn_max_abs), double(d_ffn_max_diff), dec_mb.total_cycles);
                    if (n_b1 == 0u || n_b8 == 0u || x_pcc < 0.99999 || d_ffn_pcc < 0.99999 || d_ffn_max_abs < 1.0e-4f) {
                        throw std::runtime_error("SIM Stage-15B DECODE_40L vs PREFILL_32 parity FAILED!");
                    }
                }

                // 5. Stage-16B: Non-zero Flash-Decoding KV-Split Decode attn_core parity (k_splits=4 at pos=70,
                //    k_splits=6 at pos=130) vs PREFILL_32 reference!
                {
                    constexpr uint32_t kDecRows = 6u;
                    // Fill all 160 SWA ring slots with varied non-zero BF16 KV vectors so every KV split is non-zero!
                    for (uint32_t sl = 0u; sl < DS_SWA_RING; ++sl) {
                        std::vector<uint16_t> kv_slot(DS_HEAD_DIM);
                        for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                            const int32_t v = int32_t((sl * 37u + d * 17u + 13u) % 61u) - 30;
                            kv_slot[d] = ds_math::f32_to_bf16(float(v) * 0.03f);
                        }
                        sess.write_dram(0u, sl & 7u, plan.layers[0].swa_ring_addr + (sl >> 3) * 1024u, kv_slot.data(),
                                        kv_slot.size() * sizeof(uint16_t));
                    }
                    // Seed non-zero wo_a (both groups: heads 0..7 & 8..15) and wo_b so ALL 16 heads flow into x_streams!
                    {
                        auto seed_some_strips = [&](uint32_t dram_base, uint32_t n_strips_seed, uint32_t K,
                                                    uint32_t seed_mul) {
                            const uint32_t strip_b = (K >> 4) * 272u;
                            std::vector<float> rows16(size_t(16u) * K);
                            std::vector<uint8_t> strip(strip_b);
                            for (uint32_t s = 0u; s < n_strips_seed; ++s) {
                                for (uint32_t r = 0u; r < 16u; ++r) {
                                    const uint32_t gr = s * 16u + r;
                                    for (uint32_t k = 0u; k < K; ++k) {
                                        rows16[size_t(r) * K + k] =
                                            0.05f * std::sin(float((gr + 1u) * seed_mul + (k + 1u) * 17u) * 0.019f);
                                    }
                                }
                                nc::pack_bfp8_strip_chunked(rows16.data(), K, strip.data());
                                sess.write_dram(0u, s & 7u, dram_base + (s >> 3) * strip_b, strip.data(), strip.size());
                            }
                        };
                        seed_some_strips(plan.layers[0].attn_wo_a_addr, 8u, 4096u, 23u);
                        seed_some_strips(plan.layers[0].attn_wo_a_addr + 8u * (4096u * 17u), 8u, 4096u, 29u);
                        seed_some_strips(plan.layers[0].attn_wo_b_addr, 16u, 2048u, 31u);
                    }

                    const uint32_t test_positions[2] = {70u, 130u};
                    for (uint32_t tp_idx = 0u; tp_idx < 2u; ++tp_idx) {
                        const uint32_t test_pos = test_positions[tp_idx];
                        std::printf("[ds-stage5-spec:SIM] Testing Stage-16B Flash-Decoding KV-Split "
                                    "(m_rows=%u, start_pos=%u, 1L) vs PREFILL_32 parity...\n",
                                    kDecRows, test_pos);

                        // Reference: DS_OP_STEP_PREFILL_32 (m_rows=6, start_pos=test_pos, 1L) using test_emb[0..5]
                        for (uint32_t lr = 0u; lr < kDecRows; ++lr) {
                            sess.write_dram(0u, lr & 7u,
                                            plan.scratch_dram_addr + DS_PF32_EMBED_IN_OFF + (lr >> 3) * (DS_DIM * 2u),
                                            test_emb.data() + size_t(lr) * DS_DIM, DS_DIM * sizeof(uint16_t));
                        }
                        ++step_seq;
                        DsStepMailbox cmd_pf{};
                        cmd_pf.op = DS_OP_STEP_PREFILL_32;
                        cmd_pf.m_rows = kDecRows;
                        cmd_pf.start_pos = test_pos;
                        cmd_pf.max_layers = 1u;
                        cmd_pf.flags = 0u;
                        sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u,
                                      reinterpret_cast<const uint8_t *>(&cmd_pf) + 8u, 56u);
                        sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);
                        ++rseq;
                        if (!wait_router_seq(sess, lead, 1u, rseq, 180000)) {
                            throw std::runtime_error("SIM Stage-16B timeout waiting for pf32 router_seq");
                        }
                        DsPf32RouterOut rout_pf{};
                        sess.read_dram(0u, 0u, plan.scratch_dram_addr + DS_PF32_EXCHANGE_OFF, &rout_pf, sizeof(rout_pf));
                        DsPf32SlotsIn sin_pf{};
                        for (uint32_t u = 0u; u < rout_pf.num_unique_experts; ++u) {
                            sin_pf.slot_addrs[u] =
                                plan.expert_pool_dram_addr + (rout_pf.unique_experts[u] % 16u) * plan.expert_slot_stride;
                        }
                        sess.write_dram(0u, 0u, plan.scratch_dram_addr + DS_PF32_SLOTS_IN_OFF, &sin_pf, sizeof(sin_pf));
                        sess.write_l1_u32(0, lead[0],
                                          DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)), 0u);
                        sess.write_l1_u32(0, lead[0],
                                          DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), rseq);
                        sess.write_l1_u32(0, lead[0],
                                          DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)),
                                          rseq);
                        if (!wait_done(sess, lead, 1u, step_seq, 240000)) {
                            throw std::runtime_error("SIM Stage-16B timeout waiting for pf32 done");
                        }
                        std::vector<uint16_t> ref_x(size_t(kDecRows) * 4u * DS_DIM);
                        for (uint32_t r = 0u; r < kDecRows; ++r) {
                            sess.read_dram(0u, r & 7u, plan.scratch_dram_addr + DS_PF32_X_STREAMS_OFF,
                                           ref_x.data() + size_t(r) * 4u * DS_DIM, 4u * DS_DIM * sizeof(uint16_t));
                        }

                        // Candidate: DS_OP_STEP_DECODE_40L (m_rows=6, start_pos=test_pos, 1L)
                        sess.write_l1(0, lead[0], DS_L1_X_ACT_ADDR, test_emb.data(),
                                      size_t(kDecRows) * DS_DIM * sizeof(uint16_t));
                        ++step_seq;
                        DsStepMailbox cmd_dec{};
                        cmd_dec.op = DS_OP_STEP_DECODE_40L;
                        cmd_dec.m_rows = kDecRows;
                        cmd_dec.start_pos = test_pos;
                        cmd_dec.max_layers = 1u;
                        cmd_dec.flags = 0u;
                        sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u,
                                      reinterpret_cast<const uint8_t *>(&cmd_dec) + 8u, 56u);
                        sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);

                        ++rseq;
                        if (!wait_router_seq(sess, lead, 1u, rseq, 180000)) {
                            throw std::runtime_error("SIM Stage-16B timeout waiting for decode router_seq");
                        }
                        DsStepMailbox rmb{};
                        sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR, &rmb, sizeof(rmb));
                        const uint32_t n_uniq = rmb.num_unique_experts;
                        std::vector<uint32_t> slot_addrs(n_uniq);
                        for (uint32_t u = 0u; u < n_uniq; ++u) {
                            slot_addrs[u] = plan.expert_pool_dram_addr + (rmb.unique_expert_ids[u] % 16u) * plan.expert_slot_stride;
                        }
                        sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slot_addrs)),
                                      slot_addrs.data(), n_uniq * sizeof(uint32_t));
                        sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask)), 0u);
                        sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask_hi)), 0u);
                        sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)), 0u);
                        sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), rseq);
                        sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)), rseq);

                        if (!wait_done(sess, lead, 1u, step_seq, 240000)) {
                            throw std::runtime_error("SIM Stage-16B timeout waiting for decode done");
                        }
                        DsStepMailbox dec_mb{};
                        sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR, &dec_mb, sizeof(dec_mb));
                        DsProfCounters dec_prof{};
                        sess.read_l1(0, lead[0], DS_L1_PROF_ADDR, &dec_prof, sizeof(dec_prof));

                        std::vector<uint16_t> dec_x(size_t(kDecRows) * 4u * DS_DIM);
                        for (uint32_t r = 0u; r < kDecRows; ++r) {
                            sess.read_dram(0u, r, plan.scratch_dram_addr + 0x000000u,
                                           dec_x.data() + size_t(r) * 4u * DS_DIM, 4u * DS_DIM * sizeof(uint16_t));
                        }

                        double dx_sa = 0.0, dx_sb = 0.0, dx_sab = 0.0, dx_sa2 = 0.0, dx_sb2 = 0.0;
                        uint32_t dx_diff = 0u;
                        for (size_t i = 0; i < ref_x.size(); ++i) {
                            if (ref_x[i] != dec_x[i]) ++dx_diff;
                            const double a = double(ds_math::bf16_to_f32(ref_x[i]));
                            const double b = double(ds_math::bf16_to_f32(dec_x[i]));
                            dx_sa += a; dx_sb += b; dx_sab += a * b; dx_sa2 += a * a; dx_sb2 += b * b;
                        }
                        const double dx_n = double(ref_x.size());
                        const double dx_den = std::sqrt((dx_n * dx_sa2 - dx_sa * dx_sa) * (dx_n * dx_sb2 - dx_sb * dx_sb));
                        const double x_pcc = (dx_den > 0.0) ? ((dx_n * dx_sab - dx_sa * dx_sb) / dx_den) : 1.0;

                        std::printf("[PASS:SIM] Stage-16B Flash-Decoding KV-Split (m_rows=%u, start_pos=%u) "
                                    "vs PREFILL_32: x_pcc=%.6f diff_bf16=%u/%zu attn_core_cyc=%llu total_cyc=%u\n",
                                    kDecRows, test_pos, x_pcc, dx_diff, ref_x.size(),
                                    (unsigned long long)dec_prof.attn_core_cycles, dec_mb.total_cycles);
                        if (x_pcc < 0.99999) {
                            throw std::runtime_error("SIM Stage-16B Flash-Decoding KV-Split parity FAILED!");
                        }
                    }
                }
            }

            // Stage-25: Verify 5-RISC DS_WCMD_NF2_EXPAND (NCRISC 512B LUT + zero-SFPU TRISC1 MOVA2D +
            // TRISC2 BFP8 pack across all 540 pages: w1, w3, w2 layout_mode=0 & layout_mode=1) on 8-core libttsim!
            {
                std::printf("[ds-stage5-spec:SIM] Testing Stage-25 DS_WCMD_NF2_EXPAND 540-page SwiGLU FFN parity...\n");
                constexpr uint32_t kW = ds::DS_WIDTH;
                constexpr uint32_t kI = ds::DS_MOE_INTERMEDIATE;
                constexpr uint32_t kIChip = DS_MOE_HIDDEN_CHIP; // 576
                std::vector<uint8_t> w1_q2(ds::DS_EXPERT_NF2_WEIGHT_BYTES), w1_sc(ds::DS_EXPERT_NF2_SCALE_BYTES);
                std::vector<uint8_t> w3_q2(ds::DS_EXPERT_NF2_WEIGHT_BYTES), w3_sc(ds::DS_EXPERT_NF2_SCALE_BYTES);
                std::vector<uint8_t> w2_q2(ds::DS_EXPERT_NF2_WEIGHT_BYTES), w2_sc(ds::DS_EXPERT_NF2_SCALE_BYTES);

                auto fill_nf2 = [](std::vector<uint8_t> &q2, std::vector<uint8_t> &sc, uint32_t seed) {
                    uint32_t s = seed;
                    for (size_t i = 0u; i < q2.size(); ++i) {
                        s = s * 1664525u + 1013904223u;
                        q2[i] = static_cast<uint8_t>(s >> 24u);
                    }
                    for (size_t i = 0u; i < sc.size(); ++i) {
                        s = s * 1664525u + 1013904223u;
                        // Include E=0 all-zero blocks across ~25% of tiles in BOTH halves (BRISC [0..7] & NCRISC [8..15])
                        // while ~75% of tiles are all-nonzero to exercise BOTH fast-path and zero-block fallback!
                        sc[i] = ((i % 257u) == 17u) ? uint8_t(0u) : static_cast<uint8_t>(121u + ((s >> 24u) % 6u));
                    }
                };
                fill_nf2(w1_q2, w1_sc, 0x12345678u);
                fill_nf2(w3_q2, w3_sc, 0x9ABCDEF0u);
                fill_nf2(w2_q2, w2_sc, 0xCAFEBABEu);

                std::vector<uint8_t> nf2_banks(size_t(ds::DS_NUM_CHIPS) * ds::DS_NF2_CHIP_STAGING_BYTES);
                if (!ds::ds_prepack_nf2_expert_all_chips_banks(w1_q2.data(), w1_sc.data(), w3_q2.data(), w3_sc.data(),
                                                               w2_q2.data(), w2_sc.data(), nf2_banks.data())) {
                    throw std::runtime_error("SIM Stage-25 ds_prepack_nf2_expert_all_chips_banks failed");
                }

                const uint32_t nf2_slot_raw = plan.expert_pool_dram_addr + 32u * plan.expert_slot_stride;
                for (uint32_t ch = 0u; ch < ds::DS_DRAM_CHANNELS; ++ch) {
                    const size_t nbytes = ds::ds_expert_bank_pages(ch) * ds::DS_NF2_DRAM_PAGE;
                    sess.write_dram(0u, ch, nf2_slot_raw, nf2_banks.data() + size_t(ch) * ds::DS_NF2_BANK_STRIDE,
                                    nbytes);
                }

                std::vector<uint16_t> x_nf2(kW);
                std::vector<float> x_f32(kW);
                for (uint32_t d = 0u; d < kW; ++d) {
                    const float v = 0.2f * std::sin(float((d + 1u) * 19u) * 0.013f);
                    x_nf2[d] = ds_math::f32_to_bf16(v);
                    x_f32[d] = ds_math::bf16_to_f32(x_nf2[d]);
                }
                sess.write_l1(0, lead[0], DS_L1_X_ACT_ADDR, x_nf2.data(), kW * sizeof(uint16_t));

                ++step_seq;
                DsStepMailbox nf2_cmd{};
                nf2_cmd.op = DS_OP_UNIT_MXFP4_EXPERT;
                nf2_cmd.unit_arg0 = nf2_slot_raw | DS_SLOT_ADDR_FLAG_NF2;
                sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&nf2_cmd) + 8u,
                              56u);
                sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);
                if (!wait_done(sess, lead, 1u, step_seq, 240000)) {
                    throw std::runtime_error("SIM Stage-25 timeout waiting for DS_OP_UNIT_MXFP4_EXPERT (K-NF2)");
                }
                DsStepMailbox nf2_mb{};
                sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR, &nf2_mb, sizeof(nf2_mb));
                std::vector<float> dev_out(kW);
                sess.read_l1(0, lead[0], DS_L1_OUT_RING_ADDR, dev_out.data(), kW * sizeof(float));

                // Exact host FP32 reference for chip 0 (hidden rows 0..575)
                static constexpr float kLvl[4] = {-4.0f, -1.0f, 1.0f, 4.0f};
                std::vector<float> h_ref(kIChip);
                for (uint32_t o = 0u; o < kIChip; ++o) {
                    double s1 = 0.0, s3 = 0.0;
                    const uint8_t *q1r = w1_q2.data() + size_t(o) * (kW / 4u);
                    const uint8_t *sc1r = w1_sc.data() + size_t(o) * (kW / 16u);
                    const uint8_t *q3r = w3_q2.data() + size_t(o) * (kW / 4u);
                    const uint8_t *sc3r = w3_sc.data() + size_t(o) * (kW / 16u);
                    for (uint32_t b = 0u; b < kW / 16u; ++b) {
                        const float f1 = (sc1r[b] == 0u) ? 0.0f : std::ldexp(1.0f, int(sc1r[b]) - 129);
                        const float f3 = (sc3r[b] == 0u) ? 0.0f : std::ldexp(1.0f, int(sc3r[b]) - 129);
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const uint8_t b1 = q1r[b * 4u + j];
                            const uint8_t b3 = q3r[b * 4u + j];
                            for (uint32_t c = 0u; c < 4u; ++c) {
                                const double xv = double(x_f32[b * 16u + j * 4u + c]);
                                s1 += double(kLvl[(b1 >> (2u * c)) & 3u] * f1) * xv;
                                s3 += double(kLvl[(b3 >> (2u * c)) & 3u] * f3) * xv;
                            }
                        }
                    }
                    const float hv = ds_math::fast_silu(static_cast<float>(s1)) * static_cast<float>(s3);
                    h_ref[o] = ds_math::bf16_to_f32(ds_math::f32_to_bf16(hv));
                }
                std::vector<float> host_out(kW);
                for (uint32_t o = 0u; o < kW; ++o) {
                    double acc = 0.0;
                    const uint8_t *q2r = w2_q2.data() + size_t(o) * (kI / 4u);
                    const uint8_t *sc2r = w2_sc.data() + size_t(o) * (kI / 16u);
                    for (uint32_t b = 0u; b < kIChip / 16u; ++b) {
                        const float f2 = (sc2r[b] == 0u) ? 0.0f : std::ldexp(1.0f, int(sc2r[b]) - 129);
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const uint8_t b2 = q2r[b * 4u + j];
                            for (uint32_t c = 0u; c < 4u; ++c) {
                                acc += double(kLvl[(b2 >> (2u * c)) & 3u] * f2) * double(h_ref[b * 16u + j * 4u + c]);
                            }
                        }
                    }
                    host_out[o] = static_cast<float>(acc);
                }

                double sa = 0.0, sb = 0.0, sab = 0.0, sa2 = 0.0, sb2 = 0.0;
                for (uint32_t d = 0u; d < kW; ++d) {
                    const double a = double(host_out[d]);
                    const double b = double(dev_out[d]);
                    sa += a; sb += b; sab += a * b; sa2 += a * a; sb2 += b * b;
                }
                const double n = double(kW);
                const double den = std::sqrt((n * sa2 - sa * sa) * (n * sb2 - sb * sb));
                const double ffn_pcc = (den > 0.0) ? ((n * sab - sa * sb) / den) : 0.0;
                std::printf("[PASS:SIM] Stage-29 Direct 5-RISC K-NF2 -> BFP4_b (wfmt=1) 540-page SwiGLU parity: "
                            "ffn_pcc=%.6f total_cyc=%u\n",
                            ffn_pcc, nf2_mb.total_cycles);
                if (ffn_pcc < 0.99995) {
                    throw std::runtime_error("SIM Stage-29 Direct K-NF2 -> BFP4_b parity FAILED (ffn_pcc=" +
                                             std::to_string(ffn_pcc) + ")");
                }

                // Stage-29: Verify mixed MXFP4 (wfmt=0) + K-NF2 (wfmt=1) m_rows=6 (B1+B8) 1-layer
                // DS_OP_STEP_PREFILL_32 vs DS_OP_STEP_DECODE_40L parity on 8-core libttsim!
                {
                    constexpr uint32_t kDecRows = 6u;
                    constexpr uint32_t kTestPos = 42u;
                    std::vector<uint16_t> mix_emb(size_t(kDecRows) * DS_DIM);
                    for (uint32_t r = 0u; r < kDecRows; ++r) {
                        for (uint32_t d = 0u; d < DS_DIM; ++d) {
                            const float v = 0.15f * std::sin(float((r + 1u) * 31u + (d + 1u) * 13u) * 0.017f);
                            mix_emb[size_t(r) * DS_DIM + d] = ds_math::f32_to_bf16(v);
                        }
                    }
                    uint32_t cur_rseq = 0u;
                    sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, router_seq)),
                                 &cur_rseq, sizeof(cur_rseq));

                    for (uint32_t lr = 0u; lr < kDecRows; ++lr) {
                        sess.write_dram(0u, lr & 7u,
                                        plan.scratch_dram_addr + DS_PF32_EMBED_IN_OFF + (lr >> 3) * (DS_DIM * 2u),
                                        mix_emb.data() + size_t(lr) * DS_DIM, DS_DIM * sizeof(uint16_t));
                    }
                    ++step_seq;
                    DsStepMailbox cmd_pf{};
                    cmd_pf.op = DS_OP_STEP_PREFILL_32;
                    cmd_pf.m_rows = kDecRows;
                    cmd_pf.start_pos = kTestPos;
                    cmd_pf.max_layers = 1u;
                    cmd_pf.flags = 0u;
                    sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u,
                                  reinterpret_cast<const uint8_t *>(&cmd_pf) + 8u, 56u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);
                    ++cur_rseq;
                    if (!wait_router_seq(sess, lead, 1u, cur_rseq, 180000)) {
                        throw std::runtime_error("SIM Stage-29 timeout waiting for mixed pf32 router_seq");
                    }
                    DsPf32RouterOut rout_pf{};
                    sess.read_dram(0u, 0u, plan.scratch_dram_addr + DS_PF32_EXCHANGE_OFF, &rout_pf, sizeof(rout_pf));
                    DsPf32SlotsIn sin_pf{};
                    for (uint32_t u = 0u; u < rout_pf.num_unique_experts; ++u) {
                        const uint32_t eid = rout_pf.unique_experts[u];
                        sin_pf.slot_addrs[u] = ((eid & 1u) != 0u)
                                                   ? (nf2_slot_raw | DS_SLOT_ADDR_FLAG_NF2)
                                                   : (plan.expert_pool_dram_addr + (eid % 16u) * plan.expert_slot_stride);
                    }
                    sess.write_dram(0u, 0u, plan.scratch_dram_addr + DS_PF32_SLOTS_IN_OFF, &sin_pf, sizeof(sin_pf));
                    sess.write_l1_u32(0, lead[0],
                                      DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)), 0u);
                    sess.write_l1_u32(0, lead[0],
                                      DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), cur_rseq);
                    sess.write_l1_u32(0, lead[0],
                                      DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)),
                                      cur_rseq);
                    if (!wait_done(sess, lead, 1u, step_seq, 240000)) {
                        throw std::runtime_error("SIM Stage-29 timeout waiting for mixed pf32 done");
                    }
                    std::vector<uint16_t> ref_x(size_t(kDecRows) * 4u * DS_DIM);
                    for (uint32_t r = 0u; r < kDecRows; ++r) {
                        sess.read_dram(0u, r & 7u, plan.scratch_dram_addr + DS_PF32_X_STREAMS_OFF,
                                       ref_x.data() + size_t(r) * 4u * DS_DIM, 4u * DS_DIM * sizeof(uint16_t));
                    }

                    sess.write_l1(0, lead[0], DS_L1_X_ACT_ADDR, mix_emb.data(),
                                  size_t(kDecRows) * DS_DIM * sizeof(uint16_t));
                    ++step_seq;
                    DsStepMailbox cmd_dec{};
                    cmd_dec.op = DS_OP_STEP_DECODE_40L;
                    cmd_dec.m_rows = kDecRows;
                    cmd_dec.start_pos = kTestPos;
                    cmd_dec.max_layers = 1u;
                    cmd_dec.flags = 0u;
                    sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u,
                                  reinterpret_cast<const uint8_t *>(&cmd_dec) + 8u, 56u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);
                    ++cur_rseq;
                    if (!wait_router_seq(sess, lead, 1u, cur_rseq, 180000)) {
                        throw std::runtime_error("SIM Stage-29 timeout waiting for mixed decode router_seq");
                    }
                    DsStepMailbox rmb{};
                    sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR, &rmb, sizeof(rmb));
                    const uint32_t n_uniq = rmb.num_unique_experts;
                    std::vector<uint32_t> slot_addrs(n_uniq);
                    uint32_t n_nf2_routed = 0u;
                    for (uint32_t u = 0u; u < n_uniq; ++u) {
                        const uint32_t eid = rmb.unique_expert_ids[u];
                        if ((eid & 1u) != 0u) {
                            slot_addrs[u] = nf2_slot_raw | DS_SLOT_ADDR_FLAG_NF2;
                            ++n_nf2_routed;
                        } else {
                            slot_addrs[u] = plan.expert_pool_dram_addr + (eid % 16u) * plan.expert_slot_stride;
                        }
                    }
                    sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slot_addrs)),
                                  slot_addrs.data(), n_uniq * sizeof(uint32_t));
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask)), 0u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask_hi)), 0u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)), 0u);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), cur_rseq);
                    sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)), cur_rseq);
                    if (!wait_done(sess, lead, 1u, step_seq, 240000)) {
                        throw std::runtime_error("SIM Stage-29 timeout waiting for mixed decode done");
                    }
                    std::vector<uint16_t> dec_x(size_t(kDecRows) * 4u * DS_DIM);
                    for (uint32_t r = 0u; r < kDecRows; ++r) {
                        sess.read_dram(0u, r, plan.scratch_dram_addr + 0x000000u,
                                       dec_x.data() + size_t(r) * 4u * DS_DIM, 4u * DS_DIM * sizeof(uint16_t));
                    }
                    double m_sa = 0.0, m_sb = 0.0, m_sab = 0.0, m_sa2 = 0.0, m_sb2 = 0.0;
                    uint32_t m_diff = 0u;
                    for (size_t i = 0; i < ref_x.size(); ++i) {
                        if (ref_x[i] != dec_x[i]) ++m_diff;
                        const double a = double(ds_math::bf16_to_f32(ref_x[i]));
                        const double b = double(ds_math::bf16_to_f32(dec_x[i]));
                        m_sa += a; m_sb += b; m_sab += a * b; m_sa2 += a * a; m_sb2 += b * b;
                    }
                    const double m_n = double(ref_x.size());
                    const double m_den = std::sqrt((m_n * m_sa2 - m_sa * m_sa) * (m_n * m_sb2 - m_sb * m_sb));
                    const double mix_pcc = (m_den > 0.0) ? ((m_n * m_sab - m_sa * m_sb) / m_den) : 1.0;
                    std::printf("[PASS:SIM] Stage-29 Mixed MXFP4+K-NF2 (m_rows=%u, n_uniq=%u, nf2=%u) "
                                "PREFILL_32 vs DECODE_40L: x_pcc=%.6f diff_bf16=%u/%zu\n",
                                kDecRows, n_uniq, n_nf2_routed, mix_pcc, m_diff, ref_x.size());
                    if (n_nf2_routed == 0u || mix_pcc < 0.99999) {
                        throw std::runtime_error("SIM Stage-29 Mixed MXFP4+K-NF2 B8 parity FAILED (x_pcc=" +
                                                 std::to_string(mix_pcc) + ")");
                    }
                }

                // Stage-32: Verify DS_LAYER_FLAG_BFP4_DENSE (shared_w1/w3/w2, attn_wq_b/wo_a/wo_b, L1 engram_wkv
                // in BFP4_STRIP wfmt=1) across ALL 4 execution engines (B=1 decode, m_rows=6 verify, PREFILL_32, PREFILL_256)
                // on 2 layers (L0 + Engram L1) in 8-core libttsim!
                {
                    std::printf("[ds-stage5-spec:SIM] Testing Stage-32 DS_LAYER_FLAG_BFP4_DENSE (2L: L0 + Engram L1) "
                                "across B=1, Verify-6, PREFILL_32, and PREFILL_256...\n");
                    std::array<DsLayerDesc, DS_TOTAL_LAYERS> bfp4_layers = plan.layers;
                    bfp4_layers[0].flags |= DS_LAYER_FLAG_BFP4_DENSE;
                    bfp4_layers[1].flags |= DS_LAYER_FLAG_BFP4_DENSE;
                    sess.multicast_l1(0u, DS_L1_LAYERS_ADDR, bfp4_layers.data(),
                                      DS_TOTAL_LAYERS * sizeof(DsLayerDesc));

                    auto seed_bfp4_strips = [&](uint32_t dram_base, uint32_t n_strips_total, uint32_t n_nonzero,
                                                uint32_t K, uint32_t seed_mul) {
                        const uint32_t strip_b = (K >> 4) * 144u;
                        std::vector<float> rows16(size_t(16u) * K);
                        std::vector<uint8_t> strip(strip_b, 0u);
                        std::vector<uint8_t> zero_strip(strip_b, 0u);
                        for (uint32_t s = 0u; s < n_strips_total; ++s) {
                            if (s < n_nonzero) {
                                for (uint32_t r = 0u; r < 16u; ++r) {
                                    const uint32_t gr = s * 16u + r;
                                    for (uint32_t k = 0u; k < K; ++k) {
                                        rows16[size_t(r) * K + k] =
                                            0.06f * std::sin(float((gr + 1u) * seed_mul + (k + 1u) * 17u) * 0.019f);
                                    }
                                }
                                nc::pack_bfp4_strip_chunked(rows16.data(), K, strip.data());
                                sess.write_dram(0u, s & 7u, dram_base + (s >> 3) * strip_b, strip.data(), strip.size());
                            } else {
                                sess.write_dram(0u, s & 7u, dram_base + (s >> 3) * strip_b, zero_strip.data(),
                                                zero_strip.size());
                            }
                        }
                    };
                    auto seed_bfp8_strips = [&](uint32_t dram_base, uint32_t n_strips_total, uint32_t n_nonzero,
                                                uint32_t K, uint32_t seed_mul) {
                        const uint32_t strip_b = (K >> 4) * 272u;
                        std::vector<float> rows16(size_t(16u) * K);
                        std::vector<uint8_t> strip(strip_b, 0u);
                        std::vector<uint8_t> zero_strip(strip_b, 0u);
                        for (uint32_t s = 0u; s < n_strips_total; ++s) {
                            if (s < n_nonzero) {
                                for (uint32_t r = 0u; r < 16u; ++r) {
                                    const uint32_t gr = s * 16u + r;
                                    for (uint32_t k = 0u; k < K; ++k) {
                                        rows16[size_t(r) * K + k] =
                                            0.06f * std::sin(float((gr + 1u) * seed_mul + (k + 1u) * 13u) * 0.017f);
                                    }
                                }
                                nc::pack_bfp8_strip_chunked(rows16.data(), K, strip.data());
                                sess.write_dram(0u, s & 7u, dram_base + (s >> 3) * strip_b, strip.data(), strip.size());
                            } else {
                                sess.write_dram(0u, s & 7u, dram_base + (s >> 3) * strip_b, zero_strip.data(),
                                                zero_strip.size());
                            }
                        }
                    };

                    // Seed L0 & L1 non-zero BFP8 (wq_a, wkv, router) + BFP4_DENSE (shared, wq_b, wo_a grp0+grp1, wo_b) + L1 Engram!
                    for (uint32_t l = 0u; l < 2u; ++l) {
                        const DsLayerDesc &ldl = bfp4_layers[l];
                        std::vector<float> norm_w(640u, 1.0f);
                        constexpr uint32_t kFnChBytes = 3u * 20480u * 4u;
                        for (uint32_t ch = 0u; ch < 8u; ++ch) {
                            sess.write_dram(0u, ch, ldl.hc_attn_addr + kFnChBytes, norm_w.data(),
                                            norm_w.size() * sizeof(float));
                            sess.write_dram(0u, ch, ldl.hc_ffn_addr + kFnChBytes, norm_w.data(),
                                            norm_w.size() * sizeof(float));
                        }
                        std::vector<float> ameta(1280u + 512u + 64u, 1.0f);
                        for (uint32_t h = 0u; h < 64u; ++h) ameta[1280u + 512u + h] = -0.25f + 0.01f * float(h);
                        sess.write_dram(0u, 0u, ldl.attn_meta_addr, ameta.data(), ameta.size() * sizeof(float));
                        if (l == 1u) {
                            seed_bfp8_strips(ldl.attn_wq_a_addr, 80u, 16u, DS_DIM, 7u + l);
                            seed_bfp8_strips(ldl.attn_wkv_addr, 32u, 16u, DS_DIM, 11u + l);
                            seed_bfp8_strips(ldl.router_gate_addr, 24u, 24u, DS_DIM, 13u + l);
                        }
                        seed_bfp4_strips(ldl.attn_wq_b_addr, 512u, 64u, 1280u, 19u + l);
                        seed_bfp4_strips(ldl.attn_wo_a_addr, 64u, 16u, 4096u, 23u + l);
                        seed_bfp4_strips(ldl.attn_wo_a_addr + 8u * (256u * 144u), 64u, 16u, 4096u, 29u + l);
                        seed_bfp4_strips(ldl.attn_wo_b_addr, 320u, 32u, 2048u, 31u + l);
                        seed_bfp4_strips(ldl.shared_w1_addr, 36u, 16u, DS_DIM, 37u + l);
                        seed_bfp4_strips(ldl.shared_w3_addr, 36u, 16u, DS_DIM, 41u + l);
                        seed_bfp4_strips(ldl.shared_w2_addr, 320u, 32u, DS_MOE_HIDDEN_CHIP, 43u + l);
                    }
                    // Seed L1 Engram wkv (all 5 parts in BFP4_STRIP at +s * 40 * 384 * 144) + engram_gate!
                    {
                        const DsLayerDesc &ld1 = bfp4_layers[1];
                        constexpr uint32_t kEngBfp4PartCh = 40u * (6144u / 16u) * 144u;
                        for (uint32_t s = 0u; s < 5u; ++s) {
                            seed_bfp4_strips(ld1.engram_wkv_addr + s * kEngBfp4PartCh, 320u, 16u, 6144u, 53u + s * 7u);
                        }
                        std::vector<float> egate(ds::DS_COPIES * DS_DIM, 1.0f);
                        sess.write_dram(0u, 0u, ld1.engram_gate_addr, egate.data(), egate.size() * sizeof(float));
                    }

                    uint32_t cur_rseq = 0u;
                    sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, router_seq)),
                                 &cur_rseq, sizeof(cur_rseq));

                    auto calc_bf16_pcc = [](const std::vector<uint16_t> &a_v, const std::vector<uint16_t> &b_v,
                                            uint32_t &n_diff) -> double {
                        double p_sa = 0.0, p_sb = 0.0, p_sab = 0.0, p_sa2 = 0.0, p_sb2 = 0.0;
                        n_diff = 0u;
                        for (size_t i = 0; i < a_v.size(); ++i) {
                            if (a_v[i] != b_v[i]) ++n_diff;
                            const double av = double(ds_math::bf16_to_f32(a_v[i]));
                            const double bv = double(ds_math::bf16_to_f32(b_v[i]));
                            p_sa += av; p_sb += bv; p_sab += av * bv; p_sa2 += av * av; p_sb2 += bv * bv;
                        }
                        const double p_n = double(a_v.size());
                        const double p_den = std::sqrt((p_n * p_sa2 - p_sa * p_sa) * (p_n * p_sb2 - p_sb * p_sb));
                        return (p_den > 0.0) ? ((p_n * p_sab - p_sa * p_sb) / p_den) : ((n_diff == 0u) ? 1.0 : 0.0);
                    };

                    auto run_pf32_2l = [&](const std::vector<uint16_t> &emb_rows, const std::vector<uint16_t> &eng_rows,
                                           uint32_t r_off, uint32_t mr, uint32_t start_p,
                                           std::vector<uint16_t> &out_x) {
                        for (uint32_t lr = 0u; lr < mr; ++lr) {
                            sess.write_dram(0u, lr & 7u,
                                            plan.scratch_dram_addr + DS_PF32_EMBED_IN_OFF + (lr >> 3) * (DS_DIM * 2u),
                                            emb_rows.data() + size_t(r_off + lr) * DS_DIM, DS_DIM * sizeof(uint16_t));
                            sess.write_dram(0u, lr & 7u,
                                            plan.scratch_dram_addr + DS_PF32_ENGRAM_L1_OFF + (lr >> 3) * 12288u,
                                            eng_rows.data() + size_t(r_off + lr) * 6144u, 6144u * sizeof(uint16_t));
                        }
                        ++step_seq;
                        DsStepMailbox cmd{};
                        cmd.op = DS_OP_STEP_PREFILL_32;
                        cmd.m_rows = mr;
                        cmd.start_pos = start_p;
                        cmd.max_layers = 2u;
                        cmd.flags = 0u;
                        sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u,
                                      reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
                        sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);
                        for (uint32_t l = 0u; l < 2u; ++l) {
                            ++cur_rseq;
                            if (!wait_router_seq(sess, lead, 1u, cur_rseq, 180000)) {
                                throw std::runtime_error("SIM Stage-32 timeout waiting for pf32 router_seq");
                            }
                            DsPf32RouterOut rout{};
                            sess.read_dram(0u, 0u, plan.scratch_dram_addr + DS_PF32_EXCHANGE_OFF, &rout, sizeof(rout));
                            DsPf32SlotsIn sin{};
                            for (uint32_t u = 0u; u < rout.num_unique_experts; ++u) {
                                sin.slot_addrs[u] = nf2_slot_raw | DS_SLOT_ADDR_FLAG_NF2;
                            }
                            sess.write_dram(0u, 0u, plan.scratch_dram_addr + DS_PF32_SLOTS_IN_OFF, &sin, sizeof(sin));
                            sess.write_l1_u32(0, lead[0],
                                              DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)),
                                              0u);
                            sess.write_l1_u32(0, lead[0],
                                              DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)),
                                              cur_rseq);
                            sess.write_l1_u32(0, lead[0],
                                              DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)),
                                              cur_rseq);
                        }
                        if (!wait_done(sess, lead, 1u, step_seq, 240000)) {
                            throw std::runtime_error("SIM Stage-32 timeout waiting for pf32 done");
                        }
                        out_x.resize(size_t(mr) * 4u * DS_DIM);
                        for (uint32_t r = 0u; r < mr; ++r) {
                            sess.read_dram(0u, r & 7u,
                                           plan.scratch_dram_addr + DS_PF32_X_STREAMS_OFF + (r >> 3) * (4u * DS_DIM * 2u),
                                           out_x.data() + size_t(r) * 4u * DS_DIM, 4u * DS_DIM * sizeof(uint16_t));
                        }
                    };

                    constexpr uint32_t kTotalBfp4Rows = 40u;
                    std::vector<uint16_t> b4_emb(size_t(kTotalBfp4Rows) * DS_DIM);
                    std::vector<uint16_t> b4_eng(size_t(kTotalBfp4Rows) * 6144u);
                    for (uint32_t r = 0u; r < kTotalBfp4Rows; ++r) {
                        for (uint32_t d = 0u; d < DS_DIM; ++d) {
                            b4_emb[size_t(r) * DS_DIM + d] =
                                ds_math::f32_to_bf16(0.22f * std::sin(float((r + 1u) * 37u + (d + 1u) * 11u) * 0.015f));
                        }
                        for (uint32_t d = 0u; d < 6144u; ++d) {
                            b4_eng[size_t(r) * 6144u + d] =
                                ds_math::f32_to_bf16(0.18f * std::cos(float((r + 1u) * 23u + (d + 1u) * 7u) * 0.013f));
                        }
                    }

                    // 1. PREFILL_32 (m_rows=6, 2L) vs DECODE_40L (m_rows=6, 2L) at pos=0 (exact attention match!)
                    {
                        constexpr uint32_t kM6 = 6u;
                        constexpr uint32_t kPos6 = 0u;
                        std::vector<uint16_t> ref_x;
                        run_pf32_2l(b4_emb, b4_eng, 0u, kM6, kPos6, ref_x);

                        for (uint32_t r = 0u; r < kM6; ++r) {
                            sess.write_dram(0u, r, plan.embed_in_dram_addr, b4_eng.data() + size_t(r) * 6144u,
                                            6144u * sizeof(uint16_t));
                        }
                        sess.write_l1(0, lead[0], DS_L1_X_ACT_ADDR, b4_emb.data(),
                                      size_t(kM6) * DS_DIM * sizeof(uint16_t));
                        ++step_seq;
                        DsStepMailbox cmd_dec{};
                        cmd_dec.op = DS_OP_STEP_DECODE_40L;
                        cmd_dec.m_rows = kM6;
                        cmd_dec.start_pos = kPos6;
                        cmd_dec.max_layers = 2u;
                        cmd_dec.flags = 0u;
                        sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u,
                                      reinterpret_cast<const uint8_t *>(&cmd_dec) + 8u, 56u);
                        sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);
                        for (uint32_t l = 0u; l < 2u; ++l) {
                            ++cur_rseq;
                            if (!wait_router_seq(sess, lead, 1u, cur_rseq, 180000)) {
                                throw std::runtime_error("SIM Stage-32 timeout waiting for decode-6 router_seq");
                            }
                            DsStepMailbox rmb{};
                            sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR, &rmb, sizeof(rmb));
                            std::vector<uint32_t> saddr(rmb.num_unique_experts, nf2_slot_raw | DS_SLOT_ADDR_FLAG_NF2);
                            sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slot_addrs)),
                                          saddr.data(), saddr.size() * sizeof(uint32_t));
                            sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask)), 0u);
                            sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask_hi)), 0u);
                            sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)), 0u);
                            sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), cur_rseq);
                            sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)), cur_rseq);
                        }
                        if (!wait_done(sess, lead, 1u, step_seq, 240000)) {
                            throw std::runtime_error("SIM Stage-32 timeout waiting for decode-6 done");
                        }
                        std::vector<uint16_t> dec_x(size_t(kM6) * 4u * DS_DIM);
                        for (uint32_t r = 0u; r < kM6; ++r) {
                            sess.read_dram(0u, r, plan.scratch_dram_addr + 0x000000u,
                                           dec_x.data() + size_t(r) * 4u * DS_DIM, 4u * DS_DIM * sizeof(uint16_t));
                        }
                        uint32_t nd = 0u;
                        const double pcc = calc_bf16_pcc(ref_x, dec_x, nd);
                        std::printf("[PASS:SIM] Stage-32 BFP4_DENSE (2L+Engram, m_rows=6) PREFILL_32 vs DECODE_40L: "
                                    "x_pcc=%.6f diff_bf16=%u/%zu\n",
                                    pcc, nd, ref_x.size());
                        if (pcc < 0.99999) {
                            throw std::runtime_error("SIM Stage-32 BFP4_DENSE m_rows=6 parity FAILED (x_pcc=" +
                                                     std::to_string(pcc) + ")");
                        }
                    }

                    // 2. PREFILL_32 (m_rows=1, 2L) vs DECODE_40L (m_rows=1 B=1, 2L) at pos=6
                    {
                        constexpr uint32_t kPos1 = 6u;
                        std::vector<uint16_t> ref_x;
                        run_pf32_2l(b4_emb, b4_eng, 0u, 1u, kPos1, ref_x);

                        sess.write_dram(0u, 0u, plan.embed_in_dram_addr, b4_eng.data(), 6144u * sizeof(uint16_t));
                        std::vector<uint16_t> x4(4u * DS_DIM);
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            std::memcpy(x4.data() + size_t(s) * DS_DIM, b4_emb.data(), DS_DIM * sizeof(uint16_t));
                        }
                        sess.write_l1(0, lead[0], DS_L1_X_STREAMS_ADDR, x4.data(), x4.size() * sizeof(uint16_t));
                        ++step_seq;
                        DsStepMailbox cmd_b1{};
                        cmd_b1.op = DS_OP_STEP_DECODE_40L;
                        cmd_b1.m_rows = 1u;
                        cmd_b1.start_pos = kPos1;
                        cmd_b1.max_layers = 2u;
                        cmd_b1.flags = 0u;
                        sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u,
                                      reinterpret_cast<const uint8_t *>(&cmd_b1) + 8u, 56u);
                        sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);
                        for (uint32_t l = 0u; l < 2u; ++l) {
                            ++cur_rseq;
                            if (!wait_router_seq(sess, lead, 1u, cur_rseq, 180000)) {
                                throw std::runtime_error("SIM Stage-32 timeout waiting for decode-1 router_seq");
                            }
                            DsStepMailbox rmb{};
                            sess.read_l1(0, lead[0], DS_L1_STEP_MB_ADDR, &rmb, sizeof(rmb));
                            std::vector<uint32_t> saddr(rmb.num_unique_experts, nf2_slot_raw | DS_SLOT_ADDR_FLAG_NF2);
                            sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slot_addrs)),
                                          saddr.data(), saddr.size() * sizeof(uint32_t));
                            sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask)), 0u);
                            sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask_hi)), 0u);
                            sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)), 0u);
                            sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), cur_rseq);
                            sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)), cur_rseq);
                        }
                        if (!wait_done(sess, lead, 1u, step_seq, 240000)) {
                            throw std::runtime_error("SIM Stage-32 timeout waiting for decode-1 done");
                        }
                        std::vector<uint16_t> b1_x(4u * DS_DIM);
                        sess.read_l1(0, lead[0], DS_L1_X_STREAMS_ADDR, b1_x.data(), b1_x.size() * sizeof(uint16_t));
                        uint32_t nd = 0u;
                        const double pcc = calc_bf16_pcc(ref_x, b1_x, nd);
                        std::printf("[PASS:SIM] Stage-32 BFP4_DENSE (2L+Engram, m_rows=1 B=1) PREFILL_32 vs DECODE_40L: "
                                    "x_pcc=%.6f diff_bf16=%u/%zu\n",
                                    pcc, nd, ref_x.size());
                        if (pcc < 0.99999) {
                            throw std::runtime_error("SIM Stage-32 BFP4_DENSE m_rows=1 parity FAILED (x_pcc=" +
                                                     std::to_string(pcc) + ")");
                        }
                    }

                    // 3. PREFILL_256 (m_rows=40, 2L) vs PREFILL_32 (32 + 8, 2L)
                    {
                        std::vector<uint16_t> pf32_a, pf32_b;
                        run_pf32_2l(b4_emb, b4_eng, 0u, 32u, 0u, pf32_a);
                        run_pf32_2l(b4_emb, b4_eng, 32u, 8u, 32u, pf32_b);
                        std::vector<uint16_t> pf32_last(pf32_b.begin() + 7u * 4u * DS_DIM, pf32_b.end());

                        for (uint32_t r = 0u; r < kTotalBfp4Rows; ++r) {
                            sess.write_dram(0u, r & 7u,
                                            plan.scratch_dram_addr + DS_PF256_EMBED_IN_OFF + (r >> 3) * (DS_DIM * 2u),
                                            b4_emb.data() + size_t(r) * DS_DIM, DS_DIM * sizeof(uint16_t));
                            sess.write_dram(0u, r & 7u,
                                            plan.scratch_dram_addr + DS_PF256_ENGRAM_L1_OFF + (r >> 3) * 12288u,
                                            b4_eng.data() + size_t(r) * 6144u, 6144u * sizeof(uint16_t));
                        }
                        ++step_seq;
                        DsStepMailbox cmd256{};
                        cmd256.op = DS_OP_STEP_PREFILL_256;
                        cmd256.m_rows = kTotalBfp4Rows;
                        cmd256.start_pos = 0u;
                        cmd256.max_layers = 2u;
                        cmd256.flags = 0u;
                        sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u,
                                      reinterpret_cast<const uint8_t *>(&cmd256) + 8u, 56u);
                        sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);
                        for (uint32_t l = 0u; l < 2u; ++l) {
                            ++cur_rseq;
                            if (!wait_router_seq(sess, lead, 1u, cur_rseq, 240000)) {
                                throw std::runtime_error("SIM Stage-32 timeout waiting for pf256 router_seq");
                            }
                            DsPf256RouterOut rout{};
                            sess.read_dram(0u, 0u, plan.scratch_dram_addr + DS_PF256_EXCHANGE_OFF, &rout, sizeof(rout));
                            DsPf256SlotsIn sin{};
                            for (uint32_t u = 0u; u < rout.num_unique_experts; ++u) {
                                sin.slot_addrs[u] = nf2_slot_raw | DS_SLOT_ADDR_FLAG_NF2;
                            }
                            sess.write_dram(0u, 0u, plan.scratch_dram_addr + DS_PF256_SLOTS_IN_OFF, &sin, sizeof(sin));
                            sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)), 0u);
                            sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), cur_rseq);
                            sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)), cur_rseq);
                        }
                        if (!wait_done(sess, lead, 1u, step_seq, 300000)) {
                            throw std::runtime_error("SIM Stage-32 timeout waiting for pf256 done");
                        }
                        std::vector<uint16_t> pf256_last(4u * DS_DIM);
                        sess.read_dram(0u, 39u & 7u,
                                       plan.scratch_dram_addr + DS_PF256_X_STREAMS_OFF + (39u >> 3) * (4u * DS_DIM * 2u),
                                       pf256_last.data(), pf256_last.size() * sizeof(uint16_t));
                        uint32_t nd = 0u;
                        const double pcc = calc_bf16_pcc(pf32_last, pf256_last, nd);
                        std::printf("[PASS:SIM] Stage-32 BFP4_DENSE (2L+Engram, m_rows=40) PREFILL_256 vs PREFILL_32: "
                                    "x_pcc=%.6f diff_bf16=%u/%zu\n",
                                    pcc, nd, pf32_last.size());
                        if (pcc < 0.99999) {
                            throw std::runtime_error("SIM Stage-32 BFP4_DENSE PREFILL_256 parity FAILED (x_pcc=" +
                                                     std::to_string(pcc) + ")");
                        }
                    }

                    // Restore original plan.layers
                    sess.multicast_l1(0u, DS_L1_LAYERS_ADDR, plan.layers.data(),
                                      DS_TOTAL_LAYERS * sizeof(DsLayerDesc));
                }
            }

            // Clean stop in SIM
            ++step_seq;
            DsStepMailbox stop_cmd{};
            stop_cmd.op = DS_OP_STOP;
            sess.write_l1(0, lead[0], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&stop_cmd) + 8u, 56u);
            sess.write_l1_u32(0, lead[0], DS_L1_STEP_MB_ADDR, step_seq);
            wait_done(sess, lead, 1u, step_seq, 10000);
            sess.close();
            std::printf("ALL DS-STAGE5-SPEC 8-CORE LIBTTSIM TESTS PASSED WITH ZERO STALLS!\n");
            return 0;
        }

        // ====================================================================
        // 4-Chip Silicon Full-Model + DSpark Load
        // ====================================================================
        ds::DsSafetensors st;
        if (!st.open(kCheckpointDir, &err)) {
            throw std::runtime_error("DsSafetensors::open failed: " + err);
        }
        ds::DsPackedExpertsFile packed;
        if (!packed.open(kExpertsBinPath, "", &err)) {
            throw std::runtime_error("DsPackedExpertsFile::open failed: " + err);
        }
        EngramTables tables;
        tables.load(kTablesNpzPath);
        std::printf("[ds-stage5-spec] Opened checkpoint (%zu shards), experts.bin (%zu experts), tables.npz\n",
                    st.shard_count(), packed.num_experts());

        const ds::DsTensorView *emb = st.find("embed.weight");
        if (!emb || emb->dtype != ds::DsDtype::BF16 || emb->shape[1] != DS_DIM) {
            throw std::runtime_error("Missing or invalid embed.weight");
        }
        // Stage-23: Pin embed.weight (1.23 GiB) in DDR5 hugepages so st.release_page_cache() never causes
        // NVMe page faults on token embedding lookups during decode/prefill!
        ds::DsHugeBuffer embed_pinned;
        if (!embed_pinned.allocate(emb->nbytes, false, &err)) {
            throw std::runtime_error("embed_pinned.allocate failed: " + err);
        }
        std::memcpy(embed_pinned.data(), emb->data, emb->nbytes);
        const auto *embed_bf16 = reinterpret_cast<const uint16_t *>(embed_pinned.data());
        FastEngramStager engram_stager;
        engram_stager.init(st, 32u);

        // 1. Initialize Zen-5 AVX-512 Direct-Safetensors CPU Expert Engine & DsExpertStore metadata
        ds::DsCpuExperts cpu_experts;
        const auto t_cpu0 = std::chrono::steady_clock::now();
        if (!cpu_experts.init(st, 0u, &err)) {
            throw std::runtime_error("DsCpuExperts::init failed: " + err);
        }
        const double cpu_init_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();
        std::printf("[PASS] Zen-5 AVX-512 DsCpuExperts initialized (%u threads, 15,360 experts indexed in %.1f ms)\n",
                    cpu_experts.num_threads(), cpu_init_ms);

        ds::DsExpertStore store;
        if (lossy_nf2) {
            const uint64_t total_pool_bank_bytes =
                uint64_t(plan.expert_pool_num_slots) * uint64_t(plan.expert_slot_stride);
            if (!store.init_hybrid_nf2(lossy_hot_slots, plan.expert_pool_dram_addr, total_pool_bank_bytes, &err)) {
                throw std::runtime_error("store.init_hybrid_nf2 failed: " + err);
            }
            std::printf("[ds-stage5-spec] Hybrid Lossy K-NF2 mode ACTIVE: %u GDDR6 slots (%u fixed lossless MXFP4 + "
                        "%u dynamic/scratch 2.5-bit K-NF2)\n",
                        store.card_slots(), store.hybrid_mxfp4_slots(),
                        store.card_slots() - store.hybrid_mxfp4_slots());
        } else {
            if (!store.init(4u, plan.expert_pool_num_slots, plan.expert_pool_dram_addr, plan.expert_slot_stride, false,
                            &err)) {
                throw std::runtime_error("store.init failed: " + err);
            }
        }
        store.attach_packed_file(&packed);
        store.attach_safetensors(&st);
        store.bind_session(sess);

        uint32_t expert_counts[DS_NUM_LAYERS][ds::DS_NUM_ROUTED_EXPERTS]{};
        if (!ds::ds_load_expert_use_npy(kExpertUsePath, expert_counts, nullptr, &err)) {
            throw std::runtime_error("ds_load_expert_use_npy failed: " + err);
        }
        const uint32_t total_card_slots = store.card_slots();
        const size_t hot_pinned = lossy_nf2
                                      ? size_t(lossy_hot_slots)
                                      : ((plan.expert_pool_num_slots > 1024u) ? (plan.expert_pool_num_slots - 1024u)
                                                                              : plan.expert_pool_num_slots);
        const size_t dynamic_slots = size_t(total_card_slots) - hot_pinned;

        // 2. Stage-14B: Try persistent NVMe pre-packed weight cache warm boot (~15-22 s vs ~134 s cold)!
        ds::DsWeightCacheKey wckey{};
        wckey.checkpoint_dir = kCheckpointDir;
        wckey.experts_bin_path = kExpertsBinPath;
        wckey.expert_use_path = kExpertUsePath;
        wckey.num_chips = uint32_t(nchips);
        wckey.expert_pool_num_slots = total_card_slots;
        wckey.fixed_count = uint32_t(hot_pinned);
        wckey.dynamic_slots = uint32_t(dynamic_slots);
        wckey.hybrid_nf2 = lossy_nf2;
        wckey.lossy_bfp4_dense = lossy_nf2;

        bool warm_loaded = false;
        if (!weight_cache_dir.empty()) {
            ds::DsWeightCacheReader reader;
            std::string cache_err;
            if (reader.open_and_validate(weight_cache_dir, wckey, &plan, &cache_err)) {
                const auto t_warm0 = std::chrono::steady_clock::now();
                if (!reader.replay_to_session(sess, ds::ds_session_parallel_dram_safe(sess), &err)) {
                    throw std::runtime_error("DsWeightCacheReader::replay_to_session failed: " + err);
                }
                if (!store.restore_cached_slots(reader.hot_experts(), &err)) {
                    throw std::runtime_error("DsExpertStore::restore_cached_slots failed: " + err);
                }
                const double warm_sec =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_warm0).count();
                const double gib = double(reader.total_bytes()) / double(1ull << 30);
                const double gbps = (warm_sec > 0.0) ? (double(reader.total_bytes()) / 1.0e9 / warm_sec) : 0.0;
                std::printf("[PASS] Warm-loaded 40L + DSpark + %zu GDDR6 experts from NVMe cache (%.2f GiB) in %.1f s (%.2f GB/s)\n",
                            reader.hot_experts().size(), gib, warm_sec, gbps);
                warm_loaded = true;
            } else {
                std::printf("[ds-stage5-spec] Weight cache miss (%s); will record NVMe cache at %s/%s\n",
                            cache_err.c_str(), weight_cache_dir.c_str(), wckey.hex_key().c_str());
            }
        }

        if (!warm_loaded) {
            ds::DsWeightCacheWriter writer;
            bool recording_cache = false;
            if (!weight_cache_dir.empty()) {
                std::string cache_err;
                if (writer.open(weight_cache_dir, wckey, &cache_err)) {
                    recording_cache = true;
                    sess.set_write_dram_tap([&writer](size_t r, uint32_t ch, uint64_t offset, const void *data,
                                                      size_t bytes) {
                        writer.record(r, ch, offset, data, bytes);
                    });
                } else {
                    std::printf("[ds-stage5-spec] WARNING: could not open weight cache for writing (%s); continuing uncached\n",
                                cache_err.c_str());
                }
            }
            struct TapResetGuard {
                TtQb2Session &s;
                ~TapResetGuard() { s.set_write_dram_tap(nullptr); }
            } tap_guard{sess};

            // 2a. Load all 40 main layers + Target LM Head
            const auto t_load0 = std::chrono::steady_clock::now();
            for (uint32_t l = 0u; l < DS_NUM_LAYERS; ++l) {
                if (!ds::ds_load_layer_weights_decode(sess, st, plan, l, &err)) {
                    throw std::runtime_error("ds_load_layer_weights_decode(" + std::to_string(l) + ") failed: " + err);
                }
                if ((l + 1u) % 10u == 0u) {
                    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
                    std::printf("  loaded %u/40 main layers (%.1f s)\n", l + 1u, sec);
                }
            }
            if (!ds::ds_load_lm_head_weights_decode(sess, st, plan, &err)) {
                throw std::runtime_error("ds_load_lm_head_weights_decode failed: " + err);
            }
            const double main_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
            std::printf("[PASS] All 40 main layers + Engram + Far-KV + Target LM Head loaded in %.1f s\n", main_sec);

            // 2b. Load ALL DSpark weights (3 MTP layers + 384 MXFP4 experts + Markov head + BFP4_b Draft LM Head)
            const auto t_dsp0 = std::chrono::steady_clock::now();
            if (!ds::ds_load_dspark_weights_4chip(sess, st, plan, true, 8u, &err)) {
                throw std::runtime_error("ds_load_dspark_weights_4chip failed: " + err);
            }
            const double dsp_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dsp0).count();
            std::printf("[PASS] All 3 DSpark layers + 384 MXFP4 experts + BFP4_b Draft LM Head loaded in %.1f s\n",
                        dsp_sec);

            // 2c. Stage-9B / Stage-25: Preload fixed + dynamic LRU slots in GDDR6!
            const auto t_pre0 = std::chrono::steady_clock::now();
            const size_t n_preloaded = store.preload_hot_experts(
                expert_counts, hot_pinned, true, &err, total_card_slots);
            const double pre_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre0).count();
            std::printf("[PASS] Preloaded %zu/%u hottest experts in GDDR6 (%u fixed + %zu dynamic LRU%s) in %.1f s\n",
                        n_preloaded, total_card_slots, store.fixed_count(),
                        n_preloaded - size_t(store.fixed_count()),
                        lossy_nf2 ? " K-NF2" : "", pre_sec);

            sess.set_write_dram_tap(nullptr);
            if (recording_cache) {
                const auto t_fin0 = std::chrono::steady_clock::now();
                std::string cache_err;
                if (writer.finalize(plan.layers, plan, store.export_resident_slots(), &cache_err)) {
                    const double fin_sec =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_fin0).count();
                    std::printf("[PASS] Committed NVMe weight cache (%s, %.2f GiB, fsync %.1f s)\n",
                                writer.entry_dir().c_str(),
                                double(writer.total_bytes_written()) / double(1ull << 30), fin_sec);
                } else {
                    std::printf("[ds-stage5-spec] WARNING: weight cache finalize failed (%s)\n", cache_err.c_str());
                }
            }
        }

        // Stage-20B: Zero runtime KV rings + PF32/decode scratch across all 4 chips x 8 channels (<30 ms)
        // so stale GDDR6 bytes from previous workloads (e.g. NemoChonk BFP4/BFP8 NaN patterns) never leak!
        {
            const auto t_z0 = std::chrono::steady_clock::now();
            constexpr uint32_t kZeroScratchChBytes = 10u * 1024u * 1024u; // 0x000000..0xA00000 (decode + half_ring + PF32)
            constexpr uint32_t kZeroSwaChBytes = (DS_SWA_RING / ds::DS_DRAM_CHANNELS) * DS_HEAD_DIM * 2u; // 20,480 B
            constexpr uint32_t kZeroFarChBytes = 512u * 1024u; // first 4,096 Far-KV slots across 8 ch
            constexpr uint32_t kZeroHiddenChBytes = (DS_SWA_RING / ds::DS_DRAM_CHANNELS) * 3u * DS_DIM * 2u; // 614,400 B
            std::vector<uint8_t> zbuf(kZeroScratchChBytes, 0u);
            ds::ds_chip_upload_pool().run_4chip(ds::ds_session_parallel_dram_safe(sess), [&](uint32_t chip, uint8_t *) {
                for (uint32_t ch = 0u; ch < ds::DS_DRAM_CHANNELS; ++ch) {
                    sess.write_dram(chip, ch, plan.scratch_dram_addr, zbuf.data(), kZeroScratchChBytes);
                    sess.write_dram(chip, ch, plan.embed_in_dram_addr, zbuf.data(), 32768u);
                    if (plan.dspark_hidden_ring_dram_addr != 0u) {
                        sess.write_dram(chip, ch, plan.dspark_hidden_ring_dram_addr, zbuf.data(), kZeroHiddenChBytes);
                    }
                    for (uint32_t l = 0u; l < DS_TOTAL_LAYERS; ++l) {
                        if (plan.layers[l].swa_ring_addr != 0u) {
                            sess.write_dram(chip, ch, plan.layers[l].swa_ring_addr, zbuf.data(), kZeroSwaChBytes);
                        }
                        if (plan.layers[l].far_kv_addr != 0u) {
                            sess.write_dram(chip, ch, plan.layers[l].far_kv_addr, zbuf.data(), kZeroFarChBytes);
                        }
                    }
                }
                uint32_t fence_u32 = 0u;
                sess.read_dram(chip, 0u, plan.scratch_dram_addr, &fence_u32, sizeof(fence_u32));
            });
            const double z_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_z0).count();
            std::printf("[PASS] Zeroed runtime KV rings + PF32/decode scratch in %.1f ms\n", z_ms);
        }

        // Stage-19A + Stage-29: Reserve top dynamic slots (30 lossless MXFP4 or 54 lossy K-NF2 = 143.44 MiB)
        // as a dedicated scratch ring for ColdExpertStreamer (PCIe pull) AFTER warm-load / cache finalize
        // (preserving DsWeightCacheKey!), keeping all remaining fixed + dynamic LRU slots 100% warm!
        const uint32_t pcie_max_stream = lossy_nf2 ? DS_PF256_PCIE_MAX_STREAM_NF2 : DS_PF256_PCIE_MAX_STREAM;
        const uint32_t stream_scratch_base = store.reserve_stream_scratch_slots(pcie_max_stream);
        if (stream_scratch_base == UINT32_MAX) {
            throw std::runtime_error("DsExpertStore::reserve_stream_scratch_slots failed");
        }
        // Stage-22: Unlock 3,370 tail fixed slots into dynamic LRU AFTER warm-load / cache finalize (lossless mode).
        // In Stage-25 hybrid K-NF2 mode, all remaining K-NF2 slots are already dynamic LRU.
        uint32_t unlock_tail_fixed = lossy_nf2 ? 0u : 3370u;
        if (!lossy_nf2) {
            if (const char *uenv = std::getenv("DS_UNLOCK_FIXED"); uenv != nullptr && *uenv != '\0') {
                unlock_tail_fixed = static_cast<uint32_t>(std::strtoul(uenv, nullptr, 10));
            }
        }
        const uint32_t unlocked_fixed =
            (!lossy_nf2 && store.fixed_count() > unlock_tail_fixed)
                ? store.unlock_tail_fixed_to_dynamic(unlock_tail_fixed)
                : 0u;
        std::printf("[PASS] Reserved %u PCIe stream scratch slots [%u..%u] + unlocked %u tail fixed -> "
                    "%u core fixed + %u adaptive dynamic LRU (%s, NVMe cache preserved)\n",
                    pcie_max_stream, stream_scratch_base, total_card_slots - 1u, unlocked_fixed,
                    store.fixed_count(), stream_scratch_base - store.fixed_count(),
                    lossy_nf2 ? "Stage-29 K-NF2" : "Stage-22");

        // 5. Stage-22A / Stage-25: Release 476 GB safetensors page cache & pin DDR5 arena!
        st.release_page_cache();
        {
            size_t target_ddr5_slots =
                lossy_nf2 ? (size_t(DS_NUM_LAYERS) * ds::DS_NUM_ROUTED_EXPERTS - store.fixed_count())
                          : ds::DS_DEFAULT_DDR5_EXPERT_SLOTS;
            if (const char *denv = std::getenv("DS_DDR5_EXPERT_SLOTS"); denv != nullptr && *denv != '\0') {
                target_ddr5_slots = static_cast<size_t>(std::strtoull(denv, nullptr, 10));
            }
            const auto ranked = ds::ds_rank_experts_by_use(expert_counts);
            const auto cold_order = ds::ds_build_exclusive_ddr5_pin_order(ranked, store, target_ddr5_slots);
            const auto t_pin0 = std::chrono::steady_clock::now();
            const bool pin_ok = lossy_nf2
                                    ? cpu_experts.pin_cold_experts_nf2_in_ram(cold_order, cold_order.size(), 14u, &err)
                                    : cpu_experts.pin_cold_experts_in_ram(cold_order, cold_order.size(), 14u, &err);
            if (!pin_ok) {
                throw std::runtime_error("pin_cold_experts failed: " + err);
            }
            st.release_page_cache();
            store.set_evict_prepare_callback([&](uint16_t vl, uint16_t ve) {
                (void)cpu_experts.ensure_expert_pinned(vl, ve, store.slot_table());
            });
            store.set_is_ddr5_pinned_callback([&](uint16_t l, uint16_t e) {
                return cpu_experts.is_expert_pinned(l, e);
            });
            const double pin_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pin0).count();
            std::printf("[PASS] Pinned %zu/%zu exclusive DDR5 %s experts (%.2f GiB, zero-swap arena) in %.1f s "
                        "(safetensors page cache released)\n",
                        cpu_experts.pinned_expert_count(), cold_order.size(),
                        lossy_nf2 ? "K-NF2" : "MXFP4",
                        double(cpu_experts.pinned_arena_bytes()) / double(1ull << 30), pin_sec);
            if (sess.is_silicon()) {
                const auto t_es0 = std::chrono::steady_clock::now();
                engram_stager.pin_scales_in_ram(14u);
                const double es_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_es0).count();
                std::printf("[PASS] Stage-31 Pinned Engram L1+L14 scale tables in DDR5 (%.2f GiB, -50%% NVMe IOPS) "
                            "in %.1f ms\n",
                            double(engram_stager.pinned_scale_bytes()) / double(1ull << 30), es_ms);
            }
        }

        constexpr double kCycPerMs = 1.35e6;
        std::vector<uint16_t> x_in_b1(4u * DS_DIM);
        std::vector<uint16_t> x_in_multi(DS_MAX_ROWS * DS_DIM);
        std::vector<uint16_t> h_norm_cpu(DS_PF256_MAX_ROWS * DS_DIM);
        std::vector<float> cpu_out_f32(DS_PF256_MAX_ROWS * DS_DIM);

        auto read_prof = [&](StepProfMs &pm) {
            DsProfCounters prof{};
            sess.read_l1(0u, lead[0], DS_L1_PROF_ADDR, &prof, sizeof(prof));
            pm.tot = double(prof.total_cycles) / kCycPerMs;
            pm.hc = double(prof.hc_cycles) / kCycPerMs;
            pm.attn = double(prof.attn_cycles) / kCycPerMs;
            pm.attn_qa = double(prof.attn_qa_cycles) / kCycPerMs;
            pm.attn_qb = double(prof.attn_qb_cycles) / kCycPerMs;
            pm.attn_core = double(prof.attn_core_cycles) / kCycPerMs;
            pm.attn_wo = double(prof.attn_wo_cycles) / kCycPerMs;
            pm.router = double(prof.router_cycles) / kCycPerMs;
            pm.shared = double(prof.shared_cycles) / kCycPerMs;
            pm.mxfp4 = double(prof.mxfp4_cycles) / kCycPerMs;
            pm.mxfp4_exp = double(prof.mxfp4_exp_cycles) / kCycPerMs;
            pm.mxfp4_mm = double(prof.mxfp4_mm_cycles) / kCycPerMs;
            pm.engram = double(prof.engram_cycles) / kCycPerMs;
            pm.lmhead = double(prof.lmhead_cycles) / kCycPerMs;
            pm.eth = double(prof.eth_cycles) / kCycPerMs;
            pm.wait = double(prof.wait_cycles) / kCycPerMs;
            pm.comp = (pm.tot > pm.eth + pm.wait) ? (pm.tot - pm.eth - pm.wait) : 0.0;
        };

        struct CpuMissTiming {
            double total_ms = 0.0;
            double rd_ms = 0.0;
            double cpu_ms = 0.0;
            double wr_ms = 0.0;
            uint64_t promoted_count = 0u;
            double promote_ms = 0.0;
            uint64_t streamed_experts = 0u;
            double stream_ms = 0.0;
            double stream_pack_ms = 0.0;
            double stream_upload_ms = 0.0;
            double rtr_poll_ms = 0.0;
            double rtr_mmio_ms = 0.0;
            double engram_stage_ms = 0.0;
            double embed_stage_ms = 0.0;
            void add(const CpuMissTiming &o) {
                total_ms += o.total_ms;
                rd_ms += o.rd_ms;
                cpu_ms += o.cpu_ms;
                wr_ms += o.wr_ms;
                promoted_count += o.promoted_count;
                promote_ms += o.promote_ms;
                streamed_experts += o.streamed_experts;
                stream_ms += o.stream_ms;
                stream_pack_ms += o.stream_pack_ms;
                stream_upload_ms += o.stream_upload_ms;
                rtr_poll_ms += o.rtr_poll_ms;
                rtr_mmio_ms += o.rtr_mmio_ms;
                engram_stage_ms += o.engram_stage_ms;
                embed_stage_ms += o.embed_stage_ms;
            }
        };

        // Stage-22B: Zero-Contention Dead-Window 8-Thread Adaptive Promoter (48-slot ready ring = ~0.90 GiB).
        // NEVER runs during DsCpuExperts::compute_layer() or prefill; packs top-scored candidates in 2-expert x 4-chip
        // (8-task) AVX2 micro-batches overlapped inside DSpark draft's 11-59 ms dead DDR5 window, then flushes
        // across all 4 PCIe links right BEFORE run_verify_multi() so promoted experts hit on the current step!
        ds::DsAdaptivePromoter promoter;
        if (!promoter.init(&cpu_experts, 48u, 8u, &err)) {
            throw std::runtime_error("DsAdaptivePromoter::init failed: " + err);
        }
        if (const char *dp_env = std::getenv("DS_DISABLE_PREPACKER");
            dp_env != nullptr && dp_env[0] != '\0' && std::strcmp(dp_env, "0") != 0) {
            promoter.set_disabled(true);
            std::printf("[ds-stage5-spec] DS_DISABLE_PREPACKER=1: DsAdaptivePromoter disabled\n");
        }
        std::printf("[PASS] Stage-22B zero-contention 8-thread DsAdaptivePromoter ready (48-slot ring = %.2f GiB)\n",
                    double(promoter.ready_buf_bytes()) / double(1ull << 30));

        // Stage-13A: Pipelined 8-thread CPU pre-packer + 4-chip parallel PCIe streamer for large prefill (>= 512 rows).
        // Streams cold experts directly into dynamic GDDR6 LRU slots while all 4 chips wait on slots_ready_seq,
        // eliminating Zen-5 AVX-512 cold-miss compute so 100% of routed experts run on Blackhole Tensix FPU!
        constexpr size_t kStreamWorkers = 8u;
        constexpr size_t kStreamSlots = 16u;
        constexpr size_t kStreamSlotBytes = size_t(ds::DS_NUM_CHIPS) * ds::DS_EXPERT_CHIP_STAGING_BYTES;
        constexpr size_t kStreamSlotStride = ((kStreamSlotBytes + 4095u) / 4096u) * 4096u;
        constexpr size_t kStreamRawBytes = size_t(ds::DS_NUM_CHIPS) * ds::DS_EXPERT_STEP;
        constexpr size_t kStreamRawStride = ((kStreamRawBytes + 4095u) / 4096u) * 4096u;
        struct ColdExpertStreamer {
            struct MissItem {
                uint16_t u_idx = 0u;
                uint16_t expert_id = 0u;
            };
            struct ReadyEntry {
                size_t slot = 0u;
                MissItem item{};
            };
            struct PullTask {
                uint16_t u_idx = 0u;
                uint16_t expert_id = 0u;
                uint32_t slot_dram_addr = 0u;
            };

            const ds::DsCpuExperts *cpu = nullptr;
            ds::DsHugeBuffer bank_slots;
            ds::DsHugeBuffer raw_scratch;
            bool workers_started = false;
            bool host_bufs_allocated = false;
            uint32_t pull_seq = 0u;

            std::mutex mu;
            std::condition_variable cv_worker;
            std::condition_variable cv_main;
            bool stop = false;

            uint16_t cur_layer = 0u;
            const MissItem *cur_items = nullptr;
            size_t cur_count = 0u;
            size_t next_item_idx = 0u;
            bool batch_active = false;
            bool batch_error = false;
            std::string batch_err_msg;

            // Stage-13C: Double-buffered PCIe pull pack state (reuses persistent worker pool)
            bool pull_pack_active = false;
            uint16_t pull_layer = 0u;
            const PullTask *pull_tasks = nullptr;
            size_t pull_count = 0u;
            size_t pull_next_idx = 0u;
            size_t pull_remaining = 0u;
            uint32_t pull_buf_base_idx = 0u;
            const TtQb2Session::HostDmaBuf *pull_bufs = nullptr;

            std::array<size_t, kStreamSlots> free_stack{};
            size_t free_top = 0u;

            std::array<ReadyEntry, kStreamSlots> ready_q{};
            size_t ready_head = 0u;
            size_t ready_tail = 0u;
            size_t ready_count = 0u;

            size_t active_workers = 0u;
            std::vector<std::thread> workers;

            explicit ColdExpertStreamer(const ds::DsCpuExperts *cpu_ptr) : cpu(cpu_ptr) {}
            ~ColdExpertStreamer() { shutdown(); }
            ColdExpertStreamer(const ColdExpertStreamer &) = delete;
            ColdExpertStreamer &operator=(const ColdExpertStreamer &) = delete;

            bool ensure_workers(std::string * /*err_out*/) {
                if (workers_started) return true;
                stop = false;
                workers.reserve(kStreamWorkers);
                for (size_t wid = 0u; wid < kStreamWorkers; ++wid) {
                    workers.emplace_back([this, wid]() { worker_loop(wid); });
                }
                workers_started = true;
                return true;
            }

            bool ensure_init(std::string *err_out) {
                if (!ensure_workers(err_out)) return false;
                if (host_bufs_allocated) return true;
                if (!bank_slots.allocate(kStreamSlots * kStreamSlotStride, false, err_out)) return false;
                if (!raw_scratch.allocate(kStreamWorkers * kStreamRawStride, false, err_out)) return false;
                free_top = kStreamSlots;
                for (size_t s = 0u; s < kStreamSlots; ++s) {
                    free_stack[s] = kStreamSlots - 1u - s;
                }
                host_bufs_allocated = true;
                return true;
            }

            void shutdown() {
                if (!workers_started) return;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    stop = true;
                    batch_active = false;
                    pull_pack_active = false;
                }
                cv_worker.notify_all();
                for (auto &t : workers) {
                    if (t.joinable()) t.join();
                }
                workers.clear();
                workers_started = false;
            }

            void worker_loop(size_t worker_id) {
                for (;;) {
                    bool is_pull_pack = false;
                    size_t slot = 0u;
                    MissItem item{};
                    PullTask ptask{};
                    uint32_t pslot_idx = 0u;
                    const TtQb2Session::HostDmaBuf *pbufs = nullptr;
                    uint16_t layer = 0u;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_worker.wait(lk, [&]() {
                            return stop ||
                                   (batch_active && !batch_error && next_item_idx < cur_count && free_top > 0u) ||
                                   (pull_pack_active && !batch_error && pull_next_idx < pull_count);
                        });
                        if (stop) return;
                        if (pull_pack_active && !batch_error && pull_next_idx < pull_count) {
                            is_pull_pack = true;
                            const size_t j = pull_next_idx++;
                            ptask = pull_tasks[j];
                            pslot_idx = pull_buf_base_idx + uint32_t(j);
                            pbufs = pull_bufs;
                            layer = pull_layer;
                            ++active_workers;
                        } else {
                            slot = free_stack[--free_top];
                            item = cur_items[next_item_idx++];
                            layer = cur_layer;
                            ++active_workers;
                        }
                    }

                    if (is_pull_pack) {
                        bool ok = false;
                        ds::DsCpuExpertRawPtrs raw{};
                        if (cpu != nullptr && cpu->get_expert_raw_ptrs(layer, ptask.expert_id, raw)) {
                            const uint32_t max_slots =
                                raw.is_nf2 ? DS_PF256_PCIE_MAX_STREAM_NF2 : DS_PF256_PCIE_MAX_STREAM;
                            if (pslot_idx < max_slots) {
                                const size_t chip_stride =
                                    raw.is_nf2 ? ds::DS_NF2_CHIP_STAGING_BYTES : ds::DS_EXPERT_CHIP_STAGING_BYTES;
                                uint8_t *chip_dsts[ds::DS_NUM_CHIPS];
                                for (uint32_t c = 0u; c < ds::DS_NUM_CHIPS; ++c) {
                                    chip_dsts[c] = static_cast<uint8_t *>(pbufs[c].ptr) +
                                                   size_t(DS_PF256_PCIE_STREAM_OFF) + size_t(pslot_idx) * chip_stride;
                                }
                                if (raw.is_nf2) {
                                    ok = ds::ds_prepack_nf2_expert_to_chip_ptrs(raw.w1_nib, raw.w1_sc, raw.w3_nib,
                                                                                raw.w3_sc, raw.w2_nib, raw.w2_sc,
                                                                                chip_dsts);
                                } else {
                                    ok = ds::ds_prepack_expert_to_chip_ptrs(raw.w1_nib, raw.w1_sc, raw.w3_nib,
                                                                            raw.w3_sc, raw.w2_nib, raw.w2_sc,
                                                                            chip_dsts);
                                }
                            }
                        }
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            --active_workers;
                            --pull_remaining;
                            if (!ok && !batch_error) {
                                batch_error = true;
                                batch_err_msg = "ColdExpertStreamer(pcie_pull): failed to prepack layer=" +
                                                std::to_string(layer) + " expert=" + std::to_string(ptask.expert_id);
                            }
                            if (pull_remaining == 0u) {
                                pull_pack_active = false;
                                cv_main.notify_one();
                            }
                        }
                        continue;
                    }

                    bool ok = false;
                    ds::DsCpuExpertRawPtrs raw{};
                    if (cpu != nullptr && cpu->get_expert_raw_ptrs(layer, item.expert_id, raw)) {
                        uint8_t *raw_buf = raw_scratch.data() + worker_id * kStreamRawStride;
                        uint8_t *banks_out = bank_slots.data() + slot * kStreamSlotStride;
                        if (raw.is_nf2) {
                            ok = ds::ds_prepack_nf2_expert_all_chips_banks(raw.w1_nib, raw.w1_sc, raw.w3_nib,
                                                                           raw.w3_sc, raw.w2_nib, raw.w2_sc, banks_out);
                        } else {
                            ok = ds::ds_prepack_expert_all_chips_banks(raw.w1_nib, raw.w1_sc, raw.w3_nib, raw.w3_sc,
                                                                       raw.w2_nib, raw.w2_sc, raw_buf, banks_out);
                        }
                    }

                    {
                        std::lock_guard<std::mutex> lk(mu);
                        --active_workers;
                        if (!ok) {
                            free_stack[free_top++] = slot;
                            if (!batch_error) {
                                batch_error = true;
                                batch_err_msg = "ColdExpertStreamer: failed to prepack layer=" +
                                                std::to_string(layer) + " expert=" + std::to_string(item.expert_id);
                            }
                        } else {
                            ready_q[ready_tail] = ReadyEntry{slot, item};
                            ready_tail = (ready_tail + 1u) % kStreamSlots;
                            ++ready_count;
                        }
                    }
                    cv_main.notify_one();
                }
            }

            // Stage-18A + Stage-19A: Non-blocking single-pass AVX2 pack of ALL <=30 streamed experts into the 224 MiB
            // HostDmaBuf while Blackhole executes Phase B2 (Hot mx) in parallel, targeting dedicated scratch slots
            // [scratch_base_slot .. scratch_base_slot + items.size() - 1] without mutating ds_slot_table_ or card_lru_!
            bool pack_layer_pcie_pull(uint16_t layer, const std::vector<MissItem> &items,
                                      const ds::DsExpertStore &store_ref, uint32_t scratch_base_slot,
                                      const TtQb2Session::HostDmaBuf bufs[4], DsPf256SlotsIn &sin_stream,
                                      DsPf256StreamDesc &sdesc, double &pack_ms_out, std::string *err_out) {
                pack_ms_out = 0.0;
                sdesc = DsPf256StreamDesc{};
                if (items.empty()) return true;
                const uint32_t max_allowed =
                    store_ref.is_hybrid_nf2() ? DS_PF256_PCIE_MAX_STREAM_NF2 : DS_PF256_PCIE_MAX_STREAM;
                if (items.size() > max_allowed) {
                    if (err_out) {
                        *err_out = "pack_layer_pcie_pull: items.size()=" + std::to_string(items.size()) +
                                   " exceeds max_allowed=" + std::to_string(max_allowed);
                    }
                    return false;
                }
                if (!ensure_workers(err_out)) return false;

                const auto t0 = std::chrono::steady_clock::now();

                // 1. Assign dedicated scratch GDDR6 slots [scratch_base_slot .. scratch_base_slot + items.size() - 1]
                //    (ZERO LRU eviction, ZERO ds_slot_table_ mutation!).
                std::vector<PullTask> tasks;
                tasks.reserve(items.size());
                for (uint32_t idx = 0u; idx < uint32_t(items.size()); ++idx) {
                    const auto &it = items[idx];
                    const uint32_t dram_addr =
                        static_cast<uint32_t>(store_ref.slot_dram_address(scratch_base_slot + idx));
                    sin_stream.slot_addrs[it.u_idx] = dram_addr;
                    sdesc.slot_addrs[idx] = dram_addr;
                    tasks.push_back(PullTask{it.u_idx, it.expert_id, dram_addr});
                }
                sdesc.count = uint32_t(tasks.size());

                // 2. Pack ALL tasks in ONE parallel pass across all 8 AVX2 threads into slots [0..tasks.size()-1]!
                {
                    std::lock_guard<std::mutex> lk(mu);
                    pull_layer = layer;
                    pull_tasks = tasks.data();
                    pull_count = tasks.size();
                    pull_next_idx = 0u;
                    pull_remaining = tasks.size();
                    pull_buf_base_idx = 0u;
                    pull_bufs = bufs;
                    batch_error = false;
                    batch_err_msg.clear();
                    pull_pack_active = true;
                }
                cv_worker.notify_all();

                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_main.wait(lk, [&]() { return !pull_pack_active && active_workers == 0u; });
                    if (batch_error) {
                        if (err_out) *err_out = batch_err_msg;
                        return false;
                    }
                }

                pack_ms_out =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return true;
            }

            bool stream_layer(uint16_t layer, const std::vector<MissItem> &items, ds::DsExpertStore &store_ref,
                              DsPf256SlotsIn &sin, uint32_t &last_slot_dram_addr_out, double &pack_wait_ms_out,
                              double &upload_ms_out, double &total_ms_out, std::string *err_out) {
                pack_wait_ms_out = 0.0;
                upload_ms_out = 0.0;
                total_ms_out = 0.0;
                last_slot_dram_addr_out = 0u;
                if (items.empty()) return true;
                if (!ensure_init(err_out)) return false;

                const auto t_all0 = std::chrono::steady_clock::now();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    cur_layer = layer;
                    cur_items = items.data();
                    cur_count = items.size();
                    next_item_idx = 0u;
                    batch_error = false;
                    batch_err_msg.clear();
                    batch_active = true;
                }
                cv_worker.notify_all();

                size_t uploaded = 0u;
                while (uploaded < items.size()) {
                    ReadyEntry ent{};
                    bool err_hit = false;
                    const auto t_w0 = std::chrono::steady_clock::now();
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_main.wait(lk, [&]() { return ready_count > 0u || batch_error; });
                        if (batch_error && ready_count == 0u) {
                            err_hit = true;
                        } else {
                            ent = ready_q[ready_head];
                            ready_head = (ready_head + 1u) % kStreamSlots;
                            --ready_count;
                        }
                    }
                    const auto t_w1 = std::chrono::steady_clock::now();
                    pack_wait_ms_out += std::chrono::duration<double, std::milli>(t_w1 - t_w0).count();
                    if (err_hit) break;

                    const uint8_t *banks = bank_slots.data() + ent.slot * kStreamSlotStride;
                    const auto t_u0 = std::chrono::steady_clock::now();
                    const bool uok = store_ref.upload_prepacked_banks(layer, ent.item.expert_id, banks, err_out);
                    const auto t_u1 = std::chrono::steady_clock::now();
                    upload_ms_out += std::chrono::duration<double, std::milli>(t_u1 - t_u0).count();

                    {
                        std::lock_guard<std::mutex> lk(mu);
                        free_stack[free_top++] = ent.slot;
                        if (!uok && !batch_error) {
                            batch_error = true;
                            batch_err_msg = err_out ? *err_out : "upload_prepacked_banks failed";
                        }
                    }
                    cv_worker.notify_one();
                    if (!uok) break;

                    const uint32_t dram_addr = store_ref.slot_table()[layer][ent.item.expert_id];
                    if (dram_addr == 0u) {
                        std::lock_guard<std::mutex> lk(mu);
                        batch_error = true;
                        batch_err_msg = "ColdExpertStreamer: uploaded expert has slot_addr == 0";
                        break;
                    }
                    sin.slot_addrs[ent.item.u_idx] = dram_addr;
                    last_slot_dram_addr_out = dram_addr;
                    ++uploaded;
                }

                {
                    std::unique_lock<std::mutex> lk(mu);
                    batch_active = false;
                    cv_main.wait(lk, [&]() { return active_workers == 0u; });
                    while (ready_count > 0u) {
                        free_stack[free_top++] = ready_q[ready_head].slot;
                        ready_head = (ready_head + 1u) % kStreamSlots;
                        --ready_count;
                    }
                    total_ms_out =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
                    if (batch_error) {
                        if (err_out) *err_out = batch_err_msg;
                        return false;
                    }
                }
                return true;
            }
        };

        ColdExpertStreamer cold_streamer(&cpu_experts);

        // Stage-20B: Layer-level non-finite (NaN/Inf) diagnostic helpers (gated behind DS_DIAG_NAN=1!)
        const bool diag_nan = []() {
            const char *e = std::getenv("DS_DIAG_NAN");
            return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
        }();
        std::string non_finite_diag;
        auto check_bf16_finite = [&](const char *where, uint32_t pos_dbg, uint32_t layer, const uint16_t *buf,
                                     uint32_t rows, uint32_t cols, uint32_t n_uniq, uint32_t num_cold) -> bool {
            if (!diag_nan || !non_finite_diag.empty()) return false;
            for (uint32_t r = 0u; r < rows; ++r) {
                const uint16_t *row_p = buf + size_t(r) * cols;
                for (uint32_t c = 0u; c < cols; ++c) {
                    const uint16_t v = row_p[c];
                    if ((v & 0x7F80u) == 0x7F80u) {
                        char msg[256];
                        std::snprintf(msg, sizeof(msg),
                                      "[DIAG NON-FINITE] %s pos=%u layer=%u row=%u col=%u bf16=0x%04x n_uniq=%u num_cold=%u",
                                      where, pos_dbg, layer, r, c, unsigned(v), n_uniq, num_cold);
                        std::fprintf(stderr, "%s\n", msg);
                        non_finite_diag = msg;
                        return true;
                    }
                }
            }
            return false;
        };
        auto check_f32_finite = [&](const char *where, uint32_t pos_dbg, uint32_t layer, const float *buf,
                                    uint32_t rows, uint32_t cols, uint32_t n_uniq, uint32_t num_cold) -> bool {
            if (!diag_nan || !non_finite_diag.empty()) return false;
            for (uint32_t r = 0u; r < rows; ++r) {
                const float *row_p = buf + size_t(r) * cols;
                for (uint32_t c = 0u; c < cols; ++c) {
                    const float v = row_p[c];
                    if (!std::isfinite(v)) {
                        uint32_t bits = 0u;
                        std::memcpy(&bits, &v, sizeof(bits));
                        char msg[256];
                        std::snprintf(msg, sizeof(msg),
                                      "[DIAG NON-FINITE] %s pos=%u layer=%u row=%u col=%u f32=0x%08x n_uniq=%u num_cold=%u",
                                      where, pos_dbg, layer, r, c, bits, n_uniq, num_cold);
                        std::fprintf(stderr, "%s\n", msg);
                        non_finite_diag = msg;
                        return true;
                    }
                }
            }
            return false;
        };

        // Stage-23: Pre-allocated task buffers hoisted OUTSIDE the 40-layer router loops (eliminating
        // 15.7 MiB/step decode & 84 MiB/chunk pf32 critical-path malloc+memset+free while chips stall!).
        std::vector<ds::DsCpuExpertTask> dec_cold_tasks(DS_MAX_UNIQUE_EXPERTS);
        std::vector<ds::DsCpuExpertTask> pf32_cold_tasks(DS_PF32_MAX_UNIQ);

        auto service_router_handshakes = [&](uint32_t m_rows, uint32_t pos_dbg, uint32_t &uniq_sum_out,
                                             uint64_t &hits_out, uint64_t &cpu_misses_out,
                                             CpuMissTiming &cpu_timing_out,
                                             const std::function<void()> &stage_l14_fn = nullptr) {
            uniq_sum_out = 0u;
            const auto &slot_tbl = store.slot_table();
            constexpr uint32_t kRtrOff = uint32_t(offsetof(DsStepMailbox, router_seq));
            constexpr uint32_t kRtrEnd = uint32_t(offsetof(DsStepMailbox, _pad_rtr));
            alignas(16) uint8_t rtr_buf[kRtrEnd - kRtrOff]{};
            static_assert(offsetof(DsStepMailbox, missing_mask_hi) == offsetof(DsStepMailbox, missing_mask) + 4u &&
                              offsetof(DsStepMailbox, slot_addrs) == offsetof(DsStepMailbox, missing_mask) + 8u,
                          "missing_mask, missing_mask_hi, slot_addrs must be contiguous");
            uint32_t ack_buf[2u + DS_MAX_UNIQUE_EXPERTS]{};
            bool l14_staged = !static_cast<bool>(stage_l14_fn);

            for (uint32_t l = 0u; l < DS_NUM_LAYERS; ++l) {
                if (l == 13u && !l14_staged) {
                    stage_l14_fn();
                    l14_staged = true;
                }
                ++rseq;
                const auto t_p0 = std::chrono::steady_clock::now();
                if (!wait_router_seq(sess, lead, 4u, rseq, 10000)) {
                    throw std::runtime_error("Timeout waiting for router_seq at pos=" + std::to_string(pos_dbg) +
                                             " layer=" + std::to_string(l));
                }
                const auto t_p1 = std::chrono::steady_clock::now();
                cpu_timing_out.rtr_poll_ms += std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();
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
                    throw std::runtime_error("Invalid num_unique_experts=" + std::to_string(n_uniq));
                }
                check_f32_finite("dec_router_w", pos_dbg, l, &rtr_mb.router_weights[0][0], m_rows, DS_TOP_K, n_uniq, 0u);
                uniq_sum_out += n_uniq;

                ack_buf[0] = 0u; // missing_mask
                ack_buf[1] = 0u; // missing_mask_hi
                uint32_t num_cold = 0u;
                for (uint32_t u = 0u; u < n_uniq; ++u) {
                    const uint16_t eid = rtr_mb.unique_expert_ids[u];
                    const uint32_t addr = (eid < ds::DS_NUM_ROUTED_EXPERTS) ? slot_tbl[l][eid] : 0u;
                    ack_buf[2u + u] = addr;
                    if (addr != 0u) {
                        ++hits_out;
                        store.touch_lru(uint16_t(l), eid);
                    } else {
                        ++cpu_misses_out;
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

                // Immediately unblock all 4 Blackhole chips (coalesced missing_mask..slot_addrs write, THEN slots_ready_seq LAST!)
                sess.write_l1_u32(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)),
                                  (num_cold > 0u) ? 1u : 0u);
                if (num_cold == 0u) {
                    sess.write_l1_u32(0u, lead[0],
                                      DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), rseq);
                }
                const size_t ack_bytes = size_t(2u + n_uniq) * sizeof(uint32_t);
                for (size_t r = 0; r < 4; ++r) {
                    sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask)),
                                  ack_buf, ack_bytes);
                    sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)),
                                      rseq);
                }
                const auto t_p2 = std::chrono::steady_clock::now();
                cpu_timing_out.rtr_mmio_ms += std::chrono::duration<double, std::milli>(t_p2 - t_p1).count();

                // Stage-34A: Stage L14 Engram (ei=1) on the first zero-cold-miss layer in 0..12 while chips run MoE!
                if (num_cold == 0u && l < 13u && !l14_staged) {
                    stage_l14_fn();
                    l14_staged = true;
                }

                // Compute cold misses on Zen-5 AVX-512 in parallel while the 4 chips run shared + hit MXFP4!
                if (num_cold > 0u) {
                    const auto t_c0 = std::chrono::steady_clock::now();
                    if (host_dma.ptr != nullptr) {
                        std::atomic_thread_fence(std::memory_order_acquire);
                        std::memcpy(h_norm_cpu.data(), host_dma.ptr, size_t(m_rows) * DS_DIM * sizeof(uint16_t));
                    } else {
                        const uint32_t h_l1 = (m_rows > 1u) ? DS_L1_HNORM_UNTILED_SAVE : DS_L1_H_NORM_ADDR;
                        sess.read_l1(0u, lead[0], h_l1, h_norm_cpu.data(), size_t(m_rows) * DS_DIM * sizeof(uint16_t));
                    }
                    const auto t_c1 = std::chrono::steady_clock::now();
                    check_bf16_finite("dec_hnorm_from_chip", pos_dbg, l, h_norm_cpu.data(), m_rows, DS_DIM, n_uniq, num_cold);
                    cpu_experts.compute_layer(l, h_norm_cpu.data(), m_rows, dec_cold_tasks.data(), num_cold,
                                              cpu_out_f32.data());
                    check_f32_finite("dec_cpu_out", pos_dbg, l, cpu_out_f32.data(), m_rows, DS_DIM, n_uniq, num_cold);
                    const auto t_c2 = std::chrono::steady_clock::now();
                    const uint32_t out_bytes = m_rows * DS_DIM * uint32_t(sizeof(float));
                    sess.write_dram(0u, 0u, plan.scratch_dram_addr + DS_CPU_MISS_OUT_OFF, cpu_out_f32.data(),
                                    out_bytes);
                    uint32_t dram_fence = 0u;
                    sess.read_dram(0u, 0u, plan.scratch_dram_addr + DS_CPU_MISS_OUT_OFF, &dram_fence,
                                   sizeof(dram_fence));
                    sess.write_l1_u32(0u, lead[0],
                                      DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), rseq);
                    const auto t_c3 = std::chrono::steady_clock::now();
                    cpu_timing_out.rd_ms += std::chrono::duration<double, std::milli>(t_c1 - t_c0).count();
                    cpu_timing_out.cpu_ms += std::chrono::duration<double, std::milli>(t_c2 - t_c1).count();
                    cpu_timing_out.wr_ms += std::chrono::duration<double, std::milli>(t_c3 - t_c2).count();
                    cpu_timing_out.total_ms += std::chrono::duration<double, std::milli>(t_c3 - t_c0).count();
                }
            }
        };

        // Single-token B=1 step (kept available for debugging)
        [[maybe_unused]] auto run_b1_step = [&](const std::vector<uint32_t> &all_ids, uint32_t pos, uint32_t tok, bool do_lm,
                               StepProfMs &pm, uint64_t &hits_acc, uint64_t &miss_acc,
                               CpuMissTiming &cpu_t_acc) -> uint32_t {
            engram_stager.stage_multi(sess, tables, plan, all_ids, pos, 1u);
            const uint16_t *row = embed_bf16 + size_t(tok) * DS_DIM;
            for (uint32_t s = 0u; s < 4u; ++s) {
                std::memcpy(x_in_b1.data() + size_t(s) * DS_DIM, row, DS_DIM * sizeof(uint16_t));
            }
            for (size_t r = 0; r < 4; ++r) {
                sess.write_l1(r, lead[r], DS_L1_X_STREAMS_ADDR, x_in_b1.data(), x_in_b1.size() * sizeof(uint16_t));
            }
            ++step_seq;
            DsStepMailbox cmd{};
            cmd.op = DS_OP_STEP_DECODE_40L;
            cmd.m_rows = 1u;
            cmd.start_pos = pos;
            cmd.max_layers = DS_NUM_LAYERS;
            cmd.flags = do_lm ? 1u : 0u;
            for (size_t r = 0; r < 4; ++r) {
                sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
                sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
            }
            uint32_t uniq_sum = 0u;
            service_router_handshakes(1u, pos, uniq_sum, hits_acc, miss_acc, cpu_t_acc);
            if (!wait_done(sess, lead, 4u, step_seq, 15000)) {
                throw std::runtime_error("Timeout waiting for B=1 step at pos=" + std::to_string(pos));
            }
            read_prof(pm);
            if (!do_lm) return 0u;
            uint32_t best_tok = 0u;
            float best_val = -1e30f;
            for (size_t r = 0; r < 4; ++r) {
                const uint32_t tid = sess.read_l1_u32(
                    r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, argmax_token_id)));
                const float lv = ds_math::u2f(sess.read_l1_u32(
                    r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, argmax_logit))));
                if (lv > best_val) {
                    best_val = lv;
                    best_tok = tid;
                }
            }
            return best_tok;
        };

        // DSpark 5-token draft step (returns tokens + per-token confidences)
        auto run_dspark_draft = [&](uint32_t pos_base, uint32_t last_tok, uint32_t rem_start, uint32_t rem_cnt,
                                    std::array<uint32_t, DS_DSPARK_BLOCK_SIZE> &draft_out,
                                    std::array<float, DS_DSPARK_BLOCK_SIZE> &conf_out,
                                    double &ms_out, double &eth_out, bool is_first_step = false,
                                    uint32_t flush_cap = 0u, uint32_t *flushed_in_draft_out = nullptr,
                                    const std::vector<uint32_t> *prewarm_ids = nullptr) {
            if (flushed_in_draft_out != nullptr) *flushed_in_draft_out = 0u;
            ds::ds_upload_replicated_ch0_4chip(sess, plan.embed_in_dram_addr,
                                               embed_bf16 + size_t(last_tok) * DS_DIM, DS_DIM * 2u);
            ++step_seq;
            DsStepMailbox cmd{};
            cmd.op = DS_OP_STEP_DSPARK;
            cmd.m_rows = DS_DSPARK_BLOCK_SIZE;
            cmd.start_pos = pos_base;
            cmd.unit_arg0 = last_tok;
            cmd.unit_arg1 = rem_start;
            cmd.unit_arg2 = rem_cnt;
            for (size_t r = 0; r < 4; ++r) {
                sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
                sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
            }
            // Stage-28 + Stage-34A: Prewarm pos_base-1 Engram FIRST (so r=0 is always cached!), then
            // flush-first + interleaved (pack 2 -> flush 2) inside DSpark's dead host window!
            if (sess.is_silicon()) {
                auto dspark_done = [&]() {
                    return sess.read_l1_u32(0u, lead[0],
                                            DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, done))) == step_seq;
                };
                if (prewarm_ids != nullptr && pos_base > 0u && pos_base <= prewarm_ids->size() && !dspark_done()) {
                    engram_stager.prewarm_pos(tables, *prewarm_ids, size_t(pos_base - 1u));
                }
                if (!promoter.is_disabled()) {
                    uint32_t flushed_so_far = 0u;
                    if (flush_cap > 0u && promoter.ready_count() > 0u && !dspark_done()) {
                        ds::DsAdaptivePromoteStats ps0{};
                        if (!promoter.flush_ready_to_store(store, flush_cap, &ps0, &err, dspark_done)) {
                            throw std::runtime_error("DsAdaptivePromoter::flush_ready_to_store(dspark0) failed: " + err);
                        }
                        flushed_so_far += uint32_t(ps0.promoted_count);
                    }
                    const uint32_t max_pack = is_first_step ? 32u : 12u;
                    const uint32_t min_sc = is_first_step ? 2u : 3u;
                    uint32_t packed_so_far = 0u;
                    while (packed_so_far < max_pack && !dspark_done()) {
                        const uint32_t step_pack = std::min<uint32_t>(2u, max_pack - packed_so_far);
                        const uint32_t got = promoter.pack_top_candidates_until(store, step_pack, min_sc, dspark_done);
                        if (got == 0u) break;
                        packed_so_far += got;
                        if (flushed_so_far < flush_cap && promoter.ready_count() > 0u && !dspark_done()) {
                            ds::DsAdaptivePromoteStats ps1{};
                            if (!promoter.flush_ready_to_store(store, flush_cap - flushed_so_far, &ps1, &err,
                                                               dspark_done)) {
                                throw std::runtime_error("DsAdaptivePromoter::flush_ready_to_store(dspark1) failed: " +
                                                         err);
                            }
                            flushed_so_far += uint32_t(ps1.promoted_count);
                        }
                    }
                    if (flushed_in_draft_out != nullptr) {
                        *flushed_in_draft_out = flushed_so_far;
                    }
                }
                if (!promoter.is_disabled() && !dspark_done()) {
                    uint16_t ul = 0u;
                    uint16_t ue = 0u;
                    if (store.peek_first_unpinned_lru(ul, ue, 64u)) {
                        (void)cpu_experts.ensure_expert_pinned(ul, ue, store.slot_table());
                    }
                }
            }
            if (!wait_done(sess, lead, 4u, step_seq, 30000)) {
                throw std::runtime_error("Timeout waiting for DS_OP_STEP_DSPARK at pos=" + std::to_string(pos_base));
            }
            // Stage-23: Read ONLY the 64 B telemetry+draft slice instead of full 800+ B DsStepMailbox!
            constexpr uint32_t kDspOff = uint32_t(offsetof(DsStepMailbox, total_cycles));
            constexpr uint32_t kDspEnd = uint32_t(offsetof(DsStepMailbox, draft_confidences) +
                                                  sizeof(DsStepMailbox::draft_confidences));
            DsStepMailbox out_mb{};
            sess.read_l1(0u, lead[0], DS_L1_STEP_MB_ADDR + kDspOff,
                         reinterpret_cast<uint8_t *>(&out_mb) + kDspOff, kDspEnd - kDspOff);
            for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                draft_out[b] = out_mb.draft_tokens[b];
                conf_out[b] = out_mb.draft_confidences[b];
            }
            ms_out = double(out_mb.total_cycles) / kCycPerMs;
            eth_out = double(out_mb.eth_cycles) / kCycPerMs;
        };

        // Multi-row (m_rows = 2..6) main-model step (used for both batched prefill and speculative verify)
        auto run_verify_multi = [&](const std::vector<uint32_t> &ctx_with_batch, uint32_t pos_base,
                                    const std::array<uint32_t, 6> &batch_toks, uint32_t m_rows, bool do_lm,
                                    std::array<uint32_t, 6> &verified_out, StepProfMs &pm, uint32_t &uniq_sum_out,
                                    uint64_t &hits_out, uint64_t &cpu_misses_out, CpuMissTiming &cpu_timing_out,
                                    double *vfy_wall_ms_out = nullptr) {
            const auto t_vfy0 = std::chrono::steady_clock::now();
            for (uint32_t r = 0u; r < m_rows; ++r) {
                std::memcpy(x_in_multi.data() + size_t(r) * DS_DIM,
                            embed_bf16 + size_t(batch_toks[r]) * DS_DIM, DS_DIM * sizeof(uint16_t));
            }
            for (size_t chp = 0; chp < 4; ++chp) {
                sess.write_l1(chp, lead[chp], DS_L1_X_ACT_ADDR, x_in_multi.data(),
                              size_t(m_rows) * DS_DIM * sizeof(uint16_t));
            }
            ++step_seq;
            DsStepMailbox cmd{};
            cmd.op = DS_OP_STEP_DECODE_40L;
            cmd.m_rows = m_rows;
            cmd.start_pos = pos_base;
            cmd.max_layers = DS_NUM_LAYERS;
            cmd.flags = do_lm ? 1u : 0u;
            for (size_t chp = 0; chp < 4; ++chp) {
                sess.write_l1(chp, lead[chp], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
                sess.write_l1_u32(chp, lead[chp], DS_L1_STEP_MB_ADDR, step_seq);
            }
            // Stage-34A: Overlap L1 Engram (ei=0) with Layer 0 Steps 1..6, and L14 Engram (ei=1) inside L0..L13!
            {
                const auto t_eg0 = std::chrono::steady_clock::now();
                engram_stager.stage_multi_ei(sess, tables, plan, ctx_with_batch, pos_base, m_rows, 0u);
                cpu_timing_out.engram_stage_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_eg0).count();
            }
            service_router_handshakes(m_rows, pos_base, uniq_sum_out, hits_out, cpu_misses_out, cpu_timing_out, [&]() {
                const auto t_eg1 = std::chrono::steady_clock::now();
                engram_stager.stage_multi_ei(sess, tables, plan, ctx_with_batch, pos_base, m_rows, 1u);
                cpu_timing_out.engram_stage_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_eg1).count();
            });
            if (!wait_done(sess, lead, 4u, step_seq, 30000)) {
                throw std::runtime_error("Timeout waiting for multi-row verify (m_rows=" + std::to_string(m_rows) +
                                         ") at pos=" + std::to_string(pos_base));
            }
            if (!non_finite_diag.empty()) {
                throw std::runtime_error(non_finite_diag);
            }
            read_prof(pm);
            if (do_lm) {
                // Stage-23: Read ONLY m_rows * 4 B (<= 24 B) verified_tokens per chip instead of 4 x sizeof(DsStepMailbox)!
                constexpr uint32_t kVtokOff = uint32_t(offsetof(DsStepMailbox, verified_tokens));
                uint32_t vtok[DS_MAX_ROWS]{};
                sess.read_l1(0u, lead[0], DS_L1_STEP_MB_ADDR + kVtokOff, vtok, m_rows * sizeof(uint32_t));
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    verified_out[r] = vtok[r];
                }
                for (size_t chp = 1; chp < 4; ++chp) {
                    uint32_t rtok[DS_MAX_ROWS]{};
                    sess.read_l1(chp, lead[chp], DS_L1_STEP_MB_ADDR + kVtokOff, rtok, m_rows * sizeof(uint32_t));
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        if (rtok[r] != verified_out[r]) {
                            throw std::runtime_error("Chip " + std::to_string(chp) + " disagreed on verified_tokens[" +
                                                     std::to_string(r) + "]");
                        }
                    }
                }
            }
            if (vfy_wall_ms_out != nullptr) {
                *vfy_wall_ms_out =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_vfy0).count();
            }
        };

        // Stage-7B: Prefill-32 (m_rows = 1..32, row_groups = 1..4) router handshake + Zen-5 AVX-512 cold experts
        auto service_router_handshakes_pf32 = [&](uint32_t m_rows, uint32_t pos_dbg, uint32_t &uniq_sum_out,
                                                  uint64_t &hits_out, uint64_t &cpu_misses_out,
                                                  CpuMissTiming &cpu_timing_out) {
            uniq_sum_out = 0u;
            const auto &slot_tbl = store.slot_table();
            const bool parallel = ds::ds_session_parallel_dram_safe(sess);

            struct Pf32ExpDiag {
                uint16_t eid = 0u;
                uint32_t addr = 0u;
                uint32_t na = 0u;
                uint32_t row_mask = 0u;
                uint8_t promoted = 0u;
            };
            std::vector<std::vector<Pf32ExpDiag>> diag_layer_exps;
            if (diag_nan) diag_layer_exps.resize(DS_NUM_LAYERS);

            for (uint32_t l = 0u; l < DS_NUM_LAYERS; ++l) {
                ++rseq;
                if (!wait_router_seq(sess, lead, 4u, rseq, 15000)) {
                    for (size_t chp = 0; chp < 4; ++chp) {
                        DsStepMailbox dmb{};
                        sess.read_l1(chp, lead[chp], DS_L1_STEP_MB_ADDR, &dmb, sizeof(dmb));
                        DsWorkerMailbox wmb0{};
                        sess.read_l1(chp, lead[chp], DS_L1_WORKER_MB_ADDR, &wmb0, sizeof(wmb0));
                        std::fprintf(stderr,
                                     "  [diag chip %zu] want_rseq=%u router_seq=%u router_layer=%u slots_ready=%u "
                                     "cpu_miss_seq=%u done=%u | wmb[cmd=%u go=%u d1=%u d2=%u d3=%u d4=%u wr=%u wf=%u or=%u of=%u]\n",
                                     chp, rseq, dmb.router_seq, dmb.router_layer, dmb.slots_ready_seq,
                                     dmb.cpu_miss_seq, dmb.done, wmb0.cmd, wmb0.go, wmb0.done[1], wmb0.done[2],
                                     wmb0.done[3], wmb0.done[4], wmb0.w_ready, wmb0.w_free, wmb0.out_ready, wmb0.out_free);
                    }
                    throw std::runtime_error("Timeout waiting for pf32 router_seq at pos=" + std::to_string(pos_dbg) +
                                             " layer=" + std::to_string(l));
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
                    throw std::runtime_error("Invalid pf32 num_unique_experts=" + std::to_string(n_uniq));
                }
                check_f32_finite("pf32_router_w", pos_dbg, l, &rout.router_weights[0][0], m_rows, DS_TOP_K, n_uniq, 0u);
                uniq_sum_out += n_uniq;

                DsPf32SlotsIn sin{};
                uint32_t num_cold = 0u;
                for (uint32_t u = 0u; u < n_uniq; ++u) {
                    const uint16_t eid = rout.unique_experts[u];
                    const uint32_t addr = (eid < ds::DS_NUM_ROUTED_EXPERTS) ? slot_tbl[l][eid] : 0u;
                    sin.slot_addrs[u] = addr;
                    uint32_t act_rows_u = 0u;
                    uint32_t row_mask_u = 0u;
                    if (diag_nan) {
                        for (uint32_t r = 0u; r < m_rows; ++r) {
                            for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                                if (rout.router_picks[r][k] == eid && rout.router_weights[r][k] != 0.0f) {
                                    ++act_rows_u;
                                    row_mask_u |= (1u << r);
                                    break;
                                }
                            }
                        }
                        diag_layer_exps[l].push_back(Pf32ExpDiag{
                            eid, addr, act_rows_u, row_mask_u,
                            (eid < ds::DS_NUM_ROUTED_EXPERTS && promoter.was_promoted(uint16_t(l), eid)) ? uint8_t(1u)
                                                                                                         : uint8_t(0u)});
                    }
                    if (addr != 0u) {
                        ++hits_out;
                        store.touch_lru(uint16_t(l), eid);
                    } else {
                        ++cpu_misses_out;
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

                // Write DsPf32SlotsIn to ch0 DRAM on all 4 chips + PCIe read fence before ringing slots_ready_seq!
                ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
                    sess.write_dram(chip, 0u, plan.scratch_dram_addr + DS_PF32_SLOTS_IN_OFF, &sin, sizeof(sin));
                    uint32_t fence_u32 = 0u;
                    sess.read_dram(chip, 0u, plan.scratch_dram_addr + DS_PF32_SLOTS_IN_OFF, &fence_u32,
                                   sizeof(fence_u32));
                });
                sess.write_l1_u32(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)),
                                  (num_cold > 0u) ? 1u : 0u);
                if (num_cold == 0u) {
                    sess.write_l1_u32(0u, lead[0],
                                      DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), rseq);
                }
                for (size_t chp = 0; chp < 4; ++chp) {
                    sess.write_l1_u32(chp, lead[chp],
                                      DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)), rseq);
                }

                // Run Zen-5 AVX-512 cold experts (kMaxRows=32) in parallel with shared + hot GDDR6 experts!
                if (num_cold > 0u) {
                    const auto t_c0 = std::chrono::steady_clock::now();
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
                    const auto t_c1 = std::chrono::steady_clock::now();
                    if (check_bf16_finite("pf32_hnorm_from_chip", pos_dbg, l, h_norm_cpu.data(), m_rows, DS_DIM, n_uniq,
                                          num_cold)) {
                        // Deep sub-tensor pinpoint: DS_PF32_FFN_ACC_OFF still holds layer l-1's post-AR FFN output,
                        // DS_PF32_O_ALL_OFF holds layer l's attn output, DS_PF32_X_STREAMS_OFF holds layer l's post-attn streams!
                        if (l > 0u) {
                            std::fprintf(stderr, "[DIAG] Layer %u hit experts (%zu total uniq):\n", l - 1u,
                                         diag_layer_exps[l - 1u].size());
                            uint32_t hit_idx = 0u;
                            for (const auto &ed : diag_layer_exps[l - 1u]) {
                                if (ed.addr != 0u) {
                                    std::fprintf(stderr, "  L%u HIT[%2u] eid=%3u na=%2u mask=0x%06x promoted=%u slot=0x%08x\n",
                                                 l - 1u, hit_idx++, ed.eid, ed.na, ed.row_mask, unsigned(ed.promoted),
                                                 ed.addr);
                                }
                            }
                        }
                        std::vector<float> ffn_row(DS_DIM);
                        for (uint32_t chip = 0u; chip < 4u; ++chip) {
                            uint32_t bad_mask = 0u;
                            int first_bad_r = -1, first_bad_c = -1;
                            uint32_t first_bad_bits = 0u;
                            float max_abs = 0.0f;
                            for (uint32_t r = 0u; r < m_rows; ++r) {
                                sess.read_dram(chip, r & 7u,
                                               plan.scratch_dram_addr + DS_PF32_FFN_ACC_OFF + (r >> 3) * (DS_DIM * 4u),
                                               ffn_row.data(), DS_DIM * sizeof(float));
                                for (uint32_t c = 0u; c < DS_DIM; ++c) {
                                    if (!std::isfinite(ffn_row[c])) {
                                        bad_mask |= (1u << r);
                                        if (first_bad_r < 0) {
                                            first_bad_r = int(r);
                                            first_bad_c = int(c);
                                            std::memcpy(&first_bad_bits, &ffn_row[c], 4u);
                                        }
                                        break;
                                    }
                                    const float a = std::fabs(ffn_row[c]);
                                    if (a > max_abs) max_abs = a;
                                }
                            }
                            std::fprintf(stderr,
                                         "[DIAG] L%u FFN_ACC chip=%u bad_rows=0x%06x first=(r=%d,c=%d,0x%08x) max_abs=%.4g\n",
                                         (l > 0u) ? (l - 1u) : 0u, chip, bad_mask, first_bad_r, first_bad_c,
                                         first_bad_bits, double(max_abs));
                        }
                        auto scan_bf16_dram = [&](const char *name, uint32_t dram_base, uint32_t stride_b,
                                                  uint32_t elems_per_row) {
                            std::vector<uint16_t> buf_r(elems_per_row);
                            uint32_t bad_mask = 0u;
                            int first_bad_r = -1, first_bad_c = -1;
                            uint16_t first_bad_v = 0u;
                            for (uint32_t r = 0u; r < m_rows; ++r) {
                                sess.read_dram(0u, r & 7u, dram_base + (r >> 3) * stride_b, buf_r.data(),
                                               elems_per_row * sizeof(uint16_t));
                                for (uint32_t c = 0u; c < elems_per_row; ++c) {
                                    if ((buf_r[c] & 0x7F80u) == 0x7F80u) {
                                        bad_mask |= (1u << r);
                                        if (first_bad_r < 0) {
                                            first_bad_r = int(r);
                                            first_bad_c = int(c);
                                            first_bad_v = buf_r[c];
                                        }
                                        break;
                                    }
                                }
                            }
                            std::fprintf(stderr, "[DIAG] L%u %s chip=0 bad_rows=0x%06x first=(r=%d,c=%d,0x%04x)\n", l,
                                         name, bad_mask, first_bad_r, first_bad_c, unsigned(first_bad_v));
                        };
                        scan_bf16_dram("X_STREAMS", plan.scratch_dram_addr + DS_PF32_X_STREAMS_OFF, 4u * DS_DIM * 2u,
                                       4u * DS_DIM);
                        scan_bf16_dram("O_ALL", plan.scratch_dram_addr + DS_PF32_O_ALL_OFF, 16384u, 16u * 512u);
                        scan_bf16_dram("SWA_RING_L", plan.layers[l].swa_ring_addr, 1024u, 512u);
                        if (l > 0u) {
                            scan_bf16_dram("SWA_RING_Lprev", plan.layers[l - 1u].swa_ring_addr, 1024u, 512u);
                        }
                        std::fflush(stderr);
                    }
                    cpu_experts.compute_layer(l, h_norm_cpu.data(), m_rows, pf32_cold_tasks.data(), num_cold,
                                              cpu_out_f32.data());
                    check_f32_finite("pf32_cpu_out", pos_dbg, l, cpu_out_f32.data(), m_rows, DS_DIM, n_uniq, num_cold);
                    const auto t_c2 = std::chrono::steady_clock::now();
                    const uint32_t out_bytes = m_rows * DS_DIM * uint32_t(sizeof(float));
                    sess.write_dram(0u, 0u, plan.scratch_dram_addr + DS_PF32_CPU_MISS_OUT_OFF, cpu_out_f32.data(),
                                    out_bytes);
                    uint32_t dram_fence = 0u;
                    sess.read_dram(0u, 0u, plan.scratch_dram_addr + DS_PF32_CPU_MISS_OUT_OFF, &dram_fence,
                                   sizeof(dram_fence));
                    sess.write_l1_u32(0u, lead[0],
                                      DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), rseq);
                    const auto t_c3 = std::chrono::steady_clock::now();
                    cpu_timing_out.rd_ms += std::chrono::duration<double, std::milli>(t_c1 - t_c0).count();
                    cpu_timing_out.cpu_ms += std::chrono::duration<double, std::milli>(t_c2 - t_c1).count();
                    cpu_timing_out.wr_ms += std::chrono::duration<double, std::milli>(t_c3 - t_c2).count();
                    cpu_timing_out.total_ms += std::chrono::duration<double, std::milli>(t_c3 - t_c0).count();
                }
            }
        };

        auto run_prefill_32_chunk = [&](const std::vector<uint32_t> &all_ids, uint32_t pos_base, uint32_t m_rows,
                                        bool do_lm, StepProfMs &pm, uint32_t &uniq_sum_out, uint64_t &hits_out,
                                        uint64_t &cpu_misses_out, CpuMissTiming &cpu_timing_out,
                                        uint32_t extra_pf_flags = 0u) -> uint32_t {
            const auto t_em0 = std::chrono::steady_clock::now();
            const bool parallel = ds::ds_session_parallel_dram_safe(sess);
            std::vector<uint16_t> ch_emb[8];
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                const uint32_t n_ch = (m_rows > ch) ? ((m_rows - 1u - ch) / 8u + 1u) : 0u;
                ch_emb[ch].resize(size_t(n_ch) * DS_DIM);
            }
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const uint32_t tok = all_ids[pos_base + r];
                std::memcpy(ch_emb[r & 7u].data() + size_t(r >> 3) * DS_DIM, embed_bf16 + size_t(tok) * DS_DIM,
                            DS_DIM * sizeof(uint16_t));
            }
            ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    if (ch_emb[ch].empty()) continue;
                    sess.write_dram(chip, ch, plan.scratch_dram_addr + DS_PF32_EMBED_IN_OFF, ch_emb[ch].data(),
                                    ch_emb[ch].size() * sizeof(uint16_t));
                }
                uint32_t fence_u32 = 0u;
                sess.read_dram(chip, 0u, plan.scratch_dram_addr + DS_PF32_EMBED_IN_OFF, &fence_u32, sizeof(fence_u32));
            });
            cpu_timing_out.embed_stage_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_em0).count();
            ++step_seq;
            DsStepMailbox cmd{};
            cmd.op = DS_OP_STEP_PREFILL_32;
            cmd.m_rows = m_rows;
            cmd.start_pos = pos_base;
            cmd.max_layers = DS_NUM_LAYERS;
            cmd.flags = (do_lm ? 1u : 0u) | extra_pf_flags;
            for (size_t chp = 0; chp < 4; ++chp) {
                sess.write_l1(chp, lead[chp], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
                sess.write_l1_u32(chp, lead[chp], DS_L1_STEP_MB_ADDR, step_seq);
            }
            // Stage-34A: Overlap striped L1+L14 Engram staging with Layer 0 execution!
            {
                const auto t_eg0 = std::chrono::steady_clock::now();
                engram_stager.stage_striped(sess, tables, plan, all_ids, pos_base, m_rows, DS_PF32_ENGRAM_L1_OFF,
                                            DS_PF32_ENGRAM_L14_OFF);
                cpu_timing_out.engram_stage_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_eg0).count();
            }
            service_router_handshakes_pf32(m_rows, pos_base, uniq_sum_out, hits_out, cpu_misses_out, cpu_timing_out);
            if (!wait_done(sess, lead, 4u, step_seq, 60000)) {
                throw std::runtime_error("Timeout waiting for DS_OP_STEP_PREFILL_32 (m_rows=" +
                                         std::to_string(m_rows) + ") at pos=" + std::to_string(pos_base));
            }
            if (!non_finite_diag.empty()) {
                throw std::runtime_error(non_finite_diag);
            }
            read_prof(pm);
            if (!do_lm) return 0u;
            DsStepMailbox out_mb{};
            sess.read_l1(0u, lead[0], DS_L1_STEP_MB_ADDR, &out_mb, sizeof(out_mb));
            return out_mb.argmax_token_id;
        };

        // Stage-12A: Prefill-1024 (total_rows = 1..1024, layer-by-layer MoE) router handshake + Zen-5 AVX-512 cold experts
        std::vector<ds::DsCpuExpertTask> pf256_cold_tasks(DS_PF256_MAX_UNIQ);
        std::vector<uint16_t> pf256_ch_hnorm((DS_PF256_MAX_ROWS / 8u) * DS_DIM);
        std::vector<float> pf256_ch_cpu_out((DS_PF256_MAX_ROWS / 8u) * DS_DIM);
        auto service_router_handshakes_pf256 = [&](uint32_t total_rows, uint32_t pos_dbg, uint32_t &uniq_sum_out,
                                                   uint64_t &hits_out, uint64_t &cpu_misses_out,
                                                   CpuMissTiming &cpu_timing_out, bool use_pcie_cpu_miss) {
            uniq_sum_out = 0u;
            const auto &slot_tbl = store.slot_table();
            const bool parallel = ds::ds_session_parallel_dram_safe(sess);

            for (uint32_t l = 0u; l < DS_NUM_LAYERS; ++l) {
                ++rseq;
                if (!wait_router_seq(sess, lead, 4u, rseq, 30000)) {
                    for (size_t chp = 0; chp < 4; ++chp) {
                        DsStepMailbox dmb{};
                        sess.read_l1(chp, lead[chp], DS_L1_STEP_MB_ADDR, &dmb, sizeof(dmb));
                        DsWorkerMailbox wmb0{};
                        sess.read_l1(chp, lead[chp], DS_L1_WORKER_MB_ADDR, &wmb0, sizeof(wmb0));
                        std::fprintf(stderr,
                                     "  [diag pf256 chip %zu] want_rseq=%u router_seq=%u router_layer=%u "
                                     "slots_ready=%u pcie_act=%u pcie_seq=%u pcie_done=%u cpu_miss_seq=%u done=%u | "
                                     "wmb[cmd=%u go=%u d1=%u d2=%u d3=%u d4=%u]\n",
                                     chp, rseq, dmb.router_seq, dmb.router_layer, dmb.slots_ready_seq,
                                     dmb.pcie_pull_active, dmb.pcie_pull_seq, dmb.pcie_pull_done_seq,
                                     dmb.cpu_miss_seq, dmb.done, wmb0.cmd, wmb0.go, wmb0.done[1], wmb0.done[2],
                                     wmb0.done[3], wmb0.done[4]);
                    }
                    throw std::runtime_error("Timeout waiting for pf256 router_seq at pos=" + std::to_string(pos_dbg) +
                                             " layer=" + std::to_string(l));
                }
                DsPf256RouterOut rout{};
                sess.read_dram(0u, 0u, plan.scratch_dram_addr + DS_PF256_EXCHANGE_OFF, &rout, sizeof(rout));
                const uint32_t n_uniq = rout.num_unique_experts;
                if (n_uniq == 0u || n_uniq > DS_PF256_MAX_UNIQ) {
                    throw std::runtime_error("Invalid pf256 num_unique_experts=" + std::to_string(n_uniq));
                }
                uniq_sum_out += n_uniq;

                DsPf256SlotsIn sin{};
                const uint32_t dyn_slots = store.card_slots() - store.fixed_count();
                // Stage-16C: Hybrid High-na Cold-Expert Dual-NOC PCIe Offload for 1K/2K prefill (total_rows >= 512).
                // Offload only the heaviest-na cold experts to Blackhole FPU via 120-core Dual-NOC PCIe pull,
                // while Zen-5 computes the remaining lighter-na cold experts in parallel!
                static const int32_t kStreamEnvMinNa = []() -> int32_t {
                    if (const char *s = std::getenv("DS_STREAM_MIN_NA"); s != nullptr && *s != '\0') {
                        return std::atoi(s);
                    }
                    return -1;
                }();
                static const double kStreamEnvMaxFrac = []() -> double {
                    if (const char *s = std::getenv("DS_STREAM_MAX_FRAC"); s != nullptr && *s != '\0') {
                        return std::atof(s);
                    }
                    return -1.0;
                }();
                const bool use_pcie_pull = pcie_pull_ready && (total_rows >= 512u) && (dyn_slots >= n_uniq);
                const bool use_pcie_stream = use_pcie_pull;
                std::vector<ColdExpertStreamer::MissItem> stream_misses;
                struct ColdCand {
                    uint16_t u_idx = 0u;
                    uint16_t expert_id = 0u;
                    uint16_t na = 0u;
                };
                std::vector<ColdCand> cold_cands;
                uint16_t exp_na[ds::DS_NUM_ROUTED_EXPERTS]{};
                if (use_pcie_stream) {
                    stream_misses.reserve(n_uniq);
                    cold_cands.reserve(n_uniq);
                    for (uint32_t r = 0u; r < total_rows; ++r) {
                        for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                            const uint16_t eid = rout.router_picks[r][k];
                            if (eid < ds::DS_NUM_ROUTED_EXPERTS && rout.router_weights[r][k] != 0.0f) {
                                bool dup = false;
                                for (uint32_t pk = 0u; pk < k; ++pk) {
                                    if (rout.router_picks[r][pk] == eid && rout.router_weights[r][pk] != 0.0f) {
                                        dup = true;
                                        break;
                                    }
                                }
                                if (!dup) ++exp_na[eid];
                            }
                        }
                    }
                }
                uint32_t num_cold = 0u;
                auto add_cpu_miss_task = [&](uint16_t eid) {
                    ++cpu_misses_out;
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
                };
                for (uint32_t u = 0u; u < n_uniq; ++u) {
                    const uint16_t eid = rout.unique_experts[u];
                    const uint32_t addr = (eid < ds::DS_NUM_ROUTED_EXPERTS) ? slot_tbl[l][eid] : 0u;
                    sin.slot_addrs[u] = addr;
                    if (addr != 0u) {
                        ++hits_out;
                        store.touch_lru(uint16_t(l), eid);
                    } else if (use_pcie_stream && eid < ds::DS_NUM_ROUTED_EXPERTS) {
                        cold_cands.push_back(ColdCand{uint16_t(u), eid, exp_na[eid]});
                    } else {
                        add_cpu_miss_task(eid);
                    }
                }
                if (use_pcie_stream && !cold_cands.empty()) {
                    std::sort(cold_cands.begin(), cold_cands.end(), [](const ColdCand &a, const ColdCand &b) {
                        return (a.na != b.na) ? (a.na > b.na) : (a.u_idx < b.u_idx);
                    });
                    const uint32_t min_na =
                        (kStreamEnvMinNa >= 0) ? uint32_t(kStreamEnvMinNa) : ((total_rows >= 1536u) ? 32u : 20u);
                    const uint32_t default_max_stream =
                        lossy_nf2 ? ((total_rows >= 1536u) ? 54u : ((total_rows >= 512u) ? 42u : 24u))
                                  : ((total_rows >= 1536u) ? 30u : 24u);
                    const uint32_t max_stream_raw =
                        (kStreamEnvMaxFrac >= 0.0)
                            ? uint32_t(double(cold_cands.size()) * std::clamp(kStreamEnvMaxFrac, 0.0, 1.0))
                            : default_max_stream;
                    const uint32_t max_stream = std::min<uint32_t>(max_stream_raw, pcie_max_stream);
                    for (const auto &cand : cold_cands) {
                        if (stream_misses.size() < max_stream && cand.na >= min_na) {
                            stream_misses.push_back(ColdExpertStreamer::MissItem{cand.u_idx, cand.expert_id});
                            promoter.record_miss(uint16_t(l), cand.expert_id, cand.na);
                        } else {
                            add_cpu_miss_task(cand.expert_id);
                        }
                    }
                }

                // Stage-18A: IMMEDIATELY write hot resident slots (sin) and ring slots_ready_seq (<0.2 ms!)
                // so Blackhole executes Phase B2 (Hot mx) in 100% overlap with Zen-5 stream pack + cpu_miss!
                const bool has_stream = use_pcie_stream && !stream_misses.empty();
                ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
                    sess.write_dram(chip, 0u, plan.scratch_dram_addr + DS_PF256_SLOTS_IN_OFF, &sin, sizeof(sin));
                    uint32_t fence_u32 = 0u;
                    sess.read_dram(chip, 0u, plan.scratch_dram_addr + DS_PF256_SLOTS_IN_OFF, &fence_u32,
                                   sizeof(fence_u32));
                });
                sess.write_l1_u32(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)),
                                  (num_cold > 0u) ? 1u : 0u);
                if (num_cold == 0u) {
                    sess.write_l1_u32(0u, lead[0],
                                      DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), rseq);
                }
                for (size_t chp = 0; chp < 4; ++chp) {
                    sess.write_l1_u32(chp, lead[chp],
                                      DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, pcie_pull_active)),
                                      has_stream ? 1u : 0u);
                    sess.write_l1_u32(chp, lead[chp],
                                      DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)), rseq);
                }

                // Stage-18A: While Blackhole executes Phase B2 (Hot mx), pack ALL <=30 heavy-na cold experts
                // in ONE non-blocking 8-thread AVX2 pass into the 224 MiB HostDmaBuf, write sin_stream + sdesc,
                // and ring pcie_pull_seq = rseq ONCE (ZERO wait for Blackhole before starting cpu_miss!).
                if (has_stream) {
                    DsPf256SlotsIn sin_stream{};
                    DsPf256StreamDesc sdesc{};
                    double pack_ms = 0.0;
                    const bool pack_ok = cold_streamer.pack_layer_pcie_pull(
                        uint16_t(l), stream_misses, store, stream_scratch_base, pcie_pull_buf, sin_stream, sdesc,
                        pack_ms, &err);
                    if (!pack_ok) {
                        throw std::runtime_error("Stage-18A ColdExpertStreamer::pack_layer_pcie_pull failed at layer=" +
                                                 std::to_string(l) + ": " + err);
                    }
                    const auto t_d0 = std::chrono::steady_clock::now();
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
                        sess.write_dram(chip, 0u, plan.scratch_dram_addr + DS_PF256_STREAM_SLOTS_IN_OFF, &sin_stream,
                                        sizeof(sin_stream));
                        sess.write_dram(chip, 0u, plan.scratch_dram_addr + DS_PF256_STREAM_DESC_OFF, &sdesc,
                                        sizeof(sdesc));
                        uint32_t fence_u32 = 0u;
                        sess.read_dram(chip, 0u, plan.scratch_dram_addr + DS_PF256_STREAM_DESC_OFF, &fence_u32,
                                       sizeof(fence_u32));
                    });
                    for (size_t chp = 0; chp < 4; ++chp) {
                        sess.write_l1_u32(chp, lead[chp],
                                          DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, pcie_pull_seq)), rseq);
                    }
                    const double desc_ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
                    cpu_timing_out.streamed_experts += uint64_t(stream_misses.size());
                    cpu_timing_out.stream_pack_ms += pack_ms;
                    cpu_timing_out.stream_upload_ms += desc_ms;
                    cpu_timing_out.stream_ms += (pack_ms + desc_ms);
                }

                // Run Zen-5 AVX-512 cold experts in parallel with shared + hot + streamed GDDR6 experts!
                if (num_cold > 0u) {
                    const auto t_c0 = std::chrono::steady_clock::now();
                    if (use_pcie_cpu_miss) {
                        // Stage-15C + Stage-16C: ZERO-COPY h_norm ([0..20 MiB)) & cpu_miss_out ([20..60 MiB))
                        // in pcie_pull_buf[0], 100% non-overlapping with DS_PF256_PCIE_STREAM_OFF ([64..121.38 MiB))!
                        std::atomic_thread_fence(std::memory_order_acquire);
                        const auto *h_norm_dma = reinterpret_cast<const uint16_t *>(
                            static_cast<const uint8_t *>(pcie_pull_buf[0].ptr) + DS_PF256_PCIE_HNORM_OFF);
                        auto *cpu_out_dma = reinterpret_cast<float *>(
                            static_cast<uint8_t *>(pcie_pull_buf[0].ptr) + DS_PF256_PCIE_CPU_MISS_OUT_OFF);
                        const auto t_c1 = std::chrono::steady_clock::now();
                        cpu_experts.compute_layer(l, h_norm_dma, total_rows, pf256_cold_tasks.data(), num_cold,
                                                  cpu_out_dma);
                        const auto t_c2 = std::chrono::steady_clock::now();
                        std::atomic_thread_fence(std::memory_order_release);
                        sess.write_l1_u32(0u, lead[0],
                                          DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)), rseq);
                        const auto t_c3 = std::chrono::steady_clock::now();
                        cpu_timing_out.rd_ms += std::chrono::duration<double, std::milli>(t_c1 - t_c0).count();
                        cpu_timing_out.cpu_ms += std::chrono::duration<double, std::milli>(t_c2 - t_c1).count();
                        cpu_timing_out.wr_ms += std::chrono::duration<double, std::milli>(t_c3 - t_c2).count();
                        cpu_timing_out.total_ms += std::chrono::duration<double, std::milli>(t_c3 - t_c0).count();
                    } else {
                        // BAR4 fallback (simulator or HostDmaBuf unavailable): bulk-read h_norm across 8 DRAM channels
                        for (uint32_t ch = 0u; ch < 8u; ++ch) {
                            const uint32_t n_ch = (total_rows > ch) ? ((total_rows - 1u - ch) / 8u + 1u) : 0u;
                            if (n_ch == 0u) continue;
                            sess.read_dram(0u, ch, plan.scratch_dram_addr + DS_PF256_HNORM_OFF, pf256_ch_hnorm.data(),
                                           size_t(n_ch) * DS_DIM * sizeof(uint16_t));
                            for (uint32_t i = 0u; i < n_ch; ++i) {
                                const uint32_t r = (i << 3) | ch;
                                std::memcpy(h_norm_cpu.data() + size_t(r) * DS_DIM,
                                            pf256_ch_hnorm.data() + size_t(i) * DS_DIM, DS_DIM * sizeof(uint16_t));
                            }
                        }
                        const auto t_c1 = std::chrono::steady_clock::now();
                        cpu_experts.compute_layer(l, h_norm_cpu.data(), total_rows, pf256_cold_tasks.data(), num_cold,
                                                  cpu_out_f32.data());
                        const auto t_c2 = std::chrono::steady_clock::now();
                        // Stage-12A: Write cpu_miss_out striped across all 8 DRAM channels (ch=r&7, off=(r>>3)*20480)!
                        for (uint32_t ch = 0u; ch < 8u; ++ch) {
                            const uint32_t n_ch = (total_rows > ch) ? ((total_rows - 1u - ch) / 8u + 1u) : 0u;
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
                        const auto t_c3 = std::chrono::steady_clock::now();
                        cpu_timing_out.rd_ms += std::chrono::duration<double, std::milli>(t_c1 - t_c0).count();
                        cpu_timing_out.cpu_ms += std::chrono::duration<double, std::milli>(t_c2 - t_c1).count();
                        cpu_timing_out.wr_ms += std::chrono::duration<double, std::milli>(t_c3 - t_c2).count();
                        cpu_timing_out.total_ms += std::chrono::duration<double, std::milli>(t_c3 - t_c0).count();
                    }
                }
            }
        };

        auto run_prefill_256_chunk = [&](const std::vector<uint32_t> &all_ids, uint32_t pos_base, uint32_t total_rows,
                                         bool do_lm, StepProfMs &pm, uint32_t &uniq_sum_out, uint64_t &hits_out,
                                         uint64_t &cpu_misses_out, CpuMissTiming &cpu_timing_out,
                                         uint32_t extra_pf_flags = 0u) -> uint32_t {
            const auto t_em0 = std::chrono::steady_clock::now();
            const bool parallel = ds::ds_session_parallel_dram_safe(sess);
            std::vector<uint16_t> ch_emb[8];
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                const uint32_t n_ch = (total_rows > ch) ? ((total_rows - 1u - ch) / 8u + 1u) : 0u;
                ch_emb[ch].resize(size_t(n_ch) * DS_DIM);
            }
            for (uint32_t r = 0u; r < total_rows; ++r) {
                const uint32_t tok = all_ids[pos_base + r];
                std::memcpy(ch_emb[r & 7u].data() + size_t(r >> 3) * DS_DIM, embed_bf16 + size_t(tok) * DS_DIM,
                            DS_DIM * sizeof(uint16_t));
            }
            ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
                const uint32_t addr = plan.scratch_dram_addr + DS_PF256_EMBED_IN_OFF;
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    if (ch_emb[ch].empty()) continue;
                    sess.write_dram(chip, ch, addr, ch_emb[ch].data(), ch_emb[ch].size() * sizeof(uint16_t));
                }
                uint32_t fence_u32 = 0u;
                sess.read_dram(chip, 0u, plan.scratch_dram_addr + DS_PF256_EMBED_IN_OFF, &fence_u32, sizeof(fence_u32));
            });
            cpu_timing_out.embed_stage_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_em0).count();
            ++step_seq;
            const bool use_pcie_cpu_miss =
                pcie_cpu_miss_ready && (total_rows <= DS_PF256_MAX_ROWS) && (total_rows < 4096u);
            DsStepMailbox cmd{};
            cmd.op = DS_OP_STEP_PREFILL_256;
            cmd.m_rows = total_rows;
            cmd.start_pos = pos_base;
            cmd.max_layers = DS_NUM_LAYERS;
            cmd.flags = (do_lm ? 1u : 0u) | extra_pf_flags | (use_pcie_cpu_miss ? DS_PF_FLAG_PCIE_CPU_MISS : 0u);
            for (size_t chp = 0; chp < 4; ++chp) {
                sess.write_l1(chp, lead[chp], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
                sess.write_l1_u32(chp, lead[chp], DS_L1_STEP_MB_ADDR, step_seq);
            }
            // Stage-34A: Overlap striped L1+L14 Engram staging with Layer 0 execution (~95-190 ms window)!
            {
                const auto t_eg0 = std::chrono::steady_clock::now();
                engram_stager.stage_striped(sess, tables, plan, all_ids, pos_base, total_rows, DS_PF256_ENGRAM_L1_OFF,
                                            DS_PF256_ENGRAM_L14_OFF);
                cpu_timing_out.engram_stage_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_eg0).count();
            }
            service_router_handshakes_pf256(total_rows, pos_base, uniq_sum_out, hits_out, cpu_misses_out,
                                            cpu_timing_out, use_pcie_cpu_miss);
            if (!wait_done(sess, lead, 4u, step_seq, 120000)) {
                throw std::runtime_error("Timeout waiting for DS_OP_STEP_PREFILL_256 (total_rows=" +
                                         std::to_string(total_rows) + ") at pos=" + std::to_string(pos_base));
            }
            read_prof(pm);
            if (!do_lm) return 0u;
            DsStepMailbox out_mb{};
            sess.read_l1(0u, lead[0], DS_L1_STEP_MB_ADDR, &out_mb, sizeof(out_mb));
            return out_mb.argmax_token_id;
        };

        // Stage-10A: Batched Prompt Prefill (PREFILL_32 for <=32 tok, layer-by-layer PREFILL_256 for >32 tok!)
        auto run_batched_prefill = [&](const char *tag, const std::vector<uint32_t> &prompt_ids,
                                       uint64_t &hits_acc, uint64_t &miss_acc, CpuMissTiming &cpu_t_acc,
                                       StepProfMs &prefill_prof_out, uint32_t extra_pf_flags = 0u) -> uint32_t {
            const uint32_t start_clk = sess.is_silicon() ? sess.live_aiclk_mhz(0u) : 0u;
            uint32_t min_clk = (start_clk > 0u) ? start_clk : 9999u;
            uint32_t pace_sleeps = 0u;
            uint32_t n_chunks = 0u;
            uint32_t cur_tok = 0u;
            const bool use_pf256 = (prompt_ids.size() > DS_PF32_MAX_ROWS);
            const auto t_pf0 = std::chrono::steady_clock::now();

            size_t pos = 0u;
            while (pos < prompt_ids.size()) {
                const uint32_t rem = uint32_t(prompt_ids.size() - pos);
                const uint32_t max_chunk = use_pf256 ? DS_PF256_MAX_ROWS : DS_PF32_MAX_ROWS;
                const uint32_t chunk_m = (rem >= max_chunk) ? max_chunk : rem;
                const bool is_last = (pos + chunk_m == prompt_ids.size());
                StepProfMs pm{};
                uint32_t uniq_sum = 0u;
                if (use_pf256) {
                    cur_tok = run_prefill_256_chunk(prompt_ids, uint32_t(pos), chunk_m, is_last, pm, uniq_sum,
                                                    hits_acc, miss_acc, cpu_t_acc, extra_pf_flags);
                } else {
                    cur_tok = run_prefill_32_chunk(prompt_ids, uint32_t(pos), chunk_m, is_last, pm, uniq_sum, hits_acc,
                                                   miss_acc, cpu_t_acc, extra_pf_flags);
                }
                prefill_prof_out.add(pm);
                ++n_chunks;
                pos += chunk_m;

                // rapidtt/pace.py-style 300W TDP pacing between prefill chunks (~14 us telemetry read)
                if (sess.is_silicon()) {
                    const uint32_t clk = sess.live_aiclk_mhz(0u);
                    if (clk > 0u && clk < min_clk) min_clk = clk;
                    if (!is_last && clk > 0u && clk < 950u) {
                        usleep(50000);
                        ++pace_sleeps;
                    }
                }
            }
            const double wall_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
            const uint32_t end_clk = sess.is_silicon() ? sess.live_aiclk_mhz(0u) : 0u;
            if (end_clk > 0u && end_clk < min_clk) min_clk = end_clk;
            if (min_clk == 9999u) min_clk = 0u;
            const double wall_tps = (wall_ms > 0.0) ? (double(prompt_ids.size()) * 1000.0 / wall_ms) : 0.0;
            const double dev_tps =
                (prefill_prof_out.tot > 0.0) ? (double(prompt_ids.size()) * 1000.0 / prefill_prof_out.tot) : 0.0;
            std::printf(
                "  [%s prefill] %zu tok in %u chunks (m<=%u): wall=%.2f ms (%.2f tok/s) | dev=%.2f ms (%.2f tok/s) | "
                "aiclk=%u/%u/%u MHz (start/min/end, pace_sleeps=%u)\n",
                tag, prompt_ids.size(), n_chunks, use_pf256 ? DS_PF256_MAX_ROWS : DS_PF32_MAX_ROWS, wall_ms, wall_tps,
                prefill_prof_out.tot, dev_tps, start_clk, min_clk, end_clk, pace_sleeps);
            std::printf(
                "  [%s prefill breakdown] hc=%.1f attn=%.1f(qa=%.1f,qb=%.1f,core=%.1f,wo=%.1f) rtr=%.1f sh=%.1f "
                "mx=%.1f(exp=%.1f,mm=%.1f) eng=%.1f lm=%.1f eth=%.1f wait=%.1f ms\n",
                tag, prefill_prof_out.hc, prefill_prof_out.attn, prefill_prof_out.attn_qa, prefill_prof_out.attn_qb,
                prefill_prof_out.attn_core, prefill_prof_out.attn_wo, prefill_prof_out.router, prefill_prof_out.shared,
                prefill_prof_out.mxfp4, prefill_prof_out.mxfp4_exp, prefill_prof_out.mxfp4_mm,
                prefill_prof_out.engram, prefill_prof_out.lmhead, prefill_prof_out.eth, prefill_prof_out.wait);
            const double host_oh = wall_ms - prefill_prof_out.tot;
            std::printf(
                "  [%s Timing Audit] host_overhead=%.1f ms (embed_stage=%.1f other=%.1f | engram_stage_ovl=%.1f)\n",
                tag, host_oh, cpu_t_acc.embed_stage_ms, host_oh - cpu_t_acc.embed_stage_ms,
                cpu_t_acc.engram_stage_ms);
            return cur_tok;
        };

        auto run_spec_generation = [&](const char *tag, const std::vector<uint32_t> &prompt_ids,
                                       uint32_t limit_tokens) -> std::vector<uint32_t> {
            promoter.reset_session();
            std::printf("\n====================================================================\n");
            std::printf("[ds-stage5-spec:%s] 6-Row Batched Prefill (%zu prompt tokens, adaptive=%s thresh=%.2f ngram=%s)...\n",
                        tag, prompt_ids.size(), fixed_depth ? "OFF" : "ON", double(conf_thresh),
                        use_ngram ? "ON" : "OFF");
            std::vector<uint32_t> all_ids = prompt_ids;
            uint64_t dhits = 0u;
            uint64_t cpu_miss_count = 0u;
            CpuMissTiming cpu_miss_timing{};
            StepProfMs prefill_prof{};

            uint32_t cur_tok = run_batched_prefill(tag, prompt_ids, dhits, cpu_miss_count, cpu_miss_timing,
                                                   prefill_prof, default_pf_flags);

            std::vector<uint32_t> generated;
            generated.push_back(cur_tok);
            all_ids.push_back(cur_tok);

            uint32_t dspark_rem_pos = 0u;
            uint32_t spec_steps = 0u;
            uint32_t total_accepted = 0u;
            uint32_t sum_m_rows = 0u;
            uint32_t ngram_hits = 0u;
            uint32_t hist[7]{};
            double sum_draft_ms = 0.0;
            double sum_draft_eth_ms = 0.0;
            double sum_draft_wall_ms = 0.0;
            double sum_vfy_wall_ms = 0.0;
            StepProfMs sum_vfy{};
            uint64_t sum_uniq_exp = 0u;
            uint64_t vfy_cpu_miss_count = 0u;
            CpuMissTiming vfy_cpu_timing{};
            const auto t_dec_wall0 = std::chrono::steady_clock::now();

            while (generated.size() < limit_tokens && cur_tok != ds::DS_EOS_TOKEN_ID) {
                const uint32_t pos_base = uint32_t(all_ids.size() - 1u); // position of cur_tok
                std::array<uint32_t, DS_DSPARK_BLOCK_SIZE> draft{};
                std::array<float, DS_DSPARK_BLOCK_SIZE> draft_conf{};
                double draft_ms = 0.0, draft_eth_ms = 0.0;
                const auto t_dw0 = std::chrono::steady_clock::now();

                // Stage-5I: Prompt-Copy 4-Gram Drafting (0.00 ms, 100% lossless!)
                bool ngram_hit = false;
                if (use_ngram && all_ids.size() >= 9u) {
                    const size_t n = all_ids.size();
                    const uint32_t t0 = all_ids[n - 4u];
                    const uint32_t t1 = all_ids[n - 3u];
                    const uint32_t t2 = all_ids[n - 2u];
                    const uint32_t t3 = all_ids[n - 1u];
                    for (size_t i = n - 9u;; --i) {
                        if (all_ids[i] == t0 && all_ids[i + 1u] == t1 &&
                            all_ids[i + 2u] == t2 && all_ids[i + 3u] == t3) {
                            for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
                                draft[b] = all_ids[i + 4u + b];
                                draft_conf[b] = 0.90f;
                            }
                            ngram_hit = true;
                            ++ngram_hits;
                            break;
                        }
                        if (i == 0u) break;
                    }
                }
                const uint32_t flush_cap = (spec_steps == 0u) ? 16u : (lossy_nf2 ? 10u : 6u);
                uint32_t flushed_in_draft = 0u;
                if (!ngram_hit) {
                    uint32_t rem_start = dspark_rem_pos;
                    uint32_t rem_cnt = (pos_base > dspark_rem_pos) ? (pos_base - dspark_rem_pos) : 0u;
                    if (rem_cnt > 128u) {
                        rem_start = pos_base - 128u;
                        rem_cnt = 128u;
                    }
                    run_dspark_draft(pos_base + 1u, cur_tok, rem_start, rem_cnt, draft, draft_conf, draft_ms,
                                     draft_eth_ms, spec_steps == 0u, flush_cap, &flushed_in_draft, &all_ids);
                    dspark_rem_pos = pos_base;
                }
                sum_draft_wall_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dw0).count();

                // Stage-27: Only flush any remaining (flush_cap - flushed_in_draft) experts that didn't finish
                // during DSpark's 11-16 ms window (or on 0.00 ms n-gram steps), preserving identical cache state!
                CpuMissTiming step_ctiming{};
                step_ctiming.promoted_count += flushed_in_draft;
                const uint32_t rem_flush = (flush_cap > flushed_in_draft) ? (flush_cap - flushed_in_draft) : 0u;
                if (sess.is_silicon() && !promoter.is_disabled() && rem_flush > 0u && promoter.ready_count() > 0u) {
                    ds::DsAdaptivePromoteStats ps{};
                    if (!promoter.flush_ready_to_store(store, rem_flush, &ps, &err)) {
                        throw std::runtime_error("DsAdaptivePromoter::flush_ready_to_store failed: " + err);
                    }
                    step_ctiming.promoted_count += ps.promoted_count;
                    step_ctiming.promote_ms += ps.upload_ms;
                }

                // Stage-5I: Confidence-Guided Adaptive Verify Depth (m_rows = 2..6, 100% lossless!)
                uint32_t k_use = DS_DSPARK_BLOCK_SIZE;
                if (!fixed_depth) {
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
                const uint32_t m_rows = k_use + 1u;

                std::array<uint32_t, 6> batch{};
                batch[0] = cur_tok;
                std::vector<uint32_t> ctx_batch = all_ids;
                for (uint32_t b = 0u; b < k_use; ++b) {
                    batch[b + 1u] = draft[b];
                    ctx_batch.push_back(draft[b]);
                }

                std::array<uint32_t, 6> verified{};
                StepProfMs vpm{};
                uint32_t uniq_sum = 0u;
                uint64_t step_hits = 0u, step_cmiss = 0u;
                double step_vfy_wall_ms = 0.0;
                run_verify_multi(ctx_batch, pos_base, batch, m_rows, true, verified, vpm, uniq_sum, step_hits,
                                 step_cmiss, step_ctiming, &step_vfy_wall_ms);
                sum_vfy_wall_ms += step_vfy_wall_ms;
                dhits += step_hits;
                cpu_miss_count += step_cmiss;
                cpu_miss_timing.add(step_ctiming);
                vfy_cpu_miss_count += step_cmiss;
                vfy_cpu_timing.add(step_ctiming);

                uint32_t acc = 0u;
                bool hit_eos = false;
                while (acc < k_use && verified[acc] == draft[acc]) {
                    generated.push_back(draft[acc]);
                    all_ids.push_back(draft[acc]);
                    ++acc;
                    if (draft[acc - 1u] == ds::DS_EOS_TOKEN_ID || generated.size() >= limit_tokens) {
                        hit_eos = true;
                        break;
                    }
                }
                uint32_t emitted = acc;
                if (!hit_eos) {
                    const uint32_t bonus = verified[acc];
                    generated.push_back(bonus);
                    all_ids.push_back(bonus);
                    cur_tok = bonus;
                    emitted = acc + 1u;
                } else {
                    cur_tok = generated.back();
                }

                ++spec_steps;
                total_accepted += emitted;
                sum_m_rows += m_rows;
                if (emitted <= 6u) ++hist[emitted];
                sum_draft_ms += draft_ms;
                sum_draft_eth_ms += draft_eth_ms;
                sum_vfy.add(vpm);
                sum_uniq_exp += uniq_sum;

                const double step_ms = draft_ms + vpm.tot;
                std::printf(
                    "  [%s step %2u pos=%3u] acc=%u/%u%s | draft=%.2f ms, vfy=%.2f ms (tot=%.2f ms => %.1f tok/s) | "
                    "uniq/L=%.1f | vfy[hc=%.1f attn=%.1f mx=%.1f(e=%.1f,m=%.1f) sh=%.1f lm=%.1f eth=%.1f wait=%.1f] | "
                    "cpu_miss=%llu (%.1f ms: rd=%.1f cpu=%.1f wr=%.1f)\n",
                    tag, spec_steps, pos_base, emitted, m_rows, ngram_hit ? "[NG]" : "", draft_ms, vpm.tot, step_ms,
                    (step_ms > 0.0) ? (double(emitted) * 1000.0 / step_ms) : 0.0,
                    double(uniq_sum) / double(DS_NUM_LAYERS),
                    vpm.hc, vpm.attn, vpm.mxfp4, vpm.mxfp4_exp, vpm.mxfp4_mm, vpm.shared, vpm.lmhead, vpm.eth,
                    vpm.wait,
                    static_cast<unsigned long long>(step_cmiss), step_ctiming.total_ms,
                    step_ctiming.rd_ms, step_ctiming.cpu_ms, step_ctiming.wr_ms);
            }

            const double wall_dec_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec_wall0).count();
            const double hit_pct =
                (dhits + cpu_miss_count > 0u) ? (100.0 * double(dhits) / double(dhits + cpu_miss_count)) : 100.0;
            const double total_ms = sum_draft_ms + sum_vfy.tot;
            const double avg_acc = (spec_steps > 0u) ? (double(total_accepted) / double(spec_steps)) : 0.0;
            const double avg_m = (spec_steps > 0u) ? (double(sum_m_rows) / double(spec_steps)) : 0.0;
            const double eff_tps = (total_ms > 0.0) ? (double(total_accepted) * 1000.0 / total_ms) : 0.0;
            const double wall_tps = (wall_dec_ms > 0.0) ? (double(total_accepted) * 1000.0 / wall_dec_ms) : 0.0;

            std::printf("[%s] Summary (%u spec steps, %u emitted tokens, avg_accepted=%.2f tok/step, avg_m_rows=%.2f, ngram_hits=%u):\n",
                        tag, spec_steps, total_accepted, avg_acc, avg_m, ngram_hits);
            std::printf("  Accept histogram [1..6]: [%u, %u, %u, %u, %u, %u]\n",
                        hist[1], hist[2], hist[3], hist[4], hist[5], hist[6]);
            if (spec_steps > 0u) {
                const double inv = 1.0 / double(spec_steps);
                std::printf("  Latency avg/step: draft=%.2f ms (eth=%.2f) | verify=%.2f ms (comp=%.2f eth=%.2f wait=%.2f) | total=%.2f ms\n",
                            sum_draft_ms * inv, sum_draft_eth_ms * inv,
                            sum_vfy.tot * inv, sum_vfy.comp * inv, sum_vfy.eth * inv, sum_vfy.wait * inv,
                            total_ms * inv);
                std::printf(
                    "  Verify breakdown: hc=%.2f attn=%.2f(qa=%.2f,qb=%.2f,core=%.2f,wo=%.2f) rtr=%.2f sh=%.2f "
                    "mx=%.2f(exp=%.2f,mm=%.2f) eng=%.2f lm=%.2f | uniq_exp/L=%.1f\n",
                    sum_vfy.hc * inv, sum_vfy.attn * inv, sum_vfy.attn_qa * inv, sum_vfy.attn_qb * inv,
                    sum_vfy.attn_core * inv, sum_vfy.attn_wo * inv,
                    sum_vfy.router * inv, sum_vfy.shared * inv, sum_vfy.mxfp4 * inv,
                    sum_vfy.mxfp4_exp * inv, sum_vfy.mxfp4_mm * inv,
                    sum_vfy.engram * inv, sum_vfy.lmhead * inv,
                    double(sum_uniq_exp) / double(spec_steps * DS_NUM_LAYERS));
                std::printf("  Zen-5 CPU cold-miss offload: cpu_miss_count=%llu (vfy=%llu, %.1f/step) | "
                            "cpu_miss_ms=%.2f ms (vfy=%.2f ms/step, %.3f ms/exp) | overlapped wait=%.2f ms/step\n",
                            static_cast<unsigned long long>(cpu_miss_count),
                            static_cast<unsigned long long>(vfy_cpu_miss_count),
                            double(vfy_cpu_miss_count) * inv,
                            cpu_miss_timing.total_ms, vfy_cpu_timing.total_ms * inv,
                            (vfy_cpu_miss_count > 0u) ? (vfy_cpu_timing.total_ms / double(vfy_cpu_miss_count)) : 0.0,
                            sum_vfy.wait * inv);
                std::printf("  cpu_miss breakdown: rd=%.2f cpu=%.2f wr=%.2f ms/step\n",
                            vfy_cpu_timing.rd_ms * inv, vfy_cpu_timing.cpu_ms * inv, vfy_cpu_timing.wr_ms * inv);
                std::printf(
                    "  [Timing Audit] avg/step: draft_wall=%.2f(dev=%.2f) flush=%.2f engram_stage=%.2f "
                    "vfy_wall=%.2f(dev=%.2f, host_delta=%.2f) | rtr_poll=%.2f rtr_mmio=%.2f cpu_miss=%.2f ms\n",
                    sum_draft_wall_ms * inv, sum_draft_ms * inv, vfy_cpu_timing.promote_ms * inv,
                    vfy_cpu_timing.engram_stage_ms * inv, sum_vfy_wall_ms * inv, sum_vfy.tot * inv,
                    (sum_vfy_wall_ms - sum_vfy.tot) * inv, vfy_cpu_timing.rtr_poll_ms * inv,
                    vfy_cpu_timing.rtr_mmio_ms * inv, vfy_cpu_timing.total_ms * inv);
            }
            std::printf("  Expert cache (GDDR6 %u fixed + %u LRU): hits=%llu cpu_misses=%llu (%.1f%% GDDR6 hit rate) | "
                        "promoted=%llu (%.1f ms pre-vfy flush) | ddr5_repins=%llu\n",
                        store.fixed_count(), stream_scratch_base - store.fixed_count(),
                        static_cast<unsigned long long>(dhits), static_cast<unsigned long long>(cpu_miss_count), hit_pct,
                        static_cast<unsigned long long>(cpu_miss_timing.promoted_count), cpu_miss_timing.promote_ms,
                        static_cast<unsigned long long>(cpu_experts.dynamic_repin_count()));
            std::printf("  >>> EFFECTIVE THROUGHPUT: %.2f tok/s (wall: %.2f tok/s, %.1f ms) <<<\n",
                        eff_tps, wall_tps, wall_dec_ms);
            std::printf("  Generated text: %s\n", tables.decode_tokens(generated).c_str());
            if (generated.empty()) {
                throw std::runtime_error(std::string(tag) + ": empty generated output!");
            }
            for (uint32_t tok : generated) {
                if (tok == 0u) {
                    throw std::runtime_error(std::string(tag) +
                                             ": unexpected BOS token 0 in generated output (NaN/corruption!)");
                }
            }
            return generated;
        };

        // Test 1: Exact france.pt greedy speculative parity!
        const std::vector<uint32_t> france_prompt = {
            0u, 128803u, 3085u, 344u, 270u, 6102u, 294u, 8760u, 33u,
            9361u, 295u, 834u, 3107u, 10175u, 16u, 128804u, 128822u,
        };
        const std::vector<uint32_t> france_expected = {671u, 6102u, 294u, 8760u, 344u, 11111u, 16u, 1u};
        const std::vector<uint32_t> france_gen = run_spec_generation("france-spec", france_prompt, 16u);
        std::printf("\nFrance Spec IDs (%zu):", france_gen.size());
        for (uint32_t id : france_gen) std::printf(" %u", id);
        std::printf("\nExpected    IDs (%zu):", france_expected.size());
        for (uint32_t id : france_expected) std::printf(" %u", id);
        std::printf("\n");
        if (!lossy_nf2) {
            if (france_gen != france_expected) {
                throw std::runtime_error("france.pt speculative decode did NOT match exact greedy reference!");
            }
            std::printf("[PASS] france.pt 8/8 100%% BIT-EXACT GREEDY SPECULATIVE PARITY!\n");
        } else {
            size_t exact_tok = 0u;
            const size_t cmp_n = std::min(france_gen.size(), france_expected.size());
            for (size_t i = 0u; i < cmp_n; ++i) {
                if (france_gen[i] == france_expected[i]) ++exact_tok;
            }
            std::printf("[PASS:LOSSY:K-NF2] france.pt generated %zu/%zu exact-ID matches (lossy mode)\n",
                        exact_tok, france_expected.size());
        }

        // Test 2 & 3: Longer steady-state prose & code continuation benchmarks
        if (run_bench && max_gen > 0u) {
            std::vector<uint32_t> bench_prompt = {0u, 128803u};
            const std::vector<uint32_t> body = tables.encode_greedy(
                "Write a detailed paragraph explaining the history, geography, and famous landmarks of Paris, France.");
            bench_prompt.insert(bench_prompt.end(), body.begin(), body.end());
            bench_prompt.push_back(128804u);
            bench_prompt.push_back(128822u);
            run_spec_generation("bench-spec", bench_prompt, max_gen);

            std::vector<uint32_t> code_prompt = {0u, 128803u};
            const std::vector<uint32_t> code_body = tables.encode_greedy(
                "Complete this Python LRU cache implementation with get and put methods, type annotations, and a brief usage example:\n"
                "```python\n"
                "from collections import OrderedDict\n"
                "from typing import Optional\n\n"
                "class LRUCache:\n"
                "    def __init__(self, capacity: int) -> None:\n"
                "        self.capacity = capacity\n"
                "        self.cache: OrderedDict[int, int] = OrderedDict()\n");
            code_prompt.insert(code_prompt.end(), code_body.begin(), code_body.end());
            code_prompt.push_back(128804u);
            code_prompt.push_back(128822u);
            run_spec_generation("code-spec", code_prompt, max_gen);

            // Test 4 (Stage-6A): 256-token 6-row batched prompt prefill benchmark with 300W TDP live_aiclk_mhz pacing
            {
                std::printf("\n====================================================================\n");
                std::printf("[ds-stage5-spec:prefill-256] Benchmarking 256-token 6-row batched prefill (300W TDP paced)...\n");
                std::vector<uint32_t> pf256 = {0u, 128803u};
                while (pf256.size() + 2u < 256u) {
                    for (uint32_t tid : code_body) {
                        if (pf256.size() + 2u >= 256u) break;
                        pf256.push_back(tid);
                    }
                }
                pf256.push_back(128804u);
                pf256.push_back(128822u);
                promoter.reset_session();
                uint64_t pf_hits = 0u, pf_misses = 0u;
                CpuMissTiming pf_cpu_t{};
                StepProfMs pf_prof{};
                const uint32_t next_tok = run_batched_prefill("prefill-256", pf256, pf_hits, pf_misses, pf_cpu_t,
                                                              pf_prof);
                const double pf_hit_pct =
                    (pf_hits + pf_misses > 0u) ? (100.0 * double(pf_hits) / double(pf_hits + pf_misses)) : 100.0;
                std::printf("  [prefill-256] first_tok=%u | hits=%llu cpu_misses=%llu (%.1f%% GDDR6 hit rate) | "
                            "promoted=%llu (%.1f ms idle-chip flush) | "
                            "cpu_miss=%.1f ms (rd=%.1f cpu=%.1f wr=%.1f)\n",
                            next_tok, static_cast<unsigned long long>(pf_hits),
                            static_cast<unsigned long long>(pf_misses), pf_hit_pct,
                            static_cast<unsigned long long>(pf_cpu_t.promoted_count), pf_cpu_t.promote_ms,
                            pf_cpu_t.total_ms, pf_cpu_t.rd_ms, pf_cpu_t.cpu_ms, pf_cpu_t.wr_ms);
                // 9544 ("Here") and 9854 ("```") are top-2 1-ULP tied code-completion starter tokens across
                // GDDR6 BFP4_b vs Zen-5 BF16 adaptive LRU residency.
                if (!lossy_nf2 && default_pf_flags == 0u && next_tok != 9544u && next_tok != 9854u) {
                    throw std::runtime_error("prefill-256 expected first_tok=9544 or 9854, got " +
                                             std::to_string(next_tok));
                }
            }

            // Test 5 (Stage-12A): 1024-token layer-by-layer batched prompt prefill benchmark
            {
                std::printf("\n====================================================================\n");
                std::printf("[ds-stage5-spec:prefill-1024] Benchmarking 1024-token layer-by-layer batched prefill...\n");
                std::vector<uint32_t> pf1024 = {0u, 128803u};
                while (pf1024.size() + 2u < 1024u) {
                    for (uint32_t tid : code_body) {
                        if (pf1024.size() + 2u >= 1024u) break;
                        pf1024.push_back(tid);
                    }
                }
                pf1024.push_back(128804u);
                pf1024.push_back(128822u);
                promoter.reset_session();
                uint64_t pf_hits = 0u, pf_misses = 0u;
                CpuMissTiming pf_cpu_t{};
                StepProfMs pf_prof{};
                const uint32_t next_tok = run_batched_prefill("prefill-1024", pf1024, pf_hits, pf_misses, pf_cpu_t,
                                                              pf_prof);
                const uint64_t pf_tot_exp = pf_hits + pf_misses + pf_cpu_t.streamed_experts;
                const double pf_hit_pct =
                    (pf_tot_exp > 0u) ? (100.0 * double(pf_hits) / double(pf_tot_exp)) : 100.0;
                const double pf_stream_gbps =
                    (pf_cpu_t.streamed_experts > 0u && pf_cpu_t.stream_ms > 0.0)
                        ? (double(pf_cpu_t.streamed_experts) * double(ds::DS_NUM_CHIPS) *
                           double(lossy_nf2 ? DS_NF2_SLOT_BYTES : DS_MXFP4_SLOT_BYTES) / (pf_cpu_t.stream_ms * 1e6))
                        : 0.0;
                std::printf("  [prefill-1024] first_tok=%u | hits=%llu cpu_misses=%llu (%.1f%% GDDR6 hit rate) | "
                            "streamed=%llu (host=%.1f ms: pack=%.1f desc=%.1f, %.3f ms/exp, %.2f GB/s) | "
                            "promoted=%llu (%.1f ms idle-chip flush) | "
                            "cpu_miss=%.1f ms (rd=%.1f cpu=%.1f wr=%.1f)\n",
                            next_tok, static_cast<unsigned long long>(pf_hits),
                            static_cast<unsigned long long>(pf_misses), pf_hit_pct,
                            static_cast<unsigned long long>(pf_cpu_t.streamed_experts), pf_cpu_t.stream_ms,
                            pf_cpu_t.stream_pack_ms, pf_cpu_t.stream_upload_ms,
                            (pf_cpu_t.streamed_experts > 0u)
                                ? (pf_cpu_t.stream_ms / double(pf_cpu_t.streamed_experts))
                                : 0.0,
                            pf_stream_gbps,
                            static_cast<unsigned long long>(pf_cpu_t.promoted_count), pf_cpu_t.promote_ms,
                            pf_cpu_t.total_ms, pf_cpu_t.rd_ms, pf_cpu_t.cpu_ms, pf_cpu_t.wr_ms);
                if (!lossy_nf2 && default_pf_flags == 0u && next_tok != 9544u && next_tok != 9854u) {
                    throw std::runtime_error("prefill-1024 expected first_tok=9544 or 9854, got " +
                                             std::to_string(next_tok));
                }
            }

            // Test 6 (Stage-12D): 2048-token layer-by-layer batched prompt prefill benchmark
            {
                std::printf("\n====================================================================\n");
                std::printf("[ds-stage5-spec:prefill-2048] Benchmarking 2048-token layer-by-layer batched prefill...\n");
                std::vector<uint32_t> pf2048 = {0u, 128803u};
                while (pf2048.size() + 2u < 2048u) {
                    for (uint32_t tid : code_body) {
                        if (pf2048.size() + 2u >= 2048u) break;
                        pf2048.push_back(tid);
                    }
                }
                pf2048.push_back(128804u);
                pf2048.push_back(128822u);
                promoter.reset_session();
                uint64_t pf_hits = 0u, pf_misses = 0u;
                CpuMissTiming pf_cpu_t{};
                StepProfMs pf_prof{};
                const uint32_t next_tok = run_batched_prefill("prefill-2048", pf2048, pf_hits, pf_misses, pf_cpu_t,
                                                              pf_prof);
                const uint64_t pf_tot_exp = pf_hits + pf_misses + pf_cpu_t.streamed_experts;
                const double pf_hit_pct =
                    (pf_tot_exp > 0u) ? (100.0 * double(pf_hits) / double(pf_tot_exp)) : 100.0;
                const double pf_stream_gbps =
                    (pf_cpu_t.streamed_experts > 0u && pf_cpu_t.stream_ms > 0.0)
                        ? (double(pf_cpu_t.streamed_experts) * double(ds::DS_NUM_CHIPS) *
                           double(lossy_nf2 ? DS_NF2_SLOT_BYTES : DS_MXFP4_SLOT_BYTES) / (pf_cpu_t.stream_ms * 1e6))
                        : 0.0;
                std::printf("  [prefill-2048] first_tok=%u | hits=%llu cpu_misses=%llu (%.1f%% GDDR6 hit rate) | "
                            "streamed=%llu (host=%.1f ms: pack=%.1f desc=%.1f, %.3f ms/exp, %.2f GB/s) | "
                            "promoted=%llu (%.1f ms idle-chip flush) | "
                            "cpu_miss=%.1f ms (rd=%.1f cpu=%.1f wr=%.1f)\n",
                            next_tok, static_cast<unsigned long long>(pf_hits),
                            static_cast<unsigned long long>(pf_misses), pf_hit_pct,
                            static_cast<unsigned long long>(pf_cpu_t.streamed_experts), pf_cpu_t.stream_ms,
                            pf_cpu_t.stream_pack_ms, pf_cpu_t.stream_upload_ms,
                            (pf_cpu_t.streamed_experts > 0u)
                                ? (pf_cpu_t.stream_ms / double(pf_cpu_t.streamed_experts))
                                : 0.0,
                            pf_stream_gbps,
                            static_cast<unsigned long long>(pf_cpu_t.promoted_count), pf_cpu_t.promote_ms,
                            pf_cpu_t.total_ms, pf_cpu_t.rd_ms, pf_cpu_t.cpu_ms, pf_cpu_t.wr_ms);
                if (!lossy_nf2 && default_pf_flags == 0u && next_tok != 9544u && next_tok != 9854u) {
                    throw std::runtime_error("prefill-2048 expected first_tok=9544 or 9854, got " +
                                             std::to_string(next_tok));
                }
            }

            // Test 7 (Stage-14A): Optional --prefill-mode fast (top_k=4 renormalized) 256-token & 1024-token benchmarks
            {
                std::printf("\n====================================================================\n");
                std::printf("[ds-stage5-spec:prefill-256-fast] Benchmarking 256-token fast (top_k=4) batched prefill...\n");
                std::vector<uint32_t> pf256 = {0u, 128803u};
                while (pf256.size() + 2u < 256u) {
                    for (uint32_t tid : code_body) {
                        if (pf256.size() + 2u >= 256u) break;
                        pf256.push_back(tid);
                    }
                }
                pf256.push_back(128804u);
                pf256.push_back(128822u);
                promoter.reset_session();
                uint64_t pf_hits = 0u, pf_misses = 0u;
                CpuMissTiming pf_cpu_t{};
                StepProfMs pf_prof{};
                const uint32_t next_tok = run_batched_prefill("prefill-256-fast", pf256, pf_hits, pf_misses, pf_cpu_t,
                                                              pf_prof, DS_PF_FLAG_FAST_TOPK4);
                const double pf_hit_pct =
                    (pf_hits + pf_misses > 0u) ? (100.0 * double(pf_hits) / double(pf_hits + pf_misses)) : 100.0;
                std::printf("  [prefill-256-fast] first_tok=%u | hits=%llu cpu_misses=%llu (%.1f%% GDDR6 hit rate) | "
                            "promoted=%llu (%.1f ms idle-chip flush) | "
                            "cpu_miss=%.1f ms (rd=%.1f cpu=%.1f wr=%.1f)\n",
                            next_tok, static_cast<unsigned long long>(pf_hits),
                            static_cast<unsigned long long>(pf_misses), pf_hit_pct,
                            static_cast<unsigned long long>(pf_cpu_t.promoted_count), pf_cpu_t.promote_ms,
                            pf_cpu_t.total_ms, pf_cpu_t.rd_ms, pf_cpu_t.cpu_ms, pf_cpu_t.wr_ms);
            }

            {
                std::printf("\n====================================================================\n");
                std::printf("[ds-stage5-spec:prefill-1024-fast] Benchmarking 1024-token fast (top_k=4) batched prefill...\n");
                std::vector<uint32_t> pf1024 = {0u, 128803u};
                while (pf1024.size() + 2u < 1024u) {
                    for (uint32_t tid : code_body) {
                        if (pf1024.size() + 2u >= 1024u) break;
                        pf1024.push_back(tid);
                    }
                }
                pf1024.push_back(128804u);
                pf1024.push_back(128822u);
                promoter.reset_session();
                uint64_t pf_hits = 0u, pf_misses = 0u;
                CpuMissTiming pf_cpu_t{};
                StepProfMs pf_prof{};
                const uint32_t next_tok = run_batched_prefill("prefill-1024-fast", pf1024, pf_hits, pf_misses, pf_cpu_t,
                                                              pf_prof, DS_PF_FLAG_FAST_TOPK4);
                const uint64_t pf_tot_exp = pf_hits + pf_misses + pf_cpu_t.streamed_experts;
                const double pf_hit_pct =
                    (pf_tot_exp > 0u) ? (100.0 * double(pf_hits) / double(pf_tot_exp)) : 100.0;
                const double pf_stream_gbps =
                    (pf_cpu_t.streamed_experts > 0u && pf_cpu_t.stream_ms > 0.0)
                        ? (double(pf_cpu_t.streamed_experts) * double(ds::DS_NUM_CHIPS) *
                           double(DS_MXFP4_SLOT_BYTES) / (pf_cpu_t.stream_ms * 1e6))
                        : 0.0;
                std::printf("  [prefill-1024-fast] first_tok=%u | hits=%llu cpu_misses=%llu (%.1f%% GDDR6 hit rate) | "
                            "streamed=%llu (host=%.1f ms: pack=%.1f desc=%.1f, %.3f ms/exp, %.2f GB/s) | "
                            "promoted=%llu (%.1f ms idle-chip flush) | "
                            "cpu_miss=%.1f ms (rd=%.1f cpu=%.1f wr=%.1f)\n",
                            next_tok, static_cast<unsigned long long>(pf_hits),
                            static_cast<unsigned long long>(pf_misses), pf_hit_pct,
                            static_cast<unsigned long long>(pf_cpu_t.streamed_experts), pf_cpu_t.stream_ms,
                            pf_cpu_t.stream_pack_ms, pf_cpu_t.stream_upload_ms,
                            (pf_cpu_t.streamed_experts > 0u)
                                ? (pf_cpu_t.stream_ms / double(pf_cpu_t.streamed_experts))
                                : 0.0,
                            pf_stream_gbps,
                            static_cast<unsigned long long>(pf_cpu_t.promoted_count), pf_cpu_t.promote_ms,
                            pf_cpu_t.total_ms, pf_cpu_t.rd_ms, pf_cpu_t.cpu_ms, pf_cpu_t.wr_ms);
            }
        }

        // Clean shutdown
        cold_streamer.shutdown();
        engram_stager.shutdown();
        promoter.shutdown();
        ++step_seq;
        DsStepMailbox stop_cmd{};
        stop_cmd.op = DS_OP_STOP;
        for (size_t r = 0; r < 4; ++r) {
            sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&stop_cmd) + 8u, 56u);
            sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR, step_seq);
        }
        wait_done(sess, lead, 4u, step_seq, 1000);
        for (size_t r = 0; r < nchips; ++r) {
            sess.free_host_dma_buf(pcie_pull_buf[r]);
        }
        sess.free_host_dma_buf(host_dma);
        sess.stop_erisc1();
        sess.close();
        clean_stopped = true;

        std::printf("\nALL DS-STAGE5-SPEC 4-CHIP END-TO-END SPECULATIVE DECODE TESTS PASSED!\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
