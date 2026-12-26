// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ds_cpu_experts.h"
#include "ds_safetensors.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace ds {

namespace {

constexpr uint32_t kWidth = DS_WIDTH;              // 5120
constexpr uint32_t kInner = DS_MOE_INTERMEDIATE;   // 2304
constexpr uint32_t kWidthNib = kWidth / 2u;        // 2560 bytes/row
constexpr uint32_t kWidthSc = kWidth / 32u;        // 160 scales/row
constexpr uint32_t kInnerNib = kInner / 2u;        // 1152 bytes/row
constexpr uint32_t kInnerSc = kInner / 32u;        // 72 scales/row
constexpr uint32_t kMaxRows = 8u;
constexpr uint32_t kMaxTasks = 48u;
constexpr uint32_t kP1Chunk = 64u;                 // 2304 / 64 = 36 chunks/expert
constexpr uint32_t kP1ChunksPerExpert = kInner / kP1Chunk;
constexpr uint32_t kP2Chunk = 64u;                 // 5120 / 64 = 80 chunks
constexpr uint32_t kP2Chunks = kWidth / kP2Chunk;

// Raw safetensors OCP MXFP4 E2M1 + E8M0 (bias 127) -> BF16 lookup table.
// Twice repeated (32 entries) so _mm512_permutexvar_epi16 can look up 32 4-bit codes in 1 instruction.
struct Mxfp4Values {
    alignas(64) uint16_t of[256][32];

    Mxfp4Values() noexcept {
        static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        for (int sc = 0; sc < 256; ++sc) {
            const float s = std::ldexp(1.0f, sc - 127);
            for (int code = 0; code < 32; ++code) {
                const int mag = code & 7;
                const float v = (mag == 0) ? 0.0f : (((code & 8) ? -kMag[mag] : kMag[mag]) * s);
                uint32_t u = 0u;
                std::memcpy(&u, &v, sizeof(u));
                u += 0x7FFFu + ((u >> 16u) & 1u);
                of[sc][code] = static_cast<uint16_t>(u >> 16u);
            }
        }
    }
};

const Mxfp4Values kValues;

struct ExpertPtrs {
    const uint8_t *w1_nib = nullptr;
    const uint8_t *w1_sc = nullptr;
    const uint8_t *w3_nib = nullptr;
    const uint8_t *w3_sc = nullptr;
    const uint8_t *w2_nib = nullptr;
    const uint8_t *w2_sc = nullptr;
};

struct ActiveTask {
    ExpertPtrs ptrs{};
    uint32_t active_rows = 0u;
    uint32_t row_idx[kMaxRows]{};
    float row_w[kMaxRows]{};
    uint32_t hidden_base = 0u; // index into shared hidden buffer (in units of kInner BF16)
};

inline __m512i load_mxfp4_32(const uint8_t *nib16, uint8_t scale) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(nib16));
    const __m512i bytes = _mm512_cvtepu8_epi32(raw);
    const __m512i codes = _mm512_ternarylogic_epi32(
        bytes, _mm512_slli_epi32(bytes, 12), _mm512_set1_epi32(0x000F000F), 0xA8);
    return _mm512_permutexvar_epi16(codes, _mm512_load_si512(kValues.of[scale]));
}

inline __m512 dpbf16_acc(__m512 acc, __m512i a, __m512i b) noexcept {
    return _mm512_dpbf16_ps(acc, reinterpret_cast<__m512bh>(a), reinterpret_cast<__m512bh>(b));
}

// Dot product of 1 MXFP4 weight row of length `KBlocks * 32` against `N` BF16 input vectors.
template <uint32_t N, uint32_t KBlocks>
inline void dot_row_n(const uint8_t *nib_row, const uint8_t *sc_row, const uint16_t *const *xs,
                      float *out_n) noexcept {
    constexpr uint32_t kChains = (N == 1u) ? 4u : ((N == 2u) ? 2u : 1u);
    __m512 acc[N][kChains];
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t c = 0u; c < kChains; ++c) {
            acc[n][c] = _mm512_setzero_ps();
        }
    }

    for (uint32_t k = 0u; k < KBlocks; ++k) {
        const __m512i w = load_mxfp4_32(nib_row + k * 16u, sc_row[k]);
        for (uint32_t n = 0u; n < N; ++n) {
            const __m512i xv = _mm512_loadu_si512(xs[n] + k * 32u);
            acc[n][k % kChains] = dpbf16_acc(acc[n][k % kChains], w, xv);
        }
    }

    for (uint32_t n = 0u; n < N; ++n) {
        __m512 sum = acc[n][0];
        for (uint32_t c = 1u; c < kChains; ++c) {
            sum = _mm512_add_ps(sum, acc[n][c]);
        }
        out_n[n] = _mm512_reduce_add_ps(sum);
    }
}

template <uint32_t KBlocks>
inline void dot_row_dispatch(const uint8_t *nib_row, const uint8_t *sc_row, const uint16_t *const *xs,
                             uint32_t n_rows, float *out_n) noexcept {
    switch (n_rows) {
        case 1u: dot_row_n<1u, KBlocks>(nib_row, sc_row, xs, out_n); break;
        case 2u: dot_row_n<2u, KBlocks>(nib_row, sc_row, xs, out_n); break;
        case 3u: dot_row_n<3u, KBlocks>(nib_row, sc_row, xs, out_n); break;
        case 4u: dot_row_n<4u, KBlocks>(nib_row, sc_row, xs, out_n); break;
        case 5u: dot_row_n<5u, KBlocks>(nib_row, sc_row, xs, out_n); break;
        case 6u: dot_row_n<6u, KBlocks>(nib_row, sc_row, xs, out_n); break;
        case 7u: dot_row_n<7u, KBlocks>(nib_row, sc_row, xs, out_n); break;
        default: dot_row_n<8u, KBlocks>(nib_row, sc_row, xs, out_n); break;
    }
}

inline void prefetch_row(const uint8_t *p, uint32_t bytes) noexcept {
    for (uint32_t i = 0u; i < bytes; i += 64u) {
        _mm_prefetch(reinterpret_cast<const char *>(p + i), _MM_HINT_T1);
    }
}

inline float f32_silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

struct JobState {
    const uint16_t *h_norm_bf16 = nullptr;
    float *out_f32 = nullptr;
    uint32_t m_rows = 0u;
    uint32_t num_active = 0u;
    uint32_t total_p1_chunks = 0u;
    ActiveTask tasks[kMaxTasks]{};
    uint16_t *hidden_buf = nullptr; // [total_pairs * kInner]

    alignas(64) std::atomic<uint32_t> next_p1{0u};
    alignas(64) std::atomic<uint32_t> done_p1{0u};
    alignas(64) std::atomic<uint32_t> next_p2{0u};
    alignas(64) std::atomic<uint32_t> done_p2{0u};
};

void run_p1_chunk(const JobState &job, uint32_t chunk_global) noexcept {
    const uint32_t t_idx = chunk_global / kP1ChunksPerExpert;
    const uint32_t o0 = (chunk_global - t_idx * kP1ChunksPerExpert) * kP1Chunk;
    const ActiveTask &task = job.tasks[t_idx];
    const uint32_t nr = task.active_rows;

    const uint16_t *xs[kMaxRows];
    for (uint32_t n = 0u; n < nr; ++n) {
        xs[n] = job.h_norm_bf16 + size_t(task.row_idx[n]) * kWidth;
    }

    alignas(64) float h_tmp[kMaxRows][kP1Chunk];
    for (uint32_t j = 0u; j < kP1Chunk; ++j) {
        const uint32_t o = o0 + j;
        if (j + 1u < kP1Chunk) {
            prefetch_row(task.ptrs.w1_nib + size_t(o + 1u) * kWidthNib, kWidthNib);
            prefetch_row(task.ptrs.w3_nib + size_t(o + 1u) * kWidthNib, kWidthNib);
        }
        float g_vals[kMaxRows];
        float u_vals[kMaxRows];
        dot_row_dispatch<kWidthSc>(task.ptrs.w1_nib + size_t(o) * kWidthNib,
                                   task.ptrs.w1_sc + size_t(o) * kWidthSc, xs, nr, g_vals);
        dot_row_dispatch<kWidthSc>(task.ptrs.w3_nib + size_t(o) * kWidthNib,
                                   task.ptrs.w3_sc + size_t(o) * kWidthSc, xs, nr, u_vals);
        for (uint32_t n = 0u; n < nr; ++n) {
            const float gv = std::min(g_vals[n], DS_SWIGLU_LIMIT);
            const float uv = std::clamp(u_vals[n], -DS_SWIGLU_LIMIT, DS_SWIGLU_LIMIT);
            h_tmp[n][j] = f32_silu(gv) * uv * task.row_w[n];
        }
    }

    for (uint32_t n = 0u; n < nr; ++n) {
        uint16_t *dst = job.hidden_buf + size_t(task.hidden_base + n) * kInner + o0;
        for (uint32_t j = 0u; j < kP1Chunk; j += 16u) {
            const __m512 v = _mm512_load_ps(h_tmp[n] + j);
            const __m256bh bh = _mm512_cvtneps_pbh(v);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + j), reinterpret_cast<__m256i>(bh));
        }
    }
}

void run_p2_chunk(const JobState &job, uint32_t chunk_idx) noexcept {
    const uint32_t o0 = chunk_idx * kP2Chunk;
    alignas(64) float acc[kMaxRows][kP2Chunk];
    for (uint32_t r = 0u; r < job.m_rows; ++r) {
        std::memset(acc[r], 0, sizeof(acc[r]));
    }

    for (uint32_t t = 0u; t < job.num_active; ++t) {
        const ActiveTask &task = job.tasks[t];
        const uint32_t nr = task.active_rows;
        const uint16_t *hs[kMaxRows];
        for (uint32_t n = 0u; n < nr; ++n) {
            hs[n] = job.hidden_buf + size_t(task.hidden_base + n) * kInner;
        }
        for (uint32_t j = 0u; j < kP2Chunk; ++j) {
            const uint32_t o = o0 + j;
            if (j + 1u < kP2Chunk) {
                prefetch_row(task.ptrs.w2_nib + size_t(o + 1u) * kInnerNib, kInnerNib);
            }
            float y_vals[kMaxRows];
            dot_row_dispatch<kInnerSc>(task.ptrs.w2_nib + size_t(o) * kInnerNib,
                                       task.ptrs.w2_sc + size_t(o) * kInnerSc, hs, nr, y_vals);
            for (uint32_t n = 0u; n < nr; ++n) {
                acc[task.row_idx[n]][j] += y_vals[n];
            }
        }
    }

    for (uint32_t r = 0u; r < job.m_rows; ++r) {
        std::memcpy(job.out_f32 + size_t(r) * kWidth + o0, acc[r], sizeof(acc[r]));
    }
}

void execute_job_worker(JobState &job) noexcept {
    // Phase 1: w1 + w3 + SwiGLU across all active cold experts
    for (;;) {
        const uint32_t c = job.next_p1.fetch_add(1u, std::memory_order_relaxed);
        if (c >= job.total_p1_chunks) break;
        run_p1_chunk(job, c);
        job.done_p1.fetch_add(1u, std::memory_order_release);
    }
    while (job.done_p1.load(std::memory_order_acquire) < job.total_p1_chunks) {
        _mm_pause();
    }

    // Phase 2: w2 + direct row-major accumulation across output chunks [0..79]
    for (;;) {
        const uint32_t c = job.next_p2.fetch_add(1u, std::memory_order_relaxed);
        if (c >= kP2Chunks) break;
        run_p2_chunk(job, c);
        job.done_p2.fetch_add(1u, std::memory_order_release);
    }
}

} // namespace

struct DsCpuExperts::Impl {
    ExpertPtrs experts[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS]{};
    bool ready = false;
    uint32_t n_threads = 0u;

    std::vector<uint16_t> hidden_storage; // [kMaxTasks * kMaxRows * kInner]

    std::mutex call_mu;
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false;
    std::atomic<uint64_t> epoch{0u};
    JobState job{};
    std::vector<std::thread> workers;

    ~Impl() { stop_pool(); }

    void start_pool(uint32_t threads) {
        stop_pool();
        n_threads = std::max(1u, threads);
        hidden_storage.resize(size_t(kMaxTasks) * kMaxRows * kInner);
        stop = false;
        epoch.store(0u, std::memory_order_relaxed);
        // Spawn (n_threads - 1) background workers; caller thread also participates!
        workers.reserve(n_threads > 1u ? (n_threads - 1u) : 0u);
        for (uint32_t t = 1u; t < n_threads; ++t) {
            workers.emplace_back([this]() { worker_loop(); });
        }
    }

    void stop_pool() noexcept {
        if (workers.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            epoch.fetch_add(1u, std::memory_order_release);
        }
        cv.notify_all();
        for (auto &w : workers) {
            if (w.joinable()) w.join();
        }
        workers.clear();
    }

    void worker_loop() {
        uint64_t seen = 0u;
        for (;;) {
            // Brief spin (~0.5 ms) to avoid futex wakeup latency between consecutive layers.
            for (int spin = 0; spin < 25000 && epoch.load(std::memory_order_acquire) == seen; ++spin) {
                _mm_pause();
            }
            if (epoch.load(std::memory_order_acquire) == seen) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return stop || epoch.load(std::memory_order_acquire) != seen; });
                if (stop) return;
            } else if (stop) {
                return;
            }
            seen = epoch.load(std::memory_order_acquire);
            if (stop) return;
            execute_job_worker(job);
        }
    }
};

DsCpuExperts::DsCpuExperts() : impl_(std::make_unique<Impl>()) {}
DsCpuExperts::~DsCpuExperts() = default;

bool DsCpuExperts::init(const DsSafetensors &sf, uint32_t num_threads, std::string *err) {
    shutdown();
    if (!sf.is_open()) {
        if (err) *err = "DsCpuExperts::init: safetensors not open";
        return false;
    }

    char name[96];
    for (uint32_t l = 0u; l < DS_NUM_LAYERS; ++l) {
        for (uint32_t e = 0u; e < DS_NUM_ROUTED_EXPERTS; ++e) {
            auto find_req = [&](const char *suffix, size_t expected_bytes) -> const uint8_t * {
                std::snprintf(name, sizeof(name), "layers.%u.ffn.experts.%u.%s", l, e, suffix);
                const DsTensorView *tv = sf.find(name);
                if (!tv || tv->nbytes != expected_bytes) return nullptr;
                return tv->data;
            };
            ExpertPtrs &ep = impl_->experts[l][e];
            ep.w1_nib = find_req("w1.weight", DS_EXPERT_WEIGHT_BYTES);
            ep.w1_sc = find_req("w1.scale", DS_EXPERT_SCALE_BYTES);
            ep.w3_nib = find_req("w3.weight", DS_EXPERT_WEIGHT_BYTES);
            ep.w3_sc = find_req("w3.scale", DS_EXPERT_SCALE_BYTES);
            ep.w2_nib = find_req("w2.weight", DS_EXPERT_WEIGHT_BYTES);
            ep.w2_sc = find_req("w2.scale", DS_EXPERT_SCALE_BYTES);
            if (!ep.w1_nib || !ep.w1_sc || !ep.w3_nib || !ep.w3_sc || !ep.w2_nib || !ep.w2_sc) {
                if (err) {
                    *err = "DsCpuExperts::init: missing or invalid MXFP4 tensor for expert (" +
                           std::to_string(l) + ", " + std::to_string(e) + ")";
                }
                return false;
            }
        }
    }

    uint32_t threads = num_threads;
    if (threads == 0u) {
        const uint32_t hw = std::thread::hardware_concurrency();
        // On 8C/16T Zen 5 (Ryzen 7 9700X), 12 threads saturates DDR5 + AVX-512 while leaving headroom.
        threads = (hw >= 16u) ? 12u : std::max(1u, hw);
    }
    impl_->start_pool(threads);
    impl_->ready = true;
    return true;
}

void DsCpuExperts::shutdown() noexcept {
    if (impl_) {
        impl_->stop_pool();
        impl_->ready = false;
    }
}

bool DsCpuExperts::is_ready() const noexcept {
    return impl_ && impl_->ready;
}

uint32_t DsCpuExperts::num_threads() const noexcept {
    return impl_ ? impl_->n_threads : 0u;
}

void DsCpuExperts::compute_layer(uint32_t layer, const uint16_t *h_norm_bf16, uint32_t m_rows,
                                 const DsCpuExpertTask *tasks, uint32_t num_tasks, float *out_f32) const {
    if (!impl_ || !impl_->ready || layer >= DS_NUM_LAYERS || m_rows == 0u || m_rows > kMaxRows) {
        return;
    }
    if (num_tasks == 0u) {
        std::memset(out_f32, 0, size_t(m_rows) * kWidth * sizeof(float));
        return;
    }

    std::lock_guard<std::mutex> call_lk(impl_->call_mu);
    JobState &job = impl_->job;
    job.h_norm_bf16 = h_norm_bf16;
    job.out_f32 = out_f32;
    job.m_rows = m_rows;
    job.hidden_buf = impl_->hidden_storage.data();

    uint32_t n_act = 0u;
    uint32_t pair_cursor = 0u;
    for (uint32_t i = 0u; i < num_tasks && n_act < kMaxTasks; ++i) {
        const uint16_t eid = tasks[i].expert_id;
        if (eid >= DS_NUM_ROUTED_EXPERTS) continue;
        ActiveTask &at = job.tasks[n_act];
        at.active_rows = 0u;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            if (tasks[i].weights[r] != 0.0f) {
                at.row_idx[at.active_rows] = r;
                at.row_w[at.active_rows] = tasks[i].weights[r];
                ++at.active_rows;
            }
        }
        if (at.active_rows == 0u) continue;
        at.ptrs = impl_->experts[layer][eid];
        at.hidden_base = pair_cursor;
        pair_cursor += at.active_rows;
        ++n_act;
    }

    if (n_act == 0u) {
        std::memset(out_f32, 0, size_t(m_rows) * kWidth * sizeof(float));
        return;
    }

    job.num_active = n_act;
    job.total_p1_chunks = n_act * kP1ChunksPerExpert;
    job.next_p1.store(0u, std::memory_order_relaxed);
    job.done_p1.store(0u, std::memory_order_relaxed);
    job.next_p2.store(0u, std::memory_order_relaxed);
    job.done_p2.store(0u, std::memory_order_relaxed);

    if (!impl_->workers.empty()) {
        // Wake spinning/sleeping workers
        impl_->epoch.fetch_add(1u, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(impl_->mu);
        }
        impl_->cv.notify_all();
    }

    // Caller thread also executes chunks!
    execute_job_worker(job);

    // Wait for all Phase-2 chunks to finish
    while (job.done_p2.load(std::memory_order_acquire) < kP2Chunks) {
        _mm_pause();
    }
}

bool DsCpuExperts::compute_expert_ref_fp32(uint32_t layer, uint32_t expert_id, const uint16_t *x_bf16,
                                           float weight, float *out_f32) const {
    if (!impl_ || !impl_->ready || layer >= DS_NUM_LAYERS || expert_id >= DS_NUM_ROUTED_EXPERTS) {
        return false;
    }
    const ExpertPtrs &ep = impl_->experts[layer][expert_id];
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    auto decode_nib = [](uint8_t nib, float sc) noexcept -> float {
        const uint8_t mag = nib & 7u;
        if (mag == 0u) return 0.0f;
        const float v = kMag[mag] * sc;
        return (nib & 8u) ? -v : v;
    };

    std::vector<float> x_f32(kWidth);
    for (uint32_t i = 0u; i < kWidth; ++i) {
        x_f32[i] = DsSafetensors::bf16_to_f32(x_bf16[i]);
    }

    std::vector<float> h_f32(kInner);
    for (uint32_t o = 0u; o < kInner; ++o) {
        double g_acc = 0.0;
        double u_acc = 0.0;
        const uint8_t *w1r = ep.w1_nib + size_t(o) * kWidthNib;
        const uint8_t *s1r = ep.w1_sc + size_t(o) * kWidthSc;
        const uint8_t *w3r = ep.w3_nib + size_t(o) * kWidthNib;
        const uint8_t *s3r = ep.w3_sc + size_t(o) * kWidthSc;
        for (uint32_t b = 0u; b < kWidthSc; ++b) {
            const float sc1 = std::ldexp(1.0f, int(s1r[b]) - 127);
            const float sc3 = std::ldexp(1.0f, int(s3r[b]) - 127);
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t b1 = w1r[b * 16u + j];
                const uint8_t b3 = w3r[b * 16u + j];
                const double x0 = double(x_f32[b * 32u + j * 2u]);
                const double x1 = double(x_f32[b * 32u + j * 2u + 1u]);
                g_acc += double(decode_nib(b1 & 0xFu, sc1)) * x0 + double(decode_nib(b1 >> 4u, sc1)) * x1;
                u_acc += double(decode_nib(b3 & 0xFu, sc3)) * x0 + double(decode_nib(b3 >> 4u, sc3)) * x1;
            }
        }
        const float gv = std::min(static_cast<float>(g_acc), DS_SWIGLU_LIMIT);
        const float uv = std::clamp(static_cast<float>(u_acc), -DS_SWIGLU_LIMIT, DS_SWIGLU_LIMIT);
        const float hv = f32_silu(gv) * uv * weight;
        // Round hidden to BF16 to match card & AVX-512 kernel
        uint32_t u = 0u;
        std::memcpy(&u, &hv, sizeof(u));
        u += 0x7FFFu + ((u >> 16u) & 1u);
        h_f32[o] = DsSafetensors::bf16_to_f32(static_cast<uint16_t>(u >> 16u));
    }

    for (uint32_t o = 0u; o < kWidth; ++o) {
        double y_acc = 0.0;
        const uint8_t *w2r = ep.w2_nib + size_t(o) * kInnerNib;
        const uint8_t *s2r = ep.w2_sc + size_t(o) * kInnerSc;
        for (uint32_t b = 0u; b < kInnerSc; ++b) {
            const float sc2 = std::ldexp(1.0f, int(s2r[b]) - 127);
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t b2 = w2r[b * 16u + j];
                const double h0 = double(h_f32[b * 32u + j * 2u]);
                const double h1 = double(h_f32[b * 32u + j * 2u + 1u]);
                y_acc += double(decode_nib(b2 & 0xFu, sc2)) * h0 + double(decode_nib(b2 >> 4u, sc2)) * h1;
            }
        }
        out_f32[o] = static_cast<float>(y_acc);
    }
    return true;
}

} // namespace ds
