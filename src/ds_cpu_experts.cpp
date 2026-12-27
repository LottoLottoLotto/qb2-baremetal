// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ds_cpu_experts.h"
#include "ds_safetensors.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace ds {

namespace {

constexpr uint32_t kWidth = DS_WIDTH;              // 5120
constexpr uint32_t kInner = DS_MOE_INTERMEDIATE;   // 2304
constexpr uint32_t kWidthNib = kWidth / 2u;        // 2560 bytes/row (MXFP4)
constexpr uint32_t kWidthSc = kWidth / 32u;        // 160 scales/row (MXFP4, also # of 32-weight blocks)
constexpr uint32_t kInnerNib = kInner / 2u;        // 1152 bytes/row (MXFP4)
constexpr uint32_t kInnerSc = kInner / 32u;        // 72 scales/row (MXFP4, also # of 32-weight blocks)
constexpr uint32_t kWidthNf2Q2 = kWidth / 4u;      // 1280 bytes/row (K-NF2 2-bit packed)
constexpr uint32_t kWidthNf2Sc = kWidth / 16u;     // 320 scales/row (K-NF2 BFP4_b exponent/16)
constexpr uint32_t kInnerNf2Q2 = kInner / 4u;      // 576 bytes/row (K-NF2 2-bit packed)
constexpr uint32_t kInnerNf2Sc = kInner / 16u;     // 144 scales/row (K-NF2 BFP4_b exponent/16)
constexpr uint32_t kMaxRows = DS_CPU_MAX_ROWS;     // 2048
constexpr uint32_t kDecodeMaxRows = 6u;            // Stage-20A: expert-parallel decode fast path (m_rows <= 6)
constexpr uint32_t kMaxTasks = DS_NUM_ROUTED_EXPERTS; // 384
constexpr uint32_t kP1Chunk = 64u;                 // 2304 / 64 = 36 chunks/expert
constexpr uint32_t kP1ChunksPerExpert = kInner / kP1Chunk;
constexpr uint32_t kP2Chunk = 80u;                 // 5120 / 80 = 64 chunks (clean multiple of 8C/16T Zen-5 & 16 AVX-512 lanes)
constexpr uint32_t kP2Chunks = kWidth / kP2Chunk;
static_assert(kWidth % kP2Chunk == 0u && kP2Chunk >= kP1Chunk && (kP2Chunk % 16u) == 0u,
              "kP2Chunk must divide kWidth, be >= kP1Chunk, and be a multiple of 16");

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

// Stage-25: 2.5-bit K-NF2 ({-4, -1, +1, +4} * 2^(E - 129)) -> BF16 lookup table (8 KiB, L1D-resident).
// E == 0 maps all 4 codes to 0.0f (BF16 0x0000).
struct Nf2Values {
    alignas(64) uint16_t half_tbl[256][16];

    Nf2Values() noexcept {
        static constexpr float kLevels[4] = {-4.0f, -1.0f, 1.0f, 4.0f};
        for (int i = 0; i < 16; ++i) {
            half_tbl[0][i] = 0u;
        }
        for (int sc = 1; sc < 256; ++sc) {
            const float s = std::ldexp(1.0f, sc - 129);
            uint16_t bf[4]{};
            for (int c = 0; c < 4; ++c) {
                const float v = kLevels[c] * s;
                uint32_t u = 0u;
                std::memcpy(&u, &v, sizeof(u));
                u += 0x7FFFu + ((u >> 16u) & 1u);
                bf[c] = static_cast<uint16_t>(u >> 16u);
            }
            for (int i = 0; i < 16; ++i) {
                half_tbl[sc][i] = bf[i & 3];
            }
        }
    }
};

const Nf2Values kNf2Values;

// Stage-25: Exact integer LUTs for MSE-optimal MXFP4 -> K-NF2 quantization.
// Working in units of 0.125 * 2^(s - 127), MXFP4 nibbles have exact integers:
//   {0, 4, 8, 12, 16, 24, 32, 48, 0, -4, -8, -12, -16, -24, -32, -48}.
// For candidate E = s + delta (delta in {-1, 0, +1, +2, +3}, d = delta + 1 in {0..4}):
//   step8 = 1 << d, levels = {-4*step8, -step8, +step8, +4*step8}.
struct Nf2QuantTables {
    uint16_t byte_err2[5][256]{};
    uint8_t byte_code4[5][256]{};

    Nf2QuantTables() noexcept {
        static constexpr int kV8[16] = {0, 4, 8, 12, 16, 24, 32, 48, 0, -4, -8, -12, -16, -24, -32, -48};
        static constexpr int kLvlMul[4] = {-4, -1, 1, 4};
        for (int d = 0; d < 5; ++d) {
            const int step8 = 1 << d;
            int nib_err[16]{};
            uint8_t nib_code_even[16]{};
            uint8_t nib_code_odd[16]{};
            for (int n = 0; n < 16; ++n) {
                const int v = kV8[n];
                int best_e = 1 << 30;
                uint8_t best_c = 2u;
                for (int c = 0; c < 4; ++c) {
                    const int diff = v - kLvlMul[c] * step8;
                    const int e2 = diff * diff;
                    if (e2 < best_e) {
                        best_e = e2;
                        best_c = static_cast<uint8_t>(c);
                    }
                }
                nib_err[n] = best_e;
                if (v == 0) {
                    // Exact tie between -1 (code 1) and +1 (code 2): alternate by column parity for zero bias.
                    nib_code_even[n] = 2u;
                    nib_code_odd[n] = 1u;
                } else {
                    nib_code_even[n] = best_c;
                    nib_code_odd[n] = best_c;
                }
            }
            for (int b = 0; b < 256; ++b) {
                const int lo = b & 15;
                const int hi = (b >> 4) & 15;
                byte_err2[d][b] = static_cast<uint16_t>(nib_err[lo] + nib_err[hi]);
                byte_code4[d][b] = static_cast<uint8_t>(nib_code_even[lo] | (nib_code_odd[hi] << 2u));
            }
        }
    }
};

const Nf2QuantTables kNf2Quant;

struct ExpertPtrs {
    const uint8_t *w1_nib = nullptr;
    const uint8_t *w1_sc = nullptr;
    const uint8_t *w3_nib = nullptr;
    const uint8_t *w3_sc = nullptr;
    const uint8_t *w2_nib = nullptr;
    const uint8_t *w2_sc = nullptr;
    bool is_nf2 = false;
};

struct ActiveTask {
    ExpertPtrs ptrs{};
    uint32_t active_rows = 0u;
    uint16_t row_idx[kMaxRows]{};
    float row_w[kMaxRows]{};
    uint32_t hidden_base = 0u; // index into shared hidden buffer (in units of kInner BF16)
};

// Heap-allocated per-worker scratch (avoids >512 KiB stack frames when kMaxRows = 1024).
struct alignas(64) WorkerScratch {
    alignas(64) float buf[kMaxRows * kP2Chunk]{}; // P1: h_tmp[kMaxRows][kP1Chunk], P2: acc[kMaxRows][kP2Chunk]
    const uint16_t *ptrs[kMaxRows]{};             // P1: xs[kMaxRows], P2: hs[kMaxRows]
    alignas(64) float tmp4[4][kMaxRows]{};        // P1: g0,g1,u0,u1; P2: y0,y1,y2,y3
    alignas(64) uint16_t w1_dec[kWidth]{};        // Stage-12B: L1D-resident decoded BF16 w1 row (10 KiB)
    alignas(64) uint16_t w3_dec[kWidth]{};        // Stage-12B: L1D-resident decoded BF16 w3 row (10 KiB)
    alignas(64) uint16_t w2_dec[4][kInner]{};     // Stage-12B: L1D-resident decoded BF16 w2[o..o+3] (18 KiB)
    alignas(64) uint16_t local_h[kDecodeMaxRows * kInner]{}; // Stage-20A: L1D-private expert hidden (<= 27 KiB)
    alignas(64) float local_y[kDecodeMaxRows * kWidth]{};    // Stage-20A: L2-private expert output sum (<= 120 KiB)
    uint8_t local_y_row_mask = 0u;                           // Bitmask of rows [0..m_rows-1] written into local_y
};

inline __m512i load_mxfp4_32(const uint8_t *nib16, uint8_t scale) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(nib16));
    const __m512i bytes = _mm512_cvtepu8_epi32(raw);
    const __m512i codes = _mm512_ternarylogic_epi32(
        bytes, _mm512_slli_epi32(bytes, 12), _mm512_set1_epi32(0x000F000F), 0xA8);
    return _mm512_permutexvar_epi16(codes, _mm512_load_si512(kValues.of[scale]));
}

inline __m512i load_nf2_32(const uint8_t *q2_8, uint8_t sc_lo, uint8_t sc_hi) noexcept {
    alignas(64) static constexpr uint16_t kHiBias[32] = {
        0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
        16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    };
    uint64_t raw64 = 0u;
    std::memcpy(&raw64, q2_8, sizeof(raw64));
    const __m512i v = _mm512_set1_epi64(static_cast<long long>(raw64));
#if defined(__AVX512VBMI__)
    // Stage-28: Single-instruction Zen-5 VPMULTISHIFTQB extracts all 32 2-bit codes into 16-bit lane LSBs.
    alignas(64) static constexpr uint8_t kMultiShiftCtrl[64] = {
         0, 0,  2, 0,  4, 0,  6, 0,   8, 0, 10, 0, 12, 0, 14, 0,
        16, 0, 18, 0, 20, 0, 22, 0,  24, 0, 26, 0, 28, 0, 30, 0,
        32, 0, 34, 0, 36, 0, 38, 0,  40, 0, 42, 0, 44, 0, 46, 0,
        48, 0, 50, 0, 52, 0, 54, 0,  56, 0, 58, 0, 60, 0, 62, 0,
    };
    const __m512i shifted = _mm512_multishift_epi64_epi8(_mm512_load_si512(kMultiShiftCtrl), v);
#else
    alignas(64) static constexpr int8_t kShufBytes[64] = {
        0, -128, 0, -128, 0, -128, 0, -128, 1, -128, 1, -128, 1, -128, 1, -128,
        2, -128, 2, -128, 2, -128, 2, -128, 3, -128, 3, -128, 3, -128, 3, -128,
        4, -128, 4, -128, 4, -128, 4, -128, 5, -128, 5, -128, 5, -128, 5, -128,
        6, -128, 6, -128, 6, -128, 6, -128, 7, -128, 7, -128, 7, -128, 7, -128,
    };
    alignas(64) static constexpr uint16_t kShiftBits[32] = {
        0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6,
        0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6,
    };
    const __m512i sh = _mm512_shuffle_epi8(v, _mm512_load_si512(kShufBytes));
    const __m512i shifted = _mm512_srlv_epi16(sh, _mm512_load_si512(kShiftBits));
#endif
    const __m512i idx = _mm512_ternarylogic_epi32(
        shifted, _mm512_set1_epi16(3), _mm512_load_si512(kHiBias), 0xEA);
    const __m256i t_lo = _mm256_load_si256(reinterpret_cast<const __m256i *>(kNf2Values.half_tbl[sc_lo]));
    const __m256i t_hi = _mm256_load_si256(reinterpret_cast<const __m256i *>(kNf2Values.half_tbl[sc_hi]));
    const __m512i tbl = _mm512_inserti64x4(_mm512_castsi256_si512(t_lo), t_hi, 1);
    return _mm512_permutexvar_epi16(idx, tbl);
}

template <bool IsNf2>
inline __m512i load_w32(const uint8_t *w_row, const uint8_t *s_row, uint32_t k) noexcept {
    if constexpr (IsNf2) {
        return load_nf2_32(w_row + size_t(k) * 8u, s_row[size_t(k) * 2u], s_row[size_t(k) * 2u + 1u]);
    } else {
        return load_mxfp4_32(w_row + size_t(k) * 16u, s_row[k]);
    }
}

inline __m512 dpbf16_acc(__m512 acc, __m512i a, __m512i b) noexcept {
    return _mm512_dpbf16_ps(acc, reinterpret_cast<__m512bh>(a), reinterpret_cast<__m512bh>(b));
}

// Stage-12B: Decode one MXFP4 or K-NF2 weight row ONCE into 64B-aligned L1D BF16 scratch for wide-N reuse (nr > 8).
template <uint32_t KBlocks, bool IsNf2>
inline void decode_w_row(const uint8_t *nib, const uint8_t *sc, uint16_t *dst) noexcept {
    constexpr uint32_t kBytesPerBlock = IsNf2 ? 8u : 16u;
    for (uint32_t k = 0u; k < KBlocks; ++k) {
        if ((k & 3u) == 0u && k + 8u < KBlocks) {
            _mm_prefetch(reinterpret_cast<const char *>(nib + size_t(k + 8u) * kBytesPerBlock), _MM_HINT_NTA);
        }
        _mm512_store_si512(dst + k * 32u, load_w32<IsNf2>(nib, sc, k));
    }
}

// Stage-12B: Pure BF16 1-output-row x (w1 + w3) dot product over L1D-resident decoded weights (N = 1..8).
template <uint32_t N, uint32_t KBlocks>
inline void dot_p1_1row_bf16_n(const uint16_t *w1_bf16, const uint16_t *w3_bf16,
                               const uint16_t *const *xs, float *g_out, float *u_out) noexcept {
    __m512 ag[N], au[N];
    for (uint32_t n = 0u; n < N; ++n) {
        ag[n] = _mm512_setzero_ps();
        au[n] = _mm512_setzero_ps();
    }
    for (uint32_t k = 0u; k < KBlocks; ++k) {
        const __m512i wg = _mm512_load_si512(w1_bf16 + k * 32u);
        const __m512i wu = _mm512_load_si512(w3_bf16 + k * 32u);
        for (uint32_t n = 0u; n < N; ++n) {
            const __m512i xv = _mm512_loadu_si512(xs[n] + k * 32u);
            ag[n] = dpbf16_acc(ag[n], wg, xv);
            au[n] = dpbf16_acc(au[n], wu, xv);
        }
    }
    for (uint32_t n = 0u; n < N; ++n) {
        g_out[n] = _mm512_reduce_add_ps(ag[n]);
        u_out[n] = _mm512_reduce_add_ps(au[n]);
    }
}

template <uint32_t KBlocks>
inline void dot_p1_1row_bf16_dispatch(const uint16_t *w1_bf16, const uint16_t *w3_bf16,
                                      const uint16_t *const *xs, uint32_t n_rows,
                                      float *g_out, float *u_out) noexcept {
    switch (n_rows) {
        case 1u: dot_p1_1row_bf16_n<1u, KBlocks>(w1_bf16, w3_bf16, xs, g_out, u_out); break;
        case 2u: dot_p1_1row_bf16_n<2u, KBlocks>(w1_bf16, w3_bf16, xs, g_out, u_out); break;
        case 3u: dot_p1_1row_bf16_n<3u, KBlocks>(w1_bf16, w3_bf16, xs, g_out, u_out); break;
        case 4u: dot_p1_1row_bf16_n<4u, KBlocks>(w1_bf16, w3_bf16, xs, g_out, u_out); break;
        case 5u: dot_p1_1row_bf16_n<5u, KBlocks>(w1_bf16, w3_bf16, xs, g_out, u_out); break;
        case 6u: dot_p1_1row_bf16_n<6u, KBlocks>(w1_bf16, w3_bf16, xs, g_out, u_out); break;
        case 7u: dot_p1_1row_bf16_n<7u, KBlocks>(w1_bf16, w3_bf16, xs, g_out, u_out); break;
        default: dot_p1_1row_bf16_n<8u, KBlocks>(w1_bf16, w3_bf16, xs, g_out, u_out); break;
    }
}

// Stage-12B: Pure BF16 4-output-row dot product over L1D-resident decoded w2 weights (N = 1..4, <=16 ZMMs).
template <uint32_t N, uint32_t KBlocks>
inline void dot_row4_bf16_n(const uint16_t *w0_bf16, const uint16_t *w1_bf16,
                            const uint16_t *w2_bf16, const uint16_t *w3_bf16,
                            const uint16_t *const *xs, float *out0, float *out1,
                            float *out2, float *out3) noexcept {
    __m512 a0[N], a1[N], a2[N], a3[N];
    for (uint32_t n = 0u; n < N; ++n) {
        a0[n] = _mm512_setzero_ps();
        a1[n] = _mm512_setzero_ps();
        a2[n] = _mm512_setzero_ps();
        a3[n] = _mm512_setzero_ps();
    }
    for (uint32_t k = 0u; k < KBlocks; ++k) {
        const __m512i w0 = _mm512_load_si512(w0_bf16 + k * 32u);
        const __m512i w1 = _mm512_load_si512(w1_bf16 + k * 32u);
        const __m512i w2 = _mm512_load_si512(w2_bf16 + k * 32u);
        const __m512i w3 = _mm512_load_si512(w3_bf16 + k * 32u);
        for (uint32_t n = 0u; n < N; ++n) {
            const __m512i xv = _mm512_loadu_si512(xs[n] + k * 32u);
            a0[n] = dpbf16_acc(a0[n], w0, xv);
            a1[n] = dpbf16_acc(a1[n], w1, xv);
            a2[n] = dpbf16_acc(a2[n], w2, xv);
            a3[n] = dpbf16_acc(a3[n], w3, xv);
        }
    }
    for (uint32_t n = 0u; n < N; ++n) {
        out0[n] = _mm512_reduce_add_ps(a0[n]);
        out1[n] = _mm512_reduce_add_ps(a1[n]);
        out2[n] = _mm512_reduce_add_ps(a2[n]);
        out3[n] = _mm512_reduce_add_ps(a3[n]);
    }
}

template <uint32_t KBlocks>
inline void dot_row4_bf16_dispatch(const uint16_t *w0_bf16, const uint16_t *w1_bf16,
                                   const uint16_t *w2_bf16, const uint16_t *w3_bf16,
                                   const uint16_t *const *xs, uint32_t n_rows, float *out0,
                                   float *out1, float *out2, float *out3) noexcept {
    switch (n_rows) {
        case 1u: dot_row4_bf16_n<1u, KBlocks>(w0_bf16, w1_bf16, w2_bf16, w3_bf16, xs, out0, out1, out2, out3); break;
        case 2u: dot_row4_bf16_n<2u, KBlocks>(w0_bf16, w1_bf16, w2_bf16, w3_bf16, xs, out0, out1, out2, out3); break;
        case 3u: dot_row4_bf16_n<3u, KBlocks>(w0_bf16, w1_bf16, w2_bf16, w3_bf16, xs, out0, out1, out2, out3); break;
        default: dot_row4_bf16_n<4u, KBlocks>(w0_bf16, w1_bf16, w2_bf16, w3_bf16, xs, out0, out1, out2, out3); break;
    }
}

// Fused 2-output-row x (w1 + w3) = 4 weight rows per xs[n] load!
// Cuts L1D activation loads by 4x and saturates Zen-5's dual 512-bit FMA pipes.
// Used for N <= 4 (4 * N <= 16 ZMM accumulators, zero register spills).
template <uint32_t N, uint32_t KBlocks, bool IsNf2>
inline void dot_p1_2rows_n(const uint8_t *w1_n0, const uint8_t *w1_s0, const uint8_t *w1_n1, const uint8_t *w1_s1,
                           const uint8_t *w3_n0, const uint8_t *w3_s0, const uint8_t *w3_n1, const uint8_t *w3_s1,
                           const uint16_t *const *xs, float *g0, float *g1, float *u0, float *u1) noexcept {
    constexpr uint32_t kBytesPerBlock = IsNf2 ? 8u : 16u;
    __m512 ag0[N], ag1[N], au0[N], au1[N];
    for (uint32_t n = 0u; n < N; ++n) {
        ag0[n] = _mm512_setzero_ps();
        ag1[n] = _mm512_setzero_ps();
        au0[n] = _mm512_setzero_ps();
        au1[n] = _mm512_setzero_ps();
    }

    for (uint32_t k = 0u; k < KBlocks; ++k) {
        if ((k & 3u) == 0u && k + 16u < KBlocks) {
            _mm_prefetch(reinterpret_cast<const char *>(w1_n0 + size_t(k + 16u) * kBytesPerBlock), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char *>(w1_n1 + size_t(k + 16u) * kBytesPerBlock), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char *>(w3_n0 + size_t(k + 16u) * kBytesPerBlock), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char *>(w3_n1 + size_t(k + 16u) * kBytesPerBlock), _MM_HINT_NTA);
        }
        const __m512i wg0 = load_w32<IsNf2>(w1_n0, w1_s0, k);
        const __m512i wg1 = load_w32<IsNf2>(w1_n1, w1_s1, k);
        const __m512i wu0 = load_w32<IsNf2>(w3_n0, w3_s0, k);
        const __m512i wu1 = load_w32<IsNf2>(w3_n1, w3_s1, k);
        for (uint32_t n = 0u; n < N; ++n) {
            const __m512i xv = _mm512_loadu_si512(xs[n] + k * 32u);
            ag0[n] = dpbf16_acc(ag0[n], wg0, xv);
            ag1[n] = dpbf16_acc(ag1[n], wg1, xv);
            au0[n] = dpbf16_acc(au0[n], wu0, xv);
            au1[n] = dpbf16_acc(au1[n], wu1, xv);
        }
    }

    for (uint32_t n = 0u; n < N; ++n) {
        g0[n] = _mm512_reduce_add_ps(ag0[n]);
        g1[n] = _mm512_reduce_add_ps(ag1[n]);
        u0[n] = _mm512_reduce_add_ps(au0[n]);
        u1[n] = _mm512_reduce_add_ps(au1[n]);
    }
}

// Fused 1-output-row x (w1 + w3) = 2 weight rows per xs[n] load (used for N = 5..8, 2 * N <= 16 ZMMs).
template <uint32_t N, uint32_t KBlocks, bool IsNf2>
inline void dot_p1_1row_n(const uint8_t *w1_n, const uint8_t *w1_s, const uint8_t *w3_n, const uint8_t *w3_s,
                          const uint16_t *const *xs, float *g_out, float *u_out) noexcept {
    constexpr uint32_t kBytesPerBlock = IsNf2 ? 8u : 16u;
    __m512 ag[N], au[N];
    for (uint32_t n = 0u; n < N; ++n) {
        ag[n] = _mm512_setzero_ps();
        au[n] = _mm512_setzero_ps();
    }

    for (uint32_t k = 0u; k < KBlocks; ++k) {
        if ((k & 3u) == 0u && k + 16u < KBlocks) {
            _mm_prefetch(reinterpret_cast<const char *>(w1_n + size_t(k + 16u) * kBytesPerBlock), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char *>(w3_n + size_t(k + 16u) * kBytesPerBlock), _MM_HINT_NTA);
        }
        const __m512i wg = load_w32<IsNf2>(w1_n, w1_s, k);
        const __m512i wu = load_w32<IsNf2>(w3_n, w3_s, k);
        for (uint32_t n = 0u; n < N; ++n) {
            const __m512i xv = _mm512_loadu_si512(xs[n] + k * 32u);
            ag[n] = dpbf16_acc(ag[n], wg, xv);
            au[n] = dpbf16_acc(au[n], wu, xv);
        }
    }

    for (uint32_t n = 0u; n < N; ++n) {
        g_out[n] = _mm512_reduce_add_ps(ag[n]);
        u_out[n] = _mm512_reduce_add_ps(au[n]);
    }
}

template <uint32_t KBlocks, bool IsNf2>
inline void dot_p1_2rows_dispatch(const uint8_t *w1_n0, const uint8_t *w1_s0, const uint8_t *w1_n1,
                                  const uint8_t *w1_s1, const uint8_t *w3_n0, const uint8_t *w3_s0,
                                  const uint8_t *w3_n1, const uint8_t *w3_s1, const uint16_t *const *xs,
                                  uint32_t n_rows, float *g0, float *g1, float *u0, float *u1) noexcept {
    switch (n_rows) {
        case 1u: dot_p1_2rows_n<1u, KBlocks, IsNf2>(w1_n0, w1_s0, w1_n1, w1_s1, w3_n0, w3_s0, w3_n1, w3_s1, xs, g0, g1, u0, u1); break;
        case 2u: dot_p1_2rows_n<2u, KBlocks, IsNf2>(w1_n0, w1_s0, w1_n1, w1_s1, w3_n0, w3_s0, w3_n1, w3_s1, xs, g0, g1, u0, u1); break;
        case 3u: dot_p1_2rows_n<3u, KBlocks, IsNf2>(w1_n0, w1_s0, w1_n1, w1_s1, w3_n0, w3_s0, w3_n1, w3_s1, xs, g0, g1, u0, u1); break;
        case 4u: dot_p1_2rows_n<4u, KBlocks, IsNf2>(w1_n0, w1_s0, w1_n1, w1_s1, w3_n0, w3_s0, w3_n1, w3_s1, xs, g0, g1, u0, u1); break;
        case 5u: dot_p1_2rows_n<5u, KBlocks, IsNf2>(w1_n0, w1_s0, w1_n1, w1_s1, w3_n0, w3_s0, w3_n1, w3_s1, xs, g0, g1, u0, u1); break;
        case 6u:
            dot_p1_1row_n<6u, KBlocks, IsNf2>(w1_n0, w1_s0, w3_n0, w3_s0, xs, g0, u0);
            dot_p1_1row_n<6u, KBlocks, IsNf2>(w1_n1, w1_s1, w3_n1, w3_s1, xs, g1, u1);
            break;
        case 7u:
            dot_p1_1row_n<7u, KBlocks, IsNf2>(w1_n0, w1_s0, w3_n0, w3_s0, xs, g0, u0);
            dot_p1_1row_n<7u, KBlocks, IsNf2>(w1_n1, w1_s1, w3_n1, w3_s1, xs, g1, u1);
            break;
        default:
            dot_p1_1row_n<8u, KBlocks, IsNf2>(w1_n0, w1_s0, w3_n0, w3_s0, xs, g0, u0);
            dot_p1_1row_n<8u, KBlocks, IsNf2>(w1_n1, w1_s1, w3_n1, w3_s1, xs, g1, u1);
            break;
    }
}

// 4-output-row simultaneous dot product for Phase 2 (w2): loads hs[n] ONCE for 4 consecutive output rows!
template <uint32_t N, uint32_t KBlocks, bool IsNf2>
inline void dot_row4_n(const uint8_t *nib0, const uint8_t *sc0, uint32_t nib_stride, uint32_t sc_stride,
                       const uint16_t *const *xs, float *out0, float *out1, float *out2, float *out3) noexcept {
    constexpr uint32_t kBytesPerBlock = IsNf2 ? 8u : 16u;
    const uint8_t *n0 = nib0;
    const uint8_t *n1 = nib0 + nib_stride;
    const uint8_t *n2 = nib0 + 2u * nib_stride;
    const uint8_t *n3 = nib0 + 3u * nib_stride;
    const uint8_t *s0 = sc0;
    const uint8_t *s1 = sc0 + sc_stride;
    const uint8_t *s2 = sc0 + 2u * sc_stride;
    const uint8_t *s3 = sc0 + 3u * sc_stride;

    __m512 a0[N], a1[N], a2[N], a3[N];
    for (uint32_t n = 0u; n < N; ++n) {
        a0[n] = _mm512_setzero_ps();
        a1[n] = _mm512_setzero_ps();
        a2[n] = _mm512_setzero_ps();
        a3[n] = _mm512_setzero_ps();
    }

    for (uint32_t k = 0u; k < KBlocks; ++k) {
        if ((k & 3u) == 0u && k + 16u < KBlocks) {
            _mm_prefetch(reinterpret_cast<const char *>(n0 + size_t(k + 16u) * kBytesPerBlock), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char *>(n1 + size_t(k + 16u) * kBytesPerBlock), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char *>(n2 + size_t(k + 16u) * kBytesPerBlock), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char *>(n3 + size_t(k + 16u) * kBytesPerBlock), _MM_HINT_NTA);
        }
        const __m512i w0 = load_w32<IsNf2>(n0, s0, k);
        const __m512i w1 = load_w32<IsNf2>(n1, s1, k);
        const __m512i w2 = load_w32<IsNf2>(n2, s2, k);
        const __m512i w3 = load_w32<IsNf2>(n3, s3, k);
        for (uint32_t n = 0u; n < N; ++n) {
            const __m512i xv = _mm512_loadu_si512(xs[n] + k * 32u);
            a0[n] = dpbf16_acc(a0[n], w0, xv);
            a1[n] = dpbf16_acc(a1[n], w1, xv);
            a2[n] = dpbf16_acc(a2[n], w2, xv);
            a3[n] = dpbf16_acc(a3[n], w3, xv);
        }
    }

    for (uint32_t n = 0u; n < N; ++n) {
        out0[n] = _mm512_reduce_add_ps(a0[n]);
        out1[n] = _mm512_reduce_add_ps(a1[n]);
        out2[n] = _mm512_reduce_add_ps(a2[n]);
        out3[n] = _mm512_reduce_add_ps(a3[n]);
    }
}

// 2-output-row simultaneous dot product for Phase 2 (w2) when N >= 5 (2 * N <= 16 ZMMs).
template <uint32_t N, uint32_t KBlocks, bool IsNf2>
inline void dot_row2_n(const uint8_t *nib0, const uint8_t *sc0, uint32_t nib_stride, uint32_t sc_stride,
                       const uint16_t *const *xs, float *out0, float *out1) noexcept {
    constexpr uint32_t kBytesPerBlock = IsNf2 ? 8u : 16u;
    const uint8_t *n0 = nib0;
    const uint8_t *n1 = nib0 + nib_stride;
    const uint8_t *s0 = sc0;
    const uint8_t *s1 = sc0 + sc_stride;

    __m512 a0[N], a1[N];
    for (uint32_t n = 0u; n < N; ++n) {
        a0[n] = _mm512_setzero_ps();
        a1[n] = _mm512_setzero_ps();
    }

    for (uint32_t k = 0u; k < KBlocks; ++k) {
        if ((k & 3u) == 0u && k + 16u < KBlocks) {
            _mm_prefetch(reinterpret_cast<const char *>(n0 + size_t(k + 16u) * kBytesPerBlock), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char *>(n1 + size_t(k + 16u) * kBytesPerBlock), _MM_HINT_NTA);
        }
        const __m512i w0 = load_w32<IsNf2>(n0, s0, k);
        const __m512i w1 = load_w32<IsNf2>(n1, s1, k);
        for (uint32_t n = 0u; n < N; ++n) {
            const __m512i xv = _mm512_loadu_si512(xs[n] + k * 32u);
            a0[n] = dpbf16_acc(a0[n], w0, xv);
            a1[n] = dpbf16_acc(a1[n], w1, xv);
        }
    }

    for (uint32_t n = 0u; n < N; ++n) {
        out0[n] = _mm512_reduce_add_ps(a0[n]);
        out1[n] = _mm512_reduce_add_ps(a1[n]);
    }
}

template <uint32_t KBlocks, bool IsNf2>
inline void dot_row4_dispatch(const uint8_t *nib0, const uint8_t *sc0, uint32_t nib_stride, uint32_t sc_stride,
                              const uint16_t *const *xs, uint32_t n_rows, float *out0, float *out1, float *out2,
                              float *out3) noexcept {
    switch (n_rows) {
        case 1u: dot_row4_n<1u, KBlocks, IsNf2>(nib0, sc0, nib_stride, sc_stride, xs, out0, out1, out2, out3); break;
        case 2u: dot_row4_n<2u, KBlocks, IsNf2>(nib0, sc0, nib_stride, sc_stride, xs, out0, out1, out2, out3); break;
        case 3u: dot_row4_n<3u, KBlocks, IsNf2>(nib0, sc0, nib_stride, sc_stride, xs, out0, out1, out2, out3); break;
        case 4u: dot_row4_n<4u, KBlocks, IsNf2>(nib0, sc0, nib_stride, sc_stride, xs, out0, out1, out2, out3); break;
        case 5u: dot_row4_n<5u, KBlocks, IsNf2>(nib0, sc0, nib_stride, sc_stride, xs, out0, out1, out2, out3); break;
        case 6u:
            dot_row2_n<6u, KBlocks, IsNf2>(nib0, sc0, nib_stride, sc_stride, xs, out0, out1);
            dot_row2_n<6u, KBlocks, IsNf2>(nib0 + 2u * nib_stride, sc0 + 2u * sc_stride, nib_stride, sc_stride, xs, out2, out3);
            break;
        case 7u:
            dot_row2_n<7u, KBlocks, IsNf2>(nib0, sc0, nib_stride, sc_stride, xs, out0, out1);
            dot_row2_n<7u, KBlocks, IsNf2>(nib0 + 2u * nib_stride, sc0 + 2u * sc_stride, nib_stride, sc_stride, xs, out2, out3);
            break;
        default:
            dot_row2_n<8u, KBlocks, IsNf2>(nib0, sc0, nib_stride, sc_stride, xs, out0, out1);
            dot_row2_n<8u, KBlocks, IsNf2>(nib0 + 2u * nib_stride, sc0 + 2u * sc_stride, nib_stride, sc_stride, xs, out2, out3);
            break;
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
    uint32_t active_workers = 1u;  // Stage-32B: <=8 physical cores for small decode, all n_threads for prefill/heavy
    uint32_t num_ep = 0u;          // Stage-20A: experts [0 .. num_ep) run expert-parallel (zero P1->P2 barrier)
    uint32_t num_cp = 0u;          // experts [num_ep .. num_active) run chunk-parallel
    uint32_t total_p1_chunks = 0u; // num_cp * kP1ChunksPerExpert
    ActiveTask tasks[kMaxTasks]{};
    uint16_t *hidden_buf = nullptr; // [total_pairs * kInner]

    alignas(64) std::atomic<uint32_t> next_ep{0u};
    alignas(64) std::atomic<uint32_t> next_p1{0u};
    alignas(64) std::atomic<uint32_t> done_p1{0u};
    alignas(64) std::atomic<uint32_t> next_p2{0u};
    alignas(64) std::atomic<uint32_t> done_p2{0u};
    alignas(64) std::atomic<uint32_t> done_workers{0u};
};

// Stage-20A + Stage-25: Zero-barrier single-expert decode kernel (m_rows <= kDecodeMaxRows).
// Streams w1 + w3 sequentially -> L1D-private local_h (<= 27 KiB) -> streams w2 sequentially -> L2-private local_y (<= 120 KiB).
template <bool IsNf2>
void run_expert_decode_impl(const JobState &job, uint32_t t_idx, WorkerScratch &sc) noexcept {
    constexpr uint32_t kW13Stride = IsNf2 ? kWidthNf2Q2 : kWidthNib;
    constexpr uint32_t kW13ScStride = IsNf2 ? kWidthNf2Sc : kWidthSc;
    constexpr uint32_t kW2Stride = IsNf2 ? kInnerNf2Q2 : kInnerNib;
    constexpr uint32_t kW2ScStride = IsNf2 ? kInnerNf2Sc : kInnerSc;

    const ActiveTask &task = job.tasks[t_idx];
    const uint32_t nr = task.active_rows;

    const uint16_t **xs = sc.ptrs;
    for (uint32_t n = 0u; n < nr; ++n) {
        xs[n] = job.h_norm_bf16 + size_t(task.row_idx[n]) * kWidth;
    }

    float *g0 = sc.tmp4[0];
    float *g1 = sc.tmp4[1];
    float *u0 = sc.tmp4[2];
    float *u1 = sc.tmp4[3];

    alignas(64) float h16[kDecodeMaxRows][16];
    for (uint32_t o0 = 0u; o0 < kInner; o0 += 16u) {
        for (uint32_t j = 0u; j < 16u; j += 2u) {
            const uint32_t o = o0 + j;
            dot_p1_2rows_dispatch<kWidthSc, IsNf2>(
                task.ptrs.w1_nib + size_t(o) * kW13Stride, task.ptrs.w1_sc + size_t(o) * kW13ScStride,
                task.ptrs.w1_nib + size_t(o + 1u) * kW13Stride, task.ptrs.w1_sc + size_t(o + 1u) * kW13ScStride,
                task.ptrs.w3_nib + size_t(o) * kW13Stride, task.ptrs.w3_sc + size_t(o) * kW13ScStride,
                task.ptrs.w3_nib + size_t(o + 1u) * kW13Stride, task.ptrs.w3_sc + size_t(o + 1u) * kW13ScStride,
                xs, nr, g0, g1, u0, u1);
            for (uint32_t n = 0u; n < nr; ++n) {
                const float gv0 = std::min(g0[n], DS_SWIGLU_LIMIT);
                const float uv0 = std::clamp(u0[n], -DS_SWIGLU_LIMIT, DS_SWIGLU_LIMIT);
                h16[n][j] = f32_silu(gv0) * uv0 * task.row_w[n];
                const float gv1 = std::min(g1[n], DS_SWIGLU_LIMIT);
                const float uv1 = std::clamp(u1[n], -DS_SWIGLU_LIMIT, DS_SWIGLU_LIMIT);
                h16[n][j + 1u] = f32_silu(gv1) * uv1 * task.row_w[n];
            }
        }
        for (uint32_t n = 0u; n < nr; ++n) {
            const __m512 v = _mm512_load_ps(h16[n]);
            const __m256bh bh = _mm512_cvtneps_pbh(v);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(sc.local_h + size_t(n) * kInner + o0),
                                reinterpret_cast<__m256i>(bh));
        }
    }

    const uint16_t **hs = sc.ptrs;
    bool row_first[kDecodeMaxRows]{};
    uint8_t new_mask = sc.local_y_row_mask;
    for (uint32_t n = 0u; n < nr; ++n) {
        hs[n] = sc.local_h + size_t(n) * kInner;
        const uint8_t bit = static_cast<uint8_t>(1u << task.row_idx[n]);
        row_first[n] = (sc.local_y_row_mask & bit) == 0u;
        new_mask |= bit;
    }
    sc.local_y_row_mask = new_mask;

    float *y0 = sc.tmp4[0];
    float *y1 = sc.tmp4[1];
    float *y2 = sc.tmp4[2];
    float *y3 = sc.tmp4[3];
    for (uint32_t o = 0u; o < kWidth; o += 4u) {
        dot_row4_dispatch<kInnerSc, IsNf2>(task.ptrs.w2_nib + size_t(o) * kW2Stride,
                                           task.ptrs.w2_sc + size_t(o) * kW2ScStride, kW2Stride, kW2ScStride, hs, nr,
                                           y0, y1, y2, y3);
        for (uint32_t n = 0u; n < nr; ++n) {
            float *dst_r = sc.local_y + size_t(task.row_idx[n]) * kWidth;
            if (row_first[n]) {
                dst_r[o] = y0[n];
                dst_r[o + 1u] = y1[n];
                dst_r[o + 2u] = y2[n];
                dst_r[o + 3u] = y3[n];
            } else {
                dst_r[o] += y0[n];
                dst_r[o + 1u] += y1[n];
                dst_r[o + 2u] += y2[n];
                dst_r[o + 3u] += y3[n];
            }
        }
    }
}

void run_expert_decode(const JobState &job, uint32_t t_idx, WorkerScratch &sc) noexcept {
    if (job.tasks[t_idx].ptrs.is_nf2) {
        run_expert_decode_impl<true>(job, t_idx, sc);
    } else {
        run_expert_decode_impl<false>(job, t_idx, sc);
    }
}

template <bool IsNf2>
void run_p1_chunk_impl(const JobState &job, uint32_t chunk_global, WorkerScratch &sc) noexcept {
    constexpr uint32_t kW13Stride = IsNf2 ? kWidthNf2Q2 : kWidthNib;
    constexpr uint32_t kW13ScStride = IsNf2 ? kWidthNf2Sc : kWidthSc;

    const uint32_t local_t = chunk_global / kP1ChunksPerExpert;
    const uint32_t t_idx = job.num_ep + local_t;
    const uint32_t o0 = (chunk_global - local_t * kP1ChunksPerExpert) * kP1Chunk;
    const ActiveTask &task = job.tasks[t_idx];
    const uint32_t nr = task.active_rows;

    const uint16_t **xs = sc.ptrs;
    for (uint32_t n = 0u; n < nr; ++n) {
        xs[n] = job.h_norm_bf16 + size_t(task.row_idx[n]) * kWidth;
    }

    float *h_tmp = sc.buf;
    float *g0 = sc.tmp4[0];
    float *g1 = sc.tmp4[1];
    float *u0 = sc.tmp4[2];
    float *u1 = sc.tmp4[3];
    if (nr <= 8u) {
        for (uint32_t j = 0u; j < kP1Chunk; j += 2u) {
            const uint32_t o = o0 + j;
            dot_p1_2rows_dispatch<kWidthSc, IsNf2>(
                task.ptrs.w1_nib + size_t(o) * kW13Stride, task.ptrs.w1_sc + size_t(o) * kW13ScStride,
                task.ptrs.w1_nib + size_t(o + 1u) * kW13Stride, task.ptrs.w1_sc + size_t(o + 1u) * kW13ScStride,
                task.ptrs.w3_nib + size_t(o) * kW13Stride, task.ptrs.w3_sc + size_t(o) * kW13ScStride,
                task.ptrs.w3_nib + size_t(o + 1u) * kW13Stride, task.ptrs.w3_sc + size_t(o + 1u) * kW13ScStride,
                xs, nr, g0, g1, u0, u1);
            for (uint32_t n = 0u; n < nr; ++n) {
                const float gv0 = std::min(g0[n], DS_SWIGLU_LIMIT);
                const float uv0 = std::clamp(u0[n], -DS_SWIGLU_LIMIT, DS_SWIGLU_LIMIT);
                h_tmp[size_t(n) * kP1Chunk + j] = f32_silu(gv0) * uv0 * task.row_w[n];
                const float gv1 = std::min(g1[n], DS_SWIGLU_LIMIT);
                const float uv1 = std::clamp(u1[n], -DS_SWIGLU_LIMIT, DS_SWIGLU_LIMIT);
                h_tmp[size_t(n) * kP1Chunk + j + 1u] = f32_silu(gv1) * uv1 * task.row_w[n];
            }
        }
    } else {
        // Stage-12B: Decode w1[o] + w3[o] (20 KiB total, 100% L1D-resident) ONCE, then stream all nr rows!
        for (uint32_t j = 0u; j < kP1Chunk; ++j) {
            const uint32_t o = o0 + j;
            decode_w_row<kWidthSc, IsNf2>(task.ptrs.w1_nib + size_t(o) * kW13Stride,
                                          task.ptrs.w1_sc + size_t(o) * kW13ScStride, sc.w1_dec);
            decode_w_row<kWidthSc, IsNf2>(task.ptrs.w3_nib + size_t(o) * kW13Stride,
                                          task.ptrs.w3_sc + size_t(o) * kW13ScStride, sc.w3_dec);
            for (uint32_t r_base = 0u; r_base < nr; r_base += 8u) {
                const uint32_t sub_nr = std::min(8u, nr - r_base);
                dot_p1_1row_bf16_dispatch<kWidthSc>(sc.w1_dec, sc.w3_dec, xs + r_base, sub_nr,
                                                    g0 + r_base, u0 + r_base);
            }
            for (uint32_t n = 0u; n < nr; ++n) {
                const float gv = std::min(g0[n], DS_SWIGLU_LIMIT);
                const float uv = std::clamp(u0[n], -DS_SWIGLU_LIMIT, DS_SWIGLU_LIMIT);
                h_tmp[size_t(n) * kP1Chunk + j] = f32_silu(gv) * uv * task.row_w[n];
            }
        }
    }

    for (uint32_t n = 0u; n < nr; ++n) {
        uint16_t *dst = job.hidden_buf + size_t(task.hidden_base + n) * kInner + o0;
        const float *src_n = h_tmp + size_t(n) * kP1Chunk;
        for (uint32_t j = 0u; j < kP1Chunk; j += 16u) {
            const __m512 v = _mm512_load_ps(src_n + j);
            const __m256bh bh = _mm512_cvtneps_pbh(v);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + j), reinterpret_cast<__m256i>(bh));
        }
    }
}

void run_p1_chunk(const JobState &job, uint32_t chunk_global, WorkerScratch &sc) noexcept {
    const uint32_t local_t = chunk_global / kP1ChunksPerExpert;
    const uint32_t t_idx = job.num_ep + local_t;
    if (job.tasks[t_idx].ptrs.is_nf2) {
        run_p1_chunk_impl<true>(job, chunk_global, sc);
    } else {
        run_p1_chunk_impl<false>(job, chunk_global, sc);
    }
}

template <bool IsNf2>
void run_p2_task_rows(const ActiveTask &task, uint32_t o0, const uint16_t *const *hs, uint32_t nr,
                      WorkerScratch &sc, float *acc, float *y0, float *y1, float *y2, float *y3) noexcept {
    constexpr uint32_t kW2Stride = IsNf2 ? kInnerNf2Q2 : kInnerNib;
    constexpr uint32_t kW2ScStride = IsNf2 ? kInnerNf2Sc : kInnerSc;
    for (uint32_t j = 0u; j < kP2Chunk; j += 4u) {
        const uint32_t o = o0 + j;
        if (nr <= 8u) {
            dot_row4_dispatch<kInnerSc, IsNf2>(task.ptrs.w2_nib + size_t(o) * kW2Stride,
                                               task.ptrs.w2_sc + size_t(o) * kW2ScStride, kW2Stride, kW2ScStride,
                                               hs, nr, y0, y1, y2, y3);
        } else {
            // Stage-12B: Decode w2[o..o+3] (18 KiB total, 100% L1D-resident) ONCE, then stream all nr rows!
            for (uint32_t r4 = 0u; r4 < 4u; ++r4) {
                decode_w_row<kInnerSc, IsNf2>(task.ptrs.w2_nib + size_t(o + r4) * kW2Stride,
                                              task.ptrs.w2_sc + size_t(o + r4) * kW2ScStride, sc.w2_dec[r4]);
            }
            for (uint32_t r_base = 0u; r_base < nr; r_base += 4u) {
                const uint32_t sub_nr = std::min(4u, nr - r_base);
                dot_row4_bf16_dispatch<kInnerSc>(sc.w2_dec[0], sc.w2_dec[1], sc.w2_dec[2], sc.w2_dec[3],
                                                 hs + r_base, sub_nr, y0 + r_base, y1 + r_base, y2 + r_base,
                                                 y3 + r_base);
            }
        }
        for (uint32_t n = 0u; n < nr; ++n) {
            float *dst_r = acc + size_t(task.row_idx[n]) * kP2Chunk;
            dst_r[j] += y0[n];
            dst_r[j + 1u] += y1[n];
            dst_r[j + 2u] += y2[n];
            dst_r[j + 3u] += y3[n];
        }
    }
}

void run_p2_chunk(const JobState &job, uint32_t chunk_idx, WorkerScratch &sc) noexcept {
    const uint32_t o0 = chunk_idx * kP2Chunk;
    float *acc = sc.buf;
    std::memset(acc, 0, size_t(job.m_rows) * kP2Chunk * sizeof(float));

    const uint16_t **hs = sc.ptrs;
    float *y0 = sc.tmp4[0];
    float *y1 = sc.tmp4[1];
    float *y2 = sc.tmp4[2];
    float *y3 = sc.tmp4[3];
    for (uint32_t t = job.num_ep; t < job.num_active; ++t) {
        const ActiveTask &task = job.tasks[t];
        const uint32_t nr = task.active_rows;
        for (uint32_t n = 0u; n < nr; ++n) {
            hs[n] = job.hidden_buf + size_t(task.hidden_base + n) * kInner;
        }
        if (task.ptrs.is_nf2) {
            run_p2_task_rows<true>(task, o0, hs, nr, sc, acc, y0, y1, y2, y3);
        } else {
            run_p2_task_rows<false>(task, o0, hs, nr, sc, acc, y0, y1, y2, y3);
        }
    }

    for (uint32_t r = 0u; r < job.m_rows; ++r) {
        std::memcpy(job.out_f32 + size_t(r) * kWidth + o0, acc + size_t(r) * kP2Chunk, kP2Chunk * sizeof(float));
    }
}

void execute_job_worker(JobState &job, WorkerScratch &sc) noexcept {
    // Stage-20A: Expert-parallel decode phase (zero P1->P2 barrier, L1D-private h, L2-private y)
    sc.local_y_row_mask = 0u;
    if (job.num_ep > 0u) {
        for (;;) {
            const uint32_t e = job.next_ep.fetch_add(1u, std::memory_order_relaxed);
            if (e >= job.num_ep) break;
            run_expert_decode(job, e, sc);
        }
    }

    if (job.num_cp > 0u) {
        // Phase 1: w1 + w3 + SwiGLU across chunk-parallel cold experts [num_ep .. num_active)
        for (;;) {
            const uint32_t c = job.next_p1.fetch_add(1u, std::memory_order_relaxed);
            if (c >= job.total_p1_chunks) break;
            run_p1_chunk(job, c, sc);
            job.done_p1.fetch_add(1u, std::memory_order_release);
        }
        while (job.done_p1.load(std::memory_order_acquire) < job.total_p1_chunks) {
            _mm_pause();
        }

        // Phase 2: w2 + direct row-major accumulation across output chunks [0..63]
        for (;;) {
            const uint32_t c = job.next_p2.fetch_add(1u, std::memory_order_relaxed);
            if (c >= kP2Chunks) break;
            run_p2_chunk(job, c, sc);
            job.done_p2.fetch_add(1u, std::memory_order_release);
        }
    }

    // Stage-20B: Per-epoch worker completion barrier — MUST be the very last touch of `job`!
    job.done_workers.fetch_add(1u, std::memory_order_release);
}

constexpr size_t align64_cpu(size_t n) noexcept {
    return (n + 63u) & ~size_t(63u);
}

} // namespace

struct DsCpuExperts::Impl {
    static constexpr size_t kOffW1Nib = 0u;
    static constexpr size_t kOffW1Sc = align64_cpu(kOffW1Nib + DS_EXPERT_WEIGHT_BYTES);
    static constexpr size_t kOffW3Nib = align64_cpu(kOffW1Sc + DS_EXPERT_SCALE_BYTES);
    static constexpr size_t kOffW3Sc = align64_cpu(kOffW3Nib + DS_EXPERT_WEIGHT_BYTES);
    static constexpr size_t kOffW2Nib = align64_cpu(kOffW3Sc + DS_EXPERT_SCALE_BYTES);
    static constexpr size_t kOffW2Sc = align64_cpu(kOffW2Nib + DS_EXPERT_WEIGHT_BYTES);
    static constexpr size_t kExpertStride = align64_cpu(kOffW2Sc + DS_EXPERT_SCALE_BYTES);

    static constexpr size_t kOffNf2W1Q2 = 0u;
    static constexpr size_t kOffNf2W1Sc = align64_cpu(kOffNf2W1Q2 + DS_EXPERT_NF2_WEIGHT_BYTES);
    static constexpr size_t kOffNf2W3Q2 = align64_cpu(kOffNf2W1Sc + DS_EXPERT_NF2_SCALE_BYTES);
    static constexpr size_t kOffNf2W3Sc = align64_cpu(kOffNf2W3Q2 + DS_EXPERT_NF2_WEIGHT_BYTES);
    static constexpr size_t kOffNf2W2Q2 = align64_cpu(kOffNf2W3Sc + DS_EXPERT_NF2_SCALE_BYTES);
    static constexpr size_t kOffNf2W2Sc = align64_cpu(kOffNf2W2Q2 + DS_EXPERT_NF2_WEIGHT_BYTES);
    static constexpr size_t kNf2ExpertStride = align64_cpu(kOffNf2W2Sc + DS_EXPERT_NF2_SCALE_BYTES);

    static void drop_interior_4k(const uint8_t *p, size_t len) noexcept {
        constexpr uintptr_t kPage = 4096u;
        const uintptr_t a = (reinterpret_cast<uintptr_t>(p) + kPage - 1u) & ~(kPage - 1u);
        const uintptr_t b = (reinterpret_cast<uintptr_t>(p) + len) & ~(kPage - 1u);
        if (b > a) {
            (void)::madvise(reinterpret_cast<void *>(a), b - a, MADV_DONTNEED);
        }
    }

    struct OrigFileLoc {
        int fd[6]{-1, -1, -1, -1, -1, -1};
        uint64_t off[6]{};
    };

    static bool pread_full(int fd, uint64_t off, uint8_t *dst, size_t nbytes) noexcept {
        if (fd < 0) return false;
        size_t done = 0u;
        while (done < nbytes) {
            const ssize_t r = ::pread(fd, dst + done, nbytes - done, static_cast<off_t>(off + done));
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

    ExpertPtrs experts[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS]{};
    ExpertPtrs orig_experts[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS]{};
    OrigFileLoc orig_locs[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS]{};
    int32_t arena_slot_of[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS];
    std::vector<std::pair<uint16_t, uint16_t>> arena_slot_owner;
    size_t recycle_cursor = 0u;
    uint64_t dynamic_repin_count = 0u;
    bool ready = false;
    bool auto_threads = false;
    uint32_t n_threads = 0u;

    uint8_t *pinned_arena = nullptr;
    size_t pinned_arena_bytes = 0u;
    size_t pinned_count = 0u;
    bool nf2_mode = false;

    std::vector<uint16_t> hidden_storage; // [kMaxRows * 6 * kInner]
    std::vector<WorkerScratch> worker_scratches;

    std::mutex call_mu;
    std::mutex mu;
    std::condition_variable cv;
    std::mutex mu_smt;
    std::condition_variable cv_smt;
    std::atomic<bool> stop{false};
    alignas(64) std::atomic<uint64_t> epoch{0u};
    alignas(64) std::atomic<uint32_t> sleeping_workers{0u};
    alignas(64) std::atomic<uint64_t> smt_epoch{0u};
    alignas(64) std::atomic<uint32_t> sleeping_smt_workers{0u};
    JobState job{};
    std::vector<std::thread> workers;

    Impl() {
        std::memset(arena_slot_of, -1, sizeof(arena_slot_of));
    }

    ~Impl() {
        stop_pool();
        release_arena();
    }

    void release_arena() noexcept {
        for (uint32_t l = 0u; l < DS_NUM_LAYERS; ++l) {
            for (uint32_t e = 0u; e < DS_NUM_ROUTED_EXPERTS; ++e) {
                if (arena_slot_of[l][e] >= 0) {
                    experts[l][e] = orig_experts[l][e];
                    arena_slot_of[l][e] = -1;
                }
            }
        }
        arena_slot_owner.clear();
        recycle_cursor = 0u;
        dynamic_repin_count = 0u;
        if (pinned_arena != nullptr && pinned_arena_bytes > 0u) {
            ::munmap(pinned_arena, pinned_arena_bytes);
        }
        pinned_arena = nullptr;
        pinned_arena_bytes = 0u;
        pinned_count = 0u;
        nf2_mode = false;
    }

    void start_pool(uint32_t threads) {
        stop_pool();
        n_threads = std::max(1u, threads);
        hidden_storage.resize(size_t(kMaxRows) * 6u * kInner);
        worker_scratches.resize(n_threads);
        stop.store(false, std::memory_order_relaxed);
        epoch.store(0u, std::memory_order_relaxed);
        sleeping_workers.store(0u, std::memory_order_relaxed);
        smt_epoch.store(0u, std::memory_order_relaxed);
        sleeping_smt_workers.store(0u, std::memory_order_relaxed);
        // Spawn (n_threads - 1) background workers; caller thread also participates (scratch index 0)!
        workers.reserve(n_threads > 1u ? (n_threads - 1u) : 0u);
        for (uint32_t t = 1u; t < n_threads; ++t) {
            workers.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    void stop_pool() noexcept {
        if (workers.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            std::lock_guard<std::mutex> lk_smt(mu_smt);
            stop.store(true, std::memory_order_release);
            epoch.fetch_add(1u, std::memory_order_release);
            smt_epoch.fetch_add(1u, std::memory_order_release);
        }
        cv.notify_all();
        cv_smt.notify_all();
        for (auto &w : workers) {
            if (w.joinable()) w.join();
        }
        workers.clear();
    }

    void worker_loop(uint32_t worker_id) {
#ifdef __linux__
        // Stage-32B: On 8C/16T Zen 5 (CPU 0..7 = physical cores, CPU 8..15 = SMT siblings),
        // pin primary workers 1..7 to physical cores 1..7 (leaving CPU 0 free for caller) and
        // on-demand SMT workers 8..11 to CPU 8..11.
        if (auto_threads && std::thread::hardware_concurrency() >= 16u && worker_id < 16u) {
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            CPU_SET(static_cast<int>(worker_id), &cpuset);
            (void)::pthread_setaffinity_np(::pthread_self(), sizeof(cpuset), &cpuset);
        }
#endif
        const bool is_smt = (worker_id >= 8u);
        uint64_t next_epoch = 1u;
        for (;;) {
            if (!is_smt) {
                // Brief spin (~9 ms on Zen 5) to stay hot across all 40 layers with zero futex wakeups.
                for (int spin = 0;
                     spin < 700000 && !stop.load(std::memory_order_acquire) &&
                     epoch.load(std::memory_order_acquire) < next_epoch;
                     ++spin) {
                    _mm_pause();
                }
                if (!stop.load(std::memory_order_acquire) && epoch.load(std::memory_order_acquire) < next_epoch) {
                    std::unique_lock<std::mutex> lk(mu);
                    sleeping_workers.fetch_add(1u, std::memory_order_seq_cst);
                    cv.wait(lk, [&]() {
                        return stop.load(std::memory_order_acquire) ||
                               epoch.load(std::memory_order_acquire) >= next_epoch;
                    });
                    sleeping_workers.fetch_sub(1u, std::memory_order_relaxed);
                }
            } else {
                // Stage-32B: On-demand SMT workers stay in HLT (cv_smt.wait) during small decode bursts
                // so Zen-5 physical cores 0..3 remain in full-width ST mode; once woken for prefill or
                // heavy (>8 expert) batches, spin briefly (~2 ms) across consecutive layers then re-park.
                const int max_spin = (next_epoch > 1u) ? 150000 : 0;
                for (int spin = 0;
                     spin < max_spin && !stop.load(std::memory_order_acquire) &&
                     smt_epoch.load(std::memory_order_acquire) < next_epoch;
                     ++spin) {
                    _mm_pause();
                }
                if (!stop.load(std::memory_order_acquire) && smt_epoch.load(std::memory_order_acquire) < next_epoch) {
                    std::unique_lock<std::mutex> lk(mu_smt);
                    sleeping_smt_workers.fetch_add(1u, std::memory_order_seq_cst);
                    cv_smt.wait(lk, [&]() {
                        return stop.load(std::memory_order_acquire) ||
                               smt_epoch.load(std::memory_order_acquire) >= next_epoch;
                    });
                    sleeping_smt_workers.fetch_sub(1u, std::memory_order_relaxed);
                }
            }
            if (stop.load(std::memory_order_acquire)) return;
            execute_job_worker(job, worker_scratches[worker_id]);
            ++next_epoch;
        }
    }

    void compute_layer_impl(uint32_t layer, const uint16_t *h_norm_bf16, uint32_t m_rows,
                            const DsCpuExpertTask *tasks, uint32_t num_tasks, float *out_f32,
                            bool allow_expert_parallel) {
        if (!ready || layer >= DS_NUM_LAYERS || m_rows == 0u || m_rows > kMaxRows) {
            return;
        }
        if (num_tasks == 0u) {
            std::memset(out_f32, 0, size_t(m_rows) * kWidth * sizeof(float));
            return;
        }

        std::lock_guard<std::mutex> call_lk(call_mu);
        job.h_norm_bf16 = h_norm_bf16;
        job.out_f32 = out_f32;
        job.m_rows = m_rows;
        job.hidden_buf = hidden_storage.data();

        uint32_t n_act = 0u;
        uint32_t pair_cursor = 0u;
        for (uint32_t i = 0u; i < num_tasks && n_act < kMaxTasks; ++i) {
            const uint16_t eid = tasks[i].expert_id;
            if (eid >= DS_NUM_ROUTED_EXPERTS) continue;
            ActiveTask &at = job.tasks[n_act];
            at.active_rows = 0u;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                if (tasks[i].weights[r] != 0.0f) {
                    at.row_idx[at.active_rows] = static_cast<uint16_t>(r);
                    at.row_w[at.active_rows] = tasks[i].weights[r];
                    ++at.active_rows;
                }
            }
            if (at.active_rows == 0u) continue;
            at.ptrs = experts[layer][eid];
            at.hidden_base = pair_cursor;
            pair_cursor += at.active_rows;
            ++n_act;
        }

        if (n_act == 0u) {
            std::memset(out_f32, 0, size_t(m_rows) * kWidth * sizeof(float));
            return;
        }

        // Stage-32B: Use <=8 physical Zen-5 cores on small decode batches (zero SMT ROB split!)
        // and wake on-demand SMT workers (8..n_threads-1) only for heavy decode (>8 misses) or prefill.
        const uint32_t active_workers =
            (m_rows <= kDecodeMaxRows && n_act <= 8u) ? std::min(n_threads, 8u) : n_threads;

        // Stage-20A: Choose hybrid expert-parallel / chunk-parallel split for decode (m_rows <= kDecodeMaxRows).
        // When n_act >= 4: run full waves expert-parallel (zero P1->P2 barrier, L1D-private h, L2-private y);
        // if a small tail (1..3 experts) remains after full active_workers waves, finish that tail chunk-parallel
        // across all active cores so no single core stalls the wave!
        uint32_t num_ep = 0u;
        if (allow_expert_parallel && m_rows <= kDecodeMaxRows && n_act >= 4u) {
            const uint32_t tail = (active_workers > 1u) ? (n_act % active_workers) : 0u;
            if (tail == 0u || tail >= 4u) {
                num_ep = n_act;
            } else {
                num_ep = n_act - tail;
            }
        }
        const uint32_t num_cp = n_act - num_ep;

        if (num_cp > 0u) {
            const size_t need_hidden = size_t(pair_cursor) * kInner;
            if (need_hidden > hidden_storage.size()) {
                hidden_storage.resize(need_hidden);
            }
            job.hidden_buf = hidden_storage.data();
        }
        job.num_active = n_act;
        job.active_workers = active_workers;
        job.num_ep = num_ep;
        job.num_cp = num_cp;
        job.total_p1_chunks = num_cp * kP1ChunksPerExpert;
        job.next_ep.store(0u, std::memory_order_relaxed);
        job.next_p1.store(0u, std::memory_order_relaxed);
        job.done_p1.store(0u, std::memory_order_relaxed);
        job.next_p2.store(0u, std::memory_order_relaxed);
        job.done_p2.store(0u, std::memory_order_relaxed);
        job.done_workers.store(0u, std::memory_order_relaxed);

        if (!workers.empty()) {
            // Wake primary physical-core workers lock-free; only touch mutex/cv if any worker fell asleep.
            epoch.fetch_add(1u, std::memory_order_seq_cst);
            if (sleeping_workers.load(std::memory_order_seq_cst) > 0u) {
                {
                    std::lock_guard<std::mutex> lk(mu);
                }
                cv.notify_all();
            }
            if (active_workers > 8u) {
                smt_epoch.fetch_add(1u, std::memory_order_seq_cst);
                if (sleeping_smt_workers.load(std::memory_order_seq_cst) > 0u) {
                    {
                        std::lock_guard<std::mutex> lk(mu_smt);
                    }
                    cv_smt.notify_all();
                }
            }
        }

        // Caller thread also executes work (scratch index 0)!
        execute_job_worker(job, worker_scratches[0]);

        // Stage-20B: Wait unconditionally for ALL active_workers participants to finish execute_job_worker
        // BEFORE reading worker_scratches or returning (prevents cross-epoch JobState overwrite races!).
        if (num_cp > 0u) {
            while (job.done_p2.load(std::memory_order_acquire) < kP2Chunks) {
                _mm_pause();
            }
        }
        while (job.done_workers.load(std::memory_order_acquire) < active_workers) {
            _mm_pause();
        }

        // Stage-20A: Single AVX-512 row-sparse reduction of L2-resident local_y buffers into out_f32.
        if (num_ep > 0u) {
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const uint8_t bit = static_cast<uint8_t>(1u << r);
                float *dst_r = out_f32 + size_t(r) * kWidth;
                bool row_init = (num_cp > 0u);
                for (uint32_t w = 0u; w < active_workers; ++w) {
                    if ((worker_scratches[w].local_y_row_mask & bit) == 0u) continue;
                    const float *src_r = worker_scratches[w].local_y + size_t(r) * kWidth;
                    if (!row_init) {
                        std::memcpy(dst_r, src_r, kWidth * sizeof(float));
                        row_init = true;
                    } else {
                        for (size_t i = 0u; i < kWidth; i += 16u) {
                            const __m512 a = _mm512_loadu_ps(dst_r + i);
                            const __m512 b = _mm512_loadu_ps(src_r + i);
                            _mm512_storeu_ps(dst_r + i, _mm512_add_ps(a, b));
                        }
                    }
                }
                if (!row_init) {
                    std::memset(dst_r, 0, kWidth * sizeof(float));
                }
            }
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
            Impl::OrigFileLoc &loc = impl_->orig_locs[l][e];
            auto find_req = [&](const char *suffix, size_t expected_bytes, int slot_idx) -> const uint8_t * {
                std::snprintf(name, sizeof(name), "layers.%u.ffn.experts.%u.%s", l, e, suffix);
                const DsTensorView *tv = sf.find(name);
                if (!tv || tv->nbytes != expected_bytes) return nullptr;
                loc.fd[slot_idx] = sf.shard_fd(tv->shard_index);
                loc.off[slot_idx] = tv->file_offset;
                return tv->data;
            };
            ExpertPtrs &ep = impl_->experts[l][e];
            ep.w1_nib = find_req("w1.weight", DS_EXPERT_WEIGHT_BYTES, 0);
            ep.w1_sc = find_req("w1.scale", DS_EXPERT_SCALE_BYTES, 1);
            ep.w3_nib = find_req("w3.weight", DS_EXPERT_WEIGHT_BYTES, 2);
            ep.w3_sc = find_req("w3.scale", DS_EXPERT_SCALE_BYTES, 3);
            ep.w2_nib = find_req("w2.weight", DS_EXPERT_WEIGHT_BYTES, 4);
            ep.w2_sc = find_req("w2.scale", DS_EXPERT_SCALE_BYTES, 5);
            if (!ep.w1_nib || !ep.w1_sc || !ep.w3_nib || !ep.w3_sc || !ep.w2_nib || !ep.w2_sc) {
                if (err) {
                    *err = "DsCpuExperts::init: missing or invalid MXFP4 tensor for expert (" +
                           std::to_string(l) + ", " + std::to_string(e) + ")";
                }
                return false;
            }
            impl_->orig_experts[l][e] = ep;
            impl_->arena_slot_of[l][e] = -1;
        }
    }

    uint32_t threads = num_threads;
    impl_->auto_threads = (num_threads == 0u);
    if (threads == 0u) {
        const uint32_t hw = std::thread::hardware_concurrency();
        // On 8C/16T Zen 5 (Ryzen 7 9700X), 8 physical-core threads saturate DDR5 without SMT L1D/L2 thrash.
        threads = (hw >= 16u) ? 8u : std::max(1u, hw);
    }
    impl_->start_pool(threads);
    impl_->ready = true;
    return true;
}

bool DsCpuExperts::pin_cold_experts_in_ram(const std::vector<std::pair<uint16_t, uint16_t>> &cold_order,
                                           size_t max_experts, uint32_t copy_threads, std::string *err) {
    if (!impl_ || !impl_->ready) {
        if (err) *err = "DsCpuExperts::pin_cold_experts_in_ram: not initialized";
        return false;
    }

    std::lock_guard<std::mutex> call_lk(impl_->call_mu);

    // Filter valid, deduplicated (layer, expert_id) entries up to max_experts.
    std::vector<std::pair<uint16_t, uint16_t>> targets;
    targets.reserve(std::min(cold_order.size(), max_experts));
    std::vector<uint8_t> seen(size_t(DS_NUM_LAYERS) * DS_NUM_ROUTED_EXPERTS, 0u);
    for (const auto &[l, e] : cold_order) {
        if (targets.size() >= max_experts) break;
        if (l >= DS_NUM_LAYERS || e >= DS_NUM_ROUTED_EXPERTS) continue;
        const size_t key = size_t(l) * DS_NUM_ROUTED_EXPERTS + size_t(e);
        if (seen[key] != 0u) continue;
        seen[key] = 1u;
        targets.emplace_back(l, e);
    }
    if (targets.empty()) {
        return true;
    }

    // Release any prior arena FIRST (orig_experts always holds valid immutable safetensors views)
    // so peak DDR5 footprint never doubles on re-pin.
    impl_->release_arena();

    const size_t total_bytes = targets.size() * Impl::kExpertStride;
    void *mapped = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapped == MAP_FAILED) {
        if (err) {
            *err = "DsCpuExperts::pin_cold_experts_in_ram: mmap(" + std::to_string(total_bytes) +
                   " B) failed: " + std::strerror(errno);
        }
        return false;
    }
    (void)::madvise(mapped, total_bytes, MADV_HUGEPAGE);

    auto *arena = static_cast<uint8_t *>(mapped);
    impl_->arena_slot_owner.assign(targets.size(), {uint16_t(0u), uint16_t(0u)});
    const size_t n_threads = std::min<size_t>(std::max<uint32_t>(1u, copy_threads), targets.size());
    std::atomic<size_t> next_idx{0u};

    auto worker = [&]() {
        for (;;) {
            const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= targets.size()) break;
            const auto [l, e] = targets[idx];
            const ExpertPtrs &src = impl_->orig_experts[l][e];
            const Impl::OrigFileLoc &loc = impl_->orig_locs[l][e];
            ExpertPtrs &ep = impl_->experts[l][e];
            uint8_t *base = arena + idx * Impl::kExpertStride;

            uint8_t *d_w1_nib = base + Impl::kOffW1Nib;
            uint8_t *d_w1_sc = base + Impl::kOffW1Sc;
            uint8_t *d_w3_nib = base + Impl::kOffW3Nib;
            uint8_t *d_w3_sc = base + Impl::kOffW3Sc;
            uint8_t *d_w2_nib = base + Impl::kOffW2Nib;
            uint8_t *d_w2_sc = base + Impl::kOffW2Sc;

            // Stage-24B: Stream directly via ::pread (zero PTEs mapped!) + immediate POSIX_FADV_DONTNEED
            // so Linux actually evicts the file page cache (<256 MiB transient cache, ZERO swap-outs!).
            auto read_weight = [&](int w_idx, const uint8_t *w_fb, uint8_t *w_dst) {
                if (Impl::pread_full(loc.fd[w_idx], loc.off[w_idx], w_dst, DS_EXPERT_WEIGHT_BYTES)) {
                    (void)::posix_fadvise(loc.fd[w_idx], static_cast<off_t>(loc.off[w_idx]),
                                          static_cast<off_t>(DS_EXPERT_WEIGHT_BYTES), POSIX_FADV_DONTNEED);
                } else {
                    std::memcpy(w_dst, w_fb, DS_EXPERT_WEIGHT_BYTES);
                    Impl::drop_interior_4k(w_fb, DS_EXPERT_WEIGHT_BYTES);
                }
            };
            auto read_scale = [&](int s_idx, const uint8_t *s_fb, uint8_t *s_dst) {
                if (!Impl::pread_full(loc.fd[s_idx], loc.off[s_idx], s_dst, DS_EXPERT_SCALE_BYTES)) {
                    std::memcpy(s_dst, s_fb, DS_EXPERT_SCALE_BYTES);
                }
            };

            read_weight(0, src.w1_nib, d_w1_nib);
            read_scale(1, src.w1_sc, d_w1_sc);
            read_weight(2, src.w3_nib, d_w3_nib);
            read_scale(3, src.w3_sc, d_w3_sc);
            read_weight(4, src.w2_nib, d_w2_nib);
            read_scale(5, src.w2_sc, d_w2_sc);

            ep.w1_nib = d_w1_nib;
            ep.w1_sc = d_w1_sc;
            ep.w3_nib = d_w3_nib;
            ep.w3_sc = d_w3_sc;
            ep.w2_nib = d_w2_nib;
            ep.w2_sc = d_w2_sc;
            impl_->arena_slot_of[l][e] = static_cast<int32_t>(idx);
            impl_->arena_slot_owner[idx] = {l, e};
        }
    };

    std::vector<std::thread> copiers;
    copiers.reserve(n_threads > 1u ? (n_threads - 1u) : 0u);
    for (size_t t = 1u; t < n_threads; ++t) {
        copiers.emplace_back(worker);
    }
    worker();
    for (auto &th : copiers) {
        if (th.joinable()) th.join();
    }

    impl_->pinned_arena = arena;
    impl_->pinned_arena_bytes = total_bytes;
    impl_->pinned_count = targets.size();
    impl_->nf2_mode = false;
    impl_->recycle_cursor = 0u;
    impl_->dynamic_repin_count = 0u;
    return true;
}

void ds_quantize_mxfp4_matrix_to_nf2(const uint8_t *src_nib, const uint8_t *src_sc,
                                     uint32_t rows, uint32_t cols,
                                     uint8_t *dst_q2, uint8_t *dst_sc) noexcept {
    const uint32_t nib_cols = cols >> 1u;
    const uint32_t sc32_cols = cols >> 5u;
    const uint32_t q2_cols = cols >> 2u;
    const uint32_t sc16_cols = cols >> 4u;

    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t *r_nib = src_nib + size_t(r) * nib_cols;
        const uint8_t *r_sc = src_sc + size_t(r) * sc32_cols;
        uint8_t *d_q2 = dst_q2 + size_t(r) * q2_cols;
        uint8_t *d_sc = dst_sc + size_t(r) * sc16_cols;

        for (uint32_t b32 = 0u; b32 < sc32_cols; ++b32) {
            const int s = int(r_sc[b32]);
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint8_t *in8 = r_nib + size_t(b32) * 16u + half * 8u;
                uint8_t *out4 = d_q2 + size_t(b32) * 8u + half * 4u;
                uint8_t *out_sc = d_sc + size_t(b32) * 2u + half;

                const uint8_t b0 = in8[0], b1 = in8[1], b2 = in8[2], b3 = in8[3];
                const uint8_t b4 = in8[4], b5 = in8[5], b6 = in8[6], b7 = in8[7];
                if (((b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7) & 0x77u) == 0u) {
                    *out_sc = 0u;
                    out4[0] = 0xAAu;
                    out4[1] = 0xAAu;
                    out4[2] = 0xAAu;
                    out4[3] = 0xAAu;
                    continue;
                }

                uint32_t best_err = 0xFFFFFFFFu;
                int best_d = 2;
                int best_e = std::clamp(s + 1, 3, 254);
                for (int d = 0; d < 5; ++d) {
                    const int cand_e = s + (d - 1);
                    if (cand_e < 3 || cand_e > 254) continue;
                    const uint16_t *et = kNf2Quant.byte_err2[d];
                    const uint32_t err = uint32_t(et[b0]) + uint32_t(et[b1]) + uint32_t(et[b2]) +
                                         uint32_t(et[b3]) + uint32_t(et[b4]) + uint32_t(et[b5]) +
                                         uint32_t(et[b6]) + uint32_t(et[b7]);
                    if (err < best_err) {
                        best_err = err;
                        best_d = d;
                        best_e = cand_e;
                    }
                }
                const uint8_t *ct = kNf2Quant.byte_code4[best_d];
                *out_sc = static_cast<uint8_t>(best_e);
                out4[0] = static_cast<uint8_t>(ct[b0] | (ct[b1] << 4u));
                out4[1] = static_cast<uint8_t>(ct[b2] | (ct[b3] << 4u));
                out4[2] = static_cast<uint8_t>(ct[b4] | (ct[b5] << 4u));
                out4[3] = static_cast<uint8_t>(ct[b6] | (ct[b7] << 4u));
            }
        }
    }
}

bool DsCpuExperts::pin_cold_experts_nf2_in_ram(const std::vector<std::pair<uint16_t, uint16_t>> &cold_order,
                                               size_t max_experts, uint32_t copy_threads, std::string *err) {
    if (!impl_ || !impl_->ready) {
        if (err) *err = "DsCpuExperts::pin_cold_experts_nf2_in_ram: not initialized";
        return false;
    }

    std::lock_guard<std::mutex> call_lk(impl_->call_mu);

    std::vector<std::pair<uint16_t, uint16_t>> targets;
    targets.reserve(std::min(cold_order.size(), max_experts));
    std::vector<uint8_t> seen(size_t(DS_NUM_LAYERS) * DS_NUM_ROUTED_EXPERTS, 0u);
    for (const auto &[l, e] : cold_order) {
        if (targets.size() >= max_experts) break;
        if (l >= DS_NUM_LAYERS || e >= DS_NUM_ROUTED_EXPERTS) continue;
        const size_t key = size_t(l) * DS_NUM_ROUTED_EXPERTS + size_t(e);
        if (seen[key] != 0u) continue;
        seen[key] = 1u;
        targets.emplace_back(l, e);
    }
    if (targets.empty()) {
        return true;
    }

    impl_->release_arena();

    const size_t total_bytes = targets.size() * Impl::kNf2ExpertStride;
    void *mapped = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapped == MAP_FAILED) {
        if (err) {
            *err = "DsCpuExperts::pin_cold_experts_nf2_in_ram: mmap(" + std::to_string(total_bytes) +
                   " B) failed: " + std::strerror(errno);
        }
        return false;
    }
    (void)::madvise(mapped, total_bytes, MADV_HUGEPAGE);

    auto *arena = static_cast<uint8_t *>(mapped);
    impl_->arena_slot_owner.assign(targets.size(), {uint16_t(0u), uint16_t(0u)});
    const size_t n_threads = std::min<size_t>(std::max<uint32_t>(1u, copy_threads), targets.size());
    std::atomic<size_t> next_idx{0u};

    auto worker = [&]() {
        std::vector<uint8_t> tmp_w(DS_EXPERT_WEIGHT_BYTES);
        std::vector<uint8_t> tmp_s(DS_EXPERT_SCALE_BYTES);
        for (;;) {
            const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= targets.size()) break;
            const auto [l, e] = targets[idx];
            const ExpertPtrs &src = impl_->orig_experts[l][e];
            const Impl::OrigFileLoc &loc = impl_->orig_locs[l][e];
            ExpertPtrs &ep = impl_->experts[l][e];
            uint8_t *base = arena + idx * Impl::kNf2ExpertStride;

            uint8_t *d_w1_q2 = base + Impl::kOffNf2W1Q2;
            uint8_t *d_w1_sc = base + Impl::kOffNf2W1Sc;
            uint8_t *d_w3_q2 = base + Impl::kOffNf2W3Q2;
            uint8_t *d_w3_sc = base + Impl::kOffNf2W3Sc;
            uint8_t *d_w2_q2 = base + Impl::kOffNf2W2Q2;
            uint8_t *d_w2_sc = base + Impl::kOffNf2W2Sc;

            auto read_and_quant = [&](int w_idx, int s_idx, const uint8_t *w_fb, const uint8_t *s_fb,
                                      uint32_t rows, uint32_t cols, uint8_t *dst_q2, uint8_t *dst_sc) {
                const uint8_t *w_ptr = tmp_w.data();
                const uint8_t *s_ptr = tmp_s.data();
                if (Impl::pread_full(loc.fd[w_idx], loc.off[w_idx], tmp_w.data(), DS_EXPERT_WEIGHT_BYTES)) {
                    (void)::posix_fadvise(loc.fd[w_idx], static_cast<off_t>(loc.off[w_idx]),
                                          static_cast<off_t>(DS_EXPERT_WEIGHT_BYTES), POSIX_FADV_DONTNEED);
                } else {
                    w_ptr = w_fb;
                }
                if (!Impl::pread_full(loc.fd[s_idx], loc.off[s_idx], tmp_s.data(), DS_EXPERT_SCALE_BYTES)) {
                    s_ptr = s_fb;
                }
                ds_quantize_mxfp4_matrix_to_nf2(w_ptr, s_ptr, rows, cols, dst_q2, dst_sc);
                if (w_ptr == w_fb) {
                    Impl::drop_interior_4k(w_fb, DS_EXPERT_WEIGHT_BYTES);
                }
            };

            read_and_quant(0, 1, src.w1_nib, src.w1_sc, kInner, kWidth, d_w1_q2, d_w1_sc);
            read_and_quant(2, 3, src.w3_nib, src.w3_sc, kInner, kWidth, d_w3_q2, d_w3_sc);
            read_and_quant(4, 5, src.w2_nib, src.w2_sc, kWidth, kInner, d_w2_q2, d_w2_sc);

            ep.w1_nib = d_w1_q2;
            ep.w1_sc = d_w1_sc;
            ep.w3_nib = d_w3_q2;
            ep.w3_sc = d_w3_sc;
            ep.w2_nib = d_w2_q2;
            ep.w2_sc = d_w2_sc;
            ep.is_nf2 = true;
            impl_->arena_slot_of[l][e] = static_cast<int32_t>(idx);
            impl_->arena_slot_owner[idx] = {l, e};
        }
    };

    std::vector<std::thread> copiers;
    copiers.reserve(n_threads > 1u ? (n_threads - 1u) : 0u);
    for (size_t t = 1u; t < n_threads; ++t) {
        copiers.emplace_back(worker);
    }
    worker();
    for (auto &th : copiers) {
        if (th.joinable()) th.join();
    }

    impl_->pinned_arena = arena;
    impl_->pinned_arena_bytes = total_bytes;
    impl_->pinned_count = targets.size();
    impl_->nf2_mode = true;
    impl_->recycle_cursor = 0u;
    impl_->dynamic_repin_count = 0u;
    // Stage-31: On 8C/16T Zen 5, compact 11.06 MiB K-NF2 experts benefit from 12 SMT threads to hide
    // VPMULTISHIFTQB+VPERMW+VDPBF16PS instruction latency and saturate DDR5 bandwidth (override via DS_CPU_THREADS).
    if (impl_->auto_threads && std::thread::hardware_concurrency() >= 16u && impl_->n_threads < 12u) {
        const char *env_t = std::getenv("DS_CPU_THREADS");
        if (env_t == nullptr || *env_t == '\0') {
            impl_->start_pool(12u);
        }
    }
    return true;
}

void DsCpuExperts::shutdown() noexcept {
    if (impl_) {
        impl_->stop_pool();
        impl_->release_arena();
        impl_->ready = false;
    }
}

bool DsCpuExperts::is_ready() const noexcept {
    return impl_ && impl_->ready;
}

bool DsCpuExperts::is_nf2_mode() const noexcept {
    return impl_ && impl_->nf2_mode;
}

uint32_t DsCpuExperts::num_threads() const noexcept {
    return impl_ ? impl_->n_threads : 0u;
}

size_t DsCpuExperts::pinned_expert_count() const noexcept {
    return impl_ ? impl_->pinned_count : 0u;
}

size_t DsCpuExperts::pinned_arena_bytes() const noexcept {
    return impl_ ? impl_->pinned_arena_bytes : 0u;
}

bool DsCpuExperts::is_expert_pinned(uint32_t layer, uint32_t expert_id) const noexcept {
    if (!impl_ || !impl_->ready || layer >= DS_NUM_LAYERS || expert_id >= DS_NUM_ROUTED_EXPERTS) {
        return false;
    }
    return impl_->arena_slot_of[layer][expert_id] >= 0;
}

uint64_t DsCpuExperts::dynamic_repin_count() const noexcept {
    return impl_ ? impl_->dynamic_repin_count : 0u;
}

bool DsCpuExperts::ensure_expert_pinned(uint16_t layer, uint16_t expert_id,
                                        const uint32_t slot_table[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS]) noexcept {
    if (!impl_ || !impl_->ready || layer >= DS_NUM_LAYERS || expert_id >= DS_NUM_ROUTED_EXPERTS) {
        return false;
    }
    if (impl_->pinned_arena == nullptr || impl_->pinned_count == 0u) {
        return true;
    }
    if (impl_->arena_slot_of[layer][expert_id] >= 0) {
        return true;
    }

    std::lock_guard<std::mutex> call_lk(impl_->call_mu);
    if (impl_->arena_slot_of[layer][expert_id] >= 0) {
        return true;
    }

    const size_t n = impl_->pinned_count;
    for (size_t step = 0u; step < n; ++step) {
        const size_t s = (impl_->recycle_cursor + step) % n;
        const auto [ol, oe] = impl_->arena_slot_owner[s];
        if (ol == layer && oe == expert_id) {
            continue;
        }
        if (slot_table != nullptr && slot_table[ol][oe] != 0u) {
            // Recycle DDR5 slot `s` whose current owner (ol, oe) is resident in GDDR6!
            impl_->recycle_cursor = (s + 1u) % n;
            impl_->experts[ol][oe] = impl_->orig_experts[ol][oe];
            impl_->arena_slot_of[ol][oe] = -1;

            const ExpertPtrs &src = impl_->orig_experts[layer][expert_id];
            const Impl::OrigFileLoc &loc = impl_->orig_locs[layer][expert_id];
            ExpertPtrs &dst = impl_->experts[layer][expert_id];

            if (impl_->nf2_mode) {
                uint8_t *base = impl_->pinned_arena + s * Impl::kNf2ExpertStride;
                uint8_t *d_w1_q2 = base + Impl::kOffNf2W1Q2;
                uint8_t *d_w1_sc = base + Impl::kOffNf2W1Sc;
                uint8_t *d_w3_q2 = base + Impl::kOffNf2W3Q2;
                uint8_t *d_w3_sc = base + Impl::kOffNf2W3Sc;
                uint8_t *d_w2_q2 = base + Impl::kOffNf2W2Q2;
                uint8_t *d_w2_sc = base + Impl::kOffNf2W2Sc;

                auto read_quant = [&](int w_idx, int s_idx, const uint8_t *w_fb, const uint8_t *s_fb,
                                      uint32_t rows, uint32_t cols, uint8_t *dst_q2, uint8_t *dst_sc) {
                    std::vector<uint8_t> tmp_w(DS_EXPERT_WEIGHT_BYTES);
                    std::vector<uint8_t> tmp_s(DS_EXPERT_SCALE_BYTES);
                    const uint8_t *w_ptr = tmp_w.data();
                    const uint8_t *s_ptr = tmp_s.data();
                    if (Impl::pread_full(loc.fd[w_idx], loc.off[w_idx], tmp_w.data(), DS_EXPERT_WEIGHT_BYTES)) {
                        (void)::posix_fadvise(loc.fd[w_idx], static_cast<off_t>(loc.off[w_idx]),
                                              static_cast<off_t>(DS_EXPERT_WEIGHT_BYTES), POSIX_FADV_DONTNEED);
                    } else {
                        w_ptr = w_fb;
                    }
                    if (!Impl::pread_full(loc.fd[s_idx], loc.off[s_idx], tmp_s.data(), DS_EXPERT_SCALE_BYTES)) {
                        s_ptr = s_fb;
                    }
                    ds_quantize_mxfp4_matrix_to_nf2(w_ptr, s_ptr, rows, cols, dst_q2, dst_sc);
                    if (w_ptr == w_fb) {
                        Impl::drop_interior_4k(w_fb, DS_EXPERT_WEIGHT_BYTES);
                    }
                };
                std::thread t_w1([&]() { read_quant(0, 1, src.w1_nib, src.w1_sc, kInner, kWidth, d_w1_q2, d_w1_sc); });
                std::thread t_w3([&]() { read_quant(2, 3, src.w3_nib, src.w3_sc, kInner, kWidth, d_w3_q2, d_w3_sc); });
                read_quant(4, 5, src.w2_nib, src.w2_sc, kWidth, kInner, d_w2_q2, d_w2_sc);
                t_w1.join();
                t_w3.join();

                dst.w1_nib = d_w1_q2;
                dst.w1_sc = d_w1_sc;
                dst.w3_nib = d_w3_q2;
                dst.w3_sc = d_w3_sc;
                dst.w2_nib = d_w2_q2;
                dst.w2_sc = d_w2_sc;
                dst.is_nf2 = true;
            } else {
                uint8_t *base = impl_->pinned_arena + s * Impl::kExpertStride;

                uint8_t *d_w1_nib = base + Impl::kOffW1Nib;
                uint8_t *d_w1_sc = base + Impl::kOffW1Sc;
                uint8_t *d_w3_nib = base + Impl::kOffW3Nib;
                uint8_t *d_w3_sc = base + Impl::kOffW3Sc;
                uint8_t *d_w2_nib = base + Impl::kOffW2Nib;
                uint8_t *d_w2_sc = base + Impl::kOffW2Sc;

                // Stage-24: 3-way parallel ::pread directly from safetensors shard fds (zero mmap_lock stalls!)
                // with automatic mmap fallback and immediate POSIX_FADV_DONTNEED page-cache drop.
                auto read_pair = [&](int w_idx, int s_idx, const uint8_t *w_fb, const uint8_t *s_fb,
                                     uint8_t *w_dst, uint8_t *s_dst) {
                    if (Impl::pread_full(loc.fd[w_idx], loc.off[w_idx], w_dst, DS_EXPERT_WEIGHT_BYTES)) {
                        (void)::posix_fadvise(loc.fd[w_idx], static_cast<off_t>(loc.off[w_idx]),
                                              static_cast<off_t>(DS_EXPERT_WEIGHT_BYTES), POSIX_FADV_DONTNEED);
                    } else {
                        std::memcpy(w_dst, w_fb, DS_EXPERT_WEIGHT_BYTES);
                        Impl::drop_interior_4k(w_fb, DS_EXPERT_WEIGHT_BYTES);
                    }
                    if (!Impl::pread_full(loc.fd[s_idx], loc.off[s_idx], s_dst, DS_EXPERT_SCALE_BYTES)) {
                        std::memcpy(s_dst, s_fb, DS_EXPERT_SCALE_BYTES);
                    }
                };

                std::thread t_w1([&]() { read_pair(0, 1, src.w1_nib, src.w1_sc, d_w1_nib, d_w1_sc); });
                std::thread t_w3([&]() { read_pair(2, 3, src.w3_nib, src.w3_sc, d_w3_nib, d_w3_sc); });
                read_pair(4, 5, src.w2_nib, src.w2_sc, d_w2_nib, d_w2_sc);
                t_w1.join();
                t_w3.join();

                dst.w1_nib = d_w1_nib;
                dst.w1_sc = d_w1_sc;
                dst.w3_nib = d_w3_nib;
                dst.w3_sc = d_w3_sc;
                dst.w2_nib = d_w2_nib;
                dst.w2_sc = d_w2_sc;
                dst.is_nf2 = false;
            }

            impl_->arena_slot_of[layer][expert_id] = static_cast<int32_t>(s);
            impl_->arena_slot_owner[s] = {layer, expert_id};
            ++impl_->dynamic_repin_count;
            return true;
        }
    }

    // Fallback: remain pointing to immutable safetensors mmap view (still 100% lossless).
    impl_->experts[layer][expert_id] = impl_->orig_experts[layer][expert_id];
    return false;
}

bool DsCpuExperts::get_expert_raw_ptrs(uint32_t layer, uint32_t expert_id, DsCpuExpertRawPtrs &out) const noexcept {
    if (!impl_ || !impl_->ready || layer >= DS_NUM_LAYERS || expert_id >= DS_NUM_ROUTED_EXPERTS) {
        return false;
    }
    const ExpertPtrs &ep = impl_->experts[layer][expert_id];
    if (!ep.w1_nib || !ep.w1_sc || !ep.w3_nib || !ep.w3_sc || !ep.w2_nib || !ep.w2_sc) {
        return false;
    }
    out.w1_nib = ep.w1_nib;
    out.w1_sc = ep.w1_sc;
    out.w3_nib = ep.w3_nib;
    out.w3_sc = ep.w3_sc;
    out.w2_nib = ep.w2_nib;
    out.w2_sc = ep.w2_sc;
    out.is_nf2 = ep.is_nf2;
    return true;
}

void DsCpuExperts::compute_layer(uint32_t layer, const uint16_t *h_norm_bf16, uint32_t m_rows,
                                 const DsCpuExpertTask *tasks, uint32_t num_tasks, float *out_f32) const {
    if (!impl_) return;
    impl_->compute_layer_impl(layer, h_norm_bf16, m_rows, tasks, num_tasks, out_f32, true);
}

void DsCpuExperts::compute_layer_chunk_parallel(uint32_t layer, const uint16_t *h_norm_bf16, uint32_t m_rows,
                                                const DsCpuExpertTask *tasks, uint32_t num_tasks,
                                                float *out_f32) const {
    if (!impl_) return;
    impl_->compute_layer_impl(layer, h_norm_bf16, m_rows, tasks, num_tasks, out_f32, false);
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
    if (ep.is_nf2) {
        static constexpr float kNf2Lvl[4] = {-4.0f, -1.0f, 1.0f, 4.0f};
        for (uint32_t o = 0u; o < kInner; ++o) {
            double g_acc = 0.0;
            double u_acc = 0.0;
            const uint8_t *w1r = ep.w1_nib + size_t(o) * kWidthNf2Q2;
            const uint8_t *s1r = ep.w1_sc + size_t(o) * kWidthNf2Sc;
            const uint8_t *w3r = ep.w3_nib + size_t(o) * kWidthNf2Q2;
            const uint8_t *s3r = ep.w3_sc + size_t(o) * kWidthNf2Sc;
            for (uint32_t b = 0u; b < kWidthNf2Sc; ++b) {
                const float sc1 = (s1r[b] == 0u) ? 0.0f : std::ldexp(1.0f, int(s1r[b]) - 129);
                const float sc3 = (s3r[b] == 0u) ? 0.0f : std::ldexp(1.0f, int(s3r[b]) - 129);
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint8_t b1 = w1r[b * 4u + j];
                    const uint8_t b3 = w3r[b * 4u + j];
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        const double x = double(x_f32[b * 16u + j * 4u + c]);
                        g_acc += double(kNf2Lvl[(b1 >> (2u * c)) & 3u] * sc1) * x;
                        u_acc += double(kNf2Lvl[(b3 >> (2u * c)) & 3u] * sc3) * x;
                    }
                }
            }
            const float gv = std::min(static_cast<float>(g_acc), DS_SWIGLU_LIMIT);
            const float uv = std::clamp(static_cast<float>(u_acc), -DS_SWIGLU_LIMIT, DS_SWIGLU_LIMIT);
            const float hv = f32_silu(gv) * uv * weight;
            uint32_t u = 0u;
            std::memcpy(&u, &hv, sizeof(u));
            u += 0x7FFFu + ((u >> 16u) & 1u);
            h_f32[o] = DsSafetensors::bf16_to_f32(static_cast<uint16_t>(u >> 16u));
        }
        for (uint32_t o = 0u; o < kWidth; ++o) {
            double y_acc = 0.0;
            const uint8_t *w2r = ep.w2_nib + size_t(o) * kInnerNf2Q2;
            const uint8_t *s2r = ep.w2_sc + size_t(o) * kInnerNf2Sc;
            for (uint32_t b = 0u; b < kInnerNf2Sc; ++b) {
                const float sc2 = (s2r[b] == 0u) ? 0.0f : std::ldexp(1.0f, int(s2r[b]) - 129);
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint8_t b2 = w2r[b * 4u + j];
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        const double h = double(h_f32[b * 16u + j * 4u + c]);
                        y_acc += double(kNf2Lvl[(b2 >> (2u * c)) & 3u] * sc2) * h;
                    }
                }
            }
            out_f32[o] = static_cast<float>(y_acc);
        }
        return true;
    }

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
