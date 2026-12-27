// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ds_expert_store.h"
#include "ds_cpu_experts.h"
#include "ds_safetensors.h"

#include "../third_party/yyjson/yyjson.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#include "ioctl.h"
#pragma GCC diagnostic pop

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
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
#if defined(__AVX2__)
#include <immintrin.h>
#endif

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

#if defined(__AVX2__)
inline __m256i pack_codes_avx2(__m256i v) noexcept {
    const __m256i c77 = _mm256_set1_epi8(0x77);
    const __m256i c11 = _mm256_set1_epi8(0x11);
    const __m256i nz = _mm256_or_si256(_mm256_add_epi8(_mm256_and_si256(v, c77), c77), c77);
    v = _mm256_and_si256(v, nz);
    const __m256i s1 = _mm256_srli_epi16(v, 1);
    const __m256i s2 = _mm256_srli_epi16(v, 2);
    const __m256i swap = _mm256_and_si256(_mm256_and_si256(_mm256_xor_si256(v, s1), s2), c11);
    const __m256i mask3 = _mm256_or_si256(swap, _mm256_add_epi8(swap, swap));
    return _mm256_xor_si256(v, mask3);
}
#endif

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

inline void pack_expert_chip_from_raw_ptrs(uint32_t chip,
                                           const uint8_t *w1_nib, const uint8_t *w1_sc,
                                           const uint8_t *w3_nib, const uint8_t *w3_sc,
                                           const uint8_t *w2_nib, const uint8_t *w2_sc,
                                           uint8_t *chip_dst) noexcept {
    const DsMxfp4PackLayout &lay = mxfp4_pack_layout();
    const auto *w1_u64 = reinterpret_cast<const uint64_t *>(w1_nib);
    const auto *w2_u64 = reinterpret_cast<const uint64_t *>(w2_nib);
    const auto *w3_u64 = reinterpret_cast<const uint64_t *>(w3_nib);
    ds_ttmx_pack(w1_u64, w1_sc, lay.w13_from[chip].data(), lay.w13_sfrom[chip].data(),
                 chip_dst + 0u * DS_EXPERT_PAGE, 180u);
    ds_ttmx_pack(w3_u64, w3_sc, lay.w13_from[chip].data(), lay.w13_sfrom[chip].data(),
                 chip_dst + 180u * DS_EXPERT_PAGE, 180u);
    ds_ttmx_pack(w2_u64, w2_sc, lay.w2_from[chip].data(), lay.w2_sfrom[chip].data(),
                 chip_dst + 360u * DS_EXPERT_PAGE, 180u);
}

inline void pack_pair_direct(const uint8_t *w_nib, const uint8_t *w_sc,
                             uint32_t line0, uint32_t in_tile_a,
                             uint32_t width_bytes, uint32_t scale_cols,
                             uint8_t *tile_dst) noexcept {
    // 1. Scales: 16 rows x 2 contiguous bytes -> [sa(16) | sa(16) | sb(16) | sb(16)]
    const uint8_t *sc_ptr = w_sc + size_t(line0) * scale_cols + in_tile_a;
    uint8_t *sa_dst = tile_dst;
    uint8_t *sb_dst = tile_dst + 32u;
    for (uint32_t r = 0u; r < 16u; ++r, sc_ptr += scale_cols) {
        sa_dst[r] = static_cast<uint8_t>(sc_ptr[0] + 1u);
        sb_dst[r] = static_cast<uint8_t>(sc_ptr[1] + 1u);
    }
    std::memcpy(tile_dst + 16u, sa_dst, 16u);
    std::memcpy(tile_dst + 48u, sb_dst, 16u);

    // 2. Nibbles: 16 rows x 32 contiguous bytes -> 4 faces of 16 x 8B (a0, a1, b0, b1)
    const uint8_t *nib_ptr = w_nib + size_t(line0) * width_bytes + size_t(in_tile_a) * 16u;
    uint8_t *dst_a0 = tile_dst + 64u;
    uint8_t *dst_a1 = tile_dst + 192u;
    uint8_t *dst_b0 = tile_dst + 320u;
    uint8_t *dst_b1 = tile_dst + 448u;
#if defined(__AVX2__)
    for (uint32_t r = 0u; r < 16u; r += 4u, nib_ptr += size_t(width_bytes) * 4u) {
        const __m256i v0 = pack_codes_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(nib_ptr)));
        const __m256i v1 =
            pack_codes_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(nib_ptr + width_bytes)));
        const __m256i v2 = pack_codes_avx2(
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(nib_ptr + size_t(width_bytes) * 2u)));
        const __m256i v3 = pack_codes_avx2(
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(nib_ptr + size_t(width_bytes) * 3u)));
        const __m256i t0 = _mm256_unpacklo_epi64(v0, v1);
        const __m256i t1 = _mm256_unpackhi_epi64(v0, v1);
        const __m256i t2 = _mm256_unpacklo_epi64(v2, v3);
        const __m256i t3 = _mm256_unpackhi_epi64(v2, v3);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_a0 + r * 8u), _mm256_permute2x128_si256(t0, t2, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_a1 + r * 8u), _mm256_permute2x128_si256(t1, t3, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_b0 + r * 8u), _mm256_permute2x128_si256(t0, t2, 0x31));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_b1 + r * 8u), _mm256_permute2x128_si256(t1, t3, 0x31));
    }
#else
    auto *a0_64 = reinterpret_cast<uint64_t *>(dst_a0);
    auto *a1_64 = reinterpret_cast<uint64_t *>(dst_a1);
    auto *b0_64 = reinterpret_cast<uint64_t *>(dst_b0);
    auto *b1_64 = reinterpret_cast<uint64_t *>(dst_b1);
    for (uint32_t r = 0u; r < 16u; ++r, nib_ptr += width_bytes) {
        a0_64[r] = pack_codes(load_le64(nib_ptr + 0u));
        a1_64[r] = pack_codes(load_le64(nib_ptr + 8u));
        b0_64[r] = pack_codes(load_le64(nib_ptr + 16u));
        b1_64[r] = pack_codes(load_le64(nib_ptr + 24u));
    }
#endif
}

// Stage-13B: Direct 1-pass AVX2 packer from raw DDR5 weight/scale pointers directly into
// 8-channel bank-striped pre-staged BFP4_b pages (eliminates 20 MB raw intermediate write+read!).
inline void pack_expert_chip_to_banks(uint32_t chip,
                                      const uint8_t *w1_nib, const uint8_t *w1_sc,
                                      const uint8_t *w3_nib, const uint8_t *w3_sc,
                                      const uint8_t *w2_nib, const uint8_t *w2_sc,
                                      uint8_t *banks_c) noexcept {
    constexpr size_t kTileBytes = 576u;
    auto bank_page_dst = [banks_c](size_t p) noexcept -> uint8_t * {
        const size_t ch = p & (DS_DRAM_CHANNELS - 1u);
        const size_t bank_idx = p >> 3u;
        return banks_c + ch * DS_EXPERT_BANK_STRIDE + bank_idx * DS_EXPERT_DRAM_PAGE;
    };

    // w1: pages 0..179 (layout_mode1 = false)
    for (uint32_t p = 0u; p < 180u; ++p) {
        uint8_t *dst = bank_page_dst(p);
        const uint32_t out_tile = 18u * chip + (p / 10u);
        const uint32_t in_base = 16u * (p % 10u);
        const uint32_t line_lo = 32u * out_tile;
        const uint32_t line_hi = line_lo + 16u;
        for (uint32_t g = 0u; g < 8u; ++g) {
            pack_pair_direct(w1_nib, w1_sc, line_lo, in_base + 2u * g, 2560u, 160u, dst + size_t(g) * kTileBytes);
            pack_pair_direct(w1_nib, w1_sc, line_hi, in_base + 2u * g, 2560u, 160u, dst + size_t(8u + g) * kTileBytes);
        }
    }

    // w3: pages 180..359 (layout_mode1 = false)
    for (uint32_t p = 0u; p < 180u; ++p) {
        uint8_t *dst = bank_page_dst(180u + p);
        const uint32_t out_tile = 18u * chip + (p / 10u);
        const uint32_t in_base = 16u * (p % 10u);
        const uint32_t line_lo = 32u * out_tile;
        const uint32_t line_hi = line_lo + 16u;
        for (uint32_t g = 0u; g < 8u; ++g) {
            pack_pair_direct(w3_nib, w3_sc, line_lo, in_base + 2u * g, 2560u, 160u, dst + size_t(g) * kTileBytes);
            pack_pair_direct(w3_nib, w3_sc, line_hi, in_base + 2u * g, 2560u, 160u, dst + size_t(8u + g) * kTileBytes);
        }
    }

    // w2 part 1: pages 360..519 (layout_mode1 = false)
    const uint32_t w2_in_base = 18u * chip;
    for (uint32_t q = 0u; q < 160u; ++q) {
        uint8_t *dst = bank_page_dst(360u + q);
        const uint32_t line_lo = 32u * q;
        const uint32_t line_hi = line_lo + 16u;
        for (uint32_t g = 0u; g < 8u; ++g) {
            pack_pair_direct(w2_nib, w2_sc, line_lo, w2_in_base + 2u * g, 1152u, 72u, dst + size_t(g) * kTileBytes);
            pack_pair_direct(w2_nib, w2_sc, line_hi, w2_in_base + 2u * g, 1152u, 72u,
                             dst + size_t(8u + g) * kTileBytes);
        }
    }

    // w2 part 2: pages 520..539 (layout_mode1 = true)
    const uint32_t w2_in_tail = 18u * chip + 16u;
    for (uint32_t r = 0u; r < 20u; ++r) {
        uint8_t *dst = bank_page_dst(520u + r);
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t line_lo = 32u * (8u * r + j);
            pack_pair_direct(w2_nib, w2_sc, line_lo, w2_in_tail, 1152u, 72u, dst + size_t(2u * j + 0u) * kTileBytes);
            pack_pair_direct(w2_nib, w2_sc, line_lo + 16u, w2_in_tail, 1152u, 72u,
                             dst + size_t(2u * j + 1u) * kTileBytes);
        }
    }
}

// Stage-25/28: 1-pass AVX2/SSE4 K-NF2 pair packer into a 320 B tile (64 B BFP4_b exponents + 256 B packed 2-bit codes).
inline void pack_nf2_pair_direct(const uint8_t *w_q2, const uint8_t *w_sc,
                                 uint32_t line0, uint32_t in_tile_a,
                                 uint32_t q2_width_bytes, uint32_t scale_cols,
                                 uint8_t *tile_dst) noexcept {
    // 1. Scales: 16 rows x 4 contiguous bytes (4 faces of 16 cols) -> [f0(16) | f1(16) | f2(16) | f3(16)]
    const uint8_t *sc_ptr = w_sc + size_t(line0) * scale_cols + size_t(in_tile_a) * 2u;
    uint8_t *f0_sc = tile_dst + 0u;
    uint8_t *f1_sc = tile_dst + 16u;
    uint8_t *f2_sc = tile_dst + 32u;
    uint8_t *f3_sc = tile_dst + 48u;
#if defined(__AVX2__)
    const __m128i kScTranspose = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    for (uint32_t r = 0u; r < 16u; r += 4u, sc_ptr += size_t(scale_cols) * 4u) {
        const __m128i s = _mm_setr_epi32(
            static_cast<int>(load_le32(sc_ptr + 0u * size_t(scale_cols))),
            static_cast<int>(load_le32(sc_ptr + 1u * size_t(scale_cols))),
            static_cast<int>(load_le32(sc_ptr + 2u * size_t(scale_cols))),
            static_cast<int>(load_le32(sc_ptr + 3u * size_t(scale_cols))));
        const __m128i t = _mm_shuffle_epi8(s, kScTranspose);
        const uint32_t u0 = static_cast<uint32_t>(_mm_cvtsi128_si32(t));
        const uint32_t u1 = static_cast<uint32_t>(_mm_extract_epi32(t, 1));
        const uint32_t u2 = static_cast<uint32_t>(_mm_extract_epi32(t, 2));
        const uint32_t u3 = static_cast<uint32_t>(_mm_extract_epi32(t, 3));
        std::memcpy(f0_sc + r, &u0, sizeof(u0));
        std::memcpy(f1_sc + r, &u1, sizeof(u1));
        std::memcpy(f2_sc + r, &u2, sizeof(u2));
        std::memcpy(f3_sc + r, &u3, sizeof(u3));
    }
#else
    for (uint32_t r = 0u; r < 16u; ++r, sc_ptr += scale_cols) {
        f0_sc[r] = sc_ptr[0];
        f1_sc[r] = sc_ptr[1];
        f2_sc[r] = sc_ptr[2];
        f3_sc[r] = sc_ptr[3];
    }
#endif

    // 2. 2-bit codes: 16 rows x 16 contiguous bytes -> 4 faces of 16 x 4B
    const uint8_t *q2_ptr = w_q2 + size_t(line0) * q2_width_bytes + size_t(in_tile_a) * 8u;
    auto *d0 = reinterpret_cast<uint32_t *>(tile_dst + 64u);
    auto *d1 = reinterpret_cast<uint32_t *>(tile_dst + 128u);
    auto *d2 = reinterpret_cast<uint32_t *>(tile_dst + 192u);
    auto *d3 = reinterpret_cast<uint32_t *>(tile_dst + 256u);
#if defined(__AVX2__)
    for (uint32_t r = 0u; r < 16u; r += 4u, q2_ptr += size_t(q2_width_bytes) * 4u) {
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q2_ptr + 0u * size_t(q2_width_bytes)));
        const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q2_ptr + 1u * size_t(q2_width_bytes)));
        const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q2_ptr + 2u * size_t(q2_width_bytes)));
        const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q2_ptr + 3u * size_t(q2_width_bytes)));
        const __m128i t0 = _mm_unpacklo_epi32(r0, r1);
        const __m128i t1 = _mm_unpacklo_epi32(r2, r3);
        const __m128i t2 = _mm_unpackhi_epi32(r0, r1);
        const __m128i t3 = _mm_unpackhi_epi32(r2, r3);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(d0 + r), _mm_unpacklo_epi64(t0, t1));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(d1 + r), _mm_unpackhi_epi64(t0, t1));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(d2 + r), _mm_unpacklo_epi64(t2, t3));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(d3 + r), _mm_unpackhi_epi64(t2, t3));
    }
#else
    for (uint32_t r = 0u; r < 16u; ++r, q2_ptr += q2_width_bytes) {
        d0[r] = load_le32(q2_ptr + 0u);
        d1[r] = load_le32(q2_ptr + 4u);
        d2[r] = load_le32(q2_ptr + 8u);
        d3[r] = load_le32(q2_ptr + 12u);
    }
#endif
}

inline void pack_nf2_expert_chip_to_banks(uint32_t chip,
                                          const uint8_t *w1_q2, const uint8_t *w1_sc,
                                          const uint8_t *w3_q2, const uint8_t *w3_sc,
                                          const uint8_t *w2_q2, const uint8_t *w2_sc,
                                          uint8_t *banks_c) noexcept {
    constexpr size_t kTileBytes = DS_NF2_STAGE_TILE_BYTES; // 320 B
    auto bank_page_dst = [banks_c](size_t p) noexcept -> uint8_t * {
        const size_t ch = p & (DS_DRAM_CHANNELS - 1u);
        const size_t bank_idx = p >> 3u;
        return banks_c + ch * DS_NF2_BANK_STRIDE + bank_idx * DS_NF2_DRAM_PAGE;
    };

    // w1: pages 0..179
    for (uint32_t p = 0u; p < 180u; ++p) {
        uint8_t *dst = bank_page_dst(p);
        const uint32_t out_tile = 18u * chip + (p / 10u);
        const uint32_t in_base = 16u * (p % 10u);
        const uint32_t line_lo = 32u * out_tile;
        const uint32_t line_hi = line_lo + 16u;
        for (uint32_t g = 0u; g < 8u; ++g) {
            pack_nf2_pair_direct(w1_q2, w1_sc, line_lo, in_base + 2u * g, 1280u, 320u, dst + size_t(g) * kTileBytes);
            pack_nf2_pair_direct(w1_q2, w1_sc, line_hi, in_base + 2u * g, 1280u, 320u,
                                 dst + size_t(8u + g) * kTileBytes);
        }
    }

    // w3: pages 180..359
    for (uint32_t p = 0u; p < 180u; ++p) {
        uint8_t *dst = bank_page_dst(180u + p);
        const uint32_t out_tile = 18u * chip + (p / 10u);
        const uint32_t in_base = 16u * (p % 10u);
        const uint32_t line_lo = 32u * out_tile;
        const uint32_t line_hi = line_lo + 16u;
        for (uint32_t g = 0u; g < 8u; ++g) {
            pack_nf2_pair_direct(w3_q2, w3_sc, line_lo, in_base + 2u * g, 1280u, 320u, dst + size_t(g) * kTileBytes);
            pack_nf2_pair_direct(w3_q2, w3_sc, line_hi, in_base + 2u * g, 1280u, 320u,
                                 dst + size_t(8u + g) * kTileBytes);
        }
    }

    // w2 part 1: pages 360..519
    const uint32_t w2_in_base = 18u * chip;
    for (uint32_t q = 0u; q < 160u; ++q) {
        uint8_t *dst = bank_page_dst(360u + q);
        const uint32_t line_lo = 32u * q;
        const uint32_t line_hi = line_lo + 16u;
        for (uint32_t g = 0u; g < 8u; ++g) {
            pack_nf2_pair_direct(w2_q2, w2_sc, line_lo, w2_in_base + 2u * g, 576u, 144u,
                                 dst + size_t(g) * kTileBytes);
            pack_nf2_pair_direct(w2_q2, w2_sc, line_hi, w2_in_base + 2u * g, 576u, 144u,
                                 dst + size_t(8u + g) * kTileBytes);
        }
    }

    // w2 part 2: pages 520..539
    const uint32_t w2_in_tail = 18u * chip + 16u;
    for (uint32_t r = 0u; r < 20u; ++r) {
        uint8_t *dst = bank_page_dst(520u + r);
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t line_lo = 32u * (8u * r + j);
            pack_nf2_pair_direct(w2_q2, w2_sc, line_lo, w2_in_tail, 576u, 144u,
                                 dst + size_t(2u * j + 0u) * kTileBytes);
            pack_nf2_pair_direct(w2_q2, w2_sc, line_lo + 16u, w2_in_tail, 576u, 144u,
                                 dst + size_t(2u * j + 1u) * kTileBytes);
        }
    }
}

bool pread_full_store(int fd, uint64_t off, uint8_t *dst, size_t nbytes) noexcept {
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

} // namespace

bool ds_pack_expert_from_raw_ptrs(const uint8_t *w1_nib, const uint8_t *w1_sc,
                                  const uint8_t *w3_nib, const uint8_t *w3_sc,
                                  const uint8_t *w2_nib, const uint8_t *w2_sc,
                                  uint8_t *chip_dsts[DS_NUM_CHIPS]) noexcept {
    if (!w1_nib || !w1_sc || !w3_nib || !w3_sc || !w2_nib || !w2_sc || chip_dsts == nullptr) {
        return false;
    }
    for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
        if (chip_dsts[chip] == nullptr) return false;
    }
    for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
        pack_expert_chip_from_raw_ptrs(chip, w1_nib, w1_sc, w3_nib, w3_sc, w2_nib, w2_sc, chip_dsts[chip]);
    }
    return true;
}

bool ds_prepack_expert_all_chips_banks(const uint8_t *w1_nib, const uint8_t *w1_sc,
                                       const uint8_t *w3_nib, const uint8_t *w3_sc,
                                       const uint8_t *w2_nib, const uint8_t *w2_sc,
                                       uint8_t * /*raw_scratch_4chip*/,
                                       uint8_t *banks_out_4chip) noexcept {
    if (!w1_nib || !w1_sc || !w3_nib || !w3_sc || !w2_nib || !w2_sc || !banks_out_4chip) {
        return false;
    }
    for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
        uint8_t *banks_c = banks_out_4chip + size_t(chip) * DS_EXPERT_CHIP_STAGING_BYTES;
        pack_expert_chip_to_banks(chip, w1_nib, w1_sc, w3_nib, w3_sc, w2_nib, w2_sc, banks_c);
    }
    return true;
}

bool ds_prepack_expert_to_chip_ptrs(const uint8_t *w1_nib, const uint8_t *w1_sc,
                                    const uint8_t *w3_nib, const uint8_t *w3_sc,
                                    const uint8_t *w2_nib, const uint8_t *w2_sc,
                                    uint8_t *const chip_banks_out[DS_NUM_CHIPS]) noexcept {
    if (!w1_nib || !w1_sc || !w3_nib || !w3_sc || !w2_nib || !w2_sc || !chip_banks_out) {
        return false;
    }
    for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
        if (!chip_banks_out[chip]) {
            return false;
        }
        pack_expert_chip_to_banks(chip, w1_nib, w1_sc, w3_nib, w3_sc, w2_nib, w2_sc, chip_banks_out[chip]);
    }
    return true;
}

bool ds_prepack_nf2_expert_all_chips_banks(const uint8_t *w1_q2, const uint8_t *w1_sc,
                                           const uint8_t *w3_q2, const uint8_t *w3_sc,
                                           const uint8_t *w2_q2, const uint8_t *w2_sc,
                                           uint8_t *banks_out_4chip) noexcept {
    if (!w1_q2 || !w1_sc || !w3_q2 || !w3_sc || !w2_q2 || !w2_sc || !banks_out_4chip) {
        return false;
    }
    for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
        uint8_t *banks_c = banks_out_4chip + size_t(chip) * DS_NF2_CHIP_STAGING_BYTES;
        pack_nf2_expert_chip_to_banks(chip, w1_q2, w1_sc, w3_q2, w3_sc, w2_q2, w2_sc, banks_c);
    }
    return true;
}

bool ds_prepack_nf2_expert_to_chip_ptrs(const uint8_t *w1_q2, const uint8_t *w1_sc,
                                        const uint8_t *w3_q2, const uint8_t *w3_sc,
                                        const uint8_t *w2_q2, const uint8_t *w2_sc,
                                        uint8_t *const chip_banks_out[DS_NUM_CHIPS]) noexcept {
    if (!w1_q2 || !w1_sc || !w3_q2 || !w3_sc || !w2_q2 || !w2_sc || !chip_banks_out) {
        return false;
    }
    for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
        if (!chip_banks_out[chip]) return false;
        pack_nf2_expert_chip_to_banks(chip, w1_q2, w1_sc, w3_q2, w3_sc, w2_q2, w2_sc, chip_banks_out[chip]);
    }
    return true;
}

bool ds_pack_nf2_expert_banks_from_safetensors(const DsSafetensors &sf, uint16_t layer, uint16_t expert,
                                               uint8_t *banks_out_4chip, std::string *err) {
    if (layer >= DS_NUM_LAYERS || expert >= DS_NUM_ROUTED_EXPERTS || banks_out_4chip == nullptr) {
        if (err) *err = "ds_pack_nf2_expert_banks_from_safetensors: invalid arguments";
        return false;
    }
    const std::string base =
        "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(expert) + ".";
    const DsTensorView *w1 = sf.find(base + "w1.weight");
    const DsTensorView *s1 = sf.find(base + "w1.scale");
    const DsTensorView *w3 = sf.find(base + "w3.weight");
    const DsTensorView *s3 = sf.find(base + "w3.scale");
    const DsTensorView *w2 = sf.find(base + "w2.weight");
    const DsTensorView *s2 = sf.find(base + "w2.scale");
    if (!w1 || !s1 || !w3 || !s3 || !w2 || !s2) {
        if (err) *err = "ds_pack_nf2_expert_banks_from_safetensors: missing tensor(s) under " + base;
        return false;
    }
    if (w1->nbytes != DS_EXPERT_WEIGHT_BYTES || w3->nbytes != DS_EXPERT_WEIGHT_BYTES ||
        w2->nbytes != DS_EXPERT_WEIGHT_BYTES || s1->nbytes != DS_EXPERT_SCALE_BYTES ||
        s3->nbytes != DS_EXPERT_SCALE_BYTES || s2->nbytes != DS_EXPERT_SCALE_BYTES) {
        if (err) *err = "ds_pack_nf2_expert_banks_from_safetensors: unexpected tensor size under " + base;
        return false;
    }

    thread_local std::vector<uint8_t> tmp_w(DS_EXPERT_WEIGHT_BYTES);
    thread_local std::vector<uint8_t> tmp_s(DS_EXPERT_SCALE_BYTES);
    thread_local std::vector<uint8_t> q1(DS_EXPERT_NF2_WEIGHT_BYTES), qs1(DS_EXPERT_NF2_SCALE_BYTES);
    thread_local std::vector<uint8_t> q3(DS_EXPERT_NF2_WEIGHT_BYTES), qs3(DS_EXPERT_NF2_SCALE_BYTES);
    thread_local std::vector<uint8_t> q2(DS_EXPERT_NF2_WEIGHT_BYTES), qs2(DS_EXPERT_NF2_SCALE_BYTES);

    auto load_quant = [&](const DsTensorView *wt, const DsTensorView *st, uint32_t rows, uint32_t cols,
                          uint8_t *dst_q2, uint8_t *dst_sc) {
        const int wfd = sf.shard_fd(wt->shard_index);
        const int sfd = sf.shard_fd(st->shard_index);
        const uint8_t *wp = tmp_w.data();
        const uint8_t *sp = tmp_s.data();
        if (pread_full_store(wfd, wt->file_offset, tmp_w.data(), DS_EXPERT_WEIGHT_BYTES)) {
            (void)::posix_fadvise(wfd, static_cast<off_t>(wt->file_offset),
                                  static_cast<off_t>(DS_EXPERT_WEIGHT_BYTES), POSIX_FADV_DONTNEED);
        } else {
            wp = wt->data;
        }
        if (!pread_full_store(sfd, st->file_offset, tmp_s.data(), DS_EXPERT_SCALE_BYTES)) {
            sp = st->data;
        }
        ds_quantize_mxfp4_matrix_to_nf2(wp, sp, rows, cols, dst_q2, dst_sc);
    };

    load_quant(w1, s1, DS_MOE_INTERMEDIATE, DS_WIDTH, q1.data(), qs1.data());
    load_quant(w3, s3, DS_MOE_INTERMEDIATE, DS_WIDTH, q3.data(), qs3.data());
    load_quant(w2, s2, DS_WIDTH, DS_MOE_INTERMEDIATE, q2.data(), qs2.data());
    return ds_prepack_nf2_expert_all_chips_banks(q1.data(), qs1.data(), q3.data(), qs3.data(), q2.data(), qs2.data(),
                                                 banks_out_4chip);
}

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

    if (!ds_pack_expert_from_raw_ptrs(w1->data, s1->data, w3->data, s3->data, w2->data, s2->data, chip_dsts)) {
        if (err) *err = "ds_pack_expert_from_safetensors: null chip_dsts entry";
        return false;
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
    if (!direct_io_) {
        (void)::posix_fadvise(fd_, offset, static_cast<off_t>(DS_EXPERT_BYTES), POSIX_FADV_DONTNEED);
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

namespace {

inline void stage_mxfp4_pair_host(uint8_t *tile_dst, const uint8_t *raw_nib, const uint8_t *raw_scl,
                                  uint32_t tile_a, uint32_t tile_b, bool upper_half) noexcept {
    const uint32_t scl_off = upper_half ? 16u : 0u;
    const uint32_t nib_off = upper_half ? 256u : 0u; // Faces 2+3 vs Faces 0+1
    const uint8_t *sa = raw_scl + size_t(tile_a) * 32u + scl_off;
    const uint8_t *sb = raw_scl + size_t(tile_b) * 32u + scl_off;
    std::memcpy(tile_dst + 0u, sa, 16u);
    std::memcpy(tile_dst + 16u, sa, 16u);
    std::memcpy(tile_dst + 32u, sb, 16u);
    std::memcpy(tile_dst + 48u, sb, 16u);
    std::memcpy(tile_dst + 64u, raw_nib + size_t(tile_a) * 512u + nib_off, 256u);
    std::memcpy(tile_dst + 320u, raw_nib + size_t(tile_b) * 512u + nib_off, 256u);
}

} // namespace

void ds_stage_mxfp4_page(const uint8_t *raw_page, uint8_t *staged_page, bool layout_mode1) noexcept {
    const uint8_t *raw_nib = raw_page;
    const uint8_t *raw_scl = raw_page + 8192u;
    constexpr size_t kTileBytes = 576u;
    if (!layout_mode1) {
        for (uint32_t g = 0u; g < 8u; ++g) {
            stage_mxfp4_pair_host(staged_page + size_t(g) * kTileBytes, raw_nib, raw_scl, 2u * g, 2u * g + 1u, false);
        }
        for (uint32_t g = 0u; g < 8u; ++g) {
            stage_mxfp4_pair_host(staged_page + size_t(8u + g) * kTileBytes, raw_nib, raw_scl, 2u * g, 2u * g + 1u,
                                  true);
        }
    } else {
        for (uint32_t j = 0u; j < 8u; ++j) {
            stage_mxfp4_pair_host(staged_page + size_t(2u * j + 0u) * kTileBytes, raw_nib, raw_scl, 2u * j, 2u * j + 1u,
                                  false);
            stage_mxfp4_pair_host(staged_page + size_t(2u * j + 1u) * kTileBytes, raw_nib, raw_scl, 2u * j, 2u * j + 1u,
                                  true);
        }
    }
}

void ds_pack_expert_chip_banks(const uint8_t *chip_src, uint8_t *chip_bank_buf) noexcept {
    // Page p in [0..539] maps to bank ch = p % 8 at bank offset (p / 8) * DS_EXPERT_DRAM_PAGE (9,216 B).
    // Pre-stage each raw 8,704 B page into 16 x 576 B ready-to-unpack BFP4_b tiles so NCRISC is zero-work.
    for (size_t p = 0u; p < DS_EXPERT_PAGES; ++p) {
        const size_t ch = p & (DS_DRAM_CHANNELS - 1u);
        const size_t bank_idx = p / DS_DRAM_CHANNELS;
        uint8_t *dst = chip_bank_buf + ch * DS_EXPERT_BANK_STRIDE + bank_idx * DS_EXPERT_DRAM_PAGE;
        ds_stage_mxfp4_page(chip_src + p * DS_EXPERT_PAGE, dst, p >= 520u);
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

namespace {

// Persistent parallel CPU worker pool for MXFP4 safetensors packing & O_DIRECT pread.
class DsPackThreadPool {
  public:
    static constexpr size_t kMaxThreads = 16u;

    DsPackThreadPool() {
        const unsigned hw = std::thread::hardware_concurrency();
        n_threads_ = std::max<size_t>(2u, std::min<size_t>(kMaxThreads, hw ? size_t(hw) : 8u));
        workers_.reserve(n_threads_);
        for (size_t i = 0u; i < n_threads_; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~DsPackThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_work_.notify_all();
        for (auto &t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    void parallel_for(size_t count, size_t max_workers, const std::function<void(size_t)> &fn) {
        if (count == 0u) return;
        if (count == 1u || max_workers <= 1u) {
            for (size_t i = 0u; i < count; ++i) fn(i);
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mu_);
        const size_t active = std::min<size_t>({count, max_workers, n_threads_});
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn;
            total_ = count;
            next_idx_.store(0u, std::memory_order_relaxed);
            active_limit_ = active;
            joined_ = 0u;
            pending_ = active;
            ++epoch_;
        }
        cv_work_.notify_all();
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return pending_ == 0u; });
            fn_ = nullptr;
        }
    }

  private:
    void worker_loop() {
        uint64_t seen_epoch = 0u;
        for (;;) {
            const std::function<void(size_t)> *fn = nullptr;
            size_t total = 0u;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || (epoch_ != seen_epoch && joined_ < active_limit_); });
                if (stop_) return;
                seen_epoch = epoch_;
                ++joined_;
                fn = fn_;
                total = total_;
            }
            for (;;) {
                const size_t idx = next_idx_.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= total) break;
                (*fn)(idx);
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--pending_ == 0u) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    size_t n_threads_ = 0u;
    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    const std::function<void(size_t)> *fn_ = nullptr;
    size_t total_ = 0u;
    std::atomic<size_t> next_idx_{0u};
    size_t active_limit_ = 0u;
    size_t joined_ = 0u;
    size_t pending_ = 0u;
    uint64_t epoch_ = 0u;
    bool stop_ = false;
    std::vector<std::thread> workers_;
};

DsPackThreadPool &ds_pack_thread_pool() {
    static DsPackThreadPool pool;
    return pool;
}

} // namespace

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
    hybrid_nf2_ = false;
    hybrid_mxfp4_slots_ = 0u;
    hybrid_nf2_base_ = 0u;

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

bool DsExpertStore::init_hybrid_nf2(uint32_t fixed_mxfp4_slots, uint64_t pool_dram_base,
                                    uint64_t total_pool_bank_bytes, std::string *err) {
    if (pool_dram_base == 0u || (pool_dram_base & 3ull) != 0ull) {
        if (err) *err = "init_hybrid_nf2: pool_dram_base must be non-zero and 4B aligned";
        return false;
    }
    const uint64_t mxfp4_bytes = uint64_t(fixed_mxfp4_slots) * uint64_t(DS_EXPERT_BANK_STRIDE);
    if (mxfp4_bytes >= total_pool_bank_bytes) {
        if (err) *err = "init_hybrid_nf2: fixed_mxfp4_slots exceeds total_pool_bank_bytes";
        return false;
    }
    const uint64_t rem_bytes = total_pool_bank_bytes - mxfp4_bytes;
    const uint32_t nf2_slots = static_cast<uint32_t>(rem_bytes / uint64_t(DS_NF2_BANK_STRIDE));
    if (nf2_slots == 0u) {
        if (err) *err = "init_hybrid_nf2: zero remaining K-NF2 slots";
        return false;
    }
    const uint32_t total_slots = fixed_mxfp4_slots + nf2_slots;
    if (!init(0u, total_slots, pool_dram_base, DS_EXPERT_BANK_STRIDE, false, err)) {
        return false;
    }
    hybrid_nf2_ = true;
    hybrid_mxfp4_slots_ = fixed_mxfp4_slots;
    hybrid_nf2_base_ = pool_dram_base + mxfp4_bytes;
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
    const uint32_t dyn_est = (card_slots_ > fixed_count_) ? (card_slots_ - fixed_count_) : 0u;
    const uint32_t pin_prefer_lookahead = (dyn_est > 1024u) ? (dyn_est - 1024u) : dyn_est;
    int32_t cur = card_lru_head_;
    int32_t first_evictable = -1;
    int32_t chosen = -1;
    uint32_t scanned = 0u;
    while (cur >= 0) {
        auto &m = card_meta_[static_cast<size_t>(cur)];
        if (!m.fixed && m.lease_count == 0u) {
            if (first_evictable < 0) {
                first_evictable = cur;
            }
            if (!is_ddr5_pinned_fn_) {
                chosen = cur;
                break;
            }
            bool pinned = false;
            try {
                pinned = is_ddr5_pinned_fn_(m.key.layer, m.key.expert);
            } catch (...) {
                pinned = false;
            }
            if (pinned) {
                chosen = cur;
                break;
            }
            if (++scanned >= pin_prefer_lookahead) {
                break;
            }
        }
        cur = m.lru_next;
    }
    if (chosen < 0) {
        chosen = first_evictable;
    }
    if (chosen < 0) {
        return -1;
    }
    auto &m = card_meta_[static_cast<size_t>(chosen)];
    if (evict_prepare_fn_) {
        try {
            evict_prepare_fn_(m.key.layer, m.key.expert);
        } catch (...) {
        }
    }
    card_lru_remove(static_cast<uint32_t>(chosen));
    slot_of_[m.key.layer][m.key.expert] = -1;
    ds_slot_table_[m.key.layer][m.key.expert] = 0u;
    m.occupied = false;
    stats_.evictions++;
    return chosen;
}

bool DsExpertStore::peek_first_unpinned_lru(uint16_t &out_layer, uint16_t &out_expert,
                                            uint32_t max_scan) const noexcept {
    if (!is_ddr5_pinned_fn_) return false;
    int32_t cur = card_lru_head_;
    uint32_t scanned = 0u;
    while (cur >= 0 && scanned < max_scan) {
        const auto &m = card_meta_[static_cast<size_t>(cur)];
        if (m.occupied && !m.fixed && m.lease_count == 0u) {
            bool pinned = true;
            try {
                pinned = is_ddr5_pinned_fn_(m.key.layer, m.key.expert);
            } catch (...) {
                pinned = true;
            }
            if (!pinned) {
                out_layer = m.key.layer;
                out_expert = m.key.expert;
                return true;
            }
            ++scanned;
        }
        cur = m.lru_next;
    }
    return false;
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
                                          size_t hot_slots, bool load_bytes, std::string *err,
                                          size_t fill_total_slots) {
    if (hot_slots >= card_slots_) {
        hot_slots = card_slots_ > 0u ? (card_slots_ - 1u) : 0u;
    }
    const size_t target_total =
        std::min<size_t>(size_t(card_slots_), std::max<size_t>(hot_slots, fill_total_slots));
    const auto ranked = ds_rank_experts_by_use(counts);

    struct PreloadItem {
        DsExpertKey key{};
        uint32_t slot = 0u;
        bool fixed = true;
    };
    std::vector<PreloadItem> items;
    items.reserve(target_total);
    for (const DsExpertKey &k : ranked) {
        if (items.size() >= target_total || card_free_.empty()) break;
        if (slot_of_[k.layer][k.expert] >= 0) continue;
        const uint32_t slot = card_free_.back();
        card_free_.pop_back();
        const bool is_fixed = (items.size() < hot_slots);
        items.push_back(PreloadItem{k, slot, is_fixed});
    }

    if (items.empty()) return 0u;

    const bool can_load = load_bytes && (packed_ != nullptr || sf_ != nullptr);
    constexpr size_t kBatch = 16u;
    DsHugeBuffer scratch;
    DsHugeBuffer nf2_scratch;
    constexpr size_t kNf2SlotBytes = size_t(DS_NUM_CHIPS) * DS_NF2_CHIP_STAGING_BYTES;
    const size_t batch_n = std::min<size_t>(kBatch, items.size());
    if (can_load) {
        if (!scratch.allocate(batch_n * size_t(DS_NUM_CHIPS) * DS_EXPERT_STEP, false, err)) {
            for (const auto &it : items) card_free_.push_back(it.slot);
            return 0u;
        }
        if (hybrid_nf2_ && target_total > hybrid_mxfp4_slots_) {
            if (!nf2_scratch.allocate(batch_n * kNf2SlotBytes, false, err)) {
                for (const auto &it : items) card_free_.push_back(it.slot);
                return 0u;
            }
        }
    }

    size_t placed = 0u;
    std::vector<uint32_t> dynamic_slots;
    dynamic_slots.reserve(target_total > hot_slots ? (target_total - hot_slots) : 0u);

    for (size_t base = 0u; base < items.size(); base += kBatch) {
        const size_t cur_n = std::min<size_t>(kBatch, items.size() - base);
        std::vector<uint8_t> ok(cur_n, 1u);
        std::vector<uint8_t> loaded(cur_n, 0u);
        std::vector<uint8_t> loaded_nf2(cur_n, 0u);
        std::vector<std::string> errs(cur_n);

        if (can_load) {
            ds_pack_thread_pool().parallel_for(cur_n, 16u, [&](size_t j) {
                const auto &it = items[base + j];
                const DsExpertKey k = it.key;
                if (hybrid_nf2_ && it.slot >= hybrid_mxfp4_slots_) {
                    if (sf_ != nullptr) {
                        uint8_t *nf2_dst = nf2_scratch.data() + j * kNf2SlotBytes;
                        const uint8_t r =
                            ds_pack_nf2_expert_banks_from_safetensors(*sf_, k.layer, k.expert, nf2_dst, &errs[j]) ? 1u
                                                                                                                  : 0u;
                        ok[j] = r;
                        loaded[j] = r;
                        loaded_nf2[j] = r;
                    }
                    return;
                }
                uint8_t *ptrs[DS_NUM_CHIPS];
                uint8_t *ebase = scratch.data() + j * size_t(DS_NUM_CHIPS) * DS_EXPERT_STEP;
                for (uint32_t c = 0u; c < DS_NUM_CHIPS; ++c) {
                    ptrs[c] = ebase + size_t(c) * DS_EXPERT_STEP;
                }
                if (packed_ != nullptr && packed_->contains(k.layer, k.expert)) {
                    const uint8_t r = packed_->read_expert(k.layer, k.expert, ptrs, true, &errs[j]) ? 1u : 0u;
                    ok[j] = r;
                    loaded[j] = r;
                } else if (sf_ != nullptr) {
                    const uint8_t r = ds_pack_expert_from_safetensors(*sf_, k.layer, k.expert, ptrs, &errs[j]) ? 1u : 0u;
                    ok[j] = r;
                    loaded[j] = r;
                }
            });
        }

        for (size_t j = 0u; j < cur_n; ++j) {
            const auto &it = items[base + j];
            if (ok[j] == 0u) {
                if (err && err->empty()) *err = errs[j];
                for (size_t r = base + j; r < items.size(); ++r) {
                    card_free_.push_back(items[r].slot);
                }
                // Push already-placed dynamic slots onto LRU (least hot first -> evicted first)
                for (auto rit = dynamic_slots.rbegin(); rit != dynamic_slots.rend(); ++rit) {
                    card_lru_push_mru(*rit);
                }
                return placed;
            }
            if (loaded[j] != 0u) {
                stats_.disk_reads++;
                if (loaded_nf2[j] != 0u) {
                    if (upload_banks_fn_) {
                        const uint8_t *nf2_src = nf2_scratch.data() + j * kNf2SlotBytes;
                        upload_banks_fn_(it.slot, slot_dram_address(it.slot), nf2_src);
                        stats_.uploads++;
                    }
                } else if (upload_fn_) {
                    uint8_t *ebase = scratch.data() + j * size_t(DS_NUM_CHIPS) * DS_EXPERT_STEP;
                    const uint8_t *cptrs[DS_NUM_CHIPS] = {
                        ebase + 0u * DS_EXPERT_STEP,
                        ebase + 1u * DS_EXPERT_STEP,
                        ebase + 2u * DS_EXPERT_STEP,
                        ebase + 3u * DS_EXPERT_STEP,
                    };
                    upload_fn_(it.slot, slot_dram_address(it.slot), cptrs);
                    stats_.uploads++;
                }
            }
            card_meta_[it.slot].key = it.key;
            card_meta_[it.slot].occupied = true;
            card_meta_[it.slot].fixed = it.fixed;
            card_meta_[it.slot].lease_count = 0u;
            slot_of_[it.key.layer][it.key.expert] = static_cast<int32_t>(it.slot);
            ds_slot_table_[it.key.layer][it.key.expert] = static_cast<uint32_t>(slot_dram_address(it.slot));
            if (it.fixed) {
                fixed_count_++;
            } else {
                dynamic_slots.push_back(it.slot);
            }
            placed++;
        }
    }

    // Push dynamic preloaded slots onto card LRU in reverse hotness order so the least-hot is evicted first.
    for (auto rit = dynamic_slots.rbegin(); rit != dynamic_slots.rend(); ++rit) {
        card_lru_push_mru(*rit);
    }
    return placed;
}

bool DsExpertStore::require(uint16_t layer, const uint16_t *experts, size_t count, uint32_t *out_slots,
                            std::string *err) {
    if (layer >= DS_NUM_LAYERS || (count > 0u && (experts == nullptr || out_slots == nullptr))) {
        if (err) *err = "require: invalid layer or null pointer";
        return false;
    }

    // 1. Pin leases for all already-resident experts so they cannot be evicted during this call.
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

    struct MissWork {
        uint16_t expert = 0u;
        uint32_t card_slot = 0u;
        int32_t host_slot = -1;
        uint32_t lease_count = 1u;
        bool need_load = false;
    };
    std::vector<MissWork> misses;
    std::vector<int32_t> miss_idx_for_req(count, -1);

    // 2. Handle hits immediately and collect unique misses + allocate their card slots.
    for (size_t i = 0u; i < count; ++i) {
        const uint16_t e = experts[i];
        const int32_t s = slot_of_[layer][e];
        if (s >= 0) {
            stats_.hits++;
            if (!card_meta_[static_cast<size_t>(s)].fixed) {
                card_lru_remove(static_cast<uint32_t>(s));
                card_lru_push_mru(static_cast<uint32_t>(s));
            }
            out_slots[i] = static_cast<uint32_t>(s);
            continue;
        }

        // Check if this expert is already in `misses` (duplicate within `experts[]`).
        int32_t existing_m = -1;
        for (size_t m = 0u; m < misses.size(); ++m) {
            if (misses[m].expert == e) {
                existing_m = static_cast<int32_t>(m);
                break;
            }
        }
        if (existing_m >= 0) {
            stats_.hits++;
            misses[static_cast<size_t>(existing_m)].lease_count++;
            miss_idx_for_req[i] = existing_m;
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
                for (const auto &mw : misses) card_free_.push_back(mw.card_slot);
                if (err) *err = "require: no evictable card slots (all fixed or leased)";
                return false;
            }
            slot = static_cast<uint32_t>(victim);
        }

        MissWork mw{};
        mw.expert = e;
        mw.card_slot = slot;
        mw.lease_count = 1u;
        const bool have_source = (packed_ != nullptr && packed_->contains(layer, e)) || (sf_ != nullptr);
        if (host_slots_ > 0u && have_source) {
            const int32_t hs = host_of_[layer][e];
            if (hs >= 0) {
                host_lru_remove(static_cast<uint32_t>(hs));
                host_lru_push_mru(static_cast<uint32_t>(hs));
                mw.host_slot = hs;
                mw.need_load = false;
            } else {
                mw.need_load = true;
            }
        }
        miss_idx_for_req[i] = static_cast<int32_t>(misses.size());
        misses.push_back(mw);
    }

    if (misses.empty()) {
        return true;
    }

    // 3. Upload misses already cached in host RAM immediately (zero packing!).
    std::vector<size_t> to_load;
    to_load.reserve(misses.size());
    for (size_t m = 0u; m < misses.size(); ++m) {
        if (misses[m].need_load) {
            to_load.push_back(m);
        } else if (misses[m].host_slot >= 0) {
            stats_.host_hits++;
            if (upload_fn_) {
                uint8_t *ptrs[DS_NUM_CHIPS];
                host_slot_ptrs(static_cast<uint32_t>(misses[m].host_slot), ptrs);
                const uint8_t *cptrs[DS_NUM_CHIPS] = {ptrs[0], ptrs[1], ptrs[2], ptrs[3]};
                const auto t_dma0 = std::chrono::steady_clock::now();
                upload_fn_(misses[m].card_slot, slot_dram_address(misses[m].card_slot), cptrs);
                stats_.dma_ns += uint64_t(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_dma0)
                        .count());
                stats_.uploads++;
            }
        }
    }

    // 4. Parallel-pack all host-missing experts in chunks of at most `host_slots_` (normally 1 chunk!).
    if (!to_load.empty()) {
        const size_t max_chunk = std::max<size_t>(1u, size_t(host_slots_));
        for (size_t c0 = 0u; c0 < to_load.size(); c0 += max_chunk) {
            const size_t cn = std::min<size_t>(max_chunk, to_load.size() - c0);
            std::vector<uint32_t> hslots(cn, 0u);
            for (size_t j = 0u; j < cn; ++j) {
                uint32_t hslot = 0u;
                if (!host_free_.empty()) {
                    hslot = host_free_.back();
                    host_free_.pop_back();
                } else {
                    hslot = static_cast<uint32_t>(host_lru_head_);
                    host_lru_remove(hslot);
                    const DsExpertKey old_key = host_meta_[hslot].key;
                    host_of_[old_key.layer][old_key.expert] = -1;
                    host_meta_[hslot].occupied = false;
                }
                hslots[j] = hslot;
            }

            std::vector<uint8_t> ok(cn, 1u);
            std::vector<std::string> errs(cn);
            const auto t_pack0 = std::chrono::steady_clock::now();
            ds_pack_thread_pool().parallel_for(cn, 8u, [&](size_t j) {
                const uint16_t e = misses[to_load[c0 + j]].expert;
                uint8_t *ptrs[DS_NUM_CHIPS];
                host_slot_ptrs(hslots[j], ptrs);
                if (packed_ != nullptr && packed_->contains(layer, e)) {
                    ok[j] = packed_->read_expert(layer, e, ptrs, true, &errs[j]) ? 1u : 0u;
                } else if (sf_ != nullptr) {
                    ok[j] = ds_pack_expert_from_safetensors(*sf_, layer, e, ptrs, &errs[j]) ? 1u : 0u;
                }
            });
            stats_.pack_ns += uint64_t(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_pack0)
                    .count());

            for (size_t j = 0u; j < cn; ++j) {
                if (ok[j] == 0u) {
                    if (err && err->empty()) *err = errs[j];
                    for (size_t k = j; k < cn; ++k) host_free_.push_back(hslots[k]);
                    for (const auto &mw : misses) card_free_.push_back(mw.card_slot);
                    return false;
                }
                const size_t mi = to_load[c0 + j];
                const uint16_t e = misses[mi].expert;
                const uint32_t hs = hslots[j];
                stats_.disk_reads++;
                host_meta_[hs].key = DsExpertKey{layer, e};
                host_meta_[hs].occupied = true;
                host_of_[layer][e] = static_cast<int32_t>(hs);
                host_lru_push_mru(hs);
                misses[mi].host_slot = static_cast<int32_t>(hs);

                if (upload_fn_) {
                    uint8_t *ptrs[DS_NUM_CHIPS];
                    host_slot_ptrs(hs, ptrs);
                    const uint8_t *cptrs[DS_NUM_CHIPS] = {ptrs[0], ptrs[1], ptrs[2], ptrs[3]};
                    const auto t_dma0 = std::chrono::steady_clock::now();
                    upload_fn_(misses[mi].card_slot, slot_dram_address(misses[mi].card_slot), cptrs);
                    stats_.dma_ns += uint64_t(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_dma0)
                            .count());
                    stats_.uploads++;
                }
            }
        }
    }

    // 5. Commit card slot metadata and fill out_slots[].
    for (const auto &mw : misses) {
        card_meta_[mw.card_slot].key = DsExpertKey{layer, mw.expert};
        card_meta_[mw.card_slot].occupied = true;
        card_meta_[mw.card_slot].fixed = false;
        card_meta_[mw.card_slot].lease_count = mw.lease_count;
        slot_of_[layer][mw.expert] = static_cast<int32_t>(mw.card_slot);
        ds_slot_table_[layer][mw.expert] = static_cast<uint32_t>(slot_dram_address(mw.card_slot));
        card_lru_push_mru(mw.card_slot);
    }
    for (size_t i = 0u; i < count; ++i) {
        if (miss_idx_for_req[i] >= 0) {
            out_slots[i] = misses[static_cast<size_t>(miss_idx_for_req[i])].card_slot;
        }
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

void DsExpertStore::touch_lru(uint16_t layer, uint16_t expert) noexcept {
    if (layer >= DS_NUM_LAYERS || expert >= DS_NUM_ROUTED_EXPERTS) return;
    const int32_t s = slot_of_[layer][expert];
    if (s >= 0 && !card_meta_[static_cast<size_t>(s)].fixed) {
        card_lru_remove(static_cast<uint32_t>(s));
        card_lru_push_mru(static_cast<uint32_t>(s));
    }
}

bool DsExpertStore::is_fixed(uint16_t layer, uint16_t expert) const noexcept {
    if (layer >= DS_NUM_LAYERS || expert >= DS_NUM_ROUTED_EXPERTS) return false;
    const int32_t s = slot_of_[layer][expert];
    return s >= 0 && card_meta_[static_cast<size_t>(s)].fixed;
}

bool DsExpertStore::promote_from_raw_ptrs(uint16_t layer, uint16_t expert,
                                          const uint8_t *w1_nib, const uint8_t *w1_sc,
                                          const uint8_t *w3_nib, const uint8_t *w3_sc,
                                          const uint8_t *w2_nib, const uint8_t *w2_sc,
                                          std::string *err) {
    if (layer >= DS_NUM_LAYERS || expert >= DS_NUM_ROUTED_EXPERTS ||
        !w1_nib || !w1_sc || !w3_nib || !w3_sc || !w2_nib || !w2_sc) {
        if (err) *err = "promote_from_raw_ptrs: invalid arguments";
        return false;
    }

    // Already resident in GDDR6 -> just touch LRU (if non-fixed) and return immediately.
    if (slot_of_[layer][expert] >= 0) {
        touch_lru(layer, expert);
        return true;
    }

    // Ensure persistent pre-allocated staging buffer (allocated once, never per call).
    if (promote_buf_.empty()) {
        if (!promote_buf_.allocate(size_t(DS_NUM_CHIPS) * DS_EXPERT_STEP, false, err)) {
            return false;
        }
    }

    // Pop a free card slot or evict the LRU non-fixed slot (never evicting fixed slots).
    uint32_t slot = 0u;
    if (!card_free_.empty()) {
        slot = card_free_.back();
        card_free_.pop_back();
    } else {
        const int32_t victim = card_evict_lru();
        if (victim < 0) {
            if (err) *err = "promote_from_raw_ptrs: no evictable non-fixed card slots";
            return false;
        }
        slot = static_cast<uint32_t>(victim);
    }

    // Pack all 4 chips in parallel directly from DDR5 raw pointers (~0.4 ms).
    uint8_t *ptrs[DS_NUM_CHIPS];
    for (uint32_t c = 0u; c < DS_NUM_CHIPS; ++c) {
        ptrs[c] = promote_buf_.data() + size_t(c) * DS_EXPERT_STEP;
    }
    const auto t_pack0 = std::chrono::steady_clock::now();
    ds_pack_thread_pool().parallel_for(DS_NUM_CHIPS, DS_NUM_CHIPS, [&](size_t c) {
        pack_expert_chip_from_raw_ptrs(uint32_t(c), w1_nib, w1_sc, w3_nib, w3_sc, w2_nib, w2_sc, ptrs[c]);
    });
    stats_.pack_ns += uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_pack0).count());

    // Upload all 4 chips in parallel (stages 9,216 B BFP4_b pages + 8 bank writes + ch0 read fence).
    if (upload_fn_) {
        const uint8_t *cptrs[DS_NUM_CHIPS] = {ptrs[0], ptrs[1], ptrs[2], ptrs[3]};
        const auto t_dma0 = std::chrono::steady_clock::now();
        upload_fn_(slot, slot_dram_address(slot), cptrs);
        stats_.dma_ns += uint64_t(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_dma0).count());
        stats_.uploads++;
    }

    // Publish slot metadata and push to MRU.
    card_meta_[slot].key = DsExpertKey{layer, expert};
    card_meta_[slot].occupied = true;
    card_meta_[slot].fixed = false;
    card_meta_[slot].lease_count = 0u;
    slot_of_[layer][expert] = static_cast<int32_t>(slot);
    ds_slot_table_[layer][expert] = static_cast<uint32_t>(slot_dram_address(slot));
    card_lru_push_mru(slot);
    return true;
}

bool DsExpertStore::upload_prepacked_banks(uint16_t layer, uint16_t expert, const uint8_t *all_chips_banks,
                                           std::string *err) {
    if (layer >= DS_NUM_LAYERS || expert >= DS_NUM_ROUTED_EXPERTS || all_chips_banks == nullptr) {
        if (err) *err = "upload_prepacked_banks: invalid arguments";
        return false;
    }

    // Already resident in GDDR6 -> just touch LRU (if non-fixed) and return immediately.
    if (slot_of_[layer][expert] >= 0) {
        touch_lru(layer, expert);
        return true;
    }

    // Pop a free card slot or evict the LRU non-fixed slot (never evicting fixed slots).
    uint32_t slot = 0u;
    if (!card_free_.empty()) {
        slot = card_free_.back();
        card_free_.pop_back();
    } else {
        const int32_t victim = card_evict_lru();
        if (victim < 0) {
            if (err) *err = "upload_prepacked_banks: no evictable non-fixed card slots";
            return false;
        }
        slot = static_cast<uint32_t>(victim);
    }

    // Upload all 4 chips in parallel from pre-staged 9,216 B BFP4_b bank buffers (ZERO CPU packing!).
    if (upload_banks_fn_) {
        const auto t_dma0 = std::chrono::steady_clock::now();
        upload_banks_fn_(slot, slot_dram_address(slot), all_chips_banks);
        stats_.dma_ns += uint64_t(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_dma0).count());
        stats_.uploads++;
    }

    // Publish slot metadata and push to MRU.
    card_meta_[slot].key = DsExpertKey{layer, expert};
    card_meta_[slot].occupied = true;
    card_meta_[slot].fixed = false;
    card_meta_[slot].lease_count = 0u;
    slot_of_[layer][expert] = static_cast<int32_t>(slot);
    ds_slot_table_[layer][expert] = static_cast<uint32_t>(slot_dram_address(slot));
    card_lru_push_mru(slot);
    return true;
}

bool DsExpertStore::allocate_slot_for_device_pull(uint16_t layer, uint16_t expert, uint32_t &slot_dram_addr_out,
                                                  bool *already_resident_out, std::string *err) {
    slot_dram_addr_out = 0u;
    if (already_resident_out) *already_resident_out = false;
    if (layer >= DS_NUM_LAYERS || expert >= DS_NUM_ROUTED_EXPERTS) {
        if (err) *err = "allocate_slot_for_device_pull: invalid arguments";
        return false;
    }

    if (slot_of_[layer][expert] >= 0) {
        touch_lru(layer, expert);
        slot_dram_addr_out = ds_slot_table_[layer][expert];
        if (already_resident_out) *already_resident_out = true;
        return true;
    }

    uint32_t slot = 0u;
    if (!card_free_.empty()) {
        slot = card_free_.back();
        card_free_.pop_back();
    } else {
        const int32_t victim = card_evict_lru();
        if (victim < 0) {
            if (err) *err = "allocate_slot_for_device_pull: no evictable non-fixed card slots";
            return false;
        }
        slot = static_cast<uint32_t>(victim);
    }

    card_meta_[slot].key = DsExpertKey{layer, expert};
    card_meta_[slot].occupied = true;
    card_meta_[slot].fixed = false;
    card_meta_[slot].lease_count = 0u;
    slot_of_[layer][expert] = static_cast<int32_t>(slot);
    slot_dram_addr_out = static_cast<uint32_t>(slot_dram_address(slot));
    ds_slot_table_[layer][expert] = slot_dram_addr_out;
    card_lru_push_mru(slot);
    stats_.uploads++;
    return true;
}

uint32_t DsExpertStore::reserve_stream_scratch_slots(uint32_t count) noexcept {
    if (count == 0u || count >= card_slots_) return UINT32_MAX;
    const uint32_t base = card_slots_ - count;
    for (uint32_t s = base; s < card_slots_; ++s) {
        if (card_meta_[s].fixed || card_meta_[s].lease_count != 0u) {
            return UINT32_MAX;
        }
    }
    card_free_.erase(
        std::remove_if(card_free_.begin(), card_free_.end(), [base](uint32_t s) { return s >= base; }),
        card_free_.end());
    for (uint32_t s = base; s < card_slots_; ++s) {
        auto &m = card_meta_[s];
        if (m.occupied) {
            card_lru_remove(s);
            slot_of_[m.key.layer][m.key.expert] = -1;
            ds_slot_table_[m.key.layer][m.key.expert] = 0u;
            m.occupied = false;
            m.key = DsExpertKey{};
        }
    }
    return base;
}

uint32_t DsExpertStore::unlock_tail_fixed_to_dynamic(uint32_t unlock_count) noexcept {
    if (hybrid_nf2_ || unlock_count == 0u || fixed_count_ == 0u || card_slots_ == 0u) {
        return 0u;
    }
    uint32_t unlocked = 0u;
    // Fixed slots are assigned in descending hotness order (slot 0 = hottest, highest fixed slot = least hot).
    // Iterating from card_slots_ - 1 down to 0 and pushing each unlocked slot to MRU tail preserves
    // exact monotonic hotness order (original dynamic slots at LRU head -> unlocked fixed slots at MRU tail).
    for (uint32_t i = card_slots_; i > 0u && unlocked < unlock_count; --i) {
        const uint32_t s = i - 1u;
        auto &m = card_meta_[s];
        if (m.occupied && m.fixed) {
            m.fixed = false;
            --fixed_count_;
            card_lru_push_mru(s);
            ++unlocked;
        }
    }
    return unlocked;
}

std::vector<DsCachedExpertSlot> DsExpertStore::export_resident_slots() const {
    std::vector<DsCachedExpertSlot> out;
    out.reserve(card_slots_);
    // 1. Export all fixed slots in ascending slot index order.
    for (uint32_t s = 0u; s < card_slots_; ++s) {
        const auto &m = card_meta_[s];
        if (m.occupied && m.fixed) {
            out.push_back(DsCachedExpertSlot{m.key.layer, m.key.expert, s, 1u});
        }
    }
    // 2. Export all dynamic slots in exact LRU -> MRU order so restore_cached_slots reproduces the LRU list.
    int32_t cur = card_lru_head_;
    while (cur >= 0) {
        const auto s = static_cast<uint32_t>(cur);
        const auto &m = card_meta_[s];
        if (m.occupied && !m.fixed) {
            out.push_back(DsCachedExpertSlot{m.key.layer, m.key.expert, s, 0u});
        }
        cur = m.lru_next;
    }
    return out;
}

bool DsExpertStore::restore_cached_slots(const std::vector<DsCachedExpertSlot> &slots, std::string *err) {
    if (card_slots_ == 0u) {
        if (err) *err = "restore_cached_slots: store not initialized";
        return false;
    }
    std::memset(ds_slot_table_, 0, sizeof(ds_slot_table_));
    std::memset(slot_of_, -1, sizeof(slot_of_));
    fixed_count_ = 0u;
    card_meta_.assign(card_slots_, CardSlotMeta{});
    card_lru_head_ = -1;
    card_lru_tail_ = -1;

    for (const auto &entry : slots) {
        if (entry.layer >= DS_NUM_LAYERS || entry.expert >= DS_NUM_ROUTED_EXPERTS ||
            entry.slot_idx >= card_slots_) {
            if (err) *err = "restore_cached_slots: entry out of range";
            return false;
        }
        auto &m = card_meta_[entry.slot_idx];
        if (m.occupied || slot_of_[entry.layer][entry.expert] >= 0) {
            if (err) *err = "restore_cached_slots: duplicate slot or expert";
            return false;
        }
        m.key = DsExpertKey{entry.layer, entry.expert};
        m.occupied = true;
        m.fixed = (entry.is_fixed != 0u);
        m.lease_count = 0u;
        slot_of_[entry.layer][entry.expert] = static_cast<int32_t>(entry.slot_idx);
        ds_slot_table_[entry.layer][entry.expert] = static_cast<uint32_t>(slot_dram_address(entry.slot_idx));
        if (m.fixed) {
            ++fixed_count_;
        } else {
            card_lru_push_mru(entry.slot_idx);
        }
    }

    card_free_.clear();
    card_free_.reserve(card_slots_);
    for (uint32_t i = card_slots_; i > 0u; --i) {
        const uint32_t s = i - 1u;
        if (!card_meta_[s].occupied) {
            card_free_.push_back(s);
        }
    }
    return true;
}

// --- Stage-22A: Exclusive-Aware DDR5 Pin Order Builder ---

std::vector<std::pair<uint16_t, uint16_t>> ds_build_exclusive_ddr5_pin_order(
    const std::vector<DsExpertKey> &ranked, const DsExpertStore &store, size_t target_ddr5_slots) {
    const auto &slot_tbl = store.slot_table();
    std::vector<std::pair<uint16_t, uint16_t>> out;
    out.reserve(std::max(target_ddr5_slots, size_t(DS_NUM_LAYERS) * DS_NUM_ROUTED_EXPERTS - store.card_slots()));

    // Pass 1: Pin 100% of non-resident experts (slot_table == 0) in descending hotness order.
    for (const auto &ek : ranked) {
        if (ek.layer >= DS_NUM_LAYERS || ek.expert >= DS_NUM_ROUTED_EXPERTS) continue;
        if (slot_tbl[ek.layer][ek.expert] == 0u) {
            out.emplace_back(ek.layer, ek.expert);
        }
    }

    // Pass 2: Pre-pin the coldest evictable GDDR6 dynamic experts as a zero-copy eviction cushion
    // up to target_ddr5_slots (e.g. 9,972 non-resident + 396 cushion = 10,368 = 181.54 GiB).
    if (out.size() < target_ddr5_slots) {
        for (auto it = ranked.rbegin(); it != ranked.rend() && out.size() < target_ddr5_slots; ++it) {
            if (it->layer >= DS_NUM_LAYERS || it->expert >= DS_NUM_ROUTED_EXPERTS) continue;
            if (slot_tbl[it->layer][it->expert] != 0u && !store.is_fixed(it->layer, it->expert)) {
                out.emplace_back(it->layer, it->expert);
            }
        }
    }
    return out;
}

// --- Stage-22B: Zero-Contention Dead-Window Multi-Threaded Adaptive Promoter ---

struct DsAdaptivePromoter::Impl {
    static constexpr size_t kSlotBytes = size_t(DS_NUM_CHIPS) * DS_EXPERT_CHIP_STAGING_BYTES;
    static constexpr size_t kSlotStride = ((kSlotBytes + 4095u) / 4096u) * 4096u;
    static constexpr uint32_t kMaxMicroBatch = 1u; // Stage-24: 1 expert x 4 chips = ~1.1 ms/batch (<0.6 ms draft overshoot!)
    static constexpr uint32_t kMaxBatchTasks = kMaxMicroBatch * DS_NUM_CHIPS;

    struct PackTask {
        DsCpuExpertRawPtrs raw{};
        uint32_t chip = 0u;
        uint8_t *banks_c = nullptr;
    };

    const DsCpuExperts *cpu = nullptr;
    DsHugeBuffer ready_buf;
    uint32_t ready_cap = 0u;
    uint32_t n_threads = 0u;
    bool ready = false;
    bool disabled = false;

    uint16_t miss_score[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS]{};
    uint8_t cand_queued[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS]{};
    uint8_t in_ready[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS]{};
    uint8_t was_promoted[DS_NUM_LAYERS][DS_NUM_ROUTED_EXPERTS]{};
    std::vector<DsExpertKey> cand_list;

    std::vector<DsExpertKey> ready_keys;
    uint32_t ready_head = 0u;
    uint32_t ready_tail = 0u;
    uint32_t ready_count = 0u;

    // Synchronous micro-batch worker pool (100% parked outside pack_top_candidates_until!)
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    bool stop = false;
    uint64_t epoch = 0u;
    PackTask batch_tasks[kMaxBatchTasks]{};
    uint32_t num_tasks = 0u;
    std::atomic<uint32_t> next_task{0u};
    uint32_t pending_workers = 0u;
    std::vector<std::thread> workers;

    ~Impl() { shutdown(); }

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
        ready_buf.release();
        ready_keys.clear();
        cand_list.clear();
        ready_cap = 0u;
        ready_head = 0u;
        ready_tail = 0u;
        ready_count = 0u;
        n_threads = 0u;
        ready = false;
    }

    void run_tasks() noexcept {
        for (;;) {
            const uint32_t tid = next_task.fetch_add(1u, std::memory_order_relaxed);
            if (tid >= num_tasks) break;
            const PackTask &pt = batch_tasks[tid];
            if (pt.raw.is_nf2) {
                pack_nf2_expert_chip_to_banks(pt.chip, pt.raw.w1_nib, pt.raw.w1_sc, pt.raw.w3_nib, pt.raw.w3_sc,
                                              pt.raw.w2_nib, pt.raw.w2_sc, pt.banks_c);
            } else {
                pack_expert_chip_to_banks(pt.chip, pt.raw.w1_nib, pt.raw.w1_sc, pt.raw.w3_nib, pt.raw.w3_sc,
                                          pt.raw.w2_nib, pt.raw.w2_sc, pt.banks_c);
            }
        }
    }

    void worker_loop() noexcept {
        uint64_t seen_epoch = 0u;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&]() { return stop || epoch != seen_epoch; });
                if (stop) return;
                seen_epoch = epoch;
            }
            run_tasks();
            {
                std::lock_guard<std::mutex> lk(mu);
                --pending_workers;
                if (pending_workers == 0u) {
                    cv_done.notify_one();
                }
            }
        }
    }

    void dispatch_batch(uint32_t task_cnt) noexcept {
        if (task_cnt == 0u) return;
        if (workers.empty() || task_cnt <= 1u) {
            num_tasks = task_cnt;
            next_task.store(0u, std::memory_order_relaxed);
            run_tasks();
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            num_tasks = task_cnt;
            next_task.store(0u, std::memory_order_relaxed);
            pending_workers = static_cast<uint32_t>(workers.size());
            ++epoch;
        }
        cv_work.notify_all();
        // Caller thread participates as worker 0 (zero wasted core!).
        run_tasks();
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return pending_workers == 0u; });
    }
};

DsAdaptivePromoter::DsAdaptivePromoter() : impl_(std::make_unique<Impl>()) {}
DsAdaptivePromoter::~DsAdaptivePromoter() = default;

bool DsAdaptivePromoter::init(const DsCpuExperts *cpu, uint32_t ready_cap, uint32_t num_threads, std::string *err) {
    shutdown();
    if (cpu == nullptr || ready_cap == 0u) {
        if (err) *err = "DsAdaptivePromoter::init: invalid cpu pointer or ready_cap";
        return false;
    }
    if (!impl_->ready_buf.allocate(size_t(ready_cap) * Impl::kSlotStride, true, err)) {
        return false;
    }
    impl_->cpu = cpu;
    impl_->ready_cap = ready_cap;
    impl_->ready_keys.assign(ready_cap, DsExpertKey{});
    impl_->cand_list.reserve(1024u);
    impl_->stop = false;
    impl_->epoch = 0u;

    const uint32_t hw = std::max(1u, std::thread::hardware_concurrency());
    const uint32_t threads = (num_threads == 0u) ? ((hw >= 16u) ? 8u : hw) : std::min(num_threads, 8u);
    impl_->n_threads = std::max(1u, threads);
    impl_->workers.reserve(impl_->n_threads > 1u ? (impl_->n_threads - 1u) : 0u);
    for (uint32_t t = 1u; t < impl_->n_threads; ++t) {
        impl_->workers.emplace_back([p = impl_.get()]() { p->worker_loop(); });
    }
    impl_->ready = true;
    reset_session();
    return true;
}

void DsAdaptivePromoter::shutdown() noexcept {
    if (impl_) impl_->shutdown();
}

void DsAdaptivePromoter::set_disabled(bool disabled) noexcept {
    if (impl_) impl_->disabled = disabled;
}

bool DsAdaptivePromoter::is_disabled() const noexcept {
    return !impl_ || impl_->disabled;
}

bool DsAdaptivePromoter::is_ready() const noexcept {
    return impl_ && impl_->ready;
}

size_t DsAdaptivePromoter::ready_buf_bytes() const noexcept {
    return impl_ ? impl_->ready_buf.size() : 0u;
}

void DsAdaptivePromoter::reset_session() noexcept {
    if (!impl_) return;
    std::memset(impl_->miss_score, 0, sizeof(impl_->miss_score));
    std::memset(impl_->cand_queued, 0, sizeof(impl_->cand_queued));
    std::memset(impl_->in_ready, 0, sizeof(impl_->in_ready));
    std::memset(impl_->was_promoted, 0, sizeof(impl_->was_promoted));
    impl_->cand_list.clear();
    impl_->ready_head = 0u;
    impl_->ready_tail = 0u;
    impl_->ready_count = 0u;
}

void DsAdaptivePromoter::record_miss(uint16_t layer, uint16_t expert, uint32_t active_rows) noexcept {
    if (!impl_ || impl_->disabled || layer >= DS_NUM_LAYERS || expert >= DS_NUM_ROUTED_EXPERTS) return;
    const uint32_t prev = impl_->miss_score[layer][expert];
    const uint32_t add = std::max<uint32_t>(1u, active_rows) + ((prev > 0u) ? 2u : 0u);
    const uint32_t next = prev + add;
    impl_->miss_score[layer][expert] = (next > 0xFFFFu) ? uint16_t(0xFFFFu) : static_cast<uint16_t>(next);
    if (impl_->cand_queued[layer][expert] == 0u) {
        impl_->cand_queued[layer][expert] = 1u;
        impl_->cand_list.push_back(DsExpertKey{layer, expert});
    }
}

uint32_t DsAdaptivePromoter::ready_count() const noexcept {
    return impl_ ? impl_->ready_count : 0u;
}

uint32_t DsAdaptivePromoter::candidate_count() const noexcept {
    return impl_ ? static_cast<uint32_t>(impl_->cand_list.size()) : 0u;
}

bool DsAdaptivePromoter::was_promoted(uint16_t layer, uint16_t expert) const noexcept {
    if (!impl_ || layer >= DS_NUM_LAYERS || expert >= DS_NUM_ROUTED_EXPERTS) return false;
    return impl_->was_promoted[layer][expert] != 0u;
}

uint32_t DsAdaptivePromoter::pack_top_candidates_until(const DsExpertStore &store, uint32_t max_experts,
                                                       uint32_t min_score, const std::function<bool()> &stop_pred,
                                                       DsAdaptivePromoteStats *stats_out) {
    if (!impl_ || impl_->disabled || !impl_->ready || impl_->cpu == nullptr || max_experts == 0u ||
        impl_->ready_count >= impl_->ready_cap) {
        return 0u;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const auto &slot_tbl = store.slot_table();

    struct ScoredCand {
        uint16_t score = 0u;
        DsExpertKey key{};
    };
    std::vector<ScoredCand> eligible;
    eligible.reserve(impl_->cand_list.size());

    // Compact cand_list (drop entries already resident in GDDR6) and collect eligible candidates.
    size_t write_pos = 0u;
    for (size_t i = 0u; i < impl_->cand_list.size(); ++i) {
        const DsExpertKey ek = impl_->cand_list[i];
        if (slot_tbl[ek.layer][ek.expert] != 0u) {
            impl_->cand_queued[ek.layer][ek.expert] = 0u;
            continue;
        }
        impl_->cand_list[write_pos++] = ek;
        const uint16_t sc = impl_->miss_score[ek.layer][ek.expert];
        if (sc >= min_score && impl_->in_ready[ek.layer][ek.expert] == 0u) {
            eligible.push_back(ScoredCand{sc, ek});
        }
    }
    impl_->cand_list.resize(write_pos);
    if (eligible.empty()) {
        return 0u;
    }

    const uint32_t free_slots = impl_->ready_cap - impl_->ready_count;
    const uint32_t limit = std::min<uint32_t>(std::min<uint32_t>(static_cast<uint32_t>(eligible.size()), max_experts),
                                              free_slots);
    auto cmp = [](const ScoredCand &a, const ScoredCand &b) noexcept {
        if (a.score != b.score) return a.score > b.score;
        if (a.key.layer != b.key.layer) return a.key.layer < b.key.layer;
        return a.key.expert < b.key.expert;
    };
    std::partial_sort(eligible.begin(), eligible.begin() + static_cast<ptrdiff_t>(limit), eligible.end(), cmp);

    uint32_t packed = 0u;
    uint32_t idx = 0u;
    while (idx < limit) {
        if (stop_pred && stop_pred()) {
            break;
        }
        const uint32_t batch_n = std::min<uint32_t>(Impl::kMaxMicroBatch, limit - idx);
        DsExpertKey b_keys[Impl::kMaxMicroBatch]{};
        uint32_t b_slots[Impl::kMaxMicroBatch]{};
        uint32_t valid_b = 0u;
        uint32_t task_cnt = 0u;

        for (uint32_t b = 0u; b < batch_n; ++b) {
            const DsExpertKey ek = eligible[idx + b].key;
            DsCpuExpertRawPtrs raw{};
            if (!impl_->cpu->get_expert_raw_ptrs(ek.layer, ek.expert, raw)) {
                continue;
            }
            const uint32_t dst_slot = (impl_->ready_tail + valid_b) % impl_->ready_cap;
            uint8_t *banks_base = impl_->ready_buf.data() + size_t(dst_slot) * Impl::kSlotStride;
            const size_t chip_bytes = raw.is_nf2 ? DS_NF2_CHIP_STAGING_BYTES : DS_EXPERT_CHIP_STAGING_BYTES;
            for (uint32_t c = 0u; c < DS_NUM_CHIPS; ++c) {
                impl_->batch_tasks[task_cnt++] =
                    Impl::PackTask{raw, c, banks_base + size_t(c) * chip_bytes};
            }
            b_keys[valid_b] = ek;
            b_slots[valid_b] = dst_slot;
            ++valid_b;
        }
        idx += batch_n;

        if (task_cnt > 0u) {
            impl_->dispatch_batch(task_cnt);
            for (uint32_t b = 0u; b < valid_b; ++b) {
                impl_->ready_keys[b_slots[b]] = b_keys[b];
                impl_->in_ready[b_keys[b].layer][b_keys[b].expert] = 1u;
            }
            impl_->ready_tail = (impl_->ready_tail + valid_b) % impl_->ready_cap;
            impl_->ready_count += valid_b;
            packed += valid_b;
        }
    }

    if (stats_out != nullptr) {
        stats_out->packed_count += packed;
        stats_out->pack_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return packed;
}

bool DsAdaptivePromoter::flush_ready_to_store(DsExpertStore &store, uint32_t max_uploads,
                                              DsAdaptivePromoteStats *stats_out, std::string *err,
                                              const std::function<bool()> &stop_pred) {
    if (!impl_ || impl_->disabled || !impl_->ready || max_uploads == 0u) {
        return true;
    }
    const auto &slot_tbl = store.slot_table();
    uint32_t uploaded = 0u;
    while (uploaded < max_uploads && impl_->ready_count > 0u) {
        if (stop_pred && stop_pred()) {
            break;
        }
        const uint32_t slot = impl_->ready_head;
        const DsExpertKey key = impl_->ready_keys[slot];
        impl_->ready_head = (impl_->ready_head + 1u) % impl_->ready_cap;
        --impl_->ready_count;
        impl_->in_ready[key.layer][key.expert] = 0u;

        if (slot_tbl[key.layer][key.expert] != 0u) {
            store.touch_lru(key.layer, key.expert);
            continue;
        }

        const uint8_t *banks = impl_->ready_buf.data() + size_t(slot) * Impl::kSlotStride;
        const auto t_u0 = std::chrono::steady_clock::now();
        if (!store.upload_prepacked_banks(key.layer, key.expert, banks, err)) {
            return false;
        }
        const double u_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_u0).count();
        impl_->was_promoted[key.layer][key.expert] = 1u;
        impl_->miss_score[key.layer][key.expert] >>= 1u;
        ++uploaded;
        if (stats_out != nullptr) {
            stats_out->promoted_count += 1u;
            stats_out->upload_ms += u_ms;
        }
    }
    return true;
}

} // namespace ds
