// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ds_dspark.h"
#include "nc_ttq.h"
#include "requant.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <thread>

namespace ds {

namespace {

constexpr float kE2m1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float e8m0_to_f32(uint8_t s) noexcept {
    if (s == 0u) return 0.0f;
    return std::bit_cast<float>(uint32_t(s) << 23u);
}

inline float round_bf16(float x) noexcept {
    return ds_math::bf16_to_f32(ds_math::f32_to_bf16(x));
}

inline void rope_sincos_swa(uint32_t pos, float cos32[32], float sin32[32]) noexcept {
    if (pos == 0u) {
        for (uint32_t j = 0u; j < 32u; ++j) {
            cos32[j] = 1.0f;
            sin32[j] = 0.0f;
        }
        return;
    }
    const double pf = double(pos);
    for (uint32_t j = 0u; j < 32u; ++j) {
        const double inv_f = std::pow(double(DS_ROPE_THETA), -double(j) / 32.0);
        const double ang = pf * inv_f;
        cos32[j] = float(std::cos(ang));
        sin32[j] = float(std::sin(ang));
    }
}

inline void apply_rope_64(float *v64, const float cos32[32], const float sin32[32], bool inverse) noexcept {
    for (uint32_t j = 0u; j < 32u; ++j) {
        const float x0 = v64[2u * j];
        const float x1 = v64[2u * j + 1u];
        const float c = cos32[j];
        const float s = inverse ? -sin32[j] : sin32[j];
        v64[2u * j] = x0 * c - x1 * s;
        v64[2u * j + 1u] = x0 * s + x1 * c;
    }
}

inline void rms_norm_f32(const float *in, const float *w, uint32_t n, float *out, bool round_in_bf16 = false) noexcept {
    double sq = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        const double v = double(round_in_bf16 ? round_bf16(in[i]) : in[i]);
        sq += v * v;
    }
    const float inv_rms = float(1.0 / std::sqrt(sq / double(n) + double(DS_RMS_NORM_EPS)));
    for (uint32_t i = 0u; i < n; ++i) {
        const float v = round_in_bf16 ? round_bf16(in[i]) : in[i];
        out[i] = v * inv_rms * w[i];
    }
}

// Parallel row-major matvec y[M] = W[M, K] @ x[K]
void matvec_f32(const float *w, const float *x, uint32_t M, uint32_t K, float *y) {
    const uint32_t nthreads = (M >= 256u) ? 8u : 1u;
    if (nthreads == 1u) {
        for (uint32_t r = 0u; r < M; ++r) {
            const float *wr = w + size_t(r) * K;
            float acc = 0.0f;
            for (uint32_t c = 0u; c < K; ++c) {
                acc += wr[c] * x[c];
            }
            y[r] = acc;
        }
        return;
    }
    std::vector<std::thread> ts;
    ts.reserve(nthreads);
    for (uint32_t ti = 0u; ti < nthreads; ++ti) {
        const uint32_t r0 = (M * ti) / nthreads;
        const uint32_t r1 = (M * (ti + 1u)) / nthreads;
        ts.emplace_back([=]() {
            for (uint32_t r = r0; r < r1; ++r) {
                const float *wr = w + size_t(r) * K;
                float acc = 0.0f;
                for (uint32_t c = 0u; c < K; ++c) {
                    acc += wr[c] * x[c];
                }
                y[r] = acc;
            }
        });
    }
    for (auto &t : ts) t.join();
}

// Sinkhorn hc_split (20 iterations, eps = 1e-6f) matching brisc_ds_dec.cpp and hyper.py.
void hc_compute(const float *x4_bf16_as_f32, const float *fn, const float scale[3], const float base[24],
                float pre_out[4], float post_out[4], float comb_out[16]) {
    double sq = 0.0;
    for (uint32_t i = 0u; i < DS_HC_FN_COLS; ++i) {
        sq += double(x4_bf16_as_f32[i]) * double(x4_bf16_as_f32[i]);
    }
    const float rsqrt_flat = float(1.0 / std::sqrt(sq / double(DS_HC_FN_COLS) + double(DS_RMS_NORM_EPS)));
    float mixes[24];
    for (uint32_t r = 0u; r < 24u; ++r) {
        const float *fr = fn + size_t(r) * DS_HC_FN_COLS;
        double acc = 0.0;
        for (uint32_t c = 0u; c < DS_HC_FN_COLS; ++c) {
            acc += double(fr[c]) * double(x4_bf16_as_f32[c]);
        }
        mixes[r] = float(acc) * rsqrt_flat;
    }

    constexpr float kEps = DS_HC_EPS;
    for (uint32_t i = 0u; i < 4u; ++i) {
        pre_out[i] = ds_math::fast_sigmoid(mixes[i] * scale[0] + base[i]) + kEps;
        post_out[i] = 2.0f * ds_math::fast_sigmoid(mixes[4u + i] * scale[1] + base[4u + i]);
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        float m[4];
        float mx = -1.0e30f;
        for (uint32_t j = 0u; j < 4u; ++j) {
            m[j] = mixes[8u + i * 4u + j] * scale[2] + base[8u + i * 4u + j];
            mx = std::max(mx, m[j]);
        }
        float esum = 0.0f;
        for (uint32_t j = 0u; j < 4u; ++j) {
            m[j] = std::exp(m[j] - mx);
            esum += m[j];
        }
        for (uint32_t j = 0u; j < 4u; ++j) {
            comb_out[i * 4u + j] = m[j] / esum + kEps;
        }
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        const float cs = comb_out[j] + comb_out[4u + j] + comb_out[8u + j] + comb_out[12u + j] + kEps;
        for (uint32_t i = 0u; i < 4u; ++i) comb_out[i * 4u + j] /= cs;
    }
    for (uint32_t iter = 0u; iter < 19u; ++iter) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float rs = comb_out[i * 4u] + comb_out[i * 4u + 1u] + comb_out[i * 4u + 2u] +
                             comb_out[i * 4u + 3u] + kEps;
            for (uint32_t j = 0u; j < 4u; ++j) comb_out[i * 4u + j] /= rs;
        }
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float cs = comb_out[j] + comb_out[4u + j] + comb_out[8u + j] + comb_out[12u + j] + kEps;
            for (uint32_t i = 0u; i < 4u; ++i) comb_out[i * 4u + j] /= cs;
        }
    }
}

// Exact MXFP4 E2M1 + UE8M0 matvec y[M] = W_mxfp4[M, K] @ x[K]
void mxfp4_matvec(const uint8_t *w_i8, const uint8_t *sc_u8, const float *x, uint32_t M, uint32_t K, float *y) {
    const uint32_t w_stride = K / 2u;
    const uint32_t s_stride = K / 32u;
    for (uint32_t r = 0u; r < M; ++r) {
        const uint8_t *wr = w_i8 + size_t(r) * w_stride;
        const uint8_t *sr = sc_u8 + size_t(r) * s_stride;
        float acc = 0.0f;
        for (uint32_t blk = 0u; blk < s_stride; ++blk) {
            const float s = e8m0_to_f32(sr[blk]);
            if (s == 0.0f) continue;
            const uint8_t *wb = wr + blk * 16u;
            const float *xb = x + blk * 32u;
            float bacc = 0.0f;
            for (uint32_t b = 0u; b < 16u; ++b) {
                const uint8_t v = wb[b];
                bacc += kE2m1Lut[v & 0x0Fu] * xb[2u * b] + kE2m1Lut[v >> 4] * xb[2u * b + 1u];
            }
            acc += bacc * s;
        }
        y[r] = acc;
    }
}

// Along-K MSE-optimal BFP4_b dot product of 16-element groups matching pack_bfp4_section & dspark.py.
inline float dot_bfp4_mse_row(const uint16_t *w_bf16, const float *x, uint32_t K) noexcept {
    float acc = 0.0f;
    for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
        float g[16];
        for (uint32_t i = 0u; i < 16u; ++i) {
            g[i] = DsSafetensors::bf16_to_f32(w_bf16[k0 + i]);
        }
        uint8_t exp = 0u;
        uint8_t nibs[8]{};
        pack_bfp4_section(g, &exp, nibs);
        if (exp == 0u) continue;
        const float sc = std::ldexp(1.0f, int(exp) - 129);
        float gacc = 0.0f;
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint8_t code = (i & 1u) ? (nibs[i >> 1] >> 4) : (nibs[i >> 1] & 0x0Fu);
            const uint32_t mag = code & 7u;
            if (mag == 0u) continue;
            const float v = (code & 8u) ? -sc * float(mag) : sc * float(mag);
            gacc += v * x[k0 + i];
        }
        acc += gacc;
    }
    return acc;
}

} // namespace

bool ds_pack_bfp4_mse_strip_4chip(const DsSafetensors &st, std::string_view weight_name,
                                  std::string_view scale_name, DsShardMode mode,
                                  DsStriped4Chip &out, std::string *err) {
    const DsTensorView *w = st.find(weight_name);
    if (!w || w->ndim != 2u) {
        if (err) *err = "ds_pack_bfp4_mse_strip_4chip: missing 2D tensor " + std::string(weight_name);
        return false;
    }
    const uint32_t rows = uint32_t(w->shape[0]);
    const uint32_t cols = uint32_t(w->shape[1]);

    // Fast path for BF16 ColParallel (e.g., head.weight [129280, 5120]) — avoids 2.6 GiB FP32 temp!
    if (w->dtype == DsDtype::BF16 && mode == DsShardMode::ColParallel && (rows % DS_NUM_CHIPS) == 0u) {
        const uint32_t chip_rows = rows / DS_NUM_CHIPS;
        if ((chip_rows % 16u) != 0u || (cols % 64u) != 0u) {
            if (err) *err = "ds_pack_bfp4_mse_strip_4chip: shape not 16x64 aligned";
            return false;
        }
        const uint32_t n_strips = chip_rows / 16u;
        const size_t strip_b = size_t(cols / 16u) * 144u;
        const auto *src_bf16 = reinterpret_cast<const uint16_t *>(w->data);

        for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
            for (uint32_t ch = 0u; ch < DS_DRAM_CHANNELS; ++ch) {
                const uint32_t ch_strips = (n_strips + DS_DRAM_CHANNELS - 1u - ch) / DS_DRAM_CHANNELS;
                out.banks[chip][ch].assign(size_t(ch_strips) * strip_b, 0u);
            }
        }

        // Parallelize across 4 chips x 2 threads = 8 threads
        std::vector<std::thread> ts;
        ts.reserve(8u);
        for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
            for (uint32_t half = 0u; half < 2u; ++half) {
                ts.emplace_back([&, chip, half]() {
                    std::vector<float> rows16(size_t(16u) * cols);
                    const uint32_t s0 = (half == 0u) ? 0u : (n_strips / 2u);
                    const uint32_t s1 = (half == 0u) ? (n_strips / 2u) : n_strips;
                    for (uint32_t s = s0; s < s1; ++s) {
                        const uint32_t r0 = chip * chip_rows + s * 16u;
                        for (uint32_t r = 0u; r < 16u; ++r) {
                            const uint16_t *sr = src_bf16 + size_t(r0 + r) * cols;
                            float *dr = rows16.data() + size_t(r) * cols;
                            for (uint32_t c = 0u; c < cols; ++c) {
                                dr[c] = DsSafetensors::bf16_to_f32(sr[c]);
                            }
                        }
                        const uint32_t ch = s & 7u;
                        const size_t dst_off = size_t(s >> 3) * strip_b;
                        nc::pack_bfp4_strip_chunked(rows16.data(), cols, out.banks[chip][ch].data() + dst_off);
                    }
                });
            }
        }
        for (auto &t : ts) t.join();
        return true;
    }

    // Generic path via FP32 dequant
    std::vector<float> fp32;
    uint32_t r_chk = 0u, c_chk = 0u;
    if (!ds_dequant_tensor_to_fp32(st, weight_name, scale_name, fp32, r_chk, c_chk, err)) {
        return false;
    }
    const uint32_t chip_rows = (mode == DsShardMode::ColParallel) ? (rows / DS_NUM_CHIPS) : rows;
    const uint32_t chip_cols = (mode == DsShardMode::RowParallel) ? (cols / DS_NUM_CHIPS) : cols;
    if ((chip_rows % 16u) != 0u || (chip_cols % 64u) != 0u) {
        if (err) *err = "ds_pack_bfp4_mse_strip_4chip: chip shape must be 16x64 aligned";
        return false;
    }
    const uint32_t n_strips = chip_rows / 16u;
    const size_t strip_b = size_t(chip_cols / 16u) * 144u;
    std::vector<float> rows16;
    if (mode == DsShardMode::RowParallel) rows16.resize(size_t(16u) * chip_cols);

    for (uint32_t chip = 0u; chip < DS_NUM_CHIPS; ++chip) {
        if (mode == DsShardMode::Replicated && chip > 0u) {
            out.banks[chip] = out.banks[0];
            continue;
        }
        for (uint32_t ch = 0u; ch < DS_DRAM_CHANNELS; ++ch) {
            const uint32_t ch_strips = (n_strips + DS_DRAM_CHANNELS - 1u - ch) / DS_DRAM_CHANNELS;
            out.banks[chip][ch].assign(size_t(ch_strips) * strip_b, 0u);
        }
        for (uint32_t s = 0u; s < n_strips; ++s) {
            const uint32_t r0 = (mode == DsShardMode::ColParallel) ? (chip * chip_rows + s * 16u) : (s * 16u);
            const float *src_ptr = nullptr;
            if (mode == DsShardMode::RowParallel) {
                for (uint32_t r = 0u; r < 16u; ++r) {
                    std::memcpy(rows16.data() + size_t(r) * chip_cols,
                                fp32.data() + size_t(r0 + r) * cols + size_t(chip) * chip_cols,
                                size_t(chip_cols) * sizeof(float));
                }
                src_ptr = rows16.data();
            } else {
                src_ptr = fp32.data() + size_t(r0) * cols;
            }
            const uint32_t ch = s & 7u;
            const size_t dst_off = size_t(s >> 3) * strip_b;
            nc::pack_bfp4_strip_chunked(src_ptr, chip_cols, out.banks[chip][ch].data() + dst_off);
        }
    }
    return true;
}

bool ds_pack_bfp8_strip_col_slice_4chip(const DsSafetensors &st, std::string_view weight_name,
                                        std::string_view scale_name, uint32_t col_start, uint32_t slice_cols,
                                        DsStriped4Chip &out, std::string *err) {
    std::vector<float> fp32;
    uint32_t rows = 0u, cols = 0u;
    if (!ds_dequant_tensor_to_fp32(st, weight_name, scale_name, fp32, rows, cols, err)) {
        return false;
    }
    if (col_start + slice_cols > cols || (rows % 16u) != 0u || (slice_cols % 64u) != 0u) {
        if (err) *err = "ds_pack_bfp8_strip_col_slice_4chip: invalid slice bounds";
        return false;
    }
    const uint32_t n_strips = rows / 16u;
    const size_t strip_b = size_t(slice_cols / 16u) * 272u;
    for (uint32_t ch = 0u; ch < DS_DRAM_CHANNELS; ++ch) {
        const uint32_t ch_strips = (n_strips + DS_DRAM_CHANNELS - 1u - ch) / DS_DRAM_CHANNELS;
        out.banks[0][ch].assign(size_t(ch_strips) * strip_b, 0u);
    }
    std::vector<float> rows16(size_t(16u) * slice_cols);
    for (uint32_t s = 0u; s < n_strips; ++s) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            std::memcpy(rows16.data() + size_t(r) * slice_cols,
                        fp32.data() + size_t(s * 16u + r) * cols + col_start,
                        size_t(slice_cols) * sizeof(float));
        }
        const uint32_t ch = s & 7u;
        const size_t dst_off = size_t(s >> 3) * strip_b;
        nc::pack_bfp8_strip_chunked(rows16.data(), slice_cols, out.banks[0][ch].data() + dst_off);
    }
    for (uint32_t chip = 1u; chip < DS_NUM_CHIPS; ++chip) {
        out.banks[chip] = out.banks[0];
    }
    return true;
}

bool ds_pack_markov_embed_4chip(const DsSafetensors &st, DsStriped4Chip &out, std::string *err) {
    const DsTensorView *t = st.find("mtp.2.markov_head.embed.weight");
    if (!t || t->dtype != DsDtype::BF16 || t->ndim != 2u ||
        uint32_t(t->shape[0]) != DS_VOCAB || uint32_t(t->shape[1]) != DS_DSPARK_MARKOV_RANK) {
        if (err) *err = "ds_pack_markov_embed_4chip: missing or invalid mtp.2.markov_head.embed.weight";
        return false;
    }
    constexpr size_t kRowBytes = size_t(DS_DSPARK_MARKOV_RANK) * sizeof(uint16_t); // 512 B
    const uint32_t rows_per_ch = DS_VOCAB / DS_DRAM_CHANNELS;                     // 16160
    for (uint32_t ch = 0u; ch < DS_DRAM_CHANNELS; ++ch) {
        out.banks[0][ch].resize(size_t(rows_per_ch) * kRowBytes);
    }
    for (uint32_t tid = 0u; tid < DS_VOCAB; ++tid) {
        const uint32_t ch = tid & 7u;
        const size_t off = size_t(tid >> 3) * kRowBytes;
        std::memcpy(out.banks[0][ch].data() + off, t->data + size_t(tid) * kRowBytes, kRowBytes);
    }
    for (uint32_t chip = 1u; chip < DS_NUM_CHIPS; ++chip) {
        out.banks[chip] = out.banks[0];
    }
    return true;
}

bool ds_pack_dspark_meta_ch0(const DsSafetensors &st, std::vector<uint8_t> &out_bytes, std::string *err) {
    std::vector<float> norm_w;
    if (!ds_pack_norm_fp32(st, "mtp.2.norm.weight", DS_WIDTH, norm_w, err)) {
        return false;
    }
    const DsTensorView *conf = st.find("mtp.2.confidence_head.proj.weight");
    if (!conf || conf->dtype != DsDtype::BF16 || conf->numel() != DS_WIDTH + DS_DSPARK_MARKOV_RANK) {
        if (err) *err = "ds_pack_dspark_meta_ch0: missing or invalid mtp.2.confidence_head.proj.weight";
        return false;
    }
    const DsTensorView *emb = st.find("embed.weight");
    if (!emb) emb = st.find("model.embed_tokens.weight");
    if (!emb || emb->dtype != DsDtype::BF16 || emb->ndim != 2u ||
        uint32_t(emb->shape[0]) <= DS_DSPARK_NOISE_TOKEN_ID || uint32_t(emb->shape[1]) != DS_WIDTH) {
        if (err) *err = "ds_pack_dspark_meta_ch0: missing or invalid embed.weight";
        return false;
    }

    const size_t conf_elems = DS_WIDTH + DS_DSPARK_MARKOV_RANK;
    std::vector<float> conf_f32(conf_elems);
    const auto *conf_bf16 = reinterpret_cast<const uint16_t *>(conf->data);
    for (size_t i = 0u; i < conf_elems; ++i) {
        conf_f32[i] = DsSafetensors::bf16_to_f32(conf_bf16[i]);
    }

    const size_t total = DS_WIDTH * 4u + conf_elems * 4u + DS_WIDTH * 2u; // 52,224 B
    out_bytes.resize(total);
    std::memcpy(out_bytes.data(), norm_w.data(), DS_WIDTH * 4u);
    std::memcpy(out_bytes.data() + DS_WIDTH * 4u, conf_f32.data(), conf_elems * 4u);
    std::memcpy(out_bytes.data() + DS_WIDTH * 4u + conf_elems * 4u,
                emb->data + size_t(DS_DSPARK_NOISE_TOKEN_ID) * DS_WIDTH * 2u, DS_WIDTH * 2u);
    return true;
}

// ============================================================================
// DsDsparkRef: Exact CPU Reference Implementation
// ============================================================================

bool DsDsparkRef::init(const DsSafetensors &st, bool use_bfp4_head, std::string *err) {
    st_ = &st;
    use_bfp4_head_ = use_bfp4_head;

    uint32_t r = 0u, c = 0u;
    if (!ds_dequant_tensor_to_fp32(st, "mtp.0.main_proj.weight", "mtp.0.main_proj.scale", main_proj_, r, c, err) ||
        !ds_pack_norm_fp32(st, "mtp.0.main_norm.weight", DS_WIDTH, main_norm_, err) ||
        !ds_pack_norm_fp32(st, "mtp.2.norm.weight", DS_WIDTH, final_norm_, err)) {
        return false;
    }

    const DsTensorView *conf = st.find("mtp.2.confidence_head.proj.weight");
    const DsTensorView *emb = st.find("embed.weight");
    if (!emb) emb = st.find("model.embed_tokens.weight");
    const DsTensorView *memb = st.find("mtp.2.markov_head.embed.weight");
    const DsTensorView *mhead = st.find("mtp.2.markov_head.head.weight");
    const DsTensorView *lmh = st.find("head.weight");
    if (!conf || !emb || !memb || !mhead || !lmh) {
        if (err) *err = "DsDsparkRef::init: missing global DSpark tensor(s)";
        return false;
    }
    conf_w0_.resize(DS_WIDTH);
    conf_w1_.resize(DS_DSPARK_MARKOV_RANK);
    const auto *cb = reinterpret_cast<const uint16_t *>(conf->data);
    for (uint32_t i = 0u; i < DS_WIDTH; ++i) conf_w0_[i] = DsSafetensors::bf16_to_f32(cb[i]);
    for (uint32_t i = 0u; i < DS_DSPARK_MARKOV_RANK; ++i) conf_w1_[i] = DsSafetensors::bf16_to_f32(cb[DS_WIDTH + i]);
    embed_bf16_ = reinterpret_cast<const uint16_t *>(emb->data);
    markov_embed_bf16_ = reinterpret_cast<const uint16_t *>(memb->data);
    markov_head_bf16_ = reinterpret_cast<const uint16_t *>(mhead->data);
    lm_head_bf16_ = reinterpret_cast<const uint16_t *>(lmh->data);

    for (uint32_t m = 0u; m < DS_DSPARK_LAYERS; ++m) {
        LayerWeights &lw = layers_[m];
        const std::string p = "mtp." + std::to_string(m) + ".";
        auto load_f32_arr = [&](const std::string &name, float *dst, size_t n) -> bool {
            const DsTensorView *tv = st.find(name);
            if (!tv || tv->dtype != DsDtype::F32 || tv->numel() != n) {
                if (err) *err = "DsDsparkRef::init: missing or invalid " + name;
                return false;
            }
            std::memcpy(dst, tv->data, n * sizeof(float));
            return true;
        };
        if (!ds_dequant_tensor_to_fp32(st, p + "hc_attn_fn", "", lw.hc_attn_fn, r, c, err) ||
            !load_f32_arr(p + "hc_attn_scale", lw.hc_attn_scale, 3u) ||
            !load_f32_arr(p + "hc_attn_base", lw.hc_attn_base, 24u) ||
            !ds_pack_norm_fp32(st, p + "attn_norm.weight", DS_WIDTH, lw.attn_norm, err) ||
            !ds_dequant_tensor_to_fp32(st, p + "hc_ffn_fn", "", lw.hc_ffn_fn, r, c, err) ||
            !load_f32_arr(p + "hc_ffn_scale", lw.hc_ffn_scale, 3u) ||
            !load_f32_arr(p + "hc_ffn_base", lw.hc_ffn_base, 24u) ||
            !ds_pack_norm_fp32(st, p + "ffn_norm.weight", DS_WIDTH, lw.ffn_norm, err) ||
            !ds_dequant_tensor_to_fp32(st, p + "attn.wq_a.weight", p + "attn.wq_a.scale", lw.wq_a, r, c, err) ||
            !ds_dequant_tensor_to_fp32(st, p + "attn.wkv.weight", p + "attn.wkv.scale", lw.wkv, r, c, err) ||
            !ds_dequant_tensor_to_fp32(st, p + "attn.wq_b.weight", p + "attn.wq_b.scale", lw.wq_b, r, c, err) ||
            !ds_dequant_tensor_to_fp32(st, p + "attn.wo_a.weight", p + "attn.wo_a.scale", lw.wo_a, r, c, err) ||
            !ds_dequant_tensor_to_fp32(st, p + "attn.wo_b.weight", p + "attn.wo_b.scale", lw.wo_b, r, c, err) ||
            !ds_pack_norm_fp32(st, p + "attn.q_norm.weight", DS_Q_LORA_RANK, lw.q_norm, err) ||
            !ds_pack_norm_fp32(st, p + "attn.kv_norm.weight", DS_HEAD_DIM, lw.kv_norm, err) ||
            !load_f32_arr(p + "attn.attn_sink", lw.attn_sink, DS_NUM_ATTN_HEADS) ||
            !ds_dequant_tensor_to_fp32(st, p + "ffn.gate.weight", "", lw.rtr_gate, r, c, err) ||
            !load_f32_arr(p + "ffn.gate.bias", lw.rtr_bias, DS_DSPARK_EXPERTS) ||
            !ds_dequant_tensor_to_fp32(st, p + "ffn.shared_experts.w1.weight", p + "ffn.shared_experts.w1.scale",
                                       lw.sh_w1, r, c, err) ||
            !ds_dequant_tensor_to_fp32(st, p + "ffn.shared_experts.w3.weight", p + "ffn.shared_experts.w3.scale",
                                       lw.sh_w3, r, c, err) ||
            !ds_dequant_tensor_to_fp32(st, p + "ffn.shared_experts.w2.weight", p + "ffn.shared_experts.w2.scale",
                                       lw.sh_w2, r, c, err)) {
            return false;
        }
        lw.window.assign(size_t(DS_SWA_RING) * DS_HEAD_DIM, 0u);
    }
    return true;
}

void DsDsparkRef::reset() {
    for (auto &lw : layers_) {
        std::fill(lw.window.begin(), lw.window.end(), 0u);
    }
}

void DsDsparkRef::remember(uint32_t pos, const uint16_t *h37_bf16, const uint16_t *h38_bf16,
                           const uint16_t *h39_bf16) {
    std::vector<float> hcat(3u * DS_WIDTH);
    for (uint32_t d = 0u; d < DS_WIDTH; ++d) {
        hcat[0u * DS_WIDTH + d] = DsSafetensors::bf16_to_f32(h37_bf16[d]);
        hcat[1u * DS_WIDTH + d] = DsSafetensors::bf16_to_f32(h38_bf16[d]);
        hcat[2u * DS_WIDTH + d] = DsSafetensors::bf16_to_f32(h39_bf16[d]);
    }
    std::vector<float> proj(DS_WIDTH), xnorm(DS_WIDTH);
    matvec_f32(main_proj_.data(), hcat.data(), DS_WIDTH, 3u * DS_WIDTH, proj.data());
    rms_norm_f32(proj.data(), main_norm_.data(), DS_WIDTH, xnorm.data(), true);
    for (float &v : xnorm) v = round_bf16(v);

    float cos32[32], sin32[32];
    rope_sincos_swa(pos, cos32, sin32);
    const uint32_t slot = pos % DS_SWA_RING;
    std::vector<float> kv(DS_HEAD_DIM), kvn(DS_HEAD_DIM);
    for (uint32_t m = 0u; m < DS_DSPARK_LAYERS; ++m) {
        LayerWeights &lw = layers_[m];
        matvec_f32(lw.wkv.data(), xnorm.data(), DS_HEAD_DIM, DS_WIDTH, kv.data());
        rms_norm_f32(kv.data(), lw.kv_norm.data(), DS_HEAD_DIM, kvn.data(), true);
        apply_rope_64(kvn.data() + 448u, cos32, sin32, false);
        uint16_t *dst = lw.window.data() + size_t(slot) * DS_HEAD_DIM;
        for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
            dst[d] = ds_math::f32_to_bf16(kvn[d]);
        }
    }
}

bool DsDsparkRef::draft(uint32_t pos_base, uint32_t last_tok, DsDsparkDraftOut &out, std::string *err) {
    if (!st_ || last_tok >= DS_VOCAB) {
        if (err) *err = "DsDsparkRef::draft: uninitialized or invalid last_tok";
        return false;
    }

    // 1. Initialize 5 x 4 x 5120 streams: row 0 = embed[last_tok], rows 1..4 = embed[NOISE]
    std::array<std::vector<float>, DS_DSPARK_BLOCK_SIZE> x4;
    std::array<std::array<float, 4>, DS_DSPARK_BLOCK_SIZE> cur_pre;
    for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
        x4[b].resize(DS_COPIES * DS_WIDTH);
        const uint32_t tid = (b == 0u) ? last_tok : DS_DSPARK_NOISE_TOKEN_ID;
        const uint16_t *erow = embed_bf16_ + size_t(tid) * DS_WIDTH;
        for (uint32_t s = 0u; s < DS_COPIES; ++s) {
            for (uint32_t d = 0u; d < DS_WIDTH; ++d) {
                x4[b][s * DS_WIDTH + d] = DsSafetensors::bf16_to_f32(erow[d]);
            }
        }
        cur_pre[b] = {1.0f, 0.0f, 0.0f, 0.0f};
    }

    // Precompute SWA RoPE for the 5 draft positions [pos_base .. pos_base + 4]
    float d_cos[DS_DSPARK_BLOCK_SIZE][32];
    float d_sin[DS_DSPARK_BLOCK_SIZE][32];
    for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
        rope_sincos_swa(pos_base + b, d_cos[b], d_sin[b]);
    }

    std::vector<float> h_norm(DS_WIDTH), qa(DS_Q_LORA_RANK), qr(DS_Q_LORA_RANK);
    std::vector<float> kv(DS_HEAD_DIM), kvn(DS_HEAD_DIM);
    std::array<std::vector<float>, DS_DSPARK_BLOCK_SIZE> q_all;
    for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) q_all[b].resize(DS_WQ_B_OUT);

    // 2. Run 3 DSpark layers
    for (uint32_t m = 0u; m < DS_DSPARK_LAYERS; ++m) {
        LayerWeights &lw = layers_[m];
        std::array<std::array<float, 4>, DS_DSPARK_BLOCK_SIZE> attn_pre, attn_post, ffn_pre, ffn_post;
        std::array<std::array<float, 16>, DS_DSPARK_BLOCK_SIZE> attn_comb, ffn_comb;
        std::array<std::vector<float>, DS_DSPARK_BLOCK_SIZE> h_attn_in;

        // 2a. Pre-Attention Sinkhorn + RMSNorm + Q/K projection (write all 5 draft keys first for both_ways!)
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            hc_compute(x4[b].data(), lw.hc_attn_fn.data(), lw.hc_attn_scale, lw.hc_attn_base,
                       attn_pre[b].data(), attn_post[b].data(), attn_comb[b].data());
            std::vector<float> tmp(DS_WIDTH);
            for (uint32_t d = 0u; d < DS_WIDTH; ++d) {
                const float v = cur_pre[b][0] * x4[b][0u * DS_WIDTH + d] +
                                cur_pre[b][1] * x4[b][1u * DS_WIDTH + d] +
                                cur_pre[b][2] * x4[b][2u * DS_WIDTH + d] +
                                cur_pre[b][3] * x4[b][3u * DS_WIDTH + d];
                tmp[d] = round_bf16(v);
            }
            h_attn_in[b].resize(DS_WIDTH);
            rms_norm_f32(tmp.data(), lw.attn_norm.data(), DS_WIDTH, h_attn_in[b].data(), false);
            for (float &v : h_attn_in[b]) v = round_bf16(v);

            matvec_f32(lw.wq_a.data(), h_attn_in[b].data(), DS_Q_LORA_RANK, DS_WIDTH, qa.data());
            rms_norm_f32(qa.data(), lw.q_norm.data(), DS_Q_LORA_RANK, qr.data(), true);
            for (float &v : qr) v = round_bf16(v);
            matvec_f32(lw.wq_b.data(), qr.data(), DS_WQ_B_OUT, DS_Q_LORA_RANK, q_all[b].data());
            for (float &v : q_all[b]) v = round_bf16(v);

            matvec_f32(lw.wkv.data(), h_attn_in[b].data(), DS_HEAD_DIM, DS_WIDTH, kv.data());
            rms_norm_f32(kv.data(), lw.kv_norm.data(), DS_HEAD_DIM, kvn.data(), true);
            apply_rope_64(kvn.data() + 448u, d_cos[b], d_sin[b], false);
            uint16_t *dst = lw.window.data() + size_t((pos_base + b) % DS_SWA_RING) * DS_HEAD_DIM;
            for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) dst[d] = ds_math::f32_to_bf16(kvn[d]);
        }

        // 2b. Bidirectional SWA-128 Attention + wo_a + wo_b + Post-Attn Sinkhorn
        constexpr float kAttnScale = 0.04419417382415922f; // 512^-0.5
        std::vector<float> o_heads(DS_WQ_B_OUT), o_a(DS_WO_A_OUT), y_attn(DS_WIDTH);
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            const uint32_t p_b = pos_base + b;
            const uint32_t t_start = (p_b >= (DS_SWA_WINDOW - 1u)) ? (p_b - (DS_SWA_WINDOW - 1u)) : 0u;
            const uint32_t t_end = pos_base + DS_DSPARK_BLOCK_SIZE - 1u; // both_ways = true!
            const uint32_t n_kv = t_end - t_start + 1u;
            std::vector<float> scores(n_kv);

            for (uint32_t h = 0u; h < DS_NUM_ATTN_HEADS; ++h) {
                float *qh = q_all[b].data() + size_t(h) * DS_HEAD_DIM;
                apply_rope_64(qh + 448u, d_cos[b], d_sin[b], false);
                float lmax = lw.attn_sink[h];
                for (uint32_t j = 0u; j < n_kv; ++j) {
                    const uint16_t *kj = lw.window.data() + size_t((t_start + j) % DS_SWA_RING) * DS_HEAD_DIM;
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                        dot += qh[d] * DsSafetensors::bf16_to_f32(kj[d]);
                    }
                    scores[j] = dot * kAttnScale;
                    if (scores[j] > lmax) lmax = scores[j];
                }
                float lsum = std::exp(lw.attn_sink[h] - lmax);
                float *oh = o_heads.data() + size_t(h) * DS_HEAD_DIM;
                std::fill(oh, oh + DS_HEAD_DIM, 0.0f);
                for (uint32_t j = 0u; j < n_kv; ++j) {
                    const float pk = std::exp(scores[j] - lmax);
                    lsum += pk;
                    const uint16_t *kj = lw.window.data() + size_t((t_start + j) % DS_SWA_RING) * DS_HEAD_DIM;
                    for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) {
                        oh[d] += pk * DsSafetensors::bf16_to_f32(kj[d]);
                    }
                }
                const float inv = 1.0f / lsum;
                for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) oh[d] *= inv;
                apply_rope_64(oh + 448u, d_cos[b], d_sin[b], true);
                for (uint32_t d = 0u; d < DS_HEAD_DIM; ++d) oh[d] = round_bf16(oh[d]);
            }

            // Block-diagonal wo_a (8 groups of [1024, 4096])
            for (uint32_t g = 0u; g < DS_O_GROUPS; ++g) {
                matvec_f32(lw.wo_a.data() + size_t(g) * DS_O_LORA_RANK * DS_WO_A_IN,
                           o_heads.data() + size_t(g) * DS_WO_A_IN,
                           DS_O_LORA_RANK, DS_WO_A_IN, o_a.data() + size_t(g) * DS_O_LORA_RANK);
            }
            for (float &v : o_a) v = round_bf16(v);
            matvec_f32(lw.wo_b.data(), o_a.data(), DS_WIDTH, DS_WO_A_OUT, y_attn.data());

            // Post-Attn Sinkhorn update
            std::vector<float> next_x4(DS_COPIES * DS_WIDTH);
            for (uint32_t d = 0u; d < DS_WIDTH; ++d) {
                const float yd = round_bf16(y_attn[d]);
                const float r0 = x4[b][0u * DS_WIDTH + d], r1 = x4[b][1u * DS_WIDTH + d];
                const float r2 = x4[b][2u * DS_WIDTH + d], r3 = x4[b][3u * DS_WIDTH + d];
                for (uint32_t s = 0u; s < 4u; ++s) {
                    next_x4[s * DS_WIDTH + d] = round_bf16(attn_post[b][s] * yd +
                                                           attn_comb[b][0u + s] * r0 + attn_comb[b][4u + s] * r1 +
                                                           attn_comb[b][8u + s] * r2 + attn_comb[b][12u + s] * r3);
                }
            }
            x4[b].swap(next_x4);
        }

        // 2c. Pre-FFN Sinkhorn + RMSNorm + Router (128 experts, top_k=3) + Shared + 3 MXFP4 Routed Experts
        std::vector<float> g1(DS_MOE_INTERMEDIATE), g3(DS_MOE_INTERMEDIATE), h_mid(DS_MOE_INTERMEDIATE);
        std::vector<float> y_ffn(DS_WIDTH), y_exp(DS_WIDTH), rtr_logits(DS_DSPARK_EXPERTS);
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            hc_compute(x4[b].data(), lw.hc_ffn_fn.data(), lw.hc_ffn_scale, lw.hc_ffn_base,
                       ffn_pre[b].data(), ffn_post[b].data(), ffn_comb[b].data());
            std::vector<float> tmp(DS_WIDTH);
            for (uint32_t d = 0u; d < DS_WIDTH; ++d) {
                const float v = attn_pre[b][0] * x4[b][0u * DS_WIDTH + d] +
                                attn_pre[b][1] * x4[b][1u * DS_WIDTH + d] +
                                attn_pre[b][2] * x4[b][2u * DS_WIDTH + d] +
                                attn_pre[b][3] * x4[b][3u * DS_WIDTH + d];
                tmp[d] = round_bf16(v);
            }
            rms_norm_f32(tmp.data(), lw.ffn_norm.data(), DS_WIDTH, h_norm.data(), false);
            for (float &v : h_norm) v = round_bf16(v);

            // Shared expert
            matvec_f32(lw.sh_w1.data(), h_norm.data(), DS_MOE_INTERMEDIATE, DS_WIDTH, g1.data());
            matvec_f32(lw.sh_w3.data(), h_norm.data(), DS_MOE_INTERMEDIATE, DS_WIDTH, g3.data());
            for (uint32_t i = 0u; i < DS_MOE_INTERMEDIATE; ++i) {
                const float gv = std::min(g1[i], DS_SWIGLU_LIMIT);
                const float uv = std::clamp(g3[i], -DS_SWIGLU_LIMIT, DS_SWIGLU_LIMIT);
                h_mid[i] = round_bf16(ds_math::fast_silu(gv) * uv);
            }
            matvec_f32(lw.sh_w2.data(), h_mid.data(), DS_WIDTH, DS_MOE_INTERMEDIATE, y_ffn.data());

            // Router top-3 (128 experts)
            matvec_f32(lw.rtr_gate.data(), h_norm.data(), DS_DSPARK_EXPERTS, DS_WIDTH, rtr_logits.data());
            float scores[DS_DSPARK_EXPERTS], ranked[DS_DSPARK_EXPERTS];
            uint8_t used[DS_DSPARK_EXPERTS]{};
            for (uint32_t e = 0u; e < DS_DSPARK_EXPERTS; ++e) {
                scores[e] = std::sqrt(ds_math::fast_softplus(rtr_logits[e]));
                ranked[e] = scores[e] + lw.rtr_bias[e];
            }
            uint32_t picks[DS_DSPARK_TOP_K]{};
            float wsum = 1.0e-20f;
            for (uint32_t k = 0u; k < DS_DSPARK_TOP_K; ++k) {
                uint32_t be = 0u;
                float bv = -1.0e30f;
                for (uint32_t e = 0u; e < DS_DSPARK_EXPERTS; ++e) {
                    if (!used[e] && ranked[e] > bv) {
                        bv = ranked[e];
                        be = e;
                    }
                }
                used[be] = 1u;
                picks[k] = be;
                wsum += scores[be];
            }
            const float wscale = DS_ROUTED_SCALING / wsum;

            // 3 MXFP4 routed experts
            for (uint32_t k = 0u; k < DS_DSPARK_TOP_K; ++k) {
                const std::string ep =
                    "mtp." + std::to_string(m) + ".ffn.experts." + std::to_string(picks[k]) + ".";
                const DsTensorView *w1 = st_->find(ep + "w1.weight"), *s1 = st_->find(ep + "w1.scale");
                const DsTensorView *w2 = st_->find(ep + "w2.weight"), *s2 = st_->find(ep + "w2.scale");
                const DsTensorView *w3 = st_->find(ep + "w3.weight"), *s3 = st_->find(ep + "w3.scale");
                if (!w1 || !s1 || !w2 || !s2 || !w3 || !s3) {
                    if (err) *err = "DsDsparkRef::draft: missing expert " + ep;
                    return false;
                }
                mxfp4_matvec(w1->data, s1->data, h_norm.data(), DS_MOE_INTERMEDIATE, DS_WIDTH, g1.data());
                mxfp4_matvec(w3->data, s3->data, h_norm.data(), DS_MOE_INTERMEDIATE, DS_WIDTH, g3.data());
                const float wk = scores[picks[k]] * wscale;
                for (uint32_t i = 0u; i < DS_MOE_INTERMEDIATE; ++i) {
                    const float gv = std::min(g1[i], DS_SWIGLU_LIMIT);
                    const float uv = std::clamp(g3[i], -DS_SWIGLU_LIMIT, DS_SWIGLU_LIMIT);
                    h_mid[i] = round_bf16(ds_math::fast_silu(gv) * uv * wk);
                }
                mxfp4_matvec(w2->data, s2->data, h_mid.data(), DS_WIDTH, DS_MOE_INTERMEDIATE, y_exp.data());
                for (uint32_t d = 0u; d < DS_WIDTH; ++d) y_ffn[d] += y_exp[d];
            }

            // Post-FFN Sinkhorn update
            std::vector<float> next_x4(DS_COPIES * DS_WIDTH);
            for (uint32_t d = 0u; d < DS_WIDTH; ++d) {
                const float yd = round_bf16(y_ffn[d]);
                const float r0 = x4[b][0u * DS_WIDTH + d], r1 = x4[b][1u * DS_WIDTH + d];
                const float r2 = x4[b][2u * DS_WIDTH + d], r3 = x4[b][3u * DS_WIDTH + d];
                for (uint32_t s = 0u; s < 4u; ++s) {
                    next_x4[s * DS_WIDTH + d] = round_bf16(ffn_post[b][s] * yd +
                                                           ffn_comb[b][0u + s] * r0 + ffn_comb[b][4u + s] * r1 +
                                                           ffn_comb[b][8u + s] * r2 + ffn_comb[b][12u + s] * r3);
                }
            }
            x4[b].swap(next_x4);
            cur_pre[b] = ffn_pre[b];
        }
    }

    // 3. Final Collapse -> mtp.2.norm -> Draft LM Head -> 5-Step Markov Head + Confidence Head
    std::array<std::vector<float>, DS_DSPARK_BLOCK_SIZE> collapsed;
    std::array<std::vector<float>, DS_DSPARK_BLOCK_SIZE> normed;
    for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
        collapsed[b].resize(DS_WIDTH);
        normed[b].resize(DS_WIDTH);
        for (uint32_t d = 0u; d < DS_WIDTH; ++d) {
            const float v = cur_pre[b][0] * x4[b][0u * DS_WIDTH + d] + cur_pre[b][1] * x4[b][1u * DS_WIDTH + d] +
                            cur_pre[b][2] * x4[b][2u * DS_WIDTH + d] + cur_pre[b][3] * x4[b][3u * DS_WIDTH + d];
            collapsed[b][d] = round_bf16(v);
        }
        rms_norm_f32(collapsed[b].data(), final_norm_.data(), DS_WIDTH, normed[b].data(), false);
        for (float &v : normed[b]) v = round_bf16(v);
    }

    uint32_t prev_tok = last_tok;
    for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
        float known[DS_DSPARK_MARKOV_RANK];
        const uint16_t *me = markov_embed_bf16_ + size_t(prev_tok) * DS_DSPARK_MARKOV_RANK;
        for (uint32_t r = 0u; r < DS_DSPARK_MARKOV_RANK; ++r) {
            known[r] = DsSafetensors::bf16_to_f32(me[r]);
        }

        // Parallel argmax over DS_VOCAB = 129,280 (Draft LM Head + Markov Head)
        constexpr uint32_t kThreads = 8u;
        std::array<float, kThreads> best_v{};
        std::array<uint32_t, kThreads> best_i{};
        std::vector<std::thread> ts;
        ts.reserve(kThreads);
        for (uint32_t ti = 0u; ti < kThreads; ++ti) {
            const uint32_t v0 = (DS_VOCAB * ti) / kThreads;
            const uint32_t v1 = (DS_VOCAB * (ti + 1u)) / kThreads;
            ts.emplace_back([&, ti, v0, v1]() {
                float bv = -1.0e30f;
                uint32_t bi = v0;
                const float *xn = normed[b].data();
                for (uint32_t v = v0; v < v1; ++v) {
                    const uint16_t *hw = lm_head_bf16_ + size_t(v) * DS_WIDTH;
                    float logit = 0.0f;
                    if (use_bfp4_head_) {
                        logit = dot_bfp4_mse_row(hw, xn, DS_WIDTH);
                    } else {
                        for (uint32_t d = 0u; d < DS_WIDTH; ++d) {
                            logit += DsSafetensors::bf16_to_f32(hw[d]) * xn[d];
                        }
                    }
                    const uint16_t *mh = markov_head_bf16_ + size_t(v) * DS_DSPARK_MARKOV_RANK;
                    float mk = 0.0f;
                    for (uint32_t r = 0u; r < DS_DSPARK_MARKOV_RANK; ++r) {
                        mk += DsSafetensors::bf16_to_f32(mh[r]) * known[r];
                    }
                    const float tot = logit + mk;
                    if (tot > bv) {
                        bv = tot;
                        bi = v;
                    }
                }
                best_v[ti] = bv;
                best_i[ti] = bi;
            });
        }
        for (auto &t : ts) t.join();

        float gbest_v = best_v[0];
        uint32_t gbest_i = best_i[0];
        for (uint32_t ti = 1u; ti < kThreads; ++ti) {
            if (best_v[ti] > gbest_v) {
                gbest_v = best_v[ti];
                gbest_i = best_i[ti];
            }
        }
        out.tokens[b] = gbest_i;

        // Confidence head: sigmoid(dot(collapsed[b], conf_w0) + dot(known, conf_w1))
        float csum = 0.0f;
        for (uint32_t d = 0u; d < DS_WIDTH; ++d) csum += collapsed[b][d] * conf_w0_[d];
        for (uint32_t r = 0u; r < DS_DSPARK_MARKOV_RANK; ++r) csum += known[r] * conf_w1_[r];
        out.confidences[b] = ds_math::fast_sigmoid(csum);

        prev_tok = gbest_i;
    }

    return true;
}

} // namespace ds
