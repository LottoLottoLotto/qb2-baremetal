// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ling_engine.h"
#include "ling_pack.h"
#include "requant.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace ling {

namespace {

alignas(16) const uint8_t kBriscLingBin[] = {
#include "brisc_ling_dec.inc"
};
alignas(16) const uint8_t kWorkerLingNcriscBin[] = {
#include "worker_ling_dec_ncrisc.inc"
};
alignas(16) const uint8_t kWorkerLingTrisc0Bin[] = {
#include "worker_ling_dec_trisc0.inc"
};
alignas(16) const uint8_t kWorkerLingTrisc1Bin[] = {
#include "worker_ling_dec_trisc1.inc"
};
alignas(16) const uint8_t kWorkerLingTrisc2Bin[] = {
#include "worker_ling_dec_trisc2.inc"
};

inline uint32_t align64(uint32_t v) noexcept { return (v + 63u) & ~63u; }
inline uint16_t f2bf(float x) noexcept { return ds_math::f32_to_bf16(x); }
inline float bf2f(uint16_t b) noexcept { return ds_math::bf16_to_f32(b); }

#if defined(__AVX2__) && defined(__FMA__)
inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
inline __m256 bf16x8_to_f32(__m128i w16) noexcept {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16));
}
#endif

void pread_exact(int fd, uint64_t off, void *dst, size_t n) {
    auto *p = static_cast<uint8_t *>(dst);
    size_t got = 0u;
    while (got < n) {
        const ssize_t r = ::pread(fd, p + got, n - got, static_cast<off_t>(off + got));
        if (r <= 0) throw std::runtime_error(std::string("pread failed: ") + std::strerror(errno));
        got += size_t(r);
    }
}

std::unordered_map<std::string, LingIndexEntry> load_tsv(const std::string &path) {
    std::unordered_map<std::string, LingIndexEntry> m;
    std::ifstream in(path);
    if (!in) return m;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string name;
        LingIndexEntry e{};
        if (ss >> name >> e.kind >> e.dtype >> e.ndim >> e.d0 >> e.d1 >> e.d2 >> e.offset >> e.bytes) {
            m[name] = e;
        }
    }
    return m;
}

void unpack_bfp8_strip_f32(const uint8_t *strip, uint32_t cols, float *dst_16xcols) {
    const uint32_t k_tiles = cols >> 4u;
    for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
        const uint32_t ct = std::min(128u, k_tiles - first_t);
        const uint8_t *e_ptr = strip + size_t(first_t) * 272u;
        const uint8_t *d_ptr = e_ptr + size_t(ct) * 16u;
        for (uint32_t lt = 0u; lt < ct; ++lt) {
            const uint32_t k0 = (first_t + lt) << 4u;
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint8_t exp = e_ptr[size_t(lt) * 16u + r];
                float *out = dst_16xcols + size_t(r) * cols + k0;
                if (exp == 0u) {
                    std::memset(out, 0, 16u * sizeof(float));
                    continue;
                }
                const float sc = std::ldexp(1.0f, int(exp) - 133);
                const uint8_t *dat = d_ptr + (size_t(lt) * 16u + r) * 16u;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint8_t b = dat[i];
                    const float v = float(b & 0x7Fu) * sc;
                    out[i] = (b & 0x80u) ? -v : v;
                }
            }
        }
    }
}

void upload_bfp8_raw_strips(TtQb2Session &sess, size_t chip, uint32_t dram_addr, const uint8_t *strips,
                            uint32_t rows, uint32_t cols) {
    const uint32_t n_strips = rows >> 4u;
    const uint32_t strip_b = cols * 17u;
    const uint32_t max_per_ch = (n_strips + 7u) >> 3u;
    std::vector<uint8_t> ch_buf[8];
    for (uint32_t ch = 0u; ch < 8u; ++ch) ch_buf[ch].assign(size_t(max_per_ch) * strip_b, 0u);
    for (uint32_t s = 0u; s < n_strips; ++s) {
        std::memcpy(ch_buf[s & 7u].data() + size_t(s >> 3u) * strip_b, strips + size_t(s) * strip_b, strip_b);
    }
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        if (!ch_buf[ch].empty()) sess.write_dram(chip, ch, dram_addr, ch_buf[ch].data(), ch_buf[ch].size());
    }
}

void upload_raw_bf16_as_tensix_striped(TtQb2Session &sess, size_t chip, uint32_t dram_addr, const uint16_t *mat_bf16,
                                       uint32_t rows, uint32_t cols) {
    const uint32_t n_strips = rows >> 4u;
    const uint32_t strip_b = cols * 32u;
    const uint32_t max_per_ch = (n_strips + 7u) >> 3u;
    std::vector<uint8_t> ch_buf[8];
    for (uint32_t ch = 0u; ch < 8u; ++ch) ch_buf[ch].assign(size_t(max_per_ch) * strip_b, 0u);
    for (uint32_t s = 0u; s < n_strips; ++s) {
        pack_bf16_tensix_rows(mat_bf16 + size_t(s * 16u) * cols, cols, ch_buf[s & 7u].data() + size_t(s >> 3u) * strip_b);
    }
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        if (!ch_buf[ch].empty()) sess.write_dram(chip, ch, dram_addr, ch_buf[ch].data(), ch_buf[ch].size());
    }
}

} // namespace

LingEngine::~LingEngine() { shutdown(); }

void LingEngine::shutdown() {
    shutdown_dspark_pool();
    if (booted_) {
        try {
            run_op_all(LING_OP_STOP, 0u, 0u);
        } catch (...) {
        }
        booted_ = false;
    }
    if (opened_) {
        sess_.close();
        opened_ = false;
    }
    if (embed_fd_ >= 0) {
        ::close(embed_fd_);
        embed_fd_ = -1;
    }
}

void LingEngine::run_op_all(uint32_t op, uint32_t layer_idx, uint32_t pos, uint32_t flags) {
    ++step_seq_;
    LingStepMailbox mb{};
    mb.go = step_seq_;
    mb.done = step_seq_ - 1u;
    mb.op = op;
    mb.layer_idx = layer_idx;
    mb.pos = pos;
    mb.flags = flags;
    mb.ready_magic = LING_BOOT_READY_MAGIC;
    for (size_t r = 0u; r < num_chips_; ++r) {
        sess_.write_l1(r, lead_[r], LING_L1_STEP_MB_ADDR + 4u, reinterpret_cast<const uint8_t *>(&mb) + 4u,
                       sizeof(mb) - 4u);
    }
    for (size_t r = 0u; r < num_chips_; ++r) {
        sess_.write_l1_u32(r, lead_[r], LING_L1_STEP_MB_ADDR, step_seq_);
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int64_t timeout_ms = is_silicon_ ? 60000 : 180000;
    uint32_t spins = 0u;
    for (;;) {
        bool all = true;
        for (size_t r = 0u; r < num_chips_; ++r) {
            if (sess_.read_l1_u32(r, lead_[r], LING_L1_STEP_MB_ADDR + 4u) != step_seq_) {
                all = false;
                break;
            }
        }
        if (all) return;
        if (!is_silicon_) {
            sess_.sim_clock(16384u);
        } else if (++spins < 16000u) {
#if defined(__x86_64__)
            for (int p = 0; p < 16; ++p) __builtin_ia32_pause();
#endif
        } else {
            usleep(10);
        }
        if (!is_silicon_ || (spins & 63u) == 0u) {
            const auto ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            if (ms > timeout_ms) {
                throw std::runtime_error("LingEngine timeout waiting for op " + std::to_string(op) + " layer " +
                                         std::to_string(layer_idx));
            }
        }
    }
}

bool LingEngine::init(const ling_engine_config_t &cfg, std::string *err) {
    try {
        shutdown();
        if (!cfg.packed_dir || !cfg.packed_dir[0]) {
            if (err) *err = "packed_dir is required";
            return false;
        }
        const std::string pdir(cfg.packed_dir);
        num_chips_ = (cfg.num_chips == 0u) ? (cfg.use_sim ? 1u : 4u) : cfg.num_chips;
        max_context_ = (cfg.max_context == 0u) ? 8192u : cfg.max_context;
        is_silicon_ = (cfg.use_sim == 0u);
        const int max_kv_slots = (cfg.max_kv_slots <= 0) ? 8 : cfg.max_kv_slots;
        kv_slots_.assign(size_t(max_kv_slots), LingKvSnapshot{});

        // 1. Open hardware or simulator session
        if (is_silicon_) {
            sess_.open(TtFirmwareBackend::silicon, nullptr, num_chips_);
            sess_.apply_dvfs(1350u, true);
            aiclk_mhz_ = sess_.live_aiclk_mhz(0u);
        } else {
            const char *sp = (cfg.sim_path && cfg.sim_path[0]) ? cfg.sim_path : "/home/ttuser/work/bfp4-quant/kernel/sim/libttsim.so";
            sess_.open(TtFirmwareBackend::sim, sp, num_chips_);
            aiclk_mhz_ = 0u;
        }
        opened_ = true;

        // 2. Load backbone_index.tsv & discover model geometry
        const auto bb_idx = load_tsv(pdir + "/backbone_index.tsv");
        if (bb_idx.empty()) {
            if (err) *err = "Cannot open or empty " + pdir + "/backbone_index.tsv";
            return false;
        }
        const int bb_fd = ::open((pdir + "/backbone_4chip.bin").c_str(), O_RDONLY);
        embed_fd_ = ::open((pdir + "/embed_bf16.bin").c_str(), O_RDONLY);
        if (bb_fd < 0 || embed_fd_ < 0) {
            if (bb_fd >= 0) ::close(bb_fd);
            if (err) *err = "Cannot open backbone_4chip.bin or embed_bf16.bin in " + pdir;
            return false;
        }
        embed_row_buf_.resize(LING_FW_DIM);

        num_layers_ = 0u;
        for (const auto &[k, v] : bb_idx) {
            if (k.rfind("model.layers.", 0) == 0) {
                const size_t dot = k.find('.', 13u);
                if (dot != std::string::npos) {
                    const uint32_t li = uint32_t(std::stoul(k.substr(13u, dot - 13u)));
                    if (li + 1u > num_layers_) num_layers_ = li + 1u;
                }
            }
        }
        if (num_layers_ == 0u || num_layers_ > 74u) {
            ::close(bb_fd);
            if (err) *err = "Unexpected num_layers=" + std::to_string(num_layers_);
            return false;
        }

        auto get_ent = [&](const std::unordered_map<std::string, LingIndexEntry> &idx,
                           const std::string &name) -> const LingIndexEntry & {
            auto it = idx.find(name);
            if (it == idx.end()) throw std::runtime_error("Missing tensor: " + name);
            return it->second;
        };
        auto read_raw_f32 = [&](int fd, const std::unordered_map<std::string, LingIndexEntry> &idx,
                                const std::string &name) -> std::vector<float> {
            const auto &e = get_ent(idx, name);
            std::vector<uint8_t> raw(e.bytes);
            pread_exact(fd, e.offset, raw.data(), raw.size());
            if (e.dtype == "F32") {
                std::vector<float> out(e.bytes / 4u);
                std::memcpy(out.data(), raw.data(), e.bytes);
                return out;
            }
            std::vector<float> out(e.bytes / 2u);
            const auto *bf = reinterpret_cast<const uint16_t *>(raw.data());
            for (size_t i = 0u; i < out.size(); ++i) out[i] = bf2f(bf[i]);
            return out;
        };

        const auto &lm_ent = get_ent(bb_idx, "lm_head.weight");
        vocab_size_ = lm_ent.d0;
        vocab_chip_ = (num_chips_ == 4u) ? (vocab_size_ / 4u) : vocab_size_;

        is_csa_.assign(num_layers_, 0u);
        is_moe_.assign(num_layers_, 0u);
        moe_idx_of_layer_.assign(num_layers_, -1);
        kda_layers_.clear();
        csa_layers_.clear();
        num_kda_layers_ = 0u;
        num_csa_layers_ = 0u;
        num_moe_layers_ = 0u;
        for (uint32_t l = 0u; l < num_layers_; ++l) {
            const std::string p = "model.layers." + std::to_string(l) + ".";
            if (bb_idx.count(p + "attention.q_a_proj.weight")) {
                is_csa_[l] = 1u;
                csa_layers_.push_back(l);
                ++num_csa_layers_;
            } else {
                kda_layers_.push_back(l);
                ++num_kda_layers_;
            }
            if (bb_idx.count(p + "mlp.gate.weight")) {
                is_moe_[l] = 1u;
                moe_idx_of_layer_[l] = int32_t(num_moe_layers_++);
            }
        }

        // Check optional DSpark drafter
        const auto ds_idx = load_tsv(pdir + "/dspark_index.tsv");
        has_dspark_ = (cfg.enable_dspark != 0u) && !ds_idx.empty();
        dspark_num_layers_ = 0u;
        if (has_dspark_) {
            for (const auto &[k, v] : ds_idx) {
                if (k.rfind("dspark.layers.", 0) == 0) {
                    const size_t dot = k.find('.', 14u);
                    if (dot != std::string::npos) {
                        const uint32_t li = uint32_t(std::stoul(k.substr(14u, dot - 14u)));
                        if (li + 1u > dspark_num_layers_) dspark_num_layers_ = li + 1u;
                    }
                }
            }
            if (dspark_num_layers_ == 0u) has_dspark_ = false;
        }

        dspark_desc_base_ = num_layers_;
        lm_head_desc_idx_ = num_layers_ + dspark_num_layers_;
        if (lm_head_desc_idx_ >= 80u) {
            ::close(bb_fd);
            if (err) *err = "Total layer descriptors exceed 80-entry L1 table";
            return false;
        }
        layer_descs_.assign(lm_head_desc_idx_ + 1u, LingLayerDesc{});

        // 3. Monotonic GDDR6 per-channel allocator (starting at 0x01000000)
        uint32_t dram_cur = 0x01000000u;
        auto alloc_dram = [&](uint32_t ch_bytes) -> uint32_t {
            const uint32_t a = dram_cur;
            dram_cur += align64(ch_bytes);
            return a;
        };

        x_dram_addr_ = alloc_dram(LING_PREFILL_SUPER_M * LING_FW_DIM * 2u);
        scratch_dram_addr_ = alloc_dram(std::max<uint32_t>(2u << 20, LING_MAX_BATCH * vocab_chip_ * 4u));

        // Helper: upload BFP8 tensor from packed 4-chip binary file
        auto upload_packed_bfp8 = [&](int fd, const std::unordered_map<std::string, LingIndexEntry> &idx,
                                      const std::string &name, uint32_t dram_addr, uint32_t chip_r, uint32_t chip_c) {
            const auto &e = get_ent(idx, name);
            const size_t chip_b = size_t(chip_r >> 4u) * size_t(chip_c) * 17u;
            std::vector<uint8_t> buf(chip_b);
            const bool repl = (e.kind == "BFP8_REPL");
            if (repl) {
                pread_exact(fd, e.offset, buf.data(), chip_b);
                for (size_t r = 0u; r < num_chips_; ++r) {
                    upload_bfp8_raw_strips(sess_, r, dram_addr, buf.data(), chip_r, chip_c);
                }
            } else {
                const uint32_t stored_chips = uint32_t(e.bytes / chip_b);
                for (size_t r = 0u; r < num_chips_; ++r) {
                    const size_t src_c = (r < stored_chips) ? r : 0u;
                    pread_exact(fd, e.offset + src_c * chip_b, buf.data(), chip_b);
                    upload_bfp8_raw_strips(sess_, r, dram_addr, buf.data(), chip_r, chip_c);
                }
            }
        };

        constexpr uint32_t D = LING_FW_DIM;
        constexpr uint32_t P = LING_FW_KDA_PROJ_CHIP;
        constexpr uint32_t H = LING_FW_KDA_HEADS_CHIP;
        constexpr uint32_t HD = LING_FW_KDA_HEAD_DIM;
        constexpr uint32_t DH = LING_FW_DENSE_HIDDEN_CHIP;
        constexpr uint32_t MH = LING_FW_MOE_HIDDEN_CHIP;
        constexpr uint32_t QL = LING_FW_Q_LORA, KVL = LING_FW_KV_LORA, KVD = LING_FW_CSA_KV_DIM;
        constexpr uint32_t QKD = LING_FW_QK_HEAD_DIM, IH = LING_FW_IDX_HEADS, ID = LING_FW_IDX_DIM;

        std::vector<uint32_t> moe_exp_tbl_addrs;
        moe_exp_tbl_addrs.reserve(num_moe_layers_);

        // 4. Upload all backbone layers [0 .. num_layers_-1]
        for (uint32_t l = 0u; l < num_layers_; ++l) {
            const std::string pref = "model.layers." + std::to_string(l) + ".";
            LingLayerDesc &ld = layer_descs_[l];
            ld.layer_idx = l;
            if (is_csa_[l]) ld.flags |= LING_LAYER_FLAG_CSA;
            if (is_moe_[l]) ld.flags |= LING_LAYER_FLAG_MOE | LING_LAYER_FLAG_RTR_BF16;
            if (is_moe_[l] && (l >= 64u || (num_layers_ < 72u && l + 1u == num_layers_))) {
                ld.flags |= LING_LAYER_FLAG_SWIGLU_CLAMP10;
            }

            ld.input_norm_addr = alloc_dram(D * 4u);
            ld.post_norm_addr = alloc_dram(D * 4u);
            const auto in_nw = read_raw_f32(bb_fd, bb_idx, pref + "input_layernorm.weight");
            const auto post_nw = read_raw_f32(bb_fd, bb_idx, pref + "post_attention_layernorm.weight");
            for (size_t r = 0u; r < num_chips_; ++r) {
                sess_.write_dram(r, 0u, ld.input_norm_addr, in_nw.data(), D * 4u);
                sess_.write_dram(r, 0u, ld.post_norm_addr, post_nw.data(), D * 4u);
            }

            if (!is_csa_[l]) {
                // KDA Attention
                ld.kda_q_addr = alloc_dram(((P >> 4u) + 7u) / 8u * D * 17u);
                ld.kda_k_addr = alloc_dram(((P >> 4u) + 7u) / 8u * D * 17u);
                ld.kda_v_addr = alloc_dram(((P >> 4u) + 7u) / 8u * D * 17u);
                ld.kda_f_addr = alloc_dram(((P >> 4u) + 7u) / 8u * D * 17u);
                ld.kda_g_addr = alloc_dram(((P >> 4u) + 7u) / 8u * D * 17u);
                ld.kda_o_addr = alloc_dram(((D >> 4u) + 7u) / 8u * P * 17u);
                ld.kda_b_addr = alloc_dram(H * D * 2u);
                ld.kda_meta_addr = alloc_dram((H + P + HD) * 4u);
                ld.kda_conv_w_addr = alloc_dram(3u * P * 4u * 4u);
                ld.kda_conv_st_addr = alloc_dram(3u * 3u * P * 2u);
                ld.kda_state_addr = alloc_dram(2u * 65536u);
                ld.kda_state_rb_addr = alloc_dram(LING_MAX_RB_SLOTS * 2u * 65536u);
                ld.kda_conv_rb_addr = alloc_dram(LING_MAX_RB_SLOTS * 3u * 3u * P * 2u);

                upload_packed_bfp8(bb_fd, bb_idx, pref + "attention.q_proj.weight", ld.kda_q_addr, P, D);
                upload_packed_bfp8(bb_fd, bb_idx, pref + "attention.k_proj.weight", ld.kda_k_addr, P, D);
                upload_packed_bfp8(bb_fd, bb_idx, pref + "attention.v_proj.weight", ld.kda_v_addr, P, D);
                upload_packed_bfp8(bb_fd, bb_idx, pref + "attention.f_proj.weight", ld.kda_f_addr, P, D);
                upload_packed_bfp8(bb_fd, bb_idx, pref + "attention.g_proj.weight", ld.kda_g_addr, P, D);
                upload_packed_bfp8(bb_fd, bb_idx, pref + "attention.o_proj.weight", ld.kda_o_addr, D, P);

                const auto a_log = read_raw_f32(bb_fd, bb_idx, pref + "attention.A_log");
                const auto dt_b = read_raw_f32(bb_fd, bb_idx, pref + "attention.dt_bias");
                const auto o_nw = read_raw_f32(bb_fd, bb_idx, pref + "attention.o_norm.weight");
                const auto q_cw = read_raw_f32(bb_fd, bb_idx, pref + "attention.q_conv1d.weight");
                const auto k_cw = read_raw_f32(bb_fd, bb_idx, pref + "attention.k_conv1d.weight");
                const auto v_cw = read_raw_f32(bb_fd, bb_idx, pref + "attention.v_conv1d.weight");
                const auto &be = get_ent(bb_idx, pref + "attention.b_proj.weight");
                std::vector<uint16_t> b_bf(be.bytes / 2u);
                pread_exact(bb_fd, be.offset, b_bf.data(), be.bytes);

                for (size_t r = 0u; r < num_chips_; ++r) {
                    const size_t hb = (r * H < a_log.size()) ? r * H : 0u;
                    const size_t pb = (r * P < dt_b.size()) ? r * P : 0u;
                    sess_.write_dram(r, 0u, ld.kda_b_addr, b_bf.data() + hb * D, H * D * 2u);
                    std::vector<float> meta;
                    meta.reserve(H + P + HD);
                    for (uint32_t h = 0u; h < H; ++h) meta.push_back(std::exp(a_log[hb + h]));
                    meta.insert(meta.end(), dt_b.begin() + pb, dt_b.begin() + pb + P);
                    meta.insert(meta.end(), o_nw.begin(), o_nw.end());
                    sess_.write_dram(r, 0u, ld.kda_meta_addr, meta.data(), meta.size() * 4u);

                    std::vector<float> cw;
                    cw.reserve(3u * P * 4u);
                    cw.insert(cw.end(), q_cw.begin() + pb * 4u, q_cw.begin() + (pb + P) * 4u);
                    cw.insert(cw.end(), k_cw.begin() + pb * 4u, k_cw.begin() + (pb + P) * 4u);
                    cw.insert(cw.end(), v_cw.begin() + pb * 4u, v_cw.begin() + (pb + P) * 4u);
                    sess_.write_dram(r, 0u, ld.kda_conv_w_addr, cw.data(), cw.size() * 4u);
                }
            } else {
                // CSA Sparse MLA + 4:1 Gated-Pooling Indexer
                const uint32_t max_blk = (max_context_ + 3u) >> 2u;
                ld.csa_qa_addr = alloc_dram(((QL >> 4u) + 7u) / 8u * D * 17u);
                ld.csa_qb_addr = alloc_dram((((H * QKD) >> 4u) + 7u) / 8u * QL * 17u);
                ld.csa_kva_addr = alloc_dram(((KVD >> 4u) + 7u) / 8u * D * 17u);
                ld.csa_dense_addr = alloc_dram(((D >> 4u) + 7u) / 8u * P * 17u);
                ld.csa_meta_addr = alloc_dram(2848u * 4u);
                ld.csa_wkc_addr = alloc_dram(2u * 131072u);
                ld.csa_wvc_addr = alloc_dram(2u * 131072u);
                ld.csa_gproj_addr = alloc_dram(H * D * 2u);
                ld.csa_idx_wqb_addr = alloc_dram((((IH * ID) >> 4u) + 7u) / 8u * QL * 17u);
                ld.csa_idx_wk_addr = alloc_dram(ID * D * 2u);
                ld.csa_idx_wkg_addr = alloc_dram(ID * D * 2u);
                ld.csa_idx_wp_addr = alloc_dram(IH * D * 2u);
                ld.csa_kv_cache_addr = alloc_dram(((max_context_ + 7u) / 8u) * KVD * 2u);
                ld.csa_idx_blk_addr = alloc_dram(((max_blk + 7u) / 8u) * ID * 2u);
                ld.csa_idx_ring_addr = alloc_dram(2304u);
                ld.csa_ring_rb_addr = alloc_dram(LING_MAX_RB_SLOTS * 2304u);

                upload_packed_bfp8(bb_fd, bb_idx, pref + "attention.q_a_proj.weight", ld.csa_qa_addr, QL, D);
                upload_packed_bfp8(bb_fd, bb_idx, pref + "attention.q_b_proj.weight", ld.csa_qb_addr, H * QKD, QL);
                upload_packed_bfp8(bb_fd, bb_idx, pref + "attention.kv_a_proj_with_mqa.weight", ld.csa_kva_addr, KVD, D);
                upload_packed_bfp8(bb_fd, bb_idx, pref + "attention.dense.weight", ld.csa_dense_addr, D, P);
                upload_packed_bfp8(bb_fd, bb_idx, pref + "attention.indexer.wq_b.weight", ld.csa_idx_wqb_addr, IH * ID, QL);

                const auto qa_nw = read_raw_f32(bb_fd, bb_idx, pref + "attention.q_a_layernorm.weight");
                const auto kva_nw = read_raw_f32(bb_fd, bb_idx, pref + "attention.kv_a_layernorm.weight");
                const auto kn_w = read_raw_f32(bb_fd, bb_idx, pref + "attention.indexer.k_norm.weight");
                const auto kn_b = read_raw_f32(bb_fd, bb_idx, pref + "attention.indexer.k_norm.bias");
                const auto ape = read_raw_f32(bb_fd, bb_idx, pref + "attention.indexer.wk_gate_ape");
                std::vector<float> meta;
                meta.reserve(2848u);
                meta.insert(meta.end(), qa_nw.begin(), qa_nw.end());
                meta.insert(meta.end(), kva_nw.begin(), kva_nw.end());
                meta.insert(meta.end(), kn_w.begin(), kn_w.end());
                meta.insert(meta.end(), kn_b.begin(), kn_b.end());
                meta.insert(meta.end(), ape.begin(), ape.end());
                for (uint32_t i = 0u; i < 32u; ++i) {
                    meta.push_back(float(1.0 / std::pow(LING_ROPE_THETA, double(2u * i) / 64.0)));
                }

                auto read_bf16_raw = [&](const std::string &nm) {
                    const auto &e = get_ent(bb_idx, nm);
                    std::vector<uint16_t> v(e.bytes / 2u);
                    pread_exact(bb_fd, e.offset, v.data(), e.bytes);
                    return v;
                };
                const auto wkc = read_bf16_raw(pref + "attention.w_kc");
                const auto wvc = read_bf16_raw(pref + "attention.w_vc");
                const auto gpr = read_bf16_raw(pref + "attention.g_proj.weight");
                const auto iwk = read_bf16_raw(pref + "attention.indexer.wk.weight");
                const auto iwkg = read_bf16_raw(pref + "attention.indexer.wk_gate.weight");
                const auto iwp = read_bf16_raw(pref + "attention.indexer.weights_proj.weight");

                for (size_t r = 0u; r < num_chips_; ++r) {
                    const size_t hb = (r * H * 65536u < wkc.size()) ? r * H : 0u;
                    sess_.write_dram(r, 0u, ld.csa_meta_addr, meta.data(), meta.size() * 4u);
                    for (uint32_t h = 0u; h < H; ++h) {
                        sess_.write_dram(r, h & 7u, ld.csa_wkc_addr + (h >> 3u) * 131072u,
                                         wkc.data() + (hb + h) * 65536u, 131072u);
                        sess_.write_dram(r, h & 7u, ld.csa_wvc_addr + (h >> 3u) * 131072u,
                                         wvc.data() + (hb + h) * 65536u, 131072u);
                    }
                    sess_.write_dram(r, 0u, ld.csa_gproj_addr, gpr.data() + hb * D, H * D * 2u);
                    sess_.write_dram(r, 0u, ld.csa_idx_wk_addr, iwk.data(), iwk.size() * 2u);
                    sess_.write_dram(r, 0u, ld.csa_idx_wkg_addr, iwkg.data(), iwkg.size() * 2u);
                    sess_.write_dram(r, 0u, ld.csa_idx_wp_addr, iwp.data(), iwp.size() * 2u);
                }
            }

            if (!is_moe_[l]) {
                // Dense FFN (L0..L3)
                ld.shared_w1_addr = alloc_dram(((DH >> 4u) + 7u) / 8u * D * 17u);
                ld.shared_w3_addr = alloc_dram(((DH >> 4u) + 7u) / 8u * D * 17u);
                ld.shared_w2_addr = alloc_dram(((D >> 4u) + 7u) / 8u * DH * 17u);
                upload_packed_bfp8(bb_fd, bb_idx, pref + "mlp.gate_proj.weight", ld.shared_w1_addr, DH, D);
                upload_packed_bfp8(bb_fd, bb_idx, pref + "mlp.up_proj.weight", ld.shared_w3_addr, DH, D);
                upload_packed_bfp8(bb_fd, bb_idx, pref + "mlp.down_proj.weight", ld.shared_w2_addr, D, DH);
            } else {
                // 512-Expert MoE + Shared Expert + Lossless BF16 Router
                ld.router_w_addr = alloc_dram(((LING_FW_NUM_EXPERTS >> 4u) + 7u) / 8u * D * 32u);
                ld.router_bias_addr = alloc_dram(LING_FW_NUM_EXPERTS * 4u);
                ld.shared_w1_addr = alloc_dram(3u * D * 17u);
                ld.shared_w3_addr = alloc_dram(3u * D * 17u);
                ld.shared_w2_addr = alloc_dram(32u * MH * 17u);
                ld.exp_table_addr = alloc_dram(LING_FW_NUM_EXPERTS * 4u);
                moe_exp_tbl_addrs.push_back(ld.exp_table_addr);

                const auto &ge = get_ent(bb_idx, pref + "mlp.gate.weight");
                std::vector<uint16_t> gw(ge.bytes / 2u);
                pread_exact(bb_fd, ge.offset, gw.data(), ge.bytes);
                const auto gb = read_raw_f32(bb_fd, bb_idx, pref + "mlp.gate.expert_bias");
                for (size_t r = 0u; r < num_chips_; ++r) {
                    upload_raw_bf16_as_tensix_striped(sess_, r, ld.router_w_addr, gw.data(), LING_FW_NUM_EXPERTS, D);
                    sess_.write_dram(r, 0u, ld.router_bias_addr, gb.data(), LING_FW_NUM_EXPERTS * 4u);
                }
                upload_packed_bfp8(bb_fd, bb_idx, pref + "mlp.shared_experts.gate_proj.weight", ld.shared_w1_addr, MH, D);
                upload_packed_bfp8(bb_fd, bb_idx, pref + "mlp.shared_experts.up_proj.weight", ld.shared_w3_addr, MH, D);
                upload_packed_bfp8(bb_fd, bb_idx, pref + "mlp.shared_experts.down_proj.weight", ld.shared_w2_addr, D, MH);
            }
        }

        // 5. Final RMSNorm + TP4 LM Head descriptor
        {
            LingLayerDesc &lm = layer_descs_[lm_head_desc_idx_];
            lm.layer_idx = lm_head_desc_idx_;
            lm.input_norm_addr = alloc_dram(D * 4u);
            lm.lm_head_rows_chip = vocab_chip_;
            lm.lm_head_w_addr = alloc_dram(((vocab_chip_ >> 4u) + 7u) / 8u * D * 17u);
            const auto fnw = read_raw_f32(bb_fd, bb_idx, "model.norm.weight");
            for (size_t r = 0u; r < num_chips_; ++r) {
                sess_.write_dram(r, 0u, lm.input_norm_addr, fnw.data(), D * 4u);
            }
            upload_packed_bfp8(bb_fd, bb_idx, "lm_head.weight", lm.lm_head_w_addr, vocab_chip_, D);
        }
        ::close(bb_fd);

        // 6. Optional Official DSpark 3-Layer MLA + 128E Top-4 Drafter (100% GDDR6-resident!)
        if (has_dspark_) {
            const int ds_fd = ::open((pdir + "/dspark_4chip.bin").c_str(), O_RDONLY);
            if (ds_fd < 0) {
                has_dspark_ = false;
            } else {
                auto read_bf16_ds = [&](const std::string &nm) {
                    const auto &e = get_ent(ds_idx, nm);
                    std::vector<uint16_t> v(e.bytes / 2u);
                    pread_exact(ds_fd, e.offset, v.data(), e.bytes);
                    return v;
                };
                dspark_target_proj_ = read_bf16_ds("dspark.target_proj.weight");
                dspark_target_norm_ = read_raw_f32(ds_fd, ds_idx, "dspark.target_norm.weight");
                dspark_final_norm_ = read_raw_f32(ds_fd, ds_idx, "dspark.final_layernorm.weight");
                dspark_markov_w1_ = read_bf16_ds("dspark.markov_head.markov_w1.weight");
                dspark_markov_w2_ = read_bf16_ds("dspark.markov_head.markov_w2.weight");
                dspark_conf_w_ = read_raw_f32(ds_fd, ds_idx, "dspark.confidence_head.proj.weight");
                const auto cb = read_raw_f32(ds_fd, ds_idx, "dspark.confidence_head.proj.bias");
                dspark_conf_b_ = cb.empty() ? 0.0f : cb[0];

                if (num_layers_ >= 72u) {
                    tap_layers_[0] = 55u; tap_layers_[1] = 63u; tap_layers_[2] = 71u;
                } else {
                    tap_layers_[0] = (num_layers_ >= 3u) ? (num_layers_ - 3u) : 0u;
                    tap_layers_[1] = (num_layers_ >= 2u) ? (num_layers_ - 2u) : 0u;
                    tap_layers_[2] = num_layers_ - 1u;
                }
                for (int t = 0; t < 3; ++t) {
                    tap_hidden_[t].assign(D, 0.0f);
                    for (uint32_t m = 0u; m < LING_MAX_BATCH; ++m) tap_batch_[m][t].assign(D, 0.0f);
                    for (uint32_t m = 0u; m < LING_PREFILL_SUPER_M; ++m) tap_super_[m][t].assign(D, 0.0f);
                }

                std::vector<uint32_t> ds_exp_tbls;
                for (uint32_t dl = 0u; dl < dspark_num_layers_; ++dl) {
                    const std::string pref = "dspark.layers." + std::to_string(dl) + ".";
                    LingLayerDesc &ld = layer_descs_[dspark_desc_base_ + dl];
                    ld.layer_idx = dspark_desc_base_ + dl;
                    ld.flags = LING_LAYER_FLAG_CSA | LING_LAYER_FLAG_NO_INDEXER | LING_LAYER_FLAG_MOE |
                               LING_LAYER_FLAG_RTR_BF16 | LING_LAYER_FLAG_DSPARK_MOE;
                    ld.swa_window = LING_DSPARK_SWA;
                    const float ds_scale = 1.0f;
                    std::memcpy(&ld.router_scale_bits, &ds_scale, 4u);

                    ld.input_norm_addr = alloc_dram(D * 4u);
                    ld.post_norm_addr = alloc_dram(D * 4u);
                    ld.csa_qa_addr = alloc_dram(((QL >> 4u) + 7u) / 8u * D * 17u);
                    ld.csa_qb_addr = alloc_dram((((H * QKD) >> 4u) + 7u) / 8u * QL * 17u);
                    ld.csa_kva_addr = alloc_dram(((KVD >> 4u) + 7u) / 8u * D * 17u);
                    ld.csa_dense_addr = alloc_dram(((D >> 4u) + 7u) / 8u * P * 17u);
                    ld.csa_meta_addr = alloc_dram(2848u * 4u);
                    ld.csa_wkc_addr = alloc_dram(2u * 131072u);
                    ld.csa_wvc_addr = alloc_dram(2u * 131072u);
                    ld.csa_gproj_addr = alloc_dram(H * D * 2u);
                    ld.csa_kv_cache_addr = alloc_dram(((max_context_ + 7u) / 8u) * KVD * 2u);
                    ld.router_w_addr = alloc_dram(((128u >> 4u) + 7u) / 8u * D * 32u);
                    ld.router_bias_addr = alloc_dram(128u * 4u);
                    ld.shared_w1_addr = alloc_dram(3u * D * 17u);
                    ld.shared_w3_addr = alloc_dram(3u * D * 17u);
                    ld.shared_w2_addr = alloc_dram(32u * MH * 17u);
                    ld.exp_table_addr = alloc_dram(128u * 4u);
                    ds_exp_tbls.push_back(ld.exp_table_addr);

                    const auto in_nw = read_raw_f32(ds_fd, ds_idx, pref + "input_layernorm.weight");
                    const auto post_nw = read_raw_f32(ds_fd, ds_idx, pref + "post_attention_layernorm.weight");
                    const auto qa_nw = read_raw_f32(ds_fd, ds_idx, pref + "attention.q_a_layernorm.weight");
                    const auto kva_nw = read_raw_f32(ds_fd, ds_idx, pref + "attention.kv_a_layernorm.weight");
                    std::vector<float> meta(2848u, 0.0f);
                    std::memcpy(meta.data(), qa_nw.data(), QL * 4u);
                    std::memcpy(meta.data() + QL, kva_nw.data(), KVL * 4u);
                    for (uint32_t i = 0u; i < 32u; ++i) {
                        meta[QL + KVL + 2u * ID + 4u * ID + i] =
                            float(1.0 / std::pow(LING_ROPE_THETA, double(2u * i) / 64.0));
                    }

                    upload_packed_bfp8(ds_fd, ds_idx, pref + "attention.q_a_proj.weight", ld.csa_qa_addr, QL, D);
                    upload_packed_bfp8(ds_fd, ds_idx, pref + "attention.q_b_proj.weight", ld.csa_qb_addr, H * QKD, QL);
                    upload_packed_bfp8(ds_fd, ds_idx, pref + "attention.kv_a_proj_with_mqa.weight", ld.csa_kva_addr, KVD, D);
                    upload_packed_bfp8(ds_fd, ds_idx, pref + "attention.dense.weight", ld.csa_dense_addr, D, P);
                    upload_packed_bfp8(ds_fd, ds_idx, pref + "mlp.shared_experts.gate_proj.weight", ld.shared_w1_addr, MH, D);
                    upload_packed_bfp8(ds_fd, ds_idx, pref + "mlp.shared_experts.up_proj.weight", ld.shared_w3_addr, MH, D);
                    upload_packed_bfp8(ds_fd, ds_idx, pref + "mlp.shared_experts.down_proj.weight", ld.shared_w2_addr, D, MH);

                    // Split kv_b_proj [4096/chip, 512] BFP8 into absorbed w_kc[16, 128, 512] & w_vc[16, 512, 128] BF16!
                    const auto &kvb = get_ent(ds_idx, pref + "attention.kv_b_proj.weight");
                    const uint32_t kvb_r_chip = H * 256u; // 4096
                    const size_t kvb_chip_b = size_t(kvb_r_chip >> 4u) * KVL * 17u;
                    const uint32_t stored_c = uint32_t(kvb.bytes / kvb_chip_b);
                    std::vector<uint8_t> kvb_raw(kvb_chip_b);
                    std::vector<float> kvb_f32(size_t(kvb_r_chip) * KVL);
                    std::vector<uint16_t> wkc_h(128u * KVL), wvc_h(KVL * 128u);

                    const auto gpr = read_bf16_ds(pref + "attention.g_proj.weight");
                    const auto gw = read_bf16_ds(pref + "mlp.gate.weight");
                    const auto gb = read_raw_f32(ds_fd, ds_idx, pref + "mlp.gate.expert_bias");

                    for (size_t r = 0u; r < num_chips_; ++r) {
                        sess_.write_dram(r, 0u, ld.input_norm_addr, in_nw.data(), D * 4u);
                        sess_.write_dram(r, 0u, ld.post_norm_addr, post_nw.data(), D * 4u);
                        sess_.write_dram(r, 0u, ld.csa_meta_addr, meta.data(), meta.size() * 4u);
                        const size_t hb = (r * H * D < gpr.size()) ? r * H : 0u;
                        sess_.write_dram(r, 0u, ld.csa_gproj_addr, gpr.data() + hb * D, H * D * 2u);
                        upload_raw_bf16_as_tensix_striped(sess_, r, ld.router_w_addr, gw.data(), 128u, D);
                        sess_.write_dram(r, 0u, ld.router_bias_addr, gb.data(), 128u * 4u);

                        const size_t sc = (r < stored_c) ? r : 0u;
                        pread_exact(ds_fd, kvb.offset + sc * kvb_chip_b, kvb_raw.data(), kvb_chip_b);
                        for (uint32_t s = 0u; s < (kvb_r_chip >> 4u); ++s) {
                            unpack_bfp8_strip_f32(kvb_raw.data() + size_t(s) * KVL * 17u, KVL,
                                                  kvb_f32.data() + size_t(s * 16u) * KVL);
                        }
                        for (uint32_t h = 0u; h < H; ++h) {
                            const float *hk = kvb_f32.data() + size_t(h * 256u) * KVL;
                            const float *hv = kvb_f32.data() + size_t(h * 256u + 128u) * KVL;
                            for (uint32_t i = 0u; i < 128u * KVL; ++i) wkc_h[i] = f2bf(hk[i]);
                            for (uint32_t k = 0u; k < KVL; ++k) {
                                for (uint32_t d = 0u; d < 128u; ++d) wvc_h[k * 128u + d] = f2bf(hv[d * KVL + k]);
                            }
                            sess_.write_dram(r, h & 7u, ld.csa_wkc_addr + (h >> 3u) * 131072u, wkc_h.data(), 131072u);
                            sess_.write_dram(r, h & 7u, ld.csa_wvc_addr + (h >> 3u) * 131072u, wvc_h.data(), 131072u);
                        }
                    }
                }
                ::close(ds_fd);

                // Pin 100% of DSpark's 128E/layer experts directly in GDDR6!
                const uint32_t ds_total_exp = dspark_num_layers_ * 128u;
                const uint32_t ds_stride = LingExpertStore::expert_slot_ch_stride(false);
                LingExpertStoreConfig dsc{};
                dsc.experts_bin_path = pdir + "/dspark_experts_kbfp4.bin";
                dsc.num_chips = num_chips_;
                dsc.num_moe_layers = dspark_num_layers_;
                dsc.experts_per_layer = 128u;
                dsc.dram_pool_base = dram_cur;
                dsc.pinned_slots = ds_total_exp;
                dsc.lru_slots = 0u;
                dram_cur += align64(ds_total_exp * ds_stride);
                if (!dspark_expert_store_.init(sess_, dsc, ds_exp_tbls, err)) return false;
                start_dspark_pool();
            }
        }

        // 7. Initialize Zero-Swap Hybrid GDDR6 + DDR5 Expert Store for Backbone MoE layers
        if (num_moe_layers_ > 0u) {
            const uint32_t stride = LingExpertStore::expert_slot_ch_stride(false);
            const uint32_t total_exp = num_moe_layers_ * LING_NUM_EXPERTS;
            const uint32_t max_ch_addr = is_silicon_ ? 0xF0000000u : 0x08000000u;
            const uint32_t avail_ch = (max_ch_addr > dram_cur) ? (max_ch_addr - dram_cur) : 0u;
            const uint32_t max_slots = std::min(avail_ch / stride, total_exp);

            uint32_t pinned_slots = cfg.pinned_expert_slots;
            uint32_t lru_slots = cfg.lru_expert_slots;
            bool prewarm_lru = false;
            if (pinned_slots == 0u && lru_slots == 0u) {
                if (max_slots >= 1024u) {
                    // 4-chip silicon auto-fit: ~85% permanently pinned (dropped from DDR5 so ~218 GiB unpinned fits
                    // 100% in 249.3 GiB host DDR5!) + ~15% pre-warmed adaptive GDDR6 LRU (~1,400 slots).
                    lru_slots = std::max<uint32_t>(512u, max_slots / 7u);
                    pinned_slots = max_slots - lru_slots;
                } else {
                    pinned_slots = max_slots / 2u;
                    lru_slots = max_slots - pinned_slots;
                }
                prewarm_lru = (lru_slots > 0u);
            } else {
                if (lru_slots == 0u) lru_slots = 64u;
                if (pinned_slots == 0u) {
                    pinned_slots = (max_slots > lru_slots) ? (max_slots - lru_slots) : 0u;
                }
            }
            LingExpertStoreConfig ec{};
            ec.experts_bin_path = pdir + "/experts_kbfp4.bin";
            ec.num_chips = num_chips_;
            ec.num_moe_layers = num_moe_layers_;
            ec.experts_per_layer = LING_NUM_EXPERTS;
            ec.dram_pool_base = dram_cur;
            ec.pinned_slots = pinned_slots;
            ec.lru_slots = lru_slots;
            ec.prewarm_lru = prewarm_lru;
            if (!expert_store_.init(sess_, ec, moe_exp_tbl_addrs, err)) return false;
            max_batch_m_ = std::min<uint32_t>(
                LING_MAX_BATCH, std::max<uint32_t>(1u, expert_store_.stats().lru_capacity / LING_FW_TOP_K));
        } else {
            max_batch_m_ = LING_MAX_BATCH;
        }

        // 8. Boot persistent 5-RISC (+ ERISC1 on 4-chip silicon) overlay across all chips!
        std::vector<std::vector<uint32_t>> core_coords(num_chips_);
        std::vector<std::vector<uint8_t>> per_chip_cfgs(num_chips_);
        sess_.hold_all_brisc();
        for (size_t r = 0u; r < num_chips_; ++r) {
            const auto &g = sess_.grid(r);
            lead_[r] = g.coords[0];
            core_coords[r] = g.coords;
            per_chip_cfgs[r].resize(g.coords.size() * sizeof(LingDecodeConfig), 0u);
            const uint32_t y0 = g.rows.front();
            const uint32_t y1 = g.rows.back();
            for (size_t ti = 0u; ti < g.coords.size(); ++ti) {
                LingDecodeConfig c{};
                c.core_rank = uint32_t(ti);
                c.num_cores = uint32_t(g.coords.size());
                c.chip_rank = uint32_t(r);
                c.num_chips = num_chips_;
                c.my_coord = g.coords[ti];
                c.lead_coord = lead_[r];
                c.lead_noc1_coord = lead_[r];
                c.is_silicon = is_silicon_ ? 1u : 0u;
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    c.dram_noc0[ch] = TtQb2Session::dram_noc0_coord(ch, g.coords[ti] >> 6u);
                    c.dram_noc1[ch] = TtQb2Session::dram_noc1_coord(ch);
                }
                for (uint32_t l = 0u; l < 4u; ++l) c.eth_noc1[l] = g.eth_coords[l];
                c.num_rects = uint32_t(std::min<size_t>(g.col_runs.size(), 4u));
                for (uint32_t ri = 0u; ri < c.num_rects; ++ri) {
                    c.rects[ri][0] = g.col_runs[ri].first;
                    c.rects[ri][1] = y0;
                    c.rects[ri][2] = g.col_runs[ri].second;
                    c.rects[ri][3] = y1;
                }
                for (size_t cj = 0u; cj < g.coords.size() && cj < LING_FW_MAX_CORES; ++cj) c.all_coords[cj] = g.coords[cj];
                c.x_dram_addr = x_dram_addr_;
                c.scratch_dram_addr = scratch_dram_addr_;
                std::memcpy(per_chip_cfgs[r].data() + ti * sizeof(LingDecodeConfig), &c, sizeof(c));
            }
            sess_.load_l1_all_cores(r, LING_L1_NCRISC_ADDR, kWorkerLingNcriscBin, sizeof(kWorkerLingNcriscBin));
            sess_.load_l1_all_cores(r, LING_L1_TRISC0_ADDR, kWorkerLingTrisc0Bin, sizeof(kWorkerLingTrisc0Bin));
            sess_.load_l1_all_cores(r, LING_L1_TRISC1_ADDR, kWorkerLingTrisc1Bin, sizeof(kWorkerLingTrisc1Bin));
            sess_.load_l1_all_cores(r, LING_L1_TRISC2_ADDR, kWorkerLingTrisc2Bin, sizeof(kWorkerLingTrisc2Bin));
            sess_.multicast_l1(r, LING_L1_LAYER_DESC_ADDR, layer_descs_.data(),
                               layer_descs_.size() * sizeof(LingLayerDesc));
        }

        sess_.fast_boot_image(kBriscLingBin, sizeof(kBriscLingBin), LING_L1_STEP_MB_ADDR, 0x1800u,
                              LING_L1_CFG_ADDR, sizeof(LingDecodeConfig), core_coords, per_chip_cfgs,
                              LING_L1_STEP_MB_ADDR, sizeof(LingStepMailbox), 0u,
                              (is_silicon_ && num_chips_ == 4u) ? lead_ : nullptr, LING_L1_ETH_DONE_ADDR);

        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            bool all = true;
            for (size_t r = 0u; r < num_chips_; ++r) {
                if (sess_.read_l1_u32(r, lead_[r], LING_L1_STEP_MB_ADDR + uint32_t(offsetof(LingStepMailbox, ready_magic))) !=
                    LING_BOOT_READY_MAGIC) {
                    all = false;
                    break;
                }
            }
            if (all) break;
            if (!is_silicon_) sess_.sim_clock(4096u);
            else usleep(50);
            if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() > 30000) {
                if (err) *err = "Timeout waiting for LING_BOOT_READY_MAGIC";
                return false;
            }
        }
        booted_ = true;
        step_seq_ = 0u;
        reset();
        return true;
    } catch (const std::exception &ex) {
        if (err) *err = ex.what();
        return false;
    }
}

void LingEngine::reset() {
    std::vector<uint8_t> z_st(2u * 65536u, 0u);
    std::vector<uint8_t> z_cst(3u * 3u * LING_FW_KDA_PROJ_CHIP * 2u, 0u);
    std::vector<uint8_t> z_ring(2304u, 0u);
    for (uint32_t l : kda_layers_) {
        const auto &ld = layer_descs_[l];
        for (size_t r = 0u; r < num_chips_; ++r) {
            sess_.write_dram(r, 0u, ld.kda_conv_st_addr, z_cst.data(), z_cst.size());
            for (uint32_t ch = 0u; ch < 8u; ++ch) sess_.write_dram(r, ch, ld.kda_state_addr, z_st.data(), z_st.size());
        }
    }
    for (uint32_t l : csa_layers_) {
        const auto &ld = layer_descs_[l];
        for (size_t r = 0u; r < num_chips_; ++r) {
            sess_.write_dram(r, 0u, ld.csa_idx_ring_addr, z_ring.data(), z_ring.size());
        }
    }
    cur_pos_ = 0u;
    dspark_pos_ = 0u;
    taps_valid_ = false;
}

void LingEngine::run_layer_range(uint32_t l_beg, uint32_t l_end, uint32_t pos, uint32_t m_rows, bool save_rb) {
    if (l_beg >= l_end) return;
    const uint32_t range_flags = ((m_rows > 1u) ? m_rows : 0u) | (save_rb ? LING_MB_FLAG_SAVE_RB : 0u);
    const uint32_t exec_flags = (m_rows > 1u) ? m_rows : 0u;
    uint32_t cur = l_beg;
    while (cur < l_end) {
        run_op_all(LING_OP_FORWARD_RANGE, cur | (l_end << 8u), pos, range_flags);
        const uint32_t need_exp =
            sess_.read_l1_u32(0u, lead_[0], LING_L1_STEP_MB_ADDR + uint32_t(offsetof(LingStepMailbox, aux0)));
        if (need_exp == 0u) break;
        const uint32_t miss_l =
            sess_.read_l1_u32(0u, lead_[0], LING_L1_STEP_MB_ADDR + uint32_t(offsetof(LingStepMailbox, aux1)));
        if (m_rows <= 1u) {
            LingRouterResult rr{};
            sess_.read_l1(0u, lead_[0], LING_L1_SCALAR_ADDR, &rr, sizeof(rr));
            expert_store_.resolve_and_fetch(sess_, uint32_t(moe_idx_of_layer_[miss_l]), rr.picks, rr.num_active,
                                            rr.exp_slots);
            rr.miss_mask = 0u;
            for (size_t r = 0u; r < num_chips_; ++r) {
                sess_.write_l1(r, lead_[r], LING_L1_SCALAR_ADDR, &rr, sizeof(rr));
            }
        } else {
            LingBatchRouterResult br{};
            sess_.read_l1(0u, lead_[0], LING_L1_SCALAR_ADDR, &br, sizeof(br));
            expert_store_.resolve_and_fetch(sess_, uint32_t(moe_idx_of_layer_[miss_l]), br.unique_eids,
                                            br.num_unique, br.unique_slots);
            br.miss_mask64 = 0ULL;
            for (size_t r = 0u; r < num_chips_; ++r) {
                sess_.write_l1(r, lead_[r], LING_L1_SCALAR_ADDR, &br, sizeof(br));
            }
        }
        run_op_all(LING_OP_MOE_EXEC, miss_l, pos, exec_flags);
        cur = miss_l + 1u;
    }
}

int32_t LingEngine::forward_token_internal(int32_t token_id, uint32_t pos, float *out_logits, size_t logits_cap,
                                           bool capture_taps) {
    if (token_id < 0 || uint32_t(token_id) >= vocab_size_) {
        throw std::runtime_error("token_id out of range");
    }
    pread_exact(embed_fd_, uint64_t(token_id) * LING_FW_DIM * 2u, embed_row_buf_.data(), LING_FW_DIM * 2u);
    for (size_t r = 0u; r < num_chips_; ++r) {
        sess_.write_dram(r, 0u, x_dram_addr_, embed_row_buf_.data(), LING_FW_DIM * 2u);
    }

    if (capture_taps && has_dspark_) {
        uint32_t cur_l = 0u;
        for (int t = 0; t < 3; ++t) {
            const uint32_t tap_l = tap_layers_[t];
            if (tap_l >= cur_l && tap_l < num_layers_) {
                run_layer_range(cur_l, tap_l + 1u, pos, 1u, false);
                cur_l = tap_l + 1u;
            }
            sess_.read_dram(0u, 0u, x_dram_addr_, embed_row_buf_.data(), LING_FW_DIM * 2u);
            for (uint32_t i = 0u; i < LING_FW_DIM; ++i) tap_hidden_[t][i] = bf2f(embed_row_buf_[i]);
        }
        if (cur_l < num_layers_) run_layer_range(cur_l, num_layers_, pos, 1u, false);
        taps_valid_ = true;
        taps_pos_ = pos;
    } else {
        run_layer_range(0u, num_layers_, pos, 1u, false);
    }

    // Final RMSNorm + 1-launch 120-core Distributed Local-Argmax TP4 LM Head
    const uint32_t lm_flags = (out_logits && logits_cap > 0u) ? LING_MB_FLAG_NEED_LOGITS : 0u;
    run_op_all(LING_OP_FINAL_LM_HEAD, lm_head_desc_idx_, pos, lm_flags);
    int32_t best_tok = 0;
    float best_val = -1.0e30f;
    for (size_t r = 0u; r < num_chips_; ++r) {
        const uint32_t local_i =
            sess_.read_l1_u32(r, lead_[r], LING_L1_STEP_MB_ADDR + uint32_t(offsetof(LingStepMailbox, aux0)));
        const uint32_t vb =
            sess_.read_l1_u32(r, lead_[r], LING_L1_STEP_MB_ADDR + uint32_t(offsetof(LingStepMailbox, aux1)));
        float fv = -1.0e30f;
        std::memcpy(&fv, &vb, 4u);
        if (fv > best_val) {
            best_val = fv;
            best_tok = int32_t(r * vocab_chip_ + local_i);
        }
        if (out_logits && logits_cap > r * vocab_chip_) {
            const size_t n_copy = std::min<size_t>(vocab_chip_, logits_cap - r * vocab_chip_);
            sess_.read_dram(r, 0u, scratch_dram_addr_, out_logits + r * vocab_chip_, n_copy * 4u);
        }
    }
    cur_pos_ = pos + 1u;
    return best_tok;
}

void LingEngine::forward_batch_internal(const int32_t *token_ids, uint32_t m_rows, uint32_t start_pos, bool save_rb,
                                        bool capture_all_taps, int32_t *out_next_tokens, float *out_last_logits,
                                        size_t logits_cap) {
    if (m_rows == 0u || m_rows > LING_MAX_BATCH) {
        throw std::runtime_error("forward_batch_internal: invalid m_rows");
    }
    if (m_rows == 1u) {
        const int32_t tok = forward_token_internal(token_ids[0], start_pos, out_last_logits, logits_cap,
                                                   capture_all_taps && has_dspark_);
        if (out_next_tokens) out_next_tokens[0] = tok;
        if (capture_all_taps && has_dspark_) {
            for (int t = 0; t < 3; ++t) tap_batch_[0][t] = tap_hidden_[t];
        }
        return;
    }

    constexpr uint32_t D = LING_FW_DIM;
    std::vector<uint16_t> batch_x(size_t(m_rows) * D);
    for (uint32_t m = 0u; m < m_rows; ++m) {
        const int32_t tid = token_ids[m];
        if (tid < 0 || uint32_t(tid) >= vocab_size_) throw std::runtime_error("token_id out of range");
        pread_exact(embed_fd_, uint64_t(tid) * D * 2u, batch_x.data() + size_t(m) * D, D * 2u);
    }
    for (size_t r = 0u; r < num_chips_; ++r) {
        sess_.write_dram(r, 0u, x_dram_addr_, batch_x.data(), batch_x.size() * 2u);
    }

    if (capture_all_taps && has_dspark_) {
        uint32_t cur_l = 0u;
        for (int t = 0; t < 3; ++t) {
            const uint32_t tap_l = tap_layers_[t];
            if (tap_l >= cur_l && tap_l < num_layers_) {
                run_layer_range(cur_l, tap_l + 1u, start_pos, m_rows, save_rb);
                cur_l = tap_l + 1u;
            }
            sess_.read_dram(0u, 0u, x_dram_addr_, batch_x.data(), batch_x.size() * 2u);
            for (uint32_t m = 0u; m < m_rows; ++m) {
                for (uint32_t i = 0u; i < D; ++i) tap_batch_[m][t][i] = bf2f(batch_x[size_t(m) * D + i]);
            }
        }
        if (cur_l < num_layers_) run_layer_range(cur_l, num_layers_, start_pos, m_rows, save_rb);
        for (int t = 0; t < 3; ++t) tap_hidden_[t] = tap_batch_[m_rows - 1u][t];
        taps_valid_ = true;
        taps_pos_ = start_pos + m_rows - 1u;
    } else {
        run_layer_range(0u, num_layers_, start_pos, m_rows, save_rb);
    }

    const uint32_t lm_flags = m_rows | ((out_last_logits && logits_cap > 0u) ? LING_MB_FLAG_NEED_LOGITS : 0u);
    run_op_all(LING_OP_FINAL_LM_HEAD, lm_head_desc_idx_, start_pos, lm_flags);
    int32_t best_tok[LING_MAX_BATCH]{};
    float best_val[LING_MAX_BATCH];
    for (uint32_t m = 0u; m < m_rows; ++m) best_val[m] = -1.0e30f;

    for (size_t r = 0u; r < num_chips_; ++r) {
        LingLmHeadBatchArgmax am{};
        sess_.read_l1(r, lead_[r], LING_L1_SCALAR_ADDR, &am, sizeof(am));
        for (uint32_t m = 0u; m < m_rows; ++m) {
            float fv = -1.0e30f;
            std::memcpy(&fv, &am.best_v_bits[m], 4u);
            if (fv > best_val[m]) {
                best_val[m] = fv;
                best_tok[m] = int32_t(r * vocab_chip_ + am.best_i[m]);
            }
        }
        if (out_last_logits && logits_cap > r * vocab_chip_) {
            const size_t n_copy = std::min<size_t>(vocab_chip_, logits_cap - r * vocab_chip_);
            const uint32_t last_off = (m_rows - 1u) * vocab_chip_ * 4u;
            sess_.read_dram(r, 0u, scratch_dram_addr_ + last_off, out_last_logits + r * vocab_chip_, n_copy * 4u);
        }
    }
    if (out_next_tokens) {
        for (uint32_t m = 0u; m < m_rows; ++m) out_next_tokens[m] = best_tok[m];
    }
    cur_pos_ = start_pos + m_rows;
}

int32_t LingEngine::decode_step(int32_t token_id, uint32_t pos, float *out_logits, size_t logits_cap) {
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t tok = forward_token_internal(token_id, pos, out_logits, logits_cap, has_dspark_);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (sec > 0.0) last_decode_tps_ = 1.0 / sec;
    return tok;
}

int32_t LingEngine::forward_prefill_superchunk(const int32_t *token_ids, uint32_t s_rows, uint32_t start_pos,
                                               bool is_final_superchunk, float *out_last_logits, size_t logits_cap) {
    if (s_rows == 0u || s_rows > LING_PREFILL_SUPER_M) {
        throw std::runtime_error("forward_prefill_superchunk: invalid s_rows");
    }
    constexpr uint32_t D = LING_FW_DIM;
    std::vector<uint16_t> super_x(size_t(s_rows) * D);
    for (uint32_t m = 0u; m < s_rows; ++m) {
        const int32_t tid = token_ids[m];
        if (tid < 0 || uint32_t(tid) >= vocab_size_) throw std::runtime_error("token_id out of range");
        pread_exact(embed_fd_, uint64_t(tid) * D * 2u, super_x.data() + size_t(m) * D, D * 2u);
    }
    for (size_t r = 0u; r < num_chips_; ++r) {
        sess_.write_dram(r, 0u, x_dram_addr_, super_x.data(), super_x.size() * 2u);
    }

    uint32_t c0[LING_PREFILL_SUPER_M]{};
    uint32_t sub[LING_PREFILL_SUPER_M]{};
    uint32_t k_chunks = 0u;
    for (uint32_t off = 0u; off < s_rows;) {
        const uint32_t take = std::min<uint32_t>(max_batch_m_, s_rows - off);
        c0[k_chunks] = off;
        sub[k_chunks] = take;
        ++k_chunks;
        off += take;
    }

    for (uint32_t l = 0u; l < num_layers_; ++l) {
        const uint32_t attn_op = is_csa_[l] ? LING_OP_CSA_LAYER : LING_OP_KDA_LAYER;
        for (uint32_t k = 0u; k < k_chunks; ++k) {
            run_op_all(attn_op, l, start_pos + c0[k], sub[k] | LING_MB_MAKE_X_OFF(c0[k]));
        }
        if (!is_moe_[l]) {
            for (uint32_t k = 0u; k < k_chunks; ++k) {
                run_op_all(LING_OP_DENSE_FFN, l, start_pos + c0[k], sub[k] | LING_MB_MAKE_X_OFF(c0[k]));
            }
        } else {
            uint32_t miss_k[LING_PREFILL_SUPER_M]{};
            LingRouterResult miss_rr[LING_PREFILL_SUPER_M]{};
            LingBatchRouterResult miss_br[LING_PREFILL_SUPER_M]{};
            uint32_t n_miss_chunks = 0u;
            uint16_t super_eids[LING_PREFILL_SUPER_M * LING_FW_TOP_K]{};
            uint32_t n_super = 0u;
            uint8_t seen_eid[LING_FW_NUM_EXPERTS]{};

            for (uint32_t k = 0u; k < k_chunks; ++k) {
                run_op_all(LING_OP_MOE_LAYER, l, start_pos + c0[k], sub[k] | LING_MB_MAKE_X_OFF(c0[k]));
                const uint32_t need_exp = sess_.read_l1_u32(
                    0u, lead_[0], LING_L1_STEP_MB_ADDR + uint32_t(offsetof(LingStepMailbox, aux0)));
                if (need_exp != 0u) {
                    const uint32_t mi = n_miss_chunks++;
                    miss_k[mi] = k;
                    if (sub[k] == 1u) {
                        sess_.read_l1(0u, lead_[0], LING_L1_SCALAR_ADDR, &miss_rr[mi], sizeof(LingRouterResult));
                        for (uint32_t j = 0u; j < miss_rr[mi].num_active; ++j) {
                            const uint16_t eid = miss_rr[mi].picks[j];
                            if (!seen_eid[eid]) {
                                seen_eid[eid] = 1u;
                                super_eids[n_super++] = eid;
                            }
                        }
                    } else {
                        sess_.read_l1(0u, lead_[0], LING_L1_SCALAR_ADDR, &miss_br[mi], sizeof(LingBatchRouterResult));
                        for (uint32_t u = 0u; u < miss_br[mi].num_unique; ++u) {
                            const uint16_t eid = miss_br[mi].unique_eids[u];
                            if (!seen_eid[eid]) {
                                seen_eid[eid] = 1u;
                                super_eids[n_super++] = eid;
                            }
                        }
                    }
                }
            }
            if (n_miss_chunks > 0u) {
                uint32_t super_slots[LING_PREFILL_SUPER_M * LING_FW_TOP_K]{};
                expert_store_.resolve_and_fetch(sess_, uint32_t(moe_idx_of_layer_[l]), super_eids, n_super, super_slots);
                uint32_t slot_by_eid[LING_FW_NUM_EXPERTS]{};
                for (uint32_t u = 0u; u < n_super; ++u) slot_by_eid[super_eids[u]] = super_slots[u];
                const uint32_t reload_fl = (k_chunks > 1u) ? LING_MB_FLAG_RELOAD_X : 0u;
                for (uint32_t mi = 0u; mi < n_miss_chunks; ++mi) {
                    const uint32_t k = miss_k[mi];
                    if (sub[k] == 1u) {
                        for (uint32_t j = 0u; j < miss_rr[mi].num_active; ++j) {
                            miss_rr[mi].exp_slots[j] = slot_by_eid[miss_rr[mi].picks[j]];
                        }
                        miss_rr[mi].miss_mask = 0u;
                        for (size_t r = 0u; r < num_chips_; ++r) {
                            sess_.write_l1(r, lead_[r], LING_L1_SCALAR_ADDR, &miss_rr[mi], sizeof(LingRouterResult));
                        }
                    } else {
                        for (uint32_t u = 0u; u < miss_br[mi].num_unique; ++u) {
                            miss_br[mi].unique_slots[u] = slot_by_eid[miss_br[mi].unique_eids[u]];
                        }
                        miss_br[mi].miss_mask64 = 0ULL;
                        for (size_t r = 0u; r < num_chips_; ++r) {
                            sess_.write_l1(r, lead_[r], LING_L1_SCALAR_ADDR, &miss_br[mi], sizeof(LingBatchRouterResult));
                        }
                    }
                    run_op_all(LING_OP_MOE_EXEC, l, start_pos + c0[k],
                               sub[k] | reload_fl | LING_MB_MAKE_X_OFF(c0[k]));
                }
            }
        }
        if (has_dspark_) {
            for (int t = 0; t < 3; ++t) {
                if (l == tap_layers_[t]) {
                    sess_.read_dram(0u, 0u, x_dram_addr_, super_x.data(), super_x.size() * 2u);
                    for (uint32_t m = 0u; m < s_rows; ++m) {
                        for (uint32_t d = 0u; d < D; ++d) tap_super_[m][t][d] = bf2f(super_x[size_t(m) * D + d]);
                    }
                }
            }
        }
    }

    if (has_dspark_) {
        for (int t = 0; t < 3; ++t) tap_hidden_[t] = tap_super_[s_rows - 1u][t];
        taps_valid_ = true;
        taps_pos_ = start_pos + s_rows - 1u;
    }

    int32_t best_tok = -1;
    if (is_final_superchunk) {
        const uint32_t last_row = s_rows - 1u;
        const uint32_t lm_flags =
            1u | LING_MB_MAKE_X_OFF(last_row) | ((out_last_logits && logits_cap > 0u) ? LING_MB_FLAG_NEED_LOGITS : 0u);
        run_op_all(LING_OP_FINAL_LM_HEAD, lm_head_desc_idx_, start_pos + last_row, lm_flags);
        float best_val = -1.0e30f;
        best_tok = 0;
        for (size_t r = 0u; r < num_chips_; ++r) {
            const uint32_t local_i =
                sess_.read_l1_u32(r, lead_[r], LING_L1_STEP_MB_ADDR + uint32_t(offsetof(LingStepMailbox, aux0)));
            const uint32_t vb =
                sess_.read_l1_u32(r, lead_[r], LING_L1_STEP_MB_ADDR + uint32_t(offsetof(LingStepMailbox, aux1)));
            float fv = -1.0e30f;
            std::memcpy(&fv, &vb, 4u);
            if (fv > best_val) {
                best_val = fv;
                best_tok = int32_t(r * vocab_chip_ + local_i);
            }
            if (out_last_logits && logits_cap > r * vocab_chip_) {
                const size_t n_copy = std::min<size_t>(vocab_chip_, logits_cap - r * vocab_chip_);
                sess_.read_dram(r, 0u, scratch_dram_addr_, out_last_logits + r * vocab_chip_, n_copy * 4u);
            }
        }
    }
    cur_pos_ = start_pos + s_rows;
    return best_tok;
}

int32_t LingEngine::prefill(const int32_t *token_ids, size_t num_tokens, float *out_logits, size_t logits_cap,
                            uint32_t start_pos) {
    if (!token_ids || num_tokens == 0u) return -1;
    const auto t0 = std::chrono::steady_clock::now();
    int32_t last_tok = -1;

    // Maintain exact DSpark 3-layer MLA KV continuity across multi-token super-chunks & prefix-cache boundaries
    bool has_carry = has_dspark_ && (start_pos > 0u) && taps_valid_ && (taps_pos_ + 1u == start_pos) &&
                     (dspark_pos_ == taps_pos_);
    uint32_t carry_pos = has_carry ? taps_pos_ : 0u;
    std::vector<float> carry_tap[3];
    if (has_carry) {
        for (int t = 0; t < 3; ++t) carry_tap[t] = tap_hidden_[t];
    }

    const uint32_t super_m_cap = std::min<uint32_t>(
        LING_PREFILL_SUPER_M,
        (num_moe_layers_ > 0u)
            ? std::max<uint32_t>(max_batch_m_, expert_store_.stats().lru_capacity / LING_FW_TOP_K)
            : LING_PREFILL_SUPER_M);

    size_t i = 0u;
    while (i < num_tokens) {
        const uint32_t s_rows = uint32_t(std::min<size_t>(super_m_cap, num_tokens - i));
        const bool is_last = (i + s_rows == num_tokens);
        const int32_t tok = forward_prefill_superchunk(
            token_ids + i, s_rows, start_pos + uint32_t(i), is_last,
            is_last ? out_logits : nullptr, is_last ? logits_cap : 0u);
        if (is_last) last_tok = tok;

        if (has_dspark_) {
            std::vector<float> ds_taps[LING_PREFILL_SUPER_M + 1u][3];
            int32_t ds_next[LING_PREFILL_SUPER_M + 1u]{};
            uint32_t ds_total = 0u;
            const uint32_t ds_pos0 = has_carry ? carry_pos : (start_pos + uint32_t(i));
            if (has_carry) {
                for (int t = 0; t < 3; ++t) ds_taps[0][t] = std::move(carry_tap[t]);
                ds_next[0] = token_ids[i];
                ds_total = 1u;
                has_carry = false;
            }
            for (uint32_t m = 0u; m + 1u < s_rows; ++m) {
                for (int t = 0; t < 3; ++t) ds_taps[ds_total][t] = tap_super_[m][t];
                ds_next[ds_total] = token_ids[i + m + 1u];
                ++ds_total;
            }
            for (uint32_t off = 0u; off < ds_total;) {
                const uint32_t ds_sub = std::min<uint32_t>(LING_MAX_BATCH, ds_total - off);
                advance_dspark_batch(&ds_taps[off], ds_next + off, ds_sub, ds_pos0 + off, nullptr);
                off += ds_sub;
            }
            if (!is_last) {
                for (int t = 0; t < 3; ++t) carry_tap[t] = tap_super_[s_rows - 1u][t];
                carry_pos = start_pos + uint32_t(i + s_rows - 1u);
                has_carry = true;
            }
        }
        i += s_rows;
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (sec > 0.0) last_prefill_tps_ = double(num_tokens) / sec;
    return last_tok;
}

void LingEngine::capture_kda_rollback_state() {
    rollback_snap_.kda_states.resize(num_chips_ * num_kda_layers_);
    rollback_snap_.kda_conv_st.resize(num_chips_ * num_kda_layers_);
    for (size_t r = 0u; r < num_chips_; ++r) {
        for (uint32_t ki = 0u; ki < num_kda_layers_; ++ki) {
            const auto &ld = layer_descs_[kda_layers_[ki]];
            auto &st = rollback_snap_.kda_states[r * num_kda_layers_ + ki];
            st.resize(16u * 65536u);
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                sess_.read_dram(r, ch, ld.kda_state_addr, st.data() + ch * 2u * 65536u, 2u * 65536u);
            }
            auto &cst = rollback_snap_.kda_conv_st[r * num_kda_layers_ + ki];
            cst.resize(3u * 3u * LING_FW_KDA_PROJ_CHIP * 2u);
            sess_.read_dram(r, 0u, ld.kda_conv_st_addr, cst.data(), cst.size());
        }
    }
    rollback_snap_.csa_rings.resize(num_csa_layers_);
    for (uint32_t ci = 0u; ci < num_csa_layers_; ++ci) {
        rollback_snap_.csa_rings[ci].resize(2304u);
        sess_.read_dram(0u, 0u, layer_descs_[csa_layers_[ci]].csa_idx_ring_addr,
                        rollback_snap_.csa_rings[ci].data(), 2304u);
    }
}

void LingEngine::restore_kda_rollback_state() {
    for (size_t r = 0u; r < num_chips_; ++r) {
        for (uint32_t ki = 0u; ki < num_kda_layers_; ++ki) {
            const auto &ld = layer_descs_[kda_layers_[ki]];
            const auto &st = rollback_snap_.kda_states[r * num_kda_layers_ + ki];
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                sess_.write_dram(r, ch, ld.kda_state_addr, st.data() + ch * 2u * 65536u, 2u * 65536u);
            }
            const auto &cst = rollback_snap_.kda_conv_st[r * num_kda_layers_ + ki];
            sess_.write_dram(r, 0u, ld.kda_conv_st_addr, cst.data(), cst.size());
        }
    }
    for (uint32_t ci = 0u; ci < num_csa_layers_; ++ci) {
        for (size_t r = 0u; r < num_chips_; ++r) {
            sess_.write_dram(r, 0u, layer_descs_[csa_layers_[ci]].csa_idx_ring_addr,
                             rollback_snap_.csa_rings[ci].data(), 2304u);
        }
    }
}

void LingEngine::start_dspark_pool() {
    shutdown_dspark_pool();
    const uint32_t n_thr = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
    if (n_thr <= 1u) return;
    ds_stop_ = false;
    ds_gen_ = 0u;
    ds_done_ = 0u;
    ds_workers_.reserve(n_thr);
    for (uint32_t tid = 0u; tid < n_thr; ++tid) {
        ds_workers_.emplace_back([this, tid, n_thr]() {
            constexpr uint32_t D = LING_FW_DIM;
            constexpr uint32_t K = 3u * D;
            constexpr uint32_t MR = LING_DSPARK_MARKOV_RANK;
            uint64_t seen_gen = 0u;
            for (;;) {
                DsPoolOp op = DsPoolOp::None;
                const float *in_p = nullptr;
                float *out_p = nullptr;
                uint32_t m_rows = 0u;
                {
                    std::unique_lock<std::mutex> lk(ds_mu_);
                    ds_cv_.wait(lk, [&]() { return ds_stop_ || ds_gen_ != seen_gen; });
                    if (ds_stop_) return;
                    seen_gen = ds_gen_;
                    op = ds_op_;
                    in_p = ds_in_;
                    out_p = ds_out_;
                    m_rows = ds_m_rows_;
                }
                if (op == DsPoolOp::TargetProj) {
                    const uint32_t r_beg = (D * tid) / n_thr;
                    const uint32_t r_end = (D * (tid + 1u)) / n_thr;
                    for (uint32_t r = r_beg; r < r_end; ++r) {
                        const uint16_t *wr = dspark_target_proj_.data() + size_t(r) * K;
#if defined(__AVX2__) && defined(__FMA__)
                        __m256 acc[LING_MAX_BATCH];
                        for (uint32_t m = 0u; m < m_rows; ++m) acc[m] = _mm256_setzero_ps();
                        for (uint32_t c = 0u; c < K; c += 8u) {
                            const __m256 wf = bf16x8_to_f32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wr + c)));
                            for (uint32_t m = 0u; m < m_rows; ++m) {
                                const __m256 xv = _mm256_loadu_ps(in_p + size_t(m) * K + c);
                                acc[m] = _mm256_fmadd_ps(wf, xv, acc[m]);
                            }
                        }
                        for (uint32_t m = 0u; m < m_rows; ++m) {
                            out_p[size_t(m) * D + r] = hsum256_ps(acc[m]);
                        }
#else
                        float acc[LING_MAX_BATCH]{};
                        for (uint32_t c = 0u; c < K; ++c) {
                            const float wf = bf2f(wr[c]);
                            for (uint32_t m = 0u; m < m_rows; ++m) acc[m] += wf * in_p[size_t(m) * K + c];
                        }
                        for (uint32_t m = 0u; m < m_rows; ++m) out_p[size_t(m) * D + r] = acc[m];
#endif
                    }
                } else if (op == DsPoolOp::MarkovArgmax) {
                    const uint32_t v_beg = (vocab_size_ * tid) / n_thr;
                    const uint32_t v_end = (vocab_size_ * (tid + 1u)) / n_thr;
                    float best_s = -1.0e30f;
                    int32_t best_v = int32_t(v_beg);
                    for (uint32_t v = v_beg; v < v_end; ++v) {
                        const uint16_t *m2 = dspark_markov_w2_.data() + size_t(v) * MR;
#if defined(__AVX2__) && defined(__FMA__)
                        __m256 s0 = _mm256_setzero_ps();
                        __m256 s1 = _mm256_setzero_ps();
                        __m256 s2 = _mm256_setzero_ps();
                        __m256 s3 = _mm256_setzero_ps();
                        for (uint32_t j = 0u; j < MR; j += 32u) {
                            const __m256 w0 = bf16x8_to_f32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(m2 + j)));
                            const __m256 w1 = bf16x8_to_f32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(m2 + j + 8u)));
                            const __m256 w2 = bf16x8_to_f32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(m2 + j + 16u)));
                            const __m256 w3 = bf16x8_to_f32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(m2 + j + 24u)));
                            s0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(in_p + j), s0);
                            s1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(in_p + j + 8u), s1);
                            s2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(in_p + j + 16u), s2);
                            s3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(in_p + j + 24u), s3);
                        }
                        const float s = hsum256_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
#else
                        float s = 0.0f;
                        for (uint32_t j = 0u; j < MR; ++j) s += in_p[j] * bf2f(m2[j]);
#endif
                        if (s > best_s) {
                            best_s = s;
                            best_v = int32_t(v);
                        }
                    }
                    ds_best_s_[tid] = (v_beg < v_end) ? best_s : -1.0e30f;
                    ds_best_v_[tid] = (v_beg < v_end) ? best_v : 0;
                }
                {
                    std::lock_guard<std::mutex> lk(ds_mu_);
                    ++ds_done_;
                    if (ds_done_ == ds_workers_.size()) ds_done_cv_.notify_one();
                }
            }
        });
    }
}

void LingEngine::shutdown_dspark_pool() {
    if (!ds_workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(ds_mu_);
            ds_stop_ = true;
        }
        ds_cv_.notify_all();
        for (auto &t : ds_workers_) {
            if (t.joinable()) t.join();
        }
        ds_workers_.clear();
    }
    ds_stop_ = false;
}

void LingEngine::dspark_target_proj_batch(const float *cats_flat, uint32_t m_rows, float *out_fused_flat) {
    constexpr uint32_t D = LING_FW_DIM;
    constexpr uint32_t K = 3u * D;
    if (ds_workers_.empty()) {
        for (uint32_t r = 0u; r < D; ++r) {
            const uint16_t *wr = dspark_target_proj_.data() + size_t(r) * K;
            float acc[LING_MAX_BATCH]{};
            for (uint32_t c = 0u; c < K; ++c) {
                const float wf = bf2f(wr[c]);
                for (uint32_t m = 0u; m < m_rows; ++m) acc[m] += wf * cats_flat[size_t(m) * K + c];
            }
            for (uint32_t m = 0u; m < m_rows; ++m) out_fused_flat[size_t(m) * D + r] = acc[m];
        }
        return;
    }
    {
        std::lock_guard<std::mutex> lk(ds_mu_);
        ds_op_ = DsPoolOp::TargetProj;
        ds_in_ = cats_flat;
        ds_out_ = out_fused_flat;
        ds_m_rows_ = m_rows;
        ds_done_ = 0u;
        ++ds_gen_;
    }
    ds_cv_.notify_all();
    {
        std::unique_lock<std::mutex> lk(ds_mu_);
        ds_done_cv_.wait(lk, [&]() { return ds_done_ == ds_workers_.size(); });
    }
}

int32_t LingEngine::dspark_markov_argmax(const float *m1f) {
    constexpr uint32_t MR = LING_DSPARK_MARKOV_RANK;
    if (ds_workers_.empty()) {
        int32_t best_v = 0;
        float best_s = -1.0e30f;
        for (uint32_t v = 0u; v < vocab_size_; ++v) {
            const uint16_t *m2 = dspark_markov_w2_.data() + size_t(v) * MR;
            float s = 0.0f;
            for (uint32_t j = 0u; j < MR; ++j) s += m1f[j] * bf2f(m2[j]);
            if (s > best_s) {
                best_s = s;
                best_v = int32_t(v);
            }
        }
        return best_v;
    }
    {
        std::lock_guard<std::mutex> lk(ds_mu_);
        ds_op_ = DsPoolOp::MarkovArgmax;
        ds_in_ = m1f;
        ds_out_ = nullptr;
        ds_m_rows_ = 1u;
        ds_done_ = 0u;
        ++ds_gen_;
    }
    ds_cv_.notify_all();
    {
        std::unique_lock<std::mutex> lk(ds_mu_);
        ds_done_cv_.wait(lk, [&]() { return ds_done_ == ds_workers_.size(); });
    }
    float best_s = -1.0e30f;
    int32_t best_v = 0;
    for (size_t tid = 0u; tid < ds_workers_.size(); ++tid) {
        if (ds_best_s_[tid] > best_s) {
            best_s = ds_best_s_[tid];
            best_v = ds_best_v_[tid];
        }
    }
    return best_v;
}

void LingEngine::advance_dspark_batch(const std::vector<float> (*taps)[3], const int32_t *committed_next_toks,
                                      uint32_t m_rows, uint32_t start_pos, std::vector<uint16_t> *out_last_ds_x) {
    if (!has_dspark_ || m_rows == 0u || m_rows > LING_MAX_BATCH) return;
    constexpr uint32_t D = LING_FW_DIM;
    constexpr uint32_t K = 3u * D;

    // 1. Fuse all m_rows target tap states [55, 63, 71] via 8-thread AVX2+FMA target_proj [4096, 12288]
    std::vector<float> cats(size_t(m_rows) * K);
    for (uint32_t m = 0u; m < m_rows; ++m) {
        for (int t = 0; t < 3; ++t) {
            std::memcpy(cats.data() + size_t(m) * K + size_t(t) * D, taps[m][t].data(), D * 4u);
        }
    }
    std::vector<float> fused(size_t(m_rows) * D, 0.0f);
    dspark_target_proj_batch(cats.data(), m_rows, fused.data());

    std::vector<uint16_t> ds_x(size_t(m_rows) * D);
    for (uint32_t m = 0u; m < m_rows; ++m) {
        const float *fm = fused.data() + size_t(m) * D;
        double sq = 0.0;
        for (uint32_t i = 0u; i < D; ++i) sq += double(fm[i]) * double(fm[i]);
        const float inv = float(1.0 / std::sqrt(sq / double(D) + 1e-6));
        pread_exact(embed_fd_, uint64_t(committed_next_toks[m]) * D * 2u, embed_row_buf_.data(), D * 2u);
        uint16_t *dst = ds_x.data() + size_t(m) * D;
        for (uint32_t i = 0u; i < D; ++i) {
            dst[i] = f2bf(fm[i] * inv * dspark_target_norm_[i] + bf2f(embed_row_buf_[i]));
        }
    }

    // 2. Run all 3 DSpark MLA + 128E top-4 layers in ONE on-device LING_OP_FORWARD_RANGE call (100% GDDR6-pinned!)
    for (size_t r = 0u; r < num_chips_; ++r) {
        sess_.write_dram(r, 0u, x_dram_addr_, ds_x.data(), ds_x.size() * 2u);
    }
    const uint32_t fl = (m_rows > 1u) ? m_rows : 0u;
    run_op_all(LING_OP_FORWARD_RANGE, dspark_desc_base_ | ((dspark_desc_base_ + dspark_num_layers_) << 8u), start_pos,
               fl);
    dspark_pos_ = start_pos + m_rows;

    if (out_last_ds_x) {
        out_last_ds_x->resize(D);
        sess_.read_dram(0u, 0u, x_dram_addr_ + (m_rows - 1u) * D * 2u, out_last_ds_x->data(), D * 2u);
    }
}

void LingEngine::advance_dspark_state(int32_t committed_next_tok, uint32_t pos, std::vector<uint16_t> *out_ds_x) {
    if (!has_dspark_ || !taps_valid_) return;
    advance_dspark_batch(&tap_hidden_, &committed_next_tok, 1u, pos, out_ds_x);
}

void LingEngine::run_dspark_draft_block(int32_t seed_token, uint32_t pos, float conf_thresh,
                                        std::vector<int32_t> &drafts_out) {
    drafts_out.clear();
    if (!has_dspark_ || !taps_valid_) return;
    constexpr uint32_t D = LING_FW_DIM;
    constexpr uint32_t MR = LING_DSPARK_MARKOV_RANK; // 256

    std::vector<uint16_t> ds_x;
    advance_dspark_state(seed_token, pos, &ds_x);

    // 3. Apply dspark.final_layernorm -> Markov + confidence head!
    std::vector<float> h(D);
    double hsq = 0.0;
    for (uint32_t i = 0u; i < D; ++i) { h[i] = bf2f(ds_x[i]); hsq += double(h[i]) * double(h[i]); }
    const float hinv = float(1.0 / std::sqrt(hsq / double(D) + 1e-6));
    for (uint32_t i = 0u; i < D; ++i) h[i] = h[i] * hinv * dspark_final_norm_[i];

    // Confidence gate + Markov rank-256 chain up to LING_DSPARK_BLOCK_SIZE (5) draft tokens
    int32_t prev_tok = seed_token;
    for (uint32_t k = 0u; k < LING_DSPARK_BLOCK_SIZE; ++k) {
        const uint16_t *m1 = dspark_markov_w1_.data() + size_t(prev_tok) * MR;
        // Confidence score = sigmoid(conf_w[0..4095].h + conf_w[4096..4351].m1 + conf_b)
        float clogit = dspark_conf_b_;
        for (uint32_t i = 0u; i < D && i < dspark_conf_w_.size(); ++i) clogit += dspark_conf_w_[i] * h[i];
        for (uint32_t j = 0u; j < MR && (D + j) < dspark_conf_w_.size(); ++j) clogit += dspark_conf_w_[D + j] * bf2f(m1[j]);
        const float conf = 1.0f / (1.0f + std::exp(-clogit));
        if (k > 0u && conf < conf_thresh) break;

        // Top-1 next draft token via 8-thread AVX2+FMA Markov rank-256 transition score: argmax_v dot(m1[prev], m2[v])
        float m1f[MR];
        for (uint32_t j = 0u; j < MR; ++j) m1f[j] = bf2f(m1[j]);
        const int32_t best_v = dspark_markov_argmax(m1f);
        drafts_out.push_back(best_v);
        prev_tok = best_v;
    }
}

bool LingEngine::spec_step(int32_t last_token_id, uint32_t pos, float conf_thresh, int32_t *out_tokens,
                           size_t max_out_tokens, size_t *out_num_accepted) {
    if (!out_tokens || max_out_tokens == 0u || !out_num_accepted) return false;
    const auto t0 = std::chrono::steady_clock::now();
    size_t accepted = 0u;

    auto run_parallel_verify = [&](int32_t seed_tok, uint32_t verify_pos, uint32_t draft_pos, size_t max_out_rem) {
        std::vector<int32_t> drafts;
        run_dspark_draft_block(seed_tok, draft_pos, conf_thresh, drafts);
        const size_t max_k = (max_batch_m_ > 1u) ? size_t(max_batch_m_ - 1u) : 0u;
        const size_t k_use = std::min({drafts.size(), max_out_rem - 1u, max_k});
        const uint32_t m_rows = uint32_t(1u + k_use);

        int32_t in_toks[LING_MAX_BATCH]{};
        int32_t y_toks[LING_MAX_BATCH]{};
        in_toks[0] = seed_tok;
        for (size_t j = 0u; j < k_use; ++j) in_toks[1u + j] = drafts[j];

        forward_batch_internal(in_toks, m_rows, verify_pos, /*save_rb=*/m_rows > 1u, /*capture_all_taps=*/true, y_toks);

        size_t local_acc = 1u;
        out_tokens[accepted++] = y_toks[0];
        for (size_t j = 0u; j < k_use; ++j) {
            if (y_toks[j] == drafts[j]) {
                out_tokens[accepted++] = y_toks[j + 1u];
                ++local_acc;
            } else {
                break;
            }
        }
        if (local_acc < m_rows) {
            // Sub-millisecond on-device GDDR6 rollback across all KDA & CSA layers!
            run_op_all(LING_OP_RESTORE_RB, num_layers_, uint32_t(local_acc - 1u));
        }
        // Keep DSpark 3-layer MLA KV cache 100% contiguous across intermediate accepted positions (1 batched pass!)
        if (local_acc > 1u) {
            advance_dspark_batch(tap_batch_, y_toks, uint32_t(local_acc - 1u), verify_pos, nullptr);
        }
        for (int t = 0; t < 3; ++t) tap_hidden_[t] = tap_batch_[local_acc - 1u][t];
        taps_valid_ = true;
        taps_pos_ = verify_pos + uint32_t(local_acc - 1u);
        cur_pos_ = verify_pos + uint32_t(local_acc);
    };

    if (has_dspark_ && max_out_tokens > 1u && taps_valid_ && taps_pos_ + 1u == pos && max_batch_m_ >= 2u) {
        // Steady-state single-pass parallel M<=6 verification (1 target pass for up to 6 tokens!)
        run_parallel_verify(last_token_id, pos, pos - 1u, max_out_tokens);
    } else {
        // Bootstrap path (e.g. pos==0 or immediately after kv_load_slot)
        const int32_t tok0 = forward_token_internal(last_token_id, pos, nullptr, 0u, has_dspark_);
        out_tokens[accepted++] = tok0;
        if (has_dspark_ && max_out_tokens > 1u && max_batch_m_ >= 2u) {
            run_parallel_verify(tok0, pos + 1u, pos, max_out_tokens - 1u);
        }
    }

    *out_num_accepted = accepted;
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (sec > 0.0) last_decode_tps_ = double(accepted) / sec;
    return true;
}

int LingEngine::kv_save_slot(int slot_id, const int32_t *tokens, int n_tokens) {
    if (slot_id < 0 || size_t(slot_id) >= kv_slots_.size() || n_tokens < 0 || (n_tokens > 0 && !tokens)) return -1;
    auto &sl = kv_slots_[size_t(slot_id)];
    sl.valid = true;
    sl.tokens.assign(tokens, tokens + n_tokens);
    sl.next_pos = uint32_t(n_tokens);

    // Save KDA FP32 states + rolling conv states per chip
    sl.kda_states.resize(num_chips_ * num_kda_layers_);
    sl.kda_conv_st.resize(num_chips_ * num_kda_layers_);
    for (size_t r = 0u; r < num_chips_; ++r) {
        for (uint32_t ki = 0u; ki < num_kda_layers_; ++ki) {
            const auto &ld = layer_descs_[kda_layers_[ki]];
            auto &st = sl.kda_states[r * num_kda_layers_ + ki];
            st.resize(16u * 65536u);
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                sess_.read_dram(r, ch, ld.kda_state_addr, st.data() + ch * 2u * 65536u, 2u * 65536u);
            }
            auto &cst = sl.kda_conv_st[r * num_kda_layers_ + ki];
            cst.resize(3u * 3u * LING_FW_KDA_PROJ_CHIP * 2u);
            sess_.read_dram(r, 0u, ld.kda_conv_st_addr, cst.data(), cst.size());
        }
    }

    // Save active CSA KV cache [0..n_tokens) + indexer blocks [0..n_tokens/4) + idx_ring (replicated -> read chip 0)
    const uint32_t n_toks = uint32_t(n_tokens);
    const uint32_t n_blks = n_toks >> 2u;
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        sl.csa_kv_ch[ch].resize(num_csa_layers_);
        sl.csa_blk_ch[ch].resize(num_csa_layers_);
    }
    sl.csa_rings.resize(num_csa_layers_);
    for (uint32_t ci = 0u; ci < num_csa_layers_; ++ci) {
        const auto &ld = layer_descs_[csa_layers_[ci]];
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            const uint32_t cnt_kv = (n_toks > ch) ? ((n_toks - 1u - ch) / 8u + 1u) : 0u;
            sl.csa_kv_ch[ch][ci].resize(size_t(cnt_kv) * LING_FW_CSA_KV_DIM * 2u);
            if (cnt_kv > 0u) sess_.read_dram(0u, ch, ld.csa_kv_cache_addr, sl.csa_kv_ch[ch][ci].data(), sl.csa_kv_ch[ch][ci].size());
            const uint32_t cnt_blk = (n_blks > ch) ? ((n_blks - 1u - ch) / 8u + 1u) : 0u;
            sl.csa_blk_ch[ch][ci].resize(size_t(cnt_blk) * LING_FW_IDX_DIM * 2u);
            if (cnt_blk > 0u) sess_.read_dram(0u, ch, ld.csa_idx_blk_addr, sl.csa_blk_ch[ch][ci].data(), sl.csa_blk_ch[ch][ci].size());
        }
        sl.csa_rings[ci].resize(2304u);
        sess_.read_dram(0u, 0u, ld.csa_idx_ring_addr, sl.csa_rings[ci].data(), 2304u);
    }

    // Save DSpark KV cache & tap hidden states when enabled
    sl.dspark_pos = has_dspark_ ? dspark_pos_ : 0u;
    sl.taps_valid = has_dspark_ && taps_valid_;
    sl.taps_pos = sl.taps_valid ? taps_pos_ : 0u;
    if (sl.taps_valid) {
        for (int t = 0; t < 3; ++t) sl.tap_hidden[t] = tap_hidden_[t];
    }
    if (has_dspark_) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) sl.dspark_kv_ch[ch].resize(dspark_num_layers_);
        for (uint32_t dl = 0u; dl < dspark_num_layers_; ++dl) {
            const auto &ld = layer_descs_[dspark_desc_base_ + dl];
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                const uint32_t cnt_kv = (sl.dspark_pos > ch) ? ((sl.dspark_pos - 1u - ch) / 8u + 1u) : 0u;
                sl.dspark_kv_ch[ch][dl].resize(size_t(cnt_kv) * LING_FW_CSA_KV_DIM * 2u);
                if (cnt_kv > 0u) {
                    sess_.read_dram(0u, ch, ld.csa_kv_cache_addr, sl.dspark_kv_ch[ch][dl].data(),
                                    sl.dspark_kv_ch[ch][dl].size());
                }
            }
        }
    }
    return 0;
}

int LingEngine::kv_load_slot(int slot_id) {
    if (slot_id < 0 || size_t(slot_id) >= kv_slots_.size()) return -1;
    const auto &sl = kv_slots_[size_t(slot_id)];
    if (!sl.valid) return -2;

    for (size_t r = 0u; r < num_chips_; ++r) {
        for (uint32_t ki = 0u; ki < num_kda_layers_; ++ki) {
            const auto &ld = layer_descs_[kda_layers_[ki]];
            const auto &st = sl.kda_states[r * num_kda_layers_ + ki];
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                sess_.write_dram(r, ch, ld.kda_state_addr, st.data() + ch * 2u * 65536u, 2u * 65536u);
            }
            const auto &cst = sl.kda_conv_st[r * num_kda_layers_ + ki];
            sess_.write_dram(r, 0u, ld.kda_conv_st_addr, cst.data(), cst.size());
        }
    }
    for (uint32_t ci = 0u; ci < num_csa_layers_; ++ci) {
        const auto &ld = layer_descs_[csa_layers_[ci]];
        for (size_t r = 0u; r < num_chips_; ++r) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                if (!sl.csa_kv_ch[ch][ci].empty()) {
                    sess_.write_dram(r, ch, ld.csa_kv_cache_addr, sl.csa_kv_ch[ch][ci].data(), sl.csa_kv_ch[ch][ci].size());
                }
                if (!sl.csa_blk_ch[ch][ci].empty()) {
                    sess_.write_dram(r, ch, ld.csa_idx_blk_addr, sl.csa_blk_ch[ch][ci].data(), sl.csa_blk_ch[ch][ci].size());
                }
            }
            sess_.write_dram(r, 0u, ld.csa_idx_ring_addr, sl.csa_rings[ci].data(), 2304u);
        }
    }
    if (has_dspark_) {
        for (uint32_t dl = 0u; dl < dspark_num_layers_; ++dl) {
            const auto &ld = layer_descs_[dspark_desc_base_ + dl];
            for (size_t r = 0u; r < num_chips_; ++r) {
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    if (dl < sl.dspark_kv_ch[ch].size() && !sl.dspark_kv_ch[ch][dl].empty()) {
                        sess_.write_dram(r, ch, ld.csa_kv_cache_addr, sl.dspark_kv_ch[ch][dl].data(),
                                         sl.dspark_kv_ch[ch][dl].size());
                    }
                }
            }
        }
        dspark_pos_ = sl.dspark_pos;
        taps_valid_ = sl.taps_valid;
        taps_pos_ = sl.taps_pos;
        if (sl.taps_valid) {
            for (int t = 0; t < 3; ++t) tap_hidden_[t] = sl.tap_hidden[t];
        }
    } else {
        taps_valid_ = false;
    }
    cur_pos_ = sl.next_pos;
    return int(sl.tokens.size());
}

int LingEngine::kv_clear_slot(int slot_id) {
    if (slot_id < 0) {
        for (auto &sl : kv_slots_) sl = LingKvSnapshot{};
        return 0;
    }
    if (size_t(slot_id) >= kv_slots_.size()) return -1;
    kv_slots_[size_t(slot_id)] = LingKvSnapshot{};
    return 0;
}

int LingEngine::prefill_cached(int slot_id, const int32_t *tokens, int n_tokens, int save_after,
                               int *out_cached_tokens, ling_step_stats_t *out_stats) {
    if (!tokens || n_tokens <= 0) return -1;
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t h0 = expert_store_.stats().hits;
    const uint64_t m0 = expert_store_.stats().misses;

    int cached = 0;
    if (slot_id >= 0 && size_t(slot_id) < kv_slots_.size() && kv_slots_[size_t(slot_id)].valid) {
        const auto &st = kv_slots_[size_t(slot_id)].tokens;
        if (!st.empty() && int(st.size()) < n_tokens &&
            std::equal(st.begin(), st.end(), tokens)) {
            if (kv_load_slot(slot_id) == int(st.size())) {
                cached = int(st.size());
            }
        }
    }
    if (cached == 0) reset();

    const int suffix = n_tokens - cached;
    const int32_t next_tok = prefill(tokens + cached, size_t(suffix), nullptr, 0u, uint32_t(cached));
    if (save_after != 0 && slot_id >= 0 && size_t(slot_id) < kv_slots_.size()) {
        kv_save_slot(slot_id, tokens, n_tokens);
    }
    if (out_cached_tokens) *out_cached_tokens = cached;
    if (out_stats) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        out_stats->wall_ms = ms;
        out_stats->tokens_per_sec = (ms > 0.0) ? (double(n_tokens) * 1000.0 / ms) : 0.0;
        out_stats->cached_tokens = cached;
        out_stats->computed_tokens = suffix;
        out_stats->aiclk_mhz = aiclk_mhz_;
        out_stats->expert_hits = uint32_t(expert_store_.stats().hits - h0);
        out_stats->expert_misses = uint32_t(expert_store_.stats().misses - m0);
        out_stats->reserved = 0u;
    }
    return int(next_tok);
}

} // namespace ling
