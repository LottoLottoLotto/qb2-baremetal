// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stage-8: Servable C11 shared library implementation (`_out/libds_regen.so`) for the
// bare-metal DeepSeek-V4.1-Flash 4-chip Blackhole + Zen-5 CPU-expert speculative engine
// with Stage-7B DS_OP_STEP_PREFILL_32 (m_rows=1..32, row_groups=1..4) batched prefill.

#include "ds_c_api.h"

#include "ds_config.h"
#include "ds_cpu_experts.h"
#include "ds_dspark.h"
#include "ds_expert_store.h"
#include "ds_fw_common.h"
#include "ds_model_loader.h"
#include "ds_safetensors.h"
#include "tt_qb2_session.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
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
        }
        if (++spins > (sess.is_silicon() ? 256u : 4u)) {
            const auto ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            if (ms > timeout_ms) return false;
            if (sess.is_silicon() && ms >= 5) usleep(20);
        }
    }
}

bool wait_router_seq(TtQb2Session &sess, const uint32_t lead[4], size_t nchips, uint32_t want, int timeout_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t spins = 0u;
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
        }
        if (++spins > (sess.is_silicon() ? 256u : 4u)) {
            const auto ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            if (ms > timeout_ms) return false;
            if (sess.is_silicon() && ms >= 5) usleep(10);
        }
    }
}

} // namespace

struct ds_engine {
    TtQb2Session sess;
    TtQb2Session::HostDmaBuf host_dma{};
    ds::DsDramPlan plan{};
    ds::DsSafetensors st;
    ds::DsPackedExpertsFile packed;
    ds::DsExpertStore store;
    ds::DsCpuExperts cpu_experts;
    EngramTables engram_tables;

    const uint16_t *embed_bf16 = nullptr;
    size_t nchips = 0u;
    uint32_t lead[4]{};
    uint32_t step_seq = 0u;
    uint32_t rseq = 0u;
    uint32_t active_layers = DS_NUM_LAYERS;

    bool has_weights = false;
    bool enable_engram = false;
    bool enable_dspark = false;

    // Request-scoped state (cleared by ds_engine_reset)
    std::vector<uint32_t> history_tokens;
    uint32_t dspark_rem_pos = 0u;
    uint32_t cur_pos = 0u;

    // Reusable host scratch buffers
    std::vector<uint16_t> x_in_b1;
    std::vector<uint16_t> x_in_multi;
    std::vector<uint16_t> h_norm_cpu;
    std::vector<float> cpu_out_f32;
    std::vector<uint16_t> engram_row_bf16;

    // Telemetry
    double last_prefill_tps = 0.0;
    double last_decode_tps = 0.0;

    void stage_engram_rows_multi(const std::vector<uint32_t> &ids, size_t start_pos, uint32_t m_rows) {
        if (!enable_engram || !engram_tables.loaded || !has_weights) return;
        static constexpr uint32_t kEngramLayers[2] = {1u, 14u};
        const bool parallel = ds::ds_session_parallel_dram_safe(sess);

        for (uint32_t r = 0u; r < m_rows; ++r) {
            for (int ei = 0; ei < 2; ++ei) {
                uint64_t rows[24];
                engram_tables.compute_rows(ids, start_pos + r, ei, rows);
                const std::string p = "layers." + std::to_string(kEngramLayers[ei]) + ".engram.embed.";
                const auto *w = st.find(p + "weight");
                const auto *sc = st.find(p + "scale");
                if (!w || !sc) {
                    throw DsApiError(DS_ERR_FORMAT, "Missing engram embed tensors for " + p);
                }
                for (uint32_t k = 0u; k < 24u; ++k) {
                    const uint8_t *wr = w->data + rows[k] * 256u;
                    const uint8_t *sr = sc->data + rows[k] * 8u;
                    uint16_t *dst = engram_row_bf16.data() + k * 256u;
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        const uint8_t e8 = sr[b];
                        const float sf = (e8 == 0u) ? 0.0f : ds_math::u2f(uint32_t(e8) << 23u);
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            const float v = ds::DsSafetensors::fp8_e4m3_to_f32(wr[b * 32u + j]) * sf;
                            dst[b * 32u + j] = ds_math::f32_to_bf16(v);
                        }
                    }
                }
                const uint32_t dram_addr = plan.embed_in_dram_addr + uint32_t(ei) * 16384u;
                if (nchips == 4u) {
                    ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
                        sess.write_dram(chip, r, dram_addr, engram_row_bf16.data(),
                                        engram_row_bf16.size() * sizeof(uint16_t));
                    });
                } else {
                    for (size_t chip = 0; chip < nchips; ++chip) {
                        sess.write_dram(chip, r, dram_addr, engram_row_bf16.data(),
                                        engram_row_bf16.size() * sizeof(uint16_t));
                    }
                }
            }
        }
    }

    void stage_engram_rows_pf32(const std::vector<uint32_t> &ids, size_t start_pos, uint32_t m_rows) {
        if (!enable_engram || !engram_tables.loaded || !has_weights) return;
        static constexpr uint32_t kEngramLayers[2] = {1u, 14u};
        static constexpr uint32_t kEngramOffs[2] = {DS_PF32_ENGRAM_L1_OFF, DS_PF32_ENGRAM_L14_OFF};
        const bool parallel = ds::ds_session_parallel_dram_safe(sess);

        for (uint32_t r = 0u; r < m_rows; ++r) {
            const uint32_t ch = r & 7u;
            const uint32_t row_off = (r >> 3) * uint32_t(ds::DS_ENGRAM_ROW_WIDTH * sizeof(uint16_t));
            for (int ei = 0; ei < 2; ++ei) {
                uint64_t rows[24];
                engram_tables.compute_rows(ids, start_pos + r, ei, rows);
                const std::string p = "layers." + std::to_string(kEngramLayers[ei]) + ".engram.embed.";
                const auto *w = st.find(p + "weight");
                const auto *sc = st.find(p + "scale");
                if (!w || !sc) {
                    throw DsApiError(DS_ERR_FORMAT, "Missing engram embed tensors for " + p);
                }
                for (uint32_t k = 0u; k < 24u; ++k) {
                    const uint8_t *wr = w->data + rows[k] * 256u;
                    const uint8_t *sr = sc->data + rows[k] * 8u;
                    uint16_t *dst = engram_row_bf16.data() + k * 256u;
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        const uint8_t e8 = sr[b];
                        const float sf = (e8 == 0u) ? 0.0f : ds_math::u2f(uint32_t(e8) << 23u);
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            const float v = ds::DsSafetensors::fp8_e4m3_to_f32(wr[b * 32u + j]) * sf;
                            dst[b * 32u + j] = ds_math::f32_to_bf16(v);
                        }
                    }
                }
                const uint32_t dram_addr = plan.scratch_dram_addr + kEngramOffs[ei] + row_off;
                if (nchips == 4u) {
                    ds::ds_chip_upload_pool().run_4chip(parallel, [&](uint32_t chip, uint8_t * /*staging*/) {
                        sess.write_dram(chip, ch, dram_addr, engram_row_bf16.data(),
                                        engram_row_bf16.size() * sizeof(uint16_t));
                    });
                } else {
                    for (size_t chip = 0; chip < nchips; ++chip) {
                        sess.write_dram(chip, ch, dram_addr, engram_row_bf16.data(),
                                        engram_row_bf16.size() * sizeof(uint16_t));
                    }
                }
            }
        }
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
            std::vector<ds::DsCpuExpertTask> cold_tasks(DS_PF32_MAX_UNIQ);
            uint32_t num_cold = 0u;

            if (has_weights) {
                const auto &slot_tbl = store.slot_table();
                for (uint32_t u = 0u; u < n_uniq; ++u) {
                    const uint16_t eid = rout.unique_experts[u];
                    const uint32_t addr = (eid < ds::DS_NUM_ROUTED_EXPERTS) ? slot_tbl[l][eid] : 0u;
                    sin.slot_addrs[u] = addr;
                    if (addr == 0u && cpu_experts.is_ready()) {
                        ds::DsCpuExpertTask &ct = cold_tasks[num_cold++];
                        ct.expert_id = eid;
                        for (uint32_t r = 0u; r < m_rows; ++r) {
                            float w = 0.0f;
                            for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                                if (rout.router_picks[r][k] == eid) {
                                    w = rout.router_weights[r][k];
                                    break;
                                }
                            }
                            ct.weights[r] = w;
                        }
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
                cpu_experts.compute_layer(l, h_norm_cpu.data(), m_rows, cold_tasks.data(), num_cold,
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
                                  bool do_lm) {
        stage_engram_rows_pf32(all_ids, pos_base, m_rows);
        const bool parallel = ds::ds_session_parallel_dram_safe(sess);
        std::vector<uint16_t> zero_embed;
        if (embed_bf16 == nullptr) {
            zero_embed.assign(DS_DIM, 0u);
        }
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const uint32_t tok = all_ids[pos_base + r];
            const uint16_t *emb_row =
                (embed_bf16 != nullptr) ? (embed_bf16 + size_t(tok) * DS_DIM) : zero_embed.data();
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
        cmd.flags = do_lm ? 1u : 0u;
        for (size_t chp = 0; chp < nchips; ++chp) {
            sess.write_l1(chp, lead[chp], DS_L1_STEP_MB_ADDR + 8u, reinterpret_cast<const uint8_t *>(&cmd) + 8u, 56u);
            sess.write_l1_u32(chp, lead[chp], DS_L1_STEP_MB_ADDR, step_seq);
        }
        service_router_handshakes_pf32(m_rows, active_layers);
        if (!wait_done(sess, lead, nchips, step_seq, sess.is_silicon() ? 60000 : 120000)) {
            throw DsApiError(DS_ERR_DEVICE, "Timeout waiting for DS_OP_STEP_PREFILL_32");
        }
        if (!do_lm) return 0u;
        DsStepMailbox out_mb{};
        sess.read_l1(0u, lead[0], DS_L1_STEP_MB_ADDR, &out_mb, sizeof(out_mb));
        return out_mb.argmax_token_id;
    }

    void service_router_handshakes(uint32_t m_rows, uint32_t num_layers) {
        constexpr uint32_t kRtrOff = uint32_t(offsetof(DsStepMailbox, router_seq));
        constexpr uint32_t kRtrEnd = uint32_t(offsetof(DsStepMailbox, _pad_rtr));
        alignas(16) uint8_t rtr_buf[kRtrEnd - kRtrOff]{};
        const int timeout_ms = sess.is_silicon() ? 10000 : 120000;

        for (uint32_t l = 0u; l < num_layers; ++l) {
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

            uint32_t slot_addrs[DS_MAX_UNIQUE_EXPERTS]{};
            std::vector<ds::DsCpuExpertTask> cold_tasks(DS_MAX_UNIQUE_EXPERTS);
            uint32_t num_cold = 0u;

            if (has_weights) {
                const auto &slot_tbl = store.slot_table();
                for (uint32_t u = 0u; u < n_uniq; ++u) {
                    const uint16_t eid = rtr_mb.unique_expert_ids[u];
                    const uint32_t addr = (eid < ds::DS_NUM_ROUTED_EXPERTS) ? slot_tbl[l][eid] : 0u;
                    slot_addrs[u] = addr;
                    if (addr == 0u && cpu_experts.is_ready()) {
                        ds::DsCpuExpertTask &ct = cold_tasks[num_cold++];
                        ct.expert_id = eid;
                        for (uint32_t r = 0u; r < m_rows; ++r) {
                            float w = 0.0f;
                            for (uint32_t k = 0u; k < DS_TOP_K; ++k) {
                                if (rtr_mb.router_picks[r][k] == eid) {
                                    w = rtr_mb.router_weights[r][k];
                                    break;
                                }
                            }
                            ct.weights[r] = w;
                        }
                    }
                }
            } else {
                for (uint32_t u = 0u; u < n_uniq; ++u) {
                    slot_addrs[u] = plan.expert_pool_dram_addr + u * plan.expert_slot_stride;
                }
            }

            // Unblock chips immediately so they run shared + hit experts with zero wait
            sess.write_l1_u32(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_active)),
                              (num_cold > 0u) ? 1u : 0u);
            if (num_cold == 0u) {
                sess.write_l1_u32(0u, lead[0], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, cpu_miss_seq)),
                                  rseq);
            }
            for (size_t r = 0; r < nchips; ++r) {
                sess.write_l1(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slot_addrs)),
                              slot_addrs, n_uniq * sizeof(uint32_t));
                sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask)), 0u);
                sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, missing_mask_hi)),
                                  0u);
                sess.write_l1_u32(r, lead[r], DS_L1_STEP_MB_ADDR + uint32_t(offsetof(DsStepMailbox, slots_ready_seq)),
                                  rseq);
            }

            if (num_cold > 0u) {
                if (host_dma.ptr != nullptr) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    std::memcpy(h_norm_cpu.data(), host_dma.ptr, size_t(m_rows) * DS_DIM * sizeof(uint16_t));
                } else {
                    const uint32_t h_l1 = (m_rows > 1u) ? DS_L1_HNORM_UNTILED_SAVE : DS_L1_H_NORM_ADDR;
                    sess.read_l1(0u, lead[0], h_l1, h_norm_cpu.data(), size_t(m_rows) * DS_DIM * sizeof(uint16_t));
                }
                cpu_experts.compute_layer(l, h_norm_cpu.data(), m_rows, cold_tasks.data(), num_cold,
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
        stage_engram_rows_multi(all_ids, pos, 1u);
        if (embed_bf16 != nullptr) {
            const uint16_t *row = embed_bf16 + size_t(tok) * DS_DIM;
            for (uint32_t s = 0u; s < 4u; ++s) {
                std::memcpy(x_in_b1.data() + size_t(s) * DS_DIM, row, DS_DIM * sizeof(uint16_t));
            }
        } else {
            std::fill(x_in_b1.begin(), x_in_b1.end(), uint16_t(0u));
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
        service_router_handshakes(1u, active_layers);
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
                          std::array<float, DS_DSPARK_BLOCK_SIZE> &conf_out) {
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
        if (!wait_done(sess, lead, nchips, step_seq, sess.is_silicon() ? 30000 : 120000)) {
            throw DsApiError(DS_ERR_DEVICE, "Timeout waiting for DS_OP_STEP_DSPARK");
        }
        DsStepMailbox out_mb{};
        sess.read_l1(0u, lead[0], DS_L1_STEP_MB_ADDR, &out_mb, sizeof(out_mb));
        for (uint32_t b = 0u; b < DS_DSPARK_BLOCK_SIZE; ++b) {
            draft_out[b] = out_mb.draft_tokens[b];
            conf_out[b] = out_mb.draft_confidences[b];
        }
    }

    void run_verify_multi(const std::vector<uint32_t> &ctx_with_batch, uint32_t pos_base,
                          const std::array<uint32_t, 6> &batch_toks, uint32_t m_rows, bool do_lm,
                          std::array<uint32_t, 6> &verified_out) {
        stage_engram_rows_multi(ctx_with_batch, pos_base, m_rows);
        if (embed_bf16 != nullptr) {
            for (uint32_t r = 0u; r < m_rows; ++r) {
                std::memcpy(x_in_multi.data() + size_t(r) * DS_DIM, embed_bf16 + size_t(batch_toks[r]) * DS_DIM,
                            DS_DIM * sizeof(uint16_t));
            }
        } else {
            std::fill(x_in_multi.begin(), x_in_multi.begin() + std::ptrdiff_t(size_t(m_rows) * DS_DIM), uint16_t(0u));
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
        service_router_handshakes(m_rows, active_layers);
        if (!wait_done(sess, lead, nchips, step_seq, sess.is_silicon() ? 30000 : 120000)) {
            throw DsApiError(DS_ERR_DEVICE, "Timeout waiting for multi-row verify");
        }
        if (!do_lm) return;
        DsStepMailbox out_mb{};
        sess.read_l1(0u, lead[0], DS_L1_STEP_MB_ADDR, &out_mb, sizeof(out_mb));
        for (uint32_t r = 0u; r < m_rows; ++r) {
            verified_out[r] = out_mb.verified_tokens[r];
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
        eng->x_in_b1.resize(4u * DS_DIM, 0u);
        eng->x_in_multi.resize(DS_MAX_ROWS * DS_DIM, 0u);
        eng->h_norm_cpu.resize(DS_PF32_MAX_ROWS * DS_DIM, 0u);
        eng->cpu_out_f32.resize(DS_PF32_MAX_ROWS * DS_DIM, 0.0f);
        eng->engram_row_bf16.resize(ds::DS_ENGRAM_ROW_WIDTH, 0u);

        std::string err;
        ds::DsDramPlanConfig pcfg{};
        pcfg.include_dspark = eng->enable_dspark;
        if (cfg->max_context > 32768u) {
            pcfg.far_kv_max_ctx = cfg->max_context;
        }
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
            // Lightweight libttsim.so mode (no 476 GB checkpoint required): run 1 layer for fast sim verification.
            eng->has_weights = false;
            eng->active_layers = 1u;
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
        eng->embed_bf16 = reinterpret_cast<const uint16_t *>(emb->data);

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
        }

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

        if (!eng->cpu_experts.init(eng->st, 0u, &err)) {
            throw DsApiError(DS_ERR_DEVICE, "DsCpuExperts::init failed: " + err);
        }

        const uint32_t card_slots =
            (cfg->card_expert_slots > 0u && cfg->card_expert_slots <= eng->plan.expert_pool_num_slots)
                ? cfg->card_expert_slots
                : eng->plan.expert_pool_num_slots;
        const uint32_t hot_slots =
            (cfg->hot_expert_slots > 0u && cfg->hot_expert_slots <= card_slots) ? cfg->hot_expert_slots : card_slots;

        if (!eng->store.init(uint32_t(nchips), card_slots, eng->plan.expert_pool_dram_addr,
                             eng->plan.expert_slot_stride, false, &err)) {
            throw DsApiError(DS_ERR_DEVICE, "DsExpertStore::init failed: " + err);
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

        eng->store.preload_hot_experts(expert_counts, hot_slots, true, &err, hot_slots);
        eng->st.release_page_cache();

        const auto ranked = ds::ds_rank_experts_by_use(expert_counts);
        const auto &stbl = eng->store.slot_table();
        std::vector<std::pair<uint16_t, uint16_t>> cold_order;
        cold_order.reserve(ranked.size());
        for (const auto &ek : ranked) {
            if (stbl[ek.layer][ek.expert] == 0u) {
                cold_order.emplace_back(ek.layer, ek.expert);
            }
        }
        const size_t cold_limit =
            (cfg->host_expert_slots > 0u) ? std::min<size_t>(cfg->host_expert_slots, cold_order.size())
                                          : cold_order.size();
        if (cold_limit > 0u) {
            if (!eng->cpu_experts.pin_cold_experts_in_ram(cold_order, cold_limit, 14u, &err)) {
                throw DsApiError(DS_ERR_OOM, "pin_cold_experts_in_ram failed: " + err);
            }
            eng->st.release_page_cache();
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

        const bool want_logits = (out_logits != nullptr && logits_cap > 0u);
        const size_t batch_end = want_logits ? (num_tokens - 1u) : num_tokens;

        const auto t_pf0 = std::chrono::steady_clock::now();
        size_t pos = 0u;
        while (pos < batch_end) {
            const uint32_t rem = uint32_t(batch_end - pos);
            const uint32_t chunk_m = (rem >= DS_PF32_MAX_ROWS) ? DS_PF32_MAX_ROWS : rem;
            const bool is_last = (!want_logits && (pos + chunk_m == num_tokens));
            engine->run_prefill_32_chunk(engine->history_tokens, uint32_t(pos), chunk_m, is_last);
            pos += chunk_m;

            // 300W TDP live_aiclk_mhz pacing between prefill chunks
            if (engine->sess.is_silicon() && pos < num_tokens) {
                const uint32_t clk = engine->sess.live_aiclk_mhz(0u);
                if (clk > 0u && clk < 950u) {
                    usleep(50000);
                }
            }
        }

        if (want_logits) {
            const size_t last_pos = num_tokens - 1u;
            engine->run_b1_step(engine->history_tokens, uint32_t(last_pos), engine->history_tokens[last_pos], true,
                                out_logits, logits_cap);
        }

        const double wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
        engine->cur_pos = uint32_t(num_tokens);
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

        // 2. DSpark 3-layer MTP Drafter
        if (!ngram_hit) {
            uint32_t rem_start = engine->dspark_rem_pos;
            uint32_t rem_cnt = (pos > engine->dspark_rem_pos) ? (pos - engine->dspark_rem_pos) : 0u;
            if (rem_cnt > 128u) {
                rem_start = pos - 128u;
                rem_cnt = 128u;
            }
            engine->run_dspark_draft(pos + 1u, uint32_t(last_token_id), rem_start, rem_cnt, draft, draft_conf);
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
        if (engine->sess.is_silicon()) {
            engine->sess.stop_erisc1();
        }
        engine->cpu_experts.shutdown();
        engine->sess.close();
    } catch (...) {
        // Never throw across extern "C" boundary.
    }
    delete engine;
}

} // extern "C"
