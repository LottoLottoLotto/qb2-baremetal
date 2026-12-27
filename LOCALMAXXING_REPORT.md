# QuietBox 2 Bare-Metal LocalMaxxing Report (Living Log)

> [!NOTE]
> **Initialized:** `2026-12-27T22:45:27Z` | **Last Updated:** `2026-12-27T22:48:00Z`  
> **Synced Repo Copy:** [LOCALMAXXING_REPORT.md](file:///home/ttuser/work/ling-qb2/LOCALMAXXING_REPORT.md)  
> **Living Log Policy:** Every new optimization, silicon verification run, failure root-cause, and full-model bring-up is appended here with an exact UTC timestamp, git commit hash, silicon log link, before/after latency & throughput, parity check, and lesson learned.

---

## 1. Hardware Platform Baseline (`QuietBox 2 / QB2`)

| Subsystem | Specification | Operating Envelope |
|---|---|---|
| **Accelerators** | `2× Tenstorrent Blackhole p300c` (`4` chips, `120` Tensix cores/chip = `480` cores) | `1,350 MHz` decode / small-batch verify; `1,100 MHz` sustained `SP=4` prefill/vision (`10 ms` DVFS settle guard) |
| **Interconnect** | `2× 400GbE` bidirectional `ERISC1` ring (`< 90 us` trampoline, ring All-Reduce) | `4chip_eq = 1` bit-exact across all 4 chips |
| **On-Chip Memory** | `128 GiB` GDDR6 (`31.00 GiB/chip` usable across `8` DRAM channels/chip) | `512 GB/s/chip` aggregate (`~2 TB/s` across 4 chips) |
| **Host Compute & RAM** | AMD Ryzen 7 9700X (`8C/16T` Zen 5, AVX-512 / AVX2+FMA) + **`249.3 GiB` DDR5** | Strict zero-swap invariant (`pswpout_delta == 0` on every silicon job) |
| **Storage** | `3.67 TiB` NVMe (`/dev/nvme0n1p2`) | `> 1,060 GiB` free after `2026-12-27T21:26Z` `587 GiB` cache cleanup (`>= 120 GiB` hard floor) |

```mermaid
flowchart LR
    NVMe["NVMe 3.67 TiB (289 GiB K-BFP4 Stream-Packed)"] -->|"Cold Miss pread + POSIX_FADV_DONTNEED"| DDR5["Host DDR5 249.3 GiB (Cold Experts / Zen-5 8T SIMD)"]
    DDR5 -->|"4-Chip Parallel BAR4 WC + Live exp_table"| GDDR6["4x Blackhole GDDR6 124 GiB Usable (Backbone + Pinned & LRU Experts + KDA/CSA/RB State)"]
    GDDR6 -->|"NOC0 DRAM Stream -> 5-RISC Lockstep"| Cores["480 Tensix Cores @ 1,350 MHz (Distributed Local Accumulate)"]
    Cores <-->|"NOC1 L1 Gather + 2x400GbE ERISC1 Ring"| Ring["4-Chip TP=4 Bit-Exact Sync"]
```

---

## 2. Cross-Model Bare-Metal Scoreboard on QB2

| Model | Commit / Status | Precision & Tiering | Measured Decode (`tok/s`) | Measured Prefill (`tok/s`) | Key Parity / Quality |
|---|---|---|---|---|---|
| **NemoChonk-Nano-95B-A7B** ([README.md](file:///home/ttuser/work/scratch/qb2_regen/README.md)) | `13670b4` (`2026-12-25`–`27`, Shipped v3) | `100%` GDDR6 lossless `MXFP4 -> 16-along-K BFP4_b` (`56.8 GB` `.ttq`) + `MTP-3` + `30L` Pixtral ViT | **`314 t/s`** (`B=1 @ 1K`), **`569 t/s`** (`B=8 @ 8K`), `263–281 t/s` flat to `128K` | **`5,264.5 t/s`** (`1,048,577`-tok passkey in `199.2 s`) | `89.4%` GPQA Diamond, `93.3%` AIME 2025, `78.65%` Terminal-Bench 2.1 (`0` ARC throttlers) |
| **DeepSeek-V4.1-Flash-671B** ([ds109_stage35_final_4chip.out](file:///tmp/queue/done/ds109_stage35_final_4chip.out)) | `bcd0080` (`2026-12-27T19:42Z`, Stage-35 Final, Paused) | Lossless `K-BFP4` (`186.02 GiB` DDR5 arena + `5.72 GiB` Engram scales) & Opt-in `K-NF2` Turbo (`9,677` GDDR6 slots + `12T` Zen-5 `DsCpuExperts`) | **`45.36 t/s`** `code-spec` (`4.23` acc/step), **`39.52 t/s`** `france-spec`, **`30.94 t/s`** `bench-spec` (`19.28 t/s` lossless) | **`378.94 t/s`** (`2048`-tok lossless), **`403.28 t/s`** (`1024`-tok `top_k=4` fast) | `100%` bit-exact speculative vs greedy; `0` swap (`pswpout_delta = 0`), `1,350 MHz` flat |
| **Ling-3.3-Flash-564B + DSpark** ([ling07_4chip_dspark_fast.out](file:///tmp/queue/done/ling07_4chip_dspark_fast.out)) | `083562c` (`2026-12-27T22:27Z`, Milestone 3g, Active) | Near-lossless `BFP8_b` backbone (`16 GiB`, `45.04 dB` SNR) + native `BF16` routers/indexer + `K-BFP4+row_alpha` (`289 GiB`, `~10.5K` GDDR6 slots) + `100%` GDDR6 `3L` DSpark (`3.7 GiB`) | **`~6.5 t/s` greedy / `~15–20+ t/s` DSpark** *(72L hot-cache ceiling from `ling06`/`ling07`; full 72L `ling08` pending 53/53 shards)* | Batched `M <= 8` (`316.2 us/tok` `512E` MoE, `282.9 us/tok` Dense, `579.9 us/tok` KDA) | `max_diff = 0.000000` across `M = 1..8`, `76.4 us` RB (`rb_diff = 0.000000`), `8/8` router picks, `PCC = 1.000000` CSA |

---

## 3. Timestamped Optimization Log

### A. DeepSeek-V4.1-Flash-671B Closing Sprint (`Stages 31–35`, `2026-12-27` UTC)

| UTC Timestamp | Commit | Milestone / Optimization | Measured Silicon Impact |
|---|---|---|---|
| `2026-12-27T14:39:02Z` | `80f77cf` | **Stage-31:** DDR5-pinned Engram `L1+L14` scale tables (`5.72 GiB`, `-50%` NVMe IOPS), 5-row `32-ZMM` + `12T` `K-NF2` CPU experts, parallel DSpark/Verify collapse & tiling | Cut cold-miss CPU latency and eliminated half of Engram NVMe IOPS |
| `2026-12-27T15:17:56Z` | `3b0581e` | **Stage-32:** Opt-in lossy `BFP4_b` dense projections (`+335` `K-NF2` GDDR6 slots -> `9,677` on-chip) & Zen-5 physical-core / on-demand SMT `DsCpuExperts` | Increased GDDR6 expert residency to `77–82%` hit rate on prefill |
| `2026-12-27T17:07:28Z` | `6c96e28` | **Stage-33:** Load-Once DSpark Markov head, Dual-NOC L1 gathers, `96 KiB` in-L1 prefill SwiGLU staging | Removed per-token Markov reloads and L1 SwiGLU DRAM spills |
| `2026-12-27T18:09:24Z` | `fb9f580` | **Stage-34:** Overlapped Engram staging, Dual-NOC L1 gathers, `pf256` `u18` subgroup barrier | Overlapped `4.2–20.3 ms` of Engram staging behind Tensix compute |
| `2026-12-27T19:41:44Z` / `19:42:31Z` | `bcd0080` | **Stage-35 Final** ([ds109_stage35_final_4chip.out](file:///tmp/queue/done/ds109_stage35_final_4chip.out)): `striped8` DRAM AR, L1-direct `h_u`, `256`-aligned `56`-row MLA, `120c` router, DSpark/verify fusion | **`45.36 t/s`** `code-spec`, **`39.52 t/s`** `france-spec`, **`378.94 t/s`** `2048`-tok lossless prefill, **`403.28 t/s`** `1024`-tok fast prefill; cleanly paused |

---

### B. `Ling-3.3-Flash-564B` + Official `DSpark` Timeline (`2026-12-27` UTC)

#### Kernel Latency Progression on 4-Chip Blackhole Silicon (`480` cores @ `1,350 MHz` + `2×400GbE ERISC1`)

| UTC Timestamp | Commit / Silicon Log | L0 KDA (`M=1` / `M=4`) | L0 DenseFFN (`M=1` / `M=4`) | CSA `pos=2055` (`64`H, `514>512` blks) | 512E Top-8 MoE (`M=1` / `M=8` dedup) | Real DSpark L0 (`M=1` / `M=5`) |
|---|---|---|---|---|---|---|
| `2026-12-27T20:22:23Z` | `227794c` ([ling02_4chip_smoke.out](file:///tmp/queue/done/ling02_4chip_smoke.out)) | `1,903.3 us` / — | `709.3–727.2 us` / — | `47,118.3 us` | `1,591.6 us` / — | — |
| `2026-12-27T20:43:17Z` | `b27df33` ([ling03_4chip_fast_csa_kda.out](file:///tmp/queue/done/ling03_4chip_fast_csa_kda.out)) | `1,594.8 us` (`1.19×`) | `708.3–727.3 us` | `22,680.8 us` (`2.08×`) | `1,587.6 us` / — | — |
| `2026-12-27T20:57:59Z` | `327c8f3` ([ling04_4chip_fast_step3.out](file:///tmp/queue/done/ling04_4chip_fast_step3.out)) | `790.0 us` (`2.41×`) | `705.0–726.7 us` | `4,173.9 us` (`11.29×`) | `1,599.9 us` / — | — |
| `2026-12-27T21:16:04Z` | `cb6900a` ([ling05_4chip_batch_spec.out](file:///tmp/queue/done/ling05_4chip_batch_spec.out)) | `798.6 us` / `691.2 us/tok` (`RB 76.4 us`) | `707.4 us` / `659.4 us/tok` | `4,161.0 us` (`11.32×`) | `1,569.8 us` / `1,584.3 us/tok` *(bottleneck exposed)* | — |
| `2026-12-27T21:26:53Z` | `f3e695e` ([ling06_4chip_fast_batch.out](file:///tmp/queue/done/ling06_4chip_fast_batch.out)) | **`729.2 us` / `579.9 us/tok`** (`3.28×`) | **`437.8 us` / `282.9 us/tok`** (`2.57×`) | **`4,083.6 us`** (**`11.54×`**) | **`991.5 us` / `316.2 us/tok`** (**`5.03×`**) | — |
| `2026-12-27T22:27:01Z` | `083562c` ([ling07_4chip_dspark_fast.out](file:///tmp/queue/done/ling07_4chip_dspark_fast.out)) | **`728.9 us`** / `590.0 us/tok` (`RB 76.4 us`) | **`403.1–438.1 us`** / `286.2 us/tok` | `4,102.3 us` (`PCC 1.000000`) | **`952.5 us` / `316.2 us/tok`** (`max_diff=0.0`) | **`2,323.1 us` MLA + `638.2 us` MoE** (`M=5` `max_diff=0.0`) |

#### Detailed Chronological Entries

- **`2026-12-27T20:21:20Z` — `ling01` Smoke Failure** ([ling01_4chip_smoke.out](file:///tmp/queue/done/ling01_4chip_smoke.out)):
  - *What happened:* `Missing tensor in backbone_index.tsv: model.layers.0.input_layernorm.weight` when running smoke before Shard 1 finished packing Layer 0 norms.
  - *Fix:* Completed Shard 1 backbone packing (`16 GiB` `backbone_4chip.bin` now holds 100% of all 72 layers' non-expert weights).
- **`2026-12-27T20:23:15Z` — Milestone 2 (`227794c`)** ([ling02_4chip_smoke.out](file:///tmp/queue/done/ling02_4chip_smoke.out)):
  - Built streaming shard packer (`ling-pack-stream`), 5-RISC `KDA`/`CSA`/`MoE`/`Dense` firmware (`brisc_ling_dec` + `worker_ling_dec_{ncrisc,trisc0..2}`), verified on 8-core `libttsim.so` and 4-chip silicon (`0` `fdiv.s`/`fsqrt.s`, `PCC = 0.999989` KDA, `1.000000` CSA, `8/8` router picks).
  - Packed `dspark_4chip.bin` (`514 MiB`), `dspark_experts_kbfp4.bin` (`3.2 GiB`), `backbone_4chip.bin` (`16 GiB`), `embed_bf16.bin` (`1.2 GiB`), and `vit_bf16.bin` (`862 MiB`).
- **`2026-12-27T20:36:41Z` — Milestone 3a (`5e0ae82`)**:
  - Built full 72L `LingEngine`, `libling_regen.so` C API, `ling-run`, `LING_OP_MOE_EXEC` cold-miss resume op, `LING_OP_FINAL_LM_HEAD`, Host-RAM KDA+CSA Prefix Cache, and DSpark integration (`test-ling-engine-sim` bit-exact).
- **`2026-12-27T20:44:06Z` — Milestone 3b (`b27df33`)** ([ling03_4chip_fast_csa_kda.out](file:///tmp/queue/done/ling03_4chip_fast_csa_kda.out)):
  - 112-core token-sharded online-softmax CSA (`47,118 us -> 22,681 us`, `2.08×`) and 64-core `k`-sharded KDA recurrence (`1,903 us -> 1,595 us`).
- **`2026-12-27T20:58:35Z` — Milestone 3d (`327c8f3`)** ([ling04_4chip_fast_step3.out](file:///tmp/queue/done/ling04_4chip_fast_step3.out)):
  - Parallelized CSA Step 3 BF16 matvecs across all 120 cores + paired-BF16 (`uint32_t`) inner loops + 64-core sharded `w_kc`/`w_vc` -> **CSA plunged `22,681 us -> 4,174 us` (`11.29×` vs baseline)**.
  - 16-core parallel KDA `b_proj` + direct per-head `conv_w`/`conv_st` DRAM reads + `3.6×` smaller mcast -> **KDA halved `1,595 us -> 790 us` (`2.41×` vs baseline)**.
  - Added persistent 4-chip worker pool in [ling_expert_store.cpp](file:///home/ttuser/work/ling-qb2/src/ling_expert_store.cpp) with immediate `POSIX_FADV_DONTNEED`, live GDDR6 `exp_table` sync on LRU eviction/insert, and auto-fit `50%` static-pinned + `50%` pre-warmed LRU (`~10,500` slots).
- **`2026-12-27T21:16:57Z` — Milestone 3e (`cb6900a`)** ([ling05_4chip_batch_spec.out](file:///tmp/queue/done/ling05_4chip_batch_spec.out)):
  - Added [ling_batch_brisc.h](file:///home/ttuser/work/ling-qb2/src/ling_batch_brisc.h) (`M = 2..8` batched KDA, CSA, DenseFFN, deduplicated MoE, LM Head) + **`LING_OP_RESTORE_RB`** (`76.4 us` on-device GDDR6 state rollback across 5 slots = `~0.32 GiB/chip`, `rb_diff = 0.000000`).
  - Achieved **literal `0.000000` IEEE-754 bit-exactness** between `M = 1` and `M = 2..8` by sorting and accumulating routed experts in strictly ascending `expert_id` order.
  - *Diagnostic catch:* `M = 8` MoE ran at `12,674.3 us` (`0.99×` vs `M = 1`) and `M = 4` DenseFFN at `2,637.6 us`, pinpointing Core-0 serialized NOC gathers + `-Os` accumulation as the #1 bottleneck.
- **`2026-12-27T21:26:00Z` — Safe Cache Cleanup**:
  - Deleted `587 GiB` of obsolete auto-regenerated TT-Metal/TTNN caches (`glimmer_tt_cache`, `nemochonk_tt_cache`, `nemochonk_k1_cache`, `tt_metal_cache`, `qwen4_r72_*cache`, `/home/ttuser/data/tt-cache`, closed Dec 25 `/tmp/tmp*`), lifting `/` free space from `491 GiB` to **`1,077 GiB`** while keeping all models and packed artifacts untouched.
- **`2026-12-27T21:27:30Z` — Milestone 3f (`f3e695e`)** ([ling06_4chip_fast_batch.out](file:///tmp/queue/done/ling06_4chip_fast_batch.out)):
  - Replaced per-expert Core-0 gathers with distributed 120-core local-accumulate `w2` (`ling_mvmul_w2_acc_local` + `ling_gather_w2_acc_local` in [brisc_ling_dec.cpp](file:///home/ttuser/work/ling-qb2/src/brisc_ling_dec.cpp)), async pipelined dual-NOC gather (`noc0` even / `noc1` odd on silicon), multi-core SwiGLU / RMSNorm / Router Top-K, `-O2` `ling_sum4_f32_o2`, paired-BF16 RMSNorm/residual, and cached `kBmAllXTiled` (`64 KiB` at `LING_L1_SCRATCH_ADDR + 0x20000u`).
  - **Result:** `M = 8` 512E MoE dropped **`5.01×`** (`12,674.3 us -> 2,529.4 us` = **`316.2 us/tok`**), `M = 1` 512E MoE went sub-ms (**`991.5 us`**), `M = 4` DenseFFN dropped `2.33×` (**`282.9 us/tok`**), `M = 1` KDA hit **`729.2 us`**, cutting 72L hot-cache compute ceiling from `~660 ms/tok` -> **`~155 ms/tok` (`~6.5 tok/s` greedy)**!
- **`2026-12-27T22:27:50Z` — Milestone 3g (`083562c`)** ([ling07_4chip_dspark_fast.out](file:///tmp/queue/done/ling07_4chip_dspark_fast.out)):
  - *Critical bug caught before 72L bring-up:* Multi-token `prefill()` previously skipped populating DSpark's 3-layer MLA KV cache for `[0 .. N-2]`, which would have caused DSpark to attend over uninitialized GDDR6 memory on the first `spec_step`. Fixed via batched `advance_dspark_batch` (`M <= 8`) across `prefill()`, `spec_step()` multi-token accept, and `kv_save_slot`/`kv_load_slot` (saving `tap_hidden[3]` + `taps_pos`), verified bit-exact in [test_ling_engine_sim.cpp](file:///home/ttuser/work/ling-qb2/src/test_ling_engine_sim.cpp).
  - Replaced single-thread scalar CPU `dspark.target_proj [4096, 12288]` and `dspark.markov_w2 [157184, 256]` loops with a persistent **8-thread Zen-5 AVX2+FMA host pool** (`~16–55×` faster host drafting, deterministic ascending-`v` tie-breaking).
  - Hardened [ling_pack_cli.cpp](file:///home/ttuser/work/ling-qb2/src/ling_pack_cli.cpp) with `0600` `curl -K` HF token auth + `--retry-all-errors` + stall watchdog + 30-attempt auto-resume (unlinking `_out/ling-pack-stream` before rebuild to avoid `ETXTBSY` on the live packer).
  - Verified **real official `Ling-3.3-flash-dspark` Layer 0** on 4-chip silicon (`[TEST E]` in [test_ling_4chip.cpp](file:///home/ttuser/work/ling-qb2/src/test_ling_4chip.cpp)): **`2,323.1 us` MLA + `638.2 us` 128E MoE (`2.96 ms/L`)**, `M = 5` **`max_diff_vs_M1 = 0.000000`**, `4chip_eq = 1`, `pswpout_delta = 0`, and `M = 1` 512E MoE **`952.5 us`**.
- **`[IN PROGRESS]` — Milestone 3c (`ling08_72l_full_bringup.job`)**:
  - 53-shard stream-packer running cleanly over 2.4 GHz Wi-Fi (`~4.2 MB/s` link cap, `> 1,060 GiB` free on `/`). Full 72-layer greedy vs DSpark `--spec` 4-chip silicon bring-up metrics will be appended here with UTC timestamp immediately upon `53/53` shard completion.

---

## 4. Hard-Won Bare-Metal Blackhole & QuietBox 2 Lessons Learned (10 Golden Rules)

> [!IMPORTANT]
> These 10 hardware & numerical invariants apply directly to every bare-metal QB2 engine (`NemoChonk-Nano`, `DeepSeek-V4.1-Flash`, `Ling-3.3-Flash`, and future `NemoChonk-Flash-422B`).

1. **L1 — Bit-Exact `M = 1..8` Batch Invariance (`max_diff == 0.000000`):** Deduplicated batched MoE must sort and accumulate unique experts in strictly ascending `expert_id` order, and `M = 1` MoE must accumulate its `top-k` picks in the exact same ascending `expert_id` order (while preserving descending score order in `rr->picks[]`), using identical Tensix `MVMUL` (`bc=1` vs `bc=0`) and identical reduction tree grouping across `M = 1` and `M > 1`.
2. **L2 — Distributed Local Accumulation Kills Core-0 Serialization (`5.01×` MoE Win):** Gathering per-expert `w2` strips to Core 0 and accumulating in `-Os` BRISC C++ created `21,312` serialized `64 B` NOC writes + `262K` scalar FMAs (`12.67 ms`). Keeping `[my_strips][M][16]` FP32 accumulators local on all 120 cores (`ling_mvmul_w2_acc_local`) and gathering ONCE per layer via async dual-NOC dropped `M = 8` MoE to `2.53 ms` and `M = 1` MoE to `952.5 us`.
3. **L3 — Blackhole `NOC0` vs `NOC1` Discipline:** Stream DRAM weights exclusively on `NOC0`; reserve `NOC1` strictly for silicon L1-to-L1 core-to-core gathers (`is_silicon && (rank & 1)`) and `ERISC1` ring collectives, always bounded by `sync_chip()`. Never stream DRAM weights on `NOC1`.
4. **L4 — Zero `fdiv.s` / `fsqrt.s` & Freestanding RV32 Traps:** Audit every RISC-V ELF (`riscv-tt-elf-objdump -d`) for `0` hardware `fdiv.s`/`fsqrt.s` (use polynomial/SFPU `fast_rcp`/`fast_rsqrt`/`fast_exp`). Never emit runtime 64-bit shifts (`1ULL << u` -> `__ashldi3` link failure) or runtime integer `%` (`__umodsi3`) in `-nostdlib` firmware — use 32-bit `lo`/`hi` bitmasks and wrap-around subtraction.
5. **L5 — Speculative Drafter KV Continuity Across Prefill & Prefix Cache:** Multi-layer attention drafters (e.g., 3L MLA DSpark) must populate their KV cache for `[0 .. N-2]` during multi-token `prefill()` AND persist `tap_hidden` + `taps_pos` alongside `dspark_pos` in `kv_save_slot`, otherwise the first `spec_step` after prefill or prefix-cache restore attends over uninitialized GDDR6 memory.
6. **L6 — On-Device GDDR6 Rollback (`76.4 us` vs `~40+ ms` PCIe):** For hybrid recurrent + sparse-attention models (`63` KDA `128×128` FP32 states + `conv_st` + `9` CSA `idx_ring`), keeping `5` on-device rollback slots in GDDR6 (`~0.32 GiB/chip`) turns rejection rollback into a `76.4 us` all-core local DRAM copy (`LING_OP_RESTORE_RB`, `rb_diff = 0.000000`).
7. **L7 — Zero-Swap GDDR6 + DDR5 Tiering (`pswpout_delta == 0`):** When packed routed experts (`289 GiB` on Ling) exceed `249.3 GiB` host DDR5, never `mlock` the full file. Pin + pre-warm `~10,500` slots in GDDR6 (`~26 GiB/chip`), immediately invoke `posix_fadvise(..., POSIX_FADV_DONTNEED)` on GDDR6-uploaded bytes so DDR5 page cache holds exclusively cold experts, and live-sync GDDR6 `exp_table` on every LRU replacement so warm LRU hits stay 100% on-device.
8. **L8 — Paired-BF16 (`uint32_t`) & `-O2` Hot Helpers Inside `-Os` BRISC:** Keep top-level BRISC orchestration `-Os` (`__bss_end = 0x00a8f0 <= 0x038000`) while tagging inner loops (`ling_bf16_matvec_o2`, `ling_acc_strip16_o2`, `csa_online_softmax_batch_o2`, `kda_slice_pass1/2_o2`, `ling_sum4_f32_o2`) with `[[gnu::noinline, gnu::optimize("O2")]]` and `uint32_t` paired-BF16 loads (`2×` L1 load bandwidth).
9. **L9 — DVFS & Power Safety (`1,350 MHz` Decode / `1,100 MHz` Heavy Prefill):** `1,350 MHz` is thermally and power-safe (`< 66 °C`, `0` ARC `0x35` throttlers) for decode and small-batch verify; sustained `SP=4` prefill/vision runs at `1,100 MHz` with a `10 ms` `usleep(10000)` INA228/ARC settle guard before stepping up to `1,350 MHz`. Never overwrite ARC scratch L1 `[0x10..0x1F]`.
10. **L10 — POSIX `unlink`-Before-Build & Stream-Packing Discipline:** Stream-pack `400B–671B` checkpoints shard-by-shard (`download -> pack -> fsync -> unlink raw shard`) enforcing a `>= 120 GiB` disk floor, keep HF auth in a `0600` `curl -K` file (never on `ps`-visible argv), and `rm -f` before rebuilding any live CLI executable to avoid `ETXTBSY`.

---

## 5. Next Queued Milestones & Future Targets

> [!TIP]
> - **Immediate (`Ling-3.3-Flash` Milestone 3c):** Finish `53/53` shard stream-packing -> run `ling08_72l_full_bringup.job` (32-token batched prefill + greedy `--gen 32` vs `--spec --conf 0.35 --gen 32` bit-exact verification, `pswpout_delta == 0`) -> timestamp & record live 72L speeds here.
> - **Next Frontier Target (Deferred per user):** `Mistral 5 Flash` / `NemoChonk-Flash-422B-A24B-Preview` (`422.1B` total / `24.1B` active, `36` Latent MoE layers in native lossless `MXFP4 -> K-BFP4` = `218.5 GiB` + `~26–32 GiB` backbone = `~245–252 GiB` fitting 100% in QB2's `373.3 GiB` GDDR6+DDR5 with `~120 GiB` spare RAM, `~85–90%` kernel reuse from `NemoChonk-Nano` + `ds-regen`).
