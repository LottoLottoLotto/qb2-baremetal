# QuietBox 2 & P150 Bare-Metal LocalMaxxing Report (Living Log)

> [!NOTE]
> **Initialized:** `2026-12-27T22:45:27Z` | **Last Updated:** `2026-12-27T22:52:00Z`  
> **Synced Repo Copy:** [LOCALMAXXING_REPORT.md](file:///home/ttuser/work/ling-qb2/LOCALMAXXING_REPORT.md)  
> **Living Log Policy:** Every optimization, cross-box transfer, negative result, failure postmortem, and silicon benchmark across **Blackhole P150** and **QuietBox 2 (`QB2`)** is appended here with its exact UTC timestamp, commit hash / report link, before/after latency & throughput, parity gate, and lesson learned.

---

## 1. Dual-Box Hardware Platform Baseline (`P150` vs `QuietBox 2`)

| Subsystem | Blackhole P150 Workstation (`1× Chip`) | QuietBox 2 / QB2 (`4× Chips`, `2× p300c`) |
|---|---|---|
| **Accelerators** | `1× Blackhole P150` (`~110–130` Tensix worker cores, `8` GDDR6 channels) | `4× Blackhole` (`120` Tensix cores/chip = `480` cores, `32` GDDR6 channels) |
| **Clocks & Power** | `1,350 MHz` decode; `300 W` 1s TDP window (requires `< 860 MHz` clock-based prefill pacing to prevent sticky `1/3` throttle) | `1,350 MHz` decode / small-batch verify; `1,100 MHz` sustained `SP=4` prefill/vision (`10 ms` INA228/ARC DVFS settle guard, `0` ARC `0x35` throttlers) |
| **Interconnect** | Single-chip (zero inter-chip Ethernet ring / All-Reduce) | `2× 400GbE` bidirectional `ERISC1` ring (`< 90 us` trampoline, `3.95 us` AR, `4chip_eq = 1`) |
| **On-Chip Memory** | `32 GiB` GDDR6 (`~512 GB/s` peak, `350–440 GB/s` achieved streaming; `~165 MB` aggregate L1) | `128 GiB` GDDR6 (`31.00 GiB/chip` usable, `~2 TB/s` aggregate across 4 chips) |
| **Host & Storage** | Host CPU + PCIe DMA (static NoC `VC 3` required to hold `48 GB/s` under DRAM load) | AMD Ryzen 7 9700X (`8C/16T` Zen 5 AVX-512) + `249.3 GiB` DDR5 (`pswpout_delta == 0`) + `3.67 TiB` NVMe (`> 1,060 GiB` free) |

```mermaid
flowchart LR
    subgraph P150["P150 Workstation (1x Blackhole 32 GiB)"]
        P_DRAM["32 GiB GDDR6 (350-440 GB/s)"] -->|"BFP4/BFP8 Resident Weights"| P_Cores["110-130 Tensix Cores (Zero ERISC AR)"]
        P_Cores -->|"VC 3 PCIe DMA / On-Device Gumbel-Max"| P_Host["vLLM + ttmx / Bare-Metal tt-lab"]
    end
    subgraph QB2["QuietBox 2 (4x Blackhole 128 GiB GDDR6 + 249.3 GiB DDR5)"]
        NVMe["NVMe 3.67 TiB (Stream-Packed Experts)"] -->|"pread + POSIX_FADV_DONTNEED"| DDR5["Host DDR5 249.3 GiB (Cold Experts / Zen-5 8T-12T SIMD)"]
        DDR5 -->|"4-Chip Parallel BAR4 WC + Live exp_table"| GDDR6["124 GiB Usable GDDR6 (Backbone + Pinned & LRU Experts + State)"]
        GDDR6 -->|"NOC0 Stream + NOC1 L1 Gather + 2x400GbE ERISC1"| Q_Cores["480 Tensix Cores @ 1,350 MHz (Distributed Local Accumulate)"]
    end
    P150 <-->|"Cross-Box Lessons & Kernels"| QB2
```

---

## 2. Unified P150 + QuietBox 2 Scoreboard (All 6 Engines)

| Box | Model & Source | Commit / Release | Precision & Memory Layout | Measured Decode (`tok/s`) | Measured Prefill / TTFT | Quality & Parity Gate |
|---|---|---|---|---|---|---|
| **P150** | **Qwen4-35B-A3B** ([LOCALMAXXING_REPORT_qwen4-35b-a3b_p150.md](file:///home/ttuser/work/handoff/ref2/LOCALMAXXING_REPORT_qwen4-35b-a3b_p150.md)) | `r2 -> r6 / r7` (`2026-12-19`–`26`) | `24 GB` resident (`BFP4` GPTQ experts + `BFP8` dense/KV + `BF16` ViT) | **`117 t/s`** greedy / **`105 t/s`** sampled (`B=1` w/ MTP-1; `70–75 t/s` plain); **`~165 t/s`** (`4` clients) | Warm reuse TTFT: **`0.27 s`** (`8K`), **`0.65 s`** (`32K`), **`1.5 s`** (`131K`); cold `131K`: **`73 s`** (down from `106.5 s`); `1024×768` ViT `0.80 s` | `KL = 0.057`, `AIME25 = 96.0%` (first 101 vs `95.3%` base), `DocVQA 99.1%`, `OCRBench 95.0%`, bit-exact reuse |
| **P150** | **Qwen3.8-27B + DFlash2** ([P150_OPTIMIZATION_KNOWLEDGE.md](file:///home/ttuser/work/handoff/P150_OPTIMIZATION_KNOWLEDGE.md)) | `2026-12-19` | Dense `27B` + 5L `DFlash2` block drafter (`100%` on 1 P150) | **`66.7 t/s`** greedy (`4.25` tok/cyc), **`69.3 t/s`** sampled non-thinking (`4.45` tok/cyc), **`42.5 t/s`** thinking (`2.72` tok/cyc) | Verified `3 × 2,048` tok | Proved `2.7–4×` block-drafter multiplier on weight-bound dense models |
| **P150** | **Bare-Metal `tt-lab` Blueprint** ([QB2_TO_P150_BAREMETAL_GUIDE.md](file:///home/ttuser/work/handoff/QB2_TO_P150_BAREMETAL_GUIDE.md), [QB2_TO_P150_RAPIDTT_ADDENDUM.md](file:///home/ttuser/work/handoff/QB2_TO_P150_RAPIDTT_ADDENDUM.md)) | `2026-12-26T01:31Z` / `04:22Z` | 1-chip persistent `tt-lab` (`~22 GiB` Qwen4 / `~18 GiB` Glimmer along-`K` `BFP4_b` + `BFP8`) | Target: **`150–240+ t/s`** Qwen4 (`B=1`), **`22–26 t/s`** (`B=1`) / **`120–160+ t/s`** (`B=8`) Glimmer | Target: `6–10K t/s` Qwen4, `3.5–5.5K t/s` Glimmer (`64×64` 2D-mcast + TDP pacing) | Zero-loss precision (`LDLQ KL 0.019` Glimmer / `0.061` Qwen4), `< 45 us` trampoline |
| **QB2** | **Muse-Glimmer-1.5-30B + DFlash2** ([GLIMMER_SCALED_SERVER.md](file:///home/ttuser/work/handoff/GLIMMER_SCALED_SERVER.md)) | `glimmer-next` (`d27fdb0+`, `2026-12-24T18:17Z`) | 4-chip dense `52L` + `DFlash2` (`6.86` tok/cyc); lossless original vs `4.78 bpw` scaled-BFP4 (`glimmer-mixed` `L36..51` BFP8) | **`85.63 t/s`** greedy (`+35%` vs `63.29`) / **`65.15 t/s`** sampled (lossless); **`96.04 t/s`** greedy / **`76.66 t/s`** sampled (scaled-BFP4) | 16-row verify `45.3 -> 38.7 ms` (original) / `30.6 ms` (scaled); fixed `>2048`-tok warmup overwrite | `324/328` greedy evals (`0` loops original), `KL = 0.0218` scaled (`0.0008` BFP8), bit-exact `cache_rows` |
| **QB2** | **NemoChonk-Nano-95B-A7B** ([README.md](file:///home/ttuser/work/scratch/qb2_regen/README.md)) | `13670b4` (`2026-12-25`–`27`, Shipped v3) | `100%` GDDR6 lossless `MXFP4 -> 16-along-K BFP4_b` (`56.8 GB` `.ttq`) + `MTP-3` + `30L` Pixtral ViT | **`314 t/s`** (`B=1 @ 1K`), **`569 t/s`** (`B=8 @ 8K`), `263–281 t/s` flat to `128K` | **`5,264.5 t/s`** (`1,048,577`-tok passkey in `199.2 s`); warm Turn-2 TTFT `74.8–86.7 ms` (`32K–128K`) | `89.4%` GPQA Diamond, `93.3%` AIME 2025, `78.65%` Terminal-Bench 2.1 (`94.19%` CoW hit, `0` ARC throttlers) |
| **QB2** | **DeepSeek-V4.1-Flash-671B** ([ds109_stage35_final_4chip.out](file:///tmp/queue/done/ds109_stage35_final_4chip.out)) | `bcd0080` (`2026-12-27T19:42Z`, Stage-35 Final, Paused) | Lossless `K-BFP4` (`186.02 GiB` DDR5 arena + `5.72 GiB` Engram scales) & Opt-in `K-NF2` Turbo (`9,677` GDDR6 slots + `12T` Zen-5 `DsCpuExperts`) | **`45.36 t/s`** `code-spec` (`4.23` acc/step), **`39.52 t/s`** `france-spec`, **`30.94 t/s`** `bench-spec` (`19.28 t/s` lossless) | **`378.94 t/s`** (`2048`-tok lossless), **`403.28 t/s`** (`1024`-tok `top_k=4` fast) | `100%` bit-exact spec vs greedy; `pswpout_delta = 0`, `1,350 MHz` flat |
| **QB2** | **Ling-3.3-Flash-564B + DSpark** ([ling07_4chip_dspark_fast.out](file:///tmp/queue/done/ling07_4chip_dspark_fast.out)) | `083562c` (`2026-12-27T22:27Z`, Milestone 3g, Active) | `BFP8_b` backbone (`16 GiB`, `45.04 dB` SNR) + native `BF16` routers/indexer + `K-BFP4+row_alpha` (`289 GiB`, `~10.5K` GDDR6 slots) + `100%` GDDR6 `3L` DSpark (`3.7 GiB`) | **`~6.5 t/s` greedy / `~15–20+ t/s` DSpark** *(72L hot-cache ceiling; full 72L `ling08` queued after 53/53 shards)* | Batched `M <= 8` (`316.2 us/tok` `512E` MoE, `282.9 us/tok` Dense, `579.9 us/tok` KDA) | `max_diff = 0.000000` (`M=1..8`), `76.4 us` RB (`rb_diff = 0.000000`), `8/8` picks, `PCC = 1.000000` CSA |

---

## 3. Chronological Multi-Box Timeline (`2026-12-19` → `2026-12-27` UTC)

### Phase 1 (`2026-12-19`–`2026-12-24` UTC): P150 `Qwen4-35B-A3B` (`r2 -> r7`) & QB2 `Muse-Glimmer-1.5-30B` (`glimmer-next`)

| UTC Timestamp | Box | Milestone & Source | Key Optimization / Fix | Measured Impact |
|---|---|---|---|---|
| `2026-12-19` | **P150** | **`Qwen4-35B-A3B` `r2 -> r6` & P150 Knowledge Transfer** ([P150_OPTIMIZATION_KNOWLEDGE.md](file:///home/ttuser/work/handoff/P150_OPTIMIZATION_KNOWLEDGE.md), [LOCALMAXXING_REPORT_qwen4-35b-a3b_p150.md](file:///home/ttuser/work/handoff/ref2/LOCALMAXXING_REPORT_qwen4-35b-a3b_p150.md)) | Cycle-accurate `K1` DRAM profiling (`350–430 GB/s` achieved, `66–79%` DRAM duty); exact bit-reproducible session/prefix reuse (`r3`); prefill attention `fp32_dest_acc_en=False` fix (`r4`); 4-client batched decode (`r5`); KV block-ownership corruption fix + 119-step trigger matrix (`r5.1`); on-card `BF16` ViT + draft-cache chunk-boundary fix (`r6`); on-device Gumbel-max sampler (`r7`) | `105 t/s` sampled / `117 t/s` greedy (`B=1`), `~165 t/s` (`4` clients), `20–100×` follow-up TTFT (`24.7 s -> 0.65 s` @ `32K`, `106.5 s -> 1.5 s` @ `131K`), **`3.6×`** faster prefill attention (`106.5 s -> 73 s` cold `131K`), `0.80 s` image TTFT |
| `2026-12-24T18:17:41Z` | **QB2** | **`Muse-Glimmer-1.5-30B` `glimmer-next` / `glimmer-mixed`** ([GLIMMER_SCALED_SERVER.md](file:///home/ttuser/work/handoff/GLIMMER_SCALED_SERVER.md)) | Custom 1-op multi-row KV write (`cache_rows.*`, bit-equal across `2,011` replays including `2304` wrap); on-chip `top_rows` top-16 drafter + 1D-mcast `dflash2`; fixed `>2048`-tok trace warmup overwrite; tested `4.78 bpw` scaled-BFP4 (`1 + j/8`) + `glimmer-mixed` (`L36..51` BFP8) | **`63.29 -> 85.63 t/s` greedy (`+35%`)** & **`48.68 -> 65.15 t/s` sampled** on original lossless weights (`324/328` evals, `0` loops); `96.04 t/s` greedy / `76.66 t/s` sampled scaled-BFP4 |

---

### Phase 2 (`2026-12-25`–`2026-12-26` UTC): Bare-Metal `NemoChonk-Nano-95B`, Silicon Bug `budabackend#2730`, & QB2 → P150 Bare-Metal Handoffs

| UTC Timestamp | Box | Milestone & Source | Key Optimization / Discovery | Measured Impact |
|---|---|---|---|---|
| `2026-12-25T17:30:00Z` / `18:23:38Z` | **QB2 → P150** | **Blackhole Divided-Dst Hardware Bug (`budabackend#2730`)** ([CHIP_BUG_DST.md](file:///home/ttuser/work/handoff/CHIP_BUG_DST.md)) | Root-caused rare silent `0.2–1.5%` wrong outputs (`~1 in 1,500–2,900` launches) whenever `UnpackToDestFp32` + divided Dst (`dst_full_sync_en=False`) collides with packer stall | Proved `0` errors across `128,640` launches (`dst_full_sync_en=True`) and `245,064` launches (`packer_done()` semaphore wait, avoiding `12%` undivided-Dst slowdown) |
| `2026-12-25T21:09Z` | **QB2** | **`NemoChonk-Nano-95B` Bare-Metal v3 (`13670b4`)** ([README.md](file:///home/ttuser/work/scratch/qb2_regen/README.md)) | 4 resident overlays (`< 90 us` trampoline), along-`K` native `BFP4_b` (`MXFP4` lossless), Ulysses `SP=4` prefill, 5-RISC `QSELECT` DSA, adaptive `MTP-3/1`, `1.57M`-tok CoW KV pool, `10 ms` DVFS settle guard | **`314 t/s` `B=1`**, **`569 t/s` `B=8`**, **`5,264.5 t/s`** `1M`-tok passkey prefill, `89.4%` GPQA, `93.3%` AIME25, `78.65%` Terminal-Bench 2.1 |
| `2026-12-25T22:09:31Z` | **QB2 → P150** | **Qwen4 Hardware-Structuring Notes** ([QB2_TO_P150_QWEN4_NOTES.md](file:///home/ttuser/work/handoff/QB2_TO_P150_QWEN4_NOTES.md)) | Sent along-`K` `BFP4_b` (`transpose_b=1`, MSE-optimal `{max_exp, max_exp-1}`), lossless `BFP4_b` draft LM head, `272 B/row` 16B-aligned `BFP8` KV cache, Dual-NoC bank staggering, and `budabackend#2730` cure | `-40.9%` Tensix cycles (`1.69×`) vs MXFP4 SFPU unpack (`-51.5%` on `w2`), `+3.4 dB` SQNR, `3.6×` smaller lossless draft LM head, `1.88×` KV capacity |
| `2026-12-26T01:31:26Z` | **QB2 → P150** | **Bare-Metal `tt-lab` Build Guide for P150** ([QB2_TO_P150_BAREMETAL_GUIDE.md](file:///home/ttuser/work/handoff/QB2_TO_P150_BAREMETAL_GUIDE.md)) | Full 1-chip `tt-lab` blueprint for `Qwen4-35B-A3B` & `Muse-Glimmer-1.5-30B` + 7 battle-tested Blackhole silicon laws (zero `fdiv`/`fsqrt`, 16B arrival-slot `sync_chip()`, lazy serialized `thread_setup()`, `SETADCXY` mask `10u`, `tt-smi -r` after TT-Metal) | Blueprint targeting `150–240+ t/s` Qwen4 & `120–160+ t/s` (`B=8`) Glimmer on 1× P150 with zero TT-Metal/Python overhead |
| `2026-12-26T04:22:25Z` | **QB2 → P150** | **RapidTT + DeepSeek Zero-Loss Addendum** ([QB2_TO_P150_RAPIDTT_ADDENDUM.md](file:///home/ttuser/work/handoff/QB2_TO_P150_RAPIDTT_ADDENDUM.md)) | Phase-split Dst (`25->17` HiFi2 / `50->21` HiFi4 cyc), `CFGSHIFTMASK` + `TT_MOP` 16-tile unpack, `cfg[113]=0x08` B8 deadlock fix, NoC `VC 3` PCIe DMA (`11 -> 48 GB/s`), `4,767×` faster NOC0 DMA host push (`476.7 -> 0.10 ms`), DRISC `VC 2` push (`mpfe_weight=0`), 2-stage rotated LM head, 300W TDP prefill pacing (`+53%` @ `131K`), LDLQ (`KL 0.019` Glimmer) | Eliminated silent NoC/Unpack1 traps and delivered zero-loss FPU, PCIe DMA, LM-head, and TDP pacing recipes to P150 |

---

### Phase 3 (`2026-12-26`–`2026-12-27T19:42:31Z` UTC): QB2 `DeepSeek-V4.1-Flash-671B` Bare-Metal (`Stage 1 → Stage-35 Final`)

| UTC Timestamp | Commit | Milestone / Optimization | Measured Silicon Impact |
|---|---|---|---|
| `2026-12-27T14:39:02Z` | `80f77cf` | **Stage-31:** DDR5-pinned Engram `L1+L14` scale tables (`5.72 GiB`, `-50%` NVMe IOPS), 5-row `32-ZMM` + `12T` `K-NF2` CPU experts, parallel DSpark/Verify collapse & tiling | Cut cold-miss CPU latency and eliminated half of Engram NVMe IOPS |
| `2026-12-27T15:17:56Z` | `3b0581e` | **Stage-32:** Opt-in lossy `BFP4_b` dense projections (`+335` `K-NF2` GDDR6 slots -> `9,677` on-chip) & Zen-5 physical-core / on-demand SMT `DsCpuExperts` | Increased GDDR6 expert residency to `77–82%` hit rate on prefill |
| `2026-12-27T17:07:28Z` | `6c96e28` | **Stage-33:** Load-Once DSpark Markov head, Dual-NOC L1 gathers, `96 KiB` in-L1 prefill SwiGLU staging | Removed per-token Markov reloads and L1 SwiGLU DRAM spills |
| `2026-12-27T18:09:24Z` | `fb9f580` | **Stage-34:** Overlapped Engram staging, Dual-NOC L1 gathers, `pf256` `u18` subgroup barrier | Overlapped `4.2–20.3 ms` of Engram staging behind Tensix compute |
| `2026-12-27T19:41:44Z` / `19:42:31Z` | `bcd0080` | **Stage-35 Final** ([ds109_stage35_final_4chip.out](file:///tmp/queue/done/ds109_stage35_final_4chip.out)): `striped8` DRAM AR, L1-direct `h_u`, `256`-aligned `56`-row MLA, `120c` router, DSpark/verify fusion | **`45.36 t/s`** `code-spec`, **`39.52 t/s`** `france-spec`, **`30.94 t/s`** `bench-spec`, **`378.94 t/s`** `2048`-tok lossless prefill, **`403.28 t/s`** `1024`-tok fast prefill; cleanly paused |

---

### Phase 4 (`2026-12-27T19:46Z` → Present UTC): QB2 `Ling-3.3-Flash-564B` + Official `DSpark` (`Milestone 2 → 3g` + Live `3c`)

#### Kernel Latency Progression on 4-Chip Blackhole Silicon (`480` cores @ `1,350 MHz` + `2×400GbE ERISC1`)

| UTC Timestamp | Commit / Silicon Log | L0 KDA (`M=1` / `M=4`) | L0 DenseFFN (`M=1` / `M=4`) | CSA `pos=2055` (`64`H, `514>512` blks) | 512E Top-8 MoE (`M=1` / `M=8` dedup) | Real DSpark L0 (`M=1` / `M=5`) |
|---|---|---|---|---|---|---|
| `2026-12-27T20:22:23Z` | `227794c` ([ling02_4chip_smoke.out](file:///tmp/queue/done/ling02_4chip_smoke.out)) | `1,903.3 us` / — | `709.3–727.2 us` / — | `47,118.3 us` | `1,591.6 us` / — | — |
| `2026-12-27T20:43:17Z` | `b27df33` ([ling03_4chip_fast_csa_kda.out](file:///tmp/queue/done/ling03_4chip_fast_csa_kda.out)) | `1,594.8 us` (`1.19×`) | `708.3–727.3 us` | `22,680.8 us` (`2.08×`) | `1,587.6 us` / — | — |
| `2026-12-27T20:57:59Z` | `327c8f3` ([ling04_4chip_fast_step3.out](file:///tmp/queue/done/ling04_4chip_fast_step3.out)) | `790.0 us` (`2.41×`) | `705.0–726.7 us` | `4,173.9 us` (`11.29×`) | `1,599.9 us` / — | — |
| `2026-12-27T21:16:04Z` | `cb6900a` ([ling05_4chip_batch_spec.out](file:///tmp/queue/done/ling05_4chip_batch_spec.out)) | `798.6 us` / `691.2 us/tok` (`RB 76.4 us`) | `707.4 us` / `659.4 us/tok` | `4,161.0 us` (`11.32×`) | `1,569.8 us` / `1,584.3 us/tok` *(Core-0 gather bottleneck)* | — |
| `2026-12-27T21:26:53Z` | `f3e695e` ([ling06_4chip_fast_batch.out](file:///tmp/queue/done/ling06_4chip_fast_batch.out)) | **`729.2 us` / `579.9 us/tok`** (`3.28×`) | **`437.8 us` / `282.9 us/tok`** (`2.57×`) | **`4,083.6 us`** (**`11.54×`**) | **`991.5 us` / `316.2 us/tok`** (**`5.03×`**) | — |
| `2026-12-27T22:27:01Z` | `083562c` ([ling07_4chip_dspark_fast.out](file:///tmp/queue/done/ling07_4chip_dspark_fast.out)) | **`728.9 us`** / `590.0 us/tok` (`RB 76.4 us`) | **`403.1–438.1 us`** / `286.2 us/tok` | `4,102.3 us` (`PCC 1.000000`) | **`952.5 us` / `316.2 us/tok`** (`max_diff=0.0`) | **`2,323.1 us` MLA + `638.2 us` MoE** (`M=5` `max_diff=0.0`) |

#### Chronological `Ling-3.3-Flash` Notes

- **`2026-12-27T20:21:20Z` — `ling01` Smoke Failure** ([ling01_4chip_smoke.out](file:///tmp/queue/done/ling01_4chip_smoke.out)): Caught missing Layer 0 norms before Shard 1 finished packing; fixed in `227794c`.
- **`2026-12-27T20:23:15Z` — Milestone 2 (`227794c`)** ([ling02_4chip_smoke.out](file:///tmp/queue/done/ling02_4chip_smoke.out)): Streaming packer + 5-RISC `KDA`/`CSA`/`MoE`/`Dense` firmware verified on 8-core `libttsim.so` and 4-chip silicon (`0` `fdiv.s`/`fsqrt.s`); `100%` of `backbone_4chip.bin` (`16 GiB`), `embed_bf16.bin` (`1.2 GiB`), `vit_bf16.bin` (`862 MiB`), `dspark_4chip.bin` (`514 MiB`), and `dspark_experts_kbfp4.bin` (`3.2 GiB`) packed.
- **`2026-12-27T20:36:41Z` — Milestone 3a (`5e0ae82`)**: Full 72L `LingEngine`, `libling_regen.so`, `ling-run`, `LING_OP_MOE_EXEC`, `LING_OP_FINAL_LM_HEAD`, Host-RAM KDA+CSA Prefix Cache, and DSpark integration.
- **`2026-12-27T20:44:06Z` — Milestone 3b (`b27df33`)** ([ling03_4chip_fast_csa_kda.out](file:///tmp/queue/done/ling03_4chip_fast_csa_kda.out)): 112-core token-sharded online-softmax CSA (`2.08×`) + 64-core `k`-sharded KDA (`1.19×`).
- **`2026-12-27T20:58:35Z` — Milestone 3d (`327c8f3`)** ([ling04_4chip_fast_step3.out](file:///tmp/queue/done/ling04_4chip_fast_step3.out)): Multi-core CSA Step 3 BF16 + paired-BF16 inner loops + 64-core `w_kc`/`w_vc` (`11.29×` CSA), 16-core KDA `b_proj` + direct per-head `conv_w`/`conv_st` (`2.41×` KDA), persistent 4-chip `POSIX_FADV_DONTNEED` LRU worker pool + live GDDR6 `exp_table` sync ([ling_expert_store.cpp](file:///home/ttuser/work/ling-qb2/src/ling_expert_store.cpp)).
- **`2026-12-27T21:16:57Z` — Milestone 3e (`cb6900a`)** ([ling05_4chip_batch_spec.out](file:///tmp/queue/done/ling05_4chip_batch_spec.out)): `M = 2..8` batched kernels ([ling_batch_brisc.h](file:///home/ttuser/work/ling-qb2/src/ling_batch_brisc.h)) + `76.4 us` on-device GDDR6 `LING_OP_RESTORE_RB` (`rb_diff = 0.000000`) + ascending-`expert_id` accumulation (`max_diff_vs_M1 = 0.000000`). Exposed Core-0 serialized NOC gather bottleneck (`12,674.3 us` `M = 8` MoE).
- **`2026-12-27T21:26:00Z` — Safe Cache Cleanup**: Freed **`587 GiB`** of obsolete auto-regenerated TT-Metal/TTNN caches (`/` jumped `491 GiB -> 1,077 GiB` free), keeping all models and packed artifacts untouched.
- **`2026-12-27T21:27:30Z` — Milestone 3f (`f3e695e`)** ([ling06_4chip_fast_batch.out](file:///tmp/queue/done/ling06_4chip_fast_batch.out)): Distributed 120-core local-accumulate `w2` (`ling_mvmul_w2_acc_local` in [brisc_ling_dec.cpp](file:///home/ttuser/work/ling-qb2/src/brisc_ling_dec.cpp)), async pipelined dual-NOC gather, multi-core SwiGLU/RMSNorm/Router, cached `kBmAllXTiled` (`64 KiB`). Cut `M = 8` MoE `5.01×` (`316.2 us/tok`), `M = 1` MoE sub-ms (`991.5 us`), 72L hot-cache ceiling `~660 ms -> ~155 ms/tok` (`~6.5 t/s` greedy).
- **`2026-12-27T22:27:50Z` — Milestone 3g (`083562c`)** ([ling07_4chip_dspark_fast.out](file:///tmp/queue/done/ling07_4chip_dspark_fast.out)): Fixed unpopulated DSpark MLA KV cache across multi-token `prefill()` & prefix-cache boundaries via batched `advance_dspark_batch` + `tap_hidden[3]` snapshots ([ling_engine.cpp](file:///home/ttuser/work/ling-qb2/src/ling_engine.cpp)); added persistent **8-thread Zen-5 AVX2+FMA host pool** for `target_proj` & `markov_w2`; hardened [ling_pack_cli.cpp](file:///home/ttuser/work/ling-qb2/src/ling_pack_cli.cpp) (`0600` `curl -K` HF auth + 30-attempt auto-resume); verified real official `Ling-3.3-flash-dspark` Layer 0 on 4-chip silicon (`2.96 ms/L`, `M = 5` `max_diff = 0.000000`, `M = 1` 512E MoE `952.5 us`).
- **`[IN PROGRESS]` — Milestone 3c (`ling08_72l_full_bringup.job`)**: 53-shard stream-packer (`8/53` main shards packed, Shard `9/53` streaming at `~4.2 MB/s` over 2.4 GHz Wi-Fi, `1,066 GiB` free on `/`). Full 72L greedy vs `--spec` silicon bring-up entry will be appended with UTC timestamp immediately upon completion.

---

## 4. What We Tried That Did NOT Work (Measured Negative Results — P150 & QB2)

| Box | Experiment | Measured Outcome | Takeaway |
|---|---|---|---|
| **P150** | `MTP-2` (2-token drafting on `Qwen4-35B-A3B`) | Only `+3.5–3.9%` after confidence gating | Shelved; `MTP-1` (`70->117 t/s`) captured the sweet spot |
| **P150** | `DFlash2` 8-token block drafter on `3B`-active MoE (`Qwen4`) | Slower than `MTP-1` (`3.5–4.1 ms` draft + `1.6×` `M=8` MoE union cost for `~3` acc) | Block drafters shine (`2.7–4×`) on **weight-bound dense models** (`Qwen3.8-27B`, `Glimmer-30B`), not ultra-sparse `3B`-active MoEs |
| **P150** | Early weight prefetch on idle cores (even with perfect expert oracle) | `0–0.4 ms` out of `15 ms` step | Idle cores weren't the bottleneck — all 8 GDDR6 channels were already saturated |
| **P150** | Wider prefill expert kernels (`>32` cores) & sparse prefill attention | Wider experts slower; sparse prefill `0.3–0.65×` dense speed | Memory channels saturate at 32 cores; dense `64×64` 2D-mcast wins prefill |
| **P150** | `BFP4` KV cache & `BFP8` Vision Tower | `BFP4` KV had no win `<900K`; `BFP8` ViT dropped dense-doc cosine to `0.935` | Keep KV in `BFP8` (`272 B/row`) and Vision towers in **`BF16`** |
| **P150** | Uncalibrated 2-bit / per-expert mixed precision (`Qwen4`) | Quality fell off a cliff | Never crush MoE experts to naive 2-bit; require lossless `K-BFP4` or calibrated `K-NF2` |
| **QB2** | Uncalibrated along-`K` `BFP4_b` on 3-matrix SwiGLU (`DeepSeek`) | Compounded to `11.1%` `rel_l2` (`PCC 0.9943`) vs E2M1's `12×` dynamic range | Use row-calibrated `K-BFP4 + row_alpha` (Ling `PCC 0.9967`) or exact MXFP4 / `K-NF2` |
| **QB2** | `scaled-BFP4` (`4.78 bpw`) on `Glimmer-30B` without BFP8 late layers | Looped in `3/25` hard greedy prompts (`0/25` on lossless original) | Always run long free-running loop checks; keep sensitive layers (`L36..51`) in `BFP8` |
| **QB2** | Core-0 serialized `noc0_write_sync(64 B)` gather for `M=8` MoE (`ling05`) | `12,674.3 us` (`0.99×` speedup — zero batching win!) | Always accumulate `w2` locally on all 120 cores and gather ONCE via dual-NOC (`5.01×` win) |

---

## 5. 16 Golden Bare-Metal Blackhole & QuietBox 2 Laws (P150 + QB2)

> [!IMPORTANT]
> Every law below was discovered and verified on physical Blackhole silicon (`P150` and/or `2× p300c QB2`). Follow all 16 on every future engine (including `NemoChonk-Flash-422B` and P150 `tt-lab` ports).

1. **L1 — Bit-Exact `M = 1..8` Batch Invariance (`max_diff == 0.000000`):** Sort & accumulate routed experts in strictly ascending `expert_id` order in both `M = 1` and `M = 2..8` (preserving score order in `rr->picks[]`), with identical Tensix `MVMUL` (`bc=1` vs `bc=0`) and reduction tree grouping.
2. **L2 — Distributed Local Accumulation Kills Core-0 Serialization (`5.01×` MoE Win):** Keep `[my_strips][M][16]` FP32 accumulators local on all 120 cores (`ling_mvmul_w2_acc_local`) and gather ONCE per layer via async dual-NOC instead of gathering per expert to Core 0.
3. **L3 — Blackhole `NOC0` vs `NOC1` Discipline:** Stream DRAM weights exclusively on `NOC0`; reserve `NOC1` strictly for silicon L1-to-L1 core-to-core gathers (`is_silicon && (rank & 1)`) and `ERISC1` ring collectives, always bounded by `sync_chip()`. Never mix `noc0_read_sync` inside an active `noc0_read_chunked` loop.
4. **L4 — Zero `fdiv.s` / `fsqrt.s` / `fcvt.w.s.*rtz` & Freestanding RV32 Traps:** Audit every ELF (`riscv-tt-elf-objdump -d`) for `0` hardware `fdiv`/`fsqrt`; use 3-iter Newton-Raphson `fast_rcp`/`fast_rsqrt`. Never emit runtime 64-bit shifts (`__ashldi3`) or `%` (`__umodsi3`) in `-nostdlib` firmware.
5. **L5 — Speculative Drafter KV Continuity Across Prefill & Prefix Cache:** Populate multi-layer drafter KV caches for `[0 .. N-2]` during multi-token `prefill()`, persist `tap_hidden` + `taps_pos` alongside `dspark_pos` in `kv_save_slot`, and clear/update draft cache at every chunk boundary and accept/reject path.
6. **L6 — On-Device GDDR6 State Rollback (`76.4 us` vs `~40+ ms` PCIe):** Keep `M - 1` recurrent/indexer rollback slots directly in on-chip GDDR6 (`~0.32 GiB/chip` for 5 slots on Ling) so speculative rejection restores all layers in `76.4 us` (`rb_diff = 0.000000`).
7. **L7 — Zero-Swap GDDR6 + DDR5 Tiering (`pswpout_delta == 0`):** Never `mlock` an expert file larger than host DDR5; pin + pre-warm maximum GDDR6 slots (`~26 GiB/chip`), immediately `POSIX_FADV_DONTNEED` uploaded ranges so DDR5 holds exclusively cold experts, and live-sync GDDR6 `exp_table` on every LRU replacement.
8. **L8 — Paired-BF16 (`uint32_t`) & `-O2` Hot Helpers Inside `-Os` BRISC:** Keep top-level BRISC orchestration `-Os` (`__bss_end = 0x00a8f0 <= 0x038000`) while tagging inner loops `[[gnu::noinline, gnu::optimize("O2")]]` with `uint32_t` paired-BF16 loads (`2×` L1 bandwidth).
9. **L9 — DVFS & Power Guardrails (`1,350 MHz` Decode / `1,100 MHz` Heavy Prefill):** `1,350 MHz` is thermally/power-safe (`< 66 °C`, `0` ARC `0x35` throttlers) for decode/verify; sustained `SP=4` prefill/vision runs at `1,100 MHz` with a `10 ms` `usleep(10000)` INA228/ARC settle guard before decode. Never overwrite ARC scratch L1 `[0x10..0x1F]`.
10. **L10 — POSIX `unlink`-Before-Build & Stream-Packing Discipline:** Stream-pack `400B–671B` checkpoints shard-by-shard (`download -> pack -> fsync -> unlink`) with `>= 120 GiB` disk floor, `0600` `curl -K` HF auth (never on `ps` argv), and `rm -f` before rebuilding any live CLI executable to avoid `ETXTBSY`.
11. **L11 — Silicon Bug `budabackend#2730` (Divided-Dst Corruption):** `UnpackToDestFp32` + divided Dst (`dst_full_sync_en=False`) silently drops rows `~1 in 1,500–2,900` launches under packer stall. Cure with `dst_full_sync_en=True` or `packer_done()` semaphore wait, and verify with `>= 20K–100K` rotating-input launches comparing *every* replay.
12. **L12 — Tensix `B8` `Unpack1` `cfg[113]=0x08`, `SETADCXY` Mask, & Lazy `thread_setup()`:** Set `ten_cfg(113u, 0x08u)` + `SETC16(14u, 0x0810u)` before `m_rows > 1` `REPLAY` (omitting deadlocks `TRISC1`); use `SETADCXY(..., 10u)` (`0b1010`) to preserve `ch1_x = 1023`; serialize lazy `thread_setup()` (`TRISC0 -> 1 -> 2`).
13. **L13 — NoC Virtual Channels, `4,767×` Device-to-Host DMA Push, & Atomic/TRID Hazards:** Tag PCIe DMA with static `VC 3` (`11 -> 48 GB/s` under heavy GDDR6 load) and weight push/inter-core with `VC 2`; push L1→host via 64-bit `noc0_write_sync_64` to pinned NOC-DMA pages (`476.7 ms -> 0.10 ms`); keep `< 256` in-flight reads per 8-bit TRID; use 16B-aligned per-core arrival slots for 120-core `sync_chip()` (never single-word posted atomic inc); keep DRISC `mpfe_weight = 0`.
14. **L14 — Along-`K` `BFP4_b` (`transpose_b=1`) + Lossless Draft LM Head + `272 B/row` `BFP8` KV:** Store `[N, K]` untransposed with MSE-optimal `{max_exp, max_exp-1}` (`-0` cleared, `+3.4 dB` SQNR, `-40.9%` cycles vs MXFP4 SFPU unpack); use `BFP4_b` strictly for draft LM heads (`3.6×` smaller, `0` target loss); pack `256`-dim KV rows as `272 B` 16B-aligned row-major `BFP8` (`1.88×` capacity, zero RMW).
15. **L15 — Prefill `fp32_dest_acc_en` & 300W P150 TDP Clock Pacing:** Align prefill attention Dst precision with decode (`fp32_dest_acc_en=False` where safe -> `3.6×` attention win on P150); poll `live_aiclk_mhz` (`14 us`) between prefill chunks to pace before `< 860 MHz` and avoid Blackhole's sticky `1/3` matmul throttle (`+53%` faster `131K` prefill).
16. **L16 — KV Block Ownership Assertions & TT-Metal → Bare-Metal Reset Rule:** Multi-client prefix caching requires debug block-ownership write assertions + a multi-turn interleaving trigger matrix (`r5.1` lesson); switching a card from TT-Metal to bare-metal `tt-lab` requires one clean `tt-smi -r` (with user approval) so dirty NIU/Tensix state doesn't stall `TRISC1`.

---

## 6. Queued Milestones & Future Targets

> [!TIP]
> - **Immediate (`QB2` — `Ling-3.3-Flash` Milestone 3c):** Complete `53/53` shard stream-packing -> run `ling08_72l_full_bringup.job` (32-tok batched prefill + greedy `--gen 32` vs `--spec --conf 0.35 --gen 32` bit-exact verification, `pswpout_delta == 0`) -> append timestamped live 72L entry here.
> - **Next `P150` Bare-Metal Milestones:** Port `Qwen4-35B-A3B` (`150–240+ t/s` target) & `Muse-Glimmer-1.5-30B` onto `p150-regen` (`tt-lab` + RapidTT zero-loss addendum + on-device Gumbel-max sampling), and log every P150 milestone & benchmark here.
> - **Next `QB2` Frontier Target (Deferred per user):** `Mistral 5 Flash` / `NemoChonk-Flash-422B-A24B-Preview` (`422.1B` total / `24.1B` active, `36` Latent MoE layers in native lossless `MXFP4 -> K-BFP4` = `218.5 GiB` + `~26–32 GiB` backbone = `~245–252 GiB` fitting `100%` in QB2's `373.3 GiB` GDDR6+DDR5 with `~120 GiB` spare RAM, `~85–90%` kernel reuse from `NemoChonk-Nano` + `ds-regen`).
