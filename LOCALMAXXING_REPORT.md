# QuietBox 2 & P150 LocalMaxxing — Daily Debrief Log

> [!NOTE]
> **Last Updated:** `2026-12-28T02:09:00Z` | **Repo Copy:** [LOCALMAXXING_REPORT.md](file:///home/ttuser/work/ling-qb2/LOCALMAXXING_REPORT.md) | **Live LocalMaxxing Draft (`cmy6gu9e8001rrx01rncc13dd`):** [localmaxxing.com](https://www.localmaxxing.com/en/models/inclusionAI/Ling-3.3-flash/reports/cmy6gu9e8001rrx01rncc13dd)  
> **Format Rule:** One concise Daily Debrief per calendar day (`3–5` bullets, updated in-place as daily findings land; kept `< 150` lines).

---

## 1. Live Scoreboard (`P150` 1-Chip & `QuietBox 2` 4-Chip)

| Box | Model & Reference | Headline Speeds & Quality |
|---|---|---|
| **P150** | **Qwen4-35B-A3B (`r6/r7`)** ([LOCALMAXXING_REPORT_qwen4-35b-a3b_p150.md](file:///home/ttuser/work/handoff/ref2/LOCALMAXXING_REPORT_qwen4-35b-a3b_p150.md)) | **`117 t/s`** greedy / **`105 t/s`** sampled (`B=1`, `165 t/s` 4-client), `0.65 s` `32K` reuse TTFT, `AIME25 96.0%`, `DocVQA 99.1%` |
| **P150** | **Qwen3.8-27B + DFlash2** ([P150_OPTIMIZATION_KNOWLEDGE.md](file:///home/ttuser/work/handoff/P150_OPTIMIZATION_KNOWLEDGE.md)) | **`66.7 t/s`** greedy / **`69.3 t/s`** sampled (`4.45` tok/cyc — `4×` dense block-draft win) |
| **QB2** | **Muse-Glimmer-1.5-30B** ([GLIMMER_SCALED_SERVER.md](file:///home/ttuser/work/handoff/GLIMMER_SCALED_SERVER.md)) | **`85.6 t/s`** lossless (`+35%`, `324/328` evals, `0` loops) / **`96.0 t/s`** scaled-BFP4 |
| **QB2** | **NemoChonk-Nano-95B (`13670b4`)** ([README.md](file:///home/ttuser/work/scratch/qb2_regen/README.md)) | **`314 t/s`** `B=1` / **`569 t/s`** `B=8` / **`5,265 t/s`** `1M`-tok passkey, `89.4%` GPQA, `93.3%` AIME25, `78.65%` TB-2.1 |
| **QB2** | **DeepSeek-V4.1-Flash-671B (`bcd0080`)** ([ds109_stage35_final_4chip.out](file:///tmp/queue/done/ds109_stage35_final_4chip.out)) | **`45.4 t/s`** turbo / **`19.3 t/s`** lossless spec, **`379–403 t/s`** prefill (Stage-35 Final, paused) |
| **QB2** | **Ling-3.3-Flash-564B + DSpark (`47a12bf`)** ([ling07b_3h_4chip.out](file:///tmp/queue/done/ling07b_3h_4chip.out)) | **`~6.5 t/s`** greedy / **`~18–25+ t/s`** DSpark hot ceiling (`810 us` DSpark MLA `M=1` [`2.87×`], `3.70 ms` `M=5` [`3.04×`], `323 us/tok` `M=8` MoE; `ling-serve` + Bailing-V3 tokenizer ready; 72L downloading) |

---

## 2. Daily Debriefs

### `2026-12-28` — Ling-3.3-Flash Milestones 3h (`3×` DSpark MLA & Super-Chunk Prefill) & 3i (`ling-serve` + Native Tokenizer) (`QB2`)
- **Milestone 3h Silicon Speedups (`a00dcf2`, [ling07b_3h_4chip.out](file:///tmp/queue/done/ling07b_3h_4chip.out)):** Decoupled 64-core `w_kc`/`w_vc` slicing from `n_sel >= 112`, added Load-Once `M`-row `w_kc`/`w_vc` in batched CSA/DSpark MLA + 6-token ping-pong KV DMA/compute overlap, cutting real DSpark L0 MLA **`2.87×`** at `M=1` (`2,323 -> 810 us`, 3L draft `8.9 -> 4.4 ms`) and **`3.04×`** at `M=5` (`11,260 -> 3,700 us`, saving `22.9 ms` per multi-accept spec cycle), all `max_diff_vs_M1 = 0.000000`, `4chip_eq = 1`, `pswpout_delta = 0`.
- **32-Token Coalesced Super-Chunk Prefill & DDR5 Expert-Store Fix (`a00dcf2`):** Added layer-major `M<=32` prefill with cross-subchunk deduplicated cold-expert fetch, single-token final `LM_HEAD` (`-97%` prefill LM-head work), 8-thread work-stealing BAR4 upload pool, `85/15` pinned/LRU split, and fixed `POSIX_FADV_DONTNEED` to drop only permanently GDDR6-pinned experts (keeping `~218 GiB` unpinned experts hot in `249.3 GiB` DDR5 instead of evicting back to NVMe); simulator 12-tok `8+4` super-chunk verified `PCC = 1.000000`, `max_diff = 0.000000`.
- **Milestone 3i Production Prework (`47a12bf`):** Built & verified native C++20 `LingTokenizer` + Bailing-V3 chat formatter (`test-ling-tokenizer` 7/7 exact round-trip on real `tokenizer.json`), `ling-run` `--prompt`/`--chat`/`--no-think`/`--bench-matrix` modes, `libling_regen.so` tokenizer C API, and `ling-serve` OpenAI HTTP/SSE server (verified `/health`, `/v1/models`, streaming SSE, and multi-turn Host-RAM KDA prefix-cache hits).
- **In Progress:** Self-healing 53-shard packer (`12/53` done, Shard `13/53` @ `~4.0 MB/s` after router 5 GHz drop, `1,042 GiB` free) -> automatic `ling08_72l_full_bringup.job` on completion.

### `2026-12-27` — DeepSeek Stage-35 Closeout & Ling-3.3-Flash Bare-Metal Sprint (`QB2`)
- **DeepSeek-V4.1-Flash Stage-35 Final (`bcd0080`):** Landed `striped8` DRAM AR, `256`-aligned `56`-row MLA, DDR5-pinned Engram scales (`-50%` NVMe IOPS), and overlapped Engram staging (`45.36 t/s` `code-spec`, `403.3 t/s` fast prefill); cleanly paused. Freed **`587 GiB`** of stale TT caches (`1,077 GiB` free on `/`).
- **Ling-3.3-Flash Milestone 2 → 3g (`227794c -> 083562c`, [ling07_4chip_dspark_fast.out](file:///tmp/queue/done/ling07_4chip_dspark_fast.out)):** Cut CSA **`11.5×`** (`47.1 -> 4.08 ms`, `PCC 1.0`), KDA **`2.6×`** (`1.90 -> 0.73 ms`), DenseFFN **`2.6×`** (`727 -> 283 us/tok`), and 512E MoE to **`952.5 us` `M=1` / `316.2 us/tok` `M=8`** (`5.0×` via 120-core local `w2` accumulate + dual-NOC gather) with **`76.4 us`** on-device GDDR6 rollback and literal `0.000000` `M=1..8` bit-exactness.
- **DSpark Fixes & Silicon Verification:** Caught unpopulated DSpark MLA KV cache after multi-token `prefill()` / prefix-cache restore; fixed via batched `advance_dspark_batch` + `tap_hidden[3]` snapshots, added 8T Zen-5 AVX2+FMA host pool, and verified real DSpark L0 on 4-chip silicon (`2.96 ms/L`, `M=5` `max_diff=0.0`).
- **In Progress:** 53-shard stream-packer (`8/53` done, Shard `9/53` streaming at `~4.2 MB/s` Wi-Fi cap) -> `ling08` full 72L bring-up. Scoped `Mistral 5 Flash / NemoChonk-Flash-422B` (`~245 GiB` 100% lossless GDDR6+DDR5 fit on QB2) for later.

### `2026-12-26` — QB2 → P150 Bare-Metal & RapidTT Zero-Loss Handoff (`QB2` + `P150`)
- Sent P150 bare-metal `tt-lab` blueprint ([QB2_TO_P150_BAREMETAL_GUIDE.md](file:///home/ttuser/work/handoff/QB2_TO_P150_BAREMETAL_GUIDE.md)) and zero-loss RapidTT addendum ([QB2_TO_P150_RAPIDTT_ADDENDUM.md](file:///home/ttuser/work/handoff/QB2_TO_P150_RAPIDTT_ADDENDUM.md)) targeting `150–240+ t/s` `Qwen4-35B` and `120–160+ t/s` (`B=8`) `Glimmer-30B` on 1× P150.
- Proved static NoC `VC 3` restores PCIe DMA `11 -> 48 GB/s` under heavy GDDR6 load; 64-bit `NOC0` host DMA push is **`4,767×`** faster (`476.7 -> 0.10 ms`) than MMIO `read_l1`; `cfg[113]=0x08` prevents B8 `Unpack1` deadlock; phase-split Dst cuts HiFi2/4 `25->17` / `50->21` cyc; `live_aiclk_mhz` prefill pacing avoids P150's sticky 300W throttle (`+53%` @ `131K`).

### `2026-12-25` — `NemoChonk-Nano-95B` Bare-Metal v3 & Silicon Bug `budabackend#2730` (`QB2` → `P150`)
- Certified `NemoChonk-Nano-95B` v3 (`13670b4`, `314 t/s` `B=1` / `569 t/s` `B=8` / `1.57M`-tok CoW KV pool, `10 ms` DVFS settle guard, `0` ARC throttlers).
- Root-caused & cured Blackhole `budabackend#2730` (`UnpackToDestFp32` + divided Dst silent row drop `~1 in 1,500–2,900` launches, [CHIP_BUG_DST.md](file:///home/ttuser/work/handoff/CHIP_BUG_DST.md)); proved along-`K` `BFP4_b` (`transpose_b=1`, MSE `{max_exp, max_exp-1}`) cuts Tensix cycles `-40.9%` ([QB2_TO_P150_QWEN4_NOTES.md](file:///home/ttuser/work/handoff/QB2_TO_P150_QWEN4_NOTES.md)).

### `2026-12-19` – `2026-12-24` — P150 `Qwen4-35B` (`r2→r7`) & QB2 `Glimmer-30B` (`+35%`)
- **P150 (`Qwen4-35B-A3B`):** Hit `117 t/s` greedy (`105 t/s` sampled), `165 t/s` 4-client, `20–100×` session-reuse TTFT (`0.65 s` @ `32K`), `3.6×` prefill attention speedup (`fp32_dest_acc_en=False`), `r5.1` KV block-ownership assertion gate, on-card `BF16` ViT, and `r7` on-device Gumbel-max sampler. Also verified `Qwen3.8-27B + DFlash2` (`69.3 t/s`, `4×` dense win).
- **What didn't pay on P150:** `DFlash2`/`MTP-2` on 3B-active MoE, early prefetch on saturated DRAM (`0–0.4 ms`), sparse prefill (`0.3–0.65×`), `BFP8` ViT (`0.935` cosine), naive 2-bit experts.
- **QB2 (`Muse-Glimmer-1.5-30B`):** `glimmer-next` jumped **`+35%`** lossless (`63.3 -> 85.6 t/s` greedy) via 1-op `cache_rows` KV write + on-chip `top_rows` drafter + `>2048`-tok trace overwrite fix (`96.0 t/s` scaled-BFP4; late layers need `BFP8` to prevent loops).

---

## 3. Top 10 Blackhole Hardware Cheatsheet (`P150` & `QB2`)

1. **Bit-exact batching (`max_diff = 0.0`):** Sort & accumulate routed experts in ascending `expert_id` order for both `M=1` and `M=2..8`.
2. **Local accumulation beats Core-0 gathers (`5×`):** Keep `[my_strips][M][16]` FP32 `w2` accumulators local across 120 cores and gather ONCE via dual-NOC.
3. **`NOC0` vs `NOC1`:** Stream DRAM exclusively on `NOC0`; keep `NOC1` strictly for silicon L1-to-L1 gathers & `ERISC1` ring, bounded by `sync_chip()`.
4. **Zero `fdiv`/`fsqrt` & freestanding RV32:** Audit every ELF for `0` hardware `fdiv`/`fsqrt`; avoid runtime 64-bit shifts (`__ashldi3`) and `%` (`__umodsi3`).
5. **Drafter KV & KV-block safety:** Populate drafter KV during `prefill()`, persist `tap_hidden` in prefix cache, and assert KV block ownership on writes.
6. **Zero-swap tiering & on-device RB:** Keep rollback slots in GDDR6 (`76.4 us`), `POSIX_FADV_DONTNEED` GDDR6-resident ranges, and live-sync GDDR6 `exp_table`.
7. **Divided-Dst bug (`budabackend#2730`):** Pair `UnpackToDestFp32` with `dst_full_sync_en=True` or `packer_done()` wait; stress-test `>= 20K` rotating replays.
8. **Tensix `B8` & `TRISC` setup:** Set `cfg[113]=0x08` + `SETC16(14, 0x0810)` before `m_rows > 1` `REPLAY`; use `SETADCXY(..., 10u)`; serialize lazy `thread_setup()`.
9. **Fast PCIe DMA & NoC safety:** Pin PCIe DMA on static `VC 3` (`48 GB/s`), push L1→host via 64-bit `noc0_write_sync_64`, keep `< 256` reads/TRID, `mpfe_weight=0`.
10. **Quant & DVFS hygiene:** Use along-`K` `BFP4_b` (`transpose_b=1`, MSE `{max_exp, max_exp-1}`), `272 B/row` `BFP8` KV, `BF16` ViT, `1,350`/`1,100 MHz` + `10 ms` settle, and `tt-smi -r` once when switching TT-Metal -> bare-metal `tt-lab`.
