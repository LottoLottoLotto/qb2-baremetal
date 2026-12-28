# QuietBox 2 & P150 LocalMaxxing — Daily Debrief Log

> [!NOTE]
> **Last Updated:** `2026-12-28T14:22:00Z` | **GitHub Hub:** [`LottoLottoLotto/qb2-baremetal`](https://github.com/LottoLottoLotto/qb2-baremetal) | **Published LocalMaxxing Report (`cmy6gu9e8001rrx01rncc13dd`):** [localmaxxing.com](https://www.localmaxxing.com/en/models/inclusionAI/Ling-3.3-flash/reports/cmy6gu9e8001rrx01rncc13dd)  
> **Format Rule:** One concise Daily Debrief per calendar day (`3–5` bullets, updated in-place daily as new runs land; kept `< 150` lines).

---

## 1. Live Scoreboard (`P150` 1-Chip & `QuietBox 2` 4-Chip)

| Box | Model & Versioned Build Links (GitHub + HF) | Headline Speeds & Quality |
|---|---|---|
| **P150** | **Qwen4-35B-A3B (`r7.2`)** ([GH](https://github.com/LottoLottoLotto/tt-model-bundles) · [HF](https://huggingface.co/Lottolabs/Qwen4-35B-A3B-TT-Mixed-BFP4-BFP8-P150-tt-model)) | **`117 t/s`** greedy / **`105 t/s`** sampled (`B=1`, `165 t/s` 4-client), `0.65 s` `32K` reuse TTFT, `AIME25 96.0%`, `DocVQA 99.1%` |
| **P150** | **Qwen3.8-27B + DFlash2** ([GH](https://github.com/LottoLottoLotto/tt-model-bundles) · [HF](https://huggingface.co/Lottolabs/Qwen3.8-27B-TT-Mixed-BFP4-BFP8-P150-tt-model)) | **`66.7 t/s`** greedy / **`69.3 t/s`** sampled (`4.45` tok/cyc — `4×` dense block-draft win) |
| **QB2** | **NemoChonk-Nano-95B (`v3.1.0` Release)** ([GH](https://github.com/LottoLottoLotto/qb2-baremetal/releases/tag/v3.1.0-nemochonk-nano-95b) · [HF](https://huggingface.co/Lottolabs/NemoChonk-Nano-95B-A7B-Preview-TT-Mixed-BFP4-BFP8-QB2-tt-model) · [Matrix](https://www.localmaxxing.com/en/inference-benchmarks/cmy6twxdm00qkm601x3piwdp9)) | **Live `lmx` HTTP:** **`11,836 t/s`** 4K prefill (`345 ms` TTFT), **`284.3 t/s`** `Verified` `code-v1` `B=1`, **`1,031.8 t/s`** `B=8` code agg, **`500.3 t/s`** `B=8` sustained 30s prose (`471.4 t/s` @ `32K`); **Direct CLI:** **`301.6 t/s`** `B=1 R=4` / **`1,520 t/s`** `B=8 R=2` / **`14,042 t/s`** 4K prefill |
| **QB2** | **Muse-Glimmer-1.5-30B (`v0.2.0-exp`)** ([GH](https://github.com/LottoLottoLotto/qb2-baremetal/releases/tag/v0.2.0-exp-glimmer-1.5-30b) · [HF](https://huggingface.co/Lottolabs/Muse-Glimmer-1.5-30B-TT-QB2-Experimental)) | **`85.6 t/s`** lossless (`+35%`, `324/328` evals, `0` loops) / **`96.0 t/s`** scaled-BFP4 |
| **QB2** | **DeepSeek-V4.1-Flash-671B (`v0.35.0-exp`)** ([GH](https://github.com/LottoLottoLotto/qb2-baremetal/releases/tag/v0.35.0-exp-deepseek-v4.1-flash) · [HF](https://huggingface.co/Lottolabs/DeepSeek-V4.1-Flash-TT-Baremetal-QB2-Experimental)) | **`45.4 t/s`** turbo `code-spec` / **`19.3 t/s`** lossless spec, **`379–403 t/s`** prefill (Stage-35 Final, paused) |
| **QB2** | **Ling-3.3-Flash-564B + DSpark (`v0.3m.0-exp`)** ([GH](https://github.com/LottoLottoLotto/qb2-baremetal/releases/tag/v0.3m.0-exp-ling-3.3-flash) · [HF](https://huggingface.co/Lottolabs/Ling-3.3-Flash-TT-Baremetal-QB2-Experimental)) | **5-RISC KDA/CSA + Fused MoE + 1-Launch LM Head (`max_diff=0.0`):** `157K`-vocab LM Head **`495.8 us`** `M=1` (**`1.38 TB/s`** agg) / **`1.02 ms`** `M=5`, 512E MoE **`588–640 us`** `M=1`, CSA **`1.56 ms`** `M=1` (**`2.60×`**), KDA **`623–657 us`**, DSpark L0 **`1.12 ms/L`** `M=1` / **`4.79 ms/L`** chained `M=5` (72L hot **`~95 ms` / `10.5 t/s`** greedy; **`27/53`** shards packed) |

---

## 2. Daily Debriefs

### `2026-12-28` — `NemoChonk-Nano-95B` v3.1.0 Live `lmx` Submissions, GitHub/HF Releases & Ling Milestones 3h–3m (`QB2`)
- **Live LocalMaxxing `lmx` HTTP Submissions (`2× Tenstorrent P300`, `1M` ctx, `--no-prefix-cache`, `pswpout_delta=0`):**
  - **Verified Canonical `code-v1` (`cmy6t4fi500pum601ni3q3yr8`, `verifiedRun: true`):** **`284.3 t/s`** decode (`512` out), `2,391.4 t/s` prefill (`93.0 ms` TTFT).
  - **4K-Prefill `B=1` C++20 Showcase (`cmy6t3mnc00prm601ytdaw4cx`):** **`11,835.9 t/s`** prefill (`4,078` tok, `344.5 ms` TTFT), **`262.0 t/s`** decode (`1,024` out, MTP-3 `tau=2.38`).
  - **Max-Throughput `B=8` Concurrency (`cmy6t513900pxm601drfbtyr7`):** **`1,031.8 t/s`** aggregate decode (**`1,133.3 t/s`** total across 8 streams).
  - **Full 20-Cell `B=1..8 × 0..32K` Matrix ([`cmy6twxdm00qkm601x3piwdp9`](https://www.localmaxxing.com/en/inference-benchmarks/cmy6twxdm00qkm601x3piwdp9), 20/20 `VALID`):** Prefill `11,811 t/s` (`8K`), `10,792 t/s` (`16K`), `9,208 t/s` (`32K`); 30s sustained prose decode `B=8`: `500.3 t/s` (`0`), `487.1 t/s` (`4K`), `478.3 t/s` (`16K`), `471.4 t/s` (`32K`, `-5.8%` across 32K).
- **Public GitHub & Hugging Face Releases Published (Zero Weights / Zero Secrets):** Shipped [`LottoLottoLotto/qb2-baremetal`](https://github.com/LottoLottoLotto/qb2-baremetal/releases) + 4 matching public Hugging Face repos under [`Lottolabs`](https://huggingface.co/Lottolabs): official `v3.1.0` `NemoChonk-Nano-95B` binary tarball & `tt-model` v6 bundle, plus experimental builds for `DeepSeek-V4.1-Flash` (`v0.35.0-exp`), `Ling-3.3-Flash` (`v0.3i.0-exp`), and `Muse-Glimmer-1.5-30B` (`v0.2.0-exp`).
- **Ling-3.3-Flash Milestones 3h → 3m (`a00dcf2` → `v0.3m.0-exp`):** Added `M<=32` super-chunk prefill, 8T DDR5 expert pool, Bailing-V3 C++ tokenizer (7/7 exact), `ling-run`/`ling-serve`, **3j** 5-RISC KDA/CSA/Indexer (CSA **`2.60×`** `4,065 → 1,564 us` `M=1` / **`2.63×`** `15,905 → 6,043 us` `M=4`), **3k** 120-core multi-expert fused MoE + Dual-NOC `M=1` gather (512E MoE `1,022 → 588–640 us`), **3l** multi-projection fused KDA/CSA/DenseFFN + BAR4 readback fence + 8T DDR5 warmup, and **3m** 1-launch 120-core distributed local-argmax `157,184`-vocab LM Head (**`495.8 us`** `M=1` [`1.38 TB/s` agg] / **`1,019 us`** `M=5` [`203.8 us/tok`]) + on-device `LING_OP_FORWARD_RANGE` layer chaining (DSpark L0 **`1,117 us/L`** `M=1`, **`4,788 us/L`** chained `M=5`; 72L hot greedy **`~95 ms` [`10.5 t/s`]**, `max_diff_vs_M1 = 0.000000`, `pswpout_delta = 0`).
- **Stream-Packer Progress:** `27/53` main shards packed (`143 GiB` `experts_kbfp4.bin`, `952 GiB` free, Shard `28/53` streaming @ `~4.3 MB/s`) -> automatic `ling08_72l_full_bringup.job` & `v0.4.0-exp` release on completion.

### `2026-12-27` — DeepSeek Stage-35 Closeout & Ling-3.3-Flash Bare-Metal Sprint (`QB2`)
- **DeepSeek-V4.1-Flash Stage-35 Final (`bcd0080`):** Landed `striped8` DRAM AR, `256`-aligned `56`-row MLA, DDR5-pinned Engram scales (`-50%` NVMe IOPS), and overlapped Engram staging (`45.36 t/s` `code-spec`, `403.3 t/s` fast prefill); cleanly paused. Freed **`587 GiB`** of stale TT caches.
- **Ling-3.3-Flash Milestone 2 → 3g (`227794c -> 083562c`):** Cut CSA **`11.5×`** (`47.1 -> 4.08 ms`, `PCC 1.0`), KDA **`2.6×`** (`1.90 -> 0.73 ms`), DenseFFN **`2.6×`** (`727 -> 283 us/tok`), and 512E MoE to **`952.5 us` `M=1` / `316.2 us/tok` `M=8`** (`5.0×`) with **`76.4 us`** on-device GDDR6 rollback and literal `0.000000` `M=1..8` bit-exactness.
- **DSpark Fixes & Silicon Verification:** Fixed unpopulated DSpark MLA KV cache after multi-token `prefill()` / prefix-cache restore via batched `advance_dspark_batch` + `tap_hidden[3]` snapshots, added 8T Zen-5 AVX2+FMA host pool, and verified real DSpark L0 on 4-chip silicon (`M=5` `max_diff=0.0`).

### `2026-12-26` — QB2 → P150 Bare-Metal & RapidTT Zero-Loss Handoff (`QB2` + `P150`)
- Sent P150 bare-metal `tt-lab` blueprint and zero-loss RapidTT addendum targeting `150–240+ t/s` `Qwen4-35B` and `120–160+ t/s` (`B=8`) `Glimmer-30B` on 1× P150.
- Proved static NoC `VC 3` restores PCIe DMA `11 -> 48 GB/s` under heavy GDDR6 load; 64-bit `NOC0` host DMA push is **`4,767×`** faster (`476.7 -> 0.10 ms`) than MMIO `read_l1`; `cfg[113]=0x08` prevents B8 `Unpack1` deadlock; phase-split Dst cuts HiFi2/4 `25->17` / `50->21` cyc; `live_aiclk_mhz` prefill pacing avoids P150's sticky 300W throttle (`+53%` @ `131K`).

### `2026-12-25` — `NemoChonk-Nano-95B` Bare-Metal v3 & Silicon Bug `budabackend#2730` (`QB2` → `P150`)
- Certified `NemoChonk-Nano-95B` v3 (`13670b4`, `314 t/s` `B=1` / `569 t/s` `B=8` / `1.57M`-tok CoW KV pool, `10 ms` DVFS settle guard, `0` ARC throttlers).
- Root-caused & cured Blackhole `budabackend#2730` (`UnpackToDestFp32` + divided Dst silent row drop `~1 in 1,500–2,900` launches); proved along-`K` `BFP4_b` (`transpose_b=1`, MSE `{max_exp, max_exp-1}`) cuts Tensix cycles `-40.9%`.

### `2026-12-19` – `2026-12-24` — P150 `Qwen4-35B` (`r2→r7.2`) & QB2 `Glimmer-30B` (`+35%`)
- **P150 (`Qwen4-35B-A3B`):** Hit `117 t/s` greedy (`105 t/s` sampled), `165 t/s` 4-client, `20–100×` session-reuse TTFT (`0.65 s` @ `32K`), `3.6×` prefill attention speedup (`fp32_dest_acc_en=False`), `r5.1` KV block-ownership gate, on-card `BF16` ViT, `r7` on-device Gumbel-max sampler, and `r7.1/r7.2` FP32 DeltaNet decay fix. Also verified `Qwen3.8-27B + DFlash2` (`69.3 t/s`, `4×` dense win).
- **QB2 (`Muse-Glimmer-1.5-30B`):** `glimmer-next` jumped **`+35%`** lossless (`63.3 -> 85.6 t/s` greedy) via 1-op `cache_rows` KV write + on-chip `top_rows` drafter + `>2048`-tok trace overwrite fix (`96.0 t/s` scaled-BFP4; late layers need `BFP8` to prevent loops).

---

## 3. Top 10 Blackhole Hardware Cheatsheet (`P150` & `QB2`)

1. **Bit-exact batching (`max_diff = 0.0`):** Sort & accumulate routed experts in ascending `expert_id` order for both `M=1` and `M=2..8`.
2. **Local accumulation beats Core-0 gathers (`5×`):** Keep `[my_strips][M][16]` FP32 `w2` accumulators local across 120 cores and gather ONCE via dual-NOC.
3. **`NOC0` vs `NOC1`:** Stream DRAM exclusively on `NOC0`; keep `NOC1` strictly for silicon L1-to-L1 gathers & `ERISC1` ring, bounded by `sync_chip()`.
4. **Zero `fdiv`/`fsqrt` & freestanding RV32:** Audit every ELF for `0` hardware `fdiv`/`fsqrt`; avoid runtime 64-bit shifts (`__ashldi3`) and `%` (`__umodsi3`).
5. **Drafter KV & KV-block safety:** Populate drafter KV during `prefill()`, persist `tap_hidden` in prefix cache, and assert KV block ownership on writes.
6. **Zero-swap tiering & on-device RB:** Keep rollback slots in GDDR6 (`76.4 us`), `POSIX_FADV_DONTNEED` GDDR6-resident ranges only, and live-sync GDDR6 `exp_table`.
7. **Divided-Dst bug (`budabackend#2730`):** Pair `UnpackToDestFp32` with `dst_full_sync_en=True` or `packer_done()` wait; stress-test `>= 20K` rotating replays.
8. **Tensix `B8` & `TRISC` setup:** Set `cfg[113]=0x08` + `SETC16(14, 0x0810)` before `m_rows > 1` `REPLAY`; use `SETADCXY(..., 10u)`; serialize lazy `thread_setup()`.
9. **Fast PCIe DMA & NoC safety:** Pin PCIe DMA on static `VC 3` (`48 GB/s`), push L1→host via 64-bit `noc0_write_sync_64`, keep `< 256` reads/TRID, `mpfe_weight=0`.
10. **Quant & DVFS hygiene:** Use along-`K` `BFP4_b` (`transpose_b=1`, MSE `{max_exp, max_exp-1}`), `272 B/row` `BFP8` KV, `BF16` ViT, `1,350`/`1,100 MHz` + `10 ms` settle, and `tt-smi -r` once when switching TT-Metal -> bare-metal `tt-lab`.
