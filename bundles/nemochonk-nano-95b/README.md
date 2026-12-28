---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md
base_model:
- mistralai/NemoChonk-Nano-95B-A7B-Preview
pipeline_tag: image-text-to-text
tags:
- blackhole
- nemochonk
- mistral
- quietbox2
- regen
- tenstorrent
- thin
- tt-model-cache
- tt-model-catalog
- tt-model-manager
- multimodal
- moe
tt_model_summary: 569 t/s @ 8k B=8 (314 t/s B=1 @ 1k), 1M ctx, native MTP-3 + 30L Pixtral ViT
---

# NemoChonk-Nano-95B-A7B-Preview (Bare-Metal + MTP-3 + 30L Pixtral ViT) for Blackhole QuietBox 2

Self-contained **bare-metal C++20 inference engine** (`runtime/tt-lab`) for [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (95.2B total / 6.7B active hybrid 32L GDP + 8L DSA Sparse MQA + 512-expert Latent Shortcut MoE + bundled 1L sequential **MTP-3** drafter + 30L Pixtral ViT vision encoder) with **32 embedded Blackhole RISC-V (`BRISC`/`NCRISC`/`TRISC0-2`/`ERISC1`) firmware ELFs** — **zero Python, zero PyTorch, zero TT-Metal, zero Docker, zero JIT warmup** — packaged as a [`tt-model-manager`](https://github.com/tenstorrent/tt-model-manager) **v6 bundle** with complete inspectable C++20 and firmware source in [`extra_code/nemochonk_nano_95b_regen/`](extra_code/nemochonk_nano_95b_regen).

![NemoChonk-Nano-95B-A7B-Preview on Tenstorrent QuietBox 2 — Serving Performance & Quality Evals](assets/summary_comparison_2x2.png)

> **QuietBox 2 (`2× Blackhole p300c`) Release v3.1.0 (`NC-Stage-1` default BFP4 draft LM head, built on `13670b4` — GitHub release [`v3.1.0-nemochonk-nano-95b`](https://github.com/LottoLottoLotto/qb2-baremetal/releases/tag/v3.1.0-nemochonk-nano-95b)):** Measured on physical Tenstorrent QuietBox 2 (`2× p300c`, 4 chips, 480 Tensix cores, 128 GiB GDDR6) running **`1,100 MHz`** Prefill/Vision and **`1,350 MHz`** Decode clocks with a **`10 ms` (`usleep(10000)`)** `Prefill/Vision -> Decode` INA228/ARC settle guard and **`prefill_quantum=4096`** scheduler default. Ships Ulysses `SP=4` `G=8` (`2×8Q`) sparse-attention prefill with `128`-tok cyclic sharding & adaptive `120c` LPT split-KV, zero-padded arbitrary-`C` `SP=4` prefill, lossless on-device Top-64 MTP proposal with 64B split-band readback, 5-RISC `QSELECT` & `subbin256` DSA indexer/masking, dynamic `decode_tail_max=64` at `>= 8K` context, and full `1,048,576`-token serving (`1,572,095` max prompt tokens).

## Quickstart (`tt-model-manager` v6 or Standalone)

**Requirements:** Tenstorrent Blackhole QuietBox 2 (`2× p300c`, 4 chips, KMD `>= 2.11.0`), Linux `x86_64`, and **`~125 GiB` free local disk** (`~59 GiB` upstream Hugging Face safetensors + `~57 GiB` locally converted Performance Mode `.ttq` cache).

- **First-boot native C++ conversion (~90–150 s one-time):** This bundle downloads upstream weights directly from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Option A — zero third-party weight redistribution) and runs a one-time native C++ `tt-lab convert` pass (`[1/4]..[4/4]`) into `~/.cache/tt-model/nemochonk-nano-95b-a7b-preview/<rev>/` using atomic temp files and `flock` locking.
- **Warm boot (~13–14 s):** All subsequent launches skip conversion and load the cached `.ttq` archives directly over 4-chip parallel BAR4 WC (~5.1 GiB/s).

### Option A — Via `tt-model-manager`

```bash
# 1. Pull the v6 bare-metal bundle + upstream weights from mistralai/NemoChonk-Nano-95B-A7B-Preview:
tt-model pull Lottolabs/NemoChonk-Nano-95B-A7B-Preview-TT-Mixed-BFP4-BFP8-QB2-tt-model --with-weights

# 2. Launch the OpenAI-compatible server on http://127.0.0.1:20000
#    (Performance Mode P* Tier 1b + Adaptive MTP-3/1 + Pixtral ViT SP=4 + 1.57M-token CoW KV pool):
tt-model serve Lottolabs/NemoChonk-Nano-95B-A7B-Preview-TT-Mixed-BFP4-BFP8-QB2-tt-model

# Optional: run in lossless All-BFP8 Accuracy Mode (requires ~100 GiB additional .ttq cache):
tt-model serve Lottolabs/NemoChonk-Nano-95B-A7B-Preview-TT-Mixed-BFP4-BFP8-QB2-tt-model -- --accuracy-mode

# Optional: point to a custom .ttq cache directory:
tt-model serve Lottolabs/NemoChonk-Nano-95B-A7B-Preview-TT-Mixed-BFP4-BFP8-QB2-tt-model -- --model-dir /path/to/ttq_cache

# 3. Verify text, tool calling, and multimodal vision (defaults to http://localhost:20000):
tt-model ps
tt-model check --no-tools "What is the capital of France?"
tt-model check --tools
tt-model check --task image-text-to-text

# 4. Stop cleanly and release all 4 chips:
tt-model stop Lottolabs/NemoChonk-Nano-95B-A7B-Preview-TT-Mixed-BFP4-BFP8-QB2-tt-model
```

### Option B — Direct Self-Contained Launch (`./run.sh`)

```bash
# Launch directly from the bundle directory (zero Python required):
./run.sh --host 0.0.0.0 --port 8000 --users 8

# Or specify explicit HF snapshot / .ttq cache paths:
./run.sh --hf-dir /path/to/NemoChonk-Nano-95B-A7B-Preview --model-dir /path/to/ttq_cache --port 8000

# Health check:
curl -s http://127.0.0.1:8000/health
```

## Serving Performance (`SPEED-Bench`, QuietBox 2)

Measured end-to-end through `tt-lab nc-serve` (`13670b4`, `P*` Tier 1b: along-`K` BFP4 routed MoE + BFP8 dense/GDP/DSA/KV, Adaptive MTP-3/1, `1,100 MHz` Prefill/Vision, `1,350 MHz` Decode, `prefill_quantum=4096`) on canonical `SPEED-Bench low_entropy` with **`--no-prefix-cache` (`0` cached tokens)**, exact model-card sampling (`T=1.0`, `top_p=1.0`, `min_p=0.005`, `top_k=0`, `reasoning_effort="high"`), `1,024` output tokens, and `10 Hz` INA228 whole-board `2× p300c` power.

### 8K Input Pareto (`B = 1..8`)

| Concurrency | Aggregate E2E (`tok/s`) | Steady Aggregate (`tok/s`) | E2E / User (`tok/s`) | Decode / User (`tok/s`) | TTFT p50 (`s`) | Whole-Board Power (`W`) | Efficiency (`tok/s/W`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `B=1` | **224.5** | — | **225.1** | **269.0** | **0.76** (`0.760`) | `653.4` | `0.344` |
| `B=2` | **324.0** | `340.8` | **164.5** | **189.5** | **0.73** (`0.732`) | `662.2` | `0.489` |
| `B=4` | **453.6** | `479.8` | **116.0** | **131.3** | **0.77** (`0.768`) | `677.6` | `0.669` |
| `B=8` | **568.5** | **609.3** | **74.2** | **82.9** | **0.81** (`0.815`) | `682.4` | **0.833** |

*Active-streamer fairness (`prefill_quantum=4096` default): under a simultaneous 7-user `8K` arrival burst while an active user is streaming, `max_gap` is **`459.9 ms`** (`0` stalls `> 500 ms`, `ITL p95 = 14.4 ms`); under an 8-user short-prompt burst, `max_gap` is **`95.8 ms`** (`0` stalls `> 250 ms`).*

### Batch-1 Sequence-Length Scaling (`1K–128K*`)

| Prompt Length | Mean Prompt Tokens | Decode (`tok/s`) | E2E (`tok/s`) | TTFT p50 (`s`) | Whole-Board Power (`W`) |
|---|---:|---:|---:|---:|---:|
| `1K` | `1,028` | **314.2** | **301.1** | **0.14** (`0.145`) | `684.8` |
| `2K` | `2,050` | **271.7** | **257.2** | **0.22** (`0.219`) | `669.5` |
| `8K` | `8,186` | **263.5** | **221.9** | **0.73** (`0.732`) | `670.0` |
| `16K` | `16,240` | **280.8** | **200.7** | `1.44` (`1.436`) | `668.9` |
| `32K` | `32,658` | **281.3** | **154.1** | `2.98` (`2.976`) | `663.9` |
| `64K*` | `65,255` | **274.7** | **102.1** | **6.26** (`6.263`) | `671.4` |
| `128K*` | `130,394` | **271.5** | `59.6` | **13.30** (`13.300`) | `664.8` |

*\* `64K*` and `128K*` use synthetic padded `low_entropy` prompts matching the `1K–32K` distribution. Decode speed stays flat (`263–281 tok/s`) out to `128K` via on-device DSA `topk=2048` sparse attention and `1.57M`-token unified paged KV (`6,144 × 256`-token pages).*

### Real Non-Padded Long-Document Latency & Warm CoW Prefix Cache

Measured live on genuine non-padded multi-file engineering documents (`T=1.0`, `min_p=0.005`, `reasoning_effort="high"`):

| Document Length | Cold TTFT (`0%` cache) | Cold `1,024`-tok E2E | Cold `4,096`-tok E2E | Warm Turn-2 TTFT (`pcache=on`) | Warm Cache Hit | Warm Turn-2 `1,024`-tok E2E |
|---|---:|---:|---:|---:|---:|---:|
| **`32K`** (`32,781` tok) | `2.99–3.04 s` | `7.28 s` (`238.6 t/s` dec) | `16.64 s` (`301.0 t/s` dec) | **`74.8 ms`** (`40×` faster) | `99.9%` | `3.70 s` (`282.2 t/s` dec) |
| **`64K`** (`65,549` tok) | `6.27–6.32 s` | `10.34 s` (`250.8 t/s` dec) | `22.24 s` (`257.2 t/s` dec) | **`80.1 ms`** (`79×` faster) | `100.0%` | `4.02 s` (`259.9 t/s` dec) |
| **`128K`** (`131,084` tok) | `13.39–13.44 s` | `17.57 s` (`244.3 t/s` dec) | `28.71 s` (`268.3 t/s` dec) | **`86.7 ms`** (`156×` faster) | `100.0%` | `3.92 s` (`267.2 t/s` dec) |

### Full `1,048,576`-Token Long-Context Serving

- Verified single- and multi-user HTTP `200` serving across `262K`, `330K`, `524K`, and **`1,048,577` tokens** on `/v1/chat/completions` and `/v1/completions` (`max_prompt_toks = 1,572,095`; prompts exceeding KV capacity return HTTP `400` cleanly with instant recovery).
- **`1,048,577`-token passkey retrieval:** exact 6-digit needle recalled in **`199.2 s` (`5,264.5 tok/s` prefill)**; `330,001`-token passkey recalled in **`47.0 s`**; concurrent `2× 265K` multi-user passkeys both recalled accurately.

### On-Device 30L Pixtral ViT Vision (`SP=4`, `1,100 MHz`)

| Resolution | Vision Tokens | Latency (`ms`) | vs. FP32 Golden (`PCC` / `med_cos`) |
|---|---:|---:|---:|
| `448 × 448` | `256` | **18.0** | `0.9949` / `0.9996` |
| `448 × 672` | `384` | **26.2** | `0.9948` / `0.9996` |
| `896 × 896` | `1,024` | **52.9** | `0.9923` / `0.9994` |
| `1540 × 1540` | `3,025` | **230.8** | `0.9935` / `0.9993` |

## Quality & Agentic Evaluations

All evaluations ran at exact model-card sampling (`T=1.0`, `top_p=1.0`, `min_p=0.005`, `top_k=0`, `reasoning_effort="high"`) on QuietBox 2 (`P*` Tier 1b + Adaptive MTP-3/1 + Vision `SP=4`) with zero synthetic prompt injections or custom logit masks.

| Benchmark | Split / Budget | QuietBox 2 (`P*` Tier 1b) | Published Reference | Notes |
|---|---|---:|---:|---|
| **GPQA Diamond** | `N=198`, `64K` budget *(fresh live `nc-serve` on `13670b4`)* | **89.4% (177/198)** | `90.9%` | Within `<= 1σ` (`0.74σ`); `1.5%` truncation (`3/198`), `0` errors, `0` repetition loops, `mean_rtok = 6,230.7`, `951.2` agg `tok/s` (`B=8`) |
| **AIME 2025** | `N=30`, `64K` budget | **93.3% (28/30)** | `94.2%` | Within `<= 1σ` (`0.78σ`); `0%` truncation, `779.0` agg `tok/s` (`B=8`) |
| **MMMU-Pro Vision** | `N=100`, 10-opt vision-only, `16K` | **68.0% (68/100)** | — | `0` errors; live on-device Pixtral ViT `SP=4` (`mean_rtok = 4,229`) |
| **SWE-bench Verified** *(QB2-only)* | `N=100` stratified slice, `mistral-vibe 3.2.7` | **86.0% ± 3.47 pp (86/100)** | — | Official Docker harness (QB2-only); `98/100` patches, `96.0%` CoW prefix-cache hit over `109.0M` prompt tokens, `0` server errors |
| **Terminal-Bench 2.1** *(QB2-only)* | All `89` tasks, Harbor `0.30.0` + `mistral-vibe 3.2.7` | **78.65% ± 4.34 pp (70/89)** | — | **80.46% (70/87)** excluding 2 upstream EOL Debian 11 `bullseye-security` verifier 404s; `94.19%` CoW prefix-cache hit over `112.92M` prompt tokens, `3,675` tool calls (`0` parse errors), `151.31 tok/s` mean completion throughput, `0` server HTTP 5xx |

## `1,000 Hz` 4-Gate PSU Safety Certification

Measured on `2× Blackhole p300c` (`fw 19.17.0.0`, `1.000 ms` `INA228` hardware telemetry + `1 ms` ARC `0x35` hardware throttler counters) across continuous `128K` Prefill (`1,100 MHz`), sustained Vision (`1540×1540`, `96.1 s`), and combined `Vision -> Prefill -> Decode` (`143.4 s`, `182` cycles with the **`10 ms` `usleep(10000)`** `Prefill/Vision -> Decode` INA228/ARC settle guard):

| Certified Workload (`1,100 / 1,100 / 1,350 MHz`) | Card `1s / 5s` (`<= 540 / 525 W`) | 2-Card `1s / 5s` (`<= 1,050 / 1,020 W`) | `5 ms` Mean (`<= 1,450 W`) | `1 ms` Peak (`0 >= 1,600 W`) | ARC `0x35` Throttlers | Peak `T_asic` (`< 75 °C`) | PCIe AER |
|---|---:|---:|---:|---:|---:|---:|---:|
| **v3 `128K` Continuous Prefill `1,100 MHz` (`37.9 s` @ `976 Hz`)** | `349.0 / 340.1 W` | `682.4 / 670.0 W` | `1,218.0 W` | `1,452.0 W` (`0`) | `0 / 0 ms` | `56.0 °C` | `0` |
| **Sustained `128K × 10` Prefill `1,100 MHz` (`202.9 s` @ `971 Hz`)** | `358.9 / 349.6 W` | `703.3 / 689.4 W` | `1,224.6 W` | `1,406.0 W` (`0`) | `0 / 0 ms` | `56.9 °C` | `0` |
| **Vision `1,100 MHz` (`1540px SP=4`, `96.1 s` @ `993 Hz`)** | `428.8 / 421.7 W` | `845.1 / 836.9 W` | `1,305.0 W` | `1,421.0 W` (`0`) | `0 / 0 ms` | `65.7 °C` | `0` |
| **Combined `V->P->D` (`182` cyc, `143.4 s` @ `967 Hz`)** | `382.4 / 364.0 W` | `761.9 / 717.9 W` | `1,301.0 W` | `1,392.0 W` (`0`) | `0 / 0 ms` | `58.6 °C` | `0` |

*Scope note: The table above applies strictly to those listed workloads. In a separate v3 eight-user `8K` burst workload at `prefill_quantum=4096` (`58.1 s` @ `973 Hz`), Gates 1–3 passed (`373.0 / 368.4 W` per-card `1s / 5s`, `738.1 / 730.6 W` two-card `1s / 5s`, `1,150.8 W` `5 ms` mean, `1,405.0 W` `1 ms` peak with `0` spikes `>= 1,600 W`, `58.7 °C` peak `T_asic`, `0` PCIe AER errors), while the zero-throttling criterion was not met (`116` board-power ticks and `1` TDP tick summed across the four chips at `1 ms` resolution).*

## Architecture & Serving Features

- **4 Resident Overlays (`< 90 µs` BRISC trampoline):** Split `overlay_decode` (`B8`) + `overlay_decode_b1` (`B1`) 5-RISC lockstep kernels (with lossless on-device Top-64 MTP proposal, 64B split-band Top-64 readback, 5-RISC `QSELECT`/`subbin256` DSA indexer/masking, and `B=1` 96-core SSM), 3-TRISC `64×64` 2D-mcast `SP=4` `overlay_prefill` (Ulysses `SP=4` `G=8` `2×8Q` sparse attention with `128`-tok cyclic sharding, adaptive `120c` LPT split-KV, zero-padded arbitrary-`C` `SP=4` prefill, and parallel K-leader WY-GDP writeback), and 5-RISC `SP=4`/`TP=4` `overlay_vision`, paired with resident 2-link `ERISC1` collectives (`32/32` ELFs audited `bad_fp_ops = 0`).
- **OpenAI-Compatible Multimodal API & Always-Thinking Semantics:** `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`, `/tokenize`, `/health`; native Tekken v15 BPE (`V=262,144`), `[MODEL_SETTINGS]` `reasoning_effort ∈ {low, high, max}` (default `high`; model is always-thinking by design — invalid efforts, `chat_template`, `chat_template_kwargs`, and `reasoning: {"enabled": false}` return HTTP `400`), streaming `[THINK]` and `[TOOL_CALLS]name[ARGS]{...}` parsing (`100.0%` on all supported OpenRouter AutoExacto checks at `T=0.0` and `99.2%` at `T=1.0`), and on-device `ShardedStripMask` Draft-2020-12 JSON Schema enforcement.
- **Full `1,048,576`-Token Context & `1.57M`-Token CoW KV Pool:** `6,144 × 256`-token unified paged DSA KV+Indexer pool (`1,572,095` max prompt tokens) + `64`-slot FP32 GDP/MTP snapshot cache (`27.19 / 31.00 GiB/chip` GDDR6) with airtight CoW boundary eviction, verified single- and multi-user long-context serving up to `1,048,576+` tokens (`1,048,577`-tok passkey retrieval in `199.2 s`; prompts exceeding KV capacity return HTTP `400` cleanly), dynamic `decode_tail_max=64` at `>= 8K` for `75–87 ms` warm prefix-cache Turn-2 TTFT, non-blocking `< 2 ms` `/health` during healthy prefill with immediate HTTP `503` fail-fast and supervisor-friendly exit (`exit 2`, configurable via `--fault-exit-delay-ms`) on unrecoverable device faults, automatic `${HERE}/.hf/hub` snapshot discovery in `run.sh` for cold `tt-model pull --with-weights` launches, `prefill_quantum=4096` fairness scheduling, `10 ms` `usleep(10000)` DVFS settle guard, and idle Stage 1/2 power down to `93 W` total (`Stage 3` idle OFF, `L2CPU_ENABLE = 0`).

## Licensing & Attribution

- **Engine, Firmware & Source (`runtime/tt-lab`, `extra_code/nemochonk_nano_95b_regen/`, `run.sh`, `install.sh`):** Licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for statically linked permissive MIT libraries: `yyjson`, `utf8proc`, `stb_image`, `llhttp`).
- **Upstream Model Weights (`mistralai/NemoChonk-Nano-95B-A7B-Preview`):** Downloaded directly from Mistral on Hugging Face (Option A — no weights redistributed here) and governed by the **Mistral 5 Ecosystem Open-Weight License** (**Attribution notice: `2026 - Mistral`**). Commercial license required for Model-as-a-Service or aggregate revenue `> $1B USD` unless exempt under Section 3 of the upstream license.
