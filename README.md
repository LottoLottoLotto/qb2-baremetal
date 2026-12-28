# QuietBox 2 Bare-Metal Inference Engines (`Lottolabs / qb2-baremetal`)

Bare-metal C++20 and 5-RISC (`BRISC` / `NCRISC` / `TRISC0–2` / `ERISC1`) Blackhole inference engines, quantization/packing pipelines, and experimental builds for **Tenstorrent QuietBox 2** (`2× Blackhole p300c` = 4 chips in a `2× 400GbE` bidirectional `ERISC1` ring, `480` Tensix cores @ `1,350 MHz`, `128 GiB` GDDR6 [`31.00 GiB/chip` usable] + `249 GiB` host DDR5).

> **Zero Weights Redistributed:** This repository contains Apache-2.0 engine source, RISC-V firmware, build rules, native C++ quantizer/packer tooling, and verified 4-chip silicon logs only. Model weights are downloaded directly from each upstream Hugging Face repository and converted locally (`Option A`).

---

## One-Command Quickstart (`ttx` + `emx` for QuietBox 2 & P150)

Install the static `ttx` + `emx` binaries (zero Go, Python, Docker, or SFPI required) and run any of our bare-metal builds or third-party bare-metal / `ttnn` (`tt-model-manager` v5.1/v6) Hugging Face bundles:

```bash
curl -fsSL https://raw.githubusercontent.com/LottoLottoLotto/qb2-baremetal/main/install-ttx.sh | sh
ttx doctor                                   # checks 4x Blackhole, KMD, 32 GiB BAR4, 1G hugepages, RAM
ttx list                                     # shows bare-metal & ttnn builds compatible with your box
ttx run nemochonk-nano-95b                   # pulls bundle, claims chips, serves OpenAI API (301.6 t/s)
ttx pull <any-org>/<any-tt-bundle>           # pulls any 3rd-party bare-metal or ttnn HF bundle into emx
ttx serve                                    # unified multi-model auto-swapping OpenAI/Anthropic gateway (:7777)
```

---

## Release & Experimental Build Index (LocalMaxxing Version Tracking)

| Model | Status | GitHub Release / Tag | Hugging Face Bundle / Repo | Verified QuietBox 2 Headline Speeds |
|---|---|---|---|---|
| **NemoChonk-Nano-95B** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) | **Official Release (`v3.1.0`)** | [`v3.1.0-nemochonk-nano-95b`](https://github.com/LottoLottoLotto/qb2-baremetal/releases/tag/v3.1.0-nemochonk-nano-95b) | [`Lottolabs/NemoChonk-Nano-95B-A7B-Preview-TT-Mixed-BFP4-BFP8-QB2-tt-model`](https://huggingface.co/Lottolabs/NemoChonk-Nano-95B-A7B-Preview-TT-Mixed-BFP4-BFP8-QB2-tt-model) | **`301.6 t/s`** `B=1 R=4` real MTP-3 / **`1,520.0 t/s`** agg `B=8 R=2` (`190.0 t/s/u`) / **`14,042 t/s`** 4K & **`9,868 t/s`** 128K prefill (`B1R4` raw `609.7 t/s`, `25.92 GiB/chip` GDDR6, `1.57M` KV pool) |
| **DeepSeek-V4.1-Flash-671B** (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) | **Experimental (`Stage-35`)** | [`v0.35.0-exp-deepseek-v4.1-flash`](https://github.com/LottoLottoLotto/qb2-baremetal/releases/tag/v0.35.0-exp-deepseek-v4.1-flash) | [`Lottolabs/DeepSeek-V4.1-Flash-TT-Baremetal-QB2-Experimental`](https://huggingface.co/Lottolabs/DeepSeek-V4.1-Flash-TT-Baremetal-QB2-Experimental) | **`45.36 t/s`** turbo `code-spec` / **`19.3 t/s`** lossless spec / **`379–403 t/s`** prefill (`striped8` DRAM AR, 120c router, DDR5-pinned Engram) |
| **Ling-3.3-Flash-564B + DSpark** (`inclusionAI/Ling-3.3-flash`) | **Experimental (`Milestone 3m`)** | [`v0.3m.0-exp-ling-3.3-flash`](https://github.com/LottoLottoLotto/qb2-baremetal/releases/tag/v0.3m.0-exp-ling-3.3-flash) | [`Lottolabs/Ling-3.3-Flash-TT-Baremetal-QB2-Experimental`](https://huggingface.co/Lottolabs/Ling-3.3-Flash-TT-Baremetal-QB2-Experimental) | **`495.8 µs`** 157K-vocab TP4 LM Head (`1.38 TB/s` agg) · **`1.56 ms`** 5-RISC CSA `M=1` (`2.60×`) · **`588–640 µs`** 120c 512E MoE (`1.74×`) · **`623–657 µs`** fused KDA · **`1.12 ms/L`** DSpark L0 (`~95 ms` / `10.5 t/s` 72L hot greedy) |
| **Muse-Glimmer-1.5-30B** (`glimmer-next`) | **Experimental (`v0.2.0`)** | [`v0.2.0-exp-glimmer-1.5-30b`](https://github.com/LottoLottoLotto/qb2-baremetal/releases/tag/v0.2.0-exp-glimmer-1.5-30b) | [`Lottolabs/Muse-Glimmer-1.5-30B-TT-QB2-Experimental`](https://huggingface.co/Lottolabs/Muse-Glimmer-1.5-30B-TT-QB2-Experimental) | **`85.63 t/s`** lossless greedy (`+35%`, `324/328` evals, `0` loops) / **`96.04 t/s`** scaled-BFP4 via 1-op `cache_rows` + on-chip `top_rows` drafter |

**Single-Chip Blackhole P150 Releases:** See [`LottoLottoLotto/tt-model-bundles`](https://github.com/LottoLottoLotto/tt-model-bundles) and [`Lottolabs/Qwen4-35B-A3B-TT-Mixed-BFP4-BFP8-P150-tt-model`](https://huggingface.co/Lottolabs/Qwen4-35B-A3B-TT-Mixed-BFP4-BFP8-P150-tt-model) (`r7.2`: `117 t/s` greedy / `165 t/s` 4-client).

> **Live Verified LocalMaxxing Links (`2× Tenstorrent P300`, `128 GB`, `--no-prefix-cache`):**
> - **Daily Engineering Report:** [QuietBox 2 & P150 Bare-Metal Optimization Log](https://www.localmaxxing.com/reports/cmy6gu9e8001rrx01rncc13dd)
> - **`NemoChonk-Nano-95B` `v3.1.0` `APPROVED` Runs:**
>   [Canonical `code-v1` (`284.3 t/s`)](https://www.localmaxxing.com/runs/cmy6t4fi500pum601ni3q3yr8) ·
>   [4K-Prefill Showcase (`11,835.9 t/s` prefill / `262.0 t/s` decode)](https://www.localmaxxing.com/runs/cmy6t3mnc00prm601ytdaw4cx) ·
>   [Max-Throughput `B=8` (`1,031.8 t/s` decode / `1,133.3 t/s` total)](https://www.localmaxxing.com/runs/cmy6t513900pxm601drfbtyr7) ·
>   [Full 20-Cell Sustained Matrix (`20/20 VALID`)](https://www.localmaxxing.com/runs/cmy6twxdm00qkm601x3piwdp9)

---

## NemoChonk-Nano-95B (`v3.1.0` / `NC-Stage-1`) Fresh 4-Chip Speed Matrix

Measured `2026-12-28` on QuietBox 2 (`480` Tensix cores, `1,350 MHz` decode / `1,100 MHz` prefill, `pswpout_delta = 0`, full raw log in [`benchmarks/nemochonk_nano_95b_v3.1.0_4chip.txt`](benchmarks/nemochonk_nano_95b_v3.1.0_4chip.txt)):

### Real-Prompt MTP-3 Speculative Decode (`T=0.0`, `256` gen tokens × `4` real prompts, `BFP4` Draft LM Head)
| Batch | Spec `R` | Mean Accepted (`tau`) | Draft (`ms`) | Verify (`ms`) | Per-User (`tok/s/u`) | Aggregate (`tok/s`) |
|---:|---:|---:|---:|---:|---:|---:|
| `B=1` | `R=1` (plain) | `1.000` | `0.000` | `4.989` | **`195.5`** | **`195.5`** |
| `B=1` | `R=2` | `1.763` | `0.469` | `6.061` | **`262.9`** | **`262.9`** |
| `B=1` | `R=3` | `2.291` | `0.925` | `6.682` | **`292.1`** | **`292.1`** |
| `B=1` | **`R=4`** | **`2.437`** | `1.378` | `6.421` | **`301.6`** | **`301.6`** |
| `B=8` | `R=1` (plain) | `1.000` | `0.000` | `6.443` | `151.4` | **`1,211.2`** |
| `B=8` | **`R=2`** | **`1.778`** | `0.575` | `8.326` | **`190.0`** | **`1,520.0`** |
| `B=8` | `R=3` | `2.125` | `1.137` | `10.144` | `174.3` | **`1,394.4`** |
| `B=8` | `R=4` | `2.020` | `1.677` | `12.011` | `135.7` | **`1,085.6`** |

### Raw Silicon Decode Step Throughput (`nc-bench`, `480` cores @ `1,350 MHz`) & Real-Prompt Prefill (`1,100 MHz`)
| Context | `B1R1` (`tok/s`) | `B1R4` (`tok/s`) | `B8R1` (`tok/s`) | `B8R4` (`tok/s`) | Prefill Length | Prefill Wall Time | Prefill (`tok/s`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1K` | `200.3` | **`609.7`** | `1,099.9` | **`2,249.9`** | `1,024` | `105.5 ms` | **`9,706.1`** |
| `8K` | `184.5` | `555.2` | `1,020.6` | `2,134.2` | `4,096` | `291.7 ms` | **`14,041.7`** |
| `32K` | `180.7` | `547.0` | `999.9` | `1,873.1` | `16,384` | `1.347 s` | **`12,162.9`** |
| `128K` | `174.7` | `524.9` | `889.6` | `1,383.1` | `131,072` | `13.282 s` | **`9,868.3`** |

---

## Building & Quantizing from Source

**Requirements:** Tenstorrent QuietBox 2 (`2× Blackhole p300c`, KMD `>= 2.11.0`), Linux `x86_64`, `g++` (C++20), Python 3, and Tenstorrent SFPI toolchain (`/opt/tenstorrent/sfpi`).

```bash
# 1. NemoChonk-Nano-95B bare-metal engine + quantizer (32 embedded RISC-V firmware ELFs)
python3 make.py _out/tt-lab
# See bundles/nemochonk-nano-95b/QUANT_AND_BUILD.md for exact tt-lab convert & nc-serve commands

# 2. DeepSeek-V4.1-Flash-671B experimental bare-metal library & spec test
python3 make.py _out/libds_regen.so _out/test-ds-stage5-spec

# 3. Ling-3.3-Flash-564B + DSpark experimental bare-metal packer, CLI & OpenAI HTTP/SSE server
python3 make.py _out/ling-pack-stream _out/ling-run _out/ling-serve _out/libling_regen.so

# 4. Muse-Glimmer-1.5-30B experimental TT-Metal speculative server
# See experimental/glimmer-1.5-30b-qb2/README.md
```

---

## Repository Layout

- `src/`, `make.py`, `rules.py`, `third_party/`, `tools/` — Unified bare-metal C++20 + 5-RISC Blackhole engine (`nc_*` NemoChonk, `ds_*` DeepSeek-V4.1, `ling_*` Ling-3.3).
- `bundles/nemochonk-nano-95b/` — Official `tt-model-manager` v6 bundle scripts (`run.sh`, `install.sh`, `tt_kernel_manifest.json`, `QUANT_AND_BUILD.md`).
- `experimental/glimmer-1.5-30b-qb2/` — `glimmer-next` custom C++ `cache_rows`/`top_rows` kernels and server (`85.6 t/s` lossless / `96.0 t/s` scaled-BFP4).
- `benchmarks/` — Raw 4-chip QuietBox 2 silicon verification logs.
- `LOCALMAXXING_REPORT.md` — Running QuietBox 2 & P150 Daily Debrief log.

## Credits, References & Acknowledgments

These QuietBox 2 and Blackhole P150 engines stand on the shoulders of foundational hardware tooling, bare-metal runtimes, community megakernels, quantization research, and open-weight model teams. We gratefully credit every project, team, and author we built upon or referenced:

### 1. Tenstorrent Hardware, Firmware & `tt-lab` Bare-Metal Foundations
- **Tenstorrent Inc.** — [`tenstorrent/tt-metal`](https://github.com/tenstorrent/tt-metal), [`tenstorrent/tt-kmd`](https://github.com/tenstorrent/tt-kmd), [`tenstorrent/sfpi`](https://github.com/tenstorrent/sfpi), [`tenstorrent/tt-smi`](https://github.com/tenstorrent/tt-smi), [`tenstorrent/tt-inference-server`](https://github.com/tenstorrent/tt-inference-server), and `tt-model-manager` for Blackhole Tensix/NoC/GDDR6/Ethernet ISA & hardware documentation, `ckernel_ops.h` SFPI toolchain, KMD `2.11+` BAR0/BAR4 WC/DMA driver interfaces, and Blackhole divided-Dst hardware documentation (`budabackend#2730`, `tt-metal#56904` / `#56906`).
- **Tenstorrent `tt-lab` & Matt Craighead ([`mjcraighead`](https://github.com/mjcraighead))** — Foundational bare-metal Blackhole C++20 runtime (`tt-lab`), 5-RISC (`BRISC` / `NCRISC` / `TRISC0–2` / `ERISC1`) firmware loader, `libttsim` cycle-accurate Tensix simulator, and [`make.py`](https://github.com/mjcraighead/make-py) build system upon which the `nc_*`, `ds_*`, and `ling_*` bare-metal engines are built.

### 2. Tenstorrent Community Engines, Megakernels & Quantization References
- **Veso AI Open Source (`developerlouie`) & Justin Garrison (`rothgar`)** — [`Veso-AI-Open-Source/tenstorrent-wormhole-deepseek-v41-flash`](https://github.com/Veso-AI-Open-Source/tenstorrent-wormhole-deepseek-v41-flash) (`MK41` persistent C++ decode megakernel, gated oracle harness, and traps catalog) and the `qb2` Blackhole QuietBox 2 port (TP-4 grouped `wo_a` layout and standalone Engram hash reference).
- **Drednauts Engineering** — [`drednauts-engineering/rapidtt`](https://github.com/drednauts-engineering/rapidtt) for bare-metal Tenstorrent host/device dispatch patterns, static NoC VC scheduling, and PCIe DMA throughput benchmarks.
- **Niko1221** — [`Niko1221/Strata`](https://github.com/Niko1221/Strata) for high-efficiency local hybrid/MoE inference architecture and `DeepSeek-V4.1-Flash` / `NemoChonk` / `Ling` reference runtime work.
- **Olof Johansson ([`olofj/tt-metal`](https://github.com/olofj/tt-metal))** — Fused hyper-connection step adapted in our companion P150 `Qwen4-35B-A3B` release (Apache-2.0).
- **`yunsooJ`** — [`yunsooJ/DeepSeek-V4.1-Flash-1214-GSQ-RCO-QB2`](https://huggingface.co/yunsooJ/DeepSeek-V4.1-Flash-1214-GSQ-RCO-QB2) for QuietBox 2 DeepSeek-V4.1-Flash quantization, group-scale / row-calibrated outlier (`GSQ-RCO`) scaling ideas, and QuietBox 2 memory-budgeting analysis.

### 3. Upstream Model Creators, Reference Kernels & Speculative Drafters
- **Mistral AI** — [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and [`mistral/Mistral5-NemoChonk-Preview`](https://github.com/mistral/Mistral5-NemoChonk-Preview) (Nicolò Lucchesi [`NickLucche`] et al.) for the NemoChonk-Nano-95B GDP + DSA + 512E Shortcut-MoE architecture, MTP-3 multi-token prediction heads, and Tekken tokenizer.
- **DeepSeek-AI & Prime Intellect** — [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) and `Intellect-4` for DeepSeek-V4.1-Flash Multi-head Latent Attention (MLA), 196B Engram conditional memory tables, 256-expert MoE routing, and DSpark (`mtp.0..2`) speculative drafting architecture.
- **InclusionAI / Ant Group, Moonshot AI (`Kimi`), & Flash-Linear-Attention** — [`inclusionAI/Ling-3.3-flash`](https://huggingface.co/inclusionAI/Ling-3.3-flash), [`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark), and [`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention) for the Bailing-MoE-V3.3 architecture, Kimi Delta Attention (`naive_recurrent_kda`, `naive_kda_lowerbound_gate`), Compressed Sparse Attention (`CSA` 4:1 gated-pooling indexer), 512-expert group-limited top-8 MoE, and official 3-layer `Ling-3.3-flash-dspark` speculative drafter.
- **Meta** — [`meta-models/muse-inference`](https://github.com/meta-models/muse-inference), [`pytorch/executorch`](https://github.com/pytorch/executorch), and `Muse-Glimmer-1.5-30B` (Mergen Nachin, Digant Desai, Ali Sol et al.) for the Muse-Glimmer-1.5-30B model architecture and reference inference implementation.
- **Alibaba Qwen Team & `DFlash2` Speculative Block-Drafting Authors** — `Qwen4-35B-A3B` / `Qwen3.8-27B` Gated DeltaNet hybrid MoE architecture and block-speculative drafting used in our companion single-chip Blackhole P150 builds ([`LottoLottoLotto/tt-model-bundles`](https://github.com/LottoLottoLotto/tt-model-bundles)).

### 4. Quantization Research & Local Inference Engine Survey References
- **Morrowmake** ([`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) — Fewest-Instruction Trellis Quantization), **Cornell RelaxML** ([`Cornell-RelaxML/qtip`](https://github.com/Cornell-RelaxML/qtip) & [`yaqa-quantization`](https://github.com/Cornell-RelaxML/yaqa-quantization) — Albert Tseng et al.), and **turboderp** ([`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3)) — Low-bit quantization, outlier/row calibration, and codebook survey references informing our lossless/near-lossless `K-BFP4` + least-squares `row_alpha` calibration analysis.
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** (including Xuan Son Nguyen's NemoChonk PR `#35028` and Ali Sol's Muse-Glimmer support), **[`vllm-project/vllm`](https://github.com/vllm-project/vllm)**, **[`sgl-project/sglang`](https://github.com/sgl-project/sglang)**, **NVIDIA & Flare contributors** ([`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference)), **Ash Hart** ([`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)), and **Peasant Smith (`mw00`)** ([`mw00/project-maya`](https://github.com/mw00/project-maya)) — Reference model layers, tokenization edge cases, and OpenAI HTTP/SSE serving interoperability surveyed during bring-up.

### 5. Benchmarking & Verification Platform
- **LocalMaxxing** — [`localmaxxing.com`](https://www.localmaxxing.com) & `lmx` CLI for standardized local hardware benchmarking (`code-v1`, `--no-prefix-cache`, multi-concurrency × context-length sustained throughput matrices) and live daily engineering report hosting.

### 6. Build Tooling & Vendored Open-Source C/C++ Libraries (`third_party/`)
- **Matt Craighead** — [`mjcraighead/make-py`](https://github.com/mjcraighead/make-py) (MIT)
- **YaoYuan (`ibireme`)** — [`ibireme/yyjson`](https://github.com/ibireme/yyjson) (MIT)
- **JuliaStrings / Steven G. Johnson et al. & Public Software Group** — [`JuliaStrings/utf8proc`](https://github.com/JuliaStrings/utf8proc) (MIT)
- **Sean Barrett (`nothings`)** — [`nothings/stb`](https://github.com/nothings/stb) (`stb_image.h`, MIT / Public Domain)
- **Fedor Indutny & Node.js contributors** — [`nodejs/llhttp`](https://github.com/nodejs/llhttp) (MIT)

---

## Licenses & Upstream Model Terms

- **Engine, Firmware & Scripts:** Licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)).
- **Upstream Model Weights (Not Included):** Retain their respective upstream licenses:
  - [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) — Mistral 5 Ecosystem Open Weight License (`2026 - Mistral`)
  - [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) — Upstream DeepSeek license
  - [`inclusionAI/Ling-3.3-flash`](https://huggingface.co/inclusionAI/Ling-3.3-flash) & [`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark) — Upstream Ling license
  - `Muse-Glimmer-1.5-30B` — Upstream Meta Muse model license
