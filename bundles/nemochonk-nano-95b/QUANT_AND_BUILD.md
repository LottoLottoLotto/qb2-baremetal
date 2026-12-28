# NemoChonk-Nano-95B Bare-Metal Build & Quantization Guide (`v3.1.0` / `NC-Stage-1`)

This guide reproduces the **`v3.1.0-nemochonk-nano-95b`** bare-metal QuietBox 2 (`2× Blackhole p300c`, 4 chips, 480 Tensix cores) binary (`tt-lab`) and local `.ttq` quantized weight cache directly from upstream [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).

## 1. Build `tt-lab` from Source (C++20 + 32 Embedded RISC-V Firmware ELFs)

**Requirements:** Linux `x86_64`, `g++` (C++20), Python 3, and Tenstorrent SFPI toolchain installed at `/opt/tenstorrent/sfpi`.

```bash
git clone https://github.com/LottoLottoLotto/qb2-baremetal.git
cd qb2-baremetal
python3 make.py _out/tt-lab
```

`make.py` compiles all 32 Blackhole `BRISC` / `NCRISC` / `TRISC0–2` / `ERISC1` firmware ELFs and embeds them directly into `_out/tt-lab` (`~4.3 MiB`, zero Python / PyTorch / TT-Metal runtime dependencies).

## 2. Quantize Upstream Weights Locally (`tt-lab convert`)

Download upstream weights from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (pinned revision `001e8a39c5a0559a4da5683056bcc5547f0a2a18`, `~59 GiB`):

```bash
HF_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview
OUT_DIR=/path/to/ttq_cache
mkdir -p "$OUT_DIR"
```

### Performance Mode (`Tier 1b` — Default, `~57 GiB` total `.ttq`, `25.92 GiB/chip` GDDR6)
- Routed MoE experts: along-`K` `BFP4` (`transpose_b=1`, MSE `{max_exp, max_exp-1}`)
- GDP / DSA / dense / shared / main LM head / paged KV cache: lossless `BFP8`
- `NC-Stage-1` MTP-3 draft LM head: along-`K` `BFP4_STRIP` (`1.89×` smaller & faster)

```bash
# [1/4] Backbone (~53 GiB)
./_out/tt-lab convert --hf-dir "$HF_DIR" -o "$OUT_DIR/nemochonk-nano-tier1b.ttq" --preset tier1b

# [2/4] 1L Sequential MTP-3 Drafter (~1.8 GiB)
./_out/tt-lab convert --hf-dir "$HF_DIR" -o "$OUT_DIR/nemochonk-nano-mtp-expbfp4.ttq" --mtp --expert-fmt bfp4 --dense-fmt bfp8

# [3/4] NC-Stage-1 BFP4 Draft LM Head (~433 MiB)
./_out/tt-lab convert --hf-dir "$HF_DIR" -o "$OUT_DIR/nemochonk-nano-lmh-bfp4.ttq" --draft-lmhead --lmhead-fmt bfp4

# [4/4] 30L Pixtral ViT Vision Encoder (~1.7 GiB)
./_out/tt-lab convert --hf-dir "$HF_DIR" -o "$OUT_DIR/nemochonk-nano-vision-bfp8.ttq" --vision
```

### Accuracy Mode (`Tier 3` — Lossless All-`BFP8`, `~100 GiB` total `.ttq`)

```bash
./_out/tt-lab convert --hf-dir "$HF_DIR" -o "$OUT_DIR/nemochonk-nano-bfp8.ttq" --preset tier3
./_out/tt-lab convert --hf-dir "$HF_DIR" -o "$OUT_DIR/nemochonk-nano-mtp-bfp8.ttq" --mtp --expert-fmt bfp8 --dense-fmt bfp8
./_out/tt-lab convert --hf-dir "$HF_DIR" -o "$OUT_DIR/nemochonk-nano-vision-bfp8.ttq" --vision
```

## 3. Serve & Benchmark on QuietBox 2

```bash
# OpenAI-compatible HTTP/SSE server (8 users, 1M context, MTP-3 + Pixtral ViT):
./bundles/nemochonk-nano-95b/run.sh --hf-dir "$HF_DIR" --model-dir "$OUT_DIR" --host 0.0.0.0 --port 8000 --users 8

# Raw 4-chip decode step latency matrix (ctx = 1K..128K):
./_out/tt-lab nc-bench --ttq "$OUT_DIR/nemochonk-nano-tier1b.ttq" --iters 10 --ctx 1024

# End-to-end real-prompt MTP-3 speculative decode (B=1 and B=8):
./_out/tt-lab nc-spec-bench \
  --model "$OUT_DIR/nemochonk-nano-tier1b.ttq" \
  --mtp-model "$OUT_DIR/nemochonk-nano-mtp-expbfp4.ttq" \
  --draft-lmhead "$OUT_DIR/nemochonk-nano-lmh-bfp4.ttq" \
  --prompts prompts.jsonl --spec-r 1,2,3,4 --batch 1 --gen-tokens 256 --temp 0.0

# Real-prompt prefill TTFT (1K / 4K / 16K / 128K):
./_out/tt-lab nc-verify-prefill --ttq "$OUT_DIR/nemochonk-nano-tier1b.ttq" --prompt-jsonl prompt_132k.jsonl --bench-128k --skip-goldens
```
