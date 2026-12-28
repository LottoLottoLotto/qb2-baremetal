# Glimmer server with faster speculative decoding (glimmer-next)

**Default server since 2026-12-24, by the user's decision: this code with `GLIMMER_WEIGHTS=original`.** Same weights as before and 35 % faster. The scaled
weights are faster still, but sometimes fall into loops; see "Quality".

Code: `~/work/bfp4-quant/glimmer-next`, a clone of `~/work/glimmer-tt` at d27fdb0, branch `scaled-bfp4`, not committed yet.
The tested files are listed in its `SHA256SUMS_card`, checksum 3aac713c...f6e2. `~/work/glimmer-tt` is unchanged.

## Start and stop

    cd ~/work/bfp4-quant/glimmer-next
    ./server/start_server.sh                             # original weights; port 8000, 127.0.0.1 only
    GLIMMER_WEIGHTS=scaled ./server/start_server.sh      # the scaled ones
    ./server/stop_server.sh                              # SIGTERM

It needs all four chips. Tested with `GLIMMER_KERNEL_CACHE=~/work/scratch/bfp4_scaled/tt_metal_cache`; without it the
script uses glimmer-tt's kernel cache. `scaled` reads `~/work/scratch/bfp4_scaled/{scaled,cache_scaled,packed}`.

## What is different from glimmer-tt

| Change | Where | Also with the original weights |
|---|---|---|
| Fix: a prompt above 2048 tokens is no longer overwritten by the trace warm-up | `server/app.py` | yes |
| All KV rows of a verify step, and of the drafter's context, written by one op per layer (custom kernel) | `glimmer_tt/scaled/cache_rows.*`, `model.py`, `dflash2.py` | yes |
| Drafter: 1D mcast matmuls, each chip returns its own logits, faster top 16 on the host | `dflash2.py` | yes |
| The drafter's 16 best words per guess are found on the chips (custom kernel) | `glimmer_tt/scaled/top_rows.*`, `dflash2.py` | yes |
| Positions checked before every upload; multi-width verify traces refused with a circular cache | `cache_rows.py`, `model.py` | yes |
| Scaled-BFP4 weights: BFP4 times a factor 1 + j/8 per 16 values, 4.78 bits per weight (custom kernels) | `glimmer_tt/scaled/stream*`, `glimmer.py` | no |
| Traces left by verify and drafter released on any exit | `lifecycle.py`, `app.py` | yes |
| `start_server.sh` runs the code it lies in, with a 30 s operation timeout | `server/` | yes |

The fix alone, for glimmer-tt: `glimmer_server_long_prompt_fix.patch` in this folder. `git apply --check` accepts it there;
the patched glimmer-tt itself has not been run.

## Measured (QuietBox, 4 chips, one user)

HTTP server, 14 Stage 5 prompts, tok/s at the client:

| | glimmer-tt, Dec 19 | original weights | scaled weights |
|---|---:|---:|---:|
| Greedy | 63.29 | 85.63 | 96.04 |
| Sampled (1.0, 0.95, 64) | 48.68 | 65.15 | 76.66 |

- 16-row verify step: 45.3 ms before, 38.7 original, 30.6 scaled. Plain decode in-process: 28.6 and 37.1 tok/s.
- The one-op KV write is bit-equal to the stock update: alone (2,011 trace replays, one chip and mesh) and in the model
  (all 52 layers), also where the sliding cache wraps at 2304.
- Speculative equals plain greedy text on 6 prompts in-process and on 3 server prompts of 2198 to 2873 tokens. d27fdb0
  differs on all 3 from the 4th token on.
- KL to the BF16 model, 16 held-out passages: BFP8 0.0008, scaled 0.0218, stock BFP4 (GPTQ) 0.0364. NVFP4 (GPTQ) simulated on
  a GPU: 0.0214.
- Drafter acceptance on the same 28 texts: 6.84 tokens per cycle scaled, 6.86 original.

## Quality

- **Greedy, 328 questions** (HumanEval, MATH-500 level 5, AIME 2025), medium effort, at most 8,192 new tokens: original 324
  right, scaled 320. The difference may be chance.
- **Loops:** on 25 of these questions, asked again, 5 of them picked because an answer had hit the limit, scaled looped in 3
  of 25 greedy answers and 1 of 125 sampled ones; original in none. Right when sampled: 112 and 111 of 125.
- **Being tested:** `mixed` weights in `glimmer-mixed`, layers 36 to 51 in BFP8. They halve the KL of the scaled weights.

## Not measured

- Contexts above 12,288 tokens. The long-answer check there reached about 7,000.
- Several users: the server handles one request at a time, as before.
- Long runs with `glimmer-next`: about 7 minutes. Without `top_rows` the same server ran for more than an hour.
- A client that disconnects while a long answer is written.

## Known

- **Sampled answers can change with the drafter**, even with the same seed: 2 of 14 did when `top_rows` came in. Probably the
  draft decides which random draws are used. ttmx ties the noise to the position, which avoids this.
- Short prompts: speculative and plain greedy texts differ after some tokens (6 to 512), because the server prefills them with
  traces of other shapes. Before these changes 1 of 14 matched its reference text.
- With scaled weights the BFP8 copy stays loaded for prefill, about 7 GB per chip.
- Loading takes 34 to 56 s.
