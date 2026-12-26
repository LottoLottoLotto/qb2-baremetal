# DeepSeek-V4.1-Flash 4-Chip Blackhole Persistent Decode Overlay Design

Hardware blueprint for the bare-metal `tt-lab` QB2 persistent decode overlay targeting **DeepSeek-V4.1-Flash-1214** on **4× Blackhole p300c** (`120` Tensix cores/chip, `1.5 MiB` L1/core, `32 GiB` GDDR6/chip across 8 channels, 4 bidirectional ERISC1 ring links/chip, `1,350 MHz` AICLK).

---

## 1. Model Geometry Summary (4-Chip Tensor Parallel)

| Parameter | Full Model | Per-Chip Shard (4-chip QB2) |
|---|---|---|
| Layers | `40` main + `3` DSpark (`mtp.0..2`) | Replicated control, TP=4 weights |
| Hidden dim (`DS_DIM`) | `5,120` (`160` tiles of 32) | Replicated activations; `80` cores × `64` elems for RMSNorm |
| Hyper-connections (`DS_HC_MULT`) | `4` Sinkhorn streams (`[4, M, 5120]` BF16) | Sharded across 80 cores (`512 B`/row/core) |
| Attention (MLA / DSA) | `64` Q heads, `512` shared latent KV, SWA-`128` (`160`-row ring), `4` Far-KV sources (`L2,8,14` 2:1; `L20` 1:1), `8` choosers (`top-512`) | `16` Q heads/chip, `wo_a` 2 head-groups/chip, `wo_b` RowParallel → ERISC1 All-Reduce |
| MoE Routed Experts | `384`/layer (`15,360` total), `top_k=6`, `hidden=2,304`, `route_scale=1.5`, `clamp=10.0` | `hidden/chip = 576` (`18` tiles), native MXFP4 (`540` pages × `8,704 B` = **`4.4824 MiB`/chip/expert**) |
| MoE Shared Expert | `1`/layer, `hidden=2,304` | `576`/chip (`w1, w3` ColParallel, `w2` RowParallel → ERISC1 All-Reduce), BFP8/FP8 |
| Engram (`L1, L14`) | `24` rows × `256` FP8 lookup on host (`[M, 6144]`), `wkv [25600, 6144]` | `wkv` BFP8 on-device; 24-row lookup streamed from host |
| LM Head | `129,280 × 5,120` | `32,320 × 5,120`/chip (`1,010` tiles), BFP8 target (`~176 MiB`) / BFP4 DSpark (`~93 MiB`) |
| DSpark Drafter (`mtp.0..2`) | `3` layers, `block_size=5`, `128` experts/layer (`384` total, `top_k=3`), Markov head (`rank=256`) | All `384` DSpark MXFP4 experts permanently resident (`1.72 GiB`/chip) |

---

## 2. Exact L1 Memory Map (`1.5 MiB` / Core, 120 Cores / Chip)

Preserves Blackhole Hard Law #3 (ARC L1 scratch `[0x10..0x1F]`) and resident `nc_tramp` (`[0x17F000..0x180000)`), sharing the exact rebalanced 4-RISC worker slots of `worker_5r_dec.ld` (`[0x157000..0x177000)`).

| L1 Address Range | Size | Purpose |
|---|---:|---|
| `0x000000..0x02C000` | `176 KiB` | `brisc_ds_dec` code/data (ARC scratch `[0x10..0x1F]` reserved) |
| `0x02C000..0x038000` | `48 KiB` | BRISC growth / stack headroom |
| `0x038000..0x038400` | `1 KiB` | `DsDecodeConfig` (static per-core/chip coords, DRAM/ETH maps, pool base) |
| `0x038400..0x038C00` | `2 KiB` | `DsStepMailbox` (host↔BRISC root-L1 MMIO doorbell, router-out, slots-ready) |
| `0x038C00..0x03A000` | `5 KiB` | `DsLayerDesc[43]` (`43 × 112 B = 4,816 B`: 40 main + 3 DSpark layers) |
| `0x03A000..0x03A400` | `1 KiB` | `DsWorkerMailbox` (5-RISC lockstep control & heartbeats) |
| `0x03A400..0x03B000` | `3 KiB` | `DsMxfp4OpDesc` (`256 B`), `DsHc4OpDesc` (`256 B`), `32×u64` cycle profiler |
| `0x03B000..0x03C000` | `4 KiB` | `sync_chip()` go/arrival (`140×16 B`), ERISC1 done (`4×16 B`) & trigger (`4×32 B`), `inv_rms`/partials |
| `0x03C000..0x040000` | `16 KiB` | Local Sinkhorn `hc_mult=4` 4-stream shard (`4 × 8 rows × 64 × 2 B = 4 KiB`) + norm weights + FP32 tmp |
| `0x040000..0x068000` | `160 KiB` | `X_ACT_L1`: BF16 activations (up to `8 rows × 5,120 × 2 B = 80 KiB` × 2 ping-pong) |
| `0x068000..0x0C0000` | `352 KiB` | `Y_L1`: ERISC1 4-chip collective staging (`4 chips × 80 KiB` FP32/BF16 + `32 KiB` pad) |
| `0x0C0000..0x0D4000` | `80 KiB` | `MXFP4_PAGE_RING`: 2× raw `8,704 B` DRAM page slots (`2×18 KiB`) + 2× staged BFP4_b tile slots (`2×16×576 B`) |
| `0x0D4000..0x10C000` | `224 KiB` | `MXFP4_EXPAND_L1`: expanded BFP8 weight tiles (`up to 200 tiles × 1,088 B = 217.6 KiB`) |
| `0x10C000..0x11C000` | `64 KiB` | `OUT_RING`: `4 slots × 16 KiB` FP32 matmul output ring |
| `0x11C000..0x157000` | `236 KiB` | `SCRATCH_L1`: MLA/DSA SWA-128 KV (`160×512×2 = 160 KiB`), Far-KV scores, router scores, Top-64 heaps |
| `0x157000..0x15C000` | `20 KiB` | `worker_ds_dec_ncrisc` code/data (MXFP4 page staging, HC4 RMSNorm, AR sum) |
| `0x15C000..0x163000` | `28 KiB` | `worker_ds_dec_trisc0` code/data (Unpacker: BFP4_b → SrcA; BF16/BFP8 → SrcB/SrcA) |
| `0x163000..0x170000` | `52 KiB` | `worker_ds_dec_trisc1` code/data (182-cycle MXFP4 SFPU replay + FPU MVMUL + SwiGLU) |
| `0x170000..0x177000` | `28 KiB` | `worker_ds_dec_trisc2` code/data (Packer: Dst → expanded BFP8 / FP32 `OUT_RING`) |
| `0x177000..0x17F000` | `32 KiB` | Reserved / extra staging |
| `0x17F000..0x180000` | `4 KiB` | Resident `nc_tramp` (untouched across overlay switches) |

---

## 3. Exact DRAM Memory Map per Chip (`32 GiB` GDDR6 / Chip, `~31.0 GiB` Usable)

All large weight matrices and expert slots are 8-channel striped (`ch = page_idx & 7` or `strip_idx & 7`) for full `~512 GB/s` aggregate GDDR6 bandwidth per chip.

| DRAM Region (Per Chip) | Format | Size / Chip | Notes |
|---|---|---:|---|
| 40L MLA/DSA Attention (`wq_a, wkv, wq_b, wo_a, wo_b`) | FP8 E4M3 + E8M0 | `1.44 GiB` | `38.54 MB/layer/chip` (exact column-sorted scale groups) |
| 4L Far-KV Compressors + 8L DSA Indexer Choosers | FP8 / BF16 | `0.25 GiB` | Sources `L2,8,14,20`; Choosers `L2,8,14,20,24,28,32,36` |
| 40L Shared Experts (`w1, w3, w2`) | BFP8 | `0.35 GiB` | `40 × 3 × 576 × 5,120 × 1.0625 B` |
| 40L Sinkhorn `hc_attn`/`hc_ffn` + Norms | FP32 | `0.15 GiB` | `2 × 24 × 20,480 × 4 B` per layer |
| 40L Router Gates (`[384, 5120]`) + Biases | BF16 / FP32 | `0.15 GiB` | Packed with next-layer lookahead router (`[768, 5120]`) |
| 2L Engram `wkv` (`L1, L14`) + Gates | BFP8 / FP32 | `0.31 GiB` | `engram.embed` stays on host RAM/NVMe (24 rows streamed) |
| Target LM Head (`32,320 × 5,120`) + Final Norm | BFP8 (or BF16) | `0.18 GiB` | `0.33 GiB` if BF16 |
| **Main Static Non-Expert Subtotal** | | **`2.83 GiB`** | |
| DSpark 3L Drafter (`mtp.0..2` + `384` MXFP4 experts + Markov + BFP4 Head) | MXFP4 / BFP8 / BFP4 | `2.50 GiB` | `384 × 4.4824 MiB = 1.72 GiB` experts + `0.78 GiB` attn/head |
| KV Cache: 40L SWA-128 Rings + 4L Far-KV (`32K` ctx) + 3L DSpark SWA | BF16 | `0.15 GiB` | `6.4 MiB` SWA-128 + `100 MiB` Far-KV @ 32K (`25 MiB` @ 8K) |
| Scratch / Slot Tables (`40 × 1,536 B`) / Embeddings / Logits | FP32 / BF16 | `0.52 GiB` | Includes `DsExpertSlotTable[40]` (`60 KiB`) + decode scratch |
| **Total Fixed Footprint (with DSpark)** | | **`6.00 GiB`** | **`3.50 GiB`** without DSpark |
| **On-Card MXFP4 Expert Slot Pool** | **MXFP4 (`8,704 B` pages)** | **`25.00 GiB`** | **`5,710` resident experts** (`37.2%` of `15,360`!) w/ DSpark; **`6,280`** (`40.9%`) plain |

**Expert Pool Math:**
- One MXFP4 expert shard on one chip = `540 pages × 8,704 B = 4,700,160 B` (`4.4824 MiB/chip`; `17.93 MiB` across 4 chips).
- All `15,360` experts = `68.85 GiB/chip` (`275.4 GiB` total).
- With `25.0 GiB/chip` dedicated to the on-card LRU/LFU slot pool (`5,710` slots), Zipfian routing yields an **~82–88% hit rate** (`~0.7–1.1` misses/layer at `B=1`), keeping PCIe Gen5 DMA completely hidden behind shared-expert + ERISC1 + attention compute.

---

## 4. Autonomous 40-Layer Host↔BRISC Expert-Streaming Protocol

Host communicates exclusively via **BAR0 window-0 direct MMIO** to `DsStepMailbox` (`DS_L1_STEP_MB_ADDR = 0x038400`) on Lead Core 0 of each chip (zero TLB reprogramming on the hot decode loop).

```
Host PCIe DMA Feeder (Pinned RAM -> 4x Blackhole GDDR6)        BRISC / Workers / ERISC1 (4x Blackhole)
───────────────────────────────────────────────────────        ─────────────────────────────────────────
1. Stage embed[M, 5120] + Engram[L1,L14] to DRAM
   Write DsStepMailbox.{op, m_rows, start_pos, ...}
   Write DsStepMailbox.go = ++seq  ──────────────────────────► 1. Lead Core 0 wakes, mcasts cmd to 120 cores
                                                               2. For layer l = 0 .. 39:
                                                                  a. Sinkhorn hc_attn + RMSNorm (80 cores)
                                                                  b. MLA/DSA SWA-128 + Far-KV attn + ERISC1 AR
                                                                  c. Sinkhorn hc_ffn + RMSNorm + fused Router
                                                                     (scores for layer l [384] + layer l+1 [384])
                                                                  d. Lead Core 0 writes top-6 unique_expert_ids[],
                                                                     next_layer_hint_ids[], router_weights[][]
2. Poll DsStepMailbox.router_seq  ◄───────────────────────────       and increments router_seq (FENCE)
   a. Resolve hits in on-card LRU/LFU slot table
   b. For each miss (typically 0..2 experts):                     e. OVERLAP WINDOW (zero stall!):
      - Evict cold slot, issue parallel 4-chip PCIe DMA              - Run Shared Expert SwiGLU (w1, w3, w2)
        of 4.48 MiB/chip (~0.35–0.66 ms/expert)                      - Trigger ERISC1 4-chip All-Reduce on
      - Pre-issue layer l+1 hint DMAs if PCIe idle                     shared-expert output
   c. Write resolved slot_addrs[0..N-1] + missing_mask
   d. Write slots_ready_seq = router_seq  ───────────────────►    f. Poll slots_ready_seq == router_seq
                                                                     Mcast slot_addrs[] to 120 cores
                                                                  g. Fused MXFP4 SwiGLU on 120 cores:
                                                                     - 108 cores: 6 experts x 18 hidden tiles
                                                                       (182-cyc SFPU unpack -> FPU MVMUL -> SiLU)
                                                                     - 80 cores: 160 output tiles (w2) in FP32 Dst
                                                                  h. ERISC1 4-chip All-Reduce + Sinkhorn post-mix
3. Poll DsStepMailbox.done == go  ◄─────────────────────────── 3. Final RMSNorm + LM Head -> write done = go
```

---

## 5. Cycle / Millisecond Budget (4× Blackhole p300c, `1,350 MHz` AICLK)

Assumptions: `1,350 MHz` AICLK (`1 ms = 1.35M cycles`), `~450 GB/s` sustained GDDR6/chip, `~100 GB/s` 4-lane ERISC1 ring (`~3.5 µs` latency for `20 KiB` FP32 `B=1` All-Reduce), `~85%` on-card MXFP4 expert hit rate (`~0.9` misses/layer at `B=1`, `~3.2` misses/layer at `M=6`), PCIe DMA `~0.50 ms/expert` overlapped with attention + shared expert + lookahead.

### A. Plain Decode (`B = 1`, `M = 1`, `ctx = 4K..8K`)

| Stage (Per Layer) | Bytes / Work per Chip | Cycles (@ 1.35 GHz) | Time (µs) |
|---|---:|---:|---:|
| Sinkhorn `hc_attn` + `hc_ffn` + RMSNorm (2×) | `2 × 4.0 MB` `fn` + `80` cores | `~27k` | `20 µs` |
| MLA/DSA Attention (FP8 `wq_a/wkv/wq_b/wo_a/wo_b` + SWA/Far-KV) | `38.5 MB` DRAM + scores | `~142k` | `105 µs` |
| Shared Expert SwiGLU (BFP8 `w1/w3/w2`) | `9.4 MB` DRAM | `~35k` | `26 µs` |
| Routed MoE: `6` MXFP4 Experts (`108` cores `w1/w3`, `80` cores `w2`) | `6 × 4.48 MB = 26.9 MB` DRAM + 182-cyc unpack | `~108k` | `80 µs` |
| ERISC1 4-Chip All-Reduce (Attn `wo_b` + MoE `w2`, `2 × 20 KiB`) | `2 × 20 KiB` ring AG + sum | `~14k` | `10 µs` |
| **Per-Layer On-Card Compute Total** | **`~82.8 MB`/layer/chip** | **`~326k`** | **`~241 µs`** |
| **40 Layers On-Card Subtotal** | **`~3.31 GB`/step/chip** | **`~13.0M`** | **`~9.65 ms`** |
| Final RMSNorm + LM Head (`32,320 × 5,120` BFP8) + `2L` Engram | `~180 MB` DRAM | `~0.58M` | `~0.43 ms` |
| Exposed PCIe Expert Miss Tail (after `L+1` lookahead + shared overlap) | `~0.15–0.30` unhidden misses/layer | `~4.0–8.0M` | `~3.0–6.0 ms` |
| **Total `B = 1` Plain Decode** | | **`~17.6–21.6M`** | **`~13.1–16.1 ms`** (**`62–76 tok/s`**) |

*(At 100% cache hit / hot working set: **`~10.1 ms/tok` = `~99 tok/s`**.)*

### B. DSpark Speculative Decode (`block_size = 5`, `M = 6` Verify Rows)

- **DSpark 3-Layer Draft (`mtp.0..2`, all 384 experts resident, zero PCIe misses)**:
  - `3` layers × (`~105 µs` attn + `~26 µs` shared + `~95 µs` 3-expert MXFP4 × 5 tokens + `~20 µs` Sinkhorn/ERISC1) ≈ `0.75 ms`
  - BFP4 Draft LM Head (`93 MB`) + 5-step Markov Head (`rank=256`) ≈ `0.45 ms`
  - **Total DSpark Draft**: **`~1.20 ms`** (5 draft tokens proposed).
- **Main Model 6-Row Verify (`M = 6`)**:
  - Attention + Shared Expert + Sinkhorn + LM Head are DRAM-bandwidth bound (`M=6` fits inside the same weight reads, `+15%` compute/comm): `~11.2 ms`.
  - Routed MoE (`~20–24` unique MXFP4 experts/layer across 6 tokens, unpacked once for all 6 rows): `40 × 280 µs ≈ 11.2 ms` on-card + `~6.0–10.0 ms` exposed PCIe miss tail.
  - **Total 6-Row Verify**: **`~28.4–32.4 ms`**.
- **Effective Throughput** (typical DSpark acceptance `3.5–4.2` draft tokens ⇒ `4.5–5.2` tokens per `~30–34 ms` cycle):
  - **`~135–170 tok/s`** (`~5.9–7.4 ms/tok` effective)!

---

## 6. Stage-1 Firmware Implementation & `rules.py` Integration

### Files Created
- `src/ds_fw_common.h`: Shared x86_64 + Blackhole RISC-V ABI (`DsDecodeConfig`, `DsLayerDesc`, `DsExpertSlotTable`, `DsStepMailbox`, `DsWorkerMailbox`, `DsHc4OpDesc`, `DsMxfp4OpDesc`, zero-`fdiv`/`fsqrt` `ds_math`).
- `src/brisc_ds_dec.cpp`: Stage-1 persistent BRISC overlay (`fast_boot_image` compatible, 120-core O(1) `sync_chip()`, 4-RISC worker bring-up, ERISC1 4-chip ring All-Reduce, `DsStepMailbox` host↔BRISC handshake, `hc_mult=4` RMSNorm + ERISC1 AR + MXFP4 tile unpack/matmul dispatch).
- `src/worker_ds_dec.cpp`: Co-resident 4-RISC worker firmware (`NCRISC` MXFP4 `8,704 B` page staging + HC4 RMSNorm + AR sum; `TRISC0` BFP4_b/BF16 unpack; `TRISC1` exact 20-instruction SFPU replay MXFP4 unpack + FPU MVMUL; `TRISC2` Dst pack).

### Verified SFPI Binary Sizes (`-Wall -Wextra -Werror`, zero `fdiv`/`fsqrt`/`fcvt.w.s.*rtz`)
| Artifact | Binary Size | L1 Slot Budget | Utilization |
|---|---:|---:|---:|
| `_out/brisc_ds_dec.bin` (`_out/brisc_ds_dec.inc`) | `4,436 B` | `176 KiB` (`0x2C000`) | `2.5%` |
| `_out/worker_ds_dec_ncrisc.bin` (`_out/worker_ds_dec_ncrisc.inc`) | `976 B` | `20 KiB` (`0x05000`) | `4.8%` |
| `_out/worker_ds_dec_trisc0.bin` (`_out/worker_ds_dec_trisc0.inc`) | `984 B` | `28 KiB` (`0x07000`) | `3.4%` |
| `_out/worker_ds_dec_trisc1.bin` (`_out/worker_ds_dec_trisc1.inc`) | `1,028 B` | `52 KiB` (`0x0D000`) | `1.9%` |
| `_out/worker_ds_dec_trisc2.bin` (`_out/worker_ds_dec_trisc2.inc`) | `900 B` | `28 KiB` (`0x07000`) | `3.1%` |

### Exact `rules.py` Snippet to Add
Add to `fw_incs`:
```python
        # --- DS_V41_DECODE ---
        '_out/brisc_ds_dec.inc',
        '_out/worker_ds_dec_ncrisc.inc',
        '_out/worker_ds_dec_trisc0.inc',
        '_out/worker_ds_dec_trisc1.inc',
        '_out/worker_ds_dec_trisc2.inc',
        # --- /DS_V41_DECODE ---
```
Add in `rules(ctx)` after the `brisc_nc_dec` block:
```python
    # --- DS_V41_DECODE ---
    add_fw_bin_inc(
        'brisc_ds_dec',
        ['src/brisc_entry.S', 'src/brisc_ds_dec.cpp', 'src/brisc_nc_dec.ld'],
        [sfpi_gxx, *sfpi_opts, '-Isrc', '-MMD', '-MF', '_out/brisc_ds_dec.d', '-nostdlib',
         '-Wl,-T,src/brisc_nc_dec.ld', '-Wl,--no-warn-rwx-segments',
         '-o', '_out/brisc_ds_dec.elf', 'src/brisc_entry.S', 'src/brisc_ds_dec.cpp'],
    )
    for role, risc_id, base_addr, limit_addr, stack_top in (
        ('ncrisc', 1, '0x157000', '0x15C000', '0xFFB02000'),
        ('trisc0', 2, '0x15C000', '0x163000', '0xFFB01000'),
        ('trisc1', 3, '0x163000', '0x170000', '0xFFB01000'),
        ('trisc2', 4, '0x170000', '0x177000', '0xFFB01000'),
    ):
        w_name = f'worker_ds_dec_{role}'
        add_fw_bin_inc(
            w_name,
            ['src/worker_5r_entry.S', 'src/worker_ds_dec.cpp', 'src/worker_5r_dec.ld'],
            [sfpi_gxx, *sfpi_opts, '-Isrc', f'-DDS_WORKER_RISC={risc_id}',
             f'-DWORKER_5R_STACK_TOP={stack_top}', '-MMD', '-MF', f'_out/{w_name}.d',
             '-nostdlib', '-Wl,-T,src/worker_5r_dec.ld', f'-Wl,--defsym=WORKER_5R_BASE={base_addr}',
             f'-Wl,--defsym=WORKER_5R_LIMIT={limit_addr}',
             '-Wl,--no-warn-rwx-segments', '-o', f'_out/{w_name}.elf',
             'src/worker_5r_entry.S', 'src/worker_ds_dec.cpp'],
        )
    # --- /DS_V41_DECODE ---
```
