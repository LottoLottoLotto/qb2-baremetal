"""Minimal OpenAI-compatible HTTP server for Muse-Glimmer-1.5-30B on 2x P300c (4 Blackhole chips).

Bound to 127.0.0.1 only. Endpoints:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions  (stream=true / false)

Paths:
  - Greedy (temperature == 0): Traced DFlash-2 speculative decoding + M=16 verify (exact greedy).
  - Sampled (temperature > 0): Plain M=1 decode with host-side seeded top-k/top-p sampling from full logits.
  - One request at a time via asyncio.Lock(); clean SIGTERM shutdown closing the 4-chip mesh.
"""
from __future__ import annotations

import asyncio
import datetime
import gc
import json
import os
import signal
import time
import tracemalloc
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import torch
import ttnn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from glimmer_tt.chat import EOM_ID, EOS_IDS, GlimmerChat
from glimmer_tt.config import GlimmerConfig
from glimmer_tt.dflash2 import DFlash2DrafterTT
from glimmer_tt.lifecycle import DeviceSession
from glimmer_tt.model import GlimmerModel
from glimmer_tt.spec_sample import (
    sample_from_sparse,
    speculative_verify_sample_block,
    target_topk_probs_from_logits,
)
from glimmer_tt.weights import ShardWeightLoader

MODEL_DIR = os.environ.get("GLIMMER_MODEL_DIR", "/models/Muse-Glimmer-1.5-30B")
MODEL_ID = os.environ.get("GLIMMER_MODEL_ID", "meta-models/Muse-Glimmer-1.5-30B")
MAX_SEQ_LEN = int(os.environ.get("GLIMMER_MAX_SEQ_LEN", "4096"))
DFLASH_CTX_SLOTS = int(os.environ.get("GLIMMER_DFLASH_CTX_SLOTS", "2048"))
CACHE_DIR = os.environ.get("GLIMMER_CACHE_DIR", "/scratch/glimmer_tt_cache")
# original: the released weights as BFP8. scaled: scaled-BFP4 weights, faster, about NVFP4 quality
WEIGHTS = os.environ.get("GLIMMER_WEIGHTS", "original")
SCALED_ROOT = os.environ.get("GLIMMER_SCALED_ROOT", "/scratch/bfp4_scaled")
if WEIGHTS not in ("original", "scaled"):
    raise ValueError(f"GLIMMER_WEIGHTS must be original or scaled, not {WEIGHTS!r}")


class ChatRequest(BaseModel):
    model: str = MODEL_ID
    messages: List[Dict[str, Any]]
    tools: Optional[List[Dict[str, Any]]] = None
    reasoning_effort: str = "xhigh"
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=64, ge=0)
    seed: Optional[int] = None
    stream: bool = False
    current_date: Optional[str] = None
    use_drafter: bool = True


def sample_next_token(logits: torch.Tensor, temperature: float, top_p: float, top_k: int, gen: torch.Generator) -> int:
    if temperature <= 0.0:
        return int(torch.argmax(logits).item())
    scaled = logits.float() / temperature
    if top_k > 0 and top_k < scaled.numel():
        vals, idxs = torch.topk(scaled, top_k)
        probs = torch.softmax(vals, dim=-1)
        if top_p < 1.0:
            cum = torch.cumsum(probs, dim=-1)
            mask = (cum - probs) > top_p
            probs = probs.masked_fill(mask, 0.0)
            probs = probs / probs.sum()
        choice = int(torch.multinomial(probs, 1, generator=gen).item())
        return int(idxs[choice].item())
    probs = torch.softmax(scaled, dim=-1)
    if top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_p, dim=-1)
        mask = (cum - sorted_p) > top_p
        sorted_p = sorted_p.masked_fill(mask, 0.0)
        sorted_p = sorted_p / sorted_p.sum()
        choice = int(torch.multinomial(sorted_p, 1, generator=gen).item())
        return int(sorted_idx[choice].item())
    return int(torch.multinomial(probs, 1, generator=gen).item())


class GlimmerEngine:
    def __init__(self):
        self.session: Optional[DeviceSession] = None
        self._raw_traces = None  # releases whatever verify and drafter traces are left when the engine closes
        self.mesh_device = None
        self.model: Optional[GlimmerModel] = None
        self.drafter: Optional[DFlash2DrafterTT] = None
        self.chat: Optional[GlimmerChat] = None
        self.load_s: float = 0.0
        self.lock = asyncio.Lock()
        self._prefix_tokens: List[int] = []
        self._prefix_aux: Optional[Dict[int, torch.Tensor]] = None
        self._drafter_prefix_valid: bool = False
        self._prev_max_pos: int = 0
        self._traces_captured: bool = False
        self._req_count: int = 0
        if os.environ.get("GLIMMER_TRACEMALLOC", "0") == "1":
            tracemalloc.start(10)

    def load(self):
        t0 = time.perf_counter()
        self.chat = GlimmerChat(MODEL_DIR)
        self.session = DeviceSession(
            fabric_config=ttnn.FabricConfig.FABRIC_1D_RING,
            num_command_queues=2,
            trace_region_size=256 * 1024 * 1024,
            install_sigterm=False,
        )
        self.session.open()
        self.mesh_device = self.session.mesh_device
        self._raw_traces = self.session.own_raw_traces()
        self._raw_traces.__enter__()
        cfg = GlimmerConfig.from_model_dir(MODEL_DIR, tp=4)
        scaled = WEIGHTS == "scaled"
        loader = ShardWeightLoader(f"{SCALED_ROOT}/scaled" if scaled else MODEL_DIR)
        self.model = GlimmerModel(
            self.mesh_device, cfg, loader,
            max_seq_len=MAX_SEQ_LEN,
            attn_dtype=ttnn.bfloat8_b,
            mlp_dtype=ttnn.bfloat8_b,
            lm_head_dtype=ttnn.bfloat8_b,
            num_links=2,
            topology=ttnn.Topology.Ring,
            use_sharded_decode_norm=True,
            tensor_cache_dir=f"{SCALED_ROOT}/cache_scaled" if scaled else CACHE_DIR,
            scaled_dir=f"{SCALED_ROOT}/packed" if scaled else None,
        )
        self.drafter = DFlash2DrafterTT(self.model, weight_dtype=ttnn.bfloat8_b, tensor_cache_dir=CACHE_DIR)
        self._traces_captured = False
        self._capture_startup_traces(warm=True)
        self.load_s = time.perf_counter() - t0
        print(f"[GlimmerEngine] Loaded + captured all traces in {self.load_s:.2f}s (max_seq_len={MAX_SEQ_LEN}, weights={WEIGHTS})", flush=True)

    def _capture_startup_traces(self, warm: bool = False):
        """Allocate and capture the persistent traces (zero per-request allocation for T<=2048).

        warm runs every graph once to compile it, which writes dummy rows into the KV caches: positions 0..127 and the
        slots of MAX_SEQ_LEN - 20 onwards, which a circular sliding cache shares with real positions. So it is only for
        startup. Capturing by itself records the commands without running them and leaves the caches as they are."""
        if self._traces_captured:
            return
        aux_indices = self.drafter.target_layer_indices
        self.model.allocate_prefill128_trace_buffers(aux_layer_indices=aux_indices)
        self.model.allocate_verify_trace_buffers(
            B=16, warmup_pos=MAX_SEQ_LEN - 20, aux_layer_indices=aux_indices, keep_logits=True
        )
        self.drafter.allocate_trace_buffers(ctx_slots=DFLASH_CTX_SLOTS)
        if warm:
            self._warm_up()
        self.model.capture_prefill128_trace()
        self.model.capture_verify_trace()
        self.drafter.capture_traces()
        self.drafter.capture_ondev_inject_trace(self.model._vtr_out_aux)
        self._traces_captured = True

    def _warm_up(self):
        self.model.warmup_prefill128_trace()
        self.model.warmup_verify_trace()
        self.drafter.warmup_traces()
        dummy_aux = [
            ttnn.from_torch(
                torch.zeros((1, 1, 16, 6656), dtype=torch.bfloat16),
                device=self.mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            )
            for _ in range(5)
        ]
        self.drafter.warmup_ondev_inject_trace(dummy_aux)
        for t in dummy_aux:
            t.deallocate(True)

    def _release_startup_traces(self):
        if not self._traces_captured:
            return
        self.drafter.release_traces()
        self.model.release_verify_trace()
        self.model.release_prefill128_trace()
        self._traces_captured = False

    def close(self):
        try:
            self._release_startup_traces()
        except Exception:
            pass
        if self.model is not None:
            try:
                self.model.release_decode_trace()
            except Exception:
                pass
        if self.session is not None:
            try:
                if self._raw_traces is not None:
                    self._raw_traces.__exit__(None, None, None)
                    self._raw_traces = None
            finally:
                self.session.close()
            self.session = None
            self.mesh_device = None
            print("[GlimmerEngine] Mesh device closed cleanly via DeviceSession.", flush=True)

    def generate_sync(self, req: ChatRequest):
        """Yields dicts: {'type': 'token', 'token_ids': [...]} and finally {'type': 'done', ...}."""
        cdate = req.current_date or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        try:
            _, prompt_ids = self.chat.encode(
                messages=req.messages,
                tools=req.tools,
                reasoning_effort=req.reasoning_effort,
                current_date=cdate,
                add_generation_prompt=True,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        T = len(prompt_ids)
        if T >= MAX_SEQ_LEN - 32:
            raise HTTPException(status_code=400, detail=f"Prompt length {T} exceeds max_seq_len={MAX_SEQ_LEN}")
        max_new = min(req.max_tokens, MAX_SEQ_LEN - T - 32)

        use_spec = bool(req.use_drafter)
        if use_spec and req.temperature == 0.0:
            path_name = "dflash2_speculative_greedy"
        elif use_spec and req.temperature > 0.0:
            path_name = "dflash2_speculative_sampled"
        elif req.temperature == 0.0:
            path_name = "plain_greedy"
        else:
            path_name = "plain_sampled"

        aux_indices = self.drafter.target_layer_indices
        aux_set = set(aux_indices)
        self._req_count += 1

        # Stage 12 exact prefix reuse (128-token aligned blocks)
        lcp = 0
        for a, b in zip(self._prefix_tokens, prompt_ids):
            if a == b:
                lcp += 1
            else:
                break
        l_reuse = (min(lcp, T - 1) // 128) * 128
        # Stage 24 circular sliding KV safety: ensure previous request did not overwrite [l_reuse - 2048 .. l_reuse - 1]
        if l_reuse > 0 and getattr(self.model, "use_circular_sliding_kv", False):
            sl_margin = (self.model.num_sliding_blocks - 32) * self.model.block_size
            if self._prev_max_pos > self.model.num_sliding_blocks * self.model.block_size and (self._prev_max_pos - l_reuse) > sl_margin:
                l_reuse = 0

        # Stage 18: 100% traced zero-allocation path for T <= 2048 with speculative drafter
        can_traced_fast = use_spec and (T <= self.model.cfg.sliding_window) and self._traces_captured

        rng = torch.Generator(device="cpu")
        if req.seed is not None:
            rng.manual_seed(int(req.seed))
        else:
            rng.seed()

        t_pf0 = time.perf_counter()
        t_cap_ms = 0.0
        logits0 = None
        tok0 = None
        aux_prefill = None

        if can_traced_fast:
            if l_reuse > 0 and not self._drafter_prefix_valid:
                l_reuse = 0
            if l_reuse == 0:
                self.drafter.reset_traced_kv()
            else:
                self.drafter._host_ctx_len = l_reuse

            pos = l_reuse
            while pos + 128 <= T:
                is_last = (pos + 128 == T)
                lg_c, aux_c = self.model.prefill_chunk128_traced(
                    prompt_ids[pos : pos + 128], start_pos=pos, return_logits=is_last, return_aux=True
                )
                self.drafter.inject_traced(aux_c, start_pos=pos)
                if is_last:
                    logits0 = lg_c
                pos += 128

            while pos < T:
                n = min(16, T - pos)
                sub = prompt_ids[pos : pos + n] + [0] * (16 - n)
                is_last = (pos + n == T)
                if not is_last:
                    self.model.verify_step_traced_kv_only(sub, pos)
                    self.drafter.inject_from_verify_traced(start_pos=pos, n_inj=n)
                elif req.temperature == 0.0:
                    next_toks, _ = self.model.verify_step_traced(sub, pos)
                    tok0 = next_toks[n - 1]
                    self.drafter.inject_from_verify_traced(start_pos=pos, n_inj=n)
                else:
                    lg_b, _ = self.model.verify_step_traced_with_logits(sub, pos)
                    logits0 = lg_b[n - 1].to(torch.float32)
                    self.drafter.inject_from_verify_traced(start_pos=pos, n_inj=n)
                pos += n

            t_pf = time.perf_counter() - t_pf0
            self._prefix_tokens = list(prompt_ids)
            self._prefix_aux = None
            self._drafter_prefix_valid = True

            if tok0 is None:
                tok0 = sample_next_token(logits0, req.temperature, req.top_p, req.top_k, rng)
            gen_ids = [tok0]
            yield {"type": "tokens", "token_ids": [tok0]}

            t_dec0 = time.perf_counter()
            cycles = 0
            if tok0 not in EOS_IDS and max_new > 1:
                is_sampled = req.temperature > 0.0
                anchor = tok0
                pos = T
                while len(gen_ids) < max_new and anchor not in EOS_IDS:
                    draft_toks = self.drafter.draft_block_traced(anchor, pos)
                    if is_sampled:
                        logits_16, _ = self.model.verify_step_traced_with_logits([anchor] + draft_toks, pos)
                        accepted, _ = speculative_verify_sample_block(
                            logits_16, draft_toks, rng,
                            temperature=req.temperature, top_p=req.top_p, top_k=req.top_k,
                        )
                    else:
                        target_next, _ = self.model.verify_step_traced([anchor] + draft_toks, pos)
                        n_match = 0
                        for k in range(15):
                            if target_next[k] == draft_toks[k]:
                                n_match += 1
                            else:
                                break
                        accepted = target_next[: n_match + 1]
                    trimmed = []
                    hit_eos = False
                    for tid in accepted:
                        trimmed.append(tid)
                        if tid in EOS_IDS or len(gen_ids) + len(trimmed) >= max_new:
                            hit_eos = True
                            break
                    if not hit_eos:
                        self.drafter.inject_from_verify_traced(start_pos=pos, n_inj=len(trimmed))
                    gen_ids.extend(trimmed)
                    yield {"type": "tokens", "token_ids": trimmed}
                    anchor = trimmed[-1]
                    pos += len(trimmed)
                    cycles += 1
                if pos > DFLASH_CTX_SLOTS:
                    self._drafter_prefix_valid = False
        else:
            # Long prompt (T > 2048) or plain decode (use_spec=False): release startup traces, run untraced prefill, restore
            if use_spec and l_reuse > 0 and self._prefix_aux is None:
                l_reuse = 0
            self._release_startup_traces()
            self._drafter_prefix_valid = False
            try:
                if l_reuse > 0:
                    if use_spec:
                        logits0, aux_suffix = self.model.prefill_chunked(
                            prompt_ids, start_pos=l_reuse, aux_layer_indices=aux_set, assert_ownership=True
                        )
                        aux_prefill = {
                            k: torch.cat([self._prefix_aux[k][:l_reuse], aux_suffix[k]], dim=0)
                            for k in aux_indices
                        }
                    else:
                        logits0 = self.model.prefill_chunked(prompt_ids, start_pos=l_reuse, assert_ownership=True)
                else:
                    if use_spec:
                        logits0, aux_prefill = self.model.prefill_chunked(
                            prompt_ids, start_pos=0, aux_layer_indices=aux_set, assert_ownership=True
                        )
                    else:
                        logits0 = self.model.prefill_chunked(prompt_ids, start_pos=0, assert_ownership=True)
                t_pf = time.perf_counter() - t_pf0
                self._prefix_tokens = list(prompt_ids)
                self._prefix_aux = aux_prefill

                tok0 = sample_next_token(logits0, req.temperature, req.top_p, req.top_k, rng)
                gen_ids = [tok0]
                yield {"type": "tokens", "token_ids": [tok0]}

                t_dec0 = time.perf_counter()
                cycles = 0
                if tok0 not in EOS_IDS and max_new > 1:
                    if use_spec:
                        is_sampled = req.temperature > 0.0
                        t_cap0 = time.perf_counter()
                        self._capture_startup_traces()
                        self.drafter.reset_traced_kv()
                        if T > DFLASH_CTX_SLOTS:
                            aux_tail = {k: v[T - DFLASH_CTX_SLOTS :] for k, v in aux_prefill.items()}
                            self.drafter.inject_traced(aux_tail, start_pos=T - DFLASH_CTX_SLOTS)
                        else:
                            self.drafter.inject_traced(aux_prefill, start_pos=0)
                        t_cap_ms = (time.perf_counter() - t_cap0) * 1000.0

                        t_dec0 = time.perf_counter()
                        anchor = tok0
                        pos = T
                        while len(gen_ids) < max_new and anchor not in EOS_IDS:
                            draft_toks = self.drafter.draft_block_traced(anchor, pos)
                            if is_sampled:
                                logits_16, _ = self.model.verify_step_traced_with_logits([anchor] + draft_toks, pos)
                                accepted, _ = speculative_verify_sample_block(
                                    logits_16, draft_toks, rng,
                                    temperature=req.temperature, top_p=req.top_p, top_k=req.top_k,
                                )
                            else:
                                target_next, _ = self.model.verify_step_traced([anchor] + draft_toks, pos)
                                n_match = 0
                                for k in range(15):
                                    if target_next[k] == draft_toks[k]:
                                        n_match += 1
                                    else:
                                        break
                                accepted = target_next[: n_match + 1]
                            trimmed = []
                            hit_eos = False
                            for tid in accepted:
                                trimmed.append(tid)
                                if tid in EOS_IDS or len(gen_ids) + len(trimmed) >= max_new:
                                    hit_eos = True
                                    break
                            if not hit_eos:
                                self.drafter.inject_from_verify_traced(start_pos=pos, n_inj=len(trimmed))
                            gen_ids.extend(trimmed)
                            yield {"type": "tokens", "token_ids": trimmed}
                            anchor = trimmed[-1]
                            pos += len(trimmed)
                            cycles += 1
                    elif req.temperature == 0.0:
                        self.model.init_decode_trace(warmup_pos=T)  # its warm-up writes the row that the first step writes again
                        try:
                            t_dec0 = time.perf_counter()
                            tok = tok0
                            for step in range(max_new - 1):
                                tok = self.model.decode_step_traced(tok, T + step)
                                gen_ids.append(tok)
                                yield {"type": "tokens", "token_ids": [tok]}
                                cycles += 1
                                if tok in EOS_IDS:
                                    break
                        finally:
                            self.model.release_decode_trace()
                    else:
                        tok = tok0
                        for step in range(max_new - 1):
                            logits_i = self.model.decode_step(tok, T + step)
                            tok = sample_next_token(logits_i, req.temperature, req.top_p, req.top_k, rng)
                            gen_ids.append(tok)
                            yield {"type": "tokens", "token_ids": [tok]}
                            cycles += 1
                            if tok in EOS_IDS:
                                break
            finally:
                if not self._traces_captured:
                    self._capture_startup_traces()

        t_dec = time.perf_counter() - t_dec0
        self._prev_max_pos = T + len(gen_ids)
        n_dec = max(len(gen_ids) - 1, 0)
        seg = self.chat.split_thinking_and_final(gen_ids)
        finish_reason = "stop" if (gen_ids and gen_ids[-1] in EOS_IDS) else "length"
        yield {
            "type": "done",
            "prompt_tokens": T,
            "completion_tokens": len(gen_ids),
            "generated_ids": gen_ids,
            "finish_reason": finish_reason,
            "thinking_text": seg["thinking_text"],
            "final_text": seg["final_text"],
            "raw_text": seg["raw_text"],
            "timings": {
                "path": path_name,
                "prefix_reused_tokens": l_reuse,
                "trace_capture_ms": round(t_cap_ms, 2),
                "ttft_ms": round(t_pf * 1000.0, 2),
                "prefill_tok_per_s": round(T / max(t_pf, 1e-6), 2),
                "decode_ms": round(t_dec * 1000.0, 2),
                "decode_tok_per_s": round(n_dec / max(t_dec, 1e-6), 2) if n_dec > 0 else 0.0,
                "cycles": cycles,
            },
        }


engine = GlimmerEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.load()
    try:
        yield
    finally:
        engine.close()


app = FastAPI(title="Glimmer-TT OpenAI Server", lifespan=lifespan)


@app.get("/health")
async def health():
    return {
        "status": "ok" if engine.mesh_device is not None else "loading",
        "model": MODEL_ID,
        "weights": WEIGHTS,
        "load_s": round(engine.load_s, 2),
        "max_seq_len": MAX_SEQ_LEN,
        "dflash_ctx_slots": DFLASH_CTX_SLOTS,
        "traces_captured": engine._traces_captured,
        "req_count": engine._req_count,
    }


@app.get("/debug/mem")
async def debug_mem():
    rss_kb = 0
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
                    break
    except Exception:
        pass
    out = {
        "rss_mib": round(rss_kb / 1024.0, 2),
        "req_count": engine._req_count,
        "gc_counts": list(gc.get_count()),
        "traces_captured": engine._traces_captured,
    }
    if tracemalloc.is_tracing():
        cur, peak = tracemalloc.get_traced_memory()
        snap = tracemalloc.take_snapshot()
        top = [str(s) for s in snap.statistics("lineno")[:10]]
        out["tracemalloc_cur_mib"] = round(cur / (1024.0 * 1024.0), 2)
        out["tracemalloc_peak_mib"] = round(peak / (1024.0 * 1024.0), 2)
        out["tracemalloc_top10"] = top
    return out


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local-tt"}],
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest):
    req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    if not req.stream:
        async with engine.lock:
            final_ev = None
            for ev in engine.generate_sync(req):
                if ev["type"] == "done":
                    final_ev = ev
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": final_ev["final_text"],
                    "reasoning_content": final_ev["thinking_text"] or None,
                },
                "finish_reason": final_ev["finish_reason"],
            }],
            "usage": {
                "prompt_tokens": final_ev["prompt_tokens"],
                "completion_tokens": final_ev["completion_tokens"],
                "total_tokens": final_ev["prompt_tokens"] + final_ev["completion_tokens"],
            },
            "timings": final_ev["timings"],
            "generated_ids": final_ev["generated_ids"],
        }

    async def sse_gen():
        async with engine.lock:
            for ev in engine.generate_sync(req):
                if ev["type"] == "tokens":
                    chunk_text = engine.chat.decode(ev["token_ids"], skip_special_tokens=False)
                    payload = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {"content": chunk_text}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                    await asyncio.sleep(0)
                elif ev["type"] == "done":
                    payload = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": ev["finish_reason"]}],
                        "usage": {
                            "prompt_tokens": ev["prompt_tokens"],
                            "completion_tokens": ev["completion_tokens"],
                            "total_tokens": ev["prompt_tokens"] + ev["completion_tokens"],
                        },
                        "timings": ev["timings"],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                    yield "data: [DONE]\n\n"

    return StreamingResponse(sse_gen(), media_type="text/event-stream")
