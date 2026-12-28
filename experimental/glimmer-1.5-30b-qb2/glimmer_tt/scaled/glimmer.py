"""Glimmer's four decode matrices per layer, per chip, in the streaming scaled-BFP4 layout.

Pack on the host once (CPU only): python -m glimmer_tt.scaled.glimmer <codes dir> <out dir> [first layer] [end layer]
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from glimmer_tt.scaled import stream

TP = 4
# K, N per chip and in0 block (weight reads of about 9 to 15 KB)
MATRICES = {"wqkvg": (6656, 2304, 26), "wo": (1024, 6656, 8), "wmlp13": (6656, 9984, 8), "wdown_mlp": (4992, 6656, 13)}
SHAPES = {k: stream.shape_of(K, N, True, in0_w=b) for k, (K, N, b) in MATRICES.items()}


def per_chip(get, hd=128, kv_heads=2):
    """get(name) -> [in, out]-shaped tensor whose outputs may be grouped in 16s (BFP4 part or block scales).

    Same split as GlimmerDecoderLayer: wqkvg = Q | K | V | gate with the chip's own KV head, wmlp13 = gate | up."""
    q, k, v, g = (get(f"self_attn.{n}_proj") for n in ("q", "k", "v", "gate"))
    kv = lambda t, c: t.chunk(kv_heads, 1)[c * kv_heads // TP]
    cols = lambda t: t.chunk(TP, 1)
    out = {"wqkvg": [torch.cat([cols(q)[c], kv(k, c), kv(v, c), cols(g)[c]], 1) for c in range(TP)]}
    out["wo"] = list(get("self_attn.o_proj").chunk(TP, 0))
    out["wmlp13"] = [torch.cat([a, b], 1) for a, b in zip(cols(get("mlp.gate_proj")), cols(get("mlp.up_proj")))]
    out["wdown_mlp"] = list(get("mlp.down_proj").chunk(TP, 0))
    return out


IN = {"self_attn.o_proj": 4096, "mlp.down_proj": 19968}  # every other projection reads the 6656-wide hidden state


def unpack_codes(codes):
    """step2_run.pack_codes -> (BFP4 part, scale index) getters over [in, out]."""

    def b(name):
        m = codes[f"{name}.m"]
        v = torch.stack([m & 15, m >> 4], 1).reshape(-1, 16).to(torch.float32) - 7
        return torch.ldexp(v, codes[f"{name}.e"].int()[:, None] - 3).reshape(IN.get(name, 6656), -1)

    return b, lambda name: codes[f"{name}.j"].reshape(IN.get(name, 6656), -1)


def pack_layer(codes):
    b, j = unpack_codes(codes)
    B, J, out = per_chip(b), per_chip(j), {}
    for name, sh in SHAPES.items():
        pages = [stream.pack(w.contiguous().numpy(), s.contiguous().numpy(), sh) for w, s in zip(B[name], J[name])]
        for key, part in zip("ws", zip(*pages)):
            out[f"{name}.{key}"] = torch.stack([torch.from_numpy(p.view("int32")) for p in part])
    return out


def load_scaled_layer(mesh_device, scaled_dir, i):
    t = load_file(Path(scaled_dir) / f"layer_{i:02d}.safetensors")
    u32 = lambda k: t[k].view(torch.uint32)
    return {name: stream.load(mesh_device, u32(f"{name}.w"), u32(f"{name}.s"), sh) for name, sh in SHAPES.items()}


if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:3])
    first, end = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 52)
    torch.set_num_threads(6)
    dst.mkdir(parents=True, exist_ok=True)
    for i in range(first, end):
        out = pack_layer(load_file(src / f"scaled_{i:02d}.safetensors"))
        tmp = dst / f"tmp_{i:02d}"
        save_file(out, tmp)
        tmp.rename(dst / f"layer_{i:02d}.safetensors")
        print(f"layer {i}: {sum(v.numel() * 4 for v in out.values()) / 1e6:.0f} MB", flush=True)
