"""Streaming decode matmul x [1, K] @ W [K, N] on a grid of cores, for scaled BFP4 or plain BFP8 weights.

Weights are stored per core in reading order, one block of IN0_W x per_core_n tiles per DRAM page, so a block is one
read. Tiles are stock BFP4 / BFP8 tiles; only their order in DRAM differs from an interleaved tensor.
pack() runs on the host and can be done ahead of time; load() puts one packed matrix per chip on a device or mesh.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import ttnn

HERE = Path(__file__).resolve().parent
TILE = {4: 576, 8: 1088}


def bfp_tiles(x, bits):
    """x [..., 32, 32] on the BFP grid -> packed tiles [..., bytes]. Raises if a value is not exact."""
    lead = x.shape[:-2]
    f = x.reshape(-1, 2, 16, 2, 16).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 16).astype(np.float32)  # tile, face row, 16
    top = np.abs(f).max(2)
    e = np.frexp(top)[1]  # top = m * 2^e, m in [0.5, 1)
    m = np.ldexp(np.abs(f), (bits - 1 - e)[:, :, None])
    assert (m == np.rint(m)).all() and m.max() < 1 << (bits - 1), "not exact in this format"
    codes = m.astype(np.uint8) | ((f < 0).astype(np.uint8) << (bits - 1))
    exps = np.where(top > 0, e - 1 + 127, 0).astype(np.uint8)
    codes = codes.reshape(len(f), -1)
    if bits == 4:
        codes = codes[:, 0::2] | codes[:, 1::2] << 4
    return np.concatenate([exps, codes], 1).reshape(*lead, TILE[bits])


@dataclass
class Shape:
    kt: int
    nt: int
    in0_w: int
    n: int  # output tiles per core
    cores: int
    s_tiles: int  # scale tiles per core, 0 for BFP8 weights


@dataclass
class Weights:
    w: object
    s: object
    shape: Shape


def shape_of(K, N, scaled, cores=110, in0_w=8):
    kt, nt = K // 32, N // 32
    assert K % 32 == 0 and N % 32 == 0 and kt % in0_w == 0
    n = -(-nt // cores)
    return Shape(kt, nt, in0_w, n, -(-nt // n), -(-kt * n // 16) if scaled else 0)


def pack(W, J, sh):
    """W [K, N] numpy: BFP8-exact values, or with J [K, N / 16] the BFP4 part of the scaled format.

    Returns uint32 DRAM pages: weights [blocks * cores, words] and scales [cores, words] (None without J)."""

    def by_core(x, cols):  # [K, N] -> [core, k tile, n tile, 32, cols per tile]
        x = np.pad(x, ((0, 0), (0, (sh.cores * sh.n - sh.nt) * cols)))
        return x.reshape(sh.kt, 32, sh.cores, sh.n, cols).transpose(2, 0, 3, 1, 4)

    words = lambda b: np.ascontiguousarray(b).view(np.uint32)
    tiles = bfp_tiles(by_core(W, 32), 8 if J is None else 4).reshape(sh.cores, sh.kt // sh.in0_w, -1)
    w = words(tiles.transpose(1, 0, 2).reshape(-1, tiles.shape[2]))  # page = block * cores + core
    if J is None:
        return w, None
    j = by_core(J.astype(np.float32) / 8, 2)  # [core, k, n, 32, 2]
    count = sh.kt * sh.n
    rows = j.reshape(sh.cores, count, 2, 16, 2).transpose(0, 1, 2, 4, 3).reshape(sh.cores, count, 4, 16)  # tile, face, r
    rows = np.pad(rows, ((0, 0), (0, sh.s_tiles * 16 - count), (0, 0), (0, 0)))
    f = rows.reshape(sh.cores, sh.s_tiles, 16, 4, 16).transpose(0, 1, 3, 2, 4)  # core, scale tile, face, row, r
    t = np.concatenate([np.concatenate([f[:, :, 0], f[:, :, 1]], 3), np.concatenate([f[:, :, 2], f[:, :, 3]], 3)], 2)
    return w, words(bfp_tiles(t, 4).reshape(sh.cores, -1))


def load(device, w, s, sh):
    """w, s: uint32 torch tensors [chips, pages, words], one entry per chip of the mesh (chips = 1 on a device)."""
    chips = device.get_num_devices()
    assert len(w) == chips and (s is None) == (sh.s_tiles == 0)

    def dram(t):
        return ttnn.from_torch(
            t[:, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0) if chips > 1 else None)

    return Weights(dram(w), None if s is None else dram(s), sh)


def matmul(device, x, weights, memory_config=None, grid=(11, 10), fidelity=ttnn.MathFidelity.HiFi2, buffered=3):
    """x: interleaved BF16 [1, 1, M <= 32, K]. Returns interleaved BF16 [1, 1, M, N]. On a mesh every chip runs the
    same program on its own weights."""
    wt = weights.shape
    gx, gy = grid
    assert wt.cores <= gx * gy and x.dtype == ttnn.bfloat16 and x.shape[-1] == wt.kt * 32 and x.shape[-2] <= 32 and not x.is_sharded()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, x.shape[-2], wt.nt * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, memory_config or x.memory_config())
    C, R = ttnn.CoreCoord, ttnn.CoreRange
    all_cores = [(c % gx, c // gx) for c in range(gx * gy)]
    ranges = lambda cs: ttnn.CoreRangeSet([R(C(*c), C(*c)) for c in cs])
    grid_set, active = ttnn.CoreRangeSet([R(C(0, 0), C(gx - 1, gy - 1))]), ranges(all_cores[: wt.cores])
    blocks, tiles = wt.kt // wt.in0_w, wt.in0_w * wt.n
    scaled = wt.s_tiles > 0
    tile = TILE[4 if scaled else 8]
    noc = lambda c: device.worker_core_from_logical_core(C(*c))
    first, last = noc((0, 0)), noc((gx - 1, gy - 1))

    def cb(i, fmt, size, count):
        return ttnn.CBDescriptor(total_size=size * count, core_ranges=grid_set, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=size)])

    def kernel(src, cores, ct, rt, config):
        args = ttnn.RuntimeArgs()
        for (cx, cy), a in rt.items():
            args[cx][cy] = a
        return ttnn.KernelDescriptor(
            kernel_source=str(HERE / src), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores, compile_time_args=ct, runtime_args=args, config=config,
            defines=[("TTSIM", "1")] if "TT_METAL_SIMULATOR" in os.environ else [],
        )

    acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    scales = weights.s if scaled else weights.w
    read_rt, in0_rt = {}, {}
    for c, xy in enumerate(all_cores):
        on = c < wt.cores
        if on:
            read_rt[xy] = [c, weights.w.buffer_address(), scales.buffer_address()]
        # the in0 kernel runs on NoC 1, which walks a multicast rectangle from the far corner to the near one
        where = [last.x, last.y, first.x, first.y] if c == 0 else [first.x, first.y, 0, 0]
        in0_rt[xy] = [x.buffer_address(), out.buffer_address(), c * wt.n, max(0, min(wt.n, wt.nt - c * wt.n)) if on else 0, int(on), *where]
    in0_ct = lambda sender: [int(sender), blocks, wt.in0_w, gx * gy - 1, 0, 1, 1, *acc(x, out)]
    pick = lambda cs: {c: in0_rt[c] for c in cs}
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity, cfg.fp32_dest_acc_en, cfg.math_approx_mode = fidelity, True, False
    sub = next(d for d in (4, 3, 2, 1) if wt.n % d == 0)
    kernels = [
        kernel("stream_reader.cpp", active, [blocks, wt.cores, tiles, tiles * tile, wt.s_tiles, max(wt.s_tiles, 1) * 576, 1, *acc(weights.w, scales)], read_rt, ttnn.ReaderConfigDescriptor()),
        kernel("stream_in0.cpp", ranges(all_cores[:1]), in0_ct(True), pick(all_cores[:1]), ttnn.WriterConfigDescriptor()),
        kernel("stream_compute.cpp", active, [int(scaled), blocks, wt.in0_w, wt.n, sub, 1], {}, cfg),
    ]
    if gx * gy > 1:
        kernels.append(kernel("stream_in0.cpp", ranges(all_cores[1:]), in0_ct(False), pick(all_cores[1:]), ttnn.WriterConfigDescriptor()))
    cbs = [
        cb(0, ttnn.bfloat4_b if scaled else ttnn.bfloat8_b, tile, buffered * tiles),
        cb(2, ttnn.bfloat16, 2048, wt.kt), cb(4, ttnn.float32, 4096, wt.n), cb(16, ttnn.bfloat16, 2048, wt.n),
    ]
    # the compute kernel names these CBs in both modes
    cbs += [cb(1, ttnn.bfloat4_b, 576, max(wt.s_tiles, 1)), cb(3, ttnn.bfloat8_b, 1088, tiles if scaled else 1)]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid_set, initial_value=0) for i in (0, 1)]
    ttnn.generic_op([x, weights.w, scales, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
    return out
