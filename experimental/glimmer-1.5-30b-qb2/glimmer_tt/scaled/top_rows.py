"""The largest k values of each row of a wide BF16 tensor: every core finds the best of its own columns, the host merges."""

from pathlib import Path

import numpy as np
import torch
import ttnn

SRC = str(Path(__file__).resolve().parent / "top_rows.cpp")
CHUNK = 16


def candidates(device, x, first_row, rows, k, cores=64, grid_x=11):
    """x: interleaved BF16 tiles [1, 1, <= 16 rows, N]. Returns uint32 [1, 1, cores, rows * k] for merge()."""
    tiles = x.padded_shape[3] // 32
    assert x.dtype == ttnn.bfloat16 and not x.is_sharded() and x.padded_shape[2] == 32 and first_row + rows <= 16
    assert tiles * 32 <= 1 << 16 and tiles >= cores, "columns are 16-bit, and every core needs one tile"
    assert rows * k * 4 % 64 == 0, "pages must keep the DRAM alignment"
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, cores, rows * k]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    where = [(c % grid_x, c // grid_x) for c in range(cores)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in where])
    args = ttnn.RuntimeArgs()
    for i, (cx, cy) in enumerate(where):
        args[cx][cy] = [x.buffer_address(), out.buffer_address(), i, tiles * i // cores, tiles * (i + 1) // cores]
    ct = [first_row, rows, k, CHUNK]
    for t in (x, out):
        ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
    kernel = ttnn.KernelDescriptor(kernel_source=SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=core_set,
                                   compile_time_args=ct, runtime_args=args, config=ttnn.ReaderConfigDescriptor())
    cbs = [ttnn.CBDescriptor(total_size=size, core_ranges=core_set, format_descriptors=[ttnn.CBFormatDescriptor(i, ttnn.uint32, size)])
           for i, size in enumerate((CHUNK * 1024, rows * k * 4))]
    ttnn.generic_op([x, out], ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs))
    return out


def merge(parts, n, rows, k, limit):
    """parts: one [cores, rows * k] tensor per chip, whose columns are n wide each; columns from `limit` on are padding.
    Returns the k largest values, float32, and their columns, both [rows, k], unsorted.

    Padding is dropped here, after the last core has chosen, so it must not be larger than that core's k best values.
    Glimmer's padded lm_head columns give exactly 0, so this fails only if a negative logit is among a row's k best;
    even then the drafter just makes a worse guess, which the target checks."""
    e = np.stack([p.numpy().view(np.uint32).reshape(-1, rows, k) for p in parts])  # [chips, cores, rows, k]
    ids = (e & 0xFFFF).astype(np.int64) + n * np.arange(len(parts))[:, None, None, None]
    keys = e.view(np.int32) >> 16
    keys[ids >= limit] = -32769
    keys, ids = (a.transpose(2, 0, 1, 3).reshape(rows, -1) for a in (keys, ids))
    best = np.argpartition(keys, keys.shape[1] - k, axis=1)[:, -k:]
    keys = np.take_along_axis(keys, best, 1)
    bits = (keys ^ ((keys >> 15) & 0x7FFF)).astype(np.int16)
    return torch.from_numpy(bits).view(torch.bfloat16).float(), torch.from_numpy(np.take_along_axis(ids, best, 1))
