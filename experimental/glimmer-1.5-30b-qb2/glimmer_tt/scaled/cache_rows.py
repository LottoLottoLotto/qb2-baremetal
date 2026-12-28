"""Write one cache row per user in a single op, instead of one paged_update_cache launch per user."""

from dataclasses import dataclass
from pathlib import Path

import ttnn

SRC = str(Path(__file__).resolve().parent / "cache_rows.cpp")


@dataclass
class Rows:
    """Rows of x going to cache [blocks, heads, positions per block, dim]. How x holds them:
    "head, user"  [1, heads, users, dim]
    "user, head"  [1, users, heads, dim]
    "flat"        [1, 1, users, heads * dim], from tile column `first` on
    """

    x: object
    cache: object
    order: str
    first: int = 0

    def layout(self, users):
        """tiles to read, then source tile and row steps per user and per head"""
        heads, width = self.cache.shape[1], self.cache.shape[3] // 32
        assert users <= 32 and heads <= 32 and (self.order == "flat" or self.first == 0)
        shape = {"head, user": (1, heads, width * 32), "user, head": (1, users, width * 32), "flat": (1, 1, None)}[self.order]
        assert (self.x.shape[0], self.x.shape[1]) == shape[:2] and shape[2] in (None, self.x.shape[3])
        assert self.x.shape[2] >= (heads if self.order == "user, head" else users) and self.x.padded_shape[2] == 32
        return {"head, user": (heads * width, 0, width, 1, 0), "user, head": (users * width, width, 0, 0, 1), "flat": (heads * width, 0, width, 1, 0)}[self.order]


def check(positions, block, blocks, table=None):
    """Call this on every position list before it is copied to the device: the kernel writes where it is told, so a wrong
    position or table entry would silently overwrite other DRAM. block: positions per block; table: default identity."""
    used = [p for p in positions if p != -1]
    assert all(0 <= p < block * (blocks if table is None else len(table)) for p in used), f"cache positions out of range: {positions}"
    places = [(p // block if table is None else int(table[p // block]), p % block) for p in used]
    assert all(0 <= b < blocks for b, _ in places), "page table entry outside the cache"
    assert len(set(places)) == len(places), f"two rows for one cache position: {positions}"


def write(device, items, positions, page_table=None):
    """items: list of Rows, one core each. positions: int32 [users], row-major; a negative one is skipped.
    page_table: int32 [any, blocks], row-major; row 0 is used."""
    users = positions.shape[-1]
    table = positions if page_table is None else page_table
    pos_bytes, table_bytes = users * 4, 0 if page_table is None else page_table.shape[-1] * 4
    kernels, cbs = [], []
    for i, it in enumerate(items):
        assert it.x.dtype == it.cache.dtype == ttnn.bfloat16, "rows are copied bit for bit"
        tiles, *steps = it.layout(users)
        core = ttnn.CoreCoord(i, 0)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        args = ttnn.RuntimeArgs()
        args[i][0] = [t.buffer_address() for t in (it.x, it.cache, positions, table)]
        ct = [users, it.cache.shape[1], it.cache.shape[3] // 32, it.cache.shape[2], it.first, tiles, *steps, pos_bytes, table_bytes]
        for t in (it.x, it.cache, positions, table):
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
            compile_time_args=ct, runtime_args=args, config=ttnn.ReaderConfigDescriptor()))
        size = tiles * 2048 + -(-pos_bytes // 64) * 64 + -(-table_bytes // 64) * 64
        cbs.append(ttnn.CBDescriptor(total_size=size, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=size)]))
    ttnn.generic_op([*(it.x for it in items), positions, table, *(it.cache for it in items)],
                    ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
