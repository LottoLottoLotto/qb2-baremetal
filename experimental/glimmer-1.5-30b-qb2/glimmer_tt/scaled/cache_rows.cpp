// Writes rows of a BF16 tile tensor into a BF16 cache at given positions, one row per user. Only the bytes of those
// rows are written, so nothing is read back and rows that share a cache tile cannot overwrite each other.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb = 0, TILE = 2048, FACE = 512, ROW = 32;  // ROW: 16 BF16 values, one face row
    constexpr uint32_t users = get_compile_time_arg_val(0), heads = get_compile_time_arg_val(1);
    constexpr uint32_t width = get_compile_time_arg_val(2), block = get_compile_time_arg_val(3);  // tiles, positions
    // source tile of (user, head) = first + user * tile_u + head * tile_h, its row = user * row_u + head * row_h
    constexpr uint32_t first = get_compile_time_arg_val(4), tiles = get_compile_time_arg_val(5);
    constexpr uint32_t tile_u = get_compile_time_arg_val(6), tile_h = get_compile_time_arg_val(7);
    constexpr uint32_t row_u = get_compile_time_arg_val(8), row_h = get_compile_time_arg_val(9);
    constexpr uint32_t pos_bytes = get_compile_time_arg_val(10), table_bytes = get_compile_time_arg_val(11);  // 0: no table
    constexpr auto src_args = TensorAccessorArgs<12>();
    constexpr auto cache_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, get_arg_val<uint32_t>(0), TILE);
    const auto cache = TensorAccessor(cache_args, get_arg_val<uint32_t>(1), TILE);
    const auto positions = TensorAccessor(pos_args, get_arg_val<uint32_t>(2), pos_bytes);
    const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(3), table_bytes ? table_bytes : pos_bytes);

    const uint32_t l1 = get_write_ptr(cb), l1_pos = l1 + tiles * TILE, l1_table = l1_pos + ((pos_bytes + 63) & ~63);
    for (uint32_t t = 0; t < tiles; t++) {
        noc_async_read_page(first + t, src, l1 + t * TILE);
    }
    noc_async_read_page(0, positions, l1_pos);
    if constexpr (table_bytes > 0) {
        noc_async_read_page(0, table, l1_table);
    }
    noc_async_read_barrier();
    const auto pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(l1_pos);
    const auto phys = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_table);

    auto row_offset = [](uint32_t r) { return (r / 16) * 2 * FACE + (r % 16) * ROW; };
    for (uint32_t u = 0; u < users; u++) {
        if (pos[u] < 0) {
            continue;  // this row is not wanted
        }
        const uint32_t p = pos[u], b = table_bytes > 0 ? phys[p / block] : p / block;
        const uint32_t to = row_offset(p % 32);
        for (uint32_t h = 0; h < heads; h++) {
            const uint32_t page = ((b * heads + h) * (block / 32) + (p % block) / 32) * width;
            const uint32_t from = l1 + (u * tile_u + h * tile_h) * TILE + row_offset(u * row_u + h * row_h);
            for (uint32_t w = 0; w < width; w++) {
                for (uint32_t side = 0; side < 2 * FACE; side += FACE) {
                    noc_async_write(from + w * TILE + side, cache.get_noc_addr(page + w, to + side), ROW);
                }
            }
        }
    }
    noc_async_write_barrier();
}
