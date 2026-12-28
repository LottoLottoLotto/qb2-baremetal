// Streams one core's weights: block b is DRAM page b * CORES + core, holding IN0_W x N tiles contiguously.
// The scales (36 B per weight tile) are loaded once, up front, together with the first block.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_w = 0, cb_s = 1;
    constexpr uint32_t blocks = get_compile_time_arg_val(0), cores = get_compile_time_arg_val(1);
    constexpr uint32_t tiles = get_compile_time_arg_val(2), page = get_compile_time_arg_val(3);
    constexpr uint32_t s_tiles = get_compile_time_arg_val(4), s_page = get_compile_time_arg_val(5);
    constexpr uint32_t reps = get_compile_time_arg_val(6);
    constexpr auto w_args = TensorAccessorArgs<7>();
    constexpr auto s_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const uint32_t core = get_arg_val<uint32_t>(0);
    const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(1), page);
    const auto s = TensorAccessor(s_args, get_arg_val<uint32_t>(2), s_page);

    if constexpr (s_tiles > 0) {
        cb_reserve_back(cb_s, s_tiles);
        noc_async_read_page(core, s, get_write_ptr(cb_s));
    }
    for (uint32_t i = 0; i < blocks * reps; i++) {
        cb_reserve_back(cb_w, tiles);
        noc_async_read_page(i % blocks * cores + core, w, get_write_ptr(cb_w));
        noc_async_read_barrier();
        if (i == 0 && s_tiles > 0) {
            cb_push_back(cb_s, s_tiles);
        }
        cb_push_back(cb_w, tiles);
    }
}
