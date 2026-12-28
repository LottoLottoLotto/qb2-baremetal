// in0 broadcast and output write. The sender reads each block of in0 and multicasts it to the rest of the grid;
// every core then writes its N output tiles. Cores without work (active = 0) only take part in the handshake.
#include "api/dataflow/dataflow_api.h"

void multiply() {
    constexpr uint32_t cb_x = 2, cb_out = 16;
    constexpr bool sender = get_compile_time_arg_val(0);
    constexpr uint32_t blocks = get_compile_time_arg_val(1), in0_w = get_compile_time_arg_val(2);
    constexpr uint32_t receivers = get_compile_time_arg_val(3);
    constexpr uint32_t ready_id = get_compile_time_arg_val(4), valid_id = get_compile_time_arg_val(5);
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const uint32_t x_addr = get_arg_val<uint32_t>(0), out_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_first = get_arg_val<uint32_t>(2), out_n = get_arg_val<uint32_t>(3);
    const uint32_t active = get_arg_val<uint32_t>(4);
    // sender: multicast rectangle, start and end already ordered for this kernel's NoC; receiver: sender x, y
    const uint32_t x0 = get_arg_val<uint32_t>(5), y0 = get_arg_val<uint32_t>(6);
    const uint32_t x1 = get_arg_val<uint32_t>(7), y1 = get_arg_val<uint32_t>(8);

    const uint32_t tile = get_local_cb_interface(cb_x).fifo_page_size;
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(ready_id));
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(valid_id));

    // The CB holds all of in0, so one handshake covers the whole matmul; `valid` then counts the blocks delivered.
    cb_reserve_back(cb_x, blocks * in0_w);
    if constexpr (sender) {
        const auto x = TensorAccessor(x_args, x_addr, tile);
        const uint32_t l1 = get_write_ptr(cb_x);
        auto read_block = [&](uint32_t b) {
            for (uint32_t k = b * in0_w; k < (b + 1) * in0_w; k++) {
                noc_async_read_page(k, x, l1 + k * tile);
            }
        };
        read_block(0);
        if constexpr (receivers > 0) {
            noc_semaphore_wait(ready, receivers);
            noc_semaphore_set(ready, 0);
        }
        for (uint32_t b = 0; b < blocks; b++) {
            noc_async_read_barrier();
            if (b + 1 < blocks) {
                read_block(b + 1);  // arrives while this block is being sent
            }
            if constexpr (receivers > 0) {
                // CBs are laid out identically on every core, so a block lands at the same L1 address
                const uint32_t block = l1 + b * in0_w * tile, count = get_semaphore(valid_id);
                noc_async_write_multicast(block, get_noc_multicast_addr(x0, y0, x1, y1, block), in0_w * tile, receivers);
                // Two writes on one VC arrive in order but may commit to L1 out of order. The acknowledgements say the
                // block is in every receiver's L1, so the count cannot overtake it. They also cover the previous count,
                // so `valid` is free to change.
                noc_async_write_barrier();
                noc_semaphore_set(valid, b + 1);
                noc_semaphore_wait(valid, b + 1);  // the store has reached L1 before the NoC reads it
                noc_semaphore_set_multicast(count, get_noc_multicast_addr(x0, y0, x1, y1, count), receivers);
            }
            cb_push_back(cb_x, in0_w);
        }
        noc_async_write_barrier();
    } else {
        noc_semaphore_set(valid, 0);
        noc_semaphore_inc(get_noc_addr(x0, y0, get_semaphore(ready_id)), 1);
        for (uint32_t b = 0; b < blocks; b++) {
            noc_semaphore_wait_min(valid, b + 1);
            cb_push_back(cb_x, in0_w);
        }
        noc_async_atomic_barrier();
        if (!active) {
            cb_pop_front(cb_x, blocks * in0_w);
        }
    }

    if (active) {
        const uint32_t out_tile = get_local_cb_interface(cb_out).fifo_page_size;
        const auto out = TensorAccessor(out_args, out_addr, out_tile);
        cb_wait_front(cb_out, get_local_cb_interface(cb_out).fifo_num_pages);
        for (uint32_t i = 0; i < out_n; i++) {
            noc_async_write_page(out_first + i, out, get_read_ptr(cb_out) + i * out_tile);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, get_local_cb_interface(cb_out).fifo_num_pages);
    }
}

void kernel_main() {
    constexpr uint32_t reps = get_compile_time_arg_val(6);
    for (uint32_t r = 0; r < reps; r++) {
        multiply();
    }
}
