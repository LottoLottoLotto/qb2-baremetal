// Largest K values of each of several rows of a BF16 tile tensor, for the tile columns of this core. No other core is
// involved: every core writes its own page of ROWS x K entries, unsorted, and the host merges them.
// An entry is (key << 16) | column; as int16, keys order like the values: the magnitude of negative ones is flipped.
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t first_row = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1);
constexpr uint32_t K = get_compile_time_arg_val(2), chunk = get_compile_time_arg_val(3);  // tiles read at a time
constexpr uint32_t FACE = 512, ROW = 32, HALF = 2 * FACE;                                 // rows 0..15 are in the first two faces

// heap[0] is the smallest of the K entries kept; put x in its place
inline void replace_smallest(int32_t* heap, int32_t x) {
    uint32_t i = 0;
    for (uint32_t c = 1; c < K; c = 2 * i + 1) {
        if (c + 1 < K && heap[c + 1] < heap[c]) {
            c++;
        }
        if (heap[c] >= x) {
            break;
        }
        heap[i] = heap[c];
        i = c;
    }
    heap[i] = x;
}

inline void scan_face(const uint32_t* words, uint32_t column, int32_t* heap) {
    int32_t least = heap[0] >> 16;
    auto offer = [&](int32_t bits, uint32_t col) {
        // While `least` is not negative, plain int16 order is enough: negative values are below it either way.
        const int32_t key = least >= 0 ? bits : bits ^ ((bits >> 15) & 0x7FFF);
        if (key > least) {
            replace_smallest(heap, static_cast<int32_t>((static_cast<uint32_t>(key) << 16) | col));
            least = heap[0] >> 16;
        }
    };
    for (uint32_t i = 0; i < 8; i++) {
        const uint32_t w = words[i];
        offer(static_cast<int32_t>(w << 16) >> 16, column + 2 * i);
        offer(static_cast<int32_t>(w) >> 16, column + 2 * i + 1);
    }
}
}  // namespace

void kernel_main() {
    constexpr auto src_args = TensorAccessorArgs<4>();
    constexpr auto out_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, get_arg_val<uint32_t>(0), 2048);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(1), rows * K * 4);
    const uint32_t page = get_arg_val<uint32_t>(2), begin = get_arg_val<uint32_t>(3), end = get_arg_val<uint32_t>(4);

    const uint32_t l1 = get_write_ptr(0), l1_out = get_write_ptr(1);
    int32_t* heaps = reinterpret_cast<int32_t*>(l1_out);
    for (uint32_t i = 0; i < rows * K; i++) {
        heaps[i] = INT32_MIN;
    }
    for (uint32_t t0 = begin; t0 < end; t0 += chunk) {
        const uint32_t n = end - t0 < chunk ? end - t0 : chunk;
        for (uint32_t t = 0; t < n; t++) {
            noc_async_read(src.get_noc_addr(t0 + t), l1 + t * HALF, HALF);
        }
        noc_async_read_barrier();
        for (uint32_t r = 0; r < rows; r++) {
            for (uint32_t t = 0; t < n; t++) {
                const uint32_t at = l1 + t * HALF + (first_row + r) * ROW, column = (t0 + t) * 32;
                scan_face(reinterpret_cast<const uint32_t*>(at), column, heaps + r * K);
                scan_face(reinterpret_cast<const uint32_t*>(at + FACE), column + 16, heaps + r * K);
            }
        }
    }
    noc_async_write(l1_out, out.get_noc_addr(page), rows * K * 4);
    noc_async_write_barrier();
}
