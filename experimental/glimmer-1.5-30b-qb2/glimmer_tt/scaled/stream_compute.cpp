// Streaming matmul for one output tile row: out[1, N] = sum over blocks of x[1, IN0_W] * w[IN0_W, N].
// SCALED: w arrives as BFP4 plus block scales and is expanded to BFP8 block by block, while the reader fetches
// the next block. Otherwise w is used as it arrives. Partial sums accumulate in L1 as FP32.
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "scaled_bfp4.h"

constexpr bool SCALED = get_compile_time_arg_val(0);
constexpr uint32_t BLOCKS = get_compile_time_arg_val(1);
constexpr uint32_t IN0_W = get_compile_time_arg_val(2);
constexpr uint32_t N = get_compile_time_arg_val(3);
constexpr uint32_t SUB = get_compile_time_arg_val(4);  // output tiles per Dst fill, divides N
constexpr uint32_t REPS = get_compile_time_arg_val(5);  // repeats the whole matmul, for timing
constexpr uint32_t cb_w = 0, cb_s = 1, cb_x = 2, cb_tmp = 3, cb_part = 4, cb_out = 16;
constexpr uint32_t W = IN0_W * N, DST = 4;
constexpr uint32_t cb_in1 = SCALED ? cb_tmp : cb_w;

ALWI void l1_acc(bool on) {
#ifdef TTSIM  // ttsim rejects Disable_pack_zero_flags, which the stock call sets alongside
    PACK((cfg_reg_rmw_tensix<THCON_SEC0_REG1_Pack_L1_Acc_RMW>(on)));
#else
    pack_reconfig_l1_acc(on);
#endif
}

inline void expand_block(uint32_t b) {
    for (uint32_t t = 0; t < W; t += DST) {
        const uint32_t n = W - t < DST ? W - t : DST;
        cb_reserve_back(cb_tmp, n);
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; i++) {
            scaled_bfp4::expand_tile(cb_w, cb_s, t + i, b * W + t + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; i++) {
            pack_tile(i, cb_tmp);
        }
        tile_regs_release();
        cb_push_back(cb_tmp, n);
    }
}

inline void multiply(bool first) {
    if (!SCALED && !first) {
        reconfig_data_format(cb_w, cb_x);
        pack_reconfig_data_format(cb_part);
        mm_block_init_short(cb_x, cb_w, 0, SUB, 1, IN0_W);
    }
    cb_reserve_back(cb_part, N);
    for (uint32_t b = 0; b < BLOCKS; b++) {
        cb_wait_front(cb_w, W);
        if constexpr (SCALED) {
            if (b > 0 || !first) {
                reconfig_data_format(cb_w, cb_s);
                pack_reconfig_data_format(cb_tmp);
                l1_acc(false);
            }
            scaled_bfp4::init();
            expand_block(b);
            scaled_bfp4::uninit();
            cb_pop_front(cb_w, W);
            cb_wait_front(cb_tmp, W);
            reconfig_data_format(cb_tmp, cb_x);
            pack_reconfig_data_format(cb_part);
            mm_block_init_short(cb_x, cb_tmp, 0, SUB, 1, IN0_W);
        }
        l1_acc(b > 0);
        cb_wait_front(cb_x, IN0_W);
        for (uint32_t c = 0; c < N; c += SUB) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < IN0_W; k++) {
                matmul_block(cb_x, cb_in1, k, k * N + c, 0, 0, SUB, 1, IN0_W);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < SUB; i++) {
                pack_tile<true>(i, cb_part, c + i);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_x, IN0_W);
        cb_pop_front(cb_in1, W);
    }
    cb_push_back(cb_part, N);

    l1_acc(false);
    reconfig_data_format_srca(cb_in1, cb_part);

    pack_reconfig_data_format(cb_out);
    copy_tile_to_dst_init_short(cb_part);
    cb_wait_front(cb_part, N);
    cb_reserve_back(cb_out, N);
    for (uint32_t c = 0; c < N; c++) {
        tile_regs_acquire();
        copy_tile(cb_part, c, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    cb_push_back(cb_out, N);
    cb_pop_front(cb_part, N);
}

void kernel_main() {
    static_assert(DST_ACCUM_MODE && N % SUB == 0 && SUB <= DST);
    if constexpr (SCALED) {
        binary_op_init_common(cb_w, cb_s, cb_tmp);
        cb_wait_front(cb_s, (BLOCKS * W + 15) / 16);
    } else {
        mm_block_init(cb_x, cb_w, cb_part, 0, SUB, 1, IN0_W);
    }
    for (uint32_t r = 0; r < REPS; r++) {
        multiply(r == 0);
    }
    if constexpr (SCALED) {
        cb_pop_front(cb_s, (BLOCKS * W + 15) / 16);
    }
}
