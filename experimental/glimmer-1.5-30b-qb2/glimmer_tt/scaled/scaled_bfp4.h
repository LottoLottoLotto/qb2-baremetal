// BFP4 weights with a 3-bit scale per 16-weight block: Dst = w * (1 + j / 8), exact in BF16 and BFP8.
//
// w: stock BFP4_b tile. s: stock BFP4_b tile holding j / 8 for 16 weight tiles, one row per weight face:
//   weight tile t, face f, row r  ->  scale tile t / 16, face f, row t % 16, column r
// Per face: the unpacker puts one row of 16 scales in SrcB row 16, TRNSPSRCB turns it into column 0, then
// Dst = w (MOVA2D) and Dst += w * s with column broadcast. w and s have 3-bit magnitudes, so LoFi is exact.
#pragma once

#include "api/compute/common.h"
#ifdef TRISC_MATH
#include "llk_math_common_api.h"
#include "llk_math_binary_api.h"
#endif
#ifdef TRISC_UNPACK
#include "llk_unpack_common_api.h"
#include "llk_unpack_AB_api.h"
#endif

namespace scaled_bfp4 {

#ifdef TRISC_UNPACK
// The same 1024 datums, described as z x y x x. Stock is 4 x 1 x 256; 8 x 8 x 16 lets the counters select one row.
inline void set_srcb_shape(uint32_t z, uint32_t y, uint32_t x) {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK1);
    cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32, 0, 0xffff0000>(x << 16);
    cfg_reg_rmw_tensix<THCON_SEC1_REG0_TileDescriptor_ADDR32 + 1, 0, 0xffffffff>(z << 16 | y);
}

inline void unpack_init() {
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0);
    set_srcb_shape(8, 8, FACE_C_DIM);
    TTI_SETADCXX(p_setadc::UNP_A, FACE_R_DIM * FACE_C_DIM - 1, 0);
    TTI_SETADCXX(p_setadc::UNP_B, FACE_C_DIM - 1, 0);
}

inline void unpack_uninit() {
    set_srcb_shape(4, 1, FACE_R_DIM * FACE_C_DIM);
    TTI_SETADCXY(p_setadc::UNP_B, 0, 0, 0, 0, 0b0010);
    TTI_SETADCXX(p_setadc::UNP_B, FACE_R_DIM * FACE_C_DIM - 1, 0);
}

inline void unpack_tile(uint32_t cb_w, uint32_t cb_s, uint32_t iw, uint32_t t) {
    const auto& w = get_local_cb_interface(cb_w);
    const auto& s = get_local_cb_interface(cb_s);
    const uint32_t addr_w = w.fifo_rd_ptr - 1 + w.fifo_page_size * iw;
    const uint32_t addr_s = s.fifo_rd_ptr - 1 + s.fifo_page_size * (t >> 4);

    TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b1111);
    TT_SETADCZW(p_setadc::UNP_B, 0, 1, 0, (t >> 3) & 1, 0b1111);  // write from SrcB row 16
    TT_SETADCXY(p_setadc::UNP_B, 0, 0, t & 7, 0, 0b0010);

    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    wait_for_next_context(2);
    _llk_unpack_configure_addresses_(addr_w, addr_s, cfg);
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
#pragma GCC unroll 4
    for (uint32_t f = 0; f < 4; f++) {
        TTI_UNPACR(SrcB, 0b0010, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);  // 16 rows on
        TTI_UNPACR(SrcA, 0b0001, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);  // next face
    }
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
#endif

#ifdef TRISC_MATH
inline void math_init() {
    addr_mod_t{.srca = {.incr = 8}, .srcb = {.incr = 8}, .dest = {.incr = 8}}.set(ADDR_MOD_0);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_1);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 16}, .dest = {.incr = 0}}.set(ADDR_MOD_2);
    addr_mod_t{.srca = {.incr = 0, .clr = 1}, .srcb = {.incr = 0, .clr = 1}, .dest = {.incr = 8}}.set(ADDR_MOD_3);

    constexpr uint32_t len = 5;
    load_replay_buf(0, len, [] {
        TTI_TRNSPSRCB;
        TTI_MOVA2D(0, 0, ADDR_MOD_1, p_mova2d::MOV_8_ROWS, 0);
        TTI_MOVA2D(0, 8, ADDR_MOD_2, p_mova2d::MOV_8_ROWS, 8);
        TTI_ELWMUL(0, 0, p_elwise::SRCB_BCAST_COL, ADDR_MOD_0, 0);
        TTI_ELWMUL(p_elwise::CLR_AB, 0, p_elwise::SRCB_BCAST_COL, ADDR_MOD_3, 0);
    });
    ckernel_template tmp(1, 4, TT_OP_REPLAY(0, len, 0, 0));
    tmp.program();
    TTI_SETC16(CLR_DVALID_SrcA_Disable_ADDR32, 0);
    math::reset_counters(p_setrwc::SET_ABD_F);
}

inline void math_tile(uint32_t idst) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(idst);
    ckernel_template::run();
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
}
#endif

// Data formats must already be set for (cb_w, cb_s): binary_op_init_common or reconfig_data_format.
ALWI void init() {
    UNPACK((unpack_init()));
    MATH((math_init()));
}

// Call before any other op uses SrcB.
ALWI void uninit() { UNPACK((unpack_uninit())); }

// Weight tile iw of cb_w, tile t of the scales in cb_s, to Dst tile idst.
ALWI void expand_tile(uint32_t cb_w, uint32_t cb_s, uint32_t iw, uint32_t t, uint32_t idst) {
    UNPACK((unpack_tile(cb_w, cb_s, iw, t)));
    MATH((math_tile(idst)));
}

}  // namespace scaled_bfp4
