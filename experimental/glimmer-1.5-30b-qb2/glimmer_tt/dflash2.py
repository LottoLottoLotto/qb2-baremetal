"""DFlash-2 Drafter on 4 Blackhole chips (TP=4, 1x4 Ring) for Muse-Glimmer-1.5-30B-assistant.

Shares target model's embed_w (raw, NO embed_norm) and lm_head_w (raw, NO output_multiplier/softcap).
Runs the 5-layer Qwen3-DFlash2 backbone on device (~0.8 GiB/chip in BFP8) and the tiny
CandidateSelector bigram lattice walk (15 x 16 x 16) on CPU (<0.5 ms).
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import ttnn

from glimmer_tt.model import (
    _all_gather_tp,
    _all_reduce_tp,
    _as_rmsnorm_weight,
    _as_sharded_rmsnorm_weight,
    _cache_file,
    _col_mapper,
    _dtype_tag,
    _replicate,
    _row_mapper,
    apply_rope_neox,
    exact_rmsnorm,
    make_compute_configs,
    make_sharded_rmsnorm_configs,
    sharded_rmsnorm_decode,
    _make_1d_mcast_cfg,
)
from glimmer_tt.nvfp4 import open_weights
from glimmer_tt.scaled import cache_rows, top_rows
from glimmer_tt.scaled.cache_rows import Rows


def _apply_weighted_head_rmsnorm(tensor, weight_1d, eps: float, compute_kernel_config=None):
    """Per-head RMSNorm with learned weight [head_dim] over last dim."""
    orig_shape = tensor.shape
    head_dim = orig_shape[-1]
    n_rows = orig_shape[0] * orig_shape[1] * orig_shape[2]
    flat = ttnn.reshape(tensor, (1, 1, n_rows, head_dim))
    normed = ttnn.rms_norm(flat, weight=weight_1d, epsilon=eps, compute_kernel_config=compute_kernel_config)
    return ttnn.reshape(normed, orig_shape)


def _grouped_conv_tt_fast(
    x_tt,            # [1, 1, B, 6656] TILE_LAYOUT BF16
    delta_side_tt,   # [1, 1, B, 832] TILE_LAYOUT BF16 (416 = 13*32 exact tile boundary!)
    base_tap0_tt,    # [1, 1, 1, 6656] TILE_LAYOUT BF16
    base_tap1_tt,    # [1, 1, 1, 6656] TILE_LAYOUT BF16
    shift_mat_tt,    # [1, 1, B, B] TILE_LAYOUT BF16 (sub-diagonal 1s -> exact 1-row shift!)
    expand_mat_tt,   # [1, 1, 416, 6656] TILE_LAYOUT BF16 (block-identity 1s -> exact 16x group expand!)
    B: int = 16,
    num_groups: int = 416,
):
    """Pure TILE_LAYOUT 2-tap grouped conv (ZERO ROW_MAJOR conversions, ZERO repeat/concat)."""
    d0 = ttnn.slice(delta_side_tt, [0, 0, 0, 0], [1, 1, B, num_groups])
    d1 = ttnn.slice(delta_side_tt, [0, 0, 0, num_groups], [1, 1, B, 2 * num_groups])
    d0_exp = ttnn.matmul(d0, expand_mat_tt)
    d1_exp = ttnn.matmul(d1, expand_mat_tt)
    d0.deallocate(True)
    d1.deallocate(True)

    c0 = ttnn.add(d0_exp, base_tap0_tt)
    c1 = ttnn.add(d1_exp, base_tap1_tt)
    d0_exp.deallocate(True)
    d1_exp.deallocate(True)

    x_shift = ttnn.matmul(shift_mat_tt, x_tt)
    t0 = ttnn.mul(c0, x_tt)
    t1 = ttnn.mul(c1, x_shift)
    c0.deallocate(True)
    c1.deallocate(True)
    x_shift.deallocate(True)
    out = ttnn.add(t0, t1)
    t0.deallocate(True)
    t1.deallocate(True)
    return out


def _grouped_conv_tt(
    x_tt,            # [1, 1, B, 6656] TILE_LAYOUT BF16
    delta_side_tt,   # [1, 1, B, 2*416] TILE_LAYOUT BF16 (tap0: [0:416], tap1: [416:832])
    base_tap0_tt,    # [1, 1, 1, 6656] TILE_LAYOUT BF16
    base_tap1_tt,    # [1, 1, 1, 6656] TILE_LAYOUT BF16
    zero_row_tt,     # [1, 1, 1, 6656] TILE_LAYOUT BF16
    B: int = 16,
    num_groups: int = 416,
    group_size: int = 16,
):
    """2-tap grouped conv over a B-token draft block (DF2:142-167)."""
    H = num_groups * group_size
    # Expand delta [1, 1, B, 2*416] -> tap0 [1, 1, B, 6656], tap1 [1, 1, B, 6656]
    d_rm = ttnn.to_layout(delta_side_tt, ttnn.ROW_MAJOR_LAYOUT)
    d0 = ttnn.slice(d_rm, [0, 0, 0, 0], [1, 1, B, num_groups])
    d1 = ttnn.slice(d_rm, [0, 0, 0, num_groups], [1, 1, B, 2 * num_groups])
    d_rm.deallocate(True)

    d0_exp = ttnn.reshape(ttnn.repeat(ttnn.reshape(d0, (1, B, num_groups, 1)), (1, 1, 1, group_size)), (1, 1, B, H))
    d1_exp = ttnn.reshape(ttnn.repeat(ttnn.reshape(d1, (1, B, num_groups, 1)), (1, 1, 1, group_size)), (1, 1, B, H))
    d0.deallocate(True)
    d1.deallocate(True)
    d0_tile = ttnn.to_layout(d0_exp, ttnn.TILE_LAYOUT)
    d1_tile = ttnn.to_layout(d1_exp, ttnn.TILE_LAYOUT)
    d0_exp.deallocate(True)
    d1_exp.deallocate(True)

    c0 = ttnn.add(d0_tile, base_tap0_tt)
    c1 = ttnn.add(d1_tile, base_tap1_tt)
    d0_tile.deallocate(True)
    d1_tile.deallocate(True)

    # Shift x down by 1 row along B: [zero_row, x[0:B-1]]
    x_rm = ttnn.to_layout(x_tt, ttnn.ROW_MAJOR_LAYOUT)
    x_prev_rm = ttnn.slice(x_rm, [0, 0, 0, 0], [1, 1, B - 1, H])
    x_rm.deallocate(True)
    x_shift_rm = ttnn.concat([zero_row_tt, x_prev_rm], dim=2)
    x_prev_rm.deallocate(True)
    x_shift = ttnn.to_layout(x_shift_rm, ttnn.TILE_LAYOUT)
    x_shift_rm.deallocate(True)

    t0 = ttnn.mul(c0, x_tt)
    t1 = ttnn.mul(c1, x_shift)
    c0.deallocate(True)
    c1.deallocate(True)
    x_shift.deallocate(True)
    out = ttnn.add(t0, t1)
    t0.deallocate(True)
    t1.deallocate(True)
    return out


class DFlash2LayerTT:
    def __init__(
        self,
        mesh_device,
        layer_idx: int,
        sf,
        weight_dtype=ttnn.bfloat8_b,
        num_links: int = 2,
        topology=ttnn.Topology.Ring,
        tensor_cache_dir: Optional[str] = None,
    ):
        self.mesh_device = mesh_device
        self.layer_idx = layer_idx
        self.tp = mesh_device.shape[1]
        self.num_links = num_links
        self.topology = topology
        self.num_local_q_heads = 32 // self.tp  # 8
        self.num_local_kv_heads = 8 // self.tp  # 2
        self.head_dim = 128
        self.eps = 1e-5
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm_cfg, self.matmul_cfg, self.sdpa_cfg = make_compute_configs(mesh_device)
        # All-core matmuls for the traced block, as in the target's decode
        sizes = {"conv": (6656, 1664, 8), "wqkv": (6656, 1536, 8), "wo": (1024, 6656, 4), "wmlp13": (6656, 9984, 8), "wdown_mlp": (4992, 6656, 4)}
        self.pc = {k: _make_1d_mcast_cfg(K, N, in0_block_w=w) for k, (K, N, w) in sizes.items()}

        rep = _replicate(mesh_device)
        col_map = _col_mapper(mesh_device)
        row_map = _row_mapper(mesh_device)
        tag = _dtype_tag(weight_dtype)
        p = f"layers.{layer_idx}."

        # Norms (+0 offset, standard Qwen3 RMSNorm; both FP32 for untraced + BF16 RM for fast sharded traced)
        self.sh_norm_mem, self.sh_norm_cfg = make_sharded_rmsnorm_configs(6656)
        self.input_ln_w = _as_rmsnorm_weight(mesh_device, sf.get_tensor(p + "input_layernorm.weight"), False)
        self.post_attn_ln_w = _as_rmsnorm_weight(mesh_device, sf.get_tensor(p + "post_attention_layernorm.weight"), False)
        self.input_ln_rm = _as_sharded_rmsnorm_weight(mesh_device, sf.get_tensor(p + "input_layernorm.weight"), False)
        self.post_attn_ln_rm = _as_sharded_rmsnorm_weight(mesh_device, sf.get_tensor(p + "post_attention_layernorm.weight"), False)
        self.q_norm_w = ttnn.as_tensor(
            sf.get_tensor(p + "self_attn.q_norm.weight").to(torch.bfloat16).reshape(1, 1, 1, 128).contiguous(),
            device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.k_norm_w = ttnn.as_tensor(
            sf.get_tensor(p + "self_attn.k_norm.weight").to(torch.bfloat16).reshape(1, 1, 1, 128).contiguous(),
            device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # Grouped convs (replicated: tiny 11M params each)
        for cname in ("attention_conv", "mlp_conv"):
            base = sf.get_tensor(p + f"{cname}.base_kernel").to(torch.bfloat16)  # [2, 2, 6656]
            proj = sf.get_tensor(p + f"{cname}.kernel_projection.weight").transpose(-2, -1).unsqueeze(0).unsqueeze(0).contiguous()
            setattr(self, f"{cname}_proj", ttnn.as_tensor(
                proj, device=mesh_device, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep,
                cache_file_name=_cache_file(tensor_cache_dir, f"df2_l{layer_idx}_{cname}_proj_{tag}"),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ))
            for s in (0, 1):
                for tap in (0, 1):
                    bt = base[s, tap].reshape(1, 1, 1, 6656).contiguous()
                    setattr(self, f"{cname}_b{s}_{tap}", ttnn.as_tensor(
                        bt, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    ))

        # QKV (fused per chip: [8 Q (1024), 2 K (256), 2 V (256)] = 1536/chip) + KV-only for context injection (512/chip)
        q_chunks = torch.chunk(sf.get_tensor(p + "self_attn.q_proj.weight"), self.tp, dim=0)
        k_chunks = torch.chunk(sf.get_tensor(p + "self_attn.k_proj.weight"), self.tp, dim=0)
        v_chunks = torch.chunk(sf.get_tensor(p + "self_attn.v_proj.weight"), self.tp, dim=0)
        qkv_list = [torch.cat([q_chunks[i].T, k_chunks[i].T, v_chunks[i].T], dim=-1) for i in range(self.tp)]
        kv_list = [torch.cat([k_chunks[i].T, v_chunks[i].T], dim=-1) for i in range(self.tp)]
        self.wqkv = ttnn.as_tensor(
            torch.cat(qkv_list, dim=-1).unsqueeze(0).unsqueeze(0).contiguous(),
            device=mesh_device, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_map,
            cache_file_name=_cache_file(tensor_cache_dir, f"df2_l{layer_idx}_wqkv_{tag}"),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.wkv = ttnn.as_tensor(
            torch.cat(kv_list, dim=-1).unsqueeze(0).unsqueeze(0).contiguous(),
            device=mesh_device, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_map,
            cache_file_name=_cache_file(tensor_cache_dir, f"df2_l{layer_idx}_wkv_{tag}"),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.wo = ttnn.as_tensor(
            sf.get_tensor(p + "self_attn.o_proj.weight").T.unsqueeze(0).unsqueeze(0).contiguous(),
            device=mesh_device, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=row_map,
            cache_file_name=_cache_file(tensor_cache_dir, f"df2_l{layer_idx}_wo_{tag}"),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # Fused SwiGLU MLP: [6656, 9984]/chip + down [4992, 6656]/chip
        wg_chunks = torch.chunk(sf.get_tensor(p + "mlp.gate_proj.weight"), self.tp, dim=0)
        wu_chunks = torch.chunk(sf.get_tensor(p + "mlp.up_proj.weight"), self.tp, dim=0)
        mlp13 = torch.cat([torch.cat([wg_chunks[i].T, wu_chunks[i].T], dim=-1) for i in range(self.tp)], dim=-1)
        self.wmlp13 = ttnn.as_tensor(
            mlp13.unsqueeze(0).unsqueeze(0).contiguous(),
            device=mesh_device, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_map,
            cache_file_name=_cache_file(tensor_cache_dir, f"df2_l{layer_idx}_wmlp13_{tag}"),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.wdown_mlp = ttnn.as_tensor(
            sf.get_tensor(p + "mlp.down_proj.weight").T.unsqueeze(0).unsqueeze(0).contiguous(),
            device=mesh_device, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=row_map,
            cache_file_name=_cache_file(tensor_cache_dir, f"df2_l{layer_idx}_wdown_{tag}"),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # Contiguous context KV tensors [1, 2, T_ctx, 128] (ROW_MAJOR for exact unpadded concat)
        self.ctx_k = None
        self.ctx_v = None

    def reset_kv(self):
        if self.ctx_k is not None:
            self.ctx_k.deallocate(True)
            self.ctx_k = None
        if self.ctx_v is not None:
            self.ctx_v.deallocate(True)
            self.ctx_v = None

    def inject_kv(self, inp_g, cos_4d, sin_4d, start_pos: int, n_new: int):
        """Project inp_g [1, 1, n_new_pad, 6656] into K (normed+RoPE) and V, append to ctx_k/ctx_v."""
        n_pad = inp_g.shape[-2]
        kv = ttnn.linear(inp_g, self.wkv, compute_kernel_config=self.matmul_cfg)  # [1, 1, n_pad, 512]
        k_flat = ttnn.slice(kv, [0, 0, 0, 0], [1, 1, n_pad, 256])
        v_flat = ttnn.slice(kv, [0, 0, 0, 256], [1, 1, n_pad, 512])
        kv.deallocate(True)

        # Reshape [1, 1, n_pad, 256] -> [1, n_pad, 2, 128] -> transpose [1, 2, n_pad, 128]
        k_rm = ttnn.to_layout(k_flat, ttnn.ROW_MAJOR_LAYOUT)
        v_rm = ttnn.to_layout(v_flat, ttnn.ROW_MAJOR_LAYOUT)
        k_4d = ttnn.transpose(ttnn.reshape(k_rm, (1, n_pad, 2, 128)), 1, 2)
        v_4d = ttnn.transpose(ttnn.reshape(v_rm, (1, n_pad, 2, 128)), 1, 2)

        k_tile = ttnn.to_layout(k_4d, ttnn.TILE_LAYOUT)
        k_norm = _apply_weighted_head_rmsnorm(k_tile, self.k_norm_w, self.eps, self.norm_cfg)

        cos_s = ttnn.slice(cos_4d, [0, 0, start_pos, 0], [1, 1, start_pos + n_pad, 128])
        sin_s = ttnn.slice(sin_4d, [0, 0, start_pos, 0], [1, 1, start_pos + n_pad, 128])
        k_rot = apply_rope_neox(k_norm, cos_s, sin_s, token_index=None)

        # Slice to exact n_new in ROW_MAJOR and append
        k_rot_rm = ttnn.to_layout(k_rot, ttnn.ROW_MAJOR_LAYOUT)
        k_new_rm = ttnn.slice(k_rot_rm, [0, 0, 0, 0], [1, 2, n_new, 128])
        v_new_rm = ttnn.slice(v_4d, [0, 0, 0, 0], [1, 2, n_new, 128])

        if self.ctx_k is None:
            self.ctx_k = k_new_rm
            self.ctx_v = v_new_rm
        else:
            new_k = ttnn.concat([self.ctx_k, k_new_rm], dim=2)
            new_v = ttnn.concat([self.ctx_v, v_new_rm], dim=2)
            self.ctx_k.deallocate(True)
            self.ctx_v.deallocate(True)
            k_new_rm.deallocate(True)
            v_new_rm.deallocate(True)
            self.ctx_k = new_k
            self.ctx_v = new_v

        # Cap sliding window context to 2032 tokens (2048 - 16)
        max_ctx = 2032
        cur_len = self.ctx_k.shape[2]
        if cur_len > max_ctx:
            tk = ttnn.slice(self.ctx_k, [0, 0, cur_len - max_ctx, 0], [1, 2, cur_len, 128])
            tv = ttnn.slice(self.ctx_v, [0, 0, cur_len - max_ctx, 0], [1, 2, cur_len, 128])
            self.ctx_k.deallocate(True)
            self.ctx_v.deallocate(True)
            self.ctx_k = tk
            self.ctx_v = tv

    def update_ctx_kv_from_inp_g(self, inp_g, cos_b, sin_b, ctx_k_buf, ctx_v_buf, cur_pos_b, B: int = 16):
        """On-device traced KV injection: inp_g [1,1,B,6656] -> K (norm + RoPE) and V rows of [1,2,ctx_slots,128]."""
        kv = ttnn.linear(inp_g, self.wkv, compute_kernel_config=self.matmul_cfg)  # [1, 1, B, 512]: K, then V
        k_flat = ttnn.slice(kv, [0, 0, 0, 0], [1, 1, B, 256])
        k_rm = ttnn.to_layout(k_flat, ttnn.ROW_MAJOR_LAYOUT)
        k_flat.deallocate(True)
        k_tile = ttnn.to_layout(ttnn.transpose(ttnn.reshape(k_rm, (1, B, 2, 128)), 1, 2), ttnn.TILE_LAYOUT)  # [1, 2, B, 128]
        k_norm = _apply_weighted_head_rmsnorm(k_tile, self.k_norm_w, self.eps, self.norm_cfg)
        k_tile.deallocate(True)
        k_rot = apply_rope_neox(k_norm, cos_b, sin_b, token_index=None)  # [1, 2, B (or 32), 128]
        k_norm.deallocate(True)
        cache_rows.write(
            self.mesh_device, [Rows(k_rot, ctx_k_buf, "head, user"), Rows(kv, ctx_v_buf, "flat", first=8)], cur_pos_b
        )
        kv.deallocate(True)
        k_rot.deallocate(True)

    def project_kv_fixed32(self, inp_g, cos_32, sin_32):
        """Fixed-shape (32-row) K/V projection for traced context injection; returns (k_rot, v_tile) [1,2,32,128] TILE."""
        kv = ttnn.linear(inp_g, self.wkv, compute_kernel_config=self.matmul_cfg)  # [1, 1, 32, 512]
        k_flat = ttnn.slice(kv, [0, 0, 0, 0], [1, 1, 32, 256])
        v_flat = ttnn.slice(kv, [0, 0, 0, 256], [1, 1, 32, 512])
        kv.deallocate(True)
        k_rm = ttnn.to_layout(k_flat, ttnn.ROW_MAJOR_LAYOUT)
        v_rm = ttnn.to_layout(v_flat, ttnn.ROW_MAJOR_LAYOUT)
        k_flat.deallocate(True)
        v_flat.deallocate(True)
        k_4d = ttnn.transpose(ttnn.reshape(k_rm, (1, 32, 2, 128)), 1, 2)
        v_4d = ttnn.transpose(ttnn.reshape(v_rm, (1, 32, 2, 128)), 1, 2)
        k_tile = ttnn.to_layout(k_4d, ttnn.TILE_LAYOUT)
        v_tile = ttnn.to_layout(v_4d, ttnn.TILE_LAYOUT)
        k_norm = _apply_weighted_head_rmsnorm(k_tile, self.k_norm_w, self.eps, self.norm_cfg)
        k_tile.deallocate(True)
        k_rot = apply_rope_neox(k_norm, cos_32, sin_32, token_index=None)
        k_norm.deallocate(True)
        return k_rot, v_tile

    def forward_block_fixed(self, x, cos_32, sin_32, ctx_k_buf, ctx_v_buf, attn_mask_tt, shift_mat_tt, expand_mat_tt, B: int = 16):
        """Fixed-shape trace-safe DFlash-2 layer: sharded RMSNorm + pure TILE_LAYOUT conv + direct TILE concat + SDPA."""
        residual = x
        h = sharded_rmsnorm_decode(
            x, self.input_ln_rm, self.eps, self.sh_norm_mem, self.sh_norm_cfg, self.norm_cfg, out_dtype=ttnn.bfloat16
        )

        dyn_a = ttnn.linear(h, self.attention_conv_proj, program_config=self.pc["conv"], compute_kernel_config=self.matmul_cfg)
        dyn_a0 = ttnn.slice(dyn_a, [0, 0, 0, 0], [1, 1, B, 832])
        dyn_a1 = ttnn.slice(dyn_a, [0, 0, 0, 832], [1, 1, B, 1664])
        dyn_a.deallocate(True)
        h_conv = _grouped_conv_tt_fast(h, dyn_a0, self.attention_conv_b0_0, self.attention_conv_b0_1, shift_mat_tt, expand_mat_tt, B=B)
        h.deallocate(True)
        dyn_a0.deallocate(True)

        xqkv = ttnn.linear(h_conv, self.wqkv, program_config=self.pc["wqkv"], compute_kernel_config=self.matmul_cfg)
        h_conv.deallocate(True)
        tt_q, tt_k, tt_v = ttnn.experimental.nlp_create_qkv_heads(
            xqkv,
            num_heads=self.num_local_q_heads,
            num_kv_heads=self.num_local_kv_heads,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        xqkv.deallocate(True)

        tt_q = _apply_weighted_head_rmsnorm(tt_q, self.q_norm_w, self.eps, self.norm_cfg)
        tt_k = _apply_weighted_head_rmsnorm(tt_k, self.k_norm_w, self.eps, self.norm_cfg)
        tt_q = apply_rope_neox(tt_q, cos_32, sin_32, token_index=None)
        tt_k = apply_rope_neox(tt_k, cos_32, sin_32, token_index=None)

        # Pad tt_v seq_len to match tt_k (apply_rope_neox pads 16 -> 32)
        if tt_v.shape[2] < tt_k.shape[2]:
            tt_v_pad = ttnn.pad(tt_v, [(0, 0), (0, 0), (0, tt_k.shape[2] - tt_v.shape[2]), (0, 0)], 0.0)
            tt_v.deallocate(True)
            tt_v = tt_v_pad

        # Direct TILE_LAYOUT concat: [1, 2, ctx_slots, 128] + [1, 2, 32, 128] -> [1, 2, ctx_slots+32, 128]
        k_all = ttnn.concat([ctx_k_buf, tt_k], dim=2)
        v_all = ttnn.concat([ctx_v_buf, tt_v], dim=2)
        tt_k.deallocate(True)
        tt_v.deallocate(True)

        sdpa_cfg_prog = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(8, 8),
            q_chunk_size=32,
            k_chunk_size=128,
            exp_approx_mode=False,
        )
        tt_sdpa = ttnn.transformer.scaled_dot_product_attention(
            tt_q, k_all, v_all,
            attn_mask=attn_mask_tt,
            is_causal=False,
            scale=self.scale,
            program_config=sdpa_cfg_prog,
            compute_kernel_config=self.sdpa_cfg,
        )
        tt_q.deallocate(True)
        k_all.deallocate(True)
        v_all.deallocate(True)

        tt_out = ttnn.experimental.nlp_concat_heads(tt_sdpa, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        tt_sdpa.deallocate(True)
        if tt_out.shape[-2] != B:
            tt_out_b = ttnn.slice(tt_out, [0, 0, 0, 0], [1, 1, B, tt_out.shape[-1]])
            if tt_out_b is not tt_out:
                tt_out.deallocate(True)
            tt_out = tt_out_b
        attn_proj = ttnn.linear(tt_out, self.wo, program_config=self.pc["wo"], compute_kernel_config=self.matmul_cfg)
        tt_out.deallocate(True)
        attn_ar = _all_reduce_tp(attn_proj, num_links=self.num_links, topology=self.topology)

        attn_fin = _grouped_conv_tt_fast(attn_ar, dyn_a1, self.attention_conv_b1_0, self.attention_conv_b1_1, shift_mat_tt, expand_mat_tt, B=B)
        attn_ar.deallocate(True)
        dyn_a1.deallocate(True)
        attn_fp32 = ttnn.typecast(attn_fin, ttnn.float32)
        attn_fin.deallocate(True)
        x = ttnn.add(residual, attn_fp32)
        residual.deallocate(True)
        attn_fp32.deallocate(True)

        residual = x
        h = sharded_rmsnorm_decode(
            x, self.post_attn_ln_rm, self.eps, self.sh_norm_mem, self.sh_norm_cfg, self.norm_cfg, out_dtype=ttnn.bfloat16
        )
        dyn_m = ttnn.linear(h, self.mlp_conv_proj, program_config=self.pc["conv"], compute_kernel_config=self.matmul_cfg)
        dyn_m0 = ttnn.slice(dyn_m, [0, 0, 0, 0], [1, 1, B, 832])
        dyn_m1 = ttnn.slice(dyn_m, [0, 0, 0, 832], [1, 1, B, 1664])
        dyn_m.deallocate(True)
        h_conv = _grouped_conv_tt_fast(h, dyn_m0, self.mlp_conv_b0_0, self.mlp_conv_b0_1, shift_mat_tt, expand_mat_tt, B=B)
        h.deallocate(True)
        dyn_m0.deallocate(True)

        gu = ttnn.linear(h_conv, self.wmlp13, program_config=self.pc["wmlp13"], compute_kernel_config=self.matmul_cfg)
        h_conv.deallocate(True)
        half = gu.shape[-1] // 2
        gate = ttnn.slice(gu, [0, 0, 0, 0], [1, 1, B, half])
        up = ttnn.slice(gu, [0, 0, 0, half], [1, 1, B, 2 * half])
        gu.deallocate(True)
        gate = ttnn.silu(gate)
        hid = ttnn.mul(gate, up)
        gate.deallocate(True)
        up.deallocate(True)
        mlp_proj = ttnn.linear(hid, self.wdown_mlp, program_config=self.pc["wdown_mlp"], compute_kernel_config=self.matmul_cfg)
        hid.deallocate(True)
        mlp_ar = _all_reduce_tp(mlp_proj, num_links=self.num_links, topology=self.topology)

        mlp_fin = _grouped_conv_tt_fast(mlp_ar, dyn_m1, self.mlp_conv_b1_0, self.mlp_conv_b1_1, shift_mat_tt, expand_mat_tt, B=B)
        mlp_ar.deallocate(True)
        dyn_m1.deallocate(True)
        mlp_fp32 = ttnn.typecast(mlp_fin, ttnn.float32)
        mlp_fin.deallocate(True)
        out = ttnn.add(residual, mlp_fp32)
        residual.deallocate(True)
        mlp_fp32.deallocate(True)
        return out

    def forward_block(self, x, cos_blk, sin_blk, attn_mask_tt, zero_row_tt, B: int = 16):
        """Run one DFlash-2 layer on a B=16 noise block attending non-causally to [ctx_kv, noise_kv]."""
        residual = x
        h = exact_rmsnorm(x, self.input_ln_w, self.eps, out_dtype=ttnn.bfloat16)

        # Attention pre-conv
        dyn_a = ttnn.linear(h, self.attention_conv_proj, compute_kernel_config=self.matmul_cfg)  # [1, 1, B, 1664]
        dyn_a0 = ttnn.slice(dyn_a, [0, 0, 0, 0], [1, 1, B, 832])
        dyn_a1 = ttnn.slice(dyn_a, [0, 0, 0, 832], [1, 1, B, 1664])
        dyn_a.deallocate(True)
        h_conv = _grouped_conv_tt(h, dyn_a0, self.attention_conv_b0_0, self.attention_conv_b0_1, zero_row_tt, B=B)
        h.deallocate(True)
        dyn_a0.deallocate(True)

        # QKV projection + head split
        xqkv = ttnn.linear(h_conv, self.wqkv, compute_kernel_config=self.matmul_cfg)  # [1, 1, B, 1536]
        h_conv.deallocate(True)
        tt_q, tt_k, tt_v = ttnn.experimental.nlp_create_qkv_heads(
            xqkv,
            num_heads=self.num_local_q_heads,
            num_kv_heads=self.num_local_kv_heads,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        xqkv.deallocate(True)

        # QK-norm + RoPE (note: nlp_create_qkv_heads pads seq_len 16 -> 32; slice k_n/v_n to B after RoPE)
        tt_q = _apply_weighted_head_rmsnorm(tt_q, self.q_norm_w, self.eps, self.norm_cfg)
        tt_k = _apply_weighted_head_rmsnorm(tt_k, self.k_norm_w, self.eps, self.norm_cfg)
        q_len = tt_q.shape[2]
        if q_len != cos_blk.shape[2]:
            # cos_blk/sin_blk are [1, 1, 32, 128]
            pass
        tt_q = apply_rope_neox(tt_q, cos_blk, sin_blk, token_index=None)
        tt_k = apply_rope_neox(tt_k, cos_blk, sin_blk, token_index=None)

        # Concat [ctx_k, k_noise[:B]] in ROW_MAJOR, pad to multiple of 32, convert to TILE_LAYOUT
        k_n_rm_full = ttnn.to_layout(tt_k, ttnn.ROW_MAJOR_LAYOUT)
        v_n_rm_full = ttnn.to_layout(tt_v, ttnn.ROW_MAJOR_LAYOUT)
        k_n_rm = ttnn.slice(k_n_rm_full, [0, 0, 0, 0], [1, self.num_local_kv_heads, B, self.head_dim])
        v_n_rm = ttnn.slice(v_n_rm_full, [0, 0, 0, 0], [1, self.num_local_kv_heads, B, self.head_dim])
        assert self.ctx_k.is_allocated(), f"L{self.layer_idx} ctx_k not allocated"
        assert self.ctx_v.is_allocated(), f"L{self.layer_idx} ctx_v not allocated"
        assert k_n_rm.is_allocated(), f"L{self.layer_idx} k_n_rm not allocated"
        assert v_n_rm.is_allocated(), f"L{self.layer_idx} v_n_rm not allocated"
        k_all_rm = ttnn.concat([self.ctx_k, k_n_rm], dim=2)
        v_all_rm = ttnn.concat([self.ctx_v, v_n_rm], dim=2)

        t_tot = k_all_rm.shape[2]
        t_pad = ((t_tot + 31) // 32) * 32
        if t_pad > t_tot:
            k_all_rm = ttnn.pad(k_all_rm, [(0, 0), (0, 0), (0, t_pad - t_tot), (0, 0)], 0.0)
            v_all_rm = ttnn.pad(v_all_rm, [(0, 0), (0, 0), (0, t_pad - t_tot), (0, 0)], 0.0)

        k_all = ttnn.to_layout(k_all_rm, ttnn.TILE_LAYOUT)
        v_all = ttnn.to_layout(v_all_rm, ttnn.TILE_LAYOUT)
        k_all_rm.deallocate(True)
        v_all_rm.deallocate(True)

        # Non-causal SDPA with padding mask
        sdpa_cfg_prog = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(8, 8),
            q_chunk_size=32,
            k_chunk_size=min(128, max(32, t_pad)),
            exp_approx_mode=False,
        )
        tt_sdpa = ttnn.transformer.scaled_dot_product_attention(
            tt_q, k_all, v_all,
            attn_mask=attn_mask_tt,
            is_causal=False,
            scale=self.scale,
            program_config=sdpa_cfg_prog,
            compute_kernel_config=self.sdpa_cfg,
        )
        tt_q.deallocate(True)
        k_all.deallocate(True)
        v_all.deallocate(True)

        tt_out = ttnn.experimental.nlp_concat_heads(tt_sdpa, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        tt_sdpa.deallocate(True)
        if tt_out.shape[-2] != B:
            tt_out_b = ttnn.slice(tt_out, [0, 0, 0, 0], [1, 1, B, tt_out.shape[-1]])
            if tt_out_b is not tt_out:
                tt_out.deallocate(True)
            tt_out = tt_out_b
        attn_proj = ttnn.linear(tt_out, self.wo, compute_kernel_config=self.matmul_cfg)
        tt_out.deallocate(True)
        attn_ar = _all_reduce_tp(attn_proj, num_links=self.num_links, topology=self.topology)

        # Attention post-conv + residual
        attn_fin = _grouped_conv_tt(attn_ar, dyn_a1, self.attention_conv_b1_0, self.attention_conv_b1_1, zero_row_tt, B=B)
        attn_ar.deallocate(True)
        dyn_a1.deallocate(True)
        attn_fp32 = ttnn.typecast(attn_fin, ttnn.float32)
        attn_fin.deallocate(True)
        x = ttnn.add(residual, attn_fp32)
        residual.deallocate(True)
        attn_fp32.deallocate(True)

        # MLP block with pre/post conv
        residual = x
        h = sharded_rmsnorm_decode(
            x, self.post_attn_ln_rm, self.eps, self.sh_norm_mem, self.sh_norm_cfg, self.norm_cfg, out_dtype=ttnn.bfloat16
        )
        dyn_m = ttnn.linear(h, self.mlp_conv_proj, compute_kernel_config=self.matmul_cfg)
        dyn_m0 = ttnn.slice(dyn_m, [0, 0, 0, 0], [1, 1, B, 832])
        dyn_m1 = ttnn.slice(dyn_m, [0, 0, 0, 832], [1, 1, B, 1664])
        dyn_m.deallocate(True)
        h_conv = _grouped_conv_tt(h, dyn_m0, self.mlp_conv_b0_0, self.mlp_conv_b0_1, zero_row_tt, B=B)
        h.deallocate(True)
        dyn_m0.deallocate(True)

        gu = ttnn.linear(h_conv, self.wmlp13, compute_kernel_config=self.matmul_cfg)
        h_conv.deallocate(True)
        half = gu.shape[-1] // 2
        gate = ttnn.slice(gu, [0, 0, 0, 0], [1, 1, B, half])
        up = ttnn.slice(gu, [0, 0, 0, half], [1, 1, B, 2 * half])
        gu.deallocate(True)
        gate = ttnn.silu(gate)
        hid = ttnn.mul(gate, up)
        gate.deallocate(True)
        up.deallocate(True)
        mlp_proj = ttnn.linear(hid, self.wdown_mlp, compute_kernel_config=self.matmul_cfg)
        hid.deallocate(True)
        mlp_ar = _all_reduce_tp(mlp_proj, num_links=self.num_links, topology=self.topology)

        mlp_fin = _grouped_conv_tt_fast(mlp_ar, dyn_m1, self.mlp_conv_b1_0, self.mlp_conv_b1_1, shift_mat_tt, expand_mat_tt, B=B)
        mlp_ar.deallocate(True)
        dyn_m1.deallocate(True)
        mlp_fp32 = ttnn.typecast(mlp_fin, ttnn.float32)
        mlp_fin.deallocate(True)
        out = ttnn.add(residual, mlp_fp32)
        residual.deallocate(True)
        mlp_fp32.deallocate(True)
        return out


class DFlash2DrafterTT:
    def __init__(
        self,
        target_model,
        assistant_path: str = "/models/Muse-Glimmer-1.5-30B-assistant/model.safetensors",
        weight_dtype=ttnn.bfloat8_b,
        tensor_cache_dir: Optional[str] = "/scratch/glimmer_tt_cache",
    ):
        self.target = target_model
        self.mesh_device = target_model.mesh_device
        self.num_links = target_model.num_links
        self.topology = target_model.topology
        self.block_size = 16
        self.mask_token_id = 201818
        self.top_k = 16
        self.target_layer_indices = (0, 12, 24, 36, 48)  # target_layer_ids=[1,13,25,37,49] -> 0-indexed outputs
        self.eps = 1e-5
        self.norm_cfg, self.matmul_cfg, self.sdpa_cfg = make_compute_configs(self.mesh_device)

        rep = _replicate(self.mesh_device)
        col_map = _col_mapper(self.mesh_device)
        tag = _dtype_tag(weight_dtype)

        with open_weights(assistant_path) as sf:
            # fc: [6656, 33280] -> W^T [33280, 6656], col-parallel [33280, 1664]/chip
            fc_w = sf.get_tensor("fc.weight").T.unsqueeze(0).unsqueeze(0).contiguous()
            self.fc_w = ttnn.as_tensor(
                fc_w, device=self.mesh_device, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=col_map,
                cache_file_name=_cache_file(tensor_cache_dir, f"df2_fc_{tag}"),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.sh_norm_mem, self.sh_norm_cfg = make_sharded_rmsnorm_configs(6656)
            self.hidden_norm_w = _as_rmsnorm_weight(self.mesh_device, sf.get_tensor("hidden_norm.weight"), False)
            self.hidden_norm_rm = _as_sharded_rmsnorm_weight(self.mesh_device, sf.get_tensor("hidden_norm.weight"), False)
            self.norm_w = _as_rmsnorm_weight(self.mesh_device, sf.get_tensor("norm.weight"), False)
            self.norm_rm = _as_sharded_rmsnorm_weight(self.mesh_device, sf.get_tensor("norm.weight"), False)

            # 5 DFlash-2 layers
            self.layers = [
                DFlash2LayerTT(
                    self.mesh_device, i, sf, weight_dtype=weight_dtype,
                    num_links=self.num_links, topology=self.topology, tensor_cache_dir=tensor_cache_dir,
                )
                for i in range(5)
            ]

            # CandidateSelector kept on CPU (tiny: 15x16x256 -> <0.3 ms)
            self.sel_pred = sf.get_tensor("candidate_selector.predecessor_codebook").float()  # [202048, 256]
            self.sel_succ = sf.get_tensor("candidate_selector.successor_codebook").float()    # [202048, 256]
            self.sel_hid_w = sf.get_tensor("candidate_selector.hidden_projection.weight").float()  # [256, 6656]
            self.sel_hid_tt = ttnn.from_torch(
                self.sel_hid_w.T[None, None].contiguous(), device=self.mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.zero_row_rm = ttnn.from_torch(
            torch.zeros((1, 1, 1, 6656), dtype=torch.bfloat16),
            device=self.mesh_device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        # Pure TILE_LAYOUT grouped-conv helper matrices (exact 1s/0s)
        shift_pt = torch.zeros((1, 1, self.block_size, self.block_size), dtype=torch.bfloat16)
        for r in range(1, self.block_size):
            shift_pt[0, 0, r, r - 1] = 1.0
        self.shift_mat_tt = ttnn.from_torch(
            shift_pt, device=self.mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        expand_pt = torch.zeros((1, 1, 416, 6656), dtype=torch.bfloat16)
        for g in range(416):
            expand_pt[0, 0, g, g * 16 : (g + 1) * 16] = 1.0
        self.expand_mat_tt = ttnn.from_torch(
            expand_pt, device=self.mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def reset(self):
        for layer in self.layers:
            layer.reset_kv()

    def inject_context_cpu(self, aux_dict: dict[int, torch.Tensor], start_pos: int):
        """Inject target aux hidden states (CPU BF16 dict {idx: [n_new, 6656]}) into all 5 draft layers."""
        self.target.assert_no_active_trace("DFlash2DrafterTT.inject_context_cpu")
        cat_cpu = torch.cat([aux_dict[i] for i in self.target_layer_indices], dim=-1)  # [n_new, 33280]
        n_new = cat_cpu.shape[0]
        n_pad = ((n_new + 31) // 32) * 32
        if n_pad > n_new:
            cat_cpu = torch.nn.functional.pad(cat_cpu, (0, 0, 0, n_pad - n_new))
        cat_tt = ttnn.from_torch(
            cat_cpu.unsqueeze(0).unsqueeze(0).to(torch.bfloat16).contiguous(),
            device=self.mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            mesh_mapper=_replicate(self.mesh_device), memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        fc_sh = ttnn.linear(cat_tt, self.fc_w, compute_kernel_config=self.matmul_cfg)  # [1, 1, n_pad, 1664]
        cat_tt.deallocate(True)
        fc_full = _all_gather_tp(fc_sh, dim=3, num_links=self.num_links, topology=self.topology)
        inp_g = exact_rmsnorm(fc_full, self.hidden_norm_w, self.eps, out_dtype=ttnn.bfloat16)
        fc_full.deallocate(True)

        for layer in self.layers:
            layer.inject_kv(inp_g, self.target.cos_4d, self.target.sin_4d, start_pos, n_new)
        inp_g.deallocate(True)

    def draft_block(self, anchor_token_id: int, pos0: int, return_logits: bool = False):
        """Run 16-token noise block [anchor, MASK*15] on device + CPU CandidateSelector -> 15 draft tokens."""
        self.target.assert_no_active_trace("DFlash2DrafterTT.draft_block")
        import time
        t0 = time.perf_counter()
        B = self.block_size
        rep = _replicate(self.mesh_device)
        toks = [anchor_token_id] + [self.mask_token_id] * (B - 1)
        tok_tt = ttnn.from_torch(
            torch.tensor([toks], dtype=torch.int64),
            device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
        )
        # Raw target embed_tokens (NO embed_norm!)
        x = ttnn.embedding(tok_tt, self.target.embed_w)  # [1, 16, 1664] RM
        tok_tt.deallocate(True)
        x = ttnn.to_layout(ttnn.unsqueeze_to_4D(x), ttnn.TILE_LAYOUT)
        x = _all_gather_tp(x, dim=3, num_links=self.num_links, topology=self.topology)  # [1, 1, 16, 6656]
        x_fp32 = ttnn.typecast(x, ttnn.float32)
        x.deallocate(True)
        x = x_fp32

        # Slice RoPE for [pos0 .. pos0+31] (32-row tile matching nlp_create_qkv_heads padded seq_len)
        cos_blk = ttnn.slice(self.target.cos_4d, [0, 0, pos0, 0], [1, 1, pos0 + 32, 128])
        sin_blk = ttnn.slice(self.target.sin_4d, [0, 0, pos0, 0], [1, 1, pos0 + 32, 128])

        # Build non-causal padding mask for [32, t_pad] matching padded Q seq_len=32
        t_tot = self.layers[0].ctx_k.shape[2] + B
        t_pad = ((t_tot + 31) // 32) * 32
        mask_cpu = torch.zeros((1, 1, 32, t_pad), dtype=torch.bfloat16)
        if t_pad > t_tot:
            mask_cpu[:, :, :, t_tot:] = -1e4
        attn_mask_tt = ttnn.from_torch(
            mask_cpu, device=self.mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        for layer in self.layers:
            x = layer.forward_block(x, cos_blk, sin_blk, attn_mask_tt, self.zero_row_rm, B=B)

        cos_blk.deallocate(True)
        sin_blk.deallocate(True)
        attn_mask_tt.deallocate(True)

        final_h = exact_rmsnorm(x, self.norm_w, self.eps, out_dtype=ttnn.bfloat16)  # [1, 1, 16, 6656]
        x.deallocate(True)

        # Raw shared target lm_head (NO output_multiplier, NO softcap!)
        logits_sh = ttnn.linear(final_h, self.target.lm_head_w, compute_kernel_config=self.matmul_cfg)
        logits_full = _all_gather_tp(logits_sh, dim=3, num_links=self.num_links, topology=self.topology)

        # Pull [15, vocab] logits and [15, 6656] final_h to CPU for CandidateSelector
        h_cpu = ttnn.to_torch(ttnn.get_device_tensors(final_h)[0])[0, 0, 1:B, :].float()
        logits_cpu = ttnn.to_torch(ttnn.get_device_tensors(logits_full)[0])[0, 0, 1:B, : self.target.cfg.vocab_size].float()
        final_h.deallocate(True)
        logits_full.deallocate(True)

        unary_logits, candidate_ids = torch.topk(logits_cpu, self.top_k, dim=-1)  # [15, 16]
        sel_h = torch.nn.functional.linear(h_cpu, self.sel_hid_w)  # [15, 256]
        succ = self.sel_succ[candidate_ids]  # [15, 16, 256]
        pred_ids = torch.cat(
            [torch.full((1, self.top_k), anchor_token_id, dtype=torch.long), candidate_ids[:-1]],
            dim=0,
        )
        pred = self.sel_pred[pred_ids]  # [15, 16, 256]
        edges = unary_logits[:, None, :] + torch.einsum("lpr,lcr->lpc", pred * sel_h[:, None, :], succ)

        draft_tokens: List[int] = []
        prev_idx = 0
        for t in range(B - 1):
            prev_idx = int(torch.argmax(edges[t, prev_idx]).item())
            draft_tokens.append(int(candidate_ids[t, prev_idx].item()))
        if return_logits:
            return draft_tokens, logits_cpu
        return draft_tokens

    # ------------------------------------------------------------------
    # Pre-allocated, zero-allocation-in-loop TRACED DFlash-2 API
    # ------------------------------------------------------------------
    def _kv_shard_mapper(self):
        return ttnn.ShardTensorToMesh(self.mesh_device, dim=1)

    def allocate_trace_buffers(self, ctx_slots: int = 512):
        """Allocate all persistent device buffers for inject_trace + draft_trace BEFORE any trace capture."""
        self.target.assert_no_active_trace("DFlash2DrafterTT.allocate_trace_buffers")
        assert ctx_slots % 32 == 0
        self._ctx_slots = ctx_slots
        self._host_ctx_len = 0
        self._host_ctx_k = [torch.zeros((1, 8, ctx_slots, 128), dtype=torch.bfloat16) for _ in range(5)]
        self._host_ctx_v = [torch.zeros((1, 8, ctx_slots, 128), dtype=torch.bfloat16) for _ in range(5)]

        rep = _replicate(self.mesh_device)
        kv_map = self._kv_shard_mapper()

        self._dtr_ctx_k = [
            ttnn.from_torch(
                self._host_ctx_k[i], device=self.mesh_device, dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT, mesh_mapper=kv_map, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for i in range(5)
        ]
        self._dtr_ctx_v = [
            ttnn.from_torch(
                self._host_ctx_v[i], device=self.mesh_device, dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT, mesh_mapper=kv_map, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for i in range(5)
        ]
        self._dtr_tok = ttnn.from_torch(
            torch.full((1, self.block_size), self.mask_token_id, dtype=torch.int64),
            device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
        )
        self._dtr_pos_u32 = ttnn.from_torch(
            torch.arange(32, dtype=torch.int64).unsqueeze(0),
            device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
        )
        self._dtr_mask = ttnn.from_torch(
            torch.zeros((1, 1, 32, ctx_slots + 32), dtype=torch.bfloat16),
            device=self.mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._itr_cat_aux = ttnn.from_torch(
            torch.zeros((1, 1, 32, 5 * 6656), dtype=torch.bfloat16),
            device=self.mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._itr_pos_u32 = ttnn.from_torch(
            torch.arange(32, dtype=torch.int64).unsqueeze(0),
            device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
        )
        self._itr_cur_pos = ttnn.from_torch(
            torch.full((self.block_size,), -1, dtype=torch.int32),
            device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
        )

    def _inject_ondev_graph(self, aux_tt_list, pos_u32_tt, cur_pos_b_tt, B: Optional[int] = None):
        """Pure on-device inject graph: reads target's 5 aux device tensors directly, writes into _dtr_ctx_k/v in place!"""
        B_use = self.block_size if B is None else B
        cat_aux = ttnn.concat(aux_tt_list, dim=3)  # [1, 1, B_use, 33280]
        fc_sh = ttnn.linear(cat_aux, self.fc_w, compute_kernel_config=self.matmul_cfg)
        cat_aux.deallocate(True)
        fc_full = _all_gather_tp(fc_sh, dim=3, num_links=self.num_links, topology=self.topology)
        inp_g = sharded_rmsnorm_decode(
            fc_full, self.hidden_norm_rm, self.eps, self.sh_norm_mem, self.sh_norm_cfg, self.norm_cfg, out_dtype=ttnn.bfloat16
        )
        fc_full.deallocate(True)
        cos_full = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u32_tt, self.target.cos_2d, layout=ttnn.TILE_LAYOUT))
        sin_full = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u32_tt, self.target.sin_2d, layout=ttnn.TILE_LAYOUT))
        cos_b = ttnn.slice(cos_full, [0, 0, 0, 0], [1, 1, B_use, 128])
        sin_b = ttnn.slice(sin_full, [0, 0, 0, 0], [1, 1, B_use, 128])
        cos_full.deallocate(True)
        sin_full.deallocate(True)
        for i, layer in enumerate(self.layers):
            layer.update_ctx_kv_from_inp_g(
                inp_g, cos_b, sin_b, self._dtr_ctx_k[i], self._dtr_ctx_v[i],
                cur_pos_b_tt, B=B_use,
            )
        inp_g.deallocate(True)
        cos_b.deallocate(True)
        sin_b.deallocate(True)

    def warmup_ondev_inject_trace(self, aux_tt_list):
        self.target.assert_no_active_trace("DFlash2DrafterTT.warmup_ondev_inject_trace")
        self._inject_ondev_graph(aux_tt_list, self._itr_pos_u32, self._itr_cur_pos, B=self.block_size)
        ttnn.synchronize_device(self.mesh_device)

    def capture_ondev_inject_trace(self, aux_tt_list):
        """Capture pure on-device inject trace with try/finally end_trace_capture guard."""
        tid = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
        succeeded = False
        try:
            self._inject_ondev_graph(aux_tt_list, self._itr_pos_u32, self._itr_cur_pos, B=self.block_size)
            succeeded = True
        finally:
            ttnn.end_trace_capture(self.mesh_device, tid, cq_id=0)
            ttnn.synchronize_device(self.mesh_device)
            if not succeeded:
                try:
                    ttnn.release_trace(self.mesh_device, tid)
                except Exception:
                    pass
        self._itr_ondev_id = tid
        self.target._active_traces.add("dflash2_inject_ondev")

    def allocate_multi_ondev_inject_buffers(self, widths: Tuple[int, ...] = (1, 4, 8, 16)):
        """Allocate per-width cur_pos buffers for multi-width on-device inject traces (BEFORE any trace capture)."""
        self.target.assert_no_active_trace("DFlash2DrafterTT.allocate_multi_ondev_inject_buffers")
        rep = _replicate(self.mesh_device)
        self._itr_multi = {}
        for B in widths:
            cur_pos = ttnn.from_torch(
                torch.full((B,), -1, dtype=torch.int32),
                device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
            )
            self._itr_multi[B] = {"cur_pos": cur_pos, "tid": None}

    def warmup_multi_ondev_inject_traces(self, aux_by_width: dict[int, list]):
        self.target.assert_no_active_trace("DFlash2DrafterTT.warmup_multi_ondev_inject_traces")
        for B, aux_list in aux_by_width.items():
            self._inject_ondev_graph(aux_list, self._itr_pos_u32, self._itr_multi[B]["cur_pos"], B=B)
            ttnn.synchronize_device(self.mesh_device)

    def capture_multi_ondev_inject_traces(self, aux_by_width: dict[int, list]):
        for B, aux_list in aux_by_width.items():
            tid = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
            succeeded = False
            try:
                self._inject_ondev_graph(aux_list, self._itr_pos_u32, self._itr_multi[B]["cur_pos"], B=B)
                succeeded = True
            finally:
                ttnn.end_trace_capture(self.mesh_device, tid, cq_id=0)
                ttnn.synchronize_device(self.mesh_device)
                if not succeeded:
                    try:
                        ttnn.release_trace(self.mesh_device, tid)
                    except Exception:
                        pass
            self._itr_multi[B]["tid"] = tid
            self.target._active_traces.add(f"dflash2_inject_ondev_M{B}")

    def inject_from_verify_traced_width(self, B: int, start_pos: int, n_inj: int):
        """Zero-copy on-device KV update from target._vtr_multi[B]['out_aux'] with circular wrap."""
        slot = self._itr_multi[B]
        rep = _replicate(self.mesh_device)
        pos_list = [start_pos + j for j in range(32)]
        cur_list = [(start_pos + j) % self._ctx_slots if j < n_inj else -1 for j in range(B)]
        cache_rows.check(cur_list, self._ctx_slots, 1)
        pos_h = ttnn.from_torch(torch.tensor([pos_list], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        cur_h = ttnn.from_torch(torch.tensor(cur_list, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        ttnn.copy_host_to_device_tensor(pos_h, self._itr_pos_u32, cq_id=0)
        ttnn.copy_host_to_device_tensor(cur_h, slot["cur_pos"], cq_id=0)
        ttnn.execute_trace(self.mesh_device, slot["tid"], cq_id=0, blocking=False)
        self._host_ctx_len = min(self._ctx_slots, max(self._host_ctx_len, start_pos + n_inj))

    def inject_from_verify_traced(self, start_pos: int, n_inj: int):
        """Zero-copy on-device KV update from target._vtr_out_aux (circular wrap % ctx_slots for >2K context!)."""
        rep = _replicate(self.mesh_device)
        pos_list = [start_pos + j for j in range(32)]
        cur_list = [(start_pos + j) % self._ctx_slots if j < n_inj else -1 for j in range(self.block_size)]
        cache_rows.check(cur_list, self._ctx_slots, 1)
        pos_h = ttnn.from_torch(torch.tensor([pos_list], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        cur_h = ttnn.from_torch(torch.tensor(cur_list, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        ttnn.copy_host_to_device_tensor(pos_h, self._itr_pos_u32, cq_id=0)
        ttnn.copy_host_to_device_tensor(cur_h, self._itr_cur_pos, cq_id=0)
        ttnn.execute_trace(self.mesh_device, self._itr_ondev_id, cq_id=0, blocking=False)
        self._host_ctx_len = min(self._ctx_slots, max(self._host_ctx_len, start_pos + n_inj))

    def _inject_graph(self, cat_aux_tt, pos_u32_tt):
        fc_sh = ttnn.linear(cat_aux_tt, self.fc_w, compute_kernel_config=self.matmul_cfg)
        fc_full = _all_gather_tp(fc_sh, dim=3, num_links=self.num_links, topology=self.topology)
        inp_g = exact_rmsnorm(fc_full, self.hidden_norm_w, self.eps, out_dtype=ttnn.bfloat16)
        fc_full.deallocate(True)
        cos_32 = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u32_tt, self.target.cos_2d, layout=ttnn.TILE_LAYOUT))
        sin_32 = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u32_tt, self.target.sin_2d, layout=ttnn.TILE_LAYOUT))
        ks, vs = [], []
        for layer in self.layers:
            k_rot, v_tile = layer.project_kv_fixed32(inp_g, cos_32, sin_32)
            ks.append(k_rot)
            vs.append(v_tile)
        inp_g.deallocate(True)
        cos_32.deallocate(True)
        sin_32.deallocate(True)
        return ks, vs

    def _draft_graph(self, tok_tt, pos_u32_tt, mask_tt):
        """-> selector state [1, 1, 16, 256] and each chip's best candidates for rows 1..15, both row-major for the host."""
        B = self.block_size
        x = ttnn.embedding(tok_tt, self.target.embed_w)
        x = ttnn.to_layout(ttnn.unsqueeze_to_4D(x), ttnn.TILE_LAYOUT)
        x = _all_gather_tp(x, dim=3, num_links=self.num_links, topology=self.topology)
        x_fp32 = ttnn.typecast(x, ttnn.float32)
        x.deallocate(True)
        x = x_fp32

        cos_32 = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u32_tt, self.target.cos_2d, layout=ttnn.TILE_LAYOUT))
        sin_32 = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u32_tt, self.target.sin_2d, layout=ttnn.TILE_LAYOUT))
        for i, layer in enumerate(self.layers):
            x = layer.forward_block_fixed(
                x, cos_32, sin_32, self._dtr_ctx_k[i], self._dtr_ctx_v[i], mask_tt,
                self.shift_mat_tt, self.expand_mat_tt, B=B,
            )
        cos_32.deallocate(True)
        sin_32.deallocate(True)

        final_h = sharded_rmsnorm_decode(
            x, self.norm_rm, self.eps, self.sh_norm_mem, self.sh_norm_cfg, self.norm_cfg, out_dtype=ttnn.bfloat16
        )
        x.deallocate(True)
        logits_sh = ttnn.linear(final_h, self.target.lm_head_w, compute_kernel_config=self.matmul_cfg)
        sel_h = ttnn.linear(final_h, self.sel_hid_tt, compute_kernel_config=self.matmul_cfg)
        final_h.deallocate(True)
        out = ttnn.to_layout(sel_h, ttnn.ROW_MAJOR_LAYOUT), top_rows.candidates(self.mesh_device, logits_sh, 1, B - 1, self.top_k)
        sel_h.deallocate(True)
        logits_sh.deallocate(True)
        return out

    def warmup_traces(self):
        """Compile all inject + draft kernels before ANY trace capture begins."""
        self.target.assert_no_active_trace("DFlash2DrafterTT.warmup_traces")
        ks, vs = self._inject_graph(self._itr_cat_aux, self._itr_pos_u32)
        ttnn.synchronize_device(self.mesh_device)
        for t in ks + vs:
            t.deallocate(True)
        fh, lg = self._draft_graph(self._dtr_tok, self._dtr_pos_u32, self._dtr_mask)
        ttnn.synchronize_device(self.mesh_device)
        fh.deallocate(True)
        lg.deallocate(True)

    def capture_traces(self):
        """Capture inject_trace and draft_trace on cq_id=0 with try/finally end_trace_capture guards."""
        tid1 = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
        ok1 = False
        try:
            self._itr_out_k, self._itr_out_v = self._inject_graph(self._itr_cat_aux, self._itr_pos_u32)
            ok1 = True
        finally:
            ttnn.end_trace_capture(self.mesh_device, tid1, cq_id=0)
            ttnn.synchronize_device(self.mesh_device)
            if not ok1:
                try:
                    ttnn.release_trace(self.mesh_device, tid1)
                except Exception:
                    pass
        self._itr_id = tid1
        self.target._active_traces.add("dflash2_inject")

        tid2 = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
        ok2 = False
        try:
            self._dtr_out_h, self._dtr_out_top = self._draft_graph(self._dtr_tok, self._dtr_pos_u32, self._dtr_mask)
            ok2 = True
        finally:
            ttnn.end_trace_capture(self.mesh_device, tid2, cq_id=0)
            ttnn.synchronize_device(self.mesh_device)
            if not ok2:
                try:
                    ttnn.release_trace(self.mesh_device, tid2)
                except Exception:
                    pass
        self._dtr_id = tid2
        self.target._active_traces.add("dflash2_draft")

    def reset_traced_kv(self):
        self._host_ctx_len = 0
        for i in range(5):
            self._host_ctx_k[i].zero_()
            self._host_ctx_v[i].zero_()

    def _sync_host_kv_to_device(self):
        kv_map = self._kv_shard_mapper()
        for i in range(5):
            kh = ttnn.from_torch(self._host_ctx_k[i], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=kv_map)
            vh = ttnn.from_torch(self._host_ctx_v[i], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=kv_map)
            ttnn.copy_host_to_device_tensor(kh, self._dtr_ctx_k[i], cq_id=0)
            ttnn.copy_host_to_device_tensor(vh, self._dtr_ctx_v[i], cq_id=0)

    def inject_traced(self, aux_dict: dict[int, torch.Tensor], start_pos: int):
        """Inject arbitrary-length aux_dict (chunked in <=32 rows) via inject_trace -> ZERO device allocations!"""
        cat_all = torch.cat([aux_dict[i] for i in self.target_layer_indices], dim=-1).to(torch.bfloat16)  # [N, 33280]
        N = cat_all.shape[0]
        rep = _replicate(self.mesh_device)
        off = 0
        while off < N:
            n_ch = min(32, N - off)
            chunk = cat_all[off : off + n_ch]
            if n_ch < 32:
                chunk = torch.nn.functional.pad(chunk, (0, 0, 0, 32 - n_ch))
            aux_h = ttnn.from_torch(chunk.unsqueeze(0).unsqueeze(0).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
            pos_list = [start_pos + off + j for j in range(32)]
            pos_h = ttnn.from_torch(torch.tensor([pos_list], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
            ttnn.copy_host_to_device_tensor(aux_h, self._itr_cat_aux, cq_id=0)
            ttnn.copy_host_to_device_tensor(pos_h, self._itr_pos_u32, cq_id=0)
            ttnn.execute_trace(self.mesh_device, self._itr_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(self.mesh_device)

            s_pos = start_pos + off
            for i in range(5):
                k_shards = [ttnn.to_torch(t)[0, :, :n_ch, :].to(torch.bfloat16) for t in ttnn.get_device_tensors(self._itr_out_k[i])]
                v_shards = [ttnn.to_torch(t)[0, :, :n_ch, :].to(torch.bfloat16) for t in ttnn.get_device_tensors(self._itr_out_v[i])]
                k_cat = torch.cat(k_shards, dim=0)
                v_cat = torch.cat(v_shards, dim=0)
                for j in range(n_ch):
                    slot = (s_pos + j) % self._ctx_slots
                    self._host_ctx_k[i][0, :, slot, :] = k_cat[:, j, :]
                    self._host_ctx_v[i][0, :, slot, :] = v_cat[:, j, :]
            self._host_ctx_len = min(self._ctx_slots, max(self._host_ctx_len, s_pos + n_ch))
            off += n_ch
        self._sync_host_kv_to_device()

    def draft_block_traced(self, anchor_token_id: int, pos0: int) -> List[int]:
        """Execute traced DFlash-2 draft block + CPU CandidateSelector -> 15 draft tokens (ZERO device allocations!)."""
        import time
        t0 = time.perf_counter()
        B = self.block_size
        rep = _replicate(self.mesh_device)
        toks = [anchor_token_id] + [self.mask_token_id] * (B - 1)
        tok_h = ttnn.from_torch(torch.tensor([toks], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        pos_list = [pos0 + j for j in range(32)]
        pos_h = ttnn.from_torch(torch.tensor([pos_list], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)

        mask_cpu = torch.full((1, 1, 32, self._ctx_slots + 32), -1e4, dtype=torch.bfloat16)
        mask_cpu[:, :, :, : self._host_ctx_len] = 0.0
        mask_cpu[:, :, :, self._ctx_slots : self._ctx_slots + B] = 0.0
        mask_h = ttnn.from_torch(mask_cpu, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)

        ttnn.copy_host_to_device_tensor(tok_h, self._dtr_tok, cq_id=0)
        ttnn.copy_host_to_device_tensor(pos_h, self._dtr_pos_u32, cq_id=0)
        ttnn.copy_host_to_device_tensor(mask_h, self._dtr_mask, cq_id=0)
        ttnn.execute_trace(self.mesh_device, self._dtr_id, cq_id=0, blocking=False)
        sel_dev, top_dev = (ttnn.get_device_tensors(ttnn.from_device(t)) for t in (self._dtr_out_h, self._dtr_out_top))
        t_read = time.perf_counter()
        sel_h = ttnn.to_torch(sel_dev[0])[0, 0, 1:B].float().numpy()  # row 0 is the anchor
        cfg = self.target.cfg
        unary, ids = top_rows.merge(
            [ttnn.to_torch(p)[0, 0] for p in top_dev], cfg.padded_vocab_size // len(top_dev), B - 1, self.top_k, cfg.vocab_size)
        t_top = time.perf_counter()
        draft_tokens = self._walk(anchor_token_id, sel_h, unary.numpy(), ids)
        self._last_draft_breakdown = tuple(1e3 * x for x in (t_read - t0, t_top - t_read, time.perf_counter() - t_top))
        return draft_tokens

    def _walk(self, token: int, sel_h, unary, ids) -> List[int]:
        """CandidateSelector: at each position the best candidate given the token chosen before it."""
        succ, pred, out = self.sel_succ[ids].numpy(), self.sel_pred, []
        for t in range(len(ids)):
            best = int(np.argmax(unary[t] + succ[t] @ (pred[token].numpy() * sel_h[t])))
            token = int(ids[t, best])
            out.append(token)
        return out

    def release_traces(self):
        if getattr(self, "_dtr_id", None) is not None:
            ttnn.release_trace(self.mesh_device, self._dtr_id)
            self._dtr_id = None
        if getattr(self, "_itr_id", None) is not None:
            ttnn.release_trace(self.mesh_device, self._itr_id)
            self._itr_id = None
        if getattr(self, "_itr_ondev_id", None) is not None:
            ttnn.release_trace(self.mesh_device, self._itr_ondev_id)
            self._itr_ondev_id = None
        for B, slot in list((getattr(self, "_itr_multi", None) or {}).items()):
            if slot.get("tid") is not None:
                ttnn.release_trace(self.mesh_device, slot["tid"])
                slot["tid"] = None
            if slot.get("cur_pos") is not None:
                slot["cur_pos"].deallocate(True)
                slot["cur_pos"] = None
            self.target._active_traces.discard(f"dflash2_inject_ondev_M{B}")
        self._itr_multi = {}
        self.target._active_traces.discard("dflash2_draft")
        self.target._active_traces.discard("dflash2_inject")
        self.target._active_traces.discard("dflash2_inject_ondev")
        for attr in ("_dtr_tok", "_dtr_pos_u32", "_dtr_mask", "_itr_cat_aux", "_itr_pos_u32", "_itr_cur_pos", "_dtr_out_h", "_dtr_out_top"):
            t = getattr(self, attr, None)
            if t is not None:
                t.deallocate(True)
                setattr(self, attr, None)
        for lst_attr in ("_dtr_ctx_k", "_dtr_ctx_v", "_itr_out_k", "_itr_out_v"):
            lst = getattr(self, lst_attr, None)
            if lst:
                for t in lst:
                    t.deallocate(True)
                setattr(self, lst_attr, None)
