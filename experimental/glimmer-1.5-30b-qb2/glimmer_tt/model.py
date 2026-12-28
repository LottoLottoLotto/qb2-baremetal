from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import ttnn

from .config import GlimmerConfig
from .weights import ShardWeightLoader
from glimmer_tt.scaled import cache_rows, stream
from glimmer_tt.scaled.cache_rows import Rows
from glimmer_tt.scaled.glimmer import load_scaled_layer


def open_p300x2_mesh(fabric_config=None, num_command_queues: int = 1, trace_region_size: int = 0):
    """Open the 2x2 P300x2 Blackhole mesh with 1D fabric and reshape to 1x4 (TP=4)."""
    if fabric_config is None:
        fabric_config = ttnn.FabricConfig.FABRIC_1D
    ttnn.set_fabric_config(fabric_config)
    kwargs = {}
    if num_command_queues > 1:
        kwargs["num_command_queues"] = num_command_queues
    if trace_region_size > 0:
        kwargs["trace_region_size"] = trace_region_size
    mesh_device = ttnn.open_mesh_device(ttnn.MeshShape(2, 2), **kwargs)
    mesh_device.reshape(ttnn.MeshShape(1, 4))
    return mesh_device


def close_p300x2_mesh(mesh_device):
    """Always reaches the close and the fabric shutdown, even if the device no longer answers."""
    try:
        if mesh_device is not None:
            try:
                ttnn.synchronize_device(mesh_device)
            except Exception as e:
                print(f"close: synchronize failed, closing anyway: {str(e)[:200]}", flush=True)
            ttnn.close_mesh_device(mesh_device)
    finally:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def _col_mapper(mesh_device):
    return ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(None, -1))


def _row_mapper(mesh_device):
    return ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(None, -2))


def _replicate(mesh_device):
    return ttnn.ReplicateTensorToMesh(mesh_device)


def _all_reduce_tp(tensor, num_links: int = 2, topology=ttnn.Topology.Linear, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    out = ttnn.all_reduce(
        tensor,
        cluster_axis=1,
        num_links=num_links,
        topology=topology,
        memory_config=memory_config,
    )
    tensor.deallocate(True)
    return out


def _all_gather_tp(tensor, dim: int = 3, num_links: int = 2, topology=ttnn.Topology.Linear):
    out = ttnn.all_gather(
        tensor,
        dim=dim,
        cluster_axis=1,
        num_links=num_links,
        topology=topology,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tensor.deallocate(True)
    return out


def _as_rmsnorm_weight(mesh_device, weight_1d: torch.Tensor, add_unit_offset: bool):
    """Store 1D RMSNorm weight as [1, 1, 1, H] FP32 TILE_LAYOUT for exact FP32 RMSNorm."""
    w = weight_1d.to(torch.float32)
    if add_unit_offset:
        w = w + 1.0
    w = w.reshape(1, 1, 1, -1)
    return ttnn.as_tensor(
        w,
        device=mesh_device,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=_replicate(mesh_device),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _as_sharded_rmsnorm_weight(mesh_device, weight_1d: torch.Tensor, add_unit_offset: bool):
    """Store 1D RMSNorm weight as [1, 1, H/32, 32] BF16 ROW_MAJOR for width-sharded decode RMSNorm."""
    w = weight_1d.to(torch.float32)
    if add_unit_offset:
        w = w + 1.0
    w = w.to(torch.bfloat16).reshape(1, 1, -1, ttnn.TILE_SIZE)
    return ttnn.as_tensor(
        w,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=_replicate(mesh_device),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def make_sharded_rmsnorm_configs(hidden_size: int = 6656):
    """Width-sharded multi-core RMSNorm config for hidden_size=6656 (16 cores = 8x2, 13 tiles/core)."""
    gx, gy = 8, 2
    assert (hidden_size // 32) % (gx * gy) == 0
    block_w = (hidden_size // 32) // (gx * gy)
    sh_mem = ttnn.create_sharded_memory_config(
        shape=(32, hidden_size // (gx * gy)),
        core_grid=ttnn.CoreGrid(x=gx, y=gy),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    ln_cfg = ttnn.LayerNormShardedMultiCoreProgramConfig(
        compute_with_storage_grid_size=[gx, gy],
        subblock_w=1,
        block_h=1,
        block_w=block_w,
        inplace=False,
    )
    return sh_mem, ln_cfg


def sharded_rmsnorm_decode(x, weight_rm, eps: float, sh_mem, ln_cfg, norm_cfg, out_dtype=ttnn.bfloat16):
    """Fast width-sharded FP32-acc decode RMSNorm (fused dtype cast + L1 output, zero DRAM round-trips)."""
    x_sh = ttnn.to_memory_config(x, sh_mem, dtype=ttnn.bfloat16)
    y_sh = ttnn.rms_norm(
        x_sh, weight=weight_rm, epsilon=eps, program_config=ln_cfg, compute_kernel_config=norm_cfg
    )
    x_sh.deallocate(True)
    y = ttnn.sharded_to_interleaved(y_sh, ttnn.L1_MEMORY_CONFIG, output_dtype=out_dtype)
    y_sh.deallocate(True)
    return y


def exact_rmsnorm(x, weight_fp32, eps: float, out_dtype=ttnn.bfloat16):
    """Exact FP32 RMSNorm for hidden_size=6656.

    Accepts BF16 or FP32 input; computes sum-of-squares, +eps (preserving 1e-8),
    exact rsqrt, and weight scale in FP32. Returns out_dtype (BF16 before linear
    projections, or FP32 for post-norms feeding the FP32 residual stream).
    """
    if x.dtype != ttnn.float32:
        x_fp32 = ttnn.typecast(x, ttnn.float32)
        own_x = True
    else:
        x_fp32 = x
        own_x = False
    sq = ttnn.mul(x_fp32, x_fp32)
    mean_sq = ttnn.mean(sq, dim=-1, keepdim=True)
    sq.deallocate(True)
    ms_eps = ttnn.add(mean_sq, eps)
    mean_sq.deallocate(True)
    inv_rms = ttnn.rsqrt(ms_eps, fast_and_approximate_mode=False)
    ms_eps.deallocate(True)
    normed = ttnn.mul(x_fp32, inv_rms)
    if own_x:
        x_fp32.deallocate(True)
    inv_rms.deallocate(True)
    if weight_fp32 is not None:
        scaled = ttnn.mul(normed, weight_fp32)
        normed.deallocate(True)
        normed = scaled
    if out_dtype == ttnn.float32:
        return normed
    out = ttnn.typecast(normed, out_dtype)
    normed.deallocate(True)
    return out


def build_rope_caches(mesh_device, cfg: GlimmerConfig, max_seq_len: int):
    """Build HF NEOX RoPE cos/sin caches for sliding layers (theta=500000).

    Returns:
        cos_4d, sin_4d: [1, 1, max_seq_len, head_dim] TILE_LAYOUT (prefill)
        cos_2d, sin_2d: [max_seq_len, head_dim] ROW_MAJOR_LAYOUT (decode embedding lookup)
    """
    half = cfg.head_dim // 2
    inv_freq = 1.0 / (
        cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim)
    )
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # [max_seq_len, head_dim // 2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [max_seq_len, head_dim]
    cos_t = emb.cos().to(torch.bfloat16)
    sin_t = emb.sin().to(torch.bfloat16)

    rep = _replicate(mesh_device)
    cos_4d = ttnn.as_tensor(
        cos_t.unsqueeze(0).unsqueeze(0),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=rep,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    sin_4d = ttnn.as_tensor(
        sin_t.unsqueeze(0).unsqueeze(0),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=rep,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    cos_2d = ttnn.as_tensor(
        cos_t,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=rep,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    sin_2d = ttnn.as_tensor(
        sin_t,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=rep,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return cos_4d, sin_4d, cos_2d, sin_2d


def make_compute_configs(mesh_device, matmul_fidelity=ttnn.MathFidelity.HiFi4, matmul_fp32_acc: bool = True):
    """Explicit ComputeKernelConfigs for norms, matmuls, and SDPA (prefill == decode)."""
    arch = mesh_device.arch()
    norm_cfg = ttnn.init_device_compute_kernel_config(
        arch,
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    matmul_cfg = ttnn.init_device_compute_kernel_config(
        arch,
        math_fidelity=matmul_fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=matmul_fp32_acc,
        packer_l1_acc=True,
    )
    # Match prefill and decode SDPA configs; Stage 10 measured fp32_dest_acc_en=True + packer_l1_acc=True
    # cuts single-layer SDPA error vs FP32 CPU ref by 3x (0.99898 -> 0.99991), jumps T=2408 to 0.99940
    # with exact top-5, and cuts 8.6K error in half (0.9917 -> 0.9955) for only 1.36x prefill time.
    sdpa_cfg = ttnn.init_device_compute_kernel_config(
        arch,
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    return norm_cfg, matmul_cfg, sdpa_cfg


def apply_per_head_rmsnorm(tensor, eps: float, compute_kernel_config=None):
    """Weightless per-head RMSNorm over head_dim (last dim)."""
    orig_shape = tensor.shape
    head_dim = orig_shape[-1]
    n_rows = orig_shape[0] * orig_shape[1] * orig_shape[2]
    flat = ttnn.reshape(tensor, (1, 1, n_rows, head_dim))
    normed = ttnn.rms_norm(flat, epsilon=eps, compute_kernel_config=compute_kernel_config)
    out = ttnn.reshape(normed, orig_shape)
    return out


def apply_rope_neox(tensor, cos_cache, sin_cache, token_index: Optional[int] = None):
    orig_shape = tensor.shape
    result = ttnn.experimental.rotary_embedding(tensor, cos_cache, sin_cache, token_index)
    if token_index is not None and result.shape[2] != orig_shape[2]:
        result = ttnn.reshape(
            result,
            (orig_shape[0], orig_shape[1], orig_shape[2], orig_shape[3]),
            (orig_shape[0], orig_shape[1], 32, orig_shape[3]),
        )
        result = result[:, :, : orig_shape[2], :]
    return result


def _cache_file(cache_dir: Optional[str], name: str) -> Optional[str]:
    if not cache_dir:
        return None
    return f"{cache_dir}/{name}"


def _dtype_tag(dt) -> str:
    if dt == ttnn.bfloat16:
        return "bf16"
    if dt == ttnn.bfloat8_b:
        return "bfp8"
    if dt == ttnn.bfloat4_b:
        return "bfp4"
    return str(dt)


def _make_1d_mcast_cfg(K: int, N: int, gx: int = 11, gy: int = 10, in0_block_w: int = 4, fused_act=None):
    """All-core (11x10) 1D-mcast matmul program config for M <= 32 decode & verify."""
    nt = N // 32
    cores = gx * gy
    per_core_n = (nt + cores - 1) // cores
    sub_w = 1
    for cand in (4, 2, 1):
        if per_core_n % cand == 0:
            sub_w = cand
            break
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=in0_block_w,
        out_subblock_h=1,
        out_subblock_w=sub_w,
        out_block_h=1,
        out_block_w=per_core_n,
        per_core_M=1,
        per_core_N=per_core_n,
        fuse_batch=True,
        fused_activation=fused_act,
        mcast_in0=True,
    )


class GlimmerDecoderLayer:
    def __init__(
        self,
        mesh_device,
        cfg: GlimmerConfig,
        layer_idx: int,
        layer_weights: dict[str, torch.Tensor],
        weight_dtype=ttnn.bfloat16,
        attn_dtype=None,
        mlp_dtype=None,
        num_links: int = 2,
        topology=ttnn.Topology.Linear,
        matmul_fidelity=ttnn.MathFidelity.HiFi4,
        matmul_fp32_acc: bool = True,
        use_sharded_decode_norm: bool = True,
        tensor_cache_dir: Optional[str] = None,
        global_decode_k_chunk: int = 512,
    ):
        self.mesh_device = mesh_device
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.is_sliding = cfg.is_sliding(layer_idx)
        self.sliding_window = cfg.sliding_window if self.is_sliding else None
        self.tp = mesh_device.shape[1]
        self.num_links = num_links
        self.topology = topology
        self.use_sharded_decode_norm = use_sharded_decode_norm
        self.global_decode_k_chunk = global_decode_k_chunk
        assert self.tp == 4, f"Expected 1x4 mesh (tp=4), got {mesh_device.shape}"
        self.norm_cfg, self.matmul_cfg, self.sdpa_cfg = make_compute_configs(
            mesh_device, matmul_fidelity=matmul_fidelity, matmul_fp32_acc=matmul_fp32_acc
        )
        self.sh_norm_mem, self.sh_norm_cfg = make_sharded_rmsnorm_configs(cfg.hidden_size)
        # All-core (11x10) 1D-mcast decode/verify program configs (cuts wqkvg -3.8ms, wdown -1.0ms, wo -0.2ms)
        n_q_loc = cfg.num_attention_heads // self.tp  # 8
        n_kv_loc = max(1, cfg.num_key_value_heads // self.tp)  # 1
        local_qkvg_n = (n_q_loc + 2 * n_kv_loc + n_q_loc) * cfg.head_dim  # 2304
        local_o_k = n_q_loc * cfg.head_dim  # 1024
        local_mlp_n = (cfg.intermediate_size // self.tp) * 2  # 9984
        local_mlp_k = cfg.intermediate_size // self.tp  # 4992
        self.pc_wqkvg = _make_1d_mcast_cfg(cfg.hidden_size, local_qkvg_n, in0_block_w=8)
        self.pc_wo = _make_1d_mcast_cfg(local_o_k, cfg.hidden_size, in0_block_w=4)
        self.pc_wmlp13 = _make_1d_mcast_cfg(cfg.hidden_size, local_mlp_n, in0_block_w=8)
        self.pc_wdown = _make_1d_mcast_cfg(local_mlp_k, cfg.hidden_size, in0_block_w=4)

        attn_dt = attn_dtype or weight_dtype
        mlp_dt = mlp_dtype or weight_dtype
        a_tag = _dtype_tag(attn_dt)
        m_tag = _dtype_tag(mlp_dt)

        self.num_local_q_heads = cfg.num_attention_heads // self.tp  # 8
        self.num_local_kv_heads = 1  # GQA-replicated: 2 KV heads across 4 chips

        col_map = _col_mapper(mesh_device)
        row_map = _row_mapper(mesh_device)

        # 4 sandwich norms with +1 offset (FP32 for prefill + BF16 RM for width-sharded decode)
        self.input_ln_w = _as_rmsnorm_weight(mesh_device, layer_weights["input_layernorm.weight"], True)
        self.post_attn_ln_w = _as_rmsnorm_weight(mesh_device, layer_weights["post_attention_layernorm.weight"], True)
        self.pre_ffn_ln_w = _as_rmsnorm_weight(mesh_device, layer_weights["pre_feedforward_layernorm.weight"], True)
        self.post_ffn_ln_w = _as_rmsnorm_weight(mesh_device, layer_weights["post_feedforward_layernorm.weight"], True)

        self.input_ln_rm = _as_sharded_rmsnorm_weight(mesh_device, layer_weights["input_layernorm.weight"], True)
        self.post_attn_ln_rm = _as_sharded_rmsnorm_weight(mesh_device, layer_weights["post_attention_layernorm.weight"], True)
        self.pre_ffn_ln_rm = _as_sharded_rmsnorm_weight(mesh_device, layer_weights["pre_feedforward_layernorm.weight"], True)
        self.post_ffn_ln_rm = _as_sharded_rmsnorm_weight(mesh_device, layer_weights["post_feedforward_layernorm.weight"], True)

        # Fused QKV + Attention Gate per TP chip with GQA-aware KV assignment (chips 0-1 -> KV0, chips 2-3 -> KV1)
        # Layout per chip: [Q (1024), K (128), V (128), Gate (1024)] = [6656, 2304]
        q_w = layer_weights["self_attn.q_proj.weight"]  # [4096, 6656]
        k_w = layer_weights["self_attn.k_proj.weight"]  # [256, 6656]
        v_w = layer_weights["self_attn.v_proj.weight"]  # [256, 6656]
        g_w = layer_weights["self_attn.gate_proj.weight"]  # [4096, 6656]
        hd = cfg.head_dim
        q_chunks = torch.chunk(q_w, self.tp, dim=0)
        g_chunks = torch.chunk(g_w, self.tp, dim=0)
        qkvg_list = []
        for i in range(self.tp):
            kv_idx = (i * self.num_local_q_heads) * cfg.num_key_value_heads // cfg.num_attention_heads
            wq_i = q_chunks[i].transpose(-2, -1)  # [6656, 1024]
            wk_i = k_w[kv_idx * hd : (kv_idx + 1) * hd].transpose(-2, -1)  # [6656, 128]
            wv_i = v_w[kv_idx * hd : (kv_idx + 1) * hd].transpose(-2, -1)  # [6656, 128]
            wg_i = g_chunks[i].transpose(-2, -1)  # [6656, 1024]
            qkvg_list.append(torch.cat([wq_i, wk_i, wv_i, wg_i], dim=-1))
        wqkvg_host = torch.cat(qkvg_list, dim=-1).unsqueeze(0).unsqueeze(0).contiguous()  # [1, 1, 6656, 4*2304]
        self.wqkvg = ttnn.as_tensor(
            wqkvg_host,
            device=mesh_device,
            dtype=attn_dt,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=col_map,
            cache_file_name=_cache_file(tensor_cache_dir, f"l{layer_idx}_wqkvg_{a_tag}"),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # o_proj: row-parallel [4096, 6656] -> [1024, 6656]/chip
        wo_host = layer_weights["self_attn.o_proj.weight"].transpose(-2, -1).unsqueeze(0).unsqueeze(0).contiguous()
        self.wo = ttnn.as_tensor(
            wo_host,
            device=mesh_device,
            dtype=attn_dt,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=row_map,
            cache_file_name=_cache_file(tensor_cache_dir, f"l{layer_idx}_wo_{a_tag}"),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # Fused SwiGLU MLP gate+up: col-parallel [6656, 2*19968] -> [6656, 9984]/chip ([gate(4992), up(4992)])
        wg_mlp_chunks = torch.chunk(layer_weights["mlp.gate_proj.weight"], self.tp, dim=0)
        wu_mlp_chunks = torch.chunk(layer_weights["mlp.up_proj.weight"], self.tp, dim=0)
        mlp13_list = [
            torch.cat([wg_mlp_chunks[i].transpose(-2, -1), wu_mlp_chunks[i].transpose(-2, -1)], dim=-1)
            for i in range(self.tp)
        ]
        wmlp13_host = torch.cat(mlp13_list, dim=-1).unsqueeze(0).unsqueeze(0).contiguous()
        self.wmlp13 = ttnn.as_tensor(
            wmlp13_host,
            device=mesh_device,
            dtype=mlp_dt,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=col_map,
            cache_file_name=_cache_file(tensor_cache_dir, f"l{layer_idx}_wmlp13_{m_tag}"),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.wdown_mlp = ttnn.as_tensor(
            layer_weights["mlp.down_proj.weight"].transpose(-2, -1).unsqueeze(0).unsqueeze(0).contiguous(),
            device=mesh_device,
            dtype=mlp_dt,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=row_map,
            cache_file_name=_cache_file(tensor_cache_dir, f"l{layer_idx}_wdown_mlp_{m_tag}"),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        self.kv_cache: Optional[Tuple[ttnn.Tensor, ttnn.Tensor]] = None
        self.scaled = {}  # matrix name -> scaled-BFP4 weights for decode and verify; see glimmer_tt/scaled

    def _linear(self, x, name: str, program_config, memory_config):
        """x @ self.<name>. Up to one tile row uses the scaled-BFP4 weights if loaded; prefill uses the stock tensor."""
        if name in self.scaled and x.shape[-2] <= 32:
            return stream.matmul(self.mesh_device, x, self.scaled[name], memory_config)
        return ttnn.linear(
            x, getattr(self, name),
            program_config=program_config,
            memory_config=memory_config,
            compute_kernel_config=self.matmul_cfg,
        )

    def init_kv_cache(self, max_seq_len: int, block_size: int = 64, cache_dtype=ttnn.bfloat16, num_blocks_override: Optional[int] = None):
        rep = _replicate(self.mesh_device)
        assert max_seq_len % block_size == 0
        self.block_size = block_size
        self.max_num_blocks = max_seq_len // block_size
        self.num_kv_blocks = num_blocks_override if num_blocks_override is not None else self.max_num_blocks
        self.cache_position_modulo = (self.num_kv_blocks * block_size) if (self.num_kv_blocks < self.max_num_blocks) else None
        zeros = torch.zeros(
            (self.num_kv_blocks, self.num_local_kv_heads, block_size, self.cfg.head_dim),
            dtype=torch.bfloat16,
        )
        k_cache = ttnn.as_tensor(
            zeros,
            device=self.mesh_device,
            dtype=cache_dtype,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=rep,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        v_cache = ttnn.as_tensor(
            zeros,
            device=self.mesh_device,
            dtype=cache_dtype,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=rep,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.kv_cache = (k_cache, v_cache)

    def _attention_prefill(self, normed, cos_4d, sin_4d, fill_kv: bool, page_table=None):
        seq_len = normed.shape[-2]
        qkv_dim = (self.num_local_q_heads + 2 * self.num_local_kv_heads) * self.cfg.head_dim  # 1280
        gate_dim = self.num_local_q_heads * self.cfg.head_dim  # 1024
        xqkvg = ttnn.linear(normed, self.wqkvg, compute_kernel_config=self.matmul_cfg)
        xqkv = ttnn.slice(xqkvg, [0, 0, 0, 0], [1, 1, seq_len, qkv_dim])
        gate_lin = ttnn.slice(xqkvg, [0, 0, 0, qkv_dim], [1, 1, seq_len, qkv_dim + gate_dim])
        xqkvg.deallocate(True)
        gate = ttnn.sigmoid(gate_lin, mode=ttnn.SigmoidMode.Accurate)
        gate_lin.deallocate(True)

        tt_q, tt_k, tt_v = ttnn.experimental.nlp_create_qkv_heads(
            xqkv,
            num_heads=self.num_local_q_heads,
            num_kv_heads=self.num_local_kv_heads,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        xqkv.deallocate(True)

        # Weightless per-head Q/K RMSNorm (NO V norm!)
        tt_q = apply_per_head_rmsnorm(tt_q, self.cfg.rms_norm_eps, self.norm_cfg)
        tt_k = apply_per_head_rmsnorm(tt_k, self.cfg.rms_norm_eps, self.norm_cfg)

        # NEOX RoPE on sliding layers; NoPE on global layers
        if self.is_sliding:
            cos_s = cos_4d[:, :, :seq_len, :]
            sin_s = sin_4d[:, :, :seq_len, :]
            tt_q = apply_rope_neox(tt_q, cos_s, sin_s, token_index=None)
            tt_k = apply_rope_neox(tt_k, cos_s, sin_s, token_index=None)

        if fill_kv and self.kv_cache is not None:
            k_cache, v_cache = self.kv_cache
            ttnn.experimental.paged_fill_cache(k_cache, tt_k, page_table, batch_idx=0)
            ttnn.experimental.paged_fill_cache(v_cache, tt_v, page_table, batch_idx=0)

        q_chunk = min(256, max(32, seq_len))
        k_chunk = min(128, max(32, seq_len))
        sdpa_prog_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(8, 8),
            q_chunk_size=q_chunk,
            k_chunk_size=k_chunk,
            exp_approx_mode=False,
        )
        tt_sdpa = ttnn.transformer.scaled_dot_product_attention(
            tt_q,
            tt_k,
            tt_v,
            is_causal=True,
            scale=self.cfg.attn_scale,
            sliding_window_size=self.sliding_window,
            program_config=sdpa_prog_cfg,
            compute_kernel_config=self.sdpa_cfg,
        )
        tt_q.deallocate(True)
        tt_k.deallocate(True)
        tt_v.deallocate(True)

        # Concat heads: [1, 8, S, 128] -> [1, 1, S, 1024]
        tt_out = ttnn.experimental.nlp_concat_heads(tt_sdpa, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        tt_sdpa.deallocate(True)

        # Apply sigmoid gate before o_proj
        tt_gated = ttnn.mul(tt_out, gate)
        tt_out.deallocate(True)
        gate.deallocate(True)

        tt_proj = ttnn.linear(tt_gated, self.wo, compute_kernel_config=self.matmul_cfg)
        tt_gated.deallocate(True)

        return _all_reduce_tp(tt_proj, num_links=self.num_links, topology=self.topology)

    def _attention_prefill_chunk(
        self, normed, cos_chunk, sin_chunk, start_pos: int, page_table, pt_write,
        win_mask_128_2176=None, owned_write_blocks: Optional[set[int]] = None,
        chunk_start_idx_tt=None,
    ):
        """Chunked prefill attention for a 128-token chunk at aligned start_pos (multiple of 128)."""
        chunk_len = normed.shape[-2]
        assert chunk_len == 128 and (chunk_start_idx_tt is not None or start_pos % 128 == 0)
        if owned_write_blocks is not None and chunk_start_idx_tt is None:
            b0 = start_pos // self.block_size
            assert b0 in owned_write_blocks and (b0 + 1) in owned_write_blocks, (
                f"KV OWNERSHIP VIOLATION at L{self.layer_idx}: writing blocks [{b0}, {b0+1}] "
                f"outside owned_write_blocks={sorted(owned_write_blocks)}"
            )
        qkv_dim = (self.num_local_q_heads + 2 * self.num_local_kv_heads) * self.cfg.head_dim
        gate_dim = self.num_local_q_heads * self.cfg.head_dim
        xqkvg = ttnn.linear(normed, self.wqkvg, compute_kernel_config=self.matmul_cfg)
        xqkv = ttnn.slice(xqkvg, [0, 0, 0, 0], [1, 1, chunk_len, qkv_dim])
        gate_lin = ttnn.slice(xqkvg, [0, 0, 0, qkv_dim], [1, 1, chunk_len, qkv_dim + gate_dim])
        xqkvg.deallocate(True)
        gate = ttnn.sigmoid(gate_lin, mode=ttnn.SigmoidMode.Accurate)
        gate_lin.deallocate(True)

        tt_q, tt_k, tt_v = ttnn.experimental.nlp_create_qkv_heads(
            xqkv,
            num_heads=self.num_local_q_heads,
            num_kv_heads=self.num_local_kv_heads,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        xqkv.deallocate(True)
        tt_q = apply_per_head_rmsnorm(tt_q, self.cfg.rms_norm_eps, self.norm_cfg)
        tt_k = apply_per_head_rmsnorm(tt_k, self.cfg.rms_norm_eps, self.norm_cfg)
        if self.is_sliding:
            tt_q = apply_rope_neox(tt_q, cos_chunk, sin_chunk, token_index=None)
            tt_k = apply_rope_neox(tt_k, cos_chunk, sin_chunk, token_index=None)

        k_cache, v_cache = self.kv_cache
        ttnn.experimental.paged_fill_cache(k_cache, tt_k, pt_write, batch_idx=0)
        ttnn.experimental.paged_fill_cache(v_cache, tt_v, pt_write, batch_idx=0)
        tt_k.deallocate(True)
        tt_v.deallocate(True)

        sdpa_prog_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(8, 8),
            q_chunk_size=128,
            k_chunk_size=128,
            exp_approx_mode=False,
        )
        if chunk_start_idx_tt is not None:
            tt_q_s = ttnn.mul(tt_q, self.cfg.qk_scale_factor)
            tt_sdpa = ttnn.transformer.chunked_scaled_dot_product_attention(
                input_tensor_q=tt_q_s,
                input_tensor_k=k_cache,
                input_tensor_v=v_cache,
                page_table_tensor=page_table,
                chunk_start_idx=None,
                chunk_start_idx_tensor=chunk_start_idx_tt,
                program_config=sdpa_prog_cfg,
                compute_kernel_config=self.sdpa_cfg,
            )
            tt_q_s.deallocate(True)
        elif (not self.is_sliding) or (start_pos + chunk_len <= self.sliding_window):
            # Workaround: chunked_scaled_dot_product_attention nanobind has .noconvert() on scale (rejects Python float);
            # pre-scale tt_q by qk_scale_factor so default scale=1/sqrt(head_dim) gives exact qk_scale_factor/sqrt(head_dim).
            tt_q_s = ttnn.mul(tt_q, self.cfg.qk_scale_factor)
            tt_sdpa = ttnn.transformer.chunked_scaled_dot_product_attention(
                tt_q_s, k_cache, v_cache, page_table, start_pos,
                program_config=sdpa_prog_cfg,
                compute_kernel_config=self.sdpa_cfg,
            )
            tt_q_s.deallocate(True)
        else:
            b_win = (start_pos - self.sliding_window) // self.block_size
            n_win_blocks = (self.sliding_window + chunk_len) // self.block_size  # 34
            win_len = n_win_blocks * self.block_size  # 2176
            if self.num_kv_blocks < self.max_num_blocks:
                # Stage 24: circular sliding KV buffer (exact chronological gather across ring wrap)
                p0 = b_win % self.num_kv_blocks
                if p0 + n_win_blocks <= self.num_kv_blocks:
                    k_blk = ttnn.slice(k_cache, [p0, 0, 0, 0], [p0 + n_win_blocks, self.num_local_kv_heads, self.block_size, self.cfg.head_dim])
                    v_blk = ttnn.slice(v_cache, [p0, 0, 0, 0], [p0 + n_win_blocks, self.num_local_kv_heads, self.block_size, self.cfg.head_dim])
                else:
                    rem_end = (p0 + n_win_blocks) - self.num_kv_blocks
                    ka = ttnn.slice(k_cache, [p0, 0, 0, 0], [self.num_kv_blocks, self.num_local_kv_heads, self.block_size, self.cfg.head_dim])
                    kb = ttnn.slice(k_cache, [0, 0, 0, 0], [rem_end, self.num_local_kv_heads, self.block_size, self.cfg.head_dim])
                    k_blk = ttnn.concat([ka, kb], dim=0)
                    ka.deallocate(True); kb.deallocate(True)
                    va = ttnn.slice(v_cache, [p0, 0, 0, 0], [self.num_kv_blocks, self.num_local_kv_heads, self.block_size, self.cfg.head_dim])
                    vb = ttnn.slice(v_cache, [0, 0, 0, 0], [rem_end, self.num_local_kv_heads, self.block_size, self.cfg.head_dim])
                    v_blk = ttnn.concat([va, vb], dim=0)
                    va.deallocate(True); vb.deallocate(True)
            else:
                k_blk = ttnn.slice(k_cache, [b_win, 0, 0, 0], [b_win + n_win_blocks, self.num_local_kv_heads, self.block_size, self.cfg.head_dim])
                v_blk = ttnn.slice(v_cache, [b_win, 0, 0, 0], [b_win + n_win_blocks, self.num_local_kv_heads, self.block_size, self.cfg.head_dim])
            k_win = ttnn.reshape(k_blk, (1, self.num_local_kv_heads, win_len, self.cfg.head_dim))
            v_win = ttnn.reshape(v_blk, (1, self.num_local_kv_heads, win_len, self.cfg.head_dim))
            tt_sdpa = ttnn.transformer.scaled_dot_product_attention(
                tt_q, k_win, v_win,
                attn_mask=win_mask_128_2176,
                is_causal=False,
                scale=self.cfg.attn_scale,
                program_config=sdpa_prog_cfg,
                compute_kernel_config=self.sdpa_cfg,
            )
            k_win.deallocate(True)
            v_win.deallocate(True)
            k_blk.deallocate(True)
            v_blk.deallocate(True)
        tt_q.deallocate(True)

        tt_out = ttnn.experimental.nlp_concat_heads(tt_sdpa, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        tt_sdpa.deallocate(True)
        tt_gated = ttnn.mul(tt_out, gate)
        tt_out.deallocate(True)
        gate.deallocate(True)
        tt_proj = ttnn.linear(tt_gated, self.wo, compute_kernel_config=self.matmul_cfg)
        tt_gated.deallocate(True)
        return _all_reduce_tp(tt_proj, num_links=self.num_links, topology=self.topology)

    def forward_prefill_chunk(
        self, hidden_states, cos_chunk, sin_chunk, start_pos: int, page_table, pt_write,
        win_mask_128_2176=None, owned_write_blocks: Optional[set[int]] = None,
        chunk_start_idx_tt=None,
    ):
        residual = hidden_states
        normed = exact_rmsnorm(hidden_states, self.input_ln_w, self.cfg.rms_norm_eps, out_dtype=ttnn.bfloat16)
        attn_out = self._attention_prefill_chunk(
            normed, cos_chunk, sin_chunk, start_pos, page_table, pt_write,
            win_mask_128_2176=win_mask_128_2176, owned_write_blocks=owned_write_blocks,
            chunk_start_idx_tt=chunk_start_idx_tt,
        )
        normed.deallocate(True)
        res_dtype = residual.dtype
        attn_normed = exact_rmsnorm(attn_out, self.post_attn_ln_w, self.cfg.post_norm_eps, out_dtype=res_dtype)
        attn_out.deallocate(True)
        hidden_states = ttnn.add(residual, attn_normed)
        residual.deallocate(True)
        attn_normed.deallocate(True)

        residual = hidden_states
        normed = exact_rmsnorm(hidden_states, self.pre_ffn_ln_w, self.cfg.rms_norm_eps, out_dtype=ttnn.bfloat16)
        mlp_out = self._mlp(normed)
        normed.deallocate(True)
        mlp_normed = exact_rmsnorm(mlp_out, self.post_ffn_ln_w, self.cfg.post_norm_eps, out_dtype=res_dtype)
        mlp_out.deallocate(True)
        hidden_states = ttnn.add(residual, mlp_normed)
        residual.deallocate(True)
        mlp_normed.deallocate(True)
        return hidden_states

    def _attention_decode(
        self, normed, cos_2d, sin_2d, pos_idx: int, pos_uint32, cur_pos_tensor, page_table, cos_pos=None, sin_pos=None
    ):
        # normed: [1, 1, 1, 6656] (batch=1)
        qkv_dim = (self.num_local_q_heads + 2 * self.num_local_kv_heads) * self.cfg.head_dim  # 1280
        gate_dim = self.num_local_q_heads * self.cfg.head_dim  # 1024
        xqkvg = self._linear(normed, "wqkvg", self.pc_wqkvg, ttnn.L1_MEMORY_CONFIG)  # [1, 1, 1, 2304] L1
        xqkv = ttnn.slice(xqkvg, [0, 0, 0, 0], [1, 1, 1, qkv_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
        gate_lin = ttnn.slice(xqkvg, [0, 0, 0, qkv_dim], [1, 1, 1, qkv_dim + gate_dim], memory_config=ttnn.L1_MEMORY_CONFIG)
        xqkvg.deallocate(True)
        gate = ttnn.sigmoid(gate_lin, mode=ttnn.SigmoidMode.Accurate, memory_config=ttnn.L1_MEMORY_CONFIG)
        gate_lin.deallocate(True)

        xqkv_l1 = xqkv

        tt_q, tt_k, tt_v = ttnn.experimental.nlp_create_qkv_heads_decode(
            xqkv_l1,
            num_heads=self.num_local_q_heads,
            num_kv_heads=self.num_local_kv_heads,
            memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG,
        )
        xqkv_l1.deallocate(True)

        q_sharded_mem = tt_q.memory_config()
        tt_q = ttnn.to_memory_config(tt_q, ttnn.DRAM_MEMORY_CONFIG)
        tt_k = ttnn.to_memory_config(tt_k, ttnn.DRAM_MEMORY_CONFIG)
        tt_v = ttnn.to_memory_config(tt_v, ttnn.DRAM_MEMORY_CONFIG)

        # Weightless per-head Q/K RMSNorm (NO V norm!)
        tt_q = apply_per_head_rmsnorm(tt_q, self.cfg.rms_norm_eps, self.norm_cfg)
        tt_k = apply_per_head_rmsnorm(tt_k, self.cfg.rms_norm_eps, self.norm_cfg)

        # NEOX RoPE on sliding layers; NoPE on global layers
        if self.is_sliding:
            if cos_pos is not None and sin_pos is not None:
                tt_q = apply_rope_neox(tt_q, cos_pos, sin_pos, token_index=0)
                tt_k = apply_rope_neox(tt_k, cos_pos, sin_pos, token_index=0)
            else:
                cp = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_uint32, cos_2d, layout=ttnn.TILE_LAYOUT))
                sp = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_uint32, sin_2d, layout=ttnn.TILE_LAYOUT))
                tt_q = apply_rope_neox(tt_q, cp, sp, token_index=0)
                tt_k = apply_rope_neox(tt_k, cp, sp, token_index=0)
                cp.deallocate(True)
                sp.deallocate(True)

        # Update paged KV cache at cur_pos_tensor
        k_cache, v_cache = self.kv_cache
        tt_k_sh = ttnn.to_memory_config(tt_k, q_sharded_mem)
        tt_v_sh = ttnn.to_memory_config(tt_v, q_sharded_mem)
        tt_k.deallocate(True)
        tt_v.deallocate(True)
        ttnn.experimental.paged_update_cache(
            k_cache, tt_k_sh, update_idxs_tensor=cur_pos_tensor, page_table=page_table,
            cache_position_modulo=self.cache_position_modulo,
        )
        ttnn.experimental.paged_update_cache(
            v_cache, tt_v_sh, update_idxs_tensor=cur_pos_tensor, page_table=page_table,
            cache_position_modulo=self.cache_position_modulo,
        )
        tt_k_sh.deallocate(True)
        tt_v_sh.deallocate(True)

        # Paged SDPA decode: use 4 cores per KV group (CoreCoord(4, 1) for B=1) to match M=4/8/16 verify split-K
        sdpa_prog_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(4, 1),
            q_chunk_size=32,
            k_chunk_size=64 if self.is_sliding else self.global_decode_k_chunk,
            exp_approx_mode=False,
        )
        tt_sdpa = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            tt_q,
            k_cache,
            v_cache,
            cur_pos_tensor=cur_pos_tensor,
            page_table_tensor=page_table,
            scale=self.cfg.attn_scale,
            sliding_window_size=self.sliding_window,
            cache_position_modulo=self.cache_position_modulo,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            program_config=sdpa_prog_cfg,
            compute_kernel_config=self.sdpa_cfg,
        )
        tt_q.deallocate(True)

        # Concat heads decode: [1, 1, 8, 128] -> [1, 1, 32, 1024]; slice back to batch=1 [1, 1, 1, 1024]
        tt_sdpa_sh = ttnn.to_memory_config(tt_sdpa, q_sharded_mem)
        tt_sdpa.deallocate(True)
        tt_out = ttnn.experimental.nlp_concat_heads_decode(tt_sdpa_sh, num_heads=self.num_local_q_heads)
        tt_sdpa_sh.deallocate(True)
        tt_out = ttnn.to_memory_config(tt_out, ttnn.DRAM_MEMORY_CONFIG)
        if tt_out.shape[-2] != 1:
            tt_out_b1 = ttnn.slice(tt_out, [0, 0, 0, 0], [1, 1, 1, tt_out.shape[-1]])
            if tt_out_b1 is not tt_out:
                tt_out.deallocate(True)
            tt_out = tt_out_b1

        tt_gated = ttnn.mul(tt_out, gate)
        tt_out.deallocate(True)
        gate.deallocate(True)

        tt_proj = self._linear(tt_gated, "wo", self.pc_wo, ttnn.L1_MEMORY_CONFIG)
        tt_gated.deallocate(True)
        return _all_reduce_tp(tt_proj, num_links=self.num_links, topology=self.topology, memory_config=ttnn.L1_MEMORY_CONFIG)

    def _attention_verify(
        self, normed, cos_pos_b, sin_pos_b, cur_pos_b, page_table_b, cur_pos_update_b=None
    ):
        """Multi-row causal verify attention (M=B <= 32, e.g. B=16) using one KV write op for all rows + batched paged SDPA decode."""
        if cur_pos_update_b is None:
            cur_pos_update_b = cur_pos_b
        B = normed.shape[-2]
        qkv_dim = (self.num_local_q_heads + 2 * self.num_local_kv_heads) * self.cfg.head_dim  # 1280
        gate_dim = self.num_local_q_heads * self.cfg.head_dim  # 1024
        xqkvg = self._linear(normed, "wqkvg", self.pc_wqkvg, ttnn.DRAM_MEMORY_CONFIG)  # [1, 1, B, 2304]
        xqkv = ttnn.slice(xqkvg, [0, 0, 0, 0], [1, 1, B, qkv_dim])
        gate_lin = ttnn.slice(xqkvg, [0, 0, 0, qkv_dim], [1, 1, B, qkv_dim + gate_dim])
        xqkvg.deallocate(True)
        gate = ttnn.sigmoid(gate_lin, mode=ttnn.SigmoidMode.Accurate)
        gate_lin.deallocate(True)

        xqkv_l1 = ttnn.to_memory_config(xqkv, ttnn.L1_MEMORY_CONFIG)
        xqkv.deallocate(True)

        tt_q, tt_k, tt_v = ttnn.experimental.nlp_create_qkv_heads_decode(
            xqkv_l1,
            num_heads=self.num_local_q_heads,
            num_kv_heads=self.num_local_kv_heads,
            memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG,
        )
        xqkv_l1.deallocate(True)

        q_sharded_mem = tt_q.memory_config()
        tt_q = ttnn.to_memory_config(tt_q, ttnn.DRAM_MEMORY_CONFIG)
        tt_k = ttnn.to_memory_config(tt_k, ttnn.DRAM_MEMORY_CONFIG)
        tt_v = ttnn.to_memory_config(tt_v, ttnn.DRAM_MEMORY_CONFIG)

        # Weightless per-head Q/K RMSNorm (NO V norm!)
        tt_q = apply_per_head_rmsnorm(tt_q, self.cfg.rms_norm_eps, self.norm_cfg)
        tt_k = apply_per_head_rmsnorm(tt_k, self.cfg.rms_norm_eps, self.norm_cfg)

        # NEOX RoPE on sliding layers; transpose [1, B, H, D] -> [1, H, B, D] so pos b rotates batch row b
        if self.is_sliding:
            tt_q_t = ttnn.transpose(tt_q, 1, 2)
            tt_k_t = ttnn.transpose(tt_k, 1, 2)
            tt_q.deallocate(True)
            tt_k.deallocate(True)
            tt_q_r = apply_rope_neox(tt_q_t, cos_pos_b, sin_pos_b, token_index=None)
            tt_k_r = apply_rope_neox(tt_k_t, cos_pos_b, sin_pos_b, token_index=None)
            tt_q_t.deallocate(True)
            tt_k_t.deallocate(True)
            tt_q = ttnn.transpose(tt_q_r, 1, 2)
            tt_k = tt_k_r
            tt_q_r.deallocate(True)

        k_cache, v_cache = self.kv_cache
        k_order = "head, user" if self.is_sliding else "user, head"
        cache_rows.write(
            self.mesh_device, [Rows(tt_k, k_cache, k_order), Rows(tt_v, v_cache, "user, head")], cur_pos_update_b, page_table_b
        )
        tt_k.deallocate(True)
        tt_v.deallocate(True)

        # Batched paged SDPA decode: match M=1's exact 4 cores per KV group so split-K reduction order is BIT-EXACT
        # across M=1 (4x1=4), M=4 (4x4=16), M=8 (8x4=32), M=16 (8x8=64) at ALL positions (0..32K)!
        _sdpa_grids = {1: (4, 1), 4: (4, 4), 8: (8, 4), 16: (8, 8)}
        gx, gy = _sdpa_grids.get(B, (min(8, B), max(1, (4 * B + 7) // 8)))
        sdpa_prog_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
            q_chunk_size=32,
            k_chunk_size=64 if self.is_sliding else self.global_decode_k_chunk,
            exp_approx_mode=False,
        )
        tt_sdpa = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            tt_q,
            k_cache,
            v_cache,
            cur_pos_tensor=cur_pos_b,
            page_table_tensor=page_table_b,
            scale=self.cfg.attn_scale,
            sliding_window_size=self.sliding_window,
            cache_position_modulo=self.cache_position_modulo,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            program_config=sdpa_prog_cfg,
            compute_kernel_config=self.sdpa_cfg,
        )
        tt_q.deallocate(True)

        # Concat heads: [1, B, 8, 128] -> transpose [1, 8, B, 128] -> nlp_concat_heads [1, 1, B, 1024]
        tt_sdpa_t = ttnn.transpose(tt_sdpa, 1, 2)
        tt_sdpa.deallocate(True)
        tt_out = ttnn.experimental.nlp_concat_heads(tt_sdpa_t, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        tt_sdpa_t.deallocate(True)

        tt_gated = ttnn.mul(tt_out, gate)
        tt_out.deallocate(True)
        gate.deallocate(True)

        tt_proj = self._linear(tt_gated, "wo", self.pc_wo, ttnn.L1_MEMORY_CONFIG)
        tt_gated.deallocate(True)
        return _all_reduce_tp(tt_proj, num_links=self.num_links, topology=self.topology, memory_config=ttnn.L1_MEMORY_CONFIG)

    def forward_verify(self, hidden_states, cos_pos_b, sin_pos_b, cur_pos_b, page_table_b, cur_pos_update_b=None):
        residual = hidden_states
        res_dtype = residual.dtype
        if self.use_sharded_decode_norm:
            normed = sharded_rmsnorm_decode(
                hidden_states, self.input_ln_rm, self.cfg.rms_norm_eps,
                self.sh_norm_mem, self.sh_norm_cfg, self.norm_cfg, out_dtype=ttnn.bfloat16,
            )
        else:
            normed = exact_rmsnorm(hidden_states, self.input_ln_w, self.cfg.rms_norm_eps, out_dtype=ttnn.bfloat16)
        attn_out = self._attention_verify(normed, cos_pos_b, sin_pos_b, cur_pos_b, page_table_b, cur_pos_update_b=cur_pos_update_b)
        normed.deallocate(True)
        if self.use_sharded_decode_norm:
            attn_normed = sharded_rmsnorm_decode(
                attn_out, self.post_attn_ln_rm, self.cfg.post_norm_eps,
                self.sh_norm_mem, self.sh_norm_cfg, self.norm_cfg, out_dtype=res_dtype,
            )
        else:
            attn_normed = exact_rmsnorm(attn_out, self.post_attn_ln_w, self.cfg.post_norm_eps, out_dtype=res_dtype)
        attn_out.deallocate(True)
        hidden_states = ttnn.add(residual, attn_normed)
        residual.deallocate(True)
        attn_normed.deallocate(True)

        residual = hidden_states
        if self.use_sharded_decode_norm:
            normed = sharded_rmsnorm_decode(
                hidden_states, self.pre_ffn_ln_rm, self.cfg.rms_norm_eps,
                self.sh_norm_mem, self.sh_norm_cfg, self.norm_cfg, out_dtype=ttnn.bfloat16,
            )
        else:
            normed = exact_rmsnorm(hidden_states, self.pre_ffn_ln_w, self.cfg.rms_norm_eps, out_dtype=ttnn.bfloat16)
        mlp_out = self._mlp(normed)
        normed.deallocate(True)
        if self.use_sharded_decode_norm:
            mlp_normed = sharded_rmsnorm_decode(
                mlp_out, self.post_ffn_ln_rm, self.cfg.post_norm_eps,
                self.sh_norm_mem, self.sh_norm_cfg, self.norm_cfg, out_dtype=res_dtype,
            )
        else:
            mlp_normed = exact_rmsnorm(mlp_out, self.post_ffn_ln_w, self.cfg.post_norm_eps, out_dtype=res_dtype)
        mlp_out.deallocate(True)
        hidden_states = ttnn.add(residual, mlp_normed)
        residual.deallocate(True)
        mlp_normed.deallocate(True)
        return hidden_states

    def _mlp(self, normed):
        is_dec = normed.shape[-2] <= 32
        mem = ttnn.L1_MEMORY_CONFIG if is_dec else ttnn.DRAM_MEMORY_CONFIG
        gu = self._linear(normed, "wmlp13", self.pc_wmlp13 if is_dec else None, mem)
        s_dim = gu.shape[-2]
        half = gu.shape[-1] // 2
        gate = ttnn.slice(gu, [0, 0, 0, 0], [1, 1, s_dim, half], memory_config=mem)
        up = ttnn.slice(gu, [0, 0, 0, half], [1, 1, s_dim, 2 * half], memory_config=mem)
        gu.deallocate(True)
        gate = ttnn.silu(gate, memory_config=mem)
        hidden = ttnn.mul(gate, up, memory_config=mem)
        gate.deallocate(True)
        up.deallocate(True)
        out = self._linear(hidden, "wdown_mlp", self.pc_wdown if is_dec else None, mem)
        hidden.deallocate(True)
        return _all_reduce_tp(out, num_links=self.num_links, topology=self.topology, memory_config=mem)

    def forward_prefill(self, hidden_states, cos_4d, sin_4d, fill_kv: bool = False, page_table=None):
        residual = hidden_states
        normed = exact_rmsnorm(hidden_states, self.input_ln_w, self.cfg.rms_norm_eps, out_dtype=ttnn.bfloat16)
        attn_out = self._attention_prefill(normed, cos_4d, sin_4d, fill_kv=fill_kv, page_table=page_table)
        normed.deallocate(True)
        # Keep post-norm and residual add in FP32 to avoid Blackhole BF16 ELWADD round-away-from-zero
        res_dtype = residual.dtype
        attn_normed = exact_rmsnorm(attn_out, self.post_attn_ln_w, self.cfg.post_norm_eps, out_dtype=res_dtype)
        attn_out.deallocate(True)
        hidden_states = ttnn.add(residual, attn_normed)
        residual.deallocate(True)
        attn_normed.deallocate(True)

        residual = hidden_states
        normed = exact_rmsnorm(hidden_states, self.pre_ffn_ln_w, self.cfg.rms_norm_eps, out_dtype=ttnn.bfloat16)
        mlp_out = self._mlp(normed)
        normed.deallocate(True)
        mlp_normed = exact_rmsnorm(mlp_out, self.post_ffn_ln_w, self.cfg.post_norm_eps, out_dtype=res_dtype)
        mlp_out.deallocate(True)
        hidden_states = ttnn.add(residual, mlp_normed)
        residual.deallocate(True)
        mlp_normed.deallocate(True)
        return hidden_states

    def forward_decode(
        self, hidden_states, cos_2d, sin_2d, pos_idx: int, pos_uint32, cur_pos_tensor, page_table, cos_pos=None, sin_pos=None
    ):
        residual = hidden_states
        res_dtype = residual.dtype
        if self.use_sharded_decode_norm:
            normed = sharded_rmsnorm_decode(
                hidden_states, self.input_ln_rm, self.cfg.rms_norm_eps,
                self.sh_norm_mem, self.sh_norm_cfg, self.norm_cfg, out_dtype=ttnn.bfloat16,
            )
        else:
            normed = exact_rmsnorm(hidden_states, self.input_ln_w, self.cfg.rms_norm_eps, out_dtype=ttnn.bfloat16)
        attn_out = self._attention_decode(
            normed, cos_2d, sin_2d, pos_idx, pos_uint32, cur_pos_tensor, page_table, cos_pos=cos_pos, sin_pos=sin_pos
        )
        normed.deallocate(True)
        if self.use_sharded_decode_norm:
            attn_normed = sharded_rmsnorm_decode(
                attn_out, self.post_attn_ln_rm, self.cfg.post_norm_eps,
                self.sh_norm_mem, self.sh_norm_cfg, self.norm_cfg, out_dtype=res_dtype,
            )
        else:
            attn_normed = exact_rmsnorm(attn_out, self.post_attn_ln_w, self.cfg.post_norm_eps, out_dtype=res_dtype)
        attn_out.deallocate(True)
        if attn_normed.shape[-2] != residual.shape[-2]:
            residual_use = ttnn.slice(residual, [0, 0, 0, 0], [1, 1, attn_normed.shape[-2], residual.shape[-1]])
            residual.deallocate(True)
            residual = residual_use
        hidden_states = ttnn.add(residual, attn_normed)
        residual.deallocate(True)
        attn_normed.deallocate(True)

        residual = hidden_states
        if self.use_sharded_decode_norm:
            normed = sharded_rmsnorm_decode(
                hidden_states, self.pre_ffn_ln_rm, self.cfg.rms_norm_eps,
                self.sh_norm_mem, self.sh_norm_cfg, self.norm_cfg, out_dtype=ttnn.bfloat16,
            )
        else:
            normed = exact_rmsnorm(hidden_states, self.pre_ffn_ln_w, self.cfg.rms_norm_eps, out_dtype=ttnn.bfloat16)
        mlp_out = self._mlp(normed)
        normed.deallocate(True)
        if self.use_sharded_decode_norm:
            mlp_normed = sharded_rmsnorm_decode(
                mlp_out, self.post_ffn_ln_rm, self.cfg.post_norm_eps,
                self.sh_norm_mem, self.sh_norm_cfg, self.norm_cfg, out_dtype=res_dtype,
            )
        else:
            mlp_normed = exact_rmsnorm(mlp_out, self.post_ffn_ln_w, self.cfg.post_norm_eps, out_dtype=res_dtype)
        mlp_out.deallocate(True)
        hidden_states = ttnn.add(residual, mlp_normed)
        residual.deallocate(True)
        mlp_normed.deallocate(True)
        return hidden_states


class GlimmerModel:
    def __init__(
        self,
        mesh_device,
        cfg: GlimmerConfig,
        loader: ShardWeightLoader,
        max_seq_len: int = 4096,
        weight_dtype=ttnn.bfloat16,
        attn_dtype=None,
        mlp_dtype=None,
        lm_head_dtype=None,
        init_kv: bool = True,
        global_kv_dtype=ttnn.bfloat16,
        use_circular_sliding_kv: bool = True,
        global_decode_k_chunk: int = 512,
        num_links: int = 2,
        topology=ttnn.Topology.Linear,
        use_sharded_decode_norm: bool = True,
        tensor_cache_dir: Optional[str] = None,
        scaled_dir: Optional[str] = None,
    ):
        self.mesh_device = mesh_device
        self.cfg = cfg
        self.max_seq_len = max_seq_len
        self.num_links = num_links
        self.topology = topology
        self.use_sharded_decode_norm = use_sharded_decode_norm
        self._active_traces: set[str] = set()
        self.norm_cfg, self.matmul_cfg, self.sdpa_cfg = make_compute_configs(mesh_device)
        self.sh_norm_mem, self.sh_norm_cfg = make_sharded_rmsnorm_configs(cfg.hidden_size)

        col_map = _col_mapper(mesh_device)
        lm_dt = lm_head_dtype or weight_dtype

        # RoPE caches (only used on sliding layers)
        self.cos_4d, self.sin_4d, self.cos_2d, self.sin_2d = build_rope_caches(
            mesh_device, cfg, max_seq_len
        )

        # Embedding: always BF16 column-parallel [vocab, hidden] -> [vocab, hidden/4] per chip
        emb_w = loader.get_tensor("model.language_model.embed_tokens.weight")
        self.embed_w = ttnn.as_tensor(
            emb_w.unsqueeze(0).unsqueeze(0).contiguous(),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=col_map,
            cache_file_name=_cache_file(tensor_cache_dir, "embed_tokens_bf16"),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        del emb_w

        # Page table for single-user paged KV cache (block_size=64)
        self.block_size = 64
        self.max_num_blocks = max_seq_len // self.block_size
        self.use_circular_sliding_kv = bool(use_circular_sliding_kv and self.max_num_blocks > 36)
        self.num_sliding_blocks = 36 if self.use_circular_sliding_kv else self.max_num_blocks
        pt_host = torch.arange(self.max_num_blocks, dtype=torch.int32).reshape(1, self.max_num_blocks)
        self.page_table = ttnn.from_torch(
            pt_host,
            device=mesh_device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=_replicate(mesh_device),
        )
        if self.use_circular_sliding_kv:
            sl_pt_host = torch.arange(self.num_sliding_blocks, dtype=torch.int32).reshape(1, self.num_sliding_blocks)
            self.sliding_page_table = ttnn.from_torch(
                sl_pt_host,
                device=mesh_device,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=_replicate(mesh_device),
            )
        else:
            self.sliding_page_table = self.page_table

        # 52 decoder layers (streamed one layer at a time to keep host RAM low)
        self.layers: List[GlimmerDecoderLayer] = []
        for i in range(cfg.num_hidden_layers):
            lw = loader.load_layer_dict(i)
            layer = GlimmerDecoderLayer(
                mesh_device=mesh_device,
                cfg=cfg,
                layer_idx=i,
                layer_weights=lw,
                weight_dtype=weight_dtype,
                attn_dtype=attn_dtype,
                mlp_dtype=mlp_dtype,
                num_links=num_links,
                topology=topology,
                use_sharded_decode_norm=use_sharded_decode_norm,
                tensor_cache_dir=tensor_cache_dir,
                global_decode_k_chunk=global_decode_k_chunk,
            )
            del lw
            if scaled_dir:
                layer.scaled = load_scaled_layer(mesh_device, scaled_dir, i)
            if init_kv:
                kv_dt = ttnn.bfloat16 if layer.is_sliding else global_kv_dtype
                n_blk = self.num_sliding_blocks if layer.is_sliding else self.max_num_blocks
                layer.init_kv_cache(max_seq_len, block_size=self.block_size, cache_dtype=kv_dt, num_blocks_override=n_blk)
            self.layers.append(layer)

        # Final norm (+0 offset!)
        final_ln = loader.get_tensor("model.language_model.norm.weight")
        self.final_norm_w = _as_rmsnorm_weight(mesh_device, final_ln, add_unit_offset=False)
        self.final_norm_rm = _as_sharded_rmsnorm_weight(mesh_device, final_ln, add_unit_offset=False)
        del final_ln

        # lm_head: pad vocab 202048 -> 202112 for tile-aligned TP=4 col-parallel
        lm_w = loader.get_tensor("lm_head.weight")  # [202048, 6656]
        pad_v = cfg.padded_vocab_size - cfg.vocab_size
        if pad_v > 0:
            lm_w = torch.cat([lm_w, torch.zeros((pad_v, cfg.hidden_size), dtype=lm_w.dtype)], dim=0)
        lm_w_t = lm_w.transpose(-2, -1).unsqueeze(0).unsqueeze(0).contiguous()  # [1, 1, 6656, 202112]
        del lm_w
        self.lm_head_w = ttnn.as_tensor(
            lm_w_t,
            device=mesh_device,
            dtype=lm_dt,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=col_map,
            cache_file_name=_cache_file(tensor_cache_dir, f"lm_head_{_dtype_tag(lm_dt)}"),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        del lm_w_t

    def _embed_device_tokens(self, toks_tt):
        x = ttnn.embedding(toks_tt, self.embed_w)  # [1, S, H/4] ROW_MAJOR
        x = ttnn.unsqueeze_to_4D(x)  # [1, 1, S, H/4]
        x = ttnn.to_layout(x, ttnn.TILE_LAYOUT)
        x = _all_gather_tp(x, dim=3, num_links=self.num_links, topology=self.topology)  # [1, 1, S, H]
        # Weightless embed_norm (eps=1e-5); keep residual stream in FP32
        x_norm = exact_rmsnorm(x, None, self.cfg.rms_norm_eps, out_dtype=ttnn.float32)
        x.deallocate(True)
        return x_norm

    def _embed(self, token_ids_2d: torch.Tensor):
        # token_ids_2d: [1, S] uint32
        rep = _replicate(self.mesh_device)
        toks = ttnn.from_torch(
            token_ids_2d,
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=rep,
        )
        x_norm = self._embed_device_tokens(toks)
        toks.deallocate(True)
        return x_norm

    def _lm_head_and_softcap(self, hidden_row):
        # hidden_row: [1, 1, R, 6656] (R=1 or 32)
        logits = ttnn.linear(hidden_row, self.lm_head_w, compute_kernel_config=self.matmul_cfg)  # [1, 1, R, 50528] per chip
        hidden_row.deallocate(True)
        # Apply output_multiplier and final_logit_softcapping: cap * tanh((logits * mult) / cap)
        cap = self.cfg.final_logit_softcapping
        scale = self.cfg.output_multiplier / cap
        scaled = ttnn.mul(logits, scale)
        logits.deallocate(True)
        th = ttnn.tanh(scaled, fast_and_approximate_mode=False)
        scaled.deallocate(True)
        capped = ttnn.mul(th, cap)
        th.deallocate(True)
        full = _all_gather_tp(capped, dim=3, num_links=self.num_links, topology=self.topology)  # [1, 1, R, 202112]
        return full

    def has_active_trace(self) -> bool:
        return bool(self._active_traces)

    def assert_no_active_trace(self, op_name: str):
        if self._active_traces:
            raise RuntimeError(
                f"HARD GUARD: '{op_name}' would allocate device buffers while trace(s) "
                f"{sorted(self._active_traces)} are active! Release traces or use a pre-allocated/traced path."
            )

    def prefill(
        self,
        token_ids: List[int],
        fill_kv: bool = True,
        aux_layer_indices: Optional[set[int]] = None,
    ):
        """Prefill a single sequence and return last-position logits [vocab_size] on CPU (float32).

        If aux_layer_indices is given, returns (logits, aux_dict) where aux_dict[idx] is [seq_len, hidden_size] BF16 on CPU.
        """
        self.assert_no_active_trace("GlimmerModel.prefill")
        seq_len = len(token_ids)
        # Pad sequence to multiple of 32 for TILE_LAYOUT SDPA
        padded_len = ((seq_len + 31) // 32) * 32
        padded_ids = token_ids + [0] * (padded_len - seq_len)
        tok_t = torch.tensor([padded_ids], dtype=torch.int64)

        x = self._embed(tok_t)
        aux_out = {} if aux_layer_indices else None
        for idx, layer in enumerate(self.layers):
            x = layer.forward_prefill(x, self.cos_4d, self.sin_4d, fill_kv=fill_kv, page_table=self.page_table)
            if aux_layer_indices and idx in aux_layer_indices:
                h_cpu = ttnn.to_torch(ttnn.get_device_tensors(x)[0])[0, 0, :seq_len, :].to(torch.bfloat16)
                aux_out[idx] = h_cpu

        x_norm = exact_rmsnorm(x, self.final_norm_w, self.cfg.rms_norm_eps)
        x.deallocate(True)

        # Slice the 32-row tile containing seq_len - 1
        last_idx = seq_len - 1
        tile_start = (last_idx // 32) * 32
        row_in_tile = last_idx - tile_start
        if padded_len > 32:
            h_slice = ttnn.slice(x_norm, [0, 0, tile_start, 0], [1, 1, tile_start + 32, self.cfg.hidden_size])
            if h_slice is not x_norm:
                x_norm.deallocate(True)
        else:
            h_slice = x_norm

        logits_tt = self._lm_head_and_softcap(h_slice)
        # Pull shard 0 (all chips have identical all-gathered logits)
        logits_host = ttnn.to_torch(ttnn.get_device_tensors(logits_tt)[0])
        logits_tt.deallocate(True)
        logits_1d = logits_host[0, 0, row_in_tile, : self.cfg.vocab_size].to(torch.float32)
        if aux_out is not None:
            return logits_1d, aux_out
        return logits_1d

    def _get_win_mask_128_2176(self):
        if getattr(self, "_win_mask_128_2176", None) is None:
            q = torch.arange(128).unsqueeze(1)
            k = torch.arange(2176).unsqueeze(0)
            dist = (2048 + q) - k
            valid = (dist >= 0) & (dist <= 2047)
            mask = torch.where(valid, torch.zeros((128, 2176), dtype=torch.bfloat16), torch.full((128, 2176), -1e4, dtype=torch.bfloat16))
            self._win_mask_128_2176 = ttnn.from_torch(
                mask.unsqueeze(0).unsqueeze(0).contiguous(),
                device=self.mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                mesh_mapper=_replicate(self.mesh_device), memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        return self._win_mask_128_2176

    def prefill_chunked(
        self,
        token_ids: List[int],
        start_pos: int = 0,
        aux_layer_indices: Optional[set[int]] = None,
        assert_ownership: bool = True,
    ):
        """Bit-exact chunked prefill (128-token chunks + <=16-token verify_step tail) supporting prefix reuse.

        When start_pos > 0 (must be a multiple of 128), reuses KV blocks [0 .. start_pos//64) and writes
        ONLY into blocks [start_pos//64 .. (len(token_ids)+63)//64). Produces bit-identical logits and KV
        state whether start_pos == 0 or start_pos == L_reuse!
        """
        self.assert_no_active_trace("GlimmerModel.prefill_chunked")
        T = len(token_ids)
        assert 0 <= start_pos < T and start_pos % 128 == 0, f"Invalid start_pos={start_pos} for T={T}"
        rep = _replicate(self.mesh_device)
        owned_write_blocks = set(range(start_pos // 64, (T + 63) // 64)) if assert_ownership else None
        if assert_ownership:
            reused_blocks = set(range(0, start_pos // 64))
            assert reused_blocks.isdisjoint(owned_write_blocks), "Reused and write blocks overlap!"

        aux_chunks: Optional[dict[int, list[torch.Tensor]]] = {i: [] for i in aux_layer_indices} if aux_layer_indices else None
        win_mask = self._get_win_mask_128_2176() if T > self.cfg.sliding_window else None

        pos = start_pos
        last_logits = None

        # 1. Full 128-token chunks
        while pos + 128 <= T:
            chunk_ids = token_ids[pos : pos + 128]
            b0 = pos // 64
            pt_write = ttnn.from_torch(
                torch.tensor([[b0, b0 + 1]], dtype=torch.int32),
                device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
            )
            if self.use_circular_sliding_kv:
                pt_write_sl = ttnn.from_torch(
                    torch.tensor([[b0 % self.num_sliding_blocks, (b0 + 1) % self.num_sliding_blocks]], dtype=torch.int32),
                    device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
                )
            else:
                pt_write_sl = pt_write
            cos_c = ttnn.slice(self.cos_4d, [0, 0, pos, 0], [1, 1, pos + 128, self.cfg.head_dim])
            sin_c = ttnn.slice(self.sin_4d, [0, 0, pos, 0], [1, 1, pos + 128, self.cfg.head_dim])
            x = self._embed(torch.tensor([chunk_ids], dtype=torch.int64))
            for idx, layer in enumerate(self.layers):
                pt_layer = self.sliding_page_table if layer.is_sliding else self.page_table
                pt_w_layer = pt_write_sl if layer.is_sliding else pt_write
                x = layer.forward_prefill_chunk(
                    x, cos_c, sin_c, pos, pt_layer, pt_w_layer,
                    win_mask_128_2176=win_mask, owned_write_blocks=owned_write_blocks,
                )
                if aux_chunks is not None and idx in aux_chunks:
                    aux_chunks[idx].append(ttnn.to_torch(ttnn.get_device_tensors(x)[0])[0, 0, :128, :].to(torch.bfloat16))
            cos_c.deallocate(True)
            sin_c.deallocate(True)
            if pt_write_sl is not pt_write:
                pt_write_sl.deallocate(True)
            pt_write.deallocate(True)

            if pos + 128 == T:
                x_norm = exact_rmsnorm(x, self.final_norm_w, self.cfg.rms_norm_eps)
                x.deallocate(True)
                h_slice = ttnn.slice(x_norm, [0, 0, 96, 0], [1, 1, 128, self.cfg.hidden_size])
                x_norm.deallocate(True)
                lg_tt = self._lm_head_and_softcap(h_slice)
                last_logits = ttnn.to_torch(ttnn.get_device_tensors(lg_tt)[0])[0, 0, 31, : self.cfg.vocab_size].to(torch.float32)
                lg_tt.deallocate(True)
            else:
                x.deallocate(True)
            pos += 128

        # 2. Remaining tail (< 128 tokens) in <=16-token verify_step blocks
        while pos < T:
            B = min(16, T - pos)
            if assert_ownership:
                for off in range(B):
                    blk = (pos + off) // 64
                    assert blk in owned_write_blocks, f"Tail KV write block {blk} not in owned_write_blocks!"
            sub_ids = token_ids[pos : pos + B]
            if aux_chunks is not None:
                lg_b, aux_b = self.verify_step(sub_ids, pos, aux_layer_indices=aux_layer_indices)
                for idx in aux_chunks:
                    aux_chunks[idx].append(aux_b[idx].to(torch.bfloat16))
            else:
                lg_b = self.verify_step(sub_ids, pos)
            if pos + B == T:
                last_logits = lg_b[-1].to(torch.float32)
            pos += B

        if aux_chunks is not None:
            aux_out = {idx: torch.cat(v, dim=0) for idx, v in aux_chunks.items()}
            return last_logits, aux_out
        return last_logits

    def _prefill128_graph(self, tok_tt, pos_u32_tt, pt_write_tt, chunk_start_tt, aux_layer_indices: Tuple[int, ...]):
        """Pure on-device traced 128-token prefill chunk (valid for start_pos + 128 <= 2048)."""
        x = self._embed_device_tokens(tok_tt)  # [1, 1, 128, 6656] FP32
        cos_c = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u32_tt, self.cos_2d, layout=ttnn.TILE_LAYOUT))
        sin_c = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u32_tt, self.sin_2d, layout=ttnn.TILE_LAYOUT))
        aux_set = set(aux_layer_indices)
        aux_out = []
        for idx, layer in enumerate(self.layers):
            x = layer.forward_prefill_chunk(
                x, cos_c, sin_c, 0, self.page_table, pt_write_tt,
                chunk_start_idx_tt=chunk_start_tt,
            )
            if idx in aux_set:
                aux_out.append(ttnn.typecast(x, ttnn.bfloat16))
        cos_c.deallocate(True)
        sin_c.deallocate(True)
        x_norm = exact_rmsnorm(x, self.final_norm_w, self.cfg.rms_norm_eps)
        x.deallocate(True)
        h_slice = ttnn.slice(x_norm, [0, 0, 96, 0], [1, 1, 128, self.cfg.hidden_size])
        x_norm.deallocate(True)
        lg_tt = self._lm_head_and_softcap(h_slice)
        return lg_tt, aux_out

    def allocate_prefill128_trace_buffers(self, aux_layer_indices: Tuple[int, ...] = (0, 12, 24, 36, 48)):
        """Allocate persistent I/O buffers for traced 128-token prefill chunk (BEFORE any trace capture)."""
        self.assert_no_active_trace("GlimmerModel.allocate_prefill128_trace_buffers")
        rep = _replicate(self.mesh_device)
        self._pf128_aux_indices = tuple(aux_layer_indices)
        self._pf128_tok = ttnn.from_torch(
            torch.ones((1, 128), dtype=torch.int64),
            device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
        )
        self._pf128_pos_u32 = ttnn.from_torch(
            torch.arange(128, dtype=torch.int64).unsqueeze(0),
            device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
        )
        self._pf128_pt_write = ttnn.from_torch(
            torch.tensor([[0, 1]], dtype=torch.int32),
            device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
        )
        self._pf128_chunk_start = ttnn.from_torch(
            torch.tensor([0], dtype=torch.int32),
            device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
        )

    def warmup_prefill128_trace(self):
        self.assert_no_active_trace("GlimmerModel.warmup_prefill128_trace")
        lg, aux = self._prefill128_graph(
            self._pf128_tok, self._pf128_pos_u32, self._pf128_pt_write, self._pf128_chunk_start, self._pf128_aux_indices
        )
        ttnn.synchronize_device(self.mesh_device)
        lg.deallocate(True)
        for t in aux:
            t.deallocate(True)

    def capture_prefill128_trace(self):
        tid = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
        succeeded = False
        try:
            self._pf128_out_lg, self._pf128_out_aux = self._prefill128_graph(
                self._pf128_tok, self._pf128_pos_u32, self._pf128_pt_write, self._pf128_chunk_start, self._pf128_aux_indices
            )
            succeeded = True
        finally:
            ttnn.end_trace_capture(self.mesh_device, tid, cq_id=0)
            ttnn.synchronize_device(self.mesh_device)
            if not succeeded:
                try:
                    ttnn.release_trace(self.mesh_device, tid)
                except Exception:
                    pass
        self._pf128_tid = tid
        self._active_traces.add("prefill128")

    def prefill_chunk128_traced(self, chunk_ids: List[int], start_pos: int, return_logits: bool = False, return_aux: bool = True):
        """Execute traced 128-token prefill chunk (start_pos % 128 == 0, start_pos + 128 <= 2048; ZERO allocations!)."""
        assert len(chunk_ids) == 128 and start_pos % 128 == 0 and start_pos + 128 <= self.cfg.sliding_window
        rep = _replicate(self.mesh_device)
        b0 = start_pos // 64
        tok_h = ttnn.from_torch(torch.tensor([chunk_ids], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        pos_h = ttnn.from_torch(torch.arange(start_pos, start_pos + 128, dtype=torch.int64).unsqueeze(0), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        pt_h = ttnn.from_torch(torch.tensor([[b0, b0 + 1]], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        cs_h = ttnn.from_torch(torch.tensor([start_pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        ttnn.copy_host_to_device_tensor(tok_h, self._pf128_tok, cq_id=0)
        ttnn.copy_host_to_device_tensor(pos_h, self._pf128_pos_u32, cq_id=0)
        ttnn.copy_host_to_device_tensor(pt_h, self._pf128_pt_write, cq_id=0)
        ttnn.copy_host_to_device_tensor(cs_h, self._pf128_chunk_start, cq_id=0)
        ttnn.execute_trace(self.mesh_device, self._pf128_tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(self.mesh_device)
        lg = None
        if return_logits:
            lg = ttnn.to_torch(ttnn.get_device_tensors(self._pf128_out_lg)[0])[0, 0, 31, : self.cfg.vocab_size].to(torch.float32)
        aux = None
        if return_aux:
            aux = {
                idx: ttnn.to_torch(ttnn.get_device_tensors(t)[0])[0, 0, :128, :].to(torch.bfloat16)
                for idx, t in zip(self._pf128_aux_indices, self._pf128_out_aux)
            }
        return lg, aux

    def release_prefill128_trace(self):
        if getattr(self, "_pf128_tid", None) is not None:
            ttnn.release_trace(self.mesh_device, self._pf128_tid)
            self._pf128_tid = None
        self._active_traces.discard("prefill128")
        for attr in ("_pf128_tok", "_pf128_pos_u32", "_pf128_pt_write", "_pf128_chunk_start", "_pf128_out_lg"):
            t = getattr(self, attr, None)
            if t is not None:
                t.deallocate(True)
                setattr(self, attr, None)
        for t in getattr(self, "_pf128_out_aux", []) or []:
            t.deallocate(True)
        self._pf128_out_aux = None

    def decode_step(self, token_id: int, pos_idx: int) -> torch.Tensor:
        """Decode a single token at pos_idx and return logits [vocab_size] on CPU (float32)."""
        self.assert_no_active_trace("GlimmerModel.decode_step")
        rep = _replicate(self.mesh_device)
        tok_t = torch.tensor([[token_id]], dtype=torch.int64)
        pos_u32_host = torch.tensor([[pos_idx] + [0] * 31], dtype=torch.int64)
        pos_uint32 = ttnn.from_torch(
            pos_u32_host,
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=rep,
        )
        cur_pos_host = torch.tensor([pos_idx], dtype=torch.int32)
        cur_pos_tensor = ttnn.from_torch(
            cur_pos_host,
            device=self.mesh_device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=rep,
        )

        x = self._embed(tok_t)  # [1, 1, 1 or 32, 6656]
        if x.shape[-2] != 1:
            x_b1 = ttnn.slice(x, [0, 0, 0, 0], [1, 1, 1, self.cfg.hidden_size])
            if x_b1 is not x:
                x.deallocate(True)
            x = x_b1
        cos_pos = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_uint32, self.cos_2d, layout=ttnn.TILE_LAYOUT))
        sin_pos = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_uint32, self.sin_2d, layout=ttnn.TILE_LAYOUT))
        for layer in self.layers:
            pt_layer = self.sliding_page_table if layer.is_sliding else self.page_table
            x = layer.forward_decode(
                x, self.cos_2d, self.sin_2d, pos_idx, pos_uint32, cur_pos_tensor, pt_layer,
                cos_pos=cos_pos, sin_pos=sin_pos,
            )

        cos_pos.deallocate(True)
        sin_pos.deallocate(True)
        pos_uint32.deallocate(True)
        cur_pos_tensor.deallocate(True)

        if self.use_sharded_decode_norm:
            x_norm = sharded_rmsnorm_decode(
                x, self.final_norm_rm, self.cfg.rms_norm_eps,
                self.sh_norm_mem, self.sh_norm_cfg, self.norm_cfg, out_dtype=ttnn.bfloat16,
            )
        else:
            x_norm = exact_rmsnorm(x, self.final_norm_w, self.cfg.rms_norm_eps)
        x.deallocate(True)
        # Only need row 0 (tile [0:32])
        logits_tt = self._lm_head_and_softcap(x_norm)
        logits_host = ttnn.to_torch(ttnn.get_device_tensors(logits_tt)[0])
        logits_tt.deallocate(True)
        return logits_host[0, 0, 0, : self.cfg.vocab_size].to(torch.float32)

    def _verify_positions(self, pos0: int, B: int) -> List[int]:
        """Positions of a B-row verify step, checked against the caches they are written to (page tables are identity)."""
        assert pos0 >= 0, f"verify step at position {pos0}"  # -1 would mean: skip the row
        pos = [pos0 + i for i in range(B)]
        cache_rows.check(pos, self.block_size, self.max_num_blocks)
        if self.use_circular_sliding_kv:
            cache_rows.check([p % (self.num_sliding_blocks * self.block_size) for p in pos], self.block_size, self.num_sliding_blocks)
        return pos

    def verify_step(
        self,
        token_ids: List[int],
        pos0: int,
        aux_layer_indices: Optional[set[int]] = None,
    ):
        """Multi-row causal verify step for B <= 32 tokens (e.g. M=16 for DFlash-2).

        Returns logits [B, vocab_size] on CPU (float32), or (logits, aux_hiddens_dict) if aux_layer_indices is given.
        """
        self.assert_no_active_trace("GlimmerModel.verify_step")
        B = len(token_ids)
        assert 1 <= B <= 32
        rep = _replicate(self.mesh_device)
        tok_t = torch.tensor([token_ids], dtype=torch.int64)
        pos_list = self._verify_positions(pos0, B)
        pos_u32_host = torch.tensor([pos_list + [0] * (32 - B)], dtype=torch.int64)
        pos_u32 = ttnn.from_torch(
            pos_u32_host, device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep
        )
        cur_pos_host = torch.tensor(pos_list, dtype=torch.int32)
        cur_pos_b = ttnn.from_torch(
            cur_pos_host, device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep
        )
        if self.use_circular_sliding_kv:
            sl_mod = self.num_sliding_blocks * self.block_size
            cur_pos_sl_b = ttnn.from_torch(
                torch.tensor([p % sl_mod for p in pos_list], dtype=torch.int32),
                device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
            )
        else:
            cur_pos_sl_b = cur_pos_b
        pt_host = torch.arange(self.max_num_blocks, dtype=torch.int32).reshape(1, self.max_num_blocks).repeat(B, 1)
        page_table_b = ttnn.from_torch(
            pt_host, device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep
        )
        if self.use_circular_sliding_kv:
            sl_pt_b_host = torch.arange(self.num_sliding_blocks, dtype=torch.int32).reshape(1, self.num_sliding_blocks).repeat(B, 1)
            sliding_page_table_b = ttnn.from_torch(
                sl_pt_b_host, device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep
            )
        else:
            sliding_page_table_b = page_table_b

        x = self._embed(tok_t)  # [1, 1, B, 6656] FP32
        cos_full = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u32, self.cos_2d, layout=ttnn.TILE_LAYOUT))
        sin_full = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u32, self.sin_2d, layout=ttnn.TILE_LAYOUT))
        cos_pos_b = ttnn.slice(cos_full, [0, 0, 0, 0], [1, 1, B, self.cfg.head_dim])
        sin_pos_b = ttnn.slice(sin_full, [0, 0, 0, 0], [1, 1, B, self.cfg.head_dim])
        cos_full.deallocate(True)
        sin_full.deallocate(True)
        pos_u32.deallocate(True)

        aux_out = {} if aux_layer_indices else None
        for idx, layer in enumerate(self.layers):
            pt_b_layer = sliding_page_table_b if layer.is_sliding else page_table_b
            cp_upd = cur_pos_sl_b if layer.is_sliding else cur_pos_b
            x = layer.forward_verify(x, cos_pos_b, sin_pos_b, cur_pos_b, pt_b_layer, cur_pos_update_b=cp_upd)
            if aux_layer_indices and idx in aux_layer_indices:
                h_cpu = ttnn.to_torch(ttnn.get_device_tensors(x)[0])[0, 0, :B, :].to(torch.float32)
                aux_out[idx] = h_cpu

        cos_pos_b.deallocate(True)
        sin_pos_b.deallocate(True)
        if cur_pos_sl_b is not cur_pos_b:
            cur_pos_sl_b.deallocate(True)
        cur_pos_b.deallocate(True)
        if sliding_page_table_b is not page_table_b:
            sliding_page_table_b.deallocate(True)
        page_table_b.deallocate(True)

        if self.use_sharded_decode_norm:
            x_norm = sharded_rmsnorm_decode(
                x, self.final_norm_rm, self.cfg.rms_norm_eps,
                self.sh_norm_mem, self.sh_norm_cfg, self.norm_cfg, out_dtype=ttnn.bfloat16,
            )
        else:
            x_norm = exact_rmsnorm(x, self.final_norm_w, self.cfg.rms_norm_eps)
        x.deallocate(True)
        logits_tt = self._lm_head_and_softcap(x_norm)
        logits_host = ttnn.to_torch(ttnn.get_device_tensors(logits_tt)[0])
        logits_tt.deallocate(True)
        logits_out = logits_host[0, 0, :B, : self.cfg.vocab_size].to(torch.float32)
        if aux_out is not None:
            return logits_out, aux_out
        return logits_out

    def _verify_graph_argmax(
        self, tok_tt, pos_u32_tt, cur_pos_tt, pt_tt, B: int, aux_layer_indices: Tuple[int, ...], keep_logits: bool = False,
        pt_sl_tt=None, cur_pos_sl_tt=None,
    ):
        """Pure on-device M=B verify graph (trace-safe) returning (argmax_toks, aux_bf16_list[, logits_valid])."""
        if pt_sl_tt is None:
            pt_sl_tt = pt_tt
        if cur_pos_sl_tt is None:
            cur_pos_sl_tt = cur_pos_tt
        x = self._embed_device_tokens(tok_tt)  # [1, 1, B, 6656] FP32
        cos_full = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u32_tt, self.cos_2d, layout=ttnn.TILE_LAYOUT))
        sin_full = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u32_tt, self.sin_2d, layout=ttnn.TILE_LAYOUT))
        cos_pos_b = ttnn.slice(cos_full, [0, 0, 0, 0], [1, 1, B, self.cfg.head_dim])
        sin_pos_b = ttnn.slice(sin_full, [0, 0, 0, 0], [1, 1, B, self.cfg.head_dim])
        cos_full.deallocate(True)
        sin_full.deallocate(True)

        aux_set = set(aux_layer_indices)
        aux_tensors = []
        for idx, layer in enumerate(self.layers):
            pt_b_layer = pt_sl_tt if layer.is_sliding else pt_tt
            cp_upd = cur_pos_sl_tt if layer.is_sliding else cur_pos_tt
            x = layer.forward_verify(x, cos_pos_b, sin_pos_b, cur_pos_tt, pt_b_layer, cur_pos_update_b=cp_upd)
            if idx in aux_set:
                aux_tensors.append(ttnn.typecast(x, ttnn.bfloat16))

        cos_pos_b.deallocate(True)
        sin_pos_b.deallocate(True)

        if self.use_sharded_decode_norm:
            x_norm = sharded_rmsnorm_decode(
                x, self.final_norm_rm, self.cfg.rms_norm_eps,
                self.sh_norm_mem, self.sh_norm_cfg, self.norm_cfg, out_dtype=ttnn.bfloat16,
            )
        else:
            x_norm = exact_rmsnorm(x, self.final_norm_w, self.cfg.rms_norm_eps, out_dtype=ttnn.bfloat16)
        x.deallocate(True)

        logits_full = self._lm_head_and_softcap(x_norm)  # [1, 1, B, 202112]
        logits_valid = ttnn.slice(logits_full, [0, 0, 0, 0], [1, 1, B, self.cfg.vocab_size])
        if logits_valid is not logits_full:
            logits_full.deallocate(True)
        logits_rm = ttnn.to_layout(logits_valid, ttnn.ROW_MAJOR_LAYOUT)
        if not keep_logits:
            logits_valid.deallocate(True)
        tok_out = ttnn.argmax(logits_rm, dim=-1, keepdim=False, use_multicore=True)
        logits_rm.deallocate(True)
        if keep_logits:
            return tok_out, aux_tensors, logits_valid
        return tok_out, aux_tensors

    def allocate_verify_trace_buffers(
        self, B: int = 16, warmup_pos: int = 800, aux_layer_indices: Tuple[int, ...] = (0, 12, 24, 36, 48), keep_logits: bool = False
    ):
        """Allocate persistent verify trace I/O buffers (must be called BEFORE any trace capture)."""
        self.assert_no_active_trace("GlimmerModel.allocate_verify_trace_buffers")
        rep = _replicate(self.mesh_device)
        self._vtr_B = B
        self._vtr_aux_indices = tuple(aux_layer_indices)
        self._vtr_keep_logits = keep_logits
        self._vtr_tok = ttnn.from_torch(
            torch.ones((1, B), dtype=torch.int64),
            device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
        )
        pos_list = self._verify_positions(warmup_pos, B)
        self._vtr_pos_u32 = ttnn.from_torch(
            torch.tensor([pos_list + [0] * (32 - B)], dtype=torch.int64),
            device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
        )
        self._vtr_cur_pos = ttnn.from_torch(
            torch.tensor(pos_list, dtype=torch.int32),
            device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
        )
        if self.use_circular_sliding_kv:
            sl_mod = self.num_sliding_blocks * self.block_size
            self._vtr_cur_pos_sl = ttnn.from_torch(
                torch.tensor([p % sl_mod for p in pos_list], dtype=torch.int32),
                device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
            )
        else:
            self._vtr_cur_pos_sl = self._vtr_cur_pos
        pt_host = torch.arange(self.max_num_blocks, dtype=torch.int32).reshape(1, self.max_num_blocks).repeat(B, 1)
        self._vtr_pt = ttnn.from_torch(
            pt_host, device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
        )
        if self.use_circular_sliding_kv:
            sl_pt_host = torch.arange(self.num_sliding_blocks, dtype=torch.int32).reshape(1, self.num_sliding_blocks).repeat(B, 1)
            self._vtr_pt_sl = ttnn.from_torch(
                sl_pt_host, device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
            )
        else:
            self._vtr_pt_sl = self._vtr_pt

    def warmup_verify_trace(self):
        """Compile all verify kernels before any trace capture begins."""
        self.assert_no_active_trace("GlimmerModel.warmup_verify_trace")
        res = self._verify_graph_argmax(
            self._vtr_tok, self._vtr_pos_u32, self._vtr_cur_pos, self._vtr_pt,
            self._vtr_B, self._vtr_aux_indices, keep_logits=self._vtr_keep_logits,
            pt_sl_tt=self._vtr_pt_sl, cur_pos_sl_tt=self._vtr_cur_pos_sl,
        )
        ttnn.synchronize_device(self.mesh_device)
        res[0].deallocate(True)
        for t in res[1]:
            t.deallocate(True)
        if self._vtr_keep_logits:
            res[2].deallocate(True)

    def capture_verify_trace(self):
        """Capture M=B verify trace into cq_id=0 with try/finally guard so no exception leaves a trace open."""
        tid = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
        succeeded = False
        try:
            res = self._verify_graph_argmax(
                self._vtr_tok, self._vtr_pos_u32, self._vtr_cur_pos, self._vtr_pt,
                self._vtr_B, self._vtr_aux_indices, keep_logits=self._vtr_keep_logits,
                pt_sl_tt=self._vtr_pt_sl, cur_pos_sl_tt=self._vtr_cur_pos_sl,
            )
            self._vtr_out_tok, self._vtr_out_aux = res[0], res[1]
            self._vtr_out_logits = res[2] if self._vtr_keep_logits else None
            succeeded = True
        finally:
            ttnn.end_trace_capture(self.mesh_device, tid, cq_id=0)
            ttnn.synchronize_device(self.mesh_device)
            if not succeeded:
                try:
                    ttnn.release_trace(self.mesh_device, tid)
                except Exception:
                    pass
        self._vtr_id = tid
        self._active_traces.add("verify")

    def init_verify_trace(self, B: int = 16, warmup_pos: int = 1, aux_layer_indices: Tuple[int, ...] = (0, 12, 24, 36, 48), keep_logits: bool = False):
        """Convenience wrapper: allocate + warmup + capture M=B verify trace."""
        self.allocate_verify_trace_buffers(B=B, warmup_pos=warmup_pos, aux_layer_indices=aux_layer_indices, keep_logits=keep_logits)
        self.warmup_verify_trace()
        self.capture_verify_trace()

    def verify_step_traced(self, token_ids: List[int], pos0: int):
        """Execute captured M=B verify trace; returns (next_tokens: List[int], aux_tt_tensors: List[ttnn.Tensor])."""
        B = self._vtr_B
        assert len(token_ids) == B
        rep = _replicate(self.mesh_device)
        pos_list = self._verify_positions(pos0, B)
        tok_h = ttnn.from_torch(torch.tensor([token_ids], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        pos_h = ttnn.from_torch(torch.tensor([pos_list + [0] * (32 - B)], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        cur_h = ttnn.from_torch(torch.tensor(pos_list, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        ttnn.copy_host_to_device_tensor(tok_h, self._vtr_tok, cq_id=0)
        ttnn.copy_host_to_device_tensor(pos_h, self._vtr_pos_u32, cq_id=0)
        ttnn.copy_host_to_device_tensor(cur_h, self._vtr_cur_pos, cq_id=0)
        if self._vtr_cur_pos_sl is not self._vtr_cur_pos:
            sl_mod = self.num_sliding_blocks * self.block_size
            cur_sl_h = ttnn.from_torch(torch.tensor([p % sl_mod for p in pos_list], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
            ttnn.copy_host_to_device_tensor(cur_sl_h, self._vtr_cur_pos_sl, cq_id=0)
        ttnn.execute_trace(self.mesh_device, self._vtr_id, cq_id=0, blocking=False)
        out_host = ttnn.to_torch(ttnn.get_device_tensors(self._vtr_out_tok)[0])
        next_toks = [int(x) for x in out_host.reshape(-1).tolist()[:B]]
        return next_toks, self._vtr_out_aux

    def verify_step_traced_with_logits(self, token_ids: List[int], pos0: int):
        """Execute captured M=B verify trace (keep_logits=True) and return (logits_cpu [B, V] bf16, aux_tt_tensors)."""
        assert self._vtr_keep_logits and self._vtr_out_logits is not None, "verify trace must be captured with keep_logits=True"
        B = self._vtr_B
        assert len(token_ids) == B
        rep = _replicate(self.mesh_device)
        pos_list = self._verify_positions(pos0, B)
        tok_h = ttnn.from_torch(torch.tensor([token_ids], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        pos_h = ttnn.from_torch(torch.tensor([pos_list + [0] * (32 - B)], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        cur_h = ttnn.from_torch(torch.tensor(pos_list, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        ttnn.copy_host_to_device_tensor(tok_h, self._vtr_tok, cq_id=0)
        ttnn.copy_host_to_device_tensor(pos_h, self._vtr_pos_u32, cq_id=0)
        ttnn.copy_host_to_device_tensor(cur_h, self._vtr_cur_pos, cq_id=0)
        if self._vtr_cur_pos_sl is not self._vtr_cur_pos:
            sl_mod = self.num_sliding_blocks * self.block_size
            cur_sl_h = ttnn.from_torch(torch.tensor([p % sl_mod for p in pos_list], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
            ttnn.copy_host_to_device_tensor(cur_sl_h, self._vtr_cur_pos_sl, cq_id=0)
        ttnn.execute_trace(self.mesh_device, self._vtr_id, cq_id=0, blocking=False)
        logits_host = ttnn.to_torch(ttnn.get_device_tensors(self._vtr_out_logits)[0])[0, 0, :B, : self.cfg.vocab_size]
        return logits_host, self._vtr_out_aux

    def verify_step_traced_kv_only(self, token_ids: List[int], pos0: int):
        """Execute captured M=B verify trace without any D2H logits/token readback (for intermediate prefill tail chunks)."""
        B = self._vtr_B
        assert len(token_ids) == B
        rep = _replicate(self.mesh_device)
        pos_list = self._verify_positions(pos0, B)
        tok_h = ttnn.from_torch(torch.tensor([token_ids], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        pos_h = ttnn.from_torch(torch.tensor([pos_list + [0] * (32 - B)], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        cur_h = ttnn.from_torch(torch.tensor(pos_list, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        ttnn.copy_host_to_device_tensor(tok_h, self._vtr_tok, cq_id=0)
        ttnn.copy_host_to_device_tensor(pos_h, self._vtr_pos_u32, cq_id=0)
        ttnn.copy_host_to_device_tensor(cur_h, self._vtr_cur_pos, cq_id=0)
        if self._vtr_cur_pos_sl is not self._vtr_cur_pos:
            sl_mod = self.num_sliding_blocks * self.block_size
            cur_sl_h = ttnn.from_torch(torch.tensor([p % sl_mod for p in pos_list], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
            ttnn.copy_host_to_device_tensor(cur_sl_h, self._vtr_cur_pos_sl, cq_id=0)
        ttnn.execute_trace(self.mesh_device, self._vtr_id, cq_id=0, blocking=False)
        return self._vtr_out_aux

    def release_verify_trace(self):
        if getattr(self, "_vtr_id", None) is not None:
            ttnn.release_trace(self.mesh_device, self._vtr_id)
            self._vtr_id = None
        self._active_traces.discard("verify")
        pt_sl = getattr(self, "_vtr_pt_sl", None)
        if pt_sl is not None and pt_sl is not getattr(self, "_vtr_pt", None):
            pt_sl.deallocate(True)
        self._vtr_pt_sl = None
        cp_sl = getattr(self, "_vtr_cur_pos_sl", None)
        if cp_sl is not None and cp_sl is not getattr(self, "_vtr_cur_pos", None):
            cp_sl.deallocate(True)
        self._vtr_cur_pos_sl = None
        for attr in ("_vtr_tok", "_vtr_pos_u32", "_vtr_cur_pos", "_vtr_pt", "_vtr_out_tok", "_vtr_out_logits"):
            t = getattr(self, attr, None)
            if t is not None:
                t.deallocate(True)
                setattr(self, attr, None)
        for t in getattr(self, "_vtr_out_aux", []) or []:
            t.deallocate(True)
        self._vtr_out_aux = None
        self.release_multi_verify_traces()

    def allocate_multi_verify_buffers(
        self,
        widths: Tuple[int, ...] = (1, 4, 8, 16),
        warmup_pos: int = 800,
        aux_layer_indices: Tuple[int, ...] = (0, 12, 24, 36, 48),
    ):
        """Allocate persistent I/O buffers for multiple verify widths (must be called BEFORE any trace capture)."""
        self.assert_no_active_trace("GlimmerModel.allocate_multi_verify_buffers")
        assert not self.use_circular_sliding_kv, "these traces have no remapped positions for a circular sliding cache"
        rep = _replicate(self.mesh_device)
        self._vtr_multi = {}
        self._vtr_multi_aux_indices = tuple(aux_layer_indices)
        for B in widths:
            pos_list = self._verify_positions(warmup_pos, B)
            tok = ttnn.from_torch(
                torch.ones((1, B), dtype=torch.int64),
                device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
            )
            pos_u32 = ttnn.from_torch(
                torch.tensor([pos_list + [0] * (32 - B)], dtype=torch.int64),
                device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
            )
            cur_pos = ttnn.from_torch(
                torch.tensor(pos_list, dtype=torch.int32),
                device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
            )
            pt_host = torch.arange(self.max_num_blocks, dtype=torch.int32).reshape(1, self.max_num_blocks).repeat(B, 1)
            pt = ttnn.from_torch(
                pt_host, device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
            )
            self._vtr_multi[B] = {
                "tok": tok, "pos_u32": pos_u32, "cur_pos": cur_pos, "pt": pt,
                "tid": None, "out_tok": None, "out_aux": None,
            }

    def warmup_multi_verify_traces(self):
        """Compile all kernels for every configured verify width before any trace capture."""
        self.assert_no_active_trace("GlimmerModel.warmup_multi_verify_traces")
        for B, slot in self._vtr_multi.items():
            res = self._verify_graph_argmax(
                slot["tok"], slot["pos_u32"], slot["cur_pos"], slot["pt"],
                B, self._vtr_multi_aux_indices, keep_logits=False,
            )
            ttnn.synchronize_device(self.mesh_device)
            res[0].deallocate(True)
            for t in res[1]:
                t.deallocate(True)

    def capture_multi_verify_traces(self):
        """Capture traces for all configured verify widths with try/finally end_trace_capture guards."""
        for B, slot in self._vtr_multi.items():
            tid = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
            succeeded = False
            try:
                out_tok, out_aux = self._verify_graph_argmax(
                    slot["tok"], slot["pos_u32"], slot["cur_pos"], slot["pt"],
                    B, self._vtr_multi_aux_indices, keep_logits=False,
                )
                slot["out_tok"] = out_tok
                slot["out_aux"] = out_aux
                succeeded = True
            finally:
                ttnn.end_trace_capture(self.mesh_device, tid, cq_id=0)
                ttnn.synchronize_device(self.mesh_device)
                if not succeeded:
                    try:
                        ttnn.release_trace(self.mesh_device, tid)
                    except Exception:
                        pass
            slot["tid"] = tid
            self._active_traces.add(f"verify_M{B}")

    def verify_step_traced_width(self, B: int, token_ids: List[int], pos0: int):
        """Execute captured verify trace for width B; returns (next_tokens: List[int], aux_tt_tensors)."""
        assert len(token_ids) == B
        slot = self._vtr_multi[B]
        rep = _replicate(self.mesh_device)
        pos_list = self._verify_positions(pos0, B)
        tok_h = ttnn.from_torch(torch.tensor([token_ids], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        pos_h = ttnn.from_torch(torch.tensor([pos_list + [0] * (32 - B)], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        cur_h = ttnn.from_torch(torch.tensor(pos_list, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        ttnn.copy_host_to_device_tensor(tok_h, slot["tok"], cq_id=0)
        ttnn.copy_host_to_device_tensor(pos_h, slot["pos_u32"], cq_id=0)
        ttnn.copy_host_to_device_tensor(cur_h, slot["cur_pos"], cq_id=0)
        ttnn.execute_trace(self.mesh_device, slot["tid"], cq_id=0, blocking=False)
        out_host = ttnn.to_torch(ttnn.get_device_tensors(slot["out_tok"])[0])
        next_toks = [int(x) for x in out_host.reshape(-1).tolist()[:B]]
        return next_toks, slot["out_aux"]

    def release_multi_verify_traces(self):
        multi = getattr(self, "_vtr_multi", None)
        if not multi:
            return
        for B, slot in list(multi.items()):
            if slot.get("tid") is not None:
                ttnn.release_trace(self.mesh_device, slot["tid"])
                slot["tid"] = None
            self._active_traces.discard(f"verify_M{B}")
            for k in ("tok", "pos_u32", "cur_pos", "pt", "out_tok"):
                t = slot.get(k)
                if t is not None:
                    t.deallocate(True)
                    slot[k] = None
            for t in slot.get("out_aux") or []:
                t.deallocate(True)
            slot["out_aux"] = None
        self._vtr_multi = {}

    def _decode_graph_argmax(self, tok_tt, pos_u32_tt, cur_pos_tt):
        """Pure on-device decode graph (trace-safe) ending with on-device greedy argmax."""
        x = self._embed_device_tokens(tok_tt)
        if x.shape[-2] != 1:
            x_b1 = ttnn.slice(x, [0, 0, 0, 0], [1, 1, 1, self.cfg.hidden_size])
            if x_b1 is not x:
                x.deallocate(True)
            x = x_b1
        cos_pos = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u32_tt, self.cos_2d, layout=ttnn.TILE_LAYOUT))
        sin_pos = ttnn.unsqueeze_to_4D(ttnn.embedding(pos_u32_tt, self.sin_2d, layout=ttnn.TILE_LAYOUT))
        for layer in self.layers:
            pt_layer = self.sliding_page_table if layer.is_sliding else self.page_table
            x = layer.forward_decode(
                x, self.cos_2d, self.sin_2d, 0, pos_u32_tt, cur_pos_tt, pt_layer,
                cos_pos=cos_pos, sin_pos=sin_pos,
            )
        cos_pos.deallocate(True)
        sin_pos.deallocate(True)
        if self.use_sharded_decode_norm:
            x_norm = sharded_rmsnorm_decode(
                x, self.final_norm_rm, self.cfg.rms_norm_eps,
                self.sh_norm_mem, self.sh_norm_cfg, self.norm_cfg, out_dtype=ttnn.bfloat16,
            )
        else:
            x_norm = exact_rmsnorm(x, self.final_norm_w, self.cfg.rms_norm_eps, out_dtype=ttnn.bfloat16)
        x.deallocate(True)
        logits_full = self._lm_head_and_softcap(x_norm)  # [1, 1, 1, 202112]
        logits_valid = ttnn.slice(logits_full, [0, 0, 0, 0], [1, 1, 1, self.cfg.vocab_size])
        if logits_valid is not logits_full:
            logits_full.deallocate(True)
        logits_rm = ttnn.to_layout(logits_valid, ttnn.ROW_MAJOR_LAYOUT)
        logits_valid.deallocate(True)
        tok_out = ttnn.argmax(logits_rm, dim=-1, keepdim=False, use_multicore=True)
        logits_rm.deallocate(True)
        return tok_out

    def init_decode_trace(self, warmup_pos: int = 1, session=None):
        """Allocate persistent trace I/O buffers, warm up, and capture decode trace on cq_id=0.

        With a DeviceSession, the session owns the trace and ends and releases it on any exit, SIGTERM included."""
        self.assert_no_active_trace("GlimmerModel.init_decode_trace")
        rep = _replicate(self.mesh_device)
        self._tr_tok = ttnn.from_torch(
            torch.tensor([[1]], dtype=torch.int64),
            device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
        )
        self._tr_pos_u32 = ttnn.from_torch(
            torch.tensor([[warmup_pos] + [0] * 31], dtype=torch.int64),
            device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
        )
        self._tr_cur_pos = ttnn.from_torch(
            torch.tensor([warmup_pos], dtype=torch.int32),
            device=self.mesh_device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep,
        )
        # Warmup (compile all kernels before trace capture)
        warm_out = self._decode_graph_argmax(self._tr_tok, self._tr_pos_u32, self._tr_cur_pos)
        ttnn.synchronize_device(self.mesh_device)
        warm_out.deallocate(True)

        self._decode_session = session
        if session is not None:
            with session.capture_trace("decode", cq_id=0):
                self._tr_out = self._decode_graph_argmax(self._tr_tok, self._tr_pos_u32, self._tr_cur_pos)
            self._trace_id = session.get_trace_id("decode")
            self._active_traces.add("decode")
            return

        # Capture trace (try/finally guarantees end_trace_capture on any exception)
        tid = ttnn.begin_trace_capture(self.mesh_device, cq_id=0)
        succeeded = False
        try:
            self._tr_out = self._decode_graph_argmax(self._tr_tok, self._tr_pos_u32, self._tr_cur_pos)
            succeeded = True
        finally:
            ttnn.end_trace_capture(self.mesh_device, tid, cq_id=0)
            ttnn.synchronize_device(self.mesh_device)
            if not succeeded:
                try:
                    ttnn.release_trace(self.mesh_device, tid)
                except Exception:
                    pass
        self._trace_id = tid
        self._active_traces.add("decode")

    def decode_step_traced(self, token_id: int, pos_idx: int) -> int:
        """Execute captured decode trace and return greedy next token ID (int)."""
        rep = _replicate(self.mesh_device)
        tok_h = ttnn.from_torch(torch.tensor([[token_id]], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        pos_h = ttnn.from_torch(torch.tensor([[pos_idx] + [0] * 31], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        cur_h = ttnn.from_torch(torch.tensor([pos_idx], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep)
        ttnn.copy_host_to_device_tensor(tok_h, self._tr_tok)
        ttnn.copy_host_to_device_tensor(pos_h, self._tr_pos_u32)
        ttnn.copy_host_to_device_tensor(cur_h, self._tr_cur_pos)
        ttnn.execute_trace(self.mesh_device, self._trace_id, cq_id=0, blocking=False)
        out_host = ttnn.to_torch(ttnn.get_device_tensors(self._tr_out)[0])
        return int(out_host.reshape(-1)[0].item())

    def release_decode_trace(self):
        if getattr(self, "_trace_id", None) is not None:
            if self._decode_session is not None:
                self._decode_session.release_trace("decode")
            else:
                ttnn.release_trace(self.mesh_device, self._trace_id)
            self._trace_id = None
        self._active_traces.discard("decode")

    def generate_greedy(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 256,
        stop_on_eos: bool = True,
        eos_ids: tuple[int, ...] = (200001, 200008),
    ) -> List[int]:
        """Greedy generation with KV cache and stop-at-EOS (200001 <|end_of_text|>, 200008 <|eot|>)."""
        eos_set = set(eos_ids)
        logits = self.prefill(prompt_ids, fill_kv=True)
        next_tok = int(logits.argmax().item())
        generated = [next_tok]
        if stop_on_eos and next_tok in eos_set:
            return generated
        pos = len(prompt_ids)
        for _ in range(max_new_tokens - 1):
            logits = self.decode_step(next_tok, pos)
            next_tok = int(logits.argmax().item())
            generated.append(next_tok)
            if stop_on_eos and next_tok in eos_set:
                break
            pos += 1
        return generated
