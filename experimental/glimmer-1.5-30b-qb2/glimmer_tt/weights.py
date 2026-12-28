from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import torch
from safetensors import safe_open


class ShardWeightLoader:
    """Lazy, shard-indexed loader for HF Muse-Glimmer-1.5-30B safetensors.

    Loads only the requested tensors on demand without keeping the entire
    checkpoint resident in host RAM.
    """

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        index_path = self.model_dir / "model.safetensors.index.json"
        with index_path.open("r", encoding="utf-8") as f:
            index = json.load(f)
        self.weight_map: Dict[str, str] = index["weight_map"]
        self._handles: Dict[str, object] = {}

    def _get_handle(self, shard_name: str):
        if shard_name not in self._handles:
            self._handles[shard_name] = safe_open(
                str(self.model_dir / shard_name), framework="pt", device="cpu"
            )
        return self._handles[shard_name]

    def get_tensor(self, key: str) -> torch.Tensor:
        if key not in self.weight_map:
            raise KeyError(f"Weight key not found in index: {key}")
        shard_name = self.weight_map[key]
        return self._get_handle(shard_name).get_tensor(key)

    def load_layer_dict(self, layer_idx: int) -> Dict[str, torch.Tensor]:
        prefix = f"model.language_model.layers.{layer_idx}."
        keys = [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.gate_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ]
        return {k: self.get_tensor(prefix + k) for k in keys}

    def close(self):
        self._handles.clear()
