from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GlimmerConfig:
    vocab_size: int
    padded_vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    post_norm_eps: float
    rope_theta: float
    sliding_window: int
    qk_scale_factor: float
    output_multiplier: float
    final_logit_softcapping: float
    layer_types: tuple[str, ...]

    @property
    def attn_scale(self) -> float:
        return self.qk_scale_factor / math.sqrt(self.head_dim)

    def is_sliding(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "sliding_attention"

    @classmethod
    def from_model_dir(cls, model_dir: str | Path, tp: int = 4) -> "GlimmerConfig":
        cfg_path = Path(model_dir) / "config.json"
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        tc = raw["text_config"]
        vocab_size = int(tc["vocab_size"])
        # Pad vocab to a multiple of (tp * 32) so per-chip vocab shard is tile-aligned
        align = tp * 32
        padded_vocab_size = ((vocab_size + align - 1) // align) * align
        return cls(
            vocab_size=vocab_size,
            padded_vocab_size=padded_vocab_size,
            hidden_size=int(tc["hidden_size"]),
            intermediate_size=int(tc["intermediate_size"]),
            num_hidden_layers=int(tc["num_hidden_layers"]),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc["head_dim"]),
            rms_norm_eps=float(tc["rms_norm_eps"]),
            post_norm_eps=float(tc["post_norm_eps"]),
            rope_theta=float(next(t for t in tc["layer_rope_theta"] if t)),
            sliding_window=int(tc["sliding_window"]),
            qk_scale_factor=float(tc["qk_scale_factor"]),
            output_multiplier=float(tc["output_multiplier"]),
            final_logit_softcapping=float(tc["final_logit_softcapping"]),
            layer_types=tuple(tc["layer_types"]),
        )
