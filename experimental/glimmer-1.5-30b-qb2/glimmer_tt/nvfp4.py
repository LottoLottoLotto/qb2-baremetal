"""Read an NVFP4 checkpoint (modelopt, W4A16) as if it held plain tensors.

A packed weight [out, in / 2] holds two 4-bit floats per byte, the first one in the low bits. Every 16 values along the
input share an FP8 (E4M3) scale, and the whole tensor one FP32 scale."""

import torch
from safetensors import safe_open

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


class Nvfp4File:
    """Stand-in for a safe_open handle: get_tensor() returns quantized weights decoded to float32."""

    def __init__(self, path):
        self.f = safe_open(path, framework="pt", device="cpu")
        self.names = set(self.f.keys())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.f.__exit__(*exc)

    def get_tensor(self, name):
        t = self.f.get_tensor(name)
        if t.dtype != torch.uint8:
            return t
        scale = self.f.get_tensor(name + "_scale").float() * self.f.get_tensor(name + "_scale_2").float()
        v = E2M1[torch.stack([t & 15, t >> 4], -1).long()].reshape(t.shape[0], -1, 16)
        return (v * scale[:, :, None]).reshape(t.shape[0], -1)


def open_weights(path):
    """safe_open, or the decoding reader if the file holds NVFP4 weights."""
    with safe_open(path, framework="pt", device="cpu") as f:
        quantized = any(k.endswith(".weight_scale_2") for k in f.keys())
    return Nvfp4File(path) if quantized else safe_open(path, framework="pt", device="cpu")
