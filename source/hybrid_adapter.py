import json
from pathlib import Path

import pandas as pd
import torch
from transformers import VisionEncoderDecoderModel

from pipeline import Reader
from common import norm, GENERIC
from rl_env import reward

BASE = "ckpt/trocr_v2"
ADAPTER = Path("ckpt/trocr_hybrid_v1/adapter.pt")
OUT = Path("hybrid_comparison.json")
SPLITS = ["seen_calib", "unseen_calib"]

class LoRALinear(torch.nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.A = torch.nn.Linear(base.in_features, rank, bias=False).to(
            device=base.weight.device, dtype=base.weight.dtype
        )
        self.B = torch.nn.Linear(rank, base.out_features, bias=False).to(
            device=base.weight.device, dtype=base.weight.dtype
        )
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.B(self.A(x)) * self.scale

def attach_adapter(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    attached = 0

    for name, weights in state.items():
        parent_name, child_name = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        base = getattr(parent, child_name)
        layer = LoRALinear(base)
        layer.A.weight.data.copy_(weights["A"])
        layer.B.weight.data.copy_(weights["B"])
        setattr(parent, child_name, layer)
        attached += 1

    assert attached == 48, f"Expected 48 adapter modules, got {attached}"
    model.eval()
    return attached

def predict(model, processor, pixels):
    with torch.inference_mode():
        ids = model.generate(pixels, max_new_tokens=24)
    return norm(processor.batch_decode(ids, skip_special_tokens=True)[0])

