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

print("Loading base checkpoint...", flush=True)
reader = Reader(BASE, open("lexicon_dev.txt", encoding="utf-8").read().splitlines())
model = reader.model
processor = reader.proc

df = pd.read_csv("splits.csv", keep_default_na=False)
df = df[df.split.isin(SPLITS)].reset_index(drop=True)
lex = set(reader.lex) - GENERIC

print("Attaching RL adapter...", flush=True)
print("Adapter modules:", attach_adapter(model, ADAPTER), flush=True)

results = []

for i, row in enumerate(df.itertuples(index=False), 1):
    pixels = reader.pix(f"data/Dataset/Train_Set/{row.Images}")
    key = norm(row.key)

    # Base model: temporarily disable the LoRA contribution.
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.enabled = False

    # Enable flag is implemented below by setting B to zero temporarily.
    # Save the trained B matrices so they can be restored exactly.
    saved = []
    for module in model.modules():
        if isinstance(module, LoRALinear):
            saved.append((module, module.B.weight.detach().clone()))
            module.B.weight.data.zero_()

    base_pred = predict(model, processor, pixels)

    for module, b in saved:
        module.B.weight.data.copy_(b)

    rl_pred = predict(model, processor, pixels)

    results.append({
        "filename": row.Images,
        "split": row.split,
        "key": key,
        "base": base_pred,
        "rl": rl_pred,
        "base_reward": reward(base_pred, key, lex),
        "rl_reward": reward(rl_pred, key, lex),
    })

    if i % 25 == 0:
        print(f"Processed {i}/{len(df)}", flush=True)

def metrics(rows, field):
    n = len(rows)
    exact = sum(r[field] == r["key"] for r in rows)
    critical = sum(
        r[field] != r["key"] and r[field] in lex for r in rows
    )
    unknown = sum(r[field] in ("", "unknown") for r in rows)
    noncritical = n - exact - critical - unknown
    return {
        "n": n,
        "exact": round(100 * exact / n, 2),
        "critical_errors": round(100 * critical / n, 2),
        "unknown": round(100 * unknown / n, 2),
        "noncritical_errors": round(100 * noncritical / n, 2),
        "mean_reward": round(
            sum(r[field + "_reward"] for r in rows) / n, 4
        ),
    }

summary = {}
for split in SPLITS:
    subset = [r for r in results if r["split"] == split]
    summary[split] = {
        "base": metrics(subset, "base"),
        "rl": metrics(subset, "rl"),
    }

summary["overall_calibration"] = {
    "base": metrics(results, "base"),
    "rl": metrics(results, "rl"),
}

with open(OUT, "w") as f:
    json.dump({"summary": summary, "predictions": results}, f, indent=2)

print("\n========== SUPERVISED vs HYBRID RL ==========")
print(json.dumps(summary, indent=2))
print(f"\nSaved detailed predictions: {OUT}", flush=True)
