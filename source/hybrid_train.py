import os
import json
import time
import random
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from rapidfuzz.distance import Levenshtein

from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel
)

from transformers.modeling_outputs import BaseModelOutput
from common import norm, GENERIC

parser = argparse.ArgumentParser()

parser.add_argument("--epochs", type=int, default=1)
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--samples", type=int, default=4)
parser.add_argument("--rl-weight", type=float, default=0.1)
parser.add_argument("--out", default="ckpt/trocr_hybrid_v1")

args = parser.parse_args()

SEED = 42
BASE = "ckpt/trocr_v2"
OUT = Path(args.out)

K = args.samples
LR = args.lr
RANK = 8
ALPHA = 16
MAX_TOKENS = 24

assert K >= 2
assert args.epochs >= 1
assert args.limit >= 0
assert args.rl_weight >= 0
assert torch.cuda.is_available()

if OUT.exists() and any(OUT.iterdir()):
    raise RuntimeError(
        f"{OUT} already contains files. Choose another --out."
    )

OUT.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cuda.matmul.allow_tf32 = True

device = "cuda"

print("=" * 70)
print("HYBRID SUPERVISED + REINFORCE + LoRA")
print("=" * 70)

print("GPU:", torch.cuda.get_device_name(0))
print("Base checkpoint:", BASE)
print("Output:", OUT)
print("Learning rate:", LR)
print("Samples per image:", K)
print("RL weight:", args.rl_weight)

class LoRALinear(nn.Module):

    def __init__(self, base, rank=RANK, alpha=ALPHA):
        super().__init__()

        self.base = base
        self.base.requires_grad_(False)

        self.A = nn.Linear(
            base.in_features,
            rank,
            bias=False
        ).to(
            device=base.weight.device,
            dtype=base.weight.dtype
        )

        self.B = nn.Linear(
            rank,
            base.out_features,
            bias=False
        ).to(
            device=base.weight.device,
            dtype=base.weight.dtype
        )

        nn.init.kaiming_uniform_(
            self.A.weight,
            a=5**0.5
        )

        nn.init.zeros_(self.B.weight)

        self.scale = alpha / rank

    def forward(self, x):
        return (
            self.base(x)
            + self.B(self.A(x)) * self.scale
        )

def shaped_reward(pred, gold, lex):

    pred = norm(pred)

    if pred == gold:
        return 1.0

    if pred in ("", "unknown"):
        return -0.4

    if pred in lex:
        return -3.0

    similarity = Levenshtein.normalized_similarity(
        pred, gold
    )

    return -1.0 + 0.5 * similarity

print("\nLoading pretrained processor and model...", flush=True)

processor = TrOCRProcessor.from_pretrained(BASE)

model = VisionEncoderDecoderModel.from_pretrained(
    BASE,
    dtype=torch.float32
).to(device)

model.requires_grad_(False)
model.eval()

targets = []

for name, module in list(model.named_modules()):

    if (
        name.startswith("decoder.model.decoder.layers.")
        and name.endswith((
            ".self_attn.q_proj",
            ".self_attn.v_proj",
            ".encoder_attn.q_proj",
            ".encoder_attn.v_proj"
        ))
        and isinstance(module, nn.Linear)
    ):

        parent_name, child_name = name.rsplit(".", 1)

        parent = model.get_submodule(parent_name)

        setattr(
            parent,
            child_name,
            LoRALinear(module)
        )

        targets.append(name)

assert len(targets) == 48, (
    f"Expected 48 LoRA modules, got {len(targets)}"
)

model.eval()

trainable = [
    p for p in model.parameters()
    if p.requires_grad
]

parameter_count = sum(
    p.numel() for p in trainable
)

print("LoRA modules:", len(targets))
print("Trainable parameters:", f"{parameter_count:,}")

optimizer = torch.optim.AdamW(
    trainable,
    lr=LR,
    weight_decay=0.01
)

df = pd.read_csv(
    "splits.csv",
    keep_default_na=False
)

train = df[df.split == "train"].copy()

train = train.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

if args.limit:
    train = train.head(args.limit)

assert len(train) > 0

unseen = set(
    df[df.split.str.startswith("unseen")].key
)

assert not set(train.key).intersection(unseen)

with open("lexicon_dev.txt", encoding="utf-8") as f:
    lex = {
        norm(line) for line in f
        if line.strip()
    } - GENERIC

tok = processor.tokenizer

start_id = model.generation_config.decoder_start_token_id
pad_id = tok.pad_token_id
eos_id = tok.eos_token_id

assert start_id is not None
assert pad_id is not None
assert eos_id is not None
assert pad_id != eos_id

config = {
    "base_checkpoint": BASE,
    "method": "Hybrid supervised CE and REINFORCE LOO",
    "training_images": len(train),
    "epochs": args.epochs,
    "learning_rate": LR,
    "rank": RANK,
    "alpha": ALPHA,
    "samples_per_image": K,
    "rl_weight": args.rl_weight,
    "seed": SEED,
    "trainable_parameters": parameter_count,
    "targets": targets,
    "reward": {
        "correct": 1.0,
        "critical": -3.0,
        "unknown": -0.4,
        "other": "-1 + 0.5 * normalized_similarity"
    }
}

with open(OUT / "config.json", "w") as f:
    json.dump(config, f, indent=2)

def save_adapter(path):

    state = {}

    for name, module in model.named_modules():

        if isinstance(module, LoRALinear):

            state[name] = {
                "A": module.A.weight.detach().cpu(),
                "B": module.B.weight.detach().cpu()
            }

    tmp = path.with_suffix(".tmp")

    torch.save(state, tmp)
    os.replace(tmp, path)

def supervised_loss(hidden, text):

    ids = tok(
        str(text),
        add_special_tokens=False
    ).input_ids[:MAX_TOKENS]

    ids = ids + [eos_id]

    decoder_ids = torch.tensor(
        [[start_id] + ids[:-1]],
        device=device
    )

    labels = torch.tensor(
        [ids],
        device=device
    )

    outputs = model(
        encoder_outputs=BaseModelOutput(
            last_hidden_state=hidden
        ),
        decoder_input_ids=decoder_ids,
        use_cache=False,
        return_dict=True
    )

    logits = outputs.logits.float()

    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1)
    )

def policy_loss(hidden, key):

    with torch.no_grad():

        sampled = model.generate(
            encoder_outputs=BaseModelOutput(
                last_hidden_state=hidden
            ),
            do_sample=True,
            top_k=0,
            top_p=1.0,
            temperature=1.0,
            num_beams=1,
            num_return_sequences=K,
            max_new_tokens=MAX_TOKENS,
            forced_bos_token_id=None,
            forced_eos_token_id=None
        )

    predictions = [
        norm(x)
        for x in processor.batch_decode(
            sampled,
            skip_special_tokens=True
        )
    ]

    rewards = torch.tensor(
        [
            shaped_reward(pred, key, lex)
            for pred in predictions
        ],
        device=device,
        dtype=torch.float32
    )

    baseline = (
        rewards.sum() - rewards
    ) / (K - 1)

    advantages = rewards - baseline

    avg_reward = rewards.mean().item()

    informative = not torch.allclose(
        advantages,
        torch.zeros_like(advantages),
        atol=1e-6
    )

    if not informative:

        return (
            torch.zeros((), device=device),
            avg_reward,
            False
        )

    decoder_ids = sampled[:, :-1]

    labels = sampled[:, 1:]

    eos_mask = labels.eq(eos_id)

    ended_before = (
        eos_mask.long().cumsum(dim=1)
        - eos_mask.long()
    ) > 0

    mask = ~ended_before

    expanded = hidden.expand(K, -1, -1)

    outputs = model(
        encoder_outputs=BaseModelOutput(
            last_hidden_state=expanded
        ),
        decoder_input_ids=decoder_ids,
        use_cache=False,
        return_dict=True
    )

    log_probs = F.log_softmax(
        outputs.logits.float(),
        dim=-1
    )

    token_logp = log_probs.gather(
        -1,
        labels.unsqueeze(-1)
    ).squeeze(-1)

    sequence_logp = (
        token_logp * mask
    ).sum(dim=1)

    loss = -(
        advantages.detach() * sequence_logp
    ).mean()

    return loss, avg_reward, True

total_steps = len(train) * args.epochs

print("\nTraining images:", len(train))
print("Total planned updates:", total_steps)
print("Starting hybrid training...\n", flush=True)

history = []

updates = 0
rl_updates = 0
sft_only = 0

started = time.perf_counter()

torch.cuda.reset_peak_memory_stats()

for epoch in range(1, args.epochs + 1):

    epoch_data = train.sample(
        frac=1,
        random_state=SEED + epoch
    )

    print(
        f"\n===== EPOCH {epoch}/{args.epochs} =====",
        flush=True
    )

    for row in epoch_data.itertuples(index=False):

        image_path = (
            Path("data/Dataset/Train_Set")
            / row.Images
        )

        key = norm(row.key)

        try:

            with Image.open(image_path) as image:

                pixels = processor(
                    images=image.convert("RGB"),
                    return_tensors="pt"
                ).pixel_values.to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():

                hidden = model.encoder(
                    pixel_values=pixels,
                    return_dict=True
                ).last_hidden_state

            ce = supervised_loss(
                hidden,
                row.Text
            )

            if not torch.isfinite(ce):
                raise RuntimeError("Non-finite CE loss")

            ce.backward()

            rl, reward, informative = policy_loss(
                hidden,
                key
            )

            if not torch.isfinite(rl):
                raise RuntimeError("Non-finite RL loss")

            if informative and args.rl_weight > 0:

                (args.rl_weight * rl).backward()
                rl_updates += 1

            else:

                sft_only += 1

            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable,
                max_norm=0.5,
                error_if_nonfinite=True
            )

            optimizer.step()

            updates += 1

            ce_value = ce.detach().item()
            rl_value = rl.detach().item()

            history.append({
                "step": updates,
                "epoch": epoch,
                "ce_loss": ce_value,
                "rl_loss": rl_value,
                "combined_loss": (
                    ce_value + args.rl_weight * rl_value
                ),
                "mean_reward": reward,
                "rl_informative": informative,
                "grad_norm": float(grad_norm)
            })

            if updates in (1, 10, 25, 50) or (
                updates % 100 == 0
            ) or updates == total_steps:

                elapsed = time.perf_counter() - started

                seconds_per_image = elapsed / updates

                remaining = (
                    total_steps - updates
                ) * seconds_per_image

                recent = history[-100:]

                ce_avg = np.mean([
                    r["ce_loss"] for r in recent
                ])

                rl_avg = np.mean([
                    r["rl_loss"] for r in recent
                ])

                reward_avg = np.mean([
                    r["mean_reward"] for r in recent
                ])

                gpu = (
                    torch.cuda.max_memory_allocated()
                    / 1024**3
                )

                print(
                    f"Step {updates}/{total_steps}"
                    f" | CE {ce_avg:.4f}"
                    f" | RL {rl_avg:.4f}"
                    f" | Reward {reward_avg:.4f}"
                    f" | RL updates {rl_updates}"
                    f" | SFT only {sft_only}"
                    f" | {seconds_per_image:.3f}s/img"
                    f" | ETA {remaining/60:.1f} min"
                    f" | Peak GPU {gpu:.2f} GB",
                    flush=True
                )

            if updates % 250 == 0:

                save_adapter(
                    OUT / f"adapter_step_{updates:04d}.pt"
                )

                print(
                    f"Checkpoint saved at step {updates}",
                    flush=True
                )

                with open(OUT / "progress.json", "w") as f:

                    json.dump({
                        "updates": updates,
                        "rl_updates": rl_updates,
                        "sft_only": sft_only,
                        "history": history
                    }, f)

        except Exception as exc:

            print(
                f"\nERROR at image {row.Images}: "
                f"{type(exc).__name__}: {exc}",
                flush=True
            )

            if updates > 0:

                save_adapter(
                    OUT / "adapter_interrupted.pt"
                )

            raise

    save_adapter(
        OUT / f"adapter_epoch_{epoch}.pt"
    )

save_adapter(OUT / "adapter.pt")

duration = time.perf_counter() - started

summary = {
    **config,
    "images_processed": updates,
    "updates": updates,
    "rl_updates": rl_updates,
    "sft_only_updates": sft_only,
    "duration_minutes": duration / 60,
    "peak_gpu_gb": (
        torch.cuda.max_memory_allocated()
        / 1024**3
    ),
    "history": history
}

with open(OUT / "training.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 70)
print("HYBRID TRAINING COMPLETE")
print("=" * 70)

print("Total images processed:", updates)
print("Total optimizer updates:", updates)
print("RL informative updates:", rl_updates)
print("Supervised-only updates:", sft_only)

print(
    "RL informative percentage:",
    round(100 * rl_updates / updates, 2)
)

print(
    "Training duration:",
    round(duration / 60, 2),
    "minutes"
)

print(
    "Peak GPU memory:",
    round(summary["peak_gpu_gb"], 2),
    "GB"
)

print("Adapter saved:", OUT / "adapter.pt")
print("Training statistics:", OUT / "training.json")
