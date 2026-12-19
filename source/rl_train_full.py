import os, json, random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers.modeling_outputs import BaseModelOutput

from common import norm, GENERIC
from rl_env import reward

SEED = 42
BASE = "ckpt/trocr_v2"
OUT = Path("ckpt/trocr_rl_lora_full_v1")
LIMIT = 0
K = 4
LR = 1e-5
RANK = 8
ALPHA = 16
MAX_TOKENS = 24

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cuda.matmul.allow_tf32 = True

if OUT.exists():
    if any(OUT.iterdir()):
        raise RuntimeError(f"{OUT} is not empty. Refusing to overwrite.")
    OUT.rmdir()

device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "CUDA is required for this experiment."

class LoRALinear(nn.Module):
    def __init__(self, base, rank=RANK, alpha=ALPHA):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.A = nn.Linear(base.in_features, rank, bias=False).to(
            device=base.weight.device, dtype=base.weight.dtype)
        self.B = nn.Linear(rank, base.out_features, bias=False).to(
            device=base.weight.device, dtype=base.weight.dtype)
        nn.init.kaiming_uniform_(self.A.weight, a=5**0.5)
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.B(self.A(x)) * self.scale


def save_adapter(path):
    adapter = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            adapter[name] = {
                "A": module.A.weight.detach().cpu(),
                "B": module.B.weight.detach().cpu(),
            }
    tmp = path.with_suffix(".tmp")
    torch.save(adapter, tmp)
    os.replace(tmp, path)

print("Loading processor and supervised checkpoint...", flush=True)
processor = TrOCRProcessor.from_pretrained(BASE)
model = VisionEncoderDecoderModel.from_pretrained(
    BASE, torch_dtype=torch.float32
).to(device)
model.config.tie_word_embeddings = False
model.requires_grad_(False)
model.eval()

# Adapt only decoder attention q/v projections.
targets = []
for name, module in list(model.named_modules()):
    if (
        name.startswith("decoder.model.decoder.layers.")
        and (name.endswith(".self_attn.q_proj")
             or name.endswith(".self_attn.v_proj")
             or name.endswith(".encoder_attn.q_proj")
             or name.endswith(".encoder_attn.v_proj"))
        and isinstance(module, nn.Linear)
    ):
        parent_name, child_name = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        setattr(parent, child_name, LoRALinear(module))
        targets.append(name)

if not targets:
    raise RuntimeError("No decoder attention targets found; stopping.")

trainable = [p for p in model.parameters() if p.requires_grad]
print(f"LoRA modules: {len(targets)} | trainable parameters: "
      f"{sum(p.numel() for p in trainable):,}", flush=True)

optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01)

df = pd.read_csv("splits.csv", keep_default_na=False)
train = df[df.split == "train"].sample(frac=1, random_state=SEED)
if LIMIT:
    train = train.head(LIMIT)

lex = {
    norm(line) for line in open("lexicon_dev.txt", encoding="utf-8")
    if line.strip()
} - GENERIC

tok = processor.tokenizer
start_id = model.generation_config.decoder_start_token_id
pad_id = tok.pad_token_id
if start_id is None or pad_id is None:
    raise RuntimeError("Missing decoder start or pad token ID.")

OUT.mkdir(parents=True)
history = []
updates = 0
skipped = 0

for step, row in enumerate(train.itertuples(index=False), 1):
    path = Path("data/Dataset/Train_Set") / row.Images
    key = norm(row.key)

    try:
        with Image.open(path) as im:
            pixels = processor(
                images=im.convert("RGB"), return_tensors="pt"
            ).pixel_values.to(device)

        # Frozen vision encoder: no encoder gradients or activation storage.
        with torch.no_grad():
            enc = model.encoder(pixel_values=pixels, return_dict=True)

            sampled = model.generate(
                encoder_outputs=enc,
                do_sample=True,
                top_k=0,
                temperature=1.0,
                num_return_sequences=K,
                max_new_tokens=MAX_TOKENS,
            )

        predictions = [
            norm(s) for s in processor.batch_decode(
                sampled, skip_special_tokens=True
            )
        ]
        rewards = torch.tensor(
            [reward(p, key, lex) for p in predictions],
            device=device, dtype=torch.float32
        )

        # Leave-one-out baseline: each sample is compared with the other K-1.
        baseline = (rewards.sum() - rewards) / (K - 1)
        advantages = rewards - baseline

        if torch.allclose(advantages, torch.zeros_like(advantages)):
            skipped += 1
            continue

        # Teacher-forced differentiable log-probability of sampled sequences.
        decoder_in = sampled[:, :-1]
        labels = sampled[:, 1:]
        mask = labels.ne(pad_id)

        enc_expanded = BaseModelOutput(
            last_hidden_state=enc.last_hidden_state.expand(K, -1, -1)
        )

        optimizer.zero_grad(set_to_none=True)
        outputs = model(
            encoder_outputs=enc_expanded,
            decoder_input_ids=decoder_in,
            decoder_attention_mask=decoder_in.ne(pad_id),
            return_dict=True,
        )

        token_logp = torch.log_softmax(outputs.logits.float(), dim=-1)
        seq_logp = token_logp.gather(
            -1, labels.unsqueeze(-1)
        ).squeeze(-1)
        seq_logp = (seq_logp * mask).sum(dim=1)

        loss = -(advantages.detach() * seq_logp).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}")

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 0.5)
        optimizer.step()
        updates += 1

        history.append({
            "step": step,
            "loss": float(loss.detach()),
            "mean_reward": float(rewards.mean()),
            "correct_samples": int((rewards == 1.0).sum()),
            "grad_norm": float(grad_norm),
        })

    except Exception as exc:
        print(f"\nSTOP at step {step}: {type(exc).__name__}: {exc}",
              flush=True)
        raise

    if step % 8 == 0 or step == len(train):
        mean_r = np.mean([x["mean_reward"] for x in history]) if history else 0
        print(
            f"step {step}/{len(train)} | updates {updates} | "
            f"skipped {skipped} | mean reward {mean_r:.4f} | "
            f"GPU allocated {torch.cuda.memory_allocated()/1024**3:.2f} GiB",
            flush=True
        )

    if step % 100 == 0:
        save_adapter(OUT / f"adapter_step_{step:04d}.pt")
        print(f"Checkpoint saved at image {step}", flush=True)

# Save adapter weights only; original checkpoint remains untouched.
adapter = {}
for name, module in model.named_modules():
    if isinstance(module, LoRALinear):
        adapter[name] = {
            "A": module.A.weight.detach().cpu(),
            "B": module.B.weight.detach().cpu(),
        }

torch.save(adapter, OUT / "adapter.pt")
with open(OUT / "training.json", "w") as f:
    json.dump({
        "base_checkpoint": BASE,
        "method": "REINFORCE with leave-one-out baseline",
        "train_split_only": True,
        "images_requested": LIMIT,
        "images_processed": len(train),
        "updates": updates,
        "zero_variance_skips": skipped,
        "samples_per_image": K,
        "learning_rate": LR,
        "rank": RANK,
        "alpha": ALPHA,
        "targets": targets,
        "history": history,
    }, f, indent=2)

print(f"\nSMOKE TEST COMPLETE: {OUT}", flush=True)
print(f"Images: {len(train)} | updates: {updates} | skipped: {skipped}")
print(f"Adapter parameters saved: {sum(v['A'].numel()+v['B'].numel() for v in adapter.values()):,}")
