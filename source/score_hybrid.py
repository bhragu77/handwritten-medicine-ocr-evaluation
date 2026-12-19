import json
import os
import time
import torch
import pandas as pd

from pathlib import Path

from pipeline import Reader
from hybrid_adapter import attach_adapter

BASE = "ckpt/trocr_v2"

ADAPTER = Path(
    "ckpt/trocr_hybrid_v1/adapter.pt"
)

OUT = Path("scores_hybrid_calib.json")

df = pd.read_csv(
    "splits.csv",
    keep_default_na=False
)

df = df[
    df.split.isin([
        "seen_calib",
        "unseen_calib"
    ])
].reset_index(drop=True)

assert len(df) == 450

with open("lexicon_dev.txt") as f:
    lexicon = f.read().splitlines()

print("Loading supervised checkpoint...", flush=True)

reader = Reader(BASE, lexicon)

print("Attaching hybrid adapter...", flush=True)

count = attach_adapter(
    reader.model,
    ADAPTER
)

print("Attached modules:", count, flush=True)

reader.model.eval()

with open("hybrid_comparison.json") as f:

    previous = {
        r["filename"]: r["rl"]
        for r in json.load(f)["predictions"]
    }

rows = []
mismatches = 0

start = time.time()

for i, row in enumerate(
    df.itertuples(index=False), 1
):

    path = f"data/Dataset/Train_Set/{row.Images}"

    result = reader.read(path)

    if result["raw"] != previous[row.Images]:
        mismatches += 1

    rows.append({
        "filename": row.Images,
        "key": row.key,
        "split": row.split,
        **result
    })

    if i % 25 == 0 or i == len(df):

        elapsed = time.time() - start

        eta = elapsed/i*(len(df)-i)/60

        print(
            f"Processed {i}/{len(df)}"
            f" | ETA {eta:.2f} min"
            f" | Raw mismatches {mismatches}"
            f" | GPU "
            f"{torch.cuda.max_memory_allocated()/1024**3:.2f} GB",
            flush=True
        )

tmp = OUT.with_suffix(".tmp")

with tmp.open("w") as f:
    json.dump(rows, f)

os.replace(tmp, OUT)

print("\nHYBRID CANDIDATE SCORING COMPLETE")
print("Rows:", len(rows))
print("Raw prediction mismatches:", mismatches)
print("Saved:", OUT)

print(
    "Duration:",
    round((time.time()-start)/60,2),
    "minutes"
)
