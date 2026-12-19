import collections
import numpy as np, pandas as pd
from PIL import Image
from common import GENERIC, norm

ROOT = "data/Dataset"
df = pd.read_csv(f"{ROOT}/Train_Label.csv")
df["key"] = df.Text.map(norm)

# Near-duplicate images (difference hash) must never be held out from their twin
def dhash(name):
    a = np.asarray(Image.open(f"{ROOT}/Train_Set/{name}").convert("L").resize((17, 16)), dtype=int)
    return np.packbits(a[:, 1:] > a[:, :-1]).tobytes()

df["hash"] = df.Images.map(dhash)
is_dup = df.hash.duplicated(keep=False)

rng = np.random.default_rng(42)
count = df.key.value_counts()
df["split"] = "train"

# unseen: every row of a name leaves train
rows = {"unseen_calib": 0, "unseen_report": 0}
for k in rng.permutation(sorted(k for k in count[count <= 3].index if k not in GENERIC)):
    s = min(rows, key=rows.get)
    if rows[s] >= 225:
        break
    df.loc[df.key == k, "split"] = s
    rows[s] += count[k]

# seen: held-out rows whose name still has at least one row in train
pool = df[df.split == "train"].sample(frac=1, random_state=42)
spare = pool[(pool.groupby("key").cumcount() > 0) & ~is_dup.loc[pool.index]].index[:450]
df.loc[spare[::2], "split"] = "seen_calib"
df.loc[spare[1::2], "split"] = "seen_report"

tr = df[df.split == "train"]
assert not set(tr.key) & set(df[df.split.str.startswith("unseen")].key)
assert set(df[df.split.str.startswith("seen")].key) <= set(tr.key)
assert not set(tr.hash) & set(df[df.split != "train"].hash)

df.drop(columns="hash").to_csv("splits.csv", index=False)
# Development lexicon: one spelling per normalised name (train labels only)
df.drop_duplicates("key").Text.sort_values().to_csv("lexicon_dev.txt", index=False, header=False)
print(df.split.value_counts().to_string())
print("lexicon size", df.key.nunique(), "| near-duplicate rows", int(is_dup.sum()))
