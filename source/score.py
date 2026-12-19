import argparse, json, pandas as pd
from pipeline import Reader
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="ckpt/trocr_v2")
ap.add_argument("--halves", nargs="+", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
df = pd.read_csv("splits.csv", keep_default_na=False)
df = df[df.split.isin(a.halves)]
R = Reader(a.ckpt, open("lexicon_dev.txt").read().splitlines())
rows = []
for i, (f, k, s) in enumerate(zip(df.Images, df.key, df.split)):
    rows.append(dict(filename=f, key=k, split=s, **R.read(f"data/Dataset/Train_Set/{f}")))
    if i % 50 == 0: print(i, len(df), flush=True)
json.dump(rows, open(a.out, "w"))
