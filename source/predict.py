import argparse, json, os
import pandas as pd
from pipeline import Reader, decide
from common import GENERIC, norm

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True)
ap.add_argument("--lexicon", required=True)
ap.add_argument("--out", default="preds.csv")
ap.add_argument("--ckpt", default=os.environ.get("CKPT", "ckpt/trocr_v2"))
ap.add_argument("--gate", default="gate.json")
a = ap.parse_args()

if a.lexicon.endswith(".csv"):
    lines = pd.read_csv(a.lexicon, header=None, keep_default_na=False).iloc[:, 0].astype(str).tolist()
else:
    lines = open(a.lexicon, encoding="utf-8").read().splitlines()
R = Reader(a.ckpt, lines)
meds = set(R.lex) - GENERIC
g = json.load(open(a.gate))
files = sorted(f for f in os.listdir(a.images) if f.lower().endswith((".jpg", ".jpeg", ".png")))
out = []
for i, f in enumerate(files):
    p = decide(R.read(os.path.join(a.images, f)), meds, g["margin"], g["floor"])
    out.append((f, R.surf.get(p, p)))
    if i % 50 == 0: print(i, len(files), flush=True)
pd.DataFrame(out, columns=["filename", "prediction"]).to_csv(a.out, index=False)
