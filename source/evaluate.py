"""Exact match, critical and non-critical error rates with 95% Wilson intervals."""
import argparse
import pandas as pd
from common import GENERIC, norm

ap = argparse.ArgumentParser()
ap.add_argument("preds", nargs="+")
ap.add_argument("--lexicon", default="lexicon_dev.txt")
a = ap.parse_args()

lex = {norm(l) for l in open(a.lexicon, encoding="utf-8") if l.strip()}
gold = pd.read_csv("splits.csv")

def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return f"{100*p:5.1f} [{100*max(0, c-h):4.1f},{100*min(1, c+h):5.1f}]"

for path in a.preds:
    m = pd.read_csv(path, keep_default_na=False).merge(gold, left_on="filename", right_on="Images")
    p = m.prediction.map(norm)
    ok = p == m.key
    # critical: wrong AND the output is a medicine in the lexicon
    crit = ~ok & p.isin(lex - GENERIC)
    print(f"\n{path}")
    groups = {"all": m.index == m.index,
              "seen": m.split.str.startswith("seen"),
              "unseen": m.split.str.startswith("unseen"),
              "medicines_only": ~m.key.isin(GENERIC)}
    for g, mask in groups.items():
        n = int(mask.sum())
        if n:
            print(f"  {g:15s} n={n:4d}  exact {wilson(ok[mask].sum(), n)}  "
                  f"critical {wilson(crit[mask].sum(), n)}  "
                  f"non-critical {wilson((~ok & ~crit)[mask].sum(), n)}")
