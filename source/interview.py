import argparse
import json
from common import norm, GENERIC
from pipeline import decide

parser = argparse.ArgumentParser()
parser.add_argument("--margin", type=float)
parser.add_argument("--floor", type=float)
parser.add_argument("--file")
args = parser.parse_args()

rows = json.load(open("scores_calib.json"))
gate = json.load(open("gate.json"))

margin = args.margin if args.margin is not None else gate["margin"]
floor = args.floor if args.floor is not None else gate["floor"]

lex = {
    norm(x) for x in open("lexicon_dev.txt") if x.strip()
} - GENERIC

print(f"\nMargin = {margin} | Floor = {floor}")

def pct(x, n):
    return f"{100*x/n:.2f}%" if n else "N/A"

for group in ["seen", "unseen"]:
    data = [r for r in rows if r["split"].startswith(group)]
    n = len(data)

    print(f"\n========== {group.upper()} ({n}) ==========")

    policies = {
        "RAW": lambda r: r["raw"],
        "NEAREST": lambda r: r["cands"][0][0],
        "GATED": lambda r: decide(r, lex, margin, floor)
    }

    for name, fn in policies.items():
        pairs = [(fn(r), r["key"]) for r in data]

        exact = sum(p == k for p,k in pairs)
        crit = sum(p != k and p in lex for p,k in pairs)
        answered = sum(p != "UNKNOWN" for p,k in pairs)
        meds = sum(p in lex for p,k in pairs)
        correct_meds = sum(p == k and p in lex for p,k in pairs)

        print(f"\n{name}")
        print("Accuracy          ", pct(exact,n))
        print("Critical rate     ", pct(crit,n))
        print("Coverage          ", pct(answered,n))
        print("Answered accuracy ", pct(exact,answered))
        print("Medicine precision", pct(correct_meds,meds))
        print("Critical count    ", crit)
        print("Rejected count    ", n-answered)

if args.file:
    r = next((r for r in rows if r["filename"] == args.file), None)

    if r:
        print("\n========== IMAGE ANALYSIS ==========")
        print("Filename:", r["filename"])
        print("Ground truth:", r["key"])
        print("Raw prediction:", r["raw"])
        print("Final prediction:", decide(r, lex, margin, floor))

        candidates = sorted(r["cands"], key=lambda x: -x[1])

        print("\nTop 5 candidates:")
        for word, score in candidates[:5]:
            print(f"{word:25s} {score:.4f}")

        if len(candidates) >= 2:
            print("Score gap:", candidates[0][1]-candidates[1][1])
    else:
        print("Filename not found")
