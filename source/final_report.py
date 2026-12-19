import json
import time
import hashlib
from pathlib import Path

import pandas as pd
import torch

from rapidfuzz.distance import Levenshtein

from pipeline import Reader
from hybrid_adapter import attach_adapter
from common import norm, GENERIC

BASE = "ckpt/trocr_v2"
ADAPTER = Path("ckpt/trocr_hybrid_v1/adapter.pt")

OUT = Path("final_submission_v1")

if OUT.exists():
    raise RuntimeError(
        "final_submission_v1 already exists. "
        "Preserving existing evaluation."
    )

OUT.mkdir()

with open("ensemble_search.json") as f:
    search = json.load(f)

configs = {
    "risk_constrained": search["unseen_safe"]["config"],
    "maximum_accuracy": search["accuracy"]["config"]
}

with open(OUT / "frozen_config.json", "w") as f:
    json.dump(configs, f, indent=2)

print("="*75)
print("FINAL INDEPENDENT REPORT EVALUATION")
print("="*75)

print("\nFrozen configurations:")
print(json.dumps(configs, indent=2))

df = pd.read_csv(
    "splits.csv",
    keep_default_na=False
)

report = df[
    df["split"].isin([
        "seen_report",
        "unseen_report"
    ])
].reset_index(drop=True)

assert len(report) == 450
assert report.Images.is_unique

train_names = set(
    df[df.split == "train"].key
)

unseen_names = set(
    report[report.split == "unseen_report"].key
)

assert not train_names.intersection(unseen_names)

with open("lexicon_dev.txt", encoding="utf-8") as f:
    lines = f.read().splitlines()

lex = {
    norm(x) for x in lines if x.strip()
} - GENERIC

print("\nTotal report images:", len(report))

print(
    "Unseen names found in development lexicon:",
    len(unseen_names & lex),
    "/",
    len(unseen_names)
)

print("\nLoading supervised model...", flush=True)

base_reader = Reader(BASE, lines)

print("Loading hybrid model...", flush=True)

hybrid_reader = Reader(BASE, lines)

modules = attach_adapter(
    hybrid_reader.model,
    ADAPTER
)

hybrid_reader.model.eval()

print("Attached LoRA modules:", modules)

def select_candidate(b, h, cfg):

    bc = dict(b["cands"])
    hc = dict(h["cands"])

    names = sorted(set(bc) | set(hc))

    alpha = cfg["base_weight"]

    ranked = []

    for name in names:

        sb = bc.get(name)
        sh = hc.get(name)

        if sb is None:
            sb = min(bc.values()) - 2

        if sh is None:
            sh = min(hc.values()) - 2

        if cfg["normalize_by_char_length"]:

            length = max(len(name), 1)

            sb /= length
            sh /= length

        sim_b = Levenshtein.normalized_similarity(
            b["raw"], name
        )

        sim_h = Levenshtein.normalized_similarity(
            h["raw"], name
        )

        sim = (
            alpha*sim_b
            + (1-alpha)*sim_h
        )

        agreement = int(
            b["raw"] == h["raw"] == name
        )

        both = int(
            name in bc and name in hc
        )

        score = (
            alpha*sb
            + (1-alpha)*sh
            + cfg["similarity_weight"]*sim
            + cfg["agreement_bonus"]*agreement
            + cfg["both_lists_bonus"]*both
        )

        ranked.append((score, name, sim))

    ranked.sort(reverse=True)

    gap = ranked[0][0] - ranked[1][0]

    similarity = ranked[0][2]

    accepted = (
        gap >= cfg["margin"]
        and similarity >= cfg["minimum_similarity"]
    )

    prediction = (
        ranked[0][1]
        if accepted else "UNKNOWN"
    )

    return prediction, gap, similarity

def calculate(rows, field):

    n = len(rows)

    exact = sum(
        r[field] == r["key"]
        for r in rows
    )

    critical = sum(
        r[field] != r["key"]
        and r[field] in lex
        for r in rows
    )

    answered = sum(
        r[field] not in ("UNKNOWN", "unknown", "")
        for r in rows
    )

    med = sum(
        r[field] in lex
        for r in rows
    )

    correct_med = sum(
        r[field] in lex
        and r[field] == r["key"]
        for r in rows
    )

    def pct(k, total):
        return round(100*k/total, 2) if total else None

    return {
        "n": n,
        "accuracy": pct(exact, n),
        "critical_rate": pct(critical, n),
        "coverage": pct(answered, n),
        "answered_accuracy": pct(exact, answered),
        "medicine_precision": pct(correct_med, med),
        "correct_count": exact,
        "critical_count": critical,
        "rejected_count": n-answered
    }

# Confirm that frozen decision logic reproduces calibration results.
with open("scores_calib.json") as f:
    cached_base = json.load(f)

with open("scores_hybrid_calib.json") as f:
    cached_hybrid = {
        r["filename"]: r for r in json.load(f)
    }

expected = {
    "risk_constrained": {
        "seen_calib": (158, 0, 163),
        "unseen_calib": (113, 6, 120)
    },
    "maximum_accuracy": {
        "seen_calib": (214, 4, 225),
        "unseen_calib": (177, 47, 225)
    }
}

for mode, cfg in configs.items():

    for split, target in expected[mode].items():

        check = []

        for b in cached_base:

            if b["split"] != split:
                continue

            h = cached_hybrid[b["filename"]]

            p, _, _ = select_candidate(b, h, cfg)

            check.append({
                "key": b["key"],
                "prediction": p
            })

        m = calculate(check, "prediction")

        actual = (
            m["correct_count"],
            m["critical_count"],
            m["n"] - m["rejected_count"]
        )

        assert actual == target, (
            mode, split, actual, target
        )

print("\nCalibration reproduction PASSED.", flush=True)

print("\nStarting untouched report inference...", flush=True)

rows = []
base_cache = []
hybrid_cache = []

started = time.time()

for i, row in enumerate(
    report.itertuples(index=False), 1
):

    path = f"data/Dataset/Train_Set/{row.Images}"

    b = base_reader.read(path)
    h = hybrid_reader.read(path)

    record = {
        "filename": row.Images,
        "key": row.key,
        "split": row.split,
        "supervised": b["raw"],
        "hybrid": h["raw"],
        "nearest": b["cands"][0][0]
    }

    for mode, cfg in configs.items():

        pred, gap, sim = select_candidate(
            b, h, cfg
        )

        record[mode] = pred
        record[mode+"_margin"] = gap
        record[mode+"_similarity"] = sim

    rows.append(record)

    metadata = {
        "filename": row.Images,
        "key": row.key,
        "split": row.split
    }

    base_cache.append({**metadata, **b})
    hybrid_cache.append({**metadata, **h})

    if i % 25 == 0 or i == len(report):

        elapsed = time.time()-started

        eta = elapsed/i*(len(report)-i)/60

        print(
            f"Processed {i}/{len(report)}"
            f" | ETA {eta:.2f} min"
            f" | GPU "
            f"{torch.cuda.max_memory_allocated()/1024**3:.2f} GB",
            flush=True
        )

pd.DataFrame(rows).to_csv(
    OUT / "report_predictions.csv",
    index=False
)

with open(OUT / "supervised_report_scores.json", "w") as f:
    json.dump(base_cache, f)

with open(OUT / "hybrid_report_scores.json", "w") as f:
    json.dump(hybrid_cache, f)

methods = [
    "supervised",
    "hybrid",
    "nearest",
    "risk_constrained",
    "maximum_accuracy"
]

summary = {}

for split in [
    "seen_report",
    "unseen_report",
    "overall_report"
]:

    if split == "overall_report":
        subset = rows
    else:
        subset = [
            r for r in rows if r["split"] == split
        ]

    summary[split] = {}

    print("\n" + "="*95)
    print(split.upper())
    print("="*95)

    print(
        f"{'METHOD':<23}"
        f"{'ACC%':>11}"
        f"{'CRIT%':>11}"
        f"{'COVER%':>11}"
        f"{'ANS_ACC%':>13}"
        f"{'MED_PREC%':>13}"
    )

    for method in methods:

        m = calculate(subset, method)

        summary[split][method] = m

        def fmt(x):
            return f"{x:.2f}" if x is not None else "N/A"

        print(
            f"{method:<23}"
            f"{fmt(m['accuracy']):>11}"
            f"{fmt(m['critical_rate']):>11}"
            f"{fmt(m['coverage']):>11}"
            f"{fmt(m['answered_accuracy']):>13}"
            f"{fmt(m['medicine_precision']):>13}"
        )

with open(OUT / "final_metrics.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nFINAL REPORT COMPLETE")

print(
    "Duration:",
    round((time.time()-started)/60,2),
    "minutes"
)

print("Saved results in:", OUT)
