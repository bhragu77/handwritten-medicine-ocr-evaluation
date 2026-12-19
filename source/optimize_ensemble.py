import json
import itertools
import numpy as np

from rapidfuzz.distance import Levenshtein
from common import norm, GENERIC

print("="*75)
print("MEDICINE OCR - ENSEMBLE OPTIMIZATION")
print("="*75)

with open("scores_calib.json") as f:
    base = json.load(f)

with open("scores_hybrid_calib.json") as f:
    hybrid = json.load(f)

with open("lexicon_dev.txt") as f:
    lex = {
        norm(x) for x in f if x.strip()
    } - GENERIC

B = {r["filename"]: r for r in base}
H = {r["filename"]: r for r in hybrid}

assert B.keys() == H.keys()
assert len(B) == len(base) == len(hybrid) == 450

records = []

for filename, b in B.items():

    h = H[filename]

    assert b["key"] == h["key"]
    assert b["split"] == h["split"]

    bc = dict(b["cands"])
    hc = dict(h["cands"])

    candidates = sorted(set(bc) | set(hc))

    rows = []

    for name in candidates:

        sim_b = Levenshtein.normalized_similarity(
            b["raw"], name
        )

        sim_h = Levenshtein.normalized_similarity(
            h["raw"], name
        )

        sb = bc.get(name)
        sh = hc.get(name)

        # Missing scores receive a conservative penalty.
        # These are ranking heuristics, not probabilities.
        if sb is None:
            sb = min(bc.values()) - 2

        if sh is None:
            sh = min(hc.values()) - 2

        length = max(len(name), 1)

        rows.append({
            "name": name,
            "base": sb,
            "hybrid": sh,
            "base_norm": sb / length,
            "hybrid_norm": sh / length,
            "sim_base": sim_b,
            "sim_hybrid": sim_h,
            "agreement": int(
                b["raw"] == h["raw"] == name
            ),
            "both": int(
                name in bc and name in hc
            )
        })

    records.append({
        "filename": filename,
        "key": b["key"],
        "split": b["split"],
        "features": rows
    })

seen = np.array([
    r["split"] == "seen_calib"
    for r in records
])

unseen = np.array([
    r["split"] == "unseen_calib"
    for r in records
])

assert seen.sum() == 225
assert unseen.sum() == 225

gold = np.array([r["key"] for r in records])

print("\nImages:", len(records))
print("Seen:", seen.sum())
print("Unseen:", unseen.sum())

for label, mask in [
    ("Seen", seen),
    ("Unseen", unseen)
]:

    subset = [
        r for r, m in zip(records, mask)
        if m
    ]

    hits = sum(
        any(
            c["name"] == r["key"]
            for c in r["features"]
        )
        for r in subset
    )

    print(
        label,
        "combined shortlist recall:",
        round(100*hits/len(subset),2),
        "%"
    )

def metrics(correct, critical, accept, med, mask):

    n = int(mask.sum())

    ex = int((correct & accept & mask).sum())

    cr = int((critical & accept & mask).sum())

    cov = int((accept & mask).sum())

    med_count = int((med & accept & mask).sum())

    med_correct = int(
        (correct & med & accept & mask).sum()
    )

    return {
        "accuracy": 100*ex/n,
        "critical": 100*cr/n,
        "coverage": 100*cov/n,
        "precision": (
            100*med_correct/med_count
            if med_count else None
        ),
        "correct_count": ex,
        "critical_count": cr,
        "answered": cov
    }

def show(title, result):

    print("\n" + "="*75)
    print(title)
    print("="*75)

    if result is None:
        print("No qualifying configuration")
        return

    print("\nConfiguration:")
    print(json.dumps(result["config"], indent=2))

    for split in ["seen", "unseen"]:

        m = result[split]

        print("\n", split.upper())

        for k, v in m.items():
            if isinstance(v, float):
                print(f"{k:<22} {v:.2f}")
            else:
                print(f"{k:<22} {v}")

best = {
    "unseen_safe": None,
    "balanced_safe": None,
    "coverage_safe": None,
    "accuracy": None
}

best_keys = {}

def update(name, key, result):

    if name not in best_keys or key > best_keys[name]:

        best_keys[name] = key
        best[name] = result

models = [0.0, 0.25, 0.5, 0.75, 1.0]

similarity_weights = [0, 1, 3, 6, 12]

agreement_weights = [0, 1, 3]

length_options = [False, True]

both_weights = [0, 1]

margins = [0, 0.1, 0.25, 0.5, 1, 2, 3, 4, 6, 8, 10]

similarity_floors = [
    0, 0.5, 0.6, 0.7, 0.75,
    0.8, 0.85, 0.9, 0.95, 1
]

tested = 0

print("\nStarting ensemble search...", flush=True)

for alpha, beta, gamma, normalized, bonus in itertools.product(
    models,
    similarity_weights,
    agreement_weights,
    length_options,
    both_weights
):

    predictions = []
    gaps = []
    similarities = []

    for r in records:

        ranked = []

        for c in r["features"]:

            if normalized:
                sb = c["base_norm"]
                sh = c["hybrid_norm"]
            else:
                sb = c["base"]
                sh = c["hybrid"]

            sim = (
                alpha*c["sim_base"]
                + (1-alpha)*c["sim_hybrid"]
            )

            score = (
                alpha*sb
                + (1-alpha)*sh
                + beta*sim
                + gamma*c["agreement"]
                + bonus*c["both"]
            )

            ranked.append(
                (score, c["name"], sim)
            )

        ranked.sort(reverse=True)

        predictions.append(ranked[0][1])

        gaps.append(
            ranked[0][0] - ranked[1][0]
        )

        similarities.append(ranked[0][2])

    predictions = np.array(predictions)
    gaps = np.array(gaps)
    similarities = np.array(similarities)

    correct = predictions == gold

    med = np.array([
        x in lex for x in predictions
    ])

    critical = (~correct) & med

    for margin, sim_floor in itertools.product(
        margins,
        similarity_floors
    ):

        accept = (
            (gaps >= margin)
            & (similarities >= sim_floor)
        )

        s = metrics(
            correct, critical, accept, med, seen
        )

        u = metrics(
            correct, critical, accept, med, unseen
        )

        config = {
            "base_weight": alpha,
            "hybrid_weight": 1-alpha,
            "similarity_weight": beta,
            "agreement_bonus": gamma,
            "normalize_by_char_length": normalized,
            "both_lists_bonus": bonus,
            "margin": margin,
            "minimum_similarity": sim_floor,
            "fallback": "UNKNOWN"
        }

        result = {
            "config": config,
            "seen": s,
            "unseen": u
        }

        mean_accuracy = (
            s["accuracy"] + u["accuracy"]
        ) / 2

        mean_coverage = (
            s["coverage"] + u["coverage"]
        ) / 2

        worst_critical = max(
            s["critical"], u["critical"]
        )

        update(
            "accuracy",
            (mean_accuracy, -worst_critical),
            result
        )

        if worst_critical <= 3.0:

            update(
                "unseen_safe",
                (
                    u["accuracy"],
                    s["accuracy"],
                    -worst_critical
                ),
                result
            )

            update(
                "balanced_safe",
                (
                    mean_accuracy,
                    u["accuracy"],
                    -worst_critical
                ),
                result
            )

            update(
                "coverage_safe",
                (
                    mean_coverage,
                    mean_accuracy,
                    -worst_critical
                ),
                result
            )

        tested += 1

print("\nConfigurations tested:", tested)

show(
    "BEST UNSEEN ACCURACY | CRITICAL <= 3%",
    best["unseen_safe"]
)

show(
    "BEST BALANCED ACCURACY | CRITICAL <= 3%",
    best["balanced_safe"]
)

show(
    "BEST COVERAGE | CRITICAL <= 3%",
    best["coverage_safe"]
)

show(
    "BEST UNCONSTRAINED ACCURACY",
    best["accuracy"]
)

with open("ensemble_search.json", "w") as f:
    json.dump(best, f, indent=2)

print("\nSaved ensemble_search.json")

print(
    "\nIMPORTANT: Calibration exploration only. "
    "Independent report evaluation required."
)
