import json
from pathlib import Path

with open("rl_comparison_full.json") as f:
    old = json.load(f)

with open("hybrid_comparison.json") as f:
    new = json.load(f)

print("\n" + "="*75)
print("MEDICINE OCR | MODEL PERFORMANCE COMPARISON")
print("="*75)

for split in [
    "seen_calib",
    "unseen_calib",
    "overall_calibration"
]:

    print("\n" + split.upper())
    print("-"*75)

    print(
        f"{'Model':<22}"
        f"{'Accuracy':>12}"
        f"{'Critical':>12}"
        f"{'Unknown':>12}"
        f"{'Reward':>12}"
    )

    print("-"*75)

    models = {
        "Supervised": new["summary"][split]["base"],
        "Previous RL": old["summary"][split]["rl"],
        "Hybrid RL": new["summary"][split]["rl"]
    }

    for name, m in models.items():

        print(
            f"{name:<22}"
            f"{m['exact']:>11.2f}%"
            f"{m['critical_errors']:>11.2f}%"
            f"{m['unknown']:>11.2f}%"
            f"{m['mean_reward']:>12.4f}"
        )

    base = models["Supervised"]
    hybrid = models["Hybrid RL"]

    print("-"*75)

    print(
        "Accuracy change:",
        f"{hybrid['exact']-base['exact']:+.2f} pp"
    )

    print(
        "Critical change:",
        f"{hybrid['critical_errors']-base['critical_errors']:+.2f} pp"
    )

    print(
        "Reward change:",
        f"{hybrid['mean_reward']-base['mean_reward']:+.4f}"
    )

print("\n" + "="*75)
print("PAIRED PREDICTION ANALYSIS")
print("="*75)

for split in ["seen_calib", "unseen_calib"]:

    rows = [
        r for r in new["predictions"]
        if r["split"] == split
    ]

    gained = [
        r for r in rows
        if r["base"] != r["key"]
        and r["rl"] == r["key"]
    ]

    lost = [
        r for r in rows
        if r["base"] == r["key"]
        and r["rl"] != r["key"]
    ]

    rescued = [
        r for r in rows
        if r["base_reward"] == -2
        and r["rl_reward"] != -2
    ]

    introduced = [
        r for r in rows
        if r["base_reward"] != -2
        and r["rl_reward"] == -2
    ]

    changed = [
        r for r in rows
        if r["base"] != r["rl"]
    ]

    print("\n", split.upper())

    print("Total images:", len(rows))
    print("Changed predictions:", len(changed))
    print("New correct predictions:", len(gained))
    print("Lost correct predictions:", len(lost))
    print("Critical errors removed:", len(rescued))
    print("New critical errors:", len(introduced))

    print("\nEXAMPLE CHANGES")

    for r in changed[:10]:

        print(
            f"{r['filename']:<15}"
            f"Gold={r['key']:<18}"
            f"Base={r['base']:<18}"
            f"Hybrid={r['rl']}"
        )

old_rows = {
    r["filename"]: r
    for r in old["predictions"]
}

new_rows = {
    r["filename"]: r
    for r in new["predictions"]
}

same_base = (
    old_rows.keys() == new_rows.keys()
    and all(
        old_rows[k]["base"] == new_rows[k]["base"]
        and old_rows[k]["key"] == new_rows[k]["key"]
        for k in new_rows
    )
)

print("\nBaseline predictions identical across evaluations:", same_base)
