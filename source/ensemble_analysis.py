import json
from common import norm, GENERIC

with open("hybrid_comparison.json") as f:
    rows = json.load(f)["predictions"]

with open("lexicon_dev.txt") as f:
    lex = {
        norm(x) for x in f if x.strip()
    } - GENERIC

def evaluate(name, data, policy):

    pairs = [
        (policy(r), r["key"])
        for r in data
    ]

    n = len(pairs)

    correct = sum(
        p == k for p, k in pairs
    )

    critical = sum(
        p != k and p in lex
        for p, k in pairs
    )

    answered = sum(
        p not in ("UNKNOWN", "unknown", "")
        for p, k in pairs
    )

    meds = sum(
        p in lex for p, k in pairs
    )

    correct_meds = sum(
        p == k and p in lex
        for p, k in pairs
    )

    def pct(x, y):
        return f"{100*x/y:.2f}%" if y else "N/A"

    print(f"\n{name}")

    print("Accuracy:           ", pct(correct, n))
    print("Critical rate:      ", pct(critical, n))
    print("Coverage:           ", pct(answered, n))
    print("Medicine precision: ", pct(correct_meds, meds))
    print("Answered accuracy:  ", pct(correct, answered))

    print("Correct count:      ", correct)
    print("Critical count:     ", critical)
    print("Rejected count:     ", n-answered)

for split in ["seen_calib", "unseen_calib"]:

    data = [
        r for r in rows
        if r["split"] == split
    ]

    print("\n" + "="*70)
    print(split.upper())
    print("="*70)

    evaluate(
        "SUPERVISED",
        data,
        lambda r: r["base"]
    )

    evaluate(
        "HYBRID RL",
        data,
        lambda r: r["rl"]
    )

    evaluate(
        "AGREEMENT ONLY",
        data,
        lambda r:
            r["base"]
            if r["base"] == r["rl"]
            else "UNKNOWN"
    )

    evaluate(
        "AGREEMENT + MEDICINE ONLY",
        data,
        lambda r:
            r["base"]
            if (
                r["base"] == r["rl"]
                and r["base"] in lex
            )
            else "UNKNOWN"
    )

    oracle = sum(
        r["base"] == r["key"]
        or r["rl"] == r["key"]
        for r in data
    )

    both_wrong = sum(
        r["base"] != r["key"]
        and r["rl"] != r["key"]
        for r in data
    )

    same_critical = sum(
        r["base"] == r["rl"]
        and r["base"] != r["key"]
        and r["base"] in lex
        for r in data
    )

    print("\nENSEMBLE DIAGNOSTICS")

    print(
        "At least one model correct:",
        oracle,
        "/",
        len(data)
    )

    print(
        "Oracle accuracy:",
        round(100*oracle/len(data),2),
        "%"
    )

    print("Both models wrong:", both_wrong)

    print(
        "Identical critical errors:",
        same_critical
    )

    print("\nNEW CRITICAL ERRORS")

    for r in data:

        if (
            r["rl"] != r["key"]
            and r["rl"] in lex
            and r["base_reward"] != -2
        ):

            print(
                r["filename"],
                "| Gold:", r["key"],
                "| Supervised:", r["base"],
                "| Hybrid:", r["rl"]
            )
