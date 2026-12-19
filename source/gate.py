import sys, json, itertools, numpy as np
from common import GENERIC, norm
from pipeline import decide
mode, path = sys.argv[1], sys.argv[2]
rows = json.load(open(path))
lex = {norm(l) for l in open("lexicon_dev.txt") if l.strip()} - GENERIC
pol = {"raw": lambda r: r["raw"],
       "snap_nearest": lambda r: r["cands"][0][0] if r["cands"] else r["raw"]}

def stats(rs, f):
    o = [f(r) for r in rs]
    return (np.array([x == r["key"] for x, r in zip(o, rs)]),
            np.array([x != r["key"] and x in lex for x, r in zip(o, rs)]),
            np.array([x != "UNKNOWN" for x in o]))

def summary(f):
    res = {}
    for h in ["seen", "unseen"]:
        rs = [r for r in rows if r["split"].startswith(h)]
        e, c, v = stats(rs, f)
        res[h] = (100 * e.mean(), 100 * c.mean(), 100 * v.mean())
    return res

def show(name, f):
    s = summary(f)
    print(f"{name:28s} seen ex {s['seen'][0]:5.1f} crit {s['seen'][1]:4.1f} | "
          f"unseen ex {s['unseen'][0]:5.1f} crit {s['unseen'][1]:4.1f} | coverage {s['unseen'][2]:5.1f}")
    return s

gold_in = np.mean([r["key"] in [c[0] for c in r["cands"]] for r in rows if r["key"] in lex])
print(f"shortlist recall (gold in top-k, medicines only): {100*gold_in:.1f}%")
for n, f in pol.items(): show(n, f)

if mode == "tune":
    best = None
    for m, fl in itertools.product([0, .5, 1, 2, 3, 4, 6, 8], [-99, -8, -5, -3, -2, -1]):
        s = summary(lambda r: decide(r, lex, m, fl))
        ok = max(s["seen"][1], s["unseen"][1]) <= 3.0
        key = (ok, (s["seen"][0] + s["unseen"][0]) / 2 if ok else -max(s["seen"][1], s["unseen"][1]))
        if best is None or key > best[0]: best = (key, m, fl, s)
    (ok, _), m, fl, s = best
    print("RULE MET" if ok else "WARNING: no setting reaches critical <= 3%; using lowest critical")
    show(f"gated margin={m} floor={fl}", lambda r: decide(r, lex, m, fl))
    json.dump({"margin": m, "floor": fl}, open("gate.json", "w"))
else:
    g = json.load(open("gate.json"))
    f = lambda r: decide(r, lex, g["margin"], g["floor"])
    show(f"GATED {g}", f)
    e, c, v = stats(rows, f)
    rng = np.random.default_rng(0); idx = rng.integers(0, len(rows), (10000, len(rows)))
    for name, a in [("exact", e), ("critical", c)]:
        b = a[idx].mean(1)
        print(f"pooled {name}: {100*a.mean():.1f}  95% CI {np.round(100*np.quantile(b,[.025,.975]),1)}")
