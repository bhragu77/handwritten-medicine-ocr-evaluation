from common import norm
W = dict(correct=1.0, unknown=-0.3, noncrit=-0.5, crit=-2.0)
def reward(pred, key, lex):
    p = norm(pred)
    if p == key: return W["correct"]
    if p in ("", "unknown"): return W["unknown"]
    return W["crit"] if p in lex else W["noncrit"]
