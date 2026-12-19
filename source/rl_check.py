import numpy as np, pandas as pd, torch
from collections import Counter
from pipeline import Reader
from rl_env import reward, W
from common import GENERIC, norm
K = 8
df = pd.read_csv("splits.csv", keep_default_na=False)
val, tr = df[df.split == "unseen_calib"], df[df.split == "train"]
R = Reader("ckpt/trocr_v2", open("lexicon_dev.txt").read().splitlines())
lex = set(R.lex) - GENERIC
dec = lambda y: [norm(t) for t in R.proc.batch_decode(y, skip_special_tokens=True)]
G, S = [], []
with torch.inference_mode():
    for f, k in zip(val.Images, val.key):
        x = R.pix(f"data/Dataset/Train_Set/{f}")
        g = dec(R.model.generate(x, max_new_tokens=24))[0]
        ys = dec(R.model.generate(x, do_sample=True, top_k=0, temperature=1.0, num_return_sequences=K, max_new_tokens=24))
        G.append(reward(g, k, lex)); S.append([reward(p, k, lex) for p in ys])
S = np.array(S); G = np.array(G)
print(f"greedy mean reward {G.mean():.3f} | sampled mean reward {S.mean():.3f}")
print(f"pass@{K} (any sample correct) {100*(S.max(1)==W['correct']).mean():.1f}% | greedy correct {100*(G==W['correct']).mean():.1f}%")
print(f"groups with zero reward variance {100*(S.std(1)==0).mean():.1f}%")
print(f"mean (best - average) reward per group {np.mean(S.max(1)-S.mean(1)):.3f}")
print(f"sampled critical rate {100*(S==W['crit']).mean():.1f}%")
common = Counter(tr.key).most_common(1)[0][0]
for name, p in [("always UNKNOWN", "unknown"), ("always 'tablet'", "tablet"), (f"always '{common}'", common)]:
    print(f"HACK {name:22s} mean reward {np.mean([reward(p, k, lex) for k in val.key]):.3f}")
