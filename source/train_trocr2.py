import argparse, os, random
import pandas as pd, torch
from PIL import Image
from torchvision import transforms as T
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, get_linear_schedule_with_warmup
from common import GENERIC, norm

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--limit", type=int)
ap.add_argument("--out", default="ckpt/trocr_ft")
a = ap.parse_args()
random.seed(42); torch.manual_seed(42)

MODEL, ROOT = "microsoft/trocr-large-handwritten", "data/Dataset/Train_Set"
df = pd.read_csv("splits.csv", keep_default_na=False)
train = df[df.split == "train"]
if a.limit:
    train = train.head(a.limit)
val = df[df.split.isin(["seen_calib", "unseen_calib"])]   # report halves stay untouched
lex = {norm(l) for l in open("lexicon_dev.txt") if l.strip()} - GENERIC

proc = TrOCRProcessor.from_pretrained(MODEL)
tok = proc.tokenizer
model = VisionEncoderDecoderModel.from_pretrained(MODEL, dtype=torch.float32).cuda()
start = model.generation_config.decoder_start_token_id
aug = T.RandomAffine(degrees=4, translate=(0.03, 0.03), scale=(0.9, 1.05), shear=6, fill=255)

def pixels(names, augment=False):
    ims = [Image.open(f"{ROOT}/{n}").convert("RGB") for n in names]
    if augment:
        ims = [aug(i) for i in ims]
    return proc(images=ims, return_tensors="pt").pixel_values.cuda()

def targets(texts):
    ids = [tok(str(t), add_special_tokens=False).input_ids[:24] + [tok.eos_token_id] for t in texts]
    n = max(map(len, ids))
    lab = torch.tensor([i + [-100] * (n - len(i)) for i in ids])
    inp = torch.tensor([[start] + i[:-1] + [tok.pad_token_id] * (n - len(i)) for i in ids])
    return inp.cuda(), lab.cuda()

@torch.inference_mode()
def evaluate():
    model.eval()
    preds = []
    for i in range(0, len(val), 16):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model.generate(pixels(val.Images.iloc[i:i+16]), max_new_tokens=24)
        preds += [norm(p) for p in proc.batch_decode(y, skip_special_tokens=True)]
    res = {}
    for g in ["seen", "unseen"]:
        pairs = [(p, k) for p, k, s in zip(preds, val.key, val.split) if s.startswith(g)]
        res[g] = (100 * sum(p == k for p, k in pairs) / len(pairs),
                  100 * sum(p != k and p in lex for p, k in pairs) / len(pairs))
    return res

def report(tag, r):
    ex = r["unseen"][0] - 2 * r["unseen"][1]
    print(f"{tag} | score {ex:.1f} | seen ex {r['seen'][0]:.1f} crit {r['seen'][1]:.1f}"
          f" | unseen ex {r['unseen'][0]:.1f} crit {r['unseen'][1]:.1f}", flush=True)
    return ex

steps = a.epochs * ((len(train) + a.bs - 1) // a.bs)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
sch = get_linear_schedule_with_warmup(opt, steps // 10, steps)
report("before training", evaluate()); best = -1e9
rows = list(zip(train.Images, train.Text))
for ep in range(1, a.epochs + 1):
    model.train()
    random.shuffle(rows)
    total = 0.0
    for i in range(0, len(rows), a.bs):
        names, texts = zip(*rows[i:i+a.bs])
        inp, lab = targets(texts)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(pixel_values=pixels(names, True), decoder_input_ids=inp).logits
        loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), lab.flatten())
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
        total += loss.item() * len(names)
    ex = report(f"epoch {ep} loss {total/len(rows):.3f}", evaluate())
    if ex > best:
        best = ex
        os.makedirs(a.out, exist_ok=True)
        model.save_pretrained(a.out); proc.save_pretrained(a.out)
        print("  saved", flush=True)
print("best calibration exact", round(best, 1))
