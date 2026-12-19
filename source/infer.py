"""Zero-shot reading of the calibration images with one model."""
import argparse, re, time
import pandas as pd, torch
from PIL import Image, ImageOps
from transformers import (AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig,
                          TrOCRProcessor, VisionEncoderDecoderModel)

PROMPT = ("This image shows one handwritten word or name from a doctor's prescription. "
          "Transcribe exactly what is written. Reply with the text only.")

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--load", choices=["bf16", "8bit"], default="bf16")
ap.add_argument("--prep", choices=["raw", "wide"], default="raw")
ap.add_argument("--splits", nargs="+", default=["seen_calib", "unseen_calib"])
ap.add_argument("--limit", type=int)
ap.add_argument("--out", required=True)
a = ap.parse_args()

def load_image(path):
    im = Image.open(path).convert("RGB")
    if a.prep == "wide":  # crop to the ink, then undo the square stretch
        box = ImageOps.invert(im.convert("L")).point(lambda p: 255 if p > 60 else 0).getbbox()
        if box:
            im = im.crop(box)
        im = ImageOps.expand(im.resize((736, 352)), 16, "white")
    return im

df = pd.read_csv("splits.csv")
df = df[df.split.isin(a.splits)]
if a.limit:
    df = df.sample(a.limit, random_state=0)

trocr = "trocr" in a.model.lower()
kw = {"dtype": torch.bfloat16, "device_map": {"": 0}}  # stream to GPU: pod has only 4Gi RAM
if a.load == "8bit":
    kw["quantization_config"] = BitsAndBytesConfig(
        load_in_8bit=True, llm_int8_skip_modules=["visual", "lm_head"])
if trocr:
    proc = TrOCRProcessor.from_pretrained(a.model)
    model = VisionEncoderDecoderModel.from_pretrained(a.model).to("cuda").eval()
else:
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, **kw).eval()

@torch.inference_mode()
def read(im):
    if trocr:
        x = proc(images=im, return_tensors="pt").pixel_values.to("cuda")
        return proc.batch_decode(model.generate(x, max_new_tokens=24), skip_special_tokens=True)[0]
    msgs = [{"role": "user", "content": [{"type": "image", "image": im},
                                         {"type": "text", "text": PROMPT}]}]
    x = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                 return_dict=True, return_tensors="pt",
                                 enable_thinking=False).to(model.device)
    y = model.generate(**x, max_new_tokens=24, do_sample=False)
    return proc.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]

out, t0 = [], time.time()
for name in df.Images:
    text = read(load_image(f"data/Dataset/Train_Set/{name}"))
    text = re.sub(r"<[^>]+>", " ", text).strip().split("\n")[0].strip()
    out.append((name, text))
    if len(out) % 50 == 0 or len(out) == len(df):
        pd.DataFrame(out, columns=["filename", "prediction"]).to_csv(a.out, index=False)
        print(f"{len(out)}/{len(df)}", flush=True)
print(f"sec/image {(time.time()-t0)/len(df):.2f} | peak GPU GB {torch.cuda.max_memory_allocated()/1e9:.1f}")
