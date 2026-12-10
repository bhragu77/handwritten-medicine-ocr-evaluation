import torch
from PIL import Image
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from common import norm, GENERIC

class Reader:
    def __init__(self, ckpt, lexicon_lines, k=15):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.proc = TrOCRProcessor.from_pretrained(ckpt)
        self.tok = self.proc.tokenizer
        self.model = VisionEncoderDecoderModel.from_pretrained(ckpt, dtype=torch.float32).to(self.dev).eval()
        self.start = self.model.generation_config.decoder_start_token_id
        self.surf = {}
        for l in lexicon_lines:
            if l.strip():
                self.surf.setdefault(norm(l), l.strip())
        self.lex, self.k = list(self.surf), k

    def pix(self, path):
        im = Image.open(path).convert("RGB")
        return self.proc(images=im, return_tensors="pt").pixel_values.to(self.dev)

    @torch.inference_mode()
    def logps(self, x, names):
        ids = [self.tok(self.surf[n], add_special_tokens=False).input_ids[:24] + [self.tok.eos_token_id] for n in names]
        n = max(map(len, ids))
        lab = torch.tensor([i + [-100] * (n - len(i)) for i in ids]).to(self.dev)
        inp = torch.tensor([[self.start] + i[:-1] + [self.tok.pad_token_id] * (n - len(i)) for i in ids]).to(self.dev)
        lg = self.model(pixel_values=x.repeat(len(names), 1, 1, 1), decoder_input_ids=inp).logits
        lp = torch.log_softmax(lg.float(), -1)
        tl = lp.gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        return (tl * (lab != -100)).sum(1).tolist()

    @torch.inference_mode()
    def read(self, path):
        x = self.pix(path)
        y = self.model.generate(x, max_new_tokens=24)
        raw = norm(self.proc.batch_decode(y, skip_special_tokens=True)[0])
        names = [m[0] for m in process.extract(raw, self.lex, scorer=Levenshtein.normalized_similarity, limit=self.k)]
        return {"raw": raw, "cands": [[n, lp] for n, lp in zip(names, self.logps(x, names))]}

def decide(r, lex_meds, margin, floor):
    c = sorted(r["cands"], key=lambda x: -x[1])
    if len(c) > 1 and c[0][1] >= floor and c[0][1] - c[1][1] >= margin:
        return c[0][0]
    return r["raw"] if r["raw"] and r["raw"] not in lex_meds else "UNKNOWN"
