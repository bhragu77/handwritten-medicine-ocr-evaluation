"""Run from eval_proj with python rxguard/serve.py. Private, loopback only."""
import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import secrets
import sys
from threading import Lock
import time

from PIL import Image
from rapidfuzz.distance import Levenshtein

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
REPORT = ROOT / "final_submission_v1"
BASE = ROOT / "ckpt/trocr_v2"
ADAPTER = ROOT / "ckpt/trocr_hybrid_v1/adapter.pt"
TOKEN = secrets.token_hex(32)
LOCK = Lock()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rank(b, h, cfg):
    """Reproduce frozen final_report.py, including missing-score heuristic."""
    bc, hc = dict(b["cands"]), dict(h["cands"])
    a = cfg["base_weight"]
    ranked = []
    for word in sorted(bc.keys() | hc.keys()):
        left = bc[word] if word in bc else min(bc.values()) - 2
        right = hc[word] if word in hc else min(hc.values()) - 2
        if cfg["normalize_by_char_length"]:
            left /= max(len(word), 1)
            right /= max(len(word), 1)
        sim = (a * Levenshtein.normalized_similarity(b["raw"], word)
               + (1-a) * Levenshtein.normalized_similarity(h["raw"], word))
        score = (a * left + (1-a) * right + cfg["similarity_weight"] * sim
                 + cfg["agreement_bonus"] * int(b["raw"] == h["raw"] == word)
                 + cfg["both_lists_bonus"] * int(word in bc and word in hc))
        ranked.append((score, word, sim))
    ranked.sort(reverse=True)
    top, name, sim = ranked[0]
    gap = top - ranked[1][0]
    accepted = gap >= cfg["margin"] and sim >= cfg["minimum_similarity"]
    return name if accepted else "UNKNOWN", gap, sim, ranked[:5]


def check(config):
    def cache(file):
        return {r["filename"]: r for r in load(REPORT / file)}
    b = cache("supervised_report_scores.json")
    h = cache("hybrid_report_scores.json")
    with (REPORT / "report_predictions.csv").open(encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    ids = {r["filename"] for r in records}
    if len(ids) != 450 or len(records) != 450 or ids != b.keys() or ids != h.keys():
        raise ValueError("Expected the same 450 unique report files in all inputs")
    for row in records:
        key = row["filename"]
        for mode, cfg in config.items():
            pred, gap, sim, _ = rank(b[key], h[key], cfg)
            if (pred != row[mode] or abs(gap-float(row[mode+"_margin"])) > 1e-6
                    or abs(sim-float(row[mode+"_similarity"])) > 1e-6):
                raise ValueError(f"Replay differs for {mode} on {key}")
    print("Passed 900 cached decisions. This checks ranking only.", flush=True)


def make_predict(config):
    from pipeline import Reader
    from hybrid_adapter import attach_adapter
    import torch
    lines = (ROOT / "lexicon_dev.txt").read_text(encoding="utf-8").splitlines()
    base = Reader(str(BASE), lines)
    hybrid = Reader(str(BASE), lines)
    if attach_adapter(hybrid.model, ADAPTER) != 48:
        raise ValueError("Unexpected adapter count")
    hybrid.model.eval()

    @torch.inference_mode()
    def predict(data):
        start = time.monotonic()
        b = base.read(BytesIO(data))
        h = hybrid.read(BytesIO(data))
        result = {"base": b["raw"], "hybrid": h["raw"]}
        for mode, label in [("risk_constrained", "review"),
                            ("maximum_accuracy", "always")]:
            word, gap, sim, top = rank(b, h, config[mode])
            result[label] = dict(word=word, gap=gap, sim=sim, top=top)
        result["seconds"] = time.monotonic()-start
        return result
    return predict


class Handler(BaseHTTPRequestHandler):
    def send(self, status, body, content="text/plain"):
        self.send_response(status)
        self.send_header("Content-Type", content+"; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'; base-uri 'none'")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        port = self.server.server_port
        return self.headers.get("Host") in (f"localhost:{port}", f"127.0.0.1:{port}")

    def do_GET(self):
        if not self.local() or self.path not in ("/", "/index.html"):
            return self.send(404,b"Unavailable")
        self.send(200, self.server.page, "text/html")

    def do_POST(self):
        if (not self.local() or self.path != "/predict"
                or self.headers.get("X-Session") != TOKEN):
            return self.send(403, b"Forbidden")
        try:
            self.connection.settimeout(25)
            size = int(self.headers.get("Content-Length","0"))
            if not 0 < size <= 5242880:
                return self.send(413, b"Invalid file size")
            data = self.rfile.read(size)
            with Image.open(BytesIO(data), formats=["JPEG","PNG"]) as im:
                if im.width*im.height > 8000000 or getattr(im,"n_frames",1) != 1:
                    raise ValueError()
                im.load()
        except Exception:
            return self.send(400, b"Invalid image")
        try:
            with LOCK:
                prediction = self.server.predict(data)
        except Exception as error:
            print("Inference error", type(error).__name__, flush=True)
            return self.send(500,b"Inference failure")
        self.send(200,json.dumps(prediction).encode(),"application/json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=7860)
    parser.add_argument("--verify",action="store_true",help="Check existing report caches and exit")
    args = parser.parse_args()
    cfg = load(REPORT / "frozen_config.json")
    if args.verify:
        check(cfg)
    else:
        with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
            server.page = (HERE / "public/index.html").read_bytes().replace(
                b"LOCAL_SESSION_TOKEN",TOKEN.encode())
            server.predict = make_predict(cfg)
            print(f"Open http://127.0.0.1:{args.port}/ via private port forwarding",flush=True)
            server.serve_forever()
