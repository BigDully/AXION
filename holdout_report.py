"""Perte par langage de deux modèles sur le hold-out : python holdout_report.py AVANT APRES [--holdout-dir D]."""
import argparse
import json

import torch
from transformers import AutoTokenizer

import common
import multilang

ap = argparse.ArgumentParser()
ap.add_argument("before")
ap.add_argument("after")
ap.add_argument("--holdout-dir", default="data/multi/holdout")
ap.add_argument("--micro-batch", type=int, default=2)
args = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
res = {}
for name in (args.before, args.after):
    tok = AutoTokenizer.from_pretrained(name)
    tok.model_max_length = 10**9
    m = common.from_pretrained_causal_lm(name, torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    res[name] = multilang.eval_holdout(m, tok, args.holdout_dir, dev, 2048, args.micro_batch)
    del m
    torch.cuda.empty_cache()

a, b = res[args.before], res[args.after]
print(f"{'langage':<13}{'avant':>8}{'après':>8}{'gain':>8}{'ppl après':>11}")
rows = sorted(a["langages"], key=lambda k: b["langages"][k]["loss"] - a["langages"][k]["loss"])
for k in rows:
    x, y = a["langages"][k]["loss"], b["langages"][k]["loss"]
    print(f"{k:<13}{x:>8.3f}{y:>8.3f}{y - x:>+8.3f}{b['langages'][k]['ppl']:>11.2f}")
print(f"{'MACRO':<13}{a['macro_loss']:>8.3f}{b['macro_loss']:>8.3f}{b['macro_loss'] - a['macro_loss']:>+8.3f}"
      f"{b['macro_ppl']:>11.2f}")
json.dump(res, open("runs/multi/holdout_report.json", "w"), indent=1)
