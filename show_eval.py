"""Affiche un eval_roundN.json : python show_eval.py runs/multi/eval_round1.json"""
import json
import sys

e = json.load(open(sys.argv[1], encoding="utf-8"))
h = e.get("holdout", {}).get("langages", {})
for k, v in sorted(h.items(), key=lambda kv: -kv[1]["loss"]):
    print(f"{k:<12}{v['loss']:.3f}  acc {v['acc']:.3f}")
print("val", round(e["val_loss"], 4), "| macro", e.get("holdout", {}).get("macro_loss"))
print("bench py", e["bench"])
print("bench js", e.get("bench_js"))
print("selfplay", e.get("selfplay"))
