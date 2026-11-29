"""Compare départ / ancien point / point actuel : python holdout_compare.py ANCIEN.json NOUVEAU.json"""
import json
import sys

o, n = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
base_k = [k for k in n if "base" in k][0]
best_k = [k for k in n if k != base_k][0]
base, s1, s2 = n[base_k], o[[k for k in o if k != base_k][0]], n[best_k]
print(f"{'langage':<13}{'départ':>8}{'avant':>8}{'actuel':>8}{'total':>8}{'ppl':>7}")
for k in sorted(base["langages"], key=lambda k: s2["langages"][k]["loss"] - base["langages"][k]["loss"]):
    b, x, y = base["langages"][k]["loss"], s1["langages"][k]["loss"], s2["langages"][k]["loss"]
    print(f"{k:<13}{b:>8.3f}{x:>8.3f}{y:>8.3f}{y - b:>+8.3f}{s2['langages'][k]['ppl']:>7.2f}")
print(f"{'MACRO':<13}{base['macro_loss']:>8.3f}{s1['macro_loss']:>8.3f}{s2['macro_loss']:>8.3f}"
      f"{s2['macro_loss'] - base['macro_loss']:>+8.3f}{s2['macro_ppl']:>7.2f}")
