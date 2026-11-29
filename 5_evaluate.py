#!/usr/bin/env python3
"""
5_evaluate.py — évalue un modèle et produit de nouvelles données d'amélioration.

  1. perte / perplexité / précision top-1 sur la validation (documents jamais vus à l'entraînement)
  2. benchmark de code : 10 fonctions Python, tests unitaires exécutés (pass@1, pass@any, syntaxe valide)
  3. (optionnel, --selfplay-out) auto-amélioration vérifiée :
       - le modèle propose des solutions à des tâches générées ; seules celles qui PASSENT les tests sont gardées
         (rejection sampling / STaR)
       - tant que le modèle est trop faible (pass@1 d'entraînement < --gate), les tâches ratées sont complétées
         par la solution de référence (amorçage / curriculum)
       - le résultat est ajouté (sans doublon) à un .jsonl que 4_pretrain.py mélange via --extra-jsonl

ATTENTION : le code généré par le modèle est exécuté (sous-processus isolé -I, dossier temporaire,
timeout 5 s, mais PAS de sandbox réseau/fichiers). Tâches simples uniquement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import common
from common import add_data_args, build_val_batches, eval_loss, make_source_factory


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default="./runs/pretrain/best")
    add_data_args(ap)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--val-batches", type=int, default=30)
    ap.add_argument("--bench-samples", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--json-out", default="./runs/eval.json")
    ap.add_argument("--selfplay-out", help="Fichier .jsonl d'amélioration à enrichir.")
    ap.add_argument("--selfplay-tasks", type=int, default=200)
    ap.add_argument("--selfplay-samples", type=int, default=4)
    ap.add_argument("--selfplay-max-docs", type=int, default=50000)
    ap.add_argument("--gate", type=float, default=0.02, help="pass@1 d'entraînement sous lequel on amorce.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout-dir", help="Dossier holdout/ de 7_prepare_web_corpus.py : perte par langage.")
    ap.add_argument("--js-bench", action="store_true", help="Ajoute le benchmark JavaScript (Node.js).")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = common.from_pretrained_causal_lm(args.model_dir, torch.bfloat16 if device == "cuda" else torch.float32)
    model.config.use_cache = True
    model.to(device).eval()

    factory = make_source_factory(args)
    val = build_val_batches(factory, tokenizer, args.seq_len, args.micro_batch, args.val_batches)
    result: dict = eval_loss(model, val, device)
    print(f"[val] loss {result['val_loss']:.4f} | ppl {result['val_ppl']:.2f} | acc {result['val_acc']:.3f}")

    bench, _ = common.evaluate_tasks(model, tokenizer, common.EVAL_TASKS, args.bench_samples,
                                     args.max_new_tokens, args.temperature, device)
    result["bench"] = bench
    print(f"[bench] pass@1 {bench['pass@1']:.3f} | pass@any {bench['pass@any']:.3f} | syntaxe {bench['syntax_ok']:.3f}")

    if args.holdout_dir:
        import multilang

        h = multilang.eval_holdout(model, tokenizer, args.holdout_dir, device, args.seq_len, args.micro_batch)
        if h:
            result["holdout"] = h
            worst = sorted(h["langages"].items(), key=lambda kv: -kv[1]["loss"])[:5]
            print(f"[holdout] {len(h['langages'])} langages | perte macro {h['macro_loss']:.4f} | ppl macro "
                  f"{h['macro_ppl']:.2f} | pires : " + ", ".join(f"{k} {v['loss']:.2f}" for k, v in worst))
    if args.js_bench:
        import multilang

        js = multilang.evaluate_js(model, tokenizer, args.bench_samples, args.max_new_tokens,
                                   args.temperature, device)
        if js:
            result["bench_js"] = js
            print(f"[bench-js] pass@1 {js['pass@1']:.3f} | pass@any {js['pass@any']:.3f} | syntaxe {js['syntax_ok']:.3f}")

    if args.selfplay_out:
        tasks =common.gen_train_tasks(args.selfplay_tasks, seed=args.seed)
        stats, verified = common.evaluate_tasks(model, tokenizer, tasks, args.selfplay_samples,
                                                args.max_new_tokens, args.temperature, device)
        solved = {t["header"] for t, _ in verified}
        new_docs = [t["prompt"] + c for t, c in verified]
        n_verified = len(new_docs)
        n_reference = 0
        if stats["pass@1"] < args.gate:
            for t in tasks:
                if t["header"] not in solved and t["solution"]:
                    new_docs.append(t["prompt"] + t["solution"])
                    n_reference += 1
        path = Path(args.selfplay_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = common.load_extra_docs(str(path))
        seen = set(existing)
        added = 0
        with open(path, "a", encoding="utf-8") as f:
            for d in new_docs:
                if d not in seen and len(seen) < args.selfplay_max_docs:
                    seen.add(d)
                    f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")
                    added += 1
        result["selfplay"] = {"train_pass@1": stats["pass@1"], "verified": n_verified, "reference": n_reference,
                              "added": added, "total_docs": len(seen)}
        print(f"[selfplay] train pass@1 {stats['pass@1']:.3f} | vérifiés {n_verified} | références {n_reference} "
              f"| ajoutés {added} | total {len(seen)}")

    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
