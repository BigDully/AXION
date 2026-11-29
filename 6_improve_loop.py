#!/usr/bin/env python3
"""
6_improve_loop.py — boucle d'amélioration automatique : entraîner -> évaluer -> décider -> recommencer.

Chaque round :
  1. 4_pretrain.py reprend l'entraînement pendant --steps-per-round pas (contrôleur interne : rollback sur
     divergence, baisse du lr sur plateau, meilleur checkpoint conservé)
  2. 5_evaluate.py mesure val loss + benchmark de code, et enrichit data/self_improve.jsonl
       (solutions vérifiées par tests ; solutions de référence tant que le modèle est trop faible)
  3. LA POLITIQUE DE DÉCISION ajuste le round suivant selon les résultats :
       - amélioration de la val loss      -> on continue tel quel
       - pas d'amélioration               -> compteur de rounds "stagnants" ; --patience rounds => arrêt
       - écart val-train élevé (surapprentissage) -> weight decay x1.5 (max 0.3) + avertissement "plus de données"
       - proportion de données auto-générées (--extra-mix) proportionnelle au taux de réussite des tâches
       - divergence                       -> lr de pointe x0.7
  4. tout est consigné dans <out>/improve_log.jsonl ; l'état dans <out>/improve_state.json (reprenable)

Usage :
  python 6_improve_loop.py --data-dir ./corpus --rounds 10 --steps-per-round 2000
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import common
from common import add_data_args

HERE = Path(__file__).resolve().parent


def data_flags(args) -> list[str]:
    flags: list[str] = []
    for name in ("data_dir", "jsonl", "hf_dataset"):
        v = getattr(args, name)
        if v:
            flags += [f"--{name.replace('_', '-')}", str(v)]
    flags += ["--hf-split", args.hf_split, "--hf-limit", str(args.hf_limit), "--text-field", args.text_field]
    return flags


def run(cmd: list[str]) -> int:
    print("\n$ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=HERE)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default="./mon-modele-dev-base")
    ap.add_argument("--out-dir", default="./runs/pretrain")
    ap.add_argument("--export-dir", default="./mon-modele-dev-pretrained")
    ap.add_argument("--selfplay-file", default="./data/self_improve.jsonl")
    add_data_args(ap)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--steps-per-round", type=int, default=2000)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--selfplay-tasks", type=int, default=200)
    ap.add_argument("--gate", type=float, default=0.02)
    ap.add_argument("--patience", type=int, default=2, help="Rounds sans amélioration avant arrêt.")
    ap.add_argument("--max-retries", type=int, default=3, help="Relances d'un round après plantage (CUDA, OOM...).")
    ap.add_argument("--tol", type=float, default=0.01, help="Gain minimal de val loss pour compter comme progrès.")
    ap.add_argument("--gap-threshold", type=float, default=0.4)
    ap.add_argument("--max-mix", type=float, default=0.15)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--holdout-dir", help="holdout/ de 7_prepare_web_corpus.py : la décision de la boucle se base alors "
                                          "sur la perte MACRO par langage (chaque langage pèse pareil).")
    ap.add_argument("--js-bench", action="store_true", help="Benchmark JavaScript exécuté avec Node.js à chaque round.")
    ap.add_argument("--bench-samples", type=int, default=4,
                    help="Essais par tâche des benchmarks de code (plus = pass@1 moins bruité, évaluation plus longue).")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state_path, log_path = out / "improve_state.json", out / "improve_log.jsonl"
    state = {"round": 0, "best_val": float("inf"), "stale": 0, "wd": args.weight_decay, "lr": args.lr,
             "mix": 0.0 if not Path(args.selfplay_file).exists() else 0.05}
    if state_path.exists():
        state.update(json.loads(state_path.read_text(encoding="utf-8")))
        print(f"[i] Reprise de la boucle au round {state['round']}")

    py = sys.executable
    retries = 0
    total_steps = args.rounds * args.steps_per_round
    data = data_flags(args)

    while state["round"] < args.rounds:
        r = state["round"] + 1
        print(f"\n===================== ROUND {r}/{args.rounds} =====================")
        train_cmd = [py, "-u", "4_pretrain.py", "--model-dir", args.model_dir, "--out-dir", args.out_dir,
                     "--export-dir", args.export_dir, *data, "--seq-len", str(args.seq_len),
                     "--micro-batch", str(args.micro_batch), "--grad-accum", str(args.grad_accum),
                     "--lr", str(state["lr"]), "--warmup-steps", str(args.warmup_steps),
                     "--total-steps", str(total_steps), "--steps-this-run", str(args.steps_per_round),
                     "--eval-every", str(args.eval_every), "--weight-decay", str(state["wd"]),
                     "--seed", str(1234 + r), "--resume"]
        if state["mix"] > 0 and Path(args.selfplay_file).exists():
            train_cmd += ["--extra-jsonl", args.selfplay_file, "--extra-mix", f"{state['mix']:.3f}"]
        if args.grad_checkpointing:
            train_cmd.append("--grad-checkpointing")
        summary_path = out / "last_run.json"
        summary_path.unlink(missing_ok=True)  # évite de relire le résumé d'un round précédent
        rc = run(train_cmd)
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        diverged = summary.get("stop_reason") == "diverged"
        crashed = rc != 0 and not diverged  # erreur CUDA, OOM, coupure... : PAS une divergence
        if crashed:
            retries += 1
            if retries > args.max_retries:
                print(f"\n[STOP] {retries} plantages consécutifs (code {rc}) : vérifiez le GPU / le pilote. "
                      "Relancez la boucle pour reprendre ce round au dernier checkpoint.")
                break
            print(f"\n[!] Plantage (code {rc}, pas une divergence) : le round {r} est relancé depuis le dernier "
                  f"checkpoint, learning rate inchangé (tentative {retries}/{args.max_retries}).")
            continue
        retries = 0
        if diverged:
            state["lr"] *= 0.7
            print(f"[!] Divergence : lr de pointe réduit à {state['lr']:.2e}")

        eval_json = out / f"eval_round{r}.json"
        best_dir = out / "best"
        result: dict = {}
        eval_json.unlink(missing_ok=True)
        eval_extra: list[str] = []
        if args.holdout_dir:
            eval_extra += ["--holdout-dir", args.holdout_dir]
        if args.js_bench:
            eval_extra.append("--js-bench")
        if best_dir.exists():
            for attempt in (1, 2):  # une évaluation qui plante est relancée une fois
                rc2 = run([py, "-u", "5_evaluate.py", "--model-dir", str(best_dir), *data, "--seq-len", str(args.seq_len),
                           "--bench-samples", str(args.bench_samples),
                           "--micro-batch", str(min(args.micro_batch, 4)), "--json-out", str(eval_json),
                           "--selfplay-out", args.selfplay_file, "--selfplay-tasks", str(args.selfplay_tasks),
                           "--gate", str(args.gate), "--seed", str(r), *eval_extra])
                if rc2 == 0 and eval_json.exists():
                    result = json.loads(eval_json.read_text(encoding="utf-8"))
                    break

        # ------------------------------ politique de décision ------------------------------
        decisions: list[str] = []
        if not result:
            # Sans mesure fiable on ne peut rien conclure : ni progrès, ni stagnation.
            val = state["best_val"]
            decisions.append("évaluation indisponible : round non compté comme stagnation")
            improved = False
        else:
            val_mix = result["val_loss"]
            hold = result.get("holdout")
            val = hold["macro_loss"] if hold else val_mix   # métrique de décision : macro multilingue si disponible
            improved = val < state["best_val"] - args.tol
            if improved:
                state["best_val"], state["stale"] = val, 0
                decisions.append(f"progrès : {'perte macro' if hold else 'val_loss'} {val:.4f} -> on continue")
            else:
                state["stale"] += 1
                decisions.append(f"pas de progrès ({state['stale']}/{args.patience})")

        train_ema = summary.get("train_ema")
        if train_ema is not None and result and (result["val_loss"] - train_ema) > args.gap_threshold:
            state["wd"] = min(state["wd"] * 1.5, 0.3)
            decisions.append(f"surapprentissage (val-train={result['val_loss'] - train_ema:+.2f}) : weight decay -> "
                             f"{state['wd']:.2f}"
                             " ; ajoutez des données !")

        sp = result.get("selfplay")
        if sp:
            state["mix"] = min(args.max_mix, 0.05 + 0.5 * sp["train_pass@1"]) if sp["total_docs"] else 0.0
            decisions.append(f"self-play : pass@1 train {sp['train_pass@1']:.3f}, +{sp['added']} docs "
                             f"({sp['verified']} vérifiés, {sp['reference']} référence) -> mix {state['mix']:.3f}")
        state["round"] = r
        record = {"round": r, "train": summary, "eval": result, "decisions": decisions,
                  "next": {k: state[k] for k in ("lr", "wd", "mix")}}
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print("\n[décision] " + " | ".join(decisions))
        bench = result.get("bench", {})
        bjs = result.get("bench_js", {})
        print(f"[round {r}] decision_loss={val:.4f} pass@1 py={bench.get('pass@1', float('nan')):.3f}"
              + (f" js={bjs['pass@1']:.3f}" if bjs else ""))

        if state["stale"] >= args.patience:
            print("\n[STOP] Plus de progrès : il faut plus / de meilleures données, ou un modèle plus grand "
                  "(preset 350m/1b dans 2_init_model.py).")
            break
        if diverged and state["lr"] < args.lr * 0.1:
            print("[STOP] Divergences répétées.")
            break

    print(f"\n[FIN] Meilleur modèle exporté dans {args.export_dir} | journal : {log_path}")


if __name__ == "__main__":
    main()
