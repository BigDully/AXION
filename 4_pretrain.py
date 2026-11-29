#!/usr/bin/env python3
"""
4_pretrain.py — pré-entraînement complet (tous les poids) avec contrôleur adaptatif.

  * poids maître fp32 + autocast bfloat16, AdamW fusionné, cosinus + warmup, gradient clipping
  * données packées en streaming (dossier / jsonl / dataset HF), validation hors entraînement
  * CONTRÔLEUR ADAPTATIF (c'est lui qui "réagit aux résultats") :
      - pic de perte / NaN  -> le pas est ignoré ; après N pas anormaux d'affilée : retour au dernier
                               checkpoint sain, learning rate x0.5 (max --max-rollbacks fois)
      - plateau de validation -> learning rate x0.7 tous les --plateau-evals évaluations sans progrès
      - toujours pas de progrès après --early-stop-evals évaluations -> arrêt anticipé
      - meilleur modèle (val loss minimale) conservé dans <out>/best, exporté en bf16 à la fin
  * reprise automatique avec --resume (poids, optimiseur, état du contrôleur, position dans les données)

Usage :
  python 4_pretrain.py --data-dir ./corpus --total-steps 20000
  python 4_pretrain.py --data-dir ./corpus --resume --steps-this-run 2000
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import torch

import common
from common import DocStream, add_data_args, build_val_batches, eval_loss, load_extra_docs, make_source_factory, packed_batches


def lr_at(step: int, args, lr_scale: float) -> float:
    if step < args.warmup_steps:
        base = args.lr * (step + 1) / args.warmup_steps
    else:
        progress = min(1.0, (step - args.warmup_steps) / max(1, args.total_steps - args.warmup_steps))
        floor = args.lr * args.min_lr_ratio
        base = floor + 0.5 * (args.lr - floor) * (1 + math.cos(math.pi * progress))
    return base * lr_scale


def save_checkpoint(model, optimizer, state: dict, directory: Path, with_optim: bool, tokenizer=None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory, safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(directory)
        common.patch_tokenizer_class(directory)
    if with_optim:
        torch.save(optimizer.state_dict(), directory / "optim.pt")
        (directory / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


def load_weights_inplace(model, directory: Path) -> None:
    from safetensors.torch import load_file

    model.load_state_dict(load_file(str(directory / "model.safetensors")), strict=False)


def export_bf16(best_dir: Path, export_dir: Path, tokenizer) -> None:
    model = common.from_pretrained_causal_lm(best_dir, torch.bfloat16)
    model.config.use_cache = True
    if export_dir.exists():
        shutil.rmtree(export_dir)
    model.save_pretrained(export_dir, safe_serialization=True)
    tokenizer.save_pretrained(export_dir)
    common.patch_dtype_keys(export_dir, "bfloat16")
    common.patch_tokenizer_class(export_dir)
    print(f"[OK] Modèle exporté (bf16) : {export_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default="./mon-modele-dev-base", help="Modèle initial (étape 2).")
    ap.add_argument("--out-dir", default="./runs/pretrain")
    ap.add_argument("--export-dir", default="./mon-modele-dev-pretrained")
    add_data_args(ap)
    ap.add_argument("--extra-jsonl", help="Données d'amélioration (self-play) mélangées à l'entraînement.")
    ap.add_argument("--extra-mix", type=float, default=0.0, help="Probabilité d'insérer un doc extra après chaque doc.")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--total-steps", type=int, default=20000, help="Horizon du schedule cosinus.")
    ap.add_argument("--steps-this-run", type=int, default=0, help="0 = jusqu'à --total-steps.")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=1234)
    # contrôleur adaptatif
    ap.add_argument("--spike-factor", type=float, default=1.5)
    ap.add_argument("--spike-patience", type=int, default=5)
    ap.add_argument("--max-rollbacks", type=int, default=3)
    ap.add_argument("--plateau-evals", type=int, default=3)
    ap.add_argument("--plateau-lr-factor", type=float, default=0.7)
    ap.add_argument("--early-stop-evals", type=int, default=12)
    ap.add_argument("--min-delta", type=float, default=0.005)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    out = Path(args.out_dir)
    last_dir, best_dir = out / "last", out / "best"
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    state = {"step": 0, "lr_scale": 1.0, "best_val": float("inf"), "bad_evals": 0, "rollbacks": 0, "docs": 0,
             "train_ema": None, "weight_decay": args.weight_decay}
    resume = args.resume and (last_dir / "state.json").exists()
    if resume:
        state.update(json.loads((last_dir / "state.json").read_text(encoding="utf-8")))
        print(f"[i] Reprise à l'étape {state['step']} (lr_scale={state['lr_scale']:.3f})")
        model = common.from_pretrained_causal_lm(last_dir, torch.float32)
    else:
        model = common.from_pretrained_causal_lm(args.model_dir, torch.float32)
    state["weight_decay"] = args.weight_decay  # un wd demandé explicitement l'emporte (boucle adaptative)
    model.config.use_cache = False
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device).train()

    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": state["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, args.beta2), eps=1e-8, fused=device == "cuda")
    if resume and (last_dir / "optim.pt").exists():
        optimizer.load_state_dict(torch.load(last_dir / "optim.pt", map_location=device))
        optimizer.param_groups[0]["weight_decay"] = state["weight_decay"]

    factory = make_source_factory(args)
    val_batches = build_val_batches(factory, tokenizer, args.seq_len, args.micro_batch, args.eval_batches)
    stream = DocStream(factory, "train", skip=state["docs"], extra_docs=load_extra_docs(args.extra_jsonl),
                       extra_mix=args.extra_mix, seed=args.seed)
    train_iter = packed_batches(stream, tokenizer, args.seq_len, args.micro_batch)

    n_params = sum(p.numel() for p in model.parameters())
    tok_per_step = args.micro_batch * args.grad_accum * args.seq_len
    start_step = state["step"]
    end_step = args.total_steps if args.steps_this_run <= 0 else min(args.total_steps, start_step + args.steps_this_run)
    print(f"[i] {n_params / 1e6:.1f} M params | device={device} | {tok_per_step:,} tokens/pas | "
          f"étapes {start_step} -> {end_step} (horizon {args.total_steps}) | val: {len(val_batches)} batches")

    metrics_file = out / "metrics.jsonl"

    def log(rec: dict) -> None:
        with open(metrics_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def finish(reason: str) -> None:
        save_checkpoint(model, optimizer, {**state, "docs": stream.count}, last_dir, True)
        if not best_dir.exists():
            save_checkpoint(model, optimizer, state, best_dir, False, tokenizer)
        export_bf16(best_dir, Path(args.export_dir), tokenizer)
        summary = {"step": state["step"], "best_val": state["best_val"], "lr_scale": state["lr_scale"],
                   "rollbacks": state["rollbacks"], "train_ema": state["train_ema"], "stop_reason": reason,
                   "bad_evals": state["bad_evals"], "weight_decay": state["weight_decay"]}
        (out / "last_run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[OK] Fin : {reason} | {summary}")

    bad_streak, ema_local_steps, stop_reason = 0, 0, "max_steps"
    t0, tok_since = time.time(), 0
    step = start_step
    try:
        while step < end_step:
            lr = lr_at(step, args, state["lr_scale"])
            for g in optimizer.param_groups:
                g["lr"] = lr
            model.train()
            loss_acc = 0.0
            for _ in range(args.grad_accum):
                x = next(train_iter).to(device)
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                    loss = model(input_ids=x, labels=x).loss
                (loss / args.grad_accum).backward()
                loss_acc += loss.item() / args.grad_accum
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip).item()

            ema = state["train_ema"]
            spike = (not math.isfinite(loss_acc)) or (not math.isfinite(gnorm)) or (
                ema is not None and ema_local_steps > 20 and loss_acc > ema * args.spike_factor)
            if spike:
                bad_streak += 1
                optimizer.zero_grad(set_to_none=True)  # on n'applique pas un pas dangereux
                print(f"[!] pas anormal ({bad_streak}/{args.spike_patience}) loss={loss_acc:.3f} ema={ema}")
                if bad_streak >= args.spike_patience:
                    if state["rollbacks"] >= args.max_rollbacks or not (last_dir / "model.safetensors").exists():
                        stop_reason = "diverged"
                        break
                    state["rollbacks"] += 1
                    state["lr_scale"] *= 0.5
                    load_weights_inplace(model, last_dir)
                    optimizer.load_state_dict(torch.load(last_dir / "optim.pt", map_location=device))
                    step = json.loads((last_dir / "state.json").read_text(encoding="utf-8"))["step"]
                    state["train_ema"], bad_streak, ema_local_steps = None, 0, 0
                    log({"event": "rollback", "to_step": step, "lr_scale": state["lr_scale"]})
                    print(f"[!] ROLLBACK -> étape {step}, lr_scale={state['lr_scale']:.3f}")
                continue
            bad_streak = 0
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            ema_local_steps += 1
            state["train_ema"] = loss_acc if ema is None else 0.98 * ema + 0.02 * loss_acc
            state["step"] = step
            tok_since += tok_per_step

            if step % args.log_every == 0:
                dt = time.time() - t0
                print(f"step {step:6d} | loss {loss_acc:.4f} | ema {state['train_ema']:.4f} | lr {lr:.2e} | "
                      f"gnorm {gnorm:.2f} | {tok_since / max(dt, 1e-9):,.0f} tok/s")
                log({"step": step, "loss": loss_acc, "ema": state["train_ema"], "lr": lr, "gnorm": gnorm})
                t0, tok_since = time.time(), 0

            if step % args.eval_every == 0 or step == end_step:
                m = eval_loss(model, val_batches, device)
                improved = m["val_loss"] < state["best_val"] - args.min_delta
                if improved:
                    state["best_val"], state["bad_evals"] = m["val_loss"], 0
                    save_checkpoint(model, optimizer, state, best_dir, False, tokenizer)
                else:
                    state["bad_evals"] += 1
                    if state["bad_evals"] % args.plateau_evals == 0:
                        state["lr_scale"] *= args.plateau_lr_factor
                        print(f"[~] plateau -> lr_scale = {state['lr_scale']:.3f}")
                gap = m["val_loss"] - state["train_ema"]
                print(f"[eval] step {step} | val_loss {m['val_loss']:.4f} | ppl {m['val_ppl']:.2f} | "
                      f"acc {m['val_acc']:.3f} | gap val-train {gap:+.3f} | best {state['best_val']:.4f}"
                      f"{' *' if improved else ''}")
                log({"step": step, "eval": m, "gap": gap, "improved": improved, "lr_scale": state["lr_scale"]})
                if state["bad_evals"] >= args.early_stop_evals:
                    stop_reason = "early_stop"
                    break

            if step % args.save_every == 0:
                save_checkpoint(model, optimizer, {**state, "docs": stream.count}, last_dir, True)
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        print("[!] Interruption : sauvegarde...")
    if stop_reason != "diverged":
        finish(stop_reason)
    else:
        (out / "last_run.json").write_text(json.dumps({**state, "stop_reason": "diverged"}, indent=2), encoding="utf-8")
        sys.exit("Entraînement divergé : baissez --lr ou reprenez depuis le dernier checkpoint.")


if __name__ == "__main__":
    main()
