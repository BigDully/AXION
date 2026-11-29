#!/usr/bin/env python3
"""
9_sft.py — fine-tuning supervisé (consigne -> code) du modèle pré-entraîné, au format ChatML.

  * fine-tuning complet (pas de LoRA : le modèle ne fait que 150 M de paramètres), fp32 maître + bf16 autocast
  * la perte n'est calculée que sur la RÉPONSE de l'assistant (la consigne est masquée)
  * meilleur checkpoint (perte de validation) conservé dans <out>/best, export bf16 final dans --export-dir

  python 9_sft.py --model-dir runs/multi/best --data data/sft_code.jsonl --out-dir runs/sft --export-dir mon-modele-multi-sft
  python 9_sft.py ... --max-steps 3 --device cpu      # test rapide sans GPU
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
import zlib
from pathlib import Path

import torch

import common


def render(messages: list[dict]) -> tuple[str, str]:
    """(partie masquée, partie apprise) d'une conversation user -> assistant."""
    user, asst = messages[0]["content"], messages[1]["content"]
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n", asst + "<|im_end|>"


def encode_dataset(path: str, tok, max_len: int, limit: int = 0):
    train, val, dropped = [], [], 0
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            ex = json.loads(line)
            p, a = render(ex["messages"])
            pi = tok(p, add_special_tokens=False)["input_ids"]
            ai = tok(a, add_special_tokens=False)["input_ids"]
            if len(pi) + len(ai) > max_len:
                dropped += 1
                continue
            item = (pi + ai, [-100] * len(pi) + ai)
            (val if zlib.crc32(line.encode()) % 50 == 0 else train).append(item)
    print(f"[data] {len(train)} exemples d'entraînement | {len(val)} de validation | {dropped} trop longs écartés")
    return train, val


def batches(items, micro_batch: int, rng: random.Random | None, pad_id: int):
    """Regroupe par longueur proche (moins de padding) ; ordre des groupes mélangé si rng."""
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    groups = [order[i:i + micro_batch] for i in range(0, len(order), micro_batch)]
    if rng:
        rng.shuffle(groups)
    for g in groups:
        L = max(len(items[i][0]) for i in g)
        ids = torch.full((len(g), L), pad_id, dtype=torch.long)
        lab = torch.full((len(g), L), -100, dtype=torch.long)
        att = torch.zeros((len(g), L), dtype=torch.long)
        for r, i in enumerate(g):
            x, y = items[i]
            ids[r, :len(x)], lab[r, :len(y)], att[r, :len(x)] = torch.tensor(x), torch.tensor(y), 1
        yield ids, lab, att


@torch.no_grad()
def eval_loss(model, items, micro_batch: int, pad_id: int, device: str) -> float:
    model.eval()
    tot, n = 0.0, 0
    for ids, lab, att in batches(items, micro_batch, None, pad_id):
        ids, lab, att = ids.to(device), lab.to(device), att.to(device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(input_ids=ids, attention_mask=att).logits
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                                 lab[:, 1:].reshape(-1), ignore_index=-100, reduction="sum")
        tot += loss.item()
        n += int((lab[:, 1:] != -100).sum())
    model.train()
    return tot / max(n, 1)


def save(model, tok, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory, safe_serialization=True)
    tok.save_pretrained(directory)
    common.patch_tokenizer_class(directory)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default="./runs/multi/best")
    ap.add_argument("--data", default="./data/sft_code.jsonl")
    ap.add_argument("--out-dir", default="./runs/sft")
    ap.add_argument("--export-dir", default="./mon-modele-multi-sft")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--max-steps", type=int, default=0, help="Plafond de pas (test rapide).")
    ap.add_argument("--limit", type=int, default=0, help="N premiers exemples seulement (test rapide).")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    dev = args.device
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    tok.model_max_length = 10**9
    train, val = encode_dataset(args.data, tok, args.max_len, args.limit)
    model = common.from_pretrained_causal_lm(args.model_dir, torch.float32).to(dev)
    model.config.use_cache = False
    model.train()
    pad = tok.pad_token_id or 0

    micro_per_epoch = math.ceil(len(train) / args.micro_batch)
    steps_per_epoch = max(micro_per_epoch // args.grad_accum, 1)
    total_steps = args.max_steps or int(steps_per_epoch * args.epochs)
    print(f"[sft] {steps_per_epoch} pas/époque | {total_steps} pas au total | batch effectif "
          f"{args.micro_batch * args.grad_accum} séquences")

    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": nodecay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95),
                            fused=dev == "cuda")

    def lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * (step + 1) / args.warmup_steps
        t = (step - args.warmup_steps) / max(total_steps - args.warmup_steps, 1)
        return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "sft_log.jsonl", "a", encoding="utf-8")
    best = eval_loss(model, val, args.micro_batch, pad, dev) if val else float("inf")
    print(f"[val] perte initiale (réponses) : {best:.4f}")
    log.write(json.dumps({"step": 0, "val_loss": best}) + "\n")
    save(model, tok, out / "best")

    step, micro, acc_loss, acc_tok, t0 = 0, 0, 0.0, 0, time.time()
    done = False
    while not done:
        for ids, lab, att in batches(train, args.micro_batch, rng, pad):
            ids, lab, att = ids.to(dev), lab.to(dev), att.to(dev)
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                logits = model(input_ids=ids, attention_mask=att).logits
            ntok = int((lab[:, 1:] != -100).sum())
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                                     lab[:, 1:].reshape(-1), ignore_index=-100, reduction="sum")
            (loss / max(ntok, 1) / args.grad_accum).backward()
            acc_loss += loss.item()
            acc_tok += ntok
            micro += 1
            if micro % args.grad_accum:
                continue
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == 1:
                print(f"[step {step}/{total_steps}] loss {acc_loss / max(acc_tok, 1):.4f} lr {lr_at(step):.2e} "
                      f"gnorm {float(gn):.2f} ({time.time() - t0:.0f}s)", flush=True)
                acc_loss, acc_tok = 0.0, 0
            if val and (step % args.eval_every == 0 or step == total_steps):
                v = eval_loss(model, val, args.micro_batch, pad, dev)
                improved = v < best
                print(f"[val] step {step} : perte {v:.4f} {'(meilleur)' if improved else ''}", flush=True)
                log.write(json.dumps({"step": step, "val_loss": v, "improved": improved}) + "\n")
                log.flush()
                if improved:
                    best = v
                    save(model, tok, out / "best")
            if step >= total_steps:
                done = True
                break

    # export bf16 du meilleur point
    best_model = common.from_pretrained_causal_lm(out / "best", torch.bfloat16)
    export = Path(args.export_dir)
    if export.exists():
        shutil.rmtree(export)
    best_model.save_pretrained(export, safe_serialization=True)
    tok.save_pretrained(export)
    common.patch_dtype_keys(export, "bfloat16")
    common.patch_tokenizer_class(export)
    print(f"[OK] meilleure perte de validation {best:.4f} | modèle exporté (bf16) : {export}")


if __name__ == "__main__":
    main()
