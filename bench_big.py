#!/usr/bin/env python3
"""
bench_big.py — benchmark de code à grande échelle : HumanEval (164 tâches, MIT) + MBPP sanitized test
(257 tâches, CC-BY-4.0). Le code généré est exécuté (sous-processus isolé, timeout) : pass@1 réel.

  python bench_big.py --model-dir runs/multi/best                 # modèle pré-entraîné (mode completion)
  python bench_big.py --model-dir runs/sft/best --mode chat       # modèle SFT (gabarit ChatML)
  python bench_big.py --selftest                                   # vérifie le harnais avec les solutions de référence (CPU)

Les deux modes forcent le même début de réponse (fichier + bloc de code + signature) pour comparer à armes égales.
ATTENTION : exécute du code généré (isolé -I + dossier temporaire + timeout, mais pas de sandbox réseau/fichiers).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH_DIR = HERE / "data" / "bench"
FILE_PREFIX = "<|file_path|>solution.py\n<|code_block|>"


def chat_wrap(user: str, assistant_prefix: str) -> str:
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{assistant_prefix}"


def load_tasks(which: str = "both") -> list[dict]:
    tasks: list[dict] = []
    if which in ("both", "humaneval"):
        df = pd.read_parquet(BENCH_DIR / "humaneval.parquet")
        for _, r in df.iterrows():
            tasks.append({
                "id": r["task_id"], "kind": "humaneval", "prefix": r["prompt"],       # début forcé de la réponse
                "instruction": "Complete the following Python code.\n\n" + r["prompt"],
                "test": r["test"] + f"\ncheck({r['entry_point']})\n", "imports": "",
                "reference": r["prompt"] + r["canonical_solution"]})
    if which in ("both", "mbpp"):
        df = pd.read_parquet(BENCH_DIR / "mbpp_sanitized_test.parquet")
        for _, r in df.iterrows():
            tests = list(r["test_list"])
            spec = f"{r['prompt']}\nYour code must pass these tests:\n" + "\n".join(tests)
            tasks.append({
                "id": f"MBPP/{int(r['task_id'])}", "kind": "mbpp", "prefix": "def ",
                "instruction": "Write a Python function.\n" + spec,
                "comment": "# " + spec.replace("\n", "\n# ") + "\n",
                "test": "\n".join(tests) + "\n", "imports": "\n".join(r["test_imports"]) + "\n",
                "reference": r["code"]})
    return tasks


def build_prompt(task: dict, mode: str) -> str:
    if mode == "chat":
        return chat_wrap(task["instruction"], FILE_PREFIX + task["prefix"])
    if task["kind"] == "mbpp":
        return FILE_PREFIX + task["comment"] + task["prefix"]
    return FILE_PREFIX + task["prefix"]


def trim_body(text: str, first_line_free: bool) -> str:
    """Coupe aux tokens spéciaux ; s'arrête au premier retour à la colonne 0 (hors 1re ligne si first_line_free)."""
    cut = text.find("<|")
    if cut != -1:
        text = text[:cut]
    lines, out = text.split("\n"), []
    for i, line in enumerate(lines):
        if i == 0 and first_line_free:
            out.append(line)
            continue
        if line.strip() and not line[0].isspace():
            break
        out.append(line)
    return "\n".join(out).rstrip() + "\n"


def full_program(task: dict, completion: str) -> str:
    return task["imports"] + task["prefix"] + completion


def run_program(program: str, test: str, timeout: float) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        try:
            r = subprocess.run([sys.executable, "-I", "-c", program + "\n\n" + test], cwd=tmp,
                               capture_output=True, timeout=timeout)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def run_many(jobs: list[tuple[str, str]], timeout: float, workers: int) -> list[bool]:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda j: run_program(j[0], j[1], timeout), jobs))


def selftest(workers: int) -> None:
    tasks = load_tasks()
    jobs = []
    for t in tasks:
        prog = t["reference"] if t["kind"] == "mbpp" else t["reference"]
        jobs.append((t["imports"] + prog, t["test"]))
    res = run_many(jobs, 10.0, workers)
    for kind in ("humaneval", "mbpp"):
        ok = [r for r, t in zip(res, tasks) if t["kind"] == kind]
        print(f"[selftest] {kind}: {sum(ok)}/{len(ok)} solutions de référence passent")
        for r, t in zip(res, tasks):
            if t["kind"] == kind and not r:
                print("   échec :", t["id"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir")
    ap.add_argument("--mode", choices=["completion", "chat"], default="completion")
    ap.add_argument("--which", choices=["both", "humaneval", "mbpp"], default="both")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="N premières tâches seulement (test rapide).")
    ap.add_argument("--timeout", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(args.workers)
        return
    if not args.model_dir:
        ap.error("--model-dir requis")

    import torch
    from transformers import AutoTokenizer

    sys.path.insert(0, str(HERE))
    import common

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = common.from_pretrained_causal_lm(args.model_dir, torch.bfloat16 if dev == "cuda" else torch.float32)
    model.config.use_cache = True
    model.to(dev).eval()
    tasks = load_tasks(args.which)
    if args.limit:
        tasks = tasks[: args.limit]
    stop_ids = [tok.convert_tokens_to_ids("<|im_end|>")]

    t0 = time.time()
    jobs, owner = [], []
    for ti, t in enumerate(tasks):
        ids = tok(build_prompt(t, args.mode), return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        with torch.no_grad(), torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=args.temperature > 0,
                                 temperature=max(args.temperature, 1e-5), top_p=0.95,
                                 max_new_tokens=args.max_new_tokens, num_return_sequences=args.samples,
                                 pad_token_id=tok.pad_token_id, eos_token_id=stop_ids)
        for o in out:
            comp = trim_body(tok.decode(o[ids.shape[1]:], skip_special_tokens=False),
                             first_line_free=t["kind"] == "mbpp")
            jobs.append((full_program(t, comp), t["test"]))
            owner.append(ti)
        if (ti + 1) % 20 == 0:
            print(f"[gen] {ti + 1}/{len(tasks)} tâches ({time.time() - t0:.0f}s)", flush=True)
    res = run_many(jobs, args.timeout, args.workers)

    per_kind: dict[str, dict] = {}
    for kind in ("humaneval", "mbpp"):
        idx = [i for i, ti in enumerate(owner) if tasks[ti]["kind"] == kind]
        if not idx:
            continue
        tids = sorted({owner[i] for i in idx})
        any_ok = sum(any(res[i] for i in idx if owner[i] == ti) for ti in tids)
        per_kind[kind] = {"tasks": len(tids), "samples": len(idx), "pass@1": sum(res[i] for i in idx) / len(idx),
                          "pass@any": any_ok / len(tids)}
        print(f"[{kind}] {len(tids)} tâches | pass@1 {per_kind[kind]['pass@1']:.3f} | "
              f"pass@{args.samples} {per_kind[kind]['pass@any']:.3f}")
    result = {"model": args.model_dir, "mode": args.mode, "samples": args.samples,
              "temperature": args.temperature, "results": per_kind}
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
