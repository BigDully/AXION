#!/usr/bin/env python3
"""
pipeline_after.py — attend la fin de la boucle de pré-entraînement (6_improve_loop.py), puis enchaîne :
  1. HumanEval + MBPP sur le modèle pré-entraîné (mode completion)   -> reports/bench_base.json
  2. SFT consigne -> code (9_sft.py)                                   -> runs/sft/best, mon-modele-multi-sft
  3. HumanEval + MBPP sur le modèle SFT (mode chat)                    -> reports/bench_sft.json
  4. résumé                                                            -> reports/post_run_summary.json
Usage : python -u pipeline_after.py   (lancé en arrière-plan, journal : logs/pipeline_after.log)
"""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
(HERE / "reports").mkdir(exist_ok=True)


def loop_running() -> bool:
    cmd = ["powershell", "-NoProfile", "-Command",
           "(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match '6_improve_lo[o]p|4_pretra[i]n' }"
           " | Measure-Object).Count"]
    try:
        return int(subprocess.check_output(cmd, text=True).strip() or 0) > 0
    except Exception:
        return True  # dans le doute, on attend


def run(cmd: list[str]) -> int:
    print("\n$ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=HERE)


def main() -> None:
    print("[pipeline] attente de la fin du pré-entraînement...", flush=True)
    quiet = 0
    while quiet < 3:  # 3 contrôles consécutifs sans processus = vraiment fini (évite l'entre-deux des rounds)
        quiet = 0 if loop_running() else quiet + 1
        time.sleep(60 if quiet == 0 else 20)
    print(f"[pipeline] pré-entraînement terminé ({time.strftime('%H:%M')})", flush=True)
    time.sleep(30)

    summary = {}
    run([PY, "-u", "bench_big.py", "--model-dir", "runs/multi/best", "--mode", "completion", "--samples", "4",
         "--json-out", "reports/bench_base.json"])
    run([PY, "-u", "9_sft.py", "--model-dir", "runs/multi/best", "--data", "data/sft_code.jsonl",
         "--out-dir", "runs/sft", "--export-dir", "mon-modele-multi-sft", "--epochs", "2", "--lr", "1e-4"])
    run([PY, "-u", "bench_big.py", "--model-dir", "runs/sft/best", "--mode", "chat", "--samples", "4",
         "--json-out", "reports/bench_sft.json"])
    for name in ("base", "sft"):
        p = HERE / "reports" / f"bench_{name}.json"
        if p.exists():
            summary[name] = json.loads(p.read_text(encoding="utf-8"))["results"]
    (HERE / "reports" / "post_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[pipeline] FIN", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
