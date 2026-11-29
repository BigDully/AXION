"""
multilang.py — évaluation multilingue (utilisé par 5_evaluate.py via --holdout-dir / --js-bench).

  * eval_holdout   : perte / perplexité par langage sur les documents mis de côté par 7_prepare_web_corpus.py,
                     + moyenne macro (chaque langage pèse pareil : c'est la métrique « n'importe quel langage »)
  * evaluate_js    : 10 fonctions JavaScript dont les tests sont exécutés avec Node.js (pass@1, pass@any, syntaxe)

Le code généré est exécuté dans un sous-processus (dossier temporaire, timeout 5 s, pas de sandbox réseau/fichiers).
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

import common

NODE = shutil.which("node")


# ----------------------------------------------------------------------------------
# Perte par langage
# ----------------------------------------------------------------------------------
def _iter_docs(path: Path, max_docs: int):
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_docs:
                return
            yield json.loads(line)["text"]


def eval_holdout(model, tokenizer, holdout_dir: str, device: str, seq_len: int = 2048, micro_batch: int = 4,
                 max_docs: int = 100, max_blocks: int = 24) -> dict:
    """Retourne {"langages": {nom: {loss, ppl, acc, tokens}}, "macro_loss": float, "macro_ppl": float}."""
    per_lang: dict[str, dict] = {}
    for p in sorted(Path(holdout_dir).glob("*.jsonl")):
        batches = []
        for b in common.packed_batches(_iter_docs(p, max_docs), tokenizer, seq_len, micro_batch):
            batches.append(b)
            if len(batches) * micro_batch >= max_blocks:
                break
        if not batches:                       # langage trop pauvre pour un bloc complet : on ignore
            continue
        m = common.eval_loss(model, batches, device)
        per_lang[p.stem] = {"loss": round(m["val_loss"], 4), "ppl": round(m["val_ppl"], 3),
                            "acc": round(m["val_acc"], 4), "tokens": m["val_tokens"]}
    if not per_lang:
        return {}
    macro = sum(v["loss"] for v in per_lang.values()) / len(per_lang)
    return {"langages": per_lang, "macro_loss": round(macro, 4), "macro_ppl": round(math.exp(min(macro, 20.0)), 3)}


# ----------------------------------------------------------------------------------
# Benchmark JavaScript (Node.js)
# ----------------------------------------------------------------------------------
JS_PROMPT_PREFIX = "<|file_path|>solution.js\n"


def _js_task(name: str, doc: str, args: str, tests: str) -> dict:
    header = f"// {doc}\nfunction {name}({args}) {{\n"
    return {"entry": name, "header": header, "prompt": JS_PROMPT_PREFIX + header, "tests": tests}


JS_EVAL_TASKS = [
    _js_task("isEven", "Return true if n is even.", "n",
             "assert(isEven(2) && isEven(0) && !isEven(7));"),
    _js_task("reverseString", "Return the string s reversed.", "s",
             "assert.strictEqual(reverseString('abc'), 'cba'); assert.strictEqual(reverseString(''), '');"),
    _js_task("sumList", "Return the sum of the numbers in xs.", "xs",
             "assert.strictEqual(sumList([1, 2, 3]), 6); assert.strictEqual(sumList([]), 0);"),
    _js_task("maxOfTwo", "Return the larger of a and b.", "a, b",
             "assert.strictEqual(maxOfTwo(1, 2), 2); assert.strictEqual(maxOfTwo(5, -1), 5);"),
    _js_task("countVowels", "Count the vowels (aeiou) in s.", "s",
             "assert.strictEqual(countVowels('hello'), 2); assert.strictEqual(countVowels('xyz'), 0);"),
    _js_task("factorial", "Return n factorial.", "n",
             "assert.strictEqual(factorial(0), 1); assert.strictEqual(factorial(5), 120);"),
    _js_task("squareList", "Return an array with each item of xs squared.", "xs",
             "assert.deepStrictEqual(squareList([1, 2, 3]), [1, 4, 9]); assert.deepStrictEqual(squareList([]), []);"),
    _js_task("isPalindrome", "Return true if s reads the same backwards.", "s",
             "assert(isPalindrome('abba') && !isPalindrome('abc'));"),
    _js_task("fizzbuzzWord", "Return 'fizz' if n is divisible by 3, 'buzz' if by 5, else String(n).", "n",
             "assert.strictEqual(fizzbuzzWord(3), 'fizz'); assert.strictEqual(fizzbuzzWord(5), 'buzz'); "
             "assert.strictEqual(fizzbuzzWord(7), '7');"),
    _js_task("uniqueSorted", "Return the sorted array of unique numbers in xs.", "xs",
             "assert.deepStrictEqual(uniqueSorted([3, 1, 3, 2, 1]), [1, 2, 3]);"),
]


def trim_js(text: str) -> str:
    """Garde le corps de fonction : coupe aux tokens spéciaux, s'arrête à la première ligne `}` en colonne 0."""
    cut = text.find("<|")
    if cut != -1:
        text = text[:cut]
    out = []
    for line in text.split("\n"):
        out.append(line)
        if line.rstrip() == "}":
            return "\n".join(out) + "\n"
        if len(out) > 40:
            break
    return "\n".join(out).rstrip() + "\n}\n"      # fonction non refermée : on la ferme (souvent fausse, c'est voulu)


def _node(args: list[str], cwd: str, timeout: float) -> bool:
    try:
        return subprocess.run([NODE, *args], cwd=cwd, capture_output=True, timeout=timeout).returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def js_run_tests(code: str, tests: str, timeout: float = 5.0) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "t.js").write_text(
            "'use strict';\nconst assert = require('node:assert');\n" + code + "\n" + tests + "\n", encoding="utf-8")
        return _node(["t.js"], tmp, timeout)


def js_syntax_ok(code: str) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "s.js").write_text(code, encoding="utf-8")
        return _node(["--check", "s.js"], tmp, 5.0)


@torch.no_grad()
def _generate(model, tokenizer, prompt: str, n: int, max_new_tokens: int, temperature: float, device: str) -> list[str]:
    model.eval()
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        out = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=temperature,
            top_p=0.95, max_new_tokens=max_new_tokens, num_return_sequences=n, use_cache=True,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    return [tokenizer.decode(o[ids.shape[1]:], skip_special_tokens=False) for o in out]


def evaluate_js(model, tokenizer, n_samples: int, max_new_tokens: int, temperature: float, device: str) -> dict:
    if not NODE:
        return {}
    passes = any_pass = syn = total = 0
    for t in JS_EVAL_TASKS:
        ok_here = False
        for raw in _generate(model, tokenizer, t["prompt"], n_samples, max_new_tokens, temperature, device):
            code = t["header"] + trim_js(raw)
            total += 1
            syn += js_syntax_ok(code)
            if js_run_tests(code, t["tests"]):
                passes += 1
                ok_here = True
        any_pass += ok_here
    return {"pass@1": passes / max(total, 1), "pass@any": any_pass / len(JS_EVAL_TASKS),
            "syntax_ok": syn / max(total, 1), "samples": total}


if __name__ == "__main__":
    # Auto-test : les corps de référence doivent passer, un corps faux doit échouer.
    ref = {
        "isEven": "  return n % 2 === 0;\n}\n",
        "reverseString": "  return s.split('').reverse().join('');\n}\n",
        "sumList": "  return xs.reduce((a, b) => a + b, 0);\n}\n",
        "maxOfTwo": "  return a > b ? a : b;\n}\n",
        "countVowels": "  return (s.match(/[aeiou]/g) || []).length;\n}\n",
        "factorial": "  return n <= 1 ? 1 : n * factorial(n - 1);\n}\n",
        "squareList": "  return xs.map((x) => x * x);\n}\n",
        "isPalindrome": "  return s === s.split('').reverse().join('');\n}\n",
        "fizzbuzzWord": "  if (n % 3 === 0) return 'fizz';\n  if (n % 5 === 0) return 'buzz';\n  return String(n);\n}\n",
        "uniqueSorted": "  return [...new Set(xs)].sort((a, b) => a - b);\n}\n",
    }
    assert NODE, "node introuvable"
    for t in JS_EVAL_TASKS:
        code = t["header"] + trim_js(ref[t["entry"]] + "\nconsole.log('bruit');")
        assert js_syntax_ok(code), t["entry"]
        assert js_run_tests(code, t["tests"]), t["entry"]
        assert not js_run_tests(t["header"] + "  return null;\n}\n", t["tests"]), t["entry"]
    assert not js_syntax_ok(JS_EVAL_TASKS[0]["header"] + "  return (;\n}\n")
    print("[OK] multilang : 10 tâches JS vérifiées (références passent, faux corps échouent).")
