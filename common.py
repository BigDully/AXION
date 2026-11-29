"""
common.py — briques partagées par 4_pretrain.py, 5_evaluate.py et 6_improve_loop.py
  * flux de documents (dossier, jsonl, dataset HF, corpus synthétique) avec split val stable
  * packing de séquences, évaluation (perte / perplexité / précision top-1)
  * tâches de code vérifiables (benchmark d'évaluation + générateur de tâches d'entraînement)
  * génération d'échantillons et exécution des tests unitaires dans un sous-processus
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import itertools
import json
import math
import random
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Callable, Iterable, Iterator

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
VAL_MOD = 50  # 1 document sur 50 (choisi par hash du texte) va dans la validation : jamais d'overlap


# ----------------------------------------------------------------------------------
# Utilitaires divers
# ----------------------------------------------------------------------------------
def load_script(filename: str):
    """Importe un script dont le nom commence par un chiffre (ex: 1_build_tokenizer.py)."""
    spec = importlib.util.spec_from_file_location("script_" + Path(filename).stem, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def from_pretrained_causal_lm(path, dtype):
    from transformers import AutoModelForCausalLM

    try:
        return AutoModelForCausalLM.from_pretrained(str(path), dtype=dtype)
    except TypeError:  # anciennes versions de transformers
        return AutoModelForCausalLM.from_pretrained(str(path), torch_dtype=dtype)


def patch_dtype_keys(model_dir: str | Path, dtype_name: str) -> None:
    """config.json lisible par transformers 4.x ("torch_dtype") et 5.x ("dtype")."""
    p = Path(model_dir) / "config.json"
    cfg = json.loads(p.read_text(encoding="utf-8"))
    cfg["torch_dtype"] = dtype_name
    cfg["dtype"] = dtype_name
    p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def patch_tokenizer_class(model_dir: str | Path) -> None:
    p = Path(model_dir) / "tokenizer_config.json"
    if not p.exists():
        return
    cfg = json.loads(p.read_text(encoding="utf-8"))
    cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------------------------
# Flux de documents
# ----------------------------------------------------------------------------------
def add_data_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("données")
    g.add_argument("--data-dir", help="Dossier de code / web (parcours récursif).")
    g.add_argument("--jsonl", help="Fichier .jsonl avec un champ texte.")
    g.add_argument("--hf-dataset", help="Dataset HuggingFace (streaming).")
    g.add_argument("--hf-split", default="train")
    g.add_argument("--hf-limit", type=int, default=2_000_000)
    g.add_argument("--text-field", default="text")


def make_source_factory(args) -> Callable[[int], Iterator[str]]:
    tok = load_script("1_build_tokenizer.py")

    def factory(epoch: int) -> Iterator[str]:
        sources = []
        if args.data_dir:
            sources.append(tok.iter_directory(args.data_dir))
        if args.jsonl:
            sources.append(tok.iter_jsonl(args.jsonl, args.text_field))
        if args.hf_dataset:
            sources.append(tok.iter_hf_dataset(args.hf_dataset, args.hf_split, args.text_field, args.hf_limit))
        if not sources:
            if epoch == 0:
                print("[!] Aucune source de données : corpus SYNTHÉTIQUE (test du pipeline uniquement).",
                      file=sys.stderr)
            sources.append(tok.synthetic_corpus(4000, seed=epoch))
        return itertools.chain.from_iterable(sources)

    return factory


def load_extra_docs(path: str | None) -> list[str]:
    if not path or not Path(path).exists():
        return []
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                t = json.loads(line).get("text")
            except json.JSONDecodeError:
                continue
            if isinstance(t, str) and t:
                docs.append(t)
    return docs


class DocStream:
    """Flux infini de documents (train) ou passe unique (val). `count` permet de reprendre."""

    def __init__(self, factory, split="train", skip=0, extra_docs=None, extra_mix=0.0, seed=0):
        self.factory, self.split, self.skip = factory, split, skip
        self.extra_docs, self.extra_mix, self.seed = extra_docs or [], extra_mix, seed
        self.count = skip

    def __iter__(self) -> Iterator[str]:
        rng = random.Random(self.seed + self.skip)
        skipped, epoch = 0, 0
        while True:
            produced = False
            for text in self.factory(epoch):
                produced = True
                is_val = zlib.crc32(text.encode("utf-8", "ignore")) % VAL_MOD == 0
                if (self.split == "val") != is_val:
                    continue
                if self.split == "val":
                    yield text
                    continue
                if skipped < self.skip:
                    skipped += 1
                    continue
                if self.extra_docs and rng.random() < self.extra_mix:
                    yield rng.choice(self.extra_docs)
                self.count += 1
                yield text
            if not produced:
                raise RuntimeError("Aucun document trouvé dans les sources de données.")
            if self.split == "val":
                return
            epoch += 1


def packed_batches(docs: Iterable[str], tokenizer, seq_len: int, micro_batch: int, tok_batch: int = 64):
    """Concatène les documents (séparés par EOS) et découpe en blocs de seq_len tokens."""
    eos = tokenizer.eos_token_id
    it = iter(docs)
    texts: list[str] = []
    buf: list[int] = []
    rows: list[list[int]] = []
    exhausted = False
    while True:
        while len(texts) < tok_batch and not exhausted:
            try:
                texts.append(next(it))
            except StopIteration:
                exhausted = True
        if texts:
            for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]:
                buf.extend(ids)
                buf.append(eos)
            texts = []
        while len(buf) >= seq_len:
            rows.append(buf[:seq_len])
            del buf[:seq_len]
            if len(rows) == micro_batch:
                yield torch.tensor(rows, dtype=torch.long)
                rows = []
        if exhausted:
            return


def build_val_batches(factory, tokenizer, seq_len: int, micro_batch: int, max_batches: int) -> list[torch.Tensor]:
    batches = list(itertools.islice(
        packed_batches(DocStream(factory, split="val"), tokenizer, seq_len, micro_batch), max_batches))
    if not batches:
        raise RuntimeError("Jeu de validation vide : fournissez plus de données ou réduisez --seq-len / --micro-batch.")
    return batches


# ----------------------------------------------------------------------------------
# Évaluation de la perte
# ----------------------------------------------------------------------------------
@torch.no_grad()
def eval_loss(model, batches: list[torch.Tensor], device: str) -> dict:
    model.eval()
    use_amp = device == "cuda"
    total, correct, n = 0.0, 0, 0
    for x in batches:
        x = x.to(device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(input_ids=x, use_cache=False).logits
        logits = logits[:, :-1].float()
        tgt = x[:, 1:]
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum").item()
        correct += (logits.argmax(-1) == tgt).sum().item()
        n += tgt.numel()
    loss = total / n
    return {"val_loss": loss, "val_ppl": math.exp(min(loss, 20.0)), "val_acc": correct / n, "val_tokens": n}


# ----------------------------------------------------------------------------------
# Tâches de code vérifiables
# ----------------------------------------------------------------------------------
PROMPT_PREFIX = "<|file_path|>solution.py\n<|code_block|>"


def _task(entry: str, doc: str, tests: str, solution: str = "") -> dict:
    header = f'def {entry}\n    """{doc}"""\n'
    return {"entry": entry.split("(")[0], "header": header, "prompt": PROMPT_PREFIX + header,
            "tests": tests, "solution": solution}


# Benchmark d'évaluation FIXE (familles différentes de celles de l'entraînement)
EVAL_TASKS = [
    _task("is_even(n):", "Return True if n is even.",
          "assert is_even(2) and is_even(0) and not is_even(7)"),
    _task("reverse_string(s):", "Return the string s reversed.",
          "assert reverse_string('abc') == 'cba' and reverse_string('') == ''"),
    _task("sum_list(xs):", "Return the sum of the numbers in xs.",
          "assert sum_list([1, 2, 3]) == 6 and sum_list([]) == 0"),
    _task("max_of_two(a, b):", "Return the larger of a and b.",
          "assert max_of_two(1, 2) == 2 and max_of_two(5, -1) == 5"),
    _task("count_vowels(s):", "Count the vowels (aeiou) in s.",
          "assert count_vowels('hello') == 2 and count_vowels('xyz') == 0"),
    _task("factorial(n):", "Return n factorial.",
          "assert factorial(0) == 1 and factorial(5) == 120"),
    _task("square_list(xs):", "Return a list with each item of xs squared.",
          "assert square_list([1, 2, 3]) == [1, 4, 9] and square_list([]) == []"),
    _task("is_palindrome(s):", "Return True if s reads the same backwards.",
          "assert is_palindrome('abba') and not is_palindrome('abc')"),
    _task("fizzbuzz_word(n):", "Return 'fizz' if n is divisible by 3, 'buzz' if by 5, else str(n).",
          "assert fizzbuzz_word(3) == 'fizz' and fizzbuzz_word(5) == 'buzz' and fizzbuzz_word(7) == '7'"),
    _task("list_unique(xs):", "Return the sorted list of unique items in xs.",
          "assert list_unique([3, 1, 3, 2, 1]) == [1, 2, 3]"),
]


def gen_train_tasks(n: int, seed: int) -> list[dict]:
    """Tâches paramétriques avec solution de référence fiable (utilisées pour l'amélioration)."""
    rng = random.Random(seed)
    letters = "abcdefgh"
    words = ["pre", "web", "dev", "app", "api", "css", "run", "foo"]
    tasks: dict[str, dict] = {}

    def add_const():
        k = rng.randint(1, 99)
        e = f"add_{k}"
        return _task(f"{e}(x):", f"Return x plus {k}.", f"assert {e}(0) == {k} and {e}(3) == {3 + k}",
                     f"    return x + {k}\n")

    def mul_const():
        k = rng.randint(2, 50)
        e = f"times_{k}"
        return _task(f"{e}(x):", f"Return x multiplied by {k}.", f"assert {e}(1) == {k} and {e}(3) == {3 * k}",
                     f"    return x * {k}\n")

    def clamp():
        lo = rng.randint(-20, 10)
        hi = lo + rng.randint(4, 40)
        mid = (lo + hi) // 2
        e = f"clamp_{abs(lo)}_{hi}" + ("n" if lo < 0 else "")
        return _task(f"{e}(x):", f"Clamp x between {lo} and {hi}.",
                     f"assert {e}({lo - 5}) == {lo} and {e}({hi + 5}) == {hi} and {e}({mid}) == {mid}",
                     f"    return max({lo}, min({hi}, x))\n")

    def repeat():
        k = rng.randint(2, 9)
        e = f"repeat_{k}"
        return _task(f"{e}(s):", f"Return s repeated {k} times.", f"assert {e}('ab') == 'ab' * {k}",
                     f"    return s * {k}\n")

    def first_n():
        k = rng.randint(1, 6)
        e = f"first_{k}"
        return _task(f"{e}(xs):", f"Return the first {k} items of xs.",
                     f"assert {e}(list(range(10))) == list(range({k}))", f"    return xs[:{k}]\n")

    def prefix():
        p = rng.choice(words)
        e = f"has_prefix_{p}"
        return _task(f"{e}(s):", f"Return True if s starts with '{p}'.",
                     f"assert {e}('{p}xyz') and not {e}('zz{p}')", f"    return s.startswith('{p}')\n")

    def count_char():
        c = rng.choice(letters)
        e = f"count_{c}"
        return _task(f"{e}(s):", f"Count how many times '{c}' appears in s.",
                     f"assert {e}('{c}{c}{c}zzz') == 3 and {e}('zzz') == 0", f"    return s.count('{c}')\n")

    def sum_above():
        t = rng.randint(0, 30)
        e = f"sum_above_{t}"
        return _task(f"{e}(xs):", f"Return the sum of items in xs greater than {t}.",
                     f"assert {e}([{t - 1}, {t}, {t + 1}, {t + 5}]) == {2 * t + 6} and {e}([]) == 0",
                     f"    return sum(x for x in xs if x > {t})\n")

    families = [add_const, mul_const, clamp, repeat, first_n, prefix, count_char, sum_above]
    attempts = 0
    while len(tasks) < n and attempts < n * 20:
        attempts += 1
        t = rng.choice(families)()
        tasks.setdefault(t["header"], t)
    return list(tasks.values())


def trim_completion(text: str) -> str:
    """Garde le corps de fonction : coupe aux tokens spéciaux et au premier retour à la colonne 0."""
    cut = text.find("<|")
    if cut != -1:
        text = text[:cut]
    out = []
    for line in text.split("\n"):
        if line.strip() and not line[0].isspace():
            break
        out.append(line)
    return "\n".join(out).rstrip() + "\n"


def run_tests(code: str, tests: str, timeout: float = 5.0) -> bool:
    """Exécute code+tests dans un sous-processus isolé (-I, dossier temporaire, timeout)."""
    program = code + "\n\n" + tests + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        try:
            r = subprocess.run([sys.executable, "-I", "-c", program], cwd=tmp, capture_output=True, timeout=timeout)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def syntax_ok(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


@torch.no_grad()
def sample_completions(model, tokenizer, prompt: str, n: int, max_new_tokens: int, temperature: float,
                       device: str) -> list[str]:
    model.eval()
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        out = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=temperature,
            top_p=0.95, max_new_tokens=max_new_tokens, num_return_sequences=n, use_cache=True,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    return [trim_completion(tokenizer.decode(o[ids.shape[1]:], skip_special_tokens=False)) for o in out]


def evaluate_tasks(model, tokenizer, tasks: list[dict], n_samples: int, max_new_tokens: int, temperature: float,
                   device: str) -> tuple[dict, list[tuple[dict, str]]]:
    """Retourne les métriques (pass@1 moyen, pass@any, syntaxe valide) et les (tâche, complétion) réussis."""
    passes, any_pass, syn, total = 0, 0, 0, 0
    verified: list[tuple[dict, str]] = []
    for t in tasks:
        comps = sample_completions(model, tokenizer, t["prompt"], n_samples, max_new_tokens, temperature, device)
        ok_here = False
        for c in comps:
            code = t["header"] + c
            total += 1
            syn += syntax_ok(code)
            if run_tests(code, t["tests"]):
                passes += 1
                if not ok_here:
                    verified.append((t, c))
                ok_here = True
        any_pass += ok_here
    return ({"pass@1": passes / max(total, 1), "pass@any": any_pass / max(len(tasks), 1),
             "syntax_ok": syn / max(total, 1), "samples": total}, verified)
