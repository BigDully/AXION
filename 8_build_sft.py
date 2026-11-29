#!/usr/bin/env python3
"""
8_build_sft.py — fabrique le jeu de données SFT (consigne -> code) SANS aucun modèle tiers :
les paires viennent de TON corpus (code sous licence permissive) :
  * fonction + son docstring / commentaire de documentation  ->  "Écris la fonction qui ... " / code
  * tâches synthétiques vérifiables (common.gen_train_tasks) et solutions auto-générées vérifiées par tests
Décontamination : tout exemple dont la description recoupe HumanEval / MBPP est écarté.

Sortie : data/sft_code.jsonl  ({"messages":[user, assistant], "lang":...}) + data/sft_code.stats.json
Usage  : python 8_build_sft.py --corpus data/multi/corpus.jsonl --max-examples 150000
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import textwrap
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

QUOTAS = {"python": .30, "javascript": .12, "typescript": .08, "java": .10, "csharp": .07, "cpp": .06, "c": .04,
          "go": .06, "rust": .06, "php": .05, "ruby": .03, "scala": .03}
EXT = {".py": "python", ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".ts": "typescript",
       ".tsx": "typescript", ".java": "java", ".cs": "csharp", ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp",
       ".cxx": "cpp", ".hpp": "cpp", ".go": "go", ".rs": "rust", ".php": "php", ".rb": "ruby", ".scala": "scala"}
LANG_NAME = {"python": "Python", "javascript": "JavaScript", "typescript": "TypeScript", "java": "Java",
             "csharp": "C#", "cpp": "C++", "c": "C", "go": "Go", "rust": "Rust", "php": "PHP", "ruby": "Ruby",
             "scala": "Scala"}
OUT_EXT = {"python": "py", "javascript": "js", "typescript": "ts", "java": "java", "csharp": "cs", "cpp": "cpp",
           "c": "c", "go": "go", "rust": "rs", "php": "php", "ruby": "rb", "scala": "scala"}
BAD_DOC = re.compile(r"(copyright|license|licen[cs]e|todo|fixme|auto[- ]?generated|http[s]?://|@author|deprecated)", re.I)
CONTROL = re.compile(r"^\s*(if|for|while|switch|else|catch|try|do|return|class|interface|struct|enum|namespace|"
                     r"using|import|package|trait|object|impl|mod|use|new)\b")


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def bench_blob() -> str:
    parts = []
    d = HERE / "data" / "bench"
    for f, cols in (("humaneval.parquet", ("prompt",)), ("mbpp_sanitized_test.parquet", ("prompt",))):
        if (d / f).exists():
            df = pd.read_parquet(d / f)
            for c in cols:
                parts += [norm(x) for x in df[c]]
    return " | ".join(parts)


def clean_doc(doc: str) -> str | None:
    doc = re.split(r"\n\s*(:param|@param|Args:|Arguments:|Parameters|Returns?:|@return|Raises:|Example)", doc.strip(),
                   maxsplit=1)[0]
    doc = re.sub(r"\s+", " ", doc).strip()
    if not (20 <= len(doc) <= 300) or BAD_DOC.search(doc):
        return None
    if not doc[0].isalpha():
        return None
    letters = sum(c.isalpha() or c == " " for c in doc)
    if letters / len(doc) < 0.85 or not doc.isascii() and sum(ord(c) > 127 for c in doc) > 3:
        return None
    return doc


# ----------------------------------------------------------------------------------------- Python
def extract_python(text: str):
    if len(text) > 150_000:
        return
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return
    lines = text.split("\n")
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name.startswith(("test", "_")):
            continue
        if not node.body or not isinstance(node.body[0], ast.Expr) or not isinstance(
                getattr(node.body[0], "value", None), ast.Constant) or not isinstance(node.body[0].value.value, str):
            continue
        doc = clean_doc(ast.get_docstring(node) or "")
        if not doc or len(node.body) < 2:
            continue
        start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
        d0 = node.body[0]
        code_doc = "\n".join(lines[start:node.end_lineno])
        code_nodoc = "\n".join(lines[start:d0.lineno - 1] + lines[d0.end_lineno:node.end_lineno])
        if not (3 <= code_nodoc.count("\n") + 1 <= 60) or len(code_doc) > 3000:
            continue
        try:
            ast.parse(code_nodoc)
        except SyntaxError:
            continue
        header = " ".join(l.strip() for l in lines[node.lineno - 1:d0.lineno - 1])[:200]
        yield node.name, doc, code_nodoc, code_doc, header


# ----------------------------------------------------------------------------------------- accolades
def match_braces(lines: list[str], start: int, max_lines: int = 70):
    depth, seen = 0, False
    for i in range(start, min(len(lines), start + max_lines)):
        for ch in lines[i]:
            if ch == "{":
                depth += 1
                seen = True
            elif ch == "}":
                depth -= 1
        if seen and depth == 0:
            return i
        if depth < 0:
            return None
    return None


def doc_from_block(c: str) -> str:
    c = re.sub(r"^\s*/\*+|\*+/\s*$", "", c.strip())
    c = "\n".join(re.sub(r"^\s*\*? ?", "", l) for l in c.split("\n"))
    return c


def extract_brace(text: str, lang: str):
    if len(text) > 200_000:
        return
    lines = text.split("\n")
    i, n = 0, len(lines)
    while i < n:
        s = lines[i].strip()
        doc_lines: list[str] = []
        j = i
        if s.startswith("/**"):
            block = []
            while j < n:
                block.append(lines[j])
                if "*/" in lines[j]:
                    break
                j += 1
            else:
                return
            doc_lines = doc_from_block("\n".join(block)).split("\n")
            j += 1
        elif s.startswith(("///", "//")) and not s.startswith("////"):
            while j < n and lines[j].strip().startswith("//"):
                doc_lines.append(lines[j].strip().lstrip("/").strip())
                j += 1
        else:
            i += 1
            continue
        i = max(j, i + 1)
        k = j
        if k >= n or not lines[k].strip():
            continue  # le commentaire doit toucher la fonction
        while k < n and lines[k].strip().startswith(("@", "#[")):
            k += 1
        if k >= n:
            return
        sig_lines, m = [], k
        while m < min(n, k + 6):
            sig_lines.append(lines[m])
            if "{" in lines[m]:
                break
            m += 1
        else:
            continue
        sig = " ".join(l.strip() for l in sig_lines)
        first = lines[k].strip()
        if CONTROL.match(first) or "(" not in sig or ";" in sig.split("{")[0]:
            continue
        if lang == "go" and not first.startswith("func "):
            continue
        if lang == "rust" and not re.match(r"(pub(\([^)]*\))?\s+)?(async\s+)?(const\s+)?(unsafe\s+)?fn\s", first):
            continue
        if lang in ("javascript", "typescript") and not re.match(
                r"(export\s+)?(default\s+)?(async\s+)?function\b|(export\s+)?(const|let)\s+\w+\s*=\s*(async\s*)?"
                r"(\([^)]*\)|\w+)\s*(:[^=]+)?=>", first) and not (lang == "typescript" and re.match(
                r"(public\s+|private\s+|protected\s+|static\s+|async\s+)+\w+\s*\(", first)):
            continue
        if lang == "scala" and not re.search(r"\bdef\s", first):
            continue
        if lang == "php" and "function" not in first:
            continue
        end = match_braces(lines, m)
        if end is None or not (4 <= end - k + 1 <= 70):
            continue
        mm = re.search(r"(\w+)\s*(?:<[^>(]*>)?\s*\(", sig) if lang != "rust" else re.search(r"fn\s+(\w+)", sig)
        if not mm:
            continue
        name = mm.group(1)
        prefix = sig[:sig.index("(")]
        if lang in ("java", "csharp", "cpp", "c", "typescript") and (
                len(prefix.split()) < 2 or "." in prefix or "=" in prefix):
            continue
        if name == "main" or name.startswith(("test", "Test")) or name in ("if", "for", "while", "switch", "function"):
            continue
        doc = clean_doc("\n".join(doc_lines))
        if not doc:
            continue
        code = textwrap.dedent("\n".join(lines[k:end + 1])).rstrip()
        if len(code) > 3000:
            continue
        yield name, doc, code, code, sig[:200]


def extract_ruby(text: str):
    if len(text) > 150_000:
        return
    lines = text.split("\n")
    for i, l in enumerate(lines):
        mm = re.match(r"^(\s*)def\s+(\w+[?!]?)", l)
        if not mm or i == 0 or not lines[i - 1].strip().startswith("#"):
            continue
        a = i - 1
        while a > 0 and lines[a - 1].strip().startswith("#"):
            a -= 1
        doc = clean_doc(" ".join(x.strip().lstrip("#").strip() for x in lines[a:i]))
        end = next((j for j in range(i + 1, min(len(lines), i + 60))
                    if re.match(rf"^{mm.group(1)}end\b", lines[j])), None)
        if not doc or end is None or end - i + 1 < 4:
            continue
        code = textwrap.dedent("\n".join(lines[i:end + 1])).rstrip()
        yield mm.group(2), doc, code, code, l.strip()[:200]


EXTRACT = {"python": extract_python, "ruby": lambda t: extract_ruby(t)}


# ----------------------------------------------------------------------------------------- consignes
def make_instruction(rng: random.Random, lang: str, name: str, doc: str, header: str) -> str:
    L = LANG_NAME[lang]
    d = doc if doc.endswith((".", "!", "?")) else doc + "."
    low = d[0].lower() + d[1:]
    return rng.choice([
        f"Write a {L} function `{name}`. {d}",
        f"Implement the following {L} function: `{header}`\n{d}",
        f"Write a {L} function named `{name}` that {low}",
        f"Écris en {L} la fonction `{name}`. {d}",
        f"Écris une fonction {L} `{name}` : {d}",
        f"{d}\nDonne le code {L} de `{name}`.",
    ])


def answer(lang: str, code: str) -> str:
    return f"<|file_path|>solution.{OUT_EXT[lang]}\n<|code_block|>{code.rstrip()}\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="data/multi/corpus.jsonl")
    ap.add_argument("--out", default="data/sft_code.jsonl")
    ap.add_argument("--max-examples", type=int, default=150_000)
    ap.add_argument("--scan-mb", type=int, default=2500, help="Mo du corpus à parcourir au maximum.")
    ap.add_argument("--keep-doc-frac", type=float, default=0.2, help="Part des exemples Python qui gardent le docstring.")
    ap.add_argument("--selfplay-file", default="data/self_improve_multi.jsonl")
    ap.add_argument("--synthetic", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    blob = bench_blob()
    print(f"[i] décontamination : {len(blob)} caractères de benchmarks")

    quota = {k: int(args.max_examples * v) for k, v in QUOTAS.items()}
    got: Counter = Counter()
    examples: list[dict] = []
    seen_doc, seen_code = set(), set()
    skipped = Counter()
    scanned = 0
    with open(args.corpus, encoding="utf-8") as f:
        for ln, line in enumerate(f):
            scanned += len(line)
            if scanned > args.scan_mb * 1_000_000 or all(got[k] >= quota[k] for k in quota):
                break
            try:
                text = json.loads(line)["text"]
            except (json.JSONDecodeError, KeyError):
                continue
            if not text.startswith("<|file_path|>"):
                continue
            path, _, body = text[len("<|file_path|>"):].partition("\n")
            lang = EXT.get(Path(path).suffix.lower())
            if not lang or got[lang] >= quota[lang]:
                continue
            gen = EXTRACT[lang](body) if lang in EXTRACT else extract_brace(body, lang)
            for name, doc, code_nodoc, code_doc, header in gen:
                if got[lang] >= quota[lang]:
                    break
                nd = norm(doc)
                if nd[:50] in blob:
                    skipped["benchmark"] += 1
                    continue
                h = hashlib.md5(norm(code_nodoc).encode()).hexdigest()
                if nd in seen_doc or h in seen_code:
                    skipped["doublon"] += 1
                    continue
                seen_doc.add(nd)
                seen_code.add(h)
                code = code_doc if lang == "python" and rng.random() < args.keep_doc_frac else code_nodoc
                examples.append({"lang": lang, "messages": [
                    {"role": "user", "content": make_instruction(rng, lang, name, doc, header)},
                    {"role": "assistant", "content": answer(lang, code)}]})
                got[lang] += 1
            if ln % 20000 == 0:
                print(f"[scan] {scanned / 1e6:.0f} Mo | {sum(got.values())} exemples | "
                      + " ".join(f"{k}:{v}" for k, v in got.most_common(6)), flush=True)

    # --- tâches synthétiques vérifiables + auto-génération vérifiée (Python)
    import common

    n_syn = 0
    for t in common.gen_train_tasks(args.synthetic, seed=args.seed + 7):
        mm = re.search(r'"""(.*?)"""', t["header"], re.S)
        if not (mm and t["solution"]):
            continue
        examples.append({"lang": "python", "messages": [
            {"role": "user", "content": f"Write a Python function `{t['entry']}`. {mm.group(1)}"},
            {"role": "assistant", "content": answer("python", t["header"] + t["solution"])}]})
        n_syn += 1
    n_self = 0
    sp = Path(args.selfplay_file)
    if sp.exists():
        for doc in common.load_extra_docs(str(sp)):
            body = doc.split("<|code_block|>", 1)[-1]
            mm = re.search(r'def (\w+)\(.*?\):\n    """(.*?)"""\n', body, re.S)
            if mm:
                examples.append({"lang": "python", "messages": [
                    {"role": "user", "content": f"Write a Python function `{mm.group(1)}`. {mm.group(2)}"},
                    {"role": "assistant", "content": "<|file_path|>solution.py\n<|code_block|>" + body}]})
                n_self += 1

    rng.shuffle(examples)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for e in examples:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    stats = {"total": len(examples), "par_langage": dict(Counter(e["lang"] for e in examples)),
             "synthetiques": n_syn, "autogeneres_verifies": n_self, "ecartes": dict(skipped),
             "mo_parcourus": round(scanned / 1e6)}
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[ok]", json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
