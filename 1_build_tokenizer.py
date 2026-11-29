#!/usr/bin/env python3
"""
1_build_tokenizer.py
====================
Entraîne un tokenizer BPE byte-level spécialisé Code & Web et le sauvegarde dans
./mon-modele-dev-base (tokenizer.json + tokenizer_config.json + special_tokens_map.json).

Garanties :
  * len(tokenizer) == --vocab-size EXACTEMENT (multiple de 64, vérifié).
    Si le corpus est trop petit pour produire assez de merges BPE, le vocabulaire est
    complété par des tokens réservés <|reserved_N|> (utilisables plus tard sans toucher
    à la taille des embeddings).
  * Tokens spéciaux agents : <|im_start|>, <|im_end|>, <|thought|>, <|end_thought|>,
    <|tool_call|>, <|tool_result|>, <|file_path|>, <|code_block|>.
  * Template ChatML intégré (tokenizer.apply_chat_template), utilisé par `task: sft`.

Sources de corpus (combinables) :
  --data-dir DIR        parcourt récursivement les fichiers de code / web de DIR
  --hf-dataset NAME     dataset HuggingFace en streaming (ex: bigcode/the-stack-smol-xs)
  --jsonl FILE          fichier .jsonl avec un champ texte
  (aucune source)       petit corpus synthétique intégré -> uniquement pour tester le pipeline

Usage :
  python 1_build_tokenizer.py --data-dir ./mon_corpus --vocab-size 32000
  python 1_build_tokenizer.py            # test rapide avec corpus synthétique
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
from pathlib import Path
from typing import Iterator

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

OUTPUT_DIR = "./mon-modele-dev-base"

# ----------------------------------------------------------------------------------
# Tokens spéciaux (l'ordre définit les IDs : 0, 1, 2, ...)
# ----------------------------------------------------------------------------------
PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|im_end|>"  # la fin d'un tour ChatML sert aussi de fin de génération

AGENT_TOKENS = [
    "<|im_start|>",
    "<|im_end|>",
    "<|thought|>",
    "<|end_thought|>",
    "<|tool_call|>",
    "<|tool_result|>",
    "<|file_path|>",
    "<|code_block|>",
]
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN] + AGENT_TOKENS

CODE_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".html", ".htm", ".css", ".scss",
    ".sass", ".less", ".vue", ".svelte", ".json", ".yaml", ".yml", ".toml", ".md", ".sql",
    ".sh", ".bash", ".ps1", ".go", ".rs", ".java", ".kt", ".c", ".h", ".cpp", ".hpp", ".cs",
    ".php", ".rb", ".swift", ".dart", ".xml", ".svg", ".txt", ".ini", ".dockerfile",
}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".next", ".cache"}
MAX_FILE_BYTES = 2_000_000

# Template ChatML : <|im_start|>role\ncontenu<|im_end|>\n
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)

# Découpage pré-BPE adapté au code : chiffres isolés, indentations conservées, newlines à part.
PRETOKENIZE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


# ----------------------------------------------------------------------------------
# Sources de données
# ----------------------------------------------------------------------------------
def iter_directory(path: str) -> Iterator[str]:
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            p = Path(root) / name
            if p.suffix.lower() not in CODE_EXTENSIONS and name.lower() != "dockerfile":
                continue
            try:
                if p.stat().st_size > MAX_FILE_BYTES:
                    continue
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if text.strip():
                yield f"<|file_path|>{p.as_posix()}\n{text}"


def iter_jsonl(path: str, field: str) -> Iterator[str]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line).get(field)
            except json.JSONDecodeError:
                continue
            if isinstance(value, str) and value.strip():
                yield value


def iter_hf_dataset(name: str, split: str, field: str, limit: int) -> Iterator[str]:
    from datasets import load_dataset  # import tardif : dépendance optionnelle

    ds = load_dataset(name, split=split, streaming=True)
    for row in itertools.islice(ds, limit):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            yield value


def synthetic_corpus(n_docs: int = 4000, seed: int = 0) -> Iterator[str]:
    """Corpus minuscule généré à la volée. NE PAS utiliser pour un vrai entraînement."""
    rng = random.Random(seed)
    nouns = ["user", "order", "product", "cart", "invoice", "session", "token", "post", "comment", "image"]
    verbs = ["get", "create", "update", "delete", "fetch", "render", "validate", "parse", "load", "save"]
    colors = ["#0f172a", "#38bdf8", "#f8fafc", "#22c55e", "#ef4444", "#a855f7", "#f59e0b"]

    def py() -> str:
        n, v = rng.choice(nouns), rng.choice(verbs)
        return (
            f"import os\nfrom typing import Optional\n\n\nclass {n.title()}Service:\n"
            f"    def __init__(self, db, limit: int = {rng.randint(1, 500)}):\n        self.db = db\n        self.limit = limit\n\n"
            f"    def {v}_{n}(self, {n}_id: int) -> Optional[dict]:\n"
            f"        if {n}_id <= 0:\n            raise ValueError('invalid id: %d' % {n}_id)\n"
            f"        row = self.db.query('SELECT * FROM {n}s WHERE id = ?', {n}_id)\n"
            f"        return dict(row) if row else None\n"
        )

    def js() -> str:
        n, v = rng.choice(nouns), rng.choice(verbs)
        return (
            f"export async function {v}{n.title()}(id) {{\n  const res = await fetch(`/api/{n}s/${{id}}`);\n"
            f"  if (!res.ok) throw new Error(`HTTP ${{res.status}}`);\n  const data = await res.json();\n"
            f"  return data.items.map((x) => ({{ ...x, index: {rng.randint(0, 99)} }}));\n}}\n"
        )

    def ts() -> str:
        n = rng.choice(nouns)
        return (
            f"interface {n.title()} {{\n  id: number;\n  name: string;\n  createdAt: Date;\n}}\n\n"
            f"export const use{n.title()}s = (): {n.title()}[] => {{\n  const [items, setItems] = useState<{n.title()}[]>([]);\n"
            f"  useEffect(() => {{ load{n.title()}s().then(setItems); }}, []);\n  return items;\n}};\n"
        )

    def html() -> str:
        n = rng.choice(nouns)
        return (
            f"<!DOCTYPE html>\n<html lang=\"fr\">\n<head>\n  <meta charset=\"UTF-8\">\n"
            f"  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n"
            f"  <title>{n.title()} dashboard</title>\n  <link rel=\"stylesheet\" href=\"styles.css\">\n</head>\n<body>\n"
            f"  <header class=\"navbar\"><a href=\"/\">Accueil</a><a href=\"/{n}s\">{n.title()}s</a></header>\n"
            f"  <main id=\"app\"><h1>Bienvenue</h1><button class=\"btn btn-primary\" onclick=\"load()\">Charger</button></main>\n"
            f"  <script src=\"main.js\" defer></script>\n</body>\n</html>\n"
        )

    def css() -> str:
        c1, c2 = rng.choice(colors), rng.choice(colors)
        return (
            f":root {{\n  --bg: {c1};\n  --fg: {c2};\n  --radius: {rng.randint(2, 24)}px;\n}}\n\n"
            f".btn {{\n  display: inline-flex;\n  align-items: center;\n  padding: {rng.randint(4, 16)}px {rng.randint(8, 32)}px;\n"
            f"  background: var(--bg);\n  color: var(--fg);\n  border-radius: var(--radius);\n  transition: transform .2s ease;\n}}\n\n"
            f"@media (max-width: {rng.choice([480, 640, 768, 1024])}px) {{\n  .navbar {{ flex-direction: column; }}\n}}\n"
        )

    def chat() -> str:
        n, v = rng.choice(nouns), rng.choice(verbs)
        return (
            f"<|im_start|>user\nÉcris une fonction pour {v} un {n}.<|im_end|>\n"
            f"<|im_start|>assistant\n<|thought|>Je dois écrire une fonction simple.<|end_thought|>\n"
            f"<|file_path|>src/{n}.py\n<|code_block|>def {v}_{n}(x):\n    return x\n<|im_end|>\n"
        )

    makers = [py, js, ts, html, css, chat]
    for _ in range(n_docs):
        yield rng.choice(makers)()


def build_corpus(args: argparse.Namespace) -> Iterator[str]:
    sources: list[Iterator[str]] = []
    if args.data_dir:
        sources.append(iter_directory(args.data_dir))
    if args.jsonl:
        sources.append(iter_jsonl(args.jsonl, args.text_field))
    if args.hf_dataset:
        sources.append(iter_hf_dataset(args.hf_dataset, args.hf_split, args.text_field, args.hf_limit))
    if not sources:
        print("[!] Aucune source fournie : corpus SYNTHETIQUE (test du pipeline uniquement).", file=sys.stderr)
        sources.append(synthetic_corpus())
    return itertools.chain.from_iterable(sources)


# ----------------------------------------------------------------------------------
# Construction du tokenizer
# ----------------------------------------------------------------------------------
def build_tokenizer(corpus: Iterator[str], vocab_size: int) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(byte_fallback=False))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(PRETOKENIZE_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # les 256 octets -> aucun <unk>
        show_progress=True,
    )
    tokenizer.train_from_iterator(corpus, trainer=trainer)

    # Complète jusqu'à la taille EXACTE avec des tokens réservés (embeddings déjà dimensionnés).
    missing = vocab_size - tokenizer.get_vocab_size()
    if missing > 0:
        print(f"[i] Vocabulaire BPE: {tokenizer.get_vocab_size()} < {vocab_size} -> "
              f"ajout de {missing} tokens <|reserved_N|>.")
        reserved = [AddedToken(f"<|reserved_{i}|>", special=True, normalized=False) for i in range(missing)]
        tokenizer.add_special_tokens(reserved)
    elif missing < 0:
        raise RuntimeError("Le vocabulaire dépasse vocab_size, ce qui ne devrait pas arriver.")
    return tokenizer


def wrap_and_save(tokenizer: Tokenizer, output_dir: str, model_max_length: int) -> PreTrainedTokenizerFast:
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token=BOS_TOKEN,
        eos_token=EOS_TOKEN,
        pad_token=PAD_TOKEN,
        unk_token=None,
        additional_special_tokens=[t for t in AGENT_TOKENS if t != EOS_TOKEN],
        model_max_length=model_max_length,
        model_input_names=["input_ids", "attention_mask"],  # pas de token_type_ids (Llama n'en veut pas)
        clean_up_tokenization_spaces=False,
        padding_side="right",
    )
    fast.chat_template = CHAT_TEMPLATE
    os.makedirs(output_dir, exist_ok=True)
    fast.save_pretrained(output_dir)

    # Compatibilité transformers 4.x et 5.x : transformers 5 écrit "TokenizersBackend", classe
    # inconnue des versions 4.x (celles qu'installe Soup). PreTrainedTokenizerFast existe partout.
    cfg_path = Path(output_dir) / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return fast


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", default=OUTPUT_DIR)
    ap.add_argument("--vocab-size", type=int, default=32000, help="Doit être un multiple de 64.")
    ap.add_argument("--model-max-length", type=int, default=16384)
    ap.add_argument("--data-dir", help="Dossier de code / web à parcourir récursivement.")
    ap.add_argument("--jsonl", help="Fichier .jsonl contenant un champ texte.")
    ap.add_argument("--hf-dataset", help="Dataset HuggingFace (streaming).")
    ap.add_argument("--hf-split", default="train")
    ap.add_argument("--hf-limit", type=int, default=200_000, help="Nombre max de lignes lues du dataset HF.")
    ap.add_argument("--text-field", default="content", help="Nom du champ texte (jsonl / HF).")
    args = ap.parse_args()

    if args.vocab_size % 64 != 0:
        sys.exit(f"vocab_size={args.vocab_size} n'est pas un multiple de 64.")
    if args.vocab_size < len(SPECIAL_TOKENS) + 256:
        sys.exit("vocab_size trop petit (minimum 512 conseillé).")

    tokenizer = build_tokenizer(build_corpus(args), args.vocab_size)
    fast = wrap_and_save(tokenizer, args.output_dir, args.model_max_length)

    # Vérifications finales
    assert len(fast) == args.vocab_size, (len(fast), args.vocab_size)
    assert len(fast) % 64 == 0
    sample = "<|im_start|>user\nCrée une page HTML.<|im_end|>\n<|file_path|>index.html\n<|code_block|><h1>Salut</h1>"
    ids = fast(sample, add_special_tokens=False)["input_ids"]
    assert fast.decode(ids) == sample, "Aller-retour encode/decode non fidèle."
    for tok in AGENT_TOKENS:
        assert len(fast.encode(tok, add_special_tokens=False)) == 1, f"{tok} n'est pas un token unique."

    print(f"[OK] Tokenizer sauvegardé dans {args.output_dir}")
    print(f"     len(tokenizer) = {len(fast)} (multiple de 64)")
    print(f"     pad={fast.pad_token_id} bos={fast.bos_token_id} eos={fast.eos_token_id}")


if __name__ == "__main__":
    main()
