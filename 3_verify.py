#!/usr/bin/env python3
"""
3_verify.py
===========
Vérifie que ./mon-modele-dev-base est chargeable via AutoModelForCausalLM, cohérent avec
son tokenizer, et qu'il génère des tokens sans erreur.

Note : le modèle est initialisé aléatoirement, la sortie générée est donc du bruit.
Ce test valide la plomberie (fichiers, tailles, dtype, chat template, génération), pas la qualité.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "./mon-modele-dev-base"
REQUIRED_FILES = ["model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"]


def check(cond: bool, msg: str) -> None:
    print(("[OK]  " if cond else "[FAIL] ") + msg)
    if not cond:
        sys.exit(1)


def main() -> None:
    root = Path(MODEL_DIR)
    for name in REQUIRED_FILES:
        check((root / name).exists(), f"fichier présent : {name}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    model.to(device).eval()

    cfg = model.config
    check(cfg.model_type == "llama", f"architecture llama (layers={cfg.num_hidden_layers}, "
                                     f"heads={cfg.num_attention_heads}, kv_heads={cfg.num_key_value_heads})")
    check(len(tokenizer) == cfg.vocab_size, f"len(tokenizer) == config.vocab_size == {cfg.vocab_size}")
    check(cfg.vocab_size % 64 == 0, "vocab_size multiple de 64")
    check(model.get_input_embeddings().weight.shape[0] == cfg.vocab_size, "taille des embeddings cohérente")
    check(cfg.max_position_embeddings >= 8192, f"contexte étendu : {cfg.max_position_embeddings} tokens")
    check(cfg.num_key_value_heads < cfg.num_attention_heads, "GQA actif")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"      {n_params / 1e6:.1f} M paramètres, device={device}")

    # Tokens spéciaux : un seul id chacun
    for tok in ["<|im_start|>", "<|im_end|>", "<|thought|>", "<|end_thought|>",
                "<|tool_call|>", "<|tool_result|>", "<|file_path|>", "<|code_block|>"]:
        check(len(tokenizer.encode(tok, add_special_tokens=False)) == 1, f"token spécial unique : {tok}")

    # Chat template ChatML
    messages = [
        {"role": "system", "content": "Tu es un assistant de développement web."},
        {"role": "user", "content": "Crée un bouton HTML."},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    check(prompt.endswith("<|im_start|>assistant\n"), "chat template ChatML valide")

    # Perte initiale ~ ln(vocab) pour un modèle aléatoire
    batch = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        out = model(**batch, labels=batch["input_ids"])
    expected = math.log(cfg.vocab_size)
    check(torch.isfinite(out.loss).item(), f"perte finie : {out.loss.item():.2f} (ln(vocab) = {expected:.2f})")

    # Génération
    torch.manual_seed(0)
    with torch.no_grad():
        generated = model.generate(
            **batch,
            max_new_tokens=32,
            do_sample=True,
            temperature=0.8,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = generated[0, batch["input_ids"].shape[1]:]
    check(new_tokens.numel() > 0, f"{new_tokens.numel()} tokens générés sans erreur")
    check(int(new_tokens.max()) < cfg.vocab_size, "ids générés dans le vocabulaire")
    print("      aperçu :", repr(tokenizer.decode(new_tokens, skip_special_tokens=False)[:120]))

    print("\n[OK] ./mon-modele-dev-base est prêt pour Soup.")


if __name__ == "__main__":
    main()
