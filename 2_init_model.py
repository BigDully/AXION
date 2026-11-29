#!/usr/bin/env python3
"""
2_init_model.py
===============
Crée un LlamaForCausalLM (RoPE, SwiGLU, RMSNorm, GQA) initialisé aléatoirement,
dimensionné sur le tokenizer de ./mon-modele-dev-base, et le sauvegarde en bfloat16
au format safetensors (model.safetensors + config.json + generation_config.json).

Lancer d'abord 1_build_tokenizer.py.

Usage :
  python 2_init_model.py                  # preset 150m
  python 2_init_model.py --preset 350m
  python 2_init_model.py --preset 1b --max-position-embeddings 16384
  python 2_init_model.py --dtype float16

Passer à 1B / 3B : changer simplement --preset (les valeurs sont dans PRESETS ci-dessous).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import AutoTokenizer, GenerationConfig, LlamaConfig, LlamaForCausalLM

OUTPUT_DIR = "./mon-modele-dev-base"

# ----------------------------------------------------------------------------------
# Presets. head_dim = hidden_size / num_attention_heads (toujours 64 ou 128 ici).
# GQA : num_key_value_heads < num_attention_heads (groupes de 3 à 4 têtes Q par tête KV)
#       -> KV-cache 3-4x plus petit, indispensable pour les contextes 8k-16k.
# Le nombre exact de paramètres est affiché à l'exécution.
# ----------------------------------------------------------------------------------
PRESETS = {
    # "tiny" : uniquement pour tester les scripts en quelques secondes (CPU).
    "tiny": dict(hidden_size=128, intermediate_size=344, num_hidden_layers=2,
                 num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True),
    #            hidden  inter  layers  heads  kv_heads  tie_emb
    "150m": dict(hidden_size=768, intermediate_size=2048, num_hidden_layers=20,
                 num_attention_heads=12, num_key_value_heads=4, tie_word_embeddings=True),
    "350m": dict(hidden_size=1024, intermediate_size=3584, num_hidden_layers=24,
                 num_attention_heads=16, num_key_value_heads=4, tie_word_embeddings=True),
    "1b": dict(hidden_size=2048, intermediate_size=8192, num_hidden_layers=16,
               num_attention_heads=32, num_key_value_heads=8, tie_word_embeddings=True),
    "3b": dict(hidden_size=3072, intermediate_size=8192, num_hidden_layers=28,
               num_attention_heads=24, num_key_value_heads=8, tie_word_embeddings=True),
}

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16}


@contextmanager
def default_dtype(dtype: torch.dtype):
    """Initialise directement en bf16/fp16 (évite un pic mémoire fp32 pour 1B/3B)."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def build_config(preset: str, vocab_size: int, max_pos: int, rope_theta: float, tokenizer) -> LlamaConfig:
    return LlamaConfig(
        vocab_size=vocab_size,                 # == len(tokenizer), multiple de 64
        max_position_embeddings=max_pos,       # 8192 ou 16384
        hidden_act="silu",                     # SwiGLU = gate_proj * silu + up_proj + down_proj
        rms_norm_eps=1e-5,                     # RMSNorm
        rope_theta=rope_theta,                 # grand theta pour les longs contextes
        attention_bias=False,
        mlp_bias=False,
        attention_dropout=0.0,
        initializer_range=0.02,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        **PRESETS[preset],
    )


def scaled_residual_init(model: LlamaForCausalLM, config: LlamaConfig) -> None:
    """Init type GPT-2/Llama : les projections de sortie des blocs sont réduites de 1/sqrt(2L)."""
    std = config.initializer_range / math.sqrt(2 * config.num_hidden_layers)
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.o_proj.weight.normal_(0.0, std)
            layer.mlp.down_proj.weight.normal_(0.0, std)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="150m")
    ap.add_argument("--output-dir", default=OUTPUT_DIR)
    ap.add_argument("--dtype", choices=sorted(DTYPES), default="bfloat16")
    ap.add_argument("--max-position-embeddings", type=int, default=16384, choices=[8192, 16384, 32768])
    ap.add_argument("--rope-theta", type=float, default=500000.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dtype = DTYPES[args.dtype]

    tokenizer = AutoTokenizer.from_pretrained(args.output_dir)
    vocab_size = len(tokenizer)
    if vocab_size % 64 != 0:
        sys.exit(f"len(tokenizer)={vocab_size} n'est pas un multiple de 64. Relancez 1_build_tokenizer.py.")

    config = build_config(args.preset, vocab_size, args.max_position_embeddings, args.rope_theta, tokenizer)
    assert config.hidden_size % config.num_attention_heads == 0
    assert config.num_attention_heads % config.num_key_value_heads == 0

    print(f"[i] Création du modèle '{args.preset}' ({args.dtype}), vocab={vocab_size}, "
          f"contexte={config.max_position_embeddings}")
    with default_dtype(dtype):
        model = LlamaForCausalLM(config)
    scaled_residual_init(model, config)
    model = model.to(dtype)  # garantit le dtype final pour config.json / safetensors

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[i] Paramètres : {n_params / 1e6:.1f} M "
          f"(embeddings {vocab_size * config.hidden_size / 1e6:.1f} M, "
          f"têtes Q/KV = {config.num_attention_heads}/{config.num_key_value_heads})")

    model.generation_config = GenerationConfig(
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        do_sample=True,
        temperature=0.2,
        top_p=0.95,
        max_new_tokens=512,
    )

    # Le tokenizer est déjà dans output_dir (étape 1) : on ne le réécrit pas.
    model.save_pretrained(args.output_dir, safe_serialization=True)

    # Compatibilité transformers 4.x (clé "torch_dtype") et 5.x (clé "dtype") : on écrit les deux.
    cfg_path = Path(args.output_dir) / "config.json"
    cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_json["torch_dtype"] = args.dtype
    cfg_json["dtype"] = args.dtype
    cfg_path.write_text(json.dumps(cfg_json, indent=2), encoding="utf-8")
    print(f"[OK] Modèle sauvegardé dans {args.output_dir} (model.safetensors, config.json)")


if __name__ == "__main__":
    main()
