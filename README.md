# Modèle de code multilingue entraîné de zéro

LLM Llama 150M paramètres (GQA, RoPE, SwiGLU, RMSNorm), **sans aucun poids préentraîné tiers**, compatible Hugging Face / Soup.

## Pipeline
| Script | Rôle |
|---|---|
| `1_build_tokenizer.py` | tokenizer BPE byte-level (32 000 tokens) |
| `2_init_model.py` | initialisation du modèle |
| `3_verify.py` | vérifications avant entraînement |
| `4_pretrain.py` | préentraînement (fp32 + bf16, AdamW, cosinus, reprise, contrôleur anti-divergence) |
| `5_evaluate.py` | perte, perte par langage, benchmarks Python/JS, self-play |
| `6_improve_loop.py` | boucle entraîner → évaluer → décider → recommencer |
| `7_prepare_web_corpus.py` | corpus multilingue (29 catégories) avec hold-out par langage |
| `multilang.py` | évaluation par langage et benchmark JavaScript (Node.js) |
| `soup.yaml`, `soup-sft.yaml` | configs Soup (préentraînement / SFT) |

## Données
Voir `reports/SOURCES.md` : codeparrot/github-code-clean (licences permissives uniquement) et HuggingFaceM4/WebSight (CC-BY-4.0). Le corpus (≈6 Go) et les poids ne sont pas dans ce dépôt ; `7_prepare_web_corpus.py` les régénère.

## Résultats (perte par langage sur hold-out, fin de round)
Perte moyenne : 1,610 (R1) → 1,516 (R2) → 1,454 (R3). Détails dans `reports/eval_round*.json`.

## Lancer
```
python 7_prepare_web_corpus.py --out-dir ./data/multi --target-mb 6000
python 6_improve_loop.py --jsonl data/multi/corpus.jsonl --text-field text --model-dir ./mon-modele-multi-base \
  --out-dir ./runs/multi --holdout-dir data/multi/holdout --js-bench --rounds 10 --steps-per-round 2500
```
