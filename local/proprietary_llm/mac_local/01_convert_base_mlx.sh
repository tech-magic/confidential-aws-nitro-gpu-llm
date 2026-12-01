#!/usr/bin/env bash
set -euo pipefail

mkdir -p ./models

# Ensure full snapshot metadata (.gitattributes, README.md) is present in HF cache
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("unsloth/Meta-Llama-3.1-8B-Instruct")'

# Converts unquantized Llama-3.1-8B-Instruct into native 4-bit MLX format for QLoRA
mlx_lm.convert \
  --hf-path unsloth/Meta-Llama-3.1-8B-Instruct \
  --mlx-path ./models/llama3-8b-awq-mlx-4bit \
  -q --q-bits 4

echo "Base MLX model saved to ./models/llama3-8b-awq-mlx-4bit"