# Copyright 2026 Wimal Perera (Bodiyabaduge Wimal Sathyajith Perera)
# Contact: wipelk41@gmail.com | wimal.perera@live.vu.edu.au
# LinkedIn: https://www.linkedin.com/in/wimalperera/
# Supported by: Institute for Sustainable Industries and Liveable Cities (ISILC), Victoria University, Melbourne, Australia
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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