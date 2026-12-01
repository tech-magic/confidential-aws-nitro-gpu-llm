# Proprietary Healthcare LLM — Weekly QLoRA Rotation Pipeline

End-to-end pipeline inside `proprietary_llm/` to adapt **`hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4`** into a proprietary healthcare-tuned checkpoint on an **Apple M1 MacBook (32 GB Unified Memory)** using `mlx-lm`, evaluate clinical and general reasoning accuracy, and rotate weights statelessly every week.

## Repository Structure

```text
proprietary_llm/
├── README.md
├── requirements-mac.txt
├── configs/
│   └── lora_template.yaml
└── mac_local/
    ├── 01_convert_base_mlx.sh
    ├── 02_prepare_dataset.py
    ├── 03_evaluate_models.py
    └── 04_weekly_rotate_local.py
```

## Architecture Overview

1. **Base Conversion (`mac_local/01_convert_base_mlx.sh`):**
   * Converts `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` into `./models/llama3-8b-awq-mlx-4bit`.
2. **Dataset Preparation (`mac_local/02_prepare_dataset.py`):**
   * Builds a fresh, seed-randomized healthcare + 10% general instruction split (`AlpaCare-MedInstruct-52k`, `PubMedQA`, `medical_meadow_medical_flashcards`, `alpaca`) into `train.jsonl` and `valid.jsonl`.
3. **QLoRA Training & FP16 Export (`configs/lora_template.yaml`):**
   * Trains LoRA adapters across all 7 linear projections (`q, k, v, o, gate, up, down`) in all 32 transformer blocks and fuses them with `--dequantize` into a Hugging Face FP16 `safetensors` checkpoint (`merged_fp16`).
4. **Evaluation & Automated Weekly Rotation (`mac_local/03_evaluate_models.py`, `mac_local/04_weekly_rotate_local.py`):**
   * Gates release promotion on MedQA accuracy, general reasoning retention, and L2 weight shift vs. both the base model and the prior week's release.

## Phase 1: Setup & Initial Run on Apple M1 MacBook (32 GB)

From the `proprietary_llm/` root directory:

### 1. Install Dependencies

```bash
cd proprietary_llm
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-mac.txt
```

### 2. Convert Base Model to MLX Format

```bash
chmod +x mac_local/01_convert_base_mlx.sh
./mac_local/01_convert_base_mlx.sh
```

### 3. Manual Single Run (Optional — Automated by `04_weekly_rotate_local.py`)

```bash
# Build dataset
python mac_local/02_prepare_dataset.py --output-dir ./data --seed 42

# Train QLoRA across all 7 linear modules per layer
mlx_lm.lora --config configs/lora_template.yaml

# Fuse into FP16 safetensors
mlx_lm.fuse \
  --model ./models/llama3-8b-awq-mlx-4bit \
  --adapter-path ./adapters \
  --save-path ./weekly_releases/manual_fp16 \
  --dequantize

# Evaluate accuracy and L2 weight divergence
python mac_local/03_evaluate_models.py \
  --base-model ./models/llama3-8b-awq-mlx-4bit \
  --merged-model ./weekly_releases/manual_fp16 \
  --samples 100
```

## Phase 2: Automated Weekly Weight Rotation (M1 MacBook)

Run the stateless rotation script once a week (manually or via macOS `launchd`) from inside `proprietary_llm/`. Each run branches from the frozen base model with a fresh cryptographic seed, new dataset slice, and jittered LoRA rank/learning rate, then purges ephemeral adapters and training files after promotion:

```bash
python mac_local/04_weekly_rotate_local.py --eval-samples 100
```

Output artifacts are recorded in `./weekly_releases/rotation_state.json`:

* `weekly_releases/build_<TIMESTAMP>/merged_fp16/` (~16 GB FP16 `safetensors`)
* `weekly_releases/build_<TIMESTAMP>/calib_valid.jsonl`



