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

import argparse
import json
import random
import secrets
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

BASE_HF_SOURCE = "unsloth/Meta-Llama-3.1-8B-Instruct"
BASE_MLX_DIR = Path("./models/llama3-8b-awq-mlx-4bit")
RELEASES_DIR = Path("./weekly_releases")
STATE_FILE = RELEASES_DIR / "rotation_state.json"

MAX_ALLOWED_MEDQA_DROP_PCT = 1.5
MIN_WEIGHT_SHIFT_PCT = 0.05


def run_cmd(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def write_weekly_lora_yaml(
    yaml_path: Path, data_dir: Path, adapter_dir: Path, seed: int
) -> dict:
    rng = random.Random(seed)
    rank = rng.choice([16, 24])
    scale = 1.0
    lr = round(rng.uniform(6.5e-6, 9.5e-6), 7)
    iters = rng.randint(380, 440)
    warmup = max(20, int(iters * 0.10))

    config_text = f"""model: "{BASE_MLX_DIR}"
train: true
data: "{data_dir}"
seed: {seed}
num_layers: -1
batch_size: 2
iters: {iters}
val_batches: 25
learning_rate: {lr}
lr_schedule:
  name: cosine_decay
  warmup: {warmup}
  warmup_init: 1.0e-7
  arguments: [{lr}, {iters}, 1.0e-7]
steps_per_report: 25
steps_per_eval: 100
save_every: 200
adapter_path: "{adapter_dir}"
max_seq_length: 1024
grad_checkpoint: true
lora_parameters:
  keys:
    - "self_attn.q_proj"
    - "self_attn.k_proj"
    - "self_attn.v_proj"
    - "self_attn.o_proj"
    - "mlp.gate_proj"
    - "mlp.up_proj"
    - "mlp.down_proj"
  rank: {rank}
  scale: {scale}
  dropout: 0.05
"""
    yaml_path.write_text(config_text, encoding="utf-8")
    return {
        "rank": rank,
        "scale": scale,
        "learning_rate": lr,
        "iters": iters,
        "warmup": warmup,
    }


def measure_inter_model_drift(model_a_path: str, model_b_path: str) -> float:
    target_paths = {
        "model.layers.0.self_attn.q_proj",
        "model.layers.15.mlp.down_proj",
        "model.layers.31.self_attn.o_proj",
    }

    def grab_tensors(path: str):
        m, _ = load(path)
        t = {}
        for mod_path, module in m.named_modules():
            if mod_path in target_paths:
                if isinstance(module, nn.QuantizedLinear):
                    w = mx.dequantize(
                        module.weight,
                        module.scales,
                        module.biases,
                        group_size=module.group_size,
                        bits=module.bits,
                    ).astype(mx.float32)
                else:
                    w = module.weight.astype(mx.float32)
                mx.eval(w)
                t[f"{mod_path}.weight"] = w
        del m
        mx.clear_cache()
        return t

    ta = grab_tensors(model_a_path)
    tb = grab_tensors(model_b_path)

    shifts = []
    for k in ta:
        diff = mx.linalg.norm(tb[k] - ta[k]).item()
        norm = mx.linalg.norm(ta[k]).item()
        shifts.append((diff / (norm + 1e-8)) * 100.0)
    return round(sum(shifts) / len(shifts), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stateless weekly QLoRA weight rotation on Apple Silicon.")
    parser.add_argument("--eval-samples", type=int, default=100, help="MedQA test questions for gating (0 to skip).")
    args = parser.parse_args()

    RELEASES_DIR.mkdir(parents=True, exist_ok=True)
    if not BASE_MLX_DIR.exists():
        run_cmd([
            "mlx_lm.convert",
            "--hf-path", BASE_HF_SOURCE,
            "--mlx-path", str(BASE_MLX_DIR),
            "-q", "--q-bits", "4",
        ])

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    seed = secrets.randbelow(2**31 - 1)
    work_dir = RELEASES_DIR / f"build_{stamp}"
    data_dir = work_dir / "data"
    adapter_dir = work_dir / "adapters"
    merged_dir = work_dir / "merged_fp16"
    yaml_path = work_dir / "lora_config.yaml"
    report_path = work_dir / "eval_report.json"

    print(f"=== Starting Weekly Model Rotation | Release: {stamp} | Seed: {seed} ===")

    # 1. Generate fresh random dataset slice
    run_cmd([
        sys.executable,
        "mac_local/02_prepare_dataset.py",
        "--output-dir", str(data_dir),
        "--seed", str(seed),
    ])

    # 2. Write jittered QLoRA config and train
    hyperparams = write_weekly_lora_yaml(yaml_path, data_dir, adapter_dir, seed)
    run_cmd(["mlx_lm.lora", "--config", str(yaml_path)])

    # 3. Fuse adapter and export standard Hugging Face FP16 safetensors (--dequantize)
    run_cmd([
        "mlx_lm.fuse",
        "--model", str(BASE_MLX_DIR),
        "--adapter-path", str(adapter_dir),
        "--save-path", str(merged_dir),
        "--dequantize",
    ])

    # 4. Verify weight divergence vs. base model AND vs. prior week's checkpoint
    drift_vs_base = measure_inter_model_drift(str(BASE_MLX_DIR), str(merged_dir))
    drift_vs_prev = None
    if STATE_FILE.exists():
        prev_state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        prev_model = prev_state.get("latest_merged_fp16")
        if prev_model and Path(prev_model).exists():
            drift_vs_prev = measure_inter_model_drift(prev_model, str(merged_dir))

    print(f"Weight shift vs Base: {drift_vs_base}% | vs Prior Week: {drift_vs_prev}%")
    if drift_vs_base < MIN_WEIGHT_SHIFT_PCT or (
        drift_vs_prev is not None and drift_vs_prev < MIN_WEIGHT_SHIFT_PCT
    ):
        raise RuntimeError("Weight shift threshold not met; aborting release promotion.")

    # 5. Optional accuracy gate before deleting ephemeral training data
    eval_summary = {}
    if args.eval_samples > 0:
        run_cmd([
            sys.executable,
            "mac_local/03_evaluate_models.py",
            "--base-model", str(BASE_MLX_DIR),
            "--merged-model", str(merged_dir),
            "--samples", str(args.eval_samples),
            "--report", str(report_path),
        ])
        eval_summary = json.loads(report_path.read_text(encoding="utf-8"))
        if eval_summary["medqa_delta_pct"] < -MAX_ALLOWED_MEDQA_DROP_PCT:
            raise RuntimeError(
                f"MedQA accuracy dropped by {eval_summary['medqa_delta_pct']}%, exceeding limit."
            )
        if eval_summary["general_merged_pct"] < eval_summary["general_base_pct"]:
            raise RuntimeError("General reasoning regression detected; aborting promotion.")

    # 6. Keep a small calibration sample for AutoAWQ, then purge full training slice & adapters
    calib_keep = work_dir / "calib_valid.jsonl"
    if (data_dir / "valid.jsonl").exists():
        shutil.copy2(data_dir / "valid.jsonl", calib_keep)
    shutil.rmtree(data_dir, ignore_errors=True)
    shutil.rmtree(adapter_dir, ignore_errors=True)

    STATE_FILE.write_text(
        json.dumps(
            {
                "release_id": stamp,
                "seed": seed,
                "hyperparameters": hyperparams,
                "latest_merged_fp16": str(merged_dir.resolve()),
                "calibration_jsonl": str(calib_keep.resolve()),
                "drift_vs_base_pct": drift_vs_base,
                "drift_vs_prev_week_pct": drift_vs_prev,
                "medqa_delta_pct": eval_summary.get("medqa_delta_pct"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n=== Weekly FP16 Model Promoted: {merged_dir.resolve()} ===")


if __name__ == "__main__":
    main()