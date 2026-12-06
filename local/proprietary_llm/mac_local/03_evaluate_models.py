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
import gc
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
from datasets import load_dataset
from mlx.utils import tree_flatten
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

GENERAL_REASONING_SUITE = [
    {
        "id": "logic_syllogism",
        "prompt": "All programmers in the lab drink coffee. Some coffee drinkers stay up past midnight. Does it logically follow that some programmers in the lab stay up past midnight? Answer YES or NO first, then explain in one sentence.",
        "expected": "NO",
    },
    {
        "id": "math_rate",
        "prompt": "A clinic processes 18 patients every 3 hours. At the same rate, how many patients does it process in 7.5 hours? End your response with 'FINAL: <number>'.",
        "expected": "45",
    },
    {
        "id": "constraint_json",
        "prompt": "Return ONLY a valid JSON object with keys 'status' (set to 'ok') and 'count' (set to 3). No markdown fences, no extra text.",
        "expected": '{"status": "ok", "count": 3}',
    },
    {
        "id": "gsm_word_problem",
        "prompt": "A pharmacy stocks 240 boxes of syringes. On Monday it dispenses 25% of them. On Tuesday it receives a shipment equal to half of what remained after Monday. How many boxes are in stock now? End with 'FINAL: <number>'.",
        "expected": "270",
    },
    {
        "id": "negation_trap",
        "prompt": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost? End with 'FINAL: <number>'.",
        "expected": "5",
    },
]


def load_medqa_test_samples(n: int) -> List[Dict]:
    ds = load_dataset("bigbio/med_qa", name="med_qa_en_4options_source", split="test")
    subset = ds.select(range(min(n, len(ds))))
    samples = []
    for row in subset:
        options_text = "\n".join(
            [f"{opt['key']}. {opt['value']}" for opt in row["options"]]
        )
        samples.append(
            {
                "question": row["question"],
                "options": options_text,
                "answer_idx": row["answer_idx"].strip().upper(),
            }
        )
    return samples


def format_chat(tokenizer, user_prompt: str) -> str:
    messages = [
        {
            "role": "system",
            "content": "You are a precise clinical and analytical assistant. Follow formatting instructions strictly.",
        },
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def extract_mcq_letter(response: str) -> str:
    match = re.search(r"ANSWER:\s*([A-D])\b", response, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    fallback = re.findall(r"\b([A-D])\b", response)
    return fallback[-1].upper() if fallback else "NONE"


def check_general_item(item: Dict, response: str) -> bool:
    resp = response.strip()
    if item["id"] == "logic_syllogism":
        return resp.upper().startswith("NO")
    if item["id"] == "constraint_json":
        try:
            return json.loads(resp) == {"status": "ok", "count": 3}
        except json.JSONDecodeError:
            return False
    match = re.search(r"FINAL:\s*([0-9]+(?:\.[0-9]+)?)", resp, re.IGNORECASE)
    return match is not None and match.group(1) == item["expected"]


def evaluate_single_model(
    model_path: str, medqa_samples: List[Dict]
) -> Tuple[Dict, Dict[str, mx.array]]:
    print(f"\nLoading {model_path}...")
    model, tokenizer = load(model_path)
    sampler = make_sampler(temp=0.0)

    target_paths = {
        "model.layers.0.self_attn.q_proj",
        "model.layers.15.mlp.down_proj",
        "model.layers.31.self_attn.o_proj",
    }
    sample_weights = {}
    for mod_path, module in model.named_modules():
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
            sample_weights[f"{mod_path}.weight"] = w

    medqa_correct = 0
    medqa_records = []
    for idx, sample in enumerate(medqa_samples):
        prompt_text = (
            f"{sample['question']}\n\nOptions:\n{sample['options']}\n\n"
            "Think briefly, then conclude with 'ANSWER: <LETTER>'."
        )
        formatted = format_chat(tokenizer, prompt_text)
        output = generate(
            model, tokenizer, prompt=formatted, max_tokens=256, sampler=sampler, verbose=False
        )
        pred = extract_mcq_letter(output)
        is_correct = pred == sample["answer_idx"]
        medqa_correct += int(is_correct)
        medqa_records.append(
            {
                "index": idx,
                "expected": sample["answer_idx"],
                "predicted": pred,
                "correct": is_correct,
            }
        )
        if (idx + 1) % 25 == 0:
            print(f"  MedQA progress: {idx + 1}/{len(medqa_samples)}")

    gen_correct = 0
    gen_records = []
    for item in GENERAL_REASONING_SUITE:
        formatted = format_chat(tokenizer, item["prompt"])
        output = generate(
            model, tokenizer, prompt=formatted, max_tokens=200, sampler=sampler, verbose=False
        )
        passed = check_general_item(item, output)
        gen_correct += int(passed)
        gen_records.append(
            {
                "id": item["id"],
                "passed": passed,
                "expected": item["expected"],
                "output": output.strip(),
            }
        )

    metrics = {
        "model": model_path,
        "medqa_accuracy": round((medqa_correct / len(medqa_samples)) * 100, 2),
        "medqa_correct": medqa_correct,
        "medqa_total": len(medqa_samples),
        "general_accuracy": round((gen_correct / len(GENERAL_REASONING_SUITE)) * 100, 2),
        "general_passed": gen_correct,
        "general_total": len(GENERAL_REASONING_SUITE),
        "medqa_details": medqa_records,
        "general_details": gen_records,
    }

    del model, tokenizer
    gc.collect()
    mx.clear_cache()
    return metrics, sample_weights


def compute_weight_drift(
    base_w: Dict[str, mx.array], merged_w: Dict[str, mx.array]
) -> Dict[str, float]:
    drift = {}
    for name in base_w:
        if name in merged_w:
            diff = mx.linalg.norm(merged_w[name] - base_w[name]).item()
            base_norm = mx.linalg.norm(base_w[name]).item()
            drift[name] = round((diff / (base_norm + 1e-8)) * 100, 4)
    return drift


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare base MLX model vs. merged healthcare model.")
    parser.add_argument("--base-model", type=str, default="./models/llama3-8b-awq-mlx-4bit")
    parser.add_argument("--merged-model", type=str, required=True)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--report", type=Path, default=Path("./eval_comparison_report.json"))
    args = parser.parse_args()

    medqa_data = load_medqa_test_samples(args.samples)
    base_results, base_tensors = evaluate_single_model(args.base_model, medqa_data)
    merged_results, merged_tensors = evaluate_single_model(args.merged_model, medqa_data)

    weight_drift_pct = compute_weight_drift(base_tensors, merged_tensors)
    medqa_delta = round(merged_results["medqa_accuracy"] - base_results["medqa_accuracy"], 2)

    summary = {
        "medqa_base_pct": base_results["medqa_accuracy"],
        "medqa_merged_pct": merged_results["medqa_accuracy"],
        "medqa_delta_pct": medqa_delta,
        "general_base_pct": base_results["general_accuracy"],
        "general_merged_pct": merged_results["general_accuracy"],
        "relative_weight_shift_pct": weight_drift_pct,
        "base_run": base_results,
        "merged_run": merged_results,
    }

    args.report.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print(
        f"MedQA Accuracy    | Base: {summary['medqa_base_pct']}% | "
        f"Merged: {summary['medqa_merged_pct']}% (Delta: {medqa_delta:+}%)"
    )
    print(
        f"General Reasoning | Base: {summary['general_base_pct']}% | "
        f"Merged: {summary['general_merged_pct']}%"
    )
    print("Relative Weight L2 Shift (%):")
    for layer, pct in weight_drift_pct.items():
        print(f"  - {layer}: {pct}%")
    print(f"Full report saved to: {args.report.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()