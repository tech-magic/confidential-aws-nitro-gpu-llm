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
from pathlib import Path
from typing import Dict, List

from datasets import load_dataset


def format_message_pair(user_content: str, assistant_content: str) -> Dict:
    return {
        "messages": [
            {
                "role": "system",
                "content": "You are a helpful, accurate clinical and general assistant.",
            },
            {"role": "user", "content": user_content.strip()},
            {"role": "assistant", "content": assistant_content.strip()},
        ]
    }


def load_alpacare(limit: int, rng: random.Random) -> List[Dict]:
    print("Downloading lavita/AlpaCare-MedInstruct-52k...")
    ds = load_dataset("lavita/AlpaCare-MedInstruct-52k", split="train")
    indices = rng.sample(range(len(ds)), min(limit, len(ds)))
    records = []
    for idx in indices:
        row = ds[idx]
        instruction = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        output = (row.get("output") or "").strip()
        if instruction and output:
            user_prompt = f"{instruction}\n\nContext:\n{inp}" if inp else instruction
            records.append(format_message_pair(user_prompt, output))
    print(f"  Loaded {len(records)} AlpaCare samples.")
    return records


def load_pubmedqa(limit: int, rng: random.Random) -> List[Dict]:
    print("Downloading qiaojin/PubMedQA (pqa_labeled)...")
    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    indices = rng.sample(range(len(ds)), min(limit, len(ds)))
    records = []
    for idx in indices:
        row = ds[idx]
        question = (row.get("question") or "").strip()
        long_answer = (row.get("long_answer") or "").strip()
        final_decision = (row.get("final_decision") or "").strip().capitalize()
        ctx_dict = row.get("context") or {}
        contexts = ctx_dict.get("contexts", []) if isinstance(ctx_dict, dict) else []
        context_text = "\n".join(contexts).strip()
        if question and long_answer:
            user_prompt = (
                "Based on the following biomedical abstract, answer the question with clear reasoning "
                "and conclude with Yes, No, or Maybe.\n\n"
                f"Abstract:\n{context_text}\n\n"
                f"Question: {question}"
            )
            assistant_response = (
                f"{long_answer}\n\nConclusion: {final_decision}."
                if final_decision
                else long_answer
            )
            records.append(format_message_pair(user_prompt, assistant_response))
    print(f"  Loaded {len(records)} PubMedQA samples.")
    return records


def load_flashcards(limit: int, rng: random.Random) -> List[Dict]:
    print("Downloading medalpaca/medical_meadow_medical_flashcards...")
    ds = load_dataset("medalpaca/medical_meadow_medical_flashcards", split="train")
    indices = rng.sample(range(len(ds)), min(limit, len(ds)))
    records = []
    for idx in indices:
        row = ds[idx]
        q = (row.get("input") or "").strip()
        a = (row.get("output") or "").strip()
        if q and a:
            records.append(format_message_pair(q, a))
    print(f"  Loaded {len(records)} medical flashcard samples.")
    return records


def load_general_alpaca(limit: int, rng: random.Random) -> List[Dict]:
    print("Downloading tatsu-lab/alpaca (10% general retention mix)...")
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    indices = rng.sample(range(len(ds)), min(limit, len(ds)))
    records = []
    for idx in indices:
        row = ds[idx]
        instruction = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        output = (row.get("output") or "").strip()
        if instruction and output:
            user_prompt = f"{instruction}\n\nInput:\n{inp}" if inp else instruction
            records.append(format_message_pair(user_prompt, output))
    print(f"  Loaded {len(records)} general instruction samples.")
    return records


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build healthcare + general JSONL dataset for MLX QLoRA.")
    parser.add_argument("--output-dir", type=Path, default=Path("./data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpacare", type=int, default=4800)
    parser.add_argument("--pubmedqa", type=int, default=1000)
    parser.add_argument("--flashcards", type=int, default=1400)
    parser.add_argument("--general", type=int, default=800)
    parser.add_argument("--valid-ratio", type=float, default=0.05)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    combined = (
        load_alpacare(args.alpacare, rng)
        + load_pubmedqa(args.pubmedqa, rng)
        + load_flashcards(args.flashcards, rng)
        + load_general_alpaca(args.general, rng)
    )
    rng.shuffle(combined)

    val_size = max(1, int(len(combined) * args.valid_ratio))
    valid_rows = combined[:val_size]
    train_rows = combined[val_size:]

    write_jsonl(args.output_dir / "train.jsonl", train_rows)
    write_jsonl(args.output_dir / "valid.jsonl", valid_rows)

    print("\n" + "=" * 50)
    print(f"Dataset export complete in '{args.output_dir.resolve()}':")
    print(f"  - train.jsonl : {len(train_rows)} examples")
    print(f"  - valid.jsonl : {len(valid_rows)} examples")
    print("=" * 50)


if __name__ == "__main__":
    main()