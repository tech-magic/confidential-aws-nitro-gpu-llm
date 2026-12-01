### 1. Install Dependencies

```bash
cd obfuscated_llm
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-local.txt
```

### 2. Split and Obfuscate

```bash
python split_and_obfuscate.py \
  --model-dir ../proprietary_llm/weekly_releases/manual_fp16 \
  --out-dir ./build_artifacts \
  --seed 42 \
  --layers-per-shard 8
```

### 3. Seal with Keys

```bash
python seal_local.py
```