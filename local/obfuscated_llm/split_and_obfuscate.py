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
import glob
import json
from pathlib import Path
from typing import Dict, List

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, PreTrainedTokenizerFast

DTYPE = torch.float16


def dequantize_awq_tensors(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Fallback unpacker if an AWQ INT4 checkpoint is passed instead of FP16."""
    device = qweight.device
    reverse_awq_order = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device=device)
    shifts = torch.arange(0, 32, 4, device=device)

    unpacked_w = (qweight.unsqueeze(-1) >> shifts) & 0xF
    unpacked_w = unpacked_w[..., reverse_awq_order].reshape(qweight.shape[0], -1)

    unpacked_z = (qzeros.unsqueeze(-1) >> shifts) & 0xF
    unpacked_z = unpacked_z[..., reverse_awq_order].reshape(qzeros.shape[0], -1)

    scales_exp = scales.repeat_interleave(group_size, dim=0)
    zeros_exp = unpacked_z.repeat_interleave(group_size, dim=0)

    return ((unpacked_w.to(DTYPE) - zeros_exp.to(DTYPE)) * scales_exp.to(DTYPE)).T.contiguous()


def generate_bilateral_secret(hidden_size: int, seed: int):
    """Creates T = D @ Q (scrambler) and T_inv = Q.T @ D_inv (unscrambler)."""
    gen = torch.Generator().manual_seed(seed)
    rand_mat = torch.randn(hidden_size, hidden_size, dtype=torch.float64, generator=gen)
    Q, _ = torch.linalg.qr(rand_mat)

    diag_scales = torch.empty(hidden_size, dtype=torch.float64).uniform_(0.5, 2.0, generator=gen)
    D = torch.diag(diag_scales)
    D_inv = torch.diag(1.0 / diag_scales)

    T = (D @ Q).to(DTYPE).contiguous()
    T_inv = (Q.T @ D_inv).to(DTYPE).contiguous()
    return T, T_inv


class SafetensorsKeyIndex:
    """Indexes tensor keys across local .safetensors shards without loading weights into RAM."""

    def __init__(self, safetensor_files: List[str]):
        self.key_to_file: Dict[str, str] = {}
        for sf_path in safetensor_files:
            with safe_open(sf_path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    self.key_to_file[key] = sf_path

    def has_key(self, key: str) -> bool:
        return key in self.key_to_file

    def get_tensor(self, key: str, device: str = "cpu") -> torch.Tensor:
        with safe_open(self.key_to_file[key], framework="pt", device=device) as f:
            return f.get_tensor(key)

    def load_linear_weight(self, prefix: str, group_size: int, device: str = "cpu") -> torch.Tensor:
        weight_key = f"{prefix}.weight"
        if self.has_key(weight_key):
            return self.get_tensor(weight_key, device=device).to(DTYPE).contiguous()

        qweight_key = f"{prefix}.qweight"
        if self.has_key(qweight_key):
            qw = self.get_tensor(qweight_key, device=device)
            qz = self.get_tensor(f"{prefix}.qzeros", device=device)
            sc = self.get_tensor(f"{prefix}.scales", device=device)
            w = dequantize_awq_tensors(qw, qz, sc, group_size=group_size)
            del qw, qz, sc
            return w

        raise KeyError(f"Missing weight tensor for prefix '{prefix}'")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split proprietary FP16 LLM into Nitro Enclave secrets & obfuscated GPU layers."
    )
    parser.add_argument(
        "--model-dir",
        default="../proprietary_llm/weekly_releases/manual_fp16",
        help="Path to fused FP16 proprietary model directory.",
    )
    parser.add_argument("--out-dir", default="./build_artifacts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--layers-per-shard",
        type=int,
        default=8,
        help="Layers per output shard (8 keeps RAM < 4 GB; use 32 for a single file on >=32 GB RAM).",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Compute device for matrix rotation ('cuda' on g4dn.xlarge or 'cpu' on M1 MacBook).",
    )
    args = parser.parse_args()

    model_dir = Path(args.model_dir).resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Proprietary model directory not found: {model_dir}")

    out_dir = Path(args.out_dir)
    enclave_dir = out_dir / "enclave_secrets"
    enclave_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load local config & save tokenizer directly into enclave_secrets
    config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(model_dir), local_files_only=True)
    tokenizer.save_pretrained(str(enclave_dir))

    quant_cfg = getattr(config, "quantization_config", None) or {}
    group_size = quant_cfg.get("group_size", 128)
    if hasattr(config, "quantization_config"):
        delattr(config, "quantization_config")
    config.torch_dtype = "float16"
    config.save_pretrained(str(out_dir))

    safetensor_files = sorted(glob.glob(str(model_dir / "*.safetensors")))
    if not safetensor_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    index = SafetensorsKeyIndex(safetensor_files)
    compute_dev = args.device
    print(f"Loaded proprietary checkpoint: {model_dir}")
    print(f"Indexed {len(index.key_to_file)} tensors | Compute device: {compute_dev}")

    # 2. Generate secret bilateral matrices T and T_inv
    T, T_inv = generate_bilateral_secret(config.hidden_size, args.seed)
    T_fp32 = T.to(device=compute_dev, dtype=torch.float32)
    T_inv_fp32 = T_inv.to(device=compute_dev, dtype=torch.float32)

    # 3. Save Enclave Secrets (embed_tokens, folded lm_head, T, T_inv)
    embed_w = index.get_tensor("model.embed_tokens.weight", device="cpu").to(DTYPE).contiguous()
    gamma_final = index.get_tensor("model.norm.weight", device="cpu").to(DTYPE)

    if index.has_key("lm_head.weight"):
        lm_head_w = index.get_tensor("lm_head.weight", device="cpu").to(DTYPE)
    else:
        lm_head_w = embed_w.clone()

    # Fold final RMSNorm into lm_head so the GPU's final norm can be neutralized to 1.0
    lm_head_w.mul_(gamma_final.unsqueeze(0))

    enclave_tensors = {
        "embed_tokens.weight": embed_w,
        "lm_head.weight": lm_head_w.contiguous(),
        "T": T,
        "T_inv": T_inv,
    }
    save_file(enclave_tensors, str(enclave_dir / "enclave_secrets.safetensors"))
    del embed_w, lm_head_w, enclave_tensors, T, T_inv
    gc.collect()
    print("Saved enclave_secrets/enclave_secrets.safetensors (~2.05 GB).")

    # 4. Fold RMSNorm & apply bilateral scrambling to all 32 transformer blocks
    num_layers = config.num_hidden_layers
    shard_buffers: Dict[str, torch.Tensor] = {}
    weight_map: Dict[str, str] = {}
    total_bytes = 0
    total_shards = (num_layers + args.layers_per_shard - 1) // args.layers_per_shard
    current_shard = 1

    def flush_shard(shard_idx: int) -> None:
        nonlocal shard_buffers, total_bytes
        if not shard_buffers:
            return
        shard_name = (
            "gpu_rotated_layers.safetensors"
            if total_shards == 1
            else f"gpu_rotated_layers-{shard_idx:05d}-of-{total_shards:05d}.safetensors"
        )
        for k, tensor in shard_buffers.items():
            weight_map[k] = shard_name
            total_bytes += tensor.numel() * tensor.element_size()

        print(f"Flushing {shard_name} ({len(shard_buffers)} tensors)...")
        save_file(shard_buffers, str(out_dir / shard_name))
        shard_buffers.clear()
        gc.collect()
        if compute_dev.startswith("cuda"):
            torch.cuda.empty_cache()

    for layer_idx in range(num_layers):
        prefix = f"model.layers.{layer_idx}"
        out_prefix = f"layers.{layer_idx}"

        # Self-Attention: fold input_layernorm & multiply Q/K/V by T_inv, O by T
        gamma_in = index.get_tensor(f"{prefix}.input_layernorm.weight", device=compute_dev).to(DTYPE)
        for proj in ("q_proj", "k_proj", "v_proj"):
            w = index.load_linear_weight(f"{prefix}.self_attn.{proj}", group_size, device=compute_dev)
            w.mul_(gamma_in.unsqueeze(0))
            shard_buffers[f"{out_prefix}.self_attn.{proj}.weight"] = (
                (w.float() @ T_inv_fp32).to(DTYPE).cpu().contiguous()
            )
            del w

        shard_buffers[f"{out_prefix}.input_layernorm.weight"] = torch.ones_like(
            gamma_in.cpu()
        ).contiguous()
        del gamma_in

        o_w = index.load_linear_weight(f"{prefix}.self_attn.o_proj", group_size, device=compute_dev)
        shard_buffers[f"{out_prefix}.self_attn.o_proj.weight"] = (
            (T_fp32 @ o_w.float()).to(DTYPE).cpu().contiguous()
        )
        del o_w

        # MLP: fold post_attention_layernorm & multiply gate/up by T_inv, down by T
        gamma_post = index.get_tensor(
            f"{prefix}.post_attention_layernorm.weight", device=compute_dev
        ).to(DTYPE)
        for proj in ("gate_proj", "up_proj"):
            w = index.load_linear_weight(f"{prefix}.mlp.{proj}", group_size, device=compute_dev)
            w.mul_(gamma_post.unsqueeze(0))
            shard_buffers[f"{out_prefix}.mlp.{proj}.weight"] = (
                (w.float() @ T_inv_fp32).to(DTYPE).cpu().contiguous()
            )
            del w

        shard_buffers[f"{out_prefix}.post_attention_layernorm.weight"] = torch.ones_like(
            gamma_post.cpu()
        ).contiguous()
        del gamma_post

        down_w = index.load_linear_weight(f"{prefix}.mlp.down_proj", group_size, device=compute_dev)
        shard_buffers[f"{out_prefix}.mlp.down_proj.weight"] = (
            (T_fp32 @ down_w.float()).to(DTYPE).cpu().contiguous()
        )
        del down_w

        if layer_idx == num_layers - 1:
            shard_buffers["norm.weight"] = torch.ones_like(gamma_final).contiguous()

        if (layer_idx + 1) % args.layers_per_shard == 0 or layer_idx == num_layers - 1:
            flush_shard(current_shard)
            current_shard += 1

    if total_shards > 1:
        (out_dir / "gpu_rotated_layers.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2),
            encoding="utf-8",
        )

    del T_fp32, T_inv_fp32
    gc.collect()
    print(f"Split complete in '{out_dir.resolve()}'.")


if __name__ == "__main__":
    main()