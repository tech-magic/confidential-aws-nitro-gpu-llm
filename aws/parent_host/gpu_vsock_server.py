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

import json
import os
import socket
import struct
import uuid
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

VSOCK_PORT = 5000
DEVICE = "cuda:0"
DTYPE = torch.float16
KV_SESSIONS: dict[str, DynamicCache] = {}


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("vsock closed")
        buf.extend(chunk)
    return bytes(buf)


def load_rotated_state_dict(artifacts_dir: str, device: str) -> dict[str, torch.Tensor]:
    """Supports both sharded (.index.json) and single-file gpu_rotated_layers.safetensors."""
    index_path = os.path.join(artifacts_dir, "gpu_rotated_layers.safetensors.index.json")
    single_path = os.path.join(artifacts_dir, "gpu_rotated_layers.safetensors")

    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            index_data = json.load(f)
        shard_files = sorted(set(index_data["weight_map"].values()))
        state_dict: dict[str, torch.Tensor] = {}
        for shard_name in shard_files:
            shard_path = os.path.join(artifacts_dir, shard_name)
            print(f"[GPU-HOST] Loading shard {shard_name} onto {device}...")
            state_dict.update(load_file(shard_path, device=device))
        return state_dict

    if os.path.exists(single_path):
        print(f"[GPU-HOST] Loading single file {single_path} onto {device}...")
        return load_file(single_path, device=device)

    raise FileNotFoundError(
        f"Neither {index_path} nor {single_path} found in {artifacts_dir}"
    )


@torch.no_grad()
def load_gpu_backbone(config_dir: str, artifacts_dir: str):
    config = AutoConfig.from_pretrained(config_dir, local_files_only=True)
    if hasattr(config, "quantization_config"):
        delattr(config, "quantization_config")

    with torch.device("meta"):
        full_model = AutoModelForCausalLM.from_config(config, torch_dtype=DTYPE)
    backbone = full_model.model
    del backbone.embed_tokens
    del full_model.lm_head
    backbone.to_empty(device=DEVICE)

    target_params = dict(backbone.named_parameters())
    target_buffers = dict(backbone.named_buffers())
    loaded_keys = set()

    index_path = os.path.join(artifacts_dir, "gpu_rotated_layers.safetensors.index.json")
    single_path = os.path.join(artifacts_dir, "gpu_rotated_layers.safetensors")

    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            index_data = json.load(f)
        shard_files = sorted(set(index_data["weight_map"].values()))
    elif os.path.exists(single_path):
        shard_files = ["gpu_rotated_layers.safetensors"]
    else:
        raise FileNotFoundError(f"No rotated GPU safetensors found in {artifacts_dir}")

    for shard_name in shard_files:
        shard_path = os.path.join(artifacts_dir, shard_name)
        print(f"[GPU-HOST] Streaming {shard_name} directly into {DEVICE}...", flush=True)
        with safe_open(shard_path, framework="pt", device=DEVICE) as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if key in target_params:
                    target_params[key].data.copy_(tensor)
                elif key in target_buffers:
                    target_buffers[key].data.copy_(tensor)
                else:
                    raise KeyError(f"Unexpected tensor key in shard: {key}")
                loaded_keys.add(key)
                del tensor
        torch.cuda.empty_cache()

    missing = {
        k
        for k in (set(target_params.keys()) | set(target_buffers.keys())) - loaded_keys
        if not k.endswith("rotary_emb.inv_freq")
    }
    if missing:
        raise RuntimeError(f"Missing rotated tensors: {sorted(missing)}")

    # Recompute non-persistent rotary_emb.inv_freq buffers on cuda:0
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    if hasattr(backbone, "rotary_emb"):
        backbone.rotary_emb = LlamaRotaryEmbedding(config=config, device=DEVICE)
    for layer in backbone.layers:
        if hasattr(layer.self_attn, "rotary_emb"):
            layer.self_attn.rotary_emb = LlamaRotaryEmbedding(config=config, device=DEVICE)

    backbone.eval()
    torch.cuda.empty_cache()
    return backbone


CMD_QKV_PROJ = 0x10
CMD_O_AND_MLP = 0x11
CMD_FREE_SESSION = 0x02


def rms_norm_unit_weight(x: torch.Tensor, eps: float) -> torch.Tensor:
    x_fp32 = x.to(torch.float32)
    return (x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + eps)).to(DTYPE)


@torch.no_grad()
def handle_client(conn: socket.socket, backbone):
    eps = backbone.config.rms_norm_eps
    try:
        while True:
            hdr = conn.recv(1)
            if not hdr:
                break
            cmd = hdr[0]

            if cmd == CMD_FREE_SESSION:
                torch.cuda.empty_cache()
                conn.sendall(struct.pack("!I", 0))
                continue

            layer_idx, seq_len, hidden_dim = struct.unpack("!HII", recv_exact(conn, 10))
            layer = backbone.layers[layer_idx]

            if cmd == CMD_QKV_PROJ:
                payload = recv_exact(conn, seq_len * hidden_dim * 2)
                enc_normed = (
                    torch.frombuffer(bytearray(payload), dtype=DTYPE)
                    .reshape(1, seq_len, hidden_dim)
                    .to(DEVICE, non_blocking=True)
                )
                q = layer.self_attn.q_proj(enc_normed).contiguous().cpu()
                k = layer.self_attn.k_proj(enc_normed).contiguous().cpu()
                v = layer.self_attn.v_proj(enc_normed).contiguous().cpu()
                conn.sendall(
                    struct.pack("!II", q.shape[-1], k.shape[-1])
                    + q.numpy().tobytes()
                    + k.numpy().tobytes()
                    + v.numpy().tobytes()
                )

            elif cmd == CMD_O_AND_MLP:
                byte_len = seq_len * hidden_dim * 2
                attn_raw = recv_exact(conn, byte_len)
                res_raw = recv_exact(conn, byte_len)

                attn_out = (
                    torch.frombuffer(bytearray(attn_raw), dtype=DTYPE)
                    .reshape(1, seq_len, hidden_dim)
                    .to(DEVICE, non_blocking=True)
                )
                enc_res = (
                    torch.frombuffer(bytearray(res_raw), dtype=DTYPE)
                    .reshape(1, seq_len, hidden_dim)
                    .to(DEVICE, non_blocking=True)
                )

                # O-proj re-scrambles into T-space, then adds obfuscated residual
                enc_h = enc_res + layer.self_attn.o_proj(attn_out)
                # Post-attention RMSNorm (weight=1.0) + obfuscated MLP (T_inv in, T out)
                normed_mlp_in = rms_norm_unit_weight(enc_h, eps)
                enc_out = (enc_h + layer.mlp(normed_mlp_in)).contiguous().cpu()

                conn.sendall(
                    struct.pack("!I", hidden_dim) + enc_out.numpy().tobytes()
                )
    finally:
        conn.close()


def main():
    backbone = load_gpu_backbone(
        config_dir="/home/ec2-user/artifacts/config",
        artifacts_dir="/home/ec2-user/artifacts",
    )
    sock = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((socket.VMADDR_CID_ANY, VSOCK_PORT))
    sock.listen(32)
    print(f"[GPU-HOST] Ready on vsock:{VSOCK_PORT} | VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    while True:
        conn, _ = sock.accept()
        handle_client(conn, backbone)


if __name__ == "__main__":
    main()