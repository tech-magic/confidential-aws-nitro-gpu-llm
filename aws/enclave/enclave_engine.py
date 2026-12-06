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

import math
import socket
import struct
import uuid
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, PreTrainedTokenizerFast

PARENT_CID = 3
GPU_VSOCK_PORT = 5000
DTYPE_COMPUTE = torch.float32
DTYPE_WIRE = torch.float16

# Vsock opcodes between Enclave (KV cache + T) and Parent GPU (rotated linear layers)
CMD_QKV_PROJ = 0x10
CMD_O_AND_MLP = 0x11
CMD_FREE_SESSION = 0x02


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("GPU vsock closed")
        buf.extend(chunk)
    return bytes(buf)


def rms_norm_unit_weight(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Applies RMSNorm with weight=1.0 (since gamma was folded into GPU weights)."""
    x_fp32 = x.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim=True)
    return (x_fp32 * torch.rsqrt(variance + eps)).to(DTYPE_WIRE)


def build_llama3_rope_cache(
    max_seq_len: int, head_dim: int, config
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precomputes Llama-3.1 scaled RoPE cos/sin tables inside enclave memory."""
    rope_theta = getattr(config, "rope_theta", 500000.0)
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )

    rope_scaling = getattr(config, "rope_scaling", None) or {}
    if rope_scaling.get("rope_type") == "llama3":
        factor = rope_scaling.get("factor", 8.0)
        low_freq_factor = rope_scaling.get("low_freq_factor", 1.0)
        high_freq_factor = rope_scaling.get("high_freq_factor", 4.0)
        old_context_len = rope_scaling.get("original_max_position_embeddings", 8192)

        low_freq_wavelen = old_context_len / low_freq_factor
        high_freq_wavelen = old_context_len / high_freq_factor
        wavelen = 2 * math.pi / inv_freq

        inv_freq_llama = torch.where(
            wavelen > low_freq_wavelen, inv_freq / factor, inv_freq
        )
        smooth_factor = (old_context_len / wavelen - low_freq_factor) / (
            high_freq_factor - low_freq_factor
        )
        smoothed = (1 - smooth_factor) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
        is_medium = ~(wavelen < high_freq_wavelen) & ~(wavelen > low_freq_wavelen)
        inv_freq = torch.where(is_medium, smoothed, inv_freq_llama)

    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(DTYPE_WIRE), emb.sin().to(DTYPE_WIRE)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Applies RoPE to Q [1, n_heads, seq, head_dim] and K [1, n_kv_heads, seq, head_dim]."""
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    c = cos[position_ids].unsqueeze(1)  # [1, 1, seq, head_dim]
    s = sin[position_ids].unsqueeze(1)
    q_embed = (q * c) + (rotate_half(q) * s)
    k_embed = (k * c) + (rotate_half(k) * s)
    return q_embed, k_embed


class EnclaveConfidentialEngine:
    def __init__(self, asset_dir: str = "/tmp/enclave_secrets", max_cache_len: int = 4096):
        self.config = AutoConfig.from_pretrained(asset_dir, local_files_only=True)
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
            asset_dir, local_files_only=True
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.num_layers = self.config.num_hidden_layers
        self.hidden_size = self.config.hidden_size
        self.num_heads = self.config.num_attention_heads
        self.num_kv_heads = self.config.num_key_value_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.rms_eps = self.config.rms_norm_eps

        # Load T, T_inv, embed_tokens, and folded lm_head from tmpfs into Enclave RAM
        secrets = load_file(f"{asset_dir}/enclave_secrets.safetensors", device="cpu")
        self.T_T = secrets["T"].T.to(DTYPE_COMPUTE).contiguous()
        self.T_inv_T = secrets["T_inv"].T.to(DTYPE_COMPUTE).contiguous()

        self.embed_tokens = nn.Embedding(
            self.config.vocab_size, self.hidden_size, dtype=DTYPE_WIRE
        )
        self.embed_tokens.weight.data.copy_(secrets["embed_tokens.weight"])

        self.lm_head = nn.Linear(
            self.hidden_size, self.config.vocab_size, bias=False, dtype=DTYPE_WIRE
        )
        self.lm_head.weight.data.copy_(secrets["lm_head.weight"])
        del secrets

        # Precompute RoPE tables in enclave RAM
        self.cos_cache, self.sin_cache = build_llama3_rope_cache(
            max_cache_len, self.head_dim, self.config
        )

        # In-Enclave KV cache store: session_id -> [(k_layer_0, v_layer_0), ...]
        self.kv_caches: Dict[bytes, List[Tuple[torch.Tensor, torch.Tensor]]] = {}

    def _gpu_qkv_proj(
        self, sock: socket.socket, layer_idx: int, enc_normed: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sends obfuscated normalized hidden state to GPU; receives plaintext-space Q, K, V."""
        _, seq_len, hidden_dim = enc_normed.shape
        header = struct.pack("!BHII", CMD_QKV_PROJ, layer_idx, seq_len, hidden_dim)
        sock.sendall(header + enc_normed.contiguous().numpy().tobytes())

        q_dim, kv_dim = struct.unpack("!II", recv_exact(sock, 8))
        q_bytes = recv_exact(sock, seq_len * q_dim * 2)
        k_bytes = recv_exact(sock, seq_len * kv_dim * 2)
        v_bytes = recv_exact(sock, seq_len * kv_dim * 2)

        q = torch.frombuffer(bytearray(q_bytes), dtype=DTYPE_WIRE).reshape(
            1, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = torch.frombuffer(bytearray(k_bytes), dtype=DTYPE_WIRE).reshape(
            1, seq_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)
        v = torch.frombuffer(bytearray(v_bytes), dtype=DTYPE_WIRE).reshape(
            1, seq_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)
        return q, k, v

    def _gpu_o_and_mlp(
        self,
        sock: socket.socket,
        layer_idx: int,
        attn_out: torch.Tensor,
        enc_residual: torch.Tensor,
    ) -> torch.Tensor:
        """Sends attention context + obfuscated residual to GPU; receives next layer's obfuscated state."""
        _, seq_len, hidden_dim = enc_residual.shape
        header = struct.pack("!BHII", CMD_O_AND_MLP, layer_idx, seq_len, hidden_dim)
        payload = (
            attn_out.contiguous().numpy().tobytes()
            + enc_residual.contiguous().numpy().tobytes()
        )
        sock.sendall(header + payload)

        (out_dim,) = struct.unpack("!I", recv_exact(sock, 4))
        out_bytes = recv_exact(sock, seq_len * out_dim * 2)
        return torch.frombuffer(bytearray(out_bytes), dtype=DTYPE_WIRE).reshape(
            1, seq_len, out_dim
        )

    def _forward_step(
        self, sock: socket.socket, sid: bytes, enc_embeds: torch.Tensor
    ) -> torch.Tensor:
        """Runs 32 transformer blocks: GPU does rotated linear projections, Enclave holds KV cache."""
        _, seq_len, _ = enc_embeds.shape
        layer_caches = self.kv_caches.setdefault(sid, [])
        past_len = layer_caches[0][0].shape[2] if layer_caches else 0
        position_ids = torch.arange(past_len, past_len + seq_len).unsqueeze(0)

        enc_hidden = enc_embeds
        for layer_idx in range(self.num_layers):
            # 1. RMSNorm in Enclave (gamma=1.0), then GPU Q/K/V projections (cancels T)
            enc_normed = rms_norm_unit_weight(enc_hidden, self.rms_eps)
            q, k, v = self._gpu_qkv_proj(sock, layer_idx, enc_normed)

            # 2. RoPE + KV Cache Update + GQA Attention strictly inside Enclave RAM
            q, k = apply_rotary_pos_emb(
                q, k, self.cos_cache, self.sin_cache, position_ids
            )
            if len(layer_caches) <= layer_idx:
                layer_caches.append((k, v))
            else:
                prev_k, prev_v = layer_caches[layer_idx]
                k = torch.cat([prev_k, k], dim=2)
                v = torch.cat([prev_v, v], dim=2)
                layer_caches[layer_idx] = (k, v)

            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=(seq_len > 1),
                enable_gqa=(self.num_heads != self.num_kv_heads),
            )
            attn_out = attn_out.transpose(1, 2).reshape(1, seq_len, self.hidden_size)

            # 3. GPU O-proj (re-scrambles with T) + residual + obfuscated MLP
            enc_hidden = self._gpu_o_and_mlp(sock, layer_idx, attn_out, enc_hidden)

        return enc_hidden[:, -1, :]

    @torch.no_grad()
    def generate_chat_completion(
        self,
        messages: list[dict] | str,
        max_new_tokens: int = 128,
        repetition_penalty: float = 1.15,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ) -> str:
        if isinstance(messages, list):
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = messages

        # Avoid duplicate <|begin_of_text|> when chat_template already includes BOS
        add_special = not (
            self.tokenizer.bos_token and prompt.startswith(self.tokenizer.bos_token)
        )
        input_ids = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=add_special
        ).input_ids

        eot_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        stop_ids = {
            tid
            for tid in (self.tokenizer.eos_token_id, eot_id)
            if isinstance(tid, int) and tid >= 0
        }

        sid = uuid.uuid4().bytes
        gen_ids: List[int] = []

        sock = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
        sock.connect((PARENT_CID, GPU_VSOCK_PORT))
        try:
            # Scramble initial token embeddings with T inside enclave
            enc_embeds = (
                (self.embed_tokens(input_ids).to(DTYPE_COMPUTE) @ self.T_T)
                .to(DTYPE_WIRE)
                .contiguous()
            )
            enc_last = self._forward_step(sock, sid, enc_embeds)

            for _ in range(max_new_tokens):
                # Unscramble final hidden state with T_inv & project logits via folded lm_head
                plain_hidden = (enc_last.to(DTYPE_COMPUTE) @ self.T_inv_T).to(
                    DTYPE_WIRE
                )
                logits = self.lm_head(plain_hidden).squeeze(0).to(DTYPE_COMPUTE)

                # Apply repetition penalty over generated tokens so greedy/low-temp decoding never loops
                if repetition_penalty != 1.0 and gen_ids:
                    seen = torch.tensor(list(set(gen_ids)), dtype=torch.long)
                    scores = logits[seen]
                    logits[seen] = torch.where(
                        scores > 0,
                        scores / repetition_penalty,
                        scores * repetition_penalty,
                    )

                if temperature and temperature > 0.0:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                    mask = cumulative_probs - sorted_probs > top_p
                    sorted_probs[mask] = 0.0
                    sorted_probs /= sorted_probs.sum()
                    next_id = int(
                        sorted_indices[torch.multinomial(sorted_probs, num_samples=1)].item()
                    )
                else:
                    next_id = int(torch.argmax(logits, dim=-1).item())

                if next_id in stop_ids:
                    break
                gen_ids.append(next_id)

                next_enc = (
                    (
                        self.embed_tokens(torch.tensor([[next_id]])).to(DTYPE_COMPUTE)
                        @ self.T_T
                    )
                    .to(DTYPE_WIRE)
                    .contiguous()
                )
                enc_last = self._forward_step(sock, sid, next_enc)

            return self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        finally:
            self.kv_caches.pop(sid, None)
            try:
                sock.sendall(struct.pack("!B", CMD_FREE_SESSION))
                recv_exact(sock, 4)
            except OSError:
                pass
            sock.close()