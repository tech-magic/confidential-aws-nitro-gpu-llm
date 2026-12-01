import socket
import struct
import uuid
import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer

PARENT_CID = 3
GPU_VSOCK_PORT = 5000
DTYPE = torch.float32


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("GPU vsock closed")
        buf.extend(chunk)
    return bytes(buf)


class EnclaveConfidentialEngine:
    def __init__(self, asset_dir: str):
        self.config = AutoConfig.from_pretrained(asset_dir, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(asset_dir, local_files_only=True)

        secrets = load_file(f"{asset_dir}/enclave_secrets.safetensors", device="cpu")
        self.T_T = secrets["T"].T.to(DTYPE).contiguous()
        self.T_inv_T = secrets["T_inv"].T.to(DTYPE).contiguous()

        self.embed_tokens = nn.Embedding(self.config.vocab_size, self.config.hidden_size, dtype=torch.float16)
        self.embed_tokens.weight.data.copy_(secrets["embed_tokens.weight"])

        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False, dtype=torch.float16)
        self.lm_head.weight.data.copy_(secrets["lm_head.weight"])

    def _gpu_step(self, sock: socket.socket, sid: bytes, enc_embeds_fp16: torch.Tensor) -> torch.Tensor:
        _, seq_len, hidden_dim = enc_embeds_fp16.shape
        sock.sendall(struct.pack("!B16sII", 0x01, sid, seq_len, hidden_dim) + enc_embeds_fp16.numpy().tobytes())
        (out_dim,) = struct.unpack("!I", recv_exact(sock, 4))
        raw = recv_exact(sock, out_dim * 2)
        return torch.frombuffer(bytearray(raw), dtype=torch.float16).reshape(1, out_dim)

    @torch.no_grad()
    def generate_chat_completion(self, prompt: str, max_new_tokens: int = 128) -> str:
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids
        sid = uuid.uuid4().bytes
        gen_ids = []

        sock = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
        sock.connect((PARENT_CID, GPU_VSOCK_PORT))
        try:
            enc_embeds = (self.embed_tokens(input_ids).to(DTYPE) @ self.T_T).to(torch.float16).contiguous()
            enc_hidden = self._gpu_step(sock, sid, enc_embeds)

            for _ in range(max_new_tokens):
                plain_hidden = (enc_hidden.to(DTYPE) @ self.T_inv_T).to(torch.float16)
                next_id = int(torch.argmax(self.lm_head(plain_hidden), dim=-1).item())
                if next_id == self.tokenizer.eos_token_id:
                    break
                gen_ids.append(next_id)
                next_enc = (
                    self.embed_tokens(torch.tensor([[next_id]])).to(DTYPE) @ self.T_T
                ).to(torch.float16).contiguous()
                enc_hidden = self._gpu_step(sock, sid, next_enc)

            return self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        finally:
            sock.sendall(struct.pack("!B16s", 0x02, sid))
            recv_exact(sock, 4)
            sock.close()