import socket
import struct
import uuid
import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache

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


def load_gpu_backbone(config_dir: str, weights_path: str):
    config = AutoConfig.from_pretrained(config_dir)
    if hasattr(config, "quantization_config"):
        delattr(config, "quantization_config")

    with torch.device("meta"):
        full_model = AutoModelForCausalLM.from_config(config, dtype=DTYPE)
    backbone = full_model.model
    del backbone.embed_tokens
    del full_model.lm_head
    backbone.to_empty(device=DEVICE)

    state_dict = load_file(weights_path, device=DEVICE)
    backbone.load_state_dict(state_dict, strict=True)
    backbone.eval()
    torch.cuda.empty_cache()
    return backbone


@torch.no_grad()
def handle_client(conn: socket.socket, backbone):
    try:
        while True:
            hdr = conn.recv(1)
            if not hdr:
                break
            cmd = hdr[0]
            sid = str(uuid.UUID(bytes=recv_exact(conn, 16)))

            if cmd == 0x02:
                KV_SESSIONS.pop(sid, None)
                torch.cuda.empty_cache()
                conn.sendall(struct.pack("!I", 0))
                continue

            seq_len, hidden_dim = struct.unpack("!II", recv_exact(conn, 8))
            payload = recv_exact(conn, seq_len * hidden_dim * 2)
            enc_embeds = (
                torch.frombuffer(bytearray(payload), dtype=DTYPE)
                .reshape(1, seq_len, hidden_dim)
                .to(DEVICE, non_blocking=True)
            )
            cache = KV_SESSIONS.setdefault(sid, DynamicCache())
            out = backbone(inputs_embeds=enc_embeds, past_key_values=cache, use_cache=True)
            last_hidden = out.last_hidden_state[:, -1, :].contiguous().cpu()
            conn.sendall(struct.pack("!I", hidden_dim) + last_hidden.numpy().tobytes())
    finally:
        conn.close()


def main():
    backbone = load_gpu_backbone("/home/ec2-user/artifacts/config", "/home/ec2-user/artifacts/gpu_rotated_layers.safetensors")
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