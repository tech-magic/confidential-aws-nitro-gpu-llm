import base64
import io
import socket
import struct
import tarfile
from pathlib import Path
from typing import Tuple

import httpx
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from hpke_wire import generate_enclave_hpke_keypair
from nsm_attestation import generate_attested_session_keys

PARENT_CID = 3
ARTIFACT_VSOCK_PORT = 5001
BROKER_UNSEAL_URL = "http://127.0.0.1:8000/unseal-dek"
EXTRACT_DIR = Path("/tmp/enclave_secrets")


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Parent artifact vsock closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def fetch_parent_artifact(filename: str) -> bytes:
    """Fetches wrapped_dek.bin, sealed_bundle.enc, or config/config.json over vsock."""
    name_bytes = filename.encode("utf-8")
    sock = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
    sock.connect((PARENT_CID, ARTIFACT_VSOCK_PORT))
    try:
        sock.sendall(struct.pack("!I", len(name_bytes)) + name_bytes)
        (payload_len,) = struct.unpack("!Q", _recv_exact(sock, 8))
        if payload_len == 0:
            raise FileNotFoundError(f"Parent host returned empty artifact: {filename}")
        return _recv_exact(sock, payload_len)
    finally:
        sock.close()


def stream_decrypt_and_extract(
    sealed_bytes: bytes, dek: bytes, target_dir: Path
) -> None:
    """Decrypts 16 MB AES-GCM chunks in-memory and extracts to /tmp/enclave_secrets (tmpfs)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    aesgcm = AESGCM(dek)
    cursor = 0
    idx = 0
    plaintext_tar = io.BytesIO()

    while cursor < len(sealed_bytes):
        (ct_len,) = struct.unpack("!I", sealed_bytes[cursor : cursor + 4])
        cursor += 4
        if ct_len == 0:
            break
        nonce = sealed_bytes[cursor : cursor + 12]
        cursor += 12
        ct = sealed_bytes[cursor : cursor + ct_len]
        cursor += ct_len

        chunk = aesgcm.decrypt(nonce, ct, struct.pack("!Q", idx))
        plaintext_tar.write(chunk)
        idx += 1

    plaintext_tar.seek(0)
    with tarfile.open(fileobj=plaintext_tar, mode="r|") as tar:
        tar.extractall(path=str(target_dir), filter="data")


def unseal_to_tmpfs() -> Tuple[str, object, bytes]:
    """Attests enclave via /dev/nsm, unwraps DEK via Key Broker, and extracts to /tmp/enclave_secrets."""
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    hpke_keypair, hpke_pk_raw = generate_enclave_hpke_keypair()
    eph_priv, att_doc = generate_attested_session_keys(hpke_pk_raw)

    wrapped_dek = fetch_parent_artifact("wrapped_dek.bin")
    req_payload = {
        "attestation_doc_b64": base64.b64encode(att_doc).decode("ascii"),
        "wrapped_dek_b64": base64.b64encode(wrapped_dek).decode("ascii"),
        "hpke_pk_b64": base64.b64encode(hpke_pk_raw).decode("ascii"),
    }

    with httpx.Client(timeout=60.0) as client:
        resp = client.post(BROKER_UNSEAL_URL, json=req_payload)
        resp.raise_for_status()
        ephemeral_wrapped_dek = base64.b64decode(
            resp.json()["ephemeral_wrapped_dek_b64"]
        )

    dek = eph_priv.decrypt(
        ephemeral_wrapped_dek,
        padding.OAEP(
            mgf=padding.MGF1(hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )

    sealed_bundle = fetch_parent_artifact("sealed_bundle.enc")
    stream_decrypt_and_extract(sealed_bundle, dek, EXTRACT_DIR)
    del sealed_bundle, dek, eph_priv

    config_bytes = fetch_parent_artifact("config/config.json")
    (EXTRACT_DIR / "config.json").write_bytes(config_bytes)

    print(f"[ENCLAVE] Unsealed secrets & config into tmpfs: {EXTRACT_DIR}")
    return str(EXTRACT_DIR), hpke_keypair, hpke_pk_raw