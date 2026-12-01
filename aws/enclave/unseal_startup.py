import base64
import json
import os
import socket
import struct
import tarfile
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from nsm_attestation import generate_attested_session_keys

PARENT_CID = 3
ARTIFACT_PORT = 5001
BROKER_VSOCK_PORT = 8000
UNSEAL_DIR = "/dev/shm/model_assets"


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("vsock closed early")
        buf.extend(chunk)
    return bytes(buf)


def request_dek_from_local_broker(att_doc: bytes, wrapped_dek: bytes, hpke_pk_raw: bytes) -> bytes:
    body = json.dumps({
        "attestation_doc_b64": base64.b64encode(att_doc).decode("ascii"),
        "wrapped_dek_b64": base64.b64encode(wrapped_dek).decode("ascii"),
        "hpke_pk_b64": base64.b64encode(hpke_pk_raw).decode("ascii"),
    }).encode("utf-8")

    http_req = (
        b"POST /unseal-dek HTTP/1.1\r\n"
        b"Host: 127.0.0.1:8000\r\n"
        b"Content-Type: application/json\r\n"
        b"Connection: close\r\n"
        + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        + body
    )

    sock = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
    sock.connect((PARENT_CID, BROKER_VSOCK_PORT))
    sock.sendall(http_req)
    raw_resp = bytearray()
    while chunk := sock.recv(8192):
        raw_resp.extend(chunk)
    sock.close()

    header_bytes, resp_body = bytes(raw_resp).split(b"\r\n\r\n", 1)
    if b"200 OK" not in header_bytes:
        raise RuntimeError(f"Broker rejected attestation: {header_bytes.decode()} {resp_body.decode()}")
    data = json.loads(resp_body)
    return base64.b64decode(data["ephemeral_wrapped_dek_b64"])


def unseal_to_shm(hpke_pk_raw: bytes):
    os.makedirs(UNSEAL_DIR, exist_ok=True)
    eph_priv, att_doc = generate_attested_session_keys(hpke_pk_raw)

    art_sock = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
    art_sock.connect((PARENT_CID, ARTIFACT_PORT))

    (dek_len,) = struct.unpack("!I", recv_exact(art_sock, 4))
    wrapped_dek = recv_exact(art_sock, dek_len)

    re_wrapped_dek = request_dek_from_local_broker(att_doc, wrapped_dek, hpke_pk_raw)
    plaintext_dek = eph_priv.decrypt(
        re_wrapped_dek,
        padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
    )
    aesgcm = AESGCM(plaintext_dek)

    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(write_fd)
        with os.fdopen(read_fd, "rb") as pipe_in:
            with tarfile.open(fileobj=pipe_in, mode="r|") as tar:
                tar.extractall(path=UNSEAL_DIR)
        os._exit(0)
    else:
        os.close(read_fd)
        idx = 0
        with os.fdopen(write_fd, "wb") as pipe_out:
            while True:
                (ct_len,) = struct.unpack("!I", recv_exact(art_sock, 4))
                if ct_len == 0:
                    break
                nonce = recv_exact(art_sock, 12)
                ct = recv_exact(art_sock, ct_len)
                pipe_out.write(aesgcm.decrypt(nonce, ct, struct.pack("!Q", idx)))
                idx += 1
        os.waitpid(pid, 0)
        art_sock.close()