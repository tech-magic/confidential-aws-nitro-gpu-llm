import base64
import ctypes
import fcntl
import io
import os
import gc
import json
import socket
import struct
import tarfile
import time
import cbor2
import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ARTIFACT_VSOCK_CID = 3
ARTIFACT_VSOCK_PORT = 5001
UNSEAL_DIR = "/tmp/enclave_secrets"
MAX_ARTIFACT_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB sanity bound

NSM_IOCTL_MAGIC = 0x0A
NSM_REQUEST_MAX_SIZE = 0x1000
NSM_RESPONSE_MAX_SIZE = 0x3000
_IOC_NRBITS = 8
_IOC_TYPEBITS = 8
_IOC_SIZEBITS = 14
_IOC_DIRBITS = 2
_IOC_NRSHIFT = 0
_IOC_TYPESHIFT = _IOC_NRSHIFT + _IOC_NRBITS
_IOC_SIZESHIFT = _IOC_TYPESHIFT + _IOC_TYPEBITS
_IOC_DIRSHIFT = _IOC_SIZESHIFT + _IOC_SIZEBITS
_IOC_WRITE = 1
_IOC_READ = 2


def _iowr(ioc_type: int, nr: int, size: int) -> int:
    return (
        ((_IOC_READ | _IOC_WRITE) << _IOC_DIRSHIFT)
        | (ioc_type << _IOC_TYPESHIFT)
        | (nr << _IOC_NRSHIFT)
        | (size << _IOC_SIZESHIFT)
    )


class _Iovec(ctypes.Structure):
    _fields_ = [
        ("iov_base", ctypes.c_void_p),
        ("iov_len", ctypes.c_size_t),
    ]


class _NsmMessage(ctypes.Structure):
    _fields_ = [
        ("request", _Iovec),
        ("response", _Iovec),
    ]

def post_vsock_json(cid: int, port: int, path: str, payload: dict) -> dict:
    """Send an HTTP/1.1 POST JSON request directly over AF_VSOCK to vsock-proxy."""
    body = json.dumps(payload).encode("utf-8")
    req = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body

    s = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
    s.settimeout(60.0)
    try:
        s.connect((cid, port))
        s.sendall(req)
        chunks = []
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
    finally:
        s.close()

    raw = b"".join(chunks)
    if b"\r\n\r\n" not in raw:
        raise ConnectionError("Incomplete HTTP response from vsock-proxy")
    header_bytes, resp_body = raw.split(b"\r\n\r\n", 1)
    status_line = header_bytes.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
    parts = status_line.split(" ")
    status_code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
    if status_code != 200:
        raise RuntimeError(f"Key Broker HTTP {status_code}: {resp_body.decode('utf-8', errors='replace')}")
    return json.loads(resp_body.decode("utf-8"))

def get_attestation_doc(
    public_key_der: bytes,
    user_data: bytes | None = None,
    nonce: bytes | None = None,
) -> bytes:
    """Request a hardware-signed COSE_Sign1 attestation document from /dev/nsm."""
    req_map: dict[str, bytes] = {"public_key": public_key_der}
    if user_data is not None:
        req_map["user_data"] = user_data
    if nonce is not None:
        req_map["nonce"] = nonce
    req_cbor = cbor2.dumps({"Attestation": req_map})

    req_buf = ctypes.create_string_buffer(req_cbor, NSM_REQUEST_MAX_SIZE)
    resp_buf = ctypes.create_string_buffer(NSM_RESPONSE_MAX_SIZE)

    msg = _NsmMessage(
        request=_Iovec(ctypes.addressof(req_buf), len(req_cbor)),
        response=_Iovec(ctypes.addressof(resp_buf), NSM_RESPONSE_MAX_SIZE),
    )

    ioctl_cmd = _iowr(NSM_IOCTL_MAGIC, 0, ctypes.sizeof(_NsmMessage))
    fd = os.open("/dev/nsm", os.O_RDWR)
    try:
        fcntl.ioctl(fd, ioctl_cmd, msg)
    finally:
        os.close(fd)

    raw_resp = resp_buf.raw[: msg.response.iov_len]
    decoded = cbor2.loads(raw_resp)
    if "Attestation" not in decoded or "document" not in decoded["Attestation"]:
        raise RuntimeError(f"NSM attestation failed: {decoded}")
    return decoded["Attestation"]["document"]


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(min(65536, n - len(buf)))
        if not chunk:
            raise ConnectionError("Host vsock closed early")
        buf.extend(chunk)
    return bytes(buf)


def fetch_host_artifact(filename: str) -> bytes:
    while True:
        s = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
        try:
            s.connect((ARTIFACT_VSOCK_CID, ARTIFACT_VSOCK_PORT))
            name_bytes = filename.encode("utf-8")
            s.sendall(struct.pack("!I", len(name_bytes)) + name_bytes)
            (data_len,) = struct.unpack("!Q", recv_exact(s, 8))
            if data_len == 0:
                raise FileNotFoundError(f"Host artifact missing: {filename}")
            if data_len > MAX_ARTIFACT_BYTES:
                raise ValueError(f"Invalid artifact length {data_len} for {filename}")
            return recv_exact(s, data_len)
        except (ConnectionResetError, ConnectionRefusedError, TimeoutError, OSError) as exc:
            print(f"[ENCLAVE] Waiting for host artifact server on vsock:{ARTIFACT_VSOCK_PORT} ({exc})...", flush=True)
            time.sleep(2)
        finally:
            s.close()


def generate_attested_session_keys(hpke_pk_raw: bytes | None = None):
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_der = priv.public_key().public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    att_doc = get_attestation_doc(pub_der, user_data=hpke_pk_raw)
    return priv, att_doc


def unseal_to_shm(hpke_pk_raw: bytes | None = None, unseal_dir: str = UNSEAL_DIR) -> str:
    os.makedirs(unseal_dir, exist_ok=True)
    os.chmod(unseal_dir, 0o700)

    print("[ENCLAVE] Fetching wrapped_dek.bin from host...", flush=True)
    wrapped_dek = fetch_host_artifact("wrapped_dek.bin")
    print(f"[ENCLAVE] Fetched wrapped_dek.bin ({len(wrapped_dek)} bytes).", flush=True)

    print("[ENCLAVE] Fetching sealed_bundle.enc from host...", flush=True)
    sealed_bundle = fetch_host_artifact("sealed_bundle.enc")
    print(f"[ENCLAVE] Fetched sealed_bundle.enc ({len(sealed_bundle)} bytes).", flush=True)

    config_bytes = fetch_host_artifact("config/config.json")
    with open(os.path.join(unseal_dir, "config.json"), "wb") as f:
        f.write(config_bytes)
    print("[ENCLAVE] Fetched config/config.json.", flush=True)

    print("[ENCLAVE] Generating NSM attestation document + ephemeral RSA-2048 key...", flush=True)
    eph_priv, att_doc = generate_attested_session_keys(hpke_pk_raw=hpke_pk_raw)

    if not hpke_pk_raw:
        raise ValueError("hpke_pk_raw is required for Key Broker attestation binding")

    req_payload = {
        "attestation_doc_b64": base64.b64encode(att_doc).decode("ascii"),
        "wrapped_dek_b64": base64.b64encode(wrapped_dek).decode("ascii"),
        "hpke_pk_b64": base64.b64encode(hpke_pk_raw).decode("ascii"),
    }

    while True:
        try:
            resp_json = post_vsock_json(ARTIFACT_VSOCK_CID, 8000, "/unseal-dek", req_payload)
            ephemeral_wrapped_dek = base64.b64decode(
                resp_json["ephemeral_wrapped_dek_b64"]
            )
            break
        except Exception as exc:
            print(
                f"[ENCLAVE] Waiting for Key Broker over vsock:3:8000 ({exc})...",
                flush=True,
            )
            time.sleep(3)

    dek = eph_priv.decrypt(
        ephemeral_wrapped_dek,
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )

    print("[ENCLAVE] Decrypting sealed_bundle.enc via AES-GCM...", flush=True)
    nonce = bytes(sealed_bundle[:12])
    tar_bytes = AESGCM(dek).decrypt(nonce, memoryview(sealed_bundle)[12:], None)
    del dek, sealed_bundle
    gc.collect()

    print("[ENCLAVE] Extracting decrypted tar.gz into tmpfs...", flush=True)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        tar.extractall(path=unseal_dir, filter="data")
    del tar_bytes
    gc.collect()

    print(f"[ENCLAVE] Unsealed enclave secrets in tmpfs: {unseal_dir}", flush=True)
    return unseal_dir


unseal_to_tmpfs = unseal_to_shm