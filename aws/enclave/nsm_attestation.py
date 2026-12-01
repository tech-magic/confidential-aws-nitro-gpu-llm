import ctypes
import fcntl
import os
import cbor2
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

NSM_IOCTL_REQUEST = 0xC0200A00


class Iovec(ctypes.Structure):
    _fields_ = [("iov_base", ctypes.c_void_p), ("iov_len", ctypes.c_size_t)]


class NsmMessage(ctypes.Structure):
    _fields_ = [("request", Iovec), ("response", Iovec)]


def generate_attested_session_keys(hpke_pk_raw: bytes):
    eph_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    eph_pub_der = eph_priv.public_key().public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    req_cbor = cbor2.dumps({
        "Attestation": {
            "public_key": eph_pub_der,
            "user_data": hpke_pk_raw,
            "nonce": os.urandom(16),
        }
    })
    req_buf = ctypes.create_string_buffer(req_cbor, len(req_cbor))
    resp_buf = ctypes.create_string_buffer(16384)
    msg = NsmMessage(
        request=Iovec(ctypes.addressof(req_buf), len(req_cbor)),
        response=Iovec(ctypes.addressof(resp_buf), 16384),
    )
    fd = os.open("/dev/nsm", os.O_RDWR)
    try:
        fcntl.ioctl(fd, NSM_IOCTL_REQUEST, msg)
    finally:
        os.close(fd)

    resp = cbor2.loads(resp_buf.raw)
    return eph_priv, resp["Attestation"]["document"]