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