import base64
import json
import os
import sys
import cbor2
import httpx
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding
from fastapi import FastAPI, HTTPException, Request
from pycose.keys import EC2Key
from pycose.messages import CoseMessage, Sign1Message
from pydantic import BaseModel

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../shared")))
from hpke_wire import hpke_seal_request, open_response

app = FastAPI(title="Local Attested Key Broker & HPKE OpenAI Gateway")

EXPECTED_PCR0 = os.environ["EXPECTED_PCR0"].lower()
# Routed via SSH local port-forward: ssh -L 8443:127.0.0.1:8443 -R 8000:127.0.0.1:8080 ec2-user@<EC2_IP>
ENCLAVE_INGRESS_URL = os.environ.get("ENCLAVE_INGRESS_URL", "http://127.0.0.1:8443/hpke/infer")

CERT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../certs"))
with open(os.path.join(CERT_DIR, "AWS_NitroEnclaves_Root-G1.pem"), "rb") as f:
    ROOT_CERT = x509.load_pem_x509_certificate(f.read())
with open(os.path.join(CERT_DIR, "broker_priv.pem"), "rb") as f:
    BROKER_PRIV_KEY = serialization.load_pem_private_key(f.read(), password=None)

ATTESTED_STATE = {"hpke_pk_raw": None, "pcr0": None}


class UnsealRequest(BaseModel):
    attestation_doc_b64: str
    wrapped_dek_b64: str
    hpke_pk_b64: str


def decode_nsm_cose_sign1(att_bytes: bytes) -> Sign1Message:
    """Decode AWS /dev/nsm attestation document (which omits outer CBOR Tag 18)."""
    if att_bytes and att_bytes[0] == 0x84:
        # Prepend CBOR Tag 18 (0xD2 = major type 6, additional info 18) for COSE_Sign1
        att_bytes = b"\xd2" + att_bytes
    cose_msg = CoseMessage.decode(att_bytes)
    if not isinstance(cose_msg, Sign1Message):
        raise ValueError(f"Expected COSE Sign1Message, got {type(cose_msg).__name__}")
    return cose_msg


def verify_nitro_attestation(att_bytes: bytes) -> dict:
    cose_msg = decode_nsm_cose_sign1(att_bytes)
    payload = cbor2.loads(cose_msg.payload)

    leaf_cert = x509.load_der_x509_certificate(payload["certificate"])
    ca_bundle = [x509.load_der_x509_certificate(c) for c in payload["cabundle"]]
    chain = [leaf_cert] + ca_bundle + [ROOT_CERT]

    for i in range(len(chain) - 1):
        issuer, subject = chain[i + 1], chain[i]
        issuer.public_key().verify(
            subject.signature,
            subject.tbs_certificate_bytes,
            ec.ECDSA(subject.signature_hash_algorithm),
        )

    pub_nums = leaf_cert.public_key().public_numbers()
    cose_msg.key = EC2Key(
        crv="P_384",
        x=pub_nums.x.to_bytes(48, "big"),
        y=pub_nums.y.to_bytes(48, "big"),
    )
    if not cose_msg.verify_signature():
        raise ValueError("COSE Sign1 signature verification failed")
    return payload


@app.post("/unseal-dek")
def unseal_dek(req: UnsealRequest):
    try:
        payload = verify_nitro_attestation(base64.b64decode(req.attestation_doc_b64))
    except Exception as exc:
        raise HTTPException(status_code=403, detail=f"Attestation invalid: {exc}")

    pcr0_hex = payload["pcrs"][0].hex().lower()
    if pcr0_hex != EXPECTED_PCR0:
        raise HTTPException(status_code=403, detail=f"PCR0 mismatch: {pcr0_hex}")

    hpke_pk_raw = base64.b64decode(req.hpke_pk_b64)
    if payload.get("user_data") != hpke_pk_raw:
        raise HTTPException(status_code=403, detail="Enclave HPKE key not bound to NSM user_data")

    plaintext_dek = BROKER_PRIV_KEY.decrypt(
        base64.b64decode(req.wrapped_dek_b64),
        padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
    )

    enclave_eph_pub = serialization.load_der_public_key(payload["public_key"])
    re_wrapped_dek = enclave_eph_pub.encrypt(
        plaintext_dek,
        padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
    )

    ATTESTED_STATE["hpke_pk_raw"] = hpke_pk_raw
    ATTESTED_STATE["pcr0"] = pcr0_hex
    print(f"[BROKER] Attested Enclave PCR0={pcr0_hex[:16]}... | Registered X25519 HPKE key.", flush=True)
    return {"ephemeral_wrapped_dek_b64": base64.b64encode(re_wrapped_dek).decode("ascii")}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    pk_raw = ATTESTED_STATE["hpke_pk_raw"]
    if not pk_raw:
        raise HTTPException(status_code=503, detail="Enclave has not attested yet")

    raw_body = await request.body()
    envelope, resp_key = hpke_seal_request(pk_raw, raw_body)

    async with httpx.AsyncClient(timeout=180.0) as client:
        resp = await client.post(ENCLAVE_INGRESS_URL, json=envelope)
        resp.raise_for_status()
        enc_reply = resp.json()

    return json.loads(open_response(resp_key, enc_reply))