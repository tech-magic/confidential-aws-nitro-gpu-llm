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

import base64
import json
import logging
import os
import sys
import time
import traceback
import cbor2
import httpx
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pycose.keys import EC2Key
from pycose.messages import CoseMessage, Sign1Message
from pydantic import BaseModel

# Configure verbose, immediately-flushed logging for launchd / stderr visibility
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] [BROKER] %(message)s",
    stream=sys.stderr,
    force=True,
)
logger = logging.getLogger("local_key_broker")

SHARED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../shared"))
sys.path.insert(0, SHARED_DIR)
try:
    from hpke_wire import hpke_seal_request, open_response
    logger.info("Loaded shared hpke_wire module from %s", SHARED_DIR)
except Exception as exc:
    logger.critical("Failed to import hpke_wire from %s:\n%s", SHARED_DIR, traceback.format_exc())
    raise

app = FastAPI(title="Local Attested Key Broker & HPKE OpenAI Gateway")

try:
    raw_pcr0 = os.environ.get("EXPECTED_PCR0", "").strip().lower()
    if len(raw_pcr0) != 96:
        raise ValueError(f"EXPECTED_PCR0 must be 96 hex chars, got length={len(raw_pcr0)} ('{raw_pcr0}')")
    EXPECTED_PCR0 = raw_pcr0
    logger.info("Configured EXPECTED_PCR0=%s...%s (len=%d)", EXPECTED_PCR0[:16], EXPECTED_PCR0[-16:], len(EXPECTED_PCR0))
except Exception:
    logger.critical("Invalid EXPECTED_PCR0 environment configuration:\n%s", traceback.format_exc())
    raise

ENCLAVE_INGRESS_URL = os.environ.get("ENCLAVE_INGRESS_URL", "http://127.0.0.1:8443/hpke/infer")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
CERT_DIR = os.path.join(REPO_ROOT, "local", "obfuscated_llm", "certs")
ROOT_CERT_PATH = os.path.join(CERT_DIR, "AWS_NitroEnclaves_Root-G1.pem")
BROKER_PRIV_PATH = os.path.join(CERT_DIR, "broker_priv.pem")

try:
    with open(ROOT_CERT_PATH, "rb") as f:
        ROOT_CERT = x509.load_pem_x509_certificate(f.read())
    logger.info("Loaded AWS Nitro Enclaves Root-G1 cert from %s (subject=%s)", ROOT_CERT_PATH, ROOT_CERT.subject.rfc4514_string())

    with open(BROKER_PRIV_PATH, "rb") as f:
        BROKER_PRIV_KEY = serialization.load_pem_private_key(f.read(), password=None)
    logger.info("Loaded Broker RSA private key from %s (key_size=%d bits)", BROKER_PRIV_PATH, BROKER_PRIV_KEY.key_size)
except Exception:
    logger.critical("Failed to load cryptographic certificates/keys from %s:\n%s", CERT_DIR, traceback.format_exc())
    raise

ATTESTED_STATE = {"hpke_pk_raw": None, "pcr0": None, "attested_at": None}


class UnsealRequest(BaseModel):
    attestation_doc_b64: str
    wrapped_dek_b64: str
    hpke_pk_b64: str


def _summarize_payload(obj: object, max_str_len: int = 120) -> str:
    """Format JSON payloads verbosely while truncating giant base64 fields for readable logs."""
    def _trim(val: object) -> object:
        if isinstance(val, dict):
            return {k: _trim(v) for k, v in val.items()}
        if isinstance(val, list):
            return [_trim(v) for v in val]
        if isinstance(val, str) and len(val) > max_str_len:
            return f"{val[:48]}...<{len(val)} chars>...{val[-24:]}"
        return val

    try:
        return json.dumps(_trim(obj), indent=2)
    except Exception:
        return repr(obj)


@app.middleware("http")
async def verbose_http_logger(request: Request, call_next):
    start = time.perf_counter()
    client_host = request.client.host if request.client else "unknown"
    client_port = request.client.port if request.client else 0
    raw_req = await request.body()

    try:
        parsed_req = json.loads(raw_req.decode("utf-8")) if raw_req else {}
        req_preview = _summarize_payload(parsed_req)
    except Exception:
        req_preview = raw_req[:512].decode("utf-8", errors="replace")

    logger.info(
        ">>> INCOMING %s %s from %s:%s (%d bytes)\nRequest Payload:\n%s",
        request.method,
        request.url.path,
        client_host,
        client_port,
        len(raw_req),
        req_preview,
    )

    try:
        response = await call_next(request)
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.error(
            "<<< UNHANDLED EXCEPTION on %s %s after %.1f ms:\n%s",
            request.method,
            request.url.path,
            elapsed_ms,
            traceback.format_exc(),
        )
        return JSONResponse(
            status_code=500,
            content={"detail": f"Internal broker error: {type(exc).__name__}: {exc}"},
        )

    resp_chunks = []
    async for chunk in response.body_iterator:
        resp_chunks.append(chunk)
    resp_body = b"".join(resp_chunks)
    elapsed_ms = (time.perf_counter() - start) * 1000

    try:
        parsed_resp = json.loads(resp_body.decode("utf-8")) if resp_body else {}
        resp_preview = _summarize_payload(parsed_resp, max_str_len=512)
    except Exception:
        resp_preview = resp_body[:1024].decode("utf-8", errors="replace")

    logger.info(
        "<<< RESPONSE %s %s -> HTTP %d (%.1f ms, %d bytes)\nResponse Payload:\n%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        len(resp_body),
        resp_preview,
    )

    from starlette.responses import Response
    return Response(
        content=resp_body,
        status_code=response.status_code,
        headers=dict(response.headers),
        media_type=response.media_type,
    )


def decode_nsm_cose_sign1(att_bytes: bytes) -> Sign1Message:
    """Decode AWS /dev/nsm attestation document (which omits outer CBOR Tag 18)."""
    if not att_bytes:
        raise ValueError("Empty attestation document bytes")

    first_byte = att_bytes[0]
    logger.debug("Decoding NSM COSE_Sign1 document: len=%d, first_byte=0x%02x", len(att_bytes), first_byte)

    if first_byte == 0x84:
        # Prepend CBOR Tag 18 (0xD2 = major type 6, additional info 18) for COSE_Sign1
        logger.debug("Prepending CBOR Tag 18 (0xD2) to untagged 4-element NSM COSE_Sign1 array")
        att_bytes = b"\xd2" + att_bytes

    cose_msg = CoseMessage.decode(att_bytes)
    if not isinstance(cose_msg, Sign1Message):
        raise ValueError(f"Expected COSE Sign1Message, got {type(cose_msg).__name__}")
    return cose_msg


def verify_nitro_attestation(att_bytes: bytes) -> dict:
    cose_msg = decode_nsm_cose_sign1(att_bytes)
    payload = cbor2.loads(cose_msg.payload)

    module_id = payload.get("module_id", "<missing>")
    timestamp = payload.get("timestamp", "<missing>")
    digest = payload.get("digest", "<missing>")
    pcrs = payload.get("pcrs", {})
    pcr_summary = {idx: val.hex() for idx, val in sorted(pcrs.items()) if any(val)}
    logger.info(
        "Parsed NSM attestation payload: module_id=%s, timestamp=%s, digest=%s, non_zero_pcrs=%s",
        module_id,
        timestamp,
        digest,
        pcr_summary,
    )

    leaf_cert = x509.load_der_x509_certificate(payload["certificate"])
    # AWS NSM cabundle is ordered [Root, Regional/Zonal Intermediate..., Instance CA] -> reverse to leaf-to-root
    ca_bundle = [x509.load_der_x509_certificate(c) for c in reversed(payload["cabundle"])]
    chain = [leaf_cert] + ca_bundle + [ROOT_CERT]
    logger.debug("Verifying X.509 certificate chain of length %d (leaf -> root)", len(chain))

    for i in range(len(chain) - 1):
        issuer, subject = chain[i + 1], chain[i]
        logger.debug(
            "Verifying cert[%d] (%s) signed by cert[%d] (%s)",
            i,
            subject.subject.rfc4514_string(),
            i + 1,
            issuer.subject.rfc4514_string(),
        )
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

    logger.info("COSE Sign1 signature and AWS Nitro Root-G1 certificate chain verified successfully.")
    return payload


@app.post("/unseal-dek")
def unseal_dek(req: UnsealRequest):
    try:
        att_bytes = base64.b64decode(req.attestation_doc_b64)
    except Exception as exc:
        logger.error("Invalid base64 in attestation_doc_b64:\n%s", traceback.format_exc())
        raise HTTPException(status_code=400, detail=f"Invalid attestation_doc_b64: {exc}")

    try:
        payload = verify_nitro_attestation(att_bytes)
    except Exception as exc:
        logger.error("Nitro attestation verification failed:\n%s", traceback.format_exc())
        raise HTTPException(status_code=403, detail=f"Attestation invalid: {exc}")

    try:
        pcr0_hex = payload["pcrs"][0].hex().lower()
    except Exception as exc:
        logger.error("Missing PCR0 in attestation payload:\n%s", traceback.format_exc())
        raise HTTPException(status_code=403, detail=f"Missing PCR0 in attestation document: {exc}")

    if pcr0_hex != EXPECTED_PCR0:
        logger.error("PCR0 MISMATCH! received=%s vs expected=%s", pcr0_hex, EXPECTED_PCR0)
        raise HTTPException(status_code=403, detail=f"PCR0 mismatch: received {pcr0_hex}, expected {EXPECTED_PCR0}")

    try:
        hpke_pk_raw = base64.b64decode(req.hpke_pk_b64)
    except Exception as exc:
        logger.error("Invalid base64 in hpke_pk_b64:\n%s", traceback.format_exc())
        raise HTTPException(status_code=400, detail=f"Invalid hpke_pk_b64: {exc}")

    user_data = payload.get("user_data")
    if user_data != hpke_pk_raw:
        logger.error(
            "NSM user_data mismatch! user_data=%s vs hpke_pk_raw=%s",
            user_data.hex() if isinstance(user_data, (bytes, bytearray)) else repr(user_data),
            hpke_pk_raw.hex(),
        )
        raise HTTPException(status_code=403, detail="Enclave HPKE key not bound to NSM user_data")

    try:
        wrapped_dek_bytes = base64.b64decode(req.wrapped_dek_b64)
        plaintext_dek = BROKER_PRIV_KEY.decrypt(
            wrapped_dek_bytes,
            padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
        )
        logger.info("Unwrapped DEK using broker_priv.pem (%d bytes).", len(plaintext_dek))
    except Exception as exc:
        logger.error("Failed to decrypt wrapped_dek_b64 with broker_priv.pem:\n%s", traceback.format_exc())
        raise HTTPException(status_code=400, detail=f"DEK unwrap failed: {exc}")

    try:
        enclave_eph_pub = serialization.load_der_public_key(payload["public_key"])
        re_wrapped_dek = enclave_eph_pub.encrypt(
            plaintext_dek,
            padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
        )
        logger.info("Re-wrapped DEK under enclave ephemeral RSA-2048 public key (%d bytes).", len(re_wrapped_dek))
    except Exception as exc:
        logger.error("Failed to re-wrap DEK under enclave ephemeral public key:\n%s", traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"DEK re-wrap failed: {exc}")
    finally:
        del plaintext_dek

    ATTESTED_STATE["hpke_pk_raw"] = hpke_pk_raw
    ATTESTED_STATE["pcr0"] = pcr0_hex
    ATTESTED_STATE["attested_at"] = time.time()
    logger.info(
        "SUCCESS: Attested Enclave PCR0=%s... | Registered X25519 HPKE key=%s",
        pcr0_hex[:16],
        hpke_pk_raw.hex(),
    )
    return {"ephemeral_wrapped_dek_b64": base64.b64encode(re_wrapped_dek).decode("ascii")}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "attested": ATTESTED_STATE["hpke_pk_raw"] is not None,
        "pcr0": ATTESTED_STATE["pcr0"],
        "expected_pcr0": EXPECTED_PCR0,
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    pk_raw = ATTESTED_STATE["hpke_pk_raw"]
    if not pk_raw:
        logger.warning("Rejected /v1/chat/completions: Enclave has not attested yet.")
        raise HTTPException(status_code=503, detail="Enclave has not attested yet")

    try:
        raw_body = await request.body()
        logger.debug("Sealing OpenAI request body (%d bytes) with enclave HPKE key...", len(raw_body))
        envelope, resp_key = hpke_seal_request(pk_raw, raw_body)
    except Exception as exc:
        logger.error("Failed to HPKE-seal OpenAI request:\n%s", traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"HPKE request encryption failed: {exc}")

    try:
        logger.info("Forwarding HPKE envelope to enclave ingress %s...", ENCLAVE_INGRESS_URL)
        async with httpx.AsyncClient(timeout=180.0) as client:
            resp = await client.post(ENCLAVE_INGRESS_URL, json=envelope)
            if resp.status_code >= 400:
                logger.error(
                    "Enclave ingress returned HTTP %d: %s",
                    resp.status_code,
                    resp.text[:1024],
                )
            resp.raise_for_status()
            enc_reply = resp.json()
    except httpx.ConnectError as exc:
        logger.error("Cannot connect to enclave ingress %s:\n%s", ENCLAVE_INGRESS_URL, traceback.format_exc())
        raise HTTPException(status_code=502, detail=f"Enclave ingress unreachable ({ENCLAVE_INGRESS_URL}): {exc}")
    except httpx.TimeoutException as exc:
        logger.error("Enclave inference timed out at %s:\n%s", ENCLAVE_INGRESS_URL, traceback.format_exc())
        raise HTTPException(status_code=504, detail=f"Enclave inference timed out: {exc}")
    except httpx.HTTPStatusError as exc:
        logger.error("Enclave inference HTTP error %d:\n%s", exc.response.status_code, traceback.format_exc())
        raise HTTPException(status_code=exc.response.status_code, detail=f"Enclave error: {exc.response.text}")
    except Exception as exc:
        logger.error("Unexpected error calling enclave ingress:\n%s", traceback.format_exc())
        raise HTTPException(status_code=502, detail=f"Enclave gateway error: {exc}")

    try:
        plaintext_reply_bytes = open_response(resp_key, enc_reply)
        parsed_reply = json.loads(plaintext_reply_bytes)
        logger.info("Decrypted HPKE enclave response (%d bytes).", len(plaintext_reply_bytes))
        return parsed_reply
    except Exception as exc:
        logger.error("Failed to decrypt HPKE response from enclave:\n%s", traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"HPKE response decryption failed: {exc}")