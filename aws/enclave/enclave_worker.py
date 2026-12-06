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

import gc
import json
import logging
import socket
import sys
import time
import traceback
import uuid
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from enclave_engine import EnclaveConfidentialEngine
from hpke_wire import generate_enclave_hpke_keypair, hpke_open_request, seal_response
from unseal_startup import UNSEAL_DIR, unseal_to_shm


class VsockLogHandler(logging.Handler):
    """Stream production enclave logs over AF_VSOCK (3, 5002) to parent EC2 host."""
    def __init__(self, cid: int = 3, port: int = 5002):
        super().__init__()
        self.cid = cid
        self.port = port

    def emit(self, record: logging.LogRecord) -> None:
        msg = (self.format(record) + "\n").encode("utf-8", errors="replace")
        try:
            s = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
            s.settimeout(1.0)
            s.connect((self.cid, self.port))
            s.sendall(msg)
            s.close()
        except OSError:
            pass


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [ENCLAVE-WORKER] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), VsockLogHandler()],
    force=True,
)
logger = logging.getLogger("enclave_worker")

app = FastAPI()
HPKE_KEYPAIR, HPKE_PK_RAW = generate_enclave_hpke_keypair()
ENGINE: EnclaveConfidentialEngine | None = None

LLAMA3_CHAT_TEMPLATE = (
    r"{% for message in messages %}"
    r"{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] | trim + '<|eot_id|>' }}"
    r"{% endfor %}"
    r"{% if add_generation_prompt %}"
    r"{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}"
    r"{% endif %}"
)

class HpkeEnvelope(BaseModel):
    enc_b64: str
    ciphertext_b64: str


@app.post("/hpke/infer")
def infer(envelope: HpkeEnvelope):
    if ENGINE is None:
        raise HTTPException(status_code=503, detail="EnclaveConfidentialEngine not initialized")
    try:
        pt_bytes, resp_key = hpke_open_request(HPKE_KEYPAIR, envelope.model_dump())
        req = json.loads(pt_bytes)
        logger.info("Received HPKE inference request (model=%s, max_tokens=%s)", req.get("model"), req.get("max_tokens"))
        prompt = ENGINE.tokenizer.apply_chat_template(req["messages"], tokenize=False, add_generation_prompt=True)
        reply_text = ENGINE.generate_chat_completion(prompt, max_new_tokens=req.get("max_tokens", 128))
        resp_obj = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.get("model", "Meta-Llama-3.1-8B-Instruct-Confidential"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply_text}, "finish_reason": "stop"}],
        }
        return seal_response(resp_key, json.dumps(resp_obj).encode("utf-8"))
    except Exception as exc:
        logger.error("Inference failure:\n%s", traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    try:
        logger.info("Starting attested unsealing into %s...", UNSEAL_DIR)
        unseal_to_shm(HPKE_PK_RAW)
        gc.collect()

        logger.info("Initializing EnclaveConfidentialEngine from %s...", UNSEAL_DIR)
        ENGINE = EnclaveConfidentialEngine(UNSEAL_DIR)
        if not getattr(ENGINE.tokenizer, "chat_template", None):
            ENGINE.tokenizer.chat_template = LLAMA3_CHAT_TEMPLATE
        
        gc.collect()
        logger.info("EnclaveConfidentialEngine loaded successfully. Binding vsock:8443...")

        sock = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((socket.VMADDR_CID_ANY, 8443))
        sock.listen(32)
        logger.info("Listening for HPKE requests on vsock:8443.")
        uvicorn.Server(uvicorn.Config(app=app, log_level="info")).run(sockets=[sock])
    except Exception:
        logger.critical("FATAL crash in enclave_worker.py:\n%s", traceback.format_exc())
        # Keep enclave alive briefly so log socket flushes and SSH port 2222 remains inspectable
        time.sleep(30)
        raise