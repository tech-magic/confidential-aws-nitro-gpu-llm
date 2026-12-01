import json
import socket
import time
import uuid
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from enclave_engine import EnclaveConfidentialEngine
from hpke_wire import generate_enclave_hpke_keypair, hpke_open_request, seal_response
from unseal_startup import UNSEAL_DIR, unseal_to_shm

app = FastAPI()
HPKE_KEYPAIR, HPKE_PK_RAW = generate_enclave_hpke_keypair()
ENGINE: EnclaveConfidentialEngine | None = None


class HpkeEnvelope(BaseModel):
    enc_b64: str
    ciphertext_b64: str


@app.post("/hpke/infer")
def infer(envelope: HpkeEnvelope):
    pt_bytes, resp_key = hpke_open_request(HPKE_KEYPAIR, envelope.model_dump())
    req = json.loads(pt_bytes)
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


if __name__ == "__main__":
    unseal_to_shm(HPKE_PK_RAW)
    ENGINE = EnclaveConfidentialEngine(UNSEAL_DIR)

    sock = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((socket.VMADDR_CID_ANY, 8443))
    sock.listen(32)
    uvicorn.Server(uvicorn.Config(app=app, log_level="warning")).run(sockets=[sock])