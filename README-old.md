# Confidential Nitro Enclave & GPU LLM Inference (`g4dn.xlarge`)

This repository implements an end-to-end confidential LLM inference architecture combining an **AWS Nitro Enclave** (for hardware-isolated cryptographic key management, embedding lookups, and vocabulary projection) with an **NVIDIA T4 GPU** on a `g4dn.xlarge` EC2 instance (for accelerated transformer layer execution).

## Security & Architecture Overview

* **Zero Plaintext Exposure on AWS Host/GPU:** Plaintext prompts, token IDs, `embed_tokens`, `lm_head`, and the bilateral obfuscation matrices ($T = DQ$ and $T^{-1}$) reside strictly inside the Nitro Enclave's isolated RAM (`3,584 MiB`).
* **Spectral Alignment Protection:** Transformer weights on the GPU are bilaterally scaled and rotated ($W T^{-1}$ and $T W$), breaking singular-value invariance against SVD/Procrustes alignment attacks.
* **Local Key Broker & Hardware Attestation:** Your local workstation holds the master RSA-4096 private key (`broker_priv.pem`). At boot, the Nitro Enclave proves its identity via `/dev/nsm` (`PCR0` measurement) before receiving the Data Encryption Key (DEK) to unseal its secrets in RAM.
* **End-to-End HPKE Encryption (RFC 9180):** OpenAI-compatible chat requests are encrypted on your workstation using the enclave's hardware-attested X25519 HPKE public key (`pkR`) and decrypted only inside enclave memory.

---

## Repository Structure

```text
confidential-nitro-gpu-llm/
├── README.md
├── shared/
│   └── hpke_wire.py                  # Shared RFC 9180 HPKE (X25519 + ChaCha20Poly1305) framing
├── local/                            # Runs on your MacBook / local workstation
│   ├── requirements-local.txt
│   ├── scripts/
│   │   ├── split_and_obfuscate.py    # Offline AWQ unpacker + T=DQ bilateral obfuscator
│   │   └── seal_local.py             # Generates local RSA-4096 keys & AES-GCM seals enclave bundle
│   ├── broker/
│   │   └── local_key_broker.py       # Verifies NSM attestation (PCR0), unwraps DEK, & proxies OpenAI HPKE
│   ├── client/
│   │   └── test_openai_client.py     # Standard OpenAI Python SDK test client
│   └── certs/
│       └── .gitkeep                  # Holds AWS_NitroEnclaves_Root-G1.pem, broker_priv.pem, broker_pub.pem
└── aws/                              # Runs on AWS EC2 (g4dn.xlarge) + Nitro Enclave
    ├── terraform/
    │   ├── main.tf                   # Provisions g4dn.xlarge (AL2023 GPU AMI + enclave_options = true)
    │   ├── variables.tf
    │   └── outputs.tf
    ├── parent_host/
    │   ├── requirements-gpu.txt
    │   ├── gpu_vsock_server.py       # Serves rotated transformer layers + DynamicCache on T4 GPU (vsock:5000)
    │   ├── artifact_vsock_server.py  # Streams wrapped_dek.bin + sealed_bundle.enc to Enclave (vsock:5001)
    │   └── start_host_services.sh    # Launches vsock-proxy, artifact server, GPU server, and Nitro Enclave
    └── enclave/
        ├── Dockerfile.enclave        # Minimal AL2023 CPU PyTorch + pyhpke + cbor2 image
        ├── build_eif.sh              # Builds .eif image and prints PCR0 for local_key_broker.py
        ├── nsm_attestation.py        # /dev/nsm ioctl attestation binding ephemeral RSA + HPKE X25519 keys
        ├── unseal_startup.py         # Stream-decrypts 2.05 GiB bundle into /dev/shm (3,584 MiB RAM safe)
        ├── enclave_engine.py         # Holds embed_tokens, lm_head, T=DQ; communicates with GPU vsock:5000
        └── enclave_worker.py         # Listens on vsock:8443 for HPKE-encrypted OpenAI chat requests
```

---

## Prerequisites

* **Local Workstation:** Python 3.11+, Terraform (`>= 1.5`), AWS CLI configured, and ~20 GB free disk space for model splitting/sealing.
* **Hugging Face Access:** Export `HF_TOKEN` locally if downloading gated Llama models.
* **AWS Account:** Service quota enabled for `g4dn.xlarge` On-Demand or Spot instances.

---

## End-to-End Setup & Deployment Steps

### 1. Prepare & Seal Model Locally (On Your Laptop)

Unpack the AWQ model, apply bilateral $T = DQ$ obfuscation, generate your local RSA-4096 keypair, and AES-GCM seal the enclave secrets:

```bash
cd local/
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-local.txt

# Download official AWS Nitro Root CA
curl -sL https://aws-nitro-enclaves.amazonaws.com/AWS_NitroEnclaves_Root-G1.zip -o root.zip
unzip -p root.zip > certs/AWS_NitroEnclaves_Root-G1.pem && rm root.zip

# Split AWQ model with T = D @ Q obfuscation & seal enclave secrets with your local RSA-4096 key
python scripts/split_and_obfuscate.py --out-dir ./build_artifacts
python scripts/seal_local.py
```

> **Security Note:** Never copy `local/certs/broker_priv.pem` off your workstation.

---

### 2. Provision `g4dn.xlarge` on AWS

Deploy the EC2 instance with Nitro Enclaves enabled (`enclave_options = true`) and `3,584 MiB` RAM reserved for the enclave:

```bash
cd ../aws/terraform
terraform init
terraform apply -var="allowed_ssh_cidr=$(curl -s https://checkip.amazonaws.com)/32"
```

---

### 3. Upload Code & Encrypted Artifacts to EC2 and Build `.eif`

Transfer the obfuscated GPU weights, encrypted enclave bundle, and source files to the EC2 host, then build the Nitro Enclave Image Format (`.eif`) file:

```bash
EC2_IP=$(terraform output -raw ec2_public_ip)
cd ../..

ssh ec2-user@$EC2_IP "mkdir -p ~/artifacts/config"

# Upload only the GPU layers, config, and encrypted enclave bundle (never upload broker_priv.pem!)
scp local/build_artifacts/gpu_rotated_layers.safetensors \
    local/build_artifacts/sealed_bundle.enc \
    local/build_artifacts/wrapped_dek.bin \
    ec2-user@$EC2_IP:~/artifacts/

scp local/build_artifacts/enclave_secrets/config.json ec2-user@$EC2_IP:~/artifacts/config/
scp -r shared aws ec2-user@$EC2_IP:~/

# Build .eif on EC2 and record the printed PCR0 measurement
ssh ec2-user@$EC2_IP "python3.11 -m venv ~/venv && ~/venv/bin/pip install -r ~/aws/parent_host/requirements-gpu.txt && bash ~/aws/enclave/build_eif.sh"
```

Copy the 96-character `PCR0` hash printed in the JSON output of `nitro-cli build-enclave` for the next step.

---

### 4. Start Local Key Broker + Bidirectional SSH Tunnel + EC2 Enclave

Open three terminal sessions on your local workstation:

#### Terminal 1 (Laptop) — Start the Attested Key Broker
Set `EXPECTED_PCR0` to the hash from Step 3 and launch the local FastAPI broker + HPKE OpenAI gateway:

```bash
source local/.venv/bin/activate
export EXPECTED_PCR0="<96_HEX_CHAR_PCR0_FROM_BUILD_EIF>"
uvicorn local.broker.local_key_broker:app --host 127.0.0.1 --port 8080
```

#### Terminal 2 (Laptop) — Establish Bidirectional Encrypted SSH Tunnel
Forward local port `8443` to EC2 port `8443` (Enclave HPKE ingress) and reverse-forward EC2 port `8000` to local port `8080` (your Key Broker):

```bash
ssh -N -L 8443:127.0.0.1:8443 -R 8000:127.0.0.1:8080 ec2-user@$EC2_IP
```

#### Terminal 3 (Laptop) — Boot EC2 GPU Server & Nitro Enclave
Launch `vsock-proxy`, the artifact streamer (`vsock:5001`), the T4 GPU backbone server (`vsock:5000`), and the Nitro Enclave (`CID 16`):

```bash
ssh ec2-user@$EC2_IP "bash ~/aws/parent_host/start_host_services.sh"
```

---

### 5. Run OpenAI SDK Inference

Watch **Terminal 1** until you see confirmation that the enclave attested and unsealed its weights:

```text
[BROKER] Attested Enclave PCR0=... | Registered X25519 HPKE key.
```

Then run the OpenAI test client from your local workstation:

```bash
source local/.venv/bin/activate
python local/client/test_openai_client.py
```

---

## Troubleshooting

* **Enclave Out-of-Memory (`3,584 MiB` limit):** Verify `/etc/nitro_enclaves/allocator.yaml` has `memory_mib: 3584` and `nitro-enclaves-allocator.service` is active before running `start_host_services.sh`.
* **Attestation Rejected (`PCR0 mismatch`):** Any change to `Dockerfile.enclave`, `shared/hpke_wire.py`, or `aws/enclave/*.py` changes `PCR0`. Re-run `build_eif.sh` and update `EXPECTED_PCR0` in Terminal 1.
* **Connection Refused on `127.0.0.1:8000` inside Enclave:** Ensure the SSH tunnel in Terminal 2 (`-R 8000:127.0.0.1:8080`) is connected before starting the enclave in Terminal 3.