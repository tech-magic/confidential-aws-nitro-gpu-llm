#!/usr/bin/env bash
set -euo pipefail

EIF_PATH="/home/ec2-user/aws/enclave/llama3-enclave.eif"
VENV_PY="/home/ec2-user/venv/bin/python"
PARENT_DIR="/home/ec2-user/aws/parent_host"
LOG_DIR="/home/ec2-user/logs"
ENCLAVE_CID=16
ENCLAVE_MEM_MIB=6144
ENCLAVE_CPUS=2

mkdir -p "${LOG_DIR}"

# 0. Clean up any existing enclave or stale parent-host daemons
nitro-cli terminate-enclave --all >/dev/null 2>&1 || true
pkill -f "vsock-proxy 8000" >/dev/null 2>&1 || true
pkill -f "artifact_vsock_server.py" >/dev/null 2>&1 || true
pkill -f "gpu_vsock_server.py" >/dev/null 2>&1 || true
pkill -f "vsock_tcp_bridge.py" >/dev/null 2>&1 || true
sleep 1

# 1. Forward Enclave vsock:8000 -> localhost:8000 (SSH reverse tunnel to local Key Broker)
echo "[HOST] Starting vsock-proxy (8000 -> 127.0.0.1:8000)..."
nohup vsock-proxy 8000 127.0.0.1 8000 </dev/null >"${LOG_DIR}/vsock_proxy.log" 2>&1 &
disown

# 2. Start Artifact Streamer (vsock:5001) & GPU Backbone Server (vsock:5000)
echo "[HOST] Starting artifact_vsock_server.py and gpu_vsock_server.py..."
nohup "${VENV_PY}" -u "${PARENT_DIR}/artifact_vsock_server.py" </dev/null >"${LOG_DIR}/artifact_server.log" 2>&1 &
disown

nohup "${VENV_PY}" -u "${PARENT_DIR}/gpu_vsock_server.py" </dev/null >"${LOG_DIR}/gpu_server.log" 2>&1 &
disown

# Wait until T4 GPU finishes loading all 4 rotated safetensor shards (~14 GB) into VRAM
echo "[HOST] Waiting for T4 GPU backbone to load shards into VRAM..."
for _ in $(seq 1 60); do
  if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then
    break
  fi
  sleep 2
done
sleep 3

# 3. Boot Nitro Enclave (CID 16, 2 vCPU, 6144 MiB RAM)
echo "[HOST] Launching Nitro Enclave (CID=${ENCLAVE_CID}, ${ENCLAVE_CPUS} vCPUs, ${ENCLAVE_MEM_MIB} MiB)..."
nitro-cli run-enclave \
  --eif-path "${EIF_PATH}" \
  --cpu-count "${ENCLAVE_CPUS}" \
  --memory "${ENCLAVE_MEM_MIB}" \
  --enclave-cid "${ENCLAVE_CID}"

# 4. Start detached TCP-to-vsock bridge (8443 -> Enclave HPKE, 2222 -> Enclave SSH)
echo "[HOST] Starting vsock_tcp_bridge.py..."
nohup "${VENV_PY}" -u "${PARENT_DIR}/vsock_tcp_bridge.py" </dev/null >"${LOG_DIR}/vsock_bridge.log" 2>&1 &
disown

echo "[HOST] All background services and Nitro Enclave are running. Logs written to ${LOG_DIR}/"
nitro-cli describe-enclaves