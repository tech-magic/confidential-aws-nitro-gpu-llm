#!/usr/bin/env bash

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

set -euo pipefail

EIF_PATH="/home/ec2-user/aws/enclave/llama3-enclave.eif"
VENV_PY="/home/ec2-user/venv/bin/python"
PARENT_DIR="/home/ec2-user/aws/parent_host"
LOG_DIR="/home/ec2-user/logs"
ENCLAVE_CID=16
ENCLAVE_MEM_MIB=8192
ENCLAVE_CPUS=2
CONSOLE_TIMEOUT="${1:-45}"

mkdir -p "${LOG_DIR}"

echo "[DEBUG] Terminating any existing Nitro Enclave..."
nitro-cli terminate-enclave --all >/dev/null 2>&1 || true

# Ensure artifact_vsock_server.py (vsock:5001) is running
if ! pgrep -f "artifact_vsock_server.py" >/dev/null 2>&1; then
  echo "[DEBUG] Starting artifact_vsock_server.py on vsock:5001..."
  nohup "${VENV_PY}" -u "${PARENT_DIR}/artifact_vsock_server.py" </dev/null >"${LOG_DIR}/artifact_server.log" 2>&1 &
  disown
  sleep 1
fi

# Ensure vsock-proxy (8000 -> 127.0.0.1:8000) is running
if ! pgrep -f "vsock-proxy 8000" >/dev/null 2>&1; then
  echo "[DEBUG] Starting vsock-proxy (8000 -> 127.0.0.1:8000)..."
  nohup vsock-proxy 8000 127.0.0.1 8000 </dev/null >"${LOG_DIR}/vsock_proxy.log" 2>&1 &
  disown
  sleep 1
fi

echo "[DEBUG] Launching Nitro Enclave in --debug-mode (CID=${ENCLAVE_CID}, ${ENCLAVE_CPUS} vCPUs, ${ENCLAVE_MEM_MIB} MiB)..."
RUN_OUT=$(nitro-cli run-enclave \
  --eif-path "${EIF_PATH}" \
  --cpu-count "${ENCLAVE_CPUS}" \
  --memory "${ENCLAVE_MEM_MIB}" \
  --enclave-cid "${ENCLAVE_CID}" \
  --debug-mode)

ENCLAVE_ID=$(echo "${RUN_OUT}" | jq -r '.EnclaveID')
echo "[DEBUG] Started EnclaveID: ${ENCLAVE_ID}"
echo "[DEBUG] Attaching to console for ${CONSOLE_TIMEOUT}s (Ctrl+C to detach early)..."

timeout "${CONSOLE_TIMEOUT}" nitro-cli console --enclave-id "${ENCLAVE_ID}" || true