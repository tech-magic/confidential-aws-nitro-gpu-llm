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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARTIFACTS_SRC="$(cd "${SCRIPT_DIR}/../../../local/obfuscated_llm/build_artifacts" && pwd)"

# Prefer Homebrew rsync 3.x if installed, otherwise fall back to macOS /usr/bin/rsync with --progress
if [[ -x "/opt/homebrew/bin/rsync" ]]; then
  RSYNC_BIN="/opt/homebrew/bin/rsync"
  PROGRESS_FLAG="--info=progress2"
else
  RSYNC_BIN="rsync"
  PROGRESS_FLAG="--progress"
fi

# Extract EC2 IP and private key path from Terraform-generated inventory.ini
EC2_IP=$(awk '/^\[enclave_gpu\]/{getline; print $1}' "${SCRIPT_DIR}/inventory.ini")
KEY_REL=$(awk '/^\[enclave_gpu\]/{getline; for(i=1;i<=NF;i++) if($i ~ /^ansible_ssh_private_key_file=/){sub("ansible_ssh_private_key_file=","",$i); print $i}}' "${SCRIPT_DIR}/inventory.ini")
SSH_KEY="${SCRIPT_DIR}/${KEY_REL#./}"

if [[ -z "${EC2_IP}" || ! -f "${SSH_KEY}" ]]; then
  echo "Error: Could not parse EC2 IP or SSH key from ${SCRIPT_DIR}/inventory.ini" >&2
  exit 1
fi

SSH_OPTS="ssh -i ${SSH_KEY} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"
REMOTE_DEST="ec2-user@${EC2_IP}:/home/ec2-user/artifacts"

echo "Uploading ~16 GB artifacts to ${EC2_IP} (resumable with live progress)..."

# 1. Stream all GPU rotated safetensor shards, index manifest, sealed bundle, and wrapped DEK
"${RSYNC_BIN}" -ah --partial --inplace "${PROGRESS_FLAG}" \
  -e "${SSH_OPTS}" \
  --include="gpu_rotated_layers*" \
  --include="sealed_bundle.enc" \
  --include="wrapped_dek.bin" \
  --exclude="*" \
  "${ARTIFACTS_SRC}/" "${REMOTE_DEST}/"

# 2. Upload config.json into artifacts/config/
"${RSYNC_BIN}" -ah "${PROGRESS_FLAG}" \
  -e "${SSH_OPTS}" \
  "${ARTIFACTS_SRC}/config.json" "${REMOTE_DEST}/config/config.json"

echo "Artifact upload complete."