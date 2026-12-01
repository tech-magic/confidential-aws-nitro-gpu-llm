#!/bin/bash
set -euo pipefail
docker build -f aws/enclave/Dockerfile.enclave -t llama3-enclave:latest .
nitro-cli build-enclave --docker-uri llama3-enclave:latest --output-file aws/enclave/llama3-enclave.eif