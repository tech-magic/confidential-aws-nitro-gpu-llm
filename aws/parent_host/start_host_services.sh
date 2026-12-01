#!/bin/bash
set -euo pipefail

# 1. Forward Enclave vsock:8000 -> localhost:8000 (SSH reverse tunnel to your laptop's Key Broker)
vsock-proxy 8000 127.0.0.1 8000 &

# 2. Start Artifact Streamer (vsock:5001) & GPU Backbone Server (vsock:5000)
/home/ec2-user/venv/bin/python /home/ec2-user/aws/parent_host/artifact_vsock_server.py &
/home/ec2-user/venv/bin/python /home/ec2-user/aws/parent_host/gpu_vsock_server.py &
sleep 5

# 3. Boot Nitro Enclave (CID 16, 2 vCPU, 3584 MiB RAM)
nitro-cli run-enclave \
  --eif-path /home/ec2-user/aws/enclave/llama3-enclave.eif \
  --cpu-count 2 \
  --memory 3584 \
  --enclave-cid 16

# 4. Bridge localhost:8443 (SSH local forward from laptop) -> Enclave CID 16 port 8443
python3 - << 'EOF' &
import socket, threading
def pipe(a, b):
    try:
        while data := a.recv(65536): b.sendall(data)
    finally:
        a.close(); b.close()

srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", 8443))
srv.listen(32)
while True:
    c, _ = srv.accept()
    v = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
    v.connect((16, 8443))
    threading.Thread(target=pipe, args=(c, v), daemon=True).start()
    threading.Thread(target=pipe, args=(v, c), daemon=True).start()
EOF