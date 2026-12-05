# Debugging Enclave Flows

### Local Laptop

```bash
echo "=== 1. KEY BROKER ATTESTATION LOG ===" && \
cat ~/Library/Logs/nitro-confidential-ai/key_broker.err.log && \
echo "=== 2. ENCLAVE TMPFS SECRETS (SSH PORT 2222) ===" && \
ssh -i /Users/wperera/Desktop/vu_impl/confidential-aws-nitro-gpu-llm/local/obfuscated_llm/certs/broker_priv.pem \
    -p 2222 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    root@127.0.0.1 "ls -lh /tmp/enclave_secrets" && \
echo "=== 3. GPU BACKBONE SERVER LOG ===" && \
ssh -i ~/.local/share/nitro-confidential-ai/ec2_host_key.pem -o StrictHostKeyChecking=no ec2-user@100.52.172.46 \
    "tail -n 10 ~/logs/gpu_server.log"
```

```bash
cd /Users/wperera/Desktop/vu_impl/confidential-aws-nitro-gpu-llm
./local/obfuscated_llm/.venv/bin/python local/client/test_openai_client.py
```

```bash
tail -f ~/Library/Logs/nitro-confidential-ai/*.log

launchctl bootout gui/$(id -u)/com.libramatrix.nitro.tunnel
launchctl bootout gui/$(id -u)/com.libramatrix.nitro.broker
```

```bash
ssh -i ~/.local/share/nitro-confidential-ai/ec2_host_key.pem -o StrictHostKeyChecking=no ec2-user@100.52.172.46 \
  "nitro-cli describe-enclaves; \
   echo '--- vsock_bridge.log ---'; cat ~/logs/vsock_bridge.log || true; \
   echo '--- ss 8000 ---'; ss -tlnp | grep 8000 || true"
```

```bash
ssh -i ~/.local/share/nitro-confidential-ai/ec2_host_key.pem -o StrictHostKeyChecking=no ec2-user@100.52.172.46 \
  "echo '=== 1. JOURNALCTL & ALLOCATOR.YAML ==='; \
   sudo journalctl -u nitro-enclaves-allocator.service -n 20 --no-pager; \
   cat /etc/nitro_enclaves/allocator.yaml; \
   echo '=== 2. STOP ENCLAVE/GPU & DROP CACHES ==='; \
   nitro-cli terminate-enclave --all 2>/dev/null || true; \
   pkill -f gpu_vsock_server.py 2>/dev/null || true; \
   sudo systemctl stop nitro-enclaves-allocator.service 2>/dev/null || true; \
   sync && echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null; \
   sudo systemctl start nitro-enclaves-allocator.service && \
   systemctl status nitro-enclaves-allocator.service --no-pager"
```

```bash
ssh -i ~/.local/share/nitro-confidential-ai/ec2_host_key.pem -o StrictHostKeyChecking=no ec2-user@100.52.172.46 \
  "pkill -f '[g]pu_vsock_server.py' 2>/dev/null || true; \
   sync && echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null; \
   sudo systemctl restart nitro-enclaves-allocator.service && \
   systemctl status nitro-enclaves-allocator.service --no-pager"
```