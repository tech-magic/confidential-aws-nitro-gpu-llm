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

import os
import socket
import struct
import errno
import time

VSOCK_PORT = 5001
ARTIFACTS_DIR = os.path.abspath("/home/ec2-user/artifacts")


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(min(65536, n - len(buf)))
        if not chunk:
            raise ConnectionError("Enclave vsock closed early")
        buf.extend(chunk)
    return bytes(buf)


def resolve_safe_path(rel_path: str) -> str | None:
    candidate = os.path.abspath(os.path.join(ARTIFACTS_DIR, rel_path))
    if candidate != ARTIFACTS_DIR and not candidate.startswith(ARTIFACTS_DIR + os.sep):
        return None
    if not os.path.isfile(candidate):
        return None
    return candidate


def handle_client(conn: socket.socket) -> None:
    try:
        (name_len,) = struct.unpack("!I", recv_exact(conn, 4))
        if name_len == 0 or name_len > 4096:
            conn.sendall(struct.pack("!Q", 0))
            return
        rel_path = recv_exact(conn, name_len).decode("utf-8")
        full_path = resolve_safe_path(rel_path)
        if full_path is None:
            print(f"[ARTIFACT-HOST] Missing or forbidden artifact: {rel_path}", flush=True)
            conn.sendall(struct.pack("!Q", 0))
            return

        file_size = os.path.getsize(full_path)
        print(f"[ARTIFACT-HOST] Streaming {rel_path} ({file_size} bytes)...", flush=True)
        conn.sendall(struct.pack("!Q", file_size))
        with open(full_path, "rb") as f:
            while True:
                chunk = f.read(8192)
                if not chunk:
                    break
                view = memoryview(chunk)
                sent_total = 0
                while sent_total < len(view):
                    try:
                        sent = conn.send(view[sent_total:])
                        if sent == 0:
                            raise ConnectionError("Enclave vsock closed during transfer")
                        sent_total += sent
                    except OSError as e:
                        if e.errno in (errno.ENOMEM, errno.ENOBUFS, errno.EAGAIN):
                            time.sleep(0.01)
                            continue
                        raise
    except Exception as exc:
        print(f"[ARTIFACT-HOST] Error: {exc}", flush=True)
    finally:
        conn.close()


def main() -> None:
    srv = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((socket.VMADDR_CID_ANY, VSOCK_PORT))
    srv.listen(16)
    print(f"[ARTIFACT-HOST] Serving {ARTIFACTS_DIR} on vsock:{VSOCK_PORT}", flush=True)
    while True:
        conn, _ = srv.accept()
        handle_client(conn)


if __name__ == "__main__":
    main()