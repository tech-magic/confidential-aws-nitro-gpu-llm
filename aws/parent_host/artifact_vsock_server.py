import os
import socket
import struct

VSOCK_PORT = 5001
ARTIFACT_DIR = "/home/ec2-user/artifacts"


def serve_artifacts():
    sock = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((socket.VMADDR_CID_ANY, VSOCK_PORT))
    sock.listen(4)
    print(f"[ARTIFACT-HOST] Serving sealed artifacts on vsock:{VSOCK_PORT}")

    while True:
        conn, _ = sock.accept()
        try:
            with open(os.path.join(ARTIFACT_DIR, "wrapped_dek.bin"), "rb") as f:
                dek_bytes = f.read()
            conn.sendall(struct.pack("!I", len(dek_bytes)) + dek_bytes)

            with open(os.path.join(ARTIFACT_DIR, "sealed_bundle.enc"), "rb") as f:
                while chunk := f.read(4 * 1024 * 1024):
                    conn.sendall(chunk)
        finally:
            conn.close()


if __name__ == "__main__":
    serve_artifacts()