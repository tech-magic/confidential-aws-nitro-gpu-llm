import socket
import threading

ENCLAVE_CID = 16
BRIDGES = [
    (8443, 8443),  # HPKE encrypted OpenAI inference ingress
    (2222, 22),    # Nitro Enclave SSH access (authenticated via broker_pub.pem)
]


def pipe(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        for s in (src, dst):
            try:
                s.close()
            except OSError:
                pass


def serve_bridge(local_port: int, vsock_port: int) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", local_port))
    srv.listen(32)
    print(f"[BRIDGE] Listening 127.0.0.1:{local_port} -> vsock:{ENCLAVE_CID}:{vsock_port}", flush=True)

    while True:
        client_sock, _ = srv.accept()
        try:
            vsock_sock = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
            vsock_sock.connect((ENCLAVE_CID, vsock_port))
            threading.Thread(target=pipe, args=(client_sock, vsock_sock), daemon=True).start()
            threading.Thread(target=pipe, args=(vsock_sock, client_sock), daemon=True).start()
        except OSError:
            client_sock.close()


def main() -> None:
    for tcp_port, vsock_port in BRIDGES:
        threading.Thread(
            target=serve_bridge, args=(tcp_port, vsock_port), daemon=True
        ).start()
    threading.Event().wait()


if __name__ == "__main__":
    main()