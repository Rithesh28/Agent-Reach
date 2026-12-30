import socket
import subprocess
import threading
import shutil

import argparse

HOST = "127.0.0.1"


def valid_port(value):
    try:
        port = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Port must be an integer.")

    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("Port must be between 1 and 65535.")

    return port


def valid_container(value):
    import re

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise argparse.ArgumentTypeError("Invalid Docker container name.")

    return value


parser = argparse.ArgumentParser(
    description="Forward a local noVNC connection through Docker exec."
)

parser.add_argument(
    "--container",
    type=valid_container,
    default="agent-reach",
    help="Docker container name (default: agent-reach)"
)

parser.add_argument(
    "--port",
    type=valid_port,
    default=6080,
    help="Local loopback port (default: 6080)"
)

args = parser.parse_args()

PORT = args.port
CONTAINER = args.container

REMOTE_CODE = """
import socket
import sys
import threading

s = socket.create_connection(("127.0.0.1", 6080))

def upload():
    try:
        while True:
            data = sys.stdin.buffer.read1(65536)
            if not data:
                break
            s.sendall(data)
    finally:
        s.shutdown(socket.SHUT_WR)

threading.Thread(target=upload, daemon=True).start()

while True:
    data = s.recv(65536)
    if not data:
        break
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()

s.close()
"""

def handle(client):
    proc = subprocess.Popen(
        ["docker", "exec", "-i", CONTAINER,
         "python", "-u", "-c", REMOTE_CODE],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0
    )

    def upload():
        try:
            while True:
                data = client.recv(65536)
                if not data:
                    break
                proc.stdin.write(data)
                proc.stdin.flush()
        except (OSError, ValueError):
            pass
        finally:
            proc.stdin.close()

    threading.Thread(target=upload, daemon=True).start()

    try:
        while True:
            data = proc.stdout.read(65536)
            if not data:
                break
            client.sendall(data)
    except OSError:
        pass
    finally:
        client.close()
        if proc.poll() is None:
            proc.terminate()
        proc.wait()

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
    server.bind((HOST, PORT))
    server.listen(32)
    print(f"Forwarding http://{HOST}:{PORT}/vnc.html", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    try:
        while True:
            client, address = server.accept()
            threading.Thread(
                target=handle, args=(client,), daemon=True
            ).start()
    except KeyboardInterrupt:
        print("\nForwarding stopped.")
