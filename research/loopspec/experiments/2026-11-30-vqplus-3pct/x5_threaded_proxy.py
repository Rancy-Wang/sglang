#!/usr/bin/env python3
"""Task-local X5 relay through an explicitly supplied existing BUS1 master.

See docs/x5-threaded-proxy-plan.md for the six-part environment plan. This
does not replace the global proxy or create a ControlMaster. HTTP CONNECT
setup follows ~/.ssh/x5-via-bus-proxy.py; the post-CONNECT pump is duplex.
"""

import argparse
import os
from pathlib import Path
import shlex


# CPU tests execute this exact source in a subprocess with socketpair/pipe FDs.
_DUPLEX_SOURCE = r'''
import errno
import os
import queue
import socket
import threading

def relay_streams(sock, input_fd=0, output_fd=1):
    events = queue.Queue()

    def upstream():
        while True:
            data = os.read(input_fd, 65536)
            if not data:
                try:
                    sock.shutdown(socket.SHUT_WR)
                except OSError as error:
                    if error.errno != errno.ENOTCONN:
                        raise
                return
            sock.sendall(data)

    def downstream():
        while True:
            data = sock.recv(65536)
            if not data:
                # EOF in this direction must reach the SSH client without
                # discarding data still travelling in the upstream direction.
                os.close(output_fd)
                return
            remaining = memoryview(data)
            while remaining:
                written = os.write(output_fd, remaining)
                if written <= 0:
                    raise BrokenPipeError("stdout accepted no bytes")
                remaining = remaining[written:]

    def worker(name, pump):
        try:
            pump()
        except Exception as error:
            events.put((name, error))
        else:
            events.put((name, None))

    workers = [
        threading.Thread(target=worker, args=("stdin-to-socket", upstream), daemon=True),
        threading.Thread(target=worker, args=("socket-to-stdout", downstream), daemon=True),
    ]
    for thread in workers:
        thread.start()
    try:
        for _ in workers:
            name, error = events.get()
            if error is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                # A worker may still be blocked in a pipe read/write. It is a
                # daemon: the relay process exits instead of joining it forever.
                raise RuntimeError(name + ": " + str(error)) from error
        for thread in workers:
            thread.join()
    finally:
        sock.close()
'''


_CONNECT_SOURCE = r'''
import base64
import sys
import urllib.parse

try:
    host, port_text = sys.argv[1:3]
    port = int(port_text)
    if host != "x5.mit.edu" or port != 22:
        raise ValueError("Only x5.mit.edu:22 is permitted")
    proxy_url = (os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
                 or os.environ.get("http_proxy") or os.environ.get("HTTP_PROXY"))
    if not proxy_url:
        raise RuntimeError("InfiniAI-BUS has no HTTP proxy configured")
    proxy = urllib.parse.urlsplit(proxy_url)
    if proxy.scheme != "http" or not proxy.hostname:
        raise RuntimeError("InfiniAI-BUS proxy must use HTTP CONNECT")
    destination = f"{host}:{port}"
    headers = [f"CONNECT {destination} HTTP/1.1", f"Host: {destination}"]
    if proxy.username is not None:
        credentials = (urllib.parse.unquote(proxy.username) + ":" +
                       urllib.parse.unquote(proxy.password or ""))
        token = base64.b64encode(credentials.encode()).decode()
        headers.append("Proxy-Authorization: Basic " + token)
    sock = socket.create_connection((proxy.hostname, proxy.port or 80), timeout=15)
    sock.sendall(("\r\n".join(headers) + "\r\n\r\n").encode())
    response = bytearray()
    while not response.endswith(b"\r\n\r\n"):
        chunk = sock.recv(1)
        if not chunk:
            raise RuntimeError("HTTP proxy closed before completing CONNECT")
        response.extend(chunk)
        if len(response) > 16384:
            raise RuntimeError("HTTP proxy response headers are too large")
    status = bytes(response).split(b"\r\n", 1)[0].split()
    if len(status) < 2 or status[1] != b"200":
        code = status[1].decode(errors="replace") if len(status) > 1 else "invalid"
        raise RuntimeError("HTTP proxy CONNECT failed, status " + code)
    sock.settimeout(None)
    relay_streams(sock)
except Exception as error:
    print("X5 threaded HTTP relay: " + str(error), file=sys.stderr)
    raise SystemExit(1)
'''


REMOTE_RELAY = _DUPLEX_SOURCE + "\n" + _CONNECT_SOURCE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bus-control-path", type=Path, required=True)
    parser.add_argument("host")
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    if args.host != "x5.mit.edu" or args.port != 22:
        parser.error("Only x5.mit.edu:22 is permitted")
    control = args.bus_control_path.expanduser().absolute()
    if not control.is_socket():
        parser.error("The supplied BUS1 ControlMaster socket does not exist")
    remote_command = shlex.join(["python3", "-c", REMOTE_RELAY, args.host, str(args.port)])
    command = [
        "/usr/bin/ssh", "-T", "-a", "-S", str(control),
        "-o", "ControlMaster=no", "-o", "ProxyCommand=false",
        "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
        "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
        "InfiniAI-BUS", remote_command,
    ]
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
