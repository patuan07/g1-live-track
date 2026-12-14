"""Tiny framed-TCP transport (stdlib only, so the laptop needs nothing extra).

A message is a JSON header plus an optional binary payload:  <u32 header_len><u32 payload_len><header json><payload>.
  send(sock, {"seq": 1}, b"...")        recv(sock) -> (header dict, payload bytes) or None when the peer closed
  serve(port)  -> listening socket      accept_loop(server, handler)   one thread per client
  connect(host, port)                   retries until the other side is up
Numpy arrays travel as float32 bytes: pack(a, b, ...) / unpack(payload, shapes).
"""
import json
import socket
import struct
import threading
import time

import numpy as np

HDR = struct.Struct("<II")


def send(sock, meta: dict, payload: bytes = b""):
    h = json.dumps(meta, separators=(",", ":")).encode()
    sock.sendall(HDR.pack(len(h), len(payload)) + h + payload)


def _read(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def recv(sock):
    head = _read(sock, HDR.size)
    if head is None:
        return None
    hl, pl = HDR.unpack(head)
    body = _read(sock, hl + pl)
    if body is None:
        return None
    return json.loads(body[:hl]), body[hl:]


def pack(*arrays) -> bytes:
    return b"".join(np.ascontiguousarray(a, np.float32).tobytes() for a in arrays)


def unpack(payload: bytes, *sizes):
    flat = np.frombuffer(payload, np.float32)
    out, i = [], 0
    for s in sizes:
        out.append(flat[i:i + s].copy())
        i += s
    return out


def serve(port: int, host: str = "0.0.0.0"):
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((host, port))
    s.listen(4)
    return s


def accept_loop(server, handler):
    """handler(sock, addr) runs in its own thread for every client."""
    def run():
        while True:
            try:
                c, addr = server.accept()
            except OSError:
                return
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=handler, args=(c, addr), daemon=True).start()
    threading.Thread(target=run, daemon=True).start()


def connect(host: str, port: int, wait: float = 60.0):
    t0 = time.time()
    while True:
        try:
            c = socket.create_connection((host, port), timeout=5)
            c.settimeout(None)
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return c
        except OSError:
            if time.time() - t0 > wait:
                raise
            time.sleep(0.5)
