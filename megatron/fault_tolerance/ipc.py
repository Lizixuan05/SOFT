"""Local Agent <-> Trainer IPC over Unix domain sockets (JSON-line).

This replaces the previous file-based coordination channel under /tmp.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
from dataclasses import asdict, is_dataclass
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)


FT_AGENT_ENDPOINT_ENV = "FT_AGENT_ENDPOINT"


def default_agent_socket_path(rank: int) -> str:
    return f"/tmp/ft_agent_{int(rank)}.sock"


def parse_unix_endpoint(endpoint: str) -> str:
    """Parse unix endpoint string into a filesystem path.

    Accepts:
    - /tmp/foo.sock
    - unix:///tmp/foo.sock
    """
    if endpoint.startswith("unix://"):
        # unix:///tmp/a.sock -> /tmp/a.sock
        return endpoint[len("unix://") :]
    return endpoint


def _json_dumps(obj: Dict[str, Any]) -> bytes:
    return (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")


class JsonlUnixConnection:
    """A single JSON-line Unix socket connection (thread-safe send, background recv)."""

    def __init__(
        self,
        sock: socket.socket,
        peer_name: str,
        on_message: Callable[[Dict[str, Any]], None],
        on_disconnect: Optional[Callable[[], None]] = None,
    ):
        self._sock = sock
        self._peer_name = peer_name
        self._on_message = on_message
        self._on_disconnect = on_disconnect
        self._send_lock = threading.Lock()
        self._running = False
        self._recv_thread: Optional[threading.Thread] = None
        self._buf = b""

    def start(self) -> None:
        self._running = True
        self._sock.setblocking(True)
        self._recv_thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._recv_thread.start()

    def close(self) -> None:
        self._running = False
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass

    def send(self, payload: Dict[str, Any]) -> bool:
        if not self._running:
            return False
        try:
            data = _json_dumps(payload)
        except Exception as e:
            logger.error("IPC: failed to encode payload to JSON: %s", e)
            return False
        with self._send_lock:
            try:
                self._sock.sendall(data)
                return True
            except OSError as e:
                logger.warning("IPC: send failed to %s: %s", self._peer_name, e)
                return False

    def send_dataclass(self, msg: Any, extra: Optional[Dict[str, Any]] = None) -> bool:
        if is_dataclass(msg):
            payload = asdict(msg)
        elif isinstance(msg, dict):
            payload = dict(msg)
        else:
            payload = {"value": msg}
        if extra:
            payload.update(extra)
        return self.send(payload)

    def _recv_loop(self) -> None:
        try:
            while self._running:
                data = self._sock.recv(4096)
                if not data:
                    break
                self._buf += data
                while b"\n" in self._buf:
                    line, self._buf = self._buf.split(b"\n", 1)
                    if not line:
                        continue
                    try:
                        obj = json.loads(line.decode("utf-8"))
                        if isinstance(obj, dict):
                            self._on_message(obj)
                        else:
                            self._on_message({"type": "RAW", "value": obj})
                    except Exception as e:
                        logger.warning("IPC: failed to decode message from %s: %s", self._peer_name, e)
        except OSError as e:
            if self._running:
                logger.warning("IPC: recv loop error from %s: %s", self._peer_name, e)
        finally:
            self._running = False
            if self._on_disconnect:
                try:
                    self._on_disconnect()
                except Exception:
                    logger.debug("IPC: on_disconnect handler failed", exc_info=True)


class JsonlUnixServer:
    """Unix socket server that accepts a single active connection (trainer)."""

    def __init__(
        self,
        path: str,
        on_message: Callable[[Dict[str, Any]], None],
    ):
        self.path = path
        self._on_message = on_message
        self._sock: Optional[socket.socket] = None
        self._accept_thread: Optional[threading.Thread] = None
        self._running = False
        self._conn_lock = threading.Lock()
        self._conn: Optional[JsonlUnixConnection] = None

    def start(self) -> None:
        os.makedirs(os.path.dirname(self.path) or "/tmp", exist_ok=True)
        try:
            if os.path.exists(self.path):
                os.unlink(self.path)
        except OSError:
            pass
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind(self.path)
        s.listen(1)
        self._sock = s
        self._running = True
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    def close(self) -> None:
        self._running = False
        with self._conn_lock:
            if self._conn:
                self._conn.close()
                self._conn = None
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        try:
            if os.path.exists(self.path):
                os.unlink(self.path)
        except OSError:
            pass

    def is_connected(self) -> bool:
        with self._conn_lock:
            return self._conn is not None

    def send(self, payload: Dict[str, Any]) -> bool:
        with self._conn_lock:
            conn = self._conn
        if conn is None:
            return False
        return conn.send(payload)

    def _accept_loop(self) -> None:
        assert self._sock is not None
        while self._running:
            try:
                client, _ = self._sock.accept()
            except OSError:
                time.sleep(0.05)
                continue
            peer = "trainer"

            def _on_disconnect():
                with self._conn_lock:
                    if self._conn is c:
                        self._conn = None

            c = JsonlUnixConnection(client, peer_name=peer, on_message=self._on_message, on_disconnect=_on_disconnect)
            with self._conn_lock:
                if self._conn:
                    self._conn.close()
                self._conn = c
            c.start()


def connect_unix_jsonl(
    endpoint: str,
    on_message: Callable[[Dict[str, Any]], None],
    connect_timeout_s: float = 30.0,
    retry_interval_s: float = 0.2,
) -> JsonlUnixConnection:
    """Connect to a unix endpoint (path or unix://...) and start recv loop."""
    path = parse_unix_endpoint(endpoint)
    start = time.time()
    last_err: Optional[Exception] = None
    while time.time() - start < connect_timeout_s:
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(path)
            conn = JsonlUnixConnection(s, peer_name="agent", on_message=on_message)
            conn.start()
            return conn
        except Exception as e:
            last_err = e
            time.sleep(retry_interval_s)
    raise TimeoutError(f"Timed out connecting to unix endpoint={endpoint!r}: last_error={last_err}")

