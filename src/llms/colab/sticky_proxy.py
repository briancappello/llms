"""Prefix-sticky OpenAI-compatible HTTP/SSE proxy for multi-instance Colab G4 Hydra pools.

Routes each Hydra peer deterministically to a single G4 backend so every peer keeps a
95-100% KV cache hit rate across multi-turn conversations and compactions, while balancing
peers evenly (e.g., 4 peers on G4 #1 + 4 peers on G4 #2 for an 8-peer team).

Sticky key:
  - In Hydra, every peer has a distinct, immutable ``messages[0]`` system prompt (containing
    its peer identity). We hash ``messages[0]`` (falling back to ``messages[:2]`` when no
    system message is present) and assign unseen keys to the backend with the fewest pinned
    peers (least-loaded sticky assignment).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
import sys
import threading
import time
import urllib.parse


@dataclass(frozen=True)
class PoolBackend:
    name: str
    base_url: str  # e.g. http://127.0.0.1:18081/v1
    api_key: str = ""
    slots: int = 4


def extract_sticky_key(body: bytes) -> str | None:
    """Derive a stable per-peer routing key from an OpenAI chat/completions JSON body."""
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    # Explicit user/session override if a client supplies one.
    if isinstance(payload.get("user"), str) and payload["user"].strip():
        return "user:" + hashlib.sha256(payload["user"].encode("utf-8")).hexdigest()[:16]
    msgs = payload.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return None
    first = msgs[0]
    if isinstance(first, dict) and first.get("role") in ("system", "developer"):
        content = first.get("content", "")
        raw = json.dumps(content, sort_keys=True, ensure_ascii=False)
        if raw and raw != '""':
            return "sys:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    # Fallback: hash first two messages so distinct non-system conversations stay sticky.
    raw = json.dumps(msgs[:2], sort_keys=True, ensure_ascii=False)
    return "msg:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class StickyRouter:
    """Thread-safe balanced sticky router mapping peer keys -> PoolBackend."""

    def __init__(self, backends: list[PoolBackend]):
        if not backends:
            raise ValueError("StickyRouter requires at least one backend")
        self.backends = list(backends)
        self._lock = threading.Lock()
        self._key_to_idx: dict[str, int] = {}
        self._key_last_seen: dict[str, float] = {}
        self._inflight: list[int] = [0] * len(backends)
        self._assigned_counts: list[int] = [0] * len(backends)
        self._rr = 0

    def choose(self, sticky_key: str | None) -> tuple[int, PoolBackend]:
        now = time.monotonic()
        with self._lock:
            if sticky_key is not None and sticky_key in self._key_to_idx:
                idx = self._key_to_idx[sticky_key]
                self._key_last_seen[sticky_key] = now
                self._inflight[idx] += 1
                return idx, self.backends[idx]

            if sticky_key is not None:
                # Assign new peer to backend with lowest (assigned / slots, inflight, assigned, idx)
                idx = min(
                    range(len(self.backends)),
                    key=lambda i: (
                        self._assigned_counts[i] / max(1, self.backends[i].slots),
                        self._inflight[i],
                        self._assigned_counts[i],
                        i,
                    ),
                )
                self._key_to_idx[sticky_key] = idx
                self._key_last_seen[sticky_key] = now
                self._assigned_counts[idx] += 1
                self._inflight[idx] += 1
                return idx, self.backends[idx]

            # Non-sticky request: least inflight, round-robin tie-break.
            idx = min(
                range(len(self.backends)),
                key=lambda i: (self._inflight[i], (i - self._rr) % len(self.backends)),
            )
            self._rr = (idx + 1) % len(self.backends)
            self._inflight[idx] += 1
            return idx, self.backends[idx]

    def release(self, idx: int) -> None:
        with self._lock:
            self._inflight[idx] = max(0, self._inflight[idx] - 1)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "backends": [
                    {
                        "name": b.name,
                        "base_url": b.base_url,
                        "slots": b.slots,
                        "assigned_peers": self._assigned_counts[i],
                        "inflight": self._inflight[i],
                    }
                    for i, b in enumerate(self.backends)
                ],
                "total_pinned_keys": len(self._key_to_idx),
            }


def _backend_request(
    backend: PoolBackend,
    method: str,
    rel_path: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float = 1200.0,
) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
    parsed = urllib.parse.urlparse(backend.base_url.rstrip("/"))
    base_path = parsed.path.rstrip("/")
    # Incoming path is e.g. /v1/chat/completions; avoid duplicating /v1 if backend.base_url ends with /v1.
    if base_path and rel_path.startswith(base_path + "/"):
        target_path = rel_path
    elif base_path and rel_path == base_path:
        target_path = rel_path
    else:
        target_path = f"{base_path}{rel_path}"

    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn = conn_cls(parsed.hostname, port, timeout=timeout)

    fwd_headers = {
        k: v
        for k, v in headers.items()
        if k.lower() not in ("host", "content-length", "connection", "transfer-encoding", "authorization")
    }
    if backend.api_key and backend.api_key != "local":
        fwd_headers["Authorization"] = f"Bearer {backend.api_key}"
    elif "authorization" in {k.lower() for k in headers}:
        for k, v in headers.items():
            if k.lower() == "authorization":
                fwd_headers["Authorization"] = v
                break
    if body is not None:
        fwd_headers["Content-Length"] = str(len(body))

    conn.request(method, target_path, body=body, headers=fwd_headers)
    resp = conn.getresponse()
    return conn, resp


def _make_handler(router: StickyRouter):
    class StickyProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            pass

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/health", "/pool/status"):
                self._send_json(200, {"status": "ok", **router.snapshot()})
                return
            if self.path in ("/v1/models", "/models"):
                # Aggregate models from all backends; report loaded=True when all reachable backends are loaded.
                models_by_id: dict[str, dict] = {}
                loaded_flags: dict[str, list[bool]] = {}
                any_ok = False
                for b in router.backends:
                    conn = None
                    try:
                        conn, resp = _backend_request(b, "GET", "/v1/models", {}, None, timeout=10.0)
                        data = json.loads(resp.read().decode("utf-8"))
                        if resp.status == 200 and isinstance(data, dict):
                            any_ok = True
                            for item in data.get("data") or ():
                                if not isinstance(item, dict) or not item.get("id"):
                                    continue
                                mid = item["id"]
                                models_by_id.setdefault(mid, dict(item))
                                st = item.get("status")
                                is_loaded = isinstance(st, dict) and st.get("value") == "loaded"
                                loaded_flags.setdefault(mid, []).append(is_loaded)
                    except Exception:
                        continue
                    finally:
                        if conn is not None:
                            try:
                                conn.close()
                            except Exception:
                                pass
                if not any_ok:
                    self._send_json(503, {"error": "no healthy backends in hydra pool"})
                    return
                merged = []
                for mid, item in models_by_id.items():
                    flags = loaded_flags.get(mid, [])
                    item = dict(item)
                    item["status"] = {"value": "loaded" if flags and all(flags) else "unloaded"}
                    merged.append(item)
                self._send_json(200, {"object": "list", "data": merged})
                return
            self._proxy("GET")

        def do_POST(self) -> None:
            self._proxy("POST")

        def _proxy(self, method: str) -> None:
            clen = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(clen) if clen > 0 else None
            sticky_key = extract_sticky_key(body) if (method == "POST" and body) else None
            idx, backend = router.choose(sticky_key)
            conn = None
            try:
                conn, resp = _backend_request(
                    backend,
                    method,
                    self.path,
                    dict(self.headers.items()),
                    body,
                )
                self.send_response(resp.status, resp.reason)
                hop = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade"}
                is_chunked = False
                for k, v in resp.getheaders():
                    kl = k.lower()
                    if kl == "transfer-encoding" and "chunked" in v.lower():
                        is_chunked = True
                        continue
                    if kl in hop:
                        continue
                    self.send_header(k, v)
                self.send_header("X-Hydra-Backend", backend.name)
                if is_chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()

                while True:
                    chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                    if not chunk:
                        break
                    if is_chunked:
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                    else:
                        self.wfile.write(chunk)
                    self.wfile.flush()
                if is_chunked:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
            except BrokenPipeError:
                pass
            except Exception as exc:
                try:
                    self._send_json(502, {"error": f"upstream {backend.name} ({backend.base_url}) failed: {exc}"})
                except Exception:
                    pass
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                router.release(idx)

    return StickyProxyHandler


def create_sticky_server(host: str, port: int, backends: list[PoolBackend]) -> tuple[ThreadingHTTPServer, StickyRouter]:
    router = StickyRouter(backends)
    server = ThreadingHTTPServer((host, port), _make_handler(router))
    server.daemon_threads = True
    return server, router


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prefix-sticky OpenAI proxy for multi-G4 Hydra pools.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--config", type=Path, required=True, help="JSON file with list of backends [{name, base_url, api_key, slots}]")
    args = ap.parse_args(argv)

    raw = json.loads(args.config.read_text(encoding="utf-8"))
    backends = [
        PoolBackend(
            name=str(b["name"]),
            base_url=str(b["base_url"]),
            api_key=str(b.get("api_key") or ""),
            slots=int(b.get("slots") or 4),
        )
        for b in (raw.get("backends") if isinstance(raw, dict) else raw)
    ]
    server, _ = create_sticky_server(args.host, args.port, backends)

    def _stop(_signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    print(f"[hydra-proxy] listening on http://{args.host}:{args.port}/v1 -> {[b.base_url for b in backends]}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
