"""C2: Incremental HTTP/1.1 Chunked + Trailers + Pipelining Parser (Python stdlib)."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from ..common import extract_code_block, run_python_unittest_suite

PROMPT = """Implement an adversarial-grade incremental HTTP/1.1 request stream parser in Python 3.12 (standard library only).

Provide one ```python``` code block defining:

```python
class ParseError(ValueError):
    pass

class HTTP1Parser:
    def __init__(self, max_header_bytes: int = 16384, max_body_bytes: int = 1048576) -> None: ...
    def feed(self, data: bytes) -> list[dict]: ...
```

Exact requirements:
1. **Incremental & pipelined:** `feed(data: bytes)` may receive arbitrary byte fragments (down to 1 byte at a time) or multiple back-to-back pipelined requests in one `bytes` chunk. Return a list of completed request dicts in arrival order, keeping unconsumed trailing bytes buffered for subsequent `feed()` calls.
2. **Completed request dict keys:**
   - `"method"`: str (e.g. `"GET"`, `"POST"`)
   - `"target"`: str (non-empty request-target)
   - `"version"`: str (must be `"HTTP/1.1"` or `"HTTP/1.0"`, reject anything else)
   - `"headers"`: `list[tuple[str, str]]` with **lowercase header names** and OWS-stripped (`" \t"`) values, preserving header order
   - `"body"`: `bytes`
   - `"trailers"`: `list[tuple[str, str]]` (same lowercase + trimmed format; `[]` when not chunked or no trailers)
3. **Strict RFC 9112 / anti-smuggling validation (must raise `ParseError`):**
   - Header block (`request-line + headers + CRLF`) exceeding `max_header_bytes` -> `ParseError`.
   - Total decoded body exceeding `max_body_bytes` -> `ParseError`.
   - Bare `\n` without `\r\n` or invalid request-line field count (must be 3 tokens: valid token method, non-empty target, `HTTP/1.0` or `HTTP/1.1`) -> `ParseError`.
   - Space/tab before header colon (e.g. `Host : foo`) or invalid characters in header name, or empty header name -> `ParseError`.
   - Obsolete line folding (`obs-fold`: header line starting with space/tab) -> `ParseError`.
   - HTTP/1.1 requests missing a `host` header, or with duplicate `host` headers -> `ParseError`.
   - Both `transfer-encoding` (chunked) AND `content-length` present -> `ParseError` (request smuggling guard).
   - Conflicting or multiple `content-length` headers (even with identical or differing values — reject >1 `content-length`, non-digit `content-length`, or negative values) -> `ParseError`.
   - Unsupported `transfer-encoding` (anything other than `"chunked"` case-insensitively) -> `ParseError`.
   - Chunked framing: hex chunk size (allow `;chunk-ext` after hex size), exact `\r\n` after chunk data, optional trailer header lines terminated by `\r\n` after the `0`-size chunk. Invalid hex, negative/empty size, missing `\r\n`, or malformed trailer -> `ParseError`.

Output ONLY the ```python``` block.
"""

REFERENCE = r"""import re

_TOKEN_RE = re.compile(rb"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_HEX_RE = re.compile(rb"^[0-9A-Fa-f]+$")


class ParseError(ValueError):
    pass


class HTTP1Parser:
    def __init__(self, max_header_bytes: int = 16384, max_body_bytes: int = 1048576) -> None:
        self.max_header_bytes = max_header_bytes
        self.max_body_bytes = max_body_bytes
        self._buf = bytearray()
        self._state = "headers"  # headers | body_cl | chunk_size | chunk_data | chunk_crlf | trailers
        self._req: dict | None = None
        self._cl_remaining = 0
        self._chunk_remaining = 0
        self._body_parts: list[bytes] = []
        self._body_len = 0
        self._trailers: list[tuple[str, str]] = []
        self._trailer_bytes = 0

    def _parse_header_line(self, line: bytes) -> tuple[str, str]:
        if not line or line[0:1] in (b" ", b"\t"):
            raise ParseError("empty or obs-fold header line")
        colon = line.find(b":")
        if colon <= 0:
            raise ParseError("missing colon in header")
        raw_name = line[:colon]
        if not _TOKEN_RE.match(raw_name):
            raise ParseError("invalid header name")
        name = raw_name.decode("ascii").lower()
        val_bytes = line[colon + 1 :].strip(b" \t")
        if b"\r" in val_bytes or b"\n" in val_bytes or b"\x00" in val_bytes:
            raise ParseError("invalid control byte in header value")
        return name, val_bytes.decode("latin-1")

    def _parse_headers(self, block: bytes) -> None:
        lines = block.split(b"\r\n")
        for ln in lines:
            if b"\n" in ln or b"\r" in ln:
                raise ParseError("bare CR/LF in header section")
        req_line = lines[0]
        parts = req_line.split(b" ")
        if len(parts) != 3:
            raise ParseError("malformed request line")
        raw_m, raw_t, raw_v = parts
        if not _TOKEN_RE.match(raw_m) or not raw_t or raw_v not in (b"HTTP/1.1", b"HTTP/1.0"):
            raise ParseError("invalid method, target, or HTTP version")
        method = raw_m.decode("ascii")
        target = raw_t.decode("latin-1")
        version = raw_v.decode("ascii")

        headers: list[tuple[str, str]] = []
        hosts = 0
        cls: list[str] = []
        tes: list[str] = []
        for ln in lines[1:]:
            name, val = self._parse_header_line(ln)
            headers.append((name, val))
            if name == "host":
                hosts += 1
            elif name == "content-length":
                cls.append(val)
            elif name == "transfer-encoding":
                tes.append(val)

        if version == "HTTP/1.1" and hosts != 1:
            raise ParseError("HTTP/1.1 requires exactly one Host header")
        if hosts > 1:
            raise ParseError("duplicate Host header")
        if tes and cls:
            raise ParseError("both Transfer-Encoding and Content-Length present")

        self._req = {
            "method": method,
            "target": target,
            "version": version,
            "headers": headers,
            "body": b"",
            "trailers": [],
        }
        self._body_parts = []
        self._body_len = 0
        self._trailers = []
        self._trailer_bytes = 0

        if tes:
            if len(tes) != 1 or tes[0].lower() != "chunked":
                raise ParseError(f"unsupported Transfer-Encoding: {tes!r}")
            self._state = "chunk_size"
            return

        if cls:
            if len(cls) != 1 or not cls[0].isdigit():
                raise ParseError(f"invalid Content-Length: {cls!r}")
            cl = int(cls[0])
            if cl > self.max_body_bytes:
                raise ParseError("Content-Length exceeds max_body_bytes")
            self._cl_remaining = cl
            if cl == 0:
                self._state = "done_immediate"
            else:
                self._state = "body_cl"
            return

        self._state = "done_immediate"

    def _finish_req(self) -> dict:
        assert self._req is not None
        req = self._req
        req["body"] = b"".join(self._body_parts)
        req["trailers"] = self._trailers
        self._req = None
        self._body_parts = []
        self._body_len = 0
        self._trailers = []
        self._state = "headers"
        return req

    def feed(self, data: bytes) -> list[dict]:
        if data:
            self._buf.extend(data)
        out: list[dict] = []

        while True:
            if self._state == "headers":
                sep = self._buf.find(b"\r\n\r\n")
                if sep == -1:
                    lf = self._buf.find(b"\n")
                    if lf != -1 and (lf == 0 or self._buf[lf - 1 : lf] != b"\r"):
                        raise ParseError("bare LF in headers")
                    if len(self._buf) > self.max_header_bytes:
                        raise ParseError("headers exceed max_header_bytes")
                    break
                if sep + 4 > self.max_header_bytes:
                    raise ParseError("headers exceed max_header_bytes")
                block = bytes(self._buf[:sep])
                del self._buf[: sep + 4]
                self._parse_headers(block)
                if self._state == "done_immediate":
                    out.append(self._finish_req())
                continue

            if self._state == "body_cl":
                if len(self._buf) < self._cl_remaining:
                    break
                chunk = bytes(self._buf[: self._cl_remaining])
                del self._buf[: self._cl_remaining]
                self._body_parts.append(chunk)
                out.append(self._finish_req())
                continue

            if self._state == "chunk_size":
                nl = self._buf.find(b"\r\n")
                if nl == -1:
                    if len(self._buf) > self.max_header_bytes:
                        raise ParseError("chunk header too large")
                    break
                line = bytes(self._buf[:nl])
                del self._buf[: nl + 2]
                size_part = line.split(b";", 1)[0].strip(b" \t")
                if not _HEX_RE.match(size_part):
                    raise ParseError(f"invalid chunk size: {line!r}")
                sz = int(size_part, 16)
                if sz == 0:
                    self._state = "trailers"
                else:
                    if self._body_len + sz > self.max_body_bytes:
                        raise ParseError("chunked body exceeds max_body_bytes")
                    self._chunk_remaining = sz
                    self._state = "chunk_data"
                continue

            if self._state == "chunk_data":
                if len(self._buf) < self._chunk_remaining:
                    break
                chunk = bytes(self._buf[: self._chunk_remaining])
                del self._buf[: self._chunk_remaining]
                self._body_parts.append(chunk)
                self._body_len += len(chunk)
                self._state = "chunk_crlf"
                continue

            if self._state == "chunk_crlf":
                if len(self._buf) < 2:
                    break
                if self._buf[:2] != b"\r\n":
                    raise ParseError("missing CRLF after chunk data")
                del self._buf[:2]
                self._state = "chunk_size"
                continue

            if self._state == "trailers":
                nl = self._buf.find(b"\r\n")
                if nl == -1:
                    if self._trailer_bytes + len(self._buf) > self.max_header_bytes:
                        raise ParseError("trailers exceed max_header_bytes")
                    break
                line = bytes(self._buf[:nl])
                del self._buf[: nl + 2]
                self._trailer_bytes += nl + 2
                if self._trailer_bytes > self.max_header_bytes:
                    raise ParseError("trailers exceed max_header_bytes")
                if line == b"":
                    out.append(self._finish_req())
                    continue
                self._trailers.append(self._parse_header_line(line))
                continue

        return out
"""

BROKEN_BASELINE = """class ParseError(ValueError):
    pass

class HTTP1Parser:
    def __init__(self, max_header_bytes: int = 16384, max_body_bytes: int = 1048576):
        self.buf = b""

    def feed(self, data: bytes) -> list[dict]:
        self.buf += data
        if b"\\r\\n\\r\\n" not in self.buf:
            return []
        head, rest = self.buf.split(b"\\r\\n\\r\\n", 1)
        self.buf = rest
        lines = head.decode().split("\\r\\n")
        m, t, v = lines[0].split(" ")
        hdrs = [(k.strip().lower(), val.strip()) for k, val in (l.split(":", 1) for l in lines[1:])]
        return [{"method": m, "target": t, "version": v, "headers": hdrs, "body": b"", "trailers": []}]
"""

HIDDEN_TESTS = r"""
import random
import unittest
from candidate import HTTP1Parser, ParseError


class TestHTTP1Parser(unittest.TestCase):
    def test_basic_get_and_content_length_pipelined(self):
        p = HTTP1Parser()
        raw = (
            b"GET /hello?a=1 HTTP/1.1\r\nHost: example.com\r\nX-Test:  foo \t\r\n\r\n"
            b"POST /submit HTTP/1.1\r\nHost: api.local\r\nContent-Length: 5\r\n\r\nhello"
        )
        reqs = p.feed(raw)
        self.assertEqual(len(reqs), 2)
        self.assertEqual(reqs[0]["method"], "GET")
        self.assertEqual(reqs[0]["target"], "/hello?a=1")
        self.assertEqual(reqs[0]["version"], "HTTP/1.1")
        self.assertEqual(reqs[0]["headers"], [("host", "example.com"), ("x-test", "foo")])
        self.assertEqual(reqs[0]["body"], b"")
        self.assertEqual(reqs[1]["body"], b"hello")

    def test_chunked_with_extensions_and_trailers(self):
        p = HTTP1Parser()
        raw = (
            b"POST /upload HTTP/1.1\r\nHost: up.local\r\nTransfer-Encoding: CHUNKED\r\n\r\n"
            b"5;ext=1\r\nhello\r\n"
            b"6\r\n world\r\n"
            b"0;last=yes\r\n"
            b"X-Checksum: abc123\r\n"
            b"X-Note: done\r\n"
            b"\r\n"
        )
        reqs = p.feed(raw)
        self.assertEqual(len(reqs), 1)
        self.assertEqual(reqs[0]["body"], b"hello world")
        self.assertEqual(reqs[0]["trailers"], [("x-checksum", "abc123"), ("x-note", "done")])

    def test_arbitrary_micro_chunking_fuzz_100(self):
        rng = random.Random(9981)
        stream = (
            b"GET /a HTTP/1.1\r\nHost: h1\r\n\r\n"
            b"POST /b HTTP/1.1\r\nHost: h2\r\nContent-Length: 11\r\n\r\n0123456789A"
            b"PUT /c HTTP/1.1\r\nHost: h3\r\nTransfer-Encoding: chunked\r\n\r\n"
            b"4\r\nWiki\r\n5\r\npedia\r\n0\r\nX-End: ok\r\n\r\n"
            b"GET /d HTTP/1.0\r\n\r\n"
        )
        for _ in range(100):
            p = HTTP1Parser()
            got = []
            i = 0
            while i < len(stream):
                step = rng.randint(1, 5)
                got.extend(p.feed(stream[i : i + step]))
                i += step
            self.assertEqual(len(got), 4)
            self.assertEqual(got[0]["target"], "/a")
            self.assertEqual(got[1]["body"], b"0123456789A")
            self.assertEqual(got[2]["body"], b"Wikipedia")
            self.assertEqual(got[2]["trailers"], [("x-end", "ok")])
            self.assertEqual(got[3]["version"], "HTTP/1.0")

    def test_smuggling_and_malformed_rejections(self):
        bad_cases = [
            b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
            b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 4\r\nContent-Length: 5\r\n\r\n12345",
            b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 4\r\nContent-Length: 4\r\n\r\n1234",
            b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: -1\r\n\r\n",
            b"POST / HTTP/1.1\r\nHost : a\r\n\r\n",
            b"GET / HTTP/1.1\r\n\r\n",  # missing Host in 1.1
            b"GET / HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n",
            b"GET / HTTP/1.1\r\nHost: a\r\nX-Fold: a\r\n b\r\n\r\n",
            b"GET / HTTP/2.0\r\nHost: a\r\n\r\n",
            b"GET / HTTP/1.1\nHost: a\r\n\r\n",
            b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: gzip\r\n\r\n",
            b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabcXX0\r\n\r\n",
        ]
        for idx, raw in enumerate(bad_cases):
            with self.assertRaises(ParseError, msg=f"bad_case {idx} was not rejected: {raw!r}"):
                p = HTTP1Parser()
                p.feed(raw)

    def test_size_limits(self):
        p = HTTP1Parser(max_header_bytes=32, max_body_bytes=1024)
        with self.assertRaises(ParseError):
            p.feed(b"GET /very-long-target-path-exceeding-32 HTTP/1.1\r\nHost: a\r\n\r\n")

        p2 = HTTP1Parser(max_header_bytes=1024, max_body_bytes=5)
        with self.assertRaises(ParseError):
            p2.feed(b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: 6\r\n\r\n123456")

        p3 = HTTP1Parser(max_header_bytes=1024, max_body_bytes=5)
        with self.assertRaises(ParseError):
            p3.feed(b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n6\r\n123456\r\n0\r\n\r\n")
"""


def grade(response_text: str) -> dict[str, Any]:
    code = extract_code_block(response_text, ("python", "py"))
    if not code:
        return {"score": 0.0, "passed": 0, "total": 5, "details": ["no ```python``` block found"]}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "candidate.py").write_text(code, encoding="utf-8")
        res = run_python_unittest_suite(p, HIDDEN_TESTS, timeout=25.0)
    passed, total = res["passed"], max(1, res["total"])
    score = round(10.0 * passed / total, 2)
    details = [f"{f['test']}: {f['msg'].splitlines()[-1] if f['msg'] else f['status']}" for f in res["failures"]]
    return {"score": score, "passed": passed, "total": total, "details": details}


TASK = {
    "id": "c2_http1_parser",
    "track": "C",
    "title": "Incremental HTTP/1.1 Parser + Anti-Smuggling",
    "language": "python",
    "prompt": PROMPT,
    "reference": f"```python\n{REFERENCE}\n```",
    "broken_baseline": f"```python\n{BROKEN_BASELINE}\n```",
    "grade": grade,
}
