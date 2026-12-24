"""Track A: 6 multi-file multi-turn repository tasks (Python, Go -race, TypeScript Node 24)."""
from __future__ import annotations

import sys

from ..common import make_unified_diff

PY = sys.executable

# ---------------------------------------------------------------------------
# A1: Async Cache Race + Cancellation Poisoning + LRU Bug (Python)
# ---------------------------------------------------------------------------

A1_STARTER = {
    "cache/__init__.py": "",
    "cache/lru.py": '''"""Bounded LRU storage."""
from collections import OrderedDict


class BoundedLRU:
    def __init__(self, maxsize: int = 128) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = maxsize
        self._data: OrderedDict[str, object] = OrderedDict()

    def get(self, key: str):
        if key not in self._data:
            return None
        # BUG: does not move key to end on hit!
        return self._data[key]

    def set(self, key: str, value: object) -> None:
        if key in self._data:
            self._data[key] = value
            return
        if len(self._data) >= self.maxsize:
            self._data.popitem(last=False)
        self._data[key] = value

    def __len__(self) -> int:
        return len(self._data)
''',
    "cache/service.py": '''"""Async single-flight cache service."""
import asyncio
from cache.lru import BoundedLRU


class AsyncCacheService:
    def __init__(self, loader, maxsize: int = 64) -> None:
        self._loader = loader
        self._lru = BoundedLRU(maxsize=maxsize)
        self._inflight: dict[str, asyncio.Task] = {}

    async def get(self, key: str):
        cached = self._lru.get(key)
        if cached is not None:
            return cached
        # BUG: creates a fresh task on every call, no single-flight, and cancels hurt other waiters!
        val = await self._loader(key)
        self._lru.set(key, val)
        return val
''',
    "tests/test_public.py": '''import asyncio
import unittest
from cache.service import AsyncCacheService


class TestPublicCache(unittest.IsolatedAsyncioTestCase):
    async def test_basic_single_flight(self):
        calls = 0

        async def loader(key: str):
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.02)
            return f"v:{key}"

        svc = AsyncCacheService(loader, maxsize=4)
        res = await asyncio.gather(*(svc.get("alpha") for _ in range(5)))
        self.assertEqual(res, ["v:alpha"] * 5)
        self.assertEqual(calls, 1)

    async def test_lru_eviction_order(self):
        async def loader(k): return k
        svc = AsyncCacheService(loader, maxsize=2)
        await svc.get("a")
        await svc.get("b")
        await svc.get("a")  # refreshes "a", so "b" is LRU
        await svc.get("c")  # should evict "b", NOT "a"
        self.assertIsNotNone(svc._lru.get("a"))
        self.assertIsNone(svc._lru.get("b"))
''',
}

A1_FIXED = {
    **A1_STARTER,
    "cache/lru.py": '''"""Bounded LRU storage."""
from collections import OrderedDict


class BoundedLRU:
    def __init__(self, maxsize: int = 128) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = maxsize
        self._data: OrderedDict[str, object] = OrderedDict()

    def get(self, key: str):
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def set(self, key: str, value: object) -> None:
        if key in self._data:
            self._data[key] = value
            self._data.move_to_end(key)
            return
        if len(self._data) >= self.maxsize:
            self._data.popitem(last=False)
        self._data[key] = value

    def __len__(self) -> int:
        return len(self._data)
''',
    "cache/service.py": '''"""Async single-flight cache service."""
import asyncio
from cache.lru import BoundedLRU

_MISS = object()


class AsyncCacheService:
    def __init__(self, loader, maxsize: int = 64) -> None:
        self._loader = loader
        self._lru = BoundedLRU(maxsize=maxsize)
        self._inflight: dict[str, asyncio.Task] = {}

    async def get(self, key: str):
        cached = self._lru._data.get(key, _MISS)
        if cached is not _MISS:
            self._lru._data.move_to_end(key)
            return cached

        task = self._inflight.get(key)
        if task is None:
            async def _run():
                try:
                    val = await self._loader(key)
                    self._lru.set(key, val)
                    return val
                finally:
                    if self._inflight.get(key) is task:
                        self._inflight.pop(key, None)

            task = asyncio.create_task(_run())
            self._inflight[key] = task

        return await asyncio.shield(task)
''',
}

A1_HIDDEN = {
    "_smarts_hidden_test.py": '''import asyncio
import unittest
from cache.service import AsyncCacheService


class TestHiddenAsyncCache(unittest.IsolatedAsyncioTestCase):
    async def test_cancellation_isolation_and_error_retry(self):
        calls = 0
        started = asyncio.Event()
        gate = asyncio.Event()

        async def loader(key: str):
            nonlocal calls
            calls += 1
            if key == "flaky" and calls == 1:
                raise RuntimeError("transient")
            if key == "slow":
                started.set()
                await gate.wait()
                return "done"
            return {"k": key, "falsy": None}

        svc = AsyncCacheService(loader, maxsize=3)
        with self.assertRaises(RuntimeError):
            await svc.get("flaky")
        # Error was not cached; retry succeeds
        self.assertEqual((await svc.get("flaky"))["k"], "flaky")

        # Cancel waiter 1 on "slow" without killing waiter 2!
        t1 = asyncio.create_task(svc.get("slow"))
        t2 = asyncio.create_task(svc.get("slow"))
        await started.wait()
        t1.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await t1
        gate.set()
        self.assertEqual(await t2, "done")

    async def test_falsy_cached_values_are_cached(self):
        calls = 0

        async def loader(k):
            nonlocal calls
            calls += 1
            return None if k == "none" else 0

        svc = AsyncCacheService(loader, maxsize=4)
        self.assertIsNone(await svc.get("none"))
        self.assertIsNone(await svc.get("none"))
        self.assertEqual(await svc.get("zero"), 0)
        self.assertEqual(await svc.get("zero"), 0)
        self.assertEqual(calls, 2)
'''
}


# ---------------------------------------------------------------------------
# A2: Idempotent SQLite Schema Migration + Analytics Report (Python + sqlite3)
# ---------------------------------------------------------------------------

A2_STARTER = {
    "db/__init__.py": "",
    "db/migrate.py": '''"""Database migrations."""
import sqlite3


def apply_migrations(conn: sqlite3.Connection) -> None:
    # BUG: Not idempotent! Running twice crashes with "table already exists" or duplicates rows!
    conn.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, country TEXT NOT NULL)")
    conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL)")
    conn.execute("CREATE TABLE order_items (id INTEGER PRIMARY KEY, order_id INTEGER NOT NULL, qty INTEGER NOT NULL, unit_price_cents INTEGER NOT NULL)")
    conn.commit()
''',
    "db/reports.py": '''"""Revenue queries."""
import sqlite3


def top_customers_by_country_2026(conn: sqlite3.Connection) -> list[tuple[str, str, int]]:
    """
    Return `(country, customer_name, net_cents)` for the single highest-net-revenue customer per country
    for orders in year 2026 (`status = 'paid'`, subtracting refunds where `refunded_cents` or partial refunds?
    Orders table has status in ('paid', 'refunded', 'pending'); paid orders with zero items have net 0!).
    Wait: let's keep schema clean: tie-break by smaller `customer.id`, order output by `net_cents DESC, country ASC`.
    """
    # BUG: uses INNER JOIN (drops paid orders with 0 items), doesn't filter status='paid' & 2026 properly,
    # ignores customer tiebreak by id!
    sql = """
    SELECT c.country, c.name, SUM(oi.qty * oi.unit_price_cents) AS rev
    FROM customers c
    JOIN orders o ON o.customer_id = c.id
    JOIN order_items oi ON oi.order_id = o.id
    GROUP BY c.country
    ORDER BY rev DESC
    """
    return list(conn.execute(sql).fetchall())
''',
    "tests/test_public.py": '''import sqlite3
import unittest
from db.migrate import apply_migrations
from db.reports import top_customers_by_country_2026


class TestPublicLedgerDB(unittest.TestCase):
    def test_idempotent_migrate_and_report(self):
        conn = sqlite3.connect(":memory:")
        apply_migrations(conn)
        apply_migrations(conn)  # must be idempotent!
        conn.executemany(
            "INSERT INTO customers VALUES (?, ?, ?)",
            [(1, "Alice", "US"), (2, "Bob", "US"), (3, "Celine", "FR")],
        )
        conn.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, ?)",
            [
                (10, 1, "paid", "2026-12-31T23:59:59Z"),
                (11, 2, "refunded", "2026-06-01"),
                (12, 3, "paid", "2026-02-15"),
            ],
        )
        conn.executemany(
            "INSERT INTO order_items VALUES (?, ?, ?, ?)",
            [(100, 10, 2, 500), (101, 11, 10, 9999)],  # order 12 has 0 items -> rev 0
        )
        self.assertEqual(
            top_customers_by_country_2026(conn),
            [("US", "Alice", 1000), ("FR", "Celine", 0)],
        )
''',
}

A2_FIXED = {
    **A2_STARTER,
    "db/migrate.py": '''"""Database migrations."""
import sqlite3


def apply_migrations(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY)")
    conn.execute("CREATE TABLE IF NOT EXISTS customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, country TEXT NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS orders (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS order_items (id INTEGER PRIMARY KEY, order_id INTEGER NOT NULL, qty INTEGER NOT NULL, unit_price_cents INTEGER NOT NULL)")
    conn.execute("INSERT OR IGNORE INTO schema_migrations (version) VALUES (1)")
    conn.commit()
''',
    "db/reports.py": '''"""Revenue queries."""
import sqlite3


def top_customers_by_country_2026(conn: sqlite3.Connection) -> list[tuple[str, str, int]]:
    sql = """
    WITH cust_rev AS (
        SELECT
            c.id AS customer_id,
            c.country AS country,
            c.name AS customer_name,
            COALESCE(SUM(oi.qty * oi.unit_price_cents), 0) AS revenue_cents
        FROM customers c
        JOIN orders o
          ON o.customer_id = c.id
         AND o.status = 'paid'
         AND o.created_at >= '2026-01-01'
         AND o.created_at < '2027-01-01'
        LEFT JOIN order_items oi
          ON oi.order_id = o.id
        GROUP BY c.id, c.country, c.name
    ),
    ranked AS (
        SELECT
            country,
            customer_name,
            revenue_cents,
            ROW_NUMBER() OVER (
                PARTITION BY country
                ORDER BY revenue_cents DESC, customer_id ASC
            ) AS rn
        FROM cust_rev
    )
    SELECT country, customer_name, revenue_cents
    FROM ranked
    WHERE rn = 1
    ORDER BY revenue_cents DESC, country ASC
    """
    return list(conn.execute(sql).fetchall())
''',
}

A2_HIDDEN = {
    "_smarts_hidden_test.py": '''import random
import sqlite3
import unittest
from db.migrate import apply_migrations
from db.reports import top_customers_by_country_2026


class TestHiddenDB(unittest.TestCase):
    def test_40_random_dbs_and_tiebreak_duplicate_names(self):
        rng = random.Random(202618)
        for seed in range(40):
            conn = sqlite3.connect(":memory:")
            apply_migrations(conn)
            apply_migrations(conn)
            countries = ["US", "DE", "JP", "CA"]
            custs = [(cid, f"User{cid % 3}", rng.choice(countries)) for cid in range(1, 10)]
            conn.executemany("INSERT INTO customers VALUES (?, ?, ?)", custs)
            orders = []
            items = []
            oid = 1
            iid = 1
            for _ in range(30):
                cid = rng.randint(1, 9)
                st = rng.choice(["paid", "paid", "refunded", "pending"])
                yr = rng.choice(["2025", "2026", "2027"])
                mo = rng.randint(1, 12)
                dy = rng.randint(1, 28)
                suffix = rng.choice(["", "T00:00:00Z", "T23:59:59"])
                orders.append((oid, cid, st, f"{yr}-{mo:02d}-{dy:02d}{suffix}"))
                for _ in range(rng.randint(0, 3)):
                    items.append((iid, oid, rng.randint(1, 4), rng.randint(50, 500)))
                    iid += 1
                oid += 1
            conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", orders)
            conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?)", items)

            # Reference computation in Python
            rev = {}
            c_map = {cid: (name, country) for cid, name, country in custs}
            o_map = {}
            for o_id, c_id, st, dt in orders:
                if st == "paid" and dt.startswith("2026-"):
                    o_map[o_id] = c_id
                    rev.setdefault(c_id, 0)
            for _, o_id, q, p in items:
                if o_id in o_map:
                    rev[o_map[o_id]] += q * p
            best_by_country = {}
            for cid, total in rev.items():
                name, country = c_map[cid]
                cur = best_by_country.get(country)
                if cur is None or total > cur[0] or (total == cur[0] and cid < cur[1]):
                    best_by_country[country] = (total, cid, name)
            want = sorted(
                [(ct, nm, tot) for ct, (tot, _, nm) in best_by_country.items()],
                key=lambda x: (-x[2], x[0]),
            )
            self.assertEqual(top_customers_by_country_2026(conn), want, f"seed {seed}")
'''
}


# ---------------------------------------------------------------------------
# A3: Go Worker Pool Deadlock + Race Fix (Go 1.27 + go test -race)
# ---------------------------------------------------------------------------

A3_STARTER = {
    "go.mod": "module pool\n\ngo 1.22\n",
    "metrics.go": '''package pool

type Metrics struct {
	counts map[string]int
}

func NewMetrics() *Metrics {
	return &Metrics{counts: make(map[string]int)}
}

func (m *Metrics) Inc(k string) {
	// BUG: data race when called concurrently from workers!
	m.counts[k]++
}

func (m *Metrics) Get(k string) int {
	return m.counts[k]
}
''',
    "pool.go": '''package pool

import (
	"errors"
	"sync"
)

var ErrClosed = errors.New("pool closed")

type Pool struct {
	workers int
	queue   chan func()
	wg      sync.WaitGroup
	metrics *Metrics
	closed  bool
}

func NewPool(workers, queueCap int) *Pool {
	if workers < 1 {
		workers = 1
	}
	if queueCap < 1 {
		queueCap = 1
	}
	p := &Pool{
		workers: workers,
		queue:   make(chan func(), queueCap),
		metrics: NewMetrics(),
	}
	for i := 0; i < workers; i++ {
		p.wg.Add(1)
		go func() {
			defer p.wg.Done()
			for job := range p.queue {
				job()
				p.metrics.Inc("done")
			}
		}()
	}
	return p
}

func (p *Pool) Submit(job func()) error {
	// BUG: races with Shutdown() -> send on closed channel panic or drops jobs!
	if p.closed {
		return ErrClosed
	}
	p.queue <- job
	return nil
}

func (p *Pool) Shutdown() {
	// BUG: Wait() BEFORE close(queue) deadlocks forever; and unsynchronized p.closed race!
	p.closed = true
	p.wg.Wait()
	close(p.queue)
}

func (p *Pool) Completed() int {
	return p.metrics.Get("done")
}
''',
    "pool_public_test.go": '''package pool

import (
	"sync/atomic"
	"testing"
)

func TestPublicPoolDrain(t *testing.T) {
	p := NewPool(4, 16)
	var ran atomic.Int64
	for i := 0; i < 30; i++ {
		if err := p.Submit(func() { ran.Add(1) }); err != nil {
			t.Fatalf("submit failed: %v", err)
		}
	}
	p.Shutdown()
	if ran.Load() != 30 || p.Completed() != 30 {
		t.Fatalf("got ran=%d completed=%d, want 30", ran.Load(), p.Completed())
	}
	if err := p.Submit(func() {}); err != ErrClosed {
		t.Fatalf("submit after shutdown = %v, want ErrClosed", err)
	}
}
''',
}

A3_FIXED = {
    **A3_STARTER,
    "metrics.go": '''package pool

import "sync"

type Metrics struct {
	mu     sync.Mutex
	counts map[string]int
}

func NewMetrics() *Metrics {
	return &Metrics{counts: make(map[string]int)}
}

func (m *Metrics) Inc(k string) {
	m.mu.Lock()
	m.counts[k]++
	m.mu.Unlock()
}

func (m *Metrics) Get(k string) int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.counts[k]
}
''',
    "pool.go": '''package pool

import (
	"errors"
	"sync"
)

var ErrClosed = errors.New("pool closed")

type Pool struct {
	workers int
	queue   chan func()
	wg      sync.WaitGroup
	metrics *Metrics
	mu      sync.RWMutex
	closed  bool
}

func NewPool(workers, queueCap int) *Pool {
	if workers < 1 {
		workers = 1
	}
	if queueCap < 1 {
		queueCap = 1
	}
	p := &Pool{
		workers: workers,
		queue:   make(chan func(), queueCap),
		metrics: NewMetrics(),
	}
	for i := 0; i < workers; i++ {
		p.wg.Add(1)
		go func() {
			defer p.wg.Done()
			for job := range p.queue {
				job()
				p.metrics.Inc("done")
			}
		}()
	}
	return p
}

func (p *Pool) Submit(job func()) error {
	p.mu.RLock()
	defer p.mu.RUnlock()
	if p.closed {
		return ErrClosed
	}
	p.queue <- job
	return nil
}

func (p *Pool) Shutdown() {
	p.mu.Lock()
	if !p.closed {
		p.closed = true
		close(p.queue)
	}
	p.mu.Unlock()
	p.wg.Wait()
}

func (p *Pool) Completed() int {
	return p.metrics.Get("done")
}
''',
}

A3_HIDDEN = {
    "pool_hidden_test.go": '''package pool

import (
	"sync"
	"sync/atomic"
	"testing"
)

func TestHiddenConcurrentSubmitAndIdempotentShutdown(t *testing.T) {
	p := NewPool(8, 32)
	var accepted atomic.Int64
	var executed atomic.Int64

	var submitters sync.WaitGroup
	for g := 0; g < 20; g++ {
		submitters.Add(1)
		go func() {
			defer submitters.Done()
			for j := 0; j < 25; j++ {
				if err := p.Submit(func() { executed.Add(1) }); err == nil {
					accepted.Add(1)
				}
			}
		}()
	}
	p.Shutdown()
	p.Shutdown() // idempotent!
	submitters.Wait()

	if accepted.Load() != executed.Load() || int64(p.Completed()) != executed.Load() {
		t.Fatalf("mismatch accepted=%d executed=%d completed=%d", accepted.Load(), executed.Load(), p.Completed())
	}
}
'''
}


# ---------------------------------------------------------------------------
# A4: Backward-Compatible Wire Protocol v2 Extension (Python)
# ---------------------------------------------------------------------------

A4_STARTER = {
    "wire/__init__.py": "",
    "wire/v1.py": '''"""V1 wire framing codec: [version=1 (1B)][length (4B BE)][payload]."""
import struct

MAGIC_V1 = 1
MAGIC_V2 = 2


class FrameError(ValueError):
    pass


def encode_v1(payload: bytes) -> bytes:
    return struct.pack(">BI", MAGIC_V1, len(payload)) + payload


def decode_v1(buf: bytes) -> tuple[bytes, bytes]:
    if len(buf) < 5:
        raise FrameError("short v1 header")
    ver, length = struct.unpack(">BI", buf[:5])
    if ver != MAGIC_V1:
        raise FrameError(f"bad version {ver}")
    if len(buf) < 5 + length:
        raise FrameError("truncated v1 payload")
    return buf[5 : 5 + length], buf[5 + length :]
''',
    "wire/codec.py": '''"""Unified codec supporting v1 and v2 frames (TODO: add v2 + streaming decoder!)."""
from wire.v1 import FrameError, encode_v1, decode_v1


def encode_frame(payload: bytes, *, version: int = 1, compress: bool = False) -> bytes:
    # TODO: support version=2 with zlib compression flag (flags byte bit 0) + CRC32 checksum!
    # V2 layout required by spec:
    #   [version=2 (1B)][flags (1B, bit 0 = zlib compressed)][length (4B BE)][crc32 of raw payload (4B BE)][body]
    if version != 1:
        raise NotImplementedError("v2 not implemented")
    return encode_v1(payload)


def decode_stream(chunks: list[bytes]) -> list[tuple[int, bytes]]:
    """Decode concatenated v1 and/or v2 frames arriving across arbitrary byte chunks -> [(version, payload), ...]."""
    raise NotImplementedError("decode_stream not implemented")
''',
    "tests/test_public.py": '''import unittest
from wire.codec import encode_frame, decode_stream
from wire.v1 import encode_v1


class TestPublicWire(unittest.TestCase):
    def test_v1_and_v2_roundtrip(self):
        b1 = encode_frame(b"hello", version=1)
        b2 = encode_frame(b"hello " * 40, version=2, compress=True)
        b3 = encode_frame(b"raw-v2", version=2, compress=False)
        stream = b1 + b2 + b3
        chunks = [stream[i : i + 3] for i in range(0, len(stream), 3)]
        got = decode_stream(chunks)
        self.assertEqual(got, [(1, b"hello"), (2, b"hello " * 40), (2, b"raw-v2")])
        self.assertLess(len(b2), len(encode_v1(b"hello " * 40)))
''',
}

A4_FIXED = {
    **A4_STARTER,
    "wire/codec.py": '''"""Unified codec supporting v1 and v2 frames plus streaming decoder."""
import struct
import zlib
from wire.v1 import FrameError, MAGIC_V1, MAGIC_V2, encode_v1


def encode_frame(payload: bytes, *, version: int = 1, compress: bool = False) -> bytes:
    if version == 1:
        if compress:
            raise ValueError("v1 does not support compression")
        return encode_v1(payload)
    if version != 2:
        raise FrameError(f"unsupported version {version}")
    flags = 1 if compress else 0
    body = zlib.compress(payload) if compress else payload
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return struct.pack(">BBII", MAGIC_V2, flags, len(body), crc) + body


def decode_stream(chunks: list[bytes]) -> list[tuple[int, bytes]]:
    buf = bytearray()
    out: list[tuple[int, bytes]] = []
    idx = 0
    while True:
        while idx < len(chunks) and len(buf) < 10:
            buf.extend(chunks[idx])
            idx += 1
        if not buf:
            break
        ver = buf[0]
        if ver == MAGIC_V1:
            while idx < len(chunks) and len(buf) < 5:
                buf.extend(chunks[idx])
                idx += 1
            if len(buf) < 5:
                raise FrameError("truncated v1 header")
            length = struct.unpack(">I", buf[1:5])[0]
            while idx < len(chunks) and len(buf) < 5 + length:
                buf.extend(chunks[idx])
                idx += 1
            if len(buf) < 5 + length:
                raise FrameError("truncated v1 payload")
            payload = bytes(buf[5 : 5 + length])
            del buf[: 5 + length]
            out.append((1, payload))
        elif ver == MAGIC_V2:
            if len(buf) < 10:
                raise FrameError("truncated v2 header")
            flags, length, expected_crc = struct.unpack(">BII", buf[1:10])
            if flags & ~1:
                raise FrameError(f"unsupported v2 flags {flags}")
            while idx < len(chunks) and len(buf) < 10 + length:
                buf.extend(chunks[idx])
                idx += 1
            if len(buf) < 10 + length:
                raise FrameError("truncated v2 payload")
            body = bytes(buf[10 : 10 + length])
            del buf[: 10 + length]
            if flags & 1:
                try:
                    payload = zlib.decompress(body)
                except zlib.error as exc:
                    raise FrameError(f"corrupt compressed payload: {exc}") from exc
            else:
                payload = body
            if (zlib.crc32(payload) & 0xFFFFFFFF) != expected_crc:
                raise FrameError("v2 crc32 mismatch")
            out.append((2, payload))
        else:
            raise FrameError(f"unknown frame version {ver}")
    return out
''',
}

A4_HIDDEN = {
    "_smarts_hidden_test.py": '''import unittest
from wire.codec import encode_frame, decode_stream
from wire.v1 import FrameError, encode_v1, decode_v1


class TestHiddenWire(unittest.TestCase):
    def test_v1_compat_preserved(self):
        raw = encode_v1(b"abc")
        self.assertEqual(decode_v1(raw), (b"abc", b""))

    def test_corrupt_crc_and_truncated_rejected(self):
        b = bytearray(encode_frame(b"secret", version=2, compress=False))
        b[-1] ^= 0xFF
        with self.assertRaises(FrameError):
            decode_stream([bytes(b)])
        good = encode_frame(b"hello", version=2)
        with self.assertRaises(FrameError):
            decode_stream([good[:-1]])
        with self.assertRaises(FrameError):
            decode_stream([b"\\x09\\x00\\x00\\x00\\x00"])

    def test_empty_payload_mixed_versions_single_byte_chunks(self):
        s = encode_frame(b"", version=1) + encode_frame(b"", version=2, compress=True)
        got = decode_stream([bytes([x]) for x in s])
        self.assertEqual(got, [(1, b""), (2, b"")])
'''
}


# ---------------------------------------------------------------------------
# A5: TypeScript Workflow State Machine + Bounded Undo + Async Guard Rollback
# ---------------------------------------------------------------------------

A5_STARTER = {
    "src/machine.ts": '''export interface Transition {
  from: string;
  event: string;
  to: string;
  guard?: (ctx: Record<string, unknown>) => boolean;
  onEnter?: (ctx: Record<string, unknown>) => Promise<void> | void;
}

export class WorkflowMachine {
  state: string;
  ctx: Record<string, unknown>;
  transitions: Transition[];
  maxHistory: number;
  history: string[];

  constructor(initial: string, transitions: Transition[], ctx: Record<string, unknown> = {}, maxHistory = 10) {
    this.state = initial;
    this.transitions = transitions;
    this.ctx = ctx;
    this.maxHistory = maxHistory;
    this.history = [initial];
  }

  async send(event: string): Promise<string> {
    const tr = this.transitions.find((t) => t.from === this.state && t.event === event);
    if (!tr) {
      throw new Error(`No transition for ${this.state} -> ${event}`);
    }
    // BUG: ignores guard, clears nothing on branch, updates state BEFORE onEnter (no rollback on error!)
    this.state = tr.to;
    if (tr.onEnter) await tr.onEnter(this.ctx);
    this.history.push(tr.to);
    return this.state;
  }

  undo(): string {
    // BUG: undo / redo cursor not implemented properly!
    if (this.history.length <= 1) throw new Error("Nothing to undo");
    this.history.pop();
    this.state = this.history[this.history.length - 1];
    return this.state;
  }

  redo(): string {
    throw new Error("redo not implemented");
  }

  canUndo(): boolean {
    return false;
  }

  canRedo(): boolean {
    return false;
  }
}
''',
    "tests/public_test.ts": '''import assert from "node:assert/strict";
import { WorkflowMachine } from "../src/machine.ts";

async function run() {
  const m = new WorkflowMachine(
    "draft",
    [
      { from: "draft", event: "submit", to: "review", guard: (c) => Boolean(c.valid) },
      { from: "review", event: "approve", to: "done" },
    ],
    { valid: false },
    3
  );

  await assert.rejects(() => m.send("submit"), Error);
  assert.equal(m.state, "draft");

  m.ctx.valid = true;
  assert.equal(await m.send("submit"), "review");
  assert.equal(await m.send("approve"), "done");
  assert.equal(m.undo(), "review");
  assert.equal(m.canRedo(), true);
  assert.equal(m.redo(), "done");
}
run();
''',
}

A5_FIXED = {
    **A5_STARTER,
    "src/machine.ts": '''export interface Transition {
  from: string;
  event: string;
  to: string;
  guard?: (ctx: Record<string, unknown>) => boolean;
  onEnter?: (ctx: Record<string, unknown>) => Promise<void> | void;
}

export class WorkflowMachine {
  state: string;
  ctx: Record<string, unknown>;
  transitions: Transition[];
  maxHistory: number;
  history: string[];
  cursor: number;

  constructor(initial: string, transitions: Transition[], ctx: Record<string, unknown> = {}, maxHistory = 10) {
    if (!Number.isInteger(maxHistory) || maxHistory < 1) {
      throw new RangeError("maxHistory must be >= 1");
    }
    this.state = initial;
    this.transitions = transitions;
    this.ctx = ctx;
    this.maxHistory = maxHistory;
    this.history = [initial];
    this.cursor = 0;
  }

  async send(event: string): Promise<string> {
    const tr = this.transitions.find((t) => t.from === this.state && t.event === event);
    if (!tr) {
      throw new Error(`No transition for ${this.state} -> ${event}`);
    }
    if (tr.guard && !tr.guard(this.ctx)) {
      throw new Error(`Guard rejected transition ${this.state} -> ${event}`);
    }
    const prevState = this.state;
    this.state = tr.to;
    try {
      if (tr.onEnter) {
        await tr.onEnter(this.ctx);
      }
    } catch (err) {
      this.state = prevState;
      throw err;
    }

    // Drop redo branch on new forward transition and enforce bounded history (plus current entry)
    this.history = this.history.slice(0, this.cursor + 1);
    this.history.push(tr.to);
    if (this.history.length > this.maxHistory + 1) {
      this.history.shift();
    }
    this.cursor = this.history.length - 1;
    return this.state;
  }

  canUndo(): boolean {
    return this.cursor > 0;
  }

  canRedo(): boolean {
    return this.cursor < this.history.length - 1;
  }

  undo(): string {
    if (!this.canUndo()) {
      throw new Error("Nothing to undo");
    }
    this.cursor--;
    this.state = this.history[this.cursor];
    return this.state;
  }

  redo(): string {
    if (!this.canRedo()) {
      throw new Error("Nothing to redo");
    }
    this.cursor++;
    this.state = this.history[this.cursor];
    return this.state;
  }
}
''',
}

A5_HIDDEN = {
    "tests/hidden_test.ts": '''import assert from "node:assert/strict";
import { WorkflowMachine } from "../src/machine.ts";

async function main() {
  const outcomes: { name: string; pass: boolean; msg?: string }[] = [];
  async function check(name: string, fn: () => Promise<void>) {
    try {
      await fn();
      outcomes.push({ name, pass: true });
    } catch (e: unknown) {
      outcomes.push({ name, pass: false, msg: e instanceof Error ? e.message : String(e) });
    }
  }

  await check("onEnter_failure_rolls_back_state_and_history", async () => {
    const m = new WorkflowMachine("a", [
      {
        from: "a",
        event: "go",
        to: "b",
        onEnter: async () => {
          throw new Error("enter-fail");
        },
      },
    ]);
    await assert.rejects(() => m.send("go"), /enter-fail/);
    assert.equal(m.state, "a");
    assert.equal(m.canUndo(), false);
    assert.equal(m.canRedo(), false);
  });

  await check("undo_branch_clears_redo_and_respects_maxHistory", async () => {
    const m = new WorkflowMachine(
      "s0",
      [
        { from: "s0", event: "n1", to: "s1" },
        { from: "s1", event: "n2", to: "s2" },
        { from: "s1", event: "alt", to: "s1b" },
        { from: "s2", event: "n3", to: "s3" },
      ],
      {},
      2
    );
    await m.send("n1");
    await m.send("n2");
    await m.send("n3"); // maxHistory=2 -> s1, s2, s3 retained
    assert.equal(m.undo(), "s2");
    assert.equal(m.undo(), "s1");
    assert.equal(m.canUndo(), false);
    await m.send("alt"); // branching from s1 clears redo to s2/s3!
    assert.equal(m.canRedo(), false);
    assert.equal(m.state, "s1b");
  });

  console.log("__TS_RES__" + JSON.stringify(outcomes));
  if (outcomes.some((o) => !o.pass)) process.exitCode = 1;
}
main();
'''
}


# ---------------------------------------------------------------------------
# A6: Performance-Gated Log Indexing Pipeline Regression (Python)
# ---------------------------------------------------------------------------

A6_STARTER = {
    "logs/__init__.py": "",
    "logs/index.py": '''"""Log line indexer (currently suffers from O(N^2) rebuild + regex per query + unbounded cache)."""


class LogIndex:
    def __init__(self) -> None:
        self._records: list[tuple[int, str, str]] = []
        self._query_cache: dict = {}  # BUG: unbounded cache never invalidated on add!

    def ingest_many(self, rows: list[tuple[int, str, str]]) -> None:
        # Each row: (ts, level, message)
        for ts, level, msg in rows:
            # BUG: sorts entire list on EVERY ingested row -> O(N^2 log N)!
            self._records.append((int(ts), str(level).upper(), str(msg)))
            self._records.sort(key=lambda r: r[0])

    def search(self, level: str, keyword: str, ts_start: int, ts_end: int) -> list[tuple[int, str, str]]:
        lvl = level.upper()
        kw = keyword.lower()
        return [
            r for r in self._records
            if r[1] == lvl and ts_start <= r[0] <= ts_end and kw in r[2].lower()
        ]
''',
    "tests/test_public.py": '''import time
import unittest
from logs.index import LogIndex


class TestPublicLogs(unittest.TestCase):
    def test_ingest_and_search_fast(self):
        idx = LogIndex()
        rows = [(20000 - i, "ERROR" if i % 4 == 0 else "INFO", f"worker timeout job={i};") for i in range(12000)]
        t0 = time.perf_counter()
        idx.ingest_many(rows)
        hits = idx.search("error", "job=400;", 1000, 20000)
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][0], 20000 - 400)
        self.assertLess(elapsed, 0.5, f"too slow: {elapsed:.3f}s")
''',
}

A6_FIXED = {
    **A6_STARTER,
    "logs/index.py": '''"""High-speed log indexer with bisect time-range scan and inverted level bucket."""
import bisect


class LogIndex:
    def __init__(self) -> None:
        self._by_level: dict[str, list[tuple[int, str, str]]] = {}
        self._ts_by_level: dict[str, list[int]] = {}
        self._dirty: set[str] = set()

    def ingest_many(self, rows: list[tuple[int, str, str]]) -> None:
        for ts, level, msg in rows:
            lvl = str(level).upper()
            self._by_level.setdefault(lvl, []).append((int(ts), lvl, str(msg)))
            self._dirty.add(lvl)

    def _ensure_sorted(self, lvl: str) -> None:
        if lvl in self._dirty:
            recs = self._by_level[lvl]
            recs.sort(key=lambda r: r[0])
            self._ts_by_level[lvl] = [r[0] for r in recs]
            self._dirty.discard(lvl)

    def search(self, level: str, keyword: str, ts_start: int, ts_end: int) -> list[tuple[int, str, str]]:
        if ts_start > ts_end:
            return []
        lvl = level.upper()
        recs = self._by_level.get(lvl)
        if not recs:
            return []
        self._ensure_sorted(lvl)
        ts_list = self._ts_by_level[lvl]
        lo = bisect.bisect_left(ts_list, ts_start)
        hi = bisect.bisect_right(ts_list, ts_end)
        if not keyword:
            return recs[lo:hi]
        kw = keyword.lower()
        return [r for r in recs[lo:hi] if kw in r[2].lower()]
''',
}

A6_HIDDEN = {
    "_smarts_hidden_test.py": '''import time
import unittest
from logs.index import LogIndex


class TestHiddenLogPerf(unittest.TestCase):
    def test_incremental_updates_and_15k_perf_gate(self):
        idx = LogIndex()
        rows = [(30000 - i, "WARN" if i % 5 == 0 else "INFO", f"disk check id={i}") for i in range(15000)]
        t0 = time.perf_counter()
        idx.ingest_many(rows)
        ingest_s = time.perf_counter() - t0
        self.assertLess(ingest_s, 0.5, f"ingest 15k took {ingest_s:.3f}s")

        # Incremental insert updates results properly
        idx.ingest_many([(15000, "WARN", "disk check id=new")])
        t1 = time.perf_counter()
        hits = []
        for q in range(200):
            hits = idx.search("warn", "id=new", 14900, 15100)
        search_s = time.perf_counter() - t1
        self.assertEqual(len(hits), 1)
        self.assertLess(search_s, 0.35, f"200 range queries took {search_s:.3f}s")
'''
}


TRACK_A_TASKS = [
    {
        "id": "a1_async_cache_race",
        "track": "A",
        "title": "Async Single-Flight + LRU Cache Fix (Python)",
        "language": "python",
        "prompt": (
            "Fix the cache service in `cache/lru.py` and `cache/service.py`:\n"
            "1. `BoundedLRU.get` and `set` must update recency properly.\n"
            "2. `AsyncCacheService.get(key)` must deduplicate concurrent misses (single-flight), "
            "preserve falsy cached values (`None`, `0`, `False`), isolate caller cancellation so "
            "one canceled waiter doesn't abort other active waiters (`asyncio.shield`), and never cache errors.\n"
            "Verify with `run_tests`."
        ),
        "starter_files": A1_STARTER,
        "reference_diff": make_unified_diff(A1_STARTER, A1_FIXED),
        "public_test_cmd": [PY, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"],
        "hidden_kind": "python",
        "hidden_files": A1_HIDDEN,
        "hidden_target": "_smarts_hidden_test.py",
    },
    {
        "id": "a2_sql_ledger_migration",
        "track": "A",
        "title": "Idempotent SQLite Migration & Report (Python)",
        "language": "python",
        "prompt": (
            "Fix `db/migrate.py` and `db/reports.py`:\n"
            "1. `apply_migrations(conn)` must be safely idempotent when run repeatedly.\n"
            "2. `top_customers_by_country_2026(conn)` must return `[(country, customer_name, revenue_cents), ...]` "
            "for the top `'paid'` 2026 customer per country (including paid orders with 0 order_items as 0 revenue, "
            "excluding `'refunded'`/`'pending'` and non-2026 dates incl. ISO timestamps, breaking revenue ties by "
            "smaller `customers.id`, ordered by `revenue_cents DESC, country ASC`).\n"
            "Verify with `run_tests`."
        ),
        "starter_files": A2_STARTER,
        "reference_diff": make_unified_diff(A2_STARTER, A2_FIXED),
        "public_test_cmd": [PY, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"],
        "hidden_kind": "python",
        "hidden_files": A2_HIDDEN,
        "hidden_target": "_smarts_hidden_test.py",
    },
    {
        "id": "a3_go_worker_pool",
        "track": "A",
        "title": "Go Worker Pool Deadlock & Data Race Fix (Go -race)",
        "language": "go",
        "prompt": (
            "Fix the concurrency bugs in `metrics.go` and `pool.go`:\n"
            "1. Eliminate all data races under `go test -race`.\n"
            "2. `Shutdown()` must gracefully drain all accepted jobs without deadlocking and safely reject subsequent "
            "`Submit()` calls with `ErrClosed` (no send-on-closed-channel panic under concurrent callers, and `Shutdown()` "
            "must be safe to call more than once).\n"
            "Verify with `run_tests`."
        ),
        "starter_files": A3_STARTER,
        "reference_diff": make_unified_diff(A3_STARTER, A3_FIXED),
        "public_test_cmd": ["go", "test", "-race", "-v", "./..."],
        "hidden_kind": "go",
        "hidden_files": A3_HIDDEN,
        "hidden_tests_list": ["TestPublicPoolDrain", "TestHiddenConcurrentSubmitAndIdempotentShutdown"],
    },
    {
        "id": "a4_protocol_compat",
        "track": "A",
        "title": "Wire Protocol v2 + Streaming Frame Codec (Python)",
        "language": "python",
        "prompt": (
            "Extend `wire/codec.py` without breaking `wire/v1.py`:\n"
            "1. `encode_frame(payload, *, version=1, compress=False)` must support `version=1` via `encode_v1` "
            "(rejecting `compress=True` with `ValueError`), and `version=2` in exact big-endian format:\n"
            "   `[version=2 (1B)][flags (1B; bit 0 = zlib compressed body)][body_len (4B uint)][crc32(raw_payload) (4B uint)][body]`.\n"
            "2. `decode_stream(chunks)` must decode mixed v1 and v2 frames across arbitrary chunk splits, returning "
            "`[(version, raw_payload), ...]`, validating v2 CRC32 + unknown flags/versions + truncation with `FrameError`.\n"
            "Verify with `run_tests`."
        ),
        "starter_files": A4_STARTER,
        "reference_diff": make_unified_diff(A4_STARTER, A4_FIXED),
        "public_test_cmd": [PY, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"],
        "hidden_kind": "python",
        "hidden_files": A4_HIDDEN,
        "hidden_target": "_smarts_hidden_test.py",
    },
    {
        "id": "a5_ts_state_machine",
        "track": "A",
        "title": "TypeScript Workflow Machine + Rollback + Undo/Redo",
        "language": "typescript",
        "prompt": (
            "Fix `src/machine.ts` (erasable TypeScript syntax only for Node 24 native TS execution — no enums or "
            "constructor parameter properties):\n"
            "1. `send(event)` must evaluate `tr.guard(this.ctx)` BEFORE changing state, roll `this.state` back if async "
            "`onEnter` throws, clear any forward redo branch when transitioning after undo, and bound history length "
            "to `maxHistory` transitions (`history.length <= maxHistory + 1`).\n"
            "2. Implement `undo()`, `redo()`, `canUndo()`, and `canRedo()` accurately.\n"
            "Verify with `run_tests`."
        ),
        "starter_files": A5_STARTER,
        "reference_diff": make_unified_diff(A5_STARTER, A5_FIXED),
        "public_test_cmd": ["node", "tests/public_test.ts"],
        "hidden_kind": "ts",
        "hidden_files": A5_HIDDEN,
        "hidden_target": "tests/hidden_test.ts",
        "hidden_expected_count": 2,
    },
    {
        "id": "a6_perf_regression",
        "track": "A",
        "title": "Log Index O(N^2) Performance Regression Fix (Python)",
        "language": "python",
        "prompt": (
            "Fix the performance and cache bugs in `logs/index.py`:\n"
            "1. `ingest_many()` currently re-sorts on every row ($O(N^2 \\log N)$); replace it with a fast structure "
            "(e.g., per-level indexing + `bisect` time-range slicing) so ingesting 15K rows and running 200 range queries "
            "completes well under 0.5s.\n"
            "2. Ensure incremental `ingest_many()` calls remain reflected accurately in subsequent `search()` results.\n"
            "Verify with `run_tests`."
        ),
        "starter_files": A6_STARTER,
        "reference_diff": make_unified_diff(A6_STARTER, A6_FIXED),
        "public_test_cmd": [PY, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"],
        "hidden_kind": "python",
        "hidden_files": A6_HIDDEN,
        "hidden_target": "_smarts_hidden_test.py",
    },
]
