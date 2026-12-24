"""C1: MVCC Snapshot-Isolation + First-Committer-Wins KV Store (Python stdlib)."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from ..common import extract_code_block, run_python_unittest_suite

PROMPT = """Implement an in-memory Multi-Version Concurrency Control (MVCC) key-value store with **Snapshot Isolation** and **First-Committer-Wins** write-conflict detection, in Python 3.12 (standard library only).

Provide one ```python``` code block defining:

```python
class ConflictError(Exception):
    pass

class MVCCStore:
    def begin(self) -> int: ...
    def get(self, tx_id: int, key: str) -> object | None: ...
    def put(self, tx_id: int, key: str, value: object) -> None: ...
    def delete(self, tx_id: int, key: str) -> None: ...
    def commit(self, tx_id: int) -> int: ...
    def abort(self, tx_id: int) -> None: ...
    def gc(self) -> int: ...
```

Exact semantics:
1. Each `begin()` returns a strictly increasing positive `tx_id` and captures the store's current global commit sequence number `start_ts` as the transaction's read snapshot.
2. `get(tx_id, key)`:
   - Reads the transaction's own uncommitted write buffer first (returning `None` if this transaction deleted `key`, even if a committed version existed).
   - Otherwise returns the latest committed version of `key` with `commit_ts <= start_ts`, or `None` if none exists (or the latest visible version is a tombstone).
3. `put(tx_id, key, value)` and `delete(tx_id, key)`:
   - Buffer writes locally in the transaction (`value` may be any Python object including `None` — handle missing vs tombstone cleanly, or note `None` is indistinguishable from missing on `get`, so keep internal sentinel `_TOMBSTONE`).
   - Do not modify committed versions or check write conflicts until `commit()`.
4. `commit(tx_id) -> int`:
   - If the transaction wrote NO keys (read-only), mark it committed, do not increment `commit_seq` (or may reuse current `commit_seq` — both preserve snapshot reads, returning current `commit_seq` or `start_ts`), and skip conflict checks.
   - If the transaction wrote at least one key, check **First-Committer-Wins**: for every `key` written (`put` or `delete`) by this transaction, if ANY other transaction committed a version of `key` with `other_commit_ts > start_ts`, abort this transaction cleanly (releasing active tracking, applying zero writes) and raise `ConflictError`.
   - Otherwise, allocate the next monotonic `commit_ts = commit_seq + 1`, append committed versions (including tombstones for `delete`) for all keys in the write set at `commit_ts`, mark the transaction closed/committed, and return `commit_ts`.
5. `abort(tx_id) -> None`: discards buffered writes and closes the transaction.
6. Validation: calling `get`, `put`, `delete`, `commit`, or `abort` on an unknown, already committed, or already aborted `tx_id` must raise `ValueError` (or `KeyError` for unknown — `ValueError` preferred; `ValueError` or `KeyError` accepted for invalid tx state).
7. `gc() -> int`:
   - Safely removes committed versions (or tombstones) that can **never** be observed by any future read of any currently active transaction OR any future `begin()`.
   - Specifically, let `wm = min(tx.start_ts for active txs)` if any transaction is active, else `current_commit_seq`.
   - For each key, retain the latest committed version with `ts <= wm` (unless `wm == current_commit_seq` and that latest version is a tombstone with no active readers needing earlier versions — i.e., if no active tx needs older versions and latest committed is a tombstone, all versions of that key including the tombstone can be collected!), plus all versions with `ts > wm`.
   - Return the integer count of reclaimed version entries. Never collect a version still readable by an active snapshot.

Output ONLY the ```python``` block.
"""

REFERENCE = """class ConflictError(Exception):
    pass


_MISSING = object()
_TOMBSTONE = object()


class _Tx:
    __slots__ = ("tx_id", "start_ts", "writes", "closed")

    def __init__(self, tx_id: int, start_ts: int) -> None:
        self.tx_id = tx_id
        self.start_ts = start_ts
        self.writes: dict[str, object] = {}
        self.closed = False


class MVCCStore:
    def __init__(self) -> None:
        self._next_tx_id = 1
        self._commit_seq = 0
        self._active: dict[int, _Tx] = {}
        self._closed: set[int] = set()
        # key -> list of (commit_ts, value_or_tombstone) sorted ascending by commit_ts
        self._versions: dict[str, list[tuple[int, object]]] = {}

    def _get_tx(self, tx_id: int) -> _Tx:
        tx = self._active.get(tx_id)
        if tx is None or tx.closed:
            raise ValueError(f"transaction {tx_id} is not active")
        return tx

    def begin(self) -> int:
        tx_id = self._next_tx_id
        self._next_tx_id += 1
        self._active[tx_id] = _Tx(tx_id, self._commit_seq)
        return tx_id

    def get(self, tx_id: int, key: str) -> object | None:
        tx = self._get_tx(tx_id)
        local = tx.writes.get(key, _MISSING)
        if local is not _MISSING:
            return None if local is _TOMBSTONE else local
        hist = self._versions.get(key)
        if not hist:
            return None
        for ts, val in reversed(hist):
            if ts <= tx.start_ts:
                return None if val is _TOMBSTONE else val
        return None

    def put(self, tx_id: int, key: str, value: object) -> None:
        tx = self._get_tx(tx_id)
        tx.writes[key] = value

    def delete(self, tx_id: int, key: str) -> None:
        tx = self._get_tx(tx_id)
        tx.writes[key] = _TOMBSTONE

    def commit(self, tx_id: int) -> int:
        tx = self._get_tx(tx_id)
        if not tx.writes:
            tx.closed = True
            self._active.pop(tx_id, None)
            self._closed.add(tx_id)
            return tx.start_ts

        for key in tx.writes:
            hist = self._versions.get(key)
            if hist and hist[-1][0] > tx.start_ts:
                tx.closed = True
                self._active.pop(tx_id, None)
                self._closed.add(tx_id)
                raise ConflictError(f"write-write conflict on key {key!r}")

        self._commit_seq += 1
        cts = self._commit_seq
        for key, val in tx.writes.items():
            self._versions.setdefault(key, []).append((cts, val))
        tx.closed = True
        self._active.pop(tx_id, None)
        self._closed.add(tx_id)
        return cts

    def abort(self, tx_id: int) -> None:
        tx = self._get_tx(tx_id)
        tx.writes.clear()
        tx.closed = True
        self._active.pop(tx_id, None)
        self._closed.add(tx_id)

    def gc(self) -> int:
        wm = min((t.start_ts for t in self._active.values()), default=self._commit_seq)
        removed = 0
        empty_keys: list[str] = []
        for key, hist in self._versions.items():
            # Keep the latest version <= wm (if any) and everything > wm
            keep_idx = -1
            for i, (ts, _) in enumerate(hist):
                if ts <= wm:
                    keep_idx = i
                else:
                    break
            if keep_idx == -1:
                continue
            # All entries strictly before keep_idx are completely unreachable
            new_hist = hist[keep_idx:]
            removed += keep_idx
            # If watermark == commit_seq (no older active snapshots) and latest is tombstone and nothing > wm
            if wm == self._commit_seq and len(new_hist) == 1 and new_hist[0][1] is _TOMBSTONE:
                removed += 1
                empty_keys.append(key)
            else:
                self._versions[key] = new_hist
        for k in empty_keys:
            del self._versions[k]
        return removed
"""

BROKEN_BASELINE = """class ConflictError(Exception):
    pass

class MVCCStore:
    def __init__(self):
        self.seq = 0
        self.tx = 0
        self.data = {}
        self.active = {}

    def begin(self):
        self.tx += 1
        self.active[self.tx] = {}
        return self.tx

    def get(self, tx_id, key):
        w = self.active[tx_id]
        return w.get(key, self.data.get(key))

    def put(self, tx_id, key, value):
        self.active[tx_id][key] = value

    def delete(self, tx_id, key):
        self.active[tx_id][key] = None

    def commit(self, tx_id):
        # BUG: no snapshot isolation or conflict detection
        self.seq += 1
        self.data.update(self.active.pop(tx_id))
        return self.seq

    def abort(self, tx_id):
        self.active.pop(tx_id)

    def gc(self):
        return 0
"""

HIDDEN_TESTS = r"""
import random
import unittest
from candidate import ConflictError, MVCCStore


class OracleStore:
    def __init__(self):
        self.next_id = 1
        self.seq = 0
        self.active = {}  # tx -> (start_ts, writes)
        self.versions = {}  # key -> [(ts, val_or_tombstone)]
        self.TOMB = object()

    def begin(self):
        tid = self.next_id
        self.next_id += 1
        self.active[tid] = (self.seq, {})
        return tid

    def get(self, tid, key):
        st, w = self.active[tid]
        if key in w:
            v = w[key]
            return None if v is self.TOMB else v
        for ts, v in reversed(self.versions.get(key, [])):
            if ts <= st:
                return None if v is self.TOMB else v
        return None

    def put(self, tid, key, val):
        self.active[tid][1][key] = val

    def delete(self, tid, key):
        self.active[tid][1][key] = self.TOMB

    def commit(self, tid):
        st, w = self.active[tid]
        if not w:
            del self.active[tid]
            return st
        for k in w:
            h = self.versions.get(k, [])
            if h and h[-1][0] > st:
                del self.active[tid]
                raise ConflictError()
        self.seq += 1
        for k, v in w.items():
            self.versions.setdefault(k, []).append((self.seq, v))
        del self.active[tid]
        return self.seq

    def abort(self, tid):
        del self.active[tid]


class TestMVCC(unittest.TestCase):
    def test_snapshot_isolation_and_ryow(self):
        s = MVCCStore()
        t1 = s.begin()
        s.put(t1, "a", 1)
        s.put(t1, "b", 2)
        self.assertEqual(s.get(t1, "a"), 1)
        s.commit(t1)

        t2 = s.begin()
        t3 = s.begin()
        s.put(t3, "a", 99)
        s.delete(t3, "b")
        s.put(t3, "c", 3)
        s.commit(t3)

        # t2 must still see old snapshot
        self.assertEqual(s.get(t2, "a"), 1)
        self.assertEqual(s.get(t2, "b"), 2)
        self.assertIsNone(s.get(t2, "c"))
        # Read-your-own-writes + local delete then re-put
        s.delete(t2, "b")
        self.assertIsNone(s.get(t2, "b"))
        s.put(t2, "b", 200)
        self.assertEqual(s.get(t2, "b"), 200)
        # Writing non-conflicting key commits cleanly; conflicting key 'b' raises ConflictError
        s.put(t2, "d", 4)
        with self.assertRaises(ConflictError):
            s.commit(t2)
        # Disjoint tx still commits cleanly
        t2_ok = s.begin()
        s.put(t2_ok, "d", 4)
        s.commit(t2_ok)
        t_chk = s.begin()
        self.assertEqual(s.get(t_chk, "d"), 4)
        self.assertEqual(s.get(t_chk, "a"), 99)
        self.assertIsNone(s.get(t_chk, "b"))
        s.abort(t_chk)

    def test_first_committer_wins_conflicts(self):
        s = MVCCStore()
        t0 = s.begin()
        s.put(t0, "x", "v0")
        s.put(t0, "y", "v0")
        s.commit(t0)

        # Concurrent put vs put
        t1 = s.begin()
        t2 = s.begin()
        s.put(t1, "x", "v1")
        s.put(t2, "x", "v2")
        s.commit(t1)
        with self.assertRaises(ConflictError):
            s.commit(t2)

        # Failed commit must leave store clean and close t2
        t3 = s.begin()
        self.assertEqual(s.get(t3, "x"), "v1")
        with self.assertRaises((ValueError, KeyError)):
            s.get(t2, "x")
        s.abort(t3)

        # Concurrent put vs delete and delete vs put
        t4 = s.begin()
        t5 = s.begin()
        s.delete(t4, "y")
        s.put(t5, "y", "v5")
        s.commit(t4)
        with self.assertRaises(ConflictError):
            s.commit(t5)

        t6 = s.begin()
        t7 = s.begin()
        s.put(t6, "z", 10)
        s.delete(t7, "z")
        s.commit(t6)
        with self.assertRaises(ConflictError):
            s.commit(t7)

    def test_read_only_tx_does_not_conflict(self):
        s = MVCCStore()
        t1 = s.begin()
        t2 = s.begin()
        s.put(t2, "k", 1)
        s.commit(t2)
        self.assertIsNone(s.get(t1, "k"))
        s.commit(t1)

    def test_invalid_tx_lifecycle(self):
        s = MVCCStore()
        with self.assertRaises((ValueError, KeyError)):
            s.get(999, "a")
        t = s.begin()
        s.put(t, "k", 1)
        s.abort(t)
        for fn in (lambda: s.get(t, "k"), lambda: s.put(t, "k", 2), lambda: s.delete(t, "k"), lambda: s.commit(t), lambda: s.abort(t)):
            with self.assertRaises((ValueError, KeyError)):
                fn()
        t2 = s.begin()
        s.commit(t2)
        with self.assertRaises((ValueError, KeyError)):
            s.commit(t2)

    def test_gc_safety_and_reclamation(self):
        s = MVCCStore()
        for i in range(1, 6):
            t = s.begin()
            s.put(t, "k", f"v{i}")
            s.commit(t)
        snap = s.begin()
        self.assertEqual(s.get(snap, "k"), "v5")
        for i in range(6, 10):
            t = s.begin()
            s.put(t, "k", f"v{i}")
            s.commit(t)
        reclaimed1 = s.gc()
        # Snap must still read v5, NOT v9, and versions 1..4 (< v5) should have been reclaimed
        self.assertEqual(s.get(snap, "k"), "v5")
        self.assertGreaterEqual(reclaimed1, 4)

        s.abort(snap)
        # Tombstone cleanup when no older snapshots remain
        td = s.begin()
        s.delete(td, "k")
        s.commit(td)
        reclaimed2 = s.gc()
        self.assertGreaterEqual(reclaimed2, 4)
        tf = s.begin()
        self.assertIsNone(s.get(tf, "k"))
        s.commit(tf)

    def test_randomized_schedules_oracle_300(self):
        rng = random.Random(20261218)
        keys = ["k0", "k1", "k2", "k3", "k4"]
        for sched in range(300):
            c = MVCCStore()
            o = OracleStore()
            c_txs = []
            o_txs = []
            for step in range(25):
                act = rng.random()
                if act < 0.25 or not c_txs:
                    c_txs.append(c.begin())
                    o_txs.append(o.begin())
                elif act < 0.50:
                    idx = rng.randrange(len(c_txs))
                    k = rng.choice(keys)
                    self.assertEqual(c.get(c_txs[idx], k), o.get(o_txs[idx], k), f"sched {sched} step {step}")
                elif act < 0.72:
                    idx = rng.randrange(len(c_txs))
                    k = rng.choice(keys)
                    v = rng.randint(1, 50)
                    c.put(c_txs[idx], k, v)
                    o.put(o_txs[idx], k, v)
                elif act < 0.82:
                    idx = rng.randrange(len(c_txs))
                    k = rng.choice(keys)
                    c.delete(c_txs[idx], k)
                    o.delete(o_txs[idx], k)
                elif act < 0.94:
                    idx = rng.randrange(len(c_txs))
                    ct = c_txs.pop(idx)
                    ot = o_txs.pop(idx)
                    o_err = False
                    try:
                        o.commit(ot)
                    except ConflictError:
                        o_err = True
                    if o_err:
                        with self.assertRaises(ConflictError, msg=f"sched {sched} step {step}"):
                            c.commit(ct)
                    else:
                        c.commit(ct)
                else:
                    idx = rng.randrange(len(c_txs))
                    c.abort(c_txs.pop(idx))
                    o.abort(o_txs.pop(idx))
                if step % 9 == 0:
                    c.gc()
            for ct, ot in zip(c_txs, o_txs):
                for k in keys:
                    self.assertEqual(c.get(ct, k), o.get(ot, k))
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
    "id": "c1_mvcc_kv",
    "track": "C",
    "title": "MVCC Snapshot-Isolation KV Store",
    "language": "python",
    "prompt": PROMPT,
    "reference": f"```python\n{REFERENCE}\n```",
    "broken_baseline": f"```python\n{BROKEN_BASELINE}\n```",
    "grade": grade,
}
