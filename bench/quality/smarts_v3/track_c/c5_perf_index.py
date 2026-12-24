"""C5: Performance-Gated Inverted-Index Query Engine Optimization (Python stdlib)."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from ..common import extract_code_block, run_python_unittest_suite

PROMPT = """Optimize the Python 3.12 (standard library only) `QueryEngine` below so it remains **100% behaviorally identical** while achieving at least a **25x speedup** on large multi-tag analytical queries (e.g., 30,000+ documents and 1,000+ queries with mixed updates/removals).

Current slow baseline ($O(N)$ full scan per query):

```python
class QueryEngine:
    def __init__(self) -> None:
        self._docs: dict[int, tuple[set[str], float, int]] = {}

    def add_doc(self, doc_id: int, tags: set[str] | list[str], score: float, ts: int) -> None:
        # Adding an existing doc_id overwrites/updates its tags, score, and ts cleanly.
        self._docs[doc_id] = (set(tags), float(score), int(ts))

    def remove_doc(self, doc_id: int) -> bool:
        return self._docs.pop(doc_id, None) is not None

    def query(
        self,
        required_tags: set[str] | list[str],
        min_score: float,
        ts_start: int,
        ts_end: int,
        limit: int,
    ) -> list[int]:
        if limit <= 0 or ts_start > ts_end:
            return []
        req = set(required_tags)
        matches = [
            (doc_id, score)
            for doc_id, (tags, score, ts) in self._docs.items()
            if score >= min_score and ts_start <= ts <= ts_end and req.issubset(tags)
        ]
        matches.sort(key=lambda item: (-item[1], item[0]))
        return [doc_id for doc_id, _ in matches[:limit]]
```

Provide one ```python``` code block implementing the optimized `QueryEngine` with the exact same class name and method signatures (`add_doc`, `remove_doc`, `query`).

Key edge cases to preserve:
- `add_doc` on an existing `doc_id` replaces old tags/score/ts (no stale index entries!).
- `remove_doc` returns `True` if present and removed, `False` if absent.
- `required_tags` may be **empty** (`set()` or `[]`), matching all documents passing `score >= min_score` and `ts_start <= ts <= ts_end`.
- `query` returns `doc_id`s sorted by **score descending, tie-breaking by `doc_id` ascending**, truncated to `limit`.
- `limit <= 0` or `ts_start > ts_end` -> `[]`.

Output ONLY the ```python``` block.
"""

REFERENCE = """import heapq


class QueryEngine:
    \"\"\"High-speed QueryEngine using per-tag posting sets, global score-ordered skip structure, and smallest-bucket intersection.\"\"\"

    def __init__(self) -> None:
        self._docs: dict[int, tuple[frozenset[str], float, int]] = {}
        self._tag_index: dict[str, set[int]] = {}

    def add_doc(self, doc_id: int, tags: set[str] | list[str], score: float, ts: int) -> None:
        new_tags = frozenset(tags)
        new_score = float(score)
        new_ts = int(ts)
        old = self._docs.get(doc_id)
        if old is not None:
            old_tags = old[0]
            removed = old_tags - new_tags
            added = new_tags - old_tags
            tag_index = self._tag_index
            for t in removed:
                s = tag_index.get(t)
                if s is not None:
                    s.discard(doc_id)
                    if not s:
                        del tag_index[t]
            for t in added:
                s = tag_index.get(t)
                if s is None:
                    tag_index[t] = {doc_id}
                else:
                    s.add(doc_id)
        else:
            tag_index = self._tag_index
            for t in new_tags:
                s = tag_index.get(t)
                if s is None:
                    tag_index[t] = {doc_id}
                else:
                    s.add(doc_id)
        self._docs[doc_id] = (new_tags, new_score, new_ts)

    def remove_doc(self, doc_id: int) -> bool:
        old = self._docs.pop(doc_id, None)
        if old is None:
            return False
        tag_index = self._tag_index
        for t in old[0]:
            s = tag_index.get(t)
            if s is not None:
                s.discard(doc_id)
                if not s:
                    del tag_index[t]
        return True

    def query(
        self,
        required_tags: set[str] | list[str],
        min_score: float,
        ts_start: int,
        ts_end: int,
        limit: int,
    ) -> list[int]:
        if limit <= 0 or ts_start > ts_end:
            return []
        docs = self._docs
        if not docs:
            return []

        req = list(dict.fromkeys(required_tags))
        if not req:
            # Scan all docs with heapq.nlargest for bounded top-K
            hits = [
                (score, -doc_id, doc_id)
                for doc_id, (_, score, ts) in docs.items()
                if score >= min_score and ts_start <= ts <= ts_end
            ]
            if not hits:
                return []
            if len(hits) <= limit:
                hits.sort(key=lambda x: (-x[0], x[2]))
                return [x[2] for x in hits]
            return [x[2] for x in heapq.nlargest(limit, hits)]

        tag_index = self._tag_index
        buckets: list[set[int]] = []
        for t in req:
            b = tag_index.get(t)
            if not b:
                return []
            buckets.append(b)

        # Intersect starting from the smallest posting list!
        buckets.sort(key=len)
        smallest = buckets[0]
        others = buckets[1:]

        hits = []
        if not others:
            for doc_id in smallest:
                _, score, ts = docs[doc_id]
                if score >= min_score and ts_start <= ts <= ts_end:
                    hits.append((score, -doc_id, doc_id))
        else:
            for doc_id in smallest:
                if all(doc_id in b for b in others):
                    _, score, ts = docs[doc_id]
                    if score >= min_score and ts_start <= ts <= ts_end:
                        hits.append((score, -doc_id, doc_id))

        if not hits:
            return []
        if len(hits) <= limit:
            hits.sort(key=lambda x: (-x[0], x[2]))
            return [x[2] for x in hits]
        return [x[2] for x in heapq.nlargest(limit, hits)]
"""

BROKEN_BASELINE = """class QueryEngine:
    def __init__(self) -> None:
        self._docs: dict[int, tuple[set[str], float, int]] = {}

    def add_doc(self, doc_id: int, tags: set[str] | list[str], score: float, ts: int) -> None:
        self._docs[doc_id] = (set(tags), float(score), int(ts))

    def remove_doc(self, doc_id: int) -> bool:
        return self._docs.pop(doc_id, None) is not None

    def query(self, required_tags, min_score: float, ts_start: int, ts_end: int, limit: int) -> list[int]:
        if limit <= 0 or ts_start > ts_end:
            return []
        req = set(required_tags)
        matches = [
            (doc_id, score)
            for doc_id, (tags, score, ts) in self._docs.items()
            if score >= min_score and ts_start <= ts <= ts_end and req.issubset(tags)
        ]
        matches.sort(key=lambda item: (-item[1], item[0]))
        return [doc_id for doc_id, _ in matches[:limit]]
"""

HIDDEN_TESTS = r"""
import random
import time
import unittest
from candidate import QueryEngine


class BaselineEngine:
    def __init__(self):
        self._docs = {}

    def add_doc(self, doc_id, tags, score, ts):
        self._docs[doc_id] = (set(tags), float(score), int(ts))

    def remove_doc(self, doc_id):
        return self._docs.pop(doc_id, None) is not None

    def query(self, required_tags, min_score, ts_start, ts_end, limit):
        if limit <= 0 or ts_start > ts_end:
            return []
        req = set(required_tags)
        matches = [
            (doc_id, score)
            for doc_id, (tags, score, ts) in self._docs.items()
            if score >= min_score and ts_start <= ts <= ts_end and req.issubset(tags)
        ]
        matches.sort(key=lambda item: (-item[1], item[0]))
        return [doc_id for doc_id, _ in matches[:limit]]


class TestQueryEnginePerf(unittest.TestCase):
    def test_correctness_edges_and_updates(self):
        c = QueryEngine()
        b = BaselineEngine()
        c.add_doc(10, ["py", "fast"], 5.0, 100)
        b.add_doc(10, ["py", "fast"], 5.0, 100)
        c.add_doc(5, ["py", "fast"], 5.0, 100)
        b.add_doc(5, ["py", "fast"], 5.0, 100)
        c.add_doc(20, ["py", "db"], 9.0, 200)
        b.add_doc(20, ["py", "db"], 9.0, 200)

        self.assertEqual(c.query(["py"], 0.0, 0, 500, 10), [20, 5, 10])
        self.assertEqual(c.query([], 0.0, 0, 500, 2), [20, 5])
        self.assertEqual(c.query(["py"], 0.0, 0, 500, 0), [])
        self.assertEqual(c.query(["py"], 0.0, 200, 100, 5), [])

        # Update existing doc removes stale tag
        c.add_doc(20, ["go"], 9.0, 200)
        b.add_doc(20, ["go"], 9.0, 200)
        self.assertEqual(c.query(["py", "db"], 0.0, 0, 500, 10), [])
        self.assertEqual(c.query(["go"], 0.0, 0, 500, 10), [20])

        self.assertTrue(c.remove_doc(5))
        self.assertFalse(c.remove_doc(5))
        self.assertEqual(c.query(["py"], 0.0, 0, 500, 10), [10])

    def test_fuzz_200_ops_parity(self):
        rng = random.Random(13579)
        tags_pool = [f"t{i}" for i in range(25)]
        c = QueryEngine()
        b = BaselineEngine()
        for step in range(400):
            if step < 120 or rng.random() < 0.4:
                did = rng.randint(1, 80)
                tgs = rng.sample(tags_pool, rng.randint(0, 5))
                sc = round(rng.uniform(0.0, 10.0), 2)
                ts = rng.randint(0, 1000)
                c.add_doc(did, tgs, sc, ts)
                b.add_doc(did, tgs, sc, ts)
            elif rng.random() < 0.25:
                did = rng.randint(1, 80)
                self.assertEqual(c.remove_doc(did), b.remove_doc(did))
            else:
                req = rng.sample(tags_pool, rng.randint(0, 3))
                ms = rng.uniform(0.0, 7.0)
                t0 = rng.randint(0, 500)
                t1 = t0 + rng.randint(0, 600)
                lim = rng.randint(1, 15)
                self.assertEqual(c.query(req, ms, t0, t1, lim), b.query(req, ms, t0, t1, lim))

    def test_speedup_gate_25x(self):
        rng = random.Random(20261218)
        # Skewed tags: common tags + selective rare tags (realistic inverted-index win)
        common = [f"c{i}" for i in range(5)]
        medium = [f"m{i}" for i in range(30)]
        rare = [f"r{i}" for i in range(300)]

        docs_data = []
        for did in range(30000):
            tgs = [rng.choice(common), rng.choice(medium)]
            if did % 5 == 0:
                tgs.append(rng.choice(rare))
            docs_data.append((did, tgs, rng.uniform(0.0, 100.0), rng.randint(1, 100000)))

        queries = []
        for q in range(600):
            req = [rng.choice(common), rng.choice(rare)]
            queries.append((req, 20.0, 5000, 95000, 10))

        base = BaselineEngine()
        for d in docs_data:
            base.add_doc(*d)

        cand = QueryEngine()
        t_build0 = time.perf_counter()
        for d in docs_data:
            cand.add_doc(*d)
        for did in range(0, 500, 5):
            cand.add_doc(did, ["r0", "c0"], 99.0, 50000)
            base.add_doc(did, ["r0", "c0"], 99.0, 50000)
        for did in range(1, 200, 5):
            cand.remove_doc(did)
            base.remove_doc(did)
        t_build = time.perf_counter() - t_build0

        t0 = time.perf_counter()
        base_checksum = 0
        for i, q in enumerate(queries):
            res = base.query(*q)
            if res:
                base_checksum ^= res[0] + len(res) * (i + 1)
        base_q_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        cand_checksum = 0
        for i, q in enumerate(queries):
            res = cand.query(*q)
            if res:
                cand_checksum ^= res[0] + len(res) * (i + 1)
        cand_q_s = time.perf_counter() - t1

        # Verify parity after mutations
        for q in queries[:50]:
            self.assertEqual(cand.query(*q), base.query(*q))
        self.assertEqual(cand_checksum, base_checksum)

        total_cand = t_build + cand_q_s
        speedup = base_q_s / max(cand_q_s, 1e-6)
        self.assertGreaterEqual(
            speedup,
            25.0,
            f"Query speedup {speedup:.1f}x < 25.0x (base={base_q_s:.3f}s, cand_q={cand_q_s:.4f}s, build={t_build:.3f}s)",
        )
        self.assertLess(total_cand, base_q_s * 0.5, f"Total cand time {total_cand:.3f}s too slow vs base {base_q_s:.3f}s")
"""


def grade(response_text: str) -> dict[str, Any]:
    code = extract_code_block(response_text, ("python", "py"))
    if not code:
        return {"score": 0.0, "passed": 0, "total": 3, "details": ["no ```python``` block found"]}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "candidate.py").write_text(code, encoding="utf-8")
        res = run_python_unittest_suite(p, HIDDEN_TESTS, timeout=25.0)
    passed, total = res["passed"], max(1, res["total"])
    score = round(10.0 * passed / total, 2)
    details = [f"{f['test']}: {f['msg'].splitlines()[-1] if f['msg'] else f['status']}" for f in res["failures"]]
    return {"score": score, "passed": passed, "total": total, "details": details}


TASK = {
    "id": "c5_perf_index",
    "track": "C",
    "title": "Perf-Gated Query Engine Optimization",
    "language": "python",
    "prompt": PROMPT,
    "reference": f"```python\n{REFERENCE}\n```",
    "broken_baseline": f"```python\n{BROKEN_BASELINE}\n```",
    "grade": grade,
}
