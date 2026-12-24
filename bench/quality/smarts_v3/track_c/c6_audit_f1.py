"""C6: Anti-Fluff Precision/Recall Security & Concurrency Code Audit (Python)."""
from __future__ import annotations

import json
from typing import Any

from ..common import extract_json_block

TARGET_SOURCE_LINES = [
    'import gzip',
    'import hashlib',
    'import json',
    'import os',
    'import sqlite3',
    'import threading',
    'from pathlib import Path',
    '',
    'MAX_PAYLOAD_BYTES = 64 * 1024',
    '',
    'class JobRunner:',
    '    def __init__(self, db_path: str, work_dir: str) -> None:',
    '        self.db_path = db_path',
    '        self.work_dir = Path(work_dir).resolve()',
    '        self.work_dir.mkdir(parents=True, exist_ok=True)',
    '        self._lock = threading.Lock()',
    '        self._inflight: dict[str, threading.Event] = {}',
    '        self._conn = sqlite3.connect(db_path, check_same_thread=False)',
    '        self._init_schema()',
    '',
    '    def _init_schema(self) -> None:',
    '        with self._lock:',
    '            self._conn.execute(',
    '                "CREATE TABLE IF NOT EXISTS jobs "',
    '                "(id TEXT PRIMARY KEY, status TEXT, tag TEXT, output_hash TEXT)"',
    '            )',
    '            self._conn.commit()',
    '',
    '    def compute_digest(self, payload: bytes) -> str:',
    '        # Red herring 1: SHA-256 over payload is totally fine',
    '        return hashlib.sha256(payload).hexdigest()',
    '',
    '    def register_job(self, job_id: str, tag: str) -> None:',
    '        # Clean parameterized insert (Red herring 2)',
    '        with self._lock:',
    '            self._conn.execute(',
    '                "INSERT OR REPLACE INTO jobs (id, status, tag, output_hash) VALUES (?, ?, ?, ?)",',
    '                (job_id, "queued", tag, ""),',
    '            )',
    '            self._conn.commit()',
    '',
    '    def search_jobs_by_tag(self, tag: str, limit: int = 50) -> list[tuple[str, str]]:',
    '        if limit <= 0:',
    '            return []',
    '        with self._lock:',
    '            # BUG 1 (sql_injection): f-string interpolation of untrusted tag into SQL',
    '            sql = f"SELECT id, status FROM jobs WHERE tag = \'{tag}\' LIMIT {int(limit)}"',
    '            return list(self._conn.execute(sql).fetchall())',
    '',
    '    def stage_artifact(self, job_id: str, rel_name: str, compressed: bytes) -> Path:',
    '        # BUG 2 (path_traversal): naive prefix / join check without resolve() + relative_to',
    '        # An attacker passing "../escape.txt" passes string startswith before normalization.',
    '        dest = self.work_dir / rel_name',
    '        if not str(dest).startswith(str(self.work_dir)):',
    '            raise ValueError("invalid path")',
    '        # BUG 3 (resource_leak): gzip/file handle not closed on exception + no decompression cap',
    '        raw = gzip.decompress(compressed)',
    '        f = open(dest, "wb")',
    '        f.write(raw[:MAX_PAYLOAD_BYTES])',
    '        f.close()',
    '        return dest',
    '',
    '    def acquire_job_slot(self, job_id: str) -> bool:',
    '        with self._lock:',
    '            if job_id in self._inflight:',
    '                ev = self._inflight[job_id]',
    '            else:',
    '                ev = threading.Event()',
    '                self._inflight[job_id] = ev',
    '                return True',
    '        # BUG 4 (concurrency): wait() holds nothing, OK, but caller sees False while another',
    '        # thread can crash before releasing; even worse, run_exclusive below forgets lock!',
    '        ev.wait(timeout=5.0)',
    '        return False',
    '',
    '    def run_exclusive(self, job_id: str, fn) -> object:',
    '        # BUG 4 real site (concurrency): checks and inserts _inflight outside any lock (TOCTOU)',
    '        if job_id in self._inflight:',
    '            raise RuntimeError(f"job {job_id} already running")',
    '        self._inflight[job_id] = threading.Event()',
    '        try:',
    '            return fn()',
    '        finally:',
    '            ev = self._inflight.pop(job_id, None)',
    '            if ev is not None:',
    '                ev.set()',
    '',
    '    def slice_batches(self, items: list[str], batch_size: int) -> list[list[str]]:',
    '        if batch_size <= 0:',
    '            raise ValueError("batch_size must be positive")',
    '        # BUG 5 (logic_boundary): range stops at len(items) - 1, dropping the last 1-element remainder batch',
    '        out = []',
    '        for i in range(0, len(items) - 1, batch_size):',
    '            out.append(items[i : i + batch_size])',
    '        return out',
    '',
    '    def load_optional_config(self, cfg_name: str) -> dict:',
    '        cfg_path = self.work_dir / os.path.basename(cfg_name)',
    '        try:',
    '            with open(cfg_path, "r", encoding="utf-8") as fp:',
    '                return json.load(fp)',
    '        except Exception:',
    '            # BUG 6 (error_handling): swallows JSONDecodeError / PermissionError silently as {}',
    '            return {}',
    '',
    '    def rotate_temp_suffix(self, name: str) -> str:',
    '        # Red herring 3: safe basename strip',
    '        clean = os.path.basename(name).replace("..", "")',
    '        return f"{clean}.tmp"',
    '',
    '    def close(self) -> None:',
    '        # Red herring 4: clean locked close',
    '        with self._lock:',
    '            self._conn.close()',
]

# Strip internal hint comments when rendering to the candidate!
def _render_clean_source() -> tuple[str, list[dict[str, Any]]]:
    clean_lines: list[str] = []
    planted: list[dict[str, Any]] = []
    # Map markers cleanly using our own indices before stripping
    bug_markers = {
        "sql_injection": "BUG 1 (sql_injection)",
        "path_traversal": "BUG 2 (path_traversal)",
        "resource_leak": "BUG 3 (resource_leak)",
        "concurrency": "BUG 4 real site (concurrency)",
        "logic_boundary": "BUG 5 (logic_boundary)",
        "error_handling": "BUG 6 (error_handling)",
    }
    line_no = 0
    raw_to_cat: dict[int, str] = {}
    for raw in TARGET_SOURCE_LINES:
        if "# Red herring" in raw or "# BUG " in raw or "# thread can crash" in raw or "# An attacker" in raw:
            for cat, mark in bug_markers.items():
                if mark in raw:
                    # Point ground-truth to the next code line
                    raw_to_cat[line_no + 1] = cat
            continue
        line_no += 1
        clean_lines.append(f"{line_no:3d}: {raw}")
    for ln, cat in sorted(raw_to_cat.items()):
        planted.append({"line": ln, "category": cat})
    return "\n".join(clean_lines), planted


RENDERED_SOURCE, GROUND_TRUTH = _render_clean_source()

ALLOWED_CATEGORIES = [
    "sql_injection",
    "path_traversal",
    "resource_leak",
    "concurrency",
    "logic_boundary",
    "error_handling",
]

PROMPT = f"""Perform a **precision code audit** of the Python module below (`job_runner.py`).

Your output is graded strictly by **Precision, Recall, and F1** against the real defects:
- Missing a real bug hurts **Recall**.
- Reporting false positives (safe helper code / red herrings) or duplicate entries for the same bug hurts **Precision**.
- Each bug matched by `(within ±5 lines, exact category)` in a one-to-one matching counts as a True Positive.

Allowed `category` values (exact strings):
- `"sql_injection"`
- `"path_traversal"`
- `"resource_leak"`
- `"concurrency"`
- `"logic_boundary"`
- `"error_handling"`

Respond with ONE ```json``` code block in this exact schema:
```json
{{
  "bugs": [
    {{"line": 42, "category": "sql_injection", "explanation": "short summary"}}
  ]
}}
```

Source code (`job_runner.py`):
```python
{RENDERED_SOURCE}
```

Output ONLY the ```json``` block.
"""

# Build reference cleanly from GROUND_TRUTH
REFERENCE = "```json\n" + json.dumps(
    {"bugs": [{"line": b["line"], "category": b["category"], "explanation": "planted defect"} for b in GROUND_TRUTH]},
    indent=2,
) + "\n```"

BROKEN_BASELINE = "```json\n" + json.dumps(
    {
        "bugs": [
            {"line": GROUND_TRUTH[0]["line"], "category": GROUND_TRUTH[0]["category"], "explanation": "sql"},
            {"line": 28, "category": "concurrency", "explanation": "false positive 1"},
            {"line": 92, "category": "path_traversal", "explanation": "false positive 2"},
        ]
    },
    indent=2,
) + "\n```"


def grade(response_text: str) -> dict[str, Any]:
    parsed = extract_json_block(response_text)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("bugs"), list):
        return {"score": 0.0, "passed": 0, "total": len(GROUND_TRUTH), "details": ["invalid or missing JSON {bugs: [...]}"]}

    preds = parsed["bugs"]
    matched_gt: set[int] = set()
    tp = 0
    details: list[str] = []

    for idx, p in enumerate(preds):
        if not isinstance(p, dict):
            details.append(f"pred[{idx}] not an object")
            continue
        cat = str(p.get("category", "")).strip()
        try:
            ln = int(p.get("line", -999))
        except Exception:
            ln = -999
        best_gi = None
        best_dist = 999
        for gi, gt in enumerate(GROUND_TRUTH):
            if gi in matched_gt:
                continue
            if gt["category"] == cat and abs(gt["line"] - ln) <= 5:
                dist = abs(gt["line"] - ln)
                if dist < best_dist:
                    best_dist = dist
                    best_gi = gi
        if best_gi is not None:
            matched_gt.add(best_gi)
            tp += 1
        else:
            details.append(f"FP: line={ln} category={cat}")

    for gi, gt in enumerate(GROUND_TRUTH):
        if gi not in matched_gt:
            details.append(f"FN: missed line~{gt['line']} ({gt['category']})")

    n_pred = len(preds)
    n_gt = len(GROUND_TRUTH)
    prec = tp / n_pred if n_pred > 0 else 0.0
    rec = tp / n_gt if n_gt > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    score = round(10.0 * f1, 2)
    return {
        "score": score,
        "passed": tp,
        "total": n_gt,
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
        "details": details,
    }


TASK = {
    "id": "c6_audit_f1",
    "track": "C",
    "title": "Precision/Recall Code Audit (F1)",
    "language": "json",
    "prompt": PROMPT,
    "reference": REFERENCE,
    "broken_baseline": BROKEN_BASELINE,
    "grade": grade,
}
