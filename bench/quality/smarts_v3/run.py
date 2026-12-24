#!/usr/bin/env python3
"""Smarts v3 benchmark runner (Tracks A: agentic loop, B: deep context 32K-128K, C: compiled/fuzzed single-shot).

Example:
  python3 run.py qwen4-35b-a3b --endpoint http://127.0.0.1:18080/v1 --tracks a,b,c --samples 1
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from bench.quality.smarts_v3.common import chat_completion
from bench.quality.smarts_v3.track_a.harness import run_agent_task
from bench.quality.smarts_v3.track_a.tasks import TRACK_A_TASKS
from bench.quality.smarts_v3.track_b.runner import run_task as run_b_task
from bench.quality.smarts_v3.track_b.scenarios import SCENARIOS as TRACK_B_TASKS
from bench.quality.smarts_v3.track_c.tasks import TRACK_C_TASKS


def all_tasks_catalog() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for t in TRACK_C_TASKS:
        items.append({"track": "C", "id": t["id"], "task": t})
    for t in TRACK_B_TASKS:
        items.append({"track": "B", "id": t["id"], "task": t})
    for t in TRACK_A_TASKS:
        items.append({"track": "A", "id": t["id"], "task": t})
    return items


def run_c_task(
    task: dict[str, Any],
    *,
    endpoint: str,
    model: str,
    max_tokens: int,
    effort: str | None,
    thinking_budget: int | None,
    seed: int | None,
    api_key: str | None,
) -> dict[str, Any]:
    resp = chat_completion(
        endpoint,
        model,
        [{"role": "user", "content": task["prompt"]}],
        max_tokens=max_tokens,
        effort=effort,
        thinking_budget=thinking_budget,
        seed=seed,
        api_key=api_key,
        timeout=900.0,
    )
    return {
        "track": "C",
        "id": task["id"],
        "content": resp.get("content", ""),
        "reasoning": resp.get("reasoning", ""),
        "finish": resp.get("finish"),
        "usage": resp.get("usage") or {},
        "timings": resp.get("timings") or {},
        "wall_s": resp.get("wall_s", 0.0),
        **({"error": resp["error"]} if "error" in resp else {}),
    }


def _save_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Smarts v3 (Tracks A, B, C)")
    ap.add_argument("model", help="Served model ID")
    ap.add_argument("--endpoint", default="http://127.0.0.1:18080/v1")
    ap.add_argument("--label", help="Output model label (defaults to MODEL)")
    ap.add_argument("--tracks", default="a,b,c", help="Comma-separated tracks from {a,b,c} (default a,b,c)")
    ap.add_argument("--only", default="", help="Comma-separated task IDs to run")
    ap.add_argument("--samples", type=int, default=1, help="Number of samples per task (default 1)")
    ap.add_argument("--max-turns", type=int, default=15, help="Max turns for Track A agent loop (default 15)")
    ap.add_argument("--max-tokens", type=int, default=32768, help="Per-response max_tokens cap (default 32768)")
    ap.add_argument("--effort", help="Optional reasoning_effort override")
    ap.add_argument("--thinking-budget", type=int, help="Optional thinking_token_budget override")
    ap.add_argument("--base-seed", type=int, default=100, help="Base seed offset (seed = base_seed + sample*100 + idx)")
    ap.add_argument("--concurrency", "-j", type=int, default=1, help="Max concurrent tasks to run in parallel (default 1)")
    ap.add_argument("--api-key", default=os.environ.get("SMARTS_API_KEY"))
    ap.add_argument("--out", help="Output directory (default results/quality/smarts_v3/<date>)")
    args = ap.parse_args()

    tracks = {x.strip().upper() for x in args.tracks.split(",") if x.strip()}
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    label = args.label or args.model
    out_dir = Path(
        args.out or (REPO / "results" / "quality" / "smarts_v3" / datetime.date.today().isoformat())
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = [
        item
        for item in all_tasks_catalog()
        if item["track"] in tracks and (not only or item["id"] in only)
    ]
    if not selected:
        sys.exit("No tasks matched --tracks / --only filters")

    workers = max(1, args.concurrency)
    print(
        f"Smarts v3: model={args.model} label={label} tasks={len(selected)} "
        f"samples={args.samples} concurrency={workers} out={out_dir}"
    )
    for s in range(1, args.samples + 1):
        out_path = out_dir / f"{label}.s{s}.json"
        if out_path.exists():
            data = json.loads(out_path.read_text(encoding="utf-8"))
        else:
            data = {
                "_meta": {
                    "suite": "smarts_v3",
                    "model": args.model,
                    "label": label,
                    "sample": s,
                    "concurrency": workers,
                    "effort": args.effort,
                    "thinking_budget": args.thinking_budget,
                    "max_turns": args.max_turns,
                    "max_tokens": args.max_tokens,
                },
                "results": {},
            }

        data.setdefault("_meta", {})["concurrency"] = workers
        results = data.setdefault("results", {})
        pending: list[tuple[int, dict[str, Any]]] = []
        for idx, item in enumerate(selected):
            tid = item["id"]
            if tid in results and "error" not in results[tid]:
                print(f"[s{s}] {tid:26s} (skipped cached)", flush=True)
            else:
                pending.append((idx, item))

        lock = threading.Lock()
        t_sample = time.monotonic()

        def _run_one(pair: tuple[int, dict[str, Any]]) -> None:
            idx, item = pair
            tid = item["id"]
            trk = item["track"]
            seed = args.base_seed + s * 100 + idx
            task = item["task"]
            if trk == "C":
                rec = run_c_task(
                    task,
                    endpoint=args.endpoint,
                    model=args.model,
                    max_tokens=args.max_tokens,
                    effort=args.effort,
                    thinking_budget=args.thinking_budget,
                    seed=seed,
                    api_key=args.api_key,
                )
            elif trk == "B":
                rec = run_b_task(
                    task,
                    endpoint=args.endpoint,
                    model=args.model,
                    max_tokens=args.max_tokens,
                    effort=args.effort,
                    thinking_budget=args.thinking_budget,
                    seed=seed,
                    api_key=args.api_key,
                )
            else:
                rec = run_agent_task(
                    task,
                    endpoint=args.endpoint,
                    model=args.model,
                    max_turns=args.max_turns,
                    turn_max_tokens=min(16384, args.max_tokens),
                    effort=args.effort,
                    thinking_budget=args.thinking_budget,
                    seed=seed,
                    api_key=args.api_key,
                )

            u = rec.get("usage") or {}
            extra = f" turns={rec['turns']} errs={rec.get('tool_errors', 0)}" if trk == "A" else ""
            err_s = f" ERROR={rec['error'][:80]}" if "error" in rec else ""
            with lock:
                results[tid] = rec
                data["_meta"]["parallel_wall_s"] = round(time.monotonic() - t_sample, 2)
                _save_json(out_path, data)
                print(
                    f"[s{s}] {tid:26s} tok={u.get('completion_tokens', 0):5d} wall={rec.get('wall_s', 0):6.1f}s{extra}{err_s}",
                    flush=True,
                )

        if workers == 1:
            for pair in pending:
                _run_one(pair)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_run_one, pair) for pair in pending]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()

        parallel_wall = round(time.monotonic() - t_sample, 2)
        with lock:
            data["_meta"]["parallel_wall_s"] = parallel_wall
            _save_json(out_path, data)
        print(f"[s{s}] sample complete in {parallel_wall:.1f}s parallel wall ({parallel_wall/60:.1f} min)", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
