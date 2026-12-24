#!/usr/bin/env python3
"""Deterministic offline grader for Smarts v3 (Tracks A, B, C).

Usage:
  python3 grade.py RESULTS_DIR [LABEL ...]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from bench.quality.smarts_v3.track_a.harness import grade_agent_task
from bench.quality.smarts_v3.track_a.tasks import TRACK_A_TASKS
from bench.quality.smarts_v3.track_b.runner import grade_task as grade_b_task
from bench.quality.smarts_v3.track_b.scenarios import SCENARIOS as TRACK_B_TASKS
from bench.quality.smarts_v3.track_c.tasks import TRACK_C_TASKS

TRACK_C_BY_ID = {t["id"]: t for t in TRACK_C_TASKS}
TRACK_B_BY_ID = {t["id"]: t for t in TRACK_B_TASKS}
TRACK_A_BY_ID = {t["id"]: t for t in TRACK_A_TASKS}

ALL_ORDER = (
    [("C", t["id"], t["title"]) for t in TRACK_C_TASKS]
    + [("B", t["id"], t["title"]) for t in TRACK_B_TASKS]
    + [("A", t["id"], t["title"]) for t in TRACK_A_TASKS]
)
PASS_THRESHOLD = 9.0


def grade_one_record(task_id: str, rec: dict[str, Any]) -> dict[str, Any]:
    if task_id in TRACK_C_BY_ID:
        if "error" in rec and not rec.get("content"):
            return {"score": 0.0, "passed": 0, "total": 1, "details": [rec["error"]]}
        return TRACK_C_BY_ID[task_id]["grade"](rec.get("content", ""))
    if task_id in TRACK_B_BY_ID:
        return grade_b_task(task_id, rec)
    if task_id in TRACK_A_BY_ID:
        return grade_agent_task(TRACK_A_BY_ID[task_id], rec)
    return {"score": 0.0, "passed": 0, "total": 1, "details": [f"unknown task {task_id}"]}


def discover_sample_files(results_dir: Path, labels_filter: set[str]) -> dict[str, list[tuple[int, Path]]]:
    by_label: dict[str, list[tuple[int, Path]]] = {}
    for p in sorted(results_dir.glob("*.s*.json")):
        m = re.match(r"^(.*)\.s(\d+)\.json$", p.name)
        if not m:
            continue
        lbl, samp = m.group(1), int(m.group(2))
        if labels_filter and lbl not in labels_filter:
            continue
        by_label.setdefault(lbl, []).append((samp, p))
    for lbl in by_label:
        by_label[lbl].sort(key=lambda x: x[0])
    return by_label


def summarize_label(label: str, sample_files: list[tuple[int, Path]]) -> dict[str, Any]:
    sample_reports: list[dict[str, Any]] = []
    per_task_scores: dict[str, list[float]] = {tid: [] for _, tid, _ in ALL_ORDER}

    for samp_num, fp in sample_files:
        raw = json.loads(fp.read_text(encoding="utf-8"))
        res_map = raw.get("results") or {}
        graded_tasks: dict[str, Any] = {}
        subtotals = {"A": 0.0, "B": 0.0, "C": 0.0}
        tot_tokens = 0
        tot_wall = 0.0
        tool_calls = 0
        tool_errors = 0

        for trk, tid, _ in ALL_ORDER:
            if tid not in res_map:
                continue
            rec = res_map[tid]
            g = grade_one_record(tid, rec)
            u = rec.get("usage") or {}
            comp_tok = int(u.get("completion_tokens") or 0)
            wall = float(rec.get("wall_s") or 0.0)
            tot_tokens += comp_tok
            tot_wall += wall
            if trk == "A":
                tool_calls += int(rec.get("tool_calls") or 0)
                tool_errors += int(rec.get("tool_errors") or 0)
            subtotals[trk] = round(subtotals[trk] + g["score"], 2)
            per_task_scores[tid].append(g["score"])
            graded_tasks[tid] = {
                "track": trk,
                "score": g["score"],
                "passed": g["passed"],
                "total": g["total"],
                "completion_tokens": comp_tok,
                "wall_s": round(wall, 1),
                "details": g.get("details", []),
                **{k: g[k] for k in ("precision", "recall", "f1", "mode", "turns", "public_passed") if k in g},
            }

        total_score = round(subtotals["A"] + subtotals["B"] + subtotals["C"], 2)
        sample_reports.append({
            "sample": samp_num,
            "file": fp.name,
            "meta": raw.get("_meta") or {},
            "subtotals": subtotals,
            "total": total_score,
            "completion_tokens": tot_tokens,
            "wall_s": round(tot_wall, 1),
            "tool_calls": tool_calls,
            "tool_errors": tool_errors,
            "tasks": graded_tasks,
        })

    # Compute avg@K, pass@K, pass^K across observed tasks
    evaluated_tids = [tid for _, tid, _ in ALL_ORDER if per_task_scores[tid]]
    n_eval = max(1, len(evaluated_tids))
    avg_total = round(sum(s["total"] for s in sample_reports) / len(sample_reports), 2)
    avg_sub = {
        trk: round(sum(s["subtotals"][trk] for s in sample_reports) / len(sample_reports), 2)
        for trk in ("A", "B", "C")
    }
    pass_at_k = sum(1 for tid in evaluated_tids if any(sc >= PASS_THRESHOLD for sc in per_task_scores[tid]))
    pass_pow_k = sum(1 for tid in evaluated_tids if all(sc >= PASS_THRESHOLD for sc in per_task_scores[tid]))
    avg_tokens = round(sum(s["completion_tokens"] for s in sample_reports) / len(sample_reports))
    avg_wall_s = round(sum(s["wall_s"] for s in sample_reports) / len(sample_reports), 1)

    return {
        "label": label,
        "samples_count": len(sample_reports),
        "evaluated_tasks": len(evaluated_tids),
        "avg_total": avg_total,
        "avg_subtotals": avg_sub,
        "pass_at_k": pass_at_k,
        "pass_pow_k": pass_pow_k,
        "pass_at_k_pct": round(100.0 * pass_at_k / n_eval, 1),
        "pass_pow_k_pct": round(100.0 * pass_pow_k / n_eval, 1),
        "avg_tokens": avg_tokens,
        "avg_wall_s": avg_wall_s,
        "per_task_mean": {
            tid: round(sum(per_task_scores[tid]) / len(per_task_scores[tid]), 2)
            for tid in evaluated_tids
        },
        "samples": sample_reports,
    }


def render_markdown(summaries: list[dict[str, Any]]) -> str:
    ranked = sorted(summaries, key=lambda s: (-s["avg_total"], -s["pass_pow_k"], s["avg_tokens"]))
    lines = [
        "# Smarts v3 Benchmark Results (Tracks A + B + C, /150)",
        "",
        "| Model | K | Avg /150 | Track A /60 | Track B /30 | Track C /60 | pass@K | pass^K | Avg Tok | Avg Wall |",
        "|---|--:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in ranked:
        sub = s["avg_subtotals"]
        n = s["evaluated_tasks"]
        lines.append(
            f"| {s['label']} | {s['samples_count']} | **{s['avg_total']:.2f}** | "
            f"{sub['A']:.2f} | {sub['B']:.2f} | {sub['C']:.2f} | "
            f"{s['pass_at_k']}/{n} ({s['pass_at_k_pct']}%) | "
            f"{s['pass_pow_k']}/{n} ({s['pass_pow_k_pct']}%) | "
            f"{s['avg_tokens']:,} | {s['avg_wall_s']/60:.1f} min |"
        )
    lines.append("")
    lines.append("## Per-Task Mean Scores (/10)")
    lines.append("")
    hdr = "| Task | Track | " + " | ".join(s["label"] for s in ranked) + " |"
    sep = "|---|---|" + "|".join("---:" for _ in ranked) + "|"
    lines.extend([hdr, sep])
    for trk, tid, title in ALL_ORDER:
        row = [tid, trk]
        for s in ranked:
            v = s["per_task_mean"].get(tid)
            row.append(f"{v:.2f}" if v is not None else "—")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Grade Smarts v3 runs")
    ap.add_argument("results_dir", help="Directory containing <label>.s<N>.json files")
    ap.add_argument("labels", nargs="*", help="Optional label filter")
    args = ap.parse_args()

    rdir = Path(args.results_dir)
    by_label = discover_sample_files(rdir, set(args.labels))
    if not by_label:
        sys.exit(f"No *.s<N>.json files found in {rdir}")

    summaries = [summarize_label(lbl, files) for lbl, files in by_label.items()]
    grade_json = {"suite": "smarts_v3", "models": summaries}
    (rdir / "grade_v3.json").write_text(json.dumps(grade_json, indent=2), encoding="utf-8")
    md_text = render_markdown(summaries)
    (rdir / "scores_v3.md").write_text(md_text, encoding="utf-8")
    print(md_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
