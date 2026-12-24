#!/usr/bin/env python3
"""Generate a self-contained HTML comparison dashboard for Smarts v3 (Tracks A, B, C).

Usage:
  python3 compare_html.py RESULTS_DIR [-o OUT.html]
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from bench.quality.smarts_v3.grade import ALL_ORDER


def pill_cls(score: float | None) -> str:
    if score is None:
        return "pill-muted"
    if score >= 9.0:
        return "pill-hi"
    if score >= 6.0:
        return "pill-mid"
    return "pill-lo"


def render_html(grade_data: dict[str, Any], raw_samples: dict[str, list[dict[str, Any]]]) -> str:
    models = sorted(grade_data["models"], key=lambda m: (-m["avg_total"], -m["pass_pow_k"], m["avg_tokens"]))

    lb_rows = []
    for idx, m in enumerate(models, 1):
        sub = m["avg_subtotals"]
        n = m["evaluated_tasks"]
        pct = 100.0 * m["avg_total"] / 150.0
        lb_rows.append(
            "<tr>"
            f"<td>{idx}</td>"
            f"<td><strong>{html.escape(m['label'])}</strong></td>"
            f"<td>{m['samples_count']}</td>"
            f"<td><strong>{m['avg_total']:.2f}</strong> / 150"
            f"<div class='bar-wrap'><div class='bar' style='width:{pct:.1f}%'></div></div></td>"
            f"<td>{sub['A']:.2f} / 60</td>"
            f"<td>{sub['B']:.2f} / 30</td>"
            f"<td>{sub['C']:.2f} / 60</td>"
            f"<td>{m['pass_at_k']}/{n} ({m['pass_at_k_pct']}%)</td>"
            f"<td><strong>{m['pass_pow_k']}/{n} ({m['pass_pow_k_pct']}%)</strong></td>"
            f"<td>{m['avg_tokens']:,}</td>"
            f"<td>{m['avg_wall_s']/60:.1f} min</td>"
            "</tr>"
        )

    hdr_cols = "".join(f"<th>{html.escape(m['label'])}</th>" for m in models)
    matrix_rows = []
    for trk, tid, title in ALL_ORDER:
        cells = []
        for m in models:
            v = m["per_task_mean"].get(tid)
            txt = f"{v:.2f}" if v is not None else "—"
            cells.append(f"<td><span class='pill {pill_cls(v)}'>{txt}</span></td>")
        matrix_rows.append(
            f"<tr><td><a href='#{tid}'><strong>{html.escape(tid)}</strong></a> "
            f"<span class='muted'>[{trk}] {html.escape(title)}</span></td>{''.join(cells)}</tr>"
        )

    task_sections = []
    for trk, tid, title in ALL_ORDER:
        cols = []
        for m in models:
            lbl = m["label"]
            samples = raw_samples.get(lbl, [])
            graded_samples = m["samples"]
            samp_blocks = []
            for s_idx, g_s in enumerate(graded_samples):
                tinfo = g_s["tasks"].get(tid)
                if not tinfo:
                    continue
                raw_rec = samples[s_idx]["results"].get(tid, {}) if s_idx < len(samples) else {}
                sc = tinfo["score"]
                diag = "<br>".join(html.escape(d) for d in tinfo.get("details") or ["All checks passed."])
                meta = (
                    f"<span class='pill {pill_cls(sc)}'>s{g_s['sample']}: {sc:.2f}/10 "
                    f"({tinfo['passed']}/{tinfo['total']})</span> "
                    f"<span class='muted'>{tinfo['completion_tokens']:,} tok &middot; {tinfo['wall_s']}s</span>"
                )
                extra_html = ""
                if trk == "A":
                    meta += f" <span class='muted'>&middot; {tinfo.get('turns', 0)} turns, {raw_rec.get('tool_errors', 0)} tool errs</span>"
                    diff = raw_rec.get("final_diff") or "(no diff)"
                    extra_html += f"<details><summary>final diff ({len(diff)} chars)</summary><pre>{html.escape(diff)}</pre></details>"
                    traj = raw_rec.get("trajectory") or []
                    extra_html += f"<details><summary>tool trajectory ({len(traj)} turns)</summary><pre>{html.escape(json.dumps(traj, indent=1)[:40000])}</pre></details>"
                else:
                    ans = raw_rec.get("content") or ""
                    extra_html += f"<details><summary>response ({len(ans):,} chars)</summary><pre>{html.escape(ans[:40000])}</pre></details>"
                samp_blocks.append(f"<div class='samp'><div>{meta}</div><div class='diag'>{diag}</div>{extra_html}</div>")

            cols.append(f"<div class='col'><h3>{html.escape(lbl)}</h3>{''.join(samp_blocks) or '<p class=muted>(not run)</p>'}</div>")
        task_sections.append(
            f"<section class='task' id='{tid}'>"
            f"<div class='thdr'><h2>[{trk}] {html.escape(tid)} — {html.escape(title)}</h2></div>"
            f"<div class='grid'>{''.join(cols)}</div></section>"
        )

    css = """
:root{--bg:#f5f7fa;--card:#fff;--ink:#1b2129;--muted:#5b6573;--border:#dce1e8}
*{box-sizing:border-box} body{margin:0;font:14px/1.5 system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:14px 20px;background:#111923;color:#f8fafc} header h1{margin:0;font-size:18px} header p{margin:4px 0 0;opacity:.8;font-size:12.5px}
.card,.task{margin:16px 20px;background:var(--card);border:1px solid var(--border);border-radius:8px;overflow:hidden}
.card{padding:16px} h2{margin:0 0 8px;font-size:16px}
.scroll-x{overflow-x:auto} table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border:1px solid var(--border);padding:6px 8px;text-align:left;vertical-align:top} th{background:#f8fafc}
.bar-wrap{width:110px;height:6px;background:#e5e7eb;border-radius:3px;margin-top:4px;overflow:hidden}
.bar{height:100%;background:#2563eb}
.pill{display:inline-block;padding:1px 6px;border-radius:4px;font-weight:600;font-size:12px}
.pill-hi{background:#dcfce7;color:#166534} .pill-mid{background:#dbeafe;color:#1e40af}
.pill-lo{background:#fee2e2;color:#991b1b} .pill-muted{background:#f1f5f9;color:#64748b}
.muted{color:var(--muted);font-size:12px}
.thdr{padding:10px 14px;background:#fbfcfd;border-bottom:1px solid var(--border)}
.grid{display:flex;overflow-x:auto} .col{flex:1 0 380px;padding:12px;border-right:1px solid #eceef1} .col:last-child{border-right:0}
.samp{border:1px solid #eef1f4;border-radius:6px;padding:8px;margin-bottom:8px;background:#fafbfc}
.diag{margin-top:5px;font-size:12px;color:#334155}
pre{white-space:pre-wrap;max-height:360px;overflow:auto;background:#0f1720;color:#e6edf3;padding:8px;border-radius:5px;font:12px/1.4 ui-monospace,monospace}
summary{cursor:pointer;font-size:12px;color:#2563eb;margin-top:4px}
"""
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Smarts v3 Comparison Dashboard</title><style>{css}</style></head><body>"
        "<header><h1>Smarts v3 Hard Benchmark — Tracks A + B + C</h1>"
        "<p>150 points: Track A (60 pts, multi-turn agentic loop) &middot; Track B (30 pts, 32K/64K/128K multi-file bug hunt) &middot; "
        "Track C (60 pts, compiled / race-checked / perf-gated / F1 audit)</p></header>"
        "<section class='card'><h2>Leaderboard</h2><div class='scroll-x'><table>"
        "<thead><tr><th>#</th><th>Model</th><th>K</th><th>Avg /150</th><th>Track A /60</th><th>Track B /30</th>"
        "<th>Track C /60</th><th>pass@K</th><th>pass^K</th><th>Avg Tok</th><th>Avg Wall</th></tr></thead>"
        f"<tbody>{''.join(lb_rows)}</tbody></table></div></section>"
        "<section class='card'><h2>15-Task Mean Score Matrix (/10)</h2><div class='scroll-x'><table>"
        f"<thead><tr><th>Task</th>{hdr_cols}</tr></thead><tbody>{''.join(matrix_rows)}</tbody></table></div></section>"
        f"{''.join(task_sections)}</body></html>"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Render Smarts v3 comparison HTML")
    ap.add_argument("results_dir")
    ap.add_argument("-o", "--out", help="Output HTML path (default RESULTS_DIR/index_v3.html)")
    args = ap.parse_args()

    rdir = Path(args.results_dir)
    grade_file = rdir / "grade_v3.json"
    if not grade_file.exists():
        sys.exit(f"Run grade.py first to produce {grade_file}")
    grade_data = json.loads(grade_file.read_text(encoding="utf-8"))

    raw_samples: dict[str, list[dict[str, Any]]] = {}
    for m in grade_data["models"]:
        lbl = m["label"]
        raw_samples[lbl] = [json.loads((rdir / s["file"]).read_text(encoding="utf-8")) for s in m["samples"]]

    out_path = Path(args.out) if args.out else (rdir / "index_v3.html")
    out_path.write_text(render_html(grade_data, raw_samples), encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KiB, {len(grade_data['models'])} models)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
