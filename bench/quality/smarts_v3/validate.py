#!/usr/bin/env python3
"""Offline end-to-end self-validator for all 15 Smarts v3 tasks (zero LLM calls).

Verifies:
  - Track C: reference scores 10.0/10.0; broken baseline scores < 10.0.
  - Track B: context size within expected token range; unpatched fails hidden tests;
             strict `git apply` of reference diff scores 10.0/10.0.
  - Track A: unpatched starter fails public & hidden tests; all 6 workspace tools work;
             reference patch passes public + hidden suites and scores 10.0/10.0.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from bench.quality.smarts_v3.common import init_git_repo
from bench.quality.smarts_v3.track_a.harness import execute_tool, grade_agent_task
from bench.quality.smarts_v3.track_a.tasks import TRACK_A_TASKS
from bench.quality.smarts_v3.track_b.runner import build_prompt_for_scenario, grade_task as grade_b_task
from bench.quality.smarts_v3.track_b.scenarios import SCENARIOS as TRACK_B_TASKS
from bench.quality.smarts_v3.track_c.tasks import TRACK_C_TASKS


def validate_track_c() -> list[str]:
    errs: list[str] = []
    print("=== Track C (6 hard single-shot tasks) ===")
    for t in TRACK_C_TASKS:
        ref = t["grade"](t["reference"])
        brk = t["grade"](t["broken_baseline"])
        ok = ref["score"] == 10.0 and brk["score"] < 10.0
        status = "PASS" if ok else "FAIL"
        print(f"  {t['id']:26s} {status} | ref={ref['score']:4.1f} ({ref['passed']}/{ref['total']}) | broken={brk['score']:4.1f}")
        if not ok:
            errs.append(f"{t['id']}: ref={ref} broken={brk}")
    return errs


def validate_track_b() -> list[str]:
    errs: list[str] = []
    print("=== Track B (3 deep-context multi-file tasks) ===")
    for sc in TRACK_B_TASKS:
        _, prompt = build_prompt_for_scenario(sc)
        approx_tok = len(prompt) // 4
        target = sc["target_tokens"]
        # Ensure strict git apply on a dummy broken diff fails tests, and reference_diff gets strict 10.0
        no_fix = grade_b_task(sc["id"], {"content": "```diff\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n```"})
        ref = grade_b_task(sc["id"], {"content": f"```diff\n{sc['reference_diff']}\n```"})
        size_ok = (target * 0.70) <= approx_tok <= (target * 1.35)
        ok = size_ok and ref["score"] == 10.0 and ref.get("mode") == "strict" and no_fix["score"] == 0.0
        status = "PASS" if ok else "FAIL"
        print(
            f"  {sc['id']:26s} {status} | ~{approx_tok:,} tok (target {target:,}) | "
            f"ref={ref['score']:4.1f} ({ref.get('mode')}, {ref['passed']}/{ref['total']})"
        )
        if not ok:
            errs.append(f"{sc['id']}: size_ok={size_ok} approx={approx_tok} ref={ref} no_fix={no_fix}")
    return errs


def validate_track_a() -> list[str]:
    errs: list[str] = []
    print("=== Track A (6 multi-turn tool-loop tasks) ===")

    # Verify all 6 workspace tools once on A1
    t0 = TRACK_A_TASKS[0]
    with tempfile.TemporaryDirectory() as td:
        root = init_git_repo(td, t0["starter_files"])
        ok1, out1 = execute_tool(root, t0["public_test_cmd"], "list_files", {})
        ok2, out2 = execute_tool(root, t0["public_test_cmd"], "read_file", {"path": "cache/lru.py", "start_line": 1, "end_line": 20})
        ok3, out3 = execute_tool(root, t0["public_test_cmd"], "search_code", {"pattern": "BoundedLRU"})
        ok4, _ = execute_tool(root, t0["public_test_cmd"], "write_file", {"path": "tmp_note.txt", "content": "hi\n"})
        ok5, _ = execute_tool(root, t0["public_test_cmd"], "edit_file", {"path": "tmp_note.txt", "old_text": "hi", "new_text": "bye"})
        esc_ok, _ = execute_tool(root, t0["public_test_cmd"], "read_file", {"path": "../../etc/passwd"})
        pub_ok, _ = execute_tool(root, t0["public_test_cmd"], "run_tests", {})
        if not (ok1 and "cache/lru.py" in out1 and ok2 and "BoundedLRU" in out2 and ok3 and ok4 and ok5 and not esc_ok and not pub_ok):
            errs.append(f"harness tool smoke failed: {(ok1, ok2, ok3, ok4, ok5, esc_ok, pub_ok)}")
        else:
            print("  harness tools (list/read/search/edit/write/run_tests + path-escape guard): PASS")

    for t in TRACK_A_TASKS:
        brk = grade_agent_task(t, {"final_diff": ""})
        ref = grade_agent_task(t, {"final_diff": t["reference_diff"]})
        ok = (
            ref["score"] == 10.0
            and ref.get("public_passed") is True
            and brk["score"] < 10.0
            and brk.get("public_passed") is False
        )
        status = "PASS" if ok else "FAIL"
        print(
            f"  {t['id']:26s} {status} | ref={ref['score']:4.1f} ({ref['passed']}/{ref['total']}, pub={ref.get('public_passed')}) | "
            f"starter={brk['score']:4.1f} (pub={brk.get('public_passed')})"
        )
        if not ok:
            errs.append(f"{t['id']}: ref={ref} starter={brk}")
    return errs


def main() -> int:
    errs = []
    errs.extend(validate_track_c())
    errs.extend(validate_track_b())
    errs.extend(validate_track_a())
    print()
    if errs:
        print(f"VALIDATION FAILED ({len(errs)} issues):")
        for e in errs:
            print(" -", e)
        return 1
    print("ALL 15 SMARTS v3 TASKS VALIDATED SUCCESSFULLY (15/15 PASS)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
