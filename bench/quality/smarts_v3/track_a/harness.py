"""OpenAI function-calling multi-turn workspace harness & deterministic offline grader for Track A."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from ..common import (
    apply_unified_diff,
    chat_completion,
    init_git_repo,
    run_cmd,
    run_python_unittest_suite,
)

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files inside the repository workspace (relative paths).",
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {"type": "string", "description": "Optional relative subdirectory (default '.')."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the workspace with line numbers (max ~300 lines per call).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search repository files with a Python regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search for."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace a unique exact substring `old_text` with `new_text` in a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a workspace file with `content`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the project's public test suite and return exit status + output.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
]


def safe_resolve(root: Path, rel_path: str) -> Path | None:
    """Resolve `rel_path` strictly inside `root`, returning None on escape."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        return None
    cand = (root / rel_path.lstrip("/")).resolve()
    root_res = root.resolve()
    if cand == root_res or root_res in cand.parents:
        return cand
    return None


def execute_tool(
    root: Path,
    public_test_cmd: list[str],
    name: str,
    args: dict[str, Any],
) -> tuple[bool, str]:
    """Execute one harness tool call cleanly inside `root`. Returns `(ok, result_text)`."""
    if name == "list_files":
        subdir = args.get("subdir", ".") or "."
        base = safe_resolve(root, subdir)
        if base is None or not base.exists():
            return False, f"error: invalid subdir {subdir!r}"
        files = sorted(
            str(p.relative_to(root))
            for p in base.rglob("*")
            if p.is_file() and ".git" not in p.parts
        )
        return True, "\n".join(files) if files else "(empty)"

    if name == "read_file":
        rel = args.get("path", "")
        fp = safe_resolve(root, rel)
        if fp is None or not fp.is_file():
            return False, f"error: file not found: {rel!r}"
        lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(args.get("start_line") or 1))
        end = int(args.get("end_line") or min(len(lines), start + 299))
        end = min(len(lines), max(start, end))
        numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
        return True, "\n".join(numbered)

    if name == "search_code":
        pat = args.get("pattern", "")
        if not pat:
            return False, "error: empty pattern"
        try:
            rx = re.compile(pat)
        except re.error as exc:
            return False, f"error: invalid regex: {exc}"
        hits: list[str] = []
        for p in sorted(root.rglob("*")):
            if not p.is_file() or ".git" in p.parts:
                continue
            rel = str(p.relative_to(root))
            for idx, ln in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if rx.search(ln):
                    hits.append(f"{rel}:{idx}: {ln}")
                    if len(hits) >= 80:
                        hits.append("... (truncated at 80 matches)")
                        return True, "\n".join(hits)
        return True, "\n".join(hits) if hits else "(no matches)"

    if name == "edit_file":
        rel = args.get("path", "")
        old_text = args.get("old_text")
        new_text = args.get("new_text")
        if not isinstance(old_text, str) or not isinstance(new_text, str):
            return False, "error: old_text and new_text must be strings"
        fp = safe_resolve(root, rel)
        if fp is None or not fp.is_file():
            return False, f"error: file not found: {rel!r}"
        content = fp.read_text(encoding="utf-8")
        count = content.count(old_text)
        if count == 0:
            return False, f"error: old_text not found in {rel!r}"
        if count > 1:
            return False, f"error: old_text matched {count} times in {rel!r}; provide more surrounding context"
        fp.write_text(content.replace(old_text, new_text, 1), encoding="utf-8")
        return True, f"edited {rel}"

    if name == "write_file":
        rel = args.get("path", "")
        content = args.get("content")
        if not isinstance(content, str):
            return False, "error: content must be a string"
        fp = safe_resolve(root, rel)
        if fp is None or ".git" in fp.parts:
            return False, f"error: invalid write path: {rel!r}"
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
        return True, f"wrote {rel} ({len(content)} bytes)"

    if name == "run_tests":
        rc, out, err, elapsed, timed_out = run_cmd(
            public_test_cmd,
            root,
            timeout=30.0,
            env={"PYTHONDONTWRITEBYTECODE": "1"},
        )
        combined = (out + "\n" + err).strip()
        if len(combined) > 6000:
            combined = combined[:2500] + "\n... [truncated] ...\n" + combined[-3000:]
        status = "TIMEOUT" if timed_out else f"exit={rc}"
        return rc == 0 and not timed_out, f"[{status} in {elapsed:.2f}s]\n{combined}"

    return False, f"error: unknown tool {name!r}"


def run_agent_task(
    task: dict[str, Any],
    *,
    endpoint: str,
    model: str,
    max_turns: int = 15,
    turn_max_tokens: int = 16384,
    effort: str | None = None,
    thinking_budget: int | None = None,
    seed: int | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run an agent loop with OpenAI tool calling inside an isolated temp git repo."""
    sys_msg = (
        "You are a senior software engineer working in a local repository.\n"
        "Use the provided tools (`list_files`, `read_file`, `search_code`, `edit_file`, `write_file`, `run_tests`) "
        "to inspect the code, fix bugs / implement the requested feature cleanly, and verify with `run_tests`.\n"
        "You have at most " + str(max_turns) + " turns. When all requirements are met and public tests pass, "
        "stop calling tools and give a concise summary of your changes."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": task["prompt"]},
    ]

    trajectory: list[dict[str, Any]] = []
    tool_calls_total = 0
    tool_errors = 0
    public_test_runs = 0
    total_prompt_tok = 0
    total_comp_tok = 0
    t_start = time.monotonic()
    last_error: str | None = None
    final_content = ""

    with tempfile.TemporaryDirectory() as td:
        root = init_git_repo(td, task["starter_files"])
        for turn in range(1, max_turns + 1):
            resp = chat_completion(
                endpoint,
                model,
                messages,
                tools=TOOLS_SCHEMA,
                max_tokens=turn_max_tokens,
                effort=effort,
                thinking_budget=thinking_budget,
                seed=(seed + turn) if seed is not None else None,
                api_key=api_key,
                timeout=300.0,
            )
            if "error" in resp:
                last_error = resp["error"]
                trajectory.append({"turn": turn, "error": last_error})
                break

            usage = resp.get("usage") or {}
            total_prompt_tok += int(usage.get("prompt_tokens") or 0)
            total_comp_tok += int(usage.get("completion_tokens") or 0)
            tcs = resp.get("tool_calls") or []
            content = resp.get("content") or ""
            final_content = content

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if tcs:
                assistant_msg["tool_calls"] = tcs
            messages.append(assistant_msg)

            step_rec: dict[str, Any] = {
                "turn": turn,
                "wall_s": resp.get("wall_s", 0.0),
                "finish": resp.get("finish"),
                "content_preview": content[:400],
                "calls": [],
            }

            if not tcs:
                trajectory.append(step_rec)
                break

            for tc in tcs:
                tool_calls_total += 1
                tc_id = tc.get("id") or f"call_{turn}_{tool_calls_total}"
                fn = tc.get("function") or {}
                tname = fn.get("name", "")
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    if not isinstance(parsed_args, dict):
                        raise ValueError("arguments JSON must be an object")
                except Exception as exc:
                    tool_errors += 1
                    res_text = f"error: malformed JSON arguments for {tname}: {exc}"
                    messages.append({"role": "tool", "tool_call_id": tc_id, "name": tname, "content": res_text})
                    step_rec["calls"].append({"name": tname, "ok": False, "error": res_text})
                    continue

                if tname == "run_tests":
                    public_test_runs += 1
                ok, res_text = execute_tool(root, task["public_test_cmd"], tname, parsed_args)
                if not ok and tname != "run_tests":
                    tool_errors += 1
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": tname, "content": res_text})
                step_rec["calls"].append({
                    "name": tname,
                    "args": parsed_args,
                    "ok": ok,
                    "output_preview": res_text[:300],
                })
            trajectory.append(step_rec)

        for pc in list(root.rglob("__pycache__")):
            shutil.rmtree(pc, ignore_errors=True)
        for pyc in list(root.rglob("*.pyc")):
            pyc.unlink(missing_ok=True)
        run_cmd(["git", "add", "-N", "."], root)
        _, diff_out, _, _, _ = run_cmd(["git", "diff", "HEAD"], root)

    wall_s = round(time.monotonic() - t_start, 2)
    return {
        "track": "A",
        "id": task["id"],
        "turns": len(trajectory),
        "tool_calls": tool_calls_total,
        "tool_errors": tool_errors,
        "public_test_runs": public_test_runs,
        "final_diff": diff_out,
        "content": final_content,
        "usage": {
            "prompt_tokens": total_prompt_tok,
            "completion_tokens": total_comp_tok,
        },
        "wall_s": wall_s,
        "trajectory": trajectory,
        **({"error": last_error} if last_error else {}),
    }


def _run_hidden_python(root: Path, test_rel: str, timeout: float = 25.0) -> dict[str, Any]:
    return run_python_unittest_suite(root, (root / test_rel).read_text(encoding="utf-8"), timeout=timeout)


def _run_hidden_go(root: Path, expected_tests: list[str], timeout: float = 35.0) -> dict[str, Any]:
    rc, out, err, elapsed, timed_out = run_cmd(
        ["go", "test", "-race", "-v", "-count=1", "-timeout", "25s", "./..."],
        root,
        timeout=timeout,
    )
    if timed_out:
        return {"passed": 0, "total": len(expected_tests), "failures": [{"test": "go", "status": "timeout", "msg": err}]}
    combined = out + "\n" + err
    passed = 0
    failures = []
    race = "WARNING: DATA RACE" in combined
    for tname in expected_tests:
        if re.search(rf"^--- PASS: {re.escape(tname)}\b", out, re.M):
            passed += 1
        else:
            failures.append({"test": tname, "status": "fail", "msg": combined[-400:]})
    if race:
        failures.insert(0, {"test": "race_detector", "status": "fail", "msg": "DATA RACE detected"})
    if rc != 0 and passed == len(expected_tests):
        failures.append({"test": "go_test", "status": "fail", "msg": f"rc={rc}: {combined[-400:]}"})
    return {"passed": 0 if race else passed, "total": len(expected_tests), "failures": failures, "race": race}


def _run_hidden_ts(root: Path, test_rel: str, expected_count: int, timeout: float = 25.0) -> dict[str, Any]:
    rc, out, err, elapsed, timed_out = run_cmd(["node", test_rel], root, timeout=timeout)
    if timed_out:
        return {"passed": 0, "total": expected_count, "failures": [{"test": "node", "status": "timeout", "msg": err}]}
    for ln in reversed(out.splitlines()):
        if ln.startswith("__TS_RES__"):
            outcomes = json.loads(ln[len("__TS_RES__") :])
            passed = sum(1 for o in outcomes if o["pass"])
            failures = [
                {"test": o["name"], "status": "fail", "msg": o.get("msg", "failed")}
                for o in outcomes
                if not o["pass"]
            ]
            return {"passed": passed, "total": max(1, len(outcomes)), "failures": failures}
    return {
        "passed": 0,
        "total": expected_count,
        "failures": [{"test": "node", "status": "error", "msg": (out + "\n" + err)[-500:]}],
    }


def _strip_binary_diff_chunks(diff_text: str) -> str:
    """Drop binary chunks (such as accidental .pyc files) that git apply rejects."""
    if "Binary files " not in diff_text:
        return diff_text
    kept: list[str] = []
    for chunk in re.split(r"(?=^diff --git )", diff_text, flags=re.M):
        if not chunk:
            continue
        if "Binary files " in chunk:
            continue
        kept.append(chunk)
    return "".join(kept)


def grade_agent_task(task: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Deterministically grade a Track A record by replaying `final_diff` + running public & hidden tests."""
    diff_text = _strip_binary_diff_chunks(record.get("final_diff") or "")
    if "error" in record and not diff_text.strip():
        return {"score": 0.0, "passed": 0, "total": 1, "details": [record["error"]]}

    with tempfile.TemporaryDirectory() as td:
        root = init_git_repo(td, task["starter_files"])
        if diff_text.strip():
            ok, mode, apply_err = apply_unified_diff(root, diff_text)
            if not ok:
                return {"score": 0.0, "passed": 0, "total": 1, "details": [f"diff apply failed: {apply_err}"]}
        else:
            mode = "empty"

        # Verify public tests pass after candidate changes
        pub_rc, pub_out, pub_err, _, pub_to = run_cmd(task["public_test_cmd"], root, timeout=30.0)
        public_ok = (pub_rc == 0 and not pub_to)

        # Write hidden files
        for rel, content in task["hidden_files"].items():
            fp = root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

        kind = task["hidden_kind"]
        if kind == "python":
            res = _run_hidden_python(root, task["hidden_target"], timeout=25.0)
        elif kind == "go":
            res = _run_hidden_go(root, task["hidden_tests_list"], timeout=35.0)
        elif kind == "ts":
            res = _run_hidden_ts(root, task["hidden_target"], task["hidden_expected_count"], timeout=25.0)
        else:
            raise ValueError(f"unknown hidden_kind {kind}")

    passed, total = res["passed"], max(1, res["total"])
    details = [f"{f['test']}: {f['msg'].splitlines()[-1] if f['msg'] else f['status']}" for f in res.get("failures", [])]
    if not public_ok:
        details.insert(0, f"public test suite failed ({pub_out[-200:] or pub_err[-200:]})")
        score = round(min(2.0, 10.0 * passed / total), 2)
    else:
        score = round(10.0 * passed / total, 2)
    return {
        "score": score,
        "passed": passed,
        "total": total,
        "public_passed": public_ok,
        "mode": mode,
        "turns": record.get("turns", 0),
        "tool_calls": record.get("tool_calls", 0),
        "tool_errors": record.get("tool_errors", 0),
        "details": details,
    }
