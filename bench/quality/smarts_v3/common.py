"""Shared utilities for Smarts v3: HTTP OpenAI client, extractors, git diff apply, and runners."""
from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def chat_completion(
    endpoint: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int | None = None,
    effort: str | None = None,
    thinking_budget: int | None = None,
    seed: int | None = None,
    api_key: str | None = None,
    timeout: float = 480.0,
) -> dict[str, Any]:
    """Send a single non-streaming /chat/completions request to an OpenAI-compatible server."""
    url = endpoint.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {"model": model, "messages": messages}
    if tools is not None:
        body["tools"] = tools
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if effort is not None:
        body["reasoning_effort"] = effort
    if thinking_budget is not None:
        body["thinking_token_budget"] = thinking_budget
    if seed is not None:
        body["seed"] = seed

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        wall_s = round(time.monotonic() - t0, 2)
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        return {"error": f"HTTP {exc.code}: {err_body}", "wall_s": round(time.monotonic() - t0, 2)}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "wall_s": round(time.monotonic() - t0, 2)}

    try:
        data = json.loads(raw)
        choice = data["choices"][0]
        msg = choice.get("message") or {}
    except Exception as exc:
        return {"error": f"Malformed response JSON: {exc}; body={raw[:300]}", "wall_s": wall_s}

    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish": choice.get("finish_reason"),
        "usage": data.get("usage") or {},
        "timings": data.get("timings") or {},
        "wall_s": wall_s,
    }


def tokenize_count(
    endpoint: str,
    model: str,
    text: str,
    *,
    api_key: str | None = None,
    timeout: float = 60.0,
) -> int:
    """Count tokens using server /tokenize endpoint, falling back cleanly if unavailable."""
    base = endpoint.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    url = base + "/tokenize"
    body = {
        "model": model,
        "content": text,
        "prompt": text,
        "add_special": False,
        "add_special_tokens": False,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        if "count" in d and isinstance(d["count"], int):
            return d["count"]
        if "tokens" in d and isinstance(d["tokens"], list):
            return len(d["tokens"])
    except Exception:
        pass
    return max(1, int(len(text) / 3.8))


def extract_code_block(text: str, langs: tuple[str, ...] = ("python", "py")) -> str | None:
    """Return the last fenced code block matching `langs`, falling back to any fenced block."""
    if not text:
        return None
    lang_pat = "|".join(re.escape(l) for l in langs)
    tagged = re.findall(rf"```(?:{lang_pat})[ \t]*\r?\n(.*?)```", text, re.S | re.I)
    if tagged:
        return tagged[-1].strip() + "\n"
    any_blocks = re.findall(r"```[^\n]*\r?\n(.*?)```", text, re.S)
    if any_blocks:
        return any_blocks[-1].strip() + "\n"
    return None


def extract_json_block(text: str) -> Any | None:
    """Extract and parse a JSON object from fenced ```json or raw text."""
    if not text:
        return None
    fenced = re.findall(r"```(?:json)?[ \t]*\r?\n(.*?)```", text, re.S | re.I)
    candidates = list(reversed(fenced)) + [text]
    for cand in candidates:
        s = cand.strip()
        try:
            return json.loads(s)
        except Exception:
            pass
        # Try outermost {...}
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(s[start : end + 1])
            except Exception:
                pass
    return None


def extract_diff_block(text: str) -> str | None:
    """Extract unified diff content from ```diff fenced blocks or raw diff markers."""
    if not text:
        return None
    diff_blocks = re.findall(r"```(?:diff|patch)?[ \t]*\r?\n(.*?)```", text, re.S | re.I)
    for blk in reversed(diff_blocks):
        if "--- " in blk and "+++ " in blk:
            return _normalize_diff_paths(blk)
    # Fallback: scan raw text starting at diff --git or --- a/
    m = re.search(r"(?:^|\n)((?:diff --git |--- [^\n]+\n\+\+\+ )[\s\S]+)$", text)
    if m:
        return _normalize_diff_paths(m.group(1))
    return None


def _normalize_diff_paths(diff_text: str) -> str:
    lines = diff_text.splitlines()
    out: list[str] = []
    for ln in lines:
        if ln.startswith("--- ") and not ln.startswith("--- a/") and ln != "--- /dev/null":
            p = ln[4:].strip().lstrip("./")
            out.append(f"--- a/{p}")
        elif ln.startswith("+++ ") and not ln.startswith("+++ b/") and ln != "+++ /dev/null":
            p = ln[4:].strip().lstrip("./")
            out.append(f"+++ b/{p}")
        else:
            out.append(ln)
    txt = "\n".join(out)
    if not txt.endswith("\n"):
        txt += "\n"
    return txt


def run_cmd(
    cmd: list[str],
    cwd: str | Path,
    *,
    timeout: float = 30.0,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str, float, bool]:
    """Run subprocess with timeout, returning (rc, stdout, stderr, elapsed_s, timed_out)."""
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=merged_env,
        )
        return proc.returncode, proc.stdout, proc.stderr, time.monotonic() - t0, False
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return -1, out, err + "\n[TIMEOUT]", time.monotonic() - t0, True


def init_git_repo(repo_dir: str | Path, files: dict[str, str]) -> Path:
    """Populate `repo_dir` with `files` and make an initial clean git commit."""
    root = Path(repo_dir)
    for rel, content in files.items():
        fp = root / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")

    git_env = {
        "GIT_AUTHOR_NAME": "smarts",
        "GIT_AUTHOR_EMAIL": "smarts@local",
        "GIT_COMMITTER_NAME": "smarts",
        "GIT_COMMITTER_EMAIL": "smarts@local",
    }
    rc, _, err, _, _ = run_cmd(["git", "init", "-q"], root, env=git_env)
    if rc != 0:
        raise RuntimeError(f"git init failed: {err}")
    run_cmd(["git", "add", "-A"], root, env=git_env)
    rc, _, err, _, _ = run_cmd(["git", "commit", "-q", "-m", "initial"], root, env=git_env)
    if rc != 0:
        raise RuntimeError(f"git commit failed: {err}")
    return root


def apply_unified_diff(repo_dir: str | Path, diff_text: str) -> tuple[bool, str, str]:
    """Apply unified diff via strict `git apply`, else `--recount`. Returns (ok, mode, err)."""
    if not diff_text or not diff_text.strip():
        return False, "empty", "empty diff"
    root = Path(repo_dir)
    patch_file = root / ".smarts_candidate.patch"
    patch_file.write_text(diff_text, encoding="utf-8")
    try:
        rc, _, err, _, _ = run_cmd(["git", "apply", "--whitespace=nowarn", str(patch_file)], root)
        if rc == 0:
            return True, "strict", ""
        rc2, _, err2, _, _ = run_cmd(["git", "apply", "--recount", "--whitespace=nowarn", str(patch_file)], root)
        if rc2 == 0:
            return True, "recount", err.strip()
        return False, "failed", f"strict: {err.strip()} | recount: {err2.strip()}"
    finally:
        patch_file.unlink(missing_ok=True)


def make_unified_diff(before: dict[str, str], after: dict[str, str]) -> str:
    """Generate a strict git-style unified diff between two {path: text} snapshots."""
    chunks: list[str] = []
    all_paths = sorted(set(before) | set(after))
    for path in all_paths:
        a_txt = before.get(path)
        b_txt = after.get(path)
        if a_txt == b_txt:
            continue
        a_lines = [] if a_txt is None else a_txt.splitlines(keepends=True)
        b_lines = [] if b_txt is None else b_txt.splitlines(keepends=True)
        fromfile = "/dev/null" if a_txt is None else f"a/{path}"
        tofile = "/dev/null" if b_txt is None else f"b/{path}"
        udiff = list(difflib.unified_diff(a_lines, b_lines, fromfile=fromfile, tofile=tofile, n=3))
        if udiff:
            chunks.append(f"diff --git a/{path} b/{path}\n")
            chunks.extend(udiff)
    return "".join(chunks)


def run_python_unittest_suite(work_dir: str | Path, test_code: str, *, timeout: float = 25.0) -> dict[str, Any]:
    """Write `_hidden_test.py` into `work_dir` and run Python unittest with per-test JSON reporting."""
    root = Path(work_dir)
    test_file = root / "_smarts_hidden_test.py"
    test_file.write_text(test_code, encoding="utf-8")
    runner = r"""
import json, sys, unittest
sys.path.insert(0, ".")
loader = unittest.TestLoader()
suite = loader.loadTestsFromName("_smarts_hidden_test")
class JsonResult(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.outcomes = []
    def addSuccess(self, test):
        self.outcomes.append((test.id(), "pass", ""))
    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.outcomes.append((test.id(), "fail", self._exc_info_to_string(err, test)))
    def addError(self, test, err):
        super().addError(test, err)
        self.outcomes.append((test.id(), "error", self._exc_info_to_string(err, test)))
res = JsonResult()
suite.run(res)
print("__SMARTS_JSON__" + json.dumps({
    "total": len(res.outcomes),
    "passed": sum(1 for _, st, _ in res.outcomes if st == "pass"),
    "failures": [{"test": t, "status": st, "msg": m[-600:]} for t, st, m in res.outcomes if st != "pass"],
}))
"""
    rc, out, err, elapsed, timed_out = run_cmd([sys.executable, "-c", runner], root, timeout=timeout)
    if timed_out:
        return {"passed": 0, "total": 1, "failures": [{"test": "suite", "status": "timeout", "msg": err}], "elapsed_s": elapsed}
    for ln in reversed(out.splitlines()):
        if ln.startswith("__SMARTS_JSON__"):
            d = json.loads(ln[len("__SMARTS_JSON__") :])
            d["elapsed_s"] = round(elapsed, 3)
            return d
    return {
        "passed": 0,
        "total": 1,
        "failures": [{"test": "import/runner", "status": "error", "msg": (out + "\n" + err)[-800:]}],
        "elapsed_s": round(elapsed, 3),
    }
