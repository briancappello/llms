"""Runner & offline grader for Track B (Deep-Context Multi-File Bug Hunt)."""
from __future__ import annotations

import tempfile
from typing import Any

from ..common import (
    apply_unified_diff,
    chat_completion,
    extract_diff_block,
    init_git_repo,
    run_python_unittest_suite,
    tokenize_count,
)
from .repo_gen import build_depth_repo, render_repo_prompt
from .scenarios import SCENARIOS

SCENARIO_BY_ID = {s["id"]: s for s in SCENARIOS}


def build_prompt_for_scenario(scenario: dict[str, Any]) -> tuple[dict[str, str], str]:
    target_items = list(scenario["starter"].items())
    repo_files, ordered_files = build_depth_repo(
        target_items,
        target_chars=scenario["target_chars"],
        seed=scenario["seed"],
    )
    prompt = render_repo_prompt(ordered_files, scenario["symptom"])
    return repo_files, prompt


def run_task(
    scenario: dict[str, Any],
    *,
    endpoint: str,
    model: str,
    max_tokens: int = 32768,
    effort: str | None = None,
    thinking_budget: int | None = None,
    seed: int | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    _, prompt = build_prompt_for_scenario(scenario)
    prompt_tokens = tokenize_count(endpoint, model, prompt, api_key=api_key)
    resp = chat_completion(
        endpoint,
        model,
        [{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        effort=effort,
        thinking_budget=thinking_budget,
        seed=seed,
        api_key=api_key,
        timeout=900.0,
    )
    return {
        "track": "B",
        "id": scenario["id"],
        "prompt_tokens_est": prompt_tokens,
        "content": resp.get("content", ""),
        "reasoning": resp.get("reasoning", ""),
        "finish": resp.get("finish"),
        "usage": resp.get("usage") or {},
        "timings": resp.get("timings") or {},
        "wall_s": resp.get("wall_s", 0.0),
        **({"error": resp["error"]} if "error" in resp else {}),
    }


def grade_task(scenario_id: str, record: dict[str, Any]) -> dict[str, Any]:
    sc = SCENARIO_BY_ID[scenario_id]
    if "error" in record and not record.get("content"):
        return {"score": 0.0, "passed": 0, "total": 3, "mode": "error", "details": [record["error"]]}

    diff_text = record.get("diff") or extract_diff_block(record.get("content", ""))
    if not diff_text:
        return {"score": 0.0, "passed": 0, "total": 3, "mode": "no_diff", "details": ["no unified ```diff``` found"]}

    repo_files, _ = build_prompt_for_scenario(sc)
    with tempfile.TemporaryDirectory() as td:
        init_git_repo(td, repo_files)
        ok, mode, apply_err = apply_unified_diff(td, diff_text)
        if not ok:
            return {"score": 0.0, "passed": 0, "total": 3, "mode": mode, "details": [f"git apply failed: {apply_err}"]}
        res = run_python_unittest_suite(td, sc["hidden_tests"], timeout=25.0)

    passed, total = res["passed"], max(1, res["total"])
    penalty = 1.5 if mode == "recount" else 0.0
    score = max(0.0, round(10.0 * passed / total - penalty, 2))
    details = [f"{f['test']}: {f['msg'].splitlines()[-1] if f['msg'] else f['status']}" for f in res["failures"]]
    if mode != "strict":
        details.insert(0, f"diff applied with mode={mode} (-{penalty} penalty)")
    return {"score": score, "passed": passed, "total": total, "mode": mode, "details": details}
