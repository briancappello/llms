"""Deterministic multi-package Python codebase generator for Track B deep-context bug hunts."""
from __future__ import annotations

import random

_DOMAINS = [
    ("telemetry", "MetricSample", "CollectorWindow", "exporter"),
    ("authz", "PolicyRule", "PermissionMatrix", "evaluator"),
    ("routing", "RouteEndpoint", "HealthProbe", "balancer"),
    ("storage", "ShardManifest", "CompactionPlan", "catalog"),
    ("audit", "EventEnvelope", "AuditTrail", "archiver"),
    ("notify", "WebhookTarget", "DeliveryAttempt", "dispatcher"),
    ("scheduler", "CronWindow", "SlotReservation", "planner"),
    ("billing_aux", "UsageBucket", "QuotaSnapshot", "aggregator"),
    ("tracing", "SpanRecord", "TraceBatch", "sampler"),
    ("flags", "RolloutRule", "VariantAssignment", "evaluator"),
    ("schema", "FieldSpec", "CompatibilityCheck", "validator"),
    ("cache_aux", "EvictionEntry", "RegionStats", "coordinator"),
]


def _make_filler_module(idx: int, rng: random.Random, pad_methods: int = 8) -> tuple[str, str]:
    pkg, cls_a, cls_b, role = _DOMAINS[idx % len(_DOMAINS)]
    sub = idx // len(_DOMAINS) + 1
    path = f"services/internal/{pkg}_v{sub}/{role}_{idx:03d}.py"
    lines = [
        f'"""Internal {pkg} {role} module #{idx} (partition {sub})."""',
        "from __future__ import annotations",
        "",
        "from dataclasses import dataclass, field",
        "from typing import Iterable",
        "",
        "",
        "@dataclass(slots=True)",
        f"class {cls_a}_{idx}:",
        f'    entity_id: str',
        f'    partition: int = {idx}',
        f'    weight: float = {round(rng.uniform(0.5, 4.5), 2)}',
        f'    enabled: bool = True',
        f'    tags: tuple[str, ...] = ("prod", "{pkg}", "v{sub}")',
        "",
        f"    def score(self, multiplier: float = 1.0, floor: float = 0.0) -> float:",
        f'        """Compute weighted score bounded by `floor`."""',
        "        if not self.enabled:",
        "            return floor",
        "        raw = self.weight * multiplier + (self.partition % 7) * 0.05",
        "        return raw if raw > floor else floor",
        "",
        f"    def matches(self, required_tag: str) -> bool:",
        "        return self.enabled and required_tag in self.tags",
        "",
        "",
        "@dataclass",
        f"class {cls_b}_{idx}:",
        f'    namespace: str = "{pkg}.{sub}"',
        f'    capacity: int = {rng.randint(64, 4096)}',
        f"    items: list[{cls_a}_{idx}] = field(default_factory=list)",
        "",
        f"    def register(self, item: {cls_a}_{idx}) -> bool:",
        "        if len(self.items) >= self.capacity:",
        "            return False",
        "        self.items.append(item)",
        "        return True",
        "",
        f"    def active_count(self) -> int:",
        "        return sum(1 for it in self.items if it.enabled)",
        "",
        f"    def summarize(self, prefix: str = \"\") -> dict[str, float | int | str]:",
        "        total_w = sum(it.weight for it in self.items if it.enabled)",
        "        active = self.active_count()",
        "        return {",
        '            "namespace": prefix + self.namespace if prefix else self.namespace,',
        '            "active": active,',
        '            "total_weight": round(total_w, 4),',
        '            "utilization": round(len(self.items) / max(1, self.capacity), 4),',
        "        }",
    ]

    for m in range(pad_methods):
        lo = rng.randint(10, 90)
        hi = lo + rng.randint(20, 200)
        lines.extend([
            "",
            f"    def compute_bucket_{m}_{idx}(self, values: Iterable[int], scale: int = {m + 1}) -> list[int]:",
            f'        """Aggregate normalized metrics within [{lo}, {hi}] for window {m}."""',
            f"        out: list[int] = []",
            "        acc = 0",
            "        for raw in values:",
            f"            clamped = max({lo}, min({hi}, int(raw) * scale))",
            "            acc += clamped",
            "            out.append(clamped)",
            "        if out:",
            "            out.append(acc // len(out))",
            "        return out",
        ])

    return path, "\n".join(lines) + "\n"


def _package_init_files(paths: list[str]) -> dict[str, str]:
    inits: dict[str, str] = {}
    for p in paths:
        parts = p.split("/")[:-1]
        cur = ""
        for part in parts:
            cur = f"{cur}/{part}" if cur else part
            init_path = f"{cur}/__init__.py"
            if init_path not in inits:
                inits[init_path] = f'"""Package `{cur.replace("/", ".")}`."""\n'
    return inits


def build_depth_repo(
    target_files: list[tuple[str, str]],
    *,
    target_chars: int,
    seed: int = 101,
) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """
    Build a deterministic repo with `target_files` (4 buggy files) spaced evenly across
    `[10%, 38%, 66%, 90%]` of a `target_chars` prompt stream.
    Returns `(repo_files_dict, ordered_file_list)`.
    """
    assert len(target_files) == 4, "Track B expects 4 buggy target files per depth"
    rng = random.Random(seed)

    base_budget = max(0, target_chars - sum(len(c) + len(p) + 32 for p, c in target_files))
    # Generate enough realistic filler modules to fill base_budget
    filler: list[tuple[str, str]] = []
    cur_chars = 0
    idx = 1
    while cur_chars < base_budget:
        p, c = _make_filler_module(idx, rng, pad_methods=10)
        filler.append((p, c))
        cur_chars += len(p) + len(c) + 32
        idx += 1

    n_fill = len(filler)
    # Place targets near 10%, 38%, 66%, 90% of filler stream
    slots = [
        max(1, int(0.10 * n_fill)),
        max(2, int(0.38 * n_fill)),
        max(3, int(0.66 * n_fill)),
        max(4, int(0.90 * n_fill)),
    ]
    ordered: list[tuple[str, str]] = []
    f_cursor = 0
    for t_idx, slot in enumerate(slots):
        while f_cursor < slot and f_cursor < n_fill:
            ordered.append(filler[f_cursor])
            f_cursor += 1
        ordered.append(target_files[t_idx])
    while f_cursor < n_fill:
        ordered.append(filler[f_cursor])
        f_cursor += 1

    repo_files: dict[str, str] = {}
    for p, c in ordered:
        repo_files[p] = c
    inits = _package_init_files([p for p, _ in ordered])
    repo_files.update(inits)
    ordered_with_inits = list(inits.items()) + ordered
    return repo_files, ordered_with_inits


def render_repo_prompt(ordered_files: list[tuple[str, str]], symptom_report: str) -> str:
    """Format the full multi-file context + symptom report into one clean prompt."""
    chunks = [
        "Below is the full repository snapshot for a microservice platform.\n"
        "A production incident has been reported, and all symptoms point to subtle interacting bugs across multiple modules.\n\n"
        f"## Incident Report\n{symptom_report}\n\n"
        "## Instructions\n"
        "- Inspect the codebase carefully and fix **all** root causes across the repository.\n"
        "- Output ONE ```diff``` block containing a valid unified diff (`--- a/...`, `+++ b/...`) applicable cleanly via `git apply` from repo root.\n"
        "- Do not include unrelated edits.\n\n"
        "## Repository Files\n"
    ]
    for path, content in ordered_files:
        chunks.append(f"### `{path}`\n```python\n{content}```\n\n")
    return "".join(chunks)
