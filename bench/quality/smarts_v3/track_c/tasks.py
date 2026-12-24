"""Aggregator for Track C tasks."""
from __future__ import annotations

from . import (
    c1_mvcc_kv,
    c2_http1_parser,
    c3_go_singleflight,
    c4_ts_scheduler,
    c5_perf_index,
    c6_audit_f1,
)

TRACK_C_TASKS = [
    c1_mvcc_kv.TASK,
    c2_http1_parser.TASK,
    c3_go_singleflight.TASK,
    c4_ts_scheduler.TASK,
    c5_perf_index.TASK,
    c6_audit_f1.TASK,
]
