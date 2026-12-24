# Smarts v3 Benchmark Results (Tracks A + B + C, /150)

| Model | K | Avg /150 | Track A /60 | Track B /30 | Track C /60 | pass@K | pass^K | Avg Tok | Avg Wall |
|---|--:|---:|---:|---:|---:|---:|---:|---:|---:|
| muse-glimmer-1.5-unbound | 1 | **119.09** | 60.00 | 0.00 | 59.09 | 12/15 (80.0%) | 12/15 (80.0%) | 45,052 | 23.1 min |

## Per-Task Mean Scores (/10)

| Task | Track | muse-glimmer-1.5-unbound |
|---|---|---:|
| c1_mvcc_kv | C | 10.00 |
| c2_http1_parser | C | 10.00 |
| c3_go_singleflight | C | 10.00 |
| c4_ts_scheduler | C | 10.00 |
| c5_perf_index | C | 10.00 |
| c6_audit_f1 | C | 9.09 |
| b1_ctx32k | B | 0.00 |
| b2_ctx64k | B | 0.00 |
| b3_ctx128k | B | 0.00 |
| a1_async_cache_race | A | 10.00 |
| a2_sql_ledger_migration | A | 10.00 |
| a3_go_worker_pool | A | 10.00 |
| a4_protocol_compat | A | 10.00 |
| a5_ts_state_machine | A | 10.00 |
| a6_perf_regression | A | 10.00 |
