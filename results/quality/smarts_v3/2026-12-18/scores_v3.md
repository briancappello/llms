# Smarts v3 Benchmark Results (Tracks A + B + C, /150)

| Model | K | Avg /150 | Track A /60 | Track B /30 | Track C /60 | pass@K | pass^K | Avg Tok | Avg Wall |
|---|--:|---:|---:|---:|---:|---:|---:|---:|---:|
| nemochonk-nano-iq8r | 1 | **20.00** | 10.00 | 0.00 | 10.00 | 2/2 (100.0%) | 2/2 (100.0%) | 20,002 | 4.6 min |

## Per-Task Mean Scores (/10)

| Task | Track | nemochonk-nano-iq8r |
|---|---|---:|
| c1_mvcc_kv | C | 10.00 |
| c2_http1_parser | C | — |
| c3_go_singleflight | C | — |
| c4_ts_scheduler | C | — |
| c5_perf_index | C | — |
| c6_audit_f1 | C | — |
| b1_ctx32k | B | — |
| b2_ctx64k | B | — |
| b3_ctx128k | B | — |
| a1_async_cache_race | A | 10.00 |
| a2_sql_ledger_migration | A | — |
| a3_go_worker_pool | A | — |
| a4_protocol_compat | A | — |
| a5_ts_state_machine | A | — |
| a6_perf_regression | A | — |
