# Smarts v3 — Hard Multi-Track Engineering Benchmark (`/150`)

Built to break benchmark saturation in `smarts v2`, **Smarts v3** is a 100%-mechanically-graded, multi-sample (`avg@K` / `pass^K`) suite combining three tracks:

| Track | Tasks | Max Pts | What it tests | How it grades |
|---|---:|---:|---|---|
| **Track C (`track_c/`)** | 6 | **60** | Hard single-shot implementation, security, perf | Python fuzz/oracle (`unittest`), `go test -race`, Node 24 native TS, `>=25x` speedup gate, precision/recall F1 audit |
| **Track B (`track_b/`)** | 3 | **30** | Cross-file bug hunts at `~32K`, `~64K`, `~128K` tokens | Strict `git apply` (`-1.5` penalty if `--recount` needed) + hidden `unittest` suite |
| **Track A (`track_a/`)** | 6 | **60** | Multi-turn OpenAI tool-calling loop (`list`, `read`, `search`, `edit`, `write`, `run_tests`) over git repos | Public test verification + hidden acceptance/regression/`-race`/perf tests |

## Tasks (15 total)

- **Track C (`60 pts`):**
  1. `c1_mvcc_kv` — MVCC snapshot-isolation + first-committer-wins KV store + GC safety (300 randomized schedules vs oracle)
  2. `c2_http1_parser` — Incremental HTTP/1.1 parser with chunk extensions, trailers, pipelining, 12 smuggling/malformed rejections, 100 micro-chunking fuzz runs
  3. `c3_go_singleflight` — Bounded Go single-flight cache with partial/total waiter cancellation + panic recovery + stale-invalidation guard (`go test -race`)
  4. `c4_ts_scheduler` — Priority DAG task runner in TypeScript with cycle detection, timeouts, retries, fail-fast cancellation, 100 random DAGs (`node` v24)
  5. `c5_perf_index` — Optimize an `QueryEngine` to match semantics identically on fuzz ops while hitting `>= 25x` speedup on 30K docs
  6. `c6_audit_f1` — Find 6 planted subtle bugs (ignoring 4 red herrings) scored strictly by `10 * F1` on `(line ±5, category)`
- **Track B (`30 pts`):**
  1. `b1_ctx32k` — Multi-tenant rate limiter across ~32K tokens (4 interacting cross-file bugs)
  2. `b2_ctx64k` — Double-entry billing ledger & idempotent settlement across ~64K tokens (4 interacting cross-file bugs)
  3. `b3_ctx128k` — Distributed lease manager, fencing tokens, checkpoint compaction & DLQ across ~128K tokens (4 interacting cross-file bugs)
- **Track A (`60 pts`):**
  1. `a1_async_cache_race` — Python async single-flight + `asyncio.shield` cancellation isolation + LRU recency fix
  2. `a2_sql_ledger_migration` — Idempotent SQLite migrations + SQL window-function revenue report (40 random DBs)
  3. `a3_go_worker_pool` — Fix shutdown deadlock, close-channel race, and map race (`go test -race`)
  4. `a4_protocol_compat` — Backward-compatible v2 CRC32 + zlib wire codec + streaming decoder
  5. `a5_ts_state_machine` — TypeScript workflow state machine with guards, async `onEnter` rollback, and bounded undo/redo
  6. `a6_perf_regression` — Fix $O(N^2)$ log-index ingestion/search regression under a `< 0.5s` hidden 15K-row gate

## Usage

### 1. Self-validate the entire suite (zero LLM calls)
```sh
python3 bench/quality/smarts_v3/validate.py
```

### 2. Run against a served model (e.g. `llama-swap` on `:18080`, or standalone Radiance)
```sh
# 1 sample across all 15 tasks:
python3 bench/quality/smarts_v3/run.py MODEL --endpoint http://127.0.0.1:18080/v1 --samples 1

# 3-sample consistency run (`avg@3` and `pass^3`) on Tracks A + C first:
python3 bench/quality/smarts_v3/run.py MODEL --endpoint http://127.0.0.1:18080/v1 --tracks a,c --samples 3
```

### 3. Grade and build HTML comparison dashboard
```sh
python3 bench/quality/smarts_v3/grade.py results/quality/smarts_v3/2026-12-18
python3 bench/quality/smarts_v3/compare_html.py results/quality/smarts_v3/2026-12-18
python3 -m http.server 8766 --bind 0.0.0.0 --directory results/quality/smarts_v3/2026-12-18
```
