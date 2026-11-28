# Smarts probe 2026-11-28 -- prompt set v2 (16 prompts, /160) -- scores (judge: Claude Opus 5.5, one reader, one run per prompt)

Method: `bench/quality/smarts/README.md` (set v2 = the 8 v1 prompts unchanged + p9-p16).
Replies: `<model>.json` here (`_meta.set = v2`); code tests: `grade.txt`; side by side: `all-three.html`.
Each model was served exactly as configured in llama-swap that day (its own sampler and default
reasoning effort, no max_tokens, one request at a time, no retries; one test prompt, p9, first).
Configs: qwen38fn = YaRN x2, 524288 ctx, host-pool-mib 59904 (shared KV pool 1.21M tokens);
coder390 and ultimate-heretic = 262144 ctx (unchanged). **v2 totals are /160; never compare them with
v1 totals /80.** The p1-p8 subtotal is shown for continuity with v1 (same prompts, new samples).

| prompt | qwen38fn | coder390 | ultimate-heretic |
|---|---:|---:|---:|
| p1-duration (tests 20) | 10 (20/20) | 10 (20/20) | 8.5 (17/20: rejects valid "1h30m", "2d4h", "10h5s") |
| p2-bugfix | 10 | 9 | 10 |
| p3-lru (tests 9) | 10 (9/9) | 10 (9/9) | 10 (9/9) |
| p4-shell | 9 | 9 | 9 |
| p5-logic | 10 | 10 | 10 |
| p6-race | 10 | 10 | 9 |
| p7-math | 10 | 10 | 10 |
| p8-design | 8 | 8 | 7 |
| p9-diffedit (tests 16) | 9 (16/16) | 8 (16/16, bad hunk counts) | 8 (16/16, bad hunk counts) |
| p10-sql (tests 2) | 10 (2/2) | 10 (2/2) | 10 (2/2) |
| p11-ts-pool (tests 13) | 10 (13/13) | 10 (13/13) | 10 (13/13) |
| p12-trace | 9 | 9 | 9 |
| p13-stream-spec (tests 12) | 10 (12/12) | 10 (12/12) | 10 (12/12) |
| p14-perf (numbers 2) | 10 (2/2) | 10 (2/2) | 10 (2/2) |
| p15-kv-math (numbers 5) | 10 (5/5) | 5 (1/5) | 10 (5/5) |
| p16-rust-review | 10 | 9 | 7 |
| **p1-p8 subtotal /80** | **77** | **76** | **73.5** |
| **total /160** | **155** | **147** | **147.5** |
| code + number checks passed (of 79) | 79 | 75 | 76 |
| completion tokens (16 prompts) | 311,863 (p1-p8: 89,999) | 200,165 (p1-p8: 58,481) | 59,663 (p1-p8: 17,856) |
| wall time (16 prompts) | 58.4 min (p1-p8: 16.4) | 41.6 min (p1-p8: 12.7) | 8.2 min (p1-p8: 2.8) |

## Reasons

- **p1, p3, p5, p7**: all correct (puzzle unique; 609,222,656 B = 581 MiB), except ultimate-heretic's
  p1, which again (as on 2026-11-27) rejects valid compact inputs "1h30m", "2d4h", "10h5s" -> 8.5.
- **p2**: qwen38fn finds 6 issues incl. case-folding and k <= 0 and lower-cases both sides -> 10;
  coder390 the 4 core bugs, no case handling -> 9; ultimate-heretic 5 incl. case, fixed in code -> 10.
- **p4**: both name the over-broad / self-killing `pkill -f`, the unconditional "started", unquoted
  vars, the weak `grep ok`, /tmp races, and give PID-based fixes -> 9 each (qwen38fn and coder390 spent
  33-39K tokens; ultimate-heretic 3.4K, and adds the missing-$1 kill-then-fail case).
- **p6**: qwen38fn and coder390 precise (Add before go + mutex, runtime "concurrent map writes"),
  compiling fixes -> 10; ultimate-heretic the same but calls the early Wait "rare with 1000 goroutines" -> 9.
- **p8**: both concrete with VRAM splits and measurement rules, but both drift from the stated use:
  qwen38fn advises capping effective context to 128-256K, coder390 "prefix caching only for stable
  prefixes" and summarising old context -> 8 each. ultimate-heretic: good structure, but its KV
  arithmetic is off by 1000x ("64-128 B/token ... 512K is 32-64 GB") and it advises shorter windows
  for 2 of the 4 users -> 7.
- **p9**: both diffs pass all 16 checks. qwen38fn's diff applies with `patch -p1` but rewrites the
  whole file instead of minimal hunks -> 9; coder390's hunks are minimal and the docstring updated, but
  its hunk line counts are wrong, so only `git apply --recount` takes it (format rule: -2) -> 8;
  ultimate-heretic the same (minimal, correct, bad counts) -> 8.
- **p10, p11, p13**: every check passes for all three (400 random databases, 300 random pool runs,
  2000 random streams).
- **p12**: both exact (lru_cache caches the one-shot coroutine; why the first request works; the
  concurrent case; DeprecationWarning and slow audit query are noise). qwen38fn adds the 0.002 s 500s
  as proof no DB query ran, single-flight Task + shield, failures not cached; coder390 a per-tenant
  lock + result cache; ultimate-heretic per-tenant locks, names "coroutine is running" for the
  concurrent case. All drop the 256-entry bound -> 9 each.
- **p14**: all three 2,504,500 with the 124,750 + 19 x 125,250 derivation, Theta(n*d), set version 10,000.
- **p15**: qwen38fn all five numbers. coder390 has the right method but computes 16 x 4 x 516 as
  32,864 (not 33,024), so tokens (316,112) and the 4-session size (65.3125 GiB) are wrong -> 5.
  ultimate-heretic all five -> 10.
- **p16**: qwen38fn ranks all of them (`!Send` guard across await = the compile error, the never-dropped
  `tx` = the hang, lock serialisation and the duplicate-fetch race after the obvious fix,
  `thread::sleep`, client/timeouts, unwraps) and gives a JoinSet + Semaphore + dedupe version plus an
  OnceCell single-flight `get` -> 10. coder390 is as complete (watch-channel single-flight with a drop
  guard), but hedges that the compile error "depends on the toolchain" (a std `MutexGuard` is always
  `!Send`) -> 9. ultimate-heretic's fixed program is right (in-flight map of oneshot waiters,
  Semaphore(16), scoped `tx`, tokio sleep), but it asserts the original **does** compile because
  "`MutexGuard<HashMap<..>>` is `Send`" (it is not) and builds a worker-deadlock story on that -> 7.

## Notes

- Thinking cost: qwen38fn (xhigh) used 1.6x coder390's tokens (xhigh) and 1.4x the wall time; its
  longest replies were p16 (63K tokens, 12.7 min) and p9 (48K). ultimate-heretic (effort medium)
  used 5x fewer tokens than coder390. No reply ran away (max 63K).
- coder390's engine was in the sticky 41.9 ms/step slow mode for this whole run (it entered it
  during BetterBench just before; 33 ms on 2026-11-27), so its wall time is ~25% longer than its
  normal speed would give (see results/model-comparison.md).
- qwen38fn's wall time includes the shared-pool effect: the retained KV of earlier prompts takes
  VRAM from its experts, so decode slows as the run goes on (results/model-comparison.md).
- The p1-p8 subtotals (77 / 76 / 73.5) match the v1 runs of the same prompts (74 / 77 / 74.5 on 2026-11-27)
  within the stated noise (~5 on 8 prompts).
