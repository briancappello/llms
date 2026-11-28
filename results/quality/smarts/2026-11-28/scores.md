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
| p9-diffedit (tests 16) | 9 (16/16) | 10 (16/16) | 8 (16/16, bad hunk counts) |
| p10-sql (tests 2) | 10 (2/2) | 10 (2/2) | 10 (2/2) |
| p11-ts-pool (tests 13) | 10 (13/13) | 10 (13/13) | 10 (13/13) |
| p12-trace | 9 | 9 | 9 |
| p13-stream-spec (tests 12) | 10 (12/12) | 10 (12/12) | 10 (12/12) |
| p14-perf (numbers 2) | 10 (2/2) | 10 (2/2) | 10 (2/2) |
| p15-kv-math (numbers 5) | 10 (5/5) | 5 (1/5) | 10 (5/5) |
| p16-rust-review | 10 | 9 | 7 |
| **p1-p8 subtotal /80** | **77** | **76** | **73.5** |
| **total /160** | **155** | **149** | **147.5** |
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
  whole file instead of minimal hunks -> 9; coder390's hunks are minimal, the docstring updated, and the
  diff applies with strict `git apply` -> 10 (first scored 8: GNU `patch` rejects one hunk through its
  fuzzing, which the grader then tried first; regraded 2026-11-28, see the effort-medium addendum);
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

## Addendum (same day): qwen38fn and coder390 at reasoning effort **medium**

Same prompts and method, except every request carries `"reasoning_effort": "medium"` (run.py
`--effort medium`; files `qwen38fn-medium.json`, `coder390-medium.json`, `_meta.effort = medium`).
Both from a fresh engine (coder390 at 33.2-33.6 ms/step throughout: no slow mode this time).

**Grader change before scoring:** p9 diffs are now applied with strict `git apply` first, then
`git apply --recount` (-2 format), then GNU `patch` last. GNU `patch` reported success on
coder390-medium's diff while silently dropping the lines past an undercounted hunk (half the edit),
and rejected coder390's valid xhigh diff through fuzzing. Regrading changed one earlier score:
coder390 xhigh p9 8 -> 10 (total 147 -> 149). p14/p15 number matching also accepts "10 000".

| prompt | qwen38fn medium | coder390 medium | (xhigh, above: qwen38fn / coder390) |
|---|---:|---:|---|
| p1-duration (tests 20) | 8.5 (17/20) | 8.5 (17/20) | 10 / 10 |
| p2-bugfix | 10 | 10 | 10 / 9 |
| p3-lru (tests 9) | 10 (9/9) | 10 (9/9) | 10 / 10 |
| p4-shell | 9 | 9 | 9 / 9 |
| p5-logic | 10 | 10 | 10 / 10 |
| p6-race | 10 | 10 | 10 / 10 |
| p7-math | 10 | 10 | 10 / 10 |
| p8-design | 6 | 6 | 8 / 8 |
| p9-diffedit (tests 16) | 0 (diff does not apply cleanly; patched file is a SyntaxError) | 7.5 (15/16, bad hunk counts) | 9 / 10 |
| p10-sql (tests 2) | 10 (2/2) | 10 (2/2) | 10 / 10 |
| p11-ts-pool (tests 13) | 10 (13/13) | 10 (13/13) | 10 / 10 |
| p12-trace | 10 | 10 | 9 / 9 |
| p13-stream-spec (tests 12) | 10 (12/12) | 10 (12/12) | 10 / 10 |
| p14-perf (numbers 2) | 10 (2/2) | 10 (2/2) | 10 / 10 |
| p15-kv-math (numbers 5) | 10 (5/5) | 10 (5/5) | 10 / 5 |
| p16-rust-review | 10 | 10 | 10 / 9 |
| **p1-p8 subtotal /80** | **73.5** | **73.5** | 77 / 76 |
| **total /160** | **143.5** | **151** | 155 / 149 |
| code + number checks passed (of 79) | 60 | 75 | 79 / 79 |
| completion tokens (16 prompts) | 46,311 (p1-p8: 15,018) | 51,332 (p1-p8: 17,143) | 311,863 / 200,165 |
| wall time (16 prompts) | 6.2 min (p1-p8: 2.0) | 7.0 min (p1-p8: 2.5) | 58.4 / 41.6 min |

Reasons (medium):
- **p1**: both now reject the valid compact forms "1h30m", "2d4h", "10h5s" (they require a space or a
  unit order that excludes them), the same slip ultimate-heretic makes at medium -> 8.5 each.
- **p2**: both fix all four core bugs and lower-case the words -> 10.
- **p4**: both name the self-matching `pkill -f`, unchecked `$1`/`cd`, the unconditional "started",
  the port race, `grep ok`; PID-file based fixes -> 9 each.
- **p8**: both lose the thread: qwen38fn sizes "top-8 experts ~26 GB at bf16" and proposes dropping KV
  older than 32-64K; coder390 claims "64 GB/s is plenty for 4 x ~2 GB/token of expert traffic" and
  60-80% KV savings from prefix sharing -> 6 each.
- **p9**: qwen38fn's diff has the right logic but keeps the old `def retry(...)` line as context next to
  the new one, so the patched file does not parse -> 0 (rule: 10 x passed/total). coder390's applies
  only with `--recount`, fails base 0 at n = 5000 (`0 * inf`-style overflow) -> 15/16 - 2 = 7.5.
- **p12**: both precise incl. the concurrent case, noise lines named, and both now keep the 256-entry
  bound (qwen38fn adds a TTL) with per-tenant locks -> 10 each (better than at xhigh).
- **p15**: coder390 gets 33,024 right this time -> 10.
- **p16**: both rank the `!Send` compile error first, then the never-dropped `tx`, `thread::sleep`,
  duplicates, the missing cap; correct fixed programs (OnceCell / per-URL mutex + Semaphore(16) +
  `drop(tx)`) -> 10 each.

Read: at medium both models spend ~4-7x fewer tokens and finish in 6-7 minutes instead of 42-58.
coder390 loses nothing measurable (151 vs 149, noise); qwen38fn loses ~11 points (143.5 vs 155),
mostly from one broken diff (p9) plus p1 and p8. The p1 and p8 drops are shared by both models at
medium, and they match ultimate-heretic's behaviour at its default medium.

## Addendum: is there a level between medium and xhigh? (qwen38fn, same day)

No trained one. The chat template takes only xhigh (default), medium and low: xhigh and low each add
one system sentence, medium adds nothing, and any other word raises (the model card lists the same
three). Radiance's per-request `thinking_token_budget` was tried as the middle: xhigh + 16384 on
p16 only (test prompt, `qwen38fn-xhigh-tb16k.json`). The engine closed the reasoning at 16,385
tokens, but the model went on thinking inside its answer for ~34K more tokens, wrote its own
`</think>`, then answered: 50.5K tokens against 63K uncapped, with the visible reply mostly
reasoning. A bare cap is not a usable middle level on this model; the batch was not run. Not tried:
Qwen's graceful budget (append "Considering the limited time, I have to give the solution based on
the thinking directly now." before `</think>`) and an untrained custom "high" sentence.
Decision (user): qwen38fn's default effort is now **medium** (`reasoning-effort: medium` in
`~/.config/llms/radiance/qwen38fn.yaml`).

## Addendum (same day): inkling-2-mini (Paiton, vLLM) at its default effort **medium**

Served as configured in llama-swap: thinkingmachines/Inkling-2-Mini @7a67ae23 (NVFP4/MXFP8 MoE) +
incoai DFlash2 drafter on Paiton's image `inkling-2-mini-rdna4-v1.2.0` (podman), **fp8 KV**,
max-model-len 524288 (KV 532,025 tokens = 2 x 262K), advertised ctx 262144, server default
`reasoning_effort: medium` (the template's own default is high), sampler = model default (temp 1.0).
One run per prompt, no retries, p9 first as the test prompt. File `inkling-2-mini.json` (`_meta.effort`
= null: no override sent, the server default applied). grade.txt regenerated with all six files; the
five earlier models' lines are unchanged.

| prompt | inkling-2-mini |
|---|---:|
| p1-duration (tests 20) | 10 (20/20) |
| p2-bugfix | 10 |
| p3-lru (tests 9) | 10 (9/9) |
| p4-shell | 9 |
| p5-logic | 10 |
| p6-race | 10 |
| p7-math | 10 |
| p8-design | 6 |
| p9-diffedit (tests 16) | 8 (16/16, applies only with `--recount`) |
| p10-sql (tests 2) | 10 (2/2) |
| p11-ts-pool (tests 13) | 10 (13/13) |
| p12-trace | 9 |
| p13-stream-spec (tests 12) | 10 (12/12) |
| p14-perf (numbers 2) | 10 (2/2) |
| p15-kv-math (numbers 5) | 10 (5/5) |
| p16-rust-review | 9 |
| **p1-p8 subtotal /80** | **75** |
| **total /160** | **151** |
| code + number checks passed (of 79) | 79 |
| completion tokens (16 prompts) | 62,570 (p1-p8: 14,188) |
| wall time (16 prompts) | 7.6 min (p1-p8: 1.6) |

Reasons:
- **p1, p3, p10, p11, p13**: every check passes, each reply only the requested code block. Unlike the
  Qwen models at medium, p1 accepts the compact forms "1h30m", "2d4h", "10h5s".
- **p2**: all four core bugs plus `stop.add("")` mutating the caller's set; lower-cases; `(-count, word)` -> 10.
- **p4**: over-broad `pkill -f`, unconditional "started", kill/restart port race, /tmp paths, unquoted
  vars and unchecked `$1`, weak `grep ok`, PID bookkeeping; PID-file fix that waits for exit -> 9
  (does not name the self-match of `pkill -f`).
- **p5, p7**: correct (puzzle unique; 609,222,656 B = 581 MiB); p5's justification is terse but sound.
- **p6**: `Add` inside the goroutine, map race with the runtime "concurrent map writes", mutex fix and
  an atomic alternative -> 10.
- **p8**: concise and measure-first with PCIe numbers, but no VRAM/KV arithmetic, and it advises capping
  context / sliding windows for the 512K users (the same drift as the Qwen models at medium) -> 6.
- **p9**: right logic (log-space cap check, no sleep after the last attempt, `on_retry` with the slept
  delay), all 16 checks, but hunk counts are off so strict `git apply` rejects it -> 10 - 2 = 8.
- **p12**: exact (cached coroutine, first-request success, the concurrent case, the three noise lines),
  single-flight task with failures not cached; drops the 256-entry bound -> 9.
- **p14, p15**: every number with the working (124,750 + 19 x 125,250; 33,024 B, 314,576 tokens,
  0.60, 65.625 GiB).
- **p16**: all defects (never-dropped `tx` hang, `!Send` guard across `.await`, lock serialisation,
  `thread::sleep`, duplicates, no cap, unwraps/timeouts) and a correct OnceCell + Semaphore(16) +
  JoinSet program, but it ranks the hang above the compile error (the program cannot build) -> 9.

Notes: no reply looped; the longest was p16 (22.4K tokens, 188 s). At 62.6K tokens and 7.6 min it costs
about the same as ultimate-heretic and coder390 at medium, with the best score at medium so far
(151, tied with coder390-medium) and all 79 checks.
