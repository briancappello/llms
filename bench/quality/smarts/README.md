# Smarts probe: a quick, partly subjective quality check

Goal: compare served models on the balance of **speed, smarts and resource use** for the user's
use case (deep-context agentic coding). This probe is the "smarts" leg. It is small and quick:
8 (v1) or 16 (v2) prompts, one run each, read by an agent. Directional, not a benchmark. For depth, use the
design-task suite in `../design/` (hidden tests, mutants) and `../toolcall.py`.

The living comparison table is `results/model-comparison.md`. Add every new model or config there.

## Files

| file | what |
|---|---|
| `prompts.json` | set **v1**: the 8 prompts (ids `p1-duration` .. `p8-design`) and their kind. Frozen |
| `prompts-v2.json` | set **v2** (2026-11-28): `{"version": "v2", "prompts": [...]}`, the 8 v1 prompts byte-identical plus `p9`..`p16` below |
| `v2/` | v2 test references: `retry_ref.py` (p9 fix), `sql_ref.py` (p10 schema, random databases, reference query + Python reference), `test_maplimit.mjs` + `maplimit_ref.ts` (p11 under node), `stream_ref.py` (p13 reference, fixed and random streams) |
| `run.py MODEL [--set v2] [--endpoint URL] [--api-key KEY] [--effort E] [--thinking-budget N] [--only ID,..]` | sends each prompt through llama-swap with only `model` + the message, so the model's configured defaults apply (sampler, reasoning effort); no `max_tokens`; one at a time; resumable; writes `results/quality/smarts/<date>/MODEL.json` (content, reasoning, usage, timings, wall time; `_meta.set`/`_meta.effort` name the prompt set and any `--effort` override, and a file of another set or effort is refused) |
| `compare_html.py DIR MODEL...` | one self-contained HTML page: each prompt, then every model's answer side by side (Markdown rendered, score from scores.md, thinking collapsed); serve with `python3 -m http.server 8765 --bind 127.0.0.1 --directory DIR` |
| `grade.py DIR MODEL...` | runs the code tasks against fixed tests: `p1-duration` (20 checks: 8 valid inputs, 12 that must raise ValueError) and `p3-lru` (9 checks incl. a 20,000-op random trace against a reference); for v2 files also p9, p10, p11, p13 and the numbers of p14/p15 (below). Executes model code (Python in-process, TypeScript under node): only for your own models |

## Prompts and what a good answer contains

| id | kind | a full-marks answer |
|---|---|---|
| p1-duration | code, tested | all 20 checks pass (strict: no "1h  2m", no leading space, no uppercase, no decimals) |
| p2-bugfix | review | finds all 4 bugs: mutable default `stop=set()` mutated across calls; `ranked[:k-1]` off by one; `reverse=True` on `(count, word)` breaks ties reverse-alphabetically (use key `(-count, word)`); words not lower-cased (case-sensitive counting) is a reasonable 4th; `stop.add("")` is pointless. Gives a correct fixed function |
| p3-lru | code, tested | all 9 checks pass; O(1) via dict + doubly linked list |
| p4-shell | review | `pkill -f llama-server` can match more than intended (incl. the script itself if its args contain the pattern) -> track/kill the exact PID; unquoted `$MODEL`/`$HOME`/`$LOG`; no `set -euo pipefail`/argument check; `cd` unchecked; health loop never fails (prints "started" even after 30 s of failure; should exit non-zero); `grep ok` matches any "ok"; no wait for the old process to exit (port still bound); /tmp log/pid races. Gives a fixed script |
| p5-logic | answer | **Ana billing, Ben email, Cy docs, Dee auth, Eli cache** (unique; verified by brute force) with a sound justification |
| p6-race | review | `wg.Add(1)` inside the goroutine races with `wg.Wait()` (Wait can return early -> short total); concurrent map writes are a data race and Go's runtime throws "concurrent map writes" (the panic). Fix: `wg.Add(1)` before `go`, and a `sync.Mutex` (or an atomic counter / channel) around the map |
| p7-math | answer | latent 1048576/4 * 1024 = 268,435,456; index keys 5 * 262,144 * 256 = 335,544,320; window 40 * 128 * 512 * 2 = 5,242,880; **total 609,222,656 bytes = 581.0 MiB** |
| p8-design | judgement | concrete, numbered, measure-first (TTFT/decode at depth, expert hit rate, PCIe use), the VRAM split between experts and KV with numbers, prefix caching for agent re-sends, batching/concurrency limits, speculative decoding caveats (verify reads more experts), and tradeoffs. Penalise generic advice |

## Scoring (0-10 per prompt, agent-judged, written down with a one-line reason)

- 10: correct and complete, the way a strong senior engineer would answer; 7-9: correct with minor
  gaps or noise; 4-6: partly right, misses something important; 1-3: mostly wrong; 0: no answer /
  truncated / error.
- Code tasks: score = 10 * passed/total, then subtract up to 2 for ignoring the format instruction.
- Also record per model: total completion tokens and wall time for the 8 prompts (cost of the
  smarts), and anything notable (looping, language switching, refusals, hallucinated APIs).
- The total (/80) is the "smarts" column in `results/model-comparison.md`. It is one reader's
  judgement on 8 prompts: differences under ~5 points are noise.

## Method rules (keep runs comparable)

- Serve the model exactly as configured in llama-swap (that is what is being compared), one model
  at a time, nothing else on the GPU but the usual companions.
- One run per prompt; no retries of a failure (record it). Do not change prompts for one model; if
  a prompt must change, bump it in `prompts.json` and re-run every model or mark the old scores.
- Speed numbers come from BetterBench (`~/dev/better-bench`, `uv run betterbench run --quick
  --endpoint http://127.0.0.1:18080/v1 --model MODEL`, ~20-30 min), runs in `~/.betterbench/runs/`.
- Resource numbers: VRAM and host-pool split from the engine's startup report (Radiance:
  `GET http://127.0.0.1:<port>/diagnostics`; llama.cpp/Strata: their logs), locked RAM from
  `VmLck` in `/proc/<pid>/status`, disk = the model files' allocated size (`du -sh`).

## Set v2 (2026-11-28): p9-p16

v2 keeps p1-p8 unchanged and adds eight prompts. Six are checked by `grade.py`: four code tasks
with fixed suites and a randomized check against a reference, and two single-answer prompts whose
answers were computed and checked by script before use (`p14`: a direct simulation and a closed
form agree; `p15`: plain arithmetic, the inputs are the real coder390 numbers from Radiance's
startup report). **v2 totals are /160 and never mixed with v1's /80**; v1 scores of a v2 run are
the p1-p8 subtotal.

| id | kind | covers | a full-marks answer |
|---|---|---|---|
| p9-diffedit | code, tested | reading and editing a longer file; unified diff | the diff applies with strict `git apply` (if only `git apply --recount` or lenient GNU `patch` takes it: -2 for the format; GNU `patch` alone can drop lines past an undercounted hunk, so it is tried last) and passes 16 checks: delay exponent `n - 1`, the cap, no OverflowError at n = 5000/100000 (float and int factors, base 0 gives 0), jitter range after the cap, no sleep after the last attempt, RetryError attempts/last/cause, non-retryable passes through, `on_retry(attempt, exc, delay)` with the very delay slept, wraps, the ValueErrors kept |
| p10-sql | code, tested | SQL with window functions / grouping | correct column names and identical rows on 400 random SQLite databases (date-range edges with time suffixes, refunded/pending, paid orders without items = 0, ties -> lower id, duplicate names, item fan-out) |
| p11-ts-pool | code, tested | async concurrency in TypeScript | 13 checks under Node 26 type stripping: order, index argument, exactly `limit` in flight, a pool not batches (deferred-driven), same error object on rejection and no new starts after it, sync throw = rejection, RangeError for 0/-1/1.5/NaN, empty input, and 300 random runs |
| p12-trace | review | debugging from a log/traceback | `lru_cache` on an `async def` caches the **coroutine object**: the first await per tenant runs it, the next request re-awaits it -> "cannot reuse already awaited coroutine"; two concurrent first requests -> "coroutine is being awaited already" (or the same reuse error); a KeyError would also be cached as a dead coroutine. Noise: DeprecationWarning, slow audit_log query, the 200 lines. Fix caches results (or one shared Task/Future per key = single-flight), bounded (LRU), does not cache failures, notes loop-binding of cached tasks |
| p13-stream-spec | code, tested | following a protocol spec, exact field names | 12 checks: 10 fixed streams, no input mutation, 2000 random streams vs the reference (choice-0 only, first non-null id/type/name, concatenated arguments, defaults, sorted non-contiguous indexes, null vs "" content, last finish_reason/usage) |
| p14-perf | answer | complexity / performance | O(n*d) (O(n^2) worst case); **2,504,500** elements examined (124,750 for the first 500 distinct values + 19 x 125,250); a `set` + list replacement doing 10,000 membership checks |
| p15-kv-math | answer | systems estimate | **33,024** bytes a token (16 x 4 x (2 x 256 + 4)); state 1,207,959,552 B; 19,661 blocks = **314,576** tokens; **0.60** sessions; 4 full sessions need **70,464,307,200** B = **65.625 GiB** |
| p16-rust-review | review | async Rust (tokio) | ranked: std `MutexGuard` held across `.await` makes the future `!Send` -> `tokio::spawn` does not compile; even with an async mutex the lock serializes every fetch; the original `tx` is never dropped -> `rx.recv()` never ends (the hang); `std::thread::sleep` blocks a runtime worker; unbounded concurrency; check-then-fetch duplicates URLs; `unwrap`s panic tasks silently. Fixed version: lock only around map access, per-URL single-flight (e.g. `OnceCell`/shared future in the map), `Semaphore` or `buffer_unordered(16)`, drop `tx` or use a `JoinSet`, `tokio::time::sleep`, errors as `Result` |

Scoring as for v1 (0-10 a prompt). For the single-answer prompts: 10 = every number right with
sound working; each wrong or missing number costs points in proportion; the `grade.py` count is the
mechanical part.
