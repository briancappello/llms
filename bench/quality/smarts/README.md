# Smarts probe: a quick, partly subjective quality check

Goal: compare served models on the balance of **speed, smarts and resource use** for the user's
use case (deep-context agentic coding). This probe is the "smarts" leg. It is small and quick:
8 prompts, one run each, read by an agent. Directional, not a benchmark. For depth, use the
design-task suite in `../design/` (hidden tests, mutants) and `../toolcall.py`.

The living comparison table is `results/model-comparison.md`. Add every new model or config there.

## Files

| file | what |
|---|---|
| `prompts.json` | the 8 prompts (ids `p1-duration` .. `p8-design`) and their kind |
| `run.py MODEL` | sends each prompt through llama-swap with only `model` + the message, so the model's configured defaults apply (sampler, reasoning effort); no `max_tokens`; one at a time; resumable; writes `results/quality/smarts/<date>/MODEL.json` (content, reasoning, usage, timings, wall time) |
| `compare_html.py DIR MODEL...` | one self-contained HTML page: each prompt, then every model's answer side by side (Markdown rendered, score from scores.md, thinking collapsed); serve with `python3 -m http.server 8765 --bind 127.0.0.1 --directory DIR` |
| `grade.py DIR MODEL...` | runs the two code tasks against fixed tests: `p1-duration` (20 checks: 8 valid inputs, 12 that must raise ValueError) and `p3-lru` (9 checks incl. a 20,000-op random trace against a reference). Executes model code: only for your own models |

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
