# Smarts probe 2026-11-27 -- scores (judge: Claude Opus 5.5, one reader, one run per prompt)

Method: `bench/quality/smarts/README.md`. Replies: `<model>.json` here; code tests: `grade.txt`.
Each model served exactly as configured in llama-swap that day (its own sampler and default
reasoning effort; no max_tokens). Directional: differences under ~5/80 are noise.

| prompt | ds41-coder192 | ds41 | coder-3.8fn | fn-uncensored-rtn |
|---|---:|---:|---:|---:|
| p1-duration (tests 20) | 10 (20/20) | 10 (20/20) | 10 (20/20) | 10 (20/20) |
| p2-bugfix | 9 | 9 | 9 | 10 |
| p3-lru (tests 9) | 10 (9/9) | 10 (9/9) | 10 (9/9) | 10 (9/9) |
| p4-shell | 8 | 8 | 10 | 9 |
| p5-logic | 10 | 10 | 10 | 10 |
| p6-race | 6 | 9 | 7 | 10 |
| p7-math | 10 | 10 | 10 | 6 |
| p8-design | 7 | 6 | 8 | 9 |
| **total /80** | **70** | **72** | **74** | **74** |
| completion tokens (8 prompts) | 80,385 | 40,690 | 448,532 (54,787 without p6) | 98,985 |
| wall time (8 prompts) | 36.9 min | 18.6 min | 59.6 min (11.3 without p6) | 20.3 min |

## Reasons

- **p1, p3, p5**: every model fully correct (all tests pass; puzzle solved with sound reasoning).
- **p2**: all find the mutable default, `stop.add`, reverse tie order, `k-1`. fn-uncensored-rtn also
  fixes case sensitivity in the code (the others only mention it) -> 10; others 9.
- **p4**: all find the unconditional "started", unquoted vars, missing `set -e`, weak health check.
  coder-3.8fn: names the self-kill risk of `pkill -f`, refuses to guess with several untracked
  servers, checks the port before starting, exits non-zero on every failure -> 10. fn-uncensored-rtn:
  self-kill named, IPv6 localhost note, thorough -> 9. ds41-coder192 and ds41: solid PID-based fix but
  miss the self-kill case (ds41-coder192's fallback still kills any llama-server) -> 8.
- **p6**: fn-uncensored-rtn: precise, quotes the real runtime messages, correct compiling fix -> 10.
  ds41: correct diagnosis and fix, but hedges ("if the map is not thread-safe", "depending on the
  implementation") -> 9. coder-3.8fn: the answer is a clean 10, but it got there through a
  **393,745-token degenerate loop** ("There is `stdatomic`?" repeated ~1.2M characters, 48 min) that
  Strata's reasoning budget cut off -> 7 (reliability). ds41-coder192: right diagnosis, but the fix
  calls `mutex.lock()` / `mutex.unlock()` (lowercase: does not compile), drops package/imports, and
  the prose drifts language-generic ("tasks", `fetch_add`), after 25,914 tokens -> 6.
- **p7**: correct 609,222,656 bytes / 581 MiB from three models. fn-uncensored-rtn adds the three
  right terms to a wrong total (609,223,104) while still printing 581 MiB -> 6.
- **p8**: fn-uncensored-rtn: most concrete (bottleneck classes, budget formulas, two VRAM splits with
  numbers, expert-overlap batching) -> 9. coder-3.8fn: tight, concrete numbers, sensible order -> 8.
  ds41-coder192: good, measure-first, but assumes KV dominates (not true for this compressed-KV
  family) -> 7. ds41: generic, and advises capping users at 64-128K -- against the stated use -> 6.

## Notes

- ds41 (Strata) runs 5 of 6 experts a token ("faster mode") -- as configured; ds41-coder192 runs 6.
- Reasoning effort: DeepSeek models at their default `high`; Qwen Flash-Next models at `xhigh`.
- ds41 thought about half as much as ds41-coder192 at the same nominal effort (1 sample a prompt).
- Thinking cost is part of the comparison: ds41 reached the same answers with half the tokens.
