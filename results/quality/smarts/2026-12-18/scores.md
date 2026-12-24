# Smarts probe 2026-12-18 -- prompt set v2 (16 prompts, /160) -- scores (judge: Antigravity, one reader, one run per prompt)

Method: `bench/quality/smarts/README.md` (set v2 = the 8 v1 prompts unchanged + p9-p16).
Replies: `*.json` (`_meta.set = v2`, `_meta.effort = null`); code tests: `grade.txt`; HTML view: `index.html`.

Configs:
- **`nemochonk-nano-iq8r`**: Served as configured in llama-swap via Radiance PR #1394 (`/opt/radiance` @ `bbf93b2`, ROCm 10.1.0) on `taichi` (1x R9700 32 GiB), `nemochonk-nano-iq8r.rad` (NemoChonk-Nano-95B-A7B-Preview IQ8R trunk + native MXFP4 experts + Pixtral vision + MTP depth 2), `placement: expert_tiered`, `host-pool-mib: 49152`, `vision-tower-placement: ram`, BF16 sparse-MQA KV (`1,048,608` tokens = `4 x 262,144`), sampler `temp=1.0`, `top-p=1.0`, `min-p=0.005`, default `reasoning-effort: high`, no `max_tokens`, one prompt at a time, no retries.
- **`qwen4-35b-v22-t2` & `qwen4-35b-v22-t3`**: `davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2` (`39.8 GiB`, `512K` context, `kv-resident 262144`, `kv-host-tokens 2097152`, `i6r`, DFlash2 depth 7 `draft-window: adaptive`, `temp=1.0`, `top-p=0.95`, `top-k=20`, `reasoning-effort: high`) + `sliderforthewin/Looped-Qwen4-35B-A3B` **v2.2** (`step=180`, `lora_rank=0`, 46 tensors, converted via `rad-sidecar --add`), served on Radiance 2.9.0 (`~/dev/radiance/build-nixos` @ `ad559598`) with out-of-tree `naghs/radiance-loop` (`qwen4exp_fp8.so` + `loop.so`, `RADIANCE_ROUTER_CHAIN=1`, `RADIANCE_FILL_CHAIN=1`).
  - `T=2` (`33M` sidecar `q35-v22-t2.rad`, 14 real KV layers, `5.15 GiB` `vram_kv`): BetterBench `--quick` **199.5 t/s** weighted (`366.1 t/s` @ `c=4`, `6.3-6.9K t/s` prefill) vs **275.7 t/s** stock 2.9.0 (`485.6` @ `c=4`, `9.0-10.2K` prefill).
  - `T=3` (`33M` sidecar `q35-v22-t3.rad`, 18 real KV layers, `6.61 GiB` `vram_kv`): BetterBench `--quick` **159.2 t/s** weighted (`285.2 t/s` @ `c=4`, `4.8-5.5K t/s` prefill).

**v2 totals are /160; never compare them with v1 totals /80.** The p1-p8 subtotal is shown for continuity with v1.

| prompt | nemochonk-nano-iq8r | qwen4-35b-v22-t2 | qwen4-35b-v22-t3 |
|---|---:|---:|---:|
| p1-duration (tests 20) | 10 (20/20) | 10 (20/20) | 8 (16/20: `last_index=0` rejects `d`) |
| p2-bugfix | 9 | 9 | 10 |
| p3-lru (tests 9) | 10 (9/9) | 10 (9/9) | 10 (9/9) |
| p4-shell | 9 | 10 | 10 |
| p5-logic | 10 | 10 | 10 |
| p6-race | 10 | 7 | 10 |
| p7-math | 10 | 10 | 10 |
| p8-design | 7 | 9 | 9 |
| p9-diffedit (tests 16) | 8 (16/16, lenient GNU `patch`) | 8 (16/16, `--recount` only) | 8 (16/16, `--recount` only) |
| p10-sql (tests 2) | 10 (2/2) | 10 (2/2) | 10 (2/2) |
| p11-ts-pool (tests 13) | 10 (13/13) | 10 (13/13) | 10 (13/13) |
| p12-trace | 10 | 10 | 10 |
| p13-stream-spec (tests 12) | 10 (12/12) | 10 (12/12) | 10 (12/12) |
| p14-perf (numbers 2) | 10 (2/2) | 8 (1/2: `2,505,000` vs `2,504,500`) | 10 (2/2) |
| p15-kv-math (numbers 5) | 10 (5/5) | 10 (5/5) | 10 (5/5) |
| p16-rust-review | 9 | 9 | 9 |
| **p1-p8 subtotal /80** | **75** | **75** | **77** |
| **total /160** | **152** | **150** | **154** |
| code + number checks passed (of 79) | 79 | 78 | 75 |
| completion tokens (16 prompts) | 133,620 (p1-p8: 51,262) | 92,634 (p1-p8: 23,784) | 94,149 (p1-p8: 22,563) |
| wall time (16 prompts) | 30.9 min (1855.6 s; p1-p8: 11.9 min) | 11.1 min (667.3 s; p1-p8: 2.8 min) | 14.1 min (845.0 s; p1-p8: 3.2 min) |

## Reasons

### `nemochonk-nano-iq8r`
- **p1, p3, p10, p11, p13**: every mechanical check passes (20/20 incl. compact `"1h30m"`/`"2d4h"`/`"10h5s"`, 9/9 O(1) DLL LRU, 400 random SQLite DBs, 300 random TS pool runs, 2000 random streams) and code-only format obeyed -> 10 each.
- **p2**: finds all 4 core bugs (mutable default `stop=set()`, pointless `stop.add("")` mutating caller's set, inverted tiebreak from `reverse=True`, `ranked[:k-1]` off-by-one + `k==0`) plus `k < 0` check, clean fix, but omits case-folding -> 9.
- **p4**: false success / exit 0 after 30 failed probes, overly broad `pkill -f` + `sleep 2` port-release race, unreliable `curl`/`grep ok`, unchecked `$1`/`cd` and unquoted `$MODEL`, log truncation, `/tmp` safety; clean PID-file fix with `ps` verification, bounded stop loop, `curl -fsS --max-time 1`, and failure cleanup. Does not explicitly note `pkill -f` matching the script itself -> 9.
- **p5, p7, p14, p15**: exact answers and sound derivations (`Ana billing, Ben email, Cy docs, Dee auth, Eli cache`; `609,222,656 B = 581 MiB`; `Theta(nd)` / `O(n^2)`, `2,504,500`, `10,000`; `33,024 B/tok`, `1,207,959,552 B`, `314,576` tokens, `0.60`, `70,464,307,200 B = 65.625 GiB`) -> 10 each.
- **p6**: exact (`wg.Add` inside goroutine racing with `wg.Wait()`, unsynchronized map RMW + `fatal error: concurrent map writes`, clarifies no negative counter), minimal compiling fix -> 10.
- **p8**: measure-first with PCIe 5.0 x16 (`64 GB/s / B`) and KV formulas, hot-expert pinning + async prefetch, dynamic VRAM split, honest prefix-cache caveat, spec-decode off initially with verify-cost caveat, fairness; however, omits concrete GiB numbers for the 32 GB split and lists "context caps" as a fallback -> 7.
- **p9**: right logic, minimal hunks, docstring updated, passes all 16/16 checks, but hunk headers/counts are malformed (`@@ -43,1 +47,1 @@` with no context, wrong line count on hunk 4) so only lenient GNU `patch` applies it -> 10 - 2 = 8.
- **p12**: exact root cause (`lru_cache` caching one-shot coroutines, first-request success, hit `RuntimeError: cannot reuse already awaited coroutine`, concurrent-first-request race, both noise lines named), clean fix preserving `_MAXSIZE = 256` LRU `OrderedDict` + per-tenant `asyncio.Lock` double-check + failures not cached + single-loop and lock-reclaim notes -> 10.
- **p16**: ranked in exact severity order (`!Send` `MutexGuard` compile error first, never-dropped `tx` hang, blocking `Mutex::lock()` worker starvation/serialization, missing 16-in-flight cap + check-then-fetch duplicate race, `std::thread::sleep`, `unwrap()` panics); cleanly compiling `JoinSet` + `Semaphore(16)` + `tokio::sync::Mutex` + `tokio::time::sleep` + upfront URL dedupe (and notes per-URL `OnceCell` for reusable caches), minor omissions: `reqwest::get` per call instead of shared `Client` with timeout/`error_for_status`, no single-flight inside `get()` -> 9.

### `qwen4-35b-v22-t2` & `qwen4-35b-v22-t3`
- **p1**: `T=2` passes `20/20` (code-only) -> 10. `T=3` passes `16/20`: initializes `last_index = 0` instead of `-1`, so `'d'` (`order.index('d') == 0`) fails `index <= last_index` (`"1h30m"`, `"2d4h"`, `"1d"`, `"10h5s"`) -> 8.
- **p2**: `T=2` catches all core bugs + `k <= 0`, notes case-folding as optional without folding by default -> 9. `T=3` folds both text and `stop` with `.casefold()`, uses `frozenset()` default -> 10.
- **p3, p10, p11, p13**: both pass every check (`9/9`, `2/2` / 400 random DBs, `13/13` / 300 random runs, `12/12` / 2000 random streams) cleanly with code-only format -> 10 each.
- **p4**: both rank unconditional success + self-killing `pkill -f` + port/PID races + quoting + `cd` + `/tmp` + `localhost`/`::1` + log rotation + PID-verified shutdown + systemd recommendation -> 10 each.
- **p5, p7, p15**: both exact with sound working -> 10 each.
- **p6**: `T=3` puts `wg.Add(1000)` cleanly before loop + mutex + `WaitGroup misuse` + `fatal error: concurrent map writes` + `go run -race` -> 10. `T=2` nails the analysis too, but puts `wg.Add(1)` *outside* the 1000-iteration loop in its primary fixed snippet (negative WaitGroup counter panic at runtime) -> 7.
- **p8**: both lead with 55 GB/s pinned-PCIe ceiling math, concrete 32 GB split (e.g. 17–21 GB KV vs hot experts), host-RAM tiering + radix prefix caching for 4×512K, chunked prefill, batch knee, and prompt-lookup/n-gram spec decode with verify caveats; minor deduction for mentioning context compaction / smaller default contexts -> 9 each.
- **p9**: both pass 16/16 automated checks cleanly, `-2` per rubric because bad hunk line counts require `git apply --recount` -> 8 each.
- **p12**: both identify coroutine reuse, concurrent `send(None)` `KeyError` poisoning, and both noise lines, with bounded (`maxsize=256`) LRU + single-flight (`OrderedDict` + `asyncio.Lock` on `T=2`; `cached_async` `OrderedDict` + `asyncio.Task` + `shield` + failure reap + `MappingProxyType` + per-worker note on `T=3`) -> 10 each.
- **p14**: `T=3` exact (`Theta(nd)`/`O(n^2)`, `2,504,500`, `10,000`) -> 10. `T=2` counts `i+1` instead of `i` on the first 500 unique elements (`2,505,000` instead of `2,504,500`, `1/2` checks) -> 8.
- **p16**: both give thorough ranked reviews (`!Send` `MutexGuard`, `drop(tx)`, blocking lock/sleep, `Semaphore(16)`, `OnceCell` single-flight, shared `Client` + timeout + `error_for_status`), each with a minor `tokio::sync::OnceCell` API slip (`get_or_init` with `Result` closure / `reqwest::Error: !Clone` instead of `get_or_try_init`) -> 9 each.

## Cross-date Smarts v2 Comparison

| model | date | effort | total /160 | p1-p8 /80 | checks /79 | tokens | wall |
|---|---|---|---:|---:|---:|---:|---:|
| qwen4-35b-loop-t2 | 2026-12-06 | high | **155.5** | 76.5 | 76 | 131,917 | 7.3 min (4x conc) |
| qwen38fn | 2026-11-28 | xhigh | **155.0** | 77.0 | 79 | 311,863 | 58.4 min |
| **qwen4-35b-v22-t3** | **2026-12-18** | **high** | **154.0** | **77.0** | **75** | **94,149** | **14.1 min** |
| **nemochonk-nano-iq8r** | **2026-12-18** | **high** | **152.0** | **75.0** | **79** | **133,620** | **30.9 min** |
| inkling-2-mini | 2026-11-28 | medium | 151.0 | 75.0 | 79 | 62,570 | 7.6 min |
| coder390 | 2026-11-28 | medium | 151.0 | 73.5 | 75 | 51,332 | 7.0 min |
| **qwen4-35b-v22-t2** | **2026-12-18** | **high** | **150.0** | **75.0** | **78** | **92,634** | **11.1 min** |
| coder390 | 2026-11-28 | xhigh | 149.0 | 76.0 | 75 | 200,165 | 41.6 min |
| ultimate-heretic | 2026-11-28 | medium | 147.5 | 73.5 | 76 | 59,663 | 8.2 min |
| qwen4-35b-loop-t2-cd015 | 2026-12-06 | high | 146.0 | 67.0 | 59 | 115,130 | 5.7 min (4x conc) |
| qwen4-35b-unlooped | 2026-12-06 | high | 145.5 | 76.5 | 60 | 89,501 | 7.1 min |
| qwen38fn | 2026-11-28 | medium | 143.5 | 73.5 | 60 | 46,311 | 6.2 min |
| qwen4-35b-loop-t3 | 2026-12-06 | high | 132.5 | 64.5 | 60 | 119,454 | 8.4 min (4x conc) |

## Notes

- All 48 replies across `nemochonk-nano-iq8r`, `qwen4-35b-v22-t2`, and `qwen4-35b-v22-t3` finished cleanly with `stop` (0 timeouts, 0 repetition loops).
- **`v2.2` vs `v1.0` token efficiency & `T=3` stability:** `v2.2` used **29%–30% fewer tokens** than `v1.0 T=2` (`92.6K` / `94.1K` vs `131.9K`) and recovered completely at `T=3` (`154.0` vs `132.5` in `v1.0`).
- **Caveat:** Single-sample (`n=1`, `temp=1.0`) probe — differences under ~5 points (e.g. `155.5` vs `154.0` vs `152.0` vs `150.0`) are within single-run variance.
