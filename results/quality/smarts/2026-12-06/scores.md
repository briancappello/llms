# Smarts probe 2026-12-06 -- prompt set v2 (16 prompts, /160) -- scores (judge: Antigravity, one reader, one run per prompt)

Method: `bench/quality/smarts/README.md` (set v2 = the 8 v1 prompts unchanged + p9-p16).
Replies: `<model>.json` here (`_meta.set = v2`); code tests: `grade.txt`; side by side: `all-four.html`.
Served via Radiance `feat/looped-qwen4-35b` (`b95e7d66`, built in `~/dev/radiance/build-nixos`) on
`taichi` (R9700 32 GB), model `qwen4-35b-a3b` IQ4R-V4, `max-num-seqs: 4`, `4x512K` (`i6r`,
`kv-resident 262144`, `kv-host-tokens 2097152`, MTP 2), sampler `temp=1.0`, `top-p=0.95`,
`top-k=20`, `presence-penalty=0.0`, `reasoning-effort=high`, no `max_tokens`, no retries.
Adapter: `sliderforthewin/Looped-Qwen4-35B-A3B` (Open-Channel v4). Configs:
- `qwen4-35b-unlooped`: stock unlooped (`conc=1`, wall 7.1 min, sum_wall 427.0 s)
- `qwen4-35b-loop-t2`: `--loop-passes 2 --loop-cd-omega 0.0` (`conc=4`, wall 7.3 min, sum_wall 1289.7 s)
- `qwen4-35b-loop-t2-cd015`: `--loop-passes 2 --loop-cd-omega 0.15 --loop-cd-ref first` (`conc=4`, wall 5.7 min, sum_wall 1180.7 s)
- `qwen4-35b-loop-t3`: `--loop-passes 3 --loop-cd-omega 0.0` (`conc=4`, wall 8.4 min, sum_wall 1480.3 s)
**v2 totals are /160; never compare them with v1 totals /80.** The p1-p8 subtotal is shown for continuity with v1.

| prompt | qwen4-35b-unlooped | qwen4-35b-loop-t2 | qwen4-35b-loop-t2-cd015 | qwen4-35b-loop-t3 |
|---|---:|---:|---:|---:|
| p1-duration (tests 20) | 8.5 (17/20: rejects compact "1h30m", "2d4h", "10h5s") | 8.5 (17/20: rejects compact) | 0 (0/20: omitted `import re` -> NameError) | 8.5 (17/20: rejects compact) |
| p2-bugfix | 10 | 10 | 9 | 9 |
| p3-lru (tests 9) | 10 (9/9) | 10 (9/9) | 10 (9/9) | 10 (9/9) |
| p4-shell | 9 | 10 | 10 | 9 |
| p5-logic | 10 | 10 | 10 | 2 |
| p6-race | 10 | 10 | 10 | 10 |
| p7-math | 10 | 10 | 10 | 10 |
| p8-design | 9 | 8 | 8 | 6 |
| p9-diffedit (tests 16) | 0 (0/16: diff fails to apply) | 10 (16/16: strict `git apply`) | 10 (16/16: strict `git apply`) | 0 (0/16: hunk 2 fails to apply) |
| p10-sql (tests 2) | 10 (2/2) | 10 (2/2) | 10 (2/2) | 10 (2/2) |
| p11-ts-pool (tests 13) | 10 (13/13) | 10 (13/13) | 10 (13/13) | 10 (13/13) |
| p12-trace | 10 | 10 | 9 | 9 |
| p13-stream-spec (tests 12) | 10 (12/12) | 10 (12/12) | 10 (12/12) | 10 (12/12) |
| p14-perf (numbers 2) | 10 (2/2) | 10 (2/2) | 10 (2/2) | 10 (2/2) |
| p15-kv-math (numbers 5) | 10 (5/5) | 10 (5/5) | 10 (5/5) | 10 (5/5) |
| p16-rust-review | 9 | 9 | 10 | 9 |
| **p1-p8 subtotal /80** | **76.5** | **76.5** | **67** | **64.5** |
| **total /160** | **145.5** | **155.5** | **146** | **132.5** |
| code + number checks passed (of 79) | 60 | 76 | 59 | 60 |
| completion tokens (16 prompts) | 89,501 (p1-8: 22,645) | 131,917 (p1-8: 30,604) | 115,130 (p1-8: 31,729) | 119,454 (p1-8: 32,820) |
| wall time (16 prompts) | 7.1 min serial (sum 427.0 s; p1-8: 108.8 s) | 7.3 min @ 4x conc (sum 1289.7 s; p1-8: 330.9 s) | 5.7 min @ 4x conc (sum 1180.7 s; p1-8: 340.7 s) | 8.4 min @ 4x conc (sum 1480.3 s; p1-8: 451.9 s) |

## Reasons

- **p1**: unlooped, t2, and t3 all reject the 3 compact forms (`"1h30m"`, `"2d4h"`, `"10h5s"`) -> 8.5 each; t2-cd015 forgot `import re` (`NameError` on every call) -> 0. All four followed the code-only format.
- **p2**: unlooped and t2 find all 6 bugs (mutable default + caller mutation, dead `stop.add("")`, inverted tiebreak, `k-1` off-by-one, case folding, `k <= 0`) and lower-case both sides -> 10 each. t2-cd015 catches the core bugs cleanly but changes the tokenizer regex to `[a-z0-9']+` -> 9. t3 flags case-folding but forgets to lower-case `stop` entries in its fix -> 9.
- **p3, p10, p11, p13**: every check passes for all four (9/9, 400 random DBs, 300 random pool runs, 2000 random streams), code-only format obeyed -> 10 each.
- **p4**: all four name self-killing `pkill -f`, unconditional "started"/exit 0, `sleep 2` port race, unquoted vars, unchecked `cd`, weak `grep ok`, `/tmp` races, and give PID-file fixes. t2 (adds preflight validation before killing the running server + log rotation + systemd) and t2-cd015 (adds `$XDG_RUNTIME_DIR` + notes modern `llama-server /health` HTTP 200 vs body + systemd) -> 10 each; unlooped and t3 -> 9 each.
- **p5**: unlooped, t2, t2-cd015 exact (Ana billing, Ben email, Cy docs, Dee auth, Eli cache) with sound proofs -> 10 each. t3 derives the right solution mid-proof then confuses itself and outputs the wrong assignment (Ben cache, Cy email, Dee docs, Eli auth) -> 2.
- **p6, p7, p14, p15**: all four exact with sound working (`wg.Add` before `go` + mutex + runtime "concurrent map writes"; `609,222,656 B = 581 MiB`; `Theta(n*d)`, `2,504,500`, `10,000`; `33,024 B`, `314,576`, `0.60`, `70,464,307,200 B = 65.625 GiB`) -> 10 each.
- **p8**: unlooped gives PCIe + KV math, explicit 32 GB split, host-tiered KV + queueing (does not abandon 512K), chunked prefill, MTP/lookup spec-decode with auto-disable, and evaluates CPU cold-expert offload -> 9. t2 and t2-cd015 give solid PCIe/KV math, expert quantization, explicit VRAM split, host-KV tiering, and self-drafting caveats, but suggest shrinking context/summarization as fallback -> 8 each. t3 proposes 70% KV / 30% experts with no KV formula, recommends `max_num_seqs 32-64` for 4 users and a separate `<1B` draft model, and inverts shared vs distinct cold-expert contention -> 6.
- **p9**: t2 and t2-cd015 both pass 16/16 with clean minimal hunks applying under strict `git apply` -> 10 each. unlooped (malformed hunk header at line 41) and t3 (hunk 2 at line 34 omits context lines / bad counts) fail to apply -> 0 each.
- **p12**: all four nail the cached one-shot coroutine, first-request success, concurrent case, and noise lines. unlooped (`TenantConfigCache` with `maxsize=256`, TTL, `Task` + `shield`, failures not cached) and t2 (`_CACHE_MAX=256` LRU `OrderedDict`, `Task` + `shield`, loop-binding note, 404 handler) keep the 256-entry bound -> 10 each. t2-cd015 and t3 drop the 256-entry bound (t3 also changes the `tenant_config` call signature) -> 9 each.
- **p16**: all four rank the `!Send` `MutexGuard` compile error first, then never-dropped `tx`, `std::thread::sleep`, duplicate-fetch race, and missing 16-in-flight cap. t2-cd015 catches every HTTP/client/timeout/poisoning detail and gives a cleanly compiling per-URL `Mutex<Option<String>>` + `Semaphore(16)` + shared `Client` + `JoinSet` -> 10. t2 catches every defect too, but its fixed code calls `match slot.get_or_init(...).await { Ok(Ok(body)) => ... }` (`tokio::sync::OnceCell::get_or_init` returns `&T`, not `Result`) -> 9. unlooped compiles cleanly (`OnceCell` + `Semaphore` + `drop(tx)`) but omits shared `Client`, timeout, `error_for_status`, and keeps `unwrap()` -> 9. t3 compiles cleanly (sync-scoped `std::sync::Mutex` + poisoning recovery + `Semaphore(16)` + shared `Client` + upfront dedupe) but leaves a self-admitted pointless `cache_hit_marker` helper and lacks single-flight inside `get()` -> 9.

## Notes

- Thinking cost: looping increased completion tokens by +29% to +47% (`115K-132K` vs `89.5K` unlooped). Longest replies: `p16` (`33.1K` tok on t2, `27.4K` on t3, `18.1K` on unlooped) and `p9` (`26.2K` on t2-cd015). All 64 replies finished cleanly with `stop` (0 timeouts, 0 repetition loops).
- Bug fixes committed before this run: `27364606` (`CrossPassMixer` pre-mixer ordering & `core_exit` input) and `b95e7d66` (`QsaIndexer::store_keys` forwarding virtual `kv_l`), which eliminated runaway repetition past 2,048 tokens. Note that the earlier BetterBench speed numbers were measured prior to those two bug fixes.
- Variance caveat: single sample (`n=1`, `temp=1.0`); `t2-cd015` would be ~154.5/160 without the single missing `import re` on `p1`.
