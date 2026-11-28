# Model comparison: speed vs smarts vs resources (living table)

Use case: deep-context agentic coding on one AMD Radeon AI PRO R9700 (32 GB, gfx1201), Ryzen 9
9950X3D, 96 GB RAM; up to 4 parallel sessions, typically < 512K tokens each, with headroom beyond.
Goal: find the balance between speed, smarts and resource use (CPU/GPU/RAM/VRAM/disk).

**Add a row for every new model or config.** Method:
- speed: BetterBench `--quick` (`~/dev/better-bench`, ~20-30 min a model; runs in `~/.betterbench/runs/`);
- smarts: `bench/quality/smarts/` (set v1: 8 prompts /80; set v2 since 2026-11-28: 16 prompts /160; agent-judged, see its README; never compare v1 and v2 totals);
- resources: the engine's startup report (Radiance `GET /diagnostics` on the engine port; Strata's
  log), `VmLck` from `/proc/<pid>/status`, `du -sh` of the model files.
Keep the method fixed; if you change it, say so in the row and do not compare across the change.

## Decision (2026-11-28): `inkling-2-mini` is the default

`inkling-2-mini` (Paiton image, fp8 KV, 2 x 262K) replaces `qwen38fn` as taichi's default model
(llama-swap preload; pi's default via `llms use inkling-2-mini --sync-clients`). User decision after
the measurements in the 2026-11-28 Inkling section below: fastest at short context (155 t/s, 300 t/s
4-way), smarts v2 151/160 at medium with 79/79 checks, NIAH 12/12 to 480K, two concurrent 250K
sessions with no preemption and cached follow-ups. Known costs: the llms companions stop while it is
loaded (they had no traffic in the 3 days before), a closed-source container (no bare-metal build),
and bare-harness tool calling 19/22 (it explores first). `qwen38fn` and the others stay registered.

## Decision (2026-11-27)

`fn-uncensored-rtn` was kept, **renamed `qwen38fn`** and made taichi's default model (preloaded by
llama-swap; pi's default). Everything else in the table below was **removed** from taichi with its
weights and configs: `ds41`, `ds41-coder192`, `coder-3.8fn`, the bakon3 source container, the
DeepSeek-V4-Flash ds4-hip engine and Strata itself (`~/dev/strata`, `~/dev/strata-ds41`,
`~/dev/Strata-data`). Reason: no smarts gain for the ~2 bpw DeepSeek builds (ours and the web's) at a
3-5x speed cost; `qwen38fn` was fastest at equal smarts. The rows stay as the record; to bring one back,
re-download its repo (the table names it) and, for `ds41-coder192`, re-run
`tools/rad-prune-experts.py` with ISTA's kept-experts.json.

## Table

| model (llama-swap id) | engine, config | smarts /80 (2026-11-27) | smarts cost: tokens, wall for 8 prompts | decode t/s (BB weighted) | TTFT p50 | 4-way aggregate t/s | prefill t/s | context | VRAM (weights / experts in VRAM / KV) | locked RAM | disk |
|---|---|---:|---|---:|---:|---:|---|---|---|---|---|
| `ds41-coder192` | Radiance 2.3.0 native; bakon3 DeepSeek-V4.1-Flash uncensored UD-IQ1_S pruned to ISTA's 192 experts; 6 experts/token; fp8 KV; max-num-seqs 4; effort high | 70 | 80K tok, 37 min | 31.5 (BB 2026-11-27) | 795 ms | 51.1 | 1.0K @2K, ~1.4K @8-64K | 1,048,576 (KV pool 2.76M tok) | 20.98 / 14.44 / 4.53 GiB | 41.3 GiB (host pool 39.9 GiB) | 185 GB (+ unpruned source 251 GiB, scratch) |
| `ds41` | Strata 0.2.13 (pinned worktree); ISTA DeepSeek-V4.1-Flash GSQ-RCO Coder IQ2_XXS; **5 of 6** experts/token ("faster mode"); effort high | 72 | 41K tok, 19 min | not measured (log: ~37 t/s at 121K cached prompt) | - | - | not measured | 262,144 | 5.70 GB / 22.2 GB / 0.24 GB caches | none locked; ~44 GB experts read from page cache (mmap) | 171 GB (+7.5 GB unused drafter) |
| `coder-3.8fn` | Strata (HIP gfx1201); ISTA Qwen3.8-Flash-Next GSQ-RCO Coder IQ1_M, 256/512 experts; MTP 4; int8 KV; effort xhigh | 74 (one 394K-token loop) | 449K tok, 60 min (55K tok, 11 min without the loop) | 97.8 (BB 2026-11-22, strata 73d4f4196) | 407 ms | 87.4 | ~0.84-0.98K @2-128K | 524,288 (YaRN x2) | expert cache 22.13 GiB (~94% of experts), MTP 0.8 GiB | n-gram (PLE) table locked in RAM (~29 GB) | 55 GB + 1.4 GB pack |
| `fn-uncensored-rtn` | Radiance (BB on 2.2.0-114; served today on 2.3.0); davetha Qwen3.8-Flash-Next uncensored IQR-V4 RTN; MTP 3; i8 KV; max-num-seqs 4; effort xhigh | 74 | 99K tok, 20 min | 115.1 (BB 2026-11-24, native 2.2.0-114) | 288 ms | 105.3 (image 2.2.0) | ~3.0-3.7K @2-64K, 2.9K @128K, 3.2K @250K | 262,144 (KV pool 323K tok) | 20.71 / 16.05 / 5.15 GiB | 48.6 GiB (host pool 44.4 GiB) | 113 GB |

| `coder390` (2026-11-27) | Radiance 2.3.0 native; nerkyor Qwen3.8-27B Coder390-EfficientThink, **dense**, GPTQ W4A16 g128 made here from BF16, self-calibrated (its own 89 answers at xhigh), nerkyor's DFlash2 drafter (FP8 -> bf16 -> rotated int8), 7 draft tokens; i8 KV; max-num-seqs 4; effort xhigh | **77** (GSM8K-200 0.895) | 42K tok, 7.3 min | 129.1 (BB 2026-11-27) | 88 ms | 195.0 | ~2.3-2.8K @2-64K | 262,144 (KV pool 312K tok) | 16.48 / - / 10.87 GiB | 8.5 GiB | 18.6 GiB container (+ 76 GB build inputs, KEEP.md) |
| `ultimate-heretic` (2026-11-27) | Radiance 2.3.0 native; DavidAU Qwen3.8-27B Ultimate Heretic **uncensored, dense**, GPTQ W4A16 (made here 2026-11-24) + self-distilled DFlash2, 7 draft tokens; i8 KV; max-num-seqs 4; effort medium | 74.5 (GSM8K-200 0.845) | 21K tok, 5.8 min | 126.2 (BB 2026-11-27; 138.8 on 2.2.0-114) | 90 ms | 209.2 | ~2.3-2.8K @2-64K | 262,144 (KV pool 312K tok) | 16.48 / - / 10.87 GiB | 8.5 GiB | 18.6 GiB container |

Note on `ultimate-heretic` 2026-11-27: prose / reasoning / summarization ran at a 41.6 ms decode step
(the other categories, and every coder390 category, at ~33 ms), which is where its weighted decode
fell from 138.8 (2.2.0) to 126.2. Not yet diagnosed (Radiance 2.3.0 change or a slow decode mode
on that start); re-run before reading it as a regression.

Smarts detail and reasons: `results/quality/smarts/2026-11-27/scores.md`.

## 2026-11-28: 512K for qwen38fn (YaRN), Radiance 2.3.0 re-bench, smarts v2 (16 prompts, /160)

What changed: `qwen38fn` now runs static YaRN x2 (`rope-scaling: yarn:2`, `max-model-len: 524288`)
with `host-pool-mib: 59904`, which moves nearly every expert to pinned host RAM and gives the VRAM to
one **shared KV pool of 1,212,248 tokens** (2.3 full 512K sessions across its 4 sequences; was 323K).
NIAH 15/15 at 32K-500K (`results/quality/niah-qwen38fn-yarn512k.json`). KV streaming
(`kv-resident`) was measured and rejected: it gives 2/3/4 guaranteed 512K sessions at 60.5/68.2/75.9
GiB locked but decodes ~95 t/s at short context (145 without). The 27B dense models **stay at
262,144** (user decision): dense attention cannot stream, i8 KV is 32.25 KiB/token, so one 512K
session (~16.4 GiB) does not fit beside 16.5 GiB of weights; with YaRN the pool would be 310K tokens.
Smarts set v2 = v1's 8 prompts + 8 new ones (diff edit, SQL, TypeScript pool, stack-trace debugging,
streaming-protocol spec, complexity count, KV arithmetic, async Rust review), 6 machine-checked
(79 checks); details `bench/quality/smarts/README.md`, scores `results/quality/smarts/2026-11-28/scores.md`.

| | `qwen38fn` | `coder390` | `ultimate-heretic` |
|---|---|---|---|
| model | Qwen3.8-Flash-Next MoE, uncensored (davetha IQR-V4 RTN), MTP 3 | Qwen3.8-27B dense coding fine-tune, W4A16 GPTQ + DFlash2 (7) | Qwen3.8-27B dense, uncensored (DavidAU), W4A16 GPTQ + DFlash2 (7) |
| smarts v2 /160 (p1-p8 /80) | **155** (77) | 149 (76) | 147.5 (73.5) |
| code + number checks (of 79) | 79 | 75 (p15 arithmetic) | 76 (p1 parser) |
| smarts v2 at effort **medium** /160 (checks; cost) | 143.5 (60/79: one broken diff; 46K tok, 6.2 min) | **151** (75/79; 51K tok, 7.0 min) | (its default: the row above) |
| smarts v2 cost | 312K tok, 58.4 min | 200K tok, 41.6 min (in slow mode, below) | 60K tok, 8.2 min |
| BB --quick weighted decode | 111.3 t/s | 116.2 t/s (129.1 on 11-27) | 134.6 t/s (126.2 on 11-27) |
| TTFT p50 | 302 ms | 88 ms | 86 ms |
| aggregate t/s at 2 / 4 | 71.5 / 74.6 | 154.0 / 174.6 | 204.6 / 209.2 |
| prefill (BB 2K-64K; deepest) | 1.8K-4.5K (4.3K @32K, 3.9K @64K); 500K cold: 3.4-4.2K t/s, decode ~55 t/s there | 2.3K-2.8K @2-64K (deeper not measured) | 2.3K-2.9K @2-64K; 250K cold: ~1.25K t/s (NIAH found, `niah-ultimate-heretic-250k.json`) |
| context; KV pool | 524,288 (YaRN x2); 1.21M tokens shared = 2.3 x 512K | 262,144; 312K = 0.6 x 512K (1.2 x 262K) | 262,144; 312K = 0.6 x 512K |
| VRAM | weights 5.46 GiB (experts 0.82) / KV 16.95 GiB | 16.48 / 10.87 GiB | 16.48 / 10.87 GiB |
| locked RAM (VmLck) | 64.4 GiB (host pool 59.65 GiB) | 8.5 GiB | 8.5 GiB |
| disk | 113 GiB (HF cache) | 19 GiB container (+ build inputs, KEEP.md) | 19 GiB container |
| default effort | medium since 2026-11-28 (was xhigh) | medium since 2026-11-28 (was xhigh) | medium |
| censorship | uncensored (abliterated) | stock | uncensored |

BetterBench runs: `~/.betterbench/runs/20261128-061328-qwen38fn-radiance-2-3-0-yarn512k`,
`20261128-074112-coder390-radiance-2-3-0-ctx262k`, `20261128-085010-ultimate-heretic-radiance-2-3-0-ctx262k`.

Notes:
- **qwen38fn's speed depends on what the pool holds.** Idle KV blocks are lent to the experts, so
  a fresh start decodes ~145 t/s on short replies; finished conversations stay cached (prefix-cache
  TTL 3600 s) and take that VRAM back. A BB run right after the 500K NIAH test (pool 58-75% held)
  measured 54.3 t/s (kept as `...-yarn512k-after-niah-pool58pct`); the clean run above still had
  its concurrency phase after the prefill phase filled the pool to 75%, which is why its 2/4-way
  numbers (71.5/74.6) are below the 2.2.0 image's 101/105. Expect deep sessions to slow every
  session until they expire; `DELETE /sessions/<label>` or a shorter `prefix-cache-ttl` frees them.
- **The 41.6 ms decode-step anomaly is a sticky per-instance slow mode, not the categories.**
  It reproduced on coder390 (reasoning and summarization at 41.9 ms; then 15 of its 16 smarts
  replies at 41.7-42.9 ms in the same process) but not on ultimate-heretic (33.2 ms everywhere,
  134.6 t/s vs 126.2 on 2026-11-27 and 138.8 on 2.2.0). It starts mid-run and stays until the
  engine restarts; the ratio is 1.26 at unchanged tokens/update. The card's clock drop to ~2.3 GHz
  at junction 94-97 C (logged every 5 s) starts later and does not slow heretic, so heat is not the
  cause. Not diagnosed further; restart the engine before a speed comparison and check
  ms/step = predicted_ms / (draft_n / 7) in replies.
- Effort medium (rerun 2026-11-28 at the user's request): coder390 151 vs 149 at xhigh -- no loss
  at a quarter of the tokens and a sixth of the time; qwen38fn 143.5 vs 155 (a broken p9 diff, the
  p1 parser, a weaker p8). Both at medium reject the compact duration forms ultimate-heretic rejects.
  The grader now applies p9 diffs with strict `git apply` first (GNU `patch` had silently dropped
  half of one diff and rejected a valid one); that regrade moved coder390 xhigh from 147 to 149.
- Smarts: the three are within noise of each other on p1-p8; on the new eight qwen38fn makes no
  mistake, coder390 slips on the KV arithmetic, ultimate-heretic on the Rust `Send` reasoning and
  (again) its duration parser. ultimate-heretic is ~5-7x cheaper per probe at effort medium.

**Defaults since 2026-11-28 (user decision): reasoning effort medium for every model and harness.**
Server side: `reasoning-effort: medium` in every Radiance config (qwen38fn, coder390, hemmingway-1.5,
ultimate-heretic), `--default-chat-template-kwargs reasoning_effort=medium` on ultimate-heretic-sly
(vLLM); cybertiel's template already defaults to medium. Clients: pi `defaultThinkingLevel: medium`
(`~/.pi/agent/settings.json`), opencode agents `anthropic/claude-opus-5-5#medium`, Claude Code
`effortLevel: medium`; opencode's llama-swap models send no effort, so the server default applies.
Rows measured earlier at xhigh keep their numbers.

## 2026-11-28: inkling-2-mini on Paiton (vLLM plugin, podman image)

`inkling-2-mini`: thinkingmachines/Inkling-2-Mini @7a67ae23 (MoE: 24 layers, 128 experts, hidden
2304; only 8 full-attention visits, 40 window visits of 1,024 tokens), NVFP4 experts with MXFP8 layers
20-23, int8 LM head, incoai DFlash2 drafter (probabilistic drafts, 5 checked at one request). Served by
Eliovp's prebuilt image `ghcr.io/eliovp/paiton-vllm-plugin:inkling-2-mini-rdna4-v1.2.0` (vLLM 0.32.1,
ROCm 10.2, closed-source Paiton gfx1201 kernels; no bare-metal build of this path exists) under
rootless podman through `~/.config/llms/paiton/run-inkling`. Context sizing per the user's rule:
**fp8 KV**, max-model-len 524288, KV 532,025 tokens = **2 x 262K always resident**, advertised ctx
262144; the kv4 default would give 1,038,016 (~0.005 KL, one 467K-prompt loop in Eliovp's tests).
The llms companions stop while it runs (the fp8 cache needs the whole card) and restart on exit.

| | `inkling-2-mini` |
|---|---|
| smarts v2 /160 (p1-p8 /80), effort medium | **151** (75) |
| code + number checks (of 79) | **79** |
| smarts v2 cost | 62.6K tok, 7.6 min |
| BB --quick weighted decode | **155.2 t/s** (json 201, math 187, file_edit 178, summ 165, code 154, reasoning 133, chat 126, prose 122; 2.7-4.6 tok/update, ~24 ms/update) |
| TTFT p50 | 113 ms |
| aggregate t/s at 1 / 2 / 4 / 8 | 145 / 211 / **300** / 306 |
| prefill (BB 2K-64K) | 3.5K-4.3K t/s (4.28K @16K, 3.95K @64K) |
| context; KV pool | 262,144 advertised, 524,288 server max; 532K fp8 tokens = 2.03 x 262K (1.01 x 512K) |
| VRAM | weights + drafter 18.49 GiB / KV 9.30 GiB; util 0.90, 3.3 GiB physically free after warm-up |
| locked RAM (VmLck) | 0 (embedding table host-resident through HIP) |
| disk | 20.2 GB weights + 1.0 GB drafter (HF cache) + 43 GB image |
| default effort | medium (server `--default-chat-template-kwargs`; template default is high) |
| censorship | stock |

BetterBench run: `~/.betterbench/runs/20261128-114256-inkling-2-mini-paiton-1-2-0-fp8` (fresh engine).

Notes:
- Fastest model here at short context and the best 4-way aggregate (300 t/s), with the top medium
  smarts score (tied with coder390-medium) and no failed check. Loads in ~30 s.
- Memory headroom is the gotcha: transient allocations of ~350-400 MiB during prefill OOM-killed the
  engine at gpu-memory-utilization 0.88-0.92 with the companions on the card (needs ~2.7 GiB
  physically free after warm-up). 0.90 without the companions leaves 3.3 GiB and ran BB + smarts clean.
- Not yet measured: needle tests at 128K / 256K / 480K on the fp8 cache, and 2 live deep sessions.

## Reading it (2026-11-27)

- Smarts are close (70-74/80; differences under ~5 are noise on 8 prompts). All four solve the two
  tested code tasks and the puzzle. The DeepSeek prune on bakon3's quant (`ds41-coder192`) was the
  weakest reviewer: a non-compiling Go fix and language-generic drift; it also thinks the most of
  the DeepSeek pair.
- Speed: the Qwen Flash-Next models are ~3x faster at decode and 2-3x at prefill than either
  DeepSeek, and finish the probe in a third of the time (when they do not loop).
- Reliability: `coder-3.8fn` fell into a 394K-token thinking loop on one prompt; at xhigh effort a
  loop costs ~50 min of the GPU. Worth a repeat run before trusting it unattended.
- Resources: `ds41-coder192` is the only one with 1M context and 2.6 full 1M sessions of KV, at
  the price of 41 GiB locked RAM and 185 GB disk. `fn-uncensored-rtn` has the best speed but
  262K context and the most locked RAM.

## External evidence: ~2 bpw DeepSeek-V4.1-Flash vs ~3.4-4 bpw Qwen3.8-Flash-Next (web sweep 2026-11-27)

At full precision DeepSeek-V4.1-Flash is the stronger model (benchlm/AA aggregates; ISTA: DS at
effort 50 beat QFN at xhigh on their benchmarks, with fewer tokens). Squeezed to ~2 bpw to fit
local boxes, published head-to-heads mostly find it ties or loses to a 3.4-4 bpw Flash-Next on
coding/agentic work, at 3-5x lower decode and ~10x lower prefill:

| source | DeepSeek build | Qwen build | result |
|---|---|---|---|
| ponkcoding.com, Terminal-Bench 2.0 SWE, 22 tasks, same agent (Qwen Code) | ISTA GSQ-RCO **Coder** IQ2_XXS (= our `ds41` weights), Strata | ISTA IQ3_S, Strata | QFN 16/22 vs DS 11/22; DS solved nothing QFN missed; failures: drifting from exact spec, 7 timeouts from long reasoning |
| r/LocalLLaMA u/whiteh4cker, BenchKit 25 items | own 2.6 bpw, effort max | W4A16, xhigh | QFN 25/25 vs DS 23/25; a DS doom loop |
| Mango (isilicon), 202 Q + 12 agent cases | ISTA GSQ IQ2_XS | IQ4_XS uncensored | 83.19 vs 84.19 (tie), DS 2x the wall time |
| biegle.ca, 45 broad items, thinking off | DeepSeek on Strata | IQ3_XXS Strata | QFN 82.2% (rank 1) vs DS 73.3%; tool-use DS 64.0 vs QFN 52.9 |
| adityabawankule.io, 16 real bugs | 2-bit, Mac | IQ3_XXS, RTX 5090 | QFN 13/13; DS run never finished cleanly; DS built the better 3D game |
| orkun.soylu.me, Turkish + 20 math | ISTA IQ2_XXS, effort medium | ISTA IQ3_S | DS far fewer Turkish errors, same math with 42% fewer tokens, 5x slower |
| BUCKHU REAP-256 (4-bit, 256/384 experts, not 2-bit) | MXFP4 pruned | IQ4_XS uncensored | DS better on reasoning/IFBench, coding borderline; pruning cost GPQA (90.4 -> 78.8) and broke non-English replies |

Quant fidelity: Strata measured the ISTA IQ2_XXS at KL 0.170 / PPL +15.5% (IQ2_XS: 0.107 / +7.3%);
Unsloth reproduced ISTA's numbers to ~99% but not the "100% recovery". Strata's default "faster"
mode (5 of 6 experts) was measured by nobody.

Agreement with our probe: yes on the shape -- no quality win for 2-bit DeepSeek on coding, a large
speed cost, better token efficiency (our `ds41` used the fewest tokens), and pruning side effects
(our `ds41-coder192`'s language-generic drift matches BUCKHU's language loss). Larger agentic tests
(Terminal-Bench) show a clearer QFN lead than our 8-prompt tie can. No external data exists for
our exact `ds41-coder192` recipe (bakon3 UD-IQ1_S + ISTA's 192-expert prune).

## Open items

- BetterBench for `ds41` (Strata) was never run; the user chose not to run it on 2026-11-27.
- `coder-3.8fn` BetterBench numbers predate current Strata (qwen38fn re-benched on 2.3.0 2026-11-28).
- Diagnose the 27B 41.9 ms/step slow mode (sticky until restart; seen on coder390 twice, heretic once).
- qwen38fn: measure 2/4-way decode with 4 live deep sessions (the real 512K use), and a `prefix-cache-ttl` that keeps the experts fed.
- `ds41-coder192`: try `max-num-seqs` / KV split effects, spec-ngram for code edits; a second probe
  run would show whether the Go slip is a pattern.
