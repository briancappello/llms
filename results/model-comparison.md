# Model comparison: speed vs smarts vs resources (living table)

Use case: deep-context agentic coding on one AMD Radeon AI PRO R9700 (32 GB, gfx1201), Ryzen 9
9950X3D, 96 GB RAM; up to 4 parallel sessions, typically < 512K tokens each, with headroom beyond.
Goal: find the balance between speed, smarts and resource use (CPU/GPU/RAM/VRAM/disk).

**Add a row for every new model or config.** Method:
- speed: BetterBench `--quick` (`~/dev/better-bench`, ~20-30 min a model; runs in `~/.betterbench/runs/`);
- smarts: `bench/quality/smarts/` (8 prompts, agent-judged /80, see its README; ~10-60 min a model);
- resources: the engine's startup report (Radiance `GET /diagnostics` on the engine port; Strata's
  log), `VmLck` from `/proc/<pid>/status`, `du -sh` of the model files.
Keep the method fixed; if you change it, say so in the row and do not compare across the change.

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
- `fn-uncensored-rtn` and `coder-3.8fn` BetterBench numbers predate Radiance 2.3.0 / current Strata.
- `ds41-coder192`: try `max-num-seqs` / KV split effects, spec-ngram for code edits; a second probe
  run would show whether the Go slip is a pattern.
