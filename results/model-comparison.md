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

## Table

| model (llama-swap id) | engine, config | smarts /80 (2026-11-27) | smarts cost: tokens, wall for 8 prompts | decode t/s (BB weighted) | TTFT p50 | 4-way aggregate t/s | prefill t/s | context | VRAM (weights / experts in VRAM / KV) | locked RAM | disk |
|---|---|---:|---|---:|---:|---:|---|---|---|---|---|
| `ds41-coder192` | Radiance 2.3.0 native; bakon3 DeepSeek-V4.1-Flash uncensored UD-IQ1_S pruned to ISTA's 192 experts; 6 experts/token; fp8 KV; max-num-seqs 4; effort high | 70 | 80K tok, 37 min | 31.5 (BB 2026-11-27) | 795 ms | 51.1 | 1.0K @2K, ~1.4K @8-64K | 1,048,576 (KV pool 2.76M tok) | 20.98 / 14.44 / 4.53 GiB | 41.3 GiB (host pool 39.9 GiB) | 185 GB (+ unpruned source 251 GiB, scratch) |
| `ds41` | Strata 0.2.13 (pinned worktree); ISTA DeepSeek-V4.1-Flash GSQ-RCO Coder IQ2_XXS; **5 of 6** experts/token ("faster mode"); effort high | 72 | 41K tok, 19 min | not measured (log: ~37 t/s at 121K cached prompt) | - | - | not measured | 262,144 | 5.70 GB / 22.2 GB / 0.24 GB caches | none locked; ~44 GB experts read from page cache (mmap) | 171 GB (+7.5 GB unused drafter) |
| `coder-3.8fn` | Strata (HIP gfx1201); ISTA Qwen3.8-Flash-Next GSQ-RCO Coder IQ1_M, 256/512 experts; MTP 4; int8 KV; effort xhigh | 74 (one 394K-token loop) | 449K tok, 60 min (55K tok, 11 min without the loop) | 97.8 (BB 2026-11-22, strata 73d4f4196) | 407 ms | 87.4 | ~0.84-0.98K @2-128K | 524,288 (YaRN x2) | expert cache 22.13 GiB (~94% of experts), MTP 0.8 GiB | n-gram (PLE) table locked in RAM (~29 GB) | 55 GB + 1.4 GB pack |
| `fn-uncensored-rtn` | Radiance (BB on 2.2.0-114; served today on 2.3.0); davetha Qwen3.8-Flash-Next uncensored IQR-V4 RTN; MTP 3; i8 KV; max-num-seqs 4; effort xhigh | 74 | 99K tok, 20 min | 115.1 (BB 2026-11-24, native 2.2.0-114) | 288 ms | 105.3 (image 2.2.0) | ~3.0-3.7K @2-64K, 2.9K @128K, 3.2K @250K | 262,144 (KV pool 323K tok) | 20.71 / 16.05 / 5.15 GiB | 48.6 GiB (host pool 44.4 GiB) | 113 GB |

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

## Open items

- BetterBench for `ds41` (Strata) was never run; the user chose not to run it on 2026-11-27.
- `fn-uncensored-rtn` and `coder-3.8fn` BetterBench numbers predate Radiance 2.3.0 / current Strata.
- `ds41-coder192`: try `max-num-seqs` / KV split effects, spec-ngram for code edits; a second probe
  run would show whether the Go slip is a pattern.
