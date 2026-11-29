## Why

Harnesses (OpenCode, pi) hard-code each llama-swap model: its context window,
input types, tool support, and thinking controls. Every registry change on p1
or taichi then needs a matching edit in every harness on every machine.

llama-swap v257+ can advertise capabilities in `/v1/models`, but its automatic
discovery is wrong for most of our servers (verified on v277, 2026-11-29):
ik_llama, Strata, Radiance and vLLM report no tools; vLLM reports the whole
shared KV pool as the context; the Radiance video model reads as text->text.
Nothing upstream advertises thinking levels or request presets.

## What Changes

- `llms render` writes an explicit `capabilities` block for every served model
  with `disableAuto: true`: per-request context, input and output modalities,
  and tool support. llms is the source of truth, so the listing is correct
  before a model has ever loaded, and needs no `store.path`.
- `llms render` writes an `llms` object under each model's `metadata`
  (`meta.llamaswap.llms` in `/v1/models`): output token limit, thinking levels
  as request-body patches, an optional default level, and named presets.
- Registry entries gain optional `tools`, `input`, `output_tokens`,
  `reasoning`, and `presets` keys. Existing `client.thinkingLevelMap` and
  `client.input` values are read as a fallback, so current registries render
  without edits.
- A dependency-free OpenCode server plugin in `extensions/opencode` reads
  `/v1/models` from each configured endpoint and registers one provider per
  endpoint. Thinking levels and presets become OpenCode variants.

## Non-Goals

- Changing `ensure_clients` or pi's `models.json`. Pi can move to the same
  listing later.
- Peer catalogs. Each host stays its own provider.
- Probing servers to infer thinking controls. Levels are declared.

## Impact

- Code: `src/llms/manager.py`, `tests/test_manager.py`, new
  `extensions/opencode/`.
- Rendered llama-swap config: every served model gains `capabilities` and
  `metadata.llms`. Requires llama-swap v272 or newer.
