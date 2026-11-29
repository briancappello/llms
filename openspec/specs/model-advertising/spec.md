# model-advertising Specification

## Purpose
TBD - created by archiving change advertise-model-capabilities. Update Purpose after archive.

## Requirements

### Requirement: Explicit capabilities for every served model

`render_config` SHALL write a `capabilities` block with `disableAuto: true`
for every served model. `context` SHALL be the per-request window: the
rendered context, divided by `parallel` when `kv_unified` is false, and
bounded by `trained_ctx`. `in` SHALL be the registry `input`, else
`client.input`, else `[text, image]` when `mmproj` is set, else `[text]`.
`out` SHALL be `[text]` for chat and `[video]` for video models. `tools`
SHALL be true for chat models unless the registry sets `tools: false`.

#### Scenario: vLLM pool larger than one session
- **WHEN** an entry has `ctx: 262144` and its server reserves a larger pool
- **THEN** `/v1/models` reports `context_length: 262144`

#### Scenario: Never-loaded model
- **WHEN** a model has not been loaded since llama-swap started
- **THEN** its listing already carries context, modalities, and tools

### Requirement: Thinking levels advertised as request patches

`metadata.llms.reasoning.levels` SHALL be an ordered list of
`{id, body}` objects, where `body` is merged into the request to select
that level. Registry `reasoning` SHALL accept either
`{"effort": [words], "field": "reasoning_effort", "default": word}` or
`{"toggle": "enable_thinking", "default": "on"|"off"}`. With no `reasoning`,
the distinct non-null values of `client.thinkingLevelMap`, in canonical
order, SHALL become effort levels. A `default` that is not a level SHALL be
rejected.

#### Scenario: Template that only toggles thinking
- **WHEN** an entry sets `"reasoning": {"toggle": "enable_thinking"}`
- **THEN** levels are `off` and `on`, each setting
  `chat_template_kwargs.enable_thinking`

#### Scenario: Existing taichi entry
- **WHEN** an entry has only `client.thinkingLevelMap` with values
  `none, low, medium, xhigh`
- **THEN** it advertises those four effort levels

### Requirement: Presets and output limit

`metadata.llms.presets` SHALL list registry `presets` as `{id, body}` in
name order. Preset IDs SHALL NOT collide with level IDs.
`metadata.llms.output_tokens` SHALL be registry `output_tokens`, else
`client.maxTokens`, else the context bounded by 65536.

#### Scenario: Preset named like a level
- **WHEN** an entry has an effort level `low` and a preset `low`
- **THEN** rendering fails and names the collision

### Requirement: OpenCode discovers models from llama-swap

The OpenCode plugin SHALL register one provider per configured endpoint,
with one model per listed model whose output includes text. Each model's
context, output limit, input, and tools SHALL come from the listing. Levels
and presets SHALL become variants, and a default level SHALL become the
model's base request body. The plugin SHALL refresh periodically, keep the
last good inventory when a fetch fails, and persist it for the next start.

#### Scenario: Registry change on a host
- **WHEN** `llms render` adds a model on taichi and llama-swap restarts
- **THEN** OpenCode lists it on the next refresh without a config edit
