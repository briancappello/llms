## 1. Render

- [x] 1.1 Share the per-request context rule between `ensure_clients` and rendering
- [x] 1.2 Render `capabilities` with `disableAuto: true`
- [x] 1.3 Render `metadata.llms`: output tokens, reasoning levels, presets
- [x] 1.4 Validate registry `reasoning`, `presets`, `tools`, `input`, `output_tokens`
- [x] 1.5 Unit tests

## 2. OpenCode plugin

- [x] 2.1 `extensions/opencode`: pure listing-to-model mapping with tests
- [x] 2.2 Provider registration, refresh, last-good cache

## 3. Deploy

- [ ] 3.1 Registry entries for p1 (reasoning controls measured 2026-11-29)
- [ ] 3.2 Render and restart on p1 and taichi; check `/v1/models`
- [ ] 3.3 Switch OpenCode to the plugin; check models, variants, and a live
      request per host
