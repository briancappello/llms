# Dynamic Colab G4 Provisioning

`llms colab` (and the thin wrapper `bin/colab-g4`) dynamically provisions a
Google Colab G4 runtime (NVIDIA RTX PRO 6000 Blackwell, 96 GiB VRAM, `sm_120`,
~177 GiB RAM) using `llms` + `llama-swap` on the remote host (via the
PID-managed `process` service backend, requiring no `systemd`) and connects it
back to your local machine.

## Supported Engines

| Engine | Formats | Delivery |
|---|---|---|
| `llama.cpp` | `gguf` | Cached `sm_120` tarball or on-VM `bin/build-engine cuda --arch 120` |
| `exllamav3` | `exl3` | Cached venv/wheels or `tabbyAPI` + `exllamav3` (`cu130`/`cu128`) |
| `basalt` | `basalt`, `gguf` (auto-convert) | Cached tarball -> upstream release (glibc >= 2.38) -> source build |
| `strata` | `gguf` | Cached tarball or CMake CUDA `sm_120` build + `serve.server` |
| `mock` | `mock` | Built-in zero-dependency OpenAI stub for local container E2E tests |

## Initial Target Models

Inspect the full catalog:

```bash
bin/colab-g4 catalog
```

### Plan locally before allocating a G4

```bash
# DeepSeek-V4.1-Flash rev 1214 (2.0bpw EXL3 + external Engram)
bin/colab-g4 plan ds4.1@exl3=exl3:2.0bpw --show-yaml

# GLM-5.3-Flash (Unsloth UD-IQ1_S converted to .basalt)
bin/colab-g4 plan glm@basalt=gguf:ud-iq1-s --glibc 2.35

# NemoChonk-Flash 422B-A24B (1.75bpw EXL3, fits entirely in 96 GiB VRAM)
bin/colab-g4 plan nemochonk@exl3=exl3:1.75bpw
```

### Provision and connect

Default connectivity opens a local SSH tunnel over `colab ssh --proxy-mode`
(`http://127.0.0.1:18081/v1`) and registers `colab-<session>` in
`~/.config/llms/endpoints.json` so OpenCode and `pi` auto-discover the models:

```bash
HF_TOKEN=... bin/colab-g4 up nemochonk@exl3=exl3:1.75bpw -s g4
```

Optional remote HTTPS tunnel fronted by `llama-swap-auth` with an ephemeral
`0600` Bearer key:

```bash
HF_TOKEN=... bin/colab-g4 up glm@basalt=gguf:ud-iq1-s -s g4 --tunnel cloudflared
```

Teardown stops the tunnel, removes the ephemeral entry from `endpoints.json`,
and runs `colab stop -s g4`:

```bash
bin/colab-g4 down -s g4
```

## Local-First Development & Prebuilt Artifacts

1. **Cross-compile `sm_120` engine artifacts locally** (no Blackwell GPU needed):
   ```bash
   bin/build-colab-artifact llama.cpp --arch 120
   bin/build-colab-artifact basalt --arch 120 --basalt-models deepseek41,glm5next
   ```
   Pass `--artifact-dir dist/colab-artifacts` (or `--remote-cache-dir` / `--artifact-url`)
   to `bin/colab-g4 up` so fresh G4 boots skip compilation.

2. **Run the full end-to-end provisioner against a local Ubuntu SSH container**:
   ```bash
   tests/e2e/colab_container/run_e2e.sh
   ```
