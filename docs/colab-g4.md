# Dynamic Colab G4 Provisioning

`llms colab` (and the thin wrapper `bin/colab-g4`) dynamically provisions a
Google Colab G4 runtime (NVIDIA RTX PRO 6000 Blackwell, 96 GiB VRAM, `sm_120`,
~177 GiB RAM, Ubuntu 24.04.5 LTS / glibc 2.39) using `llms` + `llama-swap` on
the remote host (via the PID-managed `process` service backend, requiring no
`systemd`) and connects it back to your local machine.

## Primary Target Stack: ExLlamaV3 + TabbyAPI (4x512K / 4x768K / 4x1M Agentic Coding)

Default configuration is tuned for **long-context agentic coding** with **4
simultaneous sessions**, **MoE pinned-RAM expert streaming**, **sparse KV system-RAM
offload** (`sparse_kv_sysmem_layers=999`), **MTP + hybrid code-edit drafting**, and
**Q8 KV cache**:

- **GLM-5.3-Flash** (`glm`, default `exl3:4bpw-ablit`):
  - `MikeRoz/GLM-5.3-Flash-Uncensored-4.05bpw-h6-exl3` (public 4.05 bpw `mul1` uncensored EXL3 + native MTP, 153.8 GiB; auto-splits cold experts into pinned RAM while keeping ~140+ hot experts/layer + 16 promote-on-miss slots in VRAM).
  - Also supports gated abliterated alternatives (`exl3:4bpw-tensorfold-ablit`, `exl3:4bpw-cyber`) when `HF_TOKEN` has repo access, or `exl3:sc-4.10bpw` (`turboderp/GLM-5.3-Flash-exl3`).
- **NemoChonk-Flash 422B-A24B** (`nemochonk`, default `exl3:3.5bpw`):
  - `benoitc42/nemochonk-flash-422b-exl3-mul1-3.5bpw` (public 3.5 bpw `mul1` EXL3 + 6.1 GiB native `model-mtp.safetensors`, 184.0 GiB; auto-overrides the repo's shifted Unigram `tokenizer.json` with a Tekken-aligned 262K BPE `tokenizer.json`).
  - Also supports `exl3:4bpw-pruned` (`BobClawblaw/...-EXL3-4bpw-Pruned`, 180.6 GiB), `exl3:3.5bpw-dhnj54` (gated), `exl3:3.0bpw`, or any `--repo <owner/repo>` override.
- **Zero-disk HF Direct-to-RAM Streaming (`--stream`)**:
  - Colab's `/content` overlay disk caps sustained writes and reads around ~300 MiB/s. Passing `--stream` mounts the Hugging Face repo via a rolling 16 GiB `/dev/shm` FUSE daemon (`HF_XET_HIGH_PERFORMANCE=1` + 16-way range-curl fallback, `os.pread` fd cache, idle `/dev/shm` reaper), streaming shards straight into VRAM + pinned RAM with zero local disk writes and zero GCS storage cost.

### Plan locally before allocating a G4

```bash
bin/colab-g4 catalog

# GLM-5.3-Flash (4.05bpw uncensored EXL3, 4x512K / 4x768K / 4x1M)
bin/colab-g4 plan glm --ctx 512k --parallel 4 --show-engine-config

# NemoChonk-Flash (3.5bpw EXL3, 4x512K / 4x768K)
bin/colab-g4 plan nemochonk --ctx 512k --parallel 4 --show-engine-config
```

### Build the prebuilt Ubuntu 24.04 `exllamav3` + `tabbyAPI` `sm_120` package locally

```bash
bin/build-colab-artifact exllamav3 --arch 120
```

This creates `dist/colab-artifacts/exllamav3-tabbyapi-cu13-sm120-glibc2.39.tar.gz`
(containing `tabbyAPI`, `torch 2.11.0+cu130`, `triton`, `flash-linear-attention`,
and `exllamav3 1.7.5+cu132`) and validates all generated TabbyAPI configs
against `TabbyConfigModel.model_validate(...)` inside Ubuntu 24.04 before
packing.

### Provision and connect

Default connectivity opens a local SSH tunnel over `colab ssh --proxy-mode`
(`http://127.0.0.1:18081/v1`) and registers `colab-<session>` in
`~/.config/llms/endpoints.json` so OpenCode and `pi` auto-discover the models:

```bash
# Direct-from-HF zero-disk streaming straight into VRAM/RAM (recommended on Colab G4)
HF_TOKEN=... bin/colab-g4 up nemochonk -s g4 --ctx 512k --parallel 4 --stream --artifact-dir dist/colab-artifacts
```

Optional remote HTTPS tunnel fronted by `llama-swap-auth` with an ephemeral
`0600` Bearer key:

```bash
HF_TOKEN=... bin/colab-g4 up glm -s g4 --ctx 768k --parallel 4 --tunnel cloudflared
```

Teardown stops the tunnel, removes the ephemeral entry from `endpoints.json`,
and runs `colab stop -s g4`:

```bash
bin/colab-g4 down -s g4
```

## Local Container E2E Verification

```bash
tests/e2e/colab_container/run_e2e.sh
```
