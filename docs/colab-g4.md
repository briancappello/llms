# Dynamic Colab G4 Provisioning

`llms colab` (and the thin wrapper `bin/colab-g4`) dynamically provisions a
Google Colab G4 runtime (NVIDIA RTX PRO 6000 Blackwell, 96 GiB VRAM, `sm_120`,
~177 GiB RAM, Ubuntu 24.04.5 LTS / glibc 2.39) using `llms` + `llama-swap` on
the remote host (via the PID-managed `process` service backend, requiring no
`systemd`) and connects it back to your local machine.

## Prerequisites & GCP Setup (Colab Public API)

Allocating G4, H100, and other Colab runtimes from the CLI uses the **Colab
Public API** (`colaboratory.googleapis.com/v1beta`), which requires a Google
Cloud *quota project* passed via `X-Goog-User-Project` (`--quota-project` or
`LLMS_GCP_QUOTA_PROJECT`). **No billing account is required** for the Colab
Public API itself (compute units are billed through your Colab subscription).

### 1. Required GCP API and IAM permissions

On any GCP project you own or have access to (`<PROJECT_ID>`):

- **Enable the Colab Public API** (requires **`roles/serviceusage.serviceUsageAdmin`**, or Owner/Editor, one-time):
  ```bash
  gcloud services enable colaboratory.googleapis.com --project=<PROJECT_ID>
  ```
- **Caller quota permission** (required for any user calling the API with `X-Goog-User-Project`):
  - **`serviceusage.services.use`** — included in **Service Usage Consumer** (`roles/serviceusage.serviceUsageConsumer`), Editor, or Owner on `<PROJECT_ID>`.
- Alternatively, newer `google-colab-cli` releases provide a one-command helper:
  ```bash
  colab init-gcp-project-for-public-api --existing-project <PROJECT_ID>
  colab test-public-api
  ```

### 2. Authentication (`oauth2` vs `adc`)

- **Default (`oauth2`):** Any `colab` command bootstraps an OAuth2 token cached in your OS keyring with the required `colaboratory` and `userinfo.email` scopes.
- **Application Default Credentials (`--auth=adc`):** User ADC tokens must explicitly request all four scopes:
  ```bash
  gcloud auth application-default login \
    --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
  gcloud auth application-default set-quota-project <PROJECT_ID>
  ```

Export the quota project once in your shell (or pass `--quota-project <PROJECT_ID>` to `bin/colab-g4`):

```bash
export LLMS_GCP_QUOTA_PROJECT=<PROJECT_ID>
```

### 3. Optional: GCP permissions for GCS / Google Drive artifact caching

For model weights, direct-from-HF `--stream` is faster and requires no cloud
storage. If you also want to cache prebuilt engine tarballs (`exllamav3` /
`llama.cpp`) in GCS or Google Drive:

- **Google Drive cache (`--gdrive-cache`):** Enable `drive.googleapis.com` on `<PROJECT_ID>` (no billing required).
- **GCS cache (`--gcs-bucket` / `gcs-sync`):**
  - Link a Billing Account to `<PROJECT_ID>` (requires **`roles/billing.user`** on the Billing Account and **`roles/billing.projectManager`** or Owner on `<PROJECT_ID>`).
  - Enable `storage.googleapis.com` (and `compute.googleapis.com` if using disposable GCE sync workers).
  - For GCE sync workers, grant **`roles/storage.objectAdmin`** on the bucket to the project's Compute Engine service account (`<PROJECT_NUMBER>-compute@developer.gserviceaccount.com`).

---

## Single Unified Colab Blackwell Image Policy (Strictly Enforced)

There is **strictly ONE image/artifact** for Google Colab across this entire repository:

- **Canonical artifact key:** `colab-blackwell-cu13` (`colab-blackwell-cu13-glibc2.39.tar.gz`)
- **Supported GPUs (Blackwell NVIDIA only):** `sm_100;sm_120` (e.g., Colab G4 RTX PRO 6000 Blackwell `sm_120`, B200/GB200 `sm_100`). Non-Blackwell GPUs (`sm_75` T4, `sm_80` A100, `sm_89` L4, `sm_90` H100) are rejected mechanically by `llms colab` and `bin/build-colab-artifact`.
- **No per-engine or per-model images:** Every non-`mock` engine in `src/llms/colab/data/profiles.json` MUST declare `"artifact_key": "colab-blackwell-cu13"` (enforced at catalog load time and in unit tests). `bin/build-colab-artifact` refuses per-engine image targets (`exllamav3`, `maya`, `llama.cpp`, `basalt`, `strata`).
- **Complete batteries-included payload:** The single unified image unpacks directly into `/content/colab-llms` and includes:
  - **All multi-session concurrent inference engines** (compiled for Blackwell `sm_100;sm_120` with offline Python wheelhouses): `exllamav3` + `tabbyAPI` (with local patches baked), `maya` (`mw00/project-maya`), and `llama.cpp` *(single-slot engines like Basalt are intentionally excluded)*
  - **Orchestration & scripts:** `llama-swap`, `llms` CLI/package (`llms-src/`), `bin/*` (`build-engine`, `colab-g4`, `colab-video`, `space-audit`), `config/*`, `patches/*`
  - **Development & benchmarking tooling:** `bench/`, `tools/`, `uv`, `cmake`, `ninja`, `post-restore.sh`, and `ARTIFACT_INFO.json`
- **Build on Colab G4 and push directly to Google Drive (nothing stored on localhost):** Always build the unified image natively on a Colab G4 Blackwell VM and upload it straight from G4 to Google Drive (`colab-llms-cache`) so only build scripts live locally:

```bash
# Build the single unified Blackwell image on Colab G4 and push G4 -> Google Drive (zero local tarballs)
bin/build-colab-artifact --on-colab -s g4
```

---

## Primary Target Stack: Unified Colab Blackwell Engines (`ExLlamaV3`, `Project Maya`, `llama.cpp`)

Default configuration is tuned for **long-context agentic coding** with **4
simultaneous sessions**, **MoE pinned-RAM expert streaming**, **sparse KV system-RAM
offload** (`sparse_kv_sysmem_layers=999`), **MTP + hybrid code-edit drafting**, and
**Q8 KV cache**:

- **Perplexity Hydra 1 Flash 321B-A18B** (`hydra`, default `exl3:4bpw-mtp` on `exllamav3`):
  - Self-converted 4.05 bpw `mul1` EXL3 (head 6 bpw, native layer-45 MTP 4 bpw, vision 6 bpw; `153.85 GiB` across 23 shards) stored in Google Drive (`colab-llms-cache/hydra-1-flash-exl3-4.05bpw-h6-mtp`). Streams directly from Google Drive into VRAM + pinned RAM via zero-disk `/dev/shm` FUSE (`--stream --gdrive-cache`) with `mtp=3, dyn=0.35, dmr=12, 4×512K Q8 KV`.
  - Also supports `gguf:q4-k-xl` (`Xylolabs/hydra-1-flash-GGUF`, `182.2 GiB`) and `gguf:iq4-xs` (`143.1 GiB`) on `maya` (`hydra@maya`).
- **GLM-5.3-Flash** (`glm`, default `exl3:4bpw-ablit`):
  - `MikeRoz/GLM-5.3-Flash-Uncensored-4.05bpw-h6-exl3` (public 4.05 bpw `mul1` uncensored EXL3 + native MTP, 153.8 GiB; auto-splits cold experts into pinned RAM while keeping ~140+ hot experts/layer + 16 promote-on-miss slots in VRAM).
  - Also supports gated abliterated alternatives (`exl3:4bpw-tensorfold-ablit`, `exl3:4bpw-cyber`) when `HF_TOKEN` has repo access, or `exl3:sc-4.10bpw` (`turboderp/GLM-5.3-Flash-exl3`).
- **NemoChonk-Flash 422B-A24B** (`nemochonk`, default `exl3:3.5bpw`):
  - `benoitc42/nemochonk-flash-422b-exl3-mul1-3.5bpw` (public 3.5 bpw `mul1` EXL3 + 6.1 GiB native `model-mtp.safetensors`, 184.0 GiB; auto-overrides the repo's shifted Unigram `tokenizer.json` with a Tekken-aligned 262K BPE `tokenizer.json` and replaces its placeholder `chat_template.jinja` with the native Mistral Tekken template).
  - Also supports `exl3:4bpw-pruned` (`BobClawblaw/...-EXL3-4bpw-Pruned`, 180.6 GiB), `exl3:3.5bpw-dhnj54` (gated), `exl3:3.0bpw`, or any `--repo <owner/repo>` override.
- **DeepSeek-V4.1-Flash** (`deepseek`, default `exl3:2.9bpw-ablit`):
  - `Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw` (198.3 GiB EXL3 core + 189.1 GiB external FP8 Engram shards). With `--stream`, only the 2 Engram shards are placed on local `/content` disk and symlinked into the FUSE mount for native kernel `pread()` lookups, while the 41 core shards stream straight into VRAM + pinned RAM with zero extra disk usage.
- **Zero-disk HF Direct-to-RAM Streaming (`--stream`)**:
  - Colab's `/content` overlay disk caps sustained writes and reads around ~300 MiB/s. Passing `--stream` mounts the Hugging Face repo via a rolling `/dev/shm` FUSE daemon (`HF_XET_HIGH_PERFORMANCE=1` + 16-way range-curl fallback, `os.pread` fd cache, dynamic `/proc/meminfo` `MemAvailable` budget, whole-mount post-load idle reaper), streaming shards straight into VRAM + pinned RAM at multi-GB/s bursts with zero local disk writes and zero cloud storage cost.
  - `llama-swap`'s `healthCheckTimeout` is derived dynamically from model size and a minimum healthy throughput floor (`120s + disk_gib * 1024 / 180 MiB/s`) so stalled or thrashing loads trip the circuit breaker promptly.

### Plan locally before allocating a G4

```bash
bin/colab-g4 catalog

# GLM-5.3-Flash (4.05bpw uncensored EXL3, 4x512K / 4x768K / 4x1M)
bin/colab-g4 plan glm --ctx 512k --parallel 4 --show-engine-config

# NemoChonk-Flash (3.5bpw EXL3, 4x512K / 4x768K)
bin/colab-g4 plan nemochonk --ctx 512k --parallel 4 --show-engine-config
```

### Build the single unified Colab Blackwell image on Colab G4 → Google Drive

```bash
# Builds all concurrent Blackwell engines (exllamav3, maya, llama.cpp) + configs + scripts + dev tooling on G4
# and pushes colab-blackwell-cu13-glibc2.39.tar.gz straight from G4 -> Google Drive (zero local tarballs)
bin/build-colab-artifact --on-colab -s g4
```

This uploads `colab-blackwell-cu13-glibc2.39.tar.gz` directly from Colab G4 into
your Google Drive `colab-llms-cache` folder (restored on future Colab Blackwell
sessions via `--gdrive-cache`, with nothing stored locally except build scripts).

### Provision and connect

Default connectivity opens a local SSH tunnel over `colab ssh --proxy-mode`
(`http://127.0.0.1:18081/v1`) and registers `colab-<session>` in
`~/.config/llms/endpoints.json` so OpenCode and `pi` auto-discover the models:

```bash
# Restore unified Blackwell image from Google Drive + direct-from-HF zero-disk streaming (recommended on Colab G4)
HF_TOKEN=... bin/colab-g4 up nemochonk -s g4 --ctx 512k --parallel 4 --stream --gdrive-cache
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

## Measured Colab G4 Benchmark Results (`4×512K Q8 KV`)

Measured on a live Google Colab G4 runtime (NVIDIA RTX PRO 6000 Blackwell, 95.6 GiB
VRAM `sm_120`, 24-core / 48-thread AMD EPYC 9B45, 176.9 GiB RAM, 236 GiB `/content`
disk) with `exllamav3 1.7.5+cu132`, `tabbyAPI`, Q8 KV cache, sparse KV system-RAM
offload (`sparse_kv_sysmem_layers=999`), 23 physical CPU MoE threads, and direct-from-HF
`--stream` FUSE loading:

| Model | Variant | Tuned Config (`4×512K`) | Load Time (`--stream`) | Prefill (`8K / 16K / 32K / 64K`) | `betterbench --quick` C=1 Median | Concurrency Agg (`C=1 / 2 / 4 / 8`) | Report |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Perplexity Hydra-1-Flash** (321B-A18B) | `exl3:4bpw-mtp` (153.85 GiB, Drive + `expert_stats.json`) | `split=141` (`SPLIT_AUTO=1` non-uniform `68..178`), `PROMOTE=1`, `INTERVAL=4`, `BUDGET=8`, `mtp=3`, `dyn=0.35`, `dmr=12`, `chunk=8192` | `3.5m` (0 disk via `--stream`) | **`3,253 t/s`** (26.7K cold) | **`73.0 t/s`** (`65.6` wall; cold first reply `53.5 t/s`) | **`C=4: 99.6–111.1 wall / 110.8–123.5 t/s server`** (`26.4–32.3 t/s/req`, `82–85%` live VRAM hit rate) | Live G4 validated |
| **GLM-5.3-Flash** (320B-A18B) | `exl3:4bpw-ablit` (153.8 GiB) | `split=140`, `mtp=3`, `dyn=0.35`, `dmr=12`, `chunk=4096` | ~5m (0 disk) | `1,709 / 2,065 / 2,250 / 2,382 t/s` | `64.5 t/s` (`code: 62.8`, `file_edit: 67.0`, `json: 72.9`, `summ: 76.8`) | `58.1 / 67.4 / 78.7 / 79.7 t/s` (peak coding C=4: `97.2` wall / `113.3 t/s` sum) | [JSON](../results/betterbench/glm-5.3-flash-4x512k-tuned.json) · [HTML](../results/betterbench/glm-5.3-flash-4x512k-tuned.html) |
| **NemoChonk-Flash** (422B-A24B) | `exl3:3.5bpw` (184.0 GiB) | `split=372`, `mtp=5`, `dyn=0.25`, `dmr=12`, Tekken tokenizer/template overrides | `620.5s` (0 disk) | `1,757 / 2,129 / 2,340 / 2,458 t/s` | `48.3 t/s` (`code: 46.6`, `file_edit: 57.6`, `json: 59.8`, `math: 60.3`) | `44.7 / 53.1 / 67.5 / 67.1 t/s` (peak coding C=4: `98.4` wall / `119.5 t/s` sum) | [JSON](../results/betterbench/nemochonk-flash-4x512k-tuned.json) · [HTML](../results/betterbench/nemochonk-flash-4x512k-tuned.html) |
| **DeepSeek-V4.1-Flash** (rev 1214) | `exl3:2.9bpw-ablit` (198.3 GiB core + 189.1 GiB FP8 Engram) | `split=248`, `EXL3_SKIP_ENGRAM_COPY=1`, Engram disk symlinks | `340.7s` (peak `1,709 MiB/s`) | **~73–85 t/s** cold (disk-IOPS bound) | Warm `C=1: 67–73 t/s` | Warm `C=4: 80–96 t/s` | Not recommended on Colab G4 (see below) |

### Key Tuning & Platform Findings

- **Colab G4 DDR5 host memory wall (`145 GB/s`):** Live hardware profiling on `g4-standard-48` measured `1,464 GB/s` GPU GDDR7, `56.8 GB/s` PCIe Gen5 H2D, and **`140–147 GB/s` host DDR5 STREAM read bandwidth** (saturated by 12 cores; 4K vs 2MB THP is flat, and `/sys` is mounted read-only). Because 300B–422B EXL3 models spill ~50% of routed experts to host RAM, decode is strictly bounded by `145 GB/s / (active_bytes_per_tok × cpu_miss_rate)` while the RTX PRO 6000 sits at `30–47%` GPU util (`~188 W`) and all 24 physical EPYC cores peg at 100%.
- **Pre-seeded `expert_stats.json` + `EXL3_MOE_CPU_PROMOTE=2` + `split=141` + `chunk_size=8192`:**
  - Ephemeral Colab VMs boot with empty `~/.cache/exllamav3/expert_stats/`, placing arbitrary `identity [0..first)` in VRAM (`47.55%` hit rate on Hydra) instead of frequency-ranked experts (`80–84%` live VRAM hit rate). Storing `expert_stats.json` alongside weights in Google Drive and auto-seeding `~/.cache/exllamav3/expert_stats/` in `run-tabby.sh` eliminates the cold-start cliff (`8.5 → 52.4 t/s` first reply; `36.5 → 64.1 t/s` cold C=1).
  - ExLlamaV3 carves `EXL3_MOE_CPU_PROMOTE` spare swap slots *inside* `first = E - split_k` as permanently empty transfer buffers; lowering `EXL3_MOE_CPU_PROMOTE` from `16 → 2` (with `PROMOTE_BUDGET=8`) and stopping `auto_cpu_moe_split()` from subtracting `promote_slots` reclaims **+25 live VRAM experts/layer** (`120 → 145/288` on Hydra at `94.6 / 97.9 GiB` VRAM), pushing C=4 from `73.4–81.6 t/s` → **`91.0 wall / 100.1 t/s server`** (+23–26%) and `chunk_size=8192` lifts 26.7K prefill from `2,459 → 3,210 t/s` (+30.5%).
- **Auto non-uniform per-layer expert split (`EXL3_MOE_CPU_SPLIT_AUTO=1`) + `PROMOTE=1` + `PROMOTE_INTERVAL=4`:**
  - Early `glm5_next` MoE layers (`L0–L3`, `layers.3..6`) have much flatter routing entropy (`H ≈ 8.05 bits`, `31–34%` miss under uniform `split=141`, causing `2.4–2.6 ms` exposed CPU wait each) than deep layers `L15–L38` (`H ≈ 7.1–7.3 bits`, `8–10%` miss, already hidden behind GPU compute).
  - Our idempotent `block_sparse_mlp_cpu.py` patch (`EXL3_MOE_CPU_SPLIT_AUTO=1`) reallocates the exact same total VRAM slot budget across layers by global routing probability (`~205–228` GPU slots in `L0–L3`, `~110–130` in deep layers), cutting worst-layer exposed CPU wait by **2.3×** (`2.65 → 1.10 ms` C=4; `0.82 → 0.35 ms` C=1) and lifting live hit rate to **`82–85%`**.
  - Dropping `EXL3_MOE_CPU_PROMOTE=2 → 1` (+42 live VRAM experts across 42 layers) and setting `EXL3_MOE_CPU_PROMOTE_INTERVAL=4` (amortizing the synchronous `3.1 ms/step` `ev.synchronize()` promote hook by 4× to `0.78 ms/step`) while keeping `mtp=3 / dmr=12` pushed Hydra to **`73.0 t/s` C=1**, **`99.6–111.1` wall / `110.8–123.5 t/s` server C=4** (`26.4–32.3 t/s/req`), and **`3,253 t/s` 26.7K prefill**.
- **Physical CPU MoE threads (`23` vs `32`):** Allocating 32 CPU MoE threads on a 24-core host creates 8 SMT stragglers and starves the CUDA dispatch thread; keeping `23` physical cores (`cpu_moe_threads=23`) with full MTP LM head (`sparse_draft_head=0`) gives the highest single-stream and concurrent throughput.
- **MTP concurrency gating (`draft_max_rows=12`):** Allows MTP drafting to stay active across 4 concurrent agentic sessions (`4 × (1 + 2–3)` rows) instead of shutting off at `C≥2`.
- **DeepSeek-V4.1-Flash Engram disk wall on Colab G4:** DeepSeek-V4.1-Flash's 189.1 GiB external FP8 Engram table requires high random-4KB read IOPS (`pread` per token on cold prompts). Colab's `/content` network-backed overlay disk tops out at ~1,700 random-4KB IOPS (~7 MiB/s), throttling cold prefill to `~73–85 t/s` despite fast warm decode (`67–73 t/s`). DeepSeek-V4.1-Flash requires local NVMe SSDs (100K+ IOPS) or ≥384 GiB host RAM for practical long-context prefill and is therefore not recommended on Colab G4.

## Two-Command Interactive Hydra Workflow (`bin/hydra-up` + `bin/hydra-chat`)

For interactive multi-repo architectural research and auditing on Perplexity
Hydra-1-Flash, use the two high-level commands:

```bash
# 1. Stand up & warm-load a hot-swappable G4 server (default: 1x G4, 8 peers × 512K Q8 KV)
bin/hydra-up                    # single G4 (8x512K Q8)
bin/hydra-up --instances 2      # optional 2x G4 pool (each 4x512K Q8 behind prefix-sticky proxy -> ~228-246 t/s agg, ~28-32 t/s/peer!)
bin/hydra-up --status           # inspect live G4 endpoint/pool & warm status
bin/hydra-up --down             # tear down all G4 instance(s) & pool proxy when finished

# 2. Auto-attach an interactive multi-repo 8-peer split-pane TUI (effort=high, kernel RO via bwrap)
bin/hydra-chat ~/dev/homelab ~/dev/homelab-estate ~/dev/ortus-nova-specs

# Or run a one-shot cross-repo audit against the same hot G4 server/pool:
bin/hydra-chat --run "Map every schema boundary and shared helper across these repos" \
  ~/dev/homelab ~/dev/homelab-estate
```

- **Optional `2× G4` Pool (`--instances 2`):** Provisions two Colab G4 instances in parallel (`g4` on `:18081` + `g4-2` on `:18082`, each running our championship `4×512K Q8` `split=141` config) fronted by a local prefix-sticky OpenAI proxy (`http://127.0.0.1:18089/v1`). Each Hydra peer's unique immutable `messages[0]` system prompt is pinned to one G4 (4 peers per G4), preserving **95–100% KV cache hit rates**, keeping **MTP speculative decoding active 100% of the time** (`C ≤ 4` per G4), and lifting per-peer speed from `~7–14 t/s` → **`~26–32 t/s`** across all 8 peers. `bin/hydra-chat` auto-attaches to the pool with zero extra flags.

- **Why `8×512K Q8` + `--effort high` is the default (quality-first):**
  - Perplexity's Hydra-1-Flash WANDR reward climbs monotonically with peer count (`K=1: 65.5%`, `K=4: 80.6%`, `K=16: 87.3%` zero-shot), and `high`/`max` reasoning effort drives deeper decomposition and negative-claim verification across repositories.
  - `8×512K Q8` (**4M total KV tokens**, `~120.6 GiB` base host RAM, `split=149`, measured live on G4 at **`C=1: 66.7 t/s`, `C=4: 102.2 t/s`, `C=8: 101.1 wall / 111.8 t/s server`**, `13.3–15.2 t/s` per peer across 8 simultaneous sessions) preserves full `Q8` KV fidelity and gives enough KV headroom for 8–16 peers without evicting prefixes (use `--peers 4 --effort low` anytime you want maximum tok/s throughput instead).
- **Hot-swappable sessions & kernel-enforced read-only isolation:** `bin/hydra-up` keeps the G4 server warm (`globalTTL: 0`); every `bin/hydra-chat` run creates a fresh disposable `/tmp/hydra-session-*` workspace, binds every requested repository **read-only via `bwrap`** at both the workspace mountpoint and real host path (so peers cannot mutate your repos), auto-discovers the G4 endpoint/peer count/context window, and leaves G4 warm when you exit.

## Audio-Video Generation (`Pika-H3-Flex` & `Minimax-h3 Singularity V3`)

For independent VRAM-resident MiniMax-H3 audio-video serving, prompt submission,
and generated video/audio asset downloads on Colab G4, see
[`docs/colab-video.md`](colab-video.md) and `bin/colab-video`.

## Local Container E2E Verification

```bash
tests/e2e/colab_container/run_e2e.sh
```
