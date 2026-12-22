# Colab G4 Audio-Video Generation (`Pika-H3-Flex` & `Minimax-h3 Singularity V3`)

`bin/colab-video` (backed by `llms.colab.video`, `llms.colab.video_server`, and
`llms.colab.video_weights`) deploys and serves MiniMax-H3-family audio-video
models **independently (one model at a time, fully resident in VRAM)** on a
Google Colab G4 runtime (NVIDIA RTX PRO 6000 Blackwell, 95.6 GiB VRAM,
~177 GiB host RAM, ~228 GiB free `/content` disk).

## Supported Models

Both models share the same MiniMax-H3 base components (`Qwen3-VL-32B` text/vision
conditioner `62.1 GiB`, `AutoencoderKLMiniMaxH3` video VAE `9.7 GiB`,
`AutoencoderKLMiniMaxH3Audio` 32 kHz stereo audio VAE `0.56 GiB`, tokenizer,
processor, and schedulers = `72.4 GiB` shared base on disk), and swap only the
`61.7 GiB` BF16 transformer partition when switching models:

| Model ID | Source Repository | Workflow(s) | Transformer Precision | Sampling |
| --- | --- | --- | --- | --- |
| `pika-h3-flex` | `Pika-Labs/Pika-H3-Flex` | `fl2va` (`t2va`/`i2va`/`l2va`/`fl2va`), `ref2va` | Full BF16 + fused rank-128 LoRA (`61.7 GiB`) | Fixed 6-step re-noise schedule |
| `singularity-v3` | `DataifyResearch/Minimax-h3_Singularity_V3` | `ref2va` (multi-image / video / audio references) | Full BF16 (`61.7 GiB`, loaded directly from single-file checkpoint) | Configurable flow-matching steps (default `30`) |

### VRAM Residency Architecture

On a 95.6 GiB GPU, the full BF16 `Qwen3-VL-32B` conditioner (`62.1 GiB`) and
full BF16 33B transformer (`61.7 GiB`) total `123.8 GiB`, so they cannot both
occupy VRAM simultaneously without lossy quantization. Instead, `video_server.py`
runs **lossless native BF16 stage-level VRAM residency** with **zero transformer
block offloading** and **zero text-encoder layer offloading**:

1. **Encode stage:** Full BF16 `Qwen3-VL-32B` runs 100% resident in VRAM, then
   moves to the host's 177 GiB RAM.
2. **Denoise stage:** Full BF16 `MiniMaxH3Transformer3DModel` (with Pika's LoRA
   fused into weights for `pika-h3-flex`, or Singularity V3's merged BF16 weights
   for `singularity-v3`) runs **100% resident in VRAM** for all denoising steps
   at full Blackwell tensor-core throughput.
3. **Decode stage:** Native FP32 video VAE and audio VAE run 100% resident in
   VRAM and emit both a muxed H.264 + 32 kHz stereo AAC `.mp4` and a standalone
   uncompressed 32 kHz stereo PCM `.wav` soundtrack.
4. Between requests, the active transformer stays pre-staged in VRAM (`~62 GiB`
   allocated on `nvidia-smi`).

## Support Scripts (`bin/colab-video`)

Assuming an active Colab G4 session `g4` with the local SSH tunnel forwarding
`127.0.0.1:18081 -> g4:18080` (opened via `bin/colab-g4` or `colab ssh -s g4 --proxy-mode`):

### 1. Serve a model independently

```bash
# Serve Pika-H3-Flex (FL2VA: text / first-frame / last-frame -> video + stereo audio)
bin/colab-video serve pika-h3-flex -s g4 --workflow fl2va

# Or serve Pika-H3-Flex (Ref2VA: omni-reference -> video + stereo audio)
bin/colab-video serve pika-h3-flex -s g4 --workflow ref2va

# Or stop Pika and serve Minimax-h3 Singularity V3 (Ref2VA full BF16)
bin/colab-video serve singularity-v3 -s g4 --steps 30
```

`serve` stops any previously running LLM or video server first (guaranteeing
independent single-model VRAM residency), ensures the required weights fit on
`/content` (pruning inactive transformer partitions automatically when free disk
space is below 78 GiB), starts `video_server.py` on `g4:18080`, and waits until
`GET /health` reports `status=ok`.

### 2. Submit a prompt and automatically download video + audio assets

```bash
# Pika-H3-Flex first-frame + prompt file -> downloads video.mp4, audio.wav, metadata.json
bin/colab-video generate \
  --prompt-file prompt.txt \
  --image first-frame.png \
  --resolution 480p \
  --duration 10 \
  --seed 42 \
  --out-dir outputs/pika

# Singularity V3 multi-reference -> downloads video.mp4, audio.wav, metadata.json
bin/colab-video generate \
  --prompt-file case01-prompt.txt \
  --ref-image ref1.png \
  --ref-image ref2.png \
  --resolution 480p \
  --duration 10 \
  --steps 30 \
  --seed 42 \
  --out-dir outputs/singularity

# Or drive everything from a JSON job specification
bin/colab-video generate --job-file my-job.json --out-dir outputs/custom
```

### 3. Asynchronous submit, status check, and download

```bash
# Queue a job without blocking
bin/colab-video submit --prompt-file prompt.txt --image first-frame.png --duration 5

# Inspect server health, VRAM, and job progress (stage + step/total_steps)
bin/colab-video status
bin/colab-video status <job_id>

# Wait for completion and download video.mp4 + audio.wav + metadata.json
bin/colab-video download <job_id> --wait --out-dir outputs/video

# Unload the active model and free 100% of GPU VRAM
bin/colab-video stop -s g4
```

## Measured Colab G4 Validation Results

Validated independently (one model loaded in VRAM at a time, full native BF16
transformer with zero block offloading) on a live Google Colab G4 (NVIDIA RTX
PRO 6000 Blackwell, `95.0 GiB` usable VRAM, `177 GiB` RAM, `236 GiB` disk):

| Model | Workflow | Validation Prompt (Model Card) | Output (`ffprobe`) | Step Time | Peak VRAM | Audio RMS / Peak |
| --- | --- | --- | --- | --- | --- | --- |
| **`Pika-H3-Flex`** | `fl2va` (fused LoRA) | Cat-cafe (`examples/assets/fl2va`, 1 image) | `h264 832×480 @ 24fps (243f, 10.125s)` + `aac 32kHz 2ch` (`1.68 MB`) | `~6.1s/step` (6 steps) | `66.78 GiB / 95.0 GiB` | `0.0756 / 0.6040` |
| **`Pika-H3-Flex`** | `fl2va` (fused LoRA) | Frog table-tennis rally (`assets/showcases/camera-rally`, 1 image) | `h264 1344×768 @ 24fps (124f, 5.167s)` + `aac 32kHz 2ch` (`2.29 MB`) | `~12s/step` (6 steps, `181.2s` warm total) | `68.73 GiB / 95.0 GiB` | Non-silent stereo |
| **`Minimax-h3_Singularity_V3`** | `ref2va` (full BF16) | Case 01 High-Altitude Mech Transformation (`assets/cases/01`, 2 ref images) | `h264 832×480 @ 24fps (124f, 5.175s)` + `aac 32kHz 2ch` (`1.24 MB`) | `~13.8s/step` (29 steps, `9.2s` warm server load) | `78.31 GiB / 95.0 GiB` | `0.1131 / 0.8781` |

Both models share the `72.4 GiB` MiniMax-H3 base directory on `/content` and fit
on Colab G4's `236 GiB` disk simultaneously (`213 GiB` used, `24 GiB` free), so
switching between `pika-h3-flex` and `singularity-v3` with `--skip-download`
takes `~10–15s` with no re-download.

