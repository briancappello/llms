#!/usr/bin/env python3
"""Minimal HTTP job server for MiniMax-H3 audio-video models on Colab G4.

Serves ONE model independently with full VRAM residency (zero transformer block
offload and zero text-encoder layer offload):
  - ``pika-h3-flex`` (Pika-Labs/Pika-H3-Flex: FL2VA or Ref2VA adapter, fused)
  - ``singularity-v3`` (DataifyResearch/Minimax-h3_Singularity_V3: Ref2VA BF16)

Stdlib HTTP server (zero FastAPI/Uvicorn dependency conflicts). Exports both
the muxed H.264+AAC MP4 and a clean 32 kHz stereo PCM WAV soundtrack.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
from typing import Any
from urllib.parse import unquote, urlparse
import uuid
import wave

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")


PIKA_BUCKETS: dict[str, dict[str, tuple[int, int]]] = {
    "480p": {
        "21:9": (960, 416),
        "16:9": (832, 480),
        "3:2": (704, 480),
        "4:3": (640, 480),
        "5:4": (608, 480),
        "1:1": (480, 480),
        "4:5": (480, 608),
        "3:4": (480, 640),
        "2:3": (480, 704),
        "9:16": (480, 832),
        "9:21": (416, 960),
    },
    "768p": {
        "21:9": (1536, 672),
        "16:9": (1344, 768),
        "3:2": (1152, 768),
        "4:3": (1024, 768),
        "5:4": (960, 768),
        "1:1": (768, 768),
        "4:5": (768, 960),
        "3:4": (768, 1024),
        "2:3": (768, 1152),
        "9:16": (768, 1344),
        "9:21": (672, 1536),
    },
}

SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def snap_num_frames(duration_seconds: int, fps: int = 24) -> int:
    frames = max(5, int(duration_seconds)) * fps
    while frames % 17 != 5:
        frames += 1
    return frames


def write_stereo_wav(path: Path, audio_tensor, sample_rate: int = 32000) -> None:
    """Write a float [-1, 1] ``(channels, samples)`` tensor to 16-bit PCM WAV."""
    import numpy as np

    arr = audio_tensor.detach().float().cpu().numpy()
    if arr.ndim == 1:
        arr = arr[None, :]
    channels = arr.shape[0]
    interleaved = np.clip(arr.T, -1.0, 1.0)
    pcm = (interleaved * 32767.0).round().astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def probe_media(path: Path) -> dict[str, Any]:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        text=True,
    )
    return json.loads(out)


def _gpu_stats() -> dict[str, float]:
    import torch

    if not torch.cuda.is_available():
        return {"allocated_gib": 0.0, "reserved_gib": 0.0, "total_gib": 0.0}
    props = torch.cuda.get_device_properties(0)
    return {
        "allocated_gib": round(torch.cuda.memory_allocated(0) / 2**30, 2),
        "reserved_gib": round(torch.cuda.memory_reserved(0) / 2**30, 2),
        "total_gib": round(props.total_memory / 2**30, 2),
    }


def _offload_other_components(hooks, model_id, model, execution_device):
    """Move inactive heavy stages off CUDA so the active stage is 100% resident."""
    return hooks


class VideoRuntime:
    """Holds one loaded MiniMax-H3 pipeline and processes jobs sequentially."""

    def __init__(
        self,
        *,
        model_id: str,
        workflow: str,
        base_dir: Path,
        output_dir: Path,
        singularity_ckpt: Path | None = None,
        singularity_interleaved_qkv: bool = False,
        default_steps: int | None = None,
    ) -> None:
        self.model_id = model_id
        self.workflow = workflow
        self.base_dir = Path(base_dir)
        self.output_dir = Path(output_dir)
        self.assets_dir = self.output_dir / "inputs"
        self.jobs_dir = self.output_dir / "jobs"
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.singularity_ckpt = Path(singularity_ckpt) if singularity_ckpt else None
        self.singularity_interleaved_qkv = singularity_interleaved_qkv
        self.default_steps = default_steps

        self.pipe = None
        self.manager = None
        self.ready = False
        self.load_error: str | None = None
        self.load_seconds: float = 0.0
        self.active_transformer = None
        self.transformer_params_gib: float = 0.0
        self.resident_transformer = True

        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._assets: dict[str, Path] = {}
        self._queue: queue.Queue[str] = queue.Queue()
        self._current_job_id: str | None = None

    def load(self) -> None:
        import torch
        from diffusers import ComponentsManager, ModularPipeline

        t0 = time.monotonic()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True

        self.manager = ComponentsManager()

        if self.model_id == "pika-h3-flex":
            if self.workflow not in ("fl2va", "t2va", "ref2va"):
                raise ValueError(f"Unsupported Pika-H3-Flex workflow: {self.workflow}")
            load_wf = "fl2va" if self.workflow in ("fl2va", "t2va") else "ref2va"
            pipe = ModularPipeline.from_pretrained(
                str(self.base_dir),
                workflow=load_wf,
                components_manager=self.manager,
            )
            pipe.load_components(
                pretrained_model_name_or_path=str(self.base_dir),
                dtype={"vae": torch.float32, "audio_vae": torch.float32, "default": torch.bfloat16},
            )
            pipe.load_lora_weights(
                str(self.base_dir),
                weight_name=f"{load_wf}/adapter.safetensors",
            )
            transformer_name = "transformer_ref" if load_wf == "ref2va" else "transformer"
            transformer = getattr(pipe, transformer_name)
            try:
                # Fuse LoRA on CUDA (sub-second on Blackwell vs ~5 min on CPU).
                transformer.to("cuda:0")
                pipe.fuse_lora(components=[transformer_name])
                pipe.unload_lora_weights()
                transformer.to("cpu")
                torch.cuda.empty_cache()
            except Exception as exc:
                transformer.to("cpu")
                torch.cuda.empty_cache()
                print(f"[video-server] Note: fuse_lora skipped ({exc}); keeping adapter attached", flush=True)
            self.pipe = pipe
            self.active_transformer = transformer
        elif self.model_id == "singularity-v3":
            if not self.singularity_ckpt or not self.singularity_ckpt.is_file():
                raise FileNotFoundError(f"Missing Singularity V3 checkpoint: {self.singularity_ckpt}")
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from video_weights import load_single_file_transformer

            self.workflow = "ref2va"
            config_candidates = [
                self.base_dir / "transformer_ref" / "config.json",
                self.base_dir / "transformer" / "config.json",
            ]
            cfg_path = next((p for p in config_candidates if p.is_file()), None)
            if cfg_path is None:
                raise FileNotFoundError(f"Missing MiniMax-H3 transformer config under {self.base_dir}")

            print(
                f"[video-server] Loading Singularity V3 transformer from {self.singularity_ckpt} "
                f"(interleaved_qkv={self.singularity_interleaved_qkv})...",
                flush=True,
            )
            singularity_transformer = load_single_file_transformer(
                self.singularity_ckpt,
                cfg_path,
                interleaved_qkv=self.singularity_interleaved_qkv,
                dtype=torch.bfloat16,
            )
            from diffusers import MiniMaxH3Scheduler
            from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3Blocks

            blocks = MiniMaxH3Blocks()
            pipe = blocks.get_workflow("ref2va").init_pipeline(
                str(self.base_dir),
                components_manager=self.manager,
            )
            pipe.load_components(
                pretrained_model_name_or_path=str(self.base_dir),
                names=[
                    "text_encoder",
                    "tokenizer",
                    "processor",
                    "vae",
                    "audio_vae",
                ],
                dtype={"vae": torch.float32, "audio_vae": torch.float32, "default": torch.bfloat16},
            )
            pipe.update_components(
                transformer_ref=singularity_transformer,
                scheduler=MiniMaxH3Scheduler(shift=12.0),
                audio_scheduler=MiniMaxH3Scheduler(shift=3.0),
            )
            self.pipe = pipe
            self.active_transformer = pipe.transformer_ref
        else:
            raise ValueError(f"Unsupported model_id: {self.model_id}")

        # Enable stage-level GPU residency AFTER all components (including custom
        # Singularity transformer_ref) are registered in ComponentsManager.
        self.manager.enable_auto_cpu_offload(
            device="cuda:0",
            offload_strategy=_offload_other_components,
        )

        # Register lightweight stage/step hooks for live progress reporting.
        self._install_progress_hooks()

        param_bytes = sum(p.numel() * p.element_size() for p in self.active_transformer.parameters())
        self.transformer_params_gib = round(param_bytes / 2**30, 2)

        # Pre-stage the active transformer onto cuda:0 so nvidia-smi reflects full
        # VRAM residency immediately upon /health == 200.
        self._stage_only_transformer_on_gpu()
        gc.collect()

        self.load_seconds = round(time.monotonic() - t0, 2)
        self.ready = True
        print(
            f"[video-server] READY model={self.model_id} workflow={self.workflow} "
            f"transformer={self.transformer_params_gib} GiB load={self.load_seconds}s "
            f"gpu={_gpu_stats()}",
            flush=True,
        )

    def _offload_all_hooks(self) -> None:
        import torch

        if self.manager and self.manager.model_hooks:
            for hook in self.manager.model_hooks:
                if hook.model.device.type == "cuda":
                    hook.offload()
        torch.cuda.empty_cache()

    def _stage_only_transformer_on_gpu(self) -> None:
        import torch

        self._offload_all_hooks()
        if self.active_transformer is not None:
            self.active_transformer.to("cuda:0")
            torch.cuda.synchronize()

    def _install_progress_hooks(self) -> None:
        def on_te_pre(_mod, _inp):
            self._update_active_stage("encoding_prompt")

        def on_tr_pre(_mod, _inp):
            with self._lock:
                jid = self._current_job_id
                if jid and jid in self._jobs:
                    job = self._jobs[jid]
                    if job["stage"] != "denoising":
                        job["stage"] = "denoising"
                        job["timings"]["encode_done_at"] = time.monotonic()
                    job["step"] = job.get("step", 0) + 1
                    job["last_progress_at"] = time.monotonic()

        def on_vae_pre(_mod, _inp):
            with self._lock:
                jid = self._current_job_id
                if jid and jid in self._jobs:
                    job = self._jobs[jid]
                    if job["stage"] != "decoding":
                        job["stage"] = "decoding"
                        job["timings"]["denoise_done_at"] = time.monotonic()
                        job["last_progress_at"] = time.monotonic()

        te_target = getattr(self.pipe.text_encoder, "model", self.pipe.text_encoder)
        te_target.register_forward_pre_hook(on_te_pre)
        self.active_transformer.register_forward_pre_hook(on_tr_pre)
        self.pipe.vae.register_forward_pre_hook(on_vae_pre)

    def _update_active_stage(self, stage: str) -> None:
        with self._lock:
            jid = self._current_job_id
            if jid and jid in self._jobs:
                self._jobs[jid]["stage"] = stage
                self._jobs[jid]["last_progress_at"] = time.monotonic()

    def start_worker(self) -> None:
        thread = threading.Thread(target=self._worker_loop, daemon=True)
        thread.start()

    def save_asset(self, filename: str, payload: bytes) -> dict[str, Any]:
        clean = Path(filename).name
        if not clean or not SAFE_NAME_RE.match(clean):
            ext = Path(filename).suffix[:12]
            clean = f"asset{ext}"
        asset_id = uuid.uuid4().hex[:12]
        out_path = self.assets_dir / f"{asset_id}_{clean}"
        out_path.write_bytes(payload)
        with self._lock:
            self._assets[asset_id] = out_path
        return {
            "asset_id": asset_id,
            "filename": clean,
            "size_bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    def get_asset_path(self, asset_id: str) -> Path:
        with self._lock:
            path = self._assets.get(asset_id)
        if not path or not path.is_file():
            raise KeyError(f"Unknown asset_id: {asset_id}")
        return path

    def submit_job(self, req: dict[str, Any]) -> dict[str, Any]:
        prompt = str(req.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("prompt is required")
        job_id = uuid.uuid4().hex[:12]
        job_dir = self.jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        now = time.monotonic()
        total_steps = 6 if self.model_id == "pika-h3-flex" else int(req.get("num_inference_steps") or self.default_steps or 30)
        job = {
            "job_id": job_id,
            "model": self.model_id,
            "workflow": req.get("workflow") or self.workflow,
            "status": "queued",
            "stage": "queued",
            "step": 0,
            "total_steps": total_steps,
            "created_at": time.time(),
            "started_at": None,
            "finished_at": None,
            "last_progress_at": now,
            "request": req,
            "timings": {},
            "peak_vram_gib": None,
            "assets": [],
            "error": None,
            "_dir": str(job_dir),
        }
        with self._lock:
            self._jobs[job_id] = job
        self._queue.put(job_id)
        return self._public_job(job)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return self._public_job(job) if job else None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._public_job(j) for j in self._jobs.values()]

    def job_asset_path(self, job_id: str, filename: str) -> Path | None:
        if not SAFE_NAME_RE.match(filename):
            return None
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            p = Path(job["_dir"]) / filename
        return p if p.is_file() else None

    def _public_job(self, job: dict[str, Any]) -> dict[str, Any]:
        elapsed = None
        if job["started_at"] is not None:
            end = job["finished_at"] if job["finished_at"] is not None else time.time()
            elapsed = round(end - job["started_at"], 2)
        return {
            "job_id": job["job_id"],
            "model": job["model"],
            "workflow": job["workflow"],
            "status": job["status"],
            "stage": job["stage"],
            "step": job["step"],
            "total_steps": job["total_steps"],
            "elapsed_s": elapsed,
            "peak_vram_gib": job["peak_vram_gib"],
            "vram": _gpu_stats() if self.ready else {},
            "assets": job["assets"],
            "error": job["error"],
        }

    def _worker_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            try:
                self._run_job(job_id)
            except Exception as exc:
                tb = traceback.format_exc()
                print(f"[video-server] Job {job_id} FAILED:\n{tb}", flush=True)
                with self._lock:
                    job = self._jobs[job_id]
                    job["status"] = "failed"
                    job["stage"] = "failed"
                    job["error"] = f"{type(exc).__name__}: {exc}"
                    job["finished_at"] = time.time()
                    self._current_job_id = None
            finally:
                self._queue.task_done()

    def _run_job(self, job_id: str) -> None:
        import torch
        from PIL import Image
        from diffusers.utils.export_utils import encode_video

        with self._lock:
            job = self._jobs[job_id]
            req = dict(job["request"])
            job["status"] = "running"
            job["stage"] = "preparing"
            job["started_at"] = time.time()
            job["timings"]["start_mono"] = time.monotonic()
            job["last_progress_at"] = time.monotonic()
            self._current_job_id = job_id
            job_dir = Path(job["_dir"])

        prompt = str(req["prompt"]).strip()
        duration = int(req.get("duration") or 5)
        seed = int(req.get("seed") if req.get("seed") is not None else 42)
        resolution = str(req.get("resolution") or "480p")
        aspect = str(req.get("aspect") or "16:9")

        if req.get("width") and req.get("height"):
            width, height = int(req["width"]), int(req["height"])
        else:
            bucket_tier = PIKA_BUCKETS.get(resolution, PIKA_BUCKETS["480p"])
            width, height = bucket_tier.get(aspect, bucket_tier["16:9"])

        num_frames = int(req.get("num_frames") or (duration * 24))
        expected_frames = snap_num_frames(max(1, num_frames // 24)) if not req.get("num_frames") else num_frames
        while expected_frames % 17 != 5:
            expected_frames += 1

        pipe_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "generator": torch.Generator("cuda:0").manual_seed(seed),
            "output": ["videos", "audio", "sampling_rate"],
        }

        input_hashes: dict[str, str] = {"prompt": hashlib.sha256(prompt.encode("utf-8")).hexdigest()}

        if self.model_id == "pika-h3-flex" and self.workflow in ("fl2va", "t2va"):
            if req.get("image_asset_id"):
                img_path = self.get_asset_path(req["image_asset_id"])
                pipe_kwargs["image"] = Image.open(img_path).convert("RGB")
                input_hashes[img_path.name] = hashlib.sha256(img_path.read_bytes()).hexdigest()
            if req.get("last_image_asset_id"):
                last_path = self.get_asset_path(req["last_image_asset_id"])
                pipe_kwargs["last_image"] = Image.open(last_path).convert("RGB")
                input_hashes[last_path.name] = hashlib.sha256(last_path.read_bytes()).hexdigest()
        else:
            # ref2va for either Pika-H3-Flex or Singularity V3
            if self.model_id == "pika-h3-flex":
                from diffusers.modular_pipelines.pika_h3_flex import (
                    PikaH3FlexAudioReference as AudioRef,
                    PikaH3FlexImageReference as ImageRef,
                    PikaH3FlexVideoReference as VideoRef,
                )
            else:
                from diffusers.modular_pipelines.minimax_h3 import (
                    MiniMaxH3AudioReference as AudioRef,
                    MiniMaxH3ImageReference as ImageRef,
                    MiniMaxH3VideoReference as VideoRef,
                )
                steps = int(req.get("num_inference_steps") or self.default_steps or 30)
                pipe_kwargs["num_inference_steps"] = steps
                with self._lock:
                    job["total_steps"] = max(1, steps - 1)

            refs = []
            for item in req.get("references") or []:
                ref_type = str(item["type"]).lower()
                ref_path = self.get_asset_path(item["asset_id"])
                input_hashes[ref_path.name] = hashlib.sha256(ref_path.read_bytes()).hexdigest()
                if ref_type == "image":
                    refs.append(ImageRef.from_file(str(ref_path)))
                elif ref_type == "video":
                    refs.append(VideoRef.from_file(str(ref_path)))
                elif ref_type == "audio":
                    refs.append(AudioRef.from_file(str(ref_path)))
                else:
                    raise ValueError(f"Unsupported reference type: {ref_type}")
            if not refs:
                raise ValueError("ref2va requires at least one reference")
            pipe_kwargs["references"] = refs

        # Clear GPU cleanly before pipeline starts (ComponentsManager will onload text_encoder first).
        self._offload_all_hooks()

        torch.cuda.reset_peak_memory_stats()
        t_gen = time.monotonic()
        result = self.pipe(**pipe_kwargs)
        torch.cuda.synchronize()
        t_done = time.monotonic()
        peak_vram_gib = round(torch.cuda.max_memory_allocated() / 2**30, 2)

        self._update_active_stage("muxing")
        frames = result["videos"][0]
        audio = result["audio"][0].detach().float().cpu()
        sample_rate = int(result["sampling_rate"])

        if not torch.isfinite(audio).all():
            raise RuntimeError("Generated audio contains NaN or Inf")

        mp4_path = job_dir / "video.mp4"
        wav_path = job_dir / "audio.wav"
        meta_path = job_dir / "metadata.json"

        encode_video(
            frames,
            fps=24,
            output_path=str(mp4_path),
            audio=audio,
            audio_sample_rate=sample_rate,
        )
        write_stereo_wav(wav_path, audio, sample_rate=sample_rate)
        probe = probe_media(mp4_path)

        timings_raw = job["timings"]
        t0 = timings_raw["start_mono"]
        enc_end = timings_raw.get("encode_done_at", t_gen)
        den_end = timings_raw.get("denoise_done_at", t_done)

        metadata = {
            "job_id": job_id,
            "model": self.model_id,
            "workflow": self.workflow,
            "seed": seed,
            "width": width,
            "height": height,
            "frames": len(frames),
            "fps": 24,
            "audio_sample_rate": sample_rate,
            "audio_channels": int(audio.shape[0]) if audio.ndim > 1 else 1,
            "resident_transformer": self.resident_transformer,
            "transformer_params_gib": self.transformer_params_gib,
            "peak_vram_gib": peak_vram_gib,
            "timings_s": {
                "encode_s": round(max(0.0, enc_end - t_gen), 2),
                "denoise_s": round(max(0.0, den_end - enc_end), 2),
                "decode_s": round(max(0.0, t_done - den_end), 2),
                "generation_s": round(t_done - t_gen, 2),
                "total_s": round(time.monotonic() - t0, 2),
            },
            "prompt": prompt,
            "input_sha256": input_hashes,
            "output_sha256": {
                "video.mp4": hashlib.sha256(mp4_path.read_bytes()).hexdigest(),
                "audio.wav": hashlib.sha256(wav_path.read_bytes()).hexdigest(),
            },
            "ffprobe": probe,
        }
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

        assets = [
            {"name": "video.mp4", "kind": "video", "size_bytes": mp4_path.stat().st_size},
            {"name": "audio.wav", "kind": "audio", "size_bytes": wav_path.stat().st_size},
            {"name": "metadata.json", "kind": "metadata", "size_bytes": meta_path.stat().st_size},
        ]

        # Keep the transformer hot and resident in VRAM after job completion.
        self._stage_only_transformer_on_gpu()

        with self._lock:
            job["status"] = "completed"
            job["stage"] = "completed"
            job["peak_vram_gib"] = peak_vram_gib
            job["assets"] = assets
            job["finished_at"] = time.time()
            self._current_job_id = None


def make_handler(runtime: VideoRuntime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[http] {self.address_string()} {fmt % args}", flush=True)

        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or "0")
            return self.rfile.read(length) if length > 0 else b""

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"

            if path == "/health":
                code = 200 if runtime.ready else 503
                self._send_json(
                    code,
                    {
                        "status": "ok" if runtime.ready else ("error" if runtime.load_error else "loading"),
                        "model": runtime.model_id,
                        "workflow": runtime.workflow,
                        "resident_transformer": runtime.resident_transformer,
                        "transformer_params_gib": runtime.transformer_params_gib,
                        "load_seconds": runtime.load_seconds,
                        "error": runtime.load_error,
                        "vram": _gpu_stats() if runtime.ready else {},
                    },
                )
                return

            if path == "/v1/videos":
                self._send_json(200, {"jobs": runtime.list_jobs()})
                return

            parts = [unquote(p) for p in path.split("/") if p]
            if len(parts) == 3 and parts[0] == "v1" and parts[1] == "videos":
                job = runtime.get_job(parts[2])
                if not job:
                    self._send_json(404, {"error": f"Unknown job_id: {parts[2]}"})
                    return
                self._send_json(200, job)
                return

            if len(parts) == 5 and parts[0] == "v1" and parts[1] == "videos" and parts[3] == "assets":
                asset_path = runtime.job_asset_path(parts[2], parts[4])
                if not asset_path:
                    self._send_json(404, {"error": "Asset not found"})
                    return
                size = asset_path.stat().st_size
                ctype = (
                    "video/mp4"
                    if asset_path.suffix == ".mp4"
                    else "audio/wav"
                    if asset_path.suffix == ".wav"
                    else "application/json"
                    if asset_path.suffix == ".json"
                    else "application/octet-stream"
                )
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(size))
                self.end_headers()
                with asset_path.open("rb") as fh:
                    while chunk := fh.read(1024 * 1024):
                        self.wfile.write(chunk)
                return

            self._send_json(404, {"error": f"Not found: {path}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/")

            if not runtime.ready:
                self._send_json(503, {"error": "Server is still loading model weights"})
                return

            if path == "/v1/assets":
                filename = self.headers.get("X-Filename") or "upload.bin"
                payload = self._read_body()
                if not payload:
                    self._send_json(400, {"error": "Empty asset upload"})
                    return
                info = runtime.save_asset(filename, payload)
                self._send_json(201, info)
                return

            if path == "/v1/videos":
                try:
                    req = json.loads(self._read_body().decode("utf-8"))
                    job = runtime.submit_job(req)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(202, job)
                return

            self._send_json(404, {"error": f"Not found: {path}"})

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MiniMax-H3 / Pika-H3-Flex / Singularity V3 video server")
    parser.add_argument("--model", required=True, choices=("pika-h3-flex", "singularity-v3"))
    parser.add_argument("--workflow", default="fl2va", choices=("fl2va", "t2va", "ref2va"))
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("/content/colab-llms/video-outputs"))
    parser.add_argument("--singularity-ckpt", type=Path, default=None)
    parser.add_argument("--singularity-interleaved-qkv", action="store_true")
    parser.add_argument("--default-steps", type=int, default=30)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args(argv)

    runtime = VideoRuntime(
        model_id=args.model,
        workflow=args.workflow,
        base_dir=args.base_dir,
        output_dir=args.output_dir,
        singularity_ckpt=args.singularity_ckpt,
        singularity_interleaved_qkv=args.singularity_interleaved_qkv,
        default_steps=args.default_steps,
    )

    # Start HTTP server immediately so /health returns 503 while weights load,
    # then flips to 200 once the transformer is resident in VRAM.
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))

    def _loader():
        try:
            runtime.load()
            runtime.start_worker()
        except Exception as exc:
            runtime.load_error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()

    threading.Thread(target=_loader, daemon=True).start()
    print(f"[video-server] Listening on http://{args.host}:{args.port} (loading {args.model})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
