"""Colab G4 video/audio model orchestration and client support CLI.

Supports provisioning and serving MiniMax-H3-family models independently (one at
a time, fully resident in VRAM) on Colab G4, submitting prompts + multimodal
reference media, polling live stage/step progress, and downloading the
generated video (`.mp4`), stereo audio (`.wav`), and metadata (`.json`) assets.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request


DEFAULT_URL = "http://127.0.0.1:18081"
REMOTE_ROOT = "/content/colab-llms"
REMOTE_VENV = f"{REMOTE_ROOT}/engines/minimax-h3/.venv"
REMOTE_SERVER_DIR = f"{REMOTE_ROOT}/video-server"
REMOTE_MODELS_DIR = f"{REMOTE_ROOT}/video-models"
REMOTE_BASE_DIR = f"{REMOTE_MODELS_DIR}/pika-h3-flex"
REMOTE_SINGULARITY_DIR = f"{REMOTE_MODELS_DIR}/singularity-v3"
REMOTE_OUTPUTS_DIR = f"{REMOTE_ROOT}/video-outputs"
REMOTE_LOG = f"{REMOTE_ROOT}/logs/video-server.log"

PIKA_REPO = "Pika-Labs/Pika-H3-Flex"
SINGULARITY_REPO = "DataifyResearch/Minimax-h3_Singularity_V3"
SINGULARITY_BF16_FILE = "Minimax-h3_Singularity_ref2va_v3_bf16.safetensors"

MODEL_ALIASES = {
    "pika": "pika-h3-flex",
    "pika-h3": "pika-h3-flex",
    "pika-h3-flex": "pika-h3-flex",
    "singularity": "singularity-v3",
    "singularity-v3": "singularity-v3",
    "minimax-h3-singularity-v3": "singularity-v3",
}


class VideoClientError(RuntimeError):
    """Raised on HTTP, asset, or job failures."""


def normalize_model_name(name: str) -> str:
    key = name.strip().lower()
    if key not in MODEL_ALIASES:
        supported = ", ".join(sorted(set(MODEL_ALIASES.values())))
        raise VideoClientError(f"Unknown video model {name!r}; expected one of: {supported}")
    return MODEL_ALIASES[key]


class VideoClient:
    """HTTP client for ``video_server.py`` (stdlib-only)."""

    def __init__(self, base_url: str = DEFAULT_URL, *, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, dict[str, Any]]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base_url + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(raw)
            except ValueError:
                body = {"error": raw or str(exc)}
            return exc.code, body
        except (OSError, urllib.error.URLError) as exc:
            raise VideoClientError(f"{method} {self.base_url}{path} failed: {exc}") from exc

    def health(self) -> tuple[int, dict[str, Any]]:
        return self._request_json("GET", "/health")

    def upload_asset(self, file_path: Path) -> dict[str, Any]:
        path = Path(file_path).expanduser().resolve()
        if not path.is_file():
            raise VideoClientError(f"Input asset file not found: {path}")
        payload = path.read_bytes()
        req = urllib.request.Request(
            self.base_url + "/v1/assets",
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/octet-stream",
                "X-Filename": path.name,
            },
        )
        # Derive upload timeout from payload size assuming a conservative 2 MiB/s floor.
        upload_timeout = max(30.0, len(payload) / (2 * 1024 * 1024) + 30.0)
        try:
            with urllib.request.urlopen(req, timeout=upload_timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise VideoClientError(f"Asset upload failed ({exc.code}): {detail}") from exc
        except (OSError, urllib.error.URLError) as exc:
            raise VideoClientError(f"Asset upload failed: {exc}") from exc

    def submit_job(self, job_payload: dict[str, Any]) -> dict[str, Any]:
        code, body = self._request_json("POST", "/v1/videos", payload=job_payload)
        if code not in (200, 202):
            raise VideoClientError(f"Job submit failed ({code}): {body.get('error', body)}")
        return body

    def get_job(self, job_id: str) -> dict[str, Any]:
        code, body = self._request_json("GET", f"/v1/videos/{job_id}")
        if code != 200:
            raise VideoClientError(f"Get job {job_id} failed ({code}): {body.get('error', body)}")
        return body

    def list_jobs(self) -> list[dict[str, Any]]:
        code, body = self._request_json("GET", "/v1/videos")
        if code != 200:
            raise VideoClientError(f"List jobs failed ({code}): {body.get('error', body)}")
        return list(body.get("jobs", []))

    def wait_for_job(
        self,
        job_id: str,
        *,
        poll_interval: float = 3.0,
        max_stall_seconds: float = 900.0,
        stream_progress: bool = True,
    ) -> dict[str, Any]:
        """Poll until job completes or fails, tripping only if progress stalls."""
        last_marker: tuple[Any, ...] | None = None
        last_progress_at = time.monotonic()

        while True:
            job = self.get_job(job_id)
            marker = (job.get("status"), job.get("stage"), job.get("step"))
            if marker != last_marker:
                last_marker = marker
                last_progress_at = time.monotonic()
                if stream_progress:
                    step = job.get("step", 0)
                    total = job.get("total_steps", 0)
                    elapsed = job.get("elapsed_s")
                    vram = (job.get("vram") or {}).get("allocated_gib")
                    step_str = f" step={step}/{total}" if job.get("stage") == "denoising" else ""
                    vram_str = f" vram={vram:.1f}GiB" if isinstance(vram, (int, float)) else ""
                    el_str = f" elapsed={elapsed:.1f}s" if isinstance(elapsed, (int, float)) else ""
                    print(
                        f"[{job_id}] status={job.get('status')} stage={job.get('stage')}"
                        f"{step_str}{vram_str}{el_str}",
                        flush=True,
                    )

            if job.get("status") == "completed":
                return job
            if job.get("status") == "failed":
                raise VideoClientError(f"Job {job_id} failed: {job.get('error')}")

            stalled = time.monotonic() - last_progress_at
            if stalled > max_stall_seconds:
                raise VideoClientError(
                    f"Job {job_id} stalled in stage={job.get('stage')} step={job.get('step')} "
                    f"for {stalled:.0f}s (limit {max_stall_seconds:.0f}s)"
                )
            time.sleep(poll_interval)

    def download_job_assets(
        self,
        job: dict[str, Any],
        out_dir: Path,
        *,
        flat: bool = False,
    ) -> list[Path]:
        """Stream-download all generated video, audio, and metadata assets."""
        job_id = job["job_id"]
        target_dir = Path(out_dir).expanduser().resolve()
        if not flat:
            target_dir = target_dir / job_id
        target_dir.mkdir(parents=True, exist_ok=True)

        downloaded: list[Path] = []
        for asset in job.get("assets") or []:
            name = asset["name"]
            url = f"{self.base_url}/v1/videos/{job_id}/assets/{name}"
            dst = target_dir / name
            tmp = target_dir / f".{name}.part"
            try:
                with urllib.request.urlopen(url, timeout=60.0) as resp, tmp.open("wb") as fh:
                    while chunk := resp.read(1024 * 1024):
                        fh.write(chunk)
                os.replace(tmp, dst)
            finally:
                if tmp.exists():
                    tmp.unlink()
            expected = asset.get("size_bytes")
            actual = dst.stat().st_size
            if expected is not None and actual != int(expected):
                raise VideoClientError(
                    f"Size mismatch downloading {name}: got {actual} bytes, expected {expected}"
                )
            downloaded.append(dst)
        return downloaded


def build_job_spec(
    *,
    prompt: str | None = None,
    prompt_file: Path | None = None,
    job_file: Path | None = None,
    workflow: str | None = None,
    resolution: str | None = None,
    aspect: str | None = None,
    width: int | None = None,
    height: int | None = None,
    duration: int | None = None,
    steps: int | None = None,
    seed: int | None = None,
    image: Path | None = None,
    last_image: Path | None = None,
    ref_images: list[Path] | None = None,
    ref_videos: list[Path] | None = None,
    ref_audios: list[Path] | None = None,
) -> dict[str, Any]:
    """Assemble a normalized job specification with resolved local media paths."""
    spec: dict[str, Any] = {}
    base_dir = Path.cwd()

    if job_file is not None:
        jf = Path(job_file).expanduser().resolve()
        if not jf.is_file():
            raise VideoClientError(f"Job file not found: {jf}")
        spec = json.loads(jf.read_text(encoding="utf-8"))
        base_dir = jf.parent
        if "prompt_file" in spec and not spec.get("prompt"):
            pf = (base_dir / spec["prompt_file"]).resolve()
            spec["prompt"] = pf.read_text(encoding="utf-8").strip()

    if prompt_file is not None:
        pf = Path(prompt_file).expanduser().resolve()
        if not pf.is_file():
            raise VideoClientError(f"Prompt file not found: {pf}")
        spec["prompt"] = pf.read_text(encoding="utf-8").strip()
    if prompt is not None:
        spec["prompt"] = prompt.strip()

    if not str(spec.get("prompt", "")).strip():
        raise VideoClientError("A prompt is required (--prompt, --prompt-file, or --job-file)")

    for key, val in (
        ("workflow", workflow),
        ("resolution", resolution),
        ("aspect", aspect),
        ("width", width),
        ("height", height),
        ("duration", duration),
        ("num_inference_steps", steps),
        ("seed", seed),
    ):
        if val is not None:
            spec[key] = val

    def _resolve(p: Path | str) -> str:
        pp = Path(p).expanduser()
        return str(pp if pp.is_absolute() else (base_dir / pp).resolve())

    if image is not None:
        spec["image_path"] = str(Path(image).expanduser().resolve())
    elif spec.get("image"):
        spec["image_path"] = _resolve(spec.pop("image"))

    if last_image is not None:
        spec["last_image_path"] = str(Path(last_image).expanduser().resolve())
    elif spec.get("last_image"):
        spec["last_image_path"] = _resolve(spec.pop("last_image"))

    refs: list[dict[str, str]] = []
    for existing in spec.get("references") or []:
        refs.append({"type": existing["type"], "path": _resolve(existing["path"])})
    for p in ref_images or []:
        refs.append({"type": "image", "path": str(Path(p).expanduser().resolve())})
    for p in ref_videos or []:
        refs.append({"type": "video", "path": str(Path(p).expanduser().resolve())})
    for p in ref_audios or []:
        refs.append({"type": "audio", "path": str(Path(p).expanduser().resolve())})
    if refs:
        spec["references"] = refs

    return spec


def upload_and_submit(client: VideoClient, spec: dict[str, Any]) -> dict[str, Any]:
    """Upload all referenced local files and submit the job to the remote server."""
    payload = {
        k: v
        for k, v in spec.items()
        if k not in ("image_path", "last_image_path", "references", "prompt_file")
    }
    if spec.get("image_path"):
        info = client.upload_asset(Path(spec["image_path"]))
        payload["image_asset_id"] = info["asset_id"]
    if spec.get("last_image_path"):
        info = client.upload_asset(Path(spec["last_image_path"]))
        payload["last_image_asset_id"] = info["asset_id"]
    if spec.get("references"):
        uploaded_refs = []
        for item in spec["references"]:
            info = client.upload_asset(Path(item["path"]))
            uploaded_refs.append({"type": item["type"], "asset_id": info["asset_id"]})
        payload["references"] = uploaded_refs
    return client.submit_job(payload)


def _colab_exec(session: str, python_code: str, *, colab_bin: str = "colab", timeout: int = 0) -> str:
    env = os.environ.copy()
    env.pop("PYTHON_KEYRING_BACKEND", None)
    cmd = [colab_bin, "exec", "-s", session, "--timeout", str(timeout)]
    proc = subprocess.run(
        cmd,
        input=python_code,
        text=True,
        capture_output=True,
        env=env,
    )
    if proc.returncode != 0:
        raise VideoClientError(
            f"colab exec -s {session} failed (rc={proc.returncode}):\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
    return proc.stdout


def _upload_remote_files(session: str, files: dict[str, Path], *, colab_bin: str = "colab") -> None:
    blobs = {
        remote_path: base64.b64encode(local_path.read_bytes()).decode("ascii")
        for remote_path, local_path in files.items()
    }
    code = (
        "import base64, os\n"
        f"blobs = {blobs!r}\n"
        "for dst, b64 in blobs.items():\n"
        "    os.makedirs(os.path.dirname(dst), exist_ok=True)\n"
        "    with open(dst, 'wb') as f:\n"
        "        f.write(base64.b64decode(b64))\n"
        "print('UPLOADED', len(blobs))\n"
    )
    _colab_exec(session, code, colab_bin=colab_bin)


def stop_remote_server(session: str, *, colab_bin: str = "colab") -> None:
    code = (
        "import subprocess\n"
        "subprocess.run('pkill -9 -f \"video_server.py|tabbyAPI|llama-swap|gcs_fuse\" || true', shell=True)\n"
        "subprocess.run('sleep 2; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader', shell=True)\n"
    )
    out = _colab_exec(session, code, colab_bin=colab_bin)
    print(out.strip(), flush=True)


def serve_remote_model(
    model_name: str,
    *,
    session: str = "g4",
    workflow: str | None = None,
    url: str = DEFAULT_URL,
    default_steps: int = 30,
    colab_bin: str = "colab",
    skip_download: bool = False,
    interleaved_qkv: bool = False,
) -> dict[str, Any]:
    """Deploy and start one video model independently on Colab G4 (resident in VRAM)."""
    model_id = normalize_model_name(model_name)
    wf = workflow or ("fl2va" if model_id == "pika-h3-flex" else "ref2va")
    if model_id == "singularity-v3":
        wf = "ref2va"

    pkg_dir = Path(__file__).resolve().parent
    _upload_remote_files(
        session,
        {
            f"{REMOTE_SERVER_DIR}/video_server.py": pkg_dir / "video_server.py",
            f"{REMOTE_SERVER_DIR}/video_weights.py": pkg_dir / "video_weights.py",
        },
        colab_bin=colab_bin,
    )

    stop_remote_server(session, colab_bin=colab_bin)

    if not skip_download:
        dl_code = _build_download_script(model_id, wf)
        print(f"[colab-video] Ensuring weights for {model_id} ({wf}) on session {session}...", flush=True)
        out = _colab_exec(session, dl_code, colab_bin=colab_bin)
        if out.strip():
            print(out.strip(), flush=True)

    cmd = [
        f"{REMOTE_VENV}/bin/python",
        f"{REMOTE_SERVER_DIR}/video_server.py",
        "--model",
        model_id,
        "--workflow",
        wf,
        "--base-dir",
        REMOTE_BASE_DIR,
        "--output-dir",
        REMOTE_OUTPUTS_DIR,
        "--default-steps",
        str(default_steps),
        "--host",
        "127.0.0.1",
        "--port",
        "18080",
    ]
    if model_id == "singularity-v3":
        cmd += ["--singularity-ckpt", f"{REMOTE_SINGULARITY_DIR}/{SINGULARITY_BF16_FILE}"]
        if interleaved_qkv:
            cmd.append("--singularity-interleaved-qkv")

    start_code = (
        "import os, subprocess\n"
        f"os.makedirs({os.path.dirname(REMOTE_LOG)!r}, exist_ok=True)\n"
        f"cmd = {cmd!r}\n"
        f"logf = open({REMOTE_LOG!r}, 'wb')\n"
        "p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "print(f'STARTED pid={p.pid}', flush=True)\n"
    )
    print(_colab_exec(session, start_code, colab_bin=colab_bin).strip(), flush=True)

    # Wait for /health == 200 using a size-derived load ceiling (62 GiB @ 150 MiB/s + 120s base).
    client = VideoClient(url)
    load_ceiling_s = 120.0 + (135.0 * 1024.0 / 150.0)
    t0 = time.monotonic()
    while time.monotonic() - t0 < load_ceiling_s:
        try:
            code, body = client.health()
            if code == 200 and body.get("status") == "ok":
                print(
                    f"[colab-video] READY {body.get('model')} ({body.get('workflow')}) "
                    f"load={body.get('load_seconds')}s vram={body.get('vram')}",
                    flush=True,
                )
                return body
            if body.get("status") == "error":
                raise VideoClientError(f"Remote video server failed to load: {body.get('error')}")
        except VideoClientError as exc:
            if "failed to load" in str(exc):
                raise
        time.sleep(4.0)
    raise VideoClientError(f"Timed out waiting for {model_id} at {url}/health after {load_ceiling_s:.0f}s")


def _build_download_script(model_id: str, workflow: str) -> str:
    """Build remote Python script that ensures shared base + active transformer fit on disk."""
    inner = f"""
import os, shutil, time
os.environ['HF_XET_HIGH_PERFORMANCE'] = '1'
from huggingface_hub import snapshot_download, hf_hub_download, HfApi

base_dir = {REMOTE_BASE_DIR!r}
sing_dir = {REMOTE_SINGULARITY_DIR!r}
model_id = {model_id!r}
workflow = {workflow!r}
token = os.environ.get('HF_TOKEN') or False

def free_gib():
    st = shutil.disk_usage('/content')
    return st.free / 2**30

if model_id == 'pika-h3-flex':
    other_sub = 'transformer' if workflow == 'ref2va' else 'transformer_ref'
    if free_gib() < 78.0:
        for p in (os.path.join(sing_dir, {SINGULARITY_BF16_FILE!r}), os.path.join(base_dir, other_sub)):
            if os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
            elif os.path.isfile(p):
                os.unlink(p)
elif model_id == 'singularity-v3':
    if free_gib() < 78.0:
        for sub in ('transformer', 'transformer_ref'):
            p = os.path.join(base_dir, sub)
            if os.path.isdir(p):
                for fn in os.listdir(p):
                    if fn.endswith('.safetensors'):
                        os.unlink(os.path.join(p, fn))

t0 = time.monotonic()
api = HfApi(token=token)
pika_sha = api.model_info({PIKA_REPO!r}).sha
shared_allow = [
    'modular_model_index.json',
    'scheduler/*',
    'audio_scheduler/*',
    'tokenizer/*',
    'processor/*',
    'text_encoder/*',
    'vae/*',
    'audio_vae/*',
    'transformer/config.json',
    'transformer_ref/config.json',
]
if model_id == 'pika-h3-flex':
    if workflow == 'ref2va':
        shared_allow += ['transformer_ref/*', 'ref2va/*']
    else:
        shared_allow += ['transformer/*', 'fl2va/*']

snapshot_download(repo_id={PIKA_REPO!r}, revision=pika_sha, local_dir=base_dir, allow_patterns=shared_allow, max_workers=8, token=token)

if model_id == 'singularity-v3':
    os.makedirs(sing_dir, exist_ok=True)
    sing_sha = api.model_info({SINGULARITY_REPO!r}).sha
    hf_hub_download(
        repo_id={SINGULARITY_REPO!r},
        revision=sing_sha,
        filename={SINGULARITY_BF16_FILE!r},
        local_dir=sing_dir,
        token=token,
    )

print(f'WEIGHTS_READY model={{model_id}} workflow={{workflow}} free_disk={{free_gib():.1f}}GiB elapsed={{time.monotonic()-t0:.1f}}s', flush=True)
"""
    hf_token = os.environ.get("HF_TOKEN") or ""
    return (
        "import os, shutil, subprocess, sys, threading, time\n"
        f"env = os.environ.copy()\n"
        f"env['HF_XET_HIGH_PERFORMANCE'] = '1'\n"
        f"if {hf_token!r}:\n"
        f"    env['HF_TOKEN'] = {hf_token!r}\n"
        "stop_evt = threading.Event()\n"
        "t0 = time.monotonic()\n"
        "def _beat():\n"
        "    while not stop_evt.wait(15.0):\n"
        "        free = shutil.disk_usage('/content').free / 2**30\n"
        "        print(f'[download] elapsed={time.monotonic()-t0:.0f}s free_disk={free:.1f}GiB', flush=True)\n"
        "threading.Thread(target=_beat, daemon=True).start()\n"
        f"p = subprocess.run([{f'{REMOTE_VENV}/bin/python'!r}, '-c', {inner!r}], env=env)\n"
        "stop_evt.set()\n"
        "if p.returncode != 0:\n"
        "    sys.exit(p.returncode)\n"
    )


def _verify_local_mp4(mp4_path: Path) -> dict[str, Any] | None:
    if not shutil.which("ffprobe") or not mp4_path.is_file():
        return None
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(mp4_path)],
        text=True,
    )
    probe = json.loads(out)
    v = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in probe.get("streams", []) if s.get("codec_type") == "audio"), None)
    return {
        "video": f"{v.get('codec_name')} {v.get('width')}x{v.get('height')} @{v.get('r_frame_rate')} ({v.get('nb_frames')} frames)" if v else "missing",
        "audio": f"{a.get('codec_name')} {a.get('sample_rate')}Hz {a.get('channels')}ch" if a else "missing",
        "duration_s": probe.get("format", {}).get("duration"),
        "size_mb": round(mp4_path.stat().st_size / 1024**2, 2),
    }


def _add_prompt_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--url", default=os.environ.get("LLMS_VIDEO_URL", DEFAULT_URL))
    p.add_argument("--prompt", default=None, help="Inline text prompt")
    p.add_argument("--prompt-file", type=Path, default=None, help="UTF-8 prompt text file")
    p.add_argument("--job-file", type=Path, default=None, help="JSON job specification file")
    p.add_argument("--workflow", choices=("fl2va", "t2va", "ref2va"), default=None)
    p.add_argument("--resolution", choices=("480p", "768p"), default=None)
    p.add_argument("--aspect", default=None, help="Aspect ratio bucket (e.g. 16:9, 9:16, 1:1)")
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--duration", type=int, default=None, help="Duration in seconds (5-15)")
    p.add_argument("--steps", type=int, default=None, help="Inference steps (Singularity V3)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--image", type=Path, default=None, help="Opening frame image (FL2VA)")
    p.add_argument("--last-image", type=Path, default=None, help="Ending frame image (FL2VA)")
    p.add_argument("--ref-image", type=Path, action="append", default=[], help="Reference image (repeatable, Ref2VA)")
    p.add_argument("--ref-video", type=Path, action="append", default=[], help="Reference video (repeatable, Ref2VA)")
    p.add_argument("--ref-audio", type=Path, action="append", default=[], help="Reference audio (repeatable, Ref2VA)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="colab-video",
        description="Serve MiniMax-H3 video/audio models on Colab G4 and submit/download generation jobs.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Load and serve one model independently in VRAM on Colab G4")
    p_serve.add_argument("model", help="pika-h3-flex | singularity-v3")
    p_serve.add_argument("-s", "--session", default="g4")
    p_serve.add_argument("--workflow", choices=("fl2va", "t2va", "ref2va"), default=None)
    p_serve.add_argument("--url", default=os.environ.get("LLMS_VIDEO_URL", DEFAULT_URL))
    p_serve.add_argument("--steps", type=int, default=30)
    p_serve.add_argument("--skip-download", action="store_true")
    p_serve.add_argument("--interleaved-qkv", action="store_true")

    p_stop = sub.add_parser("stop", help="Stop the remote video server and free VRAM")
    p_stop.add_argument("-s", "--session", default="g4")

    p_gen = sub.add_parser("generate", help="Submit prompt, wait for completion, and download video+audio assets")
    _add_prompt_args(p_gen)
    p_gen.add_argument("--out-dir", type=Path, default=Path("outputs/video"))
    p_gen.add_argument("--flat", action="store_true", help="Write assets directly into --out-dir without a job_id subdir")
    p_gen.add_argument("--poll-interval", type=float, default=3.0)
    p_gen.add_argument("--max-stall-seconds", type=float, default=900.0)

    p_sub = sub.add_parser("submit", help="Upload inputs and submit a generation job without waiting")
    _add_prompt_args(p_sub)

    p_stat = sub.add_parser("status", help="Inspect server health and job status")
    p_stat.add_argument("job_id", nargs="?", default=None)
    p_stat.add_argument("--url", default=os.environ.get("LLMS_VIDEO_URL", DEFAULT_URL))

    p_dl = sub.add_parser("download", help="Download completed video/audio/metadata assets for a job")
    p_dl.add_argument("job_id")
    p_dl.add_argument("--url", default=os.environ.get("LLMS_VIDEO_URL", DEFAULT_URL))
    p_dl.add_argument("--out-dir", type=Path, default=Path("outputs/video"))
    p_dl.add_argument("--flat", action="store_true")
    p_dl.add_argument("--wait", action="store_true", help="Wait for job completion before downloading")
    p_dl.add_argument("--poll-interval", type=float, default=3.0)
    p_dl.add_argument("--max-stall-seconds", type=float, default=900.0)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "serve":
            serve_remote_model(
                args.model,
                session=args.session,
                workflow=args.workflow,
                url=args.url,
                default_steps=args.steps,
                skip_download=args.skip_download,
                interleaved_qkv=args.interleaved_qkv,
            )
            return 0

        if args.cmd == "stop":
            stop_remote_server(args.session)
            return 0

        client = VideoClient(args.url)

        if args.cmd == "status":
            if args.job_id:
                print(json.dumps(client.get_job(args.job_id), indent=2))
            else:
                code, health = client.health()
                jobs = client.list_jobs() if code == 200 else []
                print(json.dumps({"health_http": code, "health": health, "jobs": jobs}, indent=2))
            return 0

        if args.cmd in ("submit", "generate"):
            spec = build_job_spec(
                prompt=args.prompt,
                prompt_file=args.prompt_file,
                job_file=args.job_file,
                workflow=args.workflow,
                resolution=args.resolution,
                aspect=args.aspect,
                width=args.width,
                height=args.height,
                duration=args.duration,
                steps=args.steps,
                seed=args.seed,
                image=args.image,
                last_image=args.last_image,
                ref_images=args.ref_image,
                ref_videos=args.ref_video,
                ref_audios=args.ref_audio,
            )
            job = upload_and_submit(client, spec)
            if args.cmd == "submit":
                print(json.dumps(job, indent=2))
                return 0
            done = client.wait_for_job(
                job["job_id"],
                poll_interval=args.poll_interval,
                max_stall_seconds=args.max_stall_seconds,
            )
            paths = client.download_job_assets(done, args.out_dir, flat=args.flat)
            mp4 = next((p for p in paths if p.suffix == ".mp4"), None)
            summary = {
                "job_id": done["job_id"],
                "model": done["model"],
                "workflow": done["workflow"],
                "elapsed_s": done.get("elapsed_s"),
                "peak_vram_gib": done.get("peak_vram_gib"),
                "downloaded": [str(p) for p in paths],
                "ffprobe": _verify_local_mp4(mp4) if mp4 else None,
            }
            print(json.dumps(summary, indent=2))
            return 0

        if args.cmd == "download":
            job = (
                client.wait_for_job(
                    args.job_id,
                    poll_interval=args.poll_interval,
                    max_stall_seconds=args.max_stall_seconds,
                )
                if args.wait
                else client.get_job(args.job_id)
            )
            if job.get("status") != "completed":
                raise VideoClientError(
                    f"Job {args.job_id} is {job.get('status')} (pass --wait to wait for completion)"
                )
            paths = client.download_job_assets(job, args.out_dir, flat=args.flat)
            mp4 = next((p for p in paths if p.suffix == ".mp4"), None)
            print(
                json.dumps(
                    {
                        "job_id": job["job_id"],
                        "downloaded": [str(p) for p in paths],
                        "ffprobe": _verify_local_mp4(mp4) if mp4 else None,
                    },
                    indent=2,
                )
            )
            return 0
    except VideoClientError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
