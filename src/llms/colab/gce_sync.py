"""Fast, low-cost Hugging Face -> GCS caching via disposable Spot GCE workers."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from ..errors import ManagerError
from .gcs import (
    DEFAULT_GCS_BUCKET,
    GCS_JSON_API,
    _auth_headers,
    _quota_project,
    ensure_bucket,
    list_objects,
    model_gcs_prefix,
)
from .gdrive import get_access_token

COMPUTE_API = "https://compute.googleapis.com/compute/v1"
SERVICE_USAGE_API = "https://serviceusage.googleapis.com/v1"
DEFAULT_GCE_ZONES = (
    "us-central1-a",
    "us-central1-b",
    "us-central1-c",
    "us-central1-f",
    "us-east4-a",
    "us-east5-a",
)
DEFAULT_GCE_MACHINE_TYPE = "n2-standard-16"
DEFAULT_GCE_IMAGE = "projects/debian-cloud/global/images/family/debian-12"
DEFAULT_GCE_DISK_GIB = 30
DEFAULT_GCE_DISK_TYPE = "pd-balanced"


@dataclass(frozen=True)
class RepoSyncSpec:
    repo: str
    revision: str = "main"
    prefix: str = ""

    def resolved_prefix(self) -> str:
        return self.prefix or model_gcs_prefix(self.repo)


def _api_json(
    url: str,
    access_token: str,
    *,
    quota_project: str | None = None,
    method: str = "GET",
    body: dict | None = None,
    timeout: float = 45.0,
    opener=urllib.request.urlopen,
) -> dict:
    extra = {"Content-Type": "application/json"} if body is not None else None
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers=_auth_headers(access_token, quota_project, extra),
        method=method,
    )
    try:
        with opener(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise ManagerError(f"GCP API {method} {url} failed (HTTP {exc.code}): {detail}") from exc


def ensure_compute_api(
    access_token: str,
    project: str,
    *,
    poll_timeout: float = 180.0,
    log=print,
    opener=urllib.request.urlopen,
) -> None:
    """Enable compute.googleapis.com on the project if currently disabled."""
    svc_url = f"{SERVICE_USAGE_API}/projects/{urllib.parse.quote(project, safe='')}/services/compute.googleapis.com"
    info = _api_json(svc_url, access_token, quota_project=project, opener=opener)
    if info.get("state") == "ENABLED":
        return
    log(f"[gce-sync] enabling compute.googleapis.com on {project}...")
    op = _api_json(f"{svc_url}:enable", access_token, quota_project=project, method="POST", opener=opener)
    deadline = time.monotonic() + poll_timeout
    while not op.get("done"):
        if time.monotonic() >= deadline:
            raise ManagerError("timed out enabling compute.googleapis.com")
        op_name = op.get("name")
        if not op_name:
            break
        time.sleep(2.0)
        op = _api_json(f"{SERVICE_USAGE_API}/{op_name.lstrip('/')}", access_token, quota_project=project, opener=opener)
    if op.get("error"):
        raise ManagerError(f"failed enabling compute.googleapis.com: {op['error']}")


def get_default_compute_service_account(
    access_token: str,
    project: str,
    *,
    retries: int = 12,
    opener=urllib.request.urlopen,
) -> str:
    """Return the project's default Compute Engine service account email."""
    url = f"{COMPUTE_API}/projects/{urllib.parse.quote(project, safe='')}"
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            info = _api_json(url, access_token, quota_project=project, opener=opener)
            sa = info.get("defaultServiceAccount")
            if sa:
                return sa
        except ManagerError as exc:
            last_err = exc
            if "HTTP 403" in str(exc) and "has not been used" in str(exc) and attempt + 1 < retries:
                time.sleep(5.0)
                continue
            raise
        time.sleep(2.0)
    raise ManagerError(f"could not determine default Compute Engine service account for {project}: {last_err}")


def ensure_bucket_writer_iam(
    access_token: str,
    bucket: str,
    service_account_email: str,
    *,
    quota_project: str | None = None,
    opener=urllib.request.urlopen,
) -> bool:
    """Ensure the GCE service account holds roles/storage.objectAdmin on the target bucket."""
    member = f"serviceAccount:{service_account_email}"
    iam_url = f"{GCS_JSON_API}/b/{urllib.parse.quote(bucket, safe='')}/iam"
    policy = _api_json(iam_url, access_token, quota_project=quota_project, opener=opener)
    bindings = list(policy.get("bindings") or [])
    for b in bindings:
        if b.get("role") == "roles/storage.objectAdmin" and member in (b.get("members") or []):
            return False
    for b in bindings:
        if b.get("role") == "roles/storage.objectAdmin":
            b["members"] = sorted(set(b.get("members") or []) | {member})
            break
    else:
        bindings.append({"role": "roles/storage.objectAdmin", "members": [member]})
    policy["bindings"] = bindings
    _api_json(iam_url, access_token, quota_project=quota_project, method="PUT", body=policy, opener=opener)
    return True


def render_worker_startup_script() -> str:
    """Return the self-contained, generic startup script run inside the disposable GCE worker."""
    return r"""#!/usr/bin/env bash
set -uo pipefail
exec > >(tee -a /var/log/llms-gcs-sync.log) 2>&1

META="http://metadata.google.internal/computeMetadata/v1"
MH="Metadata-Flavor: Google"

meta() {
  curl -fsS -H "$MH" "$META/$1"
}

PROJECT_ID="$(meta project/project-id)"
ZONE_FULL="$(meta instance/zone)"
ZONE="${ZONE_FULL##*/}"
INSTANCE_NAME="$(meta instance/name)"
CONFIG_JSON="$(meta instance/attributes/sync-config)"
SELF_DELETE="$(python3 -c 'import json,sys; print("1" if json.loads(sys.argv[1]).get("self_delete", True) else "0")' "$CONFIG_JSON")"
MAX_MINS="$(python3 -c 'import json,sys; print(int(json.loads(sys.argv[1]).get("max_runtime_minutes", 90)))' "$CONFIG_JSON")"

self_delete() {
  if [ "$SELF_DELETE" != "1" ]; then
    echo "[gce-worker] self_delete disabled; leaving $INSTANCE_NAME running"
    return 0
  fi
  echo "[gce-worker] self-deleting instance $INSTANCE_NAME in $ZONE..."
  sleep 5
  TOKEN="$(meta instance/service-accounts/default/token | python3 -c 'import json,sys; print(json.load(sys.stdin)["access_token"])' || true)"
  if [ -n "$TOKEN" ]; then
    curl -sS -X DELETE -H "Authorization: Bearer $TOKEN" \
      "https://compute.googleapis.com/compute/v1/projects/${PROJECT_ID}/zones/${ZONE}/instances/${INSTANCE_NAME}" >/dev/null || true
  fi
}

trap self_delete EXIT

# Hard watchdog so the VM can never run away even if a process hangs.
(
  sleep $((MAX_MINS * 60))
  echo "[gce-worker] watchdog timeout (${MAX_MINS}m) reached; self-deleting..."
  self_delete
) &
WATCHDOG_PID=$!

echo "[gce-worker] host=$(hostname) cpus=$(nproc) ram=$(free -h | awk '/Mem:/{print $2}') zone=${ZONE}"

STAGE_DIR="/var/tmp/hf-gcs-stage"
DISK_STAGE_DIR="/var/tmp/hf-gcs-disk-stage"
mkdir -p "$DISK_STAGE_DIR"
RAM_GIB="$(awk '/MemTotal:/ {printf "%d", $2/1024/1024}' /proc/meminfo)"
if [ -b /dev/nvme0n1 ] && ! mountpoint -q /mnt/localssd; then
  echo "[gce-worker] formatting local NVMe SSD /dev/nvme0n1..."
  mkfs.ext4 -F -m 0 -E lazy_itable_init=0,lazy_journal_init=0,discard /dev/nvme0n1 >/dev/null
  mkdir -p /mnt/localssd
  mount -o discard,defaults /dev/nvme0n1 /mnt/localssd
  STAGE_DIR="/mnt/localssd/hf-gcs-stage"
elif [ "$RAM_GIB" -ge 24 ] && ! mountpoint -q /mnt/ramstage; then
  TMPFS_GIB=$((RAM_GIB * 3 / 4))
  mkdir -p /mnt/ramstage
  mount -t tmpfs -o "size=${TMPFS_GIB}G" tmpfs /mnt/ramstage
  STAGE_DIR="/mnt/ramstage/hf-gcs-stage"
  echo "[gce-worker] mounted ${TMPFS_GIB}G RAM tmpfs at /mnt/ramstage (zero disk I/O bottleneck)"
fi
mkdir -p "$STAGE_DIR"
df -h "$STAGE_DIR" "$DISK_STAGE_DIR"

if ! command -v gcloud >/dev/null 2>&1; then
  echo "[gce-worker] ERROR: gcloud not found on image"
  exit 2
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "[gce-worker] installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
  export PATH="/root/.local/bin:$PATH"
fi

VENV_DIR="/opt/hf-sync-venv"
if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[gce-worker] installing huggingface_hub + hf_xet..."
  uv venv -q "$VENV_DIR"
  uv pip install -q --python "$VENV_DIR/bin/python" "huggingface_hub>=0.32" "hf_xet>=1.1"
fi

gcloud config set storage/parallel_composite_upload_enabled True >/dev/null 2>&1 || true
gcloud config set storage/parallel_composite_upload_threshold 150M >/dev/null 2>&1 || true
gcloud config set storage/parallel_composite_upload_component_size 128M >/dev/null 2>&1 || true
gcloud config set storage/process_count 8 >/dev/null 2>&1 || true
gcloud config set storage/thread_count 4 >/dev/null 2>&1 || true

cat <<'PY' > /opt/gce_hf_gcs_worker.py
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

from huggingface_hub import HfApi, hf_hub_download

META = "http://metadata.google.internal/computeMetadata/v1"
MH = {"Metadata-Flavor": "Google"}


def get_meta_token() -> str:
    req = urllib.request.Request(f"{META}/instance/service-accounts/default/token", headers=MH)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))["access_token"]


def list_gcs_prefix(bucket: str, prefix: str) -> dict[str, int]:
    out: dict[str, int] = {}
    page_token = None
    while True:
        params = {"prefix": prefix, "fields": "items(name,size),nextPageToken", "maxResults": "1000"}
        if page_token:
            params["pageToken"] = page_token
        url = f"https://storage.googleapis.com/storage/v1/b/{urllib.parse.quote(bucket, safe='')}/o?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {get_meta_token()}"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for it in data.get("items") or []:
            out[it["name"]] = int(it["size"])
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return out


def upload_status(bucket: str, status_object: str, payload: dict) -> None:
    if not status_object:
        return
    qs = urllib.parse.urlencode({"uploadType": "media", "name": status_object})
    url = f"https://storage.googleapis.com/upload/storage/v1/b/{urllib.parse.quote(bucket, safe='')}/o?{qs}"
    body = json.dumps(payload, indent=2).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {get_meta_token()}",
            "Content-Type": "application/json",
            "Content-Length": str(len(body)),
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        resp.read()


def list_hf_files(repo: str, revision: str, hf_token: str | None) -> list[tuple[str, int]]:
    api = HfApi(token=hf_token or None)
    files: list[tuple[str, int]] = []
    for entry in api.list_repo_tree(repo_id=repo, revision=revision, recursive=True):
        size = getattr(entry, "size", None)
        path = getattr(entry, "path", None)
        if path and size is not None:
            lfs = getattr(entry, "lfs", None)
            if lfs and getattr(lfs, "size", None):
                size = int(lfs.size)
            files.append((path, int(size)))
    files.sort(key=lambda x: (-x[1], x[0]))
    return files


def sync_repo(
    bucket: str,
    repo: str,
    revision: str,
    prefix: str,
    stage_root: Path,
    *,
    download_workers: int,
    upload_workers: int,
    max_staged_files: int,
    hf_token: str | None,
) -> dict:
    t0 = time.monotonic()
    hf_files = list_hf_files(repo, revision, hf_token)
    existing = list_gcs_prefix(bucket, prefix)
    total_bytes = sum(sz for _, sz in hf_files)
    todo = [(p, sz) for p, sz in hf_files if existing.get(prefix + p) != sz]
    already_bytes = total_bytes - sum(sz for _, sz in todo)
    short = repo.split("/")[-1]
    print(
        f"[sync {short}] repo={repo}@{revision} -> gs://{bucket}/{prefix} "
        f"files={len(hf_files)} total={total_bytes/1024**3:.2f} GiB "
        f"cached={len(hf_files)-len(todo)} ({already_bytes/1024**3:.2f} GiB) todo={len(todo)}",
        flush=True,
    )
    if not todo:
        return {
            "repo": repo,
            "prefix": prefix,
            "files": len(hf_files),
            "uploaded_files": 0,
            "total_bytes": total_bytes,
            "uploaded_bytes": 0,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "verified": True,
        }

    repo_stage = stage_root / repo.replace("/", "--")
    disk_repo_stage = Path(os.environ.get("DISK_STAGE_DIR", "/var/tmp/hf-gcs-disk-stage")) / repo.replace("/", "--")
    for d in (repo_stage, disk_repo_stage):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    dl_q: queue.Queue = queue.Queue()
    ul_q: queue.Queue = queue.Queue()
    stage_sem = threading.BoundedSemaphore(max(1, max_staged_files))
    for item in todo:
        dl_q.put(item)

    lock = threading.Lock()
    stats = {
        "dl_bytes": 0,
        "dl_time": 0.0,
        "ul_bytes": 0,
        "ul_time": 0.0,
        "done_files": 0,
    }
    errors: list[BaseException] = []
    stop_event = threading.Event()

    def dl_worker():
        while not stop_event.is_set():
            try:
                rfn, sz = dl_q.get_nowait()
            except queue.Empty:
                return
            stage_sem.acquire()
            if stop_event.is_set():
                stage_sem.release()
                dl_q.task_done()
                return
            try:
                last_err = None
                local_path = None
                stage_usage = shutil.disk_usage(repo_stage)
                target_stage = repo_stage if sz < int(stage_usage.total * 0.5) else disk_repo_stage
                for attempt in range(1, 5):
                    try:
                        ts = time.monotonic()
                        local_path = hf_hub_download(
                            repo_id=repo,
                            filename=rfn,
                            revision=revision,
                            local_dir=str(target_stage),
                            token=hf_token or None,
                        )
                        dt = max(0.001, time.monotonic() - ts)
                        with lock:
                            stats["dl_bytes"] += sz
                            stats["dl_time"] += dt
                        if sz >= 50 * 1024 * 1024:
                            print(
                                f"[dl {short}] {rfn}: {sz/1024**3:.2f} GiB in {dt:.1f}s ({sz/dt/1024**2:.0f} MiB/s)",
                                flush=True,
                            )
                        break
                    except Exception as exc:
                        last_err = exc
                        print(f"[dl-retry {attempt}/4 {short}] {rfn}: {exc}", flush=True)
                        time.sleep(min(20, 3 * attempt))
                if local_path is None:
                    raise RuntimeError(f"download failed for {rfn}: {last_err}")
                ul_q.put((rfn, Path(local_path), sz))
            except BaseException as exc:
                stage_sem.release()
                with lock:
                    errors.append(exc)
                stop_event.set()
            finally:
                dl_q.task_done()

    def ul_worker():
        while True:
            item = ul_q.get()
            if item is None:
                ul_q.task_done()
                return
            rfn, local_path, sz = item
            dst = f"gs://{bucket}/{prefix}{rfn}"
            try:
                if not stop_event.is_set():
                    last_err = None
                    ok = False
                    for attempt in range(1, 5):
                        ts = time.monotonic()
                        proc = subprocess.run(
                            ["gcloud", "storage", "cp", "--quiet", str(local_path), dst],
                            capture_output=True,
                            text=True,
                        )
                        dt = max(0.001, time.monotonic() - ts)
                        if proc.returncode == 0:
                            ok = True
                            with lock:
                                stats["ul_bytes"] += sz
                                stats["ul_time"] += dt
                                stats["done_files"] += 1
                            if sz >= 50 * 1024 * 1024:
                                wall = max(0.1, time.monotonic() - t0)
                                agg = (already_bytes + stats["ul_bytes"]) / 1024**3
                                wall_rate = stats["ul_bytes"] / wall / 1024**2
                                print(
                                    f"[ul {short}] {rfn}: {sz/1024**3:.2f} GiB in {dt:.1f}s "
                                    f"({sz/dt/1024**2:.0f} MiB/s) | total {agg:.2f}/{total_bytes/1024**3:.2f} GiB "
                                    f"(wall avg {wall_rate:.0f} MiB/s)",
                                    flush=True,
                                )
                            break
                        last_err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:300]
                        print(f"[ul-retry {attempt}/4 {short}] {rfn}: {last_err}", flush=True)
                        time.sleep(min(20, 3 * attempt))
                    if not ok:
                        raise RuntimeError(f"upload failed for {rfn}: {last_err}")
            except BaseException as exc:
                with lock:
                    errors.append(exc)
                stop_event.set()
            finally:
                try:
                    if local_path.exists():
                        local_path.unlink()
                except OSError:
                    pass
                stage_sem.release()
                ul_q.task_done()

    dl_threads = [threading.Thread(target=dl_worker, daemon=True) for _ in range(max(1, download_workers))]
    ul_threads = [threading.Thread(target=ul_worker, daemon=True) for _ in range(max(1, upload_workers))]
    for th in ul_threads:
        th.start()
    for th in dl_threads:
        th.start()

    for th in dl_threads:
        th.join()
    for _ in ul_threads:
        ul_q.put(None)
    for th in ul_threads:
        th.join()

    shutil.rmtree(repo_stage, ignore_errors=True)
    shutil.rmtree(disk_repo_stage, ignore_errors=True)

    if errors:
        raise errors[0]

    after = list_gcs_prefix(bucket, prefix)
    missing = [p for p, sz in hf_files if after.get(prefix + p) != sz]
    if missing:
        raise RuntimeError(f"post-sync verification failed for {repo}: {len(missing)} files missing/mismatched ({missing[:5]})")

    elapsed = max(0.1, time.monotonic() - t0)
    up_bytes = stats["ul_bytes"]
    print(
        f"[done {short}] VERIFIED {len(hf_files)} files ({total_bytes/1024**3:.2f} GiB), "
        f"+{up_bytes/1024**3:.2f} GiB in {elapsed:.1f}s (wall {up_bytes/elapsed/1024**2:.0f} MiB/s)",
        flush=True,
    )
    return {
        "repo": repo,
        "prefix": prefix,
        "files": len(hf_files),
        "uploaded_files": stats["done_files"],
        "total_bytes": total_bytes,
        "uploaded_bytes": up_bytes,
        "elapsed_s": round(elapsed, 2),
        "wall_mib_s": round(up_bytes / elapsed / 1024**2, 1),
        "verified": True,
    }


def main():
    cfg = json.loads(os.environ["SYNC_CONFIG_JSON"])
    bucket = cfg["bucket"]
    status_obj = cfg.get("status_object", "")
    stage_root = Path(os.environ["STAGE_DIR"])
    hf_token = cfg.get("hf_token") or None
    dl_w = int(cfg.get("download_workers", 3))
    ul_w = int(cfg.get("upload_workers", 4))
    max_staged = int(cfg.get("max_staged_files", 8))

    report = {
        "job_id": cfg.get("job_id", ""),
        "state": "RUNNING",
        "started_at": time.time(),
        "results": [],
        "error": None,
    }
    upload_status(bucket, status_obj, report)
    try:
        for spec in cfg["repos"]:
            res = sync_repo(
                bucket,
                spec["repo"],
                spec.get("revision", "main"),
                spec["prefix"],
                stage_root,
                download_workers=dl_w,
                upload_workers=ul_w,
                max_staged_files=max_staged,
                hf_token=hf_token,
            )
            report["results"].append(res)
            upload_status(bucket, status_obj, report)
        report["state"] = "SUCCEEDED"
        report["finished_at"] = time.time()
        upload_status(bucket, status_obj, report)
        print("[gce-worker] ALL REPOS SYNCED AND VERIFIED!", flush=True)
    except BaseException as exc:
        report["state"] = "FAILED"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["finished_at"] = time.time()
        try:
            upload_status(bucket, status_obj, report)
        except Exception:
            pass
        print(f"[gce-worker] FAILED: {exc}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
PY

export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_CACHE="/var/tmp/hf-cache"
export PYTHONUNBUFFERED=1
export STAGE_DIR
export DISK_STAGE_DIR
export SYNC_CONFIG_JSON="$CONFIG_JSON"

"$VENV_DIR/bin/python" -u /opt/gce_hf_gcs_worker.py
RC=$?
kill "$WATCHDOG_PID" >/dev/null 2>&1 || true
exit $RC
"""


def _build_instance_body(
    name: str,
    *,
    project: str,
    zone: str,
    machine_type: str,
    disk_gib: int,
    disk_type: str,
    local_ssd: bool,
    spot: bool,
    image: str,
    service_account_email: str,
    sync_config: dict,
) -> dict:
    disks = [
        {
            "boot": True,
            "autoDelete": True,
            "initializeParams": {
                "sourceImage": image,
                "diskSizeGb": str(disk_gib),
                "diskType": f"zones/{zone}/diskTypes/{disk_type}",
            },
        }
    ]
    if local_ssd:
        disks.append(
            {
                "type": "SCRATCH",
                "autoDelete": True,
                "interface": "NVME",
                "initializeParams": {
                    "diskType": f"zones/{zone}/diskTypes/local-ssd",
                },
            }
        )

    scheduling = (
        {
            "provisioningModel": "SPOT",
            "instanceTerminationAction": "DELETE",
            "automaticRestart": False,
            "onHostMaintenance": "TERMINATE",
        }
        if spot
        else {
            "provisioningModel": "STANDARD",
            "automaticRestart": False,
        }
    )

    return {
        "name": name,
        "machineType": f"zones/{zone}/machineTypes/{machine_type}",
        "disks": disks,
        "networkInterfaces": [
            {
                "network": f"projects/{project}/global/networks/default",
                "accessConfigs": [{"type": "ONE_TO_ONE_NAT", "name": "External NAT"}],
            }
        ],
        "serviceAccounts": [
            {
                "email": service_account_email,
                "scopes": ["https://www.googleapis.com/auth/cloud-platform"],
            }
        ],
        "scheduling": scheduling,
        "metadata": {
            "items": [
                {"key": "startup-script", "value": render_worker_startup_script()},
                {"key": "sync-config", "value": json.dumps(sync_config)},
            ]
        },
        "labels": {
            "managed-by": "llms-colab-gcs-sync",
            "job-id": re.sub(r"[^a-z0-9_-]", "-", sync_config["job_id"].lower())[:63],
        },
    }


def _wait_zone_op(
    access_token: str,
    project: str,
    zone: str,
    op_name: str,
    *,
    timeout: float = 120.0,
    opener=urllib.request.urlopen,
) -> dict:
    url = f"{COMPUTE_API}/projects/{project}/zones/{zone}/operations/{op_name}"
    deadline = time.monotonic() + timeout
    while True:
        op = _api_json(url, access_token, quota_project=project, opener=opener)
        if op.get("status") == "DONE":
            if op.get("error"):
                raise ManagerError(f"GCE operation {op_name} failed: {op['error']}")
            return op
        if time.monotonic() >= deadline:
            raise ManagerError(f"timed out waiting for GCE operation {op_name}")
        time.sleep(2.0)


def delete_gce_instance(
    access_token: str,
    project: str,
    zone: str,
    name: str,
    *,
    opener=urllib.request.urlopen,
) -> None:
    url = f"{COMPUTE_API}/projects/{project}/zones/{zone}/instances/{urllib.parse.quote(name, safe='')}"
    try:
        _api_json(url, access_token, quota_project=project, method="DELETE", opener=opener)
    except ManagerError as exc:
        if "HTTP 404" in str(exc):
            return
        raise


def _read_status_object(
    access_token: str,
    bucket: str,
    status_object: str,
    *,
    quota_project: str | None = None,
    opener=urllib.request.urlopen,
) -> dict | None:
    url = (
        f"{GCS_JSON_API}/b/{urllib.parse.quote(bucket, safe='')}/o/"
        f"{urllib.parse.quote(status_object, safe='')}?alt=media"
    )
    req = urllib.request.Request(url, headers=_auth_headers(access_token, quota_project))
    try:
        with opener(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def sync_repos_via_gce(
    bucket: str,
    repos: list[RepoSyncSpec],
    *,
    project: str | None = None,
    zones: tuple[str, ...] = DEFAULT_GCE_ZONES,
    machine_type: str = DEFAULT_GCE_MACHINE_TYPE,
    disk_gib: int = DEFAULT_GCE_DISK_GIB,
    disk_type: str = DEFAULT_GCE_DISK_TYPE,
    local_ssd: bool = False,
    spot: bool = True,
    fallback_on_demand: bool = True,
    download_workers: int = 3,
    upload_workers: int = 4,
    max_staged_files: int = 6,
    max_runtime_minutes: int = 90,
    keep_vm: bool = False,
    hf_token: str | None = None,
    log=print,
    token_fn=get_access_token,
    opener=urllib.request.urlopen,
) -> dict:
    """Provision a disposable Spot GCE worker to pull HF repos directly into GCS at multi-Gbps."""
    proj = _quota_project(project)
    if not proj:
        raise ManagerError("GCE sync requires a GCP project (pass --quota-project or set LLMS_GCP_QUOTA_PROJECT)")
    if not repos:
        raise ManagerError("at least one repo is required for GCE sync")

    token_state = {"token": token_fn(), "ts": time.monotonic()}

    def tok(force: bool = False) -> str:
        now = time.monotonic()
        if force or (now - token_state["ts"]) > 1800:
            token_state["token"] = token_fn()
            token_state["ts"] = now
        return token_state["token"]

    ensure_bucket(tok(), bucket, project=proj, opener=opener)
    ensure_compute_api(tok(), proj, log=log, opener=opener)
    sa_email = get_default_compute_service_account(tok(), proj, opener=opener)
    if ensure_bucket_writer_iam(tok(), bucket, sa_email, quota_project=proj, opener=opener):
        log(f"[gce-sync] granted roles/storage.objectAdmin on gs://{bucket} to {sa_email}")

    job_id = f"sync-{uuid.uuid4().hex[:10]}"
    instance_name = f"llms-gcs-{job_id}"
    status_object = f"_sync_jobs/{job_id}/status.json"
    sync_config = {
        "job_id": job_id,
        "bucket": bucket,
        "status_object": status_object,
        "repos": [
            {"repo": r.repo, "revision": r.revision, "prefix": r.resolved_prefix()}
            for r in repos
        ],
        "download_workers": download_workers,
        "upload_workers": upload_workers,
        "max_staged_files": max_staged_files,
        "max_runtime_minutes": max_runtime_minutes,
        "self_delete": not keep_vm,
        "hf_token": hf_token or "",
    }

    region_spot_ok: dict[str, bool] = {}
    if spot:
        for z in zones:
            reg = z.rsplit("-", 1)[0]
            if reg in region_spot_ok:
                continue
            try:
                reg_info = _api_json(
                    f"{COMPUTE_API}/projects/{proj}/regions/{reg}",
                    tok(),
                    quota_project=proj,
                    opener=opener,
                )
                spot_q = next(
                    (q for q in (reg_info.get("quotas") or []) if q.get("metric") == "PREEMPTIBLE_CPUS"),
                    None,
                )
                region_spot_ok[reg] = bool(spot_q and (spot_q.get("limit", 0) - spot_q.get("usage", 0)) >= 4)
            except Exception:
                region_spot_ok[reg] = True

    attempts: list[tuple[str, bool]] = []
    if spot:
        for z in zones:
            if region_spot_ok.get(z.rsplit("-", 1)[0], True):
                attempts.append((z, True))
        if fallback_on_demand:
            attempts.extend((z, False) for z in zones[:2])
        elif not attempts:
            attempts.extend((z, True) for z in zones)
    else:
        attempts.extend((z, False) for z in zones)

    created_zone: str | None = None
    created_spot = spot
    last_err: Exception | None = None
    for zone, use_spot in attempts:
        body = _build_instance_body(
            instance_name,
            project=proj,
            zone=zone,
            machine_type=machine_type,
            disk_gib=disk_gib,
            disk_type=disk_type,
            local_ssd=local_ssd,
            spot=use_spot,
            image=DEFAULT_GCE_IMAGE,
            service_account_email=sa_email,
            sync_config=sync_config,
        )
        url = f"{COMPUTE_API}/projects/{proj}/zones/{zone}/instances"
        try:
            op = _api_json(url, tok(), quota_project=proj, method="POST", body=body, opener=opener)
            _wait_zone_op(tok(), proj, zone, op["name"], opener=opener)
            created_zone = zone
            created_spot = use_spot
            break
        except ManagerError as exc:
            last_err = exc
            log(f"[gce-sync] create failed in {zone} ({'SPOT' if use_spot else 'STANDARD'}): {str(exc)[:220]}")
            try:
                delete_gce_instance(tok(), proj, zone, instance_name, opener=opener)
            except Exception:
                pass
    if not created_zone:
        raise ManagerError(f"failed to provision GCE sync worker in all candidate zones: {last_err}")

    log(
        f"[gce-sync] started {instance_name} ({machine_type}, {'SPOT' if created_spot else 'STANDARD'}, "
        f"disk={disk_gib}G {disk_type}{'+local-ssd' if local_ssd else ''}) in {created_zone}"
    )

    serial_next = 0
    seen_prefix = ("[gce-worker]", "[sync ", "[dl ", "[ul ", "[dl-retry", "[ul-retry", "[done ")
    deadline = time.monotonic() + (max_runtime_minutes + 5) * 60
    final_status: dict | None = None
    try:
        while time.monotonic() < deadline:
            # Stream relevant lines from GCE serial port 1
            serial_url = (
                f"{COMPUTE_API}/projects/{proj}/zones/{created_zone}/instances/{instance_name}/serialPort"
                f"?port=1&start={serial_next}"
            )
            instance_gone = False
            try:
                ser = _api_json(serial_url, tok(), quota_project=proj, opener=opener)
                contents = ser.get("contents") or ""
                if "next" in ser:
                    serial_next = int(ser["next"])
                for line in contents.splitlines():
                    stripped = line.strip()
                    if any(tag in stripped for tag in seen_prefix):
                        log(stripped)
            except ManagerError as exc:
                if "HTTP 404" in str(exc):
                    instance_gone = True
                elif "HTTP 401" in str(exc):
                    tok(force=True)

            status = _read_status_object(tok(), bucket, status_object, quota_project=proj, opener=opener)
            if status and status.get("state") in ("SUCCEEDED", "FAILED"):
                final_status = status
                break
            if instance_gone:
                # Re-check status one final time after self-deletion
                final_status = _read_status_object(tok(), bucket, status_object, quota_project=proj, opener=opener)
                break
            time.sleep(4.0)
    finally:
        if not keep_vm:
            try:
                delete_gce_instance(tok(), proj, created_zone, instance_name, opener=opener)
            except Exception as exc:
                log(f"[gce-sync] cleanup warning for {instance_name}: {exc}")

    if not final_status:
        raise ManagerError(
            f"GCE sync worker {instance_name} ended without writing status object gs://{bucket}/{status_object}"
        )
    if final_status.get("state") != "SUCCEEDED":
        raise ManagerError(f"GCE sync failed: {final_status.get('error') or final_status}")

    # Final caller-side GCS verification summary
    summary = []
    for r in repos:
        pref = r.resolved_prefix()
        objs = list_objects(tok(), bucket, prefix=pref, quota_project=proj, opener=opener)
        summary.append({
            "repo": r.repo,
            "prefix": pref,
            "objects": len(objs),
            "bytes": sum(o["size"] for o in objs),
        })
    return {
        "job_id": job_id,
        "instance": instance_name,
        "zone": created_zone,
        "machine_type": machine_type,
        "spot": created_spot,
        "results": final_status.get("results", []),
        "verified_gcs": summary,
    }
