"""Zero-disk GCS FUSE streaming mount for direct-to-VRAM/RAM model loading on Colab G4.

Mounts a GCS model prefix (e.g. gs://ortus-nova-colab-cache-us/models/<repo>/) as a read-only
POSIX filesystem backed by a bounded rolling RAM buffer in /dev/shm:
  - Small files (<= 32 MiB: config.json, tokenizer.json, index.json, etc.) are cached in RAM on mount.
  - Large safetensors shards have their first 16 MiB header prefetched on mount so ExLlamaV3's
    SafetensorsCollection header scan completes in <1s without downloading any shard bodies.
  - When the engine reads past the header of shard i, shard i is fetched into /dev/shm via
    16-way parallel range-curl (saturating the NIC without touching Colab's throttled /content disk),
    shards i+1..i+prefetch are prefetched in the background, and older shards are evicted once
    the /dev/shm budget is exceeded.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import urllib.parse

DEFAULT_SHM_CACHE_DIR = "/dev/shm/llms-gcs-fuse"
DEFAULT_SHM_BUDGET_GIB = 24.0
DEFAULT_HEADER_PREFETCH_BYTES = 16 * 1024 * 1024
DEFAULT_SMALL_FILE_BYTES = 32 * 1024 * 1024
DEFAULT_PREFETCH_AHEAD = 2
DEFAULT_RANGE_WORKERS = 16


def build_gcs_fuse_daemon_script() -> str:
    """Return a self-contained Python script that mounts a GCS prefix via fusepy + /dev/shm rolling cache."""
    return r'''#!/usr/bin/env python3
"""Read-only FUSE filesystem streaming GCS objects through a rolling /dev/shm RAM buffer."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import errno
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

from fuse import FUSE, FuseOSError, Operations


class GcsRollingCacheFS(Operations):
    def __init__(
        self,
        *,
        bucket: str,
        prefix: str,
        token: str,
        quota_project: str,
        shm_dir: Path,
        shm_budget_bytes: int,
        header_bytes: int,
        small_file_bytes: int,
        prefetch_ahead: int,
        range_workers: int,
    ):
        self.bucket = bucket
        self.prefix = prefix.lstrip("/")
        if self.prefix and not self.prefix.endswith("/"):
            self.prefix += "/"
        self.token = token
        self.quota_project = quota_project
        self.shm_dir = shm_dir
        self.shm_dir.mkdir(parents=True, exist_ok=True)
        self.shm_budget_bytes = max(4 * 1024**3, shm_budget_bytes)
        self.header_bytes = header_bytes
        self.small_file_bytes = small_file_bytes
        self.prefetch_ahead = max(0, prefetch_ahead)
        self.range_workers = max(1, range_workers)
        self.curl = shutil.which("curl")

        self.files: dict[str, dict] = {}
        self.dirs: set[str] = {"/"}
        self.dir_entries: dict[str, list[str]] = {"/": []}
        self.shard_order: list[str] = []

        self._lock = threading.Lock()
        self._in_flight: dict[str, threading.Event] = {}
        self._in_flight_err: dict[str, Exception] = {}
        self._headers: dict[str, bytes] = {}
        self._cached_shards: OrderedDict[str, tuple[Path, int]] = OrderedDict()
        self._cached_bytes = 0
        self._prefetch_pool = ThreadPoolExecutor(max_workers=max(1, self.prefetch_ahead + 1))

        self._load_manifest()
        self._warm_metadata_and_headers()

    def _gcs_headers(self) -> dict[str, str]:
        h = {"Authorization": f"Bearer {self.token}"}
        if self.quota_project:
            h["X-Goog-User-Project"] = self.quota_project
        return h

    def _media_url(self, obj_name: str) -> str:
        enc_b = urllib.parse.quote(self.bucket, safe="")
        enc_o = urllib.parse.quote(obj_name, safe="")
        return f"https://storage.googleapis.com/storage/v1/b/{enc_b}/o/{enc_o}?alt=media"

    def _load_manifest(self) -> None:
        pt = None
        enc_b = urllib.parse.quote(self.bucket, safe="")
        while True:
            qs = {"prefix": self.prefix, "fields": "items(name,size),nextPageToken", "maxResults": "1000"}
            if pt:
                qs["pageToken"] = pt
            url = f"https://storage.googleapis.com/storage/v1/b/{enc_b}/o?{urllib.parse.urlencode(qs)}"
            req = urllib.request.Request(url, headers=self._gcs_headers())
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for item in data.get("items") or []:
                rel = item["name"][len(self.prefix):]
                if not rel or rel.endswith("/"):
                    continue
                vpath = "/" + rel.lstrip("/")
                size = int(item.get("size", 0))
                self.files[vpath] = {"object": item["name"], "size": size}
                parts = vpath.strip("/").split("/")
                for i in range(1, len(parts)):
                    d = "/" + "/".join(parts[:i])
                    self.dirs.add(d)
            pt = data.get("nextPageToken")
            if not pt:
                break

        entries: dict[str, set[str]] = {d: set() for d in self.dirs}
        for d in self.dirs:
            if d == "/":
                continue
            parent = str(Path(d).parent)
            entries.setdefault(parent, set()).add(Path(d).name)
        for f in self.files:
            parent = str(Path(f).parent)
            entries.setdefault(parent, set()).add(Path(f).name)
        self.dir_entries = {k: sorted(v) for k, v in entries.items()}
        self.shard_order = sorted(
            f for f, meta in self.files.items()
            if meta["size"] > self.small_file_bytes
        )
        total_gib = sum(m["size"] for m in self.files.values()) / (1024**3)
        print(
            f"[gcs-fuse] indexed {len(self.files)} files ({total_gib:.2f} GiB, {len(self.shard_order)} large shards) "
            f"from gs://{self.bucket}/{self.prefix}",
            flush=True,
        )

    def _fetch_range(self, obj_name: str, start: int, end_inclusive: int) -> bytes:
        url = self._media_url(obj_name)
        if self.curl:
            cmd = [
                self.curl, "-fsSL", "--retry", "3", "--retry-delay", "1",
                "-H", f"Authorization: Bearer {self.token}",
                "-r", f"{start}-{end_inclusive}",
                url,
            ]
            if self.quota_project:
                cmd[6:6] = ["-H", f"X-Goog-User-Project: {self.quota_project}"]
            return subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
        hdrs = self._gcs_headers()
        hdrs["Range"] = f"bytes={start}-{end_inclusive}"
        with urllib.request.urlopen(urllib.request.Request(url, headers=hdrs), timeout=120) as resp:
            return resp.read()

    def _warm_metadata_and_headers(self) -> None:
        t0 = time.monotonic()

        def warm_one(vpath: str, meta: dict) -> None:
            size = meta["size"]
            if size == 0:
                self._headers[vpath] = b""
                return
            if size <= self.small_file_bytes:
                data = self._fetch_range(meta["object"], 0, size - 1)
                self._headers[vpath] = data
            else:
                want = min(size, self.header_bytes)
                data = self._fetch_range(meta["object"], 0, want - 1)
                self._headers[vpath] = data

        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = [pool.submit(warm_one, vp, m) for vp, m in self.files.items()]
            for fut in futs:
                fut.result()
        print(f"[gcs-fuse] warmed metadata & safetensors headers in {time.monotonic() - t0:.2f}s", flush=True)

    def _evict_if_needed_locked(self, incoming_bytes: int, protect: set[str]) -> None:
        while self._cached_shards and (self._cached_bytes + incoming_bytes > self.shm_budget_bytes):
            victim = None
            for k in self._cached_shards:
                if k not in protect:
                    victim = k
                    break
            if victim is None:
                break
            path, sz = self._cached_shards.pop(victim)
            self._cached_bytes -= sz
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            print(f"[gcs-fuse] evicted {victim} ({sz / 1024**3:.2f} GiB) from /dev/shm", flush=True)

    def _download_shard_to_shm(self, vpath: str) -> Path:
        meta = self.files[vpath]
        size = meta["size"]
        obj = meta["object"]
        safe_name = vpath.lstrip("/").replace("/", "__")
        dst = self.shm_dir / safe_name
        tmp = self.shm_dir / (safe_name + ".part")

        with self._lock:
            self._evict_if_needed_locked(size, protect={vpath})

        t0 = time.monotonic()
        fd = os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o600)
        try:
            os.ftruncate(fd, size)
            n_slices = min(self.range_workers, max(1, (size + 64 * 1024**2 - 1) // (64 * 1024**2)))
            step = (size + n_slices - 1) // n_slices

            def fetch_slice(idx: int) -> None:
                lo = idx * step
                hi = min(size - 1, (idx + 1) * step - 1)
                if lo > hi:
                    return
                for attempt in range(1, 5):
                    try:
                        buf = self._fetch_range(obj, lo, hi)
                        if len(buf) != (hi - lo + 1):
                            raise IOError(f"short slice {len(buf)} != {hi - lo + 1}")
                        view = memoryview(buf)
                        off = 0
                        while off < len(buf):
                            written = os.pwrite(fd, view[off:], lo + off)
                            if written <= 0:
                                raise IOError("pwrite returned 0")
                            off += written
                        return
                    except Exception:
                        if attempt == 4:
                            raise
                        time.sleep(attempt)

            with ThreadPoolExecutor(max_workers=n_slices) as pool:
                futs = [pool.submit(fetch_slice, i) for i in range(n_slices)]
                for fut in futs:
                    fut.result()
        except Exception:
            os.close(fd)
            tmp.unlink(missing_ok=True)
            raise
        os.close(fd)
        tmp.replace(dst)
        dt = max(0.01, time.monotonic() - t0)
        print(f"[gcs-fuse] fetched {vpath} ({size / 1024**3:.2f} GiB) in {dt:.2f}s ({size / dt / 1024**2:.0f} MiB/s)", flush=True)
        return dst

    def _ensure_shard(self, vpath: str, *, trigger_prefetch: bool) -> Path:
        with self._lock:
            if vpath in self._cached_shards:
                path, _ = self._cached_shards[vpath]
                self._cached_shards.move_to_end(vpath)
                if trigger_prefetch:
                    self._schedule_prefetch_locked(vpath)
                return path
            ev = self._in_flight.get(vpath)
            if ev is None:
                ev = threading.Event()
                self._in_flight[vpath] = ev
                self._in_flight_err.pop(vpath, None)
                owner = True
            else:
                owner = False

        if owner:
            try:
                path = self._download_shard_to_shm(vpath)
                with self._lock:
                    sz = self.files[vpath]["size"]
                    self._cached_shards[vpath] = (path, sz)
                    self._cached_bytes += sz
                    if trigger_prefetch:
                        self._schedule_prefetch_locked(vpath)
            except Exception as exc:
                with self._lock:
                    self._in_flight_err[vpath] = exc
                raise
            finally:
                with self._lock:
                    self._in_flight.pop(vpath, None)
                    ev.set()
            return path

        ev.wait()
        with self._lock:
            err = self._in_flight_err.get(vpath)
            if err is not None:
                raise err
            if vpath in self._cached_shards:
                path, _ = self._cached_shards[vpath]
                self._cached_shards.move_to_end(vpath)
                return path
        return self._ensure_shard(vpath, trigger_prefetch=trigger_prefetch)

    def _schedule_prefetch_locked(self, current_vpath: str) -> None:
        if self.prefetch_ahead <= 0 or current_vpath not in self.shard_order:
            return
        idx = self.shard_order.index(current_vpath)
        for nxt in self.shard_order[idx + 1 : idx + 1 + self.prefetch_ahead]:
            if nxt in self._cached_shards or nxt in self._in_flight:
                continue
            self._prefetch_pool.submit(self._ensure_shard, nxt, trigger_prefetch=False)

    # --- FUSE callbacks ---

    def getattr(self, path, fh=None):
        now = time.time()
        if path in self.dirs:
            return {
                "st_mode": stat.S_IFDIR | 0o555,
                "st_nlink": 2,
                "st_size": 4096,
                "st_atime": now,
                "st_mtime": now,
                "st_ctime": now,
            }
        meta = self.files.get(path)
        if meta is not None:
            return {
                "st_mode": stat.S_IFREG | 0o444,
                "st_nlink": 1,
                "st_size": meta["size"],
                "st_atime": now,
                "st_mtime": now,
                "st_ctime": now,
            }
        raise FuseOSError(errno.ENOENT)

    def readdir(self, path, fh):
        if path not in self.dirs:
            raise FuseOSError(errno.ENOENT)
        return [".", "..", *self.dir_entries.get(path, [])]

    def open(self, path, flags):
        if path not in self.files:
            raise FuseOSError(errno.ENOENT)
        if (flags & os.O_ACCMODE) != os.O_RDONLY:
            raise FuseOSError(errno.EROFS)
        return 0

    def read(self, path, length, offset, fh):
        meta = self.files.get(path)
        if meta is None:
            raise FuseOSError(errno.ENOENT)
        size = meta["size"]
        if offset >= size:
            return b""
        end = min(size, offset + length)
        hdr = self._headers.get(path)
        if hdr is not None and end <= len(hdr):
            return hdr[offset:end]
        shard_path = self._ensure_shard(path, trigger_prefetch=True)
        with shard_path.open("rb") as fp:
            fp.seek(offset)
            return fp.read(end - offset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--mountpoint", required=True)
    ap.add_argument("--shm-dir", default="/dev/shm/llms-gcs-fuse")
    ap.add_argument("--shm-budget-gib", type=float, default=24.0)
    ap.add_argument("--header-mib", type=int, default=16)
    ap.add_argument("--small-file-mib", type=int, default=32)
    ap.add_argument("--prefetch-ahead", type=int, default=2)
    ap.add_argument("--range-workers", type=int, default=16)
    args = ap.parse_args()

    token = os.environ["GCS_ACCESS_TOKEN"]
    quota_project = os.environ.get("GCS_QUOTA_PROJECT", "")
    Path(args.mountpoint).mkdir(parents=True, exist_ok=True)
    fs = GcsRollingCacheFS(
        bucket=args.bucket,
        prefix=args.prefix,
        token=token,
        quota_project=quota_project,
        shm_dir=Path(args.shm_dir),
        shm_budget_bytes=int(args.shm_budget_gib * 1024**3),
        header_bytes=args.header_mib * 1024**2,
        small_file_bytes=args.small_file_mib * 1024**2,
        prefetch_ahead=args.prefetch_ahead,
        range_workers=args.range_workers,
    )
    FUSE(fs, args.mountpoint, nothreads=False, foreground=True, ro=True, allow_other=False)


if __name__ == "__main__":
    main()
'''


def remote_gcs_fuse_mount_script(
    bucket: str,
    prefix: str,
    mountpoint: str,
    *,
    remote_root: str = "/content/colab-llms",
    shm_budget_gib: float = DEFAULT_SHM_BUDGET_GIB,
    prefetch_ahead: int = DEFAULT_PREFETCH_AHEAD,
    range_workers: int = DEFAULT_RANGE_WORKERS,
) -> str:
    """Return a bash snippet that installs fusepy, mounts a GCS prefix via rolling /dev/shm FUSE, and waits for ready."""
    norm_prefix = prefix.lstrip("/")
    if norm_prefix and not norm_prefix.endswith("/"):
        norm_prefix += "/"
    py = shlex.quote(f"{remote_root}/.venv/bin/python")
    daemon_py = f"{remote_root}/bin/gcs-fuse-mount.py"
    log_path = f"{remote_root}/logs/gcs-fuse-{Path(mountpoint).name}.log"
    shm_dir = f"{DEFAULT_SHM_CACHE_DIR}/{Path(mountpoint).name}"
    return "\n".join([
        f"mkdir -p {shlex.quote(f'{remote_root}/bin')} {shlex.quote(f'{remote_root}/logs')} {shlex.quote(mountpoint)}",
        f"fusermount -uz {shlex.quote(mountpoint)} 2>/dev/null || umount -l {shlex.quote(mountpoint)} 2>/dev/null || true",
        f"rm -rf {shlex.quote(shm_dir)}",
        f"if ! {py} -c 'import fuse' 2>/dev/null; then",
        f"    uv pip install --python {py} fusepy >/dev/null",
        "fi",
        f"cat <<'EOF' > {shlex.quote(daemon_py)}",
        build_gcs_fuse_daemon_script().rstrip(),
        "EOF",
        f"chmod +x {shlex.quote(daemon_py)}",
        f"nohup {py} {shlex.quote(daemon_py)} "
        f"--bucket {shlex.quote(bucket)} "
        f"--prefix {shlex.quote(norm_prefix)} "
        f"--mountpoint {shlex.quote(mountpoint)} "
        f"--shm-dir {shlex.quote(shm_dir)} "
        f"--shm-budget-gib {shm_budget_gib} "
        f"--prefetch-ahead {prefetch_ahead} "
        f"--range-workers {range_workers} "
        f"> {shlex.quote(log_path)} 2>&1 < /dev/null &",
        "FUSE_PID=$!",
        "for _ in $(seq 1 60); do",
        f"    if [[ -f {shlex.quote(f'{mountpoint}/config.json')} ]]; then",
        f"        echo \"[gcs-fuse] mounted gs://{bucket}/{norm_prefix} at {mountpoint} (pid=$FUSE_PID)\"",
        "        break",
        "    fi",
        "    if ! kill -0 \"$FUSE_PID\" 2>/dev/null; then",
        f"        cat {shlex.quote(log_path)} >&2 || true",
        "        echo '[gcs-fuse] daemon exited unexpectedly' >&2",
        "        exit 1",
        "    fi",
        "    sleep 0.5",
        "done",
        f"[[ -f {shlex.quote(f'{mountpoint}/config.json')} ]] || {{ cat {shlex.quote(log_path)} >&2 || true; exit 1; }}",
    ])
