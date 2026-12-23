"""Source-agnostic zero-disk FUSE streaming mount for direct-to-VRAM/RAM model loading.

Supports:
  - Hugging Face (`source="hf"`): uses `HF_XET_HIGH_PERFORMANCE=1` (`hf_hub_download`) / range-curl
    straight into a rolling `/dev/shm` RAM buffer (zero GCS cost, zero local disk I/O).
  - Google Drive (`source="gdrive"`): lists a Drive folder and streams files via parallel range-curl
    into `/dev/shm` using colab-cli's OAuth2 token (`GDRIVE_ACCESS_TOKEN` / `GDRIVE_QUOTA_PROJECT`).
  - GCS (`source="gcs"`): uses 16-way parallel range-curl into `/dev/shm`.

Behavior:
  - Small files (<= 32 MiB: config.json, tokenizer.json, index.json, etc.) are cached in RAM on mount.
  - Large safetensors shards have their first 16 MiB header prefetched on mount so ExLlamaV3's
    SafetensorsCollection header scan completes in <1s without downloading shard bodies.
  - When the engine reads past the header of shard i, shard i is fetched straight into /dev/shm,
    shards i+1..i+prefetch are prefetched in the background, and older shards are evicted once the
    /dev/shm budget is exceeded.
"""

from __future__ import annotations

from pathlib import Path
import shlex

DEFAULT_SHM_CACHE_DIR = "/dev/shm/llms-stream-fuse"
DEFAULT_SHM_BUDGET_GIB = 24.0
DEFAULT_MIN_FREE_RAM_GIB = 8.0
DEFAULT_HEADER_PREFETCH_BYTES = 16 * 1024 * 1024
DEFAULT_SMALL_FILE_BYTES = 32 * 1024 * 1024
DEFAULT_PREFETCH_AHEAD = 1
DEFAULT_RANGE_WORKERS = 16
DEFAULT_IDLE_EVICT_SECONDS = 60.0


def build_stream_fuse_daemon_script() -> str:
    """Return a self-contained Python script that mounts an HF repo or GCS prefix via FUSE + /dev/shm."""
    return r'''#!/usr/bin/env python3
"""Read-only FUSE filesystem streaming HF or GCS model files through a rolling /dev/shm RAM buffer."""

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


class RollingStreamFS(Operations):
    def __init__(
        self,
        *,
        source: str,
        repo: str = "",
        revision: str = "main",
        hf_token: str = "",
        bucket: str = "",
        prefix: str = "",
        gcs_token: str = "",
        gdrive_folder_id: str = "",
        gdrive_token: str = "",
        gdrive_token_file: str = "",
        quota_project: str = "",
        shm_dir: Path,
        shm_budget_bytes: int,
        min_free_ram_bytes: int = int(8.0 * 1024**3),
        header_bytes: int,
        small_file_bytes: int,
        prefetch_ahead: int,
        range_workers: int,
        idle_evict_seconds: float = 60.0,
        overrides: dict[str, str] | None = None,
        symlinks: dict[str, str] | None = None,
    ):
        self.source = source
        self.repo = repo
        self.revision = revision or "main"
        self.hf_token = hf_token
        self.bucket = bucket
        self.prefix = prefix.lstrip("/")
        if self.prefix and not self.prefix.endswith("/"):
            self.prefix += "/"
        self.gcs_token = gcs_token
        self.gdrive_folder_id = gdrive_folder_id
        self.gdrive_token = gdrive_token
        self.gdrive_token_file = gdrive_token_file
        self.quota_project = quota_project
        self.shm_dir = shm_dir
        self.shm_dir.mkdir(parents=True, exist_ok=True)
        self.shm_budget_bytes = max(4 * 1024**3, shm_budget_bytes)
        self.min_free_ram_bytes = max(2 * 1024**3, min_free_ram_bytes)
        self.header_bytes = header_bytes
        self.small_file_bytes = small_file_bytes
        self.prefetch_ahead = max(0, prefetch_ahead)
        self.range_workers = max(1, range_workers)
        self.idle_evict_seconds = max(0.0, idle_evict_seconds)
        self.overrides = overrides or {}
        self.symlinks = {"/" + k.lstrip("/"): v for k, v in (symlinks or {}).items()}
        self.curl = shutil.which("curl")

        self.files: dict[str, dict] = {}
        self.dirs: set[str] = {"/"}
        self.dir_entries: dict[str, list[str]] = {"/": []}
        self.shard_order: list[str] = []

        self._lock = threading.Lock()
        self._in_flight: dict[str, threading.Event] = {}
        self._in_flight_err: dict[str, Exception] = {}
        self._headers: dict[str, bytes] = {}
        self._cached_shards: OrderedDict[str, dict] = OrderedDict()
        self._cached_bytes = 0
        self._download_counts: dict[str, int] = {}
        self._last_fs_read = time.monotonic()
        self._prefetch_pool = ThreadPoolExecutor(max_workers=max(1, self.prefetch_ahead + 1))

        self._load_manifest()
        self._warm_metadata_and_headers()
        if self.idle_evict_seconds > 0:
            reaper = threading.Thread(target=self._idle_reaper_loop, daemon=True)
            reaper.start()

    def _gdrive_bearer(self) -> str:
        if self.gdrive_token_file:
            try:
                tok = Path(self.gdrive_token_file).read_text(encoding="utf-8").strip()
                if tok:
                    return tok
            except OSError:
                pass
        return self.gdrive_token

    def _auth_headers(self) -> dict[str, str]:
        if self.source == "gcs":
            h = {"Authorization": f"Bearer {self.gcs_token}"}
            if self.quota_project:
                h["X-Goog-User-Project"] = self.quota_project
            return h
        if self.source == "gdrive":
            h = {"Authorization": f"Bearer {self._gdrive_bearer()}"}
            if self.quota_project:
                h["X-Goog-User-Project"] = self.quota_project
            return h
        h = {"User-Agent": "llms-stream-fuse/1.0"}
        if self.hf_token:
            h["Authorization"] = f"Bearer {self.hf_token}"
        return h

    def _file_url(self, meta: dict) -> str:
        if meta.get("url"):
            return meta["url"]
        if self.source == "gcs":
            enc_b = urllib.parse.quote(self.bucket, safe="")
            enc_o = urllib.parse.quote(meta["object"], safe="")
            return f"https://storage.googleapis.com/storage/v1/b/{enc_b}/o/{enc_o}?alt=media"
        if self.source == "gdrive":
            enc_id = urllib.parse.quote(meta["file_id"], safe="")
            return f"https://www.googleapis.com/drive/v3/files/{enc_id}?alt=media"
        enc_rev = urllib.parse.quote(self.revision, safe="")
        enc_rel = urllib.parse.quote(meta["rel"], safe="/")
        return f"https://huggingface.co/{self.repo}/resolve/{enc_rev}/{enc_rel}"

    def _register_file(self, rel: str, meta: dict) -> None:
        vpath = "/" + rel.lstrip("/")
        self.files[vpath] = meta
        parts = vpath.strip("/").split("/")
        for i in range(1, len(parts)):
            self.dirs.add("/" + "/".join(parts[:i]))

    def _load_manifest(self) -> None:
        if self.source == "gcs":
            pt = None
            enc_b = urllib.parse.quote(self.bucket, safe="")
            while True:
                qs = {"prefix": self.prefix, "fields": "items(name,size),nextPageToken", "maxResults": "1000"}
                if pt:
                    qs["pageToken"] = pt
                url = f"https://storage.googleapis.com/storage/v1/b/{enc_b}/o?{urllib.parse.urlencode(qs)}"
                req = urllib.request.Request(url, headers=self._auth_headers())
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                for item in data.get("items") or []:
                    rel = item["name"][len(self.prefix):]
                    if not rel or rel.endswith("/"):
                        continue
                    self._register_file(rel, {"object": item["name"], "rel": rel, "size": int(item.get("size", 0))})
                pt = data.get("nextPageToken")
                if not pt:
                    break
        elif self.source == "gdrive":
            if not self.gdrive_folder_id:
                raise ValueError("gdrive source requires --gdrive-folder-id")
            pt = None
            while True:
                qs = {
                    "q": f"'{self.gdrive_folder_id}' in parents and trashed = false",
                    "fields": "files(id,name,size,mimeType),nextPageToken",
                    "pageSize": "200",
                }
                if pt:
                    qs["pageToken"] = pt
                url = "https://www.googleapis.com/drive/v3/files?" + urllib.parse.urlencode(qs)
                req = urllib.request.Request(url, headers=self._auth_headers())
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                for item in data.get("files") or []:
                    if item.get("mimeType") == "application/vnd.google-apps.folder":
                        continue
                    rel = item.get("name")
                    size = item.get("size")
                    if not rel or size is None:
                        continue
                    self._register_file(rel, {"file_id": item["id"], "rel": rel, "size": int(size)})
                pt = data.get("nextPageToken")
                if not pt:
                    break
        elif self.source == "hf":
            enc_rev = urllib.parse.quote(self.revision, safe="")
            url = f"https://huggingface.co/api/models/{self.repo}/revision/{enc_rev}?blobs=true"
            req = urllib.request.Request(url, headers=self._auth_headers())
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for sib in data.get("siblings") or []:
                rel = sib.get("rfilename")
                size = sib.get("size")
                if not rel or size is None:
                    continue
                self._register_file(rel, {"rel": rel, "size": int(size)})
        else:
            raise ValueError(f"unsupported stream source: {self.source!r}")

        for rel, override_url in self.overrides.items():
            req = urllib.request.Request(override_url, headers={"User-Agent": "llms-stream-fuse/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
            vpath = "/" + rel.lstrip("/")
            self._register_file(rel, {"rel": rel, "size": len(raw), "url": override_url})
            self._headers[vpath] = raw

        for vpath in self.symlinks:
            self.files.pop(vpath, None)
            parts = vpath.strip("/").split("/")
            for i in range(1, len(parts)):
                self.dirs.add("/" + "/".join(parts[:i]))

        entries: dict[str, set[str]] = {d: set() for d in self.dirs}
        for d in self.dirs:
            if d == "/":
                continue
            entries.setdefault(str(Path(d).parent), set()).add(Path(d).name)
        for f in self.files:
            entries.setdefault(str(Path(f).parent), set()).add(Path(f).name)
        for s in self.symlinks:
            entries.setdefault(str(Path(s).parent), set()).add(Path(s).name)
        self.dir_entries = {k: sorted(v) for k, v in entries.items()}
        self.shard_order = sorted(
            f for f, meta in self.files.items()
            if meta["size"] > self.small_file_bytes and f not in self._headers
        )
        total_gib = sum(m["size"] for m in self.files.values()) / (1024**3)
        if self.source == "gcs":
            label = f"gs://{self.bucket}/{self.prefix}"
        elif self.source == "gdrive":
            label = f"gdrive://{self.gdrive_folder_id}"
        else:
            label = f"hf://{self.repo}@{self.revision}"
        print(
            f"[stream-fuse] indexed {len(self.files)} files ({total_gib:.2f} GiB, {len(self.shard_order)} shards) from {label}",
            flush=True,
        )

    def _fetch_range(self, meta: dict, start: int, end_inclusive: int) -> bytes:
        url = self._file_url(meta)
        if self.curl:
            cmd = [self.curl, "-fsSL", "--retry", "3", "--retry-delay", "1"]
            for k, v in self._auth_headers().items():
                cmd += ["-H", f"{k}: {v}"]
            cmd += ["-r", f"{start}-{end_inclusive}", url]
            return subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
        hdrs = self._auth_headers()
        hdrs["Range"] = f"bytes={start}-{end_inclusive}"
        with urllib.request.urlopen(urllib.request.Request(url, headers=hdrs), timeout=120) as resp:
            return resp.read()

    def _warm_metadata_and_headers(self) -> None:
        t0 = time.monotonic()

        def warm_one(vpath: str, meta: dict) -> None:
            if vpath in self._headers:
                return
            size = meta["size"]
            if size == 0:
                self._headers[vpath] = b""
                return
            want = size if size <= self.small_file_bytes else min(size, self.header_bytes)
            self._headers[vpath] = self._fetch_range(meta, 0, want - 1)

        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = [pool.submit(warm_one, vp, m) for vp, m in self.files.items()]
            for fut in futs:
                fut.result()
        print(f"[stream-fuse] warmed metadata & safetensors headers in {time.monotonic() - t0:.2f}s", flush=True)

    def _close_entry_if_idle_locked(self, entry: dict) -> None:
        if entry["evicted"] and entry["readers"] == 0 and entry["fd"] is not None:
            fd = entry["fd"]
            entry["fd"] = None
            try:
                os.close(fd)
            except OSError:
                pass

    def _evict_entry_locked(self, victim: str, reason: str = "budget") -> None:
        entry = self._cached_shards.pop(victim)
        sz = entry["size"]
        self._cached_bytes -= sz
        entry["evicted"] = True
        try:
            entry["path"].unlink(missing_ok=True)
        except OSError:
            pass
        self._close_entry_if_idle_locked(entry)
        print(f"[stream-fuse] evicted ({reason}) {victim} ({sz / 1024**3:.2f} GiB) from /dev/shm", flush=True)

    @staticmethod
    def _mem_available_bytes() -> int | None:
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
        return None

    def _effective_shm_budget_locked(self) -> int:
        """Dynamically cap /dev/shm usage so MemAvailable stays above min_free_ram_bytes."""
        avail = self._mem_available_bytes()
        if avail is None:
            return self.shm_budget_bytes
        # Headroom = currently cached shm bytes + (MemAvailable - min_free_ram_bytes)
        dynamic_cap = max(0, self._cached_bytes + avail - self.min_free_ram_bytes)
        return min(self.shm_budget_bytes, dynamic_cap)

    def _evict_if_needed_locked(self, incoming_bytes: int, protect: set[str]) -> None:
        while self._cached_shards and (self._cached_bytes + incoming_bytes > self._effective_shm_budget_locked()):
            victim = next(
                (k for k, e in self._cached_shards.items() if k not in protect and e["was_read"] and e["readers"] == 0),
                None,
            )
            if victim is None:
                victim = next(
                    (k for k, e in self._cached_shards.items() if k not in protect and e["readers"] == 0),
                    None,
                )
            if victim is None:
                victim = next((k for k in self._cached_shards if k not in protect), None)
            if victim is None:
                break
            self._evict_entry_locked(victim, reason="budget")

    def _idle_reaper_loop(self) -> None:
        while True:
            time.sleep(min(15.0, max(5.0, self.idle_evict_seconds / 3.0)))
            now = time.monotonic()
            with self._lock:
                # Only idle-evict after the entire mount has been quiet (post-load), never mid-load.
                if (now - self._last_fs_read) < self.idle_evict_seconds:
                    continue
                stale = [
                    vp for vp, ent in self._cached_shards.items()
                    if ent["readers"] == 0 and (now - ent["last_access"]) >= self.idle_evict_seconds
                ]
                for vp in stale:
                    self._evict_entry_locked(vp, reason="idle")

    def _download_shard_hf_xet(self, meta: dict, dst: Path) -> bool:
        try:
            os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
            from huggingface_hub import hf_hub_download
        except ImportError:
            return False
        stage = self.shm_dir / f".stage-{os.getpid()}-{threading.get_ident()}"
        stage.mkdir(parents=True, exist_ok=True)
        try:
            downloaded = Path(
                hf_hub_download(
                    repo_id=self.repo,
                    filename=meta["rel"],
                    revision=self.revision,
                    local_dir=str(stage),
                    cache_dir=str(stage / ".hub-cache"),
                    token=self.hf_token or None,
                )
            )
            if downloaded.stat().st_size != meta["size"]:
                return False
            downloaded.replace(dst)
            return True
        except Exception as exc:
            print(f"[stream-fuse] hf-xet failed for {meta['rel']} ({exc}), falling back to range-curl", flush=True)
            return False
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    def _download_shard_range_curl(self, meta: dict, dst: Path) -> None:
        size = meta["size"]
        tmp = dst.with_suffix(dst.suffix + ".part")
        fd = os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o600)
        try:
            os.ftruncate(fd, size)
            max_workers = min(self.range_workers, 8) if self.source == "gdrive" else self.range_workers
            n_slices = min(max_workers, max(1, (size + 64 * 1024**2 - 1) // (64 * 1024**2)))
            step = (size + n_slices - 1) // n_slices

            def fetch_slice(idx: int) -> None:
                lo = idx * step
                hi = min(size - 1, (idx + 1) * step - 1)
                if lo > hi:
                    return
                for attempt in range(1, 5):
                    try:
                        buf = self._fetch_range(meta, lo, hi)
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
                for fut in [pool.submit(fetch_slice, i) for i in range(n_slices)]:
                    fut.result()
        except Exception:
            os.close(fd)
            tmp.unlink(missing_ok=True)
            raise
        os.close(fd)
        tmp.replace(dst)

    def _download_shard_to_shm(self, vpath: str) -> Path:
        meta = self.files[vpath]
        size = meta["size"]
        safe_name = vpath.lstrip("/").replace("/", "__")
        dst = self.shm_dir / safe_name

        with self._lock:
            self._download_counts[vpath] = self._download_counts.get(vpath, 0) + 1
            if self._download_counts[vpath] > 1:
                print(
                    f"[stream-fuse] WARNING: re-downloading {vpath} (attempt #{self._download_counts[vpath]}); check shm/RAM headroom",
                    flush=True,
                )
            self._evict_if_needed_locked(size, protect={vpath})

        t0 = time.monotonic()
        used = "range-curl"
        if self.source == "hf" and self._download_shard_hf_xet(meta, dst):
            used = "hf-xet"
        else:
            self._download_shard_range_curl(meta, dst)
        dt = max(0.01, time.monotonic() - t0)
        print(
            f"[stream-fuse] ({used}) {vpath} ({size / 1024**3:.2f} GiB) in {dt:.2f}s ({size / dt / 1024**2:.0f} MiB/s)",
            flush=True,
        )
        return dst

    def _acquire_shard_entry(self, vpath: str, *, trigger_prefetch: bool, for_read: bool = False) -> dict:
        with self._lock:
            if vpath in self._cached_shards:
                entry = self._cached_shards[vpath]
                self._cached_shards.move_to_end(vpath)
                entry["last_access"] = time.monotonic()
                if for_read:
                    entry["was_read"] = True
                    entry["readers"] += 1
                if trigger_prefetch:
                    self._schedule_prefetch_locked(vpath)
                return entry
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
                fd = os.open(path, os.O_RDONLY)
                with self._lock:
                    sz = self.files[vpath]["size"]
                    entry = {
                        "path": path,
                        "fd": fd,
                        "size": sz,
                        "readers": 1 if for_read else 0,
                        "was_read": for_read,
                        "last_access": time.monotonic(),
                        "evicted": False,
                    }
                    self._cached_shards[vpath] = entry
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
            return entry

        ev.wait()
        with self._lock:
            err = self._in_flight_err.get(vpath)
            if err is not None:
                raise err
            if vpath in self._cached_shards:
                entry = self._cached_shards[vpath]
                self._cached_shards.move_to_end(vpath)
                entry["last_access"] = time.monotonic()
                if for_read:
                    entry["was_read"] = True
                    entry["readers"] += 1
                return entry
        return self._acquire_shard_entry(vpath, trigger_prefetch=trigger_prefetch, for_read=for_read)

    def _schedule_prefetch_locked(self, current_vpath: str) -> None:
        if self.prefetch_ahead <= 0 or current_vpath not in self.shard_order:
            return
        idx = self.shard_order.index(current_vpath)
        for nxt in self.shard_order[idx + 1 : idx + 1 + self.prefetch_ahead]:
            if nxt in self._cached_shards or nxt in self._in_flight:
                continue
            self._prefetch_pool.submit(self._acquire_shard_entry, nxt, trigger_prefetch=False, for_read=False)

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
        target = self.symlinks.get(path)
        if target is not None:
            return {
                "st_mode": stat.S_IFLNK | 0o777,
                "st_nlink": 1,
                "st_size": len(target.encode("utf-8")),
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

    def readlink(self, path):
        target = self.symlinks.get(path)
        if target is None:
            raise FuseOSError(errno.EINVAL)
        return target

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
        self._last_fs_read = time.monotonic()
        end = min(size, offset + length)
        hdr = self._headers.get(path)
        if hdr is not None and end <= len(hdr):
            return hdr[offset:end]
        entry = self._acquire_shard_entry(path, trigger_prefetch=True, for_read=True)
        try:
            return os.pread(entry["fd"], end - offset, offset)
        finally:
            with self._lock:
                entry["readers"] -= 1
                entry["last_access"] = time.monotonic()
                self._close_entry_if_idle_locked(entry)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("hf", "gcs", "gdrive"), required=True)
    ap.add_argument("--repo", default="")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--bucket", default="")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--gdrive-folder-id", default="")
    ap.add_argument("--gdrive-token-file", default="")
    ap.add_argument("--mountpoint", required=True)
    ap.add_argument("--shm-dir", default="/dev/shm/llms-stream-fuse")
    ap.add_argument("--shm-budget-gib", type=float, default=24.0)
    ap.add_argument("--min-free-ram-gib", type=float, default=8.0)
    ap.add_argument("--header-mib", type=int, default=16)
    ap.add_argument("--small-file-mib", type=int, default=32)
    ap.add_argument("--prefetch-ahead", type=int, default=1)
    ap.add_argument("--range-workers", type=int, default=16)
    ap.add_argument("--idle-evict-seconds", type=float, default=60.0)
    ap.add_argument("--override", action="append", default=[], help="relpath=url override served from RAM")
    ap.add_argument("--symlink", action="append", default=[], help="relpath=local_target symlink for native disk passthrough")
    args = ap.parse_args()

    overrides = {}
    for item in args.override:
        rel, url = item.split("=", 1)
        overrides[rel.lstrip("/")] = url
    symlinks = {}
    for item in args.symlink:
        rel, target = item.split("=", 1)
        symlinks[rel.lstrip("/")] = target

    quota_project = (
        os.environ.get("GDRIVE_QUOTA_PROJECT", "")
        if args.source == "gdrive"
        else os.environ.get("GCS_QUOTA_PROJECT", "")
    ) or os.environ.get("LLMS_GCP_QUOTA_PROJECT", "")

    Path(args.mountpoint).mkdir(parents=True, exist_ok=True)
    fs = RollingStreamFS(
        source=args.source,
        repo=args.repo,
        revision=args.revision,
        hf_token=os.environ.get("HF_TOKEN", ""),
        bucket=args.bucket,
        prefix=args.prefix,
        gcs_token=os.environ.get("GCS_ACCESS_TOKEN", ""),
        gdrive_folder_id=args.gdrive_folder_id,
        gdrive_token=os.environ.get("GDRIVE_ACCESS_TOKEN", ""),
        gdrive_token_file=args.gdrive_token_file,
        quota_project=quota_project,
        shm_dir=Path(args.shm_dir),
        shm_budget_bytes=int(args.shm_budget_gib * 1024**3),
        min_free_ram_bytes=int(args.min_free_ram_gib * 1024**3),
        header_bytes=args.header_mib * 1024**2,
        small_file_bytes=args.small_file_mib * 1024**2,
        prefetch_ahead=args.prefetch_ahead,
        range_workers=args.range_workers,
        idle_evict_seconds=args.idle_evict_seconds,
        overrides=overrides,
        symlinks=symlinks,
    )
    FUSE(fs, args.mountpoint, nothreads=False, foreground=True, ro=True, allow_other=False)


if __name__ == "__main__":
    main()
'''


def remote_stream_fuse_mount_script(
    *,
    source: str,
    mountpoint: str,
    repo: str = "",
    revision: str = "main",
    bucket: str = "",
    prefix: str = "",
    gdrive_folder_id: str = "",
    gdrive_token_file: str = "",
    remote_root: str = "/content/colab-llms",
    shm_budget_gib: float = DEFAULT_SHM_BUDGET_GIB,
    prefetch_ahead: int = DEFAULT_PREFETCH_AHEAD,
    range_workers: int = DEFAULT_RANGE_WORKERS,
    overrides: dict[str, str] | None = None,
    symlinks: dict[str, str] | None = None,
) -> str:
    """Return a bash snippet that mounts an HF repo, Google Drive folder, or GCS prefix via zero-disk /dev/shm FUSE."""
    py = shlex.quote(f"{remote_root}/.venv/bin/python")
    daemon_py = f"{remote_root}/bin/stream-fuse-mount.py"
    log_path = f"{remote_root}/logs/stream-fuse-{Path(mountpoint).name}.log"
    shm_dir = f"{DEFAULT_SHM_CACHE_DIR}/{Path(mountpoint).name}"
    cmd_parts = [
        f"nohup {py} {shlex.quote(daemon_py)}",
        f"--source {shlex.quote(source)}",
        f"--mountpoint {shlex.quote(mountpoint)}",
        f"--shm-dir {shlex.quote(shm_dir)}",
        f"--shm-budget-gib {shm_budget_gib}",
        f"--prefetch-ahead {prefetch_ahead}",
        f"--range-workers {range_workers}",
    ]
    if source == "hf":
        cmd_parts += [f"--repo {shlex.quote(repo)}", f"--revision {shlex.quote(revision or 'main')}"]
        label = f"hf://{repo}@{revision or 'main'}"
    elif source == "gdrive":
        cmd_parts += [f"--gdrive-folder-id {shlex.quote(gdrive_folder_id)}"]
        if gdrive_token_file:
            cmd_parts += [f"--gdrive-token-file {shlex.quote(gdrive_token_file)}"]
        label = f"gdrive://{gdrive_folder_id}"
    else:
        norm_prefix = prefix.lstrip("/")
        if norm_prefix and not norm_prefix.endswith("/"):
            norm_prefix += "/"
        cmd_parts += [f"--bucket {shlex.quote(bucket)}", f"--prefix {shlex.quote(norm_prefix)}"]
        label = f"gs://{bucket}/{norm_prefix}"
    for rel, url in (overrides or {}).items():
        cmd_parts.append(f"--override {shlex.quote(f'{rel}={url}')}")
    for rel, target in (symlinks or {}).items():
        cmd_parts.append(f"--symlink {shlex.quote(f'{rel}={target}')}")

    return "\n".join([
        f"mkdir -p {shlex.quote(f'{remote_root}/bin')} {shlex.quote(f'{remote_root}/logs')} {shlex.quote(mountpoint)}",
        f"pkill -f {shlex.quote(f'stream-fuse-mount.py.*--mountpoint {mountpoint}')} 2>/dev/null || true",
        f"fusermount -uz {shlex.quote(mountpoint)} 2>/dev/null || umount -l {shlex.quote(mountpoint)} 2>/dev/null || true",
        "sleep 0.2",
        f"rm -rf {shlex.quote(shm_dir)}",
        "if ! ldconfig -p 2>/dev/null | grep -q 'libfuse\\.so\\.2'; then",
        "    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libfuse2t64 fuse 2>/dev/null || DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libfuse2 fuse >/dev/null",
        "fi",
        f"if ! {py} -c 'import fuse' 2>/dev/null; then",
        f"    uv pip install --python {py} fusepy hf-xet >/dev/null",
        "fi",
        f"cat <<'EOF' > {shlex.quote(daemon_py)}",
        build_stream_fuse_daemon_script().rstrip(),
        "EOF",
        f"chmod +x {shlex.quote(daemon_py)}",
        " ".join(cmd_parts) + f" > {shlex.quote(log_path)} 2>&1 < /dev/null &",
        "FUSE_PID=$!",
        "for _ in $(seq 1 60); do",
        f"    if [[ -f {shlex.quote(f'{mountpoint}/config.json')} ]]; then",
        f"        echo \"[stream-fuse] mounted {label} at {mountpoint} (pid=$FUSE_PID)\"",
        "        break",
        "    fi",
        "    if ! kill -0 \"$FUSE_PID\" 2>/dev/null; then",
        f"        cat {shlex.quote(log_path)} >&2 || true",
        "        echo '[stream-fuse] daemon exited unexpectedly' >&2",
        "        exit 1",
        "    fi",
        "    sleep 0.5",
        "done",
        f"[[ -f {shlex.quote(f'{mountpoint}/config.json')} ]] || {{ cat {shlex.quote(log_path)} >&2 || true; exit 1; }}",
    ])


# Backwards-compatible aliases
build_gcs_fuse_daemon_script = build_stream_fuse_daemon_script


def remote_gcs_fuse_mount_script(bucket: str, prefix: str, mountpoint: str, **kwargs) -> str:
    return remote_stream_fuse_mount_script(source="gcs", bucket=bucket, prefix=prefix, mountpoint=mountpoint, **kwargs)
