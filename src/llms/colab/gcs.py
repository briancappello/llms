"""Google Cloud Storage cache and fast VM sync reusing colab-cli's OAuth2 token."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shlex
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from ..errors import ManagerError
from .gdrive import get_access_token

DEFAULT_GCS_BUCKET = "ortus-nova-colab-cache-us"
DEFAULT_GCS_LOCATION = "US"
DEFAULT_GCS_QUOTA_PROJECT_ENV = "LLMS_GCP_QUOTA_PROJECT"
GCS_JSON_API = "https://storage.googleapis.com/storage/v1"
GCS_UPLOAD_API = "https://storage.googleapis.com/upload/storage/v1"
DEFAULT_CHUNK_BYTES = 32 * 1024 * 1024


def model_gcs_prefix(repo: str) -> str:
    return f"models/{repo.strip('/').replace('/', '--')}/"


def artifact_gcs_object(filename: str) -> str:
    return f"artifacts/{Path(filename).name}"


def _quota_project(explicit: str | None) -> str | None:
    return explicit or os.environ.get(DEFAULT_GCS_QUOTA_PROJECT_ENV) or os.environ.get("LLMS_GDRIVE_QUOTA_PROJECT")


def _auth_headers(access_token: str, quota_project: str | None = None,
                  extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {access_token}"}
    proj = _quota_project(quota_project)
    if proj:
        headers["X-Goog-User-Project"] = proj
    if extra:
        headers.update(extra)
    return headers


def ensure_bucket(
    access_token: str,
    bucket: str,
    *,
    project: str | None = None,
    location: str = DEFAULT_GCS_LOCATION,
    storage_class: str = "STANDARD",
    opener=urllib.request.urlopen,
) -> dict:
    """Return bucket metadata, creating the US bucket with uniform access if absent."""
    proj = _quota_project(project)
    get_url = f"{GCS_JSON_API}/b/{urllib.parse.quote(bucket, safe='')}"
    req = urllib.request.Request(get_url, headers=_auth_headers(access_token, proj))
    try:
        with opener(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise ManagerError(f"GCS bucket check failed (HTTP {exc.code}): {detail}") from exc

    if not proj:
        raise ManagerError(
            f"GCS bucket {bucket!r} does not exist and no GCP project was provided "
            "(pass --quota-project or set LLMS_GCP_QUOTA_PROJECT)"
        )
    create_url = f"{GCS_JSON_API}/b?{urllib.parse.urlencode({'project': proj})}"
    body = json.dumps({
        "name": bucket,
        "location": location,
        "storageClass": storage_class,
        "iamConfiguration": {"uniformBucketLevelAccess": {"enabled": True}},
    }).encode("utf-8")
    create_req = urllib.request.Request(
        create_url,
        data=body,
        headers=_auth_headers(access_token, proj, {"Content-Type": "application/json"}),
        method="POST",
    )
    try:
        with opener(create_req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise ManagerError(f"GCS bucket creation failed (HTTP {exc.code}): {detail}") from exc


def list_objects(
    access_token: str,
    bucket: str,
    *,
    prefix: str = "",
    quota_project: str | None = None,
    opener=urllib.request.urlopen,
) -> list[dict]:
    """List objects in a GCS bucket matching an optional prefix."""
    items: list[dict] = []
    page_token: str | None = None
    while True:
        params = {
            "fields": "items(name,size,updated,md5Hash,crc32c),nextPageToken",
            "maxResults": "1000",
        }
        if prefix:
            params["prefix"] = prefix
        if page_token:
            params["pageToken"] = page_token
        url = f"{GCS_JSON_API}/b/{urllib.parse.quote(bucket, safe='')}/o?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers=_auth_headers(access_token, quota_project))
        try:
            with opener(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise ManagerError(f"GCS list failed (HTTP {exc.code}): {detail}") from exc
        for raw in data.get("items") or []:
            items.append({
                "name": raw["name"],
                "size": int(raw["size"]) if str(raw.get("size", "")).isdigit() else 0,
                "updated": raw.get("updated", ""),
                "md5Hash": raw.get("md5Hash", ""),
                "crc32c": raw.get("crc32c", ""),
            })
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return items


def find_artifact_object(
    access_token: str,
    bucket: str,
    candidate_names: list[str],
    *,
    quota_project: str | None = None,
    opener=urllib.request.urlopen,
) -> dict | None:
    objs = list_objects(access_token, bucket, prefix="artifacts/", quota_project=quota_project, opener=opener)
    by_name = {Path(o["name"]).name: o for o in objs}
    for name in candidate_names:
        if name in by_name:
            return by_name[name]
    return None


def upload_file_resumable(
    access_token: str,
    bucket: str,
    local_path: str | Path,
    object_name: str,
    *,
    quota_project: str | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    overwrite: bool = False,
    log=print,
    opener=urllib.request.urlopen,
) -> dict:
    """Upload a local file to GCS via chunked resumable upload."""
    path = Path(local_path).expanduser().resolve()
    if not path.is_file():
        raise ManagerError(f"file not found: {path}")
    total_size = path.stat().st_size
    if total_size < 0:
        raise ManagerError(f"invalid file size for {path}")

    if not overwrite:
        existing = list_objects(access_token, bucket, prefix=object_name, quota_project=quota_project, opener=opener)
        for obj in existing:
            if obj["name"] == object_name and obj["size"] == total_size:
                log(f"[gcs] gs://{bucket}/{object_name} ({total_size / (1024**2):.1f} MiB) already up to date")
                return obj

    qs = urllib.parse.urlencode({"uploadType": "resumable", "name": object_name})
    init_url = f"{GCS_UPLOAD_API}/b/{urllib.parse.quote(bucket, safe='')}/o?{qs}"
    init_req = urllib.request.Request(
        init_url,
        data=b"",
        headers=_auth_headers(access_token, quota_project, {
            "X-Upload-Content-Type": "application/octet-stream",
            "X-Upload-Content-Length": str(total_size),
            "Content-Length": "0",
        }),
        method="POST",
    )
    try:
        with opener(init_req, timeout=60) as resp:
            session_uri = resp.headers.get("Location")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise ManagerError(f"GCS upload init failed (HTTP {exc.code}): {detail}") from exc
    if not session_uri:
        raise ManagerError("GCS resumable upload init lacked Location header")

    log(f"[gcs] uploading {path.name} ({total_size / (1024**2):.1f} MiB) -> gs://{bucket}/{object_name}")
    result: dict | None = None
    offset = 0
    with path.open("rb") as fh:
        while offset < total_size or (total_size == 0 and offset == 0):
            chunk = fh.read(chunk_bytes) if total_size > 0 else b""
            end = offset + len(chunk) - 1
            headers = {"Content-Length": str(len(chunk))}
            if total_size > 0:
                headers["Content-Range"] = f"bytes {offset}-{end}/{total_size}"
            put_req = urllib.request.Request(session_uri, data=chunk, headers=headers, method="PUT")
            try:
                with opener(put_req, timeout=300) as resp:
                    body = resp.read().decode("utf-8")
                    if body:
                        result = json.loads(body)
            except urllib.error.HTTPError as exc:
                if exc.code != 308:
                    detail = exc.read().decode("utf-8", errors="replace").strip()
                    raise ManagerError(
                        f"GCS chunk upload failed at byte {offset} (HTTP {exc.code}): {detail}"
                    ) from exc
            if total_size == 0:
                break
            offset = end + 1
            pct = (offset / total_size) * 100.0
            log(f"[gcs]   {offset / (1024**2):.0f}/{total_size / (1024**2):.0f} MiB ({pct:.1f}%)")

    return {
        "name": (result or {}).get("name", object_name),
        "size": int((result or {}).get("size", total_size)),
        "bucket": bucket,
    }


def _list_hf_repo_files(repo: str, revision: str, *, hf_token: str | None = None,
                        opener=urllib.request.urlopen) -> list[tuple[str, int]]:
    url = f"https://huggingface.co/api/models/{repo}/revision/{urllib.parse.quote(revision, safe='')}?blobs=true"
    headers = {"User-Agent": "llms-gcs-sync/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with opener(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise ManagerError(f"HF repo listing failed for {repo}@{revision} (HTTP {exc.code}): {detail}") from exc
    out: list[tuple[str, int]] = []
    for sib in data.get("siblings") or []:
        name = sib.get("rfilename")
        size = sib.get("size")
        if name and size is not None:
            out.append((name, int(size)))
    return out


def _read_exact(stream, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        piece = stream.read(size - len(buf))
        if not piece:
            break
        buf.extend(piece)
    return bytes(buf)


def sync_hf_repo_to_gcs(
    bucket: str,
    repo: str,
    *,
    revision: str = "main",
    quota_project: str | None = None,
    hf_token: str | None = None,
    workers: int = 4,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    log=print,
    token_fn=get_access_token,
    opener=urllib.request.urlopen,
) -> dict:
    """Stream all files of a Hugging Face repo directly into GCS with zero local disk use."""
    prefix = model_gcs_prefix(repo)
    tok_lock = threading.Lock()
    state = {"token": token_fn(), "ts": time.monotonic()}

    def current_token(force: bool = False) -> str:
        with tok_lock:
            now = time.monotonic()
            if force or (now - state["ts"]) > 1800:
                state["token"] = token_fn()
                state["ts"] = now
            return state["token"]

    hf_files = _list_hf_repo_files(repo, revision, hf_token=hf_token, opener=opener)
    existing = {
        o["name"]: o["size"]
        for o in list_objects(current_token(), bucket, prefix=prefix, quota_project=quota_project, opener=opener)
    }

    todo = []
    skipped_bytes = 0
    for rfilename, size in hf_files:
        obj = f"{prefix}{rfilename}"
        if existing.get(obj) == size:
            skipped_bytes += size
            continue
        todo.append((rfilename, size, obj))

    total_bytes = sum(s for _, s in hf_files)
    log(
        f"[gcs-sync] {repo}@{revision} -> gs://{bucket}/{prefix}: "
        f"{len(hf_files)} files ({total_bytes / (1024**3):.2f} GiB), "
        f"{len(hf_files) - len(todo)} already cached ({skipped_bytes / (1024**3):.2f} GiB), "
        f"{len(todo)} to upload"
    )
    if not todo:
        return {"repo": repo, "bucket": bucket, "prefix": prefix, "uploaded_files": 0, "total_bytes": total_bytes}

    prog_lock = threading.Lock()
    prog = {"done": 0, "files": 0, "start": time.monotonic()}

    def upload_one(rfilename: str, expected_size: int, obj_name: str) -> None:
        hf_url = (
            f"https://huggingface.co/{repo}/resolve/"
            f"{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(rfilename, safe='/')}"
        )
        hf_headers = {"User-Agent": "llms-gcs-sync/1.0"}
        if hf_token:
            hf_headers["Authorization"] = f"Bearer {hf_token}"

        for attempt in range(1, 6):
            uploaded_attempt = 0
            try:
                with opener(urllib.request.Request(hf_url, headers=hf_headers), timeout=120) as src:
                    cl = src.headers.get("Content-Length")
                    total_size = int(cl) if cl and cl.isdigit() else expected_size
                    if total_size <= chunk_bytes:
                        payload = _read_exact(src, total_size) if total_size > 0 else b""
                        if len(payload) != total_size:
                            raise IOError(f"short read {len(payload)} != {total_size}")
                        qs = urllib.parse.urlencode({"uploadType": "media", "name": obj_name})
                        url = f"{GCS_UPLOAD_API}/b/{urllib.parse.quote(bucket, safe='')}/o?{qs}"
                        req = urllib.request.Request(
                            url,
                            data=payload,
                            headers=_auth_headers(current_token(), quota_project, {
                                "Content-Type": "application/octet-stream",
                                "Content-Length": str(len(payload)),
                            }),
                            method="POST",
                        )
                        with opener(req, timeout=300) as resp:
                            resp.read()
                        with prog_lock:
                            prog["done"] += len(payload)
                            prog["files"] += 1
                        return

                    qs = urllib.parse.urlencode({"uploadType": "resumable", "name": obj_name})
                    init_url = f"{GCS_UPLOAD_API}/b/{urllib.parse.quote(bucket, safe='')}/o?{qs}"
                    init_req = urllib.request.Request(
                        init_url,
                        data=b"",
                        headers=_auth_headers(current_token(), quota_project, {
                            "X-Upload-Content-Type": "application/octet-stream",
                            "X-Upload-Content-Length": str(total_size),
                            "Content-Length": "0",
                        }),
                        method="POST",
                    )
                    with opener(init_req, timeout=60) as init_resp:
                        session_uri = init_resp.headers.get("Location")
                    if not session_uri:
                        raise RuntimeError("GCS resumable init lacked Location header")

                    offset = 0
                    while offset < total_size:
                        need = min(chunk_bytes, total_size - offset)
                        chunk = _read_exact(src, need)
                        if not chunk:
                            raise IOError(f"unexpected EOF at {offset}/{total_size}")
                        end = offset + len(chunk) - 1
                        put_req = urllib.request.Request(
                            session_uri,
                            data=chunk,
                            headers={
                                "Content-Length": str(len(chunk)),
                                "Content-Range": f"bytes {offset}-{end}/{total_size}",
                            },
                            method="PUT",
                        )
                        try:
                            with opener(put_req, timeout=300) as put_resp:
                                put_resp.read()
                        except urllib.error.HTTPError as exc:
                            if exc.code != 308:
                                raise
                        offset = end + 1
                        uploaded_attempt += len(chunk)
                        with prog_lock:
                            prog["done"] += len(chunk)
                    with prog_lock:
                        prog["files"] += 1
                    return
            except urllib.error.HTTPError as exc:
                if uploaded_attempt:
                    with prog_lock:
                        prog["done"] -= uploaded_attempt
                if exc.code == 401:
                    current_token(force=True)
                log(f"[gcs-sync] retry {attempt}/5 {obj_name}: HTTP {exc.code}")
                if attempt == 5:
                    raise ManagerError(f"GCS sync failed for {obj_name} (HTTP {exc.code})") from exc
                time.sleep(min(30, 2 ** attempt))
            except Exception as exc:
                if uploaded_attempt:
                    with prog_lock:
                        prog["done"] -= uploaded_attempt
                log(f"[gcs-sync] retry {attempt}/5 {obj_name}: {exc}")
                if attempt == 5:
                    raise ManagerError(f"GCS sync failed for {obj_name}: {exc}") from exc
                time.sleep(min(30, 2 ** attempt))

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(upload_one, rfn, sz, obj): rfn for rfn, sz, obj in todo}
        for fut in as_completed(futs):
            rfn = futs[fut]
            fut.result()
            if rfn.endswith(".safetensors"):
                elapsed = max(0.1, time.monotonic() - prog["start"])
                rate = prog["done"] / elapsed / (1024**2)
                log(f"[gcs-sync] done {rfn} ({prog['files']}/{len(todo)}, avg {rate:.1f} MiB/s)")

    return {
        "repo": repo,
        "bucket": bucket,
        "prefix": prefix,
        "uploaded_files": len(todo),
        "total_bytes": total_bytes,
    }


def remote_gcs_pull_script(
    bucket: str,
    prefix: str,
    dest_dir: str,
    *,
    workers: int = 24,
    python_bin: str = "python3",
) -> str:
    """Return a self-contained bash+Python script to pull a GCS prefix onto a Colab VM in parallel.

    Uses native `curl` (libcurl C TLS, zero Python GIL) across concurrent files and multi-range
    slices when few large files remain, falling back to urllib if curl is unavailable.
    """
    norm_prefix = prefix.lstrip("/")
    if norm_prefix and not norm_prefix.endswith("/"):
        norm_prefix += "/"
    return "\n".join([
        f"mkdir -p {shlex.quote(dest_dir)}",
        f"{shlex.quote(python_bin)} - <<'PY'",
        "from concurrent.futures import ThreadPoolExecutor, as_completed",
        "import json, os, shutil, subprocess, sys, threading, time, urllib.error, urllib.parse, urllib.request",
        "from pathlib import Path",
        f"BUCKET = {bucket!r}",
        f"PREFIX = {norm_prefix!r}",
        f"DEST = Path({dest_dir!r})",
        f"WORKERS = {max(1, int(workers))}",
        "TOKEN = os.environ['GCS_ACCESS_TOKEN']",
        "PROJ = os.environ.get('GCS_QUOTA_PROJECT', '')",
        "CURL = shutil.which('curl')",
        "def hdrs():",
        "    h = {'Authorization': f'Bearer {TOKEN}'}",
        "    if PROJ: h['X-Goog-User-Project'] = PROJ",
        "    return h",
        "objs = []",
        "pt = None",
        "while True:",
        "    qs = {'prefix': PREFIX, 'fields': 'items(name,size),nextPageToken', 'maxResults': '1000'}",
        "    if pt: qs['pageToken'] = pt",
        "    url = f'https://storage.googleapis.com/storage/v1/b/{urllib.parse.quote(BUCKET, safe=\"\")}/o?{urllib.parse.urlencode(qs)}'",
        "    with urllib.request.urlopen(urllib.request.Request(url, headers=hdrs()), timeout=30) as r:",
        "        data = json.loads(r.read().decode())",
        "    for it in data.get('items') or []:",
        "        rel = it['name'][len(PREFIX):]",
        "        if rel and not rel.endswith('/'):",
        "            objs.append((it['name'], rel, int(it.get('size', 0))))",
        "    pt = data.get('nextPageToken')",
        "    if not pt: break",
        "if not objs:",
        "    print(f'[gcs-pull] no objects under gs://{BUCKET}/{PREFIX}', file=sys.stderr)",
        "    sys.exit(2)",
        "todo = []",
        "have_bytes = 0",
        "for name, rel, size in objs:",
        "    p = DEST / rel",
        "    if p.is_file() and p.stat().st_size == size:",
        "        have_bytes += size",
        "    else:",
        "        todo.append((name, rel, size))",
        "todo.sort(key=lambda x: x[2], reverse=True)",
        "total_bytes = sum(s for _, _, s in objs)",
        "mode = 'curl-parallel' if CURL else 'urllib'",
        "print(f'[gcs-pull] ({mode}, workers={WORKERS}) gs://{BUCKET}/{PREFIX} -> {DEST}: {len(objs)} files ({total_bytes/1024**3:.2f} GiB), {len(todo)} to fetch', flush=True)",
        "if not todo: sys.exit(0)",
        "t0 = time.monotonic(); stop = threading.Event()",
        "def disk_bytes():",
        "    tot = 0",
        "    for p in DEST.rglob('*'):",
        "        try:",
        "            if p.is_file(): tot += p.stat().st_size",
        "        except OSError:",
        "            pass",
        "    return tot",
        "def dl_curl(url, tmp, size):",
        "    cmd = [CURL, '-fsSL', '--retry', '3', '--retry-delay', '2', '-H', f'Authorization: Bearer {TOKEN}']",
        "    if PROJ: cmd += ['-H', f'X-Goog-User-Project: {PROJ}']",
        "    cmd += ['-o', str(tmp), url]",
        "    subprocess.run(cmd, check=True)",
        "    got = tmp.stat().st_size if tmp.is_file() else -1",
        "    if got != size: raise IOError(f'short read {got} != {size}')",
        "def dl_urllib(url, tmp, size):",
        "    got = 0",
        "    with urllib.request.urlopen(urllib.request.Request(url, headers=hdrs()), timeout=300) as r, tmp.open('wb') as fh:",
        "        while True:",
        "            buf = r.read(4 * 1024 * 1024)",
        "            if not buf: break",
        "            fh.write(buf); got += len(buf)",
        "    if got != size: raise IOError(f'short read {got} != {size}')",
        "def dl(item):",
        "    name, rel, size = item",
        "    dst = DEST / rel",
        "    dst.parent.mkdir(parents=True, exist_ok=True)",
        "    tmp = dst.with_suffix(dst.suffix + '.part')",
        "    enc = urllib.parse.quote(name, safe='')",
        "    url = f'https://storage.googleapis.com/storage/v1/b/{urllib.parse.quote(BUCKET, safe=\"\")}/o/{enc}?alt=media'",
        "    for attempt in range(1, 5):",
        "        try:",
        "            if CURL: dl_curl(url, tmp, size)",
        "            else: dl_urllib(url, tmp, size)",
        "            tmp.replace(dst)",
        "            return",
        "        except Exception as e:",
        "            tmp.unlink(missing_ok=True)",
        "            if attempt == 4: raise",
        "            print(f'[gcs-pull] retry {attempt}/4 {rel}: {e}', flush=True)",
        "            time.sleep(2 ** attempt)",
        "def rep():",
        "    prev_b, prev_t = disk_bytes(), time.monotonic()",
        "    while not stop.wait(10.0):",
        "        cur_total = disk_bytes()",
        "        now = time.monotonic()",
        "        inst = max(0, cur_total - prev_b) / max(0.1, now - prev_t) / 1024**2",
        "        avg = max(0, cur_total - have_bytes) / max(0.1, now - t0) / 1024**2",
        "        print(f'[gcs-pull] {cur_total/1024**3:.2f}/{total_bytes/1024**3:.2f} GiB cur={inst:.0f} MiB/s avg={avg:.0f} MiB/s', flush=True)",
        "        prev_b, prev_t = cur_total, now",
        "rt = threading.Thread(target=rep, daemon=True); rt.start()",
        "try:",
        "    with ThreadPoolExecutor(max_workers=WORKERS) as ex:",
        "        for f in as_completed([ex.submit(dl, it) for it in todo]): f.result()",
        "finally:",
        "    stop.set(); rt.join(timeout=2)",
        "dt = max(0.1, time.monotonic() - t0)",
        "fetched = total_bytes - have_bytes",
        "print(f'[gcs-pull] complete: {total_bytes/1024**3:.2f} GiB in {dt:.1f}s ({fetched/dt/1024**2:.0f} MiB/s)', flush=True)",
        "PY",
    ])


def remote_gcs_push_script(
    bucket: str,
    src_dir: str,
    prefix: str,
    *,
    workers: int = 8,
    python_bin: str = "python3",
) -> str:
    """Return a self-contained bash+Python script to push a local VM directory into GCS in parallel."""
    norm_prefix = prefix.lstrip("/")
    if norm_prefix and not norm_prefix.endswith("/"):
        norm_prefix += "/"
    return "\n".join([
        f"{shlex.quote(python_bin)} - <<'PY'",
        "from concurrent.futures import ThreadPoolExecutor, as_completed",
        "import json, os, sys, threading, time, urllib.error, urllib.parse, urllib.request",
        "from pathlib import Path",
        f"BUCKET = {bucket!r}",
        f"PREFIX = {norm_prefix!r}",
        f"SRC = Path({src_dir!r})",
        f"WORKERS = {max(1, int(workers))}",
        "CHUNK = 32 * 1024 * 1024",
        "TOKEN = os.environ['GCS_ACCESS_TOKEN']",
        "PROJ = os.environ.get('GCS_QUOTA_PROJECT', '')",
        "def hdrs(extra=None):",
        "    h = {'Authorization': f'Bearer {TOKEN}'}",
        "    if PROJ: h['X-Goog-User-Project'] = PROJ",
        "    if extra: h.update(extra)",
        "    return h",
        "existing = {}",
        "pt = None",
        "while True:",
        "    qs = {'prefix': PREFIX, 'fields': 'items(name,size),nextPageToken', 'maxResults': '1000'}",
        "    if pt: qs['pageToken'] = pt",
        "    url = f'https://storage.googleapis.com/storage/v1/b/{urllib.parse.quote(BUCKET, safe=\"\")}/o?{urllib.parse.urlencode(qs)}'",
        "    with urllib.request.urlopen(urllib.request.Request(url, headers=hdrs()), timeout=30) as r:",
        "        data = json.loads(r.read().decode())",
        "    for it in data.get('items') or []:",
        "        existing[it['name']] = int(it.get('size', 0))",
        "    pt = data.get('nextPageToken')",
        "    if not pt: break",
        "todo = []",
        "total_bytes = 0",
        "skipped_bytes = 0",
        "for p in sorted(SRC.rglob('*')):",
        "    if not p.is_file(): continue",
        "    rel = p.relative_to(SRC).as_posix()",
        "    if any(part.startswith('.cache') or part == '.huggingface' for part in p.relative_to(SRC).parts):",
        "        continue",
        "    if rel.endswith(('.orig', '.part', '.tmp')): continue",
        "    sz = p.stat().st_size",
        "    total_bytes += sz",
        "    obj = PREFIX + rel",
        "    if existing.get(obj) == sz:",
        "        skipped_bytes += sz",
        "    else:",
        "        todo.append((p, obj, sz))",
        "print(f'[gcs-push] {SRC} -> gs://{BUCKET}/{PREFIX}: {len(todo)} to upload, {skipped_bytes/1024**3:.2f}/{total_bytes/1024**3:.2f} GiB already in GCS', flush=True)",
        "if not todo: sys.exit(0)",
        "done_b = 0; lock = threading.Lock(); t0 = time.monotonic(); stop = threading.Event()",
        "def up(item):",
        "    global done_b",
        "    p, obj, sz = item",
        "    for attempt in range(1, 5):",
        "        sent = 0",
        "        try:",
        "            if sz <= CHUNK:",
        "                data = p.read_bytes()",
        "                qs = urllib.parse.urlencode({'uploadType': 'media', 'name': obj})",
        "                url = f'https://storage.googleapis.com/upload/storage/v1/b/{urllib.parse.quote(BUCKET, safe=\"\")}/o?{qs}'",
        "                req = urllib.request.Request(url, data=data, headers=hdrs({'Content-Type': 'application/octet-stream', 'Content-Length': str(sz)}), method='POST')",
        "                with urllib.request.urlopen(req, timeout=300) as r: r.read()",
        "                with lock: done_b += sz",
        "                return",
        "            qs = urllib.parse.urlencode({'uploadType': 'resumable', 'name': obj})",
        "            init_url = f'https://storage.googleapis.com/upload/storage/v1/b/{urllib.parse.quote(BUCKET, safe=\"\")}/o?{qs}'",
        "            init_req = urllib.request.Request(init_url, data=b'', headers=hdrs({'X-Upload-Content-Type': 'application/octet-stream', 'X-Upload-Content-Length': str(sz), 'Content-Length': '0'}), method='POST')",
        "            with urllib.request.urlopen(init_req, timeout=60) as ir: uri = ir.headers.get('Location')",
        "            off = 0",
        "            with p.open('rb') as fh:",
        "                while off < sz:",
        "                    chunk = fh.read(CHUNK)",
        "                    end = off + len(chunk) - 1",
        "                    pr = urllib.request.Request(uri, data=chunk, headers={'Content-Length': str(len(chunk)), 'Content-Range': f'bytes {off}-{end}/{sz}'}, method='PUT')",
        "                    try:",
        "                        with urllib.request.urlopen(pr, timeout=300) as r: r.read()",
        "                    except urllib.error.HTTPError as e:",
        "                        if e.code != 308: raise",
        "                    off = end + 1; sent += len(chunk)",
        "                    with lock: done_b += len(chunk)",
        "            return",
        "        except Exception as e:",
        "            with lock: done_b -= sent",
        "            if attempt == 4: raise",
        "            print(f'[gcs-push] retry {attempt}/4 {obj}: {e}', flush=True)",
        "            time.sleep(2 ** attempt)",
        "def rep():",
        "    prev_b, prev_t = 0, time.monotonic()",
        "    while not stop.wait(10.0):",
        "        with lock: cur = done_b",
        "        now = time.monotonic()",
        "        inst = (cur - prev_b) / max(0.1, now - prev_t) / 1024**2",
        "        avg = cur / max(0.1, now - t0) / 1024**2",
        "        print(f'[gcs-push] {(skipped_bytes+cur)/1024**3:.2f}/{total_bytes/1024**3:.2f} GiB cur={inst:.0f} MiB/s avg={avg:.0f} MiB/s', flush=True)",
        "        prev_b, prev_t = cur, now",
        "rt = threading.Thread(target=rep, daemon=True); rt.start()",
        "try:",
        "    with ThreadPoolExecutor(max_workers=WORKERS) as ex:",
        "        for f in as_completed([ex.submit(up, it) for it in todo]): f.result()",
        "finally:",
        "    stop.set(); rt.join(timeout=2)",
        "dt = max(0.1, time.monotonic() - t0)",
        "print(f'[gcs-push] complete: {total_bytes/1024**3:.2f} GiB in {dt:.1f}s ({done_b/dt/1024**2:.0f} MiB/s)', flush=True)",
        "PY",
    ])
