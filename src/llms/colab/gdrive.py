"""Non-interactive Google Drive v3 resumable cache reusing colab-cli's OAuth2 token."""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

from ..errors import ManagerError

KEYRING_SERVICE_NAME = "google-colab-cli"
KEYRING_USERNAME = "oauth_token"
DEFAULT_CACHE_FOLDER = "colab-llms-cache"
DEFAULT_QUOTA_PROJECT_ENV = "LLMS_GDRIVE_QUOTA_PROJECT"
DRIVE_FILES_API = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_API = "https://www.googleapis.com/upload/drive/v3/files"
DEFAULT_CHUNK_BYTES = 32 * 1024 * 1024  # 32 MiB (multiple of 256 KiB required by Drive)


def _auth_headers(access_token: str, quota_project: str | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {access_token}"}
    proj = quota_project or os.environ.get(DEFAULT_QUOTA_PROJECT_ENV) or os.environ.get("LLMS_GCP_QUOTA_PROJECT")
    if proj:
        headers["X-Goog-User-Project"] = proj
    return headers


def _get_real_keyring():
    try:
        import keyring
        from keyring.backend import get_all_keyring
    except ImportError as exc:
        raise ManagerError("Google Drive cache requires the `keyring` package") from exc

    current = keyring.get_keyring()
    if current.__class__.__module__ == "keyring.backends.null":
        candidates = [
            b for b in get_all_keyring()
            if b.__class__.__module__ not in ("keyring.backends.null", "keyring.backends.fail")
            and getattr(b, "priority", 0) > 0
        ]
        if candidates:
            candidates.sort(key=lambda b: b.priority, reverse=True)
            return candidates[0]
    return current


def _parse_expiry(raw: str | None) -> datetime | None:
    if not raw:
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _refresh_token(payload: dict, *, opener=urllib.request.urlopen) -> dict:
    refresh_token = payload.get("refresh_token")
    client_id = payload.get("client_id")
    token_uri = payload.get("token_uri") or "https://oauth2.googleapis.com/token"
    if not refresh_token or not client_id:
        raise ManagerError("cached colab-cli OAuth2 token expired and cannot be refreshed; re-run `colab sessions`")
    form = {
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
        "client_id": client_id,
    }
    if payload.get("client_secret"):
        form["client_secret"] = payload["client_secret"]
    req = urllib.request.Request(
        token_uri,
        data=urllib.parse.urlencode(form).encode("utf-8"),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with opener(req, timeout=20) as resp:
            refreshed = json.loads(resp.read().decode("utf-8"))
    except (OSError, ValueError, urllib.error.URLError) as exc:
        raise ManagerError(f"failed to refresh Google OAuth2 access token: {exc}") from exc
    access_token = refreshed.get("access_token")
    if not access_token:
        raise ManagerError(f"OAuth2 refresh response lacked access_token: {refreshed!r}")
    updated = dict(payload)
    updated["token"] = access_token
    expires_in = int(refreshed.get("expires_in", 3600))
    updated["expiry"] = (datetime.now(timezone.utc) + timedelta(seconds=expires_in)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return updated


def get_access_token(*, opener=urllib.request.urlopen) -> str:
    """Return a valid Google OAuth2 Bearer token from colab-cli's OS keyring entry."""
    kr = _get_real_keyring()
    raw = kr.get_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME)
    if not raw:
        raise ManagerError(
            "no colab-cli OAuth2 token found in OS keyring; authenticate first with "
            "`env -u PYTHON_KEYRING_BACKEND colab sessions`"
        )
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise ManagerError(f"malformed colab-cli OAuth2 token in keyring: {exc}") from exc

    token = payload.get("token")
    expiry = _parse_expiry(payload.get("expiry"))
    now = datetime.now(timezone.utc)
    if not token or expiry is None or expiry <= now + timedelta(minutes=3):
        payload = _refresh_token(payload, opener=opener)
        try:
            kr.set_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME, json.dumps(payload))
        except Exception:
            pass
        token = payload["token"]
    return token


def _api_json(url: str, access_token: str, *, method: str = "GET", body: dict | None = None,
              quota_project: str | None = None, opener=urllib.request.urlopen) -> dict:
    headers = _auth_headers(access_token, quota_project)
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with opener(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise ManagerError(f"Google Drive API {method} failed (HTTP {exc.code}): {detail}") from exc
    except (OSError, ValueError, urllib.error.URLError) as exc:
        raise ManagerError(f"Google Drive API {method} failed: {exc}") from exc


def _escape_query(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def ensure_cache_folder(access_token: str, *, folder_name: str = DEFAULT_CACHE_FOLDER,
                        quota_project: str | None = None, opener=urllib.request.urlopen) -> str:
    q = (
        f"name = '{_escape_query(folder_name)}' and "
        "mimeType = 'application/vnd.google-apps.folder' and trashed = false"
    )
    url = DRIVE_FILES_API + "?" + urllib.parse.urlencode({"q": q, "fields": "files(id,name)", "pageSize": 10})
    data = _api_json(url, access_token, quota_project=quota_project, opener=opener)
    files = data.get("files") or []
    if files:
        return files[0]["id"]
    created = _api_json(
        DRIVE_FILES_API + "?fields=id,name",
        access_token,
        method="POST",
        body={"name": folder_name, "mimeType": "application/vnd.google-apps.folder"},
        quota_project=quota_project,
        opener=opener,
    )
    return created["id"]


def list_cached_files(access_token: str, *, folder_name: str = DEFAULT_CACHE_FOLDER,
                      quota_project: str | None = None, opener=urllib.request.urlopen) -> list[dict]:
    folder_id = ensure_cache_folder(access_token, folder_name=folder_name, quota_project=quota_project, opener=opener)
    q = f"'{_escape_query(folder_id)}' in parents and trashed = false"
    url = DRIVE_FILES_API + "?" + urllib.parse.urlencode({
        "q": q,
        "fields": "files(id,name,size,modifiedTime)",
        "orderBy": "modifiedTime desc",
        "pageSize": 100,
    })
    data = _api_json(url, access_token, quota_project=quota_project, opener=opener)
    out = []
    for item in data.get("files") or []:
        out.append({
            "id": item["id"],
            "name": item["name"],
            "size": int(item["size"]) if str(item.get("size", "")).isdigit() else 0,
            "modifiedTime": item.get("modifiedTime", ""),
        })
    return out


def find_cached_file(access_token: str, candidate_names: list[str], *,
                     folder_name: str = DEFAULT_CACHE_FOLDER,
                     quota_project: str | None = None,
                     opener=urllib.request.urlopen) -> dict | None:
    files = list_cached_files(access_token, folder_name=folder_name, quota_project=quota_project, opener=opener)
    by_name = {f["name"]: f for f in files}
    for name in candidate_names:
        if name in by_name:
            return by_name[name]
    return None


def upload_file_resumable(
    access_token: str,
    local_path: str | Path,
    *,
    folder_name: str = DEFAULT_CACHE_FOLDER,
    quota_project: str | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    overwrite: bool = False,
    log=print,
    opener=urllib.request.urlopen,
) -> dict:
    """Upload a large artifact to Google Drive via chunked resumable upload."""
    path = Path(local_path).expanduser().resolve()
    if not path.is_file():
        raise ManagerError(f"artifact file not found: {path}")
    total_size = path.stat().st_size
    if total_size <= 0:
        raise ManagerError(f"artifact file is empty: {path}")

    folder_id = ensure_cache_folder(access_token, folder_name=folder_name, quota_project=quota_project, opener=opener)
    existing = find_cached_file(access_token, [path.name], folder_name=folder_name, quota_project=quota_project, opener=opener)
    if existing and existing.get("size") == total_size and not overwrite:
        log(f"[gdrive] {path.name} ({total_size / (1024**2):.1f} MiB) already cached (id={existing['id']})")
        return existing

    metadata = json.dumps({"name": path.name, "parents": [folder_id]}).encode("utf-8")
    init_url = DRIVE_UPLOAD_API + "?uploadType=resumable&fields=id,name,size"
    init_headers = _auth_headers(access_token, quota_project)
    init_headers.update({
        "Content-Type": "application/json; charset=UTF-8",
        "X-Upload-Content-Type": "application/gzip",
        "X-Upload-Content-Length": str(total_size),
    })
    init_req = urllib.request.Request(init_url, data=metadata, headers=init_headers, method="POST")
    try:
        with opener(init_req, timeout=30) as resp:
            session_uri = resp.headers.get("Location")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise ManagerError(f"failed to initiate Drive upload (HTTP {exc.code}): {detail}") from exc
    if not session_uri:
        raise ManagerError("Drive resumable upload init response lacked Location header")

    log(f"[gdrive] uploading {path.name} ({total_size / (1024**2):.1f} MiB) to {folder_name}/")
    uploaded_info = None
    offset = 0
    with path.open("rb") as fh:
        while offset < total_size:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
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
                with opener(put_req, timeout=300) as resp:
                    body = resp.read().decode("utf-8")
                    if body:
                        uploaded_info = json.loads(body)
            except urllib.error.HTTPError as exc:
                if exc.code == 308:
                    pass  # Resume Incomplete: chunk accepted
                else:
                    detail = exc.read().decode("utf-8", errors="replace").strip()
                    raise ManagerError(
                        f"Drive chunk upload failed at byte {offset} (HTTP {exc.code}): {detail}"
                    ) from exc
            offset = end + 1
            pct = (offset / total_size) * 100.0
            log(f"[gdrive]   {offset / (1024**2):.0f}/{total_size / (1024**2):.0f} MiB ({pct:.1f}%)")

    if not uploaded_info or not uploaded_info.get("id"):
        raise ManagerError("Drive upload completed without returning file metadata")

    # Clean up any older duplicate if we overwrote.
    if existing and existing["id"] != uploaded_info["id"]:
        try:
            del_req = urllib.request.Request(
                f"{DRIVE_FILES_API}/{existing['id']}",
                headers={"Authorization": f"Bearer {access_token}"},
                method="DELETE",
            )
            with opener(del_req, timeout=15):
                pass
        except Exception:
            pass

    return {
        "id": uploaded_info["id"],
        "name": uploaded_info.get("name", path.name),
        "size": int(uploaded_info.get("size", total_size)),
    }
