"""Local session state, SSH/HTTPS tunnel management, and llms endpoints.json wiring."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import time
import urllib.error
import urllib.request

from ..errors import ManagerError
from ..manager import atomic_write
from ..services.process import _pid_alive, _terminate_pid
from .transport import Transport

REMOTE_AUTH_PORT = 18096
TUNNEL_URL_RE = re.compile(r"https://[A-Za-z0-9._-]+(?:\.trycloudflare\.com|\.ts\.net|\.ngrok[-a-z0-9.]*\.(?:app|io|dev))")


def state_dir(config_dir: Path) -> Path:
    return Path(config_dir).expanduser().absolute() / "colab"


def session_state_path(config_dir: Path, session: str) -> Path:
    return state_dir(config_dir) / f"{session}.json"


def endpoints_path(config_dir: Path) -> Path:
    return Path(config_dir).expanduser().absolute() / "endpoints.json"


def save_session_state(config_dir: Path, session: str, data: dict) -> Path:
    path = session_state_path(config_dir, session)
    atomic_write(path, json.dumps(data, indent=2, sort_keys=True) + "\n")
    return path


def load_session_state(config_dir: Path, session: str) -> dict | None:
    path = session_state_path(config_dir, session)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def delete_session_state(config_dir: Path, session: str) -> None:
    session_state_path(config_dir, session).unlink(missing_ok=True)


def list_sessions(config_dir: Path) -> list[dict]:
    root = state_dir(config_dir)
    if not root.is_dir():
        return []
    out = []
    for path in sorted(root.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                pid = data.get("tunnel_pid")
                data["tunnel_alive"] = bool(isinstance(pid, int) and _pid_alive(pid))
                out.append(data)
        except (OSError, ValueError):
            continue
    return out


def register_endpoint(
    config_dir: Path,
    endpoint_name: str,
    base_url: str,
    *,
    display_name: str | None = None,
    api_key_file: Path | None = None,
) -> Path:
    """Register or update one provider entry in ~/.config/llms/endpoints.json."""
    path = endpoints_path(config_dir)
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if not isinstance(data, dict):
        raise ManagerError(f"{path} must contain a JSON object")
    entry = {"name": display_name or endpoint_name, "baseURL": base_url}
    if api_key_file is not None:
        entry["apiKeyFile"] = str(api_key_file)
    data[endpoint_name] = entry
    atomic_write(path, json.dumps(data, indent=2) + "\n")
    return path


def unregister_endpoint(config_dir: Path, endpoint_name: str) -> bool:
    path = endpoints_path(config_dir)
    if not path.is_file():
        return False
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or endpoint_name not in data:
        return False
    del data[endpoint_name]
    atomic_write(path, json.dumps(data, indent=2) + "\n")
    return True


def wait_http_models(base_url: str, *, api_key: str | None = None, timeout: float = 30.0) -> list[str]:
    url = base_url.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    deadline = time.monotonic() + timeout
    last_err = None
    while True:
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                models = payload.get("data")
                if isinstance(models, list):
                    return [m.get("id", "") for m in models if isinstance(m, dict) and m.get("id")]
        except (OSError, ValueError, urllib.error.URLError) as exc:
            last_err = exc
        if time.monotonic() >= deadline:
            raise ManagerError(f"endpoint {url} did not become ready within {timeout:.0f}s: {last_err}")
        time.sleep(0.4)


def stop_local_tunnel(pid: int | None) -> None:
    if isinstance(pid, int) and pid > 0 and _pid_alive(pid):
        _terminate_pid(pid, timeout=5.0)


@dataclass(frozen=True)
class RemoteTunnelResult:
    public_url: str
    base_url: str
    api_key_file: Path
    auth_port: int


def write_ephemeral_api_key(config_dir: Path, session: str) -> tuple[str, Path]:
    key = "sk-colab-" + secrets.token_urlsafe(32)
    key_dir = Path(config_dir).expanduser().absolute() / "colab" / "keys"
    key_dir.mkdir(parents=True, exist_ok=True)
    key_path = key_dir / f"{session}.key"
    atomic_write(key_path, key + "\n")
    os.chmod(key_path, 0o600)
    return key, key_path


def start_remote_https_tunnel(
    transport: Transport,
    *,
    provider: str,
    remote_root: str,
    remote_port: int,
    config_dir: Path,
    session: str,
    local_proxy_binary: Path | None = None,
    auth_port: int = REMOTE_AUTH_PORT,
    timeout: int = 45,
) -> RemoteTunnelResult:
    """Start llama-swap-auth + an HTTPS tunnel (cloudflared|ngrok|tailscale) on the remote host."""
    if provider not in ("cloudflared", "ngrok", "tailscale"):
        raise ManagerError(f"unsupported remote tunnel provider: {provider!r} (expected cloudflared, ngrok, or tailscale)")

    api_key, key_path = write_ephemeral_api_key(config_dir, session)
    remote_key_path = f"{remote_root}/config/api-keys"
    transport.upload_bytes((api_key + "\n").encode("utf-8"), remote_key_path, mode=0o600)

    remote_proxy_bin = f"{remote_root}/bin/llama-swap-auth"
    if local_proxy_binary and local_proxy_binary.is_file():
        transport.upload_file(local_proxy_binary, remote_proxy_bin, mode=0o755)

    # Start llama-swap-auth fronting llama-swap with Bearer auth.
    auth_log = f"{remote_root}/logs/llama-swap-auth.log"
    auth_pid = f"{remote_root}/config/llms/process/llama-swap-auth.pid"
    proxy_script = "\n".join([
        f"mkdir -p {shlex.quote(f'{remote_root}/logs')} {shlex.quote(f'{remote_root}/config/llms/process')}",
        f"if [[ ! -x {shlex.quote(remote_proxy_bin)} ]]; then",
        f"    if command -v go >/dev/null 2>&1 && [[ -d {shlex.quote(f'{remote_root}/llms-src/proxy')} ]]; then",
        f"        (cd {shlex.quote(f'{remote_root}/llms-src/proxy')} && go build -o {shlex.quote(remote_proxy_bin)} .)",
        "    else",
        "        echo 'error: llama-swap-auth binary missing and Go toolchain unavailable' >&2; exit 1",
        "    fi",
        "fi",
        f"if [[ -f {shlex.quote(auth_pid)} ]]; then kill \"$(cat {shlex.quote(auth_pid)})\" 2>/dev/null || true; fi",
        f"nohup env LSA_LISTEN=127.0.0.1:{auth_port} LSA_UPSTREAM=http://127.0.0.1:{remote_port} "
        f"LSA_KEYS_FILE={shlex.quote(remote_key_path)} {shlex.quote(remote_proxy_bin)} "
        f">>{shlex.quote(auth_log)} 2>&1 </dev/null & echo $! > {shlex.quote(auth_pid)}",
    ])
    transport.exec(proxy_script, timeout=60)

    tunnel_log = f"{remote_root}/logs/tunnel-{provider}.log"
    tunnel_pid = f"{remote_root}/config/llms/process/tunnel-{provider}.pid"
    if provider == "cloudflared":
        install_and_run = "\n".join([
            f"CF={shlex.quote(f'{remote_root}/bin/cloudflared')}",
            "if ! command -v cloudflared >/dev/null 2>&1 && [[ ! -x \"$CF\" ]]; then",
            "    curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o \"$CF\" && chmod +x \"$CF\"",
            "fi",
            "BIN=$(command -v cloudflared || echo \"$CF\")",
            f"rm -f {shlex.quote(tunnel_log)}",
            f"nohup \"$BIN\" tunnel --no-autoupdate --url http://127.0.0.1:{auth_port} >{shlex.quote(tunnel_log)} 2>&1 </dev/null & echo $! > {shlex.quote(tunnel_pid)}",
        ])
    elif provider == "ngrok":
        install_and_run = "\n".join([
            "command -v ngrok >/dev/null 2>&1 || { echo 'error: ngrok not installed on remote host' >&2; exit 1; }",
            f"rm -f {shlex.quote(tunnel_log)}",
            f"nohup ngrok http 127.0.0.1:{auth_port} --log=stdout >{shlex.quote(tunnel_log)} 2>&1 </dev/null & echo $! > {shlex.quote(tunnel_pid)}",
        ])
    else:
        install_and_run = "\n".join([
            "command -v tailscale >/dev/null 2>&1 || { echo 'error: tailscale not installed on remote host' >&2; exit 1; }",
            f"rm -f {shlex.quote(tunnel_log)}",
            f"nohup tailscale funnel --bg {auth_port} >{shlex.quote(tunnel_log)} 2>&1 </dev/null & echo $! > {shlex.quote(tunnel_pid)}",
        ])

    transport.exec(install_and_run, timeout=60)

    deadline = time.monotonic() + timeout
    public_url = ""
    while time.monotonic() < deadline:
        res = transport.exec(f"cat {shlex.quote(tunnel_log)} 2>/dev/null || true", check=False, timeout=15)
        match = TUNNEL_URL_RE.search(res.stdout)
        if match:
            public_url = match.group(0)
            break
        time.sleep(1.0)
    if not public_url:
        raise ManagerError(f"timed out waiting for {provider} public URL in {tunnel_log}")

    base_url = public_url.rstrip("/") + "/v1"
    wait_http_models(base_url, api_key=api_key, timeout=30.0)
    return RemoteTunnelResult(
        public_url=public_url,
        base_url=base_url,
        api_key_file=key_path,
        auth_port=auth_port,
    )
