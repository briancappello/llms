"""End-to-end Colab G4 / SSH provisioning orchestrator built on llms + llama-swap."""

from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import tarfile
import time

from ..errors import ManagerError
from .catalog import Catalog, HardwareSpec
from .engines import artifact_filename, engine_install_script, model_prepare_script
from .gcs import (
    DEFAULT_GCS_BUCKET,
    find_artifact_object,
    model_gcs_prefix,
    remote_gcs_push_script,
)
from .gdrive import DEFAULT_CACHE_FOLDER, find_cached_file, get_access_token
from .planner import (
    DEFAULT_LOCAL_PORT,
    DEFAULT_REMOTE_PORT,
    DEFAULT_REMOTE_ROOT,
    ProvisionPlan,
    Selection,
    plan_provision,
    render_engine_run_configs,
)
from .transport import Transport
from .tunnel import (
    delete_session_state,
    load_session_state,
    register_endpoint,
    save_session_state,
    start_remote_https_tunnel,
    stop_local_tunnel,
    unregister_endpoint,
    wait_http_models,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class ProvisionOptions:
    session: str = "g4"
    endpoint_name: str | None = None
    remote_root: str = DEFAULT_REMOTE_ROOT
    remote_port: int = DEFAULT_REMOTE_PORT
    local_port: int = DEFAULT_LOCAL_PORT
    tunnel_mode: str = "ssh"  # "ssh" | "cloudflared" | "ngrok" | "tailscale" | "none"
    artifact_dir: Path | None = None
    remote_cache_dir: str | None = None
    artifact_url: str | None = None
    gdrive_cache: bool = False
    gdrive_folder: str = DEFAULT_CACHE_FOLDER
    gdrive_quota_project: str | None = None
    gcs_bucket: str | None = None
    gcp_quota_project: str | None = None
    gcs_sync_after_pull: bool = False
    gcs_stream: bool = False
    no_build: bool = False
    save_artifacts: bool = False
    force: bool = False
    warm: bool = False
    register_endpoint: bool = True
    config_dir: Path | None = None
    hf_token: str | None = None
    local_swap_binary: Path | None = None
    local_proxy_binary: Path | None = None


PROBE_SCRIPT = r"""
python3 - <<'PY'
import json, os, re, shutil, subprocess

def run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return p.stdout.strip() if p.returncode == 0 else ""
    except Exception:
        return ""

gpu_name = "CPU / No GPU"
vram_gib = 0.0
cc = "120"
nvsmi = run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"])
if nvsmi:
    parts = [p.strip() for p in nvsmi.splitlines()[0].split(",")]
    if len(parts) >= 3:
        gpu_name = parts[0]
        try:
            vram_gib = round(float(parts[1]) / 1024.0, 2)
        except ValueError:
            pass
        cc = parts[2].replace(".", "")

ram_gib = 0.0
try:
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemTotal:"):
                ram_gib = round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
                break
except OSError:
    pass

probe_path = os.environ.get("PROBE_PATH", "/content")
if not os.path.exists(probe_path):
    probe_path = "/"
usage = shutil.disk_usage(probe_path)
disk_free_gib = round(usage.free / (1024.0 ** 3), 2)

glibc = ""
ldd_out = run(["ldd", "--version"])
if ldd_out:
    m = re.search(r"(\d+\.\d+)\s*$", ldd_out.splitlines()[0])
    if m:
        glibc = m.group(1)

cuda = ""
nvcc_out = run(["nvcc", "--version"])
if nvcc_out:
    m = re.search(r"release\s+(\d+\.\d+)", nvcc_out)
    if m:
        cuda = m.group(1)

os_release = ""
try:
    with open("/etc/os-release", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("PRETTY_NAME="):
                os_release = line.split("=", 1)[1].strip().strip('"')
                break
except OSError:
    pass

print(json.dumps({
    "gpu_name": gpu_name,
    "compute_capability": cc,
    "vram_gib": vram_gib,
    "ram_gib": ram_gib,
    "disk_free_gib": disk_free_gib,
    "glibc_version": glibc,
    "cuda_version": cuda,
    "os_release": os_release,
}))
PY
"""


def probe_remote(transport: Transport, *, remote_root: str = DEFAULT_REMOTE_ROOT) -> HardwareSpec:
    probe_dir = str(Path(remote_root).parent)
    result = transport.exec(PROBE_SCRIPT, env={"PROBE_PATH": probe_dir}, timeout=30)
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        raise ManagerError("remote hardware probe returned empty output")
    try:
        data = json.loads(lines[-1])
    except ValueError as exc:
        raise ManagerError(f"remote hardware probe returned invalid JSON: {lines[-1]!r}") from exc
    return HardwareSpec(
        name=f"remote-{transport.kind}",
        gpu_name=str(data.get("gpu_name") or "unknown"),
        compute_capability=str(data.get("compute_capability") or "120"),
        vram_gib=float(data.get("vram_gib") or 0.0),
        ram_gib=float(data.get("ram_gib") or 0.0),
        disk_free_gib=float(data.get("disk_free_gib") or 0.0),
        glibc_version=str(data.get("glibc_version") or ""),
        cuda_version=str(data.get("cuda_version") or ""),
        os_release=str(data.get("os_release") or ""),
    )


def build_llms_source_tarball(repo_root: Path = REPO_ROOT) -> bytes:
    """Package the minimal llms source tree (pyproject.toml, src/llms, bin/build-engine, proxy) for upload."""
    buf = io.BytesIO()
    include_paths = [
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "src/llms",
        "bin",
        "config",
        "patches",
        "bench",
        "tools",
        "proxy",
    ]
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in include_paths:
            full = repo_root / rel
            if not full.exists():
                continue
            if full.is_file():
                tar.add(full, arcname=rel)
            else:
                for path in sorted(full.rglob("*")):
                    if "__pycache__" in path.parts or path.suffix == ".pyc":
                        continue
                    tar.add(path, arcname=str(path.relative_to(repo_root)))
    return buf.getvalue()


def _detect_local_linux_binary(explicit: Path | None, name: str) -> Path | None:
    if explicit is not None:
        return Path(explicit).expanduser()
    if os.uname().sysname == "Linux" and os.uname().machine in ("x86_64", "amd64"):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def bootstrap_base(
    transport: Transport,
    *,
    remote_root: str = DEFAULT_REMOTE_ROOT,
    repo_root: Path = REPO_ROOT,
    local_swap_binary: Path | None = None,
    log=print,
) -> None:
    """Install uv, llama-swap, and this llms checkout on the remote host."""
    log(f"[bootstrap] preparing {remote_root}")
    tarball = build_llms_source_tarball(repo_root)
    transport.upload_bytes(tarball, f"{remote_root}/llms-src.tar.gz", mode=0o644)

    swap_bin = _detect_local_linux_binary(local_swap_binary, "llama-swap")
    if swap_bin and swap_bin.is_file():
        # Stop any running llama-swap before replacing its binary so /proc/<pid>/exe doesn't become '(deleted)'.
        transport.exec(
            f"if [[ -x {shlex.quote(f'{remote_root}/.venv/bin/llms')} ]]; then "
            f"{shlex.quote(f'{remote_root}/.venv/bin/llms')} --config-dir {shlex.quote(f'{remote_root}/config/llms')} stop || true; fi; "
            f"pkill -f {shlex.quote(f'{remote_root}/bin/llama-swap')} || true",
            check=False,
            timeout=30,
        )
        log(f"[bootstrap] uploading local llama-swap binary ({swap_bin})")
        transport.upload_file(swap_bin, f"{remote_root}/bin/llama-swap", mode=0o755)

    script = "\n".join([
        f"ROOT={shlex.quote(remote_root)}",
        'mkdir -p "$ROOT/bin" "$ROOT/llms-src" "$ROOT/config/llms" "$ROOT/models" "$ROOT/logs"',
        'tar -xzf "$ROOT/llms-src.tar.gz" -C "$ROOT/llms-src"',
        'export PATH="$HOME/.local/bin:$ROOT/bin:$PATH"',
        'if ! command -v uv >/dev/null 2>&1; then',
        '    curl -LsSf https://astral.sh/uv/install.sh | sh',
        '    export PATH="$HOME/.local/bin:$PATH"',
        'fi',
        'if [[ ! -x "$ROOT/bin/llama-swap" ]]; then',
        '    echo "[bootstrap] downloading llama-swap linux_amd64 release"',
        '    REL_URL=$(curl -fsSL https://api.github.com/repos/mostlygeek/llama-swap/releases/latest '
        '| python3 -c "import json,sys; d=json.load(sys.stdin); '
        'print(next((a[\'browser_download_url\'] for a in d.get(\'assets\',[]) if \'linux_amd64.tar.gz\' in a[\'name\']), \'\'))")',
        '    [[ -n "$REL_URL" ]] || { echo "error: could not locate llama-swap linux_amd64 asset" >&2; exit 1; }',
        '    curl -fsSL "$REL_URL" | tar -xz -C "$ROOT/bin" llama-swap',
        '    chmod +x "$ROOT/bin/llama-swap"',
        'fi',
        'if [[ ! -x "$ROOT/.venv/bin/llms" ]]; then',
        '    uv venv "$ROOT/.venv"',
        'fi',
        'uv pip install --python "$ROOT/.venv/bin/python" --no-build-isolation --no-deps -e "$ROOT/llms-src" 2>/dev/null || '
        'uv pip install --python "$ROOT/.venv/bin/python" "$ROOT/llms-src[gguf]"',
        'uv pip install --python "$ROOT/.venv/bin/python" PyYAML huggingface-hub hf-transfer gguf >/dev/null 2>&1 || true',
    ])
    transport.exec(script, timeout=300)


def _upload_matching_local_artifact(
    transport: Transport,
    *,
    artifact_dir: Path | None,
    remote_root: str,
    engine_spec,
    glibc_version: str,
    log=print,
) -> str | None:
    if artifact_dir is None:
        return None
    directory = Path(artifact_dir).expanduser()
    if not directory.is_dir():
        return None
    candidates = [artifact_filename(engine_spec, glibc_version), artifact_filename(engine_spec, "")]
    for fname in dict.fromkeys(candidates):
        local = directory / fname
        if local.is_file():
            remote_cache = f"{remote_root}/artifact-cache"
            remote_path = f"{remote_cache}/{fname}"
            log(f"[artifact] uploading local prebuilt {local.name} -> {remote_path}")
            transport.upload_file(local, remote_path, mode=0o644)
            return remote_cache
    return None


def _default_local_config_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser().absolute()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg).expanduser().absolute() / "llms"
    return Path.home() / ".config" / "llms"


def provision(
    catalog: Catalog,
    selections: list[Selection],
    transport: Transport,
    options: ProvisionOptions,
    *,
    default_engine: str | None = None,
    repo_root: Path = REPO_ROOT,
    log=print,
) -> dict:
    """Provision a Colab G4 or SSH target end-to-end and wire local connectivity."""
    local_config_dir = _default_local_config_dir(options.config_dir)
    endpoint_name = options.endpoint_name or f"colab-{options.session}"

    log(f"[1/6] ensuring {transport.kind} instance ({options.session})")
    transport.ensure_instance()

    log("[2/6] probing remote hardware and OS")
    hardware = probe_remote(transport, remote_root=options.remote_root)
    log(
        f"      {hardware.gpu_name} ({hardware.vram_gib:.1f} GiB VRAM, sm_{hardware.compute_capability}), "
        f"{hardware.ram_gib:.1f} GiB RAM, {hardware.disk_free_gib:.1f} GiB free disk, "
        f"glibc {hardware.glibc_version or '?'}, CUDA {hardware.cuda_version or '?'}"
    )

    plan_hw = hardware
    if options.gcs_stream:
        plan_hw = HardwareSpec(
            name=hardware.name,
            gpu_name=hardware.gpu_name,
            compute_capability=hardware.compute_capability,
            vram_gib=hardware.vram_gib,
            ram_gib=hardware.ram_gib,
            disk_free_gib=max(hardware.disk_free_gib, 1024.0),
            glibc_version=hardware.glibc_version,
            cuda_version=hardware.cuda_version,
            os_release=hardware.os_release,
        )
    plan = plan_provision(
        catalog,
        selections,
        hardware=plan_hw,
        remote_root=options.remote_root,
        remote_port=options.remote_port,
        default_engine=default_engine,
    )
    for warning in plan.warnings:
        log(f"      warning: {warning}")
    if not plan.ok and not options.force:
        raise ManagerError("fit check failed (pass --force to override): " + "; ".join(plan.errors))

    log("[3/6] bootstrapping uv, llama-swap, and llms on remote host")
    bootstrap_base(
        transport,
        remote_root=options.remote_root,
        repo_root=repo_root,
        local_swap_binary=options.local_swap_binary,
        log=log,
    )

    log("[4/6] installing inference engine(s)")
    basalt_models = tuple(
        t.profile.basalt_model_id for t in plan.targets if t.engine.id == "basalt" and t.profile.basalt_model_id
    )
    seen_engines = []
    google_token: str | None = None
    quota_project = options.gcp_quota_project or options.gdrive_quota_project
    uploaded_cache = None
    unified_gcs_object: str | None = None
    unified_gdrive_file_id: str | None = None
    unified_checked = False
    for target in plan.targets:
        if target.engine.id in seen_engines:
            continue
        seen_engines.append(target.engine.id)
        gcs_object_name: str | None = None
        gdrive_file_id: str | None = None
        if target.engine.id != "mock":
            if not unified_checked:
                unified_checked = True
                candidates = list(dict.fromkeys([
                    artifact_filename(target.engine, hardware.glibc_version),
                    artifact_filename(target.engine, ""),
                ]))
                if options.gcs_bucket:
                    if google_token is None:
                        google_token = get_access_token()
                    found_gcs = find_artifact_object(
                        google_token,
                        options.gcs_bucket,
                        candidates,
                        quota_project=quota_project,
                    )
                    if found_gcs:
                        unified_gcs_object = found_gcs["name"]
                        log(f"      [gcs] matched unified Blackwell image gs://{options.gcs_bucket}/{unified_gcs_object}")
                if unified_gcs_object is None and options.gdrive_cache:
                    if google_token is None:
                        google_token = get_access_token()
                    found = find_cached_file(
                        google_token,
                        candidates,
                        folder_name=options.gdrive_folder,
                        quota_project=quota_project,
                    )
                    if found:
                        unified_gdrive_file_id = found["id"]
                        log(f"      [gdrive] matched unified Blackwell image {found['name']} (id={unified_gdrive_file_id})")
                if unified_gcs_object is None and unified_gdrive_file_id is None:
                    uploaded_cache = _upload_matching_local_artifact(
                        transport,
                        artifact_dir=options.artifact_dir,
                        remote_root=options.remote_root,
                        engine_spec=target.engine,
                        glibc_version=hardware.glibc_version,
                        log=log,
                    )
            gcs_object_name = unified_gcs_object
            gdrive_file_id = unified_gdrive_file_id
        effective_cache = uploaded_cache or options.remote_cache_dir
        script = engine_install_script(
            target.engine,
            remote_root=options.remote_root,
            hardware=hardware,
            basalt_models=basalt_models,
            remote_cache_dir=effective_cache,
            artifact_url=options.artifact_url,
            gdrive_file_id=gdrive_file_id,
            gcs_bucket=options.gcs_bucket if gcs_object_name else None,
            gcs_object_name=gcs_object_name,
            no_build=options.no_build,
            save_artifacts=options.save_artifacts,
        )
        log(f"      engine: {target.engine.id}")
        exec_env: dict[str, str] = {}
        if gcs_object_name and google_token:
            exec_env["GCS_ACCESS_TOKEN"] = google_token
            if quota_project:
                exec_env["GCS_QUOTA_PROJECT"] = quota_project
        if gdrive_file_id and google_token:
            exec_env["GDRIVE_ACCESS_TOKEN"] = google_token
            if quota_project:
                exec_env["GDRIVE_QUOTA_PROJECT"] = quota_project
        transport.exec(script, env=exec_env or None, timeout=3600, stream=True)

    log("[5/6] preparing model weights and rendering llms configuration")
    model_env: dict[str, str] = {}
    if options.hf_token:
        model_env["HF_TOKEN"] = options.hf_token
    needs_gdrive_model = any(t.variant.gdrive_folder_id for t in plan.targets)
    if options.gcs_bucket or needs_gdrive_model:
        if google_token is None:
            google_token = get_access_token()
    if options.gcs_bucket and google_token:
        model_env["GCS_ACCESS_TOKEN"] = google_token
        if quota_project:
            model_env["GCS_QUOTA_PROJECT"] = quota_project
    if needs_gdrive_model and google_token:
        model_env["GDRIVE_ACCESS_TOKEN"] = google_token
        if quota_project:
            model_env["GDRIVE_QUOTA_PROJECT"] = quota_project
    for target in plan.targets:
        log(f"      model: {target.entry_name} ({target.variant.id} on {target.engine.id})")
        transport.exec(
            model_prepare_script(
                target,
                remote_root=options.remote_root,
                gcs_bucket=options.gcs_bucket,
                gcs_stream=options.gcs_stream,
            ),
            env=model_env or None,
            timeout=7200,
            stream=True,
        )
        if options.gcs_bucket and options.gcs_sync_after_pull and target.variant.repo and target.engine.id != "mock":
            log(f"      [gcs] syncing {target.entry_name} back to gs://{options.gcs_bucket}/{model_gcs_prefix(target.variant.repo)}")
            transport.exec(
                remote_gcs_push_script(
                    options.gcs_bucket,
                    f"{options.remote_root}/models/{target.entry_name}",
                    model_gcs_prefix(target.variant.repo),
                    python_bin=f"{options.remote_root}/.venv/bin/python",
                ),
                env=model_env or None,
                timeout=7200,
                stream=True,
            )

    config_root = f"{options.remote_root}/config/llms"
    transport.upload_bytes(
        (json.dumps(plan.settings_dict, indent=2) + "\n").encode("utf-8"),
        f"{config_root}/settings.json",
    )
    transport.upload_bytes(
        (json.dumps(plan.registry_dict, indent=2) + "\n").encode("utf-8"),
        f"{config_root}/registry.json",
    )
    transport.upload_bytes(plan.header_yaml.encode("utf-8"), f"{config_root}/config.header.yaml")
    for remote_path, content in render_engine_run_configs(plan).items():
        transport.upload_bytes(content.encode("utf-8"), remote_path)

    llms_bin = shlex.quote(f"{options.remote_root}/.venv/bin/llms")
    start_lines = [
        f"{llms_bin} --config-dir {shlex.quote(config_root)} render",
        f"rm -f {shlex.quote(f'{config_root}/process/llama-swap.json')}",
        f"{llms_bin} --config-dir {shlex.quote(config_root)} install-service",
        f"{llms_bin} --config-dir {shlex.quote(config_root)} restart",
        f"{llms_bin} --config-dir {shlex.quote(config_root)} status",
    ]
    if options.warm:
        first_model = shlex.quote(plan.targets[0].entry_name)
        start_lines.append(f"{llms_bin} --config-dir {shlex.quote(config_root)} use {first_model}")
    transport.exec("\n".join(start_lines), timeout=600)

    log(f"[6/6] establishing connectivity (mode={options.tunnel_mode})")
    tunnel_pid = None
    base_url = f"http://127.0.0.1:{options.local_port}/v1"
    api_key_file: Path | None = None
    public_url = None
    discovered_models: list[str] = []

    if options.tunnel_mode == "ssh":
        existing = load_session_state(local_config_dir, options.session)
        if existing and existing.get("tunnel_pid"):
            stop_local_tunnel(existing.get("tunnel_pid"))
        tunnel_log = local_config_dir / "colab" / "logs" / f"{options.session}-tunnel.log"
        proc = transport.open_ssh_tunnel(options.local_port, options.remote_port, log_path=tunnel_log)
        tunnel_pid = proc.pid
        discovered_models = wait_http_models(base_url, timeout=30.0)
    elif options.tunnel_mode in ("cloudflared", "ngrok", "tailscale"):
        proxy_bin = _detect_local_linux_binary(options.local_proxy_binary, "llama-swap-auth")
        remote_tunnel = start_remote_https_tunnel(
            transport,
            provider=options.tunnel_mode,
            remote_root=options.remote_root,
            remote_port=options.remote_port,
            config_dir=local_config_dir,
            session=options.session,
            local_proxy_binary=proxy_bin,
        )
        base_url = remote_tunnel.base_url
        public_url = remote_tunnel.public_url
        api_key_file = remote_tunnel.api_key_file
        discovered_models = [t.entry_name for t in plan.targets]
    elif options.tunnel_mode == "none":
        base_url = f"http://127.0.0.1:{options.remote_port}/v1"
    else:
        raise ManagerError(f"unknown tunnel mode: {options.tunnel_mode!r}")

    registered_endpoints_path = None
    if options.register_endpoint and options.tunnel_mode != "none":
        registered_endpoints_path = str(
            register_endpoint(
                local_config_dir,
                endpoint_name,
                base_url,
                display_name=f"{endpoint_name} ({hardware.gpu_name})",
                api_key_file=api_key_file,
            )
        )

    state = {
        "session": options.session,
        "transport": transport.kind,
        "endpoint_name": endpoint_name,
        "base_url": base_url,
        "public_url": public_url,
        "api_key_file": str(api_key_file) if api_key_file else None,
        "local_port": options.local_port,
        "remote_port": options.remote_port,
        "remote_root": options.remote_root,
        "tunnel_mode": options.tunnel_mode,
        "tunnel_pid": tunnel_pid,
        "models": [t.entry_name for t in plan.targets],
        "discovered_models": discovered_models,
        "targets": plan.to_dict()["targets"],
        "hardware": plan.to_dict()["hardware"],
        "endpoints_path": registered_endpoints_path,
        "updated_at": int(time.time()),
    }
    save_session_state(local_config_dir, options.session, state)
    return state


def teardown(
    session: str,
    transport: Transport | None = None,
    *,
    config_dir: Path | None = None,
    stop_remote: bool = True,
    log=print,
) -> dict:
    """Stop local tunnel, unregister endpoints.json entry, and stop remote Colab session."""
    local_config_dir = _default_local_config_dir(config_dir)
    state = load_session_state(local_config_dir, session) or {}
    if state.get("tunnel_pid"):
        log(f"[down] stopping local tunnel pid {state['tunnel_pid']}")
        stop_local_tunnel(state["tunnel_pid"])
    endpoint_name = state.get("endpoint_name") or f"colab-{session}"
    removed_endpoint = unregister_endpoint(local_config_dir, endpoint_name)
    key_file = state.get("api_key_file")
    if key_file:
        Path(key_file).unlink(missing_ok=True)
    if transport is not None and stop_remote:
        remote_root = state.get("remote_root") or DEFAULT_REMOTE_ROOT
        config_root = f"{remote_root}/config/llms"
        llms_bin = f"{remote_root}/.venv/bin/llms"
        try:
            transport.exec(
                f"if [[ -x {shlex.quote(llms_bin)} ]]; then {shlex.quote(llms_bin)} --config-dir {shlex.quote(config_root)} stop || true; fi",
                check=False,
                timeout=30,
            )
        except Exception:
            pass
        log(f"[down] stopping remote {transport.kind} instance ({session})")
        transport.stop_instance()
    delete_session_state(local_config_dir, session)
    return {"session": session, "removed_endpoint": removed_endpoint, "stopped_remote": bool(transport and stop_remote)}
