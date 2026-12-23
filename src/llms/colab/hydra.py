"""High-level two-command workflow for Perplexity Hydra-1-Flash on Colab G4.

  1. ``bin/hydra-up``   -- Provision, warm-load, and keep a hot-swappable Colab G4
                           Hydra server running (default: 8 peers x 512K Q8 KV).
  2. ``bin/hydra-chat`` -- Auto-attach an interactive (or one-shot ``--run``) multi-peer
                           ``hydra`` session against one or more local repositories with
                           kernel-enforced read-only isolation via bubblewrap (``bwrap``).

Default peer count & effort rationale (8 peers x 512K Q8 KV, effort=high):
  - Quality-first tradeoff: Perplexity's Hydra-1-Flash WANDR reward climbs monotonically
    with team size (K=1: 65.5%, K=4: 80.6%, K=16: 87.3% zero-shot) and higher reasoning
    effort (high/max) drives deeper decomposition and negative-claim verification.
  - For multi-repo audits, 8 peers gives 1 coordinator + dedicated repo specialists +
    independent boundary/contract cross-checkers.
  - 8x512K Q8 KV (4M total KV tokens, ~118 GiB base host RAM, split=144) fits cleanly on
    Colab G4 (96 GiB VRAM / 177 GiB RAM) with full Q8 KV fidelity and enough KV pool for
    8-16 peers without prefix eviction. Overridable via ``--peers`` or ``HYDRA_PEERS``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from ..errors import ManagerError
from ..manager import atomic_write
from ..services.process import _pid_alive, _terminate_pid
from .hydra_watchdog import HydraWatchdogThread, WatchdogConfig
from .planner import DEFAULT_KV_MODE, parse_ctx_tokens
from .tunnel import load_session_state, state_dir

DEFAULT_SESSION = "g4"
DEFAULT_MODEL = "hydra-1-flash"
DEFAULT_HYDRA_PEERS = 8
DEFAULT_HYDRA_CTX = "512k"
DEFAULT_HYDRA_EFFORT = "high"
DEFAULT_HYDRA_STEPS = 150
DEFAULT_HYDRA_DEADLINE = 21600
DEFAULT_STALL_SECONDS = 600
DEFAULT_LOCAL_PORT = 18081
DEFAULT_POOL_PROXY_PORT = 18089


def pool_state_path(config_dir: Path, session: str) -> Path:
    return state_dir(config_dir) / f"hydra-pool-{session}.json"


def load_pool_state(config_dir: Path, session: str) -> dict | None:
    path = pool_state_path(config_dir, session)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def save_pool_state(config_dir: Path, session: str, data: dict) -> Path:
    path = pool_state_path(config_dir, session)
    atomic_write(path, json.dumps(data, indent=2, sort_keys=True) + "\n")
    return path


def stop_pool_proxy(config_dir: Path, session: str) -> bool:
    pool = load_pool_state(config_dir, session)
    stopped = False
    if pool:
        pid = pool.get("proxy_pid")
        if isinstance(pid, int) and _pid_alive(pid):
            _terminate_pid(pid)
            stopped = True
        pool_state_path(config_dir, session).unlink(missing_ok=True)
    return stopped


def instance_session_names(base_session: str, instances: int) -> list[str]:
    if instances <= 1:
        return [base_session]
    return [base_session] + [f"{base_session}-{i}" for i in range(2, instances + 1)]


def start_pool_proxy(
    config_dir: Path,
    session: str,
    backends: list[dict],
    *,
    proxy_port: int = DEFAULT_POOL_PROXY_PORT,
) -> tuple[int, Path]:
    """Start a detached prefix-sticky proxy process and wait for /health."""
    stop_pool_proxy(config_dir, session)
    sdir = state_dir(config_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    cfg_path = sdir / f"hydra-pool-{session}-backends.json"
    log_path = sdir / f"hydra-pool-{session}-proxy.log"
    atomic_write(cfg_path, json.dumps({"backends": backends}, indent=2) + "\n")

    cmd = [
        sys.executable,
        "-m",
        "llms.colab.sticky_proxy",
        "--host",
        "127.0.0.1",
        "--port",
        str(proxy_port),
        "--config",
        str(cfg_path),
    ]
    env = dict(os.environ)
    src_dir = str(_repo_root() / "src")
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with log_path.open("wb") as log_fh:
        proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )

    deadline = time.monotonic() + 10.0
    health_url = f"http://127.0.0.1:{proxy_port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise ManagerError(f"sticky proxy exited prematurely (see {log_path})")
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    return proc.pid, log_path
        except OSError:
            time.sleep(0.1)
    _terminate_pid(proc.pid)
    raise ManagerError(f"sticky proxy did not become healthy on {health_url} (see {log_path})")


def _default_config_dir() -> Path:
    return Path(os.environ.get("LLMS_CONFIG_DIR") or "~/.config/llms").expanduser().absolute()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_colab_g4_bin() -> Path:
    return _repo_root() / "bin" / "colab-g4"


@dataclass(frozen=True)
class HydraEndpoint:
    session: str
    base_url: str
    model: str
    api_key: str
    provisioned_peers: int | None
    provisioned_ctx: int | None
    loaded: bool
    reachable: bool
    instances: int = 1
    backend_sessions: tuple[str, ...] = ()


def probe_endpoint_models(base_url: str, *, api_key: str = "", timeout: float = 5.0) -> tuple[bool, list[dict]]:
    """Query ``GET <base_url>/models`` and return ``(reachable, model_items)``."""
    url = base_url.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        items = payload.get("data") if isinstance(payload, dict) else []
        return True, [it for it in (items or []) if isinstance(it, dict)]
    except (OSError, ValueError, urllib.error.URLError):
        return False, []


def discover_hydra_endpoint(
    *,
    session: str = DEFAULT_SESSION,
    config_dir: Path | None = None,
    base_url_override: str | None = None,
    model: str = DEFAULT_MODEL,
    probe_fn=probe_endpoint_models,
) -> HydraEndpoint:
    """Auto-discover a running Hydra G4 pool or single instance from local Colab session state."""
    cfg_dir = config_dir or _default_config_dir()

    # Prefer an active multi-instance prefix-sticky pool when present and not overridden.
    pool = None if (base_url_override or os.environ.get("HYDRA_BASE_URL")) else load_pool_state(cfg_dir, session)
    if pool and isinstance(pool.get("base_url"), str):
        pid = pool.get("proxy_pid")
        proxy_alive = (not isinstance(pid, int)) or _pid_alive(pid)
        if proxy_alive:
            p_url = pool["base_url"].rstrip("/")
            reachable, items = probe_fn(p_url, api_key="")
            loaded = any(
                it.get("id") == model and isinstance(it.get("status"), dict) and it["status"].get("value") == "loaded"
                for it in items
            )
            sessions = tuple(str(s) for s in (pool.get("sessions") or ()))
            return HydraEndpoint(
                session=session,
                base_url=p_url,
                model=model,
                api_key="local",
                provisioned_peers=pool.get("peers") if isinstance(pool.get("peers"), int) else None,
                provisioned_ctx=pool.get("ctx") if isinstance(pool.get("ctx"), int) else None,
                loaded=loaded,
                reachable=reachable,
                instances=int(pool.get("instances") or max(1, len(sessions))),
                backend_sessions=sessions,
            )

    state = load_session_state(cfg_dir, session) or {}

    base_url = (
        base_url_override
        or os.environ.get("HYDRA_BASE_URL")
        or state.get("base_url")
        or f"http://127.0.0.1:{state.get('local_port') or DEFAULT_LOCAL_PORT}/v1"
    ).rstrip("/")

    api_key = "local"
    key_file = state.get("api_key_file")
    if key_file and Path(key_file).is_file():
        try:
            raw = Path(key_file).read_text(encoding="utf-8").strip()
            if raw:
                api_key = raw
        except OSError:
            pass

    provisioned_peers: int | None = None
    provisioned_ctx: int | None = None
    for t in state.get("targets") or ():
        if isinstance(t, dict) and t.get("entry_name") == model:
            if isinstance(t.get("parallel"), int):
                provisioned_peers = t["parallel"]
            if isinstance(t.get("ctx"), int):
                provisioned_ctx = t["ctx"]
            break

    reachable, items = probe_fn(base_url, api_key="" if api_key == "local" else api_key)
    loaded = False
    for it in items:
        if it.get("id") == model:
            status = it.get("status")
            if isinstance(status, dict) and status.get("value") == "loaded":
                loaded = True
            if provisioned_ctx is None and isinstance(it.get("context_length"), int):
                provisioned_ctx = it["context_length"]
            break

    return HydraEndpoint(
        session=session,
        base_url=base_url,
        model=model,
        api_key=api_key,
        provisioned_peers=provisioned_peers,
        provisioned_ctx=provisioned_ctx,
        loaded=loaded,
        reachable=reachable,
        instances=1,
        backend_sessions=(session,),
    )


def warm_load_hydra(base_url: str, *, model: str = DEFAULT_MODEL, api_key: str = "", timeout: float = 900.0) -> tuple[float, float]:
    """Send a minimal 1-turn request to warm-load Hydra into VRAM+RAM; return ``(elapsed_s, tps)``."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key and api_key != "local":
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 16,
        "temperature": 0.0,
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.monotonic() - t0
    tps = float((body.get("usage") or {}).get("completion_tokens_per_sec") or 0.0)
    return elapsed, tps


def resolve_repo_mounts(repo_paths: list[str]) -> list[tuple[str, Path]]:
    """Resolve repo paths to unique ``(mount_name, abs_path)`` pairs."""
    raw_paths = repo_paths or ["."]
    resolved: list[Path] = []
    seen_real: set[Path] = set()
    for raw in raw_paths:
        p = Path(raw).expanduser().resolve()
        if not p.exists():
            raise ManagerError(f"repository path does not exist: {raw}")
        if not p.is_dir():
            raise ManagerError(f"repository path must be a directory: {raw}")
        if p in seen_real:
            continue
        seen_real.add(p)
        resolved.append(p)

    # Disambiguate colliding basenames with parent--name.
    name_counts: dict[str, int] = {}
    for p in resolved:
        name_counts[p.name] = name_counts.get(p.name, 0) + 1

    mounts: list[tuple[str, Path]] = []
    used: set[str] = set()
    for p in resolved:
        base = p.name or "root"
        name = f"{p.parent.name}--{base}" if name_counts[base] > 1 and p.parent.name else base
        candidate = name
        idx = 2
        while candidate in used:
            candidate = f"{name}-{idx}"
            idx += 1
        used.add(candidate)
        mounts.append((candidate, p))
    return mounts


def build_default_system_prompt(
    repo_mounts: list[tuple[str, Path]],
    *,
    workspace_dir: Path,
    read_only: bool,
    extra_prompt_file: Path | None = None,
) -> str:
    """Build a crisp cross-repo architectural grounding system prompt."""
    lines = [
        "You are operating in a shared multi-repository investigation workspace.",
        f"Workspace root (writable scratch area): {workspace_dir}",
        f"Scratch notes directory: {workspace_dir / 'notes'}",
        "",
        "Mounted repositories:",
    ]
    for name, src in repo_mounts:
        mode = "READ-ONLY" if read_only else "READ-WRITE"
        lines.append(f"  - repos/{name}  ({mode}; source: {src})")
    lines.append("")
    if read_only:
        lines += [
            "Rules:",
            "- All repositories under repos/ are strictly READ-ONLY. Never modify, create, delete, or git-mutate files inside them.",
            "- Write intermediate notes, scripts, and synthesis artifacts only under notes/ or the workspace root.",
        ]
    else:
        lines += [
            "Rules:",
            "- Write scratch notes under notes/ to keep repository working trees clean unless explicitly asked to edit.",
        ]
    lines += [
        "- Ground every architectural claim, shared helper, schema, CLI flag, or cross-repo contract with exact `repos/<name>/<path>:<line>` citations verified via shell tools.",
        "- Coordinate across peers via the shared message board by sharding across repositories and boundaries, then cross-check findings before reporting.",
    ]
    if extra_prompt_file is not None:
        extra = extra_prompt_file.read_text(encoding="utf-8").strip()
        if extra:
            lines += ["", "Additional instructions:", extra]
    return "\n".join(lines) + "\n"


def prepare_session_workspace(
    repo_mounts: list[tuple[str, Path]],
    *,
    workspace_dir: Path | None = None,
    use_bwrap: bool = True,
    read_only: bool = True,
    extra_prompt_file: Path | None = None,
) -> tuple[Path, Path]:
    """Create a per-session workspace with ``repos/``, ``notes/``, and ``system-prompt.txt``."""
    if workspace_dir is None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        ws = Path(tempfile.mkdtemp(prefix=f"hydra-session-{stamp}-"))
    else:
        ws = workspace_dir.expanduser().resolve()
        ws.mkdir(parents=True, exist_ok=True)

    repos_root = ws / "repos"
    notes_root = ws / "notes"
    repos_root.mkdir(parents=True, exist_ok=True)
    notes_root.mkdir(parents=True, exist_ok=True)

    for name, src in repo_mounts:
        target = repos_root / name
        if use_bwrap:
            # bwrap needs empty mountpoint directories inside the workspace.
            if target.is_symlink():
                target.unlink()
            target.mkdir(parents=True, exist_ok=True)
        else:
            if target.is_symlink() or target.is_file():
                target.unlink()
            elif target.is_dir():
                shutil.rmtree(target)
            target.symlink_to(src)

    prompt_path = ws / "system-prompt.txt"
    prompt_text = build_default_system_prompt(
        repo_mounts,
        workspace_dir=ws,
        read_only=read_only,
        extra_prompt_file=extra_prompt_file,
    )
    prompt_path.write_text(prompt_text, encoding="utf-8")
    return ws, prompt_path


def build_bwrap_command(
    inner_cmd: list[str],
    *,
    workspace_dir: Path,
    repo_mounts: list[tuple[str, Path]],
    read_only: bool = True,
    bwrap_bin: str = "bwrap",
) -> list[str]:
    """Wrap ``inner_cmd`` in bubblewrap with kernel-enforced read-only binds for every repo."""
    cmd = [
        bwrap_bin,
        "--die-with-parent",
        "--dev-bind",
        "/",
        "/",
        "--bind",
        str(workspace_dir),
        str(workspace_dir),
    ]
    bind_flag = "--ro-bind" if read_only else "--bind"
    for name, src in repo_mounts:
        # Enforce read-only at BOTH the workspace mountpoint and the real host path
        # so peers cannot bypass isolation by referencing the absolute path directly.
        cmd += [bind_flag, str(src), str(src)]
        cmd += [bind_flag, str(src), str(workspace_dir / "repos" / name)]
    cmd += ["--chdir", str(workspace_dir), "--"]
    cmd += inner_cmd
    return cmd


def resolve_peer_count(
    cli_peers: int | None,
    *,
    env_peers: str | None,
    provisioned_peers: int | None,
) -> int:
    if cli_peers is not None:
        return cli_peers
    if env_peers and env_peers.strip():
        try:
            val = int(env_peers.strip())
            if val >= 1:
                return val
        except ValueError:
            pass
    if provisioned_peers is not None and provisioned_peers >= 1:
        return provisioned_peers
    return DEFAULT_HYDRA_PEERS


def cmd_up(argv: list[str] | None = None) -> int:
    """Provision, warm-load, and manage a hot-swappable Colab G4 Hydra instance or multi-G4 pool."""
    ap = argparse.ArgumentParser(
        prog="hydra-up",
        description=(
            "Provision and warm-load a hot-swappable Colab G4 instance (or multi-G4 pool with "
            "--instances N behind a prefix-sticky proxy) tailored for interactive multi-peer Hydra "
            "sessions (default: 8 peers x 512K Q8 KV)."
        ),
    )
    ap.add_argument(
        "--peers",
        "-p",
        type=int,
        default=None,
        help=f"Total concurrent peer slots to provision (default: HYDRA_PEERS or {DEFAULT_HYDRA_PEERS})",
    )
    ap.add_argument(
        "--instances",
        "-n",
        type=int,
        default=1,
        help="Number of Colab G4 instances to run in parallel (e.g. --instances 2 runs 2x G4 with 4 peers each behind a prefix-sticky proxy; default: 1)",
    )
    ap.add_argument("--ctx", default=DEFAULT_HYDRA_CTX, help=f"Context window per peer (default: {DEFAULT_HYDRA_CTX})")
    ap.add_argument("--kv-mode", default=DEFAULT_KV_MODE, help=f"KV cache quantization (default: {DEFAULT_KV_MODE})")
    ap.add_argument("-s", "--session", default=DEFAULT_SESSION, help=f"Base Colab session name (default: {DEFAULT_SESSION})")
    ap.add_argument("--local-port", type=int, default=DEFAULT_LOCAL_PORT, help=f"Starting local tunnel port (default: {DEFAULT_LOCAL_PORT})")
    ap.add_argument("--proxy-port", type=int, default=DEFAULT_POOL_PROXY_PORT, help=f"Local prefix-sticky proxy port when --instances > 1 (default: {DEFAULT_POOL_PROXY_PORT})")
    ap.add_argument("--no-warm", action="store_true", help="Skip initial warm-load request (lazy-load on first chat)")
    ap.add_argument("--plan", action="store_true", help="Print the G4 resource plan and exit without provisioning")
    ap.add_argument("--status", action="store_true", help="Show live Hydra G4 endpoint/pool status and exit")
    ap.add_argument("--down", action="store_true", help="Shut down all Colab G4 instance(s) and stop pool proxy")
    args = ap.parse_args(argv)

    colab_g4 = str(_default_colab_g4_bin())
    cfg_dir = _default_config_dir()
    peers = resolve_peer_count(args.peers, env_peers=os.environ.get("HYDRA_PEERS"), provisioned_peers=None)
    if peers < 1:
        raise ManagerError("--peers must be >= 1")
    if args.instances < 1:
        raise ManagerError("--instances must be >= 1")

    if args.down:
        pool = load_pool_state(cfg_dir, args.session)
        sessions_to_stop = (
            [str(s) for s in (pool.get("sessions") or ())]
            if pool and pool.get("sessions")
            else instance_session_names(args.session, args.instances)
        )
        if stop_pool_proxy(cfg_dir, args.session):
            print(f"[hydra-up] stopped prefix-sticky pool proxy for {args.session}", flush=True)
        rcs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(sessions_to_stop)) as ex:
            rcs = list(ex.map(lambda s: subprocess.call([colab_g4, "down", "-s", s]), sessions_to_stop))
        return 0 if all(rc == 0 for rc in rcs) else 1

    if args.status:
        ep = discover_hydra_endpoint(session=args.session, config_dir=cfg_dir)
        state_str = "loaded (warm)" if ep.loaded else ("reachable (unloaded)" if ep.reachable else "offline")
        print(f"Session:   {ep.session}" + (f" (pool: {ep.instances}x G4)" if ep.instances > 1 else ""))
        print(f"Endpoint:  {ep.base_url}")
        print(f"Model:     {ep.model}")
        print(f"Status:    {state_str}")
        if ep.provisioned_peers:
            print(f"Peers:     {ep.provisioned_peers} concurrent slots")
        if ep.provisioned_ctx:
            print(f"Context:   {ep.provisioned_ctx // 1024}K tokens/peer")
        if ep.instances > 1:
            pool = load_pool_state(cfg_dir, args.session) or {}
            for b in pool.get("backends") or ():
                b_ok, b_items = probe_endpoint_models(b["base_url"], api_key=b.get("api_key", ""))
                b_loaded = any(
                    it.get("id") == ep.model and isinstance(it.get("status"), dict) and it["status"].get("value") == "loaded"
                    for it in b_items
                )
                b_st = "loaded (warm)" if b_loaded else ("online" if b_ok else "offline")
                print(f"  backend {b['name']}: {b['base_url']} ({b.get('slots')} slots, {b_st})")
        return 0 if ep.reachable else 1

    peers_per_instance = max(1, math.ceil(peers / args.instances))

    if args.plan:
        if args.instances > 1:
            print(
                f"Hydra Pool Plan: {args.instances}x Colab G4 instances x {peers_per_instance} peers/instance "
                f"= {args.instances * peers_per_instance} total slots ({args.ctx} {args.kv_mode}) behind prefix-sticky proxy "
                f"http://127.0.0.1:{args.proxy_port}/v1\n"
            )
        return subprocess.call([
            colab_g4,
            "plan",
            "hydra",
            "--ctx",
            args.ctx,
            "--parallel",
            str(peers_per_instance),
            "--kv-mode",
            args.kv_mode,
            "--show-engine-config",
        ])

    # Single-instance fast path: clear any stale multi-instance pool state first.
    if args.instances == 1:
        stop_pool_proxy(cfg_dir, args.session)
        up_cmd = [
            colab_g4,
            "up",
            "hydra",
            "-s",
            args.session,
            "--ctx",
            args.ctx,
            "--parallel",
            str(peers),
            "--kv-mode",
            args.kv_mode,
            "--local-port",
            str(args.local_port),
            "--stream",
            "--gdrive-cache",
        ]
        rc = subprocess.call(up_cmd)
        if rc != 0:
            return rc

        ep = discover_hydra_endpoint(session=args.session, config_dir=cfg_dir)
        if not args.no_warm and ep.reachable and not ep.loaded:
            print(f"[hydra-up] warm-loading {ep.model} via Google Drive FUSE ({peers}x{args.ctx} {args.kv_mode})...", flush=True)
            elapsed, tps = warm_load_hydra(ep.base_url, model=ep.model, api_key=ep.api_key)
            print(f"[hydra-up] warm and ready in {elapsed:.1f}s (first reply: {tps:.1f} t/s)", flush=True)
        elif ep.loaded:
            print(f"[hydra-up] {ep.model} is already warm and loaded at {ep.base_url}", flush=True)

        print("\nAttach an interactive session anytime (hot-swappable across repos):")
        print("  bin/hydra-chat <repo1> [repo2 ...]")
        return 0

    # Multi-instance pool path (e.g. 2x G4 each with 4x512K Q8 behind a prefix-sticky proxy).
    sessions = instance_session_names(args.session, args.instances)
    ports = [args.local_port + i for i in range(args.instances)]
    print(
        f"[hydra-up] provisioning {args.instances}x Colab G4 instances in parallel: "
        f"{list(zip(sessions, ports))} ({peers_per_instance}x{args.ctx} {args.kv_mode} each)",
        flush=True,
    )

    def _provision_one(item: tuple[str, int]) -> tuple[str, int]:
        sname, lport = item
        cmd = [
            colab_g4,
            "up",
            "hydra",
            "-s",
            sname,
            "--ctx",
            args.ctx,
            "--parallel",
            str(peers_per_instance),
            "--kv-mode",
            args.kv_mode,
            "--local-port",
            str(lport),
            "--stream",
            "--gdrive-cache",
        ]
        return sname, subprocess.call(cmd)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.instances) as ex:
        results = list(ex.map(_provision_one, zip(sessions, ports)))

    failed = [(s, rc) for s, rc in results if rc != 0]
    if failed:
        print(f"error: failed to provision all {args.instances} G4 instances: {failed}", file=sys.stderr)
        print(
            "hint:  Colab may not have capacity/quota for multiple simultaneous G4 runtimes; "
            "run `bin/hydra-up --down` to clean up or fall back to single-G4 `bin/hydra-up`.",
            file=sys.stderr,
        )
        return 1

    backends = []
    for sname, lport in zip(sessions, ports):
        st = load_session_state(cfg_dir, sname) or {}
        b_url = str(st.get("base_url") or f"http://127.0.0.1:{lport}/v1").rstrip("/")
        api_key = ""
        kf = st.get("api_key_file")
        if kf and Path(kf).is_file():
            api_key = Path(kf).read_text(encoding="utf-8").strip()
        backends.append({"name": sname, "base_url": b_url, "api_key": api_key, "slots": peers_per_instance})

    if not args.no_warm:
        print(f"[hydra-up] warm-loading all {args.instances} G4 instances in parallel...", flush=True)

        def _warm_one(b: dict) -> tuple[str, float, float]:
            elapsed, tps = warm_load_hydra(b["base_url"], model=DEFAULT_MODEL, api_key=b["api_key"])
            return b["name"], elapsed, tps

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.instances) as ex:
            warm_res = list(ex.map(_warm_one, backends))
        for name, elapsed, tps in warm_res:
            print(f"[hydra-up]   {name}: warm in {elapsed:.1f}s (first reply: {tps:.1f} t/s)", flush=True)

    proxy_pid, log_path = start_pool_proxy(cfg_dir, args.session, backends, proxy_port=args.proxy_port)
    pool_url = f"http://127.0.0.1:{args.proxy_port}/v1"
    save_pool_state(
        cfg_dir,
        args.session,
        {
            "session": args.session,
            "base_url": pool_url,
            "proxy_pid": proxy_pid,
            "proxy_port": args.proxy_port,
            "proxy_log": str(log_path),
            "instances": args.instances,
            "sessions": sessions,
            "peers": args.instances * peers_per_instance,
            "peers_per_instance": peers_per_instance,
            "ctx": parse_ctx_tokens(args.ctx),
            "kv_mode": args.kv_mode,
            "backends": backends,
            "updated_at": int(time.time()),
        },
    )
    print(
        f"\n[hydra-up] pool ready: {pool_url} ({args.instances}x G4 x {peers_per_instance} peers = "
        f"{args.instances * peers_per_instance} total slots, prefix-sticky KV routing)"
    )
    print("Attach an interactive session anytime (auto-attaches to the pool):")
    print("  bin/hydra-chat <repo1> [repo2 ...]")
    return 0


def cmd_chat(argv: list[str] | None = None) -> int:
    """Auto-attach an interactive (or one-shot) multi-peer Hydra session against one or more repos."""
    ap = argparse.ArgumentParser(
        prog="hydra-chat",
        description=(
            "Auto-attach an interactive multi-peer Hydra session (or one-shot --run) to the "
            "running Colab G4 instance with read-only multi-repo isolation."
        ),
    )
    ap.add_argument(
        "repos",
        nargs="*",
        help="Repository directories to inspect (default: current working directory)",
    )
    ap.add_argument("--peers", "-p", type=int, default=None, help=f"Peer count (default: HYDRA_PEERS or live G4 slots, else {DEFAULT_HYDRA_PEERS})")
    ap.add_argument("--effort", "-e", default=DEFAULT_HYDRA_EFFORT, choices=["none", "minimal", "low", "medium", "high", "xhigh", "max"], help=f"Reasoning effort (default: {DEFAULT_HYDRA_EFFORT})")
    ap.add_argument("--run", dest="task", default=None, help="Run a one-shot task via `hydra run` instead of interactive `hydra chat`")
    ap.add_argument("--plain", action="store_true", help="Disable live split-pane TUI (useful with --run or piping)")
    ap.add_argument("--search", action="store_true", help="Enable web retrieval (requires PERPLEXITY_API_KEY)")
    ap.add_argument("--steps", type=int, default=DEFAULT_HYDRA_STEPS, help=f"Max model calls per peer (default: {DEFAULT_HYDRA_STEPS})")
    ap.add_argument("--deadline", type=int, default=DEFAULT_HYDRA_DEADLINE, help=f"Outer wall-clock safety ceiling in seconds (default: {DEFAULT_HYDRA_DEADLINE}; progress/loop watchdog handles real stalls)")
    ap.add_argument("--stall-seconds", type=int, default=DEFAULT_STALL_SECONDS, help=f"Watchdog: seconds of zero progress across all peers during an active turn before alerting/aborting (default: {DEFAULT_STALL_SECONDS})")
    ap.add_argument("--watchdog-action", choices=["abort", "warn"], default="abort", help="Watchdog action on confirmed stall or runaway loop (default: abort)")
    ap.add_argument("--no-watchdog", action="store_true", help="Disable the progress and runaway-loop watchdog")
    ap.add_argument("--system-prompt-file", type=Path, default=None, help="Optional extra instructions appended to the cross-repo prompt")
    ap.add_argument("--log-dir", type=Path, default=None, help="Directory to persist hydra transcripts, events, and usage")
    ap.add_argument("--workspace", type=Path, default=None, help="Use a specific workspace directory instead of a temp dir (implies --keep-workspace)")
    ap.add_argument("--keep-workspace", action="store_true", help="Keep the temporary session workspace after exit")
    ap.add_argument("--rw", action="store_true", help="Mount repositories read-write instead of read-only")
    ap.add_argument("--no-bwrap", action="store_true", help="Disable bubblewrap kernel isolation and use workspace symlinks instead")
    ap.add_argument("-s", "--session", default=DEFAULT_SESSION, help=f"Colab session to attach to (default: {DEFAULT_SESSION})")
    ap.add_argument("--base-url", default=None, help="Override OpenAI-compatible API root (auto-discovered by default)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Served model ID (default: {DEFAULT_MODEL})")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved command and workspace layout without launching hydra")
    args = ap.parse_args(argv)

    hydra_bin = shutil.which("hydra")
    if not hydra_bin:
        raise ManagerError("`hydra` binary not found on PATH")

    ep = discover_hydra_endpoint(session=args.session, base_url_override=args.base_url, model=args.model)
    if not ep.reachable and not args.dry_run:
        print(f"error: no reachable Hydra server at {ep.base_url} (session={ep.session})", file=sys.stderr)
        print(f"hint:  stand one up first with: bin/hydra-up -s {ep.session}", file=sys.stderr)
        return 1

    peers = resolve_peer_count(
        args.peers,
        env_peers=os.environ.get("HYDRA_PEERS"),
        provisioned_peers=ep.provisioned_peers,
    )
    if ep.provisioned_peers and peers > ep.provisioned_peers:
        print(
            f"warning: requesting --peers {peers} against a {ep.provisioned_peers}-slot G4 server "
            f"(extra peers will queue; re-run `bin/hydra-up --peers {peers}` for full concurrency)",
            file=sys.stderr,
        )

    ctx_window = ep.provisioned_ctx or parse_ctx_tokens(DEFAULT_HYDRA_CTX)
    repo_mounts = resolve_repo_mounts(args.repos)
    read_only = not args.rw
    bwrap_bin = None if args.no_bwrap else shutil.which("bwrap")
    use_bwrap = bool(bwrap_bin)
    if read_only and not use_bwrap and not args.no_bwrap:
        print("warning: `bwrap` not found on PATH; falling back to symlinks + prompt-enforced read-only", file=sys.stderr)

    keep_ws = args.keep_workspace or (args.workspace is not None)
    ws, prompt_path = prepare_session_workspace(
        repo_mounts,
        workspace_dir=args.workspace,
        use_bwrap=use_bwrap,
        read_only=read_only,
        extra_prompt_file=args.system_prompt_file,
    )

    subcmd = "run" if args.task is not None else "chat"
    hydra_cmd = [
        hydra_bin,
        subcmd,
        "--provider",
        "custom",
        "--base-url",
        ep.base_url,
        "--model",
        ep.model,
        "--peers",
        str(peers),
        "--effort",
        args.effort,
        "--steps",
        str(args.steps),
        "--context-window",
        str(ctx_window),
        "--deadline",
        str(args.deadline),
        "--cwd",
        str(ws),
        "--system-prompt-file",
        str(prompt_path),
        "--allow-shell",
    ]
    if args.search:
        hydra_cmd.append("--search")
    else:
        hydra_cmd.append("--no-search")
    if args.plain:
        hydra_cmd.append("--plain")
    effective_log_dir: Path | None = None
    if args.log_dir is not None:
        effective_log_dir = args.log_dir.expanduser().resolve()
    elif not args.no_watchdog:
        effective_log_dir = ws / "logs"
    if effective_log_dir is not None:
        effective_log_dir.mkdir(parents=True, exist_ok=True)
        hydra_cmd += ["--log-dir", str(effective_log_dir)]
    if args.task is not None:
        hydra_cmd.append(args.task)

    final_cmd = (
        build_bwrap_command(
            hydra_cmd,
            workspace_dir=ws,
            repo_mounts=repo_mounts,
            read_only=read_only,
            bwrap_bin=bwrap_bin,
        )
        if use_bwrap
        else hydra_cmd
    )

    iso_label = ("bwrap kernel RO" if read_only else "bwrap RW") if use_bwrap else ("symlink RO-prompt" if read_only else "symlink RW")
    status_label = "warm" if ep.loaded else ("online (lazy load)" if ep.reachable else "dry-run")
    pool_label = f", {ep.instances}x G4 sticky pool" if ep.instances > 1 else ""
    wd_label = "off" if args.no_watchdog else f"{args.watchdog_action} (stall={args.stall_seconds}s + loop detect)"
    print(
        f"[hydra-chat] attached -> {ep.base_url} ({ep.model}, {status_label}{pool_label}) | "
        f"peers={peers}, ctx={ctx_window // 1024}K, effort={args.effort}, isolation={iso_label}, watchdog={wd_label}",
        file=sys.stderr,
    )
    for name, src in repo_mounts:
        print(f"  repo: repos/{name} -> {src}", file=sys.stderr)

    if args.dry_run:
        print(" ".join(final_cmd))
        if not keep_ws:
            shutil.rmtree(ws, ignore_errors=True)
        return 0

    env = dict(os.environ)
    env["OPENAI_API_KEY"] = ep.api_key
    watchdog: HydraWatchdogThread | None = None
    try:
        if args.no_watchdog or effective_log_dir is None:
            return subprocess.call(final_cmd, env=env)
        proc = subprocess.Popen(final_cmd, env=env)
        wd_cfg = WatchdogConfig(
            stall_seconds=float(args.stall_seconds),
            action=args.watchdog_action,
        )
        watchdog = HydraWatchdogThread(proc, effective_log_dir, wd_cfg)
        watchdog.start()
        try:
            rc = proc.wait()
        except KeyboardInterrupt:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=5)
            rc = 130
        finally:
            watchdog.stop()
        if watchdog.triggered_alert is not None:
            a = watchdog.triggered_alert
            print(
                f"\n[hydra-watchdog] aborted wedged turn ({a.kind}): {a.reason}\n"
                f"  details: {effective_log_dir / 'watchdog-status.json'}",
                file=sys.stderr,
            )
            return 124
        return rc
    finally:
        if keep_ws:
            print(f"[hydra-chat] workspace kept at {ws}", file=sys.stderr)
        else:
            shutil.rmtree(ws, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "up":
        return cmd_up(args[1:])
    if args and args[0] in ("chat", "interactive", "run"):
        return cmd_chat(args[1:])
    return cmd_chat(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ManagerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
