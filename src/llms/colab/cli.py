"""CLI subcommands for `llms colab` (and `bin/colab-g4`)."""

import argparse
import json
import os
from pathlib import Path
import shlex
import sys

from ..errors import ManagerError
from .catalog import DEFAULT_G4_HARDWARE, HardwareSpec, load_catalog
from .gcs import (
    DEFAULT_GCS_BUCKET,
    DEFAULT_GCS_LOCATION,
    artifact_gcs_object,
    ensure_bucket,
    list_objects,
    model_gcs_prefix,
    remote_gcs_pull_script,
    remote_gcs_push_script,
    sync_hf_repo_to_gcs,
    upload_file_resumable as gcs_upload_file_resumable,
)
from .gce_sync import (
    DEFAULT_GCE_DISK_GIB,
    DEFAULT_GCE_DISK_TYPE,
    DEFAULT_GCE_MACHINE_TYPE,
    DEFAULT_GCE_ZONES,
    RepoSyncSpec,
    sync_repos_via_gce,
)
from .gdrive import DEFAULT_CACHE_FOLDER, get_access_token, list_cached_files, upload_file_resumable
from .planner import (
    DEFAULT_KV_MODE,
    DEFAULT_LOCAL_PORT,
    DEFAULT_PARALLEL,
    DEFAULT_REMOTE_PORT,
    DEFAULT_REMOTE_ROOT,
    Selection,
    parse_ctx_tokens,
    parse_target_spec,
    plan_provision,
    render_engine_run_configs,
)
from .provisioner import ProvisionOptions, provision, teardown
from .transport import ColabTransport, SshTransport
from .tunnel import list_sessions, load_session_state


def add_colab_subparser(subparsers) -> argparse.ArgumentParser:
    colab = subparsers.add_parser(
        "colab",
        help="provision and connect to Colab G4 (or SSH/container) inference hosts",
    )
    sub = colab.add_subparsers(dest="colab_command")

    cat = sub.add_parser("catalog", help="list supported engines, target models, and quant variants")
    cat.add_argument("--profiles", help="path to JSON profile overlay extending the built-in catalog")
    cat.add_argument("--json", action="store_true", help="emit raw JSON")

    plan = sub.add_parser("plan", help="offline dry-run: check fit and render llms/llama-swap config")
    _add_target_args(plan)
    plan.add_argument("--vram-gib", type=float, default=DEFAULT_G4_HARDWARE.vram_gib)
    plan.add_argument("--ram-gib", type=float, default=DEFAULT_G4_HARDWARE.ram_gib)
    plan.add_argument("--disk-gib", type=float, default=DEFAULT_G4_HARDWARE.disk_free_gib)
    plan.add_argument("--glibc", default="", help="simulate target host glibc version (e.g. 2.35 or 2.39)")
    plan.add_argument("--cuda", default="13.0", help="simulate target host CUDA version")
    plan.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    plan.add_argument("--remote-port", type=int, default=DEFAULT_REMOTE_PORT)
    plan.add_argument("--show-yaml", action="store_true", help="print rendered llama-swap YAML")
    plan.add_argument("--show-engine-config", action="store_true", help="print rendered engine config (e.g. TabbyAPI YAML)")
    plan.add_argument("--json", action="store_true", help="emit full JSON plan")

    up = sub.add_parser("up", help="provision Colab G4 (or SSH target), install engines/models, and connect")
    _add_target_args(up)
    up.add_argument("-s", "--session", default="g4", help="Colab/session logical name (default: g4)")
    up.add_argument("--gpu", default="G4", help="Colab GPU type (default: G4)")
    up.add_argument("--ssh-target", help="use direct SSH user@host[:port] instead of Colab (for local container dev)")
    up.add_argument("-i", "--identity", help="SSH private key path")
    up.add_argument("--no-reuse", action="store_true", help="create a fresh Colab session instead of reusing")
    up.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    up.add_argument("--remote-port", type=int, default=DEFAULT_REMOTE_PORT)
    up.add_argument("--local-port", type=int, default=DEFAULT_LOCAL_PORT)
    up.add_argument("--endpoint-name", help="provider name in endpoints.json (default: colab-<session>)")
    up.add_argument("--tunnel", choices=("ssh", "cloudflared", "ngrok", "tailscale", "none"), default="ssh")
    up.add_argument("--no-register-endpoint", action="store_true", help="do not modify endpoints.json")
    up.add_argument("--artifact-dir", help="local directory of prebuilt engine tarballs to upload on match")
    up.add_argument("--remote-cache-dir", help="remote cache directory (e.g. /content/drive/MyDrive/colab-llms-cache)")
    up.add_argument("--artifact-url", help="base HTTP(S) URL for prebuilt engine tarballs")
    up.add_argument("--gdrive-cache", action="store_true", help="stream prebuilt artifacts from Google Drive using colab-cli OAuth2 token")
    up.add_argument("--gdrive-folder", default=DEFAULT_CACHE_FOLDER, help="Google Drive cache folder name")
    up.add_argument("--gdrive-quota-project", default=os.environ.get("LLMS_GDRIVE_QUOTA_PROJECT"), help="GCP quota project ID with Drive API enabled (X-Goog-User-Project)")
    up.add_argument("--gcs-bucket", default=os.environ.get("LLMS_GCS_BUCKET"), help="optional GCS bucket for cached artifacts/models (or set LLMS_GCS_BUCKET)")
    up.add_argument("--stream", "--gcs-stream", dest="gcs_stream", action="store_true", help="stream EXL3 weights directly from HF (or --gcs-bucket) into VRAM/RAM via zero-disk rolling /dev/shm FUSE mount")
    up.add_argument("--quota-project", default=os.environ.get("LLMS_GCP_QUOTA_PROJECT") or os.environ.get("LLMS_GDRIVE_QUOTA_PROJECT"), help="GCP quota project ID for Colab Public API and GCS (X-Goog-User-Project)")
    up.add_argument("--gcs-sync-after-pull", action="store_true", help="push HF-pulled model weights from the VM into --gcs-bucket")
    up.add_argument("--no-build", action="store_true", help="fail instead of falling back to on-VM compilation")
    up.add_argument("--save-artifacts", action="store_true", help="save freshly built engines back to --remote-cache-dir")
    up.add_argument("--force", action="store_true", help="proceed even if fit checks report disk/VRAM shortfall")
    up.add_argument("--warm", action="store_true", help="pre-warm the first model after starting llama-swap")
    up.add_argument("--json", action="store_true", help="print resulting session state as JSON")

    st = sub.add_parser("status", help="list provisioned Colab/SSH sessions and tunnel health")
    st.add_argument("-s", "--session", help="filter to one session")
    st.add_argument("--json", action="store_true")

    logs = sub.add_parser("logs", help="fetch recent llama-swap logs from the remote instance")
    logs.add_argument("-s", "--session", default="g4")
    logs.add_argument("-n", "--lines", type=int, default=120)
    logs.add_argument("--ssh-target", help="direct SSH user@host[:port] override")
    logs.add_argument("-i", "--identity", help="SSH private key path")

    down = sub.add_parser("down", help="close tunnel, unregister endpoint, and stop Colab session")
    down.add_argument("-s", "--session", default="g4")
    down.add_argument("--keep-remote", action="store_true", help="only close local tunnel and endpoint; keep VM running")
    down.add_argument("--ssh-target", help="direct SSH user@host[:port] override")
    down.add_argument("-i", "--identity", help="SSH private key path")
    down.add_argument("--json", action="store_true")

    cp = sub.add_parser("cache-push", help="upload a local engine artifact tarball to Google Drive cache")
    cp.add_argument("path", help="local artifact tarball path")
    cp.add_argument("--folder", default=DEFAULT_CACHE_FOLDER)
    cp.add_argument("--quota-project", default=os.environ.get("LLMS_GDRIVE_QUOTA_PROJECT"))
    cp.add_argument("--overwrite", action="store_true")
    cp.add_argument("--json", action="store_true")

    cl = sub.add_parser("cache-list", help="list cached engine artifacts in Google Drive")
    cl.add_argument("--folder", default=DEFAULT_CACHE_FOLDER)
    cl.add_argument("--quota-project", default=os.environ.get("LLMS_GDRIVE_QUOTA_PROJECT"))
    cl.add_argument("--json", action="store_true")

    gi = sub.add_parser("gcs-init", help="ensure a US GCS cache bucket exists")
    gi.add_argument("--bucket", default=os.environ.get("LLMS_GCS_BUCKET") or DEFAULT_GCS_BUCKET)
    gi.add_argument("--location", default=DEFAULT_GCS_LOCATION)
    gi.add_argument("--quota-project", default=os.environ.get("LLMS_GCP_QUOTA_PROJECT") or os.environ.get("LLMS_GDRIVE_QUOTA_PROJECT"))
    gi.add_argument("--json", action="store_true")

    gl = sub.add_parser("gcs-list", help="list cached models and engine artifacts in GCS")
    gl.add_argument("--bucket", default=os.environ.get("LLMS_GCS_BUCKET") or DEFAULT_GCS_BUCKET)
    gl.add_argument("--prefix", default="")
    gl.add_argument("--quota-project", default=os.environ.get("LLMS_GCP_QUOTA_PROJECT") or os.environ.get("LLMS_GDRIVE_QUOTA_PROJECT"))
    gl.add_argument("--json", action="store_true")

    gp = sub.add_parser("gcs-push", help="upload a local engine artifact tarball or file to GCS")
    gp.add_argument("path", help="local file path")
    gp.add_argument("--object", help="destination GCS object name (default: artifacts/<basename>)")
    gp.add_argument("--bucket", default=os.environ.get("LLMS_GCS_BUCKET") or DEFAULT_GCS_BUCKET)
    gp.add_argument("--quota-project", default=os.environ.get("LLMS_GCP_QUOTA_PROJECT") or os.environ.get("LLMS_GDRIVE_QUOTA_PROJECT"))
    gp.add_argument("--overwrite", action="store_true")
    gp.add_argument("--json", action="store_true")

    gs = sub.add_parser("gcs-sync", help="sync Hugging Face model repo(s) into GCS (local streaming or fast GCE worker)")
    gs.add_argument("targets", nargs="+", metavar="MODEL_OR_REPO", help="catalog model id (e.g. nemochonk-flash) or HF org/repo")
    gs.add_argument("--via", choices=("gce", "local"), default="gce", help="transfer runner: disposable GCE worker (default, multi-Gbps) or local streaming")
    gs.add_argument("--profiles", help="path to JSON profile overlay")
    gs.add_argument("--revision", default="main")
    gs.add_argument("--bucket", default=os.environ.get("LLMS_GCS_BUCKET") or DEFAULT_GCS_BUCKET)
    gs.add_argument("--quota-project", default=os.environ.get("LLMS_GCP_QUOTA_PROJECT") or os.environ.get("LLMS_GDRIVE_QUOTA_PROJECT"))
    gs.add_argument("--workers", type=int, default=4, help="parallel file workers (local mode)")
    gs.add_argument("--machine-type", default=DEFAULT_GCE_MACHINE_TYPE, help=f"GCE worker machine type (default: {DEFAULT_GCE_MACHINE_TYPE})")
    gs.add_argument("--zone", action="append", help="GCE zone(s) to try in order")
    gs.add_argument("--disk-gib", type=int, default=DEFAULT_GCE_DISK_GIB, help=f"GCE boot disk size in GiB (default: {DEFAULT_GCE_DISK_GIB})")
    gs.add_argument("--disk-type", default=DEFAULT_GCE_DISK_TYPE, help=f"GCE boot disk type (default: {DEFAULT_GCE_DISK_TYPE})")
    gs.add_argument("--local-ssd", action="store_true", help="attach a 375 GiB NVMe Local SSD to the GCE worker")
    gs.add_argument("--no-spot", action="store_true", help="skip Spot provisioning and use STANDARD on-demand GCE VM")
    gs.add_argument("--download-workers", type=int, default=3, help="concurrent hf_xet downloads on GCE worker")
    gs.add_argument("--upload-workers", type=int, default=4, help="concurrent gcloud storage uploads on GCE worker")
    gs.add_argument("--max-staged-files", type=int, default=6, help="max files staged in RAM/disk simultaneously on GCE worker")
    gs.add_argument("--keep-vm", action="store_true", help="leave GCE worker running after sync (for debugging)")
    gs.add_argument("--json", action="store_true")

    gpv = sub.add_parser("gcs-pull-vm", help="pull a cached GCS model into a running Colab/SSH VM in parallel")
    gpv.add_argument("target", metavar="MODEL_OR_REPO", help="catalog model id or HF org/repo")
    gpv.add_argument("-s", "--session", default="g4")
    gpv.add_argument("--dest", help="remote destination directory (default: /content/colab-llms/models/<name>)")
    gpv.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    gpv.add_argument("--profiles", help="path to JSON profile overlay")
    gpv.add_argument("--bucket", default=os.environ.get("LLMS_GCS_BUCKET") or DEFAULT_GCS_BUCKET)
    gpv.add_argument("--quota-project", default=os.environ.get("LLMS_GCP_QUOTA_PROJECT") or os.environ.get("LLMS_GDRIVE_QUOTA_PROJECT"))
    gpv.add_argument("--workers", type=int, default=8)
    gpv.add_argument("--ssh-target", help="direct SSH user@host[:port] override")
    gpv.add_argument("-i", "--identity", help="SSH private key path")

    gpush = sub.add_parser("gcs-push-vm", help="push a model directory from a running Colab/SSH VM into GCS in parallel")
    gpush.add_argument("remote_dir", help="remote directory on the VM to upload")
    gpush.add_argument("target", metavar="MODEL_OR_REPO", help="catalog model id or HF org/repo (determines GCS prefix)")
    gpush.add_argument("-s", "--session", default="g4")
    gpush.add_argument("--profiles", help="path to JSON profile overlay")
    gpush.add_argument("--bucket", default=os.environ.get("LLMS_GCS_BUCKET") or DEFAULT_GCS_BUCKET)
    gpush.add_argument("--quota-project", default=os.environ.get("LLMS_GCP_QUOTA_PROJECT") or os.environ.get("LLMS_GDRIVE_QUOTA_PROJECT"))
    gpush.add_argument("--workers", type=int, default=8)
    gpush.add_argument("--ssh-target", help="direct SSH user@host[:port] override")
    gpush.add_argument("-i", "--identity", help="SSH private key path")

    return colab


def _add_target_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "targets",
        nargs="+",
        metavar="MODEL[@ENGINE][=QUANT]",
        help="target model(s), e.g. glm-5.3-flash@basalt=gguf:ud-iq1-s or nemochonk@exl3",
    )
    ap.add_argument("--profiles", help="path to JSON profile overlay extending the built-in catalog")
    ap.add_argument("--engine", help="default inference engine when omitted in target spec")
    ap.add_argument("--quant", help="override quant id for single-target invocations")
    ap.add_argument("--repo", help="override Hugging Face repo for single-target invocations")
    ap.add_argument("--file", help="override specific file in HF repo for single-target invocations")
    ap.add_argument("--revision", help="override HF revision for single-target invocations")
    ap.add_argument("--ctx", help="per-session context length (e.g. 1m, 768k, 1048576)")
    ap.add_argument("--parallel", type=int, help=f"simultaneous sessions (default: {DEFAULT_PARALLEL})")
    ap.add_argument("--kv-mode", default=DEFAULT_KV_MODE, help="KV cache precision (e.g. Q8, 8,6, Q6, FP16)")
    ap.add_argument("--cpu-moe-split", type=int, help="routed experts/layer kept in pinned host RAM")
    ap.add_argument("--sparse-kv-sysmem-layers", type=int, default=0, help="sparse KV layers held in pinned RAM")
    ap.add_argument("--sysmem-kv-mib", type=int, default=32768, help="L2 system-RAM KV cache in MiB (default: 32768)")
    ap.add_argument("--sysmem-recurrent-mib", type=int, default=16384, help="system-RAM recurrent cache in MiB (default: 16384)")
    ap.add_argument("--no-mtp", action="store_true", help="disable MTP speculative drafting")
    ap.add_argument("--hybrid-draft-tokens", type=int, default=16, help="verbatim context edit draft tokens (default: 16)")
    ap.add_argument("--extra-arg", action="append", default=[], help="extra argument appended to engine command")
    ap.add_argument("--keep-gguf", action="store_true", help="keep source GGUF after Basalt conversion")


def _build_selections(args) -> list[Selection]:
    if len(args.targets) > 1 and any((args.quant, args.repo, args.file, args.revision)):
        raise ManagerError("--quant/--repo/--file/--revision overrides apply only when one target is given")
    ctx_val = parse_ctx_tokens(args.ctx) if args.ctx else None
    selections = []
    for raw in args.targets:
        sel = parse_target_spec(raw)
        selections.append(
            Selection(
                model=sel.model,
                engine=sel.engine or args.engine,
                quant=args.quant or sel.quant,
                repo=args.repo,
                file=args.file,
                revision=args.revision,
                ctx=ctx_val,
                parallel=args.parallel,
                kv_mode=args.kv_mode,
                cpu_moe_split_experts=args.cpu_moe_split,
                sparse_kv_sysmem_layers=args.sparse_kv_sysmem_layers,
                sysmem_kv_cache_mib=args.sysmem_kv_mib,
                sysmem_recurrent_cache_mib=args.sysmem_recurrent_mib,
                enable_mtp=not args.no_mtp,
                hybrid_draft_tokens=args.hybrid_draft_tokens,
                extra_args=tuple(args.extra_arg or ()),
                keep_gguf_after_convert=bool(args.keep_gguf),
            )
        )
    return selections


def _resolve_config_dir(args) -> Path:
    explicit = getattr(args, "config_dir", None) or os.environ.get("LLMS_CONFIG_DIR")
    if explicit:
        return Path(explicit).expanduser().absolute()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg).expanduser().absolute() / "llms"
    return Path.home() / ".config" / "llms"


def _make_transport(args, *, session: str, gpu: str = "G4", reuse: bool = True):
    if getattr(args, "ssh_target", None):
        return SshTransport.parse(args.ssh_target, identity=getattr(args, "identity", None))
    quota_project = getattr(args, "quota_project", None) or getattr(args, "gdrive_quota_project", None)
    return ColabTransport(
        session,
        gpu=gpu,
        identity=getattr(args, "identity", None),
        reuse=reuse,
        quota_project=quota_project,
    )


def _resolve_repo_for_gcs(target: str, profiles_path: str | None = None) -> tuple[str, str, str]:
    """Return (repo_id, revision, entry_name) from either a catalog model/spec or raw org/repo."""
    if "/" in target and "@" not in target and "=" not in target:
        name = target.split("/", 1)[1].lower()
        return target, "main", name
    cat = load_catalog(profiles_path)
    sel = parse_target_spec(target)
    profile = cat.resolve_model(sel.model)
    engine = cat.resolve_engine(sel.engine) if sel.engine else None
    variant = cat.resolve_variant(profile, sel.quant, engine=engine)
    if not variant.repo:
        raise ManagerError(f"catalog variant {profile.id}:{variant.id} has no HF repo")
    return variant.repo, variant.revision or "main", profile.id


def _format_catalog(summary: dict) -> str:
    lines = ["Engines:"]
    for e in summary["engines"]:
        aliases = f" (aliases: {', '.join(e['aliases'])})" if e["aliases"] else ""
        lines.append(
            f"  - {e['id']}{aliases}: formats={','.join(e['formats'])} min_glibc={e['min_glibc']} artifact={e['artifact_key']}"
        )
    lines.append("\nModels:")
    for m in summary["models"]:
        aliases = f" (aliases: {', '.join(m['aliases'])})" if m["aliases"] else ""
        lines.append(f"  - {m['id']}{aliases} — {m['display']} [default: {m['default_quant']}]")
        for v in m["variants"]:
            tag = " [ablit]" if v.get("abliterated") else ""
            lines.append(
                f"      {v['id']:<26} engines={','.join(v['engines']):<18} "
                f"disk={v['disk_gib']:>5.1f}G  repo={v['repo'] or '-'}{tag}"
            )
    return "\n".join(lines)


def handle_colab(args, colab_parser: argparse.ArgumentParser) -> int:
    cmd = getattr(args, "colab_command", None)
    if cmd is None:
        colab_parser.print_help()
        return 0

    if cmd == "catalog":
        cat = load_catalog(args.profiles)
        summary = cat.to_summary()
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(_format_catalog(summary))
        return 0

    if cmd == "plan":
        cat = load_catalog(args.profiles)
        selections = _build_selections(args)
        hw = HardwareSpec(
            name="colab-g4",
            gpu_name=DEFAULT_G4_HARDWARE.gpu_name,
            compute_capability=DEFAULT_G4_HARDWARE.compute_capability,
            vram_gib=args.vram_gib,
            ram_gib=args.ram_gib,
            disk_free_gib=args.disk_gib,
            glibc_version=args.glibc,
            cuda_version=args.cuda,
        )
        plan = plan_provision(
            cat,
            selections,
            hardware=hw,
            remote_root=args.remote_root,
            remote_port=args.remote_port,
            default_engine=args.engine,
        )
        if args.json:
            payload = plan.to_dict()
            if args.show_yaml:
                payload["rendered_swap_yaml"] = plan.rendered_swap_yaml
            if args.show_engine_config:
                payload["engine_configs"] = render_engine_run_configs(plan)
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Hardware: {hw.gpu_name} ({hw.vram_gib:.0f}G VRAM, {hw.ram_gib:.0f}G RAM, "
                f"{hw.disk_free_gib:.0f}G free disk, sm_{hw.compute_capability})"
            )
            for t in plan.targets:
                conv = " + convert->.basalt" if t.needs_basalt_convert else ""
                split = f" cpu_moe_split={t.cpu_moe_split_experts}" if t.cpu_moe_split_experts else ""
                ablit = " [ablit]" if t.variant.abliterated else ""
                ram = f" ram~{t.fit.estimated_host_ram_gib:.1f}G" if t.fit.estimated_host_ram_gib > 0 else ""
                print(
                    f"  - {t.entry_name}: {t.profile.id} @ {t.engine.id} ({t.variant.id}{ablit}{conv}) "
                    f"{t.parallel}x{t.ctx // 1024}K {t.kv_mode} KV~{t.fit.estimated_kv_gib:.1f}G{ram} "
                    f"mem~{t.fit.estimated_total_mem_gib:.1f}G disk~{t.fit.required_disk_gib:.1f}G{split} fit={t.fit.status}"
                )
            for w in plan.warnings:
                print(f"warning: {w}", file=sys.stderr)
            for e in plan.errors:
                print(f"error: {e}", file=sys.stderr)
            if args.show_yaml:
                print("\n--- rendered llama-swap.yaml ---")
                print(plan.rendered_swap_yaml.rstrip())
            if args.show_engine_config:
                for path, content in render_engine_run_configs(plan).items():
                    print(f"\n--- {path} ---")
                    print(content.rstrip())
        return 0 if plan.ok else 1

    config_dir = _resolve_config_dir(args)

    if cmd == "up":
        cat = load_catalog(args.profiles)
        selections = _build_selections(args)
        transport = _make_transport(args, session=args.session, gpu=args.gpu, reuse=not args.no_reuse)
        opts = ProvisionOptions(
            session=args.session,
            endpoint_name=args.endpoint_name,
            remote_root=args.remote_root,
            remote_port=args.remote_port,
            local_port=args.local_port,
            tunnel_mode=args.tunnel,
            artifact_dir=Path(args.artifact_dir) if args.artifact_dir else None,
            remote_cache_dir=args.remote_cache_dir,
            artifact_url=args.artifact_url,
            gdrive_cache=args.gdrive_cache,
            gdrive_folder=args.gdrive_folder,
            gdrive_quota_project=args.gdrive_quota_project,
            gcs_bucket=args.gcs_bucket,
            gcp_quota_project=args.quota_project,
            gcs_sync_after_pull=args.gcs_sync_after_pull,
            gcs_stream=args.gcs_stream,
            no_build=args.no_build,
            save_artifacts=args.save_artifacts,
            force=args.force,
            warm=args.warm,
            register_endpoint=not args.no_register_endpoint,
            config_dir=config_dir,
            hf_token=os.environ.get("HF_TOKEN"),
        )
        logger = (lambda msg: print(msg, file=sys.stderr)) if args.json else print
        state = provision(cat, selections, transport, opts, default_engine=args.engine, log=logger)
        if args.json:
            print(json.dumps(state, indent=2))
        else:
            print(f"\nReady: {state['base_url']} (endpoint: {state['endpoint_name']})")
            print(f"Models: {', '.join(state['discovered_models'] or state['models'])}")
            if state.get("api_key_file"):
                print(f"API key file: {state['api_key_file']}")
        return 0

    if cmd == "status":
        rows = list_sessions(config_dir)
        if args.session:
            rows = [r for r in rows if r.get("session") == args.session]
        if args.json:
            print(json.dumps({"sessions": rows}, indent=2))
        elif not rows:
            print("no active colab sessions recorded")
        else:
            for r in rows:
                alive = "up" if r.get("tunnel_alive") else "down"
                print(
                    f"{r.get('session')}: {r.get('base_url')} mode={r.get('tunnel_mode')} "
                    f"tunnel={alive} models={','.join(r.get('models', []))}"
                )
        return 0

    if cmd == "logs":
        state = load_session_state(config_dir, args.session) or {}
        remote_root = state.get("remote_root") or DEFAULT_REMOTE_ROOT
        transport = _make_transport(args, session=args.session, reuse=True)
        res = transport.exec(
            f"tail -n {int(args.lines)} {shlex.quote(f'{remote_root}/config/llms/logs/llama-swap.log')} 2>/dev/null || "
            f"echo 'no llama-swap log found'",
            timeout=30,
        )
        print(res.stdout, end="")
        return 0

    if cmd == "down":
        state = load_session_state(config_dir, args.session) or {}
        transport = None
        if not args.keep_remote:
            if args.ssh_target:
                transport = SshTransport.parse(args.ssh_target, identity=args.identity)
            elif state.get("transport") != "ssh":
                transport = ColabTransport(args.session, identity=args.identity, reuse=True)
        result = teardown(
            args.session,
            transport,
            config_dir=config_dir,
            stop_remote=not args.keep_remote,
            log=(lambda msg: print(msg, file=sys.stderr)) if args.json else print,
        )
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"stopped session {args.session} (removed_endpoint={result['removed_endpoint']})")
        return 0

    if cmd == "cache-push":
        token = get_access_token()
        logger = (lambda msg: print(msg, file=sys.stderr)) if args.json else print
        uploaded = upload_file_resumable(
            token,
            args.path,
            folder_name=args.folder,
            quota_project=args.quota_project,
            overwrite=args.overwrite,
            log=logger,
        )
        if args.json:
            print(json.dumps(uploaded, indent=2))
        else:
            print(f"cached: {uploaded['name']} ({uploaded['size'] / (1024**2):.1f} MiB) id={uploaded['id']}")
        return 0

    if cmd == "cache-list":
        token = get_access_token()
        files = list_cached_files(token, folder_name=args.folder, quota_project=args.quota_project)
        if args.json:
            print(json.dumps({"folder": args.folder, "files": files}, indent=2))
        elif not files:
            print(f"no cached artifacts in Google Drive folder {args.folder!r}")
        else:
            for item in files:
                print(f"{item['name']}  {item['size'] / (1024**2):.1f} MiB  id={item['id']}  {item['modifiedTime']}")
        return 0

    if cmd == "gcs-init":
        token = get_access_token()
        meta = ensure_bucket(
            token,
            args.bucket,
            project=args.quota_project,
            location=args.location,
        )
        if args.json:
            print(json.dumps(meta, indent=2))
        else:
            print(f"gs://{meta.get('name', args.bucket)} (location={meta.get('location')}, class={meta.get('storageClass')})")
        return 0

    if cmd == "gcs-list":
        token = get_access_token()
        objs = list_objects(token, args.bucket, prefix=args.prefix, quota_project=args.quota_project)
        if args.json:
            print(json.dumps({"bucket": args.bucket, "prefix": args.prefix, "objects": objs}, indent=2))
        elif not objs:
            print(f"no objects in gs://{args.bucket}/{args.prefix}")
        else:
            groups: dict[str, list[int]] = {}
            for obj in objs:
                parts = obj["name"].split("/")
                key = "/".join(parts[:2]) if len(parts) >= 2 else obj["name"]
                entry = groups.setdefault(key, [0, 0])
                entry[0] += 1
                entry[1] += obj["size"]
            for key, (count, total_b) in sorted(groups.items()):
                print(f"gs://{args.bucket}/{key:<62} {count:>4} files  {total_b / (1024**3):>7.2f} GiB")
        return 0

    if cmd == "gcs-push":
        token = get_access_token()
        obj_name = args.object or artifact_gcs_object(args.path)
        logger = (lambda msg: print(msg, file=sys.stderr)) if args.json else print
        uploaded = gcs_upload_file_resumable(
            token,
            args.bucket,
            args.path,
            obj_name,
            quota_project=args.quota_project,
            overwrite=args.overwrite,
            log=logger,
        )
        if args.json:
            print(json.dumps(uploaded, indent=2))
        else:
            print(f"uploaded: gs://{args.bucket}/{uploaded['name']} ({uploaded['size'] / (1024**2):.1f} MiB)")
        return 0

    if cmd == "gcs-sync":
        logger = (lambda msg: print(msg, file=sys.stderr)) if args.json else print
        resolved = []
        for raw_target in args.targets:
            repo, rev, _ = _resolve_repo_for_gcs(raw_target, args.profiles)
            if args.revision != "main":
                rev = args.revision
            resolved.append((repo, rev))

        if args.via == "gce":
            hf_token = os.environ.get("HF_TOKEN")
            if not hf_token:
                tok_path = Path.home() / ".cache" / "huggingface" / "token"
                if tok_path.is_file():
                    hf_token = tok_path.read_text(encoding="utf-8").strip() or None
            res = sync_repos_via_gce(
                args.bucket,
                [RepoSyncSpec(repo=r, revision=rv) for r, rv in resolved],
                project=args.quota_project,
                zones=tuple(args.zone) if args.zone else DEFAULT_GCE_ZONES,
                machine_type=args.machine_type,
                disk_gib=args.disk_gib,
                disk_type=args.disk_type,
                local_ssd=args.local_ssd,
                spot=not args.no_spot,
                download_workers=args.download_workers,
                upload_workers=args.upload_workers,
                max_staged_files=args.max_staged_files,
                keep_vm=args.keep_vm,
                hf_token=hf_token,
                log=logger,
            )
            if args.json:
                print(json.dumps({"bucket": args.bucket, **res}, indent=2))
            return 0

        results = []
        for repo, rev in resolved:
            res = sync_hf_repo_to_gcs(
                args.bucket,
                repo,
                revision=rev,
                quota_project=args.quota_project,
                hf_token=os.environ.get("HF_TOKEN"),
                workers=args.workers,
                log=logger,
            )
            results.append(res)
        if args.json:
            print(json.dumps({"bucket": args.bucket, "synced": results}, indent=2))
        return 0

    if cmd == "gcs-pull-vm":
        repo, _, entry_name = _resolve_repo_for_gcs(args.target, args.profiles)
        dest = args.dest or f"{args.remote_root}/models/{entry_name}"
        token = get_access_token()
        transport = _make_transport(args, session=args.session, reuse=True)
        env = {"GCS_ACCESS_TOKEN": token}
        if args.quota_project:
            env["GCS_QUOTA_PROJECT"] = args.quota_project
        transport.exec(
            remote_gcs_pull_script(args.bucket, model_gcs_prefix(repo), dest, workers=args.workers),
            env=env,
            timeout=7200,
            stream=True,
        )
        return 0

    if cmd == "gcs-push-vm":
        repo, _, _ = _resolve_repo_for_gcs(args.target, args.profiles)
        token = get_access_token()
        transport = _make_transport(args, session=args.session, reuse=True)
        env = {"GCS_ACCESS_TOKEN": token}
        if args.quota_project:
            env["GCS_QUOTA_PROJECT"] = args.quota_project
        transport.exec(
            remote_gcs_push_script(args.bucket, args.remote_dir, model_gcs_prefix(repo), workers=args.workers),
            env=env,
            timeout=7200,
            stream=True,
        )
        return 0

    raise ManagerError(f"unknown colab command: {cmd!r}")
