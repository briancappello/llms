"""Fit analysis and llms/llama-swap configuration planning for Colab G4."""

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import re
import yaml

from ..errors import ManagerError
from ..manager import render_config
from ..settings import Settings
from .catalog import (
    DEFAULT_G4_HARDWARE,
    Catalog,
    EngineSpec,
    HardwareSpec,
    ModelProfile,
    QuantVariant,
)

DEFAULT_REMOTE_ROOT = "/content/colab-llms"
DEFAULT_REMOTE_PORT = 18080
DEFAULT_LOCAL_PORT = 18081


def _parse_version(text: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", text or "")
    return tuple(int(n) for n in nums) if nums else ()


@dataclass(frozen=True)
class Selection:
    model: str
    engine: str | None = None
    quant: str | None = None
    repo: str | None = None
    file: str | None = None
    revision: str | None = None
    ctx: int | None = None
    extra_args: tuple[str, ...] = ()
    entry_name: str | None = None
    keep_gguf_after_convert: bool = False


@dataclass(frozen=True)
class FitReport:
    status: str  # "vram-only" | "vram+ram-offload" | "tight-warning" | "overflow"
    required_disk_gib: float
    available_disk_gib: float
    vram_gib: float
    ram_gib: float
    needs_basalt_convert: bool
    needs_source_build_for_glibc: bool
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass(frozen=True)
class ResolvedTarget:
    entry_name: str
    profile: ModelProfile
    variant: QuantVariant
    engine: EngineSpec
    ctx: int
    extra_args: tuple[str, ...]
    needs_basalt_convert: bool
    keep_gguf_after_convert: bool
    fit: FitReport


@dataclass(frozen=True)
class ProvisionPlan:
    remote_root: str
    remote_port: int
    hardware: HardwareSpec
    targets: tuple[ResolvedTarget, ...]
    settings_dict: dict
    registry_dict: dict
    header_yaml: str
    rendered_swap_yaml: str
    warnings: tuple[str, ...] = field(default_factory=tuple)
    errors: tuple[str, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {
            "remote_root": self.remote_root,
            "remote_port": self.remote_port,
            "hardware": {
                "name": self.hardware.name,
                "gpu_name": self.hardware.gpu_name,
                "compute_capability": self.hardware.compute_capability,
                "vram_gib": self.hardware.vram_gib,
                "ram_gib": self.hardware.ram_gib,
                "disk_free_gib": self.hardware.disk_free_gib,
                "glibc_version": self.hardware.glibc_version,
                "cuda_version": self.hardware.cuda_version,
            },
            "ok": self.ok,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "targets": [
                {
                    "entry_name": t.entry_name,
                    "model": t.profile.id,
                    "engine": t.engine.id,
                    "quant": t.variant.id,
                    "repo": t.variant.repo,
                    "revision": t.variant.revision,
                    "file": t.variant.file,
                    "ctx": t.ctx,
                    "needs_basalt_convert": t.needs_basalt_convert,
                    "fit": {
                        "status": t.fit.status,
                        "required_disk_gib": t.fit.required_disk_gib,
                        "available_disk_gib": t.fit.available_disk_gib,
                        "needs_source_build_for_glibc": t.fit.needs_source_build_for_glibc,
                        "warnings": list(t.fit.warnings),
                        "errors": list(t.fit.errors),
                    },
                }
                for t in self.targets
            ],
            "settings": self.settings_dict,
            "registry": self.registry_dict,
        }


def parse_target_spec(spec: str) -> Selection:
    """Parse MODEL[@ENGINE][=QUANT] shorthand into a Selection."""
    raw = spec.strip()
    if not raw:
        raise ManagerError("empty target specification")
    quant = None
    if "=" in raw:
        raw, quant = raw.split("=", 1)
    engine = None
    if "@" in raw:
        model, engine = raw.split("@", 1)
    else:
        model = raw
    if not model:
        raise ManagerError(f"invalid target specification: {spec!r}")
    return Selection(model=model, engine=engine or None, quant=quant or None)


def evaluate_fit(engine: EngineSpec, variant: QuantVariant, hardware: HardwareSpec,
                 *, keep_gguf_after_convert: bool = False) -> FitReport:
    needs_convert = engine.id == "basalt" and variant.format == "gguf"
    # Converting GGUF -> .basalt transiently holds both files unless streamed;
    # keep 10 GiB headroom for binaries, venvs, and logs.
    disk_multiplier = 2.05 if needs_convert else 1.05
    required_disk = round(variant.disk_gib * disk_multiplier + (10.0 if variant.disk_gib > 1.0 else 0.5), 1)
    warnings = []
    errors = []

    needs_source_build = False
    if hardware.glibc_version and engine.min_glibc:
        if _parse_version(hardware.glibc_version) < _parse_version(engine.min_glibc):
            needs_source_build = True
            warnings.append(
                f"{engine.id} prebuilt release requires glibc {engine.min_glibc}+, host has "
                f"{hardware.glibc_version}; will use cached compatible artifact or build from source"
            )

    if required_disk > hardware.disk_free_gib:
        errors.append(
            f"disk shortfall for {variant.id} on {engine.id}: needs ~{required_disk:.1f} GiB "
            f"(available {hardware.disk_free_gib:.1f} GiB)"
            + (" (includes GGUF->.basalt conversion headroom)" if needs_convert else "")
        )
    elif required_disk > hardware.disk_free_gib * 0.88:
        warnings.append(
            f"tight disk budget: needs ~{required_disk:.1f} GiB of {hardware.disk_free_gib:.1f} GiB free"
        )

    total_capacity = hardware.vram_gib + hardware.ram_gib * 0.90
    if variant.min_vram_gib > hardware.vram_gib:
        errors.append(
            f"VRAM shortfall: {variant.id} needs >= {variant.min_vram_gib:.1f} GiB VRAM, "
            f"host has {hardware.vram_gib:.1f} GiB"
        )
    if variant.total_mem_gib > total_capacity:
        warnings.append(
            f"weights ({variant.total_mem_gib:.1f} GiB) exceed VRAM+RAM ({total_capacity:.1f} GiB); "
            "cold experts/tables will spill to SSD"
        )

    if errors:
        status = "overflow"
    elif variant.total_mem_gib <= hardware.vram_gib * 0.98:
        status = "vram-only"
    elif warnings:
        status = "tight-warning"
    else:
        status = "vram+ram-offload"

    if needs_convert and keep_gguf_after_convert:
        warnings.append("keeping source GGUF after .basalt conversion doubles steady-state disk usage")

    return FitReport(
        status=status,
        required_disk_gib=required_disk,
        available_disk_gib=hardware.disk_free_gib,
        vram_gib=hardware.vram_gib,
        ram_gib=hardware.ram_gib,
        needs_basalt_convert=needs_convert,
        needs_source_build_for_glibc=needs_source_build,
        warnings=tuple(warnings),
        errors=tuple(errors),
    )


def _model_artifact_path(remote_root: str, entry_name: str, engine: EngineSpec, variant: QuantVariant) -> str:
    models_dir = f"{remote_root}/models/{entry_name}"
    if engine.id == "basalt":
        return f"{models_dir}/{entry_name}.basalt"
    if engine.id == "exllamav3":
        return models_dir
    if engine.id == "mock":
        return f"{models_dir}/mock.json"
    filename = variant.file or f"{entry_name}.gguf"
    return f"{models_dir}/{filename}"


def _build_header_yaml(hardware: HardwareSpec) -> str:
    header = {
        "healthCheckTimeout": 900,
        "logLevel": "info",
        "startPort": 10001,
        "globalTTL": 0,
        "performance": {"disabled": True},
        "macros": {
            "common": "-fa on --jinja --metrics",
        },
    }
    comment = (
        f"# Generated by llms colab for {hardware.name} "
        f"({hardware.gpu_name}, {hardware.vram_gib:.0f} GiB VRAM, sm_{hardware.compute_capability})\n"
    )
    return comment + yaml.safe_dump(header, sort_keys=False)


def _engine_settings_entry(remote_root: str, engine: EngineSpec, extra_env: dict[str, str]) -> dict:
    server = f"{remote_root}/{engine.server_relpath}"
    spec = {
        "kind": engine.kind,
        "server": server,
        "args": list(engine.engine_args),
        "check_endpoint": engine.check_endpoint,
    }
    if engine.kind == "llama.cpp" and engine.mtp_args:
        spec["mtp_args"] = list(engine.mtp_args)
    env = {}
    if engine.id != "mock":
        env["CUDA_VISIBLE_DEVICES"] = "0"
    env.update(extra_env)
    if env:
        spec["env"] = env
    return spec


def _registry_entry(remote_root: str, target: ResolvedTarget, *, is_default: bool) -> dict:
    engine = target.engine
    variant = target.variant
    profile = target.profile
    model_path = _model_artifact_path(remote_root, target.entry_name, engine, variant)
    entry = {
        "engine": engine.id,
        "capability": "chat",
        "display": f"{profile.display} ({variant.quant}, {engine.id})",
        "description": variant.notes or f"Provisioned on Colab G4 via {engine.id}.",
        "arch": profile.arch,
        "quant": variant.quant,
        "repo": variant.repo,
        "trained_ctx": profile.trained_ctx,
        "ctx": target.ctx,
        "output_tokens": profile.output_tokens,
        "parallel": 1,
        "kv_unified": True,
    }
    if is_default:
        entry["default"] = True
    if profile.reasoning:
        entry["reasoning"] = profile.reasoning

    extra = list(variant.extra_args_by_engine.get(engine.id, ())) + list(target.extra_args)
    if engine.kind == "llama.cpp":
        entry["path"] = model_path
        if extra:
            entry["extra_args"] = extra
    elif engine.id == "basalt":
        cfg_path = f"{remote_root}/config/basalt/{target.entry_name}.json"
        entry["path"] = model_path
        entry["extra_args"] = [f"--config {cfg_path}", *extra]
    elif engine.id == "strata":
        cfg_path = f"{remote_root}/config/strata/{target.entry_name}.json"
        entry["path"] = model_path
        entry["extra_args"] = [f"--config {cfg_path}", *extra]
    elif engine.id == "exllamav3":
        cfg_path = f"{remote_root}/config/exllamav3/{target.entry_name}.yml"
        entry["extra_args"] = [f"--config {cfg_path}", *extra]
        entry["useModelName"] = target.entry_name
    elif engine.id == "mock":
        entry["extra_args"] = [f"--model-id {target.entry_name}", *extra]
    else:
        entry["extra_args"] = extra
    return entry


def plan_provision(
    catalog: Catalog,
    selections: list[Selection],
    *,
    hardware: HardwareSpec = DEFAULT_G4_HARDWARE,
    remote_root: str = DEFAULT_REMOTE_ROOT,
    remote_port: int = DEFAULT_REMOTE_PORT,
    default_engine: str | None = None,
) -> ProvisionPlan:
    if not selections:
        raise ManagerError("at least one model target is required")

    resolved_targets: list[ResolvedTarget] = []
    seen_names: set[str] = set()
    engines_used: dict[str, EngineSpec] = {}
    engine_envs: dict[str, dict[str, str]] = {}
    all_warnings: list[str] = []
    all_errors: list[str] = []
    total_disk_gib = 0.0

    for sel in selections:
        profile = catalog.resolve_model(sel.model)
        engine_hint = sel.engine or default_engine
        if engine_hint is not None:
            engine = catalog.resolve_engine(engine_hint)
            variant = catalog.resolve_variant(profile, sel.quant, engine=engine)
        else:
            variant = catalog.resolve_variant(profile, sel.quant)
            engine = catalog.resolve_engine(variant.engines[0])

        if sel.repo or sel.file or sel.revision:
            variant = replace(
                variant,
                repo=sel.repo or variant.repo,
                file=sel.file if sel.file is not None else variant.file,
                revision=sel.revision or variant.revision,
            )

        if variant.format not in engine.formats:
            raise ManagerError(
                f"engine {engine.id!r} supports formats {engine.formats}, "
                f"incompatible with {profile.id} variant {variant.id!r} ({variant.format})"
            )

        ctx = sel.ctx or profile.default_ctx
        if ctx < 1:
            raise ManagerError(f"context length must be positive, got {ctx}")

        base_name = sel.entry_name or (
            profile.id if len(selections) == 1 else f"{profile.id}-{engine.id}"
        )
        entry_name = re.sub(r"[^A-Za-z0-9._-]+", "-", base_name).strip("-")
        if entry_name in seen_names:
            entry_name = f"{entry_name}-{len(seen_names) + 1}"
        seen_names.add(entry_name)

        fit = evaluate_fit(engine, variant, hardware, keep_gguf_after_convert=sel.keep_gguf_after_convert)
        total_disk_gib += fit.required_disk_gib
        all_warnings.extend(fit.warnings)
        all_errors.extend(fit.errors)

        engines_used[engine.id] = engine
        engine_envs.setdefault(engine.id, {}).update(variant.env)
        resolved_targets.append(
            ResolvedTarget(
                entry_name=entry_name,
                profile=profile,
                variant=variant,
                engine=engine,
                ctx=ctx,
                extra_args=tuple(sel.extra_args),
                needs_basalt_convert=fit.needs_basalt_convert,
                keep_gguf_after_convert=sel.keep_gguf_after_convert,
                fit=fit,
            )
        )

    if len(resolved_targets) > 1 and total_disk_gib > hardware.disk_free_gib:
        all_errors.append(
            f"combined disk requirement for {len(resolved_targets)} models (~{total_disk_gib:.1f} GiB) "
            f"exceeds available {hardware.disk_free_gib:.1f} GiB"
        )

    config_dir = f"{remote_root}/config/llms"
    engines_dict = {
        eid: _engine_settings_entry(remote_root, spec, engine_envs.get(eid, {}))
        for eid, spec in sorted(engines_used.items())
    }
    default_llama_server = (
        engines_dict["llama.cpp"]["server"]
        if "llama.cpp" in engines_dict
        else f"{remote_root}/engines/llama.cpp/bin/llama-server"
    )
    settings_dict = {
        "server": default_llama_server,
        "swap_binary": f"{remote_root}/bin/llama-swap",
        "swap_url": f"http://127.0.0.1:{remote_port}",
        "client_url": f"http://127.0.0.1:{remote_port}/v1",
        "listen": f"127.0.0.1:{remote_port}",
        "unit": "llama-swap.service",
        "service_manager": "process",
        "preload": False,
        "gpu_memory_mib": int(hardware.vram_gib * 1024) if hardware.vram_gib > 0 else None,
        "hf_cache": f"{remote_root}/cache/huggingface/hub",
        "output": f"{config_dir}/llama-swap.yaml",
        "engines": engines_dict,
    }
    registry_dict = {
        target.entry_name: _registry_entry(remote_root, target, is_default=(idx == 0))
        for idx, target in enumerate(resolved_targets)
    }
    header_yaml = _build_header_yaml(hardware)

    # Validate the generated settings + registry against llms's real Settings and render_config.
    settings_obj = Settings(config_dir=Path(config_dir), **settings_dict)
    rendered_swap_yaml = render_config(registry_dict, header_yaml, settings_obj)

    return ProvisionPlan(
        remote_root=remote_root,
        remote_port=remote_port,
        hardware=hardware,
        targets=tuple(resolved_targets),
        settings_dict=settings_dict,
        registry_dict=registry_dict,
        header_yaml=header_yaml,
        rendered_swap_yaml=rendered_swap_yaml,
        warnings=tuple(dict.fromkeys(all_warnings)),
        errors=tuple(dict.fromkeys(all_errors)),
    )


def render_engine_run_configs(plan: ProvisionPlan) -> dict[str, str]:
    """Generate per-model engine config files (Basalt JSON, Strata JSON, TabbyAPI YAML)."""
    files: dict[str, str] = {}
    for target in plan.targets:
        model_path = _model_artifact_path(plan.remote_root, target.entry_name, target.engine, target.variant)
        if target.engine.id == "basalt":
            cfg = {
                "version": 2,
                "models": [
                    {
                        "model": model_path,
                        "alias": target.entry_name,
                        "max-context": target.ctx,
                        "kv": "fp8" if target.profile.family == "deepseek41" else "fp16",
                        "resident-experts": True,
                        "ple-io": "direct",
                    }
                ],
            }
            files[f"{plan.remote_root}/config/basalt/{target.entry_name}.json"] = (
                json.dumps(cfg, indent=2) + "\n"
            )
        elif target.engine.id == "strata":
            cfg = {
                "exe": f"{plan.remote_root}/engines/strata/build/strata",
                "args": [
                    "--native",
                    model_path,
                    "--expert-cache",
                    "auto",
                    "--prefill",
                    "auto",
                    "--max-context",
                    str(target.ctx),
                    "--kv",
                    "int8",
                ],
                "cwd": f"{plan.remote_root}/engines/strata",
                "model_name": target.entry_name,
                "gpu": 0,
                "tool_call_recovery": True,
            }
            files[f"{plan.remote_root}/config/strata/{target.entry_name}.json"] = (
                json.dumps(cfg, indent=2) + "\n"
            )
        elif target.engine.id == "exllamav3":
            cfg = {
                "network": {"host": "127.0.0.1", "disable_auth": True},
                "model": {
                    "model_dir": f"{plan.remote_root}/models",
                    "model_name": target.entry_name,
                    "max_seq_len": target.ctx,
                    "cache_mode": "Q8",
                    "autosplit_reserve": [2048],
                },
            }
            files[f"{plan.remote_root}/config/exllamav3/{target.entry_name}.yml"] = yaml.safe_dump(
                cfg, sort_keys=False
            )
    return files
