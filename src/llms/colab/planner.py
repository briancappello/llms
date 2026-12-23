"""Fit analysis and llms/llama-swap/TabbyAPI configuration planning for Colab G4."""

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import re
import yaml

from ..errors import ManagerError
from ..manager import render_config
from ..settings import Settings
from .catalog import (
    BLACKWELL_MIN_CC,
    DEFAULT_G4_HARDWARE,
    Catalog,
    EngineSpec,
    HardwareSpec,
    ModelProfile,
    QuantVariant,
    is_blackwell_cc,
)

DEFAULT_REMOTE_ROOT = "/content/colab-llms"
DEFAULT_REMOTE_PORT = 18080
DEFAULT_LOCAL_PORT = 18081
DEFAULT_PARALLEL = 4
DEFAULT_KV_MODE = "Q8"


def _parse_version(text: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", text or "")
    return tuple(int(n) for n in nums) if nums else ()


def parse_ctx_tokens(raw: str | int) -> int:
    """Parse integer or K/M shorthand (e.g. '768k' -> 786432, '1m' -> 1048576)."""
    if isinstance(raw, int):
        if raw < 1:
            raise ManagerError(f"context length must be positive, got {raw}")
        return raw
    text = str(raw).strip().lower()
    m = re.fullmatch(r"(\d+)\s*([km]?)", text)
    if not m:
        raise ManagerError(f"invalid context length {raw!r} (examples: 1m, 768k, 1048576)")
    val = int(m.group(1))
    unit = m.group(2)
    if unit == "k":
        val *= 1024
    elif unit == "m":
        val *= 1024 * 1024
    if val < 1:
        raise ManagerError(f"context length must be positive, got {raw!r}")
    return val


def _kv_scale_factor(kv_mode: str) -> float:
    mode = kv_mode.strip().upper()
    if mode == "FP16":
        return 2.0
    if mode in ("Q8", "8,8"):
        return 1.0
    if mode in ("Q6", "6,6"):
        return 0.75
    if mode in ("Q4", "4,4"):
        return 0.5
    m = re.fullmatch(r"(\d+),(\d+)", mode)
    if m:
        return (int(m.group(1)) + int(m.group(2))) / 16.0
    return 1.0


@dataclass(frozen=True)
class Selection:
    model: str
    engine: str | None = None
    quant: str | None = None
    repo: str | None = None
    file: str | None = None
    revision: str | None = None
    ctx: int | None = None
    parallel: int | None = None
    kv_mode: str = DEFAULT_KV_MODE
    cpu_moe_split_experts: int | None = None
    sparse_kv_sysmem_layers: int = 0
    sysmem_kv_cache_mib: int = 32768
    sysmem_recurrent_cache_mib: int = 16384
    enable_mtp: bool = True
    hybrid_draft_tokens: int = 16
    extra_args: tuple[str, ...] = ()
    entry_name: str | None = None
    keep_gguf_after_convert: bool = False


@dataclass(frozen=True)
class FitReport:
    status: str  # "vram-only" | "vram+ram-offload" | "tight-warning" | "overflow"
    required_disk_gib: float
    available_disk_gib: float
    estimated_kv_gib: float
    estimated_total_mem_gib: float
    vram_gib: float
    ram_gib: float
    needs_basalt_convert: bool
    needs_source_build_for_glibc: bool
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    estimated_host_ram_gib: float = 0.0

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
    parallel: int
    kv_mode: str
    cpu_moe_split_experts: int | None
    sparse_kv_sysmem_layers: int
    sysmem_kv_cache_mib: int
    sysmem_recurrent_cache_mib: int
    enable_mtp: bool
    hybrid_draft_tokens: int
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
                    "abliterated": t.variant.abliterated,
                    "repo": t.variant.repo,
                    "revision": t.variant.revision,
                    "file": t.variant.file,
                    "ctx": t.ctx,
                    "parallel": t.parallel,
                    "total_cache_tokens": t.ctx * t.parallel,
                    "kv_mode": t.kv_mode,
                    "cpu_moe_split_experts": t.cpu_moe_split_experts,
                    "enable_mtp": t.enable_mtp and t.variant.has_mtp,
                    "hybrid_draft_tokens": t.hybrid_draft_tokens,
                    "needs_basalt_convert": t.needs_basalt_convert,
                    "fit": {
                        "status": t.fit.status,
                        "required_disk_gib": t.fit.required_disk_gib,
                        "available_disk_gib": t.fit.available_disk_gib,
                        "estimated_kv_gib": t.fit.estimated_kv_gib,
                        "estimated_total_mem_gib": t.fit.estimated_total_mem_gib,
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


SPARSE_KV_FAMILIES = frozenset({"glm5next", "mistral5", "deepseek41"})
HOST_RAM_RESERVE_GIB = 18.0  # ~10 GiB OS/Python/TabbyAPI/CUDA host overhead + ~8 GiB min FUSE /dev/shm shard headroom


def estimate_host_ram_gib(
    profile: ModelProfile,
    engine: EngineSpec,
    variant: QuantVariant,
    hardware: HardwareSpec,
    *,
    estimated_kv_gib: float,
    cpu_moe_split_experts: int | None = None,
    sparse_kv_sysmem_layers: int = 0,
) -> tuple[float, float]:
    """Return ``(cpu_weights_ram_gib, host_kv_ram_gib)`` required in system RAM."""
    if engine.id == "mock":
        return 0.0, 0.0

    if variant.format == "exl3" and engine.id == "exllamav3":
        if cpu_moe_split_experts and cpu_moe_split_experts > 0 and profile.n_routed_experts > 0:
            dense_gib = variant.non_expert_gib if variant.non_expert_gib > 0 else max(8.5, variant.disk_gib * 0.06)
            moe_total_gib = max(0.0, variant.disk_gib - dense_gib)
            try:
                spares = max(0, int((variant.env or {}).get("EXL3_MOE_CPU_PROMOTE", "0")))
            except ValueError:
                spares = 0
            worker_experts = min(profile.n_routed_experts, cpu_moe_split_experts + spares)
            cpu_weights_gib = moe_total_gib * (worker_experts / profile.n_routed_experts)
        else:
            cpu_weights_gib = max(0.0, variant.disk_gib - max(0.0, hardware.vram_gib - 8.0))
        host_kv_gib = estimated_kv_gib * 0.93 if sparse_kv_sysmem_layers > 0 else 0.0
        return round(cpu_weights_gib, 1), round(host_kv_gib, 1)

    cpu_weights_gib = max(0.0, variant.total_mem_gib - max(0.0, hardware.vram_gib - 8.0))
    host_kv_gib = estimated_kv_gib if engine.id == "maya" else 0.0
    return round(cpu_weights_gib, 1), round(host_kv_gib, 1)


def auto_sysmem_caches_mib(
    hardware_ram_gib: float,
    base_host_ram_gib: float,
    requested_kv_mib: int,
    requested_rec_mib: int,
) -> tuple[int, int]:
    """Scale default TabbyAPI sysmem KV/recurrent caches to fit remaining host RAM headroom."""
    if hardware_ram_gib <= 0 or requested_kv_mib != 32768 or requested_rec_mib != 16384:
        return requested_kv_mib, requested_rec_mib

    usable_ram = max(0.0, hardware_ram_gib - HOST_RAM_RESERVE_GIB)
    headroom_gib = max(0.0, usable_ram - base_host_ram_gib)
    if headroom_gib >= 56.0:
        return requested_kv_mib, requested_rec_mib

    budget_gib = headroom_gib * 0.35
    kv_gib = min(32, max(0, int(budget_gib * (2.0 / 3.0))))
    rec_gib = min(16, max(0, int(budget_gib * (1.0 / 3.0))))
    return kv_gib * 1024, rec_gib * 1024


def auto_cpu_moe_split(
    profile: ModelProfile,
    variant: QuantVariant,
    hardware: HardwareSpec,
    *,
    estimated_kv_gib: float,
    sparse_kv_sysmem_layers: int = 0,
    reserve_vram_gib: float = 9.5,
) -> int | None:
    """Compute a safe per-layer cpu_moe_split_experts that guarantees VRAM fit with KV + chunk_size=8192 headroom.

    Note: ExLlamaV3 carves ``EXL3_MOE_CPU_PROMOTE`` spare swap slots *inside* the GPU's
    ``first = n_experts - split_k`` slice (not in addition to it), so promote slots do not
    consume additional VRAM and must not be subtracted here.
    """
    n_experts = profile.n_routed_experts
    if n_experts <= 0 or variant.format != "exl3" or hardware.vram_gib <= 0:
        return variant.cpu_moe_split_experts

    dense_gib = variant.non_expert_gib if variant.non_expert_gib > 0 else max(8.5, variant.disk_gib * 0.06)
    moe_total_gib = max(1.0, variant.disk_gib - dense_gib)

    # Measured live on Colab G4 (4x512K -> 8x512K Q8): when sparse KV layers are offloaded to
    # pinned host RAM, the FP16 DSA indexer K-planes + live KDA batch states keep ~15-16% of
    # total Q8 KV size in VRAM.
    effective_kv_vram_gib = estimated_kv_gib * 0.16 if sparse_kv_sysmem_layers > 0 else estimated_kv_gib
    avail_moe_vram_gib = hardware.vram_gib - dense_gib - effective_kv_vram_gib - reserve_vram_gib
    if avail_moe_vram_gib <= 0:
        return n_experts
    max_vram_slots = int((avail_moe_vram_gib / moe_total_gib) * n_experts)
    base_vram_experts = max(0, min(n_experts, max_vram_slots))
    return n_experts - base_vram_experts


def evaluate_fit(
    profile: ModelProfile,
    engine: EngineSpec,
    variant: QuantVariant,
    hardware: HardwareSpec,
    *,
    ctx: int,
    parallel: int,
    kv_mode: str = DEFAULT_KV_MODE,
    keep_gguf_after_convert: bool = False,
    cpu_moe_split_experts: int | None = None,
    sparse_kv_sysmem_layers: int = 0,
) -> FitReport:
    needs_convert = engine.id == "basalt" and variant.format == "gguf"
    disk_multiplier = 2.05 if needs_convert else 1.05
    required_disk = round(variant.disk_gib * disk_multiplier + (10.0 if variant.disk_gib > 1.0 else 0.5), 1)

    total_tokens = ctx * parallel
    kv_gib = round((total_tokens * profile.kv_kib_per_token_q8 * _kv_scale_factor(kv_mode)) / (1024.0 * 1024.0), 1)
    if engine.id == "mock":
        kv_gib = 0.0
    total_mem_gib = round(variant.total_mem_gib + kv_gib, 1)

    eff_sparse_kv = sparse_kv_sysmem_layers
    if eff_sparse_kv == 0 and engine.id == "exllamav3" and profile.family in SPARSE_KV_FAMILIES and variant.disk_gib > hardware.vram_gib:
        eff_sparse_kv = 999
    eff_cpu_split = (
        cpu_moe_split_experts
        if cpu_moe_split_experts is not None
        else auto_cpu_moe_split(
            profile,
            variant,
            hardware,
            estimated_kv_gib=kv_gib,
            sparse_kv_sysmem_layers=eff_sparse_kv,
        )
    )
    cpu_weights_ram_gib, host_kv_ram_gib = estimate_host_ram_gib(
        profile,
        engine,
        variant,
        hardware,
        estimated_kv_gib=kv_gib,
        cpu_moe_split_experts=eff_cpu_split,
        sparse_kv_sysmem_layers=eff_sparse_kv,
    )
    base_host_ram_gib = round(cpu_weights_ram_gib + host_kv_ram_gib, 1)

    warnings = []
    errors = []

    if engine.id != "mock" and hardware.vram_gib > 0 and not is_blackwell_cc(hardware.compute_capability):
        errors.append(
            f"Colab unified image supports NVIDIA Blackwell GPUs only (sm_{BLACKWELL_MIN_CC}+ / sm_120); "
            f"host has sm_{hardware.compute_capability or '?'} ({hardware.gpu_name})"
        )

    if engine.id == "basalt" and profile.family == "glm5next" and parallel > 1:
        warnings.append(
            f"basalt glm5next currently supports 1 sequence slot only (requested parallel={parallel}); use exllamav3 or llama.cpp for multi-session concurrency"
        )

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

    total_capacity = hardware.vram_gib + hardware.ram_gib * 0.92
    physical_total = hardware.vram_gib + hardware.ram_gib
    if variant.min_vram_gib > hardware.vram_gib:
        errors.append(
            f"VRAM shortfall: {variant.id} needs >= {variant.min_vram_gib:.1f} GiB VRAM, "
            f"host has {hardware.vram_gib:.1f} GiB"
        )

    usable_host_ram = max(0.0, hardware.ram_gib - HOST_RAM_RESERVE_GIB)
    if engine.id != "mock" and hardware.ram_gib > 0 and base_host_ram_gib > usable_host_ram:
        errors.append(
            f"host RAM overflow for {variant.id} ({parallel}x{ctx // 1024}K {kv_mode}): "
            f"CPU weights (~{cpu_weights_ram_gib:.1f} GiB) + offloaded KV (~{host_kv_ram_gib:.1f} GiB) = "
            f"~{base_host_ram_gib:.1f} GiB exceeds usable host RAM ({usable_host_ram:.1f} GiB of "
            f"{hardware.ram_gib:.1f} GiB, reserving {HOST_RAM_RESERVE_GIB:.0f} GiB for OS/runtime); "
            f"reduce --parallel/--ctx or use --kv-mode Q4/Q6"
        )
    elif engine.id != "mock" and hardware.ram_gib > 0 and base_host_ram_gib > usable_host_ram * 0.86:
        warnings.append(
            f"tight host RAM (~{base_host_ram_gib:.1f} GiB of {usable_host_ram:.1f} GiB usable host RAM); "
            f"sysmem caches will be scaled down; consider --kv-mode Q6/Q4 or fewer sessions"
        )

    if engine.id != "mock" and physical_total > 0 and total_mem_gib > physical_total:
        errors.append(
            f"memory overflow: weights + {parallel}x{ctx // 1024}K {kv_mode} KV (~{total_mem_gib:.1f} GiB) "
            f"exceed physical VRAM+RAM ({physical_total:.1f} GiB); reduce --parallel/--ctx or use --kv-mode Q4/Q6"
        )
    elif total_mem_gib > total_capacity:
        warnings.append(
            f"weights + {parallel}x{ctx // 1024}K {kv_mode} KV (~{total_mem_gib:.1f} GiB) exceed "
            f"VRAM+RAM budget ({total_capacity:.1f} GiB); consider --ctx 768k or --kv-mode 8,6"
        )
    elif total_mem_gib > total_capacity * 0.90:
        warnings.append(
            f"tight memory budget (~{total_mem_gib:.1f} GiB of {total_capacity:.1f} GiB VRAM+RAM); "
            "if OOM occurs under load, reduce --ctx/--parallel or use --kv-mode Q6/Q4"
        )

    if errors:
        status = "overflow"
    elif total_mem_gib <= hardware.vram_gib * 0.98:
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
        estimated_kv_gib=kv_gib,
        estimated_total_mem_gib=total_mem_gib,
        vram_gib=hardware.vram_gib,
        ram_gib=hardware.ram_gib,
        needs_basalt_convert=needs_convert,
        needs_source_build_for_glibc=needs_source_build,
        warnings=tuple(warnings),
        errors=tuple(errors),
        estimated_host_ram_gib=base_host_ram_gib,
    )


def _model_artifact_path(remote_root: str, entry_name: str, engine: EngineSpec, variant: QuantVariant) -> str:
    models_dir = f"{remote_root}/models/{entry_name}"
    if engine.id == "basalt":
        return f"{models_dir}/{entry_name}.basalt"
    if engine.id == "maya":
        return f"{models_dir}/pack"
    if engine.id == "exllamav3":
        return models_dir
    if engine.id == "mock":
        return f"{models_dir}/mock.json"
    filename = variant.file or f"{entry_name}.gguf"
    return f"{models_dir}/{filename}"


def _compute_health_check_timeout(
    targets: list[ResolvedTarget] | tuple[ResolvedTarget, ...],
    *,
    min_healthy_mib_s: float = 180.0,
    base_overhead_s: int = 120,
) -> int:
    """Derive llama-swap healthCheckTimeout as a circuit breaker from model size / minimum healthy load rate."""
    max_disk_gib = max((t.variant.disk_gib for t in targets), default=0.0)
    return max(base_overhead_s, int(base_overhead_s + (max_disk_gib * 1024.0) / min_healthy_mib_s))


def _build_header_yaml(hardware: HardwareSpec, targets: list[ResolvedTarget] | tuple[ResolvedTarget, ...] = ()) -> str:
    header = {
        "healthCheckTimeout": _compute_health_check_timeout(targets),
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
    if engine.id == "exllamav3":
        env["EXL3_MOE_ARENA_HUGEPAGE"] = "0"
        env["EXL3_MOE_CPU_PROMOTE_BUDGET"] = "8"
        env["EXL3_MOE_CPU_PROMOTE_INTERVAL"] = "4"
        env["EXL3_MOE_CPU_SPLIT_AUTO"] = "1"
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
        "parallel": target.parallel,
        "kv_unified": True,
    }
    if is_default:
        entry["default"] = True
    if profile.reasoning:
        entry["reasoning"] = profile.reasoning

    extra = list(variant.extra_args_by_engine.get(engine.id, ())) + list(target.extra_args)
    if engine.kind == "llama.cpp":
        entry["path"] = model_path
        if target.parallel > 1:
            entry["ctx"] = target.ctx * target.parallel
            entry["kv_unified"] = False
        if extra:
            entry["extra_args"] = extra
    elif engine.id == "basalt":
        cfg_path = f"{remote_root}/config/basalt/{target.entry_name}.json"
        entry["path"] = model_path
        entry["extra_args"] = [f"--config {cfg_path}", *extra]
    elif engine.id == "maya":
        cfg_path = f"{remote_root}/config/maya/{target.entry_name}.json"
        entry["extra_args"] = [f"--config {cfg_path}", *extra]
        entry["useModelName"] = target.entry_name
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
        parallel = sel.parallel if sel.parallel is not None else (1 if engine.id == "mock" else DEFAULT_PARALLEL)
        if parallel < 1:
            raise ManagerError(f"parallel sessions must be positive, got {parallel}")

        base_name = sel.entry_name or (
            profile.id if len(selections) == 1 else f"{profile.id}-{engine.id}"
        )
        entry_name = re.sub(r"[^A-Za-z0-9._-]+", "-", base_name).strip("-")
        if entry_name in seen_names:
            entry_name = f"{entry_name}-{len(seen_names) + 1}"
        seen_names.add(entry_name)

        sparse_kv_layers = sel.sparse_kv_sysmem_layers
        if sparse_kv_layers == 0 and engine.id == "exllamav3" and profile.family in SPARSE_KV_FAMILIES and variant.disk_gib > hardware.vram_gib:
            sparse_kv_layers = 999
        fit = evaluate_fit(
            profile,
            engine,
            variant,
            hardware,
            ctx=ctx,
            parallel=parallel,
            kv_mode=sel.kv_mode,
            keep_gguf_after_convert=sel.keep_gguf_after_convert,
            cpu_moe_split_experts=sel.cpu_moe_split_experts,
            sparse_kv_sysmem_layers=sparse_kv_layers,
        )
        cpu_split = (
            sel.cpu_moe_split_experts
            if sel.cpu_moe_split_experts is not None
            else auto_cpu_moe_split(
                profile,
                variant,
                hardware,
                estimated_kv_gib=fit.estimated_kv_gib,
                sparse_kv_sysmem_layers=sparse_kv_layers,
            )
        )
        total_disk_gib += fit.required_disk_gib
        all_warnings.extend(fit.warnings)
        all_errors.extend(fit.errors)
        if engine.id == "exllamav3" and sel.enable_mtp and variant.has_mtp and parallel > 6:
            all_warnings.append(
                f"MTP drafting pauses when >6 sessions decode simultaneously (draft_max_rows=12, parallel={parallel})"
            )

        engines_used[engine.id] = engine
        engine_envs.setdefault(engine.id, {}).update(variant.env)
        if sparse_kv_layers > 0 and engine.id == "exllamav3":
            engine_envs[engine.id]["EXL3_SPARSE_KV_SYSMEM_LAYERS"] = str(sparse_kv_layers)
        eff_sysmem_kv, eff_sysmem_rec = auto_sysmem_caches_mib(
            hardware.ram_gib,
            fit.estimated_host_ram_gib,
            sel.sysmem_kv_cache_mib,
            sel.sysmem_recurrent_cache_mib,
        )
        resolved_targets.append(
            ResolvedTarget(
                entry_name=entry_name,
                profile=profile,
                variant=variant,
                engine=engine,
                ctx=ctx,
                parallel=parallel,
                kv_mode=sel.kv_mode,
                cpu_moe_split_experts=cpu_split,
                sparse_kv_sysmem_layers=sparse_kv_layers,
                sysmem_kv_cache_mib=eff_sysmem_kv,
                sysmem_recurrent_cache_mib=eff_sysmem_rec,
                enable_mtp=sel.enable_mtp,
                hybrid_draft_tokens=sel.hybrid_draft_tokens,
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
    header_yaml = _build_header_yaml(hardware, resolved_targets)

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


def build_tabby_config(remote_root: str, target: ResolvedTarget) -> dict:
    """Build a TabbyAPI config.yml tuned for long-context agentic coding + MoE streaming."""
    total_cache_tokens = ((target.ctx * target.parallel + 255) // 256) * 256
    model_cfg: dict = {
        "model_dir": f"{remote_root}/models",
        "model_name": target.entry_name,
        "served_model_name": target.entry_name,
        "backend": "exllamav3",
        "max_seq_len": target.ctx,
        "cache_size": total_cache_tokens,
        "cache_mode": target.kv_mode,
        "max_batch_size": target.parallel,
        "gpu_split_auto": True,
        "autosplit_reserve": [2048],
        "chunk_size": 8192,
        "shared_chunk_size": 8192,
        "prefill_cooldown": 0,
        "output_chunking": True,
        "recurrent_checkpoint_interval": 16384,
        "reasoning": True,
        "tool_calls_in_reasoning": True,
        "tool_format": "mistral" if target.profile.family == "mistral5" else "auto",
    }
    if target.cpu_moe_split_experts and target.cpu_moe_split_experts > 0:
        model_cfg["cpu_moe_split_experts"] = target.cpu_moe_split_experts
        model_cfg["cpu_moe_pinned_arena"] = True
    if target.sparse_kv_sysmem_layers > 0:
        model_cfg["sparse_kv_sysmem_layers"] = target.sparse_kv_sysmem_layers

    use_mtp = target.enable_mtp and target.variant.has_mtp
    draft_cfg: dict = {
        "draft_mode": "mtp" if use_mtp else "disabled",
        "hybrid_draft_tokens": target.hybrid_draft_tokens,
    }
    if use_mtp:
        draft_cfg.update({
            "draft_num_tokens": 3,
            "dynamic_draft": True,
            "draft_confidence": 0.35,
            "draft_max_rows": 12,
        })

    memory_cfg: dict = {
        "sysmem_recurrent_cache": target.sysmem_recurrent_cache_mib,
        "sysmem_kv_cache": target.sysmem_kv_cache_mib,
        "cuda_malloc_async": True,
    }

    return {
        "network": {
            "host": "127.0.0.1",
            "disable_auth": True,
            "api_servers": ["OAI"],
            "web_ui": False,
        },
        "logging": {
            "log_live_status": False,
            "log_timestamps": True,
        },
        "model": model_cfg,
        "draft_model": draft_cfg,
        "memory": memory_cfg,
    }


def render_engine_run_configs(plan: ProvisionPlan) -> dict[str, str]:
    """Generate per-model engine config files (TabbyAPI YAML, Basalt JSON, Strata JSON)."""
    files: dict[str, str] = {}
    for target in plan.targets:
        model_path = _model_artifact_path(plan.remote_root, target.entry_name, target.engine, target.variant)
        if target.engine.id == "exllamav3":
            cfg = build_tabby_config(plan.remote_root, target)
            files[f"{plan.remote_root}/config/exllamav3/{target.entry_name}.yml"] = yaml.safe_dump(
                cfg, sort_keys=False
            )
        elif target.engine.id == "basalt":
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
        elif target.engine.id == "maya":
            pack_dir = f"{plan.remote_root}/models/{target.entry_name}/pack"
            maya_args = [
                "--glm-pack",
                pack_dir,
                "--max-context",
                str(target.ctx),
                "--expert-cache",
                "auto",
                "--prefill",
                "auto",
                "--kv-streaming",
                "on",
                "--glm-ram-resident",
            ]
            if target.parallel > 1:
                maya_args += ["--parallel", str(min(target.parallel, 8))]
            default_effort = (
                (target.profile.reasoning or {}).get("default")
                if isinstance(target.profile.reasoning, dict) and "effort" in target.profile.reasoning
                else "max"
            )
            cfg = {
                "exe": f"{plan.remote_root}/engines/maya/build/maya",
                "args": maya_args,
                "cwd": f"{plan.remote_root}/engines/maya",
                "tokenizer": f"{pack_dir}/tokenizer",
                "model_name": target.entry_name,
                "gpu": [0],
                "reasoning_effort": default_effort,
                "web_ui": False,
            }
            files[f"{plan.remote_root}/config/maya/{target.entry_name}.json"] = (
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
    return files
