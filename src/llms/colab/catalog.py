"""Declarative catalog of Colab G4 engines, target models, and quant variants."""

from dataclasses import dataclass, field
import json
from pathlib import Path

from ..errors import ManagerError

DEFAULT_PROFILES_PATH = Path(__file__).resolve().parent / "data" / "profiles.json"

# Strictly enforced single unified Colab image contract (NVIDIA Blackwell GPUs only).
UNIFIED_COLAB_ARTIFACT_KEY = "colab-blackwell-cu13"
BLACKWELL_MIN_CC = 100
BLACKWELL_CUDA_ARCHS = ("100", "120")
UNIFIED_COLAB_ENGINES = ("exllamav3", "maya", "llama.cpp")


def parse_compute_capability(raw: str) -> int | None:
    digits = "".join(ch for ch in (raw or "") if ch.isdigit())
    return int(digits) if digits else None


def is_blackwell_cc(raw: str) -> bool:
    cc = parse_compute_capability(raw)
    return cc is not None and cc >= BLACKWELL_MIN_CC


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    gpu_name: str
    compute_capability: str
    vram_gib: float
    ram_gib: float
    disk_free_gib: float
    glibc_version: str = ""
    cuda_version: str = ""
    os_release: str = ""


DEFAULT_G4_HARDWARE = HardwareSpec(
    name="colab-g4",
    gpu_name="NVIDIA RTX PRO 6000 Blackwell",
    compute_capability="120",
    vram_gib=96.0,
    ram_gib=177.0,
    disk_free_gib=225.0,
)


@dataclass(frozen=True)
class EngineSpec:
    id: str
    kind: str
    formats: tuple[str, ...]
    artifact_key: str
    repo: str
    default_ref: str
    min_glibc: str
    server_relpath: str
    aliases: tuple[str, ...] = ()
    engine_args: tuple[str, ...] = ()
    mtp_args: tuple[str, ...] = ()
    check_endpoint: str = "/health"
    notes: str = ""


@dataclass(frozen=True)
class QuantVariant:
    id: str
    format: str
    quant: str
    repo: str
    revision: str
    engines: tuple[str, ...]
    disk_gib: float
    min_vram_gib: float
    total_mem_gib: float
    non_expert_gib: float = 0.0
    file: str | None = None
    gdrive_folder: str = ""
    gdrive_folder_id: str = ""
    cpu_moe_split_experts: int | None = None
    has_mtp: bool = False
    abliterated: bool = False
    env: dict[str, str] = field(default_factory=dict)
    extra_args_by_engine: dict[str, tuple[str, ...]] = field(default_factory=dict)
    notes: str = ""


@dataclass(frozen=True)
class ModelProfile:
    id: str
    display: str
    family: str
    arch: str
    trained_ctx: int
    default_ctx: int
    output_tokens: int
    default_quant: str
    variants: dict[str, QuantVariant]
    aliases: tuple[str, ...] = ()
    basalt_model_id: str = ""
    n_routed_experts: int = 0
    kv_kib_per_token_q8: float = 6.0
    reasoning: dict | None = None


class Catalog:
    """Lookup and merge engine + model profiles."""

    def __init__(self, engines: dict[str, EngineSpec], models: dict[str, ModelProfile],
                 hardware_presets: dict[str, HardwareSpec]):
        self.engines = engines
        self.models = models
        self.hardware_presets = hardware_presets
        self._engine_aliases = {}
        for spec in engines.values():
            self._engine_aliases[spec.id.lower()] = spec.id
            for alias in spec.aliases:
                self._engine_aliases[alias.lower()] = spec.id
        self._model_aliases = {}
        for profile in models.values():
            self._model_aliases[profile.id.lower()] = profile.id
            for alias in profile.aliases:
                self._model_aliases[alias.lower()] = profile.id

    def resolve_engine(self, name: str) -> EngineSpec:
        key = self._engine_aliases.get(name.strip().lower())
        if key is None:
            known = ", ".join(sorted(self.engines))
            raise ManagerError(f"unknown engine {name!r} (known: {known})")
        return self.engines[key]

    def resolve_model(self, name: str) -> ModelProfile:
        key = self._model_aliases.get(name.strip().lower())
        if key is None:
            known = ", ".join(sorted(self.models))
            raise ManagerError(f"unknown model {name!r} (known: {known})")
        return self.models[key]

    def resolve_variant(self, profile: ModelProfile, quant_id: str | None = None,
                        engine: EngineSpec | None = None) -> QuantVariant:
        if quant_id:
            if quant_id in profile.variants:
                return profile.variants[quant_id]
            matches = [v for k, v in profile.variants.items()
                       if k.lower() == quant_id.lower() or v.quant.lower() == quant_id.lower()]
            if len(matches) == 1:
                return matches[0]
            known = ", ".join(sorted(profile.variants))
            raise ManagerError(f"unknown quant {quant_id!r} for {profile.id} (known: {known})")
        if engine is not None:
            default = profile.variants.get(profile.default_quant)
            if default and engine.id in default.engines:
                return default
            compatible = [v for v in profile.variants.values() if engine.id in v.engines]
            if compatible:
                return compatible[0]
            raise ManagerError(f"no quant variant of {profile.id} supports engine {engine.id!r}")
        return profile.variants[profile.default_quant]

    def to_summary(self) -> dict:
        return {
            "engines": [
                {
                    "id": e.id,
                    "aliases": list(e.aliases),
                    "kind": e.kind,
                    "formats": list(e.formats),
                    "artifact_key": e.artifact_key,
                    "min_glibc": e.min_glibc,
                    "notes": e.notes,
                }
                for e in self.engines.values()
            ],
            "models": [
                {
                    "id": m.id,
                    "aliases": list(m.aliases),
                    "display": m.display,
                    "default_quant": m.default_quant,
                    "default_ctx": m.default_ctx,
                    "variants": [
                        {
                            "id": v.id,
                            "format": v.format,
                            "quant": v.quant,
                            "repo": v.repo,
                            "revision": v.revision,
                            "gdrive_folder": v.gdrive_folder,
                            "gdrive_folder_id": v.gdrive_folder_id,
                            "engines": list(v.engines),
                            "disk_gib": v.disk_gib,
                            "min_vram_gib": v.min_vram_gib,
                            "total_mem_gib": v.total_mem_gib,
                            "cpu_moe_split_experts": v.cpu_moe_split_experts,
                            "has_mtp": v.has_mtp,
                            "abliterated": v.abliterated,
                            "notes": v.notes,
                        }
                        for v in m.variants.values()
                    ],
                }
                for m in self.models.values()
            ],
        }


def _parse_engine(data: dict) -> EngineSpec:
    return EngineSpec(
        id=data["id"],
        kind=data["kind"],
        formats=tuple(data["formats"]),
        artifact_key=data["artifact_key"],
        repo=data.get("repo", ""),
        default_ref=data.get("default_ref", ""),
        min_glibc=data.get("min_glibc", "2.35"),
        server_relpath=data["server_relpath"],
        aliases=tuple(data.get("aliases", ())),
        engine_args=tuple(data.get("engine_args", ())),
        mtp_args=tuple(data.get("mtp_args", ())),
        check_endpoint=data.get("check_endpoint", "/health"),
        notes=data.get("notes", ""),
    )


def _parse_variant(variant_id: str, data: dict) -> QuantVariant:
    extra = {k: tuple(v) for k, v in data.get("extra_args_by_engine", {}).items()}
    split = data.get("cpu_moe_split_experts")
    return QuantVariant(
        id=variant_id,
        format=data["format"],
        quant=data["quant"],
        repo=data.get("repo", ""),
        revision=data.get("revision", "main"),
        engines=tuple(data["engines"]),
        disk_gib=float(data.get("disk_gib", 0.0)),
        min_vram_gib=float(data.get("min_vram_gib", 0.0)),
        total_mem_gib=float(data.get("total_mem_gib", 0.0)),
        non_expert_gib=float(data.get("non_expert_gib", 0.0)),
        file=data.get("file"),
        gdrive_folder=data.get("gdrive_folder", ""),
        gdrive_folder_id=data.get("gdrive_folder_id", ""),
        cpu_moe_split_experts=int(split) if split is not None else None,
        has_mtp=bool(data.get("has_mtp", False)),
        abliterated=bool(data.get("abliterated", False)),
        env=dict(data.get("env", {})),
        extra_args_by_engine=extra,
        notes=data.get("notes", ""),
    )


def _parse_model(data: dict) -> ModelProfile:
    variants = {vid: _parse_variant(vid, spec) for vid, spec in data["variants"].items()}
    return ModelProfile(
        id=data["id"],
        display=data["display"],
        family=data.get("family", "generic"),
        arch=data.get("arch", "generic"),
        trained_ctx=int(data["trained_ctx"]),
        default_ctx=int(data["default_ctx"]),
        output_tokens=int(data.get("output_tokens", 32768)),
        default_quant=data["default_quant"],
        variants=variants,
        aliases=tuple(data.get("aliases", ())),
        basalt_model_id=data.get("basalt_model_id", ""),
        n_routed_experts=int(data.get("n_routed_experts", 0)),
        kv_kib_per_token_q8=float(data.get("kv_kib_per_token_q8", 6.0)),
        reasoning=data.get("reasoning"),
    )


def load_catalog(extra_path: str | Path | None = None) -> Catalog:
    raw = json.loads(DEFAULT_PROFILES_PATH.read_text(encoding="utf-8"))
    if extra_path is not None:
        overlay = json.loads(Path(extra_path).expanduser().read_text(encoding="utf-8"))
        for bucket in ("engines", "models", "hardware_presets"):
            raw.setdefault(bucket, {}).update(overlay.get(bucket, {}))
    engines = {eid: _parse_engine(spec) for eid, spec in raw["engines"].items()}
    for eid, spec in engines.items():
        if eid != "mock" and spec.artifact_key != UNIFIED_COLAB_ARTIFACT_KEY:
            raise ManagerError(
                f"engine {eid!r} declares artifact_key={spec.artifact_key!r}; "
                f"only one unified Colab Blackwell image ({UNIFIED_COLAB_ARTIFACT_KEY!r}) is allowed"
            )
    models = {mid: _parse_model(spec) for mid, spec in raw["models"].items()}
    hardware = {
        hid: HardwareSpec(
            name=spec["name"],
            gpu_name=spec["gpu_name"],
            compute_capability=str(spec["compute_capability"]),
            vram_gib=float(spec["vram_gib"]),
            ram_gib=float(spec["ram_gib"]),
            disk_free_gib=float(spec["disk_free_gib"]),
        )
        for hid, spec in raw.get("hardware_presets", {}).items()
    }
    return Catalog(engines=engines, models=models, hardware_presets=hardware)
