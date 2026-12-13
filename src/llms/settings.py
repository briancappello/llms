"""Explicit configuration; only Settings.from_env reads the process environment."""

from dataclasses import asdict, dataclass, field, fields
import json
import os
from pathlib import Path
import re
from typing import Mapping
from urllib.parse import urlsplit

# llama-swap requires ENV_NAME=value, uppercase name (see its config schema).
ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]*$")
ENGINE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
ENGINE_KEYS = {"kind", "server", "cwd", "env", "args", "host", "mtp_args",
               "check_endpoint", "use_model_name", "unload_timeout"}
ENGINE_KINDS = ("llama.cpp", "custom")
COMPANION_KEYS = {"command", "unit", "url", "check_endpoint", "description"}
# A logical service name; backends map it to "<name>.service" or "llms.<name>".
# A legacy ".service" suffix is accepted and means the same systemd unit.
SERVICE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]*$")
# launchd jobs get no login-shell PATH, so theirs is fixed and explicit: a PATH
# copied from whichever shell ran `install` would change the regenerated plist
# and make every later verification fail.
DEFAULT_SERVICE_PATH = "~/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"


def _valid_service_name(value):
    return isinstance(value, str) and bool(SERVICE_NAME.match(value)) and value not in (".service",)


def _validate_engines(engines):
    """Engines name a local server process: binary, environment, fixed args.

    Host-specific by nature, so they live in settings.json and never in the
    registry. A registry entry refers to one by logical name, which is what
    keeps the same registry usable on a CUDA box and on an AMD one.
    """
    if not isinstance(engines, dict):
        raise ValueError("engines must be a mapping of name to engine")
    for name, spec in engines.items():
        if not isinstance(name, str) or not ENGINE_NAME.match(name):
            raise ValueError(f"invalid engine name: {name!r}")
        if not isinstance(spec, dict) or spec.keys() - ENGINE_KEYS:
            raise ValueError(f"engine {name} must be an object with known keys: {sorted(ENGINE_KEYS)}")
        if spec.get("kind", "llama.cpp") not in ENGINE_KINDS:
            raise ValueError(f"engine {name} kind must be one of {ENGINE_KINDS}")
        for key in ("server", "cwd", "host", "check_endpoint", "use_model_name"):
            value = spec.get(key)
            if value is None:
                continue
            if not isinstance(value, str) or not value or any(c in value for c in "\x00\r\n"):
                raise ValueError(f"engine {name} {key} must be a non-empty single-line string")
        if not spec.get("server"):
            raise ValueError(f"engine {name} requires a server command")
        if (cwd := spec.get("cwd")) and not Path(cwd).expanduser().is_absolute():
            raise ValueError(f"engine {name} cwd must be an absolute path")
        if (check := spec.get("check_endpoint")) and not (check.startswith("/") or check == "none"):
            raise ValueError(f"engine {name} check_endpoint must start with / or be 'none'")
        for key in ("args", "mtp_args"):
            args = spec.get(key, [])
            if not isinstance(args, list) or not all(
                    isinstance(a, str) and not any(c in a for c in "\x00\r\n") for a in args):
                raise ValueError(f"engine {name} {key} must be a list of single-line strings")
        if "mtp_args" in spec and spec.get("kind") == "custom":
            raise ValueError(f"engine {name}: mtp_args applies to llama.cpp engines, not kind 'custom'")
        env = spec.get("env", {})
        if not isinstance(env, dict):
            raise ValueError(f"engine {name} env must be a mapping")
        for key, value in env.items():
            if not isinstance(key, str) or not ENV_NAME.match(key):
                raise ValueError(f"engine {name} env name {key!r} must match {ENV_NAME.pattern}")
            if not isinstance(value, str) or any(c in value for c in "\x00\r\n"):
                raise ValueError(f"engine {name} env value for {key} must be a single-line string")
        timeout = spec.get("unload_timeout")
        if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 0):
            raise ValueError(f"engine {name} unload_timeout must be a non-negative integer")


SERVICE_KEYS = {"env", "systemd"}
SYSTEMD_SECTIONS = {"unit", "service"}
SYSTEMD_DIRECTIVE = re.compile(r"^[A-Z][A-Za-z]+$")
# Directives the generated unit owns: verification depends on them.
SYSTEMD_OWNED = {"Description", "Type", "ExecStart", "Restart"}


def _validate_service(service):
    """Host-specific additions to every generated service definition.

    `env` applies on both backends. `systemd` adds [Unit] and [Service]
    directives, for what one host needs and drop-ins would otherwise carry
    (a GPU pin, a long start timeout, KillMode, LimitMEMLOCK). Drop-ins stay
    refused, so everything that shapes the unit is rendered and verified.
    """
    if not isinstance(service, dict) or service.keys() - SERVICE_KEYS:
        raise ValueError(f"service must be an object with known keys: {sorted(SERVICE_KEYS)}")
    env = service.get("env", {})
    if not isinstance(env, dict):
        raise ValueError("service env must be a mapping")
    for key, value in env.items():
        if not isinstance(key, str) or not ENV_NAME.match(key):
            raise ValueError(f"service env name {key!r} must match {ENV_NAME.pattern}")
        if not isinstance(value, str) or any(c in value for c in "\x00\r\n"):
            raise ValueError(f"service env value for {key} must be a single-line string")
    systemd = service.get("systemd", {})
    if not isinstance(systemd, dict) or systemd.keys() - SYSTEMD_SECTIONS:
        raise ValueError(f"service systemd must be an object with sections {sorted(SYSTEMD_SECTIONS)}")
    for section, directives in systemd.items():
        if not isinstance(directives, dict):
            raise ValueError(f"service systemd {section} must be a mapping of directive to value")
        for key, value in directives.items():
            if not isinstance(key, str) or not SYSTEMD_DIRECTIVE.match(key) or key in SYSTEMD_OWNED or key == "Environment":
                raise ValueError(f"service systemd {section} directive {key!r} is invalid or owned by llms (use env for Environment)")
            if not isinstance(value, str) or not value or any(c in value for c in "\x00\r\n"):
                raise ValueError(f"service systemd {section} {key} must be a non-empty single-line string")
            if key == "StartLimitBurst" and (not value.isdecimal() or int(value) < 1):
                raise ValueError(f"service systemd {section} StartLimitBurst must be a positive integer")
            if key in ("StartLimitIntervalSec", "StartLimitInterval"):
                normalized = value.strip().lower()
                if normalized == "infinity" or re.fullmatch(r"0+\s*[a-z]*", normalized):
                    raise ValueError(f"service systemd {section} {key} must not disable start-limit protection")


def _validate_companions(companions):
    """Validate persistent non-chat model services managed beside llama-swap."""
    if not isinstance(companions, dict):
        raise ValueError("companions must be a mapping of name to service")
    units = set()
    for name, spec in companions.items():
        if not isinstance(name, str) or not ENGINE_NAME.match(name):
            raise ValueError(f"invalid companion name: {name!r}")
        if not isinstance(spec, dict) or spec.keys() - COMPANION_KEYS:
            raise ValueError(f"companion {name} must be an object with known keys: {sorted(COMPANION_KEYS)}")
        command = spec.get("command")
        if not isinstance(command, list) or not command or not all(
                isinstance(a, str) and a and not any(c in a for c in "\x00\r\n") for a in command):
            raise ValueError(f"companion {name} command must be a non-empty list of single-line strings")
        unit = spec.get("unit", f"llms-{name}.service")
        if not _valid_service_name(unit) or unit.removesuffix(".service") in units:
            raise ValueError(f"invalid or duplicate companion unit: {unit!r}")
        units.add(unit.removesuffix(".service"))
        url = urlsplit(spec.get("url", ""))
        if url.scheme not in ("http", "https") or not url.netloc:
            raise ValueError(f"companion {name} url must be an HTTP(S) URL")
        endpoint = spec.get("check_endpoint", "/health")
        if not isinstance(endpoint, str) or not endpoint.startswith("/") or any(c in endpoint for c in "\x00\r\n"):
            raise ValueError(f"companion {name} check_endpoint must start with /")
        description = spec.get("description")
        if description is not None and (
                not isinstance(description, str) or not description or any(c in description for c in "\x00\r\n")):
            raise ValueError(f"companion {name} description must be a non-empty single-line string")


@dataclass(frozen=True)
class Settings:
    config_dir: Path
    registry: Path | None = None
    header: Path | None = None
    output: Path | None = None
    hf_cache: Path | None = None
    client_path: Path | None = None
    service_dir: Path | None = None
    server: str = "llama-server"
    swap_binary: str = "llama-swap"
    systemctl: str = "systemctl"
    launchctl: str = "launchctl"
    service_manager: str = "auto"
    service_path: str = DEFAULT_SERVICE_PATH
    swap_url: str = "http://127.0.0.1:18080"
    client_url: str = "http://127.0.0.1:18080/v1"
    listen: str = "127.0.0.1:18080"
    unit: str = "llama-swap.service"
    preload: bool = False
    gpu_memory_mib: int | None = None
    hf_endpoint: str = "https://huggingface.co"
    hf_token: str | None = field(default=None, repr=False)
    engines: dict = field(default_factory=dict)
    companions: dict = field(default_factory=dict)
    service: dict = field(default_factory=dict)

    def __post_init__(self):
        from .services import resolve_service_manager

        root = Path(self.config_dir).expanduser().absolute()
        object.__setattr__(self, "config_dir", root)
        if not isinstance(self.service_manager, str):
            raise ValueError("service_manager must be a string")
        manager = resolve_service_manager(self.service_manager)
        for key, fallback in {
            "registry": root / "registry.json",
            "header": root / "config.header.yaml",
            "output": root / "llama-swap.yaml",
            "hf_cache": root / "cache" / "huggingface" / "hub",
            "client_path": root / "clients" / "pi-models.json",
            "service_dir": root / ("systemd" if manager == "systemd" else "launchd"),
        }.items():
            path = Path(getattr(self, key) or fallback).expanduser()
            object.__setattr__(self, key, path if path.is_absolute() else root / path)
        for key in ("server", "swap_binary", "systemctl", "launchctl", "listen", "unit", "service_path"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value or any(c in value for c in "\x00\r\n"):
                raise ValueError(f"invalid {key}")
            if key in ("server", "swap_binary", "systemctl", "launchctl") and ("/" in value or value.startswith("~")):
                path = Path(value).expanduser()
                object.__setattr__(self, key, str(path if path.is_absolute() else root / path))
        if not _valid_service_name(self.unit):
            raise ValueError("unit must be a service name (letters, digits, . _ @ -), optionally ending in .service")
        if any(not Path(part).expanduser().is_absolute() for part in self.service_path.split(":")):
            raise ValueError("service_path must be a colon-separated list of absolute directories")
        _validate_companions(self.companions)
        companion_units = [self.service_dir / self.definition_name(spec.get("unit", f"llms-{name}.service"))
                           for name, spec in self.companions.items()]
        managed_paths = [root / "settings.json", self.registry, self.header, self.output,
                         self.client_path, self.service_dir / self.definition_name(self.unit), *companion_units]
        if len({p.resolve() for p in managed_paths}) != len(managed_paths):
            raise ValueError("managed settings, registry, header, output, client, and service unit paths must be distinct")
        if not isinstance(self.preload, bool):
            raise ValueError("preload must be a boolean")
        for key in ("swap_url", "client_url", "hf_endpoint"):
            url = urlsplit(getattr(self, key))
            if url.scheme not in ("http", "https") or not url.netloc:
                raise ValueError(f"{key} must be an HTTP(S) URL")
        if self.gpu_memory_mib is not None and (
            isinstance(self.gpu_memory_mib, bool) or not isinstance(self.gpu_memory_mib, int)
            or self.gpu_memory_mib <= 0
        ):
            raise ValueError("gpu_memory_mib must be a positive integer or null")
        _validate_engines(self.engines)
        _validate_service(self.service)

    @property
    def resolved_service_manager(self):
        """The concrete backend ("systemd" or "launchd") for this host."""
        from .services import resolve_service_manager

        return resolve_service_manager(self.service_manager)

    def definition_name(self, logical):
        """File name of a service definition for a logical service name."""
        from .services import definition_filename

        return definition_filename(self.resolved_service_manager, logical)

    @classmethod
    def from_env(cls, config_dir=None, *, environ: Mapping[str, str] | None = None):
        """Defaults < settings.json < LLMS_* overrides; config_dir wins over env.

        Direct Settings(config_dir=...) is isolated and does not read environment
        variables or settings.json. Relative file paths are config-dir relative.
        """
        env = os.environ if environ is None else environ
        home = Path(env.get("HOME", str(Path.home())))
        xdg = Path(env.get("XDG_CONFIG_HOME", str(home / ".config")))
        cache = Path(env.get("XDG_CACHE_HOME", str(home / ".cache")))
        explicit = config_dir or env.get("LLMS_CONFIG_DIR")
        root = Path(explicit or xdg / "llms").expanduser().absolute()
        values = {
            "hf_cache": env.get("HF_HUB_CACHE", str(Path(env.get("HF_HOME", str(cache / "huggingface"))) / "hub")),
            "hf_endpoint": env.get("HF_ENDPOINT", "https://huggingface.co"),
            "hf_token": env.get("HF_TOKEN"),
            "output": root / "llama-swap.yaml" if explicit else xdg / "llama-swap" / "config.yaml",
            "client_path": home / ".pi" / "agent" / "models.json",
        }
        settings_file = root / "settings.json"
        if settings_file.exists():
            data = json.loads(settings_file.read_text())
            allowed = {f.name for f in fields(cls)} - {"config_dir", "hf_token"}
            if not isinstance(data, dict) or data.keys() - allowed:
                raise ValueError("settings.json must be an object with known Settings fields (no hf_token)")
            values.update(data)
        for f in fields(cls):
            if f.name in ("config_dir", "hf_token"):
                continue
            key = "LLMS_" + f.name.upper()
            if key in env:
                if f.name == "preload":
                    if env[key].lower() not in ("true", "false", "1", "0"):
                        raise ValueError("LLMS_PRELOAD must be true, false, 1, or 0")
                    values[f.name] = env[key].lower() in ("true", "1")
                elif f.name in ("engines", "companions", "service"):
                    try:
                        values[f.name] = json.loads(env[key])
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{key} must be a JSON object: {exc}") from exc
                else:
                    values[f.name] = int(env[key]) if f.name == "gpu_memory_mib" else env[key]
        if "LLAMASWAP_URL" in env and "LLMS_SWAP_URL" not in env:
            values["swap_url"] = env["LLAMASWAP_URL"]
        if "service_dir" not in values:
            # systemd discovers units in its standard directory without enabling
            # them. A plist in ~/Library/LaunchAgents would start at every login,
            # so launchd definitions stay in the config dir until copied there.
            from .services import resolve_service_manager

            manager = resolve_service_manager(values.get("service_manager", cls.service_manager))
            values["service_dir"] = xdg / "systemd" / "user" if manager == "systemd" else root / "launchd"
        if "client_url" not in values:
            values["client_url"] = values.get("swap_url", cls.swap_url).rstrip("/") + "/v1"
        return cls(config_dir=root, **values)

    def to_dict(self):
        """Serializable settings without the authentication token or root."""
        return {key: str(value) if isinstance(value, Path) else value
                for key, value in asdict(self).items() if key not in ("config_dir", "hf_token")}
