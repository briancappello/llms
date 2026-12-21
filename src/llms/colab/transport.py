"""Pluggable remote transports for Colab G4 and local SSH/container targets."""

from dataclasses import dataclass
import os
from pathlib import Path
import shlex
import shutil
import subprocess

from ..errors import ManagerError


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


def _env_prefix(env: dict[str, str] | None) -> str:
    if not env:
        return ""
    lines = []
    for key, value in sorted(env.items()):
        if not key or any(c in key for c in "=\n\r\x00 "):
            raise ManagerError(f"invalid remote env var name: {key!r}")
        lines.append(f"export {key}={shlex.quote(str(value))}")
    return "\n".join(lines) + "\n"


def _ssh_common_args(*, port: int | None = None, identity: str | None = None,
                     proxy_command: str | None = None) -> list[str]:
    args = [
        "ssh",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
        "-o", "ControlMaster=no",
        "-o", "ControlPath=none",
        "-o", "BatchMode=yes",
    ]
    if port is not None:
        args += ["-p", str(port)]
    if identity:
        args += ["-i", str(Path(identity).expanduser())]
    if proxy_command:
        args += ["-o", f"ProxyCommand={proxy_command}"]
    return args


class Transport:
    """Common interface for ColabTransport and SshTransport."""

    kind = "abstract"

    def ensure_instance(self) -> None:
        raise NotImplementedError

    def stop_instance(self) -> None:
        raise NotImplementedError

    def exec(self, script: str, *, env: dict[str, str] | None = None,
             check: bool = True, timeout: int | None = None, stream: bool = False) -> CommandResult:
        raise NotImplementedError

    def upload_bytes(self, data: bytes, remote_path: str, *, mode: int = 0o644) -> None:
        raise NotImplementedError

    def upload_file(self, local_path: Path, remote_path: str, *, mode: int = 0o644) -> None:
        self.upload_bytes(Path(local_path).read_bytes(), remote_path, mode=mode)

    def open_ssh_tunnel(self, local_port: int, remote_port: int, *, log_path: Path) -> subprocess.Popen:
        raise NotImplementedError


class SshTransport(Transport):
    """Standard OpenSSH transport (used for local Podman/Docker containers and remote hosts)."""

    kind = "ssh"

    def __init__(self, target: str, *, port: int = 22, identity: str | None = None,
                 runner=subprocess.run, popen=subprocess.Popen):
        if not target or "@" not in target:
            raise ManagerError(f"SSH target must be user@host, got {target!r}")
        self.target = target
        self.port = int(port)
        self.identity = identity
        self.runner = runner
        self.popen = popen

    @classmethod
    def parse(cls, spec: str, *, identity: str | None = None, **kwargs) -> "SshTransport":
        """Parse user@host[:port] into an SshTransport."""
        spec = spec.strip()
        user_host, sep, port_str = spec.rpartition(":")
        if sep and port_str.isdecimal():
            return cls(user_host, port=int(port_str), identity=identity, **kwargs)
        return cls(spec, port=22, identity=identity, **kwargs)

    def _base_ssh(self) -> list[str]:
        return _ssh_common_args(port=self.port, identity=self.identity)

    def ensure_instance(self) -> None:
        result = self.exec("echo ok", check=False, timeout=20)
        if result.returncode != 0:
            raise ManagerError(
                f"SSH target {self.target}:{self.port} unreachable: {(result.stderr or result.stdout).strip()}"
            )

    def stop_instance(self) -> None:
        # External SSH hosts / containers are managed by the caller unless torn down explicitly.
        return None

    def _run_ssh_script(self, cmd: list[str], payload: str, *, check: bool,
                        timeout: int | None, stream: bool, env: dict[str, str] | None,
                        label: str) -> CommandResult:
        if not stream:
            proc = self.runner(cmd, input=payload, capture_output=True, text=True, timeout=timeout, env=env)
            res = CommandResult(proc.returncode, proc.stdout or "", proc.stderr or "")
            if check and res.returncode != 0:
                detail = (res.stderr or res.stdout).strip()
                raise ManagerError(f"{label} failed (exit {res.returncode}): {detail}")
            return res
        proc = self.popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(payload)
        proc.stdin.close()
        captured: list[str] = []
        for line in proc.stdout:
            captured.append(line)
            print(f"      {line}", end="", flush=True)
        rc = proc.wait(timeout=timeout)
        out = "".join(captured)
        res = CommandResult(rc, out, "")
        if check and rc != 0:
            raise ManagerError(f"{label} failed (exit {rc}): {out.strip()[-1000:]}")
        return res

    def exec(self, script: str, *, env: dict[str, str] | None = None,
             check: bool = True, timeout: int | None = None, stream: bool = False) -> CommandResult:
        payload = "set -euo pipefail\n" + _env_prefix(env) + script + "\n"
        cmd = [*self._base_ssh(), self.target, "bash", "-s"]
        return self._run_ssh_script(
            cmd, payload, check=check, timeout=timeout, stream=stream, env=None, label="remote SSH command"
        )

    def upload_bytes(self, data: bytes, remote_path: str, *, mode: int = 0o644) -> None:
        parent = shlex.quote(str(Path(remote_path).parent))
        dest = shlex.quote(remote_path)
        remote_cmd = f"mkdir -p {parent} && cat > {dest}.tmp && chmod {mode:o} {dest}.tmp && mv -f {dest}.tmp {dest}"
        cmd = [*self._base_ssh(), self.target, remote_cmd]
        proc = self.runner(cmd, input=data, capture_output=True)
        if proc.returncode != 0:
            stderr = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise ManagerError(f"SSH upload to {remote_path} failed: {stderr}")

    def open_ssh_tunnel(self, local_port: int, remote_port: int, *, log_path: Path) -> subprocess.Popen:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            *self._base_ssh(),
            "-N",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=3",
            "-L", f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
            self.target,
        ]
        with log_path.open("a", encoding="utf-8") as stream:
            return self.popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )


class ColabTransport(Transport):
    """Google Colab G4 transport backed by `colab new`, `colab ssh`, and `colab stop`."""

    kind = "colab"

    def __init__(self, session: str, *, gpu: str = "G4", colab_bin: str | None = None,
                 identity: str | None = None, reuse: bool = True,
                 runner=subprocess.run, popen=subprocess.Popen):
        if not session or any(c in session for c in " \t\n\r/"):
            raise ManagerError(f"invalid Colab session name: {session!r}")
        resolved = colab_bin or shutil.which("colab")
        if not resolved:
            raise ManagerError("`colab` CLI not found on PATH; install google-colab-cli first")
        self.session = session
        self.gpu = gpu
        self.colab_bin = str(Path(resolved).expanduser().absolute()) if "/" in resolved else resolved
        self.identity = identity
        self.reuse = reuse
        self.runner = runner
        self.popen = popen

    def _proxy_command(self) -> str:
        parts = [self.colab_bin, "ssh", "--proxy-mode", "-s", self.session]
        if self.identity:
            parts += ["-i", str(Path(self.identity).expanduser().absolute())]
        return shlex.join(parts)

    def _base_ssh(self) -> list[str]:
        return _ssh_common_args(identity=self.identity, proxy_command=self._proxy_command())

    def _clean_env(self) -> dict[str, str]:
        env = dict(os.environ)
        if env.get("PYTHON_KEYRING_BACKEND") == "keyring.backends.null.Keyring":
            env.pop("PYTHON_KEYRING_BACKEND", None)
        return env

    def session_exists(self) -> bool:
        proc = self.runner(
            [self.colab_bin, "status", "-s", self.session],
            capture_output=True, text=True, env=self._clean_env(),
        )
        return proc.returncode == 0

    def ensure_instance(self) -> None:
        if self.reuse and self.session_exists():
            return
        cmd = [self.colab_bin, "new", "-s", self.session, "--gpu", self.gpu]
        proc = self.runner(cmd, capture_output=True, text=True, env=self._clean_env())
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            raise ManagerError(f"failed to provision Colab {self.gpu} session {self.session!r}: {detail}")

    def stop_instance(self) -> None:
        proc = self.runner(
            [self.colab_bin, "stop", "-s", self.session],
            capture_output=True, text=True, env=self._clean_env(),
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            raise ManagerError(f"failed to stop Colab session {self.session!r}: {detail}")

    def exec(self, script: str, *, env: dict[str, str] | None = None,
             check: bool = True, timeout: int | None = None, stream: bool = False) -> CommandResult:
        payload = "set -euo pipefail\n" + _env_prefix(env) + script + "\n"
        cmd = [*self._base_ssh(), "root@colab", "bash", "-s"]
        clean_env = self._clean_env()
        if not stream:
            proc = self.runner(
                cmd, input=payload, capture_output=True, text=True, timeout=timeout, env=clean_env
            )
            res = CommandResult(proc.returncode, proc.stdout or "", proc.stderr or "")
            if check and res.returncode != 0:
                detail = (res.stderr or res.stdout).strip()
                raise ManagerError(f"Colab remote command failed (exit {res.returncode}): {detail}")
            return res
        proc = self.popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=clean_env,
        )
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(payload)
        proc.stdin.close()
        captured: list[str] = []
        for line in proc.stdout:
            captured.append(line)
            print(f"      {line}", end="", flush=True)
        rc = proc.wait(timeout=timeout)
        out = "".join(captured)
        res = CommandResult(rc, out, "")
        if check and rc != 0:
            raise ManagerError(f"Colab remote command failed (exit {rc}): {out.strip()[-1000:]}")
        return res

    def upload_bytes(self, data: bytes, remote_path: str, *, mode: int = 0o644) -> None:
        parent = shlex.quote(str(Path(remote_path).parent))
        dest = shlex.quote(remote_path)
        remote_cmd = f"mkdir -p {parent} && cat > {dest}.tmp && chmod {mode:o} {dest}.tmp && mv -f {dest}.tmp {dest}"
        cmd = [*self._base_ssh(), "root@colab", remote_cmd]
        proc = self.runner(cmd, input=data, capture_output=True, env=self._clean_env())
        if proc.returncode != 0:
            stderr = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise ManagerError(f"Colab upload to {remote_path} failed: {stderr}")

    def open_ssh_tunnel(self, local_port: int, remote_port: int, *, log_path: Path) -> subprocess.Popen:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            *self._base_ssh(),
            "-N",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=3",
            "-L", f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
            "root@colab",
        ]
        with log_path.open("a", encoding="utf-8") as stream:
            return self.popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
                env=self._clean_env(),
            )
