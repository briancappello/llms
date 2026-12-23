"""Progress- and runaway-loop-aware watchdog for multi-peer Hydra sessions.

Replaces arbitrary wall-clock "sledgehammer" timeouts with live inspection of
Hydra's ``turn-*/events.jsonl`` event stream:

* Healthy runs — even long multi-repo audits taking 45+ minutes — are allowed
  to run uninterrupted as long as peers keep making forward progress.
* Idle periods waiting for user input at the ``hydra ›`` prompt never trigger.
* True failure modes are detected quickly and deterministically:
  1. **Total stall:** Active turn produces zero ``model.response`` and zero
     non-``wait_messages`` ``tool.completed`` events for ``stall_seconds``.
  2. **Identical tool loop:** Same peer repeats the exact same non-wait tool
     name + arguments ``repeat_limit`` times in a row (or ``window_repeat_limit``
     within its last 15 calls).
  3. **2-step ping-pong cycle:** Same peer repeats ``A -> B -> A -> B``
     ``cycle_limit`` consecutive pairs on non-wait tools.
  4. **Retry / backend error storm:** Same peer hits ``retry_limit`` consecutive
     ``model.retry`` events without any ``model.response`` in between.
  5. **Degenerate max-token loop:** Same peer emits ``max_token_streak``
     consecutive completions near ``max_tokens`` (>= 28,000 tokens) with zero
     tool calls between them.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
from typing import Callable


EXEMPT_WAIT_TOOLS = frozenset({"wait_messages", "sleep"})


@dataclass
class WatchdogConfig:
    stall_seconds: float = 600.0
    repeat_limit: int = 6
    window_repeat_limit: int = 10
    window_size: int = 15
    cycle_limit: int = 4
    retry_limit: int = 8
    max_token_threshold: int = 28000
    max_token_streak: int = 4
    poll_interval: float = 2.0
    action: str = "abort"  # "abort" | "warn"


@dataclass
class WatchdogAlert:
    kind: str
    peer_id: str | None
    reason: str
    ts: float
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "peer_id": self.peer_id,
            "reason": self.reason,
            "ts": self.ts,
            "details": self.details,
        }


@dataclass
class _PeerState:
    model_requests: int = 0
    model_responses: int = 0
    tool_calls: int = 0
    in_flight: bool = False
    stopped: bool = False
    consecutive_retries: int = 0
    last_retry_error: str = ""
    high_token_no_tool_streak: int = 0
    recent_tools: deque = field(default_factory=lambda: deque(maxlen=15))
    recent_tool_labels: dict[str, str] = field(default_factory=dict)


def _tool_signature(name: str, arguments: object) -> tuple[str, str]:
    if isinstance(arguments, str):
        raw = arguments.strip()
        try:
            norm = json.dumps(json.loads(raw), sort_keys=True, separators=(",", ":"))
        except Exception:
            norm = raw
    else:
        norm = json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)
    sig = hashlib.sha256(f"{name}:{norm}".encode("utf-8")).hexdigest()[:16]
    preview = f"{name}({norm[:120]})"
    return sig, preview


class HydraProgressMonitor:
    """Stateful incremental analyzer for Hydra's ``events.jsonl`` event stream."""

    def __init__(self, config: WatchdogConfig | None = None):
        self.config = config or WatchdogConfig()
        self.turn_active: bool = False
        self.run_id: str | None = None
        self.turn_started_ts: float | None = None
        self.last_progress_ts: float | None = None
        self.total_events: int = 0
        self.total_responses: int = 0
        self.total_completion_tokens: int = 0
        self.peers: dict[str, _PeerState] = {}
        self.alerts: list[WatchdogAlert] = []
        self._alerted_keys: set[tuple[str, str | None]] = set()

    def _peer(self, pid: str) -> _PeerState:
        st = self.peers.get(pid)
        if st is None:
            st = _PeerState(recent_tools=deque(maxlen=self.config.window_size))
            self.peers[pid] = st
        return st

    def _emit(self, kind: str, peer_id: str | None, reason: str, ts: float, details: dict | None = None) -> WatchdogAlert | None:
        key = (kind, peer_id)
        if key in self._alerted_keys:
            return None
        self._alerted_keys.add(key)
        alert = WatchdogAlert(kind=kind, peer_id=peer_id, reason=reason, ts=ts, details=details or {})
        self.alerts.append(alert)
        return alert

    def _extract_peer_id(self, event: dict) -> str | None:
        data = event.get("data") or {}
        tags = data.get("tags") or {}
        pid = tags.get("peer_id") or tags.get("peer") or data.get("peer_id") or data.get("peer")
        if pid:
            return str(pid)
        call = data.get("call")
        if isinstance(call, dict):
            origin = call.get("origin")
            if isinstance(origin, dict) and origin.get("peer_id"):
                return str(origin["peer_id"])
        return None

    def process_event(self, event: dict, *, now: float | None = None) -> list[WatchdogAlert]:
        """Ingest one parsed JSON event from ``events.jsonl`` and return any new alerts."""
        ev = str(event.get("event") or "")
        data = event.get("data") or {}
        ts = float(now if now is not None else time.time())
        self.total_events += 1
        new_alerts: list[WatchdogAlert] = []

        if ev == "run.started":
            self.turn_active = True
            self.run_id = data.get("run_id")
            self.turn_started_ts = ts
            self.last_progress_ts = ts
            self.peers.clear()
            self._alerted_keys.clear()
            for pid in data.get("peers") or []:
                self._peer(str(pid))
            return new_alerts

        if ev == "run.stopped":
            self.turn_active = False
            self.last_progress_ts = ts
            for st in self.peers.values():
                st.in_flight = False
                st.stopped = True
            return new_alerts

        pid = self._extract_peer_id(event)
        if ev == "peer.started" and pid:
            self._peer(pid)
            self.last_progress_ts = ts
            return new_alerts

        if ev == "peer.stopped" and pid:
            st = self._peer(pid)
            st.in_flight = False
            st.stopped = True
            self.last_progress_ts = ts
            return new_alerts

        if ev == "model.request" and pid:
            st = self._peer(pid)
            st.model_requests += 1
            st.in_flight = True
            return new_alerts

        if ev == "model.retry" and pid:
            st = self._peer(pid)
            st.consecutive_retries += 1
            st.last_retry_error = str(data.get("error") or "")
            if st.consecutive_retries >= self.config.retry_limit:
                a = self._emit(
                    "retry_storm",
                    pid,
                    f"{pid} hit {st.consecutive_retries} consecutive model retries (last error: {st.last_retry_error!r})",
                    ts,
                    {"consecutive_retries": st.consecutive_retries, "error": st.last_retry_error},
                )
                if a:
                    new_alerts.append(a)
            return new_alerts

        if ev == "model.response" and pid:
            st = self._peer(pid)
            st.model_responses += 1
            st.in_flight = False
            st.consecutive_retries = 0
            self.total_responses += 1
            self.last_progress_ts = ts
            usage = data.get("usage") or {}
            comp_toks = int(usage.get("completion_tokens") or 0)
            self.total_completion_tokens += comp_toks
            if comp_toks >= self.config.max_token_threshold:
                st.high_token_no_tool_streak += 1
                if st.high_token_no_tool_streak >= self.config.max_token_streak:
                    a = self._emit(
                        "max_token_loop",
                        pid,
                        f"{pid} emitted {st.high_token_no_tool_streak} consecutive near-max completions (>={self.config.max_token_threshold} tokens) without tool progress",
                        ts,
                        {"streak": st.high_token_no_tool_streak, "last_completion_tokens": comp_toks},
                    )
                    if a:
                        new_alerts.append(a)
            else:
                st.high_token_no_tool_streak = 0
            return new_alerts

        if ev == "tool.started" and pid:
            st = self._peer(pid)
            call = data.get("call") or {}
            fn = call.get("function") or {}
            tname = str(fn.get("name") or "")
            targs = fn.get("arguments", "")
            st.tool_calls += 1
            if tname and tname not in EXEMPT_WAIT_TOOLS:
                st.high_token_no_tool_streak = 0
                sig, preview = _tool_signature(tname, targs)
                st.recent_tools.append(sig)
                st.recent_tool_labels[sig] = preview
                a = self._check_tool_loops(pid, st, sig, preview, ts)
                if a:
                    new_alerts.append(a)
            return new_alerts

        if ev == "tool.completed" and pid:
            tname = str(data.get("name") or "")
            if tname not in EXEMPT_WAIT_TOOLS:
                self.last_progress_ts = ts
            return new_alerts

        if ev == "message.sent":
            self.last_progress_ts = ts
            return new_alerts

        return new_alerts

    def _check_tool_loops(
        self,
        pid: str,
        st: _PeerState,
        sig: str,
        preview: str,
        ts: float,
    ) -> WatchdogAlert | None:
        hist = list(st.recent_tools)
        # 1. Exact consecutive repeat (e.g. A, A, A, A, A, A)
        consec = 0
        for item in reversed(hist):
            if item == sig:
                consec += 1
            else:
                break
        if consec >= self.config.repeat_limit:
            return self._emit(
                "tool_repeat_loop",
                pid,
                f"{pid} repeated identical tool call {consec} times in a row: {preview}",
                ts,
                {"consecutive": consec, "tool": preview},
            )

        # 2. 2-step ping-pong cycle (A, B, A, B, A, B, A, B)
        need = self.config.cycle_limit * 2
        if len(hist) >= need:
            tail = hist[-need:]
            a, b = tail[-2], tail[-1]
            if a != b and all(tail[i] == (a if i % 2 == 0 else b) for i in range(need)):
                pa = st.recent_tool_labels.get(a, a)
                pb = st.recent_tool_labels.get(b, b)
                return self._emit(
                    "tool_cycle_loop",
                    pid,
                    f"{pid} stuck in 2-step tool cycle ({self.config.cycle_limit}x): {pa} <-> {pb}",
                    ts,
                    {"cycles": self.config.cycle_limit, "tool_a": pa, "tool_b": pb},
                )

        # 3. High-frequency repetition in recent sliding window
        if len(hist) >= self.config.window_repeat_limit:
            count = hist.count(sig)
            if count >= self.config.window_repeat_limit:
                return self._emit(
                    "tool_window_loop",
                    pid,
                    f"{pid} repeated the same tool call {count}/{len(hist)} times: {preview}",
                    ts,
                    {"count": count, "window": len(hist), "tool": preview},
                )
        return None

    def check_stall(self, *, now: float | None = None) -> WatchdogAlert | None:
        if not self.turn_active or self.last_progress_ts is None:
            return None
        ts = float(now if now is not None else time.time())
        idle = ts - self.last_progress_ts
        if idle >= self.config.stall_seconds:
            in_flight = sorted(pid for pid, st in self.peers.items() if st.in_flight)
            return self._emit(
                "progress_stall",
                None,
                f"No model completion or non-wait tool progress across all peers for {int(idle)}s (in_flight={in_flight})",
                ts,
                {"idle_seconds": round(idle, 1), "in_flight": in_flight},
            )
        return None

    def snapshot(self, *, now: float | None = None) -> dict:
        ts = float(now if now is not None else time.time())
        active_c = sum(1 for st in self.peers.values() if st.in_flight)
        return {
            "updated_at": ts,
            "turn_active": self.turn_active,
            "run_id": self.run_id,
            "elapsed_seconds": round(ts - self.turn_started_ts, 1) if (self.turn_active and self.turn_started_ts) else 0.0,
            "seconds_since_progress": round(ts - self.last_progress_ts, 1) if self.last_progress_ts else 0.0,
            "active_inference_peers": active_c,
            "total_responses": self.total_responses,
            "total_completion_tokens": self.total_completion_tokens,
            "peers": {
                pid: {
                    "responses": st.model_responses,
                    "requests": st.model_requests,
                    "tools": st.tool_calls,
                    "in_flight": st.in_flight,
                    "stopped": st.stopped,
                    "consecutive_retries": st.consecutive_retries,
                }
                for pid, st in sorted(self.peers.items())
            },
            "alerts": [a.to_dict() for a in self.alerts],
        }


class HydraWatchdogThread:
    """Background watcher tailing ``<log_dir>/turn-*/events.jsonl`` for a running Hydra subprocess."""

    def __init__(
        self,
        proc: subprocess.Popen,
        log_dir: Path,
        config: WatchdogConfig | None = None,
        *,
        on_abort: Callable[[WatchdogAlert], None] | None = None,
    ):
        self.proc = proc
        self.log_dir = log_dir
        self.config = config or WatchdogConfig()
        self.monitor = HydraProgressMonitor(self.config)
        self.on_abort = on_abort
        self.triggered_alert: WatchdogAlert | None = None
        self._stop = threading.Event()
        self._file_offsets: dict[Path, int] = {}
        self._thread = threading.Thread(target=self._run, name="hydra-watchdog", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)
        self._write_status()

    def _write_status(self) -> None:
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            status_path = self.log_dir / "watchdog-status.json"
            tmp = status_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.monitor.snapshot(), indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, status_path)
        except OSError:
            pass

    def _append_alert(self, alert: WatchdogAlert) -> None:
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with (self.log_dir / "watchdog-alerts.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(alert.to_dict()) + "\n")
        except OSError:
            pass

    def _tail_files(self) -> list[WatchdogAlert]:
        new_alerts: list[WatchdogAlert] = []
        if not self.log_dir.exists():
            return new_alerts
        for path in sorted(self.log_dir.glob("turn-*/events.jsonl")):
            offset = self._file_offsets.get(path, 0)
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size < offset:
                offset = 0
            if size == offset:
                continue
            try:
                with path.open("rb") as f:
                    f.seek(offset)
                    chunk = f.read()
            except OSError:
                continue
            # Only consume complete newline-terminated JSON lines.
            last_nl = chunk.rfind(b"\n")
            if last_nl < 0:
                continue
            complete = chunk[: last_nl + 1]
            self._file_offsets[path] = offset + len(complete)
            now = time.time()
            for raw_line in complete.splitlines():
                if not raw_line.strip():
                    continue
                try:
                    ev = json.loads(raw_line.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                new_alerts.extend(self.monitor.process_event(ev, now=now))
        return new_alerts

    def _trigger_abort(self, alert: WatchdogAlert) -> None:
        self.triggered_alert = alert
        if self.on_abort:
            self.on_abort(alert)
        if self.proc.poll() is not None:
            return
        try:
            self.proc.send_signal(signal.SIGINT)
        except OSError:
            return
        # Give Hydra up to 15s to cancel/exit gracefully; escalate if truly wedged.
        for _ in range(30):
            if self.proc.poll() is not None or self._stop.is_set():
                return
            time.sleep(0.5)
        if self.proc.poll() is None:
            try:
                self.proc.terminate()
            except OSError:
                pass

    def _run(self) -> None:
        while not self._stop.is_set() and self.proc.poll() is None:
            alerts = self._tail_files()
            stall = self.monitor.check_stall()
            if stall is not None:
                alerts.append(stall)
            for alert in alerts:
                self._append_alert(alert)
                if self.config.action == "abort" and self.triggered_alert is None:
                    self._write_status()
                    self._trigger_abort(alert)
                    return
            self._write_status()
            self._stop.wait(self.config.poll_interval)
        self._tail_files()
        self._write_status()
