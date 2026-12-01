"""Running generated scripts in a child process with a hard timeout."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

# Never hand the LLM key to generated code.
_HIDDEN_ENV = ("OPENAI_API_KEY", "OPENROUTER_API_KEY")

# Live child processes: killed by kill_all() when the agent exits, even after a crash.
_LIVE: set["Job"] = set()


def kill_all() -> None:
    for job in list(_LIVE):
        job.kill()
    _LIVE.clear()


@dataclass
class RunResult:
    exit_code: int | None
    timed_out: bool
    duration_sec: float
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


class Job:
    """A script started in the background; wait() collects it like a foreground run."""

    def __init__(self, script: Path, args: list[str], cwd: Path, timeout_sec: float, name: str) -> None:
        self.name = name
        self.timeout_sec = timeout_sec
        self.candidate = None  # set by the agent for background candidates
        self.out_path = cwd / f"{name}.stdout.txt"
        self.err_path = cwd / f"{name}.stderr.txt"
        env = {k: v for k, v in os.environ.items() if k not in _HIDDEN_ENV}
        env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
        self._out = self.out_path.open("w", encoding="utf-8")
        self._err = self.err_path.open("w", encoding="utf-8")
        self.started = time.monotonic()
        self.proc = subprocess.Popen(
            [sys.executable, "-u", str(script), *args],
            cwd=cwd,
            env=env,
            stdout=self._out,
            stderr=self._err,
            start_new_session=True,  # so a timeout kills the whole process group
        )
        _LIVE.add(self)
        log.info("started %s (pid %s, timeout %.0fs)", name, self.proc.pid, timeout_sec)

    def done(self) -> bool:
        return self.proc.poll() is not None

    def wait(self, max_wait_sec: float | None = None) -> RunResult:
        remaining = self.timeout_sec - (time.monotonic() - self.started)
        if max_wait_sec is not None:
            remaining = min(remaining, max_wait_sec)
        timed_out = False
        try:
            self.proc.wait(timeout=max(0.0, remaining))
        except subprocess.TimeoutExpired:
            timed_out = True
            self.kill()
        _LIVE.discard(self)
        self._out.close()
        self._err.close()
        duration = time.monotonic() - self.started
        result = RunResult(
            exit_code=self.proc.returncode,
            timed_out=timed_out,
            duration_sec=duration,
            stdout=_read(self.out_path),
            stderr=_read(self.err_path),
        )
        log.info("%s finished: exit=%s timed_out=%s %.0fs", self.name, result.exit_code, timed_out, duration)
        return result

    def kill(self) -> None:
        _LIVE.discard(self)
        if self.proc.poll() is not None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(timeout=10)
        except (subprocess.TimeoutExpired, ProcessLookupError, PermissionError):
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            self.proc.wait()


def run(script: Path, args: list[str], cwd: Path, timeout_sec: float, name: str) -> RunResult:
    return Job(script, args, cwd, timeout_sec, name).wait()


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def tail(text: str, limit: int = 6000) -> str:
    """Keep the head and the end of long logs; tracebacks live at the end."""
    if len(text) <= limit:
        return text
    head = limit // 4
    return f"{text[:head]}\n...[{len(text) - limit} chars cut]...\n{text[-(limit - head):]}"
