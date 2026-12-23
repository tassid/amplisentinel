"""Thin layer over external tools (rclone now; Nextflow, Docker and others later).

Every external call goes through `call()`. It runs the command through a
Runner, saves stdout and stderr byte for byte under .amplisentinel/logs/, and writes
one `tool_call` event to the ledger with the exact command, the tool version,
the exit code and the sha256 of both outputs. A non-zero exit also writes an
`error` event that points to the saved stderr, and raises ToolError with the
path of that file. Tests replace the Runner with a fake, so no tool is needed.
"""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..workspace import Workspace


@dataclass(frozen=True)
class CallResult:
    returncode: int
    stdout: bytes
    stderr: bytes


@dataclass(frozen=True)
class CallRecord:
    """A finished call, with the saved log files and their hashes."""

    returncode: int
    stdout: bytes
    stderr: bytes
    stdout_path: str
    stderr_path: str
    stdout_sha256: str
    stderr_sha256: str
    version: str | None


Runner = Callable[[list[str]], CallResult]


class ToolError(Exception):
    """An external tool failed. Its literal stderr is in the saved log file."""

    def __init__(self, message: str, log: dict | None = None):
        super().__init__(message)
        self.log = log


class Interrupted(KeyboardInterrupt):
    """The researcher stopped the command while an external tool was running."""

    def __init__(self, result: CallResult):
        super().__init__()
        self.result = result


# Time that a tool has to close itself after Ctrl+C. Nextflow stops its containers in it.
INTERRUPT_WAIT_S = 30.0


def _unique_file(log_dir: Path, prefix: str, suffix: str = "") -> Path:
    candidate = log_dir / f"{prefix}{suffix}"
    n = 2
    while candidate.exists():
        candidate = log_dir / f"{prefix}-{n}{suffix}"
        n += 1
    return candidate


def _unique_log_pair(log_dir: Path, stamp: str, tool_name: str) -> tuple[Path, Path]:
    out_path = log_dir / f"{stamp}-{tool_name}.stdout"
    err_path = log_dir / f"{stamp}-{tool_name}.stderr"
    n = 2
    while out_path.exists() or err_path.exists():
        out_path = log_dir / f"{stamp}-{tool_name}-{n}.stdout"
        err_path = log_dir / f"{stamp}-{tool_name}-{n}.stderr"
        n += 1
    return out_path, err_path


def save_log(ws: Workspace, label: str, data: bytes) -> dict:
    """Save bytes under .amplisentinel/logs/ and return {"path", "sha256"}."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log_dir = ws.home / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = _unique_file(log_dir, f"{stamp}-{label}")
    path.write_bytes(data)
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}


def subprocess_runner(
    argv: list[str],
    *,
    env: Mapping[str, str] | None = None,
) -> CallResult:
    """Run a real command. A missing executable is reported as exit code 127."""
    proc_env = dict(env) if env is not None else None
    try:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=proc_env)
    except OSError as exc:
        return CallResult(returncode=127, stdout=b"", stderr=str(exc).encode("utf-8"))
    try:
        out, err = proc.communicate()
    except KeyboardInterrupt:
        out, err = _close_interrupted(proc)
        raise Interrupted(CallResult(returncode=proc.returncode, stdout=out, stderr=err)) from None
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    return CallResult(returncode=proc.returncode, stdout=out, stderr=err)


def _close_interrupted(proc: subprocess.Popen) -> tuple[bytes, bytes]:
    """Wait for a tool that got the same Ctrl+C. It is only killed if it does not end."""
    for stop, wait_s in ((None, INTERRUPT_WAIT_S), (proc.terminate, 5.0), (proc.kill, 5.0)):
        if stop is not None:
            stop()
        try:
            return proc.communicate(timeout=wait_s)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            continue
    proc.wait()
    return b"", b""  # another process still holds the output of the tool


def make_subprocess_runner(env: Mapping[str, str] | None = None) -> Runner:
    """Build a Runner that executes subprocesses with an explicit environment."""
    if env is None:
        return subprocess_runner
    frozen_env = dict(env)

    def _run(argv: list[str]) -> CallResult:
        return subprocess_runner(argv, env=frozen_env)

    return _run


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tool_version(version_argv: list[str], runner: Runner) -> str | None:
    """First line of the tool's version output, or None if it does not answer.

    Nextflow prints its name alone in the first line; the line with the number is added.
    """
    res = runner(version_argv)
    if res.returncode != 0:
        return None
    lines = [ln.strip() for ln in res.stdout.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    if not lines:
        return None
    if not any(c.isdigit() for c in lines[0]):
        numbered = next((ln for ln in lines[1:] if any(c.isdigit() for c in ln)), None)
        if numbered is not None:
            return f"{lines[0]} {numbered}"
    return lines[0]


def call(
    ws: Workspace,
    argv: list[str],
    *,
    version_argv: list[str],
    runner: Runner = subprocess_runner,
    context: dict | None = None,
    check: bool = True,
) -> CallRecord:
    """Run one external command, log it, and return its record.

    When check is True (default), raises ToolError on a non-zero exit code and
    writes both `tool_call` and `error` to the ledger. When check is False,
    writes `tool_call` and returns the CallRecord even on non-zero exit.
    A tool stopped with Ctrl+C is recorded the same way, with a `reason`, and
    the interruption goes on to the caller.
    """
    ctx = dict(context or {})
    tool = argv[0]
    tool_name = Path(tool).name or "tool"
    version = tool_version(version_argv, runner)
    interrupted: Interrupted | None = None
    try:
        res = runner(argv)
    except Interrupted as exc:
        interrupted, res = exc, exc.result

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log_dir = ws.home / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    out_path, err_path = _unique_log_pair(log_dir, stamp, tool_name)
    out_path.write_bytes(res.stdout)
    err_path.write_bytes(res.stderr)

    record = CallRecord(
        returncode=res.returncode,
        stdout=res.stdout,
        stderr=res.stderr,
        stdout_path=str(out_path),
        stderr_path=str(err_path),
        stdout_sha256=_sha256(res.stdout),
        stderr_sha256=_sha256(res.stderr),
        version=version,
    )
    ws.ledger.append(
        "tool_call",
        {
            **ctx,
            "command": argv,
            "tool": tool,
            "version": version,
            "exit_code": res.returncode,
            "stdout": {"path": record.stdout_path, "sha256": record.stdout_sha256},
            "stderr": {"path": record.stderr_path, "sha256": record.stderr_sha256},
        },
    )
    if interrupted is not None:
        ws.ledger.append(
            "error",
            {
                **ctx,
                "tool": tool,
                "command": argv,
                "exit_code": res.returncode,
                "reason": "interrompido (Ctrl+C)",
                "stderr": {"path": record.stderr_path, "sha256": record.stderr_sha256},
            },
        )
        raise interrupted
    if check and res.returncode != 0:
        ws.ledger.append(
            "error",
            {
                **ctx,
                "tool": tool,
                "command": argv,
                "exit_code": res.returncode,
                "stderr": {"path": record.stderr_path, "sha256": record.stderr_sha256},
            },
        )
        raise ToolError(
            f"{tool} saiu com código {res.returncode}; "
            f"stderr literal em {record.stderr_path} (sha256 {record.stderr_sha256})",
            log={"path": record.stderr_path, "sha256": record.stderr_sha256},
        )
    return record
