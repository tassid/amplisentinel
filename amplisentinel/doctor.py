"""Preflight environment and workspace auditor (`amplisentinel doctor`).

Checks Python bioinformatics libraries, external CLI tools (Java, Nextflow,
Docker, Podman, Colima, rclone, Rscript, git), localhost ports, disk space,
workspace YAML configs, and ledger hash-chain integrity.

Read-only by default (does not mutate ledger or state). Passing `record=True`
writes `.amplisentinel/metrics/doctor.json` and appends a `doctor_checked`
ledger event. Data only: never suggests installs, flags, or fixes.
"""

from __future__ import annotations

import importlib.metadata
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .common import sha256_file, utc_iso, write_json_atomic
from .rules import load_rules
from .runs import ConfigError, load_runs
from .workspace import Workspace

PYTHON_PACKAGES = (
    "numpy",
    "scipy",
    "pandas",
    "statsmodels",
    "scikit-bio",
    "biom-format",
    "PyYAML",
    "mcp",
)

EXTERNAL_TOOLS: tuple[tuple[str, list[str]], ...] = (
    ("java", ["java", "-version"]),
    ("nextflow", ["nextflow", "-version"]),
    ("docker", ["docker", "--version"]),
    ("podman", ["podman", "--version"]),
    ("colima", ["colima", "version"]),
    ("rclone", ["rclone", "version"]),
    ("Rscript", ["Rscript", "--version"]),
    ("git", ["git", "--version"]),
)


def _default_runner(cmd: list[str], timeout: float = 5.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        combined = (proc.stdout or "").strip() or (proc.stderr or "").strip()
        first_line = combined.splitlines()[0].strip() if combined else ""
        return int(proc.returncode), first_line
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, str(exc)


def _default_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.25)
        return sock.connect_ex((host, port)) == 0


def _check_python_packages() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pkg in PYTHON_PACKAGES:
        try:
            ver = importlib.metadata.version(pkg)
            rows.append({"package": pkg, "installed": True, "version": ver})
        except importlib.metadata.PackageNotFoundError:
            rows.append({"package": pkg, "installed": False, "version": None})
    return rows


def _check_external_tools(
    *,
    which_fn: Callable[[str], str | None],
    runner: Callable[[list[str]], tuple[int, str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, cmd in EXTERNAL_TOOLS:
        resolved = which_fn(name)
        if not resolved:
            rows.append(
                {
                    "tool": name,
                    "found": False,
                    "path": None,
                    "exit_code": None,
                    "version_line": None,
                }
            )
            continue
        rc, line = runner([resolved, *cmd[1:]])
        rows.append(
            {
                "tool": name,
                "found": True,
                "path": resolved,
                "exit_code": rc,
                "version_line": line,
            }
        )
    return rows


def _check_workspace(ws: Workspace) -> dict[str, Any]:
    v_res = ws.ledger.verify()
    entries = ws.ledger.entries()

    runs_ok = True
    runs_error: str | None = None
    runs_count = 0
    try:
        runs_cfg = load_runs(ws.runs_file)
        runs_count = len(runs_cfg)
    except ConfigError as exc:
        runs_ok = False
        runs_error = str(exc)

    rules_ok = True
    rules_error: str | None = None
    rules_groups: list[str] = []
    try:
        rules_cfg = load_rules(ws.rules_file)
        rules_groups = sorted(rules_cfg.keys())
    except ConfigError as exc:
        rules_ok = False
        rules_error = str(exc)

    usage = shutil.disk_usage(ws.root)
    return {
        "workspace": ws.name,
        "root": str(ws.root),
        "amplisentinel_yaml_exists": (ws.root / "amplisentinel.yaml").is_file(),
        "runs_yaml_valid": runs_ok,
        "runs_yaml_error": runs_error,
        "runs_configured_count": runs_count,
        "rules_yaml_valid": rules_ok,
        "rules_yaml_error": rules_error,
        "rules_groups_declared": rules_groups,
        "ledger_ok": bool(v_res.ok),
        "ledger_entries": int(v_res.entries),
        "ledger_broken_at": v_res.broken_at,
        "ledger_reason": v_res.reason,
        "ledger_head_hash": entries[-1]["hash"] if entries else None,
        "disk_total_bytes": int(usage.total),
        "disk_free_bytes": int(usage.free),
        "disk_free_gb": round(usage.free / (1024**3), 3),
    }


def run_doctor(
    ws: Workspace | None = None,
    *,
    ports: list[int] | None = None,
    record: bool = False,
    which_fn: Callable[[str], str | None] | None = None,
    runner: Callable[[list[str]], tuple[int, str]] | None = None,
    port_probe: Callable[[int], bool] | None = None,
) -> dict[str, Any]:
    """Run preflight checks on runtime, external binaries, ports, and workspace."""
    w_fn = which_fn or shutil.which
    r_fn = runner or _default_runner
    p_fn = port_probe or _default_port_in_use

    probe_ports = list(dict.fromkeys(ports or [8765, 8701]))
    if ws is not None:
        cfg_port = (ws.meta.get("run") or {}).get("weblog_port")
        if isinstance(cfg_port, int) and cfg_port not in probe_ports:
            probe_ports.append(cfg_port)

    port_rows = []
    for port in probe_ports:
        in_use = bool(p_fn(port))
        port_rows.append({"port": int(port), "host": "127.0.0.1", "in_use": in_use, "available": not in_use})

    py_pkgs = _check_python_packages()
    ext_tools = _check_external_tools(which_fn=w_fn, runner=r_fn)
    ws_check = _check_workspace(ws) if ws is not None else None

    payload: dict[str, Any] = {
        "generated_at": utc_iso(),
        "amplisentinel_version": __version__,
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
            "platform": platform.platform(),
        },
        "python_packages": py_pkgs,
        "python_packages_installed": sum(1 for p in py_pkgs if p["installed"]),
        "python_packages_total": len(py_pkgs),
        "external_tools": ext_tools,
        "external_tools_found": sum(1 for t in ext_tools if t["found"]),
        "external_tools_total": len(ext_tools),
        "ports": port_rows,
        "workspace_check": ws_check,
        "recorded": bool(record and ws is not None),
    }

    if record and ws is not None:
        out_path = ws.metrics_dir / "doctor.json"
        out_sha = write_json_atomic(out_path, payload)
        ws.ledger.append(
            "doctor_checked",
            {
                "run": "doctor",
                "python_packages_installed": payload["python_packages_installed"],
                "python_packages_total": payload["python_packages_total"],
                "external_tools_found": payload["external_tools_found"],
                "external_tools_total": payload["external_tools_total"],
                "ledger_ok": ws_check["ledger_ok"] if ws_check else None,
                "rules_yaml_valid": ws_check["rules_yaml_valid"] if ws_check else None,
                "runs_yaml_valid": ws_check["runs_yaml_valid"] if ws_check else None,
                "output": {"path": str(out_path), "sha256": out_sha},
            },
        )
        return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}

    return payload
