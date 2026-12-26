"""Local browser interface for one workspace.

`amplisentinel ui` serves pages on 127.0.0.1 only. Pages show the same data as
`amplisentinel show` and the MCP server (values, states, paths, sha256). Buttons run
the same `amplisentinel` commands as the terminal, one at a time, in a separate
process, so every refusal and every ledger event is identical to the CLI.

Safety:
- binds to 127.0.0.1 only and rejects any Host header other than
  127.0.0.1:<port> or localhost:<port> (DNS rebinding);
- every POST needs a random token created when the server starts, and a
  matching Origin when the browser sends one (cross site requests);
- run names must exist in the workspace, so no value reaches the command line
  as an option;
- each command is recorded in the ledger (`ui_command`, `ui_command_finished`)
  with the literal argv, the exit code and the sha256 of its output log.

Nothing here interprets results or recommends a next step.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import math
import os
import re
import secrets
import shlex
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

from . import __version__, listen, report, steps, watch
from . import queries as q
from .choices import (
    DIFF_PREVALENCE_DEPTH_COVARIATES,
    DIVERSITY_ALPHA_EXTRA,
    TAXONOMY_RANKS,
)
from .common import utc_iso
from .ext import INTERRUPT_WAIT_S
from .nextflow_log import pipeline_errors, pipeline_warnings
from .run import settings
from .runs import ConfigError
from .state import by_hand
from .watch_files import load_config, table_path
from .workspace import Workspace

DEFAULT_PORT = 8800
HOST = "127.0.0.1"

# Workspace level buttons: label, argv after `amplisentinel -w <ws>`.
WS_ACTIONS: dict[str, tuple[str, list[str]]] = {
    "init": ("init", ["init"]),
    "inventory": ("inventory", ["inventory"]),
    "inventory-drive": ("inventory --drive", ["inventory", "--drive"]),
    "verify": ("verify", ["verify"]),
    "report": ("report", ["report"]),
    "merge": ("merge", ["merge"]),
}

# Workspace level bioinformatics buttons (zero path args needed).
BIOINFO_WS_ACTIONS: dict[str, tuple[str, list[str]]] = {
    "region-compat": ("region-compat", ["region-compat"]),
    "refdb-verify": ("refdb verify", ["refdb", "verify"]),
    "asv-search": ("asv-search", ["asv-search"]),
    "ml-audit": ("ml-audit", ["ml-audit"]),
    "doctor-record": ("doctor --record", ["doctor", "--record"]),
    "bundle": ("bundle (RO-Crate)", ["bundle"]),
}

# Run level buttons: label, argv with {run} replaced by the run name.
RUN_ACTIONS: dict[str, tuple[str, list[str]]] = {
    "fetch": ("fetch", ["fetch", "{run}"]),
    "run": ("run (pipeline da corrida)", ["run", "{run}"]),
    "run-deblur": ("run --denoiser deblur", ["run", "{run}", "--denoiser", "deblur"]),
    "measure": ("measure", ["measure", "{run}"]),
    "decontam": ("decontam", ["decontam", "{run}"]),
    "publish": ("publish", ["publish", "{run}"]),
    "clean": ("clean", ["clean", "{run}"]),
}

BIOINFO_MIXS_PACKAGES = (
    "none",
    "mimarks-survey",
    "mimarks-soil",
    "mimarks-human",
)
BIOINFO_BETA_METRICS = ("braycurtis", "jaccard", "sorensen", "aitchison")
BIOINFO_ZERO_METHODS = ("pseudocount", "multi_replace")
BIOINFO_TAX_SCHEMES = ("none", "silva", "gtdb", "ncbi")
BIOINFO_PERMDISP_CENTERS = ("median", "centroid")
_PIPELINE_DB_RE = re.compile(r"[A-Za-z0-9_][\w.-]*(/[A-Za-z0-9_][\w.-]*)?", re.ASCII)
SUBMISSION_TEXT_FIELDS = (
    "study_accession", "organism", "platform", "instrument", "library_strategy", "library_source", "library_selection",
)
_COL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")



def _mascot_data_uri() -> str:
    path = Path(__file__).with_name("assets") / "mascote.svg"
    if not path.exists():
        return ""
    return "data:image/svg+xml;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


MASCOT = _mascot_data_uri()

FETCH_SOURCES = ("auto", "drive", "ena")


class UiRefused(Exception):
    pass


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _json(value: Any) -> str:
    return _esc(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def _source(src: dict | None) -> str:
    if not src:
        return ""
    if not src.get("exists", True):
        return f'<p class="src">fonte: <code>{_esc(src.get("path"))}</code> (não existe)</p>'
    sha = src.get("sha256") or ""
    return f'<p class="src">fonte: <code>{_esc(src.get("path"))}</code> sha256=<code>{_esc(sha[:16])}</code></p>'


# --------------------------------------------------------------------- jobs


@dataclass
class Job:
    id: str
    argv: list[str]
    log_path: Path
    started: str
    status: str = "running"  # running, finished
    exit_code: int | None = None
    finished: str | None = None
    log_sha256: str | None = None
    proc: Any = field(default=None, repr=False)


def default_launcher(argv: list[str], log_path: Path) -> subprocess.Popen:
    """Start one command. It has its own session, so closing the terminal window does not stop it."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    fh = log_path.open("wb")
    try:
        return subprocess.Popen(
            [sys.executable, "-m", "amplisentinel.cli", *argv],
            stdout=fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
    finally:
        fh.close()


def interrupt_process(proc: subprocess.Popen) -> None:
    """The same as Ctrl+C in the terminal: every process of the command gets it."""
    if proc.poll() is not None:
        return
    if not hasattr(os, "killpg"):
        proc.terminate()
        return
    try:
        os.killpg(proc.pid, signal.SIGINT)
    except ProcessLookupError:
        pass


class JobManager:
    """Runs one `amplisentinel` command at a time for one workspace."""

    def __init__(self, ws: Workspace, launcher: Callable[[list[str], Path], Any] = default_launcher):
        self.ws = ws
        self.launcher = launcher
        self.jobs: list[Job] = []
        self.lock = threading.Lock()
        self.dir = ws.home / "ui" / "jobs"

    def running(self) -> Job | None:
        with self.lock:
            return next((j for j in self.jobs if j.status == "running"), None)

    def get(self, job_id: str) -> Job | None:
        with self.lock:
            return next((j for j in self.jobs if j.id == job_id), None)

    def start(self, args: list[str]) -> Job:
        with self.lock:
            busy = next((j for j in self.jobs if j.status == "running"), None)
            if busy is not None:
                raise UiRefused(f"já existe um comando em execução: {busy.id} ({' '.join(busy.argv)})")
            self.dir.mkdir(parents=True, exist_ok=True)
            job_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{len(self.jobs) + 1:03d}"
            argv = ["-w", str(self.ws.root), *args]
            log_path = self.dir / f"{job_id}.log"
            job = Job(id=job_id, argv=argv, log_path=log_path, started=utc_iso())
            self.ws.ledger.append(
                "ui_command",
                {"job": job_id, "argv": ["amplisentinel", *argv], "log": str(log_path), "run": _run_of(args)},
                actor="human",
            )
            job.proc = self.launcher(argv, log_path)
            self.jobs.append(job)
        threading.Thread(target=self._wait, args=(job,), daemon=True).start()
        return job

    def _wait(self, job: Job) -> None:
        code = job.proc.wait()
        sha = hashlib.sha256(job.log_path.read_bytes()).hexdigest() if job.log_path.exists() else None
        with self.lock:
            self.ws.ledger.append(
                "ui_command_finished",
                {
                    "job": job.id,
                    "argv": ["amplisentinel", *job.argv],
                    "exit_code": code,
                    "log": {"path": str(job.log_path), "sha256": sha},
                    "run": _run_of(job.argv[2:]),
                },
            )
            job.exit_code = code
            job.log_sha256 = sha
            job.finished = utc_iso()
            job.status = "finished"

    def wait_all(self, timeout: float = 30.0) -> None:
        """Used by tests: block until no job is running."""
        end = time.monotonic() + timeout
        while self.running() is not None and time.monotonic() < end:
            time.sleep(0.05)


def _run_of(args: list[str]) -> str | None:
    if args and args[0] in {
        "fetch", "run", "measure", "decontam", "publish", "clean", "move", "decide",
        "primers", "qc-profile",
    }:
        return args[1] if len(args) > 1 else None
    return None


# ---------------------------------------------------------------- commands


def _ws_relative_file(ws: Workspace, raw: str, label: str) -> str:
    rel = (raw or "").strip()
    if not rel or rel.startswith("-") or "\x00" in rel:
        raise UiRefused(f"{label} inválido: {raw!r}")
    p = Path(rel)
    if p.is_absolute():
        raise UiRefused(f"{label} deve ser caminho relativo ao workspace: {rel}")
    root = ws.root.resolve()
    resolved = (ws.root / p).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise UiRefused(f"{label} fora do workspace: {rel}") from None
    if not resolved.is_file():
        raise UiRefused(f"{label} não encontrado no workspace: {rel}")
    return str(resolved)


def _ws_relative_dir(ws: Workspace, raw: str, label: str) -> str:
    rel = (raw or "").strip()
    if not rel or rel.startswith("-") or "\x00" in rel or Path(rel).is_absolute():
        raise UiRefused(f"{label} deve ser uma pasta dentro do workspace: {raw!r}")
    resolved = (ws.root / rel).resolve()
    if not resolved.is_relative_to(ws.root.resolve()):
        raise UiRefused(f"{label} fora do workspace: {rel}")
    if not resolved.is_dir():
        raise UiRefused(f"{label} não é uma pasta do workspace: {rel}")
    return str(resolved)


def _declared_library(form: dict[str, str]) -> list[str]:
    """What the researcher states about the sequencing. An empty field adds no option."""
    args: list[str] = []
    for name in SUBMISSION_TEXT_FIELDS:
        text = (form.get(name) or "").strip()
        if not text:
            continue
        if len(text) > 200 or text.startswith("-") or not text.isprintable():
            raise UiRefused(f"{name} inválido: {text[:200]!r}")
        args += ["--" + name.replace("_", "-"), text]
    return args


def _safe_int(raw: str, label: str, *, lo: int, hi: int, default: int | None = None) -> int:
    s = (raw or "").strip()
    if not s:
        if default is not None:
            return default
        raise UiRefused(f"{label} obrigatório")
    try:
        val = int(s)
    except ValueError:
        raise UiRefused(f"{label} deve ser inteiro: {raw!r}") from None
    if val < lo or val > hi:
        raise UiRefused(f"{label} fora do intervalo [{lo}, {hi}]: {val}")
    return val


def _safe_float(raw: str, label: str, *, lo: float, hi: float, default: float | None = None) -> float:
    s = (raw or "").strip()
    if not s:
        if default is not None:
            return default
        raise UiRefused(f"{label} obrigatório")
    try:
        val = float(s)
    except ValueError:
        raise UiRefused(f"{label} deve ser numérico: {raw!r}") from None
    # NaN fails every comparison, so `val < lo or val > hi` alone lets it through.
    if not math.isfinite(val):
        raise UiRefused(f"{label} precisa ser um número finito: {raw!r}")
    if val < lo or val > hi:
        raise UiRefused(f"{label} fora do intervalo [{lo}, {hi}]: {val}")
    return val


def _safe_col(raw: str, label: str, *, default: str | None = None) -> str:
    s = (raw or "").strip()
    if not s:
        if default is not None:
            return default
        raise UiRefused(f"{label} obrigatório")
    if not _COL_NAME_RE.match(s):
        raise UiRefused(f"{label} inválido: {raw!r}")
    return s


def _safe_col_list(raw: str, label: str, *, default: str) -> str:
    s = (raw or "").strip() or default
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise UiRefused(f"{label} obrigatório")
    for p in parts:
        if not _COL_NAME_RE.match(p):
            raise UiRefused(f"{label} contém coluna inválida: {p!r}")
    return ",".join(parts)


def build_args(ws: Workspace, action: str, form: dict[str, str]) -> list[str]:
    """Translate one form into argv. Raises UiRefused for anything not allowed."""
    known = set(ws.state.all()) | set(ws.configured_runs())
    if action in WS_ACTIONS:
        return list(WS_ACTIONS[action][1])
    if action in BIOINFO_WS_ACTIONS:
        return list(BIOINFO_WS_ACTIONS[action][1])
    if action == "watch-add":
        folder = (form.get("folder") or "").strip()
        if "\x00" in folder or not Path(folder).expanduser().is_absolute() or not Path(folder).expanduser().is_dir():
            raise UiRefused(f"pasta não encontrada; escreva o caminho completo: {folder!r}")
        run = form.get("run") or ""
        if run and run not in ws.configured_runs():
            raise UiRefused(f"corrida desconhecida: {run}")
        return ["watch", f"--add={folder}", *(["--run", run] if run else [])]
    if action == "watch-remove":
        folder = form.get("folder") or ""
        if folder not in [str(f.path) for f in load_config(ws).folders]:
            raise UiRefused(f"a pasta não está na lista do vigia: {folder!r}")
        return ["watch", f"--remove={folder}"]
    if action == "validate-metadata":
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        mixs = form.get("mixs_package", "none")
        if mixs not in BIOINFO_MIXS_PACKAGES:
            raise UiRefused(f"mixs_package inválido: {mixs}")
        return ["validate-metadata", "--metadata", meta_p, "--mixs-package", mixs]
    if action == "confounders":
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        target = _safe_col(form.get("target_col", ""), "target_col", default="diagnosis")
        batches = _safe_col_list(form.get("batch_cols", ""), "batch_cols", default="study")
        args = ["confounders", "--metadata", meta_p, "--target-col", target, "--batch-cols", batches]
        if (form.get("numeric_cols") or "").strip():
            nums = _safe_col_list(form.get("numeric_cols", ""), "numeric_cols", default="")
            args += ["--numeric-cols", nums]
        return args
    if action == "taxonomy-check":
        tax_p = _ws_relative_file(ws, form.get("taxonomy", ""), "taxonomy")
        scheme = form.get("target_scheme", "none")
        if scheme not in BIOINFO_TAX_SCHEMES:
            raise UiRefused(f"target_scheme inválido: {scheme}")
        return ["taxonomy-check", "--taxonomy", tax_p, "--target-scheme", scheme]
    if action == "clr":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        prev = _safe_float(form.get("min_prevalence", ""), "min_prevalence", lo=0.0, hi=1.0, default=0.1)
        zm = form.get("zero_method", "pseudocount")
        if zm not in BIOINFO_ZERO_METHODS:
            raise UiRefused(f"zero_method inválido: {zm}")
        return ["clr", "--table", tbl_p, "--min-prevalence", str(prev), "--zero-method", zm]
    if action == "alpha":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        depth = _safe_int(form.get("depth", ""), "depth", lo=0, hi=10_000_000, default=0)
        iters = _safe_int(form.get("iterations", ""), "iterations", lo=1, hi=500, default=10)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        extra = [m for m in DIVERSITY_ALPHA_EXTRA if form.get(m) == "yes"]
        return ["alpha", "--table", tbl_p, "--depth", str(depth), "--iterations", str(iters), "--seed", str(seed),
                *(["--extra", *extra] if extra else [])]
    if action == "alpha-lmm":
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        preds = _safe_col_list(form.get("predictors", ""), "predictors", default="")
        group = _safe_col(form.get("group_col", ""), "group_col", default="study")
        args = ["alpha-lmm", "--metadata", meta_p, "--predictors", preds, "--group-col", group]
        if (form.get("alpha_table") or "").strip():
            args += ["--alpha-table", _ws_relative_file(ws, form.get("alpha_table", ""), "alpha_table")]
        return args
    if action == "rarefaction-curve":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        steps = _safe_int(form.get("steps", ""), "steps", lo=2, hi=200, default=10)
        iters = _safe_int(form.get("iterations", ""), "iterations", lo=1, hi=500, default=10)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        return [
            "rarefaction-curve", "--table", tbl_p, "--steps", str(steps),
            "--iterations", str(iters), "--seed", str(seed),
        ]
    if action == "meta-effect":
        eff_p = _ws_relative_file(ws, form.get("effects_table", ""), "effects_table")
        min_st = _safe_int(form.get("min_studies", ""), "min_studies", lo=2, hi=1000, default=2)
        return ["meta-effect", "--effects-table", eff_p, "--min-studies", str(min_st)]
    if action == "phylo":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        tree_p = _ws_relative_file(ws, form.get("tree", ""), "tree")
        depth = _safe_int(form.get("depth", ""), "depth", lo=0, hi=10_000_000, default=0)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        args = ["phylo", "--table", tbl_p, "--tree", tree_p, "--depth", str(depth), "--seed", str(seed)]
        if form.get("prune_missing") == "yes":
            args.append("--prune-missing")
        if form.get("midpoint_root") == "yes":
            args.append("--midpoint-root")
        return args
    if action == "seq-qc":
        fa_p = _ws_relative_file(ws, form.get("fasta", ""), "fasta")
        hp = _safe_int(form.get("homopolymer_min", ""), "homopolymer_min", lo=2, hi=100, default=6)
        return ["seq-qc", "--fasta", fa_p, "--homopolymer-min", str(hp)]
    if action == "mixs-export":
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        pkg = form.get("package", "mimarks-survey")
        if pkg not in ("mimarks-survey", "mimarks-soil", "mimarks-human"):
            raise UiRefused(f"pacote MIxS inválido: {pkg}")
        layout = form.get("layout", "paired")
        if layout not in ("paired", "single"):
            raise UiRefused(f"layout inválido: {layout}")
        args = ["mixs-export", "--metadata", meta_p, "--package", pkg, "--layout", layout]
        if (form.get("fastq_dir") or "").strip():
            args += ["--fastq-dir", _ws_relative_dir(ws, form["fastq_dir"], "fastq_dir")]
        return args + _declared_library({k: v for k, v in form.items() if k != "study_accession"})
    if action == "metadata-reconcile":
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        args = ["metadata-reconcile", "--metadata", meta_p]
        if (form.get("ena_table") or "").strip():
            args += ["--ena-table", _ws_relative_file(ws, form.get("ena_table", ""), "ena_table")]
        return args
    if action == "cooccurrence-compare":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        group = _safe_col(form.get("group_col", ""), "group_col", default="diagnosis")
        perms = _safe_int(form.get("permutations", ""), "permutations", lo=19, hi=2000, default=99)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        return [
            "cooccurrence-compare", "--table", tbl_p, "--metadata", meta_p,
            "--group-col", group, "--permutations", str(perms), "--seed", str(seed),
        ]
    if action == "beta":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        metric = form.get("metric", "braycurtis")
        if metric not in BIOINFO_BETA_METRICS:
            raise UiRefused(f"métrica beta inválida: {metric}")
        depth = _safe_int(form.get("depth", ""), "depth", lo=0, hi=10_000_000, default=0)
        iters = _safe_int(form.get("iterations", ""), "iterations", lo=1, hi=500, default=10)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        return [
            "beta", "--table", tbl_p, "--metric", metric,
            "--depth", str(depth), "--iterations", str(iters), "--seed", str(seed),
            *(["--relative"] if form.get("relative") == "yes" else []),
        ]
    if action == "permdisp":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        group = _safe_col(form.get("group_col", ""), "group_col", default="diagnosis")
        metric = form.get("metric", "braycurtis")
        if metric not in BIOINFO_BETA_METRICS:
            raise UiRefused(f"métrica permdisp inválida: {metric}")
        center = form.get("center", "median")
        if center not in BIOINFO_PERMDISP_CENTERS:
            raise UiRefused(f"center inválido: {center}")
        perms = _safe_int(form.get("permutations", ""), "permutations", lo=9, hi=99999, default=999)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        args = [
            "permdisp", "--table", tbl_p, "--metadata", meta_p,
            "--group-col", group, "--metric", metric, "--center", center,
            "--permutations", str(perms), "--seed", str(seed),
        ]
        if (form.get("strata_col") or "").strip():
            args += ["--strata-col", _safe_col(form.get("strata_col", ""), "strata_col")]
        if form.get("pairwise") == "yes":
            args.append("--pairwise")
        return args
    if action == "bio-export":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        fmt_raw = (form.get("formats") or "biom,phyloseq,anndata").strip()
        fmts = [f.strip() for f in fmt_raw.split(",") if f.strip()]
        if not fmts or any(f not in ("biom", "phyloseq", "anndata") for f in fmts):
            raise UiRefused(f"formatos inválidos: {fmt_raw}")
        args = ["bio-export", "--table", tbl_p, "--formats", ",".join(fmts)]
        if (form.get("metadata") or "").strip():
            args += ["--metadata", _ws_relative_file(ws, form.get("metadata", ""), "metadata")]
        if (form.get("taxonomy") or "").strip():
            args += ["--taxonomy", _ws_relative_file(ws, form.get("taxonomy", ""), "taxonomy")]
        return args
    if action == "db-rda":
        dist_p = _ws_relative_file(ws, form.get("dist", ""), "dist")
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        cons_raw = (form.get("constraints") or "").strip()
        cons = [_safe_col(c, "constraints") for c in cons_raw.split(",") if c.strip()]
        if not cons:
            raise UiRefused("constraints obrigatório")
        perms = _safe_int(form.get("permutations", ""), "permutations", lo=19, hi=99999, default=199)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        args = [
            "db-rda", "--dist", dist_p, "--metadata", meta_p,
            "--constraints", ",".join(cons), "--permutations", str(perms), "--seed", str(seed),
        ]
        if (form.get("condition") or "").strip():
            cond = [_safe_col(c, "condition") for c in form.get("condition", "").split(",") if c.strip()]
            args += ["--condition", ",".join(cond)]
        return args
    if action == "mantel":
        da_p = _ws_relative_file(ws, form.get("dist_a", ""), "dist_a")
        db_p = _ws_relative_file(ws, form.get("dist_b", ""), "dist_b")
        method = form.get("method", "spearman")
        if method not in ("pearson", "spearman"):
            raise UiRefused(f"método mantel inválido: {method}")
        perms = _safe_int(form.get("permutations", ""), "permutations", lo=19, hi=99999, default=199)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        return [
            "mantel", "--dist-a", da_p, "--dist-b", db_p,
            "--method", method, "--permutations", str(perms), "--seed", str(seed),
        ]
    if action == "longitudinal":
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        subj = _safe_col(form.get("subject_col", ""), "subject_col", default="subject")
        tcol = _safe_col(form.get("time_col", ""), "time_col", default="time")
        tord_raw = (form.get("time_order") or "").strip()
        tord = [_safe_col(t, "time_order") for t in tord_raw.split(",") if t.strip()]
        if len(tord) < 2:
            raise UiRefused("time_order precisa de >= 2 tempos")
        args = [
            "longitudinal", "--metadata", meta_p,
            "--subject-col", subj, "--time-col", tcol, "--time-order", ",".join(tord),
        ]
        if (form.get("metrics_tsv") or "").strip():
            args += ["--metrics-tsv", _ws_relative_file(ws, form.get("metrics_tsv", ""), "metrics_tsv")]
        elif (form.get("table") or "").strip():
            args += ["--table", _ws_relative_file(ws, form.get("table", ""), "table")]
        else:
            raise UiRefused("longitudinal exige metrics_tsv ou table")
        return args
    if action == "decontam-py":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        method = form.get("method", "auto")
        if method not in ("auto", "frequency", "prevalence", "combined", "minimum", "either", "both"):
            raise UiRefused(f"método decontam-py inválido: {method}")
        args = ["decontam-py", "--table", tbl_p, "--metadata", meta_p, "--method", method]
        if (form.get("neg_col") or "").strip():
            args += ["--neg-col", _safe_col(form.get("neg_col", ""), "neg_col")]
        if (form.get("neg_value") or "").strip():
            vals = [_safe_col(v, "neg_value") for v in form.get("neg_value", "").split(",") if v.strip()]
            if vals:
                args += ["--neg-value", ",".join(vals)]
        if (form.get("conc_col") or "").strip():
            args += ["--conc-col", _safe_col(form.get("conc_col", ""), "conc_col")]
        if (form.get("batch_col") or "").strip():
            args += ["--batch-col", _safe_col(form.get("batch_col", ""), "batch_col")]
        if (form.get("threshold") or "").strip():
            thr = _safe_float(form.get("threshold", ""), "threshold", lo=0.0001, hi=1.0, default=0.1)
            args += ["--threshold", str(thr)]
        return args
    if action == "collapse-taxa":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        tax_p = _ws_relative_file(ws, form.get("taxonomy", ""), "taxonomy")
        rank = (form.get("rank") or "genus").strip().lower()
        if rank not in ("domain", "kingdom", "phylum", "class", "order", "family", "genus", "species"):
            raise UiRefused(f"rank inválido: {rank}")
        umode = (form.get("unclassified_mode") or "ancestor").strip()
        if umode not in ("ancestor", "merge_all", "drop"):
            raise UiRefused(f"unclassified_mode inválido: {umode}")
        return [
            "collapse-taxa", "--table", tbl_p, "--taxonomy", tax_p,
            "--rank", rank, "--unclassified-mode", umode,
        ]
    if action == "profile-table":
        run, rank, db = form.get("run") or "", form.get("rank") or "", (form.get("db") or "").strip()
        if run not in known:
            raise UiRefused(f"corrida desconhecida: {run}")
        if rank not in TAXONOMY_RANKS:
            raise UiRefused(f"rank inválido: {rank}")
        if db and not _PIPELINE_DB_RE.fullmatch(db):
            raise UiRefused(f"banco inválido: {db!r}")
        return ["profile-table", "--run", run, "--rank", rank, *([f"--db={db}"] if db else [])]
    if action == "plasmids":
        run, assembler = form.get("run") or "", (form.get("assembler") or "").strip()
        if run not in known:
            raise UiRefused(f"corrida desconhecida: {run}")
        if assembler and not re.fullmatch(r"[A-Za-z0-9]+", assembler):
            raise UiRefused(f"montador inválido: {assembler!r}")
        return ["plasmids", "--run", run, *([f"--assembler={assembler}"] if assembler else [])]
    if action == "core-microbiome":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        cprev = _safe_float(form.get("core_prevalence", ""), "core_prevalence", lo=0.0, hi=1.0, default=0.8)
        cdet = _safe_float(form.get("core_detection", ""), "core_detection", lo=0.0, hi=1.0, default=0.001)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        args = [
            "core-microbiome", "--table", tbl_p,
            "--core-prevalence", str(cprev), "--core-detection", str(cdet), "--seed", str(seed),
        ]
        if (form.get("metadata") or "").strip() and (form.get("group_col") or "").strip():
            args += [
                "--metadata", _ws_relative_file(ws, form.get("metadata", ""), "metadata"),
                "--group-col", _safe_col(form.get("group_col", ""), "group_col"),
            ]
        return args
    if action == "batch-audit":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        bcol = _safe_col(form.get("batch_col", ""), "batch_col", default="study")
        adj = (form.get("adjust") or "none").strip()
        if adj not in ("none", "clr_center", "clr_zscore"):
            raise UiRefused(f"adjust inválido: {adj}")
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        args = [
            "batch-audit", "--table", tbl_p, "--metadata", meta_p,
            "--batch-col", bcol, "--adjust", adj, "--seed", str(seed),
        ]
        if (form.get("target_col") or "").strip():
            args += ["--target-col", _safe_col(form.get("target_col", ""), "target_col")]
        return args
    if action == "community-types":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        metric = (form.get("metric") or "jsd").strip()
        if metric not in ("jsd", "braycurtis", "jaccard", "aitchison"):
            raise UiRefused(f"métrica inválida: {metric}")
        method = (form.get("method") or "pam").strip()
        if method not in ("pam", "ward", "average", "both"):
            raise UiRefused(f"método inválido: {method}")
        kr = (form.get("k_range") or "2..5").strip()
        if not all(c in "0123456789.," for c in kr) or not kr:
            raise UiRefused(f"k_range inválido: {kr}")
        boots = _safe_int(form.get("bootstraps", ""), "bootstraps", lo=0, hi=500, default=30)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        return [
            "community-types", "--table", tbl_p, "--metric", metric, "--method", method,
            "--k-range", kr, "--bootstraps", str(boots), "--seed", str(seed),
        ]
    if action == "biomarker-eval":
        pred_p = _ws_relative_file(ws, form.get("predictions", ""), "predictions")
        ycol = _safe_col(form.get("y_true_col", ""), "y_true_col", default="y_true")
        pcol = _safe_col(form.get("y_prob_col", ""), "y_prob_col", default="y_prob")
        boots = _safe_int(form.get("bootstraps", ""), "bootstraps", lo=0, hi=2000, default=200)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        args = [
            "biomarker-eval", "--predictions", pred_p,
            "--y-true-col", ycol, "--y-prob-col", pcol,
            "--bootstraps", str(boots), "--seed", str(seed),
        ]
        if (form.get("study_col") or "").strip():
            args += ["--study-col", _safe_col(form.get("study_col", ""), "study_col")]
        return args
    if action == "pathway-enrich":
        st_p = _ws_relative_file(ws, form.get("stats", ""), "stats")
        mode = (form.get("mode") or "both").strip()
        if mode not in ("ora", "rank", "both"):
            raise UiRefused(f"modo pathway-enrich inválido: {mode}")
        lib = (form.get("library") or "all_builtin").strip()
        if lib not in (
            "all_builtin", "kegg_nitrogen", "kegg_sulfur", "kegg_carbon",
            "kegg_scfa", "kegg_plastic_degradation", "none",
        ):
            raise UiRefused(f"biblioteca inválida: {lib}")
        qthr = _safe_float(form.get("q_threshold", ""), "q_threshold", lo=0.0001, hi=1.0, default=0.05)
        args = [
            "pathway-enrich", "--stats", st_p, "--mode", mode,
            "--library", lib, "--q-threshold", str(qthr),
        ]
        for col in ("score_col", "q_col"):
            if (form.get(col) or "").strip():
                args += ["--" + col.replace("_", "-"), _safe_col(form.get(col, ""), col)]
        if (form.get("gmt") or "").strip():
            args += ["--gmt", _ws_relative_file(ws, form.get("gmt", ""), "gmt")]
        if (form.get("gene_sets") or "").strip():
            args += ["--gene-sets", _ws_relative_file(ws, form.get("gene_sets", ""), "gene_sets")]
        return args
    if action == "assembly":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        nreps = _safe_int(form.get("null_reps", ""), "null_reps", lo=9, hi=999, default=99)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        args = ["assembly", "--table", tbl_p, "--null-reps", str(nreps), "--seed", str(seed)]
        if (form.get("tree") or "").strip():
            args += ["--tree", _ws_relative_file(ws, form.get("tree", ""), "tree")]
        if form.get("prune_missing") == "yes":
            args.append("--prune-missing")
        if form.get("midpoint_root") == "yes":
            args.append("--midpoint-root")
        return args
    if action == "sensitivity":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        gcol = _safe_col(form.get("group_col", ""), "group_col")
        prevs = (form.get("prevalences") or "0.0,0.05,0.1,0.2").strip()
        pcs = (form.get("pseudocounts") or "0.1,0.5,1.0").strip()
        perms = _safe_int(form.get("permutations", ""), "permutations", lo=19, hi=1999, default=199)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        if not re.match(r"^[0-9., ]+$", prevs):
            raise UiRefused("prevalences inválido")
        if not re.match(r"^[0-9., ]+$", pcs):
            raise UiRefused("pseudocounts inválido")
        args = [
            "sensitivity", "--table", tbl_p, "--metadata", meta_p, "--group-col", gcol,
            "--prevalences", prevs, "--pseudocounts", pcs,
            "--permutations", str(perms), "--seed", str(seed),
        ]
        if (form.get("depths") or "").strip():
            dep = form.get("depths", "").strip()
            if not re.match(r"^[0-9, ]+$", dep):
                raise UiRefused("depths inválido")
            args += ["--depths", dep]
        return args
    if action == "niche-audit":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        args = ["niche-audit", "--table", tbl_p, "--seed", str(seed)]
        if (form.get("metadata") or "").strip():
            args += ["--metadata", _ws_relative_file(ws, form.get("metadata", ""), "metadata")]
        if (form.get("group_col") or "").strip():
            args += ["--group-col", _safe_col(form.get("group_col", ""), "group_col")]
        if (form.get("functional_table") or "").strip():
            args += ["--functional-table", _ws_relative_file(ws, form.get("functional_table", ""), "functional_table")]
        return args
    if action == "env-gradient":
        dist_p = _ws_relative_file(ws, form.get("dist", ""), "dist")
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        ecols = [c.strip() for c in (form.get("env_cols") or "").split(",") if c.strip()]
        if not ecols:
            raise UiRefused("env_cols obrigatório")
        ecols = [_safe_col(c, "env_cols") for c in ecols]
        method = (form.get("method") or "spearman").strip()
        if method not in ("spearman", "pearson"):
            raise UiRefused(f"method inválido: {method}")
        perms = _safe_int(form.get("permutations", ""), "permutations", lo=19, hi=1999, default=199)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        return [
            "env-gradient", "--dist", dist_p, "--metadata", meta_p,
            "--env-cols", ",".join(ecols), "--method", method,
            "--permutations", str(perms), "--seed", str(seed),
        ]
    if action == "outlier-audit":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        pcs = _safe_int(form.get("pcs", ""), "pcs", lo=1, hi=50, default=5)
        args = ["outlier-audit", "--table", tbl_p, "--pcs", str(pcs)]
        if (form.get("taxonomy") or "").strip():
            args += ["--taxonomy", _ws_relative_file(ws, form.get("taxonomy", ""), "taxonomy")]
        if (form.get("metadata") or "").strip():
            args += ["--metadata", _ws_relative_file(ws, form.get("metadata", ""), "metadata")]
        if (form.get("group_col") or "").strip():
            args += ["--group-col", _safe_col(form.get("group_col", ""), "group_col")]
        return args
    if action == "source-track":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        rcol = _safe_col(form.get("role_col", ""), "role_col", default="SourceSink")
        ecol = _safe_col(form.get("env_col", ""), "env_col", default="Env")
        boots = _safe_int(form.get("bootstraps", ""), "bootstraps", lo=0, hi=500, default=50)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        return [
            "source-track", "--table", tbl_p, "--metadata", meta_p,
            "--role-col", rcol, "--env-col", ecol,
            "--bootstraps", str(boots), "--seed", str(seed),
        ]
    if action == "temporal-dynamics":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        tcol = _safe_col(form.get("time_col", ""), "time_col")
        metric = (form.get("metric") or "braycurtis").strip()
        if metric not in ("braycurtis", "aitchison", "jaccard"):
            raise UiRefused(f"metric inválido: {metric}")
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        args = [
            "temporal-dynamics", "--table", tbl_p, "--metadata", meta_p,
            "--time-col", tcol, "--metric", metric, "--seed", str(seed),
        ]
        if (form.get("subject_col") or "").strip():
            args += ["--subject-col", _safe_col(form.get("subject_col", ""), "subject_col")]
        if (form.get("perturbation_time") or "").strip():
            pt = _safe_float(form.get("perturbation_time", ""), "perturbation_time", lo=-1e9, hi=1e9)
            args += ["--perturbation-time", str(pt)]
        return args
    if action in (
        "figure-pcoa",
        "figure-rarefaction",
        "figure-taxa-bar",
        "figure-volcano",
        "figure-heatmap",
        "figure-network",
        "figure-richness",
    ):
        subcmd = action[len("figure-"):]
        pal = (form.get("palette") or "okabe_ito").strip()
        if pal not in ("okabe_ito", "tol_bright", "viridis", "cividis"):
            raise UiRefused(f"palette inválida: {pal}")
        fmt = (form.get("format") or "both").strip()
        if fmt not in ("svg", "png", "both"):
            raise UiRefused(f"format inválido: {fmt}")
        dpi = _safe_int(form.get("dpi", ""), "dpi", lo=72, hi=1200, default=300)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        args = ["figure", subcmd, "--palette", pal, "--format", fmt, "--dpi", str(dpi), "--seed", str(seed)]
        if (form.get("prefix") or "").strip():
            args += ["--prefix", _safe_col(form.get("prefix", ""), "prefix")]
        if action == "figure-pcoa":
            if (form.get("dist") or "").strip():
                args += ["--dist", _ws_relative_file(ws, form.get("dist", ""), "dist")]
            elif (form.get("pcoa") or "").strip():
                args += ["--pcoa", _ws_relative_file(ws, form.get("pcoa", ""), "pcoa")]
            else:
                raise UiRefused("figure-pcoa exige dist ou pcoa")
            if (form.get("metadata") or "").strip():
                args += ["--metadata", _ws_relative_file(ws, form.get("metadata", ""), "metadata")]
            if (form.get("group_col") or "").strip():
                args += ["--group-col", _safe_col(form.get("group_col", ""), "group_col")]
            return args
        if action == "figure-rarefaction":
            if (form.get("rarefaction") or "").strip():
                args += ["--rarefaction", _ws_relative_file(ws, form.get("rarefaction", ""), "rarefaction")]
            metric = (form.get("metric") or "observed").strip()
            if metric not in ("observed", "shannon", "simpson", "coverage"):
                raise UiRefused(f"metric inválido: {metric}")
            args += ["--metric", metric]
            if (form.get("metadata") or "").strip():
                args += ["--metadata", _ws_relative_file(ws, form.get("metadata", ""), "metadata")]
            if (form.get("group_col") or "").strip():
                args += ["--group-col", _safe_col(form.get("group_col", ""), "group_col")]
            return args
        if action == "figure-taxa-bar":
            args += ["--table", _ws_relative_file(ws, form.get("table", ""), "table")]
            top_n = _safe_int(form.get("top_n", ""), "top_n", lo=1, hi=30, default=10)
            args += ["--top-n", str(top_n)]
            if (form.get("taxonomy") or "").strip():
                args += ["--taxonomy", _ws_relative_file(ws, form.get("taxonomy", ""), "taxonomy")]
            if (form.get("metadata") or "").strip():
                args += ["--metadata", _ws_relative_file(ws, form.get("metadata", ""), "metadata")]
            if (form.get("group_col") or "").strip():
                args += ["--group-col", _safe_col(form.get("group_col", ""), "group_col")]
            return args
        if action == "figure-volcano":
            args += ["--results", _ws_relative_file(ws, form.get("results", ""), "results")]
            if (form.get("term") or "").strip():
                args += ["--term", _safe_col(form.get("term", ""), "term")]
            return args
        if action == "figure-heatmap":
            args += ["--table", _ws_relative_file(ws, form.get("table", ""), "table")]
            top_n = _safe_int(form.get("top_n", ""), "top_n", lo=2, hi=100, default=30)
            args += ["--top-n", str(top_n)]
            if (form.get("metadata") or "").strip():
                args += ["--metadata", _ws_relative_file(ws, form.get("metadata", ""), "metadata")]
            if (form.get("annot_cols") or "").strip():
                acols = [_safe_col(c.strip(), "annot_cols") for c in form.get("annot_cols", "").split(",") if c.strip()]
                args += ["--annot-cols", ",".join(acols)]
            return args
        if action == "figure-network":
            if (form.get("edges") or "").strip():
                args += ["--edges", _ws_relative_file(ws, form.get("edges", ""), "edges")]
            if (form.get("nodes") or "").strip():
                args += ["--nodes", _ws_relative_file(ws, form.get("nodes", ""), "nodes")]
            layout = (form.get("layout") or "spring").strip()
            if layout not in ("spring", "circular"):
                raise UiRefused(f"layout inválido: {layout}")
            args += ["--layout", layout]
            return args
        if action == "figure-richness":
            if (form.get("hill_curve") or "").strip():
                args += ["--hill-curve", _ws_relative_file(ws, form.get("hill_curve", ""), "hill_curve")]
            if (form.get("accumulation") or "").strip():
                args += ["--accumulation", _ws_relative_file(ws, form.get("accumulation", ""), "accumulation")]
            return args
    if action == "aldex":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        gcol = _safe_col(form.get("group_col", ""), "group_col", default="diagnosis")
        denom = (form.get("denom") or "all").strip()
        if denom not in ("all", "iqlr"):
            raise UiRefused(f"denom inválido: {denom}")
        mc = _safe_int(form.get("mc_samples", ""), "mc_samples", lo=16, hi=1024, default=128)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        return [
            "aldex", "--table", tbl_p, "--metadata", meta_p, "--group-col", gcol,
            "--denom", denom, "--mc-samples", str(mc), "--seed", str(seed),
        ]
    if action == "maaslin":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        fixed = _safe_col_list(form.get("fixed_effects", ""), "fixed_effects", default="diagnosis")
        norm = (form.get("normalization") or "tss").strip()
        if norm not in ("tss", "clr", "none"):
            raise UiRefused(f"normalization inválida: {norm}")
        transf = (form.get("transform") or "log").strip()
        if transf not in ("log", "ast", "none"):
            raise UiRefused(f"transform inválida: {transf}")
        args = [
            "maaslin", "--table", tbl_p, "--metadata", meta_p,
            "--fixed-effects", fixed, "--normalization", norm, "--transform", transf,
        ]
        if (form.get("random_effect") or "").strip():
            args += ["--random-effect", _safe_col(form.get("random_effect", ""), "random_effect")]
        return args
    if action == "diff-prevalence":
        depth = (form.get("depth_covariate") or "reads").strip()
        if depth not in DIFF_PREVALENCE_DEPTH_COVARIATES:
            raise UiRefused(f"depth_covariate inválido: {depth}")
        return [
            "diff-prevalence", "--table", _ws_relative_file(ws, form.get("table", ""), "table"),
            "--metadata", _ws_relative_file(ws, form.get("metadata", ""), "metadata"),
            "--fixed-effects", _safe_col_list(form.get("fixed_effects", ""), "fixed_effects", default="diagnosis"),
            "--depth-covariate", depth,
        ]
    if action == "varpart":
        dist_p = _ws_relative_file(ws, form.get("dist", ""), "dist")
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        b1 = _safe_col_list(form.get("block1", ""), "block1", default="diagnosis")
        b2 = _safe_col_list(form.get("block2", ""), "block2", default="study")
        perms = _safe_int(form.get("permutations", ""), "permutations", lo=19, hi=9999, default=199)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        return [
            "varpart", "--dist", dist_p, "--metadata", meta_p,
            "--block", f"B1={b1}", "--block", f"B2={b2}",
            "--permutations", str(perms), "--seed", str(seed),
        ]
    if action == "procrustes":
        in_a = _ws_relative_file(ws, form.get("input_a", ""), "input_a")
        in_b = _ws_relative_file(ws, form.get("input_b", ""), "input_b")
        perms = _safe_int(form.get("permutations", ""), "permutations", lo=19, hi=9999, default=199)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        return [
            "procrustes", "--input-a", in_a, "--input-b", in_b,
            "--permutations", str(perms), "--seed", str(seed),
        ]
    if action == "richness-extrap":
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        steps = _safe_int(form.get("steps", ""), "steps", lo=2, hi=100, default=10)
        perms = _safe_int(form.get("permutations", ""), "permutations", lo=19, hi=2000, default=199)
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        return [
            "richness-extrap", "--table", tbl_p, "--steps", str(steps),
            "--permutations", str(perms), "--seed", str(seed),
        ]
    if action == "submission-prep":
        meta_p = _ws_relative_file(ws, form.get("metadata", ""), "metadata")
        portal = (form.get("portal") or "both").strip()
        if portal not in ("both", "ena", "ncbi"):
            raise UiRefused(f"portal inválido: {portal}")
        pkg = (form.get("package") or "mimarks-survey").strip()
        if pkg not in ("mimarks-survey", "mimarks-soil", "mimarks-human", "mimarks-water", "mimarks-plant"):
            raise UiRefused(f"pacote MIxS inválido: {pkg}")
        layout = (form.get("layout") or "paired").strip()
        if layout not in ("paired", "single"):
            raise UiRefused(f"layout inválido: {layout}")
        args = ["submission-prep", "--metadata", meta_p, "--portal", portal, "--package", pkg, "--layout", layout]
        if (form.get("fastq_dir") or "").strip():
            args += ["--fastq-dir", _ws_relative_dir(ws, form["fastq_dir"], "fastq_dir")]
        return args + _declared_library(form)
    if action == "submission-verify":
        args = ["submission-verify"]
        if (form.get("manifest") or "").strip():
            args += ["--manifest", _ws_relative_file(ws, form.get("manifest", ""), "manifest")]
        return args
    if action == "biom-convert":
        in_p = _ws_relative_file(ws, form.get("input", ""), "input")
        to_fmt = (form.get("to_format") or "biom-hdf5").strip()
        if to_fmt not in ("tsv", "biom-json", "biom-hdf5"):
            raise UiRefused(f"to_format inválido: {to_fmt}")
        return ["biom-convert", "--input", in_p, "--to-format", to_fmt]
    if action == "qza-export":
        in_p = _ws_relative_file(ws, form.get("input", ""), "input")
        direction = (form.get("direction") or "to-qza").strip()
        if direction not in ("to-qza", "from-qza"):
            raise UiRefused(f"direction inválida: {direction}")
        args = ["qza-export", "--input", in_p, "--direction", direction]
        if (form.get("semantic_type") or "").strip():
            st = form.get("semantic_type", "").strip()
            if st not in ("FeatureTable[Frequency]", "FeatureData[Taxonomy]", "Phylogeny[Rooted]", "DistanceMatrix"):
                raise UiRefused(f"semantic_type inválido: {st}")
            args += ["--semantic-type", st]
        return args
    if action == "export-r-script":
        tgt = (form.get("target") or "phyloseq").strip()
        if tgt not in ("phyloseq", "mia", "spieceasi", "vegan", "all"):
            raise UiRefused(f"target inválido: {tgt}")
        tbl_p = _ws_relative_file(ws, form.get("table", ""), "table")
        seed = _safe_int(form.get("seed", ""), "seed", lo=0, hi=2_147_483_647, default=42)
        args = ["export-r-script", "--target", tgt, "--table", tbl_p, "--seed", str(seed)]
        if (form.get("metadata") or "").strip():
            args += ["--metadata", _ws_relative_file(ws, form.get("metadata", ""), "metadata")]
        return args

    run = form.get("run", "")
    if run not in known:
        raise UiRefused(f"corrida desconhecida neste workspace: {run}")
    if action == "primers":
        max_reads = _safe_int(form.get("max_reads", ""), "max_reads", lo=10, hi=200_000, default=2000)
        return ["primers", run, "--max-reads", str(max_reads)]
    if action == "qc-profile":
        max_reads = _safe_int(form.get("max_reads", ""), "max_reads", lo=10, hi=200_000, default=5000)
        args = ["qc-profile", run, "--max-reads", str(max_reads)]
        if (form.get("amplicon_length") or "").strip():
            amp = _safe_int(form.get("amplicon_length", ""), "amplicon_length", lo=50, hi=5000)
            args += ["--amplicon-length", str(amp)]
        return args
    if action in RUN_ACTIONS:
        args = [a.replace("{run}", run) for a in RUN_ACTIONS[action][1]]
        if action == "fetch":
            src = form.get("source", "auto")
            if src not in FETCH_SOURCES:
                raise UiRefused(f"origem inválida: {src}")
            args += ["--source", src]
        if action == "clean" and form.get("confirm") != "yes":
            raise UiRefused("clean exige marcar a confirmação")
        return args
    if action == "move":
        to = form.get("to", "")
        current = ws.state.get(run)
        if to not in by_hand(current):
            raise UiRefused(f"transição não permitida: {current} -> {to}")
        text = form.get("justification", "").strip()
        if current == "BLOCKED" and not text:
            raise UiRefused("sair de BLOCKED exige justificativa escrita pela pesquisadora")
        args = ["move", run, to]
        if text:
            args += ["-j", text]
        return args
    if action == "decide":
        text = form.get("text", "").strip()
        if not text:
            raise UiRefused("a decisão precisa de texto")
        return ["decide", run, text]
    raise UiRefused(f"ação desconhecida: {action}")


# -------------------------------------------------------------------- pages

CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0;color:#1d2433;background:#f6f7f9}
header{background:#1d2433;color:#fff;padding:12px 24px;display:flex;gap:24px;align-items:center}
header a{color:#cfd8ea;text-decoration:none}header b{font-size:18px}header img{border-radius:50%;margin-right:-12px}
main{padding:20px 24px;max-width:1200px}
table{border-collapse:collapse;width:100%;background:#fff}
th,td{border:1px solid #dde1e8;padding:6px 8px;text-align:left;font-size:14px;vertical-align:top}
th{background:#eef1f5}
pre{background:#fff;border:1px solid #dde1e8;padding:10px;overflow:auto;font-size:12px;max-height:420px}
pre.text{white-space:pre-wrap}
code{font-size:12px}.src{color:#5a6475;font-size:12px;margin:4px 0 16px}
form.inline{display:inline-block;margin:0 6px 6px 0}
button{background:#2f5bd3;color:#fff;border:0;border-radius:4px;padding:6px 12px;cursor:pointer}
button.warn{background:#a33}
.state{font-family:monospace;padding:2px 6px;border-radius:3px;background:#eef1f5}
.BLOCKED{background:#f6d5d5}.MD5_OK,.MEASURED,.PUBLISHED,.CLEANED{background:#d9efdf}
.msg{background:#fff4d6;border:1px solid #e6c97a;padding:8px 12px;margin-bottom:16px}
fieldset{background:#fff;border:1px solid #dde1e8;margin-bottom:12px}
textarea{width:100%;min-height:60px}
section.phase{background:#fff;border:1px solid #dde1e8;border-left:4px solid #2f5bd3;border-radius:4px;padding:10px 16px;margin-bottom:14px}
section.phase h3{margin:4px 0}section.phase>p{margin:4px 0 10px;font-size:14px;color:#5a6475}
details.step{border-top:1px solid #eef1f5}details.step summary{cursor:pointer;padding:9px 2px}
details.step .tag{float:right;font-size:12px;padding:2px 8px;border-radius:10px;background:#eef1f5}
details.step .tag.rec{background:#d9e4fb}details.step .choice{color:#5a6475;font-size:13px;margin-left:22px;display:block}
details.step dl{display:grid;grid-template-columns:max-content 1fr;gap:6px 14px;margin:4px 0 14px 22px;font-size:14px}
details.step dt{color:#5a6475}details.step dd{margin:0;overflow-wrap:anywhere}
"""


def _page(ws: Workspace, title: str, body: str, refresh: bool = False) -> str:
    meta = '<meta http-equiv="refresh" content="3">' if refresh else ""
    icon = f'<link rel="icon" type="image/svg+xml" href="{MASCOT}">' if MASCOT else ""
    logo = f'<img src="{MASCOT}" alt="" width="36" height="36">' if MASCOT else ""
    return (
        "<!doctype html><html lang=\"pt-BR\"><head><meta charset=\"utf-8\">"
        f"{meta}{icon}<title>{_esc(title)} | AmpliSentinel {_esc(ws.name)}</title><style>{CSS}</style></head><body>"
        f"<header>{logo}<b>AmpliSentinel</b><span>{_esc(ws.name)}</span>"
        '<a href="/">corridas</a><a href="/steps">etapas</a><a href="/watch">vigia</a><a href="/bioinfo">bioinfo</a><a href="/ledger">ledger</a>'
        '<a href="/jobs">comandos</a><a href="/report">relatório</a>'
        f'<span style="margin-left:auto;font-size:12px">v{_esc(__version__)} 127.0.0.1</span></header>'
        f"<main><h2>{_esc(title)}</h2>{body}</main></body></html>"
    )


def _form(token: str, action: str, label: str, hidden: dict[str, str] | None = None,
          extra: str = "", cls: str = "") -> str:
    fields = "".join(
        f'<input type="hidden" name="{_esc(k)}" value="{_esc(v)}">' for k, v in (hidden or {}).items()
    )
    klass = f' class="{cls}"' if cls else ""
    return (
        f'<form class="inline" method="post" action="/action/{_esc(action)}">'
        f'<input type="hidden" name="token" value="{_esc(token)}">{fields}{extra}'
        f"<button{klass}>{_esc(label)}</button></form>"
    )


def _running_note(jobs: JobManager) -> str:
    j = jobs.running()
    if j is None:
        return ""
    return (
        f'<p class="msg">em execução: <a href="/job/{_esc(j.id)}">{_esc(j.id)}</a> '
        f"<code>amplisentinel {_esc(' '.join(j.argv[2:]))}</code></p>"
    )


def page_home(ws: Workspace, token: str, jobs: JobManager, msg: str = "") -> str:
    info = q.workspace_info(ws)
    st = q.status(ws)
    states = st["runs"]
    runs = sorted(set(states) | set(info["runs_configured"]))
    rows = "".join(
        f'<tr><td><a href="/run/{_esc(r)}">{_esc(r)}</a></td>'
        f'<td><span class="state {_esc(states.get(r, ""))}">{_esc(states.get(r, "não registrada"))}</span></td></tr>'
        for r in runs
    )
    counts = ", ".join(f"{_esc(k)}={_esc(v)}" for k, v in sorted(st["counts_by_state"].items())) or "nenhuma"
    actions = "".join(_form(token, k, lbl) for k, (lbl, _) in WS_ACTIONS.items())
    body = (
        (f'<p class="msg">{_esc(msg)}</p>' if msg else "")
        + _running_note(jobs)
        + f"<p>{_esc(info.get('title'))}</p><p>{_esc(info.get('description'))}</p>"
        + f"<fieldset><legend>comandos do workspace</legend>{actions}</fieldset>"
        + f"<p>corridas por estado: {counts}</p>"
        + f"<table><tr><th>corrida</th><th>estado</th></tr>{rows}</table>"
        + _source(st["source"])
    )
    return _page(ws, "Corridas", body, refresh=jobs.running() is not None)


def page_run(ws: Workspace, token: str, jobs: JobManager, run: str) -> str:
    detail = q.run_detail(ws, run)
    metrics = q.run_metrics(ws, run)
    errs = q.errors(ws, run)
    state = detail["state"]
    hidden = {"run": run}
    buttons = []
    for key, (lbl, _) in RUN_ACTIONS.items():
        if key == "fetch":
            opts = "".join(f'<option value="{s}">{s}</option>' for s in FETCH_SOURCES)
            buttons.append(_form(token, key, lbl, hidden, f'<select name="source">{opts}</select> '))
        elif key == "clean":
            box = '<label><input type="checkbox" name="confirm" value="yes" required> confirmo</label> '
            buttons.append(_form(token, key, lbl, hidden, box, cls="warn"))
        else:
            buttons.append(_form(token, key, lbl, hidden))
    targets = by_hand(state)
    move = ""
    if targets:
        opts = "".join(f'<option value="{_esc(t)}">{_esc(t)}</option>' for t in targets)
        need = " (obrigatória para sair de BLOCKED)" if state == "BLOCKED" else ""
        move = _form(
            token, "move", "move", hidden,
            f'<select name="to">{opts}</select><br><label>justificativa{need}</label>'
            '<textarea name="justification"></textarea><br>',
        )
    decide = _form(
        token, "decide", "registrar decisão", hidden,
        "<label>texto da decisão (escrito pela pesquisadora)</label><textarea name=\"text\" required></textarea><br>",
    )
    procs = q.process_events(ws, run)["events"][-100:]
    proc_rows = "".join(
        f"<tr><td>{_esc(e.get('ts'))}</td><td>{_esc(e.get('event'))}</td>"
        f"<td>{_esc((e.get('data') or {}).get('process'))}</td><td>{_esc((e.get('data') or {}).get('task_id'))}</td>"
        f"<td><code>{_esc(json.dumps(e.get('data'), ensure_ascii=False)[:300])}</code></td></tr>"
        for e in reversed(procs)
    )
    events = detail["ledger_events"][-50:]
    ev_rows = "".join(
        f"<tr><td>{_esc(e.get('ts'))}</td><td>{_esc(e.get('event'))}</td><td>{_esc(e.get('actor'))}</td>"
        f"<td><code>{_esc(json.dumps(e.get('data'), ensure_ascii=False)[:400])}</code></td></tr>"
        for e in reversed(events)
    )
    err_rows = "".join(
        f"<tr><td>{_esc(e.get('ts'))}</td><td><pre>{_json(e.get('data'))}</pre></td></tr>"
        for e in reversed(errs["errors"][-20:])
    )
    body = (
        _running_note(jobs)
        + f'<p>estado: <span class="state {_esc(state)}">{_esc(state)}</span> '
        f'<a href="/steps/{_esc(quote(run, safe=""))}">ver as etapas desta corrida</a></p>'
        + f"<fieldset><legend>comandos</legend>{''.join(buttons)}</fieldset>"
        + f"<fieldset><legend>ações da pesquisadora</legend>{move}{decide}</fieldset>"
        + _pipeline_text(steps.ERRORS_TITLE, pipeline_errors(ws.root / "runs" / run)["messages"])
        + _pipeline_text(steps.WARNINGS_TITLE, pipeline_warnings(ws.root / "runs" / run)["messages"])
        + f"<h3>processos do Nextflow (weblog, últimos {len(procs)})</h3>"
        + (
            "<table><tr><th>ts</th><th>evento</th><th>processo</th><th>task</th><th>dados</th></tr>"
            f"{proc_rows}</table>" if proc_rows else "<p>nenhum evento de processo</p>"
        )
        + "<h3>métricas</h3>"
        + (f"<pre>{_json(metrics['metrics'])}</pre>" if metrics["metrics"] is not None else "<p>sem métricas</p>")
        + _source(metrics["source"])
        + f"<h3>regras em uso</h3><pre>{_json(metrics['rules_in_use'])}</pre>"
        + _source(metrics["rules_source"])
        + "<h3>erros</h3>"
        + (f"<table><tr><th>ts</th><th>dados</th></tr>{err_rows}</table>" if err_rows else "<p>nenhum</p>")
        + f"<h3>eventos do ledger (últimos {len(events)})</h3>"
        + f"<table><tr><th>ts</th><th>evento</th><th>ator</th><th>dados</th></tr>{ev_rows}</table>"
        + _source(detail["source"])
    )
    return _page(ws, f"Corrida {run}", body, refresh=jobs.running() is not None)


def _galaxy_text(item: dict) -> str:
    """Tools of the Galaxy tutorial of this step, and the link to it."""
    tutorial = item["galaxy_tutorial"]
    lines = [_esc(name) for name in item["galaxy_tools"]]
    if tutorial:
        lines.append(f'tutorial: <a href="{_esc(tutorial["url"])}" rel="noreferrer">{_esc(tutorial["title"])}</a>')
    return "<br>".join(lines)


def _oma_text(item: dict) -> str:
    """Chapters of the OMA book for this step, with the R functions of each one."""
    return "<br>".join(
        f'<a href="{_esc(c["url"])}" rel="noreferrer">{c["chapter"]}. {_esc(c["title"])}</a>: '
        + ", ".join(f"<code>{_esc(f)}</code>" for f in c["functions"])
        for c in item["oma_chapters"]
    )


def _step_details(item: dict, run: str | None) -> str:
    def codes(values: list[str]) -> str:
        return "<br>".join(f"<code>{_esc(v.replace('<CORRIDA>', run) if run else v)}</code>" for v in values)

    rows = [
        ("o que faz", _esc(item["does"])),
        ("recebe", _esc(item["receives"])),
        ("entrega", _esc(item["produces"].replace("<CORRIDA>", run) if run else item["produces"])),
        ("escolha sua", _esc(item["researcher_choice"])),
        ("onde confunde", _esc(item["note"])),
        ("comandos avulsos" if item["phase"] == "pipeline" else "comandos", codes(item["amplisentinel_commands"])),
        ("no QIIME 2", codes(item["qiime2_commands"])),
        ("no Galaxy", _galaxy_text(item)),
        ("no R, no livro OMA", _oma_text(item)),
    ]
    tag = ""
    if run:
        rows.append(("em runs.yaml", "<br>".join(
            f"<code>{_esc(k)}</code>: {_esc(steps.value_text(v))}" for k, v in item["declared"].items()
        )))
        rows.append(("registro", "<br>".join(_esc(steps.record_text(r)) for r in item["records"])))
        klass = {steps.RECORDED: " rec", steps.BLOCKED: " BLOCKED"}.get(item["status"], "")
        tag = f'<span class="tag{klass}">{_esc(item["status"])}</span>'
    choice = item["researcher_choice"]
    choice_line = f'<span class="choice">escolha sua: {_esc(choice)}</span>' if choice else ""
    body = "".join(f"<dt>{label}</dt><dd>{value}</dd>" for label, value in rows if value)
    return (
        f'<details class="step"><summary>{tag}<b>{item["number"]}. {_esc(item["title"])}</b>{choice_line}</summary>'
        f"<dl>{body}</dl></details>"
    )


def _steps_sections(data: dict, run: str | None) -> str:
    out = []
    for phase in data["phases"]:
        items = "".join(_step_details(s, run) for s in data["steps"] if s["phase"] == phase["id"])
        command = phase["command"]
        if command and run:
            command = command.replace("<CORRIDA>", run)
        text = phase["text"].replace("As escolhas marcadas com *", "As linhas \"escolha sua\"")
        out.append(
            f'<section class="phase"><h3>{_esc(phase["title"])}</h3><p>{_esc(text)}'
            + (f"<br>comando: <code>{_esc(command)}</code>" if command else "")
            + f"</p>{items}</section>"
        )
    return "".join(out)


def _pipeline_text(title: str, messages: list[dict[str, str]]) -> str:
    """What the pipeline wrote about its own run, word for word."""
    if not messages:
        return ""
    return f"<h3>{_esc(title[0].upper() + title[1:])}</h3><pre class=\"text\">{_esc(chr(10).join(steps.warning_lines(messages)))}</pre>"


def page_steps(ws: Workspace, run: str | None = None) -> str:
    """The ordered steps in plain words. For a run, also what is on record. Runs nothing."""
    data = steps.steps_report(ws, run)
    runs = " ".join(f'<a href="/steps/{_esc(quote(r, safe=""))}">{_esc(r)}</a>' for r in sorted(ws.runs()))
    chooser = f"<p>ver por corrida: {runs}</p>" if runs else ""
    if run is None:
        body = chooser + "".join(
            f"<h3>{_esc(m['title'])}</h3>{_steps_sections(m, None)}" for m in data["maps"]
        ) + _source(data["source"])
        return _page(ws, "Etapas", body)
    last = data["pipeline_run"]
    body = (
        chooser
        + f'<p>estado: <span class="state {_esc(data["state"])}">{_esc(data["state"])}</span> '
        + f'{_esc(data["state_meaning"])} <a href="/run/{_esc(quote(run, safe=""))}">abrir a corrida</a></p>'
        + f"<p>caminho: {_esc(data['title'])}</p>"
        + (f"<p>última execução do pipeline: {_esc(steps.record_text(last))}</p>" if last else "")
        + _pipeline_text(steps.ERRORS_TITLE, data["pipeline_errors"])
        + _pipeline_text(steps.WARNINGS_TITLE, data["pipeline_warnings"])
        + _steps_sections(data, run)
        + f'<p class="src">{_esc(steps.RECORDED_MEANING)}</p>'
        + "".join(_source(s) for s in data["sources"])
    )
    return _page(ws, f"Etapas da corrida {run}", body)


def _watch_run_row(run: str, r: dict) -> str:
    lines = [watch.kinds_text(r["kinds"])]
    if r["last_action"]:
        lines.append(f"{watch.local_time(r['last_action']['at'])}: {watch.action_text(r['last_action'])}")
    if r["waiting_for"]:
        lines.append(f"à espera: {r['waiting_for']}")
    href = _esc(quote(run, safe=""))
    state = r["state"] or "não registrada"
    return (
        f'<tr><td><a href="/run/{href}">{_esc(run)}</a></td>'
        f'<td><span class="state {_esc(state)}">{_esc(state)}</span></td>'
        f'<td>{"<br>".join(_esc(x) for x in lines)}</td><td>{_esc(watch.size_text(r["bytes"]))}</td>'
        f'<td><a href="/steps/{href}">etapas</a></td></tr>'
    )


def page_watch(ws: Workspace, token: str, jobs: JobManager) -> str:
    """Folders under watch, and what is in them. Reads only; the watcher runs in its own thread."""
    data = watch.watch_report(ws)
    on = "ligado" if data["watching_now"] else "desligado"
    auto = {"fetch": "confere os arquivos da samplesheet", "measure": "coleta os números quando o pipeline termina"}
    folders = "".join(
        f"<tr><td><code>{_esc(f['path'])}</code></td><td>{_esc(f['run'] or 'todas')}</td><td>"
        + _form(token, "watch-remove", "deixar de vigiar", {"folder": f["path"]}) + "</td></tr>"
        for f in data["folders"]
    ) or '<tr><td colspan="3">nenhuma pasta indicada</td></tr>'
    options = '<option value="">todas</option>' + "".join(
        f'<option value="{_esc(r)}">{_esc(r)}</option>' for r in data["runs"])
    add = _form(
        token, "watch-add", "vigiar esta pasta",
        extra='<label>caminho completo da pasta <input name="folder" size="60" placeholder="/Users/..."></label> '
        f'<label>corrida <select name="run">{options}</select></label> ',
    )
    recent = "".join(
        f"<tr><td>{_esc(watch.local_time(f['seen_at']))}</td><td><code>{_esc(f['path'])}</code></td><td>{_esc(watch.file_text(f))}</td></tr>"
        for f in data["recent_files"]
    ) or '<tr><td colspan="3">nenhum arquivo ainda</td></tr>'
    problems = "".join(f"<li>{_esc(watch.problem_text(p))}</li>" for p in data["problems"])
    body = (
        _running_note(jobs)
        + f"<p>vigia {on}. Última olhada: {_esc(watch.local_time(data['last_pass_at']))}. "
        f"Olha a cada {_esc(data['interval_seconds'])} segundos.</p>"
        + f"<p>Faz sozinho: {_esc('; '.join(['lista os arquivos novos', *(auto[a] for a in data['automatic'])]))}.<br>"
        "Não faz: baixar, iniciar o pipeline, publicar, decidir, nem mover, renomear ou apagar arquivos.</p>"
        + (f'<div class="msg"><b>problemas</b><ul>{problems}</ul></div>' if problems else "")
        + f"<h3>Pastas vigiadas</h3><table><tr><th>pasta</th><th>corrida</th><th></th></tr>{folders}</table>"
        + f"<p>{add}</p>"
        + ('<p class="src">No Finder: clique na pasta com o botão direito, segure a tecla Option e escolha '
           "Copiar como Nome do Caminho.</p>" if sys.platform == "darwin" else "")
        + "<h3>Arquivos por corrida</h3><table><tr><th>corrida</th><th>estado</th><th>o que há</th><th>tamanho</th>"
        "<th></th></tr>" + "".join(_watch_run_row(run, r) for run, r in data["runs"].items()) + "</table>"
        + f"<p>Arquivos sem corrida: {data['files_without_run']}. "
        f"Recém-chegados ou ainda mudando: {data['files_still_changing']}.</p>"
        + "<h3>Últimos arquivos vistos</h3><table><tr><th>visto em</th><th>arquivo</th><th>o que é</th></tr>"
        + recent + "</table>"
        + f'<p class="src">Lista completa, para abrir em planilha: <code>{_esc(table_path(ws))}</code></p>'
        + "".join(_source(s) for s in data["sources"])
    )
    return _page(ws, "Vigia", body, refresh=jobs.running() is not None)


def page_bioinfo(ws: Workspace, token: str, jobs: JobManager, msg: str = "") -> str:
    cat = q.bioinfo_catalog(ws)
    states = ws.state.all()
    known_runs = set(states) | set(ws.configured_runs())
    runs_sorted = sorted(known_runs)

    ws_btns = "".join(_form(token, k, lbl) for k, (lbl, _) in BIOINFO_WS_ACTIONS.items())

    run_forms = ""
    if runs_sorted:
        run_opts = "".join(f'<option value="{_esc(r)}">{_esc(r)}</option>' for r in runs_sorted)
        run_forms = (
            _form(
                token,
                "primers",
                "primers",
                extra=f'<select name="run">{run_opts}</select> '
                '<label>max_reads <input name="max_reads" value="2000" size="6"></label> ',
            )
            + _form(
                token,
                "qc-profile",
                "qc-profile",
                extra=f'<select name="run">{run_opts}</select> '
                '<label>max_reads <input name="max_reads" value="5000" size="6"></label> '
                '<label>amplicon_length <input name="amplicon_length" value="" size="5" placeholder="opcional"></label> ',
            )
            + _form(
                token,
                "profile-table",
                "profile-table (nf-core/taxprofiler)",
                extra=f'<select name="run">{run_opts}</select> '
                '<label>banco <input name="db" size="14" placeholder="opcional"></label> '
                '<label>nível <select name="rank" required><option value=""></option>'
                + "".join(f'<option value="{r}">{r}</option>' for r in TAXONOMY_RANKS) + "</select></label> ",
            )
            + _form(
                token,
                "plasmids",
                "plasmids (nf-core/mag)",
                extra=f'<select name="run">{run_opts}</select> '
                '<label>montador <input name="assembler" size="10" placeholder="opcional"></label> ',
            )
        )
    else:
        run_forms = "<p>nenhuma corrida configurada neste workspace</p>"

    mixs_opts = "".join(f'<option value="{_esc(p)}">{_esc(p)}</option>' for p in BIOINFO_MIXS_PACKAGES)
    beta_opts = "".join(f'<option value="{_esc(m)}">{_esc(m)}</option>' for m in BIOINFO_BETA_METRICS)
    zm_opts = "".join(f'<option value="{_esc(z)}">{_esc(z)}</option>' for z in BIOINFO_ZERO_METHODS)
    tax_opts = "".join(f'<option value="{_esc(t)}">{_esc(t)}</option>' for t in BIOINFO_TAX_SCHEMES)
    center_opts = "".join(f'<option value="{_esc(c)}">{_esc(c)}</option>' for c in BIOINFO_PERMDISP_CENTERS)

    file_forms = "<br>".join(
        [
            _form(
                token,
                "validate-metadata",
                "validate-metadata",
                extra='<label>metadata (relativo) <input name="metadata" placeholder="metadata.tsv" required></label> '
                f'<label>MIxS <select name="mixs_package">{mixs_opts}</select></label> ',
            ),
            _form(
                token,
                "confounders",
                "confounders",
                extra='<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>target <input name="target_col" value="diagnosis" size="10"></label> '
                '<label>batches <input name="batch_cols" value="study" size="12"></label> '
                '<label>numeric_cols <input name="numeric_cols" placeholder="opcional" size="10"></label> ',
            ),
            _form(
                token,
                "taxonomy-check",
                "taxonomy-check",
                extra='<label>taxonomy <input name="taxonomy" placeholder="taxonomy.tsv" required></label> '
                f'<label>scheme <select name="target_scheme">{tax_opts}</select></label> ',
            ),
            _form(
                token,
                "clr",
                "clr",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>min_prev <input name="min_prevalence" value="0.1" size="5"></label> '
                f'<label>zeros <select name="zero_method">{zm_opts}</select></label> ',
            ),
            _form(
                token,
                "alpha",
                "alpha",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>depth <input name="depth" value="0" size="6"></label> '
                '<label>iter <input name="iterations" value="10" size="4"></label> '
                '<label>seed <input name="seed" value="42" size="5"></label> '
                + "".join(f'<label><input type="checkbox" name="{m}" value="yes"> {m}</label> ' for m in DIVERSITY_ALPHA_EXTRA),
            ),
            _form(
                token,
                "alpha-lmm",
                "alpha-lmm",
                extra='<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>predictors <input name="predictors" placeholder="diagnosis,age" required size="14"></label> '
                '<label>group <input name="group_col" value="study" size="8"></label> '
                '<label>alpha_table <input name="alpha_table" placeholder="opcional .tsv" size="12"></label> ',
            ),
            _form(
                token,
                "rarefaction-curve",
                "rarefaction-curve",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>steps <input name="steps" value="10" size="4"></label> '
                '<label>iter <input name="iterations" value="10" size="4"></label> '
                '<label>seed <input name="seed" value="42" size="5"></label> ',
            ),
            _form(
                token,
                "meta-effect",
                "meta-effect",
                extra='<label>effects_table <input name="effects_table" placeholder="effects.tsv" required></label> '
                '<label>min_studies <input name="min_studies" value="2" size="4"></label> ',
            ),
            _form(
                token,
                "phylo",
                "phylo",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>tree <input name="tree" placeholder="tree.nwk" required></label> '
                '<label>depth <input name="depth" value="0" size="5"></label> '
                '<label><input type="checkbox" name="prune_missing" value="yes"> prune</label> '
                '<label><input type="checkbox" name="midpoint_root" value="yes"> midpoint_root</label> ',
            ),
            _form(
                token,
                "seq-qc",
                "seq-qc",
                extra='<label>fasta <input name="fasta" placeholder="asvs.fasta" required></label> '
                '<label>homopol_min <input name="homopolymer_min" value="6" size="4"></label> ',
            ),
            _form(
                token,
                "mixs-export",
                "mixs-export",
                extra='<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>package <select name="package"><option value="mimarks-survey">mimarks-survey</option>'
                '<option value="mimarks-soil">mimarks-soil</option><option value="mimarks-human">mimarks-human</option></select></label> '
                '<label>layout <select name="layout"><option value="paired">paired</option><option value="single">single</option></select></label> '
                '<label>fastq_dir <input name="fastq_dir" placeholder="opcional" size="10"></label> '
                '<label>organism <input name="organism" placeholder="soil metagenome" size="14"></label> '
                '<label>instrument <input name="instrument" placeholder="em branco se vazio" size="14"></label> '
                '<label>platform <input name="platform" placeholder="ILLUMINA" size="9"></label> '
                '<label>library_strategy <input name="library_strategy" placeholder="AMPLICON" size="9"></label> '
                '<label>library_source <input name="library_source" placeholder="METAGENOMIC" size="11"></label> '
                '<label>library_selection <input name="library_selection" placeholder="PCR" size="6"></label> ',
            ),
            _form(
                token,
                "metadata-reconcile",
                "metadata-reconcile",
                extra='<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>ena_table <input name="ena_table" placeholder="opcional" size="12"></label> ',
            ),
            _form(
                token,
                "cooccurrence-compare",
                "cooccurrence-compare",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>group <input name="group_col" value="diagnosis" size="10"></label> '
                '<label>perms <input name="permutations" value="99" size="4"></label> ',
            ),
            _form(
                token,
                "beta",
                "beta",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                f'<label>metric <select name="metric">{beta_opts}</select></label> '
                '<label>depth <input name="depth" value="0" size="6"></label> '
                '<label>seed <input name="seed" value="42" size="5"></label> '
                '<label>iterations <input name="iterations" value="10" size="4"></label> '
                '<label><input type="checkbox" name="relative" value="yes"> proporções (Bray-Curtis, depth 0)</label> ',
            ),
            _form(
                token,
                "permdisp",
                "permdisp",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>group <input name="group_col" value="diagnosis" size="10"></label> '
                f'<label>metric <select name="metric">{beta_opts}</select></label> '
                f'<label>center <select name="center">{center_opts}</select></label> '
                '<label>perms <input name="permutations" value="999" size="5"></label> '
                '<label>seed <input name="seed" value="42" size="5"></label> '
                '<label><input type="checkbox" name="pairwise" value="yes"> pairwise</label> '
                '<label>strata_col <input name="strata_col" placeholder="opcional" size="10"></label> ',
            ),
            _form(
                token,
                "bio-export",
                "bio-export",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>metadata <input name="metadata" placeholder="opcional" size="12"></label> '
                '<label>formats <input name="formats" value="biom,phyloseq,anndata" size="20"></label> '
                '<label>taxonomy <input name="taxonomy" placeholder="opcional" size="12"></label> ',
            ),
            _form(
                token,
                "db-rda",
                "db-rda",
                extra='<label>dist <input name="dist" placeholder="dist.tsv" required></label> '
                '<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>constraints <input name="constraints" placeholder="pH,treatment" required size="14"></label> '
                '<label>condition <input name="condition" placeholder="study" size="10"></label> '
                '<label>permutations <input name="permutations" value="199" size="5"></label> ',
            ),
            _form(
                token,
                "mantel",
                "mantel",
                extra='<label>dist_a <input name="dist_a" placeholder="dist_a.tsv" required></label> '
                '<label>dist_b <input name="dist_b" placeholder="dist_b.tsv" required></label> '
                '<label>method <select name="method"><option value="spearman">spearman</option>'
                '<option value="pearson">pearson</option></select></label> '
                '<label>permutations <input name="permutations" value="199" size="5"></label> ',
            ),
            _form(
                token,
                "longitudinal",
                "longitudinal",
                extra='<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>metrics_tsv <input name="metrics_tsv" placeholder="alpha_samples.tsv"></label> '
                '<label>subject <input name="subject_col" value="subject" size="8"></label> '
                '<label>time <input name="time_col" value="time" size="6"></label> '
                '<label>order <input name="time_order" placeholder="T0,T1" required size="10"></label> '
                '<label>table <input name="table" placeholder="em vez de metrics_tsv" size="16"></label> ',
            ),
            _form(
                token,
                "decontam-py",
                "decontam-py",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>method <select name="method"><option value="auto">auto</option>'
                '<option value="prevalence">prevalence</option><option value="frequency">frequency</option>'
                '<option value="combined">combined</option></select></label> '
                '<label>neg_col <input name="neg_col" placeholder="is_control" size="10"></label> '
                '<label>conc_col <input name="conc_col" placeholder="dna_conc" size="10"></label> '
                '<label>threshold <input name="threshold" value="0.1" size="5"></label> '
                '<label>neg_value <input name="neg_value" placeholder="opcional" size="10"></label> '
                '<label>batch_col <input name="batch_col" placeholder="opcional" size="10"></label> ',
            ),
            _form(
                token,
                "collapse-taxa",
                "collapse-taxa",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>taxonomy <input name="taxonomy" placeholder="taxonomy.tsv" required></label> '
                '<label>rank <select name="rank"><option value="genus">genus</option>'
                '<option value="family">family</option><option value="phylum">phylum</option>'
                '<option value="species">species</option></select></label> '
                '<label>unclass <select name="unclassified_mode"><option value="ancestor">ancestor</option>'
                '<option value="merge_all">merge_all</option><option value="drop">drop</option></select></label> ',
            ),
            _form(
                token,
                "core-microbiome",
                "core-microbiome",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>prev <input name="core_prevalence" value="0.8" size="5"></label> '
                '<label>det <input name="core_detection" value="0.001" size="6"></label> '
                '<label>metadata <input name="metadata" placeholder="opcional" size="10"></label> '
                '<label>group <input name="group_col" placeholder="opcional" size="8"></label> ',
            ),
            _form(
                token,
                "batch-audit",
                "batch-audit",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>batch <input name="batch_col" value="study" size="8"></label> '
                '<label>target <input name="target_col" placeholder="opcional" size="8"></label> '
                '<label>adjust <select name="adjust"><option value="none">none</option>'
                '<option value="clr_center">clr_center</option><option value="clr_zscore">clr_zscore</option></select></label> ',
            ),
            _form(
                token,
                "community-types",
                "community-types",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>metric <select name="metric"><option value="jsd">jsd</option>'
                '<option value="braycurtis">braycurtis</option><option value="aitchison">aitchison</option>'
                '<option value="jaccard">jaccard</option></select></label> '
                '<label>method <select name="method"><option value="pam">pam</option>'
                '<option value="ward">ward</option><option value="both">both</option></select></label> '
                '<label>k <input name="k_range" value="2..4" size="6"></label> '
                '<label>seed <input name="seed" value="42" size="5"></label> '
                '<label>bootstraps <input name="bootstraps" value="30" size="4"></label> ',
            ),
            _form(
                token,
                "biomarker-eval",
                "biomarker-eval",
                extra='<label>predictions <input name="predictions" placeholder="preds.tsv" required></label> '
                '<label>y_true <input name="y_true_col" value="y_true" size="7"></label> '
                '<label>y_prob <input name="y_prob_col" value="y_prob" size="7"></label> '
                '<label>study <input name="study_col" placeholder="opcional" size="8"></label> '
                '<label>seed <input name="seed" value="42" size="5"></label> '
                '<label>bootstraps <input name="bootstraps" value="200" size="5"></label> ',
            ),
            _form(
                token,
                "pathway-enrich",
                "pathway-enrich",
                extra='<label>stats <input name="stats" placeholder="ko_stats.tsv" required></label> '
                '<label>mode <select name="mode"><option value="both">both</option>'
                '<option value="ora">ora</option><option value="rank">rank</option></select></label> '
                '<label>library <select name="library"><option value="all_builtin">all_builtin</option>'
                '<option value="kegg_nitrogen">kegg_nitrogen</option><option value="kegg_sulfur">kegg_sulfur</option>'
                '<option value="kegg_carbon">kegg_carbon</option><option value="kegg_scfa">kegg_scfa</option>'
                '<option value="kegg_plastic_degradation">kegg_plastic_degradation</option>'
                '<option value="none">none</option></select></label> '
                '<label>score_col <input name="score_col" placeholder="opcional" size="9"></label> '
                '<label>q_col <input name="q_col" placeholder="opcional" size="9"></label> '
                '<label>q_thr <input name="q_threshold" value="0.05" size="5"></label> '
                '<label>gmt <input name="gmt" placeholder="opcional .gmt" size="12"></label> '
                '<label>gene_sets <input name="gene_sets" placeholder="opcional .tsv" size="12"></label> ',
            ),
            _form(
                token,
                "assembly",
                "assembly",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>tree <input name="tree" placeholder="opcional .nwk" size="12"></label> '
                '<label>null_reps <input name="null_reps" value="99" size="4"></label> '
                '<label>seed <input name="seed" value="42" size="5"></label> '
                '<label><input type="checkbox" name="prune_missing" value="yes"> prune</label> '
                '<label><input type="checkbox" name="midpoint_root" value="yes"> midpoint_root</label> ',
            ),
            _form(
                token,
                "sensitivity",
                "sensitivity",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>group <input name="group_col" value="diagnosis" size="9"></label> '
                '<label>prevs <input name="prevalences" value="0.0,0.05,0.1" size="11"></label> '
                '<label>pcs <input name="pseudocounts" value="0.1,0.5,1.0" size="10"></label> '
                '<label>depths <input name="depths" placeholder="opcional" size="8"></label> '
                '<label>permutations <input name="permutations" value="199" size="5"></label> ',
            ),
            _form(
                token,
                "niche-audit",
                "niche-audit",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>metadata <input name="metadata" placeholder="opcional" size="10"></label> '
                '<label>group <input name="group_col" placeholder="opcional" size="8"></label> '
                '<label>func <input name="functional_table" placeholder="opcional KO" size="10"></label> '
                '<label>seed <input name="seed" value="42" size="5"></label> ',
            ),
            _form(
                token,
                "env-gradient",
                "env-gradient",
                extra='<label>dist <input name="dist" placeholder="dist.tsv" required></label> '
                '<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>env_cols <input name="env_cols" placeholder="pH,temp" required size="12"></label> '
                '<label>method <select name="method"><option value="spearman">spearman</option>'
                '<option value="pearson">pearson</option></select></label> '
                '<label>seed <input name="seed" value="42" size="5"></label> '
                '<label>permutations <input name="permutations" value="199" size="5"></label> ',
            ),
            _form(
                token,
                "outlier-audit",
                "outlier-audit",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>taxonomy <input name="taxonomy" placeholder="opcional" size="10"></label> '
                '<label>pcs <input name="pcs" value="5" size="3"></label> '
                '<label>metadata <input name="metadata" placeholder="opcional" size="10"></label> '
                '<label>group_col <input name="group_col" placeholder="opcional" size="10"></label> ',
            ),
            _form(
                token,
                "source-track",
                "source-track",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>role <input name="role_col" value="SourceSink" size="9"></label> '
                '<label>env <input name="env_col" value="Env" size="6"></label> '
                '<label>boots <input name="bootstraps" value="50" size="4"></label> ',
            ),
            _form(
                token,
                "temporal-dynamics",
                "temporal-dynamics",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>time <input name="time_col" value="day" size="6" required></label> '
                '<label>subject <input name="subject_col" placeholder="opcional" size="8"></label> '
                '<label>perturb_t <input name="perturbation_time" placeholder="opcional" size="6"></label> '
                '<label>metric <select name="metric"><option value="braycurtis">braycurtis</option><option value="aitchison">aitchison</option><option value="jaccard">jaccard</option></select></label> ',
            ),
        ]
    )

    pal_opts = "".join(
        f'<option value="{p}">{p}</option>' for p in ("okabe_ito", "tol_bright", "viridis", "cividis")
    )
    figure_forms = "\n".join(
        [
            _form(
                token,
                "figure-pcoa",
                "figure pcoa",
                extra='<label>dist <input name="dist" placeholder="dist.tsv"></label> '
                '<label>metadata <input name="metadata" placeholder="opcional" size="10"></label> '
                '<label>group <input name="group_col" placeholder="opcional" size="8"></label> '
                f'<label>palette <select name="palette">{pal_opts}</select></label> ',
            ),
            _form(
                token,
                "figure-rarefaction",
                "figure rarefaction",
                extra='<label>rarefaction <input name="rarefaction" placeholder="padrão workspace" size="14"></label> '
                '<label>metric <select name="metric"><option value="observed">observed</option>'
                '<option value="shannon">shannon</option><option value="simpson">simpson</option>'
                '<option value="coverage">coverage</option></select></label> '
                f'<label>palette <select name="palette">{pal_opts}</select></label> ',
            ),
            _form(
                token,
                "figure-taxa-bar",
                "figure taxa-bar",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>metadata <input name="metadata" placeholder="opcional" size="10"></label> '
                '<label>group <input name="group_col" placeholder="opcional" size="8"></label> '
                '<label>top_n <input name="top_n" value="10" size="3"></label> ',
            ),
            _form(
                token,
                "figure-volcano",
                "figure volcano",
                extra='<label>results <input name="results" placeholder="da_results.tsv" required></label> '
                '<label>term <input name="term" placeholder="opcional" size="8"></label> ',
            ),
            _form(
                token,
                "figure-heatmap",
                "figure heatmap",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>metadata <input name="metadata" placeholder="opcional" size="10"></label> '
                '<label>annot <input name="annot_cols" placeholder="opcional" size="9"></label> '
                '<label>top_n <input name="top_n" value="30" size="3"></label> ',
            ),
            _form(
                token,
                "figure-network",
                "figure network",
                extra='<label>edges <input name="edges" placeholder="padrão workspace" size="14"></label> '
                '<label>layout <select name="layout"><option value="spring">spring</option>'
                '<option value="circular">circular</option></select></label> ',
            ),
            _form(
                token,
                "figure-richness",
                "figure richness",
                extra='<label>hill <input name="hill_curve" placeholder="padrão workspace" size="14"></label> '
                '<label>accum <input name="accumulation" placeholder="padrão workspace" size="14"></label> ',
            ),
        ]
    )

    v2_forms = "\n".join(
        [
            _form(
                token,
                "aldex",
                "aldex",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>group <input name="group_col" value="diagnosis" size="9"></label> '
                '<label>denom <select name="denom"><option value="all">all</option><option value="iqlr">iqlr</option></select></label> '
                '<label>mc_samples <input name="mc_samples" value="128" size="5"></label> ',
            ),
            _form(
                token,
                "maaslin",
                "maaslin",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>fixed <input name="fixed_effects" value="diagnosis" size="12"></label> '
                '<label>random <input name="random_effect" placeholder="opcional" size="8"></label> '
                '<label>normalization <select name="normalization"><option value="tss">tss</option><option value="clr">clr</option><option value="none">none</option></select></label> '
                '<label>transform <select name="transform"><option value="log">log</option><option value="ast">ast</option><option value="none">none</option></select></label> ',
            ),
            _form(
                token,
                "diff-prevalence",
                "diff-prevalence (presença, não quantidade)",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>fixed <input name="fixed_effects" value="diagnosis" size="12"></label> '
                '<label>leituras no modelo <select name="depth_covariate"><option value="reads">reads</option><option value="log">log</option><option value="none">none</option></select></label> ',
            ),
            _form(
                token,
                "varpart",
                "varpart",
                extra='<label>dist <input name="dist" placeholder="dist.tsv" required></label> '
                '<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>B1 <input name="block1" value="diagnosis" size="10"></label> '
                '<label>B2 <input name="block2" value="study" size="10"></label> '
                '<label>permutations <input name="permutations" value="199" size="5"></label> ',
            ),
            _form(
                token,
                "procrustes",
                "procrustes",
                extra='<label>input_a <input name="input_a" placeholder="dist_a.tsv" required></label> '
                '<label>input_b <input name="input_b" placeholder="dist_b.tsv" required></label> '
                '<label>permutations <input name="permutations" value="199" size="5"></label> ',
            ),
            _form(
                token,
                "richness-extrap",
                "richness-extrap",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>steps <input name="steps" value="10" size="4"></label> '
                '<label>permutations <input name="permutations" value="199" size="5"></label> ',
            ),
            _form(
                token,
                "submission-prep",
                "submission-prep",
                extra='<label>metadata <input name="metadata" placeholder="metadata.tsv" required></label> '
                '<label>portal <select name="portal"><option value="both">both</option>'
                '<option value="ena">ena</option><option value="ncbi">ncbi</option></select></label> '
                '<label>fastq_dir <input name="fastq_dir" placeholder="opcional" size="10"></label> '
                '<label>package <select name="package"><option value="mimarks-survey">mimarks-survey</option><option value="mimarks-soil">mimarks-soil</option><option value="mimarks-human">mimarks-human</option><option value="mimarks-water">mimarks-water</option><option value="mimarks-plant">mimarks-plant</option></select></label> '
                '<label>layout <select name="layout"><option value="paired">paired</option><option value="single">single</option></select></label> '
                '<label>study_accession <input name="study_accession" placeholder="PRJEB... ou PRJNA..." size="14"></label> '
                '<label>organism <input name="organism" placeholder="soil metagenome" size="14"></label> '
                '<label>instrument <input name="instrument" placeholder="em branco se vazio" size="14"></label> '
                '<label>platform <input name="platform" placeholder="ILLUMINA" size="9"></label> '
                '<label>library_strategy <input name="library_strategy" placeholder="AMPLICON" size="9"></label> '
                '<label>library_source <input name="library_source" placeholder="METAGENOMIC" size="11"></label> '
                '<label>library_selection <input name="library_selection" placeholder="PCR" size="6"></label> ',
            ),
            _form(
                token,
                "submission-verify",
                "submission-verify",
                extra='<label>manifest <input name="manifest" placeholder="padrão workspace" size="14"></label> ',
            ),
            _form(
                token,
                "biom-convert",
                "biom-convert",
                extra='<label>input <input name="input" placeholder="counts.tsv" required></label> '
                '<label>to <select name="to_format"><option value="biom-hdf5">biom-hdf5</option>'
                '<option value="biom-json">biom-json</option><option value="tsv">tsv</option></select></label> ',
            ),
            _form(
                token,
                "qza-export",
                "qza-export",
                extra='<label>input <input name="input" placeholder="counts.tsv" required></label> '
                '<label>dir <select name="direction"><option value="to-qza">to-qza</option>'
                '<option value="from-qza">from-qza</option></select></label> '
                '<label>type <select name="semantic_type"><option value="FeatureTable[Frequency]">FeatureTable[Frequency]</option>'
                '<option value="FeatureData[Taxonomy]">FeatureData[Taxonomy]</option>'
                '<option value="Phylogeny[Rooted]">Phylogeny[Rooted]</option>'
                '<option value="DistanceMatrix">DistanceMatrix</option></select></label> ',
            ),
            _form(
                token,
                "export-r-script",
                "export-r-script",
                extra='<label>table <input name="table" placeholder="counts.tsv" required></label> '
                '<label>target <select name="target"><option value="phyloseq">phyloseq</option>'
                '<option value="mia">mia</option><option value="spieceasi">spieceasi</option>'
                '<option value="vegan">vegan</option><option value="all">all</option></select></label> '
                '<label>metadata <input name="metadata" placeholder="metadata.tsv" size="10"></label> ',
            ),
        ]
    )

    cat_rows = "".join(
        f'<tr><td><code>{_esc(a["kind"])}</code></td>'
        f'<td><a href="/bioinfo/artifact/{_esc(a["stem"])}"><code>{_esc(a["stem"])}</code></a></td>'
        f'<td>{_esc(a.get("run") or a.get("metric") or a.get("prefix") or "")}</td>'
        f'<td><code>{_esc((a["source"].get("sha256") or "")[:16])}</code></td></tr>'
        for a in cat["artifacts"]
    )
    cat_tbl = (
        "<table><tr><th>tipo</th><th>artefato</th><th>escopo</th><th>sha256 (16)</th></tr>"
        f"{cat_rows}</table>"
        if cat_rows
        else "<p>nenhum artefato de bioinformática registrado neste workspace</p>"
    )

    rendered_sections, _ = report._render_bioinfo_sections(ws, known_runs)
    visuals = "\n".join(rendered_sections) if rendered_sections else "<p>sem resultados registrados</p>"

    body = (
        (f'<p class="msg">{_esc(msg)}</p>' if msg else "")
        + _running_note(jobs)
        + f"<fieldset><legend>comandos de bioinformática do workspace</legend>{ws_btns}</fieldset>"
        + f"<fieldset><legend>por corrida: FASTQ, espécies e plasmídeos</legend>{run_forms}</fieldset>"
        + f"<fieldset><legend>análises sobre arquivos do workspace (caminhos relativos ao workspace)</legend>{file_forms}</fieldset>"
        + f"<fieldset><legend>figuras de publicação (SVG + PNG determinísticos)</legend>{figure_forms}</fieldset>"
        + f"<fieldset><legend>estatística avançada, submissão local e ponte QIIME 2 / BIOM / R</legend>{v2_forms}</fieldset>"
        + f"<h3>artefatos registrados ({cat['total_artifacts']})</h3>"
        + cat_tbl
        + _source(cat["source"])
        + "<h3>tabelas e gráficos registrados</h3>"
        + visuals
    )
    return _page(ws, "Bioinformática", body, refresh=jobs.running() is not None)


def page_bioinfo_artifact(ws: Workspace, stem: str) -> str:
    safe_stem = q._check_safe_token(stem, "artefato")
    if safe_stem == "refdb":
        path = ws.home / "refdb.json"
    elif safe_stem == "folds":
        path = ws.home / "ml" / "folds.json"
    else:
        path = q._safe_metrics_path(ws, f"{safe_stem}.json")
    if not path.is_file():
        raise q.QueryError(f"artefato não encontrado neste workspace: {safe_stem}")
    data = json.loads(path.read_text(encoding="utf-8"))
    src = q._source(path)
    body = f'<p><a href="/bioinfo">voltar para bioinfo</a></p><pre>{_json(data)}</pre>' + _source(src)
    return _page(ws, f"Artefato {safe_stem}", body)


def page_ledger(ws: Workspace) -> str:
    ver = q.ledger_verify(ws)
    tail = q.ledger_tail(ws, 100)
    rows = "".join(
        f"<tr><td>{_esc(e.get('ts'))}</td><td>{_esc(e.get('event'))}</td><td>{_esc(e.get('actor'))}</td>"
        f"<td><code>{_esc(json.dumps(e.get('data'), ensure_ascii=False)[:400])}</code></td>"
        f"<td><code>{_esc((e.get('hash') or '')[:12])}</code></td></tr>"
        for e in reversed(tail["entries"])
    )
    body = (
        f"<p>verify: ok={_esc(ver['ok'])} entradas={_esc(ver['entries'])} "
        f"quebra_na_linha={_esc(ver['broken_at_line'])} motivo={_esc(ver['reason'])}</p>"
        + f"<p>total de entradas: {_esc(tail['total_entries'])} (mostrando as últimas {len(tail['entries'])})</p>"
        + f"<table><tr><th>ts</th><th>evento</th><th>ator</th><th>dados</th><th>hash</th></tr>{rows}</table>"
        + _source(tail["source"])
    )
    return _page(ws, "Ledger", body)


JOB_STATUS_WORDS = {"running": "em andamento", "finished": "terminou"}


def page_jobs(ws: Workspace, jobs: JobManager) -> str:
    with jobs.lock:
        items = list(reversed(jobs.jobs))
    rows = "".join(
        f'<tr><td><a href="/job/{_esc(j.id)}">{_esc(j.id)}</a></td><td><code>amplisentinel {_esc(shlex.join(j.argv[2:]))}</code></td>'
        f"<td>{_esc(JOB_STATUS_WORDS[j.status])}</td><td>{_esc(j.exit_code)}</td></tr>"
        for j in items
    )
    body = (
        "<p>comandos iniciados nesta sessão da interface; o histórico completo está no ledger "
        "(eventos <code>ui_command</code> e <code>ui_command_finished</code>).</p>"
        + f"<table><tr><th>id</th><th>comando</th><th>situação</th><th>código de saída (0 = sem erro)</th></tr>{rows}</table>"
    )
    return _page(ws, "Comandos", body, refresh=jobs.running() is not None)


def page_job(ws: Workspace, job: Job) -> str:
    data = job.log_path.read_bytes() if job.log_path.exists() else b""
    text = data[-200_000:].decode("utf-8", errors="replace")
    body = (
        f"<p><code>amplisentinel {_esc(shlex.join(job.argv))}</code></p>"
        f"<p>situação: {_esc(JOB_STATUS_WORDS[job.status])}  código de saída: {_esc(job.exit_code)}  "
        f"início: {_esc(job.started)}  fim: {_esc(job.finished)}</p>"
        f"<h3>saída</h3><pre>{_esc(text)}</pre>"
        f'<p class="src">log: <code>{_esc(job.log_path)}</code>'
        + (f" sha256=<code>{_esc(job.log_sha256[:16])}</code>" if job.log_sha256 else "")
        + "</p>"
    )
    return _page(ws, f"Comando {job.id}", body, refresh=job.status == "running")


# ------------------------------------------------------------------ server


class UiServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # see listen.ExclusiveHTTPServer

    def __init__(self, ws: Workspace, port: int, launcher=default_launcher):
        super().__init__((HOST, port), Handler)
        self.ws = ws
        self.token = secrets.token_urlsafe(24)
        self.jobs = JobManager(ws, launcher)

    @property
    def port(self) -> int:
        return self.server_address[1]

    @property
    def url(self) -> str:
        return f"http://{HOST}:{self.port}/"

    def allowed_hosts(self) -> set[str]:
        return {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    def allowed_origins(self) -> set[str]:
        return {f"http://{h}" for h in self.allowed_hosts()}


class Handler(BaseHTTPRequestHandler):
    server: UiServer
    server_version = "AmpliSentinelUI"

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet
        return

    def _send(self, code: int, body: str, ctype: str = "text/html; charset=utf-8",
              headers: dict[str, str] | None = None) -> None:
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        # With "no-referrer" browsers send "Origin: null" with our own buttons, and do_POST refuses it.
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; img-src data:; form-action 'self'")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _host_ok(self) -> bool:
        return self.headers.get("Host", "") in self.server.allowed_hosts()

    def _redirect(self, location: str) -> None:
        self._send(303, "", headers={"Location": location})

    def do_GET(self) -> None:
        if not self._host_ok():
            self._send(403, "host não permitido", "text/plain; charset=utf-8")
            return
        ws, srv = self.server.ws, self.server
        path = unquote(urlparse(self.path).path)
        try:
            if path == "/":
                self._send(200, page_home(ws, srv.token, srv.jobs))
            elif path == "/steps":
                self._send(200, page_steps(ws))
            elif path.startswith("/steps/"):
                self._send(200, page_steps(ws, path[len("/steps/"):]))
            elif path == "/watch":
                self._send(200, page_watch(ws, srv.token, srv.jobs))
            elif path == "/bioinfo":
                self._send(200, page_bioinfo(ws, srv.token, srv.jobs))
            elif path.startswith("/bioinfo/artifact/"):
                self._send(200, page_bioinfo_artifact(ws, path[len("/bioinfo/artifact/"):]))
            elif path.startswith("/run/"):
                self._send(200, page_run(ws, srv.token, srv.jobs, path[len("/run/"):]))
            elif path == "/ledger":
                self._send(200, page_ledger(ws))
            elif path == "/jobs":
                self._send(200, page_jobs(ws, srv.jobs))
            elif path.startswith("/job/"):
                job = srv.jobs.get(path[len("/job/"):])
                if job is None:
                    self._send(404, _page(ws, "Comando", "<p>comando não encontrado nesta sessão</p>"))
                else:
                    self._send(200, page_job(ws, job))
            elif path == "/report":
                text, _ = report.render_report_html(ws)
                self._send(200, text)
            else:
                self._send(404, _page(ws, "404", "<p>página não encontrada</p>"))
        except q.QueryError as exc:
            self._send(404, _page(ws, "Erro", f'<p class="msg">{_esc(exc)}</p>'))
        except Exception as exc:  # noqa: BLE001 (show the literal error, never hide it)
            self._send(500, _page(ws, "Erro", f"<pre>{_esc(type(exc).__name__)}: {_esc(exc)}</pre>"))

    do_HEAD = do_GET

    def do_POST(self) -> None:
        if not self._host_ok():
            self._send(403, "host não permitido", "text/plain; charset=utf-8")
            return
        origin = self.headers.get("Origin")
        if origin is not None and origin not in self.server.allowed_origins():
            self._send(403, "origem não permitida", "text/plain; charset=utf-8")
            return
        length = min(int(self.headers.get("Content-Length") or 0), 100_000)
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        form = {k: v[0] for k, v in parse_qs(raw, keep_blank_values=True).items()}
        if not secrets.compare_digest(form.get("token", ""), self.server.token):
            self._send(403, "token inválido", "text/plain; charset=utf-8")
            return
        path = urlparse(self.path).path
        if not path.startswith("/action/"):
            self._send(404, "", "text/plain; charset=utf-8")
            return
        ws = self.server.ws
        try:
            args = build_args(ws, path[len("/action/"):], form)
            job = self.server.jobs.start(args)
        except UiRefused as exc:
            self._send(409, page_home(ws, self.server.token, self.server.jobs, msg=f"recusado: {exc}"))
            return
        self._redirect(f"/job/{job.id}")


def _watch_thread(ws: Workspace, stop: threading.Event) -> None:
    """Look at the declared folders while the dashboard is open. Without folders it does nothing."""
    try:
        watch.keep_watching(ws, stop, say=lambda text: print(f"vigia: {text}", flush=True))
    except watch.AlreadyWatching as exc:
        print(f"vigia não iniciado aqui: {exc}", flush=True)


def _serve_until_stopped(srv: UiServer) -> None:
    """Ctrl+C closes the dashboard. With a command running, the first one only announces it."""
    try:
        srv.serve_forever()
        return
    except KeyboardInterrupt:
        job = srv.jobs.running()
    if job is None:
        return
    print(f"\nainda em execução: amplisentinel {' '.join(job.argv[2:])}\n"
          "O painel fecha quando esse comando terminar. Ctrl+C de novo interrompe o comando também.", flush=True)

    def close_when_done() -> None:
        while srv.jobs.running() is not None:
            time.sleep(0.2)
        srv.shutdown()

    threading.Thread(target=close_when_done, daemon=True).start()
    try:
        srv.serve_forever()
        return
    except KeyboardInterrupt:
        job = srv.jobs.running()
    if job is None:
        return
    print(f"\ninterrompendo: amplisentinel {' '.join(job.argv[2:])}", flush=True)
    interrupt_process(job.proc)
    try:
        srv.jobs.wait_all(timeout=INTERRUPT_WAIT_S + 15)
    except KeyboardInterrupt:
        pass
    print("comando ainda em execução" if srv.jobs.running() else "comando interrompido", flush=True)


def serve(ws: Workspace, port: int = DEFAULT_PORT, open_browser: bool = True,
          with_listener: bool = True, with_watch: bool = True) -> None:
    try:
        srv = UiServer(ws, port)
    except (OSError, OverflowError) as exc:
        raise ConfigError(f"{listen.port_problem(exc, port)}; "
                          "outra porta: amplisentinel ui --port <NÚMERO>") from None
    print(f"AmpliSentinel UI: {srv.url}  workspace={ws.name}  (Ctrl+C para parar)", flush=True)
    weblog = None
    if with_listener:
        try:
            weblog = listen.make_server(ws)
        except OSError as exc:
            print(f"receptor weblog não iniciado: {listen.port_problem(exc, settings(ws).weblog_port)}. "
                  "O pipeline roda igual; o ledger fica sem o registro de cada tarefa. "
                  "A porta é run.weblog_port em amplisentinel.yaml", flush=True)
        else:
            threading.Thread(target=weblog.serve_forever, daemon=True).start()
            host, wport = weblog.server_address[:2]
            print(f"receptor weblog: http://{host}:{wport}/events", flush=True)
    stop = threading.Event()
    if with_watch:
        threading.Thread(target=_watch_thread, args=(ws, stop), daemon=True).start()
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(srv.url)).start()
    try:
        _serve_until_stopped(srv)
    finally:
        stop.set()
        srv.server_close()
        if weblog is not None:
            weblog.shutdown()
            weblog.server_close()
