"""Read-only queries over one workspace.

Shared by the CLI and the MCP server. Every function returns plain data with
the source file and its sha256, so any value can be traced back. Nothing here
writes, and nothing here interprets.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from .workspace import Workspace


class QueryError(Exception):
    pass


def _source(path: Path) -> dict:
    if not path.exists():
        return {"path": str(path), "exists": False}
    return {
        "path": str(path),
        "exists": True,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _check_run(ws: Workspace, run: str) -> None:
    known = set(ws.state.all()) | set(ws.configured_runs())
    if run not in known:
        raise QueryError(f"corrida desconhecida neste workspace: {run}")


def workspace_info(ws: Workspace) -> dict:
    meta = ws.meta
    return {
        "workspace": ws.name,
        "title": meta.get("title"),
        "description": meta.get("description"),
        "runs_configured": ws.configured_runs(),
        "sources": [_source(ws.root / "amplisentinel.yaml"), _source(ws.runs_file)],
    }


def status(ws: Workspace) -> dict:
    states = ws.state.all()
    counts: dict[str, int] = {}
    for st in states.values():
        counts[st] = counts.get(st, 0) + 1
    return {
        "workspace": ws.name,
        "runs": dict(sorted(states.items())),
        "counts_by_state": counts,
        "source": _source(ws.state.path),
    }


def run_detail(ws: Workspace, run: str) -> dict:
    _check_run(ws, run)
    events = [
        e for e in ws.ledger.entries()
        if (e.get("data") or {}).get("run") == run
    ]
    return {
        "workspace": ws.name,
        "run": run,
        "state": ws.state.get(run),
        "ledger_events": events,
        "source": _source(ws.ledger.path),
    }


def run_metrics(ws: Workspace, run: str) -> dict:
    _check_run(ws, run)
    path = ws.metrics_dir / f"{run}.json"
    values = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {
        "workspace": ws.name,
        "run": run,
        "metrics": values,
        "rules_in_use": ws.rules(),
        "source": _source(path),
        "rules_source": _source(ws.rules_file),
    }


def inventory(ws: Workspace, study: str | None = None) -> dict:
    path = ws.inventory_dir / "projects.tsv"
    rows: list[dict] = []
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
    if study is not None:
        rows = [r for r in rows if r.get("project") == study]
    return {"workspace": ws.name, "studies": rows, "source": _source(path)}


def ledger_tail(ws: Workspace, n: int = 20) -> dict:
    n = max(1, min(int(n), 500))
    entries = ws.ledger.entries()
    return {
        "workspace": ws.name,
        "total_entries": len(entries),
        "entries": entries[-n:],
        "source": _source(ws.ledger.path),
    }


def ledger_verify(ws: Workspace) -> dict:
    res = ws.ledger.verify()
    return {
        "workspace": ws.name,
        "ok": res.ok,
        "entries": res.entries,
        "broken_at_line": res.broken_at,
        "reason": res.reason,
        "source": _source(ws.ledger.path),
    }


def errors(ws: Workspace, run: str | None = None) -> dict:
    if run is not None:
        _check_run(ws, run)
    out = []
    for e in ws.ledger.entries():
        if e.get("event") != "error":
            continue
        if run is not None and (e.get("data") or {}).get("run") != run:
            continue
        out.append(e)
    return {"workspace": ws.name, "run": run, "errors": out, "source": _source(ws.ledger.path)}


def reconciliation(ws: Workspace, run: str | None = None) -> dict:
    if run is not None:
        _check_run(ws, run)
    path = ws.inventory_dir / "reconciliation.tsv"
    rows: list[dict] = []
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
    if run is not None:
        rows = [r for r in rows if r.get("run") == run]
    return {"workspace": ws.name, "run": run, "rows": rows, "source": _source(path)}


def fetch_manifest(ws: Workspace, run: str) -> dict:
    _check_run(ws, run)
    path = ws.root / "runs" / run / "fetch_manifest.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "run": run, "manifest": data, "source": _source(path)}


def process_events(ws: Workspace, run: str) -> dict:
    _check_run(ws, run)
    wanted = {"process_started", "process_completed", "process_failed"}
    events = [
        e for e in ws.ledger.entries()
        if e.get("event") in wanted and (e.get("data") or {}).get("run") == run
    ]
    return {"workspace": ws.name, "run": run, "events": events, "source": _source(ws.ledger.path)}


def between_metrics(ws: Workspace) -> dict:
    path = ws.metrics_dir / "between.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "between": data, "source": _source(path)}


def permdisp_metrics(ws: Workspace) -> dict:
    path = ws.metrics_dir / "permdisp.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "permdisp": data, "source": _source(path)}


def primers_report(ws: Workspace, run: str) -> dict:
    _check_run(ws, run)
    path = ws.metrics_dir / f"primers_{run}.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "run": run, "primers": data, "source": _source(path)}


def qc_profile_report(ws: Workspace, run: str) -> dict:
    _check_run(ws, run)
    path = ws.metrics_dir / f"qc_profile_{run}.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "run": run, "qc_profile": data, "source": _source(path)}


def metadata_validation(ws: Workspace) -> dict:
    path = ws.metrics_dir / "metadata_validation.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "metadata_validation": data, "source": _source(path)}


def confounders_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "confounders.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "confounders": data, "source": _source(path)}


def taxonomy_check_report(ws: Workspace, run: str | None = None) -> dict:
    if run is not None:
        _check_run(ws, run)
    suffix = f"_{run}" if run else ""
    path = ws.metrics_dir / f"taxonomy_check{suffix}.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "run": run, "taxonomy_check": data, "source": _source(path)}


def region_compat_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "region_compat.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "region_compat": data, "source": _source(path)}


def refdb_registry(ws: Workspace) -> dict:
    path = ws.home / "refdb.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "refdb": data, "source": _source(path)}


def clr_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = prefix or "clr"
    path = ws.metrics_dir / f"{pfx}.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "clr": data, "source": _source(path)}


def alpha_diversity(ws: Workspace) -> dict:
    path = ws.metrics_dir / "alpha.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "alpha": data, "source": _source(path)}


def beta_diversity(ws: Workspace, metric: str | None = None) -> dict:
    m = metric or "braycurtis"
    path = ws.metrics_dir / f"beta_{m}.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "metric": m, "beta": data, "source": _source(path)}


def diff_abund_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = prefix or "diff_abund_ancombc"
    path = ws.metrics_dir / f"{pfx}.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "diff_abund": data, "source": _source(path)}


def da_consensus_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "da_consensus.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "da_consensus": data, "source": _source(path)}


def indval_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "indval.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "indval": data, "source": _source(path)}


def cooccurrence_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "cooccurrence.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "cooccurrence": data, "source": _source(path)}


def functional_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = prefix or "functional_picrust2"
    path = ws.metrics_dir / f"{pfx}.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "functional": data, "source": _source(path)}


def mags_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "mags.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "mags": data, "source": _source(path)}


def asv_search_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "asv_search.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "asv_search": data, "source": _source(path)}


def ml_audit_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "ml_audit.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "ml_audit": data, "source": _source(path)}


def folds(ws: Workspace) -> dict:
    path = ws.home / "ml" / "folds.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "folds": data, "source": _source(path)}
