"""Read-only queries over one workspace.

Shared by the CLI and the MCP server. Every function returns plain data with
the source file and its sha256, so any value can be traced back. Nothing here
writes, and nothing here interprets.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

from .nextflow_log import pipeline_errors
from .workspace import Workspace

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class QueryError(Exception):
    pass


def _source(path: Path) -> dict:
    if not path.exists():
        return {"path": str(path), "exists": False}
    if path.is_dir():
        return {"path": str(path), "exists": True}
    return {
        "path": str(path),
        "exists": True,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _check_safe_token(value: str, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise QueryError(f"{label} inválido neste workspace")
    if ".." in value or "/" in value or "\\" in value or "\x00" in value:
        raise QueryError(f"{label} inválido neste workspace: {value}")
    if not _SAFE_TOKEN_RE.match(value):
        raise QueryError(f"{label} inválido neste workspace: {value}")
    return value


def _safe_metrics_path(ws: Workspace, filename: str) -> Path:
    base = ws.metrics_dir.resolve()
    target = (ws.metrics_dir / filename).resolve()
    if target.parent != base:
        raise QueryError(f"identificador fora do diretório de métricas: {filename}")
    return ws.metrics_dir / filename


def _check_run(ws: Workspace, run: str) -> None:
    if not isinstance(run, str) or not run:
        raise QueryError(f"corrida desconhecida neste workspace: {run}")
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
    """`error` events of the ledger. For one run, also what its last pipeline execution wrote in its own log."""
    if run is not None:
        _check_run(ws, run)
    out = []
    for e in ws.ledger.entries():
        if e.get("event") != "error":
            continue
        if run is not None and (e.get("data") or {}).get("run") != run:
            continue
        out.append(e)
    data = {"workspace": ws.name, "run": run, "errors": out, "source": _source(ws.ledger.path)}
    if run is not None:
        data["pipeline_log"] = pipeline_errors(ws.root / "runs" / run)
    return data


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
    path = _safe_metrics_path(ws, f"primers_{run}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "run": run, "primers": data, "source": _source(path)}


def qc_profile_report(ws: Workspace, run: str) -> dict:
    _check_run(ws, run)
    path = _safe_metrics_path(ws, f"qc_profile_{run}.json")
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
    path = _safe_metrics_path(ws, f"taxonomy_check{suffix}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "run": run, "taxonomy_check": data, "source": _source(path)}


def region_compat_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "region_compat.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "region_compat": data, "source": _source(path)}


def refdb_registry(ws: Workspace) -> dict:
    path = ws.home / "refdb.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    ver_path = ws.metrics_dir / "refdb_verification.json"
    ver_data = json.loads(ver_path.read_text(encoding="utf-8")) if ver_path.exists() else None
    return {
        "workspace": ws.name,
        "refdb": data,
        "source": _source(path),
        "verification": ver_data,
        "verification_source": _source(ver_path),
    }


def clr_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "clr" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "clr": data, "source": _source(path)}


def alpha_diversity(ws: Workspace) -> dict:
    path = ws.metrics_dir / "alpha.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "alpha": data, "source": _source(path)}


def alpha_lmm_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "alpha_lmm.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "alpha_lmm": data, "source": _source(path)}


def rarefaction_curve_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "rarefaction_curve.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "rarefaction_curve": data, "source": _source(path)}


def richness_extrap_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "richness_extrap" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "richness_extrap": data, "source": _source(path)}


def beta_diversity(ws: Workspace, metric: str | None = None) -> dict:
    m = "braycurtis" if metric is None else _check_safe_token(metric, "metric")
    path = _safe_metrics_path(ws, f"beta_{m}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "metric": m, "beta": data, "source": _source(path)}


def diff_abund_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "diff_abund_ancombc" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "diff_abund": data, "source": _source(path)}


def aldex_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "aldex" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "aldex": data, "source": _source(path)}


def maaslin_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "maaslin" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "maaslin": data, "source": _source(path)}


def diff_prevalence_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "diff_prevalence" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "diff_prevalence": data, "source": _source(path)}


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


def cooccurrence_compare_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "cooccurrence_compare.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "cooccurrence_compare": data, "source": _source(path)}


def functional_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "functional_picrust2" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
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


def meta_effect_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "meta_effect.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "meta_effect": data, "source": _source(path)}


def power_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "power.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "power": data, "source": _source(path)}


def phylo_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "phylo.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "phylo": data, "source": _source(path)}


def seq_qc_report(ws: Workspace, run: str | None = None) -> dict:
    if run is not None:
        _check_run(ws, run)
    suffix = f"_{run}" if run else ""
    path = _safe_metrics_path(ws, f"seq_qc{suffix}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "run": run, "seq_qc": data, "source": _source(path)}


def mixs_export_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "mixs_export.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "mixs_export": data, "source": _source(path)}


def metadata_reconcile_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "metadata_reconcile.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "metadata_reconcile": data, "source": _source(path)}


def bio_export_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "bio_export" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "bio_export": data, "source": _source(path)}


def bundle_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "bundle.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "bundle": data, "source": _source(path)}


def doctor_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "doctor.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "doctor": data, "source": _source(path)}


def db_rda_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "db_rda.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "db_rda": data, "source": _source(path)}


def varpart_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "varpart" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "varpart": data, "source": _source(path)}


def procrustes_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "procrustes" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "procrustes": data, "source": _source(path)}


def mantel_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "mantel.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "mantel": data, "source": _source(path)}


def longitudinal_report(ws: Workspace) -> dict:
    path = ws.metrics_dir / "longitudinal.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "longitudinal": data, "source": _source(path)}


def decontam_py_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "decontam_py" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "decontam_py": data, "source": _source(path)}


def collapse_taxa_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "collapse_taxa_genus" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "collapse_taxa": data, "source": _source(path)}


def profile_table_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "profile_table_species" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "profile_table": data, "source": _source(path)}


def plasmids_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "plasmids" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "plasmids": data, "source": _source(path)}


def core_microbiome_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "core_microbiome" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "core_microbiome": data, "source": _source(path)}


def batch_audit_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "batch_audit" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "batch_audit": data, "source": _source(path)}


def community_types_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "community_types" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "community_types": data, "source": _source(path)}


def biomarker_eval_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "biomarker_eval" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "biomarker_eval": data, "source": _source(path)}


def pathway_enrich_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "pathway_enrich" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "pathway_enrich": data, "source": _source(path)}


def assembly_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "assembly" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "assembly": data, "source": _source(path)}


def sensitivity_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "sensitivity" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "sensitivity": data, "source": _source(path)}


def niche_audit_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "niche_audit" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "niche_audit": data, "source": _source(path)}


def env_gradient_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "env_gradient" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "env_gradient": data, "source": _source(path)}


def outlier_audit_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "outlier_audit" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "outlier_audit": data, "source": _source(path)}


def source_track_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "source_track" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "source_track": data, "source": _source(path)}


def temporal_dynamics_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "temporal_dynamics" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "temporal_dynamics": data, "source": _source(path)}


def figure_report(ws: Workspace, prefix: str | None = None) -> dict:
    """Return one figure manifest (when prefix is given) or list all recorded figures."""
    if prefix is None:
        items: list[dict] = []
        if ws.metrics_dir.exists():
            for p in sorted(ws.metrics_dir.glob("figure_*.json"), key=lambda x: x.name):
                if not p.is_file():
                    continue
                data = json.loads(p.read_text(encoding="utf-8"))
                items.append(
                    {
                        "prefix": p.stem,
                        "figure_type": data.get("figure_type"),
                        "title": data.get("title"),
                        "palette": data.get("palette"),
                        "format": data.get("format"),
                        "dpi": data.get("dpi"),
                        "seed": data.get("seed"),
                        "artifacts": data.get("artifacts"),
                        "source": _source(p),
                    }
                )
        return {
            "workspace": ws.name,
            "figures_count": len(items),
            "figures": items,
            "source": _source(ws.metrics_dir),
        }

    tok = _check_safe_token(prefix, "prefix")
    pfx = tok if tok.startswith("figure_") else f"figure_{tok}"
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "figure": data, "source": _source(path)}


def submission_prep_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "submission" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "submission_prep": data, "source": _source(path)}


def submission_verify_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "submission_verify" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "submission_verify": data, "source": _source(path)}


def biom_convert_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "biom_convert" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "biom_convert": data, "source": _source(path)}


def qza_export_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "qza_interop" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "qza_export": data, "source": _source(path)}


def r_script_report(ws: Workspace, prefix: str | None = None) -> dict:
    pfx = "r_script_phyloseq" if prefix is None else _check_safe_token(prefix, "prefix")
    path = _safe_metrics_path(ws, f"{pfx}.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "prefix": pfx, "r_script": data, "source": _source(path)}


_EXACT_METRIC_KINDS: dict[str, str] = {
    "between": "between",
    "permdisp": "permdisp",
    "metadata_validation": "metadata_validation",
    "confounders": "confounders",
    "taxonomy_check": "taxonomy_check",
    "region_compat": "region_compat",
    "refdb_verification": "refdb_verification",
    "alpha": "alpha",
    "alpha_lmm": "alpha_lmm",
    "rarefaction_curve": "rarefaction_curve",
    "da_consensus": "da_consensus",
    "indval": "indval",
    "cooccurrence": "cooccurrence",
    "cooccurrence_compare": "cooccurrence_compare",
    "mags": "mags",
    "asv_search": "asv_search",
    "ml_audit": "ml_audit",
    "meta_effect": "meta_effect",
    "power": "power",
    "phylo": "phylo",
    "seq_qc": "seq_qc",
    "mixs_export": "mixs_export",
    "metadata_reconcile": "metadata_reconcile",
    "bio_export": "bio_export",
    "bundle": "bundle",
    "doctor": "doctor",
    "db_rda": "db_rda",
    "mantel": "mantel",
    "longitudinal": "longitudinal",
    "decontam_py": "decontam_py",
    "core_microbiome": "core_microbiome",
    "batch_audit": "batch_audit",
    "community_types": "community_types",
    "biomarker_eval": "biomarker_eval",
    "pathway_enrich": "pathway_enrich",
    "assembly": "assembly",
    "sensitivity": "sensitivity",
    "niche_audit": "niche_audit",
    "env_gradient": "env_gradient",
    "outlier_audit": "outlier_audit",
    "source_track": "source_track",
    "temporal_dynamics": "temporal_dynamics",
    "clr": "clr",
}


def classify_metric_stem(stem: str, known_runs: set[str]) -> dict[str, str | None]:
    """Classify a `.amplisentinel/metrics/<stem>.json` filename into its artifact kind."""
    if stem in _EXACT_METRIC_KINDS:
        kind = _EXACT_METRIC_KINDS[stem]
        return {
            "kind": kind,
            "run": None,
            "prefix": stem if kind == "clr" else None,
            "metric": None,
        }
    if stem in known_runs:
        return {"kind": "run_metrics", "run": stem, "prefix": None, "metric": None}
    if stem.startswith("primers_"):
        return {"kind": "primers", "run": stem[len("primers_"):], "prefix": None, "metric": None}
    if stem.startswith("qc_profile_"):
        return {"kind": "qc_profile", "run": stem[len("qc_profile_"):], "prefix": None, "metric": None}
    if stem.startswith("taxonomy_check_"):
        return {"kind": "taxonomy_check", "run": stem[len("taxonomy_check_"):], "prefix": None, "metric": None}
    if stem.startswith("seq_qc_"):
        return {"kind": "seq_qc", "run": stem[len("seq_qc_"):], "prefix": None, "metric": None}
    if stem.startswith("beta_"):
        return {"kind": "beta", "run": None, "prefix": None, "metric": stem[len("beta_"):]}
    if stem.startswith("diff_abund"):
        return {"kind": "diff_abund", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("diff_prevalence"):
        return {"kind": "diff_prevalence", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("aldex"):
        return {"kind": "aldex", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("maaslin"):
        return {"kind": "maaslin", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("varpart"):
        return {"kind": "varpart", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("procrustes"):
        return {"kind": "procrustes", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("richness_extrap"):
        return {"kind": "richness_extrap", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("functional"):
        return {"kind": "functional", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("bio_export"):
        return {"kind": "bio_export", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("decontam_py"):
        return {"kind": "decontam_py", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("collapse_taxa"):
        return {"kind": "collapse_taxa", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("profile_table"):
        return {"kind": "profile_table", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("plasmids"):
        return {"kind": "plasmids", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("core_microbiome"):
        return {"kind": "core_microbiome", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("batch_audit"):
        return {"kind": "batch_audit", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("community_types"):
        return {"kind": "community_types", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("biomarker_eval"):
        return {"kind": "biomarker_eval", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("pathway_enrich"):
        return {"kind": "pathway_enrich", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("assembly"):
        return {"kind": "assembly", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("sensitivity"):
        return {"kind": "sensitivity", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("niche_audit"):
        return {"kind": "niche_audit", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("env_gradient"):
        return {"kind": "env_gradient", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("outlier_audit"):
        return {"kind": "outlier_audit", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("source_track"):
        return {"kind": "source_track", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("temporal_dynamics"):
        return {"kind": "temporal_dynamics", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("figure_"):
        return {"kind": "figure", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("submission_verify"):
        return {"kind": "submission_verify", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("submission"):
        return {"kind": "submission_prep", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("biom_convert"):
        return {"kind": "biom_convert", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("qza_interop"):
        return {"kind": "qza_export", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("r_script"):
        return {"kind": "r_script", "run": None, "prefix": stem, "metric": None}
    if stem.startswith("clr"):
        return {"kind": "clr", "run": None, "prefix": stem, "metric": None}
    return {"kind": "other", "run": None, "prefix": stem, "metric": None}


def bioinfo_catalog(ws: Workspace) -> dict:
    """List all recorded bioinformatics JSON artifacts in this workspace with sha256."""
    known_runs = set(ws.state.all()) | set(ws.configured_runs())
    artifacts: list[dict] = []
    counts_by_kind: dict[str, int] = {}

    if ws.metrics_dir.exists():
        for p in sorted(ws.metrics_dir.glob("*.json"), key=lambda x: x.name):
            if not p.is_file():
                continue
            info = classify_metric_stem(p.stem, known_runs)
            if info["kind"] == "run_metrics":
                continue
            kind = str(info["kind"])
            counts_by_kind[kind] = counts_by_kind.get(kind, 0) + 1
            artifacts.append(
                {
                    "kind": kind,
                    "stem": p.stem,
                    "run": info["run"],
                    "prefix": info["prefix"],
                    "metric": info["metric"],
                    "source": _source(p),
                }
            )

    refdb_path = ws.home / "refdb.json"
    if refdb_path.is_file():
        counts_by_kind["refdb"] = counts_by_kind.get("refdb", 0) + 1
        artifacts.append(
            {
                "kind": "refdb",
                "stem": "refdb",
                "run": None,
                "prefix": None,
                "metric": None,
                "source": _source(refdb_path),
            }
        )

    folds_path = ws.home / "ml" / "folds.json"
    if folds_path.is_file():
        counts_by_kind["folds"] = counts_by_kind.get("folds", 0) + 1
        artifacts.append(
            {
                "kind": "folds",
                "stem": "folds",
                "run": None,
                "prefix": None,
                "metric": None,
                "source": _source(folds_path),
            }
        )

    return {
        "workspace": ws.name,
        "total_artifacts": len(artifacts),
        "counts_by_kind": dict(sorted(counts_by_kind.items())),
        "artifacts": artifacts,
        "source": _source(ws.metrics_dir),
    }


def folds(ws: Workspace) -> dict:
    path = ws.home / "ml" / "folds.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"workspace": ws.name, "folds": data, "source": _source(path)}
