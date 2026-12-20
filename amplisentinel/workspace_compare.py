"""Read-only cross-project comparison (`amplisentinel workspace-compare`).

Compares two or more independent AmpliSentinel workspaces strictly in read-only
mode without merging ledgers, writing into any compared workspace, or breaking
single-workspace MCP isolation.

Data only: reports verified ledger hashes, run state counts, bioinformatics
artifact counts, and numeric digests extracted verbatim from each workspace's
recorded JSON artifacts alongside their SHA-256 hashes. Never ranks projects or
declares outcomes better/worse.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

from . import queries as q
from .common import sha256_file, utc_iso, write_json_atomic, write_text_atomic
from .workspace import Workspace, WorkspaceError


class WorkspaceCompareRefused(Exception):
    """Cross-workspace comparison could not start."""


def _read_json_if_exists(path: Path) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    if not path.is_file():
        return None, {"path": str(path), "exists": False}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, {"path": str(path), "exists": True, "sha256": sha256_file(path), "parse_error": True}
    return data if isinstance(data, dict) else None, {
        "path": str(path),
        "exists": True,
        "sha256": sha256_file(path),
    }


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f):
        return None
    return round(f, 6)


def _extract_workspace_digest(ws: Workspace, *, verify_ledger: bool) -> dict[str, Any]:
    """Extract read-only metadata, ledger audit, runs, and numeric bioinfo digests."""
    info = q.workspace_info(ws)
    st = q.status(ws)
    err = q.errors(ws)
    cat = q.bioinfo_catalog(ws)
    entries = ws.ledger.entries()
    head_hash = entries[-1]["hash"] if entries else ("0" * 64)

    ledger_info: dict[str, Any] = {
        "entries": len(entries),
        "head_hash": head_hash,
        "source": q._source(ws.ledger.path),
    }
    if verify_ledger:
        ver = q.ledger_verify(ws)
        ledger_info["verified_ok"] = bool(ver["ok"])
        ledger_info["broken_at_line"] = ver["broken_at_line"]
        ledger_info["reason"] = ver["reason"]

    digests: dict[str, Any] = {}

    # Alpha diversity
    alpha_data, alpha_src = _read_json_if_exists(ws.metrics_dir / "alpha.json")
    if alpha_data:
        ms = alpha_data.get("metrics_summary") or {}
        digests["alpha"] = {
            "depth": alpha_data.get("depth"),
            "samples_kept": alpha_data.get("samples_kept"),
            "shannon_median": _safe_float((ms.get("shannon") or {}).get("median")),
            "observed_median": _safe_float((ms.get("observed_features") or {}).get("median")),
            "source": alpha_src,
        }

    # Between (PERMANOVA)
    between_data, between_src = _read_json_if_exists(ws.metrics_dir / "between.json")
    if between_data:
        results = between_data.get("results")
        top_r2 = None
        top_p = None
        terms_count = 0
        if isinstance(results, dict) and results:
            terms_count = len(results)
            items = [v for v in results.values() if isinstance(v, dict)]
            r2s_valid = [x for x in (_safe_float(r.get("R2")) for r in items) if x is not None]
            if r2s_valid:
                top_r2 = max(r2s_valid)
            first = items[0] if items else {}
            top_p = _safe_float(first.get("p_value") if "p_value" in first else first.get("p"))
        elif isinstance(results, list) and results:
            terms_count = len(results)
            r2s_valid = [
                x for x in (_safe_float(r.get("R2")) for r in results if isinstance(r, dict)) if x is not None
            ]
            if r2s_valid:
                top_r2 = max(r2s_valid)
            first = results[0] if isinstance(results[0], dict) else {}
            top_p = _safe_float(first.get("p_value") if "p_value" in first else first.get("p"))
        digests["between"] = {
            "metric": between_data.get("metric"),
            "sample_size": between_data.get("sample_size"),
            "terms_count": terms_count,
            "max_r2": top_r2,
            "first_term_p": top_p,
            "source": between_src,
        }

    # PERMDISP
    permdisp_data, permdisp_src = _read_json_if_exists(ws.metrics_dir / "permdisp.json")
    if permdisp_data:
        digests["permdisp"] = {
            "metric": permdisp_data.get("metric"),
            "f_statistic": _safe_float(
                permdisp_data.get("F_statistic")
                if "F_statistic" in permdisp_data
                else (permdisp_data.get("f_statistic") or permdisp_data.get("F"))
            ),
            "p_value": _safe_float(permdisp_data.get("p_value") or permdisp_data.get("p")),
            "source": permdisp_src,
        }

    # Decontam-py
    dec_data, dec_src = _read_json_if_exists(ws.metrics_dir / "decontam_py.json")
    if dec_data:
        digests["decontam_py"] = {
            "method": dec_data.get("method"),
            "features_total": dec_data.get("features_total"),
            "features_flagged_contaminant": dec_data.get("features_flagged_contaminant"),
            "flagged_pct": _safe_float(dec_data.get("flagged_pct")),
            "biological_reads_removed_pct_median": _safe_float(
                dec_data.get("biological_reads_removed_pct_median")
            ),
            "source": dec_src,
        }

    # Core microbiome + Sloan neutral
    core_data, core_src = _read_json_if_exists(ws.metrics_dir / "core_microbiome.json")
    if core_data:
        sloan = core_data.get("sloan_neutral") or {}
        digests["core_microbiome"] = {
            "features_total": core_data.get("features_total"),
            "sloan_m_hat": _safe_float(sloan.get("m_hat")),
            "sloan_r2_neutral": _safe_float(sloan.get("r2_neutral")),
            "source": core_src,
        }

    # Batch audit
    batch_data, batch_src = _read_json_if_exists(ws.metrics_dir / "batch_audit.json")
    if batch_data:
        before = batch_data.get("before") or {}
        after = batch_data.get("after") or {}
        digests["batch_audit"] = {
            "batches_count": batch_data.get("batches_count"),
            "r2_batch_before": _safe_float((before.get("permanova_batch") or {}).get("R2")),
            "r2_batch_after": _safe_float((after.get("permanova_batch") or {}).get("R2"))
            if isinstance(after, dict)
            else None,
            "r2_target_before": _safe_float((before.get("permanova_target") or {}).get("R2")),
            "r2_target_after": _safe_float((after.get("permanova_target") or {}).get("R2"))
            if isinstance(after, dict)
            else None,
            "source": batch_src,
        }

    # Biomarker evaluation
    bio_data, bio_src = _read_json_if_exists(ws.metrics_dir / "biomarker_eval.json")
    if bio_data:
        disc = bio_data.get("discrimination") or {}
        cal = bio_data.get("calibration") or {}
        digests["biomarker_eval"] = {
            "n_samples": bio_data.get("n_samples"),
            "roc_auc": _safe_float(disc.get("roc_auc")),
            "pr_auc": _safe_float(disc.get("pr_auc")),
            "brier_score": _safe_float(cal.get("brier_score")),
            "ece": _safe_float(cal.get("ece")),
            "source": bio_src,
        }

    # Meta-analysis
    meta_data, meta_src = _read_json_if_exists(ws.metrics_dir / "meta_effect.json")
    if meta_data:
        digests["meta_effect"] = {
            "features_tested": meta_data.get("features_tested"),
            "features_q_below_0_05": meta_data.get("features_q_below_0_05"),
            "I2_median_pct": _safe_float(meta_data.get("I2_median_pct")),
            "source": meta_src,
        }

    # Assembly null model
    asm_data, asm_src = _read_json_if_exists(ws.metrics_dir / "assembly.json")
    if asm_data:
        digests["assembly"] = {
            "pairs_count": asm_data.get("pairs_count"),
            "has_phylogeny": bool(asm_data.get("has_phylogeny")),
            "rc_bray_median": _safe_float((asm_data.get("rc_bray_summary") or {}).get("median")),
            "beta_nti_median": _safe_float((asm_data.get("beta_nti_summary") or {}).get("median")),
            "source": asm_src,
        }

    # MAGs
    mags_data, mags_src = _read_json_if_exists(ws.metrics_dir / "mags.json")
    if mags_data:
        tiers = mags_data.get("counts_by_tier") or mags_data.get("tier_counts") or {}
        digests["mags"] = {
            "total_genomes": mags_data.get("genomes_total") or mags_data.get("total_genomes"),
            "high_quality": tiers.get("high", tiers.get("high_quality", tiers.get("HQ"))),
            "medium_quality": tiers.get("medium", tiers.get("medium_quality", tiers.get("MQ"))),
            "low_quality": tiers.get("low", tiers.get("low_quality", tiers.get("LQ"))),
            "source": mags_src,
        }

    # Sensitivity
    sens_data, sens_src = _read_json_if_exists(ws.metrics_dir / "sensitivity.json")
    if sens_data:
        cs = sens_data.get("compositional_stability") or {}
        digests["sensitivity"] = {
            "cells_ok": cs.get("cells_ok"),
            "r2_range": _safe_float((cs.get("permanova_r2") or {}).get("range")),
            "da_top_k_jaccard_median": _safe_float((cs.get("da_top_k_jaccard") or {}).get("median")),
            "source": sens_src,
        }

    # Niche audit
    niche_data, niche_src = _read_json_if_exists(ws.metrics_dir / "niche_audit.json")
    if niche_data:
        bs = (niche_data.get("baselga") or {}).get("sorensen") or {}
        digests["niche_audit"] = {
            "beta_sor_median": _safe_float((bs.get("total") or {}).get("median")),
            "beta_sim_median": _safe_float((bs.get("turnover_or_balanced") or {}).get("median")),
            "levins_ba_median": _safe_float(((niche_data.get("levins_breadth") or {}).get("BA_summary") or {}).get("median")),
            "source": niche_src,
        }

    # Outlier audit
    out_data, out_src = _read_json_if_exists(ws.metrics_dir / "outlier_audit.json")
    if out_data:
        os_sum = out_data.get("summary") or {}
        digests["outlier_audit"] = {
            "samples_total": os_sum.get("samples_total"),
            "samples_exceeding_any_cutoff": os_sum.get("samples_exceeding_any_cutoff"),
            "samples_exceeding_mahalanobis": os_sum.get("samples_exceeding_mahalanobis"),
            "source": out_src,
        }

    return {
        "name": ws.name,
        "title": info.get("title"),
        "description": info.get("description"),
        "root": str(ws.root),
        "ledger": ledger_info,
        "runs": {
            "configured_count": len(info.get("runs_configured") or []),
            "tracked_count": len(st.get("runs") or {}),
            "counts_by_state": st.get("counts_by_state") or {},
            "errors_count": len(err.get("errors") or []),
        },
        "bioinfo_catalog": {
            "total_artifacts": cat.get("total_artifacts", 0),
            "counts_by_kind": cat.get("counts_by_kind") or {},
        },
        "digests": digests,
    }


def _svg_comparison_bars(workspaces: list[dict[str, Any]]) -> str:
    """Deterministic inline SVG bar chart comparing artifact and ledger counts."""
    if not workspaces:
        return ""
    width = 680
    bar_h = 24
    gap = 12
    top_pad = 32
    left_pad = 170
    right_pad = 80
    height = top_pad + len(workspaces) * (bar_h + gap) + 28
    max_val = max(
        1,
        max(int(w["bioinfo_catalog"]["total_artifacts"]) for w in workspaces),
    )
    plot_w = width - left_pad - right_pad

    lines = [
        (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="Bioinformatics artifacts by workspace">'),
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff" stroke="#e2e8f0" rx="6"/>',
        ('<text x="16" y="20" font-family="system-ui, sans-serif" font-size="13" font-weight="600" fill="#0f172a">'
        'Recorded Bioinformatics Artifacts per Workspace</text>'),
    ]
    palette = ["#2563eb", "#0891b2", "#7c3aed", "#059669", "#d97706", "#dc2626"]
    for idx, w in enumerate(workspaces):
        y = top_pad + idx * (bar_h + gap)
        val = int(w["bioinfo_catalog"]["total_artifacts"])
        bw = (val / max_val) * plot_w if max_val > 0 else 0.0
        color = palette[idx % len(palette)]
        label = html.escape(str(w["name"])[:24])
        lines.append(
            f'<text x="{left_pad - 8}" y="{y + 16}" text-anchor="end" '
            f'font-family="system-ui, sans-serif" font-size="12" fill="#334155">{label}</text>'
        )
        lines.append(
            f'<rect x="{left_pad}" y="{y}" width="{bw:.1f}" height="{bar_h}" fill="{color}" rx="3"/>'
        )
        lines.append(
            f'<text x="{left_pad + bw + 6:.1f}" y="{y + 16}" '
            f'font-family="ui-monospace, monospace" font-size="11" fill="#0f172a">{val}</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines)


def _render_compare_html(payload: dict[str, Any]) -> str:
    title = html.escape(str(payload.get("title") or "AmpliSentinel Cross-Workspace Comparison"))
    workspaces = payload["workspaces"]
    matrix_rows = payload["metrics_matrix"]

    ws_rows_html = []
    for w in workspaces:
        led = w["ledger"]
        ver_txt = "ok" if led.get("verified_ok") else ("unchecked" if "verified_ok" not in led else "broken")
        ws_rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(str(w['name']))}</strong></td>"
            f"<td><code>{html.escape(str(w['root']))}</code></td>"
            f"<td>{w['runs']['configured_count']}</td>"
            f"<td>{w['runs']['tracked_count']}</td>"
            f"<td>{w['runs']['errors_count']}</td>"
            f"<td>{w['bioinfo_catalog']['total_artifacts']}</td>"
            f"<td>{led['entries']} ({html.escape(ver_txt)})</td>"
            f"<td><code>{html.escape(str(led['head_hash'])[:12])}</code></td>"
            "</tr>"
        )

    ws_names = [w["name"] for w in workspaces]
    header_cols = "".join(f"<th>{html.escape(str(n))}</th>" for n in ws_names)
    metric_rows_html = []
    for row in matrix_rows:
        cells = []
        for n in ws_names:
            v = row["values"].get(n)
            cells.append(f"<td>{html.escape('NA' if v is None else str(v))}</td>")
        metric_rows_html.append(
            f"<tr><td><code>{html.escape(str(row['metric']))}</code></td>{''.join(cells)}</tr>"
        )

    svg = _svg_comparison_bars(workspaces)
    shared = ", ".join(payload["shared_artifact_kinds"]) or "none"

    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">\n'
        f"<title>{title}</title>\n"
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#0f172a;background:#f8fafc}"
        "h1,h2{color:#0f172a}table{border-collapse:collapse;width:100%;background:#fff;margin:12px 0 24px;font-size:13px}"
        "th,td{border:1px solid #cbd5e1;padding:7px 9px;text-align:left}th{background:#f1f5f9}"
        "code{font-family:ui-monospace,monospace;font-size:12px;background:#f1f5f9;padding:1px 4px;border-radius:3px}"
        ".meta{color:#475569;font-size:13px;margin-bottom:16px}"
        "</style></head><body>\n"
        f"<h1>{title}</h1>\n"
        f'<div class="meta">Generated at: <code>{html.escape(str(payload["generated_at"]))}</code> | '
        f"Workspaces compared: <strong>{len(workspaces)}</strong> | "
        f"Read-only comparison (ledgers kept strictly separate)</div>\n"
        f"{svg}\n"
        "<h2>Workspaces Overview</h2>\n"
        "<table><thead><tr>"
        "<th>Workspace</th><th>Path</th><th>Configured Runs</th><th>Tracked Runs</th>"
        "<th>Ledger Errors</th><th>Bioinfo Artifacts</th><th>Ledger Entries</th><th>Ledger Head</th>"
        f"</tr></thead><tbody>{''.join(ws_rows_html)}</tbody></table>\n"
        f"<p><strong>Shared artifact kinds across all workspaces:</strong> <code>{html.escape(shared)}</code></p>\n"
        "<h2>Numeric Digest Matrix</h2>\n"
        f"<table><thead><tr><th>Metric</th>{header_cols}</tr></thead>"
        f"<tbody>{''.join(metric_rows_html)}</tbody></table>\n"
        "</body></html>\n"
    )


def _is_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def run_workspace_compare(
    workspace_paths: list[Path],
    *,
    out_dir: Path | None = None,
    verify_ledgers: bool = True,
    title: str | None = None,
) -> dict[str, Any]:
    """Compare multiple AmpliSentinel workspaces in strictly read-only mode."""
    if len(workspace_paths) < 2:
        raise WorkspaceCompareRefused("workspace-compare exige pelo menos 2 workspaces")

    resolved_seen: set[Path] = set()
    workspaces: list[Workspace] = []
    for raw_p in workspace_paths:
        try:
            ws = Workspace.open(raw_p)
        except WorkspaceError as exc:
            raise WorkspaceCompareRefused(str(exc)) from None
        if ws.root in resolved_seen:
            raise WorkspaceCompareRefused(f"workspace duplicado na comparação: {ws.root}")
        resolved_seen.add(ws.root)
        workspaces.append(ws)

    # Refuse writing output inside any compared workspace's .amplisentinel directory
    if out_dir is not None:
        out_resolved = Path(out_dir).expanduser().resolve()
        for ws in workspaces:
            if _is_inside(out_resolved, ws.home):
                raise WorkspaceCompareRefused(
                    f"diretório de saída não pode estar dentro de .amplisentinel de um workspace comparado: {out_resolved}"
                )

    ws_digests = [_extract_workspace_digest(ws, verify_ledger=verify_ledgers) for ws in workspaces]
    # Disambiguate display names if two workspaces share the same YAML name
    seen_names: dict[str, int] = {}
    for w in ws_digests:
        base = str(w["name"])
        cnt = seen_names.get(base, 0) + 1
        seen_names[base] = cnt
        if cnt > 1:
            w["name"] = f"{base}#{cnt}"

    kind_sets = [set((w["bioinfo_catalog"]["counts_by_kind"] or {}).keys()) for w in ws_digests]
    shared_kinds = sorted(set.intersection(*kind_sets)) if kind_sets else []
    union_kinds = sorted(set.union(*kind_sets)) if kind_sets else []
    unique_kinds_by_ws = {
        w["name"]: sorted(
            set((w["bioinfo_catalog"]["counts_by_kind"] or {}).keys())
            - set.union(*(s for i, s in enumerate(kind_sets) if i != idx))
        )
        for idx, w in enumerate(ws_digests)
    }

    # Build aligned numeric digest comparison matrix
    metric_extractors: list[tuple[str, Any]] = [
        ("runs.configured_count", lambda w: w["runs"]["configured_count"]),
        ("runs.tracked_count", lambda w: w["runs"]["tracked_count"]),
        ("runs.errors_count", lambda w: w["runs"]["errors_count"]),
        ("ledger.entries", lambda w: w["ledger"]["entries"]),
        ("bioinfo.total_artifacts", lambda w: w["bioinfo_catalog"]["total_artifacts"]),
        ("alpha.samples_kept", lambda w: (w["digests"].get("alpha") or {}).get("samples_kept")),
        ("alpha.shannon_median", lambda w: (w["digests"].get("alpha") or {}).get("shannon_median")),
        ("alpha.observed_median", lambda w: (w["digests"].get("alpha") or {}).get("observed_median")),
        ("between.sample_size", lambda w: (w["digests"].get("between") or {}).get("sample_size")),
        ("between.max_r2", lambda w: (w["digests"].get("between") or {}).get("max_r2")),
        ("permdisp.f_statistic", lambda w: (w["digests"].get("permdisp") or {}).get("f_statistic")),
        ("permdisp.p_value", lambda w: (w["digests"].get("permdisp") or {}).get("p_value")),
        ("decontam_py.features_flagged", lambda w: (w["digests"].get("decontam_py") or {}).get("features_flagged_contaminant")),
        ("decontam_py.flagged_pct", lambda w: (w["digests"].get("decontam_py") or {}).get("flagged_pct")),
        ("core.sloan_m_hat", lambda w: (w["digests"].get("core_microbiome") or {}).get("sloan_m_hat")),
        ("core.sloan_r2_neutral", lambda w: (w["digests"].get("core_microbiome") or {}).get("sloan_r2_neutral")),
        ("batch_audit.r2_batch_before", lambda w: (w["digests"].get("batch_audit") or {}).get("r2_batch_before")),
        ("batch_audit.r2_batch_after", lambda w: (w["digests"].get("batch_audit") or {}).get("r2_batch_after")),
        ("biomarker.roc_auc", lambda w: (w["digests"].get("biomarker_eval") or {}).get("roc_auc")),
        ("biomarker.pr_auc", lambda w: (w["digests"].get("biomarker_eval") or {}).get("pr_auc")),
        ("biomarker.brier_score", lambda w: (w["digests"].get("biomarker_eval") or {}).get("brier_score")),
        ("biomarker.ece", lambda w: (w["digests"].get("biomarker_eval") or {}).get("ece")),
        ("meta_effect.features_tested", lambda w: (w["digests"].get("meta_effect") or {}).get("features_tested")),
        ("meta_effect.I2_median_pct", lambda w: (w["digests"].get("meta_effect") or {}).get("I2_median_pct")),
        ("assembly.rc_bray_median", lambda w: (w["digests"].get("assembly") or {}).get("rc_bray_median")),
        ("assembly.beta_nti_median", lambda w: (w["digests"].get("assembly") or {}).get("beta_nti_median")),
        ("mags.total_genomes", lambda w: (w["digests"].get("mags") or {}).get("total_genomes")),
    ]

    metrics_matrix: list[dict[str, Any]] = []
    for key, fn in metric_extractors:
        vals = {w["name"]: fn(w) for w in ws_digests}
        if any(v is not None for v in vals.values()):
            metrics_matrix.append({"metric": key, "values": vals})

    payload: dict[str, Any] = {
        "generated_at": utc_iso(),
        "title": title or "AmpliSentinel Cross-Workspace Comparison",
        "read_only": True,
        "ledgers_merged": False,
        "verify_ledgers": bool(verify_ledgers),
        "workspaces_count": len(ws_digests),
        "all_ledgers_verified_ok": all(bool(w["ledger"].get("verified_ok")) for w in ws_digests)
        if verify_ledgers
        else None,
        "shared_artifact_kinds": shared_kinds,
        "union_artifact_kinds": union_kinds,
        "unique_artifact_kinds": unique_kinds_by_ws,
        "workspaces": ws_digests,
        "metrics_matrix": metrics_matrix,
        "artifacts": {},
    }

    if out_dir is not None:
        out_p = Path(out_dir).expanduser().resolve()
        out_p.mkdir(parents=True, exist_ok=True)
        tsv_lines = ["\t".join(["metric"] + [w["name"] for w in ws_digests])]
        for row in metrics_matrix:
            tsv_lines.append(
                "\t".join(
                    [row["metric"]]
                    + [
                        "" if row["values"].get(w["name"]) is None else str(row["values"][w["name"]])
                        for w in ws_digests
                    ]
                )
            )
        tsv_path = out_p / "workspace_compare.tsv"
        html_path = out_p / "workspace_compare.html"
        json_path = out_p / "workspace_compare.json"

        tsv_sha = write_text_atomic(tsv_path, "\n".join(tsv_lines) + "\n")
        html_sha = write_text_atomic(html_path, _render_compare_html(payload))
        payload["artifacts"] = {
            "tsv": {"path": str(tsv_path), "sha256": tsv_sha},
            "html": {"path": str(html_path), "sha256": html_sha},
            "json": {"path": str(json_path)},
        }
        json_sha = write_json_atomic(json_path, payload)
        payload["artifacts"]["json"]["sha256"] = json_sha

    return payload
