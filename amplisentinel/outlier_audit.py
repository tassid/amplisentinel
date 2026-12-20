"""Sample outlier and compositional leverage diagnostics (`amplisentinel outlier-audit`).

Computes purely numeric per-sample quality and multivariate compositional
leverage indicators from an abundance table (and optional taxonomy / metadata):
- Sequencing & alpha profile: `total_reads`, `log10_reads`, `observed_features`,
  `singleton_features`, `singleton_read_pct`, `shannon`, `dominant_taxon_pct`,
  and optional `unassigned_read_pct` (when `--taxonomy` is provided).
- Compositional multivariate diagnostics on CLR-transformed active samples:
  - `aitchison_centroid_dist`: Euclidean distance to the CLR geometric median
    (Weiszfeld spatial median) and mean centroid.
  - `pca_leverage`: diagonal of the hat matrix `H = U_k U_k^T` on the top `k`
    centered CLR principal components (reference mean `k/n`, high-leverage
    reference `2*k/n`).
  - `mahalanobis_d2` & `mahalanobis_p`: squared Mahalanobis distance on top-`k`
    CLR PCs evaluated against `chi2(df=k)` (plus robust median/MAD standardized
    distance `robust_pc_d2`).
- Univariate Tukey IQR bounds (`[Q1 - k*IQR, Q3 + k*IQR]`) and Iglewicz-Hoaglin
  modified MAD Z-scores (`0.6745 * (x - median) / MAD`) evaluated strictly
  against researcher-declared cutoffs (`--iqr-k`, `--mad-z`, `--mahalanobis-alpha`).

Data only: reports raw statistics, fence bounds, and numeric count of declared
cutoffs exceeded per sample. Never recommends dropping or keeping any sample.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .bio_export import BioExportRefused, _load_counts_or_qza
from .collapse_taxa import CollapseTaxaRefused, _load_taxonomy_with_qza
from .common import (
    require_finite,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .decontam_py import DecontamPyRefused
from .decontam_py import _load_metadata_sha as _load_metadata
from .diversity import _alpha_metrics_once
from .workspace import Workspace

_UNASSIGNED_TOKENS = {"", "unassigned", "unknown", "unclassified", "root", "none", "na", "nan"}


class OutlierAuditRefused(Exception):
    """Sample outlier and leverage audit could not start."""


def _spatial_median(X: np.ndarray, *, max_iter: int = 200, tol: float = 1e-7) -> np.ndarray:
    """Weiszfeld geometric median in Euclidean space for (n x d) matrix."""
    med = np.median(X, axis=0)
    for _ in range(max_iter):
        diff = X - med[None, :]
        dists = np.linalg.norm(diff, axis=1)
        zero_mask = dists < 1e-12
        if np.any(zero_mask):
            return X[np.where(zero_mask)[0][0]].copy()
        w = 1.0 / dists
        new_med = np.sum(X * w[:, None], axis=0) / float(np.sum(w))
        if float(np.linalg.norm(new_med - med)) < tol:
            return new_med
        med = new_med
    return med


def _is_unassigned_taxon(tax_str: str | None) -> bool:
    if not tax_str:
        return True
    raw = str(tax_str).strip()
    if not raw or raw.lower() in _UNASSIGNED_TOKENS:
        return True
    parts = [p.strip() for p in raw.split(";") if p.strip()]
    cleaned = []
    for p in parts:
        token = p.split("__", 1)[1].strip() if "__" in p else p
        if token.lower() not in _UNASSIGNED_TOKENS:
            cleaned.append(token)
    return len(cleaned) == 0


def _univariate_bounds(vals: np.ndarray, *, iqr_k: float, mad_z_cut: float) -> dict[str, Any]:
    q25, med, q75 = np.percentile(vals, [25, 50, 75])
    iqr = float(q75 - q25)
    low_fence = float(q25 - iqr_k * iqr)
    high_fence = float(q75 + iqr_k * iqr)
    mad = float(np.median(np.abs(vals - med)))
    if mad > 1e-12:
        mod_z = 0.67448975 * (vals - med) / mad
    else:
        sd = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        mod_z = (vals - med) / sd if sd > 1e-12 else np.zeros_like(vals)
    tukey_low = vals < low_fence
    tukey_high = vals > high_fence
    mad_flag = np.abs(mod_z) > mad_z_cut
    return {
        "q25": round(float(q25), 6),
        "median": round(float(med), 6),
        "q75": round(float(q75), 6),
        "iqr": round(iqr, 6),
        "mad": round(mad, 6),
        "tukey_low_fence": round(low_fence, 6),
        "tukey_high_fence": round(high_fence, 6),
        "tukey_low_count": int(np.sum(tukey_low)),
        "tukey_high_count": int(np.sum(tukey_high)),
        "mad_z_exceeded_count": int(np.sum(mad_flag)),
        "_mod_z": mod_z,
        "_tukey_low": tukey_low,
        "_tukey_high": tukey_high,
        "_mad_flag": mad_flag,
    }


def run_outlier_audit(
    ws: Workspace,
    *,
    table_path: Path,
    taxonomy_path: Path | None = None,
    metadata_path: Path | None = None,
    group_col: str | None = None,
    min_prevalence: float = 0.0,
    pseudocount: float = 0.5,
    pcs: int = 5,
    iqr_k: float = 1.5,
    mad_z: float = 3.5,
    mahalanobis_alpha: float = 0.01,
    samples_as_rows: bool = False,
    prefix: str = "outlier_audit",
) -> dict[str, Any]:
    """Run univariate and multivariate CLR leverage / Mahalanobis sample outlier audit."""
    prefix = safe_prefix(prefix, OutlierAuditRefused)
    require_finite(
        OutlierAuditRefused, min_prevalence=min_prevalence, pseudocount=pseudocount,
        iqr_k=iqr_k, mad_z=mad_z, mahalanobis_alpha=mahalanobis_alpha,
    )
    if not (0.0 <= min_prevalence <= 1.0):
        raise OutlierAuditRefused("min_prevalence precisa estar entre 0.0 e 1.0")
    if pseudocount <= 0.0:
        raise OutlierAuditRefused("pseudocount precisa ser > 0")
    if pcs < 1:
        raise OutlierAuditRefused("pcs precisa ser >= 1")
    if iqr_k <= 0.0:
        raise OutlierAuditRefused("iqr_k precisa ser > 0")
    if mad_z <= 0.0:
        raise OutlierAuditRefused("mad_z precisa ser > 0")
    if not (0.0 < mahalanobis_alpha < 1.0):
        raise OutlierAuditRefused("mahalanobis_alpha precisa estar em (0, 1)")
    if group_col and metadata_path is None:
        raise OutlierAuditRefused("--group-col exige --metadata")

    try:
        counts_df, table_meta = _load_counts_or_qza(table_path, samples_as_rows=samples_as_rows)
    except BioExportRefused as exc:
        raise OutlierAuditRefused(str(exc)) from None

    n_taxa, n_samples = counts_df.shape
    if n_samples < 4:
        raise OutlierAuditRefused(f"exige pelo menos 4 amostras para diagnóstico de outliers; encontrado: {n_samples}")

    tax_info: dict[str, Any] | None = None
    unassigned_mask: np.ndarray | None = None
    if taxonomy_path is not None:
        try:
            tax_fmt, tax_rows, tax_uuid = _load_taxonomy_with_qza(taxonomy_path)
        except CollapseTaxaRefused as exc:
            raise OutlierAuditRefused(str(exc)) from None
        tax_info = {
            "path": str(taxonomy_path.resolve()),
            "sha256": sha256_file(taxonomy_path),
            "format": tax_fmt,
            "qza_uuid": tax_uuid,
        }
        assigned_fids = {
            str(r["feature_id"])
            for r in tax_rows
            if any(
                val is not None and not _is_unassigned_taxon(str(val))
                for val in (r.get("ranks") or {}).values()
            )
        }
        unassigned_mask = np.array(
            [str(fid) not in assigned_fids for fid in counts_df.index],
            dtype=bool,
        )

    meta_info: dict[str, Any] | None = None
    sample_groups: dict[str, str | None] = {s: None for s in counts_df.columns}
    if metadata_path is not None:
        try:
            meta_df, meta_sha = _load_metadata(metadata_path)
        except DecontamPyRefused as exc:
            raise OutlierAuditRefused(str(exc)) from None
        meta_info = {"path": str(metadata_path.resolve()), "sha256": meta_sha}
        if group_col:
            if group_col not in meta_df.columns:
                raise OutlierAuditRefused(f"coluna de grupo '{group_col}' ausente nos metadados")
            for s in counts_df.columns:
                if s in meta_df.index and pd.notna(meta_df.loc[s, group_col]):
                    val = str(meta_df.loc[s, group_col]).strip()
                    sample_groups[s] = val if val else None

    sample_ids = list(counts_df.columns)
    raw_mat = counts_df.to_numpy(dtype=float)
    totals = raw_mat.sum(axis=0)
    alpha = _alpha_metrics_once(raw_mat)
    observed = alpha["observed_features"]
    shannon = alpha["shannon"]

    singleton_features = np.sum((raw_mat > 0.0) & (raw_mat <= 1.0 + 1e-9), axis=0).astype(int)
    singleton_reads = np.where((raw_mat > 0.0) & (raw_mat <= 1.0 + 1e-9), raw_mat, 0.0).sum(axis=0)
    singleton_pct = np.where(totals > 0.0, 100.0 * singleton_reads / np.where(totals > 0.0, totals, 1.0), 0.0)
    dom_pct = np.where(totals > 0.0, 100.0 * np.max(raw_mat, axis=0) / np.where(totals > 0.0, totals, 1.0), 0.0)
    log10_reads = np.log10(np.maximum(totals, 0.0) + 1.0)

    unassigned_pct: np.ndarray | None = None
    if unassigned_mask is not None:
        un_reads = raw_mat[unassigned_mask, :].sum(axis=0) if np.any(unassigned_mask) else np.zeros(n_samples)
        unassigned_pct = np.where(totals > 0.0, 100.0 * un_reads / np.where(totals > 0.0, totals, 1.0), 0.0)

    # Multivariate CLR leverage & Mahalanobis on nonzero-total samples
    nonzero_idx = [i for i, t in enumerate(totals) if t > 0.0]
    zero_samples = [sample_ids[i] for i, t in enumerate(totals) if t <= 0.0]
    if len(nonzero_idx) < 4:
        raise OutlierAuditRefused("menos de 4 amostras com contagem total > 0")

    nz_mat = raw_mat[:, nonzero_idx]
    prev_vec = np.mean(nz_mat > 0.0, axis=1)
    keep_taxa = np.where(prev_vec >= min_prevalence)[0]
    if keep_taxa.size < 2:
        raise OutlierAuditRefused(f"apenas {keep_taxa.size} táxons passaram em min_prevalence={min_prevalence} (mínimo 2)")
    clr_sub = nz_mat[keep_taxa, :]
    log_m = np.log(clr_sub + pseudocount)
    clr_m = log_m - log_m.mean(axis=0, keepdims=True)  # (taxa x n_nz)
    X = clr_m.T  # (n_nz x taxa)
    n_nz = X.shape[0]

    # Spatial median & mean centroid distances in full CLR (Aitchison) space
    sp_med = _spatial_median(X)
    mean_c = np.mean(X, axis=0)
    ait_sp_dist = np.linalg.norm(X - sp_med[None, :], axis=1)
    ait_mean_dist = np.linalg.norm(X - mean_c[None, :], axis=1)

    # PCA / SVD on centered CLR matrix
    Xc = X - mean_c[None, :]
    u, s, _ = np.linalg.svd(Xc, full_matrices=False)
    pos_rank = int(np.sum(s > 1e-10 * (s[0] if s.size else 1.0)))
    k_pcs = max(1, min(int(pcs), n_nz - 2, pos_rank))
    u_k = u[:, :k_pcs]
    scores = u_k * s[:k_pcs][None, :]
    var_explained_pct = round(
        100.0 * float(np.sum(s[:k_pcs] ** 2)) / float(np.sum(s ** 2)), 4
    ) if float(np.sum(s ** 2)) > 0.0 else 0.0

    # Hat-matrix leverage on top-k centered PCs (plus intercept 1/n)
    leverage = (1.0 / n_nz) + np.sum(u_k ** 2, axis=1)
    leverage_mean = (k_pcs + 1.0) / n_nz
    leverage_ref_2x = 2.0 * leverage_mean

    # Mahalanobis squared distance on top-k PCs (orthogonal PCs -> diagonal covariance!)
    pc_vars = np.var(scores, axis=0, ddof=1)
    valid_pc = pc_vars > 1e-12
    k_eff = int(np.sum(valid_pc))
    if k_eff >= 1:
        sc_v = scores[:, valid_pc]
        mahal_d2 = np.sum((sc_v ** 2) / pc_vars[valid_pc][None, :], axis=1)
        mahal_p = stats.chi2.sf(mahal_d2, df=k_eff)
        mahal_cutoff = float(stats.chi2.ppf(1.0 - mahalanobis_alpha, df=k_eff))
        # Robust median/MAD standardized squared distance in PC space
        pc_med = np.median(sc_v, axis=0)
        pc_mad = np.median(np.abs(sc_v - pc_med[None, :]), axis=0) * 1.4826
        scale = np.where(pc_mad > 1e-12, pc_mad, np.sqrt(pc_vars[valid_pc]))
        robust_d2 = np.sum(((sc_v - pc_med[None, :]) / scale[None, :]) ** 2, axis=1)
    else:
        mahal_d2 = np.zeros(n_nz, dtype=float)
        mahal_p = np.ones(n_nz, dtype=float)
        mahal_cutoff = 0.0
        robust_d2 = np.zeros(n_nz, dtype=float)

    # Optional within-group CLR centroid distance
    within_group_dist = np.full(n_nz, np.nan, dtype=float)
    if group_col:
        nz_groups = [sample_groups[sample_ids[i]] for i in nonzero_idx]
        for g in sorted({x for x in nz_groups if x is not None}):
            g_pos = [idx_j for idx_j, val in enumerate(nz_groups) if val == g]
            if len(g_pos) >= 2:
                g_med = _spatial_median(X[g_pos, :])
                for idx_j in g_pos:
                    within_group_dist[idx_j] = float(np.linalg.norm(X[idx_j] - g_med))

    # Map multivariate stats back to full sample array
    nz_lookup = {orig_i: pos for pos, orig_i in enumerate(nonzero_idx)}

    # Univariate fences across active (or all) samples
    uni_metrics: dict[str, np.ndarray] = {
        "log10_reads": log10_reads,
        "observed_features": observed,
        "shannon": shannon,
        "singleton_read_pct": singleton_pct,
        "dominant_taxon_pct": dom_pct,
    }
    if unassigned_pct is not None:
        uni_metrics["unassigned_read_pct"] = unassigned_pct

    bounds_summary: dict[str, Any] = {}
    bounds_internal: dict[str, dict[str, Any]] = {}
    for m_name, vec in uni_metrics.items():
        b = _univariate_bounds(vec, iqr_k=iqr_k, mad_z_cut=mad_z)
        bounds_internal[m_name] = b
        bounds_summary[m_name] = {k: v for k, v in b.items() if not k.startswith("_")}

    # Also compute bounds for Aitchison spatial-median distance on active samples
    ait_b = _univariate_bounds(ait_sp_dist, iqr_k=iqr_k, mad_z_cut=mad_z)
    bounds_summary["aitchison_centroid_dist"] = {k: v for k, v in ait_b.items() if not k.startswith("_")}

    sample_rows: list[dict[str, Any]] = []
    for i, sid in enumerate(sample_ids):
        exceeded: list[str] = []
        if totals[i] <= 0.0:
            exceeded.append("zero_total_reads")
        for m_name, b in bounds_internal.items():
            if bool(b["_tukey_low"][i]):
                exceeded.append(f"{m_name}:tukey_low")
            if bool(b["_tukey_high"][i]):
                exceeded.append(f"{m_name}:tukey_high")
            if bool(b["_mad_flag"][i]):
                exceeded.append(f"{m_name}:mad_z")

        pos = nz_lookup.get(i)
        if pos is not None:
            ait_d = round(float(ait_sp_dist[pos]), 6)
            ait_m = round(float(ait_mean_dist[pos]), 6)
            lev_v = round(float(leverage[pos]), 6)
            md2_v = round(float(mahal_d2[pos]), 6)
            mp_v = round(float(mahal_p[pos]), 6)
            rd2_v = round(float(robust_d2[pos]), 6)
            wg_v = round(float(within_group_dist[pos]), 6) if np.isfinite(within_group_dist[pos]) else None
            if bool(ait_b["_tukey_high"][pos]):
                exceeded.append("aitchison_centroid_dist:tukey_high")
            if bool(ait_b["_mad_flag"][pos]):
                exceeded.append("aitchison_centroid_dist:mad_z")
            if leverage[pos] > leverage_ref_2x:
                exceeded.append("pca_leverage:gt_2x_mean")
            if k_eff >= 1 and mahal_p[pos] < mahalanobis_alpha:
                exceeded.append("mahalanobis:p_lt_alpha")
        else:
            ait_d = ait_m = lev_v = md2_v = mp_v = rd2_v = wg_v = None

        row = {
            "sample_id": sid,
            "group": sample_groups[sid],
            "total_reads": round(float(totals[i]), 4),
            "log10_reads": round(float(log10_reads[i]), 6),
            "observed_features": int(observed[i]),
            "singleton_features": int(singleton_features[i]),
            "singleton_read_pct": round(float(singleton_pct[i]), 4),
            "shannon": round(float(shannon[i]), 6),
            "dominant_taxon_pct": round(float(dom_pct[i]), 4),
            "unassigned_read_pct": round(float(unassigned_pct[i]), 4) if unassigned_pct is not None else None,
            "aitchison_centroid_dist": ait_d,
            "aitchison_mean_dist": ait_m,
            "within_group_aitchison_dist": wg_v,
            "pca_leverage": lev_v,
            "mahalanobis_d2": md2_v,
            "mahalanobis_p": mp_v,
            "robust_pc_d2": rd2_v,
            "cutoffs_exceeded_count": len(exceeded),
            "cutoffs_exceeded": exceeded,
        }
        sample_rows.append(row)

    sample_rows_sorted = sorted(
        sample_rows,
        key=lambda r: (-r["cutoffs_exceeded_count"], -(r["mahalanobis_d2"] or 0.0), r["sample_id"]),
    )

    # Write TSV atomically
    ws.metrics_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = ws.metrics_dir / f"{prefix}_samples.tsv"
    tsv_df = pd.DataFrame(
        [
            {**{k: v for k, v in r.items() if k != "cutoffs_exceeded"}, "cutoffs_exceeded": ";".join(r["cutoffs_exceeded"])}
            for r in sample_rows_sorted
        ]
    )
    tsv_sha = write_text_atomic(tsv_path, tsv_df.to_csv(sep="\t", index=False))

    n_any_exceeded = sum(1 for r in sample_rows if r["cutoffs_exceeded_count"] > 0)
    n_mahal_exceeded = sum(1 for r in sample_rows if "mahalanobis:p_lt_alpha" in r["cutoffs_exceeded"])
    n_lev_exceeded = sum(1 for r in sample_rows if "pca_leverage:gt_2x_mean" in r["cutoffs_exceeded"])

    json_path = ws.metrics_dir / f"{prefix}.json"
    payload: dict[str, Any] = {
        "generated_at": utc_iso(),
        "prefix": prefix,
        "table": table_meta,
        "taxonomy": tax_info,
        "metadata": meta_info,
        "group_col": group_col,
        "parameters": {
            "min_prevalence": float(min_prevalence),
            "pseudocount": float(pseudocount),
            "pcs_requested": int(pcs),
            "pcs_used": int(k_pcs),
            "pcs_effective_mahalanobis": int(k_eff),
            "pcs_variance_explained_pct": var_explained_pct,
            "iqr_k": float(iqr_k),
            "mad_z": float(mad_z),
            "mahalanobis_alpha": float(mahalanobis_alpha),
            "mahalanobis_d2_cutoff": round(mahal_cutoff, 6),
            "leverage_mean_expected": round(leverage_mean, 6),
            "leverage_2x_reference": round(leverage_ref_2x, 6),
        },
        "summary": {
            "samples_total": int(n_samples),
            "samples_active_nonzero": int(n_nz),
            "zero_total_samples_count": len(zero_samples),
            "zero_total_samples": zero_samples,
            "taxa_total": int(n_taxa),
            "taxa_used_for_clr": int(keep_taxa.size),
            "samples_exceeding_any_cutoff": int(n_any_exceeded),
            "samples_exceeding_mahalanobis": int(n_mahal_exceeded),
            "samples_exceeding_2x_leverage": int(n_lev_exceeded),
        },
        "bounds": bounds_summary,
        "top_samples": sample_rows_sorted[:25],
        "samples": sample_rows_sorted,
        "artifacts": {
            "samples_tsv": {"path": str(tsv_path), "sha256": tsv_sha},
        },
    }
    json_sha = write_json_atomic(json_path, payload)
    payload["artifacts"]["json"] = {"path": str(json_path), "sha256": json_sha}

    ws.ledger.append(
        "outlier_audit_recorded",
        {
            "prefix": prefix,
            "samples_total": int(n_samples),
            "samples_active_nonzero": int(n_nz),
            "pcs_used": int(k_pcs),
            "samples_exceeding_any_cutoff": int(n_any_exceeded),
            "samples_exceeding_mahalanobis": int(n_mahal_exceeded),
            "samples_exceeding_2x_leverage": int(n_lev_exceeded),
            "json_path": str(json_path),
            "json_sha256": json_sha,
        },
    )
    return payload
