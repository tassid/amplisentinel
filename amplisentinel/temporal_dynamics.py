"""Temporal stability, perturbation resilience, and Taylor's power law (`amplisentinel temporal-dynamics`).

Analyzes longitudinal or time-series microbiome count tables:
1. **Time-Lag Distance Decay & Turnover Rate**: computes pairwise community
   dissimilarity (`braycurtis`, `aitchison`, or `jaccard`) vs time lag `|dt|`
   (within subjects when `--subject-col` is given, else across all pairs),
   fitting OLS decay slope, R2, Spearman correlation with deterministic
   permutation p-value, plus lag-1 consecutive turnover quantiles.
2. **Perturbation Resistance & Resilience** (when `--perturbation-time` is
   declared): for each subject (or the overall series), measures peak
   displacement from pre-perturbation baseline, time-to-peak, final
   displacement, recovery index `1 - d_final / d_peak`, and trapezoidal
   displacement AUC, with optional group comparison (`--group-col`).
3. **Taylor's Power Law** (Taylor 1961; Ma 2015): fits `log10(Var) = a + b * log10(Mean)`
   across taxa observed in >= 3 samples (relative abundance), reporting slope
   `b` (aggregation exponent), SE, 95% CI, intercept `a`, and R2.

Data only: reports raw slopes, indices, quantiles, p-values, seed, and SHA-256
digests. Never declares communities stable, resilient, or dysbiotic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import spatial, stats

from .bio_export import BioExportRefused, _load_counts_or_qza
from .common import (
    require_finite,
    safe_prefix,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .decontam_py import DecontamPyRefused
from .decontam_py import _load_metadata_sha as _load_metadata
from .workspace import Workspace

TEMPORAL_METRICS = ("braycurtis", "aitchison", "jaccard")


class TemporalDynamicsRefused(Exception):
    """Temporal dynamics analysis could not start."""


def _quantiles(vals: list[float] | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "min": None, "q25": None, "median": None, "q75": None, "max": None, "mean": None}
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "min": round(float(np.min(arr)), 6),
        "q25": round(float(q25), 6),
        "median": round(float(med), 6),
        "q75": round(float(q75), 6),
        "max": round(float(np.max(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
    }


def _compute_dist_matrix(mat: np.ndarray, *, metric: str, pseudocount: float) -> np.ndarray:
    """Compute (n_samples x n_samples) distance matrix from (taxa x samples) counts."""
    if metric == "aitchison":
        log_m = np.log(mat + pseudocount)
        clr_m = log_m - log_m.mean(axis=0, keepdims=True)
        d = spatial.distance.squareform(spatial.distance.pdist(clr_m.T, metric="euclidean"))
    elif metric == "jaccard":
        pres = (mat > 0.0).astype(float)
        d = spatial.distance.squareform(
            np.nan_to_num(spatial.distance.pdist(pres.T, metric="jaccard"), nan=0.0)
        )
    else:
        rel = mat / mat.sum(axis=0, keepdims=True)
        d = spatial.distance.squareform(
            np.nan_to_num(spatial.distance.pdist(rel.T, metric="braycurtis"), nan=0.0)
        )
    np.fill_diagonal(d, 0.0)
    return d


def _fit_taylor(rel_mat: np.ndarray, taxa_names: list[str], *, min_nonzero: int = 3) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fit Taylor's power law log10(Var) = a + b * log10(Mean) across taxa."""
    nz_counts = np.sum(rel_mat > 0.0, axis=1)
    means = np.mean(rel_mat, axis=1)
    variances = np.var(rel_mat, axis=1, ddof=1) if rel_mat.shape[1] > 1 else np.zeros(rel_mat.shape[0])

    rows: list[dict[str, Any]] = []
    xs: list[float] = []
    ys: list[float] = []
    for i, name in enumerate(taxa_names):
        if nz_counts[i] >= min_nonzero and means[i] > 0.0 and variances[i] > 0.0:
            lm = float(np.log10(means[i]))
            lv = float(np.log10(variances[i]))
            xs.append(lm)
            ys.append(lv)
            rows.append(
                {
                    "taxon": name,
                    "nonzero_samples": int(nz_counts[i]),
                    "mean_rel_abundance": round(float(means[i]), 8),
                    "var_rel_abundance": round(float(variances[i]), 10),
                    "log10_mean": round(lm, 6),
                    "log10_var": round(lv, 6),
                }
            )

    if len(xs) < 3:
        return {
            "taxa_fitted": len(xs),
            "slope_b": None,
            "slope_se": None,
            "slope_ci95": None,
            "intercept_a": None,
            "r2": None,
            "p_value": None,
        }, rows

    x_arr = np.asarray(xs, dtype=float)
    y_arr = np.asarray(ys, dtype=float)
    lr = stats.linregress(x_arr, y_arr)
    df = len(xs) - 2
    t_crit = float(stats.t.ppf(0.975, df=df)) if df > 0 else 1.96
    ci_lo = float(lr.slope - t_crit * lr.stderr)
    ci_hi = float(lr.slope + t_crit * lr.stderr)
    return {
        "taxa_fitted": len(xs),
        "slope_b": round(float(lr.slope), 6),
        "slope_se": round(float(lr.stderr), 6),
        "slope_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "intercept_a": round(float(lr.intercept), 6),
        "r2": round(float(lr.rvalue ** 2), 6),
        "p_value": round(float(lr.pvalue), 8),
    }, rows


def run_temporal_dynamics(
    ws: Workspace,
    *,
    table_path: Path,
    metadata_path: Path,
    time_col: str,
    subject_col: str | None = None,
    group_col: str | None = None,
    perturbation_time: float | None = None,
    metric: str = "braycurtis",
    pseudocount: float = 0.5,
    permutations: int = 199,
    seed: int = 42,
    samples_as_rows: bool = False,
    prefix: str = "temporal_dynamics",
) -> dict[str, Any]:
    """Run time-series turnover decay, perturbation resilience, and Taylor's power law."""
    prefix = safe_prefix(prefix, TemporalDynamicsRefused)
    require_finite(TemporalDynamicsRefused, pseudocount=pseudocount)
    if metric not in TEMPORAL_METRICS:
        raise TemporalDynamicsRefused(f"metric inválido: {metric}; aceitos: {', '.join(TEMPORAL_METRICS)}")
    if pseudocount <= 0.0:
        raise TemporalDynamicsRefused("pseudocount precisa ser > 0")
    if permutations < 19:
        raise TemporalDynamicsRefused("permutations precisa ser >= 19")
    if perturbation_time is not None and not np.isfinite(float(perturbation_time)):
        raise TemporalDynamicsRefused("perturbation_time precisa ser um número finito")

    try:
        counts_df, table_meta = _load_counts_or_qza(table_path, samples_as_rows=samples_as_rows)
    except BioExportRefused as exc:
        raise TemporalDynamicsRefused(str(exc)) from None
    try:
        meta_df, meta_sha = _load_metadata(metadata_path)
    except DecontamPyRefused as exc:
        raise TemporalDynamicsRefused(str(exc)) from None

    if time_col not in meta_df.columns:
        raise TemporalDynamicsRefused(f"coluna de tempo '{time_col}' ausente nos metadados")
    if subject_col and subject_col not in meta_df.columns:
        raise TemporalDynamicsRefused(f"coluna de sujeito '{subject_col}' ausente nos metadados")
    if group_col and group_col not in meta_df.columns:
        raise TemporalDynamicsRefused(f"coluna de grupo '{group_col}' ausente nos metadados")

    shared = [s for s in counts_df.columns if s in meta_df.index]
    if len(shared) < 3:
        raise TemporalDynamicsRefused(f"amostras alinhadas insuficientes: {len(shared)} (mínimo 3)")

    times_raw = pd.to_numeric(meta_df.loc[shared, time_col], errors="coerce")
    valid_samples: list[str] = []
    for s in shared:
        if pd.isna(times_raw.loc[s]):
            continue
        if subject_col and (pd.isna(meta_df.loc[s, subject_col]) or not str(meta_df.loc[s, subject_col]).strip()):
            continue
        valid_samples.append(s)

    if len(valid_samples) < 3:
        raise TemporalDynamicsRefused("menos de 3 amostras com tempo numérico válido")

    aligned = counts_df[valid_samples].astype(float)
    raw_mat = aligned.to_numpy(dtype=float)
    col_sums = raw_mat.sum(axis=0)
    nz_idx = [i for i, tot in enumerate(col_sums) if tot > 0.0]
    if len(nz_idx) < 3:
        raise TemporalDynamicsRefused("menos de 3 amostras com soma de contagens > 0")

    samples = [valid_samples[i] for i in nz_idx]
    mat = raw_mat[:, nz_idx]
    rel_mat = mat / mat.sum(axis=0, keepdims=True)
    taxa_names = list(aligned.index)
    times = times_raw.loc[samples].to_numpy(dtype=float)
    subjects = (
        meta_df.loc[samples, subject_col].astype(str).to_numpy()
        if subject_col
        else np.array(["_all"] * len(samples), dtype=object)
    )
    groups = (
        meta_df.loc[samples, group_col].astype(str).to_numpy()
        if group_col
        else None
    )

    dist_mat = _compute_dist_matrix(mat, metric=metric, pseudocount=pseudocount)
    rng = np.random.default_rng(int(seed))

    # 1. Within-subject (or whole-series) lag pairs and consecutive lag-1 turnover
    lag_rows: list[dict[str, Any]] = []
    lag1_vals: list[float] = []
    per_subject_summary: list[dict[str, Any]] = []

    uniq_subjects = sorted(set(subjects.tolist()))
    for subj in uniq_subjects:
        idx = np.where(subjects == subj)[0]
        # Sort by time ascending (tie-break by sample name)
        order = sorted(idx.tolist(), key=lambda j: (float(times[j]), samples[j]))
        if len(order) < 2:
            continue
        subj_group = str(groups[order[0]]) if groups is not None else None
        subj_lag1: list[float] = []
        for pos in range(len(order) - 1):
            a_i, b_i = order[pos], order[pos + 1]
            dt_step = float(times[b_i] - times[a_i])
            if dt_step > 0.0:
                d_step = float(dist_mat[a_i, b_i])
                lag1_vals.append(d_step)
                subj_lag1.append(d_step)

        for p1 in range(len(order)):
            for p2 in range(p1 + 1, len(order)):
                a_i, b_i = order[p1], order[p2]
                dt = float(times[b_i] - times[a_i])
                if dt <= 0.0:
                    continue
                lag_rows.append(
                    {
                        "subject": subj,
                        "group": subj_group,
                        "sample_a": samples[a_i],
                        "sample_b": samples[b_i],
                        "time_a": float(times[a_i]),
                        "time_b": float(times[b_i]),
                        "time_lag": round(dt, 6),
                        "dissimilarity": round(float(dist_mat[a_i, b_i]), 6),
                        "is_consecutive": int(p2 == p1 + 1),
                    }
                )

        t0_idx = order[0]
        final_idx = order[-1]
        per_subject_summary.append(
            {
                "subject": subj,
                "group": subj_group,
                "n_timepoints": len(order),
                "time_min": float(times[t0_idx]),
                "time_max": float(times[final_idx]),
                "lag1_turnover_median": round(float(np.median(subj_lag1)), 6) if subj_lag1 else None,
                "baseline_to_final_dist": round(float(dist_mat[t0_idx, final_idx]), 6),
            }
        )

    if not lag_rows:
        raise TemporalDynamicsRefused("nenhum par com intervalo de tempo > 0 encontrado")

    lags_arr = np.asarray([r["time_lag"] for r in lag_rows], dtype=float)
    dists_arr = np.asarray([r["dissimilarity"] for r in lag_rows], dtype=float)

    if lags_arr.size >= 3 and not np.allclose(lags_arr, lags_arr[0]) and not np.allclose(dists_arr, dists_arr[0]):
        lr_decay = stats.linregress(lags_arr, dists_arr)
        rho_obs, _ = stats.spearmanr(lags_arr, dists_arr)
        # Seeded permutation test on time labels within each subject
        # Per-subject pair indices and distances are fixed; only the time labels
        # move. Same RNG stream and same pair order as the former nested loops.
        perm_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for subj in uniq_subjects:
            idx = np.where(subjects == subj)[0]
            if idx.size < 2:
                continue
            ia, ib = np.triu_indices(idx.size, k=1)
            perm_blocks.append((idx, ia, ib, dist_mat[idx[ia], idx[ib]]))
        exceed = 0
        for _ in range(permutations):
            lag_parts: list[np.ndarray] = []
            dist_parts: list[np.ndarray] = []
            for idx, ia, ib, d_pairs in perm_blocks:
                p_times = rng.permutation(times[idx])
                dt_p = np.abs(p_times[ib] - p_times[ia])
                keep = dt_p > 0.0
                lag_parts.append(dt_p[keep])
                dist_parts.append(d_pairs[keep])
            perm_lags = np.concatenate(lag_parts) if lag_parts else np.empty(0)
            perm_dists = np.concatenate(dist_parts) if dist_parts else np.empty(0)
            if perm_lags.size >= 3:
                rp, _ = stats.spearmanr(perm_lags, perm_dists)
                if np.isfinite(rp) and abs(rp) >= abs(float(rho_obs)) - 1e-12:
                    exceed += 1
        decay_perm_p = round(float((exceed + 1) / (permutations + 1)), 6)
        decay_summary: dict[str, Any] = {
            "pairs_count": int(lags_arr.size),
            "slope_per_time_unit": round(float(lr_decay.slope), 6),
            "intercept": round(float(lr_decay.intercept), 6),
            "ols_r2": round(float(lr_decay.rvalue ** 2), 6),
            "spearman_r": round(float(rho_obs), 6) if np.isfinite(rho_obs) else None,
            "permutation_p": decay_perm_p,
        }
    else:
        decay_summary = {
            "pairs_count": int(lags_arr.size),
            "slope_per_time_unit": None,
            "intercept": None,
            "ols_r2": None,
            "spearman_r": None,
            "permutation_p": None,
        }

    # 2. Optional Perturbation Resistance & Resilience
    resilience_rows: list[dict[str, Any]] = []
    resilience_section: dict[str, Any] | None = None
    if perturbation_time is not None:
        pt = float(perturbation_time)
        subjects_without_pre: list[str] = []
        subjects_without_post: list[str] = []
        for subj in uniq_subjects:
            idx = np.where(subjects == subj)[0]
            order = sorted(idx.tolist(), key=lambda j: (float(times[j]), samples[j]))
            pre = [j for j in order if float(times[j]) <= pt]
            post = [j for j in order if float(times[j]) > pt]
            if not pre:
                subjects_without_pre.append(str(subj))
            if not post:
                subjects_without_post.append(str(subj))
            if not pre or not post:
                continue
            # Baseline is the last pre-perturbation sample (closest to perturbation)
            base_idx = pre[-1]
            base_t = float(times[base_idx])
            post_ts = [float(times[j]) for j in post]
            post_ds = [float(dist_mat[base_idx, j]) for j in post]
            peak_pos = int(np.argmax(post_ds))
            peak_d = post_ds[peak_pos]
            peak_t = post_ts[peak_pos]
            final_d = post_ds[-1]
            final_t = post_ts[-1]
            recovery_idx = (1.0 - final_d / peak_d) if peak_d > 1e-12 else 0.0
            # Trapezoidal AUC of displacement from baseline over [base_t, post_ts]
            auc_ts = np.array([base_t] + post_ts, dtype=float)
            auc_ds = np.array([0.0] + post_ds, dtype=float)
            disp_auc = float(np.trapezoid(auc_ds, auc_ts)) if hasattr(np, "trapezoid") else float(np.trapz(auc_ds, auc_ts))
            subj_group = str(groups[order[0]]) if groups is not None else None
            resilience_rows.append(
                {
                    "subject": subj,
                    "group": subj_group,
                    "baseline_time": base_t,
                    "post_timepoints": len(post),
                    "peak_displacement": round(peak_d, 6),
                    "peak_time": peak_t,
                    "time_to_peak": round(peak_t - pt, 6),
                    "final_displacement": round(final_d, 6),
                    "final_time": final_t,
                    "recovery_index": round(recovery_idx, 6),
                    "displacement_auc": round(disp_auc, 6),
                }
            )

        group_comp: dict[str, Any] | None = None
        if group_col and resilience_rows:
            g_map: dict[str, list[dict[str, Any]]] = {}
            for r in resilience_rows:
                if r["group"] is not None:
                    g_map.setdefault(str(r["group"]), []).append(r)
            if len(g_map) >= 2 and all(len(v) >= 2 for v in g_map.values()):
                g_names = sorted(g_map.keys())
                group_comp = {}
                for col_k in ("peak_displacement", "recovery_index", "displacement_auc"):
                    arrays = [[float(r[col_k]) for r in g_map[g]] for g in g_names]
                    try:
                        if len(g_names) == 2:
                            _, pv = stats.mannwhitneyu(arrays[0], arrays[1], alternative="two-sided")
                            test_nm = "mannwhitneyu"
                        else:
                            _, pv = stats.kruskal(*arrays)
                            test_nm = "kruskal"
                        p_out = round(float(pv), 6) if np.isfinite(pv) else 1.0
                    except ValueError:
                        test_nm = "na"
                        p_out = None
                    group_comp[col_k] = {
                        "test": test_nm,
                        "p_value": p_out,
                        "group_medians": {g: round(float(np.median(arr)), 6) for g, arr in zip(g_names, arrays)},
                    }

        resilience_section = {
            "perturbation_time": pt,
            "samples_at_or_before": int(np.sum(times <= pt)),
            "samples_after": int(np.sum(times > pt)),
            "subjects_evaluated": len(resilience_rows),
            "subjects_without_pre_samples": len(subjects_without_pre),
            "subjects_without_post_samples": len(subjects_without_post),
            "subjects_not_evaluated": sorted(set(subjects_without_pre) | set(subjects_without_post)),
            "peak_displacement_summary": _quantiles([r["peak_displacement"] for r in resilience_rows]),
            "recovery_index_summary": _quantiles([r["recovery_index"] for r in resilience_rows]),
            "displacement_auc_summary": _quantiles([r["displacement_auc"] for r in resilience_rows]),
            "group_comparison": group_comp,
            "per_subject": resilience_rows,
        }

    # 3. Taylor's Power Law
    taylor_summary, taylor_rows = _fit_taylor(rel_mat, taxa_names)

    # Write TSV artifacts atomically
    ws.metrics_dir.mkdir(parents=True, exist_ok=True)
    lags_tsv = ws.metrics_dir / f"{prefix}_lags.tsv"
    taylor_tsv = ws.metrics_dir / f"{prefix}_taylor.tsv"
    artifacts: dict[str, Any] = {
        "lags_tsv": {
            "path": str(lags_tsv),
            "sha256": write_text_atomic(lags_tsv, pd.DataFrame(lag_rows).to_csv(sep="\t", index=False)),
        },
        "taylor_tsv": {
            "path": str(taylor_tsv),
            "sha256": write_text_atomic(taylor_tsv, pd.DataFrame(taylor_rows).to_csv(sep="\t", index=False)),
        },
    }
    if resilience_rows:
        res_tsv = ws.metrics_dir / f"{prefix}_resilience.tsv"
        artifacts["resilience_tsv"] = {
            "path": str(res_tsv),
            "sha256": write_text_atomic(res_tsv, pd.DataFrame(resilience_rows).to_csv(sep="\t", index=False)),
        }

    json_path = ws.metrics_dir / f"{prefix}.json"
    payload: dict[str, Any] = {
        "generated_at": utc_iso(),
        "prefix": prefix,
        "seed": int(seed),
        "permutations": int(permutations),
        "metric": metric,
        "pseudocount": float(pseudocount),
        "time_col": time_col,
        "subject_col": subject_col,
        "group_col": group_col,
        "perturbation_time": float(perturbation_time) if perturbation_time is not None else None,
        "table": table_meta,
        "metadata": {"path": str(metadata_path.resolve()), "sha256": meta_sha},
        "samples_analyzed": len(samples),
        "subjects_count": len(uniq_subjects),
        "unique_timepoints": sorted({float(t) for t in times}),
        "lag1_turnover_summary": _quantiles(lag1_vals),
        "distance_decay": decay_summary,
        "per_subject_summary": per_subject_summary,
        "resilience": resilience_section,
        "taylor_power_law": taylor_summary,
        "artifacts": artifacts,
    }
    json_sha = write_json_atomic(json_path, payload)
    payload["artifacts"]["json"] = {"path": str(json_path), "sha256": json_sha}

    ws.ledger.append(
        "temporal_dynamics_recorded",
        {
            "prefix": prefix,
            "seed": int(seed),
            "metric": metric,
            "samples_analyzed": len(samples),
            "subjects_count": len(uniq_subjects),
            "lag1_turnover_median": payload["lag1_turnover_summary"]["median"],
            "decay_slope": decay_summary["slope_per_time_unit"],
            "taylor_slope_b": taylor_summary["slope_b"],
            "perturbation_time": payload["perturbation_time"],
            "resilience_subjects_evaluated": (
                resilience_section["subjects_evaluated"] if resilience_section is not None else None
            ),
            "json_path": str(json_path),
            "json_sha256": json_sha,
        },
    )
    return payload
