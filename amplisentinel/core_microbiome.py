"""Core microbiome occupancy-abundance grid and Sloan Neutral Community Model (`amplisentinel core-microbiome`).

Computes:
1. Core microbiome membership across a declared grid of prevalence (`>=`) and
   relative-abundance detection thresholds (`> 0` when `0.0`, else `>=`),
   reporting core taxon counts, percentages, and cumulative read mass %.
2. Optional group-stratified core analysis (`--metadata` + `--group-col`) at a
   declared `(core_prevalence, core_detection)`: per-group core, shared core
   across all groups, group-exclusive core, and pairwise Jaccard overlap.
3. Full occupancy-abundance table per feature and deterministic Sloan (2006)
   Neutral Community Model fit (`m_hat`, `Nm_hat`, `R2_neutral`, `R2_binomial`,
   `RMSE`, Wilson 95% prediction interval, band counts, and optional seeded
   bootstrap 95% CI for `m_hat` and `R2_neutral`).

Data only: reports exact statistics, model parameters, counts, and SHA-256
digests. Never declares taxa ecologically essential, selective, or neutral.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, special

from .bio_export import BioExportRefused, _load_counts_or_qza
from .common import (
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .decontam_py import DecontamPyRefused, _load_metadata
from .workspace import Workspace

_Z_95 = 1.959963984540054


class CoreMicrobiomeRefused(Exception):
    """Core microbiome analysis could not start."""


def _parse_float_grid(raw: str | list[float], name: str, *, lo: float, hi: float) -> list[float]:
    if isinstance(raw, list):
        vals = [float(x) for x in raw]
    else:
        parts = [p.strip() for p in str(raw).split(",") if p.strip()]
        if not parts:
            raise CoreMicrobiomeRefused(f"{name} vazio")
        try:
            vals = [float(p) for p in parts]
        except ValueError as exc:
            raise CoreMicrobiomeRefused(f"{name} contém valor não numérico: {exc}") from None
    for v in vals:
        if not math.isfinite(v) or v < lo or v > hi:
            raise CoreMicrobiomeRefused(f"{name} fora do intervalo [{lo}, {hi}]: {v}")
    return sorted(set(vals))


def _wilson_pi(p_pred: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    z2 = _Z_95 * _Z_95
    denom = 1.0 + z2 / float(n)
    center = (p_pred + z2 / (2.0 * float(n))) / denom
    half = (_Z_95 / denom) * np.sqrt(
        np.maximum(0.0, p_pred * (1.0 - p_pred) / float(n) + z2 / (4.0 * float(n) * float(n)))
    )
    return np.clip(center - half, 0.0, 1.0), np.clip(center + half, 0.0, 1.0)


def _sloan_predict(p_mean: np.ndarray, n_m: float, m: float) -> np.ndarray:
    a = np.maximum(n_m * m * p_mean, 1e-12)
    b = np.maximum(n_m * m * (1.0 - p_mean), 1e-12)
    x = min(max(1.0 / n_m, 1e-12), 1.0 - 1e-12)
    # beta survival function: 1 - I_x(a, b)
    cdf = special.betainc(a, b, x)
    return np.clip(1.0 - cdf, 0.0, 1.0)


def _fit_sloan_neutral(
    rel_mat: np.ndarray,
    counts_mat: np.ndarray,
    *,
    bootstraps: int = 0,
    seed: int = 42,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit Sloan (2006) Neutral Community Model.

    Returns (summary_dict, valid_mask, pred_occ, pi_lower, pi_upper).
    """
    n_features, n_samples = counts_mat.shape
    sample_totals = counts_mat.sum(axis=0)
    n_m = float(np.mean(sample_totals))

    p_mean = rel_mat.mean(axis=1)
    f_obs = (counts_mat > 0.0).mean(axis=1)

    valid = (p_mean > 0.0) & (p_mean < 1.0) & np.isfinite(p_mean) & np.isfinite(f_obs)
    pred_full = np.full(n_features, np.nan, dtype=float)
    lo_full = np.full(n_features, np.nan, dtype=float)
    hi_full = np.full(n_features, np.nan, dtype=float)

    n_valid = int(np.sum(valid))
    if n_valid < 3 or n_samples < 3 or n_m < 2.0:
        return (
            {
                "fitted": False,
                "reason": "dados insuficientes para ajuste de Sloan (exige >= 3 táxons com 0<p<1, >= 3 amostras e N_m >= 2)",
                "n_taxa_fitted": n_valid,
                "n_samples": int(n_samples),
                "mean_library_size_Nm": round(n_m, 4),
            },
            valid,
            pred_full,
            lo_full,
            hi_full,
        )

    pv = p_mean[valid]
    fv = f_obs[valid]

    def _fit_once(p_vec: np.ndarray, f_vec: np.ndarray, nm_val: float) -> tuple[float, float, float, np.ndarray]:
        def sse(log10_m: float) -> float:
            m_val = 10.0 ** log10_m
            pred = _sloan_predict(p_vec, nm_val, m_val)
            diff = f_vec - pred
            return float(np.sum(diff * diff))

        res = optimize.minimize_scalar(sse, bounds=(-7.0, 0.0), method="bounded")
        m_hat = float(10.0 ** res.x)
        pred = _sloan_predict(p_vec, nm_val, m_hat)
        rss = float(np.sum((f_vec - pred) ** 2))
        tss = float(np.sum((f_vec - float(np.mean(f_vec))) ** 2))
        r2 = 1.0 - (rss / tss) if tss > 0.0 else float("nan")
        rmse = math.sqrt(rss / float(len(f_vec)))
        return m_hat, r2, rmse, pred

    m_hat, r2_neutral, rmse_neutral, pred_v = _fit_once(pv, fv, n_m)
    lo_v, hi_v = _wilson_pi(pred_v, n_samples)

    pred_full[valid] = pred_v
    lo_full[valid] = lo_v
    hi_full[valid] = hi_v

    # Binomial null model: f_binom = 1 - (1 - p)^N_m
    binom_pred = 1.0 - np.power(np.clip(1.0 - pv, 0.0, 1.0), n_m)
    rss_binom = float(np.sum((fv - binom_pred) ** 2))
    tss = float(np.sum((fv - float(np.mean(fv))) ** 2))
    r2_binom = 1.0 - (rss_binom / tss) if tss > 0.0 else float("nan")
    rmse_binom = math.sqrt(rss_binom / float(n_valid))

    above_n = int(np.sum(fv > hi_v))
    below_n = int(np.sum(fv < lo_v))
    within_n = n_valid - above_n - below_n

    boot_summary: dict[str, Any] | None = None
    if bootstraps > 0:
        rng = np.random.default_rng(int(seed))
        m_boots: list[float] = []
        r2_boots: list[float] = []
        for _ in range(int(bootstraps)):
            idx = rng.integers(0, n_samples, size=n_samples)
            b_counts = counts_mat[:, idx]
            b_rel = rel_mat[:, idx]
            b_nm = float(np.mean(b_counts.sum(axis=0)))
            b_p = b_rel.mean(axis=1)
            b_f = (b_counts > 0.0).mean(axis=1)
            b_val = (b_p > 0.0) & (b_p < 1.0)
            if int(np.sum(b_val)) < 3 or b_nm < 2.0:
                continue
            bm, br2, _, _ = _fit_once(b_p[b_val], b_f[b_val], b_nm)
            if math.isfinite(bm):
                m_boots.append(bm)
            if math.isfinite(br2):
                r2_boots.append(br2)
        boot_summary = {
            "bootstraps_requested": int(bootstraps),
            "bootstraps_completed": len(m_boots),
            "seed": int(seed),
            "m_ci95_low": round(float(np.percentile(m_boots, 2.5)), 8) if m_boots else None,
            "m_ci95_high": round(float(np.percentile(m_boots, 97.5)), 8) if m_boots else None,
            "r2_ci95_low": round(float(np.percentile(r2_boots, 2.5)), 6) if r2_boots else None,
            "r2_ci95_high": round(float(np.percentile(r2_boots, 97.5)), 6) if r2_boots else None,
        }

    summary = {
        "fitted": True,
        "n_taxa_fitted": n_valid,
        "n_samples": int(n_samples),
        "mean_library_size_Nm": round(n_m, 4),
        "migration_rate_m": round(m_hat, 8),
        "Nm_hat": round(n_m * m_hat, 4),
        "r2_neutral": round(r2_neutral, 6) if math.isfinite(r2_neutral) else None,
        "rmse_neutral": round(rmse_neutral, 6),
        "r2_binomial": round(r2_binom, 6) if math.isfinite(r2_binom) else None,
        "rmse_binomial": round(rmse_binom, 6),
        "taxa_above_upper_95pi": above_n,
        "taxa_within_95pi": within_n,
        "taxa_below_lower_95pi": below_n,
        "taxa_within_95pi_pct": round(100.0 * within_n / n_valid, 4),
        "bootstrap": boot_summary,
    }
    return summary, valid, pred_full, lo_full, hi_full


def _detection_mask(rel_mat: np.ndarray, detection: float) -> np.ndarray:
    if detection <= 0.0:
        return rel_mat > 0.0
    return rel_mat >= detection


def run_core_microbiome(
    ws: Workspace,
    table_path: Path,
    *,
    prevalences: str | list[float] = "0.5,0.7,0.8,0.9,1.0",
    detections: str | list[float] = "0.0,0.0001,0.001,0.01",
    core_prevalence: float = 0.8,
    core_detection: float = 0.001,
    metadata_path: Path | None = None,
    group_col: str | None = None,
    sample_col: str | None = None,
    bootstraps: int = 0,
    seed: int = 42,
    samples_as_rows: bool = False,
    prefix: str = "core_microbiome",
) -> dict[str, Any]:
    """Run core microbiome prevalence-detection grid and Sloan neutral model audit."""
    prefix = safe_prefix(prefix, CoreMicrobiomeRefused)
    prev_grid = _parse_float_grid(prevalences, "prevalences", lo=0.0, hi=1.0)
    det_grid = _parse_float_grid(detections, "detections", lo=0.0, hi=1.0)
    if not (0.0 <= core_prevalence <= 1.0):
        raise CoreMicrobiomeRefused("core_prevalence precisa estar em [0, 1]")
    if not (0.0 <= core_detection <= 1.0):
        raise CoreMicrobiomeRefused("core_detection precisa estar em [0, 1]")
    if bootstraps < 0:
        raise CoreMicrobiomeRefused("bootstraps precisa ser >= 0")

    try:
        counts_df, qza_uuid = _load_counts_or_qza(table_path, samples_as_rows=samples_as_rows)
    except BioExportRefused as exc:
        raise CoreMicrobiomeRefused(str(exc)) from None

    # Exclude zero-total samples transparently
    col_sums = counts_df.sum(axis=0).to_numpy(dtype=float)
    nonzero_mask = col_sums > 0.0
    zero_samples = [str(counts_df.columns[i]) for i, ok in enumerate(nonzero_mask) if not ok]
    active_samples = [str(counts_df.columns[i]) for i, ok in enumerate(nonzero_mask) if ok]
    if len(active_samples) < 2:
        raise CoreMicrobiomeRefused(
            f"amostras com leitura > 0 insuficientes: {len(active_samples)} (mínimo 2)"
        )

    active_df = counts_df[active_samples].copy()
    counts_mat = active_df.to_numpy(dtype=float)
    active_totals = counts_mat.sum(axis=0)
    rel_mat = counts_mat / active_totals[np.newaxis, :]
    total_reads_all = float(counts_mat.sum())
    features = list(active_df.index)
    n_features = len(features)

    # Grid evaluation
    grid_rows: list[dict[str, Any]] = []
    for det in det_grid:
        dmask = _detection_mask(rel_mat, det)
        prev_vec = dmask.mean(axis=1)
        for p_thr in prev_grid:
            in_core = prev_vec >= p_thr
            n_core = int(np.sum(in_core))
            core_reads = float(counts_mat[in_core, :].sum())
            grid_rows.append(
                {
                    "detection_threshold": det,
                    "detection_operator": ">" if det <= 0.0 else ">=",
                    "prevalence_threshold": p_thr,
                    "prevalence_operator": ">=",
                    "core_taxa_count": n_core,
                    "core_taxa_pct": round(100.0 * n_core / n_features, 4) if n_features else 0.0,
                    "core_read_mass_pct": round(100.0 * core_reads / total_reads_all, 4) if total_reads_all > 0 else 0.0,
                }
            )

    # Primary declared core set
    primary_dmask = _detection_mask(rel_mat, core_detection)
    primary_prev = primary_dmask.mean(axis=1)
    primary_core_mask = primary_prev >= core_prevalence
    primary_core_ids = [features[i] for i in range(n_features) if primary_core_mask[i]]
    primary_core_reads = float(counts_mat[primary_core_mask, :].sum())

    # Sloan neutral model
    sloan_summary, _valid_mask, pred_full, lo_full, hi_full = _fit_sloan_neutral(
        rel_mat, counts_mat, bootstraps=bootstraps, seed=seed
    )

    # Per-feature occupancy-abundance table
    mean_rel = rel_mat.mean(axis=1)
    sd_rel = rel_mat.std(axis=1, ddof=1) if len(active_samples) > 1 else np.zeros(n_features)
    max_rel = rel_mat.max(axis=1)
    obs_occ = (counts_mat > 0.0).mean(axis=1)
    n_present = (counts_mat > 0.0).sum(axis=1)
    tot_reads_f = counts_mat.sum(axis=1)

    occ_rows: list[dict[str, Any]] = []
    for i, fid in enumerate(features):
        pf = float(pred_full[i]) if math.isfinite(pred_full[i]) else None
        lo = float(lo_full[i]) if math.isfinite(lo_full[i]) else None
        hi = float(hi_full[i]) if math.isfinite(hi_full[i]) else None
        band = "not_fitted"
        if pf is not None and lo is not None and hi is not None:
            if obs_occ[i] > hi:
                band = "above_upper_95pi"
            elif obs_occ[i] < lo:
                band = "below_lower_95pi"
            else:
                band = "within_95pi"
        occ_rows.append(
            {
                "feature_id": fid,
                "n_samples_present": int(n_present[i]),
                "occupancy_observed": round(float(obs_occ[i]), 6),
                "prevalence_at_core_detection": round(float(primary_prev[i]), 6),
                "in_primary_core": bool(primary_core_mask[i]),
                "total_reads": round(float(tot_reads_f[i]), 4),
                "mean_rel_abund": round(float(mean_rel[i]), 8),
                "sd_rel_abund": round(float(sd_rel[i]), 8),
                "max_rel_abund": round(float(max_rel[i]), 8),
                "sloan_occupancy_predicted": round(pf, 6) if pf is not None else None,
                "sloan_pi95_lower": round(lo, 6) if lo is not None else None,
                "sloan_pi95_upper": round(hi, 6) if hi is not None else None,
                "sloan_band": band,
            }
        )

    occ_rows.sort(key=lambda r: (-float(r["occupancy_observed"]), -float(r["mean_rel_abund"]), r["feature_id"]))

    # Optional group-stratified core analysis
    group_analysis: dict[str, Any] | None = None
    group_tsv_artifact: dict[str, Any] | None = None
    meta_info: dict[str, Any] | None = None

    if group_col is not None and metadata_path is None:
        raise CoreMicrobiomeRefused("--group-col exige --metadata")

    if metadata_path is not None and group_col is not None:
        try:
            meta_df, resolved_sample_col = _load_metadata(metadata_path, sample_col)
        except DecontamPyRefused as exc:
            raise CoreMicrobiomeRefused(str(exc)) from None
        if group_col not in meta_df.columns:
            raise CoreMicrobiomeRefused(f"coluna de grupo ausente nos metadados: {group_col}")

        meta_info = {
            "path": str(metadata_path),
            "sha256": sha256_file(metadata_path),
            "sample_col": resolved_sample_col,
            "group_col": group_col,
        }
        shared_s = [s for s in active_samples if s in meta_df.index]
        if len(shared_s) < 2:
            raise CoreMicrobiomeRefused(f"amostras em comum insuficientes com metadados: {len(shared_s)}")

        sample_to_pos = {s: idx for idx, s in enumerate(active_samples)}
        group_to_idx: dict[str, list[int]] = {}
        for s in shared_s:
            gval = str(meta_df.loc[s, group_col]).strip()
            if not gval:
                continue
            group_to_idx.setdefault(gval, []).append(sample_to_pos[s])

        groups_sorted = sorted(group_to_idx.keys())
        if len(groups_sorted) < 2:
            raise CoreMicrobiomeRefused(f"coluna '{group_col}' precisa de >= 2 grupos distintos; encontrados: {len(groups_sorted)}")

        group_core_sets: dict[str, set[str]] = {}
        group_summaries: list[dict[str, Any]] = []
        per_group_prev: dict[str, np.ndarray] = {}

        for g in groups_sorted:
            g_idx = group_to_idx[g]
            sub_rel = rel_mat[:, g_idx]
            sub_cnt = counts_mat[:, g_idx]
            sub_prev = _detection_mask(sub_rel, core_detection).mean(axis=1)
            per_group_prev[g] = sub_prev
            in_g_core = sub_prev >= core_prevalence
            g_ids = {features[i] for i in range(n_features) if in_g_core[i]}
            group_core_sets[g] = g_ids
            g_tot = float(sub_cnt.sum())
            g_core_reads = float(sub_cnt[in_g_core, :].sum())
            group_summaries.append(
                {
                    "group": g,
                    "n_samples": len(g_idx),
                    "core_taxa_count": len(g_ids),
                    "core_read_mass_pct": round(100.0 * g_core_reads / g_tot, 4) if g_tot > 0 else 0.0,
                }
            )

        shared_core = set.intersection(*group_core_sets.values())
        union_core = set.union(*group_core_sets.values())
        exclusive_by_group: dict[str, list[str]] = {}
        for g in groups_sorted:
            others = set.union(*(group_core_sets[o] for o in groups_sorted if o != g))
            exclusive_by_group[g] = sorted(group_core_sets[g] - others)

        pairwise_jaccard: list[dict[str, Any]] = []
        for i in range(len(groups_sorted)):
            for j in range(i + 1, len(groups_sorted)):
                ga, gb = groups_sorted[i], groups_sorted[j]
                sa, sb = group_core_sets[ga], group_core_sets[gb]
                inter = len(sa & sb)
                uni = len(sa | sb)
                pairwise_jaccard.append(
                    {
                        "group_a": ga,
                        "group_b": gb,
                        "intersection": inter,
                        "union": uni,
                        "jaccard": round(inter / uni, 6) if uni > 0 else 0.0,
                    }
                )

        # Write group TSV
        out_dir_g = ws.metrics_dir / "core_microbiome"
        out_dir_g.mkdir(parents=True, exist_ok=True)
        group_rows_tsv: list[dict[str, Any]] = []
        for fi, fid in enumerate(features):
            row: dict[str, Any] = {"feature_id": fid, "in_shared_core": fid in shared_core}
            for g in groups_sorted:
                row[f"prev_{g}"] = round(float(per_group_prev[g][fi]), 6)
                row[f"core_{g}"] = fid in group_core_sets[g]
            group_rows_tsv.append(row)
        group_tsv_path = out_dir_g / f"{prefix}_by_group.tsv"
        group_tsv_sha = write_text_atomic(
            group_tsv_path, pd.DataFrame(group_rows_tsv).to_csv(sep="\t", index=False)
        )
        group_tsv_artifact = {"path": str(group_tsv_path), "sha256": group_tsv_sha}

        group_analysis = {
            "group_col": group_col,
            "samples_aligned": len(shared_s),
            "groups": group_summaries,
            "shared_core_count": len(shared_core),
            "shared_core_features": sorted(shared_core)[:100],
            "union_core_count": len(union_core),
            "exclusive_core_counts": {g: len(v) for g, v in exclusive_by_group.items()},
            "exclusive_core_features": {g: v[:50] for g, v in exclusive_by_group.items()},
            "pairwise_jaccard": pairwise_jaccard,
        }

    # Write main artifacts
    out_dir = ws.metrics_dir / "core_microbiome"
    out_dir.mkdir(parents=True, exist_ok=True)
    occ_path = out_dir / f"{prefix}_occupancy.tsv"
    grid_path = out_dir / f"{prefix}_grid.tsv"

    occ_sha = write_text_atomic(occ_path, pd.DataFrame(occ_rows).to_csv(sep="\t", index=False))
    grid_sha = write_text_atomic(grid_path, pd.DataFrame(grid_rows).to_csv(sep="\t", index=False))

    artifacts: dict[str, Any] = {
        "occupancy_tsv": {"path": str(occ_path), "sha256": occ_sha},
        "grid_tsv": {"path": str(grid_path), "sha256": grid_sha},
    }
    if group_tsv_artifact is not None:
        artifacts["by_group_tsv"] = group_tsv_artifact

    # Compact plot points for deterministic SVG rendering (up to 300 points ordered by abundance)
    plot_points = [
        {
            "feature_id": r["feature_id"],
            "mean_rel_abund": r["mean_rel_abund"],
            "occupancy_observed": r["occupancy_observed"],
            "sloan_occupancy_predicted": r["sloan_occupancy_predicted"],
            "sloan_pi95_lower": r["sloan_pi95_lower"],
            "sloan_pi95_upper": r["sloan_pi95_upper"],
            "sloan_band": r["sloan_band"],
        }
        for r in occ_rows
        if float(r["mean_rel_abund"]) > 0.0
    ][:300]

    payload: dict[str, Any] = {
        "generated_at": utc_iso(),
        "prefix": prefix,
        "seed": int(seed),
        "table": {"path": str(table_path), "sha256": sha256_file(table_path), "qza_uuid": qza_uuid},
        "metadata": meta_info,
        "samples_active_nonzero": len(active_samples),
        "zero_total_samples": zero_samples,
        "features_total": n_features,
        "prevalence_grid": prev_grid,
        "detection_grid": det_grid,
        "primary_core": {
            "prevalence_threshold": float(core_prevalence),
            "detection_threshold": float(core_detection),
            "detection_operator": ">" if core_detection <= 0.0 else ">=",
            "core_taxa_count": len(primary_core_ids),
            "core_taxa_pct": round(100.0 * len(primary_core_ids) / n_features, 4) if n_features else 0.0,
            "core_read_mass_pct": (
                round(100.0 * primary_core_reads / total_reads_all, 4) if total_reads_all > 0 else 0.0
            ),
            "core_features": primary_core_ids[:100],
        },
        "grid": grid_rows,
        "sloan_neutral": sloan_summary,
        "group_analysis": group_analysis,
        "occupancy_plot_points": plot_points,
        "top_occupancy_features": occ_rows[:30],
        "artifacts": artifacts,
    }

    metrics_path = ws.metrics_dir / f"{prefix}.json"
    metrics_sha = write_json_atomic(metrics_path, payload)

    ws.ledger.append(
        "core_microbiome_recorded",
        {
            "prefix": prefix,
            "seed": int(seed),
            "samples_active_nonzero": len(active_samples),
            "features_total": n_features,
            "primary_core_prevalence": float(core_prevalence),
            "primary_core_detection": float(core_detection),
            "primary_core_taxa_count": len(primary_core_ids),
            "primary_core_read_mass_pct": payload["primary_core"]["core_read_mass_pct"],
            "sloan_fitted": sloan_summary.get("fitted"),
            "sloan_m": sloan_summary.get("migration_rate_m"),
            "sloan_r2": sloan_summary.get("r2_neutral"),
            "group_col": group_col,
            "table": payload["table"],
            "artifacts": artifacts,
            "metrics": {"path": str(metrics_path), "sha256": metrics_sha},
        },
    )

    return {
        "metrics_path": str(metrics_path),
        "metrics_sha256": metrics_sha,
        **payload,
    }
