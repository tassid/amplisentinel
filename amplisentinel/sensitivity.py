"""Compositional and sub-sampling sensitivity audit (`amplisentinel sensitivity`).

Evaluates how community-level and feature-level statistics vary across
researcher-declared parameter grids:
- Prevalence cutoffs (`--prevalences`, e.g. `0.0,0.05,0.1,0.2`) x CLR
  pseudocounts (`--pseudocounts`, e.g. `0.1,0.5,1.0`): tracks feature
  retention, read-mass retention, Aitchison PERMANOVA (R2, pseudo-F, p-value,
  optionally stratified by `--strata`), differential abundance hit counts,
  pairwise Jaccard overlap of top-K and q<alpha feature sets, and pairwise
  Spearman correlation of feature effect sizes.
- Optional rarefaction depths (`--depths`, e.g. `500,1000,2000`): tracks sample
  retention per group, repeated hypergeometric alpha diversity medians and
  group-test p-values, and averaged Bray-Curtis (`avgdist`) PERMANOVA R2/p.

Data only: reports exact per-cell values, min/median/max/range/SD/CV stability
summaries, seeds, and SHA-256 hashes. Never selects or recommends a cutoff,
pseudocount, or rarefaction depth.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import spatial, stats

from .bio_export import BioExportRefused, _load_counts_or_qza
from .choices import SENSITIVITY_DA_METHODS as DA_METHODS
from .common import (
    require_finite,
    round_p,
    safe_prefix,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .decontam_py import DecontamPyRefused
from .decontam_py import _load_metadata_sha as _load_metadata
from .diversity import _alpha_metrics_once, _rarefy_matrix, _validate_integer_counts
from .ordination import _permute_indices
from .workspace import Workspace


class SensitivityRefused(Exception):
    """Sensitivity analysis could not start."""


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * (m / np.arange(1, m + 1, dtype=float))
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = q
    return out


def _one_factor_permanova(
    dist_mat: np.ndarray,
    groups: np.ndarray,
    strata: np.ndarray | None,
    permutations: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Deterministic one-factor PERMANOVA on a symmetric distance matrix."""
    n = dist_mat.shape[0]
    uniq, inv = np.unique(groups, return_inverse=True)
    k = len(uniq)
    if k < 2 or n <= k:
        return {"R2": None, "F": None, "p_value": None, "permutations": int(permutations)}

    d2 = dist_mat ** 2
    ss_total = float(np.sum(d2)) / (2.0 * n)
    if ss_total <= 1e-15:
        return {"R2": 0.0, "F": 0.0, "p_value": 1.0, "permutations": int(permutations)}

    def _ss_within(labels_inv: np.ndarray) -> float:
        ssw = 0.0
        for g_idx in range(k):
            idx = np.where(labels_inv == g_idx)[0]
            ng = idx.size
            if ng > 1:
                ssw += float(np.sum(d2[np.ix_(idx, idx)])) / (2.0 * ng)
        return ssw

    ss_w_obs = _ss_within(inv)
    ss_b_obs = max(0.0, ss_total - ss_w_obs)
    r2_obs = ss_b_obs / ss_total
    df1 = k - 1
    df2 = n - k
    # No difference inside the groups at all: F has no finite value, R2 is 1.
    f_obs = (ss_b_obs / df1) / (ss_w_obs / df2) if ss_w_obs > 1e-12 * ss_total else None

    # F grows exactly as the sum inside the groups shrinks, so the permutations compare that sum.
    limit = ss_w_obs + 1e-12 * ss_total
    exceed = sum(
        _ss_within(inv[_permute_indices(n, strata, rng)]) <= limit for _ in range(permutations)
    )
    p_val = float((exceed + 1) / (permutations + 1))
    return {
        "R2": round(float(r2_obs), 6),
        "F": round(float(f_obs), 6) if f_obs is not None else None,
        "p_value": round_p(p_val, 6),
        "permutations": int(permutations),
    }


def _clr_da_screen(
    clr_mat: np.ndarray,
    feature_names: list[str],
    groups: np.ndarray,
    *,
    method: str,
    alpha: float,
    top_k: int,
) -> dict[str, Any]:
    """Fast per-feature CLR differential abundance screen (2-group or multi-group)."""
    n_feat = clr_mat.shape[0]
    uniq = sorted(set(groups.tolist()))
    g_indices = [np.where(groups == g)[0] for g in uniq]
    two_group = len(uniq) == 2

    pvals = np.ones(n_feat, dtype=float)
    effects = np.zeros(n_feat, dtype=float)
    for i in range(n_feat):
        row = clr_mat[i, :]
        arrays = [row[idx] for idx in g_indices]
        if two_group:
            a, b = arrays[0], arrays[1]
            effects[i] = float(np.mean(b) - np.mean(a))
            if np.allclose(a, a[0]) and np.allclose(b, b[0]) and np.isclose(a[0], b[0]):
                pvals[i] = 1.0
                continue
            if method == "clr_mw":
                try:
                    _, p = stats.mannwhitneyu(a, b, alternative="two-sided")
                    pvals[i] = float(p) if np.isfinite(p) else 1.0
                except ValueError:
                    pvals[i] = 1.0
            else:
                try:
                    _, p = stats.ttest_ind(a, b, equal_var=False)
                    pvals[i] = float(p) if np.isfinite(p) else 1.0
                except ValueError:
                    pvals[i] = 1.0
        else:
            grand_mean = float(np.mean(row))
            ss_tot = float(np.sum((row - grand_mean) ** 2))
            ss_bet = float(sum(len(arr) * (float(np.mean(arr)) - grand_mean) ** 2 for arr in arrays))
            effects[i] = ss_bet / ss_tot if ss_tot > 1e-15 else 0.0
            try:
                if method == "clr_mw":
                    _, p = stats.kruskal(*arrays)
                else:
                    _, p = stats.f_oneway(*arrays)
                pvals[i] = float(p) if np.isfinite(p) else 1.0
            except ValueError:
                pvals[i] = 1.0

    qvals = _bh_fdr(pvals)
    order = sorted(range(n_feat), key=lambda i: (pvals[i], -abs(effects[i]), feature_names[i]))
    top_feats = [feature_names[i] for i in order[: min(top_k, n_feat)]]
    sig_feats = [feature_names[i] for i in order if qvals[i] < alpha]
    return {
        "features_tested": int(n_feat),
        "features_q_below_alpha": len(sig_feats),
        "top_k_features": top_feats,
        "sig_features": sig_feats,
        "effects_map": {feature_names[i]: float(effects[i]) for i in range(n_feat)},
    }


def _numeric_spread(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "min": None, "median": None, "max": None, "range": None, "sd": None, "cv_pct": None}
    arr = np.asarray(vals, dtype=float)
    mean_v = float(np.mean(arr))
    sd_v = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    cv_v = (100.0 * sd_v / abs(mean_v)) if abs(mean_v) > 1e-12 else None
    return {
        "n": int(arr.size),
        "min": round(float(np.min(arr)), 6),
        "median": round(float(np.median(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "range": round(float(np.max(arr) - np.min(arr)), 6),
        "sd": round(sd_v, 6),
        "cv_pct": round(float(cv_v), 4) if cv_v is not None else None,
    }


def _jaccard(a: set[str], b: set[str]) -> float | None:
    union = a | b
    if not union:
        return None
    return float(len(a & b) / len(union))


def run_sensitivity(
    ws: Workspace,
    *,
    table_path: Path,
    metadata_path: Path,
    group_col: str,
    prevalences: list[float],
    pseudocounts: list[float],
    depths: list[int] | None = None,
    strata_col: str | None = None,
    da_method: str = "clr_mw",
    da_top_k: int = 20,
    da_alpha: float = 0.05,
    permutations: int = 199,
    rarefaction_iterations: int = 5,
    seed: int = 42,
    samples_as_rows: bool = False,
    prefix: str = "sensitivity",
) -> dict[str, Any]:
    """Run compositional (prevalence x pseudocount) and rarefaction depth sensitivity audit."""
    prefix = safe_prefix(prefix, SensitivityRefused)
    if da_method not in DA_METHODS:
        raise SensitivityRefused(f"da_method inválido: {da_method}; aceitos: {', '.join(DA_METHODS)}")
    if not prevalences:
        raise SensitivityRefused("informe ao menos um valor em prevalences")
    require_finite(SensitivityRefused, prevalences=list(prevalences), pseudocounts=list(pseudocounts or []), da_alpha=da_alpha)
    if not pseudocounts:
        raise SensitivityRefused("informe ao menos um valor em pseudocounts")
    for p in prevalences:
        if not (0.0 <= float(p) <= 1.0):
            raise SensitivityRefused(f"prevalência fora de [0, 1]: {p}")
    for pc in pseudocounts:
        if float(pc) <= 0.0:
            raise SensitivityRefused(f"pseudocount precisa ser > 0: {pc}")
    if depths is not None:
        for d in depths:
            if int(d) < 0:
                raise SensitivityRefused(f"profundidade de rarefação precisa ser >= 0: {d}")
    if permutations < 19:
        raise SensitivityRefused("permutations precisa ser >= 19")
    if da_top_k < 1:
        raise SensitivityRefused("da_top_k precisa ser >= 1")
    if not (0.0 < da_alpha <= 1.0):
        raise SensitivityRefused("da_alpha precisa estar em (0, 1]")
    if rarefaction_iterations < 1:
        raise SensitivityRefused("rarefaction_iterations precisa ser >= 1")

    try:
        counts_df, table_meta = _load_counts_or_qza(table_path, samples_as_rows=samples_as_rows)
    except BioExportRefused as exc:
        raise SensitivityRefused(str(exc)) from None
    try:
        meta_df, meta_sha = _load_metadata(metadata_path)
    except DecontamPyRefused as exc:
        raise SensitivityRefused(str(exc)) from None

    if group_col not in meta_df.columns:
        raise SensitivityRefused(f"coluna de grupo '{group_col}' ausente nos metadados")
    if strata_col and strata_col not in meta_df.columns:
        raise SensitivityRefused(f"coluna de estrato '{strata_col}' ausente nos metadados")

    shared_samples = [s for s in counts_df.columns if s in meta_df.index]
    if len(shared_samples) < 4:
        raise SensitivityRefused(f"amostras alinhadas insuficientes: {len(shared_samples)} (mínimo 4)")

    meta_sub = meta_df.loc[shared_samples].copy()
    valid_mask = meta_sub[group_col].notna() & (meta_sub[group_col].astype(str).str.strip() != "")
    if strata_col:
        valid_mask = valid_mask & meta_sub[strata_col].notna() & (meta_sub[strata_col].astype(str).str.strip() != "")
    kept_samples = [s for s, ok in zip(shared_samples, valid_mask.tolist()) if ok]
    if len(kept_samples) < 4:
        raise SensitivityRefused("menos de 4 amostras válidas após remover metadados ausentes")

    counts_aligned = counts_df[kept_samples].astype(float)
    raw_mat = counts_aligned.to_numpy(dtype=float)
    sample_totals = raw_mat.sum(axis=0)
    nonzero_cols = [i for i, tot in enumerate(sample_totals) if tot > 0.0]
    if len(nonzero_cols) < 4:
        raise SensitivityRefused("menos de 4 amostras com soma > 0")
    active_samples = [kept_samples[i] for i in nonzero_cols]
    mat = raw_mat[:, nonzero_cols]
    feature_names = list(counts_aligned.index)
    groups = meta_df.loc[active_samples, group_col].astype(str).to_numpy()
    strata = meta_df.loc[active_samples, strata_col].astype(str).to_numpy() if strata_col else None

    group_counts = {g: int(np.sum(groups == g)) for g in sorted(set(groups.tolist()))}
    if len(group_counts) < 2 or min(group_counts.values()) < 2:
        raise SensitivityRefused(f"exige >= 2 grupos com >= 2 amostras cada; encontrado: {group_counts}")

    prev_sorted = sorted({float(p) for p in prevalences})
    pc_sorted = sorted({float(pc) for pc in pseudocounts})
    depths_sorted = sorted({int(d) for d in depths}) if depths else []

    prevalence_vec = np.mean(mat > 0.0, axis=1)
    col_totals = mat.sum(axis=0)
    n_taxa_total = mat.shape[0]

    compositional_grid: list[dict[str, Any]] = []
    valid_cells: list[dict[str, Any]] = []
    cell_counter = 0

    for prev in prev_sorted:
        keep_idx = np.where(prevalence_vec >= prev)[0]
        taxa_kept = int(keep_idx.size)
        if taxa_kept < 2:
            for pc in pc_sorted:
                compositional_grid.append(
                    {
                        "cell_id": f"prev={prev:g}_pc={pc:g}",
                        "min_prevalence": prev,
                        "pseudocount": pc,
                        "status": "skipped_lt_2_taxa",
                        "taxa_kept": taxa_kept,
                        "taxa_dropped": int(n_taxa_total - taxa_kept),
                        "read_mass_retained_pct_median": None,
                        "read_mass_retained_pct_min": None,
                        "permanova_r2": None,
                        "permanova_f": None,
                        "permanova_p": None,
                        "da_features_q_below_alpha": None,
                        "da_top_k_features": [],
                    }
                )
            continue

        sub = mat[keep_idx, :]
        sub_feats = [feature_names[i] for i in keep_idx]
        ret_pct = 100.0 * sub.sum(axis=0) / col_totals
        ret_med = round(float(np.median(ret_pct)), 4)
        ret_min = round(float(np.min(ret_pct)), 4)

        for pc in pc_sorted:
            cell_counter += 1
            rng = np.random.default_rng(int(seed) + cell_counter * 1009)
            log_m = np.log(sub + pc)
            clr_m = log_m - log_m.mean(axis=0, keepdims=True)
            ait_dist = spatial.distance.squareform(spatial.distance.pdist(clr_m.T, metric="euclidean"))
            np.fill_diagonal(ait_dist, 0.0)

            perm_res = _one_factor_permanova(ait_dist, groups, strata, permutations, rng)
            da_res = _clr_da_screen(
                clr_m, sub_feats, groups, method=da_method, alpha=da_alpha, top_k=da_top_k
            )
            cell_id = f"prev={prev:g}_pc={pc:g}"
            row = {
                "cell_id": cell_id,
                "min_prevalence": prev,
                "pseudocount": pc,
                "status": "ok",
                "taxa_kept": taxa_kept,
                "taxa_dropped": int(n_taxa_total - taxa_kept),
                "read_mass_retained_pct_median": ret_med,
                "read_mass_retained_pct_min": ret_min,
                "permanova_r2": perm_res["R2"],
                "permanova_f": perm_res["F"],
                "permanova_p": perm_res["p_value"],
                "da_features_q_below_alpha": da_res["features_q_below_alpha"],
                "da_top_k_features": da_res["top_k_features"],
            }
            compositional_grid.append(row)
            valid_cells.append(
                {
                    "cell_id": cell_id,
                    "top_set": set(da_res["top_k_features"]),
                    "sig_set": set(da_res["sig_features"]),
                    "effects_map": da_res["effects_map"],
                }
            )

    # Pairwise DA stability across valid compositional grid cells
    pairwise_stability: list[dict[str, Any]] = []
    top_jaccards: list[float] = []
    sig_jaccards: list[float] = []
    eff_rhos: list[float] = []

    for a, b in itertools.combinations(valid_cells, 2):
        j_top = _jaccard(a["top_set"], b["top_set"])
        j_sig = _jaccard(a["sig_set"], b["sig_set"])
        shared_f = sorted(set(a["effects_map"].keys()) & set(b["effects_map"].keys()))
        rho_val: float | None = None
        if len(shared_f) >= 3:
            va = np.asarray([a["effects_map"][f] for f in shared_f], dtype=float)
            vb = np.asarray([b["effects_map"][f] for f in shared_f], dtype=float)
            if not (np.allclose(va, va[0]) or np.allclose(vb, vb[0])):
                rho, _ = stats.spearmanr(va, vb)
                if np.isfinite(rho):
                    rho_val = float(rho)
        if j_top is not None:
            top_jaccards.append(j_top)
        if j_sig is not None:
            sig_jaccards.append(j_sig)
        if rho_val is not None:
            eff_rhos.append(rho_val)
        pairwise_stability.append(
            {
                "cell_a": a["cell_id"],
                "cell_b": b["cell_id"],
                "shared_features": len(shared_f),
                "top_k_jaccard": round(j_top, 6) if j_top is not None else None,
                "sig_jaccard": round(j_sig, 6) if j_sig is not None else None,
                "effect_spearman_rho": round(rho_val, 6) if rho_val is not None else None,
            }
        )

    r2_vals = [float(r["permanova_r2"]) for r in compositional_grid if r["permanova_r2"] is not None]
    p_vals = [float(r["permanova_p"]) for r in compositional_grid if r["permanova_p"] is not None]
    sig_counts = [float(r["da_features_q_below_alpha"]) for r in compositional_grid if r["da_features_q_below_alpha"] is not None]

    # Optional Rarefaction Depth Grid
    depth_grid: list[dict[str, Any]] = []
    if depths_sorted:
        needs_int = any(d > 0 for d in depths_sorted)
        int_mat = _validate_integer_counts(mat) if needs_int else None
        for d_idx, depth in enumerate(depths_sorted):
            if depth == 0:
                keep_cols = list(range(mat.shape[1]))
            else:
                keep_cols = [j for j, tot in enumerate(col_totals) if int(round(tot)) >= depth]  # noqa: RUF046
            n_kept = len(keep_cols)
            n_dropped = mat.shape[1] - n_kept
            ret_pct = round(100.0 * n_kept / mat.shape[1], 4)
            sub_groups = groups[keep_cols]
            sub_strata = strata[keep_cols] if strata is not None else None
            g_cnts = {g: int(np.sum(sub_groups == g)) for g in sorted(set(sub_groups.tolist()))}
            if len(g_cnts) < 2 or min(g_cnts.values()) < 2:
                depth_grid.append(
                    {
                        "depth": depth,
                        "status": "insufficient_samples_after_depth",
                        "samples_kept": n_kept,
                        "samples_dropped": n_dropped,
                        "sample_retention_pct": ret_pct,
                        "group_counts": g_cnts,
                        "observed_median": None,
                        "shannon_median": None,
                        "shannon_group_p": None,
                        "braycurtis_permanova_r2": None,
                        "braycurtis_permanova_f": None,
                        "braycurtis_permanova_p": None,
                    }
                )
                continue

            rng_d = np.random.default_rng(int(seed) + 50000 + d_idx * 1013)
            if depth == 0:
                sub_m = mat[:, keep_cols]
                a_once = _alpha_metrics_once(sub_m)
                obs_vec = a_once["observed_features"]
                sha_vec = a_once["shannon"]
                bc_dist = spatial.distance.squareform(
                    np.nan_to_num(spatial.distance.pdist(sub_m.T, metric="braycurtis"), nan=0.0)
                )
            else:
                assert int_mat is not None
                sub_int = int_mat[:, keep_cols]
                obs_acc = np.zeros(n_kept, dtype=float)
                sha_acc = np.zeros(n_kept, dtype=float)
                bc_acc = np.zeros((n_kept, n_kept), dtype=float)
                for _ in range(rarefaction_iterations):
                    rmat = _rarefy_matrix(sub_int, depth, rng_d)
                    a_once = _alpha_metrics_once(rmat.astype(float))
                    obs_acc += a_once["observed_features"]
                    sha_acc += a_once["shannon"]
                    bc_once = spatial.distance.squareform(
                        np.nan_to_num(spatial.distance.pdist(rmat.T.astype(float), metric="braycurtis"), nan=0.0)
                    )
                    bc_acc += bc_once
                obs_vec = obs_acc / rarefaction_iterations
                sha_vec = sha_acc / rarefaction_iterations
                bc_dist = bc_acc / rarefaction_iterations
            np.fill_diagonal(bc_dist, 0.0)

            uniq_g = sorted(g_cnts.keys())
            sha_by_g = [sha_vec[sub_groups == g] for g in uniq_g]
            try:
                if len(uniq_g) == 2:
                    _, sha_p = stats.mannwhitneyu(sha_by_g[0], sha_by_g[1], alternative="two-sided")
                else:
                    _, sha_p = stats.kruskal(*sha_by_g)
                sha_p_val = round_p(float(sha_p), 6) if np.isfinite(sha_p) else 1.0
            except ValueError:
                sha_p_val = 1.0

            bc_perm = _one_factor_permanova(bc_dist, sub_groups, sub_strata, permutations, rng_d)
            depth_grid.append(
                {
                    "depth": depth,
                    "status": "ok",
                    "samples_kept": n_kept,
                    "samples_dropped": n_dropped,
                    "sample_retention_pct": ret_pct,
                    "group_counts": g_cnts,
                    "observed_median": round(float(np.median(obs_vec)), 4),
                    "shannon_median": round(float(np.median(sha_vec)), 6),
                    "shannon_group_p": sha_p_val,
                    "braycurtis_permanova_r2": bc_perm["R2"],
                    "braycurtis_permanova_f": bc_perm["F"],
                    "braycurtis_permanova_p": bc_perm["p_value"],
                }
            )

    depth_r2_vals = [float(r["braycurtis_permanova_r2"]) for r in depth_grid if r["braycurtis_permanova_r2"] is not None]
    depth_sha_vals = [float(r["shannon_median"]) for r in depth_grid if r["shannon_median"] is not None]

    # Write TSV artifacts
    ws.metrics_dir.mkdir(parents=True, exist_ok=True)
    comp_df = pd.DataFrame(
        [
            {k: (",".join(v) if isinstance(v, list) else v) for k, v in row.items()}
            for row in compositional_grid
        ]
    )
    comp_tsv_path = ws.metrics_dir / f"{prefix}_compositional_grid.tsv"
    comp_tsv_sha = write_text_atomic(comp_tsv_path, comp_df.to_csv(sep="\t", index=False))

    pair_df = pd.DataFrame(pairwise_stability)
    pair_tsv_path = ws.metrics_dir / f"{prefix}_da_stability.tsv"
    pair_tsv_sha = write_text_atomic(pair_tsv_path, pair_df.to_csv(sep="\t", index=False))

    artifacts: dict[str, Any] = {
        "compositional_grid_tsv": {"path": str(comp_tsv_path), "sha256": comp_tsv_sha},
        "da_stability_tsv": {"path": str(pair_tsv_path), "sha256": pair_tsv_sha},
    }

    if depth_grid:
        dep_df = pd.DataFrame(
            [
                {k: (str(v) if isinstance(v, dict) else v) for k, v in row.items()}
                for row in depth_grid
            ]
        )
        dep_tsv_path = ws.metrics_dir / f"{prefix}_depth_grid.tsv"
        artifacts["depth_grid_tsv"] = {
            "path": str(dep_tsv_path),
            "sha256": write_text_atomic(dep_tsv_path, dep_df.to_csv(sep="\t", index=False)),
        }

    json_path = ws.metrics_dir / f"{prefix}.json"
    payload: dict[str, Any] = {
        "generated_at": utc_iso(),
        "prefix": prefix,
        "seed": int(seed),
        "permutations": int(permutations),
        "rarefaction_iterations": int(rarefaction_iterations),
        "group_col": group_col,
        "strata_col": strata_col,
        "da_method": da_method,
        "da_top_k": int(da_top_k),
        "da_alpha": float(da_alpha),
        "prevalences": prev_sorted,
        "pseudocounts": pc_sorted,
        "depths": depths_sorted,
        "table": table_meta,
        "metadata": {"path": str(metadata_path.resolve()), "sha256": meta_sha},
        "samples_analyzed": len(active_samples),
        "samples_without_reads": [s for s, tot in zip(kept_samples, sample_totals) if tot <= 0.0],
        "features_total": int(n_taxa_total),
        "group_counts": group_counts,
        "compositional_grid": compositional_grid,
        "compositional_stability": {
            "cells_total": len(compositional_grid),
            "cells_ok": len(valid_cells),
            "permanova_r2": _numeric_spread(r2_vals),
            "permanova_p": _numeric_spread(p_vals),
            "da_features_q_below_alpha": _numeric_spread(sig_counts),
            "da_top_k_jaccard": _numeric_spread(top_jaccards),
            "da_sig_jaccard": _numeric_spread(sig_jaccards),
            "da_effect_spearman_rho": _numeric_spread(eff_rhos),
        },
        "pairwise_da_stability": pairwise_stability,
        "depth_grid": depth_grid,
        "depth_stability": {
            "depths_total": len(depth_grid),
            "depths_ok": sum(1 for r in depth_grid if r["status"] == "ok"),
            "braycurtis_permanova_r2": _numeric_spread(depth_r2_vals),
            "shannon_median": _numeric_spread(depth_sha_vals),
        }
        if depth_grid
        else None,
        "artifacts": artifacts,
    }
    json_sha = write_json_atomic(json_path, payload)
    payload["artifacts"]["json"] = {"path": str(json_path), "sha256": json_sha}

    ws.ledger.append(
        "sensitivity_recorded",
        {
            "prefix": prefix,
            "seed": int(seed),
            "group_col": group_col,
            "strata_col": strata_col,
            "da_method": da_method,
            "compositional_cells": len(compositional_grid),
            "compositional_cells_ok": len(valid_cells),
            "depth_cells": len(depth_grid),
            "permanova_r2_range": payload["compositional_stability"]["permanova_r2"]["range"],
            "da_top_k_jaccard_median": payload["compositional_stability"]["da_top_k_jaccard"]["median"],
            "json_path": str(json_path),
            "json_sha256": json_sha,
        },
    )
    return payload
