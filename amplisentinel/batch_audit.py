"""Batch-effect diagnostics and compositional batch adjustment audit (`amplisentinel batch-audit`).

Evaluates batch/study effects in Centered Log-Ratio (CLR) Aitchison space:
- Global Aitchison sum-of-squares variance partitioning (R2, pseudo-F, seeded
  permutation p-value) for `--batch-col` and optional `--target-col`.
- Top-PC one-way ANOVA R2 (eta2) breakdown across batch vs target.
- Per-taxon CLR variance partitioning (`eta2_batch`, `eta2_target`, F, p, BH q).
- Multivariate Aitchison Silhouette scores for batch and target.
- kBET-style local kNN chi-squared batch mixing rejection rate and local batch
  Shannon entropy ratio.
- Batch x target confounding check (Cramer's V, single-class batches).
- Optional before/after comparison of compositional batch adjustment
  (`clr_center` or `clr_zscore`) written to a separate TSV without modifying
  the input table.

Data only: reports exact statistics, variance fractions, scores, hashes, and
file paths. Never declares a batch effect acceptable, unacceptable, or fixed.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import spatial, stats

from .bio_export import BioExportRefused, _load_counts_or_qza
from .choices import BATCH_AUDIT_ADJUST_MODES as ADJUST_MODES
from .common import (
    round_p,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .compositional import ZERO_METHODS, CompositionalRefused, compute_clr
from .decontam_py import DecontamPyRefused, _load_metadata
from .workspace import Workspace


class BatchAuditRefused(Exception):
    """Batch-effect audit could not start."""


def _bh_fdr(pvals: list[float | None]) -> list[float | None]:
    valid_idx = [i for i, p in enumerate(pvals) if p is not None and math.isfinite(p)]
    out: list[float | None] = [None] * len(pvals)
    m = len(valid_idx)
    if m == 0:
        return out
    ordered = sorted(valid_idx, key=lambda i: float(pvals[i]))  # type: ignore[arg-type]
    running_min = 1.0
    for rank_rev, idx in enumerate(reversed(ordered)):
        rank = m - rank_rev
        q = min(running_min, float(pvals[idx]) * m / float(rank))  # type: ignore[arg-type]
        q = max(0.0, min(1.0, q))
        running_min = q
        out[idx] = round_p(q, 8)
    return out


def _one_way_eta2(values: np.ndarray, labels: np.ndarray) -> tuple[float, float | None, float | None]:
    """One-way ANOVA eta2 (SS_between / SS_total), F, and p-value."""
    n = len(values)
    grand_mean = float(np.mean(values))
    ss_total = float(np.sum((values - grand_mean) ** 2))
    if ss_total <= 1e-30:
        return 0.0, None, None
    uniq = np.unique(labels)
    k = len(uniq)
    if k < 2 or n <= k:
        return 0.0, None, None
    ss_between = 0.0
    for u in uniq:
        grp = values[labels == u]
        ss_between += float(len(grp)) * (float(np.mean(grp)) - grand_mean) ** 2
    ss_within = max(0.0, ss_total - ss_between)
    eta2 = ss_between / ss_total
    if ss_within <= 1e-30:
        return round(eta2, 6), float("inf"), 0.0
    df_b = k - 1
    df_w = n - k
    f_stat = (ss_between / df_b) / (ss_within / df_w)
    p_val = float(stats.f.sf(f_stat, df_b, df_w))
    return round(eta2, 6), round(float(f_stat), 6), round_p(p_val, 8)


def _aitchison_permanova(
    x_samples: np.ndarray,
    labels: np.ndarray,
    *,
    permutations: int,
    rng: np.random.Generator,
    strata: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fast exact Euclidean (Aitchison) PERMANOVA via centered sample coordinates."""
    n = x_samples.shape[0]
    uniq = np.unique(labels)
    k = len(uniq)
    if k < 2 or n <= k:
        return {"groups": int(k), "R2": None, "pseudo_F": None, "p_value": None, "permutations": int(permutations)}

    grand = x_samples.mean(axis=0, keepdims=True)
    ss_total = float(np.sum((x_samples - grand) ** 2))
    if ss_total <= 1e-30:
        return {"groups": int(k), "R2": 0.0, "pseudo_F": None, "p_value": None, "permutations": int(permutations)}

    def _ss_between(lbl: np.ndarray) -> float:
        ss_b = 0.0
        for u in uniq:
            sub = x_samples[lbl == u]
            if sub.shape[0] > 0:
                diff = sub.mean(axis=0) - grand[0]
                ss_b += float(sub.shape[0]) * float(np.dot(diff, diff))
        return ss_b

    ss_b_obs = _ss_between(labels)
    ss_w_obs = max(0.0, ss_total - ss_b_obs)
    r2_obs = ss_b_obs / ss_total
    df_b = k - 1
    df_w = n - k
    f_obs = (ss_b_obs / df_b) / (ss_w_obs / df_w) if ss_w_obs > 1e-30 else float("inf")

    if permutations <= 0:
        return {
            "groups": int(k),
            "R2": round(r2_obs, 6),
            "pseudo_F": None if math.isinf(f_obs) else round(f_obs, 6),
            "p_value": None,
            "permutations": 0,
        }

    strata_indices: list[np.ndarray] | None = None
    if strata is not None:
        strata_indices = [np.where(strata == s)[0] for s in np.unique(strata)]

    ge_count = 0
    for _ in range(permutations):
        if strata_indices is None:
            perm_lbl = rng.permutation(labels)
        else:
            perm_lbl = labels.copy()
            for idxs in strata_indices:
                perm_lbl[idxs] = rng.permutation(perm_lbl[idxs])
        ss_b_p = _ss_between(perm_lbl)
        ss_w_p = max(0.0, ss_total - ss_b_p)
        f_p = (ss_b_p / df_b) / (ss_w_p / df_w) if ss_w_p > 1e-30 else float("inf")
        if f_p >= f_obs - 1e-12:
            ge_count += 1

    p_val = (ge_count + 1.0) / float(permutations + 1)
    return {
        "groups": int(k),
        "R2": round(r2_obs, 6),
        "pseudo_F": None if math.isinf(f_obs) else round(f_obs, 6),
        "p_value": round_p(p_val, 6),
        "permutations": int(permutations),
    }


def _silhouette_from_dist(dist_mat: np.ndarray, labels: np.ndarray) -> float | None:
    """Mean silhouette score directly from a precomputed symmetric distance matrix."""
    n = dist_mat.shape[0]
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(uniq) >= n:
        return None
    s_vals: list[float] = []
    for i in range(n):
        li = labels[i]
        same = np.where((labels == li) & (np.arange(n) != i))[0]
        if same.size == 0:
            s_vals.append(0.0)
            continue
        a_i = float(np.mean(dist_mat[i, same]))
        b_i = float("inf")
        for u in uniq:
            if u == li:
                continue
            other = np.where(labels == u)[0]
            if other.size > 0:
                b_i = min(b_i, float(np.mean(dist_mat[i, other])))
        denom = max(a_i, b_i)
        s_vals.append(0.0 if denom <= 1e-30 else (b_i - a_i) / denom)
    return round(float(np.mean(s_vals)), 6)


def _kbet_local_mixing(
    dist_mat: np.ndarray,
    batch_labels: np.ndarray,
    *,
    k: int,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """kBET-style local kNN chi-squared batch mixing test & local entropy ratio."""
    n = dist_mat.shape[0]
    uniq_b, counts_b = np.unique(batch_labels, return_counts=True)
    n_batches = len(uniq_b)
    if n_batches < 2 or n <= 2:
        return {
            "k_neighbors": 0,
            "rejection_rate": None,
            "median_p_value": None,
            "entropy_ratio": None,
        }

    k_eff = max(2, min(int(k), n - 1))
    expected_props = counts_b.astype(float) / float(n)
    expected_counts = expected_props * float(k_eff)
    global_entropy = float(-np.sum(expected_props * np.log(np.maximum(expected_props, 1e-12))))

    b_to_idx = {b: idx for idx, b in enumerate(uniq_b)}
    b_int = np.array([b_to_idx[b] for b in batch_labels], dtype=int)

    pvals: list[float] = []
    local_entropies: list[float] = []
    for i in range(n):
        row = dist_mat[i].copy()
        row[i] = float("inf")
        # Stable argsort for deterministic tie-breaking
        nn = np.argsort(row, kind="mergesort")[:k_eff]
        obs = np.bincount(b_int[nn], minlength=n_batches).astype(float)
        chi2_stat = float(np.sum(((obs - expected_counts) ** 2) / np.maximum(expected_counts, 1e-12)))
        p_i = float(stats.chi2.sf(chi2_stat, df=n_batches - 1))
        pvals.append(p_i)

        p_loc = obs / float(k_eff)
        nz = p_loc[p_loc > 0.0]
        local_entropies.append(float(-np.sum(nz * np.log(nz))))

    rej_rate = float(np.mean(np.array(pvals) < alpha))
    mean_loc_ent = float(np.mean(local_entropies))
    ent_ratio = mean_loc_ent / global_entropy if global_entropy > 1e-12 else 0.0
    return {
        "k_neighbors": int(k_eff),
        "alpha": float(alpha),
        "rejection_rate": round(rej_rate, 6),
        "median_p_value": round_p(float(np.median(pvals)), 6),
        "entropy_ratio": round(ent_ratio, 6),
    }


def _evaluate_clr_state(
    clr_df: pd.DataFrame,
    batch_labels: np.ndarray,
    target_labels: np.ndarray | None,
    *,
    k_neighbors: int,
    permutations: int,
    rng: np.random.Generator,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute PCA, global PERMANOVA, silhouette, kBET, and per-taxon eta2 on CLR matrix."""
    # clr_df is (taxa x samples)
    x_samples = clr_df.to_numpy(dtype=float).T  # (samples x taxa)
    n_samples, n_taxa = x_samples.shape
    dist_mat = spatial.distance.squareform(spatial.distance.pdist(x_samples, metric="euclidean"))

    # PCA via SVD on centered sample matrix
    x_centered = x_samples - x_samples.mean(axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(x_centered, full_matrices=False)
    tot_var = float(np.sum(svals ** 2))
    # Compute scores for top min(5, n_samples-1, n_taxa) PCs
    n_pcs = min(5, n_samples - 1, n_taxa)
    u_mat, s_mat, _ = np.linalg.svd(x_centered, full_matrices=False)
    scores = u_mat[:, :n_pcs] * s_mat[:n_pcs]

    pc_breakdown: list[dict[str, Any]] = []
    for p_idx in range(n_pcs):
        var_pct = round(100.0 * float(s_mat[p_idx] ** 2) / tot_var, 4) if tot_var > 1e-30 else 0.0
        eb, fb, pb = _one_way_eta2(scores[:, p_idx], batch_labels)
        entry: dict[str, Any] = {
            "pc": f"PC{p_idx + 1}",
            "variance_explained_pct": var_pct,
            "eta2_batch": eb,
            "F_batch": None if (fb is not None and math.isinf(fb)) else fb,
            "p_batch": pb,
        }
        if target_labels is not None:
            et, ft, pt = _one_way_eta2(scores[:, p_idx], target_labels)
            entry["eta2_target"] = et
            entry["F_target"] = None if (ft is not None and math.isinf(ft)) else ft
            entry["p_target"] = pt
        pc_breakdown.append(entry)

    perm_batch = _aitchison_permanova(x_samples, batch_labels, permutations=permutations, rng=rng)
    sil_batch = _silhouette_from_dist(dist_mat, batch_labels)
    kbet = _kbet_local_mixing(dist_mat, batch_labels, k=k_neighbors)

    perm_target: dict[str, Any] | None = None
    perm_target_strat: dict[str, Any] | None = None
    sil_target: float | None = None
    if target_labels is not None:
        perm_target = _aitchison_permanova(x_samples, target_labels, permutations=permutations, rng=rng)
        perm_target_strat = _aitchison_permanova(
            x_samples, target_labels, permutations=permutations, rng=rng, strata=batch_labels
        )
        sil_target = _silhouette_from_dist(dist_mat, target_labels)

    # Per-taxon variance partitioning
    taxa = list(clr_df.index)
    p_batches: list[float | None] = []
    p_targets: list[float | None] = []
    taxa_rows: list[dict[str, Any]] = []
    for ti, tid in enumerate(taxa):
        vec = x_samples[:, ti]
        eb, fb, pb = _one_way_eta2(vec, batch_labels)
        p_batches.append(pb)
        row: dict[str, Any] = {
            "feature_id": tid,
            "eta2_batch": eb,
            "F_batch": None if (fb is not None and math.isinf(fb)) else fb,
            "p_batch": pb,
        }
        if target_labels is not None:
            et, ft, pt = _one_way_eta2(vec, target_labels)
            p_targets.append(pt)
            row["eta2_target"] = et
            row["F_target"] = None if (ft is not None and math.isinf(ft)) else ft
            row["p_target"] = pt
            row["batch_gt_target"] = bool(eb > et)
        taxa_rows.append(row)

    q_batches = _bh_fdr(p_batches)
    for i, qb in enumerate(q_batches):
        taxa_rows[i]["q_batch"] = qb
    if target_labels is not None:
        q_targets = _bh_fdr(p_targets)
        for i, qt in enumerate(q_targets):
            taxa_rows[i]["q_target"] = qt

    eb_vals = [float(r["eta2_batch"]) for r in taxa_rows]
    taxa_summary: dict[str, Any] = {
        "taxa_tested": len(taxa_rows),
        "eta2_batch_median": round(float(np.median(eb_vals)), 6) if eb_vals else None,
        "eta2_batch_max": round(float(np.max(eb_vals)), 6) if eb_vals else None,
        "taxa_q_batch_lt_0_05": sum(1 for r in taxa_rows if r.get("q_batch") is not None and float(r["q_batch"]) < 0.05),
    }
    if target_labels is not None:
        et_vals = [float(r["eta2_target"]) for r in taxa_rows]
        taxa_summary["eta2_target_median"] = round(float(np.median(et_vals)), 6) if et_vals else None
        taxa_summary["eta2_target_max"] = round(float(np.max(et_vals)), 6) if et_vals else None
        taxa_summary["taxa_q_target_lt_0_05"] = sum(
            1 for r in taxa_rows if r.get("q_target") is not None and float(r["q_target"]) < 0.05
        )
        taxa_summary["taxa_eta2_batch_gt_target"] = sum(1 for r in taxa_rows if r.get("batch_gt_target"))

    summary = {
        "permanova_batch": perm_batch,
        "permanova_target": perm_target,
        "permanova_target_stratified_by_batch": perm_target_strat,
        "silhouette_batch": sil_batch,
        "silhouette_target": sil_target,
        "kbet_local_mixing": kbet,
        "pc_variance_partition": pc_breakdown,
        "per_taxon_summary": taxa_summary,
    }
    return summary, taxa_rows


def _apply_clr_adjustment(
    clr_df: pd.DataFrame,
    batch_labels: np.ndarray,
    mode: str,
) -> pd.DataFrame:
    mat = clr_df.to_numpy(dtype=float).copy()  # (taxa x samples)
    grand_mean = mat.mean(axis=1, keepdims=True)
    grand_sd = mat.std(axis=1, ddof=0, keepdims=True)
    for b in np.unique(batch_labels):
        idx = np.where(batch_labels == b)[0]
        sub = mat[:, idx]
        b_mean = sub.mean(axis=1, keepdims=True)
        if mode == "clr_center":
            mat[:, idx] = sub - b_mean + grand_mean
        elif mode == "clr_zscore":
            b_sd = sub.std(axis=1, ddof=0, keepdims=True)
            scaled = np.where(b_sd > 1e-12, (sub - b_mean) / np.where(b_sd > 1e-12, b_sd, 1.0) * grand_sd, sub - b_mean)
            mat[:, idx] = scaled + grand_mean
    # Re-center each sample to preserve exact zero-sum CLR geometry
    mat = mat - mat.mean(axis=0, keepdims=True)
    return pd.DataFrame(mat, index=clr_df.index, columns=clr_df.columns)


def _cramers_v(a: np.ndarray, b: np.ndarray) -> tuple[float | None, float | None, list[str]]:
    ct = pd.crosstab(pd.Series(a, name="batch"), pd.Series(b, name="target"))
    single_class_batches = [
        str(bname) for bname, row in ct.iterrows() if int((row > 0).sum()) <= 1
    ]
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return None, None, single_class_batches
    chi2_stat, p_val, _, _ = stats.chi2_contingency(ct.to_numpy(), correction=False)
    n = float(ct.to_numpy().sum())
    denom = n * float(min(ct.shape[0] - 1, ct.shape[1] - 1))
    v = math.sqrt(max(0.0, float(chi2_stat)) / denom) if denom > 0 else 0.0
    return round(v, 6), round_p(float(p_val), 8), sorted(single_class_batches)


def run_batch_audit(
    ws: Workspace,
    table_path: Path,
    metadata_path: Path,
    *,
    batch_col: str,
    target_col: str | None = None,
    sample_col: str | None = None,
    min_prevalence: float = 0.1,
    pseudocount: float = 0.5,
    zero_method: str = "pseudocount",
    adjust: str = "none",
    k_neighbors: int | None = None,
    permutations: int = 199,
    seed: int = 42,
    samples_as_rows: bool = False,
    prefix: str = "batch_audit",
) -> dict[str, Any]:
    """Run batch-effect diagnostics and optional CLR batch adjustment audit."""
    prefix = safe_prefix(prefix, BatchAuditRefused)
    if adjust not in ADJUST_MODES:
        raise BatchAuditRefused(f"adjust inválido: {adjust}; aceitos: {', '.join(ADJUST_MODES)}")
    if zero_method not in ZERO_METHODS:
        raise BatchAuditRefused(f"zero_method inválido: {zero_method}; aceitos: {', '.join(ZERO_METHODS)}")
    if permutations < 0:
        raise BatchAuditRefused("permutations precisa ser >= 0")

    try:
        counts_df, qza_uuid = _load_counts_or_qza(table_path, samples_as_rows=samples_as_rows)
    except BioExportRefused as exc:
        raise BatchAuditRefused(str(exc)) from None

    try:
        meta_df, resolved_sample_col = _load_metadata(metadata_path, sample_col)
    except DecontamPyRefused as exc:
        raise BatchAuditRefused(str(exc)) from None

    if batch_col not in meta_df.columns:
        raise BatchAuditRefused(f"coluna de lote ausente nos metadados: {batch_col}")
    if target_col is not None and target_col not in meta_df.columns:
        raise BatchAuditRefused(f"coluna alvo ausente nos metadados: {target_col}")

    shared = [s for s in counts_df.columns if s in meta_df.index]
    if len(shared) < 4:
        raise BatchAuditRefused(f"amostras em comum insuficientes: {len(shared)} (mínimo 4)")

    sub_counts = counts_df[shared].copy()
    sub_meta = meta_df.loc[shared].copy()

    # Drop samples with missing batch label or zero total reads
    valid_s: list[str] = []
    dropped_s: list[str] = []
    for s in shared:
        bval = str(sub_meta.loc[s, batch_col]).strip()
        tval = str(sub_meta.loc[s, target_col]).strip() if target_col else "ok"
        if not bval or (target_col and not tval) or float(sub_counts[s].sum()) <= 0.0:
            dropped_s.append(s)
        else:
            valid_s.append(s)

    if len(valid_s) < 4:
        raise BatchAuditRefused(f"amostras válidas insuficientes após remover vazios/zero: {len(valid_s)}")

    aligned_counts = sub_counts[valid_s]
    batch_labels = np.array([str(sub_meta.loc[s, batch_col]).strip() for s in valid_s], dtype=object)
    target_labels = (
        np.array([str(sub_meta.loc[s, target_col]).strip() for s in valid_s], dtype=object)
        if target_col
        else None
    )

    uniq_batches = sorted(set(batch_labels.tolist()))
    if len(uniq_batches) < 2:
        raise BatchAuditRefused(f"coluna '{batch_col}' precisa de >= 2 lotes distintos; encontrados: {len(uniq_batches)}")
    if target_labels is not None and len(set(target_labels.tolist())) < 2:
        raise BatchAuditRefused(f"coluna '{target_col}' precisa de >= 2 grupos distintos")

    try:
        _, clr_before, clr_stats = compute_clr(
            aligned_counts,
            min_prevalence=min_prevalence,
            pseudocount=pseudocount,
            zero_method=zero_method,
        )
    except CompositionalRefused as exc:
        raise BatchAuditRefused(str(exc)) from None

    k_eff = int(k_neighbors) if k_neighbors is not None else min(10, max(3, len(valid_s) // 4))
    rng = np.random.default_rng(int(seed))

    before_summary, taxa_rows_before = _evaluate_clr_state(
        clr_before,
        batch_labels,
        target_labels,
        k_neighbors=k_eff,
        permutations=permutations,
        rng=rng,
    )

    confounding: dict[str, Any] | None = None
    if target_labels is not None:
        cv, cp, sc_batches = _cramers_v(batch_labels, target_labels)
        confounding = {
            "batch_col": batch_col,
            "target_col": target_col,
            "cramers_v": cv,
            "chi2_p_value": cp,
            "single_class_batches_count": len(sc_batches),
            "single_class_batches": sc_batches,
        }

    out_dir = ws.metrics_dir / "batch_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    clr_before_path = out_dir / f"{prefix}_clr_before.tsv"
    taxa_var_path = out_dir / f"{prefix}_taxa_variance.tsv"
    clr_before_sha = write_text_atomic(clr_before_path, clr_before.to_csv(sep="\t", index=True))
    taxa_var_sha = write_text_atomic(
        taxa_var_path, pd.DataFrame(taxa_rows_before).to_csv(sep="\t", index=False)
    )

    artifacts: dict[str, Any] = {
        "clr_before_tsv": {"path": str(clr_before_path), "sha256": clr_before_sha},
        "taxa_variance_tsv": {"path": str(taxa_var_path), "sha256": taxa_var_sha},
    }

    after_summary: dict[str, Any] | None = None
    before_vs_after: dict[str, Any] | None = None
    if adjust != "none":
        clr_after = _apply_clr_adjustment(clr_before, batch_labels, adjust)
        clr_after_path = out_dir / f"{prefix}_clr_adjusted.tsv"
        clr_after_sha = write_text_atomic(clr_after_path, clr_after.to_csv(sep="\t", index=True))
        artifacts["clr_adjusted_tsv"] = {"path": str(clr_after_path), "sha256": clr_after_sha}

        after_summary, _ = _evaluate_clr_state(
            clr_after,
            batch_labels,
            target_labels,
            k_neighbors=k_eff,
            permutations=permutations,
            rng=rng,
        )
        r2_b_before = before_summary["permanova_batch"].get("R2")
        r2_b_after = after_summary["permanova_batch"].get("R2")
        r2_t_before = (before_summary.get("permanova_target") or {}).get("R2")
        r2_t_after = (after_summary.get("permanova_target") or {}).get("R2")
        before_vs_after = {
            "adjust_mode": adjust,
            "r2_batch_before": r2_b_before,
            "r2_batch_after": r2_b_after,
            "r2_batch_delta": (
                round(float(r2_b_after) - float(r2_b_before), 6)
                if r2_b_before is not None and r2_b_after is not None
                else None
            ),
            "r2_target_before": r2_t_before,
            "r2_target_after": r2_t_after,
            "r2_target_delta": (
                round(float(r2_t_after) - float(r2_t_before), 6)
                if r2_t_before is not None and r2_t_after is not None
                else None
            ),
            "silhouette_batch_before": before_summary["silhouette_batch"],
            "silhouette_batch_after": after_summary["silhouette_batch"],
            "kbet_rejection_before": before_summary["kbet_local_mixing"]["rejection_rate"],
            "kbet_rejection_after": after_summary["kbet_local_mixing"]["rejection_rate"],
        }

    batch_sizes = {b: int(np.sum(batch_labels == b)) for b in uniq_batches}

    payload: dict[str, Any] = {
        "generated_at": utc_iso(),
        "prefix": prefix,
        "seed": int(seed),
        "permutations": int(permutations),
        "batch_col": batch_col,
        "target_col": target_col,
        "adjust_mode": adjust,
        "table": {"path": str(table_path), "sha256": sha256_file(table_path), "qza_uuid": qza_uuid},
        "metadata": {"path": str(metadata_path), "sha256": sha256_file(metadata_path), "sample_col": resolved_sample_col},
        "samples_analyzed": len(valid_s),
        "samples_dropped": dropped_s,
        "batches_count": len(uniq_batches),
        "batch_sizes": batch_sizes,
        "clr_stats": clr_stats,
        "confounding": confounding,
        "before": before_summary,
        "after": after_summary,
        "before_vs_after": before_vs_after,
        "top_batch_taxa": sorted(taxa_rows_before, key=lambda r: (-float(r["eta2_batch"]), r["feature_id"]))[:20],
        "artifacts": artifacts,
    }

    metrics_path = ws.metrics_dir / f"{prefix}.json"
    metrics_sha = write_json_atomic(metrics_path, payload)

    ws.ledger.append(
        "batch_audited",
        {
            "prefix": prefix,
            "seed": int(seed),
            "batch_col": batch_col,
            "target_col": target_col,
            "adjust_mode": adjust,
            "samples_analyzed": len(valid_s),
            "batches_count": len(uniq_batches),
            "r2_batch_before": before_summary["permanova_batch"].get("R2"),
            "r2_batch_after": after_summary["permanova_batch"].get("R2") if after_summary else None,
            "silhouette_batch_before": before_summary["silhouette_batch"],
            "kbet_rejection_before": before_summary["kbet_local_mixing"]["rejection_rate"],
            "table": payload["table"],
            "metadata": payload["metadata"],
            "artifacts": artifacts,
            "metrics": {"path": str(metrics_path), "sha256": metrics_sha},
        },
    )

    return {
        "metrics_path": str(metrics_path),
        "metrics_sha256": metrics_sha,
        **payload,
    }
