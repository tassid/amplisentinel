"""Multivariate homogeneity of group dispersions (PERMDISP).

Implements Anderson (2006) / vegan::betadisper + permutest in Python:
- Decomposes the Gower-centered distance matrix into positive and negative
  principal coordinate axes (subtracting negative axes from squared distances).
- Supports both spatial median (`center="median"`, Weiszfeld algorithm) and
  group centroid (`center="centroid"`), plus small-sample `bias_adjust`.
- Computes an ANOVA F statistic over distances to group center and obtains a
  permutation p-value by permuting residuals globally or within `strata_col`.
- Optionally runs pairwise permutation tests with Benjamini-Hochberg FDR.

Numbers only, no interpretive text.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .between import BetweenRefused, _is_missing_series, _load_distance_matrix
from .common import (
    read_metadata,
    refuse_duplicate_ids,
    round_p,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .workspace import Workspace


class PermdispRefused(Exception):
    """PERMDISP calculation could not start."""


def _spatial_median(X: np.ndarray, *, tol: float = 1e-9, max_iter: int = 1000) -> np.ndarray:
    """Geometric (L1) median: Weiszfeld steps with the rule of Vardi and Zhang (2000).

    A sample is the median when the pull of the others is not larger than its own weight. The steps come close
    to such a sample very slowly, so the nearest one is tested now and then.
    """
    if X.shape[1] == 0:
        return np.zeros((0,), dtype=float)
    if X.shape[0] <= 2:
        return X.mean(axis=0)

    def step_from(y: np.ndarray) -> tuple[np.ndarray, bool]:
        dists = np.linalg.norm(X - y, axis=1)
        here = dists <= 1e-12 * size
        inv_d = 1.0 / dists[~here]
        target = (X[~here] * inv_d[:, None]).sum(axis=0) / inv_d.sum()
        if not here.any():
            return target, False
        pull = float(np.linalg.norm(target - y) * inv_d.sum())
        weight = float(here.sum())
        if pull <= weight:
            return y, True
        return (1.0 - weight / pull) * target + weight / pull * y, False

    y = np.median(X, axis=0)
    size = float(np.linalg.norm(X - y, axis=1).max())
    if size <= 0.0:
        return y
    for i in range(max_iter):
        y_next, done = step_from(y)
        if done or float(np.linalg.norm(y_next - y)) <= tol * size:
            return y_next
        y = y_next
        if i % 25 == 24:
            nearest = X[int(np.argmin(np.linalg.norm(X - y, axis=1)))]
            if step_from(nearest)[1]:
                return nearest.copy()
    return y


def _anova_f(values: np.ndarray, group_codes: np.ndarray, n_groups: int) -> float:
    """One-way ANOVA F statistic for vector `values` across `group_codes`."""
    n = len(values)
    df1 = n_groups - 1
    df2 = n - n_groups
    if df1 <= 0 or df2 <= 0:
        return 0.0
    grand_mean = float(values.mean())
    ss_between = 0.0
    ss_within = 0.0
    for g in range(n_groups):
        vals = values[group_codes == g]
        if vals.size == 0:
            continue
        m = float(vals.mean())
        ss_between += vals.size * (m - grand_mean) ** 2
        ss_within += float(np.sum((vals - m) ** 2))
    if ss_within <= max(1e-15, 1e-12 * ss_between):
        return float("inf") if ss_between > 1e-15 else 0.0
    return float((ss_between / df1) / (ss_within / df2))


def _bh_adjust(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjustment preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    ranked = np.asarray(p_values, dtype=float)[order]
    adj = np.empty(m, dtype=float)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        val = ranked[i] * m / (i + 1)
        running_min = min(running_min, val)
        adj[i] = min(1.0, running_min)
    out = np.empty(m, dtype=float)
    out[order] = adj
    return [float(x) for x in out]


def _permutation_f_test(
    distances: np.ndarray,
    group_codes: np.ndarray,
    n_groups: int,
    blocks: list[np.ndarray],
    permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float | None]:
    """Residual permutation F-test (vegan::permutest.betadisper).

    When all distances within each group are equal (always so with two samples per group) F is a division by
    zero and there are no residuals to permute: the p-value is None.
    """
    f_obs = _anova_f(distances, group_codes, n_groups)
    if not np.isfinite(f_obs):
        return f_obs, None
    means = np.zeros(n_groups, dtype=float)
    for g in range(n_groups):
        mask = group_codes == g
        means[g] = float(distances[mask].mean()) if np.any(mask) else 0.0
    residuals = distances - means[group_codes]

    n = len(distances)
    ge = 0
    for _ in range(permutations):
        perm = np.arange(n)
        for b in blocks:
            if len(b) > 1:
                perm[b] = rng.permutation(b)
        f_perm = _anova_f(residuals[perm], group_codes, n_groups)
        if f_perm >= f_obs - 1e-12:
            ge += 1
    p_val = float((ge + 1) / (permutations + 1))
    return f_obs, p_val


def compute_permdisp(
    dist_matrix: np.ndarray,
    sample_ids: list[str],
    meta: pd.DataFrame,
    group_col: str,
    *,
    strata_col: str | None = None,
    center: str = "median",
    bias_adjust: bool = False,
    pairwise: bool = False,
    permutations: int = 999,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute multivariate dispersion homogeneity (PERMDISP) on a distance matrix."""
    if center not in ("median", "centroid"):
        raise PermdispRefused("center precisa ser 'median' ou 'centroid'")
    if permutations < 1:
        raise PermdispRefused("permutations precisa ser >= 1")

    D_full = np.asarray(dist_matrix, dtype=float)
    if D_full.ndim != 2 or D_full.shape[0] != D_full.shape[1] or D_full.shape[0] != len(sample_ids):
        raise PermdispRefused("matriz de distância incompatível com a lista de amostras")

    required_cols = [group_col] + ([strata_col] if strata_col else [])
    for col in required_cols:
        if col not in meta.columns:
            raise PermdispRefused(f"coluna '{col}' ausente nos metadados")

    aligned = meta.loc[sample_ids]
    bad_mask = np.zeros(len(sample_ids), dtype=bool)
    for col in required_cols:
        bad_mask |= _is_missing_series(aligned[col])

    dropped = [sid for sid, is_bad in zip(sample_ids, bad_mask) if is_bad]
    keep_idx = np.where(~bad_mask)[0]
    if len(keep_idx) < 3:
        raise PermdispRefused(
            f"menos de 3 amostras válidas após remover valores ausentes ({len(dropped)} descartadas)"
        )

    sub_ids = [sample_ids[i] for i in keep_idx]
    sub_meta = aligned.iloc[keep_idx]
    groups_str = sub_meta[group_col].astype(str).to_numpy()
    unique_groups = sorted(set(groups_str.tolist()))
    if len(unique_groups) < 2:
        raise PermdispRefused(f"coluna '{group_col}' precisa de pelo menos 2 grupos distintos")

    n = len(keep_idx)
    if n <= len(unique_groups):
        raise PermdispRefused("número de amostras precisa ser maior que o número de grupos")

    D = D_full[np.ix_(keep_idx, keep_idx)]
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)

    J = np.eye(n, dtype=float) - (1.0 / n)
    G = J @ (-0.5 * (D ** 2)) @ J
    eigvals, eigvecs = np.linalg.eigh(G)
    max_abs = float(np.max(np.abs(eigvals))) if eigvals.size else 0.0
    if max_abs <= 1e-15:
        pos_X = np.zeros((n, 0), dtype=float)
        neg_X = np.zeros((n, 0), dtype=float)
        pos_axes = 0
        neg_axes = 0
    else:
        keep_axes = np.abs(eigvals) > 1e-8 * max_abs
        w = eigvals[keep_axes]
        V = eigvecs[:, keep_axes]
        pos_mask = w > 0
        neg_mask = w < 0
        pos_X = V[:, pos_mask] * np.sqrt(w[pos_mask])
        neg_X = V[:, neg_mask] * np.sqrt(np.abs(w[neg_mask]))
        pos_axes = int(np.sum(pos_mask))
        neg_axes = int(np.sum(neg_mask))

    group_to_code = {g: idx for idx, g in enumerate(unique_groups)}
    group_codes = np.array([group_to_code[g] for g in groups_str], dtype=int)

    z = np.zeros(n, dtype=float)
    for g_idx in range(len(unique_groups)):
        mask = group_codes == g_idx
        sub_pos = pos_X[mask]
        sub_neg = neg_X[mask]
        if center == "median":
            c_pos = _spatial_median(sub_pos)
            c_neg = _spatial_median(sub_neg)
        else:
            c_pos = sub_pos.mean(axis=0) if sub_pos.shape[1] > 0 else np.zeros((0,), dtype=float)
            c_neg = sub_neg.mean(axis=0) if sub_neg.shape[1] > 0 else np.zeros((0,), dtype=float)
        sq_pos = np.sum((sub_pos - c_pos) ** 2, axis=1) if sub_pos.shape[1] > 0 else np.zeros(sub_pos.shape[0])
        sq_neg = np.sum((sub_neg - c_neg) ** 2, axis=1) if sub_neg.shape[1] > 0 else np.zeros(sub_neg.shape[0])
        d = np.sqrt(np.clip(sq_pos - sq_neg, 0.0, None))
        ng = int(np.sum(mask))
        if bias_adjust and ng > 1:
            d = d * np.sqrt(ng / (ng - 1))
        z[mask] = d

    if strata_col is not None:
        strata_vals = sub_meta[strata_col].astype(str).to_numpy()
        unique_strata = list(dict.fromkeys(strata_vals.tolist()))
        blocks = [np.where(strata_vals == s)[0] for s in unique_strata]
        strata_counts = {s: len(b) for s, b in zip(unique_strata, blocks)}
    else:
        strata_vals = None
        blocks = [np.arange(n)]
        strata_counts = {}

    rng = np.random.default_rng(seed)
    f_obs, p_val = _permutation_f_test(z, group_codes, len(unique_groups), blocks, permutations, rng)

    group_stats: dict[str, dict[str, Any]] = {}
    for g_idx, g_name in enumerate(unique_groups):
        vals = z[group_codes == g_idx]
        q25, q75 = np.percentile(vals, [25, 75])
        group_stats[g_name] = {
            "n": int(vals.size),
            "mean_distance": round(float(np.mean(vals)), 6),
            "median_distance": round(float(np.median(vals)), 6),
            "sd_distance": round(float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0, 6),
            "iqr_distance": round(float(q75 - q25), 6),
        }

    pairwise_rows: list[dict[str, Any]] = []
    if pairwise:
        raw_p: list[float | None] = []
        for g1, g2 in combinations(unique_groups, 2):
            pair_mask = (groups_str == g1) | (groups_str == g2)
            pair_z = z[pair_mask]
            pair_codes = (groups_str[pair_mask] == g2).astype(int)
            if len(pair_z) <= 2 or np.sum(pair_codes == 0) < 1 or np.sum(pair_codes == 1) < 1:
                continue
            if strata_vals is not None:
                p_strata = strata_vals[pair_mask]
                p_blocks = [np.where(p_strata == s)[0] for s in dict.fromkeys(p_strata.tolist())]
            else:
                p_blocks = [np.arange(len(pair_z))]
            pf, pp = _permutation_f_test(pair_z, pair_codes, 2, p_blocks, permutations, rng)
            raw_p.append(pp)
            pairwise_rows.append(
                {
                    "group_a": g1,
                    "group_b": g2,
                    "n_a": int(np.sum(pair_codes == 0)),
                    "n_b": int(np.sum(pair_codes == 1)),
                    "diff_mean_distance": round(
                        group_stats[g1]["mean_distance"] - group_stats[g2]["mean_distance"], 6
                    ),
                    "F_statistic": round(float(pf), 6) if np.isfinite(pf) else None,
                    "p_value": round_p(pp, 6) if pp is not None else None,
                }
            )
        if pairwise_rows:
            adj = iter(_bh_adjust([p for p in raw_p if p is not None]))
            for row, p in zip(pairwise_rows, raw_p):
                row["p_adj_bh"] = round_p(next(adj), 6) if p is not None else None

    sample_rows = [
        {
            "sample": sub_ids[i],
            "group": str(groups_str[i]),
            "strata": str(strata_vals[i]) if strata_vals is not None else "",
            "distance_to_center": round(float(z[i]), 6),
        }
        for i in range(n)
    ]

    return {
        "group_col": group_col,
        "strata_col": strata_col,
        "strata_counts": strata_counts,
        "center": center,
        "bias_adjust": bool(bias_adjust),
        "positive_axes": pos_axes,
        "negative_axes": neg_axes,
        "sample_size": n,
        "groups_count": len(unique_groups),
        "dropped_count": len(dropped),
        "dropped_samples": dropped,
        "permutations": permutations,
        "seed": seed,
        "df_between": len(unique_groups) - 1,
        "df_within": n - len(unique_groups),
        "F_statistic": round(float(f_obs), 6) if np.isfinite(f_obs) else None,
        "p_value": round_p(p_val, 6) if p_val is not None else None,
        "groups": group_stats,
        "pairwise": pairwise_rows,
        "sample_distances": sample_rows,
    }


def run_permdisp(
    ws: Workspace,
    *,
    metadata_path: Path,
    matrix_path: Path | None = None,
    table_path: Path | None = None,
    group_col: str = "diagnosis",
    strata_col: str | None = None,
    center: str = "median",
    bias_adjust: bool = False,
    pairwise: bool = False,
    permutations: int = 999,
    seed: int = 42,
    metric: str = "braycurtis",
) -> dict[str, Any]:
    """Run PERMDISP on a workspace, save atomic outputs, and append ledger event."""
    if not metadata_path.exists():
        raise PermdispRefused(f"arquivo de metadados não encontrado: {metadata_path}")
    if matrix_path is not None and not matrix_path.exists():
        raise PermdispRefused(f"matriz de distância não encontrada: {matrix_path}")
    if table_path is not None and not table_path.exists():
        raise PermdispRefused(f"tabela de abundância não encontrada: {table_path}")

    meta_df = read_metadata(metadata_path, PermdispRefused)
    if meta_df.empty:
        raise PermdispRefused("metadados vazios")
    id_col = next((c for c in ("sample", "ID", "sample_id") if c in meta_df.columns), meta_df.columns[0])
    meta_df[id_col] = meta_df[id_col].astype(str)
    refuse_duplicate_ids(meta_df[id_col], PermdispRefused)
    meta_df = meta_df.set_index(id_col)

    try:
        dm, input_src_path = _load_distance_matrix(
            matrix_path=matrix_path,
            table_path=table_path,
            sample_ids=list(meta_df.index),
            metric=metric,
        )
    except BetweenRefused as exc:
        raise PermdispRefused(str(exc)) from None

    res = compute_permdisp(
        dm.data,
        list(dm.ids),
        meta_df,
        group_col=group_col,
        strata_col=strata_col,
        center=center,
        bias_adjust=bias_adjust,
        pairwise=pairwise,
        permutations=permutations,
        seed=seed,
    )

    sample_distances = res.pop("sample_distances")
    tsv_lines = ["sample\tgroup\tstrata\tdistance_to_center"]
    for r in sample_distances:
        tsv_lines.append(f"{r['sample']}\t{r['group']}\t{r['strata']}\t{r['distance_to_center']}")
    dist_tsv_path = ws.metrics_dir / "permdisp_distances.tsv"
    dist_tsv_sha = write_text_atomic(dist_tsv_path, "\n".join(tsv_lines) + "\n")

    sources = {
        "input": {"path": str(input_src_path), "sha256": sha256_file(input_src_path)},
        "metadata": {"path": str(metadata_path), "sha256": sha256_file(metadata_path)},
    }
    out_path = ws.metrics_dir / "permdisp.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "metric": metric if matrix_path is None else "precomputed",
        "sources": sources,
        "distances_table": {"path": str(dist_tsv_path), "sha256": dist_tsv_sha},
        **res,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "permdisp_metrics",
        {
            "run": "permdisp",
            "group_col": group_col,
            "strata_col": strata_col,
            "center": center,
            "bias_adjust": bool(bias_adjust),
            "metric": payload["metric"],
            "seed": seed,
            "permutations": permutations,
            "F_statistic": res["F_statistic"],
            "p_value": res["p_value"],
            "groups": res["groups"],
            "pairwise_count": len(res["pairwise"]),
            "sources": sources,
            "distances_table": payload["distances_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        "distances_table": payload["distances_table"],
        **res,
    }
