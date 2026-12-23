"""Stage 8 + Bioinformatics upgrade: global and stratified sequential PERMANOVA.

`amplisentinel between` runs:
1. Global single-factor PERMANOVA for `study` and `diagnosis`
   (deterministic Anderson 2001 implementation matching scikit-bio).
2. Sequential Type I PERMANOVA (`by="terms"`, matching vegan::adonis2) with
   optional strata-restricted permutations (`--strata-col`, default `study`)
   and optional square-root distance transformation (`--sqrt-dist`) for
   non-Euclidean dissimilarity sensitivity checks.

Missing values in model terms or strata are dropped explicitly (never imputed)
and every dropped sample is recorded. Numbers only, no interpretive text.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import (
    load_distance_matrix,
    read_metadata,
    refuse_duplicate_ids,
    round_p,
    sha256_file,
    utc_iso,
    write_json_atomic,
)
from .workspace import Workspace

_MISSING_TOKENS = {"", "na", "n/a", "nan", "none", "null"}


class BetweenRefused(Exception):
    """Between-project calculation could not start."""


def _permanova_r2(pseudo_f: float, sample_size: int, groups: int) -> float:
    df1 = groups - 1
    df2 = sample_size - groups
    if df1 <= 0 or df2 <= 0:
        return 0.0
    num = df1 * pseudo_f
    den = num + df2
    return float(num / den) if den > 0 else 0.0


def _single_factor_permanova(
    dist_matrix: np.ndarray,
    grouping: np.ndarray,
    *,
    permutations: int,
    seed: int,
) -> tuple[float, float, int, int]:
    """Deterministic single-factor PERMANOVA (Anderson 2001).

    Matches scikit-bio's pseudo-F and RNG permutation stream while avoiding
    OpenMP reduction jitter on exact partition ties.
    """
    d2 = np.asarray(dist_matrix, dtype=np.float64) ** 2
    n = int(d2.shape[0])
    _, grp = np.unique(grouping, return_inverse=True)
    n_groups = int(grp.max()) + 1
    if n_groups < 2 or n_groups >= n:
        raise BetweenRefused("agrupamento precisa de entre 2 e n-1 grupos distintos")

    group_sizes = np.bincount(grp)
    inv_sizes = 1.0 / group_sizes.astype(np.float64)
    s_total = float(d2.sum(dtype=np.float64)) / (2.0 * n)
    df_ratio = (n - n_groups) / (n_groups - 1)
    rows = np.arange(n)

    def _pseudo_f(labels: np.ndarray) -> float:
        ind = np.zeros((n, n_groups), dtype=np.float64)
        ind[rows, labels] = 1.0
        s_w = 0.5 * float(np.sum((d2 @ ind) * ind * inv_sizes))
        if s_w <= 0.0:
            return float("inf") if s_total > 0.0 else 0.0
        return float(((s_total - s_w) / s_w) * df_ratio)

    f_obs = _pseudo_f(grp)
    rng = np.random.default_rng(seed)
    ge_count = 0
    for _ in range(permutations):
        perm_grp = rng.permutation(grp)
        if _pseudo_f(perm_grp) >= f_obs - 1e-12:
            ge_count += 1
    p_val = float((ge_count + 1) / (permutations + 1))
    return f_obs, p_val, n, n_groups


def _is_missing_series(series: pd.Series) -> np.ndarray:
    mask = series.isna().to_numpy(dtype=bool)
    if not pd.api.types.is_numeric_dtype(series.dtype):
        as_str = series.fillna("").astype(str).str.strip().str.lower()
        mask = mask | as_str.isin(_MISSING_TOKENS).to_numpy(dtype=bool)
    return mask


def _orthonormal_projection(X: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, int]:
    """Return hat matrix H = Q Q^T and numerical rank of design matrix X."""
    u, s, _ = np.linalg.svd(X, full_matrices=False)
    if s.size == 0 or s[0] <= 0:
        return np.zeros((X.shape[0], X.shape[0]), dtype=float), 0
    rank = int(np.sum(s > tol * s[0]))
    q = u[:, :rank]
    return q @ q.T, rank


def _encode_term(series: pd.Series) -> np.ndarray:
    """Encode a metadata column as numeric or full dummy indicators."""
    if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
        return series.to_numpy(dtype=float).reshape(-1, 1)
    # Try numeric coercion only if every value parses cleanly as float.
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all() and not pd.api.types.is_bool_dtype(series.dtype):
        return numeric.to_numpy(dtype=float).reshape(-1, 1)
    dummies = pd.get_dummies(series.astype(str), drop_first=False, dtype=float)
    return dummies.to_numpy(dtype=float)


def _build_sequential_hats(meta: pd.DataFrame, terms: list[str]) -> tuple[list[np.ndarray], list[int], int]:
    """Build cumulative hat matrices H_k and incremental degrees of freedom df_k."""
    n = len(meta)
    blocks: list[np.ndarray] = [np.ones((n, 1), dtype=float)]
    _, prev_rank = _orthonormal_projection(blocks[0])
    hats: list[np.ndarray] = []
    dfs: list[int] = []
    for term in terms:
        blocks.append(_encode_term(meta[term]))
        X = np.hstack(blocks)
        H, rank = _orthonormal_projection(X)
        hats.append(H)
        dfs.append(rank - prev_rank)
        prev_rank = rank
    return hats, dfs, prev_rank


def sequential_permanova(
    dist_matrix: np.ndarray,
    sample_ids: list[str],
    meta: pd.DataFrame,
    terms: list[str],
    *,
    strata_col: str | None = None,
    permutations: int = 999,
    seed: int = 42,
    sqrt_dist: bool = False,
) -> dict[str, Any]:
    """Sequential Type I PERMANOVA with optional strata-restricted permutations.

    Follows Anderson (2001) / vegan::adonis2(by="terms", strata=...).
    Samples with missing values in any model term or strata are dropped
    explicitly (no imputation) and reported in `dropped_samples`.
    """
    if permutations < 1:
        raise BetweenRefused("permutations precisa ser >= 1")
    if not terms:
        raise BetweenRefused("informe pelo menos um termo para PERMANOVA sequencial")

    D_full = np.asarray(dist_matrix, dtype=float)
    if D_full.ndim != 2 or D_full.shape[0] != D_full.shape[1] or D_full.shape[0] != len(sample_ids):
        raise BetweenRefused("matriz de distância incompatível com a lista de amostras")

    required_cols = list(dict.fromkeys([*terms, *([strata_col] if strata_col else [])]))
    for col in required_cols:
        if col not in meta.columns:
            raise BetweenRefused(f"coluna '{col}' ausente nos metadados")

    aligned = meta.loc[sample_ids]
    bad_mask = np.zeros(len(sample_ids), dtype=bool)
    for col in required_cols:
        bad_mask |= _is_missing_series(aligned[col])

    dropped = [sid for sid, is_bad in zip(sample_ids, bad_mask) if is_bad]
    keep_idx = np.where(~bad_mask)[0]
    if len(keep_idx) < 3:
        raise BetweenRefused(
            f"menos de 3 amostras válidas após remover valores ausentes ({len(dropped)} descartadas)"
        )

    D = D_full[np.ix_(keep_idx, keep_idx)]
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    if sqrt_dist:
        if np.any(D < -1e-12):
            raise BetweenRefused("distâncias negativas impedem --sqrt-dist")
        A = -0.5 * np.clip(D, 0.0, None)
    else:
        A = -0.5 * (D ** 2)

    n = len(keep_idx)
    J = np.eye(n, dtype=float) - (1.0 / n)
    G = J @ A @ J
    sst = float(np.trace(G))

    sub_meta = aligned.iloc[keep_idx]
    hats, dfs, total_rank = _build_sequential_hats(sub_meta, terms)
    df_res = n - total_rank
    if df_res <= 0:
        raise BetweenRefused(
            f"graus de liberdade residuais <= 0 (n={n}, posto do modelo={total_rank})"
        )

    def _compute_ss(Gm: np.ndarray) -> tuple[np.ndarray, float]:
        traces = [float(np.sum(H * Gm)) for H in hats]
        ss = np.empty(len(terms), dtype=float)
        prev = 0.0
        for i, tr in enumerate(traces):
            ss[i] = tr - prev
            prev = tr
        ss_res = sst - prev
        return ss, ss_res

    ss_obs, ss_res_obs = _compute_ss(G)
    ms_res_obs = ss_res_obs / df_res

    testable = [df > 0 and ms_res_obs > 1e-15 for df in dfs]
    f_obs = [
        float((ss_obs[i] / dfs[i]) / ms_res_obs) if testable[i] else None
        for i in range(len(terms))
    ]
    r2_obs = [
        float(ss_obs[i] / sst) if abs(sst) > 1e-15 else 0.0
        for i in range(len(terms))
    ]

    if strata_col is not None:
        strata_vals = sub_meta[strata_col].astype(str).to_numpy()
        unique_strata = list(dict.fromkeys(strata_vals.tolist()))
        blocks = [np.where(strata_vals == s)[0] for s in unique_strata]
        strata_counts = {s: len(b) for s, b in zip(unique_strata, blocks)}
    else:
        blocks = [np.arange(n)]
        strata_counts = {}

    rng = np.random.default_rng(seed)
    ge_counts = np.zeros(len(terms), dtype=int)
    if any(testable):
        for _ in range(permutations):
            perm = np.arange(n)
            for b in blocks:
                if len(b) > 1:
                    perm[b] = rng.permutation(b)
            Gp = G[np.ix_(perm, perm)]
            ss_p, ss_res_p = _compute_ss(Gp)
            ms_res_p = ss_res_p / df_res
            if ms_res_p <= 1e-15:
                continue
            for i in range(len(terms)):
                if testable[i]:
                    f_p = (ss_p[i] / dfs[i]) / ms_res_p
                    if f_p >= f_obs[i] - 1e-12:
                        ge_counts[i] += 1

    term_rows: list[dict[str, Any]] = []
    for i, term in enumerate(terms):
        if testable[i]:
            p_val = float((ge_counts[i] + 1) / (permutations + 1))
            term_rows.append(
                {
                    "term": term,
                    "df": int(dfs[i]),
                    "ss": round(float(ss_obs[i]), 6),
                    "R2": round(r2_obs[i], 6),
                    "pseudo_F": round(float(f_obs[i]), 6),
                    "p_value": round_p(p_val, 6),
                    "permutations": permutations,
                    "testable": True,
                }
            )
        else:
            reason = (
                "graus de liberdade = 0 (termo colinear com termos anteriores)"
                if dfs[i] == 0
                else "variância residual igual a zero"
            )
            term_rows.append(
                {
                    "term": term,
                    "df": int(dfs[i]),
                    "ss": round(float(ss_obs[i]), 6),
                    "R2": round(r2_obs[i], 6),
                    "pseudo_F": None,
                    "p_value": None,
                    "permutations": permutations,
                    "testable": False,
                    "reason": reason,
                }
            )

    res_r2 = float(ss_res_obs / sst) if abs(sst) > 1e-15 else 0.0
    return {
        "ss_type": "sequential_type_I",
        "terms_order": list(terms),
        "strata_col": strata_col,
        "strata_counts": strata_counts,
        "sqrt_dist": bool(sqrt_dist),
        "sample_size": n,
        "dropped_count": len(dropped),
        "dropped_samples": dropped,
        "total_ss": round(sst, 6),
        "residual": {
            "df": int(df_res),
            "ss": round(float(ss_res_obs), 6),
            "R2": round(res_r2, 6),
        },
        "terms": term_rows,
    }


def _load_distance_matrix(
    *,
    matrix_path: Path | None,
    table_path: Path | None,
    sample_ids: list[str],
    metric: str,
) -> tuple[Any, Path]:
    from skbio.diversity import beta_diversity
    from skbio.stats.distance import DistanceMatrix

    if matrix_path is not None:
        df = load_distance_matrix(matrix_path, BetweenRefused)
        common = [s for s in sample_ids if s in df.index]
        if len(common) < 3:
            raise BetweenRefused("matriz de distância tem menos de 3 amostras em comum com os metadados")
        sub = df.loc[common, common].to_numpy(dtype=float)
        return DistanceMatrix(sub, ids=common), matrix_path

    if table_path is None:
        raise BetweenRefused("informe --matrix ou --table")
    from .compositional import CompositionalRefused, load_feature_table

    try:
        # Same refusals as every other table reader (labels, non-numeric, NaN, inf, negatives).
        tdf = load_feature_table(Path(table_path))
    except CompositionalRefused as exc:
        raise BetweenRefused(str(exc)) from None

    # Support either samples-as-columns (ASV_ID x sample) or samples-as-rows.
    col_matches = [s for s in sample_ids if s in tdf.columns]
    row_matches = [s for s in sample_ids if s in tdf.index]
    if len(col_matches) >= len(row_matches):
        common = col_matches
        counts_df = tdf[common].T
    else:
        common = row_matches
        counts_df = tdf.loc[common]

    if len(common) < 3:
        raise BetweenRefused("tabela tem menos de 3 amostras em comum com os metadados")

    counts = counts_df.to_numpy(dtype=float)
    # Bray-Curtis, Jaccard and Dice are 0/0 between two zero-read samples.
    zero = [sid for sid, tot in zip(common, counts.sum(axis=1).tolist()) if tot <= 0]
    if zero and metric in ("braycurtis", "jaccard", "dice"):
        raise BetweenRefused(
            f"{metric} indefinido para amostras com total de leituras 0: {', '.join(zero[:10])} ({len(zero)} amostras)"
        )
    dm = beta_diversity(metric, counts, ids=common)
    return dm, table_path


def run_between(
    ws: Workspace,
    *,
    metadata_path: Path,
    matrix_path: Path | None = None,
    table_path: Path | None = None,
    study_col: str = "study",
    diagnosis_col: str = "diagnosis",
    strata_col: str | None = None,
    stratified: bool = True,
    sqrt_dist: bool = False,
    permutations: int = 999,
    seed: int = 42,
    metric: str = "braycurtis",
) -> dict[str, Any]:
    """Compute global and stratified sequential PERMANOVA with a fixed seed."""
    if not metadata_path.exists():
        raise BetweenRefused(f"arquivo de metadados não encontrado: {metadata_path}")
    if matrix_path is not None and not matrix_path.exists():
        raise BetweenRefused(f"matriz de distância não encontrada: {matrix_path}")
    if table_path is not None and not table_path.exists():
        raise BetweenRefused(f"tabela de abundância não encontrada: {table_path}")
    if permutations < 1:
        raise BetweenRefused("permutations precisa ser >= 1")

    meta_df = read_metadata(metadata_path, BetweenRefused)
    if meta_df.empty:
        raise BetweenRefused("metadados vazios")
    id_col = next((c for c in ("sample", "ID", "sample_id") if c in meta_df.columns), meta_df.columns[0])
    meta_df[id_col] = meta_df[id_col].astype(str)
    refuse_duplicate_ids(meta_df[id_col], BetweenRefused)
    meta_df = meta_df.set_index(id_col)

    effective_strata = strata_col if strata_col is not None else (study_col if stratified else None)
    check_cols = list(dict.fromkeys([study_col, diagnosis_col, *([effective_strata] if effective_strata else [])]))
    for col in check_cols:
        if col not in meta_df.columns:
            raise BetweenRefused(f"coluna '{col}' ausente em {metadata_path}")

    dm, input_src_path = _load_distance_matrix(
        matrix_path=matrix_path,
        table_path=table_path,
        sample_ids=list(meta_df.index),
        metric=metric,
    )
    aligned = meta_df.loc[list(dm.ids)]

    results: dict[str, dict[str, Any]] = {}
    for label, col in (("study", study_col), ("diagnosis", diagnosis_col)):
        has_value = ~_is_missing_series(aligned[col])
        grouping = aligned.loc[has_value, col].astype(str)
        n_groups = int(grouping.nunique())
        if n_groups < 2:
            raise BetweenRefused(f"coluna '{col}' precisa de pelo menos 2 grupos distintos")
        f_val, p_val, n_samples, n_groups = _single_factor_permanova(
            dm.data[np.ix_(has_value, has_value)],
            grouping.to_numpy(),
            permutations=permutations,
            seed=seed,
        )
        perms = int(permutations)
        r2 = _permanova_r2(f_val, n_samples, n_groups)
        results[label] = {
            "column": col,
            "groups": n_groups,
            "sample_size": n_samples,
            "dropped_samples": list(aligned.index[~has_value]),
            "permutations": perms,
            "pseudo_F": round(f_val, 6),
            "R2": round(r2, 6),
            "p_value": round_p(p_val, 6),
        }

    stratified_result: dict[str, Any] | None = None
    if stratified:
        terms = [study_col, diagnosis_col] if study_col != diagnosis_col else [study_col]
        stratified_result = sequential_permanova(
            dm.data,
            list(dm.ids),
            aligned,
            terms,
            strata_col=effective_strata,
            permutations=permutations,
            seed=seed,
            sqrt_dist=sqrt_dist,
        )

    out_path = ws.metrics_dir / "between.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "seed": seed,
        "permutations": permutations,
        "metric": metric if matrix_path is None else "precomputed",
        "sqrt_dist": bool(sqrt_dist),
        "sample_size": len(dm.ids),
        "sources": {
            "input": {"path": str(input_src_path), "sha256": sha256_file(input_src_path)},
            "metadata": {"path": str(metadata_path), "sha256": sha256_file(metadata_path)},
        },
        "results": results,
        "stratified": stratified_result,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "between_metrics",
        {
            "run": "between",
            "seed": seed,
            "permutations": permutations,
            "metric": payload["metric"],
            "sqrt_dist": bool(sqrt_dist),
            "sources": payload["sources"],
            "results": results,
            "stratified": stratified_result,
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        "seed": seed,
        "permutations": permutations,
        "results": results,
        "stratified": stratified_result,
    }
