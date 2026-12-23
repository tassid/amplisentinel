"""Stratified Indicator Species Analysis (IndVal.g).

`amplisentinel indval` computes group-equalized Indicator Values
(Dufrêne & Legendre 1997; De Cáceres & Legendre 2009):
- Converts raw counts per sample to relative abundances.
- Filters features by researcher-declared `--min-prevalence` (`>=`).
- Computes specificity A, fidelity B, and `IndVal.g = sqrt(A * B)` for each
  feature across groups, identifying the group with maximum IndVal.
- Obtains permutation p-values by shuffling group labels globally or within
  `--strata-col` blocks with a fixed `--seed`, followed by BH FDR (`q_value`).

Numbers only; never claims a taxon is a biological marker or recommends cutoffs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .between import _is_missing_series
from .common import (
    read_metadata,
    refuse_duplicate_ids,
    round_p,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .compositional import CompositionalRefused, load_feature_table
from .permdisp import _bh_adjust
from .workspace import Workspace


class IndValRefused(Exception):
    """IndVal calculation could not start."""


def _indval_matrix(rel: np.ndarray, group_codes: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (indval, A, B) arrays of shape (n_groups, n_features) from (n_samples, n_features)."""
    n_features = rel.shape[1]
    means = np.zeros((n_groups, n_features), dtype=float)
    fids = np.zeros((n_groups, n_features), dtype=float)
    for g in range(n_groups):
        mask = group_codes == g
        sub = rel[mask]
        means[g] = sub.mean(axis=0)
        fids[g] = (sub > 0).mean(axis=0)
    mean_sum = means.sum(axis=0, keepdims=True)
    A = np.divide(means, mean_sum, out=np.zeros_like(means), where=mean_sum > 0)
    indval = np.sqrt(np.clip(A * fids, 0.0, 1.0))
    return indval, A, fids


def run_indval(
    ws: Workspace,
    *,
    table_path: Path,
    metadata_path: Path,
    group_col: str = "diagnosis",
    strata_col: str | None = None,
    min_prevalence: float = 0.05,
    permutations: int = 999,
    seed: int = 42,
    alpha: float = 0.05,
    samples_as_rows: bool = False,
) -> dict[str, Any]:
    """Run stratified group-equalized IndVal analysis and record to ledger."""
    if not metadata_path.exists():
        raise IndValRefused(f"arquivo de metadados não encontrado: {metadata_path}")
    if not (0.0 <= min_prevalence <= 1.0):
        raise IndValRefused("min_prevalence precisa estar entre 0.0 e 1.0")
    if permutations < 1:
        raise IndValRefused("permutations precisa ser >= 1")
    if not (0.0 < alpha < 1.0):
        raise IndValRefused("alpha precisa estar entre 0 e 1")

    try:
        counts_df = load_feature_table(table_path, samples_as_rows=samples_as_rows)
    except CompositionalRefused as exc:
        raise IndValRefused(str(exc)) from None

    meta_df = read_metadata(metadata_path, IndValRefused)
    if meta_df.empty:
        raise IndValRefused("metadados vazios")
    id_col = next((c for c in ("sample", "ID", "sample_id", "sample-id") if c in meta_df.columns), meta_df.columns[0])
    meta_df[id_col] = meta_df[id_col].astype(str)
    refuse_duplicate_ids(meta_df[id_col], IndValRefused)
    meta_df = meta_df.set_index(id_col)

    req_cols = [group_col] + ([strata_col] if strata_col else [])
    for col in req_cols:
        if col not in meta_df.columns:
            raise IndValRefused(f"coluna '{col}' ausente em {metadata_path}")

    common = [s for s in counts_df.columns if s in meta_df.index]
    if len(common) < 3:
        raise IndValRefused("menos de 3 amostras em comum entre tabela e metadados")

    aligned = meta_df.loc[common, req_cols].copy()
    bad = np.zeros(len(common), dtype=bool)
    for col in req_cols:
        bad |= _is_missing_series(aligned[col])
    dropped = [s for s, b in zip(common, bad) if b]
    kept = [s for s, b in zip(common, bad) if not b]
    if len(kept) < 3:
        raise IndValRefused("menos de 3 amostras válidas após remover valores ausentes")

    sub_meta = aligned.loc[kept]
    groups_str = sub_meta[group_col].astype(str).to_numpy()
    unique_groups = sorted(set(groups_str.tolist()))
    if len(unique_groups) < 2:
        raise IndValRefused(f"coluna '{group_col}' precisa de pelo menos 2 grupos distintos")

    sub_counts = counts_df[kept]
    col_totals = sub_counts.sum(axis=0).to_numpy(dtype=float)
    if np.any(col_totals <= 0):
        raise IndValRefused("amostra com soma zero de contagens impede normalização relativa")

    rel_df = sub_counts.div(col_totals, axis=1)
    prev = (rel_df.to_numpy(dtype=float) > 0).mean(axis=1)
    keep_feat = prev >= min_prevalence
    if int(np.sum(keep_feat)) < 1:
        raise IndValRefused("nenhum táxon passou no filtro de prevalência")

    rel_filt = rel_df.loc[keep_feat]
    feat_ids = list(rel_filt.index)
    rel_mat = rel_filt.to_numpy(dtype=float).T  # samples x features

    g_to_code = {g: i for i, g in enumerate(unique_groups)}
    codes = np.array([g_to_code[g] for g in groups_str], dtype=int)
    n_groups = len(unique_groups)

    iv_obs, A_obs, B_obs = _indval_matrix(rel_mat, codes, n_groups)
    best_g = np.argmax(iv_obs, axis=0)
    max_iv = iv_obs[best_g, np.arange(len(feat_ids))]
    best_A = A_obs[best_g, np.arange(len(feat_ids))]
    best_B = B_obs[best_g, np.arange(len(feat_ids))]

    if strata_col is not None:
        strata_vals = sub_meta[strata_col].astype(str).to_numpy()
        blocks = [np.where(strata_vals == s)[0] for s in dict.fromkeys(strata_vals.tolist())]
    else:
        blocks = [np.arange(len(kept))]

    rng = np.random.default_rng(seed)
    ge = np.zeros(len(feat_ids), dtype=int)
    for _ in range(permutations):
        perm_codes = codes.copy()
        for b in blocks:
            if len(b) > 1:
                perm_codes[b] = rng.permutation(codes[b])
        iv_p, _, _ = _indval_matrix(rel_mat, perm_codes, n_groups)
        max_p = iv_p.max(axis=0)
        ge += (max_p >= max_iv - 1e-12).astype(int)

    pvals = [float((int(c) + 1) / (permutations + 1)) for c in ge]
    qvals = _bh_adjust(pvals)

    rows: list[dict[str, Any]] = []
    for i, fid in enumerate(feat_ids):
        rows.append(
            {
                "feature_id": fid,
                "best_group": unique_groups[int(best_g[i])],
                "indval": round(float(max_iv[i]), 6),
                "specificity_A": round(float(best_A[i]), 6),
                "fidelity_B": round(float(best_B[i]), 6),
                "p_value": round_p(pvals[i], 6),
                "q_value": round_p(qvals[i], 6),
                "below_alpha": qvals[i] <= alpha,
            }
        )
    out_df = pd.DataFrame(rows).sort_values(by=["q_value", "indval"], ascending=[True, False])

    tsv_path = ws.metrics_dir / "indval.tsv"
    tsv_sha = write_text_atomic(tsv_path, out_df.to_csv(sep="\t", index=False))

    below_by_group = {
        g: int(((out_df["best_group"] == g) & out_df["below_alpha"]).sum())
        for g in unique_groups
    }
    sources = {
        "table": {"path": str(table_path), "sha256": sha256_file(table_path)},
        "metadata": {"path": str(metadata_path), "sha256": sha256_file(metadata_path)},
    }
    out_path = ws.metrics_dir / "indval.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "group_col": group_col,
        "strata_col": strata_col,
        "min_prevalence": float(min_prevalence),
        "permutations": int(permutations),
        "seed": int(seed),
        "alpha": float(alpha),
        "samples_used": len(kept),
        "dropped_samples": dropped,
        "taxa_before_filter": int(sub_counts.shape[0]),
        "taxa_tested": len(feat_ids),
        "features_below_alpha": int(out_df["below_alpha"].sum()),
        "features_below_alpha_by_group": below_by_group,
        "sources": sources,
        "results_table": {"path": str(tsv_path), "sha256": tsv_sha},
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "indval_recorded",
        {
            "run": "indval",
            "group_col": group_col,
            "strata_col": strata_col,
            "min_prevalence": float(min_prevalence),
            "permutations": int(permutations),
            "seed": int(seed),
            "alpha": float(alpha),
            "taxa_tested": len(feat_ids),
            "features_below_alpha": payload["features_below_alpha"],
            "features_below_alpha_by_group": below_by_group,
            "sources": sources,
            "results_table": payload["results_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        **payload,
    }
