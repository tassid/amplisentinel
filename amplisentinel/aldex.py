"""ALDEx2-style compositional differential abundance via Monte Carlo Dirichlet-CLR.

`amplisentinel aldex` models count uncertainty per sample using Monte Carlo
draws from a Dirichlet posterior `Dirichlet(counts + dirichlet_prior)`, transforms
each instance into base-2 log-ratios (`denom="all"` standard CLR or `denom="iqlr"`
inter-quartile log-ratio), and computes across all Monte Carlo instances:
- ALDEx2 dispersion and effect-size statistics (`rab_all`, `rab_win_ref`,
  `rab_win_target`, `diff_btw`, `diff_win`, `effect_size`, `overlap`).
- Two-sample Welch's t-test (`we_stat`, `we_ep`, `we_eBH`) and two-sided
  Wilcoxon rank-sum / Mann-Whitney U test (`wi_stat`, `wi_ep`, `wi_eBH`) with
  Benjamini-Hochberg FDR applied within each Monte Carlo instance and averaged
  across draws.
- Optional multi-group Kruskal-Wallis and one-way ANOVA F-test (`--kw`) across
  all groups when three or more groups are present (`kw_stat`, `kw_ep`, `kw_eBH`,
  `glm_stat`, `glm_ep`, `glm_eBH`).

Outputs standardized TSV (`feature_id`, `effect_size`, `se`, `statistic`,
`p_value`, `q_value`, `below_alpha`, `direction`, plus ALDEx2 columns) ready for
`amplisentinel da-consensus`, plus atomic JSON summary and ledger entry
`aldex_recorded`. Numbers only, no opinions.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import special, stats

from .between import _is_missing_series
from .common import (
    read_tsv,
    refuse_duplicate_ids,
    require_finite,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .compositional import (
    CompositionalRefused,
    _looks_like_proportions,
    load_feature_table,
)
from .workspace import Workspace

DENOM_METHODS = ("all", "iqlr")
PRIMARY_TESTS = ("welch", "wilcoxon")
_TINY = float(np.finfo(float).tiny)
_SQRT2_INV = float(1.0 / np.sqrt(2.0))


class AldexRefused(Exception):
    """ALDEx2-style differential abundance calculation could not start."""


def _direction(val: float) -> str:
    if val > 0.0:
        return "up"
    if val < 0.0:
        return "down"
    return "zero"


def _fast_median_axis1_inplace(arr: np.ndarray) -> np.ndarray:
    """Exact row-wise median via in-place partition (mutates ``arr``)."""
    n = arr.shape[1]
    mid = n // 2
    if n % 2 == 1:
        arr.partition(mid, axis=1)
        return arr[:, mid].copy()
    arr.partition((mid - 1, mid), axis=1)
    return 0.5 * (arr[:, mid - 1] + arr[:, mid])


def _fast_median_axis1(arr: np.ndarray) -> np.ndarray:
    """Exact row-wise median via np.partition (avoids NaN-check overhead on finite arrays)."""
    n = arr.shape[1]
    mid = n // 2
    if n % 2 == 1:
        part = np.partition(arr, mid, axis=1)
        return part[:, mid]
    part = np.partition(arr, (mid - 1, mid), axis=1)
    return 0.5 * (part[:, mid - 1] + part[:, mid])


def _bh_adjust_array(pvals: np.ndarray) -> np.ndarray:
    """Vectorized Benjamini-Hochberg FDR adjustment matching permdisp._bh_adjust."""
    m = pvals.shape[0]
    if m == 0:
        return np.empty(0, dtype=float)
    order = np.argsort(pvals, kind="mergesort")
    ranked = pvals[order]
    scaled = ranked * (float(m) / np.arange(1, m + 1, dtype=float))
    adj_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adj_sorted
    return out


def _random_derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministic permutation of range(n) with no fixed points (n >= 2)."""
    idx = np.arange(n, dtype=np.int64)
    for _ in range(24):
        perm = rng.permutation(n)
        if not np.any(perm == idx):
            return perm
    perm = rng.permutation(n)
    fixed = np.where(perm == idx)[0]
    for pos in fixed:
        swap_with = (int(pos) + 1) % n
        perm[pos], perm[swap_with] = perm[swap_with], perm[pos]
    return perm


def _welch_two_sided(
    x_tgt: np.ndarray,
    x_ref: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Welch two-sample t-test (target - reference) along axis=1."""
    n_t = x_tgt.shape[1]
    n_r = x_ref.shape[1]
    mean_t = x_tgt.mean(axis=1)
    mean_r = x_ref.mean(axis=1)
    var_t = x_tgt.var(axis=1, ddof=1)
    var_r = x_ref.var(axis=1, ddof=1)
    vt = var_t / float(n_t)
    vr = var_r / float(n_r)
    vsum = vt + vr

    se = np.sqrt(np.maximum(vsum, 0.0))
    t_stat = np.zeros(x_tgt.shape[0], dtype=float)
    p_val = np.ones(x_tgt.shape[0], dtype=float)

    valid = vsum > 1e-30
    if np.any(valid):
        t_v = (mean_t[valid] - mean_r[valid]) / se[valid]
        df_denom = (vt[valid] * vt[valid]) / float(n_t - 1) + (
            vr[valid] * vr[valid]
        ) / float(n_r - 1)
        df = np.where(df_denom > 0.0, (vsum[valid] * vsum[valid]) / df_denom, 1.0)
        p_v = 2.0 * stats.t.sf(np.abs(t_v), df)
        t_stat[valid] = t_v
        p_val[valid] = np.clip(np.where(np.isfinite(p_v), p_v, 1.0), 0.0, 1.0)

    return t_stat, se, p_val


def _wilcoxon_and_median_all(
    x_tgt: np.ndarray,
    x_ref: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GIL-free vectorized tie-aware Mann-Whitney U plus exact combined median.

    Uses C-level ``np.argsort(..., kind='quicksort')`` and BLAS dot product for
    tie-free rows (releasing the GIL across threads), extracts ``med_all`` in
    O(1) from the sorted combined array, and falls back to
    ``scipy.stats.mannwhitneyu(..., method='asymptotic')`` for any tied rows.
    """
    n_feat, n1 = x_tgt.shape
    n2 = x_ref.shape[1]
    n = n1 + n2

    xy = np.empty((n_feat, n), dtype=float)
    xy[:, :n1] = x_tgt
    xy[:, n1:] = x_ref
    order = np.argsort(xy, axis=1, kind="quicksort")
    sorted_xy = np.take_along_axis(xy, order, axis=1)
    mid = n // 2
    med_all = sorted_xy[:, mid].copy() if n % 2 == 1 else 0.5 * (sorted_xy[:, mid - 1] + sorted_xy[:, mid])
    has_ties = np.any(sorted_xy[:, 1:] == sorted_xy[:, :-1], axis=1)

    rank_weights = np.arange(1, n + 1, dtype=float)
    mu = float(n1 * n2) / 2.0
    sigma = float(np.sqrt(float(n1 * n2 * (n + 1)) / 12.0))

    if not np.any(has_ties):
        r1 = (order < n1).astype(np.float64) @ rank_weights
        u1 = r1 - float(n1 * (n1 + 1)) / 2.0
        z = np.maximum((np.abs(u1 - mu) - 0.5) / sigma, 0.0)
        p = np.clip(special.erfc(z * _SQRT2_INV), 0.0, 1.0)
        return med_all, u1, p

    u1 = np.empty(n_feat, dtype=float)
    p = np.empty(n_feat, dtype=float)
    no_ties = ~has_ties
    if np.any(no_ties):
        r1 = (order[no_ties] < n1).astype(np.float64) @ rank_weights
        u_nt = r1 - float(n1 * (n1 + 1)) / 2.0
        z = np.maximum((np.abs(u_nt - mu) - 0.5) / sigma, 0.0)
        u1[no_ties] = u_nt
        p[no_ties] = np.clip(special.erfc(z * _SQRT2_INV), 0.0, 1.0)

    res_t = stats.mannwhitneyu(x_tgt[has_ties], x_ref[has_ties], axis=1, method="asymptotic")
    u1[has_ties] = np.where(np.isfinite(res_t.statistic), res_t.statistic, mu)
    p[has_ties] = np.clip(np.where(np.isfinite(res_t.pvalue), res_t.pvalue, 1.0), 0.0, 1.0)
    return med_all, u1, p


def _wilcoxon_two_sided(
    x_tgt: np.ndarray,
    x_ref: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized tie-aware two-sided Mann-Whitney U test along axis=1."""
    _, u1, p = _wilcoxon_and_median_all(x_tgt, x_ref)
    return u1, p


def _oneway_f_test(groups: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized one-way ANOVA F-test along axis=1 across k >= 3 groups."""
    k = len(groups)
    n_features = groups[0].shape[0]
    ns = [g.shape[1] for g in groups]
    n_total = sum(ns)
    df1 = k - 1
    df2 = n_total - k

    all_vals = np.concatenate(groups, axis=1)
    grand_mean = all_vals.mean(axis=1)

    ss_between = np.zeros(n_features, dtype=float)
    ss_within = np.zeros(n_features, dtype=float)
    for g, ng in zip(groups, ns):
        gm = g.mean(axis=1)
        ss_between += float(ng) * ((gm - grand_mean) ** 2)
        diff = g - gm[:, None]
        ss_within += np.sum(diff * diff, axis=1)

    f_stat = np.zeros(n_features, dtype=float)
    p_val = np.ones(n_features, dtype=float)

    valid = ss_within > 1e-30
    if np.any(valid):
        f_v = (ss_between[valid] / float(df1)) / (ss_within[valid] / float(df2))
        p_v = stats.f.sf(f_v, df1, df2)
        f_stat[valid] = f_v
        p_val[valid] = np.clip(np.where(np.isfinite(p_v), p_v, 1.0), 0.0, 1.0)

    return f_stat, p_val


def _kruskal_test(groups: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Kruskal-Wallis H-test along axis=1 across k >= 3 groups."""
    n_features = groups[0].shape[0]
    h_stat = np.zeros(n_features, dtype=np.float64)
    p_val = np.ones(n_features, dtype=np.float64)
    stacked = np.concatenate(groups, axis=1)
    varying = np.ptp(stacked, axis=1) > 0.0
    if np.any(varying):
        sub_groups = [g[varying] for g in groups]
        with np.errstate(divide="ignore", invalid="ignore"):
            res = stats.kruskal(*sub_groups, axis=1)
        h_stat[varying] = np.where(np.isfinite(res.statistic), res.statistic, 0.0)
        p_val[varying] = np.clip(
            np.where(np.isfinite(res.pvalue), res.pvalue, 1.0), 0.0, 1.0
        )
    return h_stat, p_val


def _select_denom_indices(
    counts_plus_prior: np.ndarray,
    denom: str,
) -> tuple[np.ndarray, bool]:
    """Select denominator feature indices for base-2 log-ratio transform."""
    n_features = counts_plus_prior.shape[0]
    all_idx = np.arange(n_features, dtype=np.int64)
    if denom == "all":
        return all_idx, False

    # IQLR: select features whose across-sample CLR2 variance is in [Q25, Q75]
    probs0 = counts_plus_prior / counts_plus_prior.sum(axis=0, keepdims=True)
    log2_p0 = np.log2(np.maximum(probs0, _TINY))
    clr0 = log2_p0 - log2_p0.mean(axis=0, keepdims=True)
    variances = clr0.var(axis=1, ddof=1)
    q25, q75 = np.quantile(variances, [0.25, 0.75])
    mask = (variances >= q25) & (variances <= q75)
    selected = np.where(mask)[0]
    if selected.size < 2:
        return all_idx, True
    return selected.astype(np.int64), False


def _quartiles(arr: np.ndarray) -> dict[str, float]:
    if arr.size == 0:
        return {"min": 0.0, "q25": 0.0, "median": 0.0, "q75": 0.0, "max": 0.0}
    q0, q25, q50, q75, q100 = np.quantile(arr, [0.0, 0.25, 0.5, 0.75, 1.0])
    return {
        "min": round(float(q0), 6),
        "q25": round(float(q25), 6),
        "median": round(float(q50), 6),
        "q75": round(float(q75), 6),
        "max": round(float(q100), 6),
    }


def run_aldex(
    ws: Workspace,
    *,
    table_path: Path,
    metadata_path: Path,
    group_col: str = "diagnosis",
    reference: str | None = None,
    target_level: str | None = None,
    denom: str = "all",
    mc_samples: int = 128,
    dirichlet_prior: float = 0.5,
    min_prevalence: float = 0.0,
    min_total_reads: float = 0.0,
    alpha: float = 0.05,
    primary_test: str = "welch",
    kw: bool = False,
    seed: int = 42,
    samples_as_rows: bool = False,
    allow_proportions: bool = False,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Run ALDEx2-style Monte Carlo Dirichlet-CLR DA, save TSV + JSON, log to ledger."""
    prefix = safe_prefix(prefix, AldexRefused)
    require_finite(
        AldexRefused,
        dirichlet_prior=dirichlet_prior,
        min_prevalence=min_prevalence,
        min_total_reads=min_total_reads,
        alpha=alpha,
    )
    if denom not in DENOM_METHODS:
        raise AldexRefused(f"denom inválido: {denom}; aceitos: {', '.join(DENOM_METHODS)}")
    if primary_test not in PRIMARY_TESTS:
        raise AldexRefused(
            f"primary_test inválido: {primary_test}; aceitos: {', '.join(PRIMARY_TESTS)}"
        )
    if not isinstance(mc_samples, int) or isinstance(mc_samples, bool) or mc_samples < 16:
        raise AldexRefused("mc_samples precisa ser inteiro >= 16")
    if dirichlet_prior <= 0.0:
        raise AldexRefused("dirichlet_prior precisa ser > 0")
    if not (0.0 <= min_prevalence <= 1.0):
        raise AldexRefused("min_prevalence precisa estar entre 0.0 e 1.0")
    if min_total_reads < 0.0:
        raise AldexRefused("min_total_reads precisa ser >= 0")
    if not (0.0 < alpha < 1.0):
        raise AldexRefused("alpha precisa estar entre 0 e 1")
    if not metadata_path.is_file():
        raise AldexRefused(f"arquivo de metadados não encontrado: {metadata_path}")

    try:
        counts_df = load_feature_table(table_path, samples_as_rows=samples_as_rows)
    except CompositionalRefused as exc:
        raise AldexRefused(str(exc)) from None

    if _looks_like_proportions(counts_df.to_numpy(dtype=float)) and not allow_proportions:
        raise AldexRefused(
            "tabela aparenta estar em abundância relativa (somas <= 1); "
            "posterior de Dirichlet exige contagens (ou informe --allow-proportions)"
        )

    meta_df = read_tsv(metadata_path, AldexRefused)
    if meta_df.empty:
        raise AldexRefused("metadados vazios")
    id_col = next(
        (c for c in ("sample", "ID", "sample_id", "sample-id") if c in meta_df.columns),
        meta_df.columns[0],
    )
    meta_df[id_col] = meta_df[id_col].astype(str)
    refuse_duplicate_ids(meta_df[id_col], AldexRefused)
    meta_df = meta_df.set_index(id_col)

    if group_col not in meta_df.columns:
        raise AldexRefused(f"coluna '{group_col}' ausente em {metadata_path}")

    common = [s for s in counts_df.columns if s in meta_df.index]
    if len(common) < 4:
        raise AldexRefused("menos de 4 amostras em comum entre tabela e metadados")

    aligned_meta = meta_df.loc[common, [group_col]].copy()
    bad_mask = np.asarray(_is_missing_series(aligned_meta[group_col]), dtype=bool)
    dropped_samples = [s for s, b in zip(common, bad_mask) if b]
    kept_samples = [s for s, b in zip(common, bad_mask) if not b]
    if len(kept_samples) < 4:
        raise AldexRefused("menos de 4 amostras válidas após remover valores ausentes")

    aligned_meta = aligned_meta.loc[kept_samples]
    levels = sorted(aligned_meta[group_col].astype(str).unique().tolist())
    if len(levels) < 2:
        raise AldexRefused(f"coluna '{group_col}' precisa de pelo menos 2 grupos distintos")

    if kw and len(levels) < 3:
        raise AldexRefused(
            f"teste --kw exige pelo menos 3 grupos distintos em '{group_col}' (encontrados: {levels})"
        )

    ref_lv = reference if reference is not None else levels[0]
    if ref_lv not in levels:
        raise AldexRefused(f"nível de referência '{ref_lv}' ausente em '{group_col}' ({levels})")
    other_levels = [lv for lv in levels if lv != ref_lv]
    tgt_lv = target_level if target_level is not None else other_levels[0]
    if tgt_lv not in levels or tgt_lv == ref_lv:
        raise AldexRefused(
            f"nível alvo '{tgt_lv}' inválido para referência '{ref_lv}' ({levels})"
        )

    # Restrict to the two contrasted groups unless multi-group KW is requested
    if not kw:
        mask_pair = aligned_meta[group_col].astype(str).isin([ref_lv, tgt_lv])
        kept_samples = [s for s in kept_samples if bool(mask_pair.loc[s])]
        aligned_meta = aligned_meta.loc[kept_samples]

    gvals = aligned_meta[group_col].astype(str)
    ref_cols = np.array([i for i, s in enumerate(kept_samples) if gvals.loc[s] == ref_lv], dtype=np.int64)
    tgt_cols = np.array([i for i, s in enumerate(kept_samples) if gvals.loc[s] == tgt_lv], dtype=np.int64)
    if ref_cols.size < 2 or tgt_cols.size < 2:
        raise AldexRefused(
            f"contraste exige >= 2 amostras por grupo ({ref_lv}={ref_cols.size}, {tgt_lv}={tgt_cols.size})"
        )

    group_col_indices: dict[str, np.ndarray] = {}
    if kw:
        for lv in levels:
            cols = np.array([i for i, s in enumerate(kept_samples) if gvals.loc[s] == lv], dtype=np.int64)
            if cols.size < 2:
                raise AldexRefused(
                    f"teste --kw exige >= 2 amostras em cada grupo ({lv}={cols.size})"
                )
            group_col_indices[lv] = cols

    sub_counts = counts_df[kept_samples]
    mat_raw = sub_counts.to_numpy(dtype=float)
    taxa_before = int(mat_raw.shape[0])
    prevalence = np.mean(mat_raw > 0.0, axis=1)
    row_totals = mat_raw.sum(axis=1)
    keep_mask = (prevalence >= min_prevalence) & (row_totals >= min_total_reads)
    n_features = int(np.sum(keep_mask))
    if n_features < 2:
        raise AldexRefused(
            f"apenas {n_features} táxons passaram nos filtros (mínimo 2 para ALDEx2)"
        )

    filtered_df = sub_counts.loc[keep_mask]
    feature_ids = list(filtered_df.index)
    counts_plus_prior = filtered_df.to_numpy(dtype=float) + float(dirichlet_prior)

    denom_idx, iqlr_fallback_all = _select_denom_indices(counts_plus_prior, denom)
    n_ref = int(ref_cols.size)
    n_tgt = int(tgt_cols.size)

    # Pre-allocate compact Monte Carlo draw buffers (M x D) for deterministic reductions
    rab_all_draws = np.empty((mc_samples, n_features), dtype=float)
    rab_ref_draws = np.empty((mc_samples, n_features), dtype=float)
    rab_tgt_draws = np.empty((mc_samples, n_features), dtype=float)
    diff_btw_draws = np.empty((mc_samples, n_features), dtype=float)
    diff_win_draws = np.empty((mc_samples, n_features), dtype=float)
    effect_draws = np.empty((mc_samples, n_features), dtype=float)

    we_stat_draws = np.empty((mc_samples, n_features), dtype=float)
    we_se_draws = np.empty((mc_samples, n_features), dtype=float)
    we_ep_draws = np.empty((mc_samples, n_features), dtype=float)
    we_ebh_draws = np.empty((mc_samples, n_features), dtype=float)

    wi_stat_draws = np.empty((mc_samples, n_features), dtype=float)
    wi_ep_draws = np.empty((mc_samples, n_features), dtype=float)
    wi_ebh_draws = np.empty((mc_samples, n_features), dtype=float)

    kw_stat_draws = np.empty((mc_samples, n_features), dtype=float) if kw else None
    kw_ep_draws = np.empty((mc_samples, n_features), dtype=float) if kw else None
    kw_ebh_draws = np.empty((mc_samples, n_features), dtype=float) if kw else None
    glm_stat_draws = np.empty((mc_samples, n_features), dtype=float) if kw else None
    glm_ep_draws = np.empty((mc_samples, n_features), dtype=float) if kw else None
    glm_ebh_draws = np.empty((mc_samples, n_features), dtype=float) if kw else None

    kw_cols_list = [group_col_indices[lv] for lv in levels] if kw else []
    child_seeds = np.random.SeedSequence(int(seed)).spawn(mc_samples)

    def _run_draw(m: int) -> None:
        rng_m = np.random.default_rng(child_seeds[m])
        # In-place Dirichlet-CLR2: log2(g/sum) - mean(log2(g[denom]/sum)) == log2(g) - mean(log2(g[denom]))
        clr2 = rng_m.standard_gamma(counts_plus_prior)
        np.maximum(clr2, _TINY, out=clr2)
        np.log2(clr2, out=clr2)
        clr2 -= clr2[denom_idx, :].mean(axis=0, keepdims=True)

        x_ref = clr2[:, ref_cols]
        x_tgt = clr2[:, tgt_cols]

        if kw:
            assert (
                kw_stat_draws is not None
                and kw_ep_draws is not None
                and kw_ebh_draws is not None
                and glm_stat_draws is not None
                and glm_ep_draws is not None
                and glm_ebh_draws is not None
            )
            grp_slices = [clr2[:, cols] for cols in kw_cols_list]
            h_m, p_kw_m = _kruskal_test(grp_slices)
            kw_stat_draws[m] = h_m
            kw_ep_draws[m] = p_kw_m
            kw_ebh_draws[m] = _bh_adjust_array(p_kw_m)

            f_m, p_glm_m = _oneway_f_test(grp_slices)
            glm_stat_draws[m] = f_m
            glm_ep_draws[m] = p_glm_m
            glm_ebh_draws[m] = _bh_adjust_array(p_glm_m)

        med_all, u_m, p_wi_m = _wilcoxon_and_median_all(x_tgt, x_ref)
        t_m, se_m, p_we_m = _welch_two_sided(x_tgt, x_ref)

        perm_ref = _random_derangement(n_ref, rng_m)
        perm_tgt = _random_derangement(n_tgt, rng_m)
        disp_ref = _fast_median_axis1_inplace(np.abs(x_ref - x_ref[:, perm_ref]))
        disp_tgt = _fast_median_axis1_inplace(np.abs(x_tgt - x_tgt[:, perm_tgt]))
        # Partition x_ref and x_tgt in-place now that Welch/Wilcoxon/derangement finished
        med_ref = _fast_median_axis1_inplace(x_ref)
        med_tgt = _fast_median_axis1_inplace(x_tgt)
        diff_btw_m = med_tgt - med_ref
        diff_win_m = np.maximum(disp_ref, disp_tgt)
        effect_m = np.where(diff_win_m > 1e-12, diff_btw_m / diff_win_m, 0.0)

        rab_all_draws[m] = med_all
        rab_ref_draws[m] = med_ref
        rab_tgt_draws[m] = med_tgt
        diff_btw_draws[m] = diff_btw_m
        diff_win_draws[m] = diff_win_m
        effect_draws[m] = effect_m

        we_stat_draws[m] = t_m
        we_se_draws[m] = se_m
        we_ep_draws[m] = p_we_m
        we_ebh_draws[m] = _bh_adjust_array(p_we_m)

        wi_stat_draws[m] = u_m
        wi_ep_draws[m] = p_wi_m
        wi_ebh_draws[m] = _bh_adjust_array(p_wi_m)

    work_units = mc_samples * n_features * counts_plus_prior.shape[1]
    max_w = int(os.environ.get("AMPLISENTINEL_ALDEX_WORKERS", "8"))
    n_workers = min(max(1, max_w), os.cpu_count() or 1) if work_units >= 2_000_000 else 1
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(_run_draw, range(mc_samples)))
    else:
        for m in range(mc_samples):
            _run_draw(m)

    inv_m = 1.0 / float(mc_samples)
    rab_all = np.median(rab_all_draws, axis=0)
    rab_win_ref = np.median(rab_ref_draws, axis=0)
    rab_win_tgt = np.median(rab_tgt_draws, axis=0)
    diff_btw = np.median(diff_btw_draws, axis=0)
    diff_win = np.median(diff_win_draws, axis=0)
    effect = np.median(effect_draws, axis=0)

    overlap = np.full(n_features, 0.5, dtype=float)
    pos_mask = diff_btw > 0.0
    neg_mask = diff_btw < 0.0
    if np.any(pos_mask):
        overlap[pos_mask] = np.mean(diff_btw_draws[:, pos_mask] <= 0.0, axis=0)
    if np.any(neg_mask):
        overlap[neg_mask] = np.mean(diff_btw_draws[:, neg_mask] >= 0.0, axis=0)

    we_stat = we_stat_draws.sum(axis=0) * inv_m
    we_se = we_se_draws.sum(axis=0) * inv_m
    we_ep = we_ep_draws.sum(axis=0) * inv_m
    we_ebh = we_ebh_draws.sum(axis=0) * inv_m

    wi_stat = wi_stat_draws.sum(axis=0) * inv_m
    wi_ep = wi_ep_draws.sum(axis=0) * inv_m
    wi_ebh = wi_ebh_draws.sum(axis=0) * inv_m

    if kw:
        assert (
            kw_stat_draws is not None
            and kw_ep_draws is not None
            and kw_ebh_draws is not None
            and glm_stat_draws is not None
            and glm_ep_draws is not None
            and glm_ebh_draws is not None
        )
        kw_stat_sum = kw_stat_draws.sum(axis=0)
        kw_ep_sum = kw_ep_draws.sum(axis=0)
        kw_ebh_sum = kw_ebh_draws.sum(axis=0)
        glm_stat_sum = glm_stat_draws.sum(axis=0)
        glm_ep_sum = glm_ep_draws.sum(axis=0)
        glm_ebh_sum = glm_ebh_draws.sum(axis=0)

    if primary_test == "welch":
        prim_stat, prim_p, prim_q = we_stat, we_ep, we_ebh
    else:
        prim_stat, prim_p, prim_q = wi_stat, wi_ep, wi_ebh

    below_welch = we_ebh <= alpha
    below_wilcox = wi_ebh <= alpha
    below_both = below_welch & below_wilcox
    below_primary = prim_q <= alpha

    rows: list[dict[str, Any]] = []
    for i, fid in enumerate(feature_ids):
        rows.append(
            {
                "feature_id": fid,
                "effect_size": round(float(effect[i]), 6),
                "diff_btw": round(float(diff_btw[i]), 6),
                "diff_win": round(float(diff_win[i]), 6),
                "overlap": round(float(overlap[i]), 6),
                "rab_all": round(float(rab_all[i]), 6),
                "rab_win_ref": round(float(rab_win_ref[i]), 6),
                "rab_win_target": round(float(rab_win_tgt[i]), 6),
                "se": round(float(we_se[i]), 6),
                "statistic": round(float(prim_stat[i]), 6),
                "p_value": round(float(prim_p[i]), 8),
                "q_value": round(float(prim_q[i]), 8),
                "we_stat": round(float(we_stat[i]), 6),
                "we_ep": round(float(we_ep[i]), 8),
                "we_eBH": round(float(we_ebh[i]), 8),
                "wi_stat": round(float(wi_stat[i]), 6),
                "wi_ep": round(float(wi_ep[i]), 8),
                "wi_eBH": round(float(wi_ebh[i]), 8),
                "below_alpha": bool(below_primary[i]),
                "below_alpha_welch": bool(below_welch[i]),
                "below_alpha_wilcoxon": bool(below_wilcox[i]),
                "below_alpha_both": bool(below_both[i]),
                "direction": _direction(float(diff_btw[i])),
            }
        )

    res_df = (
        pd.DataFrame(rows)
        .sort_values(by=["q_value", "p_value", "feature_id"], ascending=[True, True, True])
        .set_index("feature_id")
    )

    out_pfx = prefix or "aldex"
    tsv_path = ws.metrics_dir / f"{out_pfx}.tsv"
    tsv_sha = write_text_atomic(tsv_path, res_df.to_csv(sep="\t", index_label="feature_id"))

    kw_table_info: dict[str, str] | None = None
    kw_summary: dict[str, Any] | None = None
    if kw:
        kw_stat = kw_stat_sum * inv_m
        kw_ep = kw_ep_sum * inv_m
        kw_ebh = kw_ebh_sum * inv_m
        glm_stat = glm_stat_sum * inv_m
        glm_ep = glm_ep_sum * inv_m
        glm_ebh = glm_ebh_sum * inv_m

        kw_rows = [
            {
                "feature_id": fid,
                "kw_stat": round(float(kw_stat[i]), 6),
                "kw_ep": round(float(kw_ep[i]), 8),
                "kw_eBH": round(float(kw_ebh[i]), 8),
                "below_alpha_kw": bool(kw_ebh[i] <= alpha),
                "glm_stat": round(float(glm_stat[i]), 6),
                "glm_ep": round(float(glm_ep[i]), 8),
                "glm_eBH": round(float(glm_ebh[i]), 8),
                "below_alpha_glm": bool(glm_ebh[i] <= alpha),
            }
            for i, fid in enumerate(feature_ids)
        ]
        kw_df = (
            pd.DataFrame(kw_rows)
            .sort_values(by=["kw_eBH", "kw_ep", "feature_id"], ascending=[True, True, True])
            .set_index("feature_id")
        )
        kw_path = ws.metrics_dir / f"{out_pfx}_kw.tsv"
        kw_sha = write_text_atomic(kw_path, kw_df.to_csv(sep="\t", index_label="feature_id"))
        kw_table_info = {"path": str(kw_path), "sha256": kw_sha}
        kw_summary = {
            "groups": levels,
            "samples_per_group": {lv: int(group_col_indices[lv].size) for lv in levels},
            "features_below_alpha_kw": int(kw_df["below_alpha_kw"].sum()),
            "features_below_alpha_glm": int(kw_df["below_alpha_glm"].sum()),
            "results_table": kw_table_info,
        }

    below_count = int(res_df["below_alpha"].sum())
    below_welch_count = int(res_df["below_alpha_welch"].sum())
    below_wilcox_count = int(res_df["below_alpha_wilcoxon"].sum())
    below_both_count = int(res_df["below_alpha_both"].sum())
    abs_effect_ge_1 = int((res_df["effect_size"].abs() >= 1.0).sum())
    up_count = int(((res_df["below_alpha"]) & (res_df["direction"] == "up")).sum())
    down_count = int(((res_df["below_alpha"]) & (res_df["direction"] == "down")).sum())

    sources = {
        "table": {"path": str(table_path), "sha256": sha256_file(table_path)},
        "metadata": {"path": str(metadata_path), "sha256": sha256_file(metadata_path)},
    }
    out_path = ws.metrics_dir / f"{out_pfx}.json"
    payload: dict[str, Any] = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "prefix": out_pfx,
        "method": "aldex2_mc_dirichlet_clr",
        "denom": denom,
        "denom_features_count": int(denom_idx.size),
        "iqlr_fallback_all": bool(iqlr_fallback_all),
        "mc_samples": int(mc_samples),
        "dirichlet_prior": float(dirichlet_prior),
        "primary_test": primary_test,
        "p_adjust": "bh",
        "group_col": group_col,
        "groups": levels,
        "reference": ref_lv,
        "target_level": tgt_lv,
        "contrast": f"{tgt_lv}_vs_{ref_lv}",
        "min_prevalence": float(min_prevalence),
        "min_total_reads": float(min_total_reads),
        "alpha": float(alpha),
        "seed": int(seed),
        "samples_used": len(kept_samples),
        "samples_reference": n_ref,
        "samples_target": n_tgt,
        "dropped_missing_samples": dropped_samples,
        "taxa_before_filter": taxa_before,
        "taxa_tested": n_features,
        "features_below_alpha": below_count,
        "features_below_alpha_welch": below_welch_count,
        "features_below_alpha_wilcoxon": below_wilcox_count,
        "features_below_alpha_both": below_both_count,
        "features_abs_effect_ge_1": abs_effect_ge_1,
        "features_up_below_alpha": up_count,
        "features_down_below_alpha": down_count,
        "effect_summary": _quartiles(effect),
        "overlap_summary": _quartiles(overlap),
        "sources": sources,
        "results_table": {"path": str(tsv_path), "sha256": tsv_sha},
        **({"kw": kw_summary} if kw_summary is not None else {}),
    }
    out_sha = write_json_atomic(out_path, payload)

    ledger_data: dict[str, Any] = {
        "run": out_pfx,
        "denom": denom,
        "denom_features_count": int(denom_idx.size),
        "mc_samples": int(mc_samples),
        "dirichlet_prior": float(dirichlet_prior),
        "primary_test": primary_test,
        "group_col": group_col,
        "groups": levels,
        "reference": ref_lv,
        "target_level": tgt_lv,
        "min_prevalence": float(min_prevalence),
        "min_total_reads": float(min_total_reads),
        "alpha": float(alpha),
        "seed": int(seed),
        "taxa_tested": n_features,
        "features_below_alpha": below_count,
        "features_below_alpha_welch": below_welch_count,
        "features_below_alpha_wilcoxon": below_wilcox_count,
        "features_below_alpha_both": below_both_count,
        "features_abs_effect_ge_1": abs_effect_ge_1,
        "sources": sources,
        "results_table": payload["results_table"],
        "output": {"path": str(out_path), "sha256": out_sha},
    }
    if kw_table_info is not None:
        ledger_data["kw_table"] = kw_table_info
        ledger_data["features_below_alpha_kw"] = kw_summary["features_below_alpha_kw"]
        ledger_data["features_below_alpha_glm"] = kw_summary["features_below_alpha_glm"]

    ws.ledger.append("aldex_recorded", ledger_data)
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        **payload,
    }
