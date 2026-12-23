"""ALDEx2-style compositional differential abundance via Monte Carlo Dirichlet-CLR.

`amplisentinel aldex` models count uncertainty per sample using Monte Carlo
draws from a Dirichlet posterior `Dirichlet(counts + dirichlet_prior)`, transforms
each instance into base-2 log-ratios (`denom="all"` standard CLR or `denom="iqlr"`
inter-quartile log-ratio), and computes across all Monte Carlo instances, as the
R package ALDEx2 1.46 does:
- Dispersion and effect-size statistics. All instances of a group are pooled:
  `diff_btw` is the median of random between-group differences, `diff_win` the
  median of the larger of the two random within-group differences,
  `effect_size` the median of their ratio, `overlap` the smaller share of that
  ratio on one side of zero (0 to 0.5), `rab_*` the medians of the log-ratios.
- Two-sample Welch's t-test (`we_stat`, `we_ep`, `we_eBH`) and Wilcoxon
  rank-sum test (`wi_stat`, `wi_ep`, `wi_eBH`; exact below 50 samples per
  group). Each direction is tested apart, with Benjamini-Hochberg FDR within
  each instance; the two-sided value of a direction is averaged across
  instances and the smaller of the two averages is reported. ALDEx2 1.46 leaves
  the observed rank sum out of the exact "less" tail, which can give p = 0;
  here it is counted in both tails.
- Optional multi-group Kruskal-Wallis and one-way ANOVA F-test (`--kw`) across
  all groups when three or more groups are present (`kw_stat`, `kw_ep`, `kw_eBH`,
  `glm_stat`, `glm_ep`, `glm_eBH`; ALDEx2 uses a chi-square test in `glm`).

Features without any read in the samples used are left out, as in ALDEx2.

Outputs standardized TSV (`feature_id`, `effect_size`, `se`, `statistic`,
`p_value`, `q_value`, `below_alpha`, `direction`, plus ALDEx2 columns) ready for
`amplisentinel da-consensus`, plus atomic JSON summary and ledger entry
`aldex_recorded`. Numbers only, no opinions.
"""

from __future__ import annotations

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import special, stats

from .between import _is_missing_series
from .choices import ALDEX_DENOM_METHODS as DENOM_METHODS
from .choices import ALDEX_PRIMARY_TESTS as PRIMARY_TESTS
from .common import (
    read_metadata,
    refuse_duplicate_ids,
    require_finite,
    round_p,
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

_TINY = float(np.finfo(float).tiny)
# ALDEx2 draws at most this many random pairs per feature for the effect size.
_MAX_PAIRS = 10_000
# Both groups below this size: exact rank-sum distribution, as ALDEx2 and wilcox.test.
_EXACT_BELOW = 50
# The pooled draws stay in memory up to this size and go to a temporary file beyond it.
_DRAWS_IN_MEMORY_BYTES = 768 * 1024 * 1024


class AldexRefused(Exception):
    """ALDEx2-style differential abundance calculation could not start."""


def _direction(val: float) -> str:
    if val > 0.0:
        return "up"
    if val < 0.0:
        return "down"
    return "zero"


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


def _welch(x_tgt: np.ndarray, x_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Welch t-test (target - reference) along axis=1.

    Returns the statistic, its standard error and the doubled one-sided p-values
    (capped at 1) for target > reference and target < reference.
    """
    n_t = x_tgt.shape[1]
    n_r = x_ref.shape[1]
    vt = x_tgt.var(axis=1, ddof=1) / float(n_t)
    vr = x_ref.var(axis=1, ddof=1) / float(n_r)
    vsum = vt + vr

    se = np.sqrt(np.maximum(vsum, 0.0))
    t_stat = np.zeros(x_tgt.shape[0], dtype=float)
    p_up = np.ones(x_tgt.shape[0], dtype=float)
    p_down = np.ones(x_tgt.shape[0], dtype=float)

    valid = vsum > 1e-30
    if np.any(valid):
        t_v = (x_tgt.mean(axis=1)[valid] - x_ref.mean(axis=1)[valid]) / se[valid]
        df = vsum[valid] ** 2 / (vt[valid] ** 2 / float(n_t - 1) + vr[valid] ** 2 / float(n_r - 1))
        t_stat[valid] = t_v
        p_up[valid] = np.minimum(2.0 * special.stdtr(df, -t_v), 1.0)
        p_down[valid] = np.minimum(2.0 * special.stdtr(df, t_v), 1.0)
    return t_stat, se, p_up, p_down


@lru_cache(maxsize=16)
def _rank_sum_upper_tail(n1: int, n2: int) -> np.ndarray:
    """Exact P(U >= u) of the Mann-Whitney U without ties, for u = 0 .. n1 * n2."""
    # P(n1, n2, u) = n1/(n1+n2) P(n1-1, n2, u-n2) + n2/(n1+n2) P(n1, n2-1, u)
    size = n1 * n2 + 1
    row = [np.eye(1, size)[0] for _ in range(n2 + 1)]
    for a in range(1, n1 + 1):
        new_row = [np.eye(1, size)[0]]
        for b in range(1, n2 + 1):
            shifted = np.zeros(size)
            shifted[b:] = row[b][: size - b]
            new_row.append((a * shifted + b * new_row[b - 1]) / (a + b))
        row = new_row
    return np.minimum(np.cumsum(row[n2][::-1])[::-1], 1.0)


def _wilcoxon(x_tgt: np.ndarray, x_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized rank-sum test (target against reference) along axis=1.

    Returns U of the target and the doubled one-sided p-values (capped at 1) for
    target > reference and target < reference. Exact when both groups have fewer
    than 50 samples and the row has no ties, else the normal approximation
    without continuity correction (tie-corrected).
    """
    n1 = x_tgt.shape[1]
    n2 = x_ref.shape[1]
    ranks = stats.rankdata(np.concatenate([x_tgt, x_ref], axis=1), axis=1)
    u1 = ranks[:, :n1].sum(axis=1) - n1 * (n1 + 1) / 2.0

    ordered = np.sort(ranks, axis=1)
    has_ties = np.any(ordered[:, 1:] == ordered[:, :-1], axis=1)
    n = n1 + n2
    # Variance of the ranks equals (n^2 - 1) / 12 without ties and shrinks with them.
    rank_var = ranks.var(axis=1)
    sigma = np.sqrt(n1 * n2 * rank_var / (n - 1))
    z = np.divide(u1 - n1 * n2 / 2.0, sigma, out=np.zeros_like(u1), where=sigma > 0.0)
    upper = special.ndtr(-z)
    lower = special.ndtr(z)
    if n1 < _EXACT_BELOW and n2 < _EXACT_BELOW:
        tail = _rank_sum_upper_tail(n1, n2)
        u_int = np.rint(u1).astype(np.int64)
        upper = np.where(has_ties, upper, tail[u_int])
        lower = np.where(has_ties, lower, tail[n1 * n2 - u_int])
    return u1, np.minimum(2.0 * upper, 1.0), np.minimum(2.0 * lower, 1.0)


def _pooled_effects(
    draws: np.ndarray,
    ref_cols: np.ndarray,
    tgt_cols: np.ndarray,
    rng: np.random.Generator,
    n_workers: int = 1,
) -> dict[str, np.ndarray]:
    """Effect-size statistics of ALDEx2 (`aldex.effect`) from draws (instances x features x samples)."""
    n_draws, n_features, _ = draws.shape
    n_ref = n_draws * ref_cols.size
    n_tgt = n_draws * tgt_cols.size
    n_pairs = min(n_ref, n_tgt, _MAX_PAIRS)
    # Every feature uses the same random pairs of pooled values.
    ref_a, ref_b, ref_c = (rng.permutation(n_ref)[:n_pairs] for _ in range(3))
    tgt_a, tgt_b, tgt_c = (rng.permutation(n_tgt)[:n_pairs] for _ in range(3))

    out = {
        k: np.empty(n_features)
        for k in ("rab_all", "rab_win_ref", "rab_win_target", "diff_btw", "diff_win", "effect", "overlap")
    }
    block = max(1, 4_000_000 // (n_ref + n_tgt))

    def _run_block(start: int) -> None:
        part = slice(start, start + block)
        sub = np.asarray(draws[:, part, :])
        ref = sub[:, :, ref_cols].transpose(1, 0, 2).reshape(sub.shape[1], n_ref)
        tgt = sub[:, :, tgt_cols].transpose(1, 0, 2).reshape(sub.shape[1], n_tgt)
        btw = tgt[:, tgt_c] - ref[:, ref_c]
        win = np.maximum(np.abs(ref[:, ref_a] - ref[:, ref_b]), np.abs(tgt[:, tgt_a] - tgt[:, tgt_b]))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.nan_to_num(btw / win, nan=0.0, posinf=np.inf, neginf=-np.inf)
        below = np.sum(ratio < 0.0, axis=1) + 0.5
        above = np.sum(ratio > 0.0, axis=1) + 0.5
        out["rab_all"][part] = np.median(np.concatenate([ref, tgt], axis=1), axis=1)
        out["rab_win_ref"][part] = np.median(ref, axis=1)
        out["rab_win_target"][part] = np.median(tgt, axis=1)
        out["diff_btw"][part] = np.median(btw, axis=1)
        out["diff_win"][part] = np.median(win, axis=1)
        out["effect"][part] = np.median(ratio, axis=1)
        out["overlap"][part] = np.minimum(below, above) / (below + above)

    with ThreadPoolExecutor(max_workers=min(n_workers, 4)) as pool:
        list(pool.map(_run_block, range(0, n_features, block)))
    return out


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


def _select_denom_indices(counts: np.ndarray, denom: str, groups: np.ndarray) -> np.ndarray:
    """Select denominator feature indices for the base-2 log-ratio transform."""
    n_features = counts.shape[0]
    if denom == "all":
        return np.arange(n_features, dtype=np.int64)

    # IQLR, as ALDEx2 `iqlr.features`: features whose CLR variance lies strictly between the
    # first and third quartile in every group and across all samples.
    reads = counts + 0.5 if counts.min() == 0.0 else counts
    logs = np.log2(reads)
    clr = logs - logs.mean(axis=0, keepdims=True)
    keep = np.ones(n_features, dtype=bool)
    for cols in [groups == g for g in np.unique(groups)] + [np.ones(groups.size, dtype=bool)]:
        variances = clr[:, cols].var(axis=1, ddof=1)
        q25, q75 = np.quantile(variances, [0.25, 0.75])
        keep &= (variances > q25) & (variances < q75)
    selected = np.flatnonzero(keep)
    if selected.size <= 5:
        raise AldexRefused(
            f"denom=iqlr encontrou {selected.size} features com variância entre o 1º e o 3º quartil em todos "
            "os grupos; o ALDEx2 exige mais de 5 (denom=all usa todas as features)"
        )
    return selected.astype(np.int64)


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

    meta_df = read_metadata(metadata_path, AldexRefused)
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
    without_reads = int(np.sum(row_totals <= 0.0))
    keep_mask = (prevalence >= min_prevalence) & (row_totals >= min_total_reads) & (row_totals > 0.0)
    n_features = int(np.sum(keep_mask))
    if n_features < 2:
        raise AldexRefused(
            f"apenas {n_features} táxons passaram nos filtros (mínimo 2 para ALDEx2)"
        )

    filtered_df = sub_counts.loc[keep_mask]
    feature_ids = list(filtered_df.index)
    counts = filtered_df.to_numpy(dtype=float)
    counts_plus_prior = counts + float(dirichlet_prior)

    denom_idx = _select_denom_indices(counts, denom, gvals.loc[kept_samples].to_numpy(dtype=str))
    n_ref = int(ref_cols.size)
    n_tgt = int(tgt_cols.size)

    # Per-instance test results (instances x features); index 0 is target > reference, 1 the opposite
    we_stat_draws = np.empty((mc_samples, n_features), dtype=float)
    we_se_draws = np.empty((mc_samples, n_features), dtype=float)
    we_ep_draws = np.empty((2, mc_samples, n_features), dtype=float)
    we_ebh_draws = np.empty((2, mc_samples, n_features), dtype=float)

    wi_stat_draws = np.empty((mc_samples, n_features), dtype=float)
    wi_ep_draws = np.empty((2, mc_samples, n_features), dtype=float)
    wi_ebh_draws = np.empty((2, mc_samples, n_features), dtype=float)

    kw_stat_draws = np.empty((mc_samples, n_features), dtype=float) if kw else None
    kw_ep_draws = np.empty((mc_samples, n_features), dtype=float) if kw else None
    kw_ebh_draws = np.empty((mc_samples, n_features), dtype=float) if kw else None
    glm_stat_draws = np.empty((mc_samples, n_features), dtype=float) if kw else None
    glm_ep_draws = np.empty((mc_samples, n_features), dtype=float) if kw else None
    glm_ebh_draws = np.empty((mc_samples, n_features), dtype=float) if kw else None

    kw_cols_list = [group_col_indices[lv] for lv in levels] if kw else []
    child_seeds = np.random.SeedSequence(int(seed)).spawn(mc_samples + 1)

    draws_shape = (mc_samples, n_features, counts_plus_prior.shape[1])
    if int(np.prod(draws_shape)) * 8 <= _DRAWS_IN_MEMORY_BYTES:
        draws = np.empty(draws_shape, dtype=float)
    else:
        # The file has no name on disk and disappears when the array is released.
        with tempfile.TemporaryFile(prefix="amplisentinel-aldex-") as handle:
            draws = np.memmap(handle, dtype=float, mode="w+", shape=draws_shape)

    def _run_draw(m: int) -> None:
        rng_m = np.random.default_rng(child_seeds[m])
        # In-place Dirichlet-CLR2: log2(g/sum) - mean(log2(g[denom]/sum)) == log2(g) - mean(log2(g[denom]))
        clr2 = rng_m.standard_gamma(counts_plus_prior)
        np.maximum(clr2, _TINY, out=clr2)
        np.log2(clr2, out=clr2)
        clr2 -= clr2[denom_idx, :].mean(axis=0, keepdims=True)
        draws[m] = clr2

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

        t_m, se_m, *p_we_m = _welch(x_tgt, x_ref)
        we_stat_draws[m] = t_m
        we_se_draws[m] = se_m
        u_m, *p_wi_m = _wilcoxon(x_tgt, x_ref)
        wi_stat_draws[m] = u_m
        for side in (0, 1):
            we_ep_draws[side, m] = p_we_m[side]
            we_ebh_draws[side, m] = _bh_adjust_array(p_we_m[side])
            wi_ep_draws[side, m] = p_wi_m[side]
            wi_ebh_draws[side, m] = _bh_adjust_array(p_wi_m[side])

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
    pooled = _pooled_effects(draws, ref_cols, tgt_cols, np.random.default_rng(child_seeds[mc_samples]), n_workers)
    rab_all = pooled["rab_all"]
    rab_win_ref = pooled["rab_win_ref"]
    rab_win_tgt = pooled["rab_win_target"]
    diff_btw = pooled["diff_btw"]
    diff_win = pooled["diff_win"]
    effect = pooled["effect"]
    overlap = pooled["overlap"]

    we_stat = we_stat_draws.sum(axis=0) * inv_m
    we_se = we_se_draws.sum(axis=0) * inv_m
    we_ep = we_ep_draws.mean(axis=1).min(axis=0)
    we_ebh = we_ebh_draws.mean(axis=1).min(axis=0)

    wi_stat = wi_stat_draws.sum(axis=0) * inv_m
    wi_ep = wi_ep_draws.mean(axis=1).min(axis=0)
    wi_ebh = wi_ebh_draws.mean(axis=1).min(axis=0)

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
                "p_value": round_p(float(prim_p[i]), 8),
                "q_value": round_p(float(prim_q[i]), 8),
                "we_stat": round(float(we_stat[i]), 6),
                "we_ep": round_p(float(we_ep[i]), 8),
                "we_eBH": round_p(float(we_ebh[i]), 8),
                "wi_stat": round(float(wi_stat[i]), 6),
                "wi_ep": round_p(float(wi_ep[i]), 8),
                "wi_eBH": round_p(float(wi_ebh[i]), 8),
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
                "kw_ep": round_p(float(kw_ep[i]), 8),
                "kw_eBH": round_p(float(kw_ebh[i]), 8),
                "below_alpha_kw": bool(kw_ebh[i] <= alpha),
                "glm_stat": round(float(glm_stat[i]), 6),
                "glm_ep": round_p(float(glm_ep[i]), 8),
                "glm_eBH": round_p(float(glm_ebh[i]), 8),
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
        "taxa_without_reads": without_reads,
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
