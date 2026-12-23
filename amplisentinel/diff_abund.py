"""Compositional differential abundance (`ancombc`, `clr_mw`, `clr_welch`).

`amplisentinel diff-abund` runs differential abundance on a feature count table
and sample metadata using researcher-declared prevalence filtering (`>=`),
explicit reference group level, and one of:
- `ancombc`: scikit-bio ANCOM-BC with optional covariate formula adjustment
  (for example `--covariates study,age`; a covariate with only numbers and more
  than 2 distinct values enters as a number unless listed as categorical), structural-zero reporting (`struc_zero`),
  optional pseudocount sensitivity check (`0.1`, `0.5`, `1.0`), and native
  multi-group tests (`global_test`, `pairwise_test` with mdFDR, `dunnett_test`
  with mdFDR, and constrained `trend_test`).
- `clr_mw`: CLR transformation + two-sided Mann-Whitney U test + BH FDR, with
  multi-group Kruskal-Wallis global test, globally BH-adjusted pairwise tests,
  Holm/BH reference contrasts, and Jonckheere-Terpstra + Mack-Wolfe umbrella
  pattern tests.
- `clr_welch`: CLR transformation + Welch's t-test + BH FDR, with multi-group
  Alexander-Govern / Welch global test, globally BH-adjusted pairwise tests,
  SciPy Dunnett reference contrasts, and Jonckheere-Terpstra + Mack-Wolfe
  umbrella pattern tests.

Outputs standardized TSV (`feature_id`, `effect_size`, `se`, `statistic`,
`p_value`, `q_value`, `below_alpha`, `direction`, `structural_zero`) ready for
`amplisentinel da-consensus`, plus optional multi-group TSV artifacts. Numbers
only, no opinions.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .between import _is_missing_series
from .choices import DIFF_ABUND_DA_METHODS as DA_METHODS
from .common import (
    read_metadata,
    refuse_duplicate_ids,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .compositional import CompositionalRefused, compute_clr, load_feature_table
from .permdisp import _bh_adjust
from .workspace import Workspace

SENSITIVITY_PSEUDOCOUNTS = (0.1, 0.5, 1.0)


class DiffAbundRefused(Exception):
    """Differential abundance calculation could not start."""


def _covariate_types(meta: pd.DataFrame, covariates: list[str], categorical: list[str]) -> dict[str, str]:
    """"numeric" for a covariate with only numbers and more than 2 distinct values, as `maaslin`; else "categorical"."""
    kinds: dict[str, str] = {}
    for cov in covariates:
        nums = pd.to_numeric(meta[cov].astype(str).str.strip(), errors="coerce")
        numeric = cov not in categorical and bool(np.isfinite(nums).all()) and int(nums.nunique()) > 2
        kinds[cov] = "numeric" if numeric else "categorical"
    return kinds


def _ancombc_metadata(
    meta: pd.DataFrame, group_col: str, group_order: list[str], covariate_types: dict[str, str], ordered: bool
) -> pd.DataFrame:
    """Columns for the ANCOM-BC formula under plain names (`grp`, `cov0`, ...), so any column name is accepted."""
    out = pd.DataFrame(index=meta.index)
    out["grp"] = pd.Categorical(meta[group_col].astype(str), categories=group_order, ordered=ordered)
    design = [np.ones(len(meta))] + [(out["grp"] == lv).to_numpy(dtype=float) for lv in group_order[1:]]
    for i, (cov, kind) in enumerate(covariate_types.items()):
        text = meta[cov].astype(str).str.strip()
        if kind == "numeric":
            out[f"cov{i}"] = pd.to_numeric(text).astype(float)
            sd = float(out[f"cov{i}"].std())
            design.append((out[f"cov{i}"] - out[f"cov{i}"].mean()).to_numpy() / (sd or 1.0))
        else:
            out[f"cov{i}"] = text
        if text.nunique() < 2:
            raise DiffAbundRefused(f"covariável '{cov}' tem um só valor nas amostras usadas")
        if kind == "categorical":
            design += [(text == lv).to_numpy(dtype=float) for lv in sorted(text.unique())[1:]]
    n_params = len(design)
    rank = int(np.linalg.matrix_rank(np.column_stack(design)))
    if rank < n_params:
        raise DiffAbundRefused(
            f"o grupo '{group_col}' e as covariáveis {list(covariate_types)} não se separam nestas amostras "
            f"(colinearidade exata: posto={rank}, parâmetros={n_params})"
        )
    if len(meta) - n_params < 1:
        raise DiffAbundRefused(
            f"graus de liberdade residuais insuficientes (amostras={len(meta)}, parâmetros={n_params})"
        )
    return out


def _direction(val: float) -> str:
    if val > 0:
        return "up"
    if val < 0:
        return "down"
    return "zero"


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals, kind="mergesort")
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def _mann_whitney_u_greater(x_low: np.ndarray, x_high: np.ndarray) -> float:
    """Count pairs (a in x_low, b in x_high) with b > a + 0.5 * ties."""
    diff = x_high[:, None] - x_low[None, :]
    return float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))


def _jt_stat_and_z(groups: list[np.ndarray]) -> tuple[float, float, float]:
    """Jonckheere-Terpstra statistic J, tie-corrected z-score, and two-sided p-value."""
    ns = np.array([len(g) for g in groups], dtype=float)
    N = float(np.sum(ns))
    J = 0.0
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            J += _mann_whitney_u_greater(groups[i], groups[j])

    mean_J = (N * N - float(np.sum(ns * ns))) / 4.0
    all_vals = np.concatenate(groups)
    _, tie_counts = np.unique(all_vals, return_counts=True)
    t = tie_counts.astype(float)

    term1 = (
        N * (N - 1.0) * (2.0 * N + 5.0)
        - float(np.sum(ns * (ns - 1.0) * (2.0 * ns + 5.0)))
        - float(np.sum(t * (t - 1.0) * (2.0 * t + 5.0)))
    ) / 72.0
    term2 = (
        float(np.sum(ns * (ns - 1.0) * (ns - 2.0)))
        * float(np.sum(t * (t - 1.0) * (t - 2.0)))
    ) / (36.0 * N * (N - 1.0) * (N - 2.0)) if N > 2.0 else 0.0
    term3 = (
        float(np.sum(ns * (ns - 1.0))) * float(np.sum(t * (t - 1.0)))
    ) / (8.0 * N * (N - 1.0)) if N > 1.0 else 0.0
    var_J = term1 + term2 + term3
    if var_J <= 1e-12:
        return J, 0.0, 1.0
    z = (J - mean_J) / float(np.sqrt(var_J))
    p = float(2.0 * stats.norm.sf(abs(z)))
    return float(J), float(z), float(min(1.0, max(0.0, p)))


def _umbrella_pattern_score(
    groups: list[np.ndarray],
    group_names: list[str],
) -> tuple[str, str, float]:
    """Mack-Wolfe style standardized pattern score across monotonic and umbrella patterns."""
    k = len(groups)
    ns = [len(g) for g in groups]

    # Pairwise U(i < j) matrix: u_mat[i, j] = P(X_j > X_i) * n_i * n_j
    u_mat = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(i + 1, k):
            u_ij = _mann_whitney_u_greater(groups[i], groups[j])
            u_mat[i, j] = u_ij
            u_mat[j, i] = float(ns[i] * ns[j]) - u_ij

    def _std_arm(arm_indices: list[int], increasing: bool) -> tuple[float, float, float]:
        """Return (U_sum, mean, var) for one ordered arm."""
        if len(arm_indices) < 2:
            return 0.0, 0.0, 0.0
        sub_ns = np.array([ns[idx] for idx in arm_indices], dtype=float)
        n_arm = float(np.sum(sub_ns))
        u_sum = 0.0
        for a_pos in range(len(arm_indices)):
            for b_pos in range(a_pos + 1, len(arm_indices)):
                i_idx, j_idx = arm_indices[a_pos], arm_indices[b_pos]
                u_sum += u_mat[i_idx, j_idx] if increasing else u_mat[j_idx, i_idx]
        mu = (n_arm * n_arm - float(np.sum(sub_ns * sub_ns))) / 4.0
        var = (
            n_arm * n_arm * (2.0 * n_arm + 3.0)
            - float(np.sum(sub_ns * sub_ns * (2.0 * sub_ns + 3.0)))
        ) / 72.0
        return u_sum, mu, var

    candidates: list[tuple[str, str, float]] = []

    # 1. Monotonic increasing (peak at last group)
    u_inc, mu_inc, var_inc = _std_arm(list(range(k)), increasing=True)
    z_inc = (u_inc - mu_inc) / float(np.sqrt(var_inc)) if var_inc > 1e-12 else 0.0
    candidates.append(("increasing", group_names[-1], float(z_inc)))

    # 2. Monotonic decreasing (peak at first group)
    u_dec, mu_dec, var_dec = _std_arm(list(range(k)), increasing=False)
    z_dec = (u_dec - mu_dec) / float(np.sqrt(var_dec)) if var_dec > 1e-12 else 0.0
    candidates.append(("decreasing", group_names[0], float(z_dec)))

    # 3. Interior umbrella peaks and inverted-umbrella valleys
    for p in range(1, k - 1):
        u_l, mu_l, var_l = _std_arm(list(range(p + 1)), increasing=True)
        u_r, mu_r, var_r = _std_arm(list(range(p, k)), increasing=False)
        # The two arms share the peak group, so they are not independent (Mack and Wolfe 1981).
        cov_arms = ns[p] * sum(ns[:p]) * sum(ns[p + 1 :]) / 12.0
        var_tot = var_l + var_r + 2.0 * cov_arms
        z_peak = ((u_l + u_r) - (mu_l + mu_r)) / float(np.sqrt(var_tot)) if var_tot > 1e-12 else 0.0
        candidates.append(("umbrella_peak", group_names[p], float(z_peak)))

        u_lv, mu_lv, var_lv = _std_arm(list(range(p + 1)), increasing=False)
        u_rv, mu_rv, var_rv = _std_arm(list(range(p, k)), increasing=True)
        var_tot_v = var_lv + var_rv + 2.0 * cov_arms
        z_val = (
            ((u_lv + u_rv) - (mu_lv + mu_rv)) / float(np.sqrt(var_tot_v))
            if var_tot_v > 1e-12
            else 0.0
        )
        candidates.append(("umbrella_valley", group_names[p], float(z_val)))

    best = max(candidates, key=lambda item: item[2])
    if best[2] <= 0.0:
        return "flat", group_names[0], float(best[2])
    return best


def _run_trend_clr_table(
    clr_df: pd.DataFrame,
    meta: pd.DataFrame,
    *,
    group_col: str,
    trend_order: list[str],
    alpha: float,
    permutations: int,
    seed: int,
) -> pd.DataFrame:
    """Jonckheere-Terpstra + Spearman + Mack-Wolfe umbrella permutation test on CLR values."""
    gvals = meta[group_col].astype(str)
    grp_sample_ids = {lv: [s for s in clr_df.columns if gvals.loc[s] == lv] for lv in trend_order}
    for lv, sids in grp_sample_ids.items():
        if len(sids) < 2:
            raise DiffAbundRefused(
                f"teste de tendência exige >= 2 amostras por grupo ordenado ({lv}={len(sids)})"
            )

    ordered_samples = [s for lv in trend_order for s in grp_sample_ids[lv]]
    group_sizes = [len(grp_sample_ids[lv]) for lv in trend_order]
    ordinal_vec = np.concatenate(
        [np.full(sz, idx, dtype=float) for idx, sz in enumerate(group_sizes)]
    )
    split_points = np.cumsum(group_sizes)[:-1]

    rng = np.random.default_rng(seed)
    perm_indices = [rng.permutation(len(ordered_samples)) for _ in range(permutations)]

    rows: list[dict[str, Any]] = []
    jt_pvals: list[float] = []
    pat_pvals: list[float] = []

    for fid in clr_df.index:
        vals = clr_df.loc[fid, ordered_samples].to_numpy(dtype=float)
        groups = list(np.split(vals, split_points))
        jt_stat, jt_z, jt_p = _jt_stat_and_z(groups)

        if np.std(vals) <= 1e-12:
            rho, sp_p = 0.0, 1.0
        else:
            sp_res = stats.spearmanr(ordinal_vec, vals)
            rho = float(sp_res.statistic) if np.isfinite(sp_res.statistic) else 0.0
            sp_p = float(sp_res.pvalue) if np.isfinite(sp_res.pvalue) else 1.0

        best_pat, best_peak, obs_score = _umbrella_pattern_score(groups, trend_order)
        if permutations > 0 and np.std(vals) > 1e-12:
            ge_count = 0
            for pidx in perm_indices:
                p_groups = list(np.split(vals[pidx], split_points))
                _, _, p_score = _umbrella_pattern_score(p_groups, trend_order)
                if p_score >= obs_score - 1e-12:
                    ge_count += 1
            pat_p = float((1 + ge_count) / (1 + permutations))
        else:
            pat_p = 1.0

        jt_pvals.append(jt_p)
        pat_pvals.append(pat_p)
        rows.append(
            {
                "feature_id": fid,
                "jt_statistic": jt_stat,
                "jt_z": jt_z,
                "jt_p_value": jt_p,
                "spearman_rho": rho,
                "spearman_p_value": sp_p,
                "best_pattern": best_pat,
                "best_peak_group": best_peak,
                "pattern_statistic": obs_score,
                "pattern_p_value": pat_p,
            }
        )

    jt_qvals = _bh_adjust(jt_pvals)
    pat_qvals = _bh_adjust(pat_pvals)
    for row, jq, pq in zip(rows, jt_qvals, pat_qvals):
        row["jt_q_value"] = jq
        row["below_alpha_jt"] = jq <= alpha
        row["pattern_q_value"] = pq
        row["below_alpha_pattern"] = pq <= alpha

    return pd.DataFrame(rows).set_index("feature_id").sort_values(
        by=["pattern_q_value", "jt_q_value", "pattern_p_value"],
        ascending=[True, True, True],
    )


def _run_ancombc_table(
    filtered_counts: pd.DataFrame,
    meta: pd.DataFrame,
    *,
    group_col: str,
    reference: str,
    target_level: str,
    covariate_types: dict[str, str],
    pseudocount: float,
    alpha: float,
    p_adjust: str,
    sensitivity: bool,
    global_test: bool,
    pairwise: bool,
    dunnett: bool,
    trend_order: list[str] | None,
    bootstraps: int,
    permutations: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, pd.DataFrame]]:
    from skbio.stats.composition import ancombc, struc_zero

    # skbio expects (samples x features)
    T = filtered_counts.T.copy()
    ordered_levels = [reference, target_level] + [
        lv for lv in sorted(meta[group_col].astype(str).unique())
        if lv not in (reference, target_level)
    ]
    m_work = _ancombc_metadata(meta, group_col, ordered_levels, covariate_types, ordered=False)
    formula = " + ".join(m_work.columns)
    contrast_key = f"grp[T.{target_level}]"

    any_multigroup = bool(global_test or pairwise or dunnett or trend_order)
    ancom_kwargs: dict[str, Any] = {
        "formula": formula,
        "alpha": alpha,
        "p_adjust": p_adjust,
    }
    if any_multigroup:
        ancom_kwargs["grouping"] = "grp"

    res_obj = ancombc(T + pseudocount, m_work, **ancom_kwargs)
    rdf = res_obj.result
    cov_levels = list(rdf.index.get_level_values("Covariate").unique())
    if contrast_key not in cov_levels:
        raise DiffAbundRefused(
            f"contraste '{group_col}[T.{target_level}]' não encontrado na saída do ANCOM-BC (disponíveis: {cov_levels})"
        )
    sub = rdf.xs(contrast_key, level="Covariate").copy()

    sz = struc_zero(T, m_work, "grp")
    sz_any = sz.any(axis=1)

    out = pd.DataFrame(index=sub.index)
    out.index.name = "feature_id"
    out["effect_size"] = sub["Log(FC)"].astype(float)
    out["se"] = sub["SE"].astype(float)
    out["statistic"] = sub["W"].astype(float)
    out["p_value"] = sub["pvalue"].astype(float)
    out["q_value"] = sub["qvalue"].astype(float)
    out["below_alpha"] = out["q_value"] <= alpha
    out["direction"] = [_direction(v) for v in out["effect_size"]]
    out["structural_zero"] = [bool(sz_any.get(fid, False)) for fid in out.index]

    sens_info: dict[str, Any] = {"enabled": False}
    if sensitivity:
        sens_below = pd.DataFrame(index=out.index)
        sens_dir = pd.DataFrame(index=out.index)
        for pc in SENSITIVITY_PSEUDOCOUNTS:
            sr = ancombc(T + pc, m_work, formula=formula, alpha=alpha, p_adjust=p_adjust).result
            ssub = sr.xs(contrast_key, level="Covariate").reindex(out.index)
            sens_below[str(pc)] = ssub["qvalue"].astype(float) <= alpha
            sens_dir[str(pc)] = [_direction(float(v)) for v in ssub["Log(FC)"]]
        all_below = sens_below.all(axis=1)
        same_dir = sens_dir.nunique(axis=1) == 1
        pass_sens = all_below & same_dir
        out["pseudocount_sensitivity_consistent"] = pass_sens.to_numpy(dtype=bool)
        sens_info = {
            "enabled": True,
            "pseudocounts": list(SENSITIVITY_PSEUDOCOUNTS),
            "consistent_below_alpha_count": int(pass_sens.sum()),
        }

    mg_tables: dict[str, pd.DataFrame] = {}
    mg_meta: dict[str, Any] = {}

    if global_test:
        gdf = res_obj.global_test(alpha=alpha, p_adjust=p_adjust)
        g_out = pd.DataFrame(index=gdf.index)
        g_out.index.name = "feature_id"
        g_out["statistic"] = gdf["W"].astype(float)
        g_out["df"] = len(ordered_levels) - 1
        g_out["p_value"] = gdf["pvalue"].astype(float)
        g_out["q_value"] = gdf["qvalue"].astype(float)
        g_out["below_alpha"] = g_out["q_value"] <= alpha
        g_out = g_out.sort_values(by=["q_value", "p_value"], ascending=[True, True])
        mg_tables["global"] = g_out
        mg_meta["global_test"] = {
            "test": "ancombc_global_wald",
            "groups": ordered_levels,
            "features_tested": len(g_out),
            "features_below_alpha": int(g_out["below_alpha"].sum()),
        }

    if pairwise:
        pdf = res_obj.pairwise_test(alpha=alpha, p_adjust=p_adjust).reset_index()
        p_rows = pd.DataFrame(
            {
                "feature_id": pdf["FeatureID"].astype(str),
                "contrast": pdf["Comparison"].astype(str).str.replace("grp[T.", f"{group_col}[T.", regex=False),
                "effect_size": pdf["Log(FC)"].astype(float),
                "se": pdf["SE"].astype(float),
                "statistic": pdf["W"].astype(float),
                "p_value": pdf["pvalue"].astype(float),
                "q_value": pdf["qvalue"].astype(float),
                "below_alpha": pdf["qvalue"].astype(float) <= alpha,
                "direction": [_direction(float(v)) for v in pdf["Log(FC)"]],
                "structural_zero": [bool(sz_any.get(fid, False)) for fid in pdf["FeatureID"]],
            }
        ).sort_values(by=["q_value", "p_value", "feature_id"], ascending=[True, True, True])
        mg_tables["pairwise"] = p_rows.set_index("feature_id")
        mg_meta["pairwise_test"] = {
            "test": "ancombc_pairwise_mdFDR",
            "contrasts_total": len(p_rows),
            "contrasts_below_alpha": int(p_rows["below_alpha"].sum()),
            "features_with_any_below_alpha": int(
                p_rows.loc[p_rows["below_alpha"], "feature_id"].nunique()
            ),
        }

    if dunnett:
        ddf = res_obj.dunnett_test(
            alpha=alpha, p_adjust=p_adjust, bootstraps=bootstraps, seed=seed
        ).reset_index()
        d_rows = pd.DataFrame(
            {
                "feature_id": ddf["FeatureID"].astype(str),
                "reference": reference,
                "contrast": ddf["Comparison"].astype(str).str.replace("grp[T.", f"{group_col}[T.", regex=False),
                "effect_size": ddf["Log(FC)"].astype(float),
                "se": ddf["SE"].astype(float),
                "statistic": ddf["W"].astype(float),
                "p_value": ddf["pvalue"].astype(float),
                "q_value": ddf["qvalue"].astype(float),
                "below_alpha": ddf["qvalue"].astype(float) <= alpha,
                "direction": [_direction(float(v)) for v in ddf["Log(FC)"]],
                "structural_zero": [bool(sz_any.get(fid, False)) for fid in ddf["FeatureID"]],
            }
        ).sort_values(by=["q_value", "p_value", "feature_id"], ascending=[True, True, True])
        mg_tables["dunnett"] = d_rows.set_index("feature_id")
        mg_meta["dunnett_test"] = {
            "test": "ancombc_dunnett_mdFDR",
            "reference": reference,
            "bootstraps": int(bootstraps),
            "seed": int(seed),
            "contrasts_total": len(d_rows),
            "contrasts_below_alpha": int(d_rows["below_alpha"].sum()),
            "features_with_any_below_alpha": int(
                d_rows.loc[d_rows["below_alpha"], "feature_id"].nunique()
            ),
        }

    if trend_order:
        trend_mask = meta[group_col].astype(str).isin(trend_order)
        trend_samples = [s for s in filtered_counts.columns if bool(trend_mask.loc[s])]
        m_trend = meta.loc[trend_samples].copy()
        m_trend_formula = _ancombc_metadata(m_trend, group_col, trend_order, covariate_types, ordered=True)
        T_trend = filtered_counts[trend_samples].T.copy()
        res_trend_obj = ancombc(
            T_trend + pseudocount,
            m_trend_formula,
            formula=formula,
            grouping="grp",
            alpha=alpha,
            p_adjust=p_adjust,
        )
        tdf = res_trend_obj.trend_test(
            alpha=alpha, p_adjust=p_adjust, bootstraps=bootstraps, seed=seed
        )
        # Supplement with non-parametric pattern descriptor on CLR
        _, clr_trend, _ = compute_clr(
            filtered_counts[trend_samples],
            min_prevalence=0.0,
            pseudocount=pseudocount,
            zero_method="pseudocount",
        )
        pat_df = _run_trend_clr_table(
            clr_trend,
            m_trend,
            group_col=group_col,
            trend_order=trend_order,
            alpha=alpha,
            permutations=permutations,
            seed=seed,
        )
        t_out = pd.DataFrame(index=tdf.index)
        t_out.index.name = "feature_id"
        t_out["ancombc_trend_w"] = tdf["W"].astype(float)
        t_out["ancombc_trend_p_value"] = tdf["pvalue"].astype(float)
        t_out["ancombc_trend_q_value"] = tdf["qvalue"].astype(float)
        t_out["below_alpha_ancombc_trend"] = t_out["ancombc_trend_q_value"] <= alpha
        for col in (
            "jt_statistic",
            "jt_z",
            "jt_p_value",
            "jt_q_value",
            "spearman_rho",
            "best_pattern",
            "best_peak_group",
            "pattern_statistic",
            "pattern_p_value",
            "pattern_q_value",
        ):
            t_out[col] = pat_df.reindex(t_out.index)[col]
        t_out = t_out.sort_values(
            by=["ancombc_trend_q_value", "ancombc_trend_p_value"], ascending=[True, True]
        )
        mg_tables["trend"] = t_out
        mg_meta["trend_test"] = {
            "test": "ancombc_constrained_trend_and_umbrella",
            "trend_order": list(trend_order),
            "bootstraps": int(bootstraps),
            "permutations": int(permutations),
            "seed": int(seed),
            "features_tested": len(t_out),
            "features_below_alpha": int(t_out["below_alpha_ancombc_trend"].sum()),
        }

    extra = {
        "formula": " + ".join([group_col, *covariate_types]),
        "contrast": f"{group_col}[T.{target_level}]",
        "covariate_types": covariate_types,
        "p_adjust": p_adjust,
        "structural_zero_count": int(out["structural_zero"].sum()),
        "sensitivity": sens_info,
        **({"multigroup": mg_meta} if mg_meta else {}),
    }
    return out, extra, mg_tables


def _run_clr_tables(
    filtered_counts: pd.DataFrame,
    meta: pd.DataFrame,
    *,
    method: str,
    group_col: str,
    reference: str,
    target_level: str,
    levels: list[str],
    pseudocount: float,
    alpha: float,
    global_test: bool,
    pairwise: bool,
    dunnett: bool,
    trend_order: list[str] | None,
    permutations: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, pd.DataFrame]]:
    _, clr_df, _ = compute_clr(
        filtered_counts,
        min_prevalence=0.0,
        pseudocount=pseudocount,
        zero_method="pseudocount",
    )
    gvals = meta[group_col].astype(str)
    grp_ids = {lv: [s for s in clr_df.columns if gvals.loc[s] == lv] for lv in levels}
    ref_ids = grp_ids[reference]
    tgt_ids = grp_ids[target_level]
    if len(ref_ids) < 2 or len(tgt_ids) < 2:
        raise DiffAbundRefused(
            f"cada grupo do contraste precisa de >= 2 amostras ({reference}={len(ref_ids)}, {target_level}={len(tgt_ids)})"
        )

    def _pair_stat(x_a: np.ndarray, x_b: np.ndarray) -> tuple[float, float, float, float]:
        diff_mean = float(np.mean(x_b) - np.mean(x_a))
        se = float(
            np.sqrt((np.var(x_b, ddof=1) / len(x_b)) + (np.var(x_a, ddof=1) / len(x_a)))
        )
        if method == "clr_mw":
            res = stats.mannwhitneyu(x_b, x_a, alternative="two-sided")
            return diff_mean, se, float(res.statistic), float(res.pvalue)
        res = stats.ttest_ind(x_b, x_a, equal_var=False)
        stat_v = float(res.statistic) if np.isfinite(res.statistic) else 0.0
        p_v = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
        return diff_mean, se, stat_v, p_v

    rows: list[dict[str, Any]] = []
    pvals: list[float] = []
    for fid in clr_df.index:
        x_ref = clr_df.loc[fid, ref_ids].to_numpy(dtype=float)
        x_tgt = clr_df.loc[fid, tgt_ids].to_numpy(dtype=float)
        diff_mean, se, stat_v, p_v = _pair_stat(x_ref, x_tgt)
        raw_ref_sum = float(filtered_counts.loc[fid, ref_ids].sum())
        raw_tgt_sum = float(filtered_counts.loc[fid, tgt_ids].sum())
        pvals.append(p_v)
        rows.append(
            {
                "feature_id": fid,
                "effect_size": diff_mean,
                "se": se,
                "statistic": stat_v,
                "p_value": p_v,
                "structural_zero": (raw_ref_sum == 0.0) or (raw_tgt_sum == 0.0),
            }
        )

    qvals = _bh_adjust(pvals)
    for row, qv in zip(rows, qvals):
        row["q_value"] = qv
        row["below_alpha"] = qv <= alpha
        row["direction"] = _direction(row["effect_size"])
    out = pd.DataFrame(rows).set_index("feature_id")

    mg_tables: dict[str, pd.DataFrame] = {}
    mg_meta: dict[str, Any] = {}

    if global_test or pairwise or dunnett:
        for lv in levels:
            if len(grp_ids[lv]) < 2:
                raise DiffAbundRefused(
                    f"testes multigrupo exigem >= 2 amostras por grupo ({lv}={len(grp_ids[lv])})"
                )

    if global_test:
        g_rows: list[dict[str, Any]] = []
        g_pvals: list[float] = []
        for fid in clr_df.index:
            arrays = [clr_df.loc[fid, grp_ids[lv]].to_numpy(dtype=float) for lv in levels]
            if method == "clr_mw":
                if np.allclose(np.concatenate(arrays), np.concatenate(arrays)[0]):
                    stat_v, p_v = 0.0, 1.0
                else:
                    res = stats.kruskal(*arrays)
                    stat_v = float(res.statistic) if np.isfinite(res.statistic) else 0.0
                    p_v = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
            else:
                if any(np.var(a, ddof=1) <= 1e-12 for a in arrays):
                    res = stats.f_oneway(*arrays)
                    stat_v = float(res.statistic) if np.isfinite(res.statistic) else 0.0
                    p_v = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
                else:
                    res = stats.alexandergovern(*arrays)
                    stat_v = float(res.statistic) if np.isfinite(res.statistic) else 0.0
                    p_v = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
            g_pvals.append(p_v)
            g_rows.append(
                {
                    "feature_id": fid,
                    "statistic": stat_v,
                    "df": len(levels) - 1,
                    "p_value": p_v,
                }
            )
        g_qvals = _bh_adjust(g_pvals)
        for row, qv in zip(g_rows, g_qvals):
            row["q_value"] = qv
            row["below_alpha"] = qv <= alpha
        g_df = pd.DataFrame(g_rows).set_index("feature_id").sort_values(
            by=["q_value", "p_value"], ascending=[True, True]
        )
        mg_tables["global"] = g_df
        mg_meta["global_test"] = {
            "test": "kruskal_wallis" if method == "clr_mw" else "alexander_govern_welch",
            "groups": levels,
            "features_tested": len(g_df),
            "features_below_alpha": int(g_df["below_alpha"].sum()),
        }

    if pairwise:
        pairs = list(combinations(levels, 2))
        pw_rows: list[dict[str, Any]] = []
        all_pvals: list[float] = []
        for fid in clr_df.index:
            feat_pvals: list[float] = []
            feat_rows: list[dict[str, Any]] = []
            for ga, gb in pairs:
                xa = clr_df.loc[fid, grp_ids[ga]].to_numpy(dtype=float)
                xb = clr_df.loc[fid, grp_ids[gb]].to_numpy(dtype=float)
                diff_m, se, st_v, p_v = _pair_stat(xa, xb)
                sz_flag = (
                    float(filtered_counts.loc[fid, grp_ids[ga]].sum()) == 0.0
                    or float(filtered_counts.loc[fid, grp_ids[gb]].sum()) == 0.0
                )
                feat_pvals.append(p_v)
                feat_rows.append(
                    {
                        "feature_id": fid,
                        "group_a": ga,
                        "group_b": gb,
                        "contrast": f"{gb}_vs_{ga}",
                        "effect_size": diff_m,
                        "se": se,
                        "statistic": st_v,
                        "p_value": p_v,
                        "direction": _direction(diff_m),
                        "structural_zero": sz_flag,
                    }
                )
            holm_p = _holm_adjust(feat_pvals)
            for r_item, hp in zip(feat_rows, holm_p):
                r_item["p_holm_within_feature"] = hp
                all_pvals.append(r_item["p_value"])
                pw_rows.append(r_item)
        global_q = _bh_adjust(all_pvals)
        for r_item, qv in zip(pw_rows, global_q):
            r_item["q_value"] = qv
            r_item["below_alpha"] = qv <= alpha
        pw_df = pd.DataFrame(pw_rows).sort_values(
            by=["q_value", "p_value", "feature_id"], ascending=[True, True, True]
        )
        mg_tables["pairwise"] = pw_df.set_index("feature_id")
        mg_meta["pairwise_test"] = {
            "test": f"{method}_pairwise_global_bh_and_holm",
            "pairs_per_feature": len(pairs),
            "contrasts_total": len(pw_df),
            "contrasts_below_alpha": int(pw_df["below_alpha"].sum()),
            "features_with_any_below_alpha": int(
                pw_df.loc[pw_df["below_alpha"], "feature_id"].nunique()
            ),
        }

    if dunnett:
        non_ref = [lv for lv in levels if lv != reference]
        dun_rows: list[dict[str, Any]] = []
        dun_pvals_for_bh: list[float] = []
        rng_dun = np.random.default_rng(seed)
        for fid in clr_df.index:
            x_ref = clr_df.loc[fid, ref_ids].to_numpy(dtype=float)
            raw_ref_sum = float(filtered_counts.loc[fid, ref_ids].sum())
            non_ref_arrays = [clr_df.loc[fid, grp_ids[lv]].to_numpy(dtype=float) for lv in non_ref]
            if method == "clr_welch":
                all_const = all(
                    np.var(a, ddof=1) <= 1e-12 for a in [x_ref, *non_ref_arrays]
                )
                if all_const:
                    dun_p = [1.0] * len(non_ref)
                    dun_stat = [0.0] * len(non_ref)
                else:
                    dres = stats.dunnett(*non_ref_arrays, control=x_ref, rng=rng_dun)
                    dun_p = [
                        float(v) if np.isfinite(v) else 1.0
                        for v in np.atleast_1d(dres.pvalue)
                    ]
                    dun_stat = [
                        float(v) if np.isfinite(v) else 0.0
                        for v in np.atleast_1d(dres.statistic)
                    ]
                for lv, arr, st_v, dp in zip(non_ref, non_ref_arrays, dun_stat, dun_p):
                    diff_m = float(np.mean(arr) - np.mean(x_ref))
                    se = float(
                        np.sqrt(
                            (np.var(arr, ddof=1) / len(arr)) + (np.var(x_ref, ddof=1) / len(x_ref))
                        )
                    )
                    sz_flag = (raw_ref_sum == 0.0) or (
                        float(filtered_counts.loc[fid, grp_ids[lv]].sum()) == 0.0
                    )
                    dun_pvals_for_bh.append(dp)
                    dun_rows.append(
                        {
                            "feature_id": fid,
                            "reference": reference,
                            "target_level": lv,
                            "contrast": f"{lv}_vs_{reference}",
                            "effect_size": diff_m,
                            "se": se,
                            "statistic": st_v,
                            "p_value": dp,
                            "direction": _direction(diff_m),
                            "structural_zero": sz_flag,
                        }
                    )
            else:
                raw_ps: list[float] = []
                tmp_rows: list[dict[str, Any]] = []
                for lv, arr in zip(non_ref, non_ref_arrays):
                    diff_m, se, st_v, p_v = _pair_stat(x_ref, arr)
                    sz_flag = (raw_ref_sum == 0.0) or (
                        float(filtered_counts.loc[fid, grp_ids[lv]].sum()) == 0.0
                    )
                    raw_ps.append(p_v)
                    tmp_rows.append(
                        {
                            "feature_id": fid,
                            "reference": reference,
                            "target_level": lv,
                            "contrast": f"{lv}_vs_{reference}",
                            "effect_size": diff_m,
                            "se": se,
                            "statistic": st_v,
                            "p_value_raw": p_v,
                            "direction": _direction(diff_m),
                            "structural_zero": sz_flag,
                        }
                    )
                holm_ps = _holm_adjust(raw_ps)
                for r_item, hp in zip(tmp_rows, holm_ps):
                    r_item["p_value"] = hp
                    dun_pvals_for_bh.append(hp)
                    dun_rows.append(r_item)

        dun_q = _bh_adjust(dun_pvals_for_bh)
        for r_item, qv in zip(dun_rows, dun_q):
            r_item["q_value"] = qv
            r_item["below_alpha"] = qv <= alpha
        dun_df = pd.DataFrame(dun_rows).sort_values(
            by=["q_value", "p_value", "feature_id"], ascending=[True, True, True]
        )
        mg_tables["dunnett"] = dun_df.set_index("feature_id")
        mg_meta["dunnett_test"] = {
            "test": "scipy_dunnett_and_bh" if method == "clr_welch" else "clr_mw_holm_and_bh",
            "reference": reference,
            "seed": int(seed),
            "contrasts_total": len(dun_df),
            "contrasts_below_alpha": int(dun_df["below_alpha"].sum()),
            "features_with_any_below_alpha": int(
                dun_df.loc[dun_df["below_alpha"], "feature_id"].nunique()
            ),
        }

    if trend_order:
        trend_mask = meta[group_col].astype(str).isin(trend_order)
        trend_samples = [s for s in clr_df.columns if bool(trend_mask.loc[s])]
        t_df = _run_trend_clr_table(
            clr_df[trend_samples],
            meta.loc[trend_samples],
            group_col=group_col,
            trend_order=trend_order,
            alpha=alpha,
            permutations=permutations,
            seed=seed,
        )
        mg_tables["trend"] = t_df
        mg_meta["trend_test"] = {
            "test": "jonckheere_terpstra_and_mack_wolfe_umbrella",
            "trend_order": list(trend_order),
            "permutations": int(permutations),
            "seed": int(seed),
            "features_tested": len(t_df),
            "features_below_alpha_jt": int(t_df["below_alpha_jt"].sum()),
            "features_below_alpha_pattern": int(t_df["below_alpha_pattern"].sum()),
        }

    extra = {
        "contrast": f"{target_level}_vs_{reference}",
        "p_adjust": "bh",
        "structural_zero_count": int(out["structural_zero"].sum()),
        "sensitivity": {"enabled": False},
        **({"multigroup": mg_meta} if mg_meta else {}),
    }
    return out, extra, mg_tables


def run_diff_abund(
    ws: Workspace,
    *,
    table_path: Path,
    metadata_path: Path,
    group_col: str = "diagnosis",
    reference: str | None = None,
    target_level: str | None = None,
    covariates: list[str] | None = None,
    categorical_covariates: list[str] | None = None,
    method: str = "ancombc",
    min_prevalence: float = 0.0,
    pseudocount: float = 1.0,
    alpha: float = 0.05,
    p_adjust: str = "bh",
    sensitivity: bool = False,
    global_test: bool = False,
    pairwise: bool = False,
    dunnett: bool = False,
    trend_order: list[str] | None = None,
    bootstraps: int = 100,
    permutations: int = 199,
    seed: int = 42,
    samples_as_rows: bool = False,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Run compositional differential abundance, write TSV + JSON, and log to ledger."""
    prefix = safe_prefix(prefix, DiffAbundRefused)
    if method not in DA_METHODS:
        raise DiffAbundRefused(f"método inválido: {method}; aceitos: {', '.join(DA_METHODS)}")
    if not metadata_path.exists():
        raise DiffAbundRefused(f"arquivo de metadados não encontrado: {metadata_path}")
    if not (0.0 < alpha < 1.0):
        raise DiffAbundRefused("alpha precisa estar entre 0 e 1")
    if not (0.0 < pseudocount < float("inf")):
        raise DiffAbundRefused("pseudocount precisa ser > 0")
    if bootstraps < 10:
        raise DiffAbundRefused("bootstraps precisa ser >= 10")
    if permutations < 19:
        raise DiffAbundRefused("permutations precisa ser >= 19")

    try:
        counts_df = load_feature_table(table_path, samples_as_rows=samples_as_rows)
    except CompositionalRefused as exc:
        raise DiffAbundRefused(str(exc)) from None

    meta_df = read_metadata(metadata_path, DiffAbundRefused)
    if meta_df.empty:
        raise DiffAbundRefused("metadados vazios")
    id_col = next(
        (c for c in ("sample", "ID", "sample_id", "sample-id") if c in meta_df.columns),
        meta_df.columns[0],
    )
    meta_df[id_col] = meta_df[id_col].astype(str)
    refuse_duplicate_ids(meta_df[id_col], DiffAbundRefused)
    meta_df = meta_df.set_index(id_col)

    covs = list(dict.fromkeys(covariates or []))
    if covs and method != "ancombc":
        raise DiffAbundRefused(f"covariates só vale para method=ancombc; {method} não ajusta por covariáveis")
    if group_col in covs:
        raise DiffAbundRefused(f"'{group_col}' está em group_col e em covariates")
    categorical = list(dict.fromkeys(categorical_covariates or []))
    unknown_cat = [c for c in categorical if c not in covs]
    if unknown_cat:
        raise DiffAbundRefused(f"categorical_covariates fora de covariates: {unknown_cat}")
    req_cols = [group_col, *covs]
    for col in req_cols:
        if col not in meta_df.columns:
            raise DiffAbundRefused(f"coluna '{col}' ausente em {metadata_path}")

    common = [s for s in counts_df.columns if s in meta_df.index]
    if len(common) < 4:
        raise DiffAbundRefused("menos de 4 amostras em comum entre tabela e metadados")

    aligned_meta = meta_df.loc[common, req_cols].copy()
    bad_mask = np.zeros(len(common), dtype=bool)
    for col in req_cols:
        bad_mask |= _is_missing_series(aligned_meta[col])
    dropped_samples = [s for s, b in zip(common, bad_mask) if b]
    kept_samples = [s for s, b in zip(common, bad_mask) if not b]
    if len(kept_samples) < 4:
        raise DiffAbundRefused("menos de 4 amostras válidas após remover valores ausentes")

    aligned_meta = aligned_meta.loc[kept_samples]
    levels = sorted(aligned_meta[group_col].astype(str).unique().tolist())
    if len(levels) < 2:
        raise DiffAbundRefused(f"coluna '{group_col}' precisa de pelo menos 2 grupos distintos")

    clean_trend: list[str] | None = None
    if trend_order is not None:
        clean_trend = [str(x).strip() for x in trend_order if str(x).strip()]
        if len(clean_trend) < 3:
            raise DiffAbundRefused("trend_order precisa de pelo menos 3 grupos ordenados distintos")
        if len(set(clean_trend)) != len(clean_trend):
            raise DiffAbundRefused(f"trend_order contém grupos duplicados: {clean_trend}")
        unknown_trend = [lv for lv in clean_trend if lv not in levels]
        if unknown_trend:
            raise DiffAbundRefused(
                f"grupos de trend_order ausentes em '{group_col}': {unknown_trend} (disponíveis: {levels})"
            )

    any_multigroup = bool(global_test or pairwise or dunnett or clean_trend)
    if any_multigroup and len(levels) < 3:
        raise DiffAbundRefused(
            f"testes multigrupo exigem pelo menos 3 grupos distintos em '{group_col}' (encontrados: {levels})"
        )

    ref_lv = reference if reference is not None else levels[0]
    if ref_lv not in levels:
        raise DiffAbundRefused(f"nível de referência '{ref_lv}' ausente em '{group_col}' ({levels})")
    other_levels = [lv for lv in levels if lv != ref_lv]
    tgt_lv = target_level if target_level is not None else other_levels[0]
    if tgt_lv not in levels or tgt_lv == ref_lv:
        raise DiffAbundRefused(f"nível alvo '{tgt_lv}' inválido para referência '{ref_lv}' ({levels})")

    # For two-group CLR tests without multi-group flags, restrict samples to (ref_lv, tgt_lv)
    if method in ("clr_mw", "clr_welch") and not any_multigroup:
        mask_pair = aligned_meta[group_col].astype(str).isin([ref_lv, tgt_lv])
        kept_samples = [s for s in kept_samples if bool(mask_pair.loc[s])]
        aligned_meta = aligned_meta.loc[kept_samples]

    sub_counts = counts_df[kept_samples]
    try:
        filtered, _, filt_stats = compute_clr(
            sub_counts,
            min_prevalence=min_prevalence,
            pseudocount=pseudocount,
            zero_method="pseudocount",
        )
    except CompositionalRefused as exc:
        raise DiffAbundRefused(str(exc)) from None

    if method == "ancombc":
        res_df, extra, mg_tables = _run_ancombc_table(
            filtered,
            aligned_meta,
            group_col=group_col,
            reference=ref_lv,
            target_level=tgt_lv,
            covariate_types=_covariate_types(aligned_meta, covs, categorical),
            pseudocount=pseudocount,
            alpha=alpha,
            p_adjust=p_adjust,
            sensitivity=sensitivity,
            global_test=global_test,
            pairwise=pairwise,
            dunnett=dunnett,
            trend_order=clean_trend,
            bootstraps=bootstraps,
            permutations=permutations,
            seed=seed,
        )
    else:
        res_df, extra, mg_tables = _run_clr_tables(
            filtered,
            aligned_meta,
            method=method,
            group_col=group_col,
            reference=ref_lv,
            target_level=tgt_lv,
            levels=levels,
            pseudocount=pseudocount,
            alpha=alpha,
            global_test=global_test,
            pairwise=pairwise,
            dunnett=dunnett,
            trend_order=clean_trend,
            permutations=permutations,
            seed=seed,
        )

    res_df = res_df.sort_values(by=["q_value", "p_value"], ascending=[True, True])
    out_pfx = prefix or f"diff_abund_{method}"
    tsv_path = ws.metrics_dir / f"{out_pfx}.tsv"
    tsv_sha = write_text_atomic(tsv_path, res_df.to_csv(sep="\t", index_label="feature_id"))

    mg_artifacts: dict[str, dict[str, str]] = {}
    for mg_name, mg_df in mg_tables.items():
        mg_path = ws.metrics_dir / f"{out_pfx}_{mg_name}.tsv"
        mg_sha = write_text_atomic(mg_path, mg_df.to_csv(sep="\t", index_label="feature_id"))
        mg_artifacts[mg_name] = {"path": str(mg_path), "sha256": mg_sha}
        if "multigroup" in extra and f"{mg_name}_test" in extra["multigroup"]:
            extra["multigroup"][f"{mg_name}_test"]["results_table"] = mg_artifacts[mg_name]

    below_count = int(res_df["below_alpha"].sum())
    up_count = int(((res_df["below_alpha"]) & (res_df["direction"] == "up")).sum())
    down_count = int(((res_df["below_alpha"]) & (res_df["direction"] == "down")).sum())

    sources = {
        "table": {"path": str(table_path), "sha256": sha256_file(table_path)},
        "metadata": {"path": str(metadata_path), "sha256": sha256_file(metadata_path)},
    }
    out_path = ws.metrics_dir / f"{out_pfx}.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "prefix": out_pfx,
        "method": method,
        "group_col": group_col,
        "groups": levels,
        "reference": ref_lv,
        "target_level": tgt_lv,
        "covariates": covs,
        "min_prevalence": float(min_prevalence),
        "pseudocount": float(pseudocount),
        "alpha": float(alpha),
        "seed": int(seed),
        "samples_used": len(kept_samples),
        "dropped_missing_samples": dropped_samples,
        "taxa_before_filter": filt_stats["taxa_before"],
        "taxa_tested": len(res_df),
        "features_below_alpha": below_count,
        "features_up_below_alpha": up_count,
        "features_down_below_alpha": down_count,
        **extra,
        "sources": sources,
        "results_table": {"path": str(tsv_path), "sha256": tsv_sha},
        **({"multigroup_tables": mg_artifacts} if mg_artifacts else {}),
    }
    out_sha = write_json_atomic(out_path, payload)

    ledger_data: dict[str, Any] = {
        "run": out_pfx,
        "method": method,
        "group_col": group_col,
        "groups": levels,
        "reference": ref_lv,
        "target_level": tgt_lv,
        "covariates": covs,
        "min_prevalence": float(min_prevalence),
        "pseudocount": float(pseudocount),
        "alpha": float(alpha),
        "seed": int(seed),
        "taxa_tested": len(res_df),
        "features_below_alpha": below_count,
        "sources": sources,
        "results_table": payload["results_table"],
        "output": {"path": str(out_path), "sha256": out_sha},
    }
    if mg_artifacts:
        ledger_data["multigroup_tables"] = mg_artifacts
        ledger_data["multigroup_tests"] = sorted(mg_artifacts.keys())

    ws.ledger.append("diff_abund_recorded", ledger_data)
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        **payload,
    }
