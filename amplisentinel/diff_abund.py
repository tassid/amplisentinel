"""Compositional differential abundance (`ancombc`, `clr_mw`, `clr_welch`).

`amplisentinel diff-abund` runs differential abundance on a feature count table
and sample metadata using researcher-declared prevalence filtering (`>=`),
explicit reference group level, and one of:
- `ancombc`: scikit-bio ANCOM-BC with optional covariate formula adjustment
  (for example `--covariates study`), structural-zero reporting (`struc_zero`),
  and optional pseudocount sensitivity check (`0.1`, `0.5`, `1.0`).
- `clr_mw`: CLR transformation + two-sided Mann-Whitney U test + BH FDR.
- `clr_welch`: CLR transformation + Welch's t-test + BH FDR.

Outputs standardized TSV (`feature_id`, `effect_size`, `se`, `statistic`,
`p_value`, `q_value`, `below_alpha`, `direction`, `structural_zero`) ready for
`amplisentinel da-consensus`. Numbers only, no opinions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .between import _is_missing_series
from .common import sha256_file, utc_iso, write_json_atomic, write_text_atomic
from .compositional import CompositionalRefused, compute_clr, load_feature_table
from .permdisp import _bh_adjust
from .workspace import Workspace

DA_METHODS = ("ancombc", "clr_mw", "clr_welch")
SENSITIVITY_PSEUDOCOUNTS = (0.1, 0.5, 1.0)


class DiffAbundRefused(Exception):
    """Differential abundance calculation could not start."""


def _direction(val: float) -> str:
    if val > 0:
        return "up"
    if val < 0:
        return "down"
    return "zero"


def _run_ancombc_table(
    filtered_counts: pd.DataFrame,
    meta: pd.DataFrame,
    *,
    group_col: str,
    reference: str,
    target_level: str,
    covariates: list[str],
    pseudocount: float,
    alpha: float,
    p_adjust: str,
    sensitivity: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    from skbio.stats.composition import ancombc, struc_zero

    # skbio expects (samples x features)
    T = filtered_counts.T.copy()
    ordered_levels = [reference, target_level] + [
        lv for lv in sorted(meta[group_col].astype(str).unique())
        if lv not in (reference, target_level)
    ]
    m_work = meta.copy()
    m_work[group_col] = pd.Categorical(m_work[group_col].astype(str), categories=ordered_levels, ordered=False)
    for cov in covariates:
        m_work[cov] = m_work[cov].astype(str)

    formula_terms = [group_col, *covariates]
    formula = " + ".join(formula_terms)
    contrast_key = f"{group_col}[T.{target_level}]"

    res_obj = ancombc(T + pseudocount, m_work, formula=formula, alpha=alpha, p_adjust=p_adjust)
    rdf = res_obj.result
    cov_levels = list(rdf.index.get_level_values("Covariate").unique())
    if contrast_key not in cov_levels:
        raise DiffAbundRefused(
            f"contraste '{contrast_key}' não encontrado na saída do ANCOM-BC (disponíveis: {cov_levels})"
        )
    sub = rdf.xs(contrast_key, level="Covariate").copy()

    sz = struc_zero(T, m_work, group_col)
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

    extra = {
        "formula": formula,
        "contrast": contrast_key,
        "p_adjust": p_adjust,
        "structural_zero_count": int(out["structural_zero"].sum()),
        "sensitivity": sens_info,
    }
    return out, extra


def _run_clr_two_group(
    filtered_counts: pd.DataFrame,
    meta: pd.DataFrame,
    *,
    method: str,
    group_col: str,
    reference: str,
    target_level: str,
    pseudocount: float,
    alpha: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    _, clr_df, _ = compute_clr(
        filtered_counts,
        min_prevalence=0.0,
        pseudocount=pseudocount,
        zero_method="pseudocount",
    )
    gvals = meta[group_col].astype(str)
    ref_ids = [s for s in clr_df.columns if gvals.loc[s] == reference]
    tgt_ids = [s for s in clr_df.columns if gvals.loc[s] == target_level]
    if len(ref_ids) < 2 or len(tgt_ids) < 2:
        raise DiffAbundRefused(
            f"cada grupo do contraste precisa de >= 2 amostras ({reference}={len(ref_ids)}, {target_level}={len(tgt_ids)})"
        )

    rows: list[dict[str, Any]] = []
    pvals: list[float] = []
    for fid in clr_df.index:
        x_ref = clr_df.loc[fid, ref_ids].to_numpy(dtype=float)
        x_tgt = clr_df.loc[fid, tgt_ids].to_numpy(dtype=float)
        diff_mean = float(np.mean(x_tgt) - np.mean(x_ref))
        se = float(
            np.sqrt(
                (np.var(x_tgt, ddof=1) / len(x_tgt)) + (np.var(x_ref, ddof=1) / len(x_ref))
            )
        )
        if method == "clr_mw":
            res = stats.mannwhitneyu(x_tgt, x_ref, alternative="two-sided")
            stat_v = float(res.statistic)
            p_v = float(res.pvalue)
        else:
            res = stats.ttest_ind(x_tgt, x_ref, equal_var=False)
            stat_v = float(res.statistic) if np.isfinite(res.statistic) else 0.0
            p_v = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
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
    extra = {
        "contrast": f"{target_level}_vs_{reference}",
        "p_adjust": "bh",
        "structural_zero_count": int(out["structural_zero"].sum()),
        "sensitivity": {"enabled": False},
    }
    return out, extra


def run_diff_abund(
    ws: Workspace,
    *,
    table_path: Path,
    metadata_path: Path,
    group_col: str = "diagnosis",
    reference: str | None = None,
    target_level: str | None = None,
    covariates: list[str] | None = None,
    method: str = "ancombc",
    min_prevalence: float = 0.0,
    pseudocount: float = 1.0,
    alpha: float = 0.05,
    p_adjust: str = "bh",
    sensitivity: bool = False,
    samples_as_rows: bool = False,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Run compositional differential abundance, write TSV + JSON, and log to ledger."""
    if method not in DA_METHODS:
        raise DiffAbundRefused(f"método inválido: {method}; aceitos: {', '.join(DA_METHODS)}")
    if not metadata_path.exists():
        raise DiffAbundRefused(f"arquivo de metadados não encontrado: {metadata_path}")
    if not (0.0 < alpha < 1.0):
        raise DiffAbundRefused("alpha precisa estar entre 0 e 1")
    if pseudocount <= 0.0:
        raise DiffAbundRefused("pseudocount precisa ser > 0")

    try:
        counts_df = load_feature_table(table_path, samples_as_rows=samples_as_rows)
    except CompositionalRefused as exc:
        raise DiffAbundRefused(str(exc)) from None

    meta_df = pd.read_csv(metadata_path, sep="\t")
    if meta_df.empty:
        raise DiffAbundRefused("metadados vazios")
    id_col = next((c for c in ("sample", "ID", "sample_id", "sample-id") if c in meta_df.columns), meta_df.columns[0])
    meta_df[id_col] = meta_df[id_col].astype(str)
    meta_df = meta_df.set_index(id_col)

    covs = list(dict.fromkeys(covariates or []))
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

    ref_lv = reference if reference is not None else levels[0]
    if ref_lv not in levels:
        raise DiffAbundRefused(f"nível de referência '{ref_lv}' ausente em '{group_col}' ({levels})")
    other_levels = [lv for lv in levels if lv != ref_lv]
    tgt_lv = target_level if target_level is not None else other_levels[0]
    if tgt_lv not in levels or tgt_lv == ref_lv:
        raise DiffAbundRefused(f"nível alvo '{tgt_lv}' inválido para referência '{ref_lv}' ({levels})")

    # For two-group CLR tests, restrict samples to (ref_lv, tgt_lv)
    if method in ("clr_mw", "clr_welch"):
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
        res_df, extra = _run_ancombc_table(
            filtered,
            aligned_meta,
            group_col=group_col,
            reference=ref_lv,
            target_level=tgt_lv,
            covariates=covs,
            pseudocount=pseudocount,
            alpha=alpha,
            p_adjust=p_adjust,
            sensitivity=sensitivity,
        )
    else:
        res_df, extra = _run_clr_two_group(
            filtered,
            aligned_meta,
            method=method,
            group_col=group_col,
            reference=ref_lv,
            target_level=tgt_lv,
            pseudocount=pseudocount,
            alpha=alpha,
        )

    res_df = res_df.sort_values(by=["q_value", "p_value"], ascending=[True, True])
    out_pfx = prefix or f"diff_abund_{method}"
    tsv_path = ws.metrics_dir / f"{out_pfx}.tsv"
    tsv_sha = write_text_atomic(tsv_path, res_df.to_csv(sep="\t", index_label="feature_id"))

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
        "reference": ref_lv,
        "target_level": tgt_lv,
        "covariates": covs,
        "min_prevalence": float(min_prevalence),
        "pseudocount": float(pseudocount),
        "alpha": float(alpha),
        "samples_used": len(kept_samples),
        "dropped_missing_samples": dropped_samples,
        "taxa_before_filter": filt_stats["taxa_before"],
        "taxa_tested": int(len(res_df)),
        "features_below_alpha": below_count,
        "features_up_below_alpha": up_count,
        "features_down_below_alpha": down_count,
        **extra,
        "sources": sources,
        "results_table": {"path": str(tsv_path), "sha256": tsv_sha},
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "diff_abund_recorded",
        {
            "run": out_pfx,
            "method": method,
            "group_col": group_col,
            "reference": ref_lv,
            "target_level": tgt_lv,
            "covariates": covs,
            "min_prevalence": float(min_prevalence),
            "pseudocount": float(pseudocount),
            "alpha": float(alpha),
            "taxa_tested": int(len(res_df)),
            "features_below_alpha": below_count,
            "sources": sources,
            "results_table": payload["results_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        **payload,
    }
