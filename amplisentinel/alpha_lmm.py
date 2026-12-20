"""Mixed-effects alpha diversity Likelihood Ratio Test (`amplisentinel alpha-lmm`).

Fits linear mixed-effects models with a random intercept per project/study group:
    null: y ~ 1 + (1 | group)
    full: y ~ predictor + (1 | group)

Both models are fitted by Maximum Likelihood (`reml=False`) so fixed-effect
log-likelihoods are directly comparable via the chi-squared likelihood ratio test
(2 * (llf_full - llf_null), df = delta fixed parameters). Benjamini-Hochberg FDR
is applied across all testable (metric, predictor) pairs.

Data only: reports LRT statistics, p-values, BH q-values, fixed-effect coefficients,
random-intercept variance, residual variance, ICC, AIC/BIC, and convergence status.
Never recommends models, thresholds, or interpretations.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .common import read_tsv, sha256_file, utc_iso, write_json_atomic, write_text_atomic
from .workspace import Workspace


class AlphaLmmRefused(Exception):
    pass


def _read_metadata(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise AlphaLmmRefused(f"arquivo de metadados não encontrado: {path}")
    sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    df = read_tsv(path, AlphaLmmRefused, sep=sep, dtype=str, keep_default_na=True)
    if df.empty or len(df.columns) < 2:
        raise AlphaLmmRefused(f"metadados vazios ou sem colunas suficientes: {path}")
    first_col = df.columns[0]
    mask_q2 = df[first_col].astype(str).str.strip().str.startswith("#q2:")
    df = df.loc[~mask_q2].copy()
    df[first_col] = df[first_col].astype(str).str.strip()
    df = df.set_index(first_col)
    if df.index.has_duplicates:
        raise AlphaLmmRefused("IDs de amostra duplicados nos metadados")
    return df


def _read_alpha_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise AlphaLmmRefused(f"tabela de diversidade alfa não encontrada: {path}")
    sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    df = read_tsv(path, AlphaLmmRefused, sep=sep)
    if df.empty or len(df.columns) < 2:
        raise AlphaLmmRefused(f"tabela alfa vazia ou inválida: {path}")
    id_col = df.columns[0]
    df[id_col] = df[id_col].astype(str).str.strip()
    df = df.set_index(id_col)
    if df.index.has_duplicates:
        raise AlphaLmmRefused("IDs de amostra duplicados na tabela alfa")
    return df


def _select_metric_cols(df: pd.DataFrame, requested: list[str] | None) -> list[str]:
    if requested:
        missing = [c for c in requested if c not in df.columns]
        if missing:
            raise AlphaLmmRefused(f"métricas alfa ausentes na tabela: {', '.join(missing)}")
        return list(requested)
    mean_cols = [c for c in df.columns if c.endswith("_mean")]
    if mean_cols:
        return mean_cols
    skip = {"raw_depth", "rarefied_depth", "depth", "reads"}
    numeric_cols = []
    for c in df.columns:
        if c in skip:
            continue
        vals = pd.to_numeric(df[c], errors="coerce")
        if vals.notna().sum() >= 4:
            numeric_cols.append(c)
    if not numeric_cols:
        raise AlphaLmmRefused("nenhuma coluna numérica de diversidade alfa encontrada")
    return numeric_cols


def _bh_adjust(pvals: list[float | None]) -> list[float | None]:
    valid = [(i, float(p)) for i, p in enumerate(pvals) if p is not None and np.isfinite(p)]
    out: list[float | None] = [None] * len(pvals)
    if not valid:
        return out
    m = len(valid)
    valid.sort(key=lambda pair: pair[1])
    q_vals = [0.0] * m
    running = 1.0
    for rank_rev in range(m - 1, -1, -1):
        rank = rank_rev + 1
        p = valid[rank_rev][1]
        running = min(running, p * m / rank)
        q_vals[rank_rev] = min(1.0, max(0.0, running))
    for (orig_idx, _), qv in zip(valid, q_vals):
        out[orig_idx] = round(float(qv), 6)
    return out


def _is_numeric_series(series: pd.Series, declared_numeric: set[str], col_name: str) -> bool:
    if col_name in declared_numeric:
        return True
    cleaned = series.dropna().astype(str).str.strip()
    cleaned = cleaned[cleaned != ""]
    if cleaned.empty:
        return False
    nums = pd.to_numeric(cleaned, errors="coerce")
    if nums.isna().any():
        return False
    return int(nums.nunique()) > 2


def fit_alpha_lmm_pair(
    alpha_vals: pd.Series,
    pred_vals: pd.Series,
    group_vals: pd.Series,
    *,
    metric_name: str,
    predictor_name: str,
    is_numeric: bool,
    standardize: bool = True,
) -> dict[str, Any]:
    """Fit null vs full random-intercept LMM by ML and compute LRT for one (metric, predictor)."""
    import statsmodels.formula.api as smf

    y_num = pd.to_numeric(alpha_vals, errors="coerce")
    g_clean = group_vals.astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan})

    if is_numeric:
        x_clean = pd.to_numeric(pred_vals, errors="coerce")
    else:
        x_clean = pred_vals.astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan})

    # Use patsy-safe column names (avoid C, Q, I collisions)
    sub = pd.DataFrame({"y_val": y_num, "x_val": x_clean, "g_val": g_clean}).dropna()
    n_samples = len(sub)
    n_groups = int(sub["g_val"].nunique()) if n_samples else 0

    base = {
        "metric": metric_name,
        "predictor": predictor_name,
        "predictor_type": "numeric" if is_numeric else "categorical",
        "standardized": bool(standardize),
        "n_samples": n_samples,
        "n_groups": n_groups,
        "n_groups_with_variation": 0,
        "predictor_levels": int(sub["x_val"].nunique()) if n_samples else 0,
        "testable": False,
        "reason": None,
        "converged_null": None,
        "converged_full": None,
        "llf_null": None,
        "llf_full": None,
        "lrt_stat": None,
        "df": None,
        "p_value": None,
        "q_value_bh": None,
        "random_intercept_var": None,
        "residual_var": None,
        "icc": None,
        "aic_null": None,
        "aic_full": None,
        "bic_null": None,
        "bic_full": None,
        "fixed_effects": {},
    }

    if n_samples < 4 or n_groups < 2:
        base["reason"] = "amostras (< 4) ou grupos aleatórios (< 2) insuficientes após remover ausentes"
        return base

    per_group_nunique = sub.groupby("g_val")["x_val"].nunique()
    n_groups_var = int((per_group_nunique >= 2).sum())
    base["n_groups_with_variation"] = n_groups_var
    if n_groups_var < 1:
        base["reason"] = "preditor não varia dentro de nenhum grupo aleatório"
        return base

    if float(sub["y_val"].std(ddof=1)) <= 1e-12:
        base["reason"] = "variável resposta constante (variância zero)"
        return base

    if is_numeric and float(sub["x_val"].std(ddof=1)) <= 1e-12:
        base["reason"] = "preditor numérico constante (variância zero)"
        return base

    if standardize:
        sub["y_val"] = (sub["y_val"] - sub["y_val"].mean()) / sub["y_val"].std(ddof=1)
        if is_numeric:
            sub["x_val"] = (sub["x_val"] - sub["x_val"].mean()) / sub["x_val"].std(ddof=1)

    formula_full = "y_val ~ x_val" if is_numeric else "y_val ~ C(x_val)"

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m0 = smf.mixedlm("y_val ~ 1", sub, groups=sub["g_val"]).fit(reml=False, method="lbfgs")
            m1 = smf.mixedlm(formula_full, sub, groups=sub["g_val"]).fit(reml=False, method="lbfgs")
    except Exception as exc:  # noqa: BLE001 (record literal solver error)
        base["reason"] = f"falha no ajuste ML: {type(exc).__name__}: {exc}"
        return base

    llf0 = float(m0.llf)
    llf1 = float(m1.llf)
    df_diff = int(len(m1.fe_params) - len(m0.fe_params))
    if not (np.isfinite(llf0) and np.isfinite(llf1)) or df_diff < 1:
        base["reason"] = "log-verossimilhança não finita ou graus de liberdade inválidos"
        return base

    lrt = max(2.0 * (llf1 - llf0), 0.0)
    pval = float(stats.chi2.sf(lrt, df_diff))
    re_var = float(m1.cov_re.iloc[0, 0]) if m1.cov_re.size else 0.0
    res_var = float(m1.scale)
    denom = re_var + res_var
    icc = (re_var / denom) if denom > 1e-15 else 0.0

    fe: dict[str, dict[str, float | None]] = {}
    for pname in m1.fe_params.index:
        coef = float(m1.fe_params[pname])
        se = float(m1.bse_fe[pname]) if pname in m1.bse_fe.index else float("nan")
        zval = float(m1.tvalues[pname]) if pname in m1.tvalues.index else float("nan")
        fp = float(m1.pvalues[pname]) if pname in m1.pvalues.index else float("nan")
        fe[str(pname)] = {
            "coef": round(coef, 6) if np.isfinite(coef) else None,
            "se": round(se, 6) if np.isfinite(se) else None,
            "z": round(zval, 6) if np.isfinite(zval) else None,
            "p_value": round(fp, 6) if np.isfinite(fp) else None,
        }

    base.update(
        {
            "testable": True,
            "converged_null": bool(getattr(m0, "converged", True)),
            "converged_full": bool(getattr(m1, "converged", True)),
            "llf_null": round(llf0, 6),
            "llf_full": round(llf1, 6),
            "lrt_stat": round(float(lrt), 6),
            "df": df_diff,
            "p_value": round(pval, 6),
            "random_intercept_var": round(re_var, 6),
            "residual_var": round(res_var, 6),
            "icc": round(icc, 6),
            "aic_null": round(float(m0.aic), 4) if np.isfinite(m0.aic) else None,
            "aic_full": round(float(m1.aic), 4) if np.isfinite(m1.aic) else None,
            "bic_null": round(float(m0.bic), 4) if np.isfinite(m0.bic) else None,
            "bic_full": round(float(m1.bic), 4) if np.isfinite(m1.bic) else None,
            "fixed_effects": fe,
        }
    )
    return base


def run_alpha_lmm(
    ws: Workspace,
    *,
    metadata_path: Path,
    predictors: list[str],
    group_col: str = "study",
    alpha_table_path: Path | None = None,
    metrics: list[str] | None = None,
    numeric_predictors: list[str] | None = None,
    standardize: bool = True,
) -> dict[str, Any]:
    """Run mixed-effects alpha diversity LRT across metrics and predictors, write atomic outputs + ledger."""
    eff_alpha_path = alpha_table_path or (ws.metrics_dir / "alpha_samples.tsv")
    alpha_df = _read_alpha_table(eff_alpha_path)
    meta_df = _read_metadata(metadata_path)

    if group_col not in meta_df.columns:
        raise AlphaLmmRefused(f"coluna de efeito aleatório ausente nos metadados: {group_col}")
    if not predictors:
        raise AlphaLmmRefused("informe pelo menos um preditor em --predictors")
    missing_preds = [p for p in predictors if p not in meta_df.columns]
    if missing_preds:
        raise AlphaLmmRefused(f"preditores ausentes nos metadados: {', '.join(missing_preds)}")
    if group_col in predictors:
        raise AlphaLmmRefused(f"preditor não pode ser igual à coluna de efeito aleatório: {group_col}")

    metric_cols = _select_metric_cols(alpha_df, metrics)
    common = [sid for sid in alpha_df.index if sid in meta_df.index]
    if len(common) < 4:
        raise AlphaLmmRefused(f"amostras em comum insuficientes entre tabela alfa e metadados: {len(common)}")

    a_sub = alpha_df.loc[common]
    m_sub = meta_df.loc[common]
    declared_num = set(numeric_predictors or [])

    rows: list[dict[str, Any]] = []
    for metric_col in metric_cols:
        for pred in predictors:
            is_num = _is_numeric_series(m_sub[pred], declared_num, pred)
            res = fit_alpha_lmm_pair(
                a_sub[metric_col],
                m_sub[pred],
                m_sub[group_col],
                metric_name=metric_col,
                predictor_name=pred,
                is_numeric=is_num,
                standardize=standardize,
            )
            rows.append(res)

    q_vals = _bh_adjust([r["p_value"] if r["testable"] else None for r in rows])
    for r, qv in zip(rows, q_vals):
        r["q_value_bh"] = qv

    tsv_header = [
        "metric",
        "predictor",
        "predictor_type",
        "n_samples",
        "n_groups",
        "n_groups_with_variation",
        "testable",
        "lrt_stat",
        "df",
        "p_value",
        "q_value_bh",
        "icc",
        "random_intercept_var",
        "residual_var",
        "converged_full",
        "reason",
    ]
    tsv_lines = ["\t".join(tsv_header)]
    for r in rows:
        tsv_lines.append(
            "\t".join(
                "" if r.get(col) is None else str(r.get(col))
                for col in tsv_header
            )
        )
    tsv_path = ws.metrics_dir / "alpha_lmm.tsv"
    tsv_sha = write_text_atomic(tsv_path, "\n".join(tsv_lines) + "\n")

    sources = {
        "alpha_table": {"path": str(eff_alpha_path), "sha256": sha256_file(eff_alpha_path)},
        "metadata": {"path": str(metadata_path), "sha256": sha256_file(metadata_path)},
    }
    testable_count = sum(1 for r in rows if r["testable"])
    out_path = ws.metrics_dir / "alpha_lmm.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "estimation": "ML (reml=False)",
        "group_col": group_col,
        "predictors": list(predictors),
        "metrics": metric_cols,
        "standardize": bool(standardize),
        "samples_common": len(common),
        "models_total": len(rows),
        "models_testable": testable_count,
        "models_untestable": len(rows) - testable_count,
        "sources": sources,
        "results_table": {"path": str(tsv_path), "sha256": tsv_sha},
        "results": rows,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "alpha_lmm_recorded",
        {
            "run": "alpha_lmm",
            "group_col": group_col,
            "predictors": list(predictors),
            "metrics": metric_cols,
            "standardize": bool(standardize),
            "samples_common": len(common),
            "models_total": len(rows),
            "models_testable": testable_count,
            "sources": sources,
            "results_table": payload["results_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}
