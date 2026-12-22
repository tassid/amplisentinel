"""MaAsLin2-style multivariate covariate-adjusted GLM/LMM (`amplisentinel maaslin`).

Fits per-feature multivariable linear models on normalized and transformed
microbiome abundance tables:
- Filtering BEFORE normalization/transform: prevalence (`>= min_prevalence` above
  `min_abundance`) and post-transform variance (`> min_variance`).
- Normalizations: `tss` (Total Sum Scaling), `clr` (Centered Log-Ratio), `none`.
- Transformations: `log` (base-2 log with half-minimum positive floor for zeros),
  `ast` (arcsine square-root for proportions in [0, 1]), `none`.
- Models: vectorized exact OLS (`lm`) when `--random-effect` is omitted, or
  REML random-intercept linear mixed model (`statsmodels` `MixedLM`) when
  `--random-effect` is provided, with explicit per-feature OLS fallback tracking
  (`model_used`: `lmm_reml` vs `ols_fallback`, `converged`, `icc`).
- Multiple testing: global Benjamini-Hochberg FDR across all tested
  `(feature, term)` associations (`q_value`) plus per-term BH (`q_value_per_term`).

Outputs atomic TSV (`feature_id`, `metadata`, `value`, `effect_size`, `se`,
`statistic`, `p_value`, `q_value`, `below_alpha`, `direction`, ...), atomic JSON
summary, and hash-chained ledger event `maaslin_recorded`. Numbers only, no opinions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .aldex import _bh_adjust_array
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
from .compositional import CompositionalRefused, load_feature_table
from .workspace import Workspace

NORMALIZATIONS = ("tss", "clr", "none")
TRANSFORMS = ("log", "ast", "none")


class MaaslinRefused(Exception):
    """Multivariable association model could not start."""


def _direction(val: float) -> str:
    if val > 0.0:
        return "up"
    if val < 0.0:
        return "down"
    return "zero"


def _parse_references(refs: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in refs or []:
        if "=" not in item:
            raise MaaslinRefused(
                f"referência inválida em --references (formato aceito coluna=nível): {item!r}"
            )
        col, level = item.split("=", 1)
        col = col.strip()
        level = level.strip()
        if not col or not level:
            raise MaaslinRefused(f"referência vazia em --references: {item!r}")
        out[col] = level
    return out


def _is_numeric_col(series: pd.Series, declared_numeric: set[str], col: str) -> bool:
    if col in declared_numeric:
        return True
    cleaned = series.astype(str).str.strip()
    nums = pd.to_numeric(cleaned, errors="coerce")
    if nums.isna().any():
        return False
    return int(nums.nunique()) > 2


def _build_design_matrix(
    meta: pd.DataFrame,
    fixed_effects: list[str],
    *,
    declared_numeric: set[str],
    references: dict[str, str],
    standardize: bool,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, str]]:
    """Construct design matrix [1, X_1, ...] and per-column term descriptors."""
    n = len(meta)
    cols_list: list[np.ndarray] = [np.ones((n, 1), dtype=float)]
    term_specs: list[dict[str, Any]] = []
    effect_types: dict[str, str] = {}

    for col in fixed_effects:
        is_num = _is_numeric_col(meta[col], declared_numeric, col)
        if is_num:
            vals = pd.to_numeric(meta[col], errors="coerce").to_numpy(dtype=float)
            if not np.all(np.isfinite(vals)):
                raise MaaslinRefused(f"efeito fixo numérico '{col}' contém valores não numéricos ou não finitos")
            sd = float(np.std(vals, ddof=1))
            if sd <= 1e-12:
                raise MaaslinRefused(f"efeito fixo numérico '{col}' é constante nas amostras válidas")
            if standardize:
                vals = (vals - float(np.mean(vals))) / sd
            cols_list.append(vals.reshape(-1, 1))
            term_specs.append(
                {
                    "col_idx": len(term_specs) + 1,
                    "metadata": col,
                    "value": col,
                    "reference_level": "",
                    "effect_type": "numeric",
                }
            )
            effect_types[col] = "numeric"
        else:
            s = meta[col].astype(str).str.strip()
            levels = sorted(s.unique().tolist())
            if len(levels) < 2:
                raise MaaslinRefused(f"efeito fixo categórico '{col}' possui menos de 2 níveis nas amostras válidas")
            ref_lv = references.get(col, levels[0])
            if ref_lv not in levels:
                raise MaaslinRefused(
                    f"nível de referência '{ref_lv}' ausente em '{col}' (níveis disponíveis: {levels})"
                )
            other_levels = [lv for lv in levels if lv != ref_lv]
            for lv in other_levels:
                ind = (s == lv).to_numpy(dtype=float).reshape(-1, 1)
                cols_list.append(ind)
                term_specs.append(
                    {
                        "col_idx": len(term_specs) + 1,
                        "metadata": col,
                        "value": lv,
                        "reference_level": ref_lv,
                        "effect_type": "categorical",
                    }
                )
            effect_types[col] = "categorical"

    X = np.hstack(cols_list)
    p = X.shape[1]
    rank = int(np.linalg.matrix_rank(X))
    if rank < p:
        raise MaaslinRefused(
            f"matriz de desenho com colinearidade exata (posto={rank} < parâmetros={p})"
        )
    if n - p < 1:
        raise MaaslinRefused(
            f"graus de liberdade residuais insuficientes (amostras={n}, parâmetros={p})"
        )
    return X, term_specs, effect_types


def _normalize_and_transform(
    mat: np.ndarray,
    *,
    normalization: str,
    transform: str,
    pseudocount: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply declared normalization followed by transformation on (features x samples)."""
    meta: dict[str, Any] = {
        "normalization": normalization,
        "transform": transform,
        "log_zero_floor": None,
    }

    if normalization == "tss":
        col_sums = mat.sum(axis=0, keepdims=True)
        if np.any(col_sums <= 0.0):
            raise MaaslinRefused("amostra com soma zero após filtro impede normalização TSS")
        norm_mat = mat / col_sums
    elif normalization == "clr":
        log_m = np.log(mat + float(pseudocount))
        norm_mat = log_m - log_m.mean(axis=0, keepdims=True)
    else:
        norm_mat = mat.astype(float, copy=True)

    if transform == "log":
        if normalization == "clr":
            raise MaaslinRefused(
                "transform='log' é incompatível com normalization='clr' (CLR já está em escala log; use --transform none)"
            )
        if np.any(norm_mat < 0.0):
            raise MaaslinRefused("valores negativos impedem transformação log")
        pos = norm_mat[norm_mat > 0.0]
        if pos.size == 0:
            raise MaaslinRefused("nenhum valor positivo disponível após normalização para transformação log")
        zero_floor = 0.5 * float(np.min(pos))
        meta["log_zero_floor"] = float(zero_floor)
        out = np.log2(np.where(norm_mat > 0.0, norm_mat, zero_floor))
    elif transform == "ast":
        if np.any(norm_mat < -1e-12) or np.any(norm_mat > 1.0 + 1e-12):
            raise MaaslinRefused(
                "transform='ast' exige proporções no intervalo [0, 1] (use --normalization tss ou tabela de proporções)"
            )
        out = np.arcsin(np.sqrt(np.clip(norm_mat, 0.0, 1.0)))
    else:
        out = norm_mat

    return out, meta


def _fit_ols_batch(
    X: np.ndarray,
    Y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact OLS for Y (samples x features) on design X (samples x params).

    Returns (betas, se, t_stats, p_vals), each shaped (params, features).
    """
    n, p = X.shape
    df_resid = n - p
    # QR decomposition provides numerically stable OLS identical to statsmodels.OLS
    Q, R = np.linalg.qr(X, mode="reduced")
    betas = np.linalg.solve(R, Q.T @ Y)  # (p, D)
    resid = Y - X @ betas
    sse = np.sum(resid * resid, axis=0)  # (D,)
    s2 = sse / float(df_resid)

    r_inv = np.linalg.inv(R)
    xtx_inv_diag = np.sum(r_inv * r_inv, axis=1)  # (p,)
    se = np.sqrt(np.maximum(xtx_inv_diag[:, None] * s2[None, :], 0.0))

    t_stats = np.zeros_like(betas)
    p_vals = np.ones_like(betas)
    valid = se > 1e-30
    if np.any(valid):
        t_v = betas[valid] / se[valid]
        p_v = 2.0 * stats.t.sf(np.abs(t_v), df_resid)
        t_stats[valid] = t_v
        p_vals[valid] = np.clip(np.where(np.isfinite(p_v), p_v, 1.0), 0.0, 1.0)
    return betas, se, t_stats, p_vals


def _fit_single_lmm_reml(
    xtx: np.ndarray,
    xg: np.ndarray,
    n_g: np.ndarray,
    xty: np.ndarray,
    yg: np.ndarray,
    yty: float,
    n_samples: int,
    n_params: int,
) -> dict[str, Any]:
    """Fit exact REML random-intercept LMM via 1D Woodbury profile log-likelihood.

    Models ``y = X beta + Z u + eps`` with ``u ~ N(0, sigma_u^2 I_G)`` and
    ``eps ~ N(0, sigma_e^2 I_n)``, parametrized by ``lam = sigma_u^2 / sigma_e^2 >= 0``.
    Uses the block-diagonal inverse ``V(lam)^{-1} = I - Z diag(lam / (1 + lam n_g)) Z^T``
    so each REML evaluation is O(G p^2 + p^3) instead of O(n^3). Matches
    ``statsmodels.regression.mixed_linear_model.MixedLM(..., reml=True)`` to ~1e-5.
    """
    df_reml = n_samples - n_params
    if df_reml < 1:
        raise ValueError("insufficient REML degrees of freedom")

    def _eval(lam: float) -> tuple[float, np.ndarray, np.ndarray, float, float]:
        if lam <= 0.0:
            a_mat = xtx
            b_vec = xty
            y_v_y = yty
            logdet_v = 0.0
        else:
            w = lam / (1.0 + lam * n_g)
            a_mat = xtx - (xg.T * w) @ xg
            b_vec = xty - xg.T @ (w * yg)
            y_v_y = yty - float(np.sum(w * yg * yg))
            logdet_v = float(np.sum(np.log1p(lam * n_g)))

        chol = np.linalg.cholesky(a_mat)
        logdet_a = 2.0 * float(np.sum(np.log(np.diag(chol))))
        y_tmp = np.linalg.solve(chol, b_vec)
        beta = np.linalg.solve(chol.T, y_tmp)
        quad = y_v_y - float(y_tmp @ y_tmp)
        if not np.isfinite(quad) or quad <= 1e-30:
            return 1e30, beta, chol, 0.0, logdet_a
        nll = 0.5 * (logdet_v + logdet_a + float(df_reml) * float(np.log(quad / float(df_reml))))
        return nll, beta, chol, quad, logdet_a

    def _neg_reml(log_lam: float) -> float:
        lam = float(np.exp(log_lam))
        try:
            val, _, _, _, _ = _eval(lam)
        except np.linalg.LinAlgError:
            return 1e30
        return val if np.isfinite(val) else 1e30

    val0, _, _, _, _ = _eval(0.0)
    res = optimize.minimize_scalar(
        _neg_reml,
        bounds=(-20.0, 12.0),
        method="bounded",
        options={"xatol": 1e-6},
    )
    best_lam = float(np.exp(res.x)) if (res.success and res.fun < val0 - 1e-12) else 0.0
    if best_lam > 0.0 and res.x > 11.5:
        res_hi = optimize.minimize_scalar(
            _neg_reml,
            bounds=(10.0, 22.0),
            method="bounded",
            options={"xatol": 1e-6},
        )
        if res_hi.success and res_hi.fun < res.fun:
            best_lam = float(np.exp(res_hi.x))

    nll, fe, chol, quad, _ = _eval(best_lam)
    if not np.isfinite(nll) or quad <= 1e-30:
        raise ValueError("singular or degenerate REML fit")

    res_var = quad / float(df_reml)
    re_var = best_lam * res_var
    chol_inv = np.linalg.solve(chol, np.eye(n_params, dtype=float))
    a_inv_diag = np.sum(chol_inv * chol_inv, axis=0)
    bse = np.sqrt(np.maximum(res_var * a_inv_diag, 0.0))
    if not (
        np.all(np.isfinite(fe))
        and np.all(np.isfinite(bse))
        and np.all(bse > 0.0)
        and np.isfinite(re_var)
        and np.isfinite(res_var)
    ):
        raise ValueError("non-finite REML estimates")

    zvals = fe / bse
    pvals = np.clip(2.0 * stats.norm.sf(np.abs(zvals)), 0.0, 1.0)
    denom = max(re_var, 0.0) + max(res_var, 0.0)
    icc = (max(re_var, 0.0) / denom) if denom > 1e-15 else 0.0
    return {
        "model_used": "lmm_reml",
        "converged": True,
        "betas": fe,
        "se": bse,
        "stats": zvals,
        "pvals": pvals,
        "random_intercept_var": max(re_var, 0.0),
        "icc": icc,
    }


def _fit_single_lmm_or_fallback(
    xtx: np.ndarray,
    xg: np.ndarray,
    n_g: np.ndarray,
    xty: np.ndarray,
    yg: np.ndarray,
    yty: float,
    n_samples: int,
    n_params: int,
    ols_beta: np.ndarray,
    ols_se: np.ndarray,
    ols_t: np.ndarray,
    ols_p: np.ndarray,
) -> dict[str, Any]:
    """Fit REML random-intercept LMM for one feature; fall back to OLS explicitly on failure."""
    try:
        return _fit_single_lmm_reml(xtx, xg, n_g, xty, yg, yty, n_samples, n_params)
    except Exception:  # noqa: BLE001 (explicitly recorded fallback to OLS)
        return {
            "model_used": "ols_fallback",
            "converged": False,
            "betas": ols_beta,
            "se": ols_se,
            "stats": ols_t,
            "pvals": ols_p,
            "random_intercept_var": None,
            "icc": None,
        }


def run_maaslin(
    ws: Workspace,
    *,
    table_path: Path,
    metadata_path: Path,
    fixed_effects: list[str],
    random_effect: str | None = None,
    normalization: str = "tss",
    transform: str = "log",
    pseudocount: float = 0.5,
    min_prevalence: float = 0.1,
    min_abundance: float = 0.0,
    min_variance: float = 0.0,
    alpha: float = 0.05,
    standardize: bool = True,
    references: list[str] | None = None,
    numeric_effects: list[str] | None = None,
    samples_as_rows: bool = False,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Run MaAsLin2-style multivariate GLM/LMM, write atomic TSV + JSON, and log to ledger."""
    prefix = safe_prefix(prefix, MaaslinRefused)
    require_finite(
        MaaslinRefused,
        pseudocount=pseudocount,
        min_prevalence=min_prevalence,
        min_abundance=min_abundance,
        min_variance=min_variance,
        alpha=alpha,
    )
    if not fixed_effects:
        raise MaaslinRefused("informe pelo menos um efeito fixo em --fixed-effects")
    if normalization not in NORMALIZATIONS:
        raise MaaslinRefused(
            f"normalization inválido: {normalization}; aceitos: {', '.join(NORMALIZATIONS)}"
        )
    if transform not in TRANSFORMS:
        raise MaaslinRefused(
            f"transform inválido: {transform}; aceitos: {', '.join(TRANSFORMS)}"
        )
    if pseudocount <= 0.0:
        raise MaaslinRefused("pseudocount precisa ser > 0")
    if not (0.0 <= min_prevalence <= 1.0):
        raise MaaslinRefused("min_prevalence precisa estar entre 0.0 e 1.0")
    if min_abundance < 0.0:
        raise MaaslinRefused("min_abundance precisa ser >= 0")
    if min_variance < 0.0:
        raise MaaslinRefused("min_variance precisa ser >= 0")
    if not (0.0 < alpha < 1.0):
        raise MaaslinRefused("alpha precisa estar entre 0 e 1")
    if not metadata_path.is_file():
        raise MaaslinRefused(f"arquivo de metadados não encontrado: {metadata_path}")

    fixed_clean = list(dict.fromkeys(c.strip() for c in fixed_effects if c.strip()))
    if not fixed_clean:
        raise MaaslinRefused("informe pelo menos um efeito fixo válido em --fixed-effects")
    if random_effect is not None and random_effect in fixed_clean:
        raise MaaslinRefused(
            f"coluna '{random_effect}' não pode aparecer simultaneamente em --fixed-effects e --random-effect"
        )

    ref_map = _parse_references(references)
    unknown_refs = [c for c in ref_map if c not in fixed_clean]
    if unknown_refs:
        raise MaaslinRefused(
            f"colunas de --references ausentes em --fixed-effects: {', '.join(unknown_refs)}"
        )
    declared_num = set(numeric_effects or [])

    try:
        counts_df = load_feature_table(table_path, samples_as_rows=samples_as_rows)
    except CompositionalRefused as exc:
        raise MaaslinRefused(str(exc)) from None

    meta_df = read_tsv(metadata_path, MaaslinRefused)
    if meta_df.empty:
        raise MaaslinRefused("metadados vazios")
    id_col = next(
        (c for c in ("sample", "ID", "sample_id", "sample-id") if c in meta_df.columns),
        meta_df.columns[0],
    )
    meta_df[id_col] = meta_df[id_col].astype(str)
    refuse_duplicate_ids(meta_df[id_col], MaaslinRefused)
    meta_df = meta_df.set_index(id_col)

    req_cols = [*fixed_clean, *([random_effect] if random_effect else [])]
    for col in req_cols:
        if col not in meta_df.columns:
            raise MaaslinRefused(f"coluna '{col}' ausente em {metadata_path}")

    common = [s for s in counts_df.columns if s in meta_df.index]
    if len(common) < 4:
        raise MaaslinRefused("menos de 4 amostras em comum entre tabela e metadados")

    aligned_meta = meta_df.loc[common, req_cols].copy()
    bad_mask = np.zeros(len(common), dtype=bool)
    for col in req_cols:
        bad_mask |= np.asarray(_is_missing_series(aligned_meta[col]), dtype=bool)
    dropped_samples = [s for s, b in zip(common, bad_mask) if b]
    kept_samples = [s for s, b in zip(common, bad_mask) if not b]
    if len(kept_samples) < 4:
        raise MaaslinRefused("menos de 4 amostras válidas após remover valores ausentes")

    aligned_meta = aligned_meta.loc[kept_samples]
    groups_arr: np.ndarray | None = None
    n_random_groups = 0
    if random_effect is not None:
        groups_arr = aligned_meta[random_effect].astype(str).str.strip().to_numpy()
        n_random_groups = int(len(set(groups_arr.tolist())))
        if n_random_groups < 2:
            raise MaaslinRefused(
                f"efeito aleatório '{random_effect}' precisa de pelo menos 2 grupos distintos nas amostras válidas"
            )

    X, term_specs, effect_types = _build_design_matrix(
        aligned_meta,
        fixed_clean,
        declared_numeric=declared_num,
        references=ref_map,
        standardize=standardize,
    )

    # Filter BEFORE normalization and transformation
    sub_df = counts_df[kept_samples]
    raw_mat = sub_df.to_numpy(dtype=float)
    taxa_before = int(raw_mat.shape[0])
    nonzero_counts = np.sum(raw_mat > float(min_abundance), axis=1)
    prevalence = nonzero_counts / float(len(kept_samples))
    prev_mask = prevalence >= float(min_prevalence)
    taxa_after_prev = int(np.sum(prev_mask))
    if taxa_after_prev < 1:
        raise MaaslinRefused(
            f"nenhum táxon passou no filtro de prevalência (>= {min_prevalence} acima de {min_abundance})"
        )

    filt_df = sub_df.loc[prev_mask]
    filt_nonzero = nonzero_counts[prev_mask]
    trans_mat, prep_meta = _normalize_and_transform(
        filt_df.to_numpy(dtype=float),
        normalization=normalization,
        transform=transform,
        pseudocount=pseudocount,
    )

    # Variance filter on transformed values
    variances = trans_mat.var(axis=1, ddof=1)
    var_floor = max(float(min_variance), 1e-12)
    var_mask = variances > var_floor
    taxa_dropped_var = int(np.sum(~var_mask))
    taxa_tested = int(np.sum(var_mask))
    if taxa_tested < 1:
        raise MaaslinRefused(
            f"nenhum táxon passou no filtro de variância (> {min_variance}) após transformação"
        )

    feature_ids = [fid for fid, keep in zip(filt_df.index, var_mask) if keep]
    nonzero_tested = filt_nonzero[var_mask]
    Y = trans_mat[var_mask, :].T  # (n_samples, taxa_tested)

    ols_betas, ols_se, ols_t, ols_p = _fit_ols_batch(X, Y)

    # Precompute group sufficient statistics once across all features for fast REML LMM
    lmm_xtx: np.ndarray | None = None
    lmm_xg: np.ndarray | None = None
    lmm_ng: np.ndarray | None = None
    lmm_xty: np.ndarray | None = None
    lmm_yg: np.ndarray | None = None
    lmm_yty: np.ndarray | None = None
    n_samples = len(kept_samples)
    n_params = int(X.shape[1])
    if groups_arr is not None:
        _, g_inv = np.unique(groups_arr, return_inverse=True)
        n_groups = int(g_inv.max()) + 1
        lmm_ng = np.bincount(g_inv).astype(float)
        lmm_xg = np.zeros((n_groups, n_params), dtype=float)
        np.add.at(lmm_xg, g_inv, X)
        lmm_xtx = X.T @ X
        lmm_xty = X.T @ Y
        lmm_yg = np.zeros((n_groups, Y.shape[1]), dtype=float)
        np.add.at(lmm_yg, g_inv, Y)
        lmm_yty = np.einsum("ij,ij->j", Y, Y)

    rows: list[dict[str, Any]] = []
    models_lmm = 0
    models_ols_fb = 0
    models_ols = 0
    models_converged = 0

    for j, fid in enumerate(feature_ids):
        if groups_arr is None:
            model_used = "ols"
            converged = True
            b_vec = ols_betas[:, j]
            se_vec = ols_se[:, j]
            st_vec = ols_t[:, j]
            p_vec = ols_p[:, j]
            re_var = None
            icc = None
            models_ols += 1
            models_converged += 1
        else:
            assert (
                lmm_xtx is not None
                and lmm_xg is not None
                and lmm_ng is not None
                and lmm_xty is not None
                and lmm_yg is not None
                and lmm_yty is not None
            )
            fit_res = _fit_single_lmm_or_fallback(
                lmm_xtx,
                lmm_xg,
                lmm_ng,
                lmm_xty[:, j],
                lmm_yg[:, j],
                float(lmm_yty[j]),
                n_samples,
                n_params,
                ols_betas[:, j],
                ols_se[:, j],
                ols_t[:, j],
                ols_p[:, j],
            )
            model_used = str(fit_res["model_used"])
            converged = bool(fit_res["converged"])
            b_vec = fit_res["betas"]
            se_vec = fit_res["se"]
            st_vec = fit_res["stats"]
            p_vec = fit_res["pvals"]
            re_var = fit_res["random_intercept_var"]
            icc = fit_res["icc"]
            if model_used == "lmm_reml":
                models_lmm += 1
            else:
                models_ols_fb += 1
            if converged:
                models_converged += 1

        for spec in term_specs:
            ci = int(spec["col_idx"])
            coef = float(b_vec[ci])
            se_v = float(se_vec[ci])
            stat_v = float(st_vec[ci])
            pv = float(p_vec[ci])
            rows.append(
                {
                    "feature_id": fid,
                    "metadata": spec["metadata"],
                    "value": spec["value"],
                    "reference_level": spec["reference_level"],
                    "model_used": model_used,
                    "converged": converged,
                    "n_samples": n_samples,
                    "n_nonzero": int(nonzero_tested[j]),
                    "effect_size": round(coef, 6),
                    "se": round(se_v, 6),
                    "statistic": round(stat_v, 6),
                    "p_value": round(pv, 8),
                    "direction": _direction(coef),
                    "random_intercept_var": round(float(re_var), 6) if re_var is not None else "",
                    "icc": round(float(icc), 6) if icc is not None else "",
                }
            )

    res_df = pd.DataFrame(rows)
    # Global BH across all tested (feature, term) associations
    global_q = _bh_adjust_array(res_df["p_value"].to_numpy(dtype=float))
    res_df["q_value"] = np.round(global_q, 8)

    # Per-term BH within each (metadata, value) pair
    q_per_term = np.empty(len(res_df), dtype=float)
    for (_, _), grp in res_df.groupby(["metadata", "value"], sort=False):
        idx = grp.index.to_numpy()
        q_per_term[idx] = _bh_adjust_array(grp["p_value"].to_numpy(dtype=float))
    res_df["q_value_per_term"] = np.round(q_per_term, 8)
    res_df["below_alpha"] = res_df["q_value"] <= float(alpha)

    col_order = [
        "feature_id",
        "metadata",
        "value",
        "reference_level",
        "model_used",
        "converged",
        "n_samples",
        "n_nonzero",
        "effect_size",
        "se",
        "statistic",
        "p_value",
        "q_value",
        "q_value_per_term",
        "below_alpha",
        "direction",
        "random_intercept_var",
        "icc",
    ]
    res_df = res_df[col_order].sort_values(
        by=["q_value", "p_value", "feature_id", "metadata", "value"],
        ascending=[True, True, True, True, True],
    )

    out_pfx = prefix or "maaslin"
    tsv_path = ws.metrics_dir / f"{out_pfx}.tsv"
    tsv_sha = write_text_atomic(tsv_path, res_df.to_csv(sep="\t", index=False))

    below_total = int(res_df["below_alpha"].sum())
    per_term_counts: dict[str, int] = {}
    for (mcol, mval), grp in res_df.groupby(["metadata", "value"], sort=True):
        key = mcol if mcol == mval else f"{mcol}[{mval}]"
        per_term_counts[key] = int(grp["below_alpha"].sum())

    sources = {
        "table": {"path": str(table_path), "sha256": sha256_file(table_path)},
        "metadata": {"path": str(metadata_path), "sha256": sha256_file(metadata_path)},
    }
    out_path = ws.metrics_dir / f"{out_pfx}.json"
    payload: dict[str, Any] = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "prefix": out_pfx,
        "method": "maaslin_lmm_reml" if random_effect else "maaslin_ols",
        "fixed_effects": fixed_clean,
        "fixed_effect_types": effect_types,
        "random_effect": random_effect,
        "random_groups_count": n_random_groups,
        "standardize": bool(standardize),
        "normalization": normalization,
        "transform": transform,
        "pseudocount": float(pseudocount) if normalization == "clr" else None,
        "log_zero_floor": prep_meta["log_zero_floor"],
        "min_prevalence": float(min_prevalence),
        "prevalence_operator": ">=",
        "min_abundance": float(min_abundance),
        "min_variance": float(min_variance),
        "alpha": float(alpha),
        "p_adjust": "bh",
        "samples_used": n_samples,
        "dropped_missing_samples": dropped_samples,
        "taxa_before_filter": taxa_before,
        "taxa_dropped_prevalence": taxa_before - taxa_after_prev,
        "taxa_dropped_variance": taxa_dropped_var,
        "taxa_tested": taxa_tested,
        "design_parameters": int(X.shape[1]),
        "associations_tested": len(res_df),
        "associations_below_alpha": below_total,
        "associations_below_alpha_by_term": per_term_counts,
        "models_ols": models_ols,
        "models_lmm_reml": models_lmm,
        "models_ols_fallback": models_ols_fb,
        "models_converged": models_converged,
        "models_non_converged": taxa_tested - models_converged,
        "sources": sources,
        "results_table": {"path": str(tsv_path), "sha256": tsv_sha},
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "maaslin_recorded",
        {
            "run": out_pfx,
            "method": payload["method"],
            "fixed_effects": fixed_clean,
            "random_effect": random_effect,
            "normalization": normalization,
            "transform": transform,
            "min_prevalence": float(min_prevalence),
            "min_abundance": float(min_abundance),
            "min_variance": float(min_variance),
            "alpha": float(alpha),
            "samples_used": n_samples,
            "taxa_before_filter": taxa_before,
            "taxa_tested": taxa_tested,
            "associations_tested": len(res_df),
            "associations_below_alpha": below_total,
            "models_lmm_reml": models_lmm,
            "models_ols_fallback": models_ols_fb,
            "sources": sources,
            "results_table": payload["results_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        **payload,
    }
