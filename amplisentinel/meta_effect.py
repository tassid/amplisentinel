"""Multi-study DerSimonian-Laird random-effects meta-analysis (`amplisentinel meta-effect`).

Supports two input modes:
1. Precomputed per-study effects TSV (`--effects-table` with columns: feature, study,
   effect, se [or variance]).
2. Sample-level feature/alpha table (`--table` + `--metadata` + `--study-col` +
   `--group-col` + `--reference` + `--target-level`), computing per-study bias-corrected
   Hedges' g and its exact sampling variance before pooling across studies.

Reports fixed-effect (IVW) and DerSimonian-Laird random-effects pooled estimates,
95% CI, 95% prediction interval (k >= 3), Cochran's Q, I^2, tau^2, study sign agreement,
Benjamini-Hochberg FDR q-values, and leave-one-study-out (LOSO) sensitivity bounds.

Data only: never recommends study exclusions or declares results significant/heterogeneous.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .common import (
    column_separator,
    read_labeled_tsv,
    read_metadata,
    round_p,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .workspace import Workspace


class MetaEffectRefused(Exception):
    pass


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
        out[orig_idx] = round_p(float(qv), 6)
    return out


def dersimonian_laird(effects: np.ndarray, variances: np.ndarray) -> dict[str, Any]:
    """Compute fixed-effect (IVW) and DerSimonian-Laird random-effects meta-analysis."""
    y = np.asarray(effects, dtype=float)
    v = np.asarray(variances, dtype=float)
    k = int(y.size)
    if k < 2:
        raise MetaEffectRefused("meta-análise exige pelo menos 2 estudos por feature")
    if np.any(~np.isfinite(y)) or np.any(~np.isfinite(v)) or np.any(v <= 0.0):
        raise MetaEffectRefused("efeitos e variâncias devem ser finitos e positivos")

    # Fixed-effect (inverse-variance weighted)
    w_fe = 1.0 / v
    sum_w = float(np.sum(w_fe))
    theta_fe = float(np.sum(w_fe * y) / sum_w)
    se_fe = float(math.sqrt(1.0 / sum_w))
    z_fe = theta_fe / se_fe if se_fe > 1e-15 else 0.0
    p_fe = float(2.0 * stats.norm.sf(abs(z_fe)))

    # Cochran's Q, I^2, DerSimonian-Laird tau^2
    df = k - 1
    q_stat = float(np.sum(w_fe * (y - theta_fe) ** 2))
    p_q = float(stats.chi2.sf(max(q_stat, 0.0), df))
    i2 = max(0.0, (q_stat - df) / q_stat) * 100.0 if q_stat > 1e-15 else 0.0
    c_denom = sum_w - float(np.sum(w_fe ** 2)) / sum_w
    tau2 = max(0.0, (q_stat - df) / c_denom) if c_denom > 1e-15 else 0.0

    # Random-effects
    w_re = 1.0 / (v + tau2)
    sum_w_re = float(np.sum(w_re))
    theta_re = float(np.sum(w_re * y) / sum_w_re)
    se_re = float(math.sqrt(1.0 / sum_w_re))
    z_re = theta_re / se_re if se_re > 1e-15 else 0.0
    p_re = float(2.0 * stats.norm.sf(abs(z_re)))
    ci95_lo = theta_re - 1.959963984540054 * se_re
    ci95_hi = theta_re + 1.959963984540054 * se_re

    # 95% prediction interval (for k >= 3)
    pi95_lo: float | None = None
    pi95_hi: float | None = None
    if k >= 3:
        t_crit = float(stats.t.ppf(0.975, df=k - 2))
        pi_half = t_crit * math.sqrt(tau2 + se_re ** 2)
        pi95_lo = round(theta_re - pi_half, 6)
        pi95_hi = round(theta_re + pi_half, 6)

    n_pos = int(np.sum(y > 0))
    n_neg = int(np.sum(y < 0))
    if theta_re > 0:
        sign_agree = 100.0 * n_pos / k
    elif theta_re < 0:
        sign_agree = 100.0 * n_neg / k
    else:
        sign_agree = 100.0 * int(np.sum(y == 0)) / k

    return {
        "k_studies": k,
        "theta_fe": round(theta_fe, 6),
        "se_fe": round(se_fe, 6),
        "z_fe": round(z_fe, 6),
        "p_fe": round_p(p_fe, 6),
        "theta_re": round(theta_re, 6),
        "se_re": round(se_re, 6),
        "ci95_lo": round(ci95_lo, 6),
        "ci95_hi": round(ci95_hi, 6),
        "pi95_lo": pi95_lo,
        "pi95_hi": pi95_hi,
        "z_re": round(z_re, 6),
        "p_re": round_p(p_re, 6),
        "cochran_Q": round(q_stat, 6),
        "Q_df": df,
        "Q_p_value": round(p_q, 6),
        "I2_pct": round(i2, 4),
        "tau2": round(tau2, 6),
        "tau": round(math.sqrt(tau2), 6),
        "studies_positive": n_pos,
        "studies_negative": n_neg,
        "sign_agreement_pct": round(sign_agree, 2),
    }


def hedges_g(x_target: np.ndarray, x_ref: np.ndarray) -> tuple[float, float] | None:
    """Bias-corrected Hedges' g (target - ref) and exact sampling variance."""
    a = np.asarray(x_target, dtype=float)
    b = np.asarray(x_ref, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    n1, n2 = int(a.size), int(b.size)
    if n1 < 2 or n2 < 2:
        return None
    df = n1 + n2 - 2
    s1 = float(np.var(a, ddof=1))
    s2 = float(np.var(b, ddof=1))
    sp = math.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / df)
    if sp <= 1e-12:
        return None
    d = (float(np.mean(a)) - float(np.mean(b))) / sp
    j = 1.0 - (3.0 / (4.0 * df - 1.0)) if df > 1 else 1.0
    g = j * d
    var_g = (n1 + n2) / float(n1 * n2) + (g * g) / (2.0 * float(n1 + n2))
    if not (math.isfinite(g) and math.isfinite(var_g) and var_g > 0.0):
        return None
    return g, var_g


def _load_effects_table(path: Path) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    if not path.is_file():
        raise MetaEffectRefused(f"tabela de efeitos por estudo não encontrada: {path}")
    sep = column_separator(path)
    df = read_labeled_tsv(path, MetaEffectRefused, sep=sep)
    if df.empty:
        raise MetaEffectRefused(f"tabela de efeitos vazia: {path}")
    cols_lower = {c.lower().strip(): c for c in df.columns}
    feat_col = next((cols_lower[k] for k in ("feature", "taxon", "metric", "feature_id") if k in cols_lower), None)
    study_col = next((cols_lower[k] for k in ("study", "project", "bioproject", "cohort") if k in cols_lower), None)
    eff_col = next((cols_lower[k] for k in ("effect", "lfc", "log2fc", "hedges_g", "beta", "estimate") if k in cols_lower), None)
    se_col = cols_lower.get("se") or cols_lower.get("std_err") or cols_lower.get("stderr")
    var_col = cols_lower.get("variance") or cols_lower.get("var")
    if feat_col is None or study_col is None or eff_col is None or (se_col is None and var_col is None):
        raise MetaEffectRefused(
            "tabela de efeitos exige colunas feature/taxon/metric, study/project, effect e se (ou variance)"
        )
    out = pd.DataFrame(
        {
            "feature": df[feat_col].astype(str).str.strip(),
            "study": df[study_col].astype(str).str.strip(),
            "effect": pd.to_numeric(df[eff_col], errors="coerce"),
        }
    )
    if var_col is not None:
        out["variance"] = pd.to_numeric(df[var_col], errors="coerce")
    else:
        se_vals = pd.to_numeric(df[se_col], errors="coerce")
        out["variance"] = se_vals * se_vals
    usable = np.isfinite(out["effect"]) & np.isfinite(out["variance"]) & (out["variance"] > 0.0)
    left_out = [
        {"feature": str(row.feature), "study": str(row.study), "reason": "effect_or_variance_missing_or_not_positive"}
        for row in out.loc[~usable].itertuples()
    ]
    out = out[usable].copy()
    if out.empty:
        raise MetaEffectRefused("nenhuma linha válida com efeito finito e variância positiva")
    repeated = out.loc[out.duplicated(subset=["feature", "study"]), ["feature", "study"]]
    if not repeated.empty:
        first = repeated.iloc[0]
        raise MetaEffectRefused(
            f"{len(repeated)} linha(s) repetem a mesma feature no mesmo estudo "
            f"(ex.: {first['feature']} em {first['study']}); cada estudo entra uma vez por feature"
        )
    return out, left_out


def _compute_hedges_from_raw(
    table_path: Path,
    metadata_path: Path,
    *,
    study_col: str,
    group_col: str,
    reference: str,
    target_level: str,
    samples_as_rows: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    if not table_path.is_file():
        raise MetaEffectRefused(f"tabela de dados não encontrada: {table_path}")
    if not metadata_path.is_file():
        raise MetaEffectRefused(f"arquivo de metadados não encontrado: {metadata_path}")

    sep_t = column_separator(table_path)
    tbl = read_labeled_tsv(table_path, MetaEffectRefused, sep=sep_t, index=True)
    tbl.index = tbl.index.astype(str).str.strip()
    tbl.columns = [str(c).strip() for c in tbl.columns]
    if samples_as_rows:
        tbl = tbl.T
    # Features are rows, samples are columns

    sep_m = column_separator(metadata_path)
    meta = read_metadata(metadata_path, MetaEffectRefused, sep=sep_m)
    first_col = meta.columns[0]
    meta = meta.loc[~meta[first_col].astype(str).str.strip().str.startswith("#q2:")].copy()
    meta[first_col] = meta[first_col].astype(str).str.strip()
    meta = meta.set_index(first_col)

    for col in (study_col, group_col):
        if col not in meta.columns:
            raise MetaEffectRefused(f"coluna ausente nos metadados: {col}")

    common = [s for s in tbl.columns if s in meta.index]
    if len(common) < 4:
        raise MetaEffectRefused(f"amostras em comum insuficientes: {len(common)}")

    m_sub = meta.loc[common]
    studies = sorted(m_sub[study_col].dropna().astype(str).str.strip().unique().tolist())
    rows: list[dict[str, Any]] = []
    left_out: list[dict[str, Any]] = []
    for feat in tbl.index:
        vals = pd.to_numeric(tbl.loc[feat, common], errors="coerce")
        for st in studies:
            st_mask = m_sub[study_col].astype(str).str.strip() == st
            g_series = m_sub.loc[st_mask, group_col].astype(str).str.strip()
            s_tgt = g_series.index[g_series == target_level]
            s_ref = g_series.index[g_series == reference]
            if len(s_tgt) < 2 or len(s_ref) < 2:
                left_out.append({"feature": str(feat), "study": st, "reason": "fewer_than_2_samples_in_a_group"})
                continue
            hg = hedges_g(vals.loc[s_tgt].to_numpy(dtype=float), vals.loc[s_ref].to_numpy(dtype=float))
            if hg is None:
                left_out.append(
                    {"feature": str(feat), "study": st, "reason": "zero_variance_or_fewer_than_2_values_in_a_group"}
                )
                continue
            rows.append({"feature": str(feat), "study": st, "effect": hg[0], "variance": hg[1]})

    if not rows:
        raise MetaEffectRefused(
            f"nenhum estudo com >= 2 amostras em {target_level!r} e {reference!r} e variância não nula"
        )
    return pd.DataFrame(rows), left_out


def run_meta_effect(
    ws: Workspace,
    *,
    effects_table_path: Path | None = None,
    table_path: Path | None = None,
    metadata_path: Path | None = None,
    study_col: str = "study",
    group_col: str = "diagnosis",
    reference: str | None = None,
    target_level: str | None = None,
    min_studies: int = 2,
    samples_as_rows: bool = False,
) -> dict[str, Any]:
    """Run DerSimonian-Laird random-effects meta-analysis with LOSO sensitivity, write atomic outputs + ledger."""
    if min_studies < 2:
        raise MetaEffectRefused("--min-studies deve ser >= 2")

    sources: dict[str, dict[str, Any]] = {}
    if effects_table_path is not None:
        mode = "precomputed_effects"
        eff_df, left_out = _load_effects_table(effects_table_path)
        sources["effects_table"] = {"path": str(effects_table_path), "sha256": sha256_file(effects_table_path)}
    elif table_path is not None and metadata_path is not None:
        if not reference or not target_level or reference == target_level:
            raise MetaEffectRefused("modo raw exige --reference e --target-level distintos")
        mode = "hedges_g_from_table"
        eff_df, left_out = _compute_hedges_from_raw(
            table_path,
            metadata_path,
            study_col=study_col,
            group_col=group_col,
            reference=reference,
            target_level=target_level,
            samples_as_rows=samples_as_rows,
        )
        sources["table"] = {"path": str(table_path), "sha256": sha256_file(table_path)}
        sources["metadata"] = {"path": str(metadata_path), "sha256": sha256_file(metadata_path)}
    else:
        raise MetaEffectRefused("informe --effects-table ou (--table e --metadata)")

    feature_results: list[dict[str, Any]] = []
    loso_rows: list[dict[str, Any]] = []
    skipped_few_studies = 0

    for feat in sorted(eff_df["feature"].unique().tolist()):
        sub = eff_df.loc[eff_df["feature"] == feat].sort_values("study")
        if len(sub) < min_studies:
            skipped_few_studies += 1
            continue
        ys = sub["effect"].to_numpy(dtype=float)
        vs = sub["variance"].to_numpy(dtype=float)
        st_names = sub["study"].tolist()

        res = dersimonian_laird(ys, vs)
        loso_thetas: list[float] = []
        loso_ps: list[float] = []
        loso_sign_flip = False
        if len(st_names) >= 3:
            for idx, omitted in enumerate(st_names):
                mask = np.ones(len(st_names), dtype=bool)
                mask[idx] = False
                lr = dersimonian_laird(ys[mask], vs[mask])
                loso_thetas.append(lr["theta_re"])
                loso_ps.append(lr["p_re"])
                if res["theta_re"] != 0.0 and lr["theta_re"] * res["theta_re"] < 0.0:
                    loso_sign_flip = True
                loso_rows.append(
                    {
                        "feature": feat,
                        "omitted_study": omitted,
                        "k_remaining": lr["k_studies"],
                        "theta_re": lr["theta_re"],
                        "se_re": lr["se_re"],
                        "p_re": lr["p_re"],
                        "I2_pct": lr["I2_pct"],
                        "tau2": lr["tau2"],
                    }
                )

        feature_results.append(
            {
                "feature": feat,
                "studies": st_names,
                **res,
                "q_re_bh": None,
                "loso_min_theta_re": round(min(loso_thetas), 6) if loso_thetas else None,
                "loso_max_theta_re": round(max(loso_thetas), 6) if loso_thetas else None,
                "loso_max_p_re": round_p(max(loso_ps), 6) if loso_ps else None,
                "loso_sign_flip": loso_sign_flip if loso_thetas else None,
            }
        )

    if not feature_results:
        raise MetaEffectRefused(f"nenhuma feature atingiu o mínimo de {min_studies} estudos")

    q_vals = _bh_adjust([r["p_re"] for r in feature_results])
    for r, qv in zip(feature_results, q_vals):
        r["q_re_bh"] = qv

    # Sort deterministically by p_re ascending, then feature name
    feature_results.sort(key=lambda r: (r["p_re"], r["feature"]))

    tsv_cols = [
        "feature",
        "k_studies",
        "theta_re",
        "se_re",
        "ci95_lo",
        "ci95_hi",
        "pi95_lo",
        "pi95_hi",
        "z_re",
        "p_re",
        "q_re_bh",
        "theta_fe",
        "p_fe",
        "cochran_Q",
        "Q_p_value",
        "I2_pct",
        "tau2",
        "sign_agreement_pct",
        "loso_min_theta_re",
        "loso_max_theta_re",
        "loso_sign_flip",
    ]
    tsv_lines = ["\t".join(tsv_cols)]
    for r in feature_results:
        tsv_lines.append("\t".join("" if r.get(c) is None else str(r.get(c)) for c in tsv_cols))
    tsv_path = ws.metrics_dir / "meta_effect.tsv"
    tsv_sha = write_text_atomic(tsv_path, "\n".join(tsv_lines) + "\n")

    loso_cols = ["feature", "omitted_study", "k_remaining", "theta_re", "se_re", "p_re", "I2_pct", "tau2"]
    loso_lines = ["\t".join(loso_cols)]
    for lr in loso_rows:
        loso_lines.append("\t".join(str(lr[c]) for c in loso_cols))
    loso_path = ws.metrics_dir / "meta_effect_loso.tsv"
    loso_sha = write_text_atomic(loso_path, "\n".join(loso_lines) + "\n")

    i2_vals = [r["I2_pct"] for r in feature_results]
    out_path = ws.metrics_dir / "meta_effect.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "mode": mode,
        "estimator": "DerSimonian-Laird",
        "min_studies": int(min_studies),
        "features_tested": len(feature_results),
        "features_skipped_few_studies": skipped_few_studies,
        "study_effects_left_out_count": len(left_out),
        "study_effects_left_out": left_out[:200],
        "features_q_below_0_05": sum(1 for r in feature_results if r["q_re_bh"] is not None and r["q_re_bh"] < 0.05),
        "features_loso_sign_flip": sum(1 for r in feature_results if r["loso_sign_flip"] is True),
        "I2_median_pct": round(float(np.median(i2_vals)), 4),
        "sources": sources,
        "results_table": {"path": str(tsv_path), "sha256": tsv_sha},
        "loso_table": {"path": str(loso_path), "sha256": loso_sha},
        "results": feature_results,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "meta_effect_recorded",
        {
            "run": "meta_effect",
            "mode": mode,
            "estimator": "DerSimonian-Laird",
            "min_studies": int(min_studies),
            "features_tested": len(feature_results),
            "study_effects_left_out_count": len(left_out),
            "features_q_below_0_05": payload["features_q_below_0_05"],
            "I2_median_pct": payload["I2_median_pct"],
            "sources": sources,
            "results_table": payload["results_table"],
            "loso_table": payload["loso_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}
