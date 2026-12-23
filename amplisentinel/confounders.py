"""Study batch effect and confounder collinearity analyzer.

`amplisentinel confounders` quantifies the association between a biological
target variable (for example `diagnosis`) and one or more technical or batch
columns (`study`, `region`, `instrument`, `extraction_kit`) plus optional
numeric covariates, reporting:
- Exact contingency tables (`batch x target`).
- Per-batch target variation counts (batches with only 1 target class, target
  classes confined to a single batch, LOPO-evaluable batch counts).
- Chi-square test, Fisher's exact test (for 2x2 tables), Cramér's V (standard
  and Bergsma bias-corrected), Normalized Mutual Information (NMI), and
  Theil's uncertainty coefficient U(target | batch).
- Kruskal-Wallis H, p-value, and epsilon-squared for numeric covariates.

Numbers only; never interprets whether confounding is acceptable or fatal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .between import _is_missing_series
from .common import (
    read_metadata,
    round_p,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .workspace import Workspace


class ConfoundersRefused(Exception):
    """Confounder analysis could not start."""


def _entropy(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-np.sum(p * np.log(p)))


def _analyze_categorical_pair(
    df: pd.DataFrame,
    target_col: str,
    batch_col: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bad = _is_missing_series(df[target_col]) | _is_missing_series(df[batch_col])
    dropped = int(bad.sum())
    sub = df.loc[~bad, [target_col, batch_col]].copy()
    sub[target_col] = sub[target_col].astype(str)
    sub[batch_col] = sub[batch_col].astype(str)
    n = len(sub)
    if n < 2:
        raise ConfoundersRefused(
            f"menos de 2 amostras válidas para o par ({target_col}, {batch_col})"
        )

    ct = pd.crosstab(sub[batch_col], sub[target_col])
    ct = ct.sort_index(axis=0).sort_index(axis=1)
    obs = ct.to_numpy(dtype=float)
    r, c = obs.shape

    single_class_batches = [str(b) for b in ct.index if int((ct.loc[b] > 0).sum()) == 1]
    multi_class_batches = [str(b) for b in ct.index if int((ct.loc[b] > 0).sum()) >= 2]
    single_batch_targets = [str(t) for t in ct.columns if int((ct[t] > 0).sum()) == 1]

    # Count batches where leaving that batch out leaves >= 2 classes in test AND >= 2 in train
    lopo_evaluable: list[str] = []
    for b in ct.index:
        test_classes = int((ct.loc[b] > 0).sum())
        train_counts = ct.drop(index=b).sum(axis=0)
        train_classes = int((train_counts > 0).sum())
        if test_classes >= 2 and train_classes >= 2:
            lopo_evaluable.append(str(b))

    chi2_val = 0.0
    chi2_p = 1.0
    chi2_dof = max(0, (r - 1) * (c - 1))
    cramers_v = 0.0
    cramers_v_corr = 0.0
    if r >= 2 and c >= 2:
        chi2_res = stats.chi2_contingency(obs, correction=False)
        chi2_val = float(chi2_res.statistic)
        chi2_p = float(chi2_res.pvalue)
        chi2_dof = int(chi2_res.dof)
        phi2 = chi2_val / n
        min_dim = min(r - 1, c - 1)
        cramers_v = float(np.sqrt(phi2 / min_dim)) if min_dim > 0 else 0.0
        # Bergsma (2013) bias correction
        phi2_corr = max(0.0, phi2 - ((r - 1) * (c - 1)) / max(1, n - 1))
        r_corr = r - ((r - 1) ** 2) / max(1, n - 1)
        c_corr = c - ((c - 1) ** 2) / max(1, n - 1)
        denom = min(r_corr - 1.0, c_corr - 1.0)
        cramers_v_corr = float(np.sqrt(phi2_corr / denom)) if denom > 1e-12 else 0.0

    fisher_p: float | None = None
    odds_ratio: float | None = None
    if r == 2 and c == 2:
        f_res = stats.fisher_exact(obs)
        fisher_p = round_p(float(f_res.pvalue), 6)
        odds_ratio = round(float(f_res.statistic), 6) if np.isfinite(f_res.statistic) else None

    h_batch = _entropy(obs.sum(axis=1))
    h_target = _entropy(obs.sum(axis=0))
    h_joint = _entropy(obs.ravel())
    mi = max(0.0, h_batch + h_target - h_joint)
    nmi = (2.0 * mi / (h_batch + h_target)) if (h_batch + h_target) > 1e-15 else 0.0
    theils_u = (mi / h_target) if h_target > 1e-15 else 0.0

    crosstab_rows: list[dict[str, Any]] = []
    for b_name in ct.index:
        for t_name in ct.columns:
            crosstab_rows.append(
                {
                    "batch_col": batch_col,
                    "batch_value": str(b_name),
                    "target_col": target_col,
                    "target_value": str(t_name),
                    "count": int(ct.loc[b_name, t_name]),
                }
            )

    summary = {
        "batch_col": batch_col,
        "target_col": target_col,
        "sample_size": n,
        "dropped_missing": dropped,
        "batch_levels": r,
        "target_levels": c,
        "batches_with_single_target_class_count": len(single_class_batches),
        "batches_with_single_target_class": single_class_batches,
        "batches_with_multiple_target_classes_count": len(multi_class_batches),
        "batches_with_multiple_target_classes": multi_class_batches,
        "target_classes_in_single_batch": single_batch_targets,
        "lopo_evaluable_batches_count": len(lopo_evaluable),
        "lopo_evaluable_batches": lopo_evaluable,
        "chi2_statistic": round(chi2_val, 6),
        "chi2_dof": chi2_dof,
        "chi2_p_value": round_p(chi2_p, 6),
        "fisher_p_value": fisher_p,
        "fisher_odds_ratio": odds_ratio,
        "cramers_v": round(cramers_v, 6),
        "cramers_v_bias_corrected": round(cramers_v_corr, 6),
        "normalized_mutual_info": round(float(nmi), 6),
        "theils_u_target_given_batch": round(float(theils_u), 6),
        "contingency": {str(b): {str(t): int(ct.loc[b, t]) for t in ct.columns} for b in ct.index},
    }
    return summary, crosstab_rows


def _analyze_numeric_covariate(
    df: pd.DataFrame,
    target_col: str,
    num_col: str,
) -> dict[str, Any]:
    bad_t = _is_missing_series(df[target_col])
    vals_num = pd.to_numeric(df[num_col], errors="coerce")
    bad = bad_t | vals_num.isna().to_numpy(dtype=bool)
    sub = pd.DataFrame({
        "target": df.loc[~bad, target_col].astype(str),
        "val": vals_num.loc[~bad].to_numpy(dtype=float),
    })
    if len(sub) < 3 or sub["target"].nunique() < 2:
        return {
            "column": num_col,
            "target_col": target_col,
            "sample_size": len(sub),
            "dropped_missing": int(bad.sum()),
            "testable": False,
            "reason": "amostras ou grupos insuficientes após remover valores ausentes/não numéricos",
        }

    groups = sorted(sub["target"].unique().tolist())
    arrays = [sub.loc[sub["target"] == g, "val"].to_numpy(dtype=float) for g in groups]
    all_const = len({float(v) for arr in arrays for v in arr}) < 2
    if all_const:
        h_val, p_val, eps2 = 0.0, 1.0, 0.0
    else:
        kw = stats.kruskal(*arrays)
        h_val = float(kw.statistic)
        p_val = float(kw.pvalue)
        n = len(sub)
        k = len(groups)
        eps2 = max(0.0, (h_val - k + 1.0) / max(1.0, float(n - k)))

    per_group: dict[str, dict[str, Any]] = {}
    for g, arr in zip(groups, arrays):
        q25, q75 = np.percentile(arr, [25, 75])
        per_group[g] = {
            "n": int(arr.size),
            "median": round(float(np.median(arr)), 6),
            "mean": round(float(np.mean(arr)), 6),
            "iqr": round(float(q75 - q25), 6),
        }

    return {
        "column": num_col,
        "target_col": target_col,
        "sample_size": len(sub),
        "dropped_missing": int(bad.sum()),
        "testable": True,
        "kruskal_H": round(h_val, 6),
        "kruskal_p_value": round_p(p_val, 6),
        "epsilon_squared": round(float(eps2), 6),
        "groups": per_group,
    }


def run_confounders(
    ws: Workspace,
    *,
    metadata_path: Path,
    target_col: str = "diagnosis",
    batch_cols: list[str] | None = None,
    numeric_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Compute batch/study confounding metrics against target_col and log to ledger."""
    if not metadata_path.exists():
        raise ConfoundersRefused(f"arquivo de metadados não encontrado: {metadata_path}")

    df = read_metadata(metadata_path, ConfoundersRefused)
    if df.empty:
        raise ConfoundersRefused("metadados vazios")

    batches = list(dict.fromkeys(batch_cols or ["study"]))
    nums = list(dict.fromkeys(numeric_cols or []))

    for col in [target_col, *batches, *nums]:
        if col not in df.columns:
            raise ConfoundersRefused(f"coluna '{col}' ausente em {metadata_path}")
    if target_col in [*batches, *nums]:
        raise ConfoundersRefused(f"a coluna '{target_col}' é o alvo e não pode ser comparada com ela mesma")

    categorical_results: list[dict[str, Any]] = []
    all_ct_rows: list[dict[str, Any]] = []
    for bcol in batches:
        summary, ct_rows = _analyze_categorical_pair(df, target_col, bcol)
        categorical_results.append(summary)
        all_ct_rows.extend(ct_rows)

    numeric_results = [_analyze_numeric_covariate(df, target_col, ncol) for ncol in nums]

    tsv_lines = ["batch_col\tbatch_value\ttarget_col\ttarget_value\tcount"]
    for r in all_ct_rows:
        tsv_lines.append(
            f"{r['batch_col']}\t{r['batch_value']}\t{r['target_col']}\t{r['target_value']}\t{r['count']}"
        )
    ct_path = ws.metrics_dir / "confounders_crosstab.tsv"
    ct_sha = write_text_atomic(ct_path, "\n".join(tsv_lines) + "\n")

    source = {"path": str(metadata_path), "sha256": sha256_file(metadata_path)}
    out_path = ws.metrics_dir / "confounders.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "target_col": target_col,
        "batch_cols": batches,
        "numeric_cols": nums,
        "source": source,
        "crosstab_table": {"path": str(ct_path), "sha256": ct_sha},
        "categorical": categorical_results,
        "numeric": numeric_results,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "confounders_analyzed",
        {
            "run": "confounders",
            "target_col": target_col,
            "batch_cols": batches,
            "numeric_cols": nums,
            "source": source,
            "crosstab_table": payload["crosstab_table"],
            "summary": [
                {
                    "batch_col": c["batch_col"],
                    "cramers_v": c["cramers_v"],
                    "theils_u_target_given_batch": c["theils_u_target_given_batch"],
                    "batches_with_single_target_class_count": c["batches_with_single_target_class_count"],
                    "lopo_evaluable_batches_count": c["lopo_evaluable_batches_count"],
                }
                for c in categorical_results
            ],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        "crosstab_table": payload["crosstab_table"],
        "categorical": categorical_results,
        "numeric": numeric_results,
    }
