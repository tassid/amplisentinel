"""Paired and longitudinal microbiome analysis (`amplisentinel longitudinal`).

Supports repeated measures per subject across ordered timepoints:
- **2 timepoints (paired):** exact per-subject delta `value(t1) - value(t0)`,
  Wilcoxon signed-rank test, paired t-test, rank-biserial effect size, BH FDR,
  and optional delta-by-group comparison (`--group-col`, Mann-Whitney / Kruskal-Wallis).
- **>= 3 timepoints (longitudinal):** Friedman chi-square test + Kendall's W
  concordance on complete-case subjects, plus per-subject linear slope and
  step-to-step volatility (`mean |delta|`) with BH FDR.
- **Optional beta volatility (`--dist`):** within-subject consecutive step distances
  `d(t_i, t_{i+1})` and drift from baseline `d(t_0, t_k)`, optionally compared
  across `--group-col`.

Accepts either a sample-metrics TSV (e.g., `alpha_samples.tsv`) or a feature count
table (`--table`, transformed with CLR). Data only: never recommends interventions
or timepoint cutoffs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .between import _is_missing_series
from .common import (
    read_labeled_tsv,
    read_metadata,
    refuse_duplicate_ids,
    round_p,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .compositional import CompositionalRefused, compute_clr, load_feature_table
from .ordination import OrdinationRefused, _load_distance_tsv
from .permdisp import _bh_adjust
from .workspace import Workspace


class LongitudinalRefused(Exception):
    """Longitudinal analysis could not start."""


def _rank_biserial_paired(deltas: np.ndarray) -> float:
    nz = deltas[np.abs(deltas) > 1e-12]
    if len(nz) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nz))
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    total = w_pos + w_neg
    return float((w_pos - w_neg) / total) if total > 0 else 0.0


def _compare_groups(values: np.ndarray, groups: np.ndarray) -> tuple[str, float, float]:
    unique_g = sorted(set(groups.tolist()))
    if len(unique_g) < 2:
        return "none", 0.0, 1.0
    arrays = [values[groups == g] for g in unique_g]
    if any(len(a) < 2 for a in arrays):
        return "insufficient_group_size", 0.0, 1.0
    if len(unique_g) == 2:
        res = stats.mannwhitneyu(arrays[1], arrays[0], alternative="two-sided")
        return "mannwhitneyu", float(res.statistic), float(res.pvalue)
    if np.allclose(values, values[0]):
        return "kruskal", 0.0, 1.0
    res = stats.kruskal(*arrays)
    stat_v = float(res.statistic) if np.isfinite(res.statistic) else 0.0
    p_v = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
    return "kruskal", stat_v, p_v


def run_longitudinal(
    ws: Workspace,
    *,
    metadata_path: Path,
    subject_col: str,
    time_col: str,
    time_order: list[str],
    metrics_path: Path | None = None,
    metrics_cols: list[str] | None = None,
    table_path: Path | None = None,
    dist_path: Path | None = None,
    group_col: str | None = None,
    min_prevalence: float = 0.0,
    pseudocount: float = 1.0,
    alpha: float = 0.05,
    samples_as_rows: bool = False,
) -> dict[str, Any]:
    """Run paired / longitudinal subject-level analysis and optional beta volatility."""
    if not metadata_path.is_file():
        raise LongitudinalRefused(f"arquivo de metadados não encontrado: {metadata_path}")
    if metrics_path is None and table_path is None and dist_path is None:
        raise LongitudinalRefused("informe pelo menos um de --metrics-tsv, --table ou --dist")
    if not (0.0 < alpha < 1.0):
        raise LongitudinalRefused("alpha precisa estar entre 0 e 1")

    clean_order = [str(t).strip() for t in time_order if str(t).strip()]
    if len(clean_order) < 2:
        raise LongitudinalRefused("--time-order precisa de pelo menos 2 pontos temporais distintos")
    if len(set(clean_order)) != len(clean_order):
        raise LongitudinalRefused(f"--time-order contém valores duplicados: {clean_order}")

    meta_df = read_metadata(metadata_path, LongitudinalRefused)
    if meta_df.empty:
        raise LongitudinalRefused("metadados vazios")
    id_col = next(
        (c for c in ("sample", "ID", "sample_id", "sample-id") if c in meta_df.columns),
        meta_df.columns[0],
    )
    meta_df[id_col] = meta_df[id_col].astype(str)
    refuse_duplicate_ids(meta_df[id_col], LongitudinalRefused)
    meta_df = meta_df.set_index(id_col)

    req_cols = [subject_col, time_col] + ([group_col] if group_col else [])
    for col in req_cols:
        if col not in meta_df.columns:
            raise LongitudinalRefused(f"coluna '{col}' ausente em {metadata_path}")
    if len(set(req_cols)) < len(req_cols):
        raise LongitudinalRefused(f"a mesma coluna foi indicada em dois papéis: {', '.join(req_cols)}")

    sub_meta = meta_df[req_cols].copy()
    bad_mask = np.zeros(len(sub_meta), dtype=bool)
    for col in req_cols:
        bad_mask |= _is_missing_series(sub_meta[col])
    sub_meta = sub_meta.loc[~bad_mask].copy()
    sub_meta[subject_col] = sub_meta[subject_col].astype(str)
    sub_meta[time_col] = sub_meta[time_col].astype(str)
    if group_col:
        sub_meta[group_col] = sub_meta[group_col].astype(str)

    sub_meta = sub_meta[sub_meta[time_col].isin(clean_order)].copy()
    if sub_meta.empty:
        raise LongitudinalRefused("nenhuma amostra corresponde aos pontos em --time-order")

    sources: dict[str, dict[str, str]] = {
        "metadata": {"path": str(metadata_path), "sha256": sha256_file(metadata_path)}
    }

    # Assemble numeric feature/metric matrix (samples x targets)
    target_df: pd.DataFrame | None = None
    target_kind = "none"
    if metrics_path is not None:
        if not metrics_path.is_file():
            raise LongitudinalRefused(f"tabela de métricas não encontrada: {metrics_path}")
        sources["metrics_tsv"] = {"path": str(metrics_path), "sha256": sha256_file(metrics_path)}
        mdf = read_labeled_tsv(metrics_path, LongitudinalRefused)
        if mdf.empty:
            raise LongitudinalRefused("tabela de métricas vazia")
        m_id = next(
            (c for c in ("sample", "ID", "sample_id", "sample-id") if c in mdf.columns),
            mdf.columns[0],
        )
        mdf[m_id] = mdf[m_id].astype(str)
        mdf = mdf.set_index(m_id)
        if metrics_cols:
            missing_mc = [c for c in metrics_cols if c not in mdf.columns]
            if missing_mc:
                raise LongitudinalRefused(f"colunas ausentes em {metrics_path}: {missing_mc}")
            use_cols = list(dict.fromkeys(metrics_cols))
        else:
            use_cols = [c for c in mdf.columns if pd.to_numeric(mdf[c], errors="coerce").notna().all()]
        if not use_cols:
            raise LongitudinalRefused(f"nenhuma coluna numérica encontrada em {metrics_path}")
        target_df = mdf[use_cols].apply(pd.to_numeric, errors="coerce")
        target_kind = "sample_metrics"
    elif table_path is not None:
        try:
            counts_df = load_feature_table(table_path, samples_as_rows=samples_as_rows)
        except CompositionalRefused as exc:
            raise LongitudinalRefused(str(exc)) from None
        sources["table"] = {"path": str(table_path), "sha256": sha256_file(table_path)}
        common_s = [s for s in counts_df.columns if s in sub_meta.index]
        if len(common_s) < 4:
            raise LongitudinalRefused("menos de 4 amostras em comum entre tabela e metadados")
        try:
            _, clr_df, _ = compute_clr(
                counts_df[common_s],
                min_prevalence=min_prevalence,
                pseudocount=pseudocount,
                zero_method="pseudocount",
            )
        except CompositionalRefused as exc:
            raise LongitudinalRefused(str(exc)) from None
        target_df = clr_df.T
        target_kind = "clr_features"

    # Build subject -> {timepoint: sample_id} map on available samples
    avail_samples = set(sub_meta.index)
    if target_df is not None:
        avail_samples &= set(target_df.index)
    dist_df: pd.DataFrame | None = None
    if dist_path is not None:
        try:
            dist_df = _load_distance_tsv(dist_path)
        except OrdinationRefused as exc:
            raise LongitudinalRefused(str(exc)) from None
        sources["distance_matrix"] = {"path": str(dist_path), "sha256": sha256_file(dist_path)}
        if target_df is None:
            avail_samples &= set(dist_df.index)

    active_meta = sub_meta.loc[[s for s in sub_meta.index if s in avail_samples]].copy()

    # Refuse duplicate (subject, timepoint) measurements to guarantee unambiguous pairing.
    # A repeated sample that is not in the data (for example, one that was sequenced again) does not count
    dup_pairs = active_meta.duplicated(subset=[subject_col, time_col], keep=False)
    if dup_pairs.any():
        bad_subjs = sorted(active_meta.loc[dup_pairs, subject_col].unique().tolist())
        raise LongitudinalRefused(
            f"amostras duplicadas para o mesmo (sujeito, tempo): {bad_subjs[:5]}"
        )

    subj_map: dict[str, dict[str, str]] = {}
    subj_group: dict[str, str] = {}
    for sid, row in active_meta.iterrows():
        subj = str(row[subject_col])
        tp = str(row[time_col])
        subj_map.setdefault(subj, {})[tp] = str(sid)
        if group_col:
            g = str(row[group_col])
            if subj in subj_group and subj_group[subj] != g:
                raise LongitudinalRefused(
                    f"sujeito '{subj}' muda de grupo em '{group_col}' entre tempos"
                )
            subj_group[subj] = g

    all_subjects = sorted(subj_map.keys())
    complete_subjects = [s for s in all_subjects if all(tp in subj_map[s] for tp in clean_order)]
    incomplete_subjects = [s for s in all_subjects if s not in set(complete_subjects)]

    if len(complete_subjects) < 3:
        raise LongitudinalRefused(
            f"menos de 3 sujeitos completos em todos os tempos {clean_order} (encontrados: {len(complete_subjects)})"
        )

    is_paired = len(clean_order) == 2
    results_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    results_table_ref: dict[str, str] | None = None
    deltas_table_ref: dict[str, str] | None = None

    if target_df is not None:
        pvals_primary: list[float] = []
        pvals_grp: list[float] = []
        t_idx = np.arange(len(clean_order), dtype=float)
        grp_arr = np.array([subj_group[s] for s in complete_subjects]) if group_col else None

        for col in target_df.columns:
            mat = np.array(
                [[float(target_df.loc[subj_map[s][tp], col]) for tp in clean_order] for s in complete_subjects],
                dtype=float,
            )
            if not np.all(np.isfinite(mat)):
                continue

            if is_paired:
                x0, x1 = mat[:, 0], mat[:, 1]
                deltas = x1 - x0
                if np.allclose(deltas, 0.0):
                    w_stat, w_p = 0.0, 1.0
                    t_stat, t_p = 0.0, 1.0
                else:
                    w_res = stats.wilcoxon(x1, x0, zero_method="wilcox", alternative="two-sided")
                    w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
                    t_res = stats.ttest_rel(x1, x0)
                    t_stat = float(t_res.statistic) if np.isfinite(t_res.statistic) else 0.0
                    t_p = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0
                rb = _rank_biserial_paired(deltas)
                rec: dict[str, Any] = {
                    "target": str(col),
                    "test": "wilcoxon_signed_rank",
                    "n_subjects": len(complete_subjects),
                    "delta_median": round(float(np.median(deltas)), 6),
                    "delta_mean": round(float(np.mean(deltas)), 6),
                    "delta_iqr": round(float(np.percentile(deltas, 75) - np.percentile(deltas, 25)), 6),
                    "rank_biserial": round(rb, 6),
                    "statistic": round(w_stat, 6),
                    "p_value": round_p(w_p, 6),
                    "paired_t_statistic": round(t_stat, 6),
                    "paired_t_p_value": round_p(t_p, 6),
                }
                for subj, dval in zip(complete_subjects, deltas):
                    delta_rows.append(
                        {
                            "subject": subj,
                            **({"group": subj_group[subj]} if group_col else {}),
                            "target": str(col),
                            "delta": round(float(dval), 6),
                        }
                    )
                if grp_arr is not None:
                    gtest, gstat, gp = _compare_groups(deltas, grp_arr)
                    rec["delta_group_test"] = gtest
                    rec["delta_group_statistic"] = round(gstat, 6)
                    rec["delta_group_p_value"] = round_p(gp, 6)
                    pvals_grp.append(gp)
                pvals_primary.append(w_p)
                results_rows.append(rec)
            else:
                cols_list = [mat[:, j] for j in range(len(clean_order))]
                if np.allclose(mat, mat[:, [0]]):
                    f_stat, f_p = 0.0, 1.0
                else:
                    f_res = stats.friedmanchisquare(*cols_list)
                    f_stat = float(f_res.statistic) if np.isfinite(f_res.statistic) else 0.0
                    f_p = float(f_res.pvalue) if np.isfinite(f_res.pvalue) else 1.0
                kendall_w = f_stat / (len(complete_subjects) * (len(clean_order) - 1))
                # Per-subject OLS slope and mean step volatility
                t_centered = t_idx - np.mean(t_idx)
                denom_t = float(np.sum(t_centered ** 2))
                slopes = ((mat - np.mean(mat, axis=1, keepdims=True)) @ t_centered) / denom_t
                vols = np.mean(np.abs(np.diff(mat, axis=1)), axis=1)
                rec = {
                    "target": str(col),
                    "test": "friedman",
                    "n_subjects": len(complete_subjects),
                    "n_timepoints": len(clean_order),
                    "statistic": round(f_stat, 6),
                    "kendall_w": round(float(kendall_w), 6),
                    "p_value": round_p(f_p, 6),
                    "slope_median": round(float(np.median(slopes)), 6),
                    "volatility_median": round(float(np.median(vols)), 6),
                }
                for subj, sl, vl in zip(complete_subjects, slopes, vols):
                    delta_rows.append(
                        {
                            "subject": subj,
                            **({"group": subj_group[subj]} if group_col else {}),
                            "target": str(col),
                            "slope": round(float(sl), 6),
                            "volatility": round(float(vl), 6),
                        }
                    )
                if grp_arr is not None:
                    gtest, gstat, gp = _compare_groups(slopes, grp_arr)
                    rec["slope_group_test"] = gtest
                    rec["slope_group_statistic"] = round(gstat, 6)
                    rec["slope_group_p_value"] = round_p(gp, 6)
                    pvals_grp.append(gp)
                pvals_primary.append(f_p)
                results_rows.append(rec)

        q_primary = _bh_adjust(pvals_primary)
        for rec, qv in zip(results_rows, q_primary):
            rec["q_value"] = round_p(float(qv), 6)
            rec["below_alpha"] = bool(qv <= alpha)
        if grp_arr is not None and pvals_grp:
            q_grp = _bh_adjust(pvals_grp)
            q_col = "delta_group_q_value" if is_paired else "slope_group_q_value"
            for rec, qg in zip(results_rows, q_grp):
                rec[q_col] = round_p(float(qg), 6)

        res_df = pd.DataFrame(results_rows).sort_values(
            by=["q_value", "p_value", "target"], ascending=[True, True, True]
        )
        res_path = ws.metrics_dir / "longitudinal_results.tsv"
        results_table_ref = {
            "path": str(res_path),
            "sha256": write_text_atomic(res_path, res_df.to_csv(sep="\t", index=False)),
        }
        del_df = pd.DataFrame(delta_rows)
        del_path = ws.metrics_dir / "longitudinal_deltas.tsv"
        deltas_table_ref = {
            "path": str(del_path),
            "sha256": write_text_atomic(del_path, del_df.to_csv(sep="\t", index=False)),
        }

    # Optional beta-diversity within-subject volatility and drift from baseline
    beta_vol_summary: dict[str, Any] | None = None
    beta_vol_table_ref: dict[str, str] | None = None
    if dist_df is not None:
        dist_complete = [
            s for s in complete_subjects if all(subj_map[s][tp] in dist_df.index for tp in clean_order)
        ]
        if len(dist_complete) < 3:
            raise LongitudinalRefused(
                f"menos de 3 sujeitos completos na matriz de distância (encontrados: {len(dist_complete)})"
            )
        vol_rows: list[dict[str, Any]] = []
        for subj in dist_complete:
            sids = [subj_map[subj][tp] for tp in clean_order]
            step_dists = [float(dist_df.loc[sids[i], sids[i + 1]]) for i in range(len(sids) - 1)]
            drift_last = float(dist_df.loc[sids[0], sids[-1]])
            vol_rows.append(
                {
                    "subject": subj,
                    **({"group": subj_group[subj]} if group_col else {}),
                    "mean_step_distance": round(float(np.mean(step_dists)), 6),
                    "max_step_distance": round(float(np.max(step_dists)), 6),
                    "baseline_to_final_distance": round(drift_last, 6),
                }
            )
        vdf = pd.DataFrame(vol_rows)
        vpath = ws.metrics_dir / "longitudinal_beta_volatility.tsv"
        beta_vol_table_ref = {
            "path": str(vpath),
            "sha256": write_text_atomic(vpath, vdf.to_csv(sep="\t", index=False)),
        }
        beta_vol_summary = {
            "subjects_evaluated": len(dist_complete),
            "mean_step_distance_median": round(float(vdf["mean_step_distance"].median()), 6),
            "baseline_to_final_median": round(float(vdf["baseline_to_final_distance"].median()), 6),
            "table": beta_vol_table_ref,
        }
        if group_col:
            gtest, gstat, gp = _compare_groups(
                vdf["mean_step_distance"].to_numpy(dtype=float),
                vdf["group"].astype(str).to_numpy(),
            )
            beta_vol_summary["group_comparison"] = {
                "test": gtest,
                "statistic": round(gstat, 6),
                "p_value": round_p(gp, 6),
            }

    out_path = ws.metrics_dir / "longitudinal.json"
    payload: dict[str, Any] = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "design": "paired" if is_paired else "longitudinal",
        "target_kind": target_kind,
        "subject_col": subject_col,
        "time_col": time_col,
        "group_col": group_col,
        "time_order": clean_order,
        "alpha": float(alpha),
        "complete_subjects_count": len(complete_subjects),
        "incomplete_subjects_dropped_count": len(incomplete_subjects),
        "incomplete_subjects_dropped": incomplete_subjects,
        "targets_tested": len(results_rows),
        "targets_below_alpha": sum(1 for r in results_rows if r.get("below_alpha")),
        "results": results_rows,
        "beta_volatility": beta_vol_summary,
        "sources": sources,
        **({"results_table": results_table_ref} if results_table_ref else {}),
        **({"deltas_table": deltas_table_ref} if deltas_table_ref else {}),
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "longitudinal_recorded",
        {
            "run": "longitudinal",
            "design": payload["design"],
            "target_kind": target_kind,
            "subject_col": subject_col,
            "time_col": time_col,
            "time_order": clean_order,
            "complete_subjects_count": len(complete_subjects),
            "incomplete_subjects_dropped_count": len(incomplete_subjects),
            "targets_tested": payload["targets_tested"],
            "targets_below_alpha": payload["targets_below_alpha"],
            "sources": sources,
            **({"results_table": results_table_ref} if results_table_ref else {}),
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}
