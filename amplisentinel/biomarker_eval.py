"""Biomarker evaluation and probability calibration audit (`amplisentinel biomarker-eval`).

Audits binary out-of-fold predictions (such as LOPO cross-study predictions) for:
- Discrimination: ROC-AUC with exact Sun & Xu (2014) fast DeLong 95% CI and
  seeded stratified bootstrap 95% CI; PR-AUC (Average Precision) with baseline
  prevalence and bootstrap 95% CI.
- Calibration: Brier score, Brier Skill Score (vs prevalence baseline),
  Expected Calibration Error (ECE), Maximum Calibration Error (MCE), logistic
  calibration intercept & slope, and per-bin reliability table.
- Operating cutoffs: exact confusion counts (TP, FP, TN, FN), sensitivity,
  specificity, precision (PPV), NPV, F1, balanced accuracy, MCC, and Youden J
  at every researcher-declared probability cutoff (`--cutoffs`).
- Cross-study / per-fold breakdown (`--study-col`): per-study ROC-AUC, PR-AUC,
  Brier, ECE, class counts, single-class fold detection, and macro summary.

Data only: reports exact metrics, confidence intervals, confusion counts, and
SHA-256 digests. Never declares a biomarker clinically useful or calibrated.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .common import (
    read_metadata,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .workspace import Workspace

_Z_95 = 1.959963984540054


class BiomarkerEvalRefused(Exception):
    """Biomarker evaluation audit could not start."""


def _parse_cutoffs(raw: str | list[float]) -> list[float]:
    if isinstance(raw, list):
        vals = [float(x) for x in raw]
    else:
        parts = [p.strip() for p in str(raw).split(",") if p.strip()]
        if not parts:
            raise BiomarkerEvalRefused("cutoffs vazio")
        try:
            vals = [float(p) for p in parts]
        except ValueError as exc:
            raise BiomarkerEvalRefused(f"cutoffs inválido: {exc}") from None
    for v in vals:
        if not math.isfinite(v) or not (0.0 < v < 1.0):
            raise BiomarkerEvalRefused(f"cutoff precisa estar estritamente em (0, 1): {v}")
    return sorted(set(vals))


def _delong_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float | None, float | None, float | None, float | None]:
    """Exact empirical ROC-AUC and Sun & Xu (2014) fast DeLong SE & 95% CI."""
    pos = y_prob[y_true == 1]
    neg = y_prob[y_true == 0]
    m = len(pos)
    n = len(neg)
    if m < 1 or n < 1:
        return None, None, None, None

    all_scores = np.concatenate([pos, neg])
    r_all = stats.rankdata(all_scores, method="average")
    r_pos = stats.rankdata(pos, method="average")
    r_neg = stats.rankdata(neg, method="average")

    v10 = (r_all[:m] - r_pos) / float(n)
    v01 = 1.0 - (r_all[m:] - r_neg) / float(m)
    auc = float(np.mean(v10))

    s10 = float(np.var(v10, ddof=1)) if m > 1 else 0.0
    s01 = float(np.var(v01, ddof=1)) if n > 1 else 0.0
    se = math.sqrt(max(0.0, s10 / float(m) + s01 / float(n)))
    ci_lo = max(0.0, min(1.0, auc - _Z_95 * se))
    ci_hi = max(0.0, min(1.0, auc + _Z_95 * se))
    return round(auc, 6), round(se, 6), round(ci_lo, 6), round(ci_hi, 6)


def _pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    """Average Precision (step-wise area under precision-recall curve)."""
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0 or n_pos == len(y_true):
        return None
    order = np.argsort(-y_prob, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1).astype(float)
    fp = np.cumsum(y_sorted == 0).astype(float)
    prec = tp / np.maximum(tp + fp, 1.0)
    rec = tp / float(n_pos)
    # Collapse ties at identical score thresholds (keep last index of each distinct score)
    scores_sorted = y_prob[order]
    distinct = np.r_[np.where(np.diff(scores_sorted) != 0)[0], len(scores_sorted) - 1]
    rec_d = rec[distinct]
    prec_d = prec[distinct]
    rec_prev = np.r_[0.0, rec_d[:-1]]
    ap = float(np.sum((rec_d - rec_prev) * prec_d))
    return round(ap, 6)


def _roc_curve_points(y_true: np.ndarray, y_prob: np.ndarray, max_points: int = 120) -> list[dict[str, float]]:
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return []
    order = np.argsort(-y_prob, kind="mergesort")
    scores = y_prob[order]
    ys = y_true[order]
    tp = np.cumsum(ys == 1).astype(float)
    fp = np.cumsum(ys == 0).astype(float)
    distinct = np.r_[np.where(np.diff(scores) != 0)[0], len(scores) - 1]
    fprs = np.r_[0.0, fp[distinct] / float(n_neg)]
    tprs = np.r_[0.0, tp[distinct] / float(n_pos)]
    if len(fprs) > max_points:
        idx = np.linspace(0, len(fprs) - 1, max_points).round().astype(int)
        fprs = fprs[idx]
        tprs = tprs[idx]
    return [{"fpr": round(float(f), 5), "tpr": round(float(t), 5)} for f, t in zip(fprs, tprs)]


def _calibration_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, *, n_bins: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    n = len(y_true)
    prev = float(np.mean(y_true))
    brier = float(np.mean((y_prob - y_true) ** 2))
    brier_ref = prev * (1.0 - prev)
    bss = 1.0 - (brier / brier_ref) if brier_ref > 1e-12 else None

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_rows: list[dict[str, Any]] = []
    ece = 0.0
    mce = 0.0
    for bi in range(n_bins):
        lo, hi = float(edges[bi]), float(edges[bi + 1])
        if bi == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bin_rows.append(
                {
                    "bin": bi + 1,
                    "prob_low": round(lo, 4),
                    "prob_high": round(hi, 4),
                    "count": 0,
                    "mean_predicted": None,
                    "observed_rate": None,
                    "abs_error": None,
                }
            )
            continue
        mp = float(np.mean(y_prob[mask]))
        obs = float(np.mean(y_true[mask]))
        ae = abs(obs - mp)
        ece += (cnt / float(n)) * ae
        mce = max(mce, ae)
        bin_rows.append(
            {
                "bin": bi + 1,
                "prob_low": round(lo, 4),
                "prob_high": round(hi, 4),
                "count": cnt,
                "mean_predicted": round(mp, 6),
                "observed_rate": round(obs, 6),
                "abs_error": round(ae, 6),
            }
        )

    # Logistic recalibration: y ~ sigmoid(a + b * logit(p))
    cal_intercept: float | None = None
    cal_slope: float | None = None
    if 0 < int(np.sum(y_true == 1)) < n and float(np.std(y_prob)) > 1e-9:
        p_clip = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
        logit_p = np.log(p_clip / (1.0 - p_clip))

        def nll(params: np.ndarray) -> float:
            eta = np.clip(params[0] + params[1] * logit_p, -30.0, 30.0)
            # numerically stable binary cross-entropy + tiny ridge for separability
            loss = float(np.sum(np.logaddexp(0.0, eta) - y_true * eta))
            return loss + 1e-6 * float(params[0] ** 2 + (params[1] - 1.0) ** 2)

        res = optimize.minimize(nll, np.array([0.0, 1.0]), method="BFGS")
        if res.success and np.all(np.isfinite(res.x)):
            cal_intercept = round(float(res.x[0]), 6)
            cal_slope = round(float(res.x[1]), 6)

    summary = {
        "brier_score": round(brier, 6),
        "brier_baseline": round(brier_ref, 6),
        "brier_skill_score": round(bss, 6) if bss is not None else None,
        "ece": round(ece, 6),
        "mce": round(mce, 6),
        "n_bins": int(n_bins),
        "calibration_intercept": cal_intercept,
        "calibration_slope": cal_slope,
    }
    return summary, bin_rows


def _cutoff_metrics(y_true: np.ndarray, y_prob: np.ndarray, cutoff: float) -> dict[str, Any]:
    pred = (y_prob >= cutoff).astype(int)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))

    sens = tp / float(tp + fn) if (tp + fn) > 0 else None
    spec = tn / float(tn + fp) if (tn + fp) > 0 else None
    ppv = tp / float(tp + fp) if (tp + fp) > 0 else None
    npv = tn / float(tn + fn) if (tn + fn) > 0 else None
    f1 = (2.0 * tp) / float(2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else None
    bal_acc = 0.5 * (sens + spec) if (sens is not None and spec is not None) else None
    youden = (sens + spec - 1.0) if (sens is not None and spec is not None) else None
    mcc_den = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = float(tp * tn - fp * fn) / mcc_den if mcc_den > 0.0 else None

    return {
        "cutoff": float(cutoff),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": round(sens, 6) if sens is not None else None,
        "specificity": round(spec, 6) if spec is not None else None,
        "ppv_precision": round(ppv, 6) if ppv is not None else None,
        "npv": round(npv, 6) if npv is not None else None,
        "f1": round(f1, 6) if f1 is not None else None,
        "balanced_accuracy": round(bal_acc, 6) if bal_acc is not None else None,
        "youden_j": round(youden, 6) if youden is not None else None,
        "mcc": round(mcc, 6) if mcc is not None else None,
    }


def _bootstrap_aucs(
    y_true: np.ndarray, y_prob: np.ndarray, *, bootstraps: int, seed: int
) -> dict[str, Any]:
    if bootstraps <= 0:
        return {"bootstraps": 0, "roc_auc_ci95": None, "pr_auc_ci95": None}
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return {"bootstraps": 0, "roc_auc_ci95": None, "pr_auc_ci95": None}

    rng = np.random.default_rng(int(seed))
    rocs: list[float] = []
    prs: list[float] = []
    for _ in range(int(bootstraps)):
        p_draw = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        n_draw = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([p_draw, n_draw])
        yb = y_true[idx]
        pb = y_prob[idx]
        ra, _, _, _ = _delong_roc_auc(yb, pb)
        pa = _pr_auc(yb, pb)
        if ra is not None:
            rocs.append(ra)
        if pa is not None:
            prs.append(pa)

    return {
        "bootstraps": len(rocs),
        "seed": int(seed),
        "roc_auc_ci95": (
            [round(float(np.percentile(rocs, 2.5)), 6), round(float(np.percentile(rocs, 97.5)), 6)]
            if rocs
            else None
        ),
        "pr_auc_ci95": (
            [round(float(np.percentile(prs, 2.5)), 6), round(float(np.percentile(prs, 97.5)), 6)]
            if prs
            else None
        ),
    }


def run_biomarker_eval(
    ws: Workspace,
    predictions_path: Path,
    *,
    y_true_col: str = "y_true",
    y_prob_col: str = "y_prob",
    positive_label: str | None = None,
    study_col: str | None = None,
    cutoffs: str | list[float] = "0.25,0.5,0.75",
    n_bins: int = 10,
    bootstraps: int = 200,
    seed: int = 42,
    prefix: str = "biomarker_eval",
) -> dict[str, Any]:
    """Run out-of-fold binary biomarker evaluation and calibration audit."""
    prefix = safe_prefix(prefix, BiomarkerEvalRefused)
    if not predictions_path.is_file():
        raise BiomarkerEvalRefused(f"arquivo de predições não encontrado: {predictions_path}")
    if n_bins < 2 or n_bins > 50:
        raise BiomarkerEvalRefused("n_bins precisa estar entre 2 e 50")
    if bootstraps < 0:
        raise BiomarkerEvalRefused("bootstraps precisa ser >= 0")

    cutoff_list = _parse_cutoffs(cutoffs)

    df = read_metadata(predictions_path, BiomarkerEvalRefused)
    if df.empty:
        raise BiomarkerEvalRefused("arquivo de predições vazio")
    for req_col in (y_true_col, y_prob_col):
        if req_col not in df.columns:
            raise BiomarkerEvalRefused(f"coluna obrigatória ausente nas predições: {req_col}")
    if study_col is not None and study_col not in df.columns:
        raise BiomarkerEvalRefused(f"coluna de estudo/fold ausente nas predições: {study_col}")

    prob_s = pd.to_numeric(df[y_prob_col], errors="coerce")
    if prob_s.isna().any():
        raise BiomarkerEvalRefused(f"coluna '{y_prob_col}' contém valores não numéricos ou NaN")
    y_prob = prob_s.to_numpy(dtype=float)
    if np.any((y_prob < 0.0) | (y_prob > 1.0)):
        raise BiomarkerEvalRefused(f"coluna '{y_prob_col}' precisa estar no intervalo [0, 1]")

    raw_y = df[y_true_col]
    if positive_label is not None:
        if raw_y.isna().any():
            raise BiomarkerEvalRefused(f"coluna '{y_true_col}' tem {int(raw_y.isna().sum())} célula(s) vazia(s)")
        uniq_raw = sorted({str(v).strip() for v in raw_y.dropna().tolist()})
        if positive_label not in uniq_raw:
            raise BiomarkerEvalRefused(f"positive_label '{positive_label}' não encontrado em {y_true_col}: {uniq_raw}")
        if len(uniq_raw) != 2:
            raise BiomarkerEvalRefused(f"{y_true_col} precisa ter exatamente 2 classes; encontradas: {uniq_raw}")
        y_true = np.array([1 if str(v).strip() == positive_label else 0 for v in raw_y.tolist()], dtype=int)
    else:
        num_y = pd.to_numeric(raw_y, errors="coerce")
        if num_y.isna().any() or not set(num_y.unique().tolist()).issubset({0, 1}):
            raise BiomarkerEvalRefused(
                f"coluna '{y_true_col}' precisa ser binária 0/1 (ou informe --positive-label)"
            )
        y_true = num_y.to_numpy(dtype=int)

    n_total = len(y_true)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos < 2 or n_neg < 2:
        raise BiomarkerEvalRefused(
            f"classe positiva ({n_pos}) e negativa ({n_neg}) precisam de >= 2 amostras cada"
        )

    roc_auc, delong_se, delong_lo, delong_hi = _delong_roc_auc(y_true, y_prob)
    pr_auc = _pr_auc(y_true, y_prob)
    boot = _bootstrap_aucs(y_true, y_prob, bootstraps=bootstraps, seed=seed)
    cal_summary, cal_bins = _calibration_metrics(y_true, y_prob, n_bins=n_bins)
    cutoff_rows = [_cutoff_metrics(y_true, y_prob, c) for c in cutoff_list]
    roc_pts = _roc_curve_points(y_true, y_prob)

    # Optional per-study / per-fold breakdown
    per_study_rows: list[dict[str, Any]] = []
    study_macro: dict[str, Any] | None = None
    if study_col is not None:
        studies = sorted({str(v).strip() for v in df[study_col].dropna().tolist() if str(v).strip()})
        s_aucs: list[float] = []
        s_prs: list[float] = []
        s_briers: list[float] = []
        single_class_studies = 0
        for st in studies:
            mask = df[study_col].astype(str).str.strip().to_numpy() == st
            ys = y_true[mask]
            ps = y_prob[mask]
            sp = int(np.sum(ys == 1))
            sn = int(np.sum(ys == 0))
            if sp == 0 or sn == 0:
                single_class_studies += 1
            s_roc, s_se, s_lo, s_hi = _delong_roc_auc(ys, ps)
            s_pr = _pr_auc(ys, ps)
            s_cal, _ = _calibration_metrics(ys, ps, n_bins=min(n_bins, max(2, len(ys) // 2)))
            if s_roc is not None:
                s_aucs.append(s_roc)
            if s_pr is not None:
                s_prs.append(s_pr)
            s_briers.append(float(s_cal["brier_score"]))
            per_study_rows.append(
                {
                    "study": st,
                    "n_samples": len(ys),
                    "n_positive": sp,
                    "n_negative": sn,
                    "prevalence": round(sp / float(len(ys)), 6),
                    "roc_auc": s_roc,
                    "delong_se": s_se,
                    "delong_ci95_low": s_lo,
                    "delong_ci95_high": s_hi,
                    "pr_auc": s_pr,
                    "brier_score": s_cal["brier_score"],
                    "ece": s_cal["ece"],
                }
            )
        study_macro = {
            "study_col": study_col,
            "studies_count": len(studies),
            "single_class_studies_count": single_class_studies,
            "roc_auc_macro_mean": round(float(np.mean(s_aucs)), 6) if s_aucs else None,
            "roc_auc_macro_sd": round(float(np.std(s_aucs, ddof=1)), 6) if len(s_aucs) > 1 else 0.0,
            "roc_auc_min": round(float(np.min(s_aucs)), 6) if s_aucs else None,
            "roc_auc_max": round(float(np.max(s_aucs)), 6) if s_aucs else None,
            "pr_auc_macro_mean": round(float(np.mean(s_prs)), 6) if s_prs else None,
            "brier_macro_mean": round(float(np.mean(s_briers)), 6) if s_briers else None,
        }

    out_dir = ws.metrics_dir / "biomarker_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    cutoffs_path = out_dir / f"{prefix}_cutoffs.tsv"
    cal_path = out_dir / f"{prefix}_calibration_bins.tsv"
    cutoffs_sha = write_text_atomic(cutoffs_path, pd.DataFrame(cutoff_rows).to_csv(sep="\t", index=False))
    cal_sha = write_text_atomic(cal_path, pd.DataFrame(cal_bins).to_csv(sep="\t", index=False))

    artifacts: dict[str, Any] = {
        "cutoffs_tsv": {"path": str(cutoffs_path), "sha256": cutoffs_sha},
        "calibration_bins_tsv": {"path": str(cal_path), "sha256": cal_sha},
    }
    if per_study_rows:
        st_path = out_dir / f"{prefix}_per_study.tsv"
        st_sha = write_text_atomic(st_path, pd.DataFrame(per_study_rows).to_csv(sep="\t", index=False))
        artifacts["per_study_tsv"] = {"path": str(st_path), "sha256": st_sha}

    payload: dict[str, Any] = {
        "generated_at": utc_iso(),
        "prefix": prefix,
        "seed": int(seed),
        "predictions": {"path": str(predictions_path), "sha256": sha256_file(predictions_path)},
        "y_true_col": y_true_col,
        "y_prob_col": y_prob_col,
        "positive_label": positive_label,
        "n_samples": n_total,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "prevalence": round(n_pos / float(n_total), 6),
        "discrimination": {
            "roc_auc": roc_auc,
            "delong_se": delong_se,
            "delong_ci95": [delong_lo, delong_hi] if delong_lo is not None else None,
            "pr_auc": pr_auc,
            "pr_baseline": round(n_pos / float(n_total), 6),
            "bootstrap": boot,
        },
        "calibration": cal_summary,
        "calibration_bins": cal_bins,
        "roc_curve": roc_pts,
        "cutoffs": cutoff_rows,
        "study_macro": study_macro,
        "per_study": per_study_rows,
        "artifacts": artifacts,
    }

    metrics_path = ws.metrics_dir / f"{prefix}.json"
    metrics_sha = write_json_atomic(metrics_path, payload)

    ws.ledger.append(
        "biomarker_evaluated",
        {
            "prefix": prefix,
            "seed": int(seed),
            "n_samples": n_total,
            "n_positive": n_pos,
            "n_negative": n_neg,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "brier_score": cal_summary["brier_score"],
            "ece": cal_summary["ece"],
            "study_col": study_col,
            "predictions": payload["predictions"],
            "artifacts": artifacts,
            "metrics": {"path": str(metrics_path), "sha256": metrics_sha},
        },
    )

    return {
        "metrics_path": str(metrics_path),
        "metrics_sha256": metrics_sha,
        **payload,
    }
