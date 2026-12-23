"""Pure-Python contaminant identification and blank-profile audit (`amplisentinel decontam-py`).

Implements Davis et al. (2018) `decontam` frequency, prevalence, combined,
minimum, either, and both statistical tests in pure NumPy/SciPy (zero R or
Docker runtime required), with optional per-batch testing (`minimum`, `product`,
or `fisher` batch p-value combination), optional low-biomass `isNotContaminant`
mode (`--not-contaminant`), blank-profile overlap diagnostics, and per-sample
read-removal accounting.

Data only: reports exact test statistics, p-values, feature flags, blank overlap
metrics, and per-sample read retention counts with SHA-256 digests. Never
recommends thresholds, removal decisions, or biological interpretations.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .bio_export import BioExportRefused, _load_counts_or_qza
from .choices import DECONTAM_PY_BATCH_COMBINE_MODES as BATCH_COMBINE_MODES
from .choices import DECONTAM_PY_METHODS
from .choices import DECONTAM_PY_PREV_TEST_MODES as PREV_TEST_MODES
from .common import (
    read_labeled_tsv,
    round_p,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .workspace import Workspace

_TRUE_TOKENS = {"true", "t", "1", "yes", "y", "control", "neg", "negative", "blank", "ntc"}
_FALSE_TOKENS = {"false", "f", "0", "no", "n", "sample", "pos", "positive", "true_sample"}


class DecontamPyRefused(Exception):
    """Pure-Python decontamination audit could not start."""


def _load_metadata(path: Path, sample_col: str | None) -> tuple[pd.DataFrame, str]:
    if not path.is_file():
        raise DecontamPyRefused(f"arquivo de metadados não encontrado: {path}")
    df = read_labeled_tsv(path, DecontamPyRefused, dtype=str).fillna("")
    if df.empty:
        raise DecontamPyRefused(f"metadados vazios: {path}")
    if sample_col is not None:
        if sample_col not in df.columns:
            raise DecontamPyRefused(f"coluna de amostra não encontrada nos metadados: {sample_col}")
        id_col = sample_col
    else:
        id_col = next(
            (c for c in ("sample", "ID", "sample_id", "sample-id", "#SampleID") if c in df.columns),
            df.columns[0],
        )
    mask_q2 = df[id_col].astype(str).str.strip().str.lower().isin({"#q2:types", "#q2:comment"})
    df = df.loc[~mask_q2].copy()
    if df.empty:
        raise DecontamPyRefused(f"metadados sem linhas de amostra após diretivas #q2: {path}")
    df[id_col] = df[id_col].astype(str).str.strip()
    if df[id_col].duplicated().any():
        dups = sorted(df.loc[df[id_col].duplicated(), id_col].unique().tolist())
        raise DecontamPyRefused(f"IDs de amostra duplicados nos metadados: {dups[:5]}")
    return df.set_index(id_col), id_col



def _load_metadata_sha(path: Path, sample_col: str | None = None) -> tuple[pd.DataFrame, str]:
    """Load metadata indexed by sample ID and return it with the file SHA-256."""
    import hashlib

    df, _id_col = _load_metadata(path, sample_col)
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return df, digest

def _parse_neg_mask(series: pd.Series, neg_values: list[str] | None) -> np.ndarray:
    raw = [str(v).strip() for v in series.tolist()]
    if neg_values:
        target = {v.strip().lower() for v in neg_values if v.strip()}
        if not target:
            raise DecontamPyRefused("neg_values vazio")
        return np.array([val.lower() in target for val in raw], dtype=bool)
    mask: list[bool] = []
    for val in raw:
        low = val.lower()
        if low in _TRUE_TOKENS:
            mask.append(True)
        elif low in _FALSE_TOKENS or low == "":
            mask.append(False)
        else:
            raise DecontamPyRefused(
                f"valor ambíguo na coluna de controle negativo '{val}'; informe --neg-value explicitamente"
            )
    return np.array(mask, dtype=bool)


def _fisher_combine(pvals: list[float]) -> float:
    """Fisher's method. Without every p-value there is no combined one, as in `decontam`."""
    if not pvals or not all(math.isfinite(p) for p in pvals):
        return float("nan")
    stat = -2.0 * sum(math.log(max(min(p, 1.0), 1e-300)) for p in pvals)
    return float(stats.chi2.sf(stat, 2 * len(pvals)))


def _combine_batch_pvals(pvals: list[float], mode: str) -> float:
    """One p-value from the batches, with NaN for a batch where the test is not possible.

    As `decontam`: NaN is left out of `minimum` and `product`, and counts as 0.5 in `fisher`.
    """
    valid = [p for p in pvals if math.isfinite(p)]
    if mode == "minimum":
        return float(min(valid)) if valid else float("nan")
    if mode == "product":
        return float(math.prod(valid)) if valid else float("nan")
    if mode == "fisher":
        return _fisher_combine([p if math.isfinite(p) else 0.5 for p in pvals]) if valid else float("nan")
    raise DecontamPyRefused(f"batch_combine inválido: {mode}")


def _frequency_pvalue(freq: np.ndarray, conc: np.ndarray) -> tuple[float, float | None, float | None]:
    """Davis et al. (2018) log-log F-test comparing slope=-1 vs slope=0."""
    mask = freq > 0.0
    n_pos = int(np.sum(mask))
    if n_pos < 2:
        return float("nan"), None, None

    c_pos = conc[mask]
    f_pos = freq[mask]
    if np.any(~np.isfinite(c_pos)) or np.any(c_pos <= 0.0):
        return float("nan"), None, None

    x = np.log(c_pos)
    y = np.log(f_pos)
    x_centered = x - np.mean(x)
    var_x = float(np.sum(x_centered * x_centered))
    if var_x <= 0.0:
        return float("nan"), None, None

    y_centered = y - np.mean(y)
    sse_null = float(np.sum(y_centered * y_centered))
    slope = float(np.sum(x_centered * y_centered) / var_x)

    yx = y + x  # residuals of y = b0 - 1*x
    yx_centered = yx - np.mean(yx)
    sse_contam = float(np.sum(yx_centered * yx_centered))

    spearman_r: float | None = None
    if n_pos >= 3 and float(np.std(f_pos)) > 0.0 and float(np.std(c_pos)) > 0.0:
        rho, _ = stats.spearmanr(c_pos, f_pos)
        if math.isfinite(float(rho)):
            spearman_r = round(float(rho), 6)

    if sse_null <= 0.0 and sse_contam <= 0.0:
        return float("nan"), round(slope, 6), spearman_r
    if sse_contam <= 1e-30:
        return 0.0, round(slope, 6), spearman_r
    if sse_null <= 1e-30:
        return 1.0, round(slope, 6), spearman_r

    df = n_pos - 1
    f_stat = sse_null / sse_contam
    p_val = float(stats.f.sf(f_stat, df, df))
    return p_val, round(slope, 6), spearman_r


def _prevalence_pvalue(freq: np.ndarray, neg: np.ndarray, prev_test: str) -> tuple[float, str]:
    """Davis et al. (2018) one-sided prevalence test (higher in negative controls).

    As `decontam`: chi-squared with continuity correction (R `prop.test`), or Fisher's exact test when an
    expected count is below 5, less half of the probability of the observed table (mid-p).
    """
    n = int(freq.shape[0])
    n_neg = int(np.sum(neg))
    n_pos = n - n_neg
    if n_neg < 1 or n_pos < 1:
        return float("nan"), "insufficient_controls_or_samples"

    present = freq > 0.0
    tot_present = int(np.sum(present))
    if tot_present <= 1:
        return float("nan"), "singleton_or_absent"
    if tot_present == n:
        return 0.5, "ubiquitous"

    a = int(np.sum(present & neg))
    b = int(np.sum(present & (~neg)))
    c = n_neg - a
    d = n_pos - b

    row1 = a + b
    row2 = c + d
    min_exp = min(row1 * n_neg, row1 * n_pos, row2 * n_neg, row2 * n_pos) / float(n)

    use_fisher = prev_test == "fisher" or (prev_test == "decontam_auto" and min_exp < 5.0)
    if use_fisher:
        _, p_val = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
        observed = float(stats.hypergeom.pmf(a, n, row1, n_neg))
        return float(p_val) - observed / 2.0, "fisher_exact"

    denom = float(row1 * row2 * n_neg * n_pos)
    if denom <= 0.0:
        return float("nan"), "degenerate"
    delta = a / float(n_neg) - b / float(n_pos)
    # |observed - expected| is the same in the four cells; the correction never goes past zero
    diff = abs(a - row1 * n_neg / float(n))
    diff -= min(0.5, diff)
    z = math.copysign(diff * math.sqrt(float(n) ** 3 / denom), delta)
    return float(stats.norm.sf(z)), "pearson_chi2_onesided"


def run_decontam_py(
    ws: Workspace,
    table_path: Path,
    metadata_path: Path,
    *,
    method: str = "auto",
    sample_col: str | None = None,
    neg_col: str | None = None,
    neg_values: list[str] | None = None,
    conc_col: str | None = None,
    batch_col: str | None = None,
    batch_combine: str = "minimum",
    threshold: float | None = None,
    threshold_freq: float | None = None,
    threshold_prev: float | None = None,
    not_contaminant: bool = False,
    normalize: bool = True,
    prev_test: str = "decontam_auto",
    drop_controls: bool = False,
    samples_as_rows: bool = False,
    prefix: str = "decontam_py",
) -> dict[str, Any]:
    """Run pure-Python decontamination and blank-profile audit."""
    prefix = safe_prefix(prefix, DecontamPyRefused)
    if method not in DECONTAM_PY_METHODS:
        raise DecontamPyRefused(
            f"method inválido: {method}; aceitos: {', '.join(DECONTAM_PY_METHODS)}"
        )
    if batch_combine not in BATCH_COMBINE_MODES:
        raise DecontamPyRefused(
            f"batch_combine inválido: {batch_combine}; aceitos: {', '.join(BATCH_COMBINE_MODES)}"
        )
    if prev_test not in PREV_TEST_MODES:
        raise DecontamPyRefused(
            f"prev_test inválido: {prev_test}; aceitos: {', '.join(PREV_TEST_MODES)}"
        )

    eff_threshold = (0.5 if not_contaminant else 0.1) if threshold is None else float(threshold)
    if not (0.0 < eff_threshold <= 1.0):
        raise DecontamPyRefused("threshold precisa estar no intervalo (0, 1]")
    eff_thresh_freq = eff_threshold if threshold_freq is None else float(threshold_freq)
    eff_thresh_prev = eff_threshold if threshold_prev is None else float(threshold_prev)
    if not (0.0 < eff_thresh_freq <= 1.0) or not (0.0 < eff_thresh_prev <= 1.0):
        raise DecontamPyRefused("threshold_freq e threshold_prev precisam estar em (0, 1]")

    try:
        counts_df, qza_uuid = _load_counts_or_qza(table_path, samples_as_rows=samples_as_rows)
    except BioExportRefused as exc:
        raise DecontamPyRefused(str(exc)) from None

    meta_df, resolved_sample_col = _load_metadata(metadata_path, sample_col)

    # Resolve method
    has_neg = neg_col is not None and bool(neg_col.strip())
    has_conc = conc_col is not None and bool(conc_col.strip())
    if method == "auto":
        if has_neg and has_conc:
            resolved_method = "combined"
        elif has_neg:
            resolved_method = "prevalence"
        elif has_conc:
            resolved_method = "frequency"
        else:
            raise DecontamPyRefused(
                "method=auto exige --neg-col e/ou --conc-col (sem controles nem concentração não é possível testar)"
            )
    else:
        resolved_method = method

    needs_neg = resolved_method in ("prevalence", "combined", "minimum", "either", "both")
    needs_conc = resolved_method in ("frequency", "combined", "minimum", "either", "both")
    if needs_neg and not has_neg:
        raise DecontamPyRefused(f"method={resolved_method} exige --neg-col")
    if needs_conc and not has_conc:
        raise DecontamPyRefused(f"method={resolved_method} exige --conc-col")

    if has_neg and neg_col not in meta_df.columns:
        raise DecontamPyRefused(f"coluna de controle negativo ausente nos metadados: {neg_col}")
    if has_conc and conc_col not in meta_df.columns:
        raise DecontamPyRefused(f"coluna de concentração de DNA ausente nos metadados: {conc_col}")
    if batch_col is not None and batch_col not in meta_df.columns:
        raise DecontamPyRefused(f"coluna de lote ausente nos metadados: {batch_col}")

    table_samples = list(counts_df.columns)
    shared_samples = [s for s in table_samples if s in meta_df.index]
    unmatched_table = [s for s in table_samples if s not in meta_df.index]
    unmatched_meta = [s for s in meta_df.index if s not in set(table_samples)]
    if len(shared_samples) < 2:
        raise DecontamPyRefused(
            f"amostras em comum insuficientes entre tabela e metadados: {len(shared_samples)} (mínimo 2)"
        )

    aligned_counts = counts_df[shared_samples].copy()
    aligned_meta = meta_df.loc[shared_samples].copy()

    if has_neg:
        neg_all = _parse_neg_mask(aligned_meta[str(neg_col)], neg_values)
    else:
        neg_all = np.zeros(len(shared_samples), dtype=bool)

    # Identify zero-total samples (Davis et al. excludes them from tests, tracking controls lost)
    col_sums = aligned_counts.sum(axis=0).to_numpy(dtype=float)
    nonzero_mask = col_sums > 0.0
    zero_samples = [shared_samples[i] for i, ok in enumerate(nonzero_mask) if not ok]
    zero_controls = [shared_samples[i] for i, ok in enumerate(nonzero_mask) if (not ok) and neg_all[i]]

    active_samples = [shared_samples[i] for i, ok in enumerate(nonzero_mask) if ok]
    if len(active_samples) < 2:
        raise DecontamPyRefused(
            f"amostras com leitura > 0 insuficientes após excluir totais zero: {len(active_samples)}"
        )

    active_counts = aligned_counts[active_samples]
    active_meta = aligned_meta.loc[active_samples]
    active_neg = neg_all[nonzero_mask]

    if needs_neg:
        n_neg_active = int(np.sum(active_neg))
        n_pos_active = int(np.sum(~active_neg))
        if n_neg_active < 1:
            raise DecontamPyRefused(
                "nenhum controle negativo com leituras > 0 encontrado para o teste de prevalência"
            )
        if n_pos_active < 1:
            raise DecontamPyRefused(
                "nenhuma amostra biológica (não controle) com leituras > 0 encontrada"
            )

    active_conc: np.ndarray | None = None
    if has_conc:
        conc_series = pd.to_numeric(active_meta[str(conc_col)], errors="coerce")
        if conc_series.isna().any():
            bad_ids = [active_samples[i] for i, is_na in enumerate(conc_series.isna()) if is_na]
            raise DecontamPyRefused(
                f"valores não numéricos ou ausentes em {conc_col} para amostras não-zero: {bad_ids[:5]}"
            )
        active_conc = conc_series.to_numpy(dtype=float)
        if np.any(active_conc <= 0.0):
            bad_ids = [active_samples[i] for i, v in enumerate(active_conc) if v <= 0.0]
            raise DecontamPyRefused(
                f"concentração de DNA precisa ser > 0 em {conc_col}; inválidos em: {bad_ids[:5]}"
            )

    # Batch partition
    if batch_col is not None:
        batch_labels = [str(v).strip() or "__EMPTY__" for v in active_meta[batch_col].tolist()]
    else:
        batch_labels = ["__ALL__"] * len(active_samples)

    unique_batches = sorted(set(batch_labels))
    batch_indices: dict[str, np.ndarray] = {}
    batch_summary: list[dict[str, Any]] = []
    small_batches: list[str] = []
    for bname in unique_batches:
        idx = np.array([i for i, b in enumerate(batch_labels) if b == bname], dtype=int)
        if idx.size <= 1:
            raise DecontamPyRefused(
                f"lote '{bname}' tem apenas {idx.size} amostra(s) com leitura > 0 (mínimo 2 por lote)"
            )
        if idx.size <= 4:
            small_batches.append(bname)
        batch_indices[bname] = idx
        batch_summary.append(
            {
                "batch": bname,
                "n_samples": int(idx.size),
                "n_controls": int(np.sum(active_neg[idx])),
                "n_biological": int(np.sum(~active_neg[idx])),
            }
        )

    # Frequency matrix (features x active_samples)
    raw_mat = active_counts.to_numpy(dtype=float)
    active_col_sums = raw_mat.sum(axis=0)
    if normalize:
        freq_mat = raw_mat / active_col_sums[np.newaxis, :]
    else:
        freq_mat = raw_mat.copy()

    features = list(active_counts.index)
    n_features = len(features)

    # Precompute global descriptive metrics
    n_neg_tot = int(np.sum(active_neg))
    n_pos_tot = int(np.sum(~active_neg))
    pos_mask = ~active_neg

    detail_rows: list[dict[str, Any]] = []
    flagged_ids: list[str] = []
    retained_ids: list[str] = []
    ubiquitous_count = 0
    na_score_count = 0
    prev_tests_used: dict[str, int] = {}

    for fi, fid in enumerate(features):
        f_vec = freq_mat[fi, :]
        present_all = int(np.sum(f_vec > 0.0))
        if present_all == len(active_samples):
            ubiquitous_count += 1

        prev_pos = float(np.mean(f_vec[pos_mask] > 0.0)) if n_pos_tot > 0 else None
        prev_neg = float(np.mean(f_vec[active_neg] > 0.0)) if n_neg_tot > 0 else None
        mean_pos = float(np.mean(f_vec[pos_mask])) if n_pos_tot > 0 else None
        mean_neg = float(np.mean(f_vec[active_neg])) if n_neg_tot > 0 else None
        blank_ratio: float | None = None
        if mean_neg is not None and mean_pos is not None:
            if mean_pos > 0.0:
                blank_ratio = round(mean_neg / mean_pos, 6)
            elif mean_neg > 0.0:
                blank_ratio = float("inf")
            else:
                blank_ratio = 0.0

        # Evaluate per batch
        batch_p_freq: list[float] = []
        batch_p_prev: list[float] = []
        slopes: list[float] = []
        rhos: list[float] = []
        for bname in unique_batches:
            b_idx = batch_indices[bname]
            sub_f = f_vec[b_idx]
            if needs_conc and active_conc is not None:
                bio = ~active_neg[b_idx]  # the negative controls do not enter the frequency test
                pf, slp, rho = _frequency_pvalue(sub_f[bio], active_conc[b_idx][bio])
                batch_p_freq.append(1.0 - pf if not_contaminant else pf)
                if slp is not None:
                    slopes.append(slp)
                if rho is not None:
                    rhos.append(rho)
            if needs_neg:
                pp, tname = _prevalence_pvalue(sub_f, active_neg[b_idx], prev_test)
                prev_tests_used[tname] = prev_tests_used.get(tname, 0) + 1
                batch_p_prev.append(1.0 - pp if not_contaminant else pp)

        p_freq = _combine_batch_pvals(batch_p_freq, batch_combine) if needs_conc else float("nan")
        p_prev = _combine_batch_pvals(batch_p_prev, batch_combine) if needs_neg else float("nan")

        pf_valid = math.isfinite(p_freq)
        pp_valid = math.isfinite(p_prev)

        if resolved_method == "frequency":
            p_score = p_freq
            called_hit = pf_valid and (p_freq < eff_thresh_freq)
        elif resolved_method == "prevalence":
            p_score = p_prev
            called_hit = pp_valid and (p_prev < eff_thresh_prev)
        elif resolved_method == "combined":
            p_score = _fisher_combine([p_freq, p_prev])
            called_hit = math.isfinite(p_score) and (p_score < eff_threshold)
        elif resolved_method == "minimum":
            p_score = min(p_freq, p_prev) if pf_valid and pp_valid else float("nan")
            called_hit = math.isfinite(p_score) and (p_score < eff_threshold)
        elif resolved_method == "either":
            cands = [p for p in (p_freq, p_prev) if math.isfinite(p)]
            p_score = min(cands) if cands else float("nan")
            called_hit = (pf_valid and (p_freq < eff_thresh_freq)) or (
                pp_valid and (p_prev < eff_thresh_prev)
            )
        else:  # both
            p_score = max(p_freq, p_prev) if (pf_valid and pp_valid) else float("nan")
            called_hit = (pf_valid and (p_freq < eff_thresh_freq)) and (
                pp_valid and (p_prev < eff_thresh_prev)
            )

        if not math.isfinite(p_score):
            na_score_count += 1

        if not_contaminant:
            is_not_contam = bool(called_hit)
            is_contam = not is_not_contam
        else:
            is_contam = bool(called_hit)
            is_not_contam = not is_contam

        if is_contam:
            flagged_ids.append(fid)
        else:
            retained_ids.append(fid)

        detail_rows.append(
            {
                "feature_id": fid,
                "prevalence_total": present_all,
                "prevalence_pos": None if prev_pos is None else round(prev_pos, 6),
                "prevalence_neg": None if prev_neg is None else round(prev_neg, 6),
                "mean_rel_abund_pos": None if mean_pos is None else round(mean_pos, 8),
                "mean_rel_abund_neg": None if mean_neg is None else round(mean_neg, 8),
                "blank_abund_ratio": (
                    "inf"
                    if blank_ratio is not None and math.isinf(blank_ratio)
                    else blank_ratio
                ),
                "freq_slope_loglog": round(float(np.median(slopes)), 6) if slopes else None,
                "freq_spearman_r": round(float(np.median(rhos)), 6) if rhos else None,
                "p_freq": round_p(p_freq, 8) if pf_valid else None,
                "p_prev": round_p(p_prev, 8) if pp_valid else None,
                "p_score": round_p(p_score, 8) if math.isfinite(p_score) else None,
                "contaminant": is_contam,
                "not_contaminant": is_not_contam,
            }
        )

    # Blank-profile overlap metrics
    blank_profile: dict[str, Any] = {
        "n_controls_total": int(np.sum(neg_all)),
        "n_controls_nonzero": n_neg_tot,
        "n_biological_nonzero": n_pos_tot,
        "total_control_reads": 0.0,
        "features_in_controls": 0,
        "features_shared_controls_and_biological": 0,
        "control_only_features": 0,
        "biological_reads_in_control_features": 0.0,
        "biological_reads_in_control_features_pct": 0.0,
        "top_control_features": [],
    }
    if n_neg_tot > 0:
        ctrl_counts = raw_mat[:, active_neg]
        bio_counts = raw_mat[:, pos_mask]
        in_ctrl = ctrl_counts.sum(axis=1) > 0.0
        in_bio = bio_counts.sum(axis=1) > 0.0
        shared_f = in_ctrl & in_bio
        bio_total_reads = float(bio_counts.sum())
        bio_reads_in_ctrl = float(bio_counts[in_ctrl, :].sum())
        blank_profile["total_control_reads"] = round(float(ctrl_counts.sum()), 4)
        blank_profile["features_in_controls"] = int(np.sum(in_ctrl))
        blank_profile["features_shared_controls_and_biological"] = int(np.sum(shared_f))
        blank_profile["control_only_features"] = int(np.sum(in_ctrl & (~in_bio)))
        blank_profile["biological_reads_in_control_features"] = round(bio_reads_in_ctrl, 4)
        blank_profile["biological_reads_in_control_features_pct"] = (
            round(100.0 * bio_reads_in_ctrl / bio_total_reads, 4) if bio_total_reads > 0.0 else 0.0
        )
        ctrl_means = freq_mat[:, active_neg].mean(axis=1)
        ctrl_prev = (raw_mat[:, active_neg] > 0.0).mean(axis=1)
        ranked_idx = [i for i in np.argsort(-ctrl_means) if in_ctrl[i]][:15]
        flagged_set = set(flagged_ids)
        blank_profile["top_control_features"] = [
            {
                "feature_id": features[i],
                "control_prevalence": round(float(ctrl_prev[i]), 4),
                "control_mean_rel_abund": round(float(ctrl_means[i]), 6),
                "control_total_reads": round(float(ctrl_counts[i, :].sum()), 4),
                "biological_prevalence": round(float((raw_mat[i, pos_mask] > 0.0).mean()), 4) if n_pos_tot > 0 else 0.0,
                "contaminant": features[i] in flagged_set,
            }
            for i in ranked_idx
        ]

    # Cleaned table & per-sample impact
    flagged_set = set(flagged_ids)
    keep_feature_mask = [f not in flagged_set for f in counts_df.index]
    cleaned_cols = (
        [s for s, is_neg in zip(shared_samples, neg_all) if not is_neg]
        if drop_controls
        else list(shared_samples)
    )
    cleaned_df = aligned_counts.loc[keep_feature_mask, cleaned_cols].copy()

    impact_rows: list[dict[str, Any]] = []
    bio_removed_pcts: list[float] = []
    ctrl_removed_pcts: list[float] = []
    batch_lookup = dict(zip(active_samples, batch_labels))
    for s_idx, sid in enumerate(shared_samples):
        is_ctrl = bool(neg_all[s_idx])
        col_before = aligned_counts[sid].to_numpy(dtype=float)
        col_after = aligned_counts.loc[keep_feature_mask, sid].to_numpy(dtype=float)
        r_before = float(col_before.sum())
        r_after = float(col_after.sum())
        r_removed = max(0.0, r_before - r_after)
        pct_removed = round(100.0 * r_removed / r_before, 4) if r_before > 0.0 else 0.0
        f_before = int(np.sum(col_before > 0.0))
        f_after = int(np.sum(col_after > 0.0))
        if r_before > 0.0:
            if is_ctrl:
                ctrl_removed_pcts.append(pct_removed)
            else:
                bio_removed_pcts.append(pct_removed)
        impact_rows.append(
            {
                "sample_id": sid,
                "is_control": is_ctrl,
                "batch": batch_lookup.get(sid, "__ZERO_TOTAL__"),
                "reads_before": round(r_before, 4),
                "reads_removed": round(r_removed, 4),
                "reads_after": round(r_after, 4),
                "reads_removed_pct": pct_removed,
                "features_before": f_before,
                "features_removed": f_before - f_after,
                "features_after": f_after,
            }
        )

    # Write outputs atomically
    out_dir = ws.metrics_dir / "decontam_py"
    out_dir.mkdir(parents=True, exist_ok=True)
    details_path = out_dir / f"{prefix}_details.tsv"
    cleaned_path = out_dir / f"{prefix}_cleaned.tsv"
    impact_path = out_dir / f"{prefix}_sample_impact.tsv"

    det_df = pd.DataFrame(detail_rows)
    imp_df = pd.DataFrame(impact_rows)
    details_sha = write_text_atomic(details_path, det_df.to_csv(sep="\t", index=False))
    cleaned_sha = write_text_atomic(cleaned_path, cleaned_df.to_csv(sep="\t", index=True))
    impact_sha = write_text_atomic(impact_path, imp_df.to_csv(sep="\t", index=False))

    # Compact flagged list sorted by p_score ascending
    flagged_rows = sorted(
        [r for r in detail_rows if r["contaminant"]],
        key=lambda r: (float("inf") if r["p_score"] is None else float(r["p_score"]), r["feature_id"]),
    )

    payload: dict[str, Any] = {
        "generated_at": utc_iso(),
        "prefix": prefix,
        "engine": "pure_python_scipy",
        "method_requested": method,
        "method": resolved_method,
        "mode": "is_not_contaminant" if not_contaminant else "is_contaminant",
        "threshold": eff_threshold,
        "threshold_freq": eff_thresh_freq,
        "threshold_prev": eff_thresh_prev,
        "normalize": bool(normalize),
        "prev_test": prev_test,
        "prev_tests_used": dict(sorted(prev_tests_used.items())),
        "batch_col": batch_col,
        "batch_combine": batch_combine if batch_col is not None else None,
        "drop_controls": bool(drop_controls),
        "table": {"path": str(table_path), "sha256": sha256_file(table_path), "qza_uuid": qza_uuid},
        "metadata": {"path": str(metadata_path), "sha256": sha256_file(metadata_path), "sample_col": resolved_sample_col},
        "neg_col": neg_col,
        "conc_col": conc_col,
        "samples_in_table": len(table_samples),
        "samples_aligned": len(shared_samples),
        "samples_active_nonzero": len(active_samples),
        "unmatched_table_samples": unmatched_table,
        "unmatched_metadata_samples": unmatched_meta,
        "zero_total_samples": zero_samples,
        "zero_total_controls": zero_controls,
        "batches": batch_summary,
        "small_batches_le_4": small_batches,
        "features_total": n_features,
        "features_flagged_contaminant": len(flagged_ids),
        "features_retained": len(retained_ids),
        "flagged_pct": round(100.0 * len(flagged_ids) / n_features, 4) if n_features else 0.0,
        "ubiquitous_features_count": ubiquitous_count,
        "na_score_features_count": na_score_count,
        "biological_reads_removed_pct_median": round(float(np.median(bio_removed_pcts)), 4) if bio_removed_pcts else None,
        "biological_reads_removed_pct_max": round(float(np.max(bio_removed_pcts)), 4) if bio_removed_pcts else None,
        "control_reads_removed_pct_median": round(float(np.median(ctrl_removed_pcts)), 4) if ctrl_removed_pcts else None,
        "blank_profile": blank_profile,
        "flagged_features": flagged_rows[:100],
        "sample_impact": impact_rows,
        "artifacts": {
            "details_tsv": {"path": str(details_path), "sha256": details_sha},
            "cleaned_table_tsv": {"path": str(cleaned_path), "sha256": cleaned_sha},
            "sample_impact_tsv": {"path": str(impact_path), "sha256": impact_sha},
        },
    }

    metrics_path = ws.metrics_dir / f"{prefix}.json"
    metrics_sha = write_json_atomic(metrics_path, payload)

    ws.ledger.append(
        "decontam_py_recorded",
        {
            "prefix": prefix,
            "method": resolved_method,
            "mode": payload["mode"],
            "threshold": eff_threshold,
            "batch_col": batch_col,
            "batch_combine": payload["batch_combine"],
            "samples_active_nonzero": len(active_samples),
            "n_controls_nonzero": n_neg_tot,
            "features_total": n_features,
            "features_flagged_contaminant": len(flagged_ids),
            "features_retained": len(retained_ids),
            "table": payload["table"],
            "metadata": payload["metadata"],
            "artifacts": payload["artifacts"],
            "metrics": {"path": str(metrics_path), "sha256": metrics_sha},
        },
    )

    return {
        "metrics_path": str(metrics_path),
        "metrics_sha256": metrics_sha,
        **payload,
    }
