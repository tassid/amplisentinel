"""Compositional Centered Log-Ratio (CLR) transformation and prevalence filter.

`amplisentinel clr` filters a taxa-by-sample count table using researcher-
declared thresholds (`--min-prevalence` with `>=`, optional `--min-total-reads`)
and computes the CLR transformation per sample using either:
- `pseudocount`: `ln(X + pseudocount)` centered per sample (refuses relative
  abundance tables unless `--allow-proportions` is explicitly passed).
- `multi_replace`: multiplicative replacement (`skbio.stats.composition.multi_replace`)
  followed by `skbio.stats.composition.clr`.

Writes both the filtered count table and the CLR matrix atomically with SHA-256
so downstream differential abundance, Aitchison PERMANOVA, and ML reuse the
exact same filtered feature set. Numbers only, no opinions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .choices import COMPOSITIONAL_ZERO_METHODS as ZERO_METHODS
from .common import (
    check_header_labels,
    read_labeled_tsv,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .workspace import Workspace


class CompositionalRefused(Exception):
    """Compositional transformation could not start."""


def load_feature_table(
    table_path: Path,
    *,
    samples_as_rows: bool = False,
    allow_negative: bool = False,
) -> pd.DataFrame:
    """Load a TSV feature table as (taxa x samples) float DataFrame.

    `allow_negative` is for a table that already went through the CLR, where negative values are normal.
    """
    if not table_path.exists():
        raise CompositionalRefused(f"tabela de abundância não encontrada: {table_path}")
    df = read_labeled_tsv(table_path, CompositionalRefused, index=True)
    if df.empty or df.shape[1] == 0:
        raise CompositionalRefused("tabela de abundância vazia")
    # pandas silently renames repeated ("S1" -> "S1.1") and empty ("" -> "Unnamed: N")
    # header labels, so check the raw header line.
    check_header_labels(table_path, CompositionalRefused)
    if df.index.isna().any() or (df.index.astype(str).str.strip() == "").any():
        raise CompositionalRefused("tabela contém rótulos de linha vazios")
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    dup_index = sorted(set(df.index[df.index.duplicated()].tolist()))
    if dup_index:
        raise CompositionalRefused(f"tabela contém rótulos de linha repetidos: {', '.join(dup_index[:10])}")
    if samples_as_rows:
        df = df.T
    try:
        numeric = df.apply(pd.to_numeric, errors="raise").astype(float)
    except (ValueError, TypeError) as exc:
        raise CompositionalRefused(f"tabela contém valores não numéricos: {exc}") from None
    if numeric.isna().any().any():
        raise CompositionalRefused("tabela contém valores NaN; limpe ou substitua antes do CLR")
    if not np.isfinite(numeric.to_numpy()).all():
        raise CompositionalRefused("tabela contém valores infinitos")
    if not allow_negative and (numeric.to_numpy() < 0).any():
        raise CompositionalRefused("tabela contém valores negativos")
    return numeric


def _looks_like_proportions(mat: np.ndarray) -> bool:
    col_sums = mat.sum(axis=0)
    nonzero_sums = col_sums[col_sums > 0]
    if nonzero_sums.size == 0:
        return False
    has_fractional = bool(np.any(np.abs(mat - np.round(mat)) > 1e-6))
    return has_fractional and bool(np.all(nonzero_sums <= 1.05))


def compute_clr(
    df: pd.DataFrame,
    *,
    min_prevalence: float,
    pseudocount: float = 0.5,
    zero_method: str = "pseudocount",
    min_total_reads: float = 0.0,
    allow_proportions: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Filter taxa by prevalence (`>=`) and compute per-sample CLR."""
    if not (0.0 <= min_prevalence <= 1.0):
        raise CompositionalRefused("min_prevalence precisa estar entre 0.0 e 1.0")
    if zero_method not in ZERO_METHODS:
        raise CompositionalRefused(f"zero_method inválido: {zero_method}; aceitos: {', '.join(ZERO_METHODS)}")
    if zero_method == "pseudocount" and not (0.0 < pseudocount < float("inf")):
        raise CompositionalRefused("pseudocount precisa ser > 0")
    if min_total_reads < 0.0:
        raise CompositionalRefused("min_total_reads precisa ser >= 0")

    mat = df.to_numpy(dtype=float)
    if zero_method == "pseudocount" and _looks_like_proportions(mat) and not allow_proportions:
        raise CompositionalRefused(
            "tabela aparenta estar em abundância relativa (somas <= 1); "
            "pseudo-contagem exige contagens (ou informe --zero-method multi_replace / --allow-proportions)"
        )

    n_taxa_before, n_samples = df.shape
    if n_samples < 1:
        raise CompositionalRefused("tabela precisa de pelo menos 1 amostra")

    col_sums_before = mat.sum(axis=0)
    zero_frac_before = float(np.mean(mat == 0))

    prevalence = np.mean(mat > 0, axis=1)
    row_totals = mat.sum(axis=1)
    keep_mask = (prevalence >= min_prevalence) & (row_totals >= min_total_reads)
    kept_count = int(np.sum(keep_mask))
    if kept_count < 2:
        raise CompositionalRefused(
            f"apenas {kept_count} táxons passaram nos filtros (mínimo 2 para CLR)"
        )

    filtered = df.loc[keep_mask].copy()
    fmat = filtered.to_numpy(dtype=float)
    col_sums_after = fmat.sum(axis=0)
    zero_frac_after = float(np.mean(fmat == 0))

    retained_pct = np.where(
        col_sums_before > 0,
        100.0 * col_sums_after / np.where(col_sums_before > 0, col_sums_before, 1.0),
        0.0,
    )

    if zero_method == "pseudocount":
        log_m = np.log(fmat + pseudocount)
        clr_mat = log_m - log_m.mean(axis=0, keepdims=True)
    else:
        from skbio.stats.composition import clr as skbio_clr
        from skbio.stats.composition import multi_replace

        if np.any(col_sums_after <= 0):
            raise CompositionalRefused("amostra com soma zero após filtro impede multi_replace")
        # skbio expects rows = samples, cols = features
        replaced = multi_replace(fmat.T)
        clr_mat = skbio_clr(replaced).T

    clr_df = pd.DataFrame(clr_mat, index=filtered.index, columns=filtered.columns)
    max_abs_mean = float(np.max(np.abs(clr_mat.mean(axis=0))))

    stats = {
        "samples_count": int(n_samples),
        "taxa_before": int(n_taxa_before),
        "taxa_after": int(kept_count),
        "taxa_dropped": int(n_taxa_before - kept_count),
        "taxa_retained_pct": round(100.0 * kept_count / n_taxa_before, 4),
        "min_prevalence": float(min_prevalence),
        "prevalence_operator": ">=",
        "min_total_reads": float(min_total_reads),
        "zero_method": zero_method,
        "pseudocount": float(pseudocount) if zero_method == "pseudocount" else None,
        "zero_fraction_before": round(zero_frac_before, 6),
        "zero_fraction_after": round(zero_frac_after, 6),
        "read_mass_retained_pct_min": round(float(np.min(retained_pct)), 4),
        "read_mass_retained_pct_median": round(float(np.median(retained_pct)), 4),
        "read_mass_retained_pct_max": round(float(np.max(retained_pct)), 4),
        "max_abs_sample_clr_mean": round(max_abs_mean, 12),
    }
    return filtered, clr_df, stats


def run_clr(
    ws: Workspace,
    *,
    table_path: Path,
    min_prevalence: float,
    pseudocount: float = 0.5,
    zero_method: str = "pseudocount",
    min_total_reads: float = 0.0,
    samples_as_rows: bool = False,
    allow_proportions: bool = False,
    prefix: str = "clr",
) -> dict[str, Any]:
    """Run prevalence filtering + CLR transform, save reusable TSVs, and log to ledger."""
    prefix = safe_prefix(prefix, CompositionalRefused)
    df = load_feature_table(table_path, samples_as_rows=samples_as_rows)
    filtered, clr_df, stats = compute_clr(
        df,
        min_prevalence=min_prevalence,
        pseudocount=pseudocount,
        zero_method=zero_method,
        min_total_reads=min_total_reads,
        allow_proportions=allow_proportions,
    )

    filt_path = ws.metrics_dir / f"{prefix}_filtered_counts.tsv"
    clr_path = ws.metrics_dir / f"{prefix}_matrix.tsv"
    filt_sha = write_text_atomic(filt_path, filtered.to_csv(sep="\t", index_label="feature_id"))
    clr_sha = write_text_atomic(clr_path, clr_df.round(8).to_csv(sep="\t", index_label="feature_id"))

    source = {"path": str(table_path), "sha256": sha256_file(table_path)}
    out_path = ws.metrics_dir / f"{prefix}.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "prefix": prefix,
        "source": source,
        "filtered_counts": {"path": str(filt_path), "sha256": filt_sha},
        "clr_matrix": {"path": str(clr_path), "sha256": clr_sha},
        **stats,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "clr_transformed",
        {
            "run": prefix,
            "source": source,
            "filtered_counts": payload["filtered_counts"],
            "clr_matrix": payload["clr_matrix"],
            **stats,
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        "filtered_counts": payload["filtered_counts"],
        "clr_matrix": payload["clr_matrix"],
        **stats,
    }
