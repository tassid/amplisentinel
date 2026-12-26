"""Differential prevalence (`amplisentinel diff-prevalence`): in which group is a taxon found more often.

`diff-abund`, `aldex` and `maaslin` compare how much there is of each taxon. This command compares whether
the taxon was found or not, as chapter 16 of the book Orchestrating Microbiome Analysis with Bioconductor:

- A taxon is present in a sample when its count is above `--detection`.
- One logistic regression per taxon, with every column of `--fixed-effects` in the same model.
- A sample with more reads finds more taxa, so the reads of each sample enter the model
  (`--depth-covariate reads`, as in the book; `log` for the natural log; `none` leaves them out). They are
  the column totals of the table, before the prevalence filter. Their own coefficient is not reported.
- Firth's version of the regression (`firth.py`), which the book points to: the estimate is finite also when
  a taxon is in every sample of a group or in none. The p-value is from the penalized likelihood ratio test
  and the interval from the profile likelihood, as the R package logistf.
- `q_value` is Benjamini-Hochberg inside each metadata column, as in the book. `maaslin` does it over all.

A taxon present in all samples has nothing to compare and is left out, with the count recorded. The model
takes the samples as independent. Numbers only, no opinions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .aldex import _bh_adjust_array
from .between import _is_missing_series
from .choices import DIFF_PREVALENCE_DEPTH_COVARIATES as DEPTH_COVARIATES
from .common import (
    read_metadata,
    refuse_duplicate_ids,
    require_finite,
    round_p,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .compositional import CompositionalRefused, load_feature_table
from .firth import CI_LEVEL, fit_firth
from .maaslin import MaaslinRefused, _build_design_matrix, _direction, _parse_references
from .workspace import Workspace


class DiffPrevalenceRefused(Exception):
    """Differential prevalence could not start."""


def _reads_column(totals: np.ndarray, whole: bool, mode: str) -> np.ndarray | None:
    if mode == "none":
        return None
    if not whole:
        raise DiffPrevalenceRefused(
            "a tabela tem valores com decimais, então o total de cada amostra não é um número de leituras; "
            "use a tabela de contagens ou --depth-covariate none"
        )
    if np.ptp(totals) == 0:
        raise DiffPrevalenceRefused(
            f"todas as amostras têm o mesmo total ({totals[0]:.0f} leituras), então ele não entra no modelo; "
            "use --depth-covariate none"
        )
    return np.log(totals) if mode == "log" else totals


def run_diff_prevalence(
    ws: Workspace,
    *,
    table_path: Path,
    metadata_path: Path,
    fixed_effects: list[str],
    depth_covariate: str = "reads",
    detection: float = 0.0,
    min_prevalence: float = 0.1,
    alpha: float = 0.05,
    references: list[str] | None = None,
    numeric_effects: list[str] | None = None,
    samples_as_rows: bool = False,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Fit one Firth logistic regression per taxon, write TSV + JSON and record to the ledger."""
    prefix = safe_prefix(prefix, DiffPrevalenceRefused) or "diff_prevalence"
    require_finite(DiffPrevalenceRefused, detection=detection, min_prevalence=min_prevalence, alpha=alpha)
    if depth_covariate not in DEPTH_COVARIATES:
        raise DiffPrevalenceRefused(
            f"depth_covariate inválido: {depth_covariate}; aceitos: {', '.join(DEPTH_COVARIATES)}")
    if detection < 0.0:
        raise DiffPrevalenceRefused("detection precisa ser >= 0")
    if not (0.0 <= min_prevalence <= 1.0):
        raise DiffPrevalenceRefused("min_prevalence precisa estar entre 0.0 e 1.0")
    if not (0.0 < alpha < 1.0):
        raise DiffPrevalenceRefused("alpha precisa estar entre 0 e 1")
    if not metadata_path.is_file():
        raise DiffPrevalenceRefused(f"arquivo de metadados não encontrado: {metadata_path}")
    effects = list(dict.fromkeys(c.strip() for c in fixed_effects if c.strip()))
    if not effects:
        raise DiffPrevalenceRefused("informe pelo menos um efeito fixo em --fixed-effects")

    try:
        ref_map = _parse_references(references)
        counts = load_feature_table(table_path, samples_as_rows=samples_as_rows)
    except (CompositionalRefused, MaaslinRefused) as exc:
        raise DiffPrevalenceRefused(str(exc)) from None
    unknown = [c for c in ref_map if c not in effects]
    if unknown:
        raise DiffPrevalenceRefused(f"colunas de --references ausentes em --fixed-effects: {', '.join(unknown)}")

    meta = read_metadata(metadata_path, DiffPrevalenceRefused)
    if meta.empty:
        raise DiffPrevalenceRefused("metadados vazios")
    id_col = next((c for c in ("sample", "ID", "sample_id", "sample-id") if c in meta.columns), meta.columns[0])
    meta[id_col] = meta[id_col].astype(str)
    refuse_duplicate_ids(meta[id_col], DiffPrevalenceRefused)
    meta = meta.set_index(id_col)
    for col in effects:
        if col not in meta.columns:
            raise DiffPrevalenceRefused(f"coluna '{col}' ausente em {metadata_path}")

    common = [s for s in counts.columns if s in meta.index]
    missing = np.zeros(len(common), dtype=bool)
    for col in effects:
        missing |= np.asarray(_is_missing_series(meta.loc[common, col]), dtype=bool)
    kept = [s for s, bad in zip(common, missing) if not bad]
    dropped = [s for s, bad in zip(common, missing) if bad]
    if len(kept) < 4:
        raise DiffPrevalenceRefused("menos de 4 amostras com valor em todas as colunas de --fixed-effects")

    values = counts[kept].to_numpy(dtype=float)
    totals = values.sum(axis=0)
    empty = [s for s, t in zip(kept, totals) if t <= 0]
    if empty:
        raise DiffPrevalenceRefused(f"amostras sem nenhuma leitura: {', '.join(empty[:10])} ({len(empty)} amostras)")
    reads = _reads_column(totals, bool(np.all(values == np.round(values))), depth_covariate)

    present = values > detection
    n_present = present.sum(axis=1)
    enough = (n_present > 0) & (n_present >= min_prevalence * len(kept) - 1e-9)
    everywhere = enough & (n_present == len(kept))
    tested = enough & ~everywhere
    if not tested.any():
        raise DiffPrevalenceRefused(
            f"nenhum táxon para comparar: {int((~enough).sum())} abaixo da prevalência mínima ({min_prevalence}) "
            f"e {int(everywhere.sum())} presentes em todas as amostras")

    sub_meta = meta.loc[kept, effects]
    try:
        design, terms, effect_types = _build_design_matrix(
            sub_meta, effects, declared_numeric=set(numeric_effects or []), references=ref_map, standardize=False)
    except MaaslinRefused as exc:
        raise DiffPrevalenceRefused(str(exc)) from None
    if reads is not None:
        design = np.column_stack([design, reads])
        if np.linalg.matrix_rank(design / np.abs(design).max(axis=0)) < design.shape[1]:
            raise DiffPrevalenceRefused(
                "o total de leituras é combinação exata das colunas de --fixed-effects; use --depth-covariate none")
        if len(kept) - design.shape[1] < 1:
            raise DiffPrevalenceRefused(
                f"graus de liberdade residuais insuficientes (amostras={len(kept)}, parâmetros={design.shape[1]})")

    y = present[tested]
    fit = fit_firth(design, y, [int(t["col_idx"]) for t in terms])

    names = counts.index[tested]
    parts: list[pd.DataFrame] = []
    for col, term in enumerate(terms):
        part = pd.DataFrame({
            "feature_id": names, "metadata": term["metadata"], "value": term["value"],
            "reference_level": term["reference_level"], "converged": fit["converged"],
            "n_samples": len(kept), "n_present": n_present[tested],
        })
        groups: dict[str, Any] = dict.fromkeys(
            ("present_in_value", "n_value", "present_in_reference", "n_reference", "all_or_none"), "")
        if term["effect_type"] == "categorical":
            level = sub_meta[term["metadata"]].astype(str).str.strip().to_numpy()
            here, there = level == term["value"], level == term["reference_level"]
            in_value, in_ref = y[:, here].sum(axis=1), y[:, there].sum(axis=1)
            groups = {
                "present_in_value": in_value, "n_value": int(here.sum()),
                "present_in_reference": in_ref, "n_reference": int(there.sum()),
                "all_or_none": np.isin(in_value, (0, here.sum())) | np.isin(in_ref, (0, there.sum())),
            }
        coef = fit["coef"][:, col]
        parts.append(part.assign(
            **groups, effect_size=coef, se=fit["se"][:, col], ci95_low=fit["low"][:, col],
            ci95_high=fit["high"][:, col], odds_ratio=np.exp(np.clip(coef, -700, 700)), statistic=fit["chi2"][:, col],
            p_value=fit["p"][:, col], direction=[_direction(c) if np.isfinite(c) else "" for c in coef]))
    table = pd.concat(parts, ignore_index=True)
    table["q_value"] = np.nan
    for _, rows in table[table["p_value"].notna()].groupby("metadata", sort=False):
        table.loc[rows.index, "q_value"] = _bh_adjust_array(rows["p_value"].to_numpy(dtype=float))
    table["below_alpha"] = table["q_value"] <= alpha
    table = table.sort_values(["q_value", "p_value", "feature_id", "metadata", "value"], kind="stable")
    for col in ("effect_size", "se", "ci95_low", "ci95_high", "statistic"):
        table[col] = round_p(table[col].to_numpy(dtype=float))
    table["odds_ratio"] = table["odds_ratio"].map(lambda v: "" if pd.isna(v) else f"{v:.6g}")
    for col in ("p_value", "q_value"):
        table[col] = round_p(table[col].to_numpy(dtype=float), 8)
    last = ["p_value", "q_value", "below_alpha", "direction"]
    table = table[[c for c in table.columns if c not in last] + last]

    tsv_path = ws.metrics_dir / f"{prefix}.tsv"
    tsv_sha = write_text_atomic(tsv_path, table.to_csv(sep="\t", index=False))
    by_term = {
        (m if m == v else f"{m}[{v}]"): int(rows["below_alpha"].sum())
        for (m, v), rows in table.groupby(["metadata", "value"], sort=True)
    }
    sources = {
        "table": {"path": str(table_path), "sha256": sha256_file(table_path)},
        "metadata": {"path": str(metadata_path), "sha256": sha256_file(metadata_path)},
    }
    settings = {
        "method": "firth_logistic", "fixed_effects": effects, "depth_covariate": depth_covariate,
        "detection": float(detection), "min_prevalence": float(min_prevalence), "alpha": float(alpha),
        "samples_used": len(kept), "taxa_before_filter": int(counts.shape[0]), "taxa_tested": int(tested.sum()),
        "taxa_present_in_all": int(everywhere.sum()), "associations_tested": int(table["p_value"].notna().sum()),
        "associations_below_alpha": int(table["below_alpha"].sum()),
        "models_non_converged": int((~fit["converged"]).sum()),
    }
    out_path = ws.metrics_dir / f"{prefix}.json"
    payload: dict[str, Any] = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "prefix": prefix,
        **settings,
        "fixed_effect_types": effect_types,
        "reference_levels": {t["metadata"]: t["reference_level"] for t in terms if t["reference_level"]},
        "p_adjust": "bh, inside each metadata column",
        "ci_level": CI_LEVEL,
        "dropped_missing_samples": dropped,
        "taxa_below_min_prevalence": int((~enough).sum()),
        "sample_total_min": float(totals.min()),
        "sample_total_max": float(totals.max()),
        "associations_below_alpha_by_term": by_term,
        "sources": sources,
        "results_table": {"path": str(tsv_path), "sha256": tsv_sha},
    }
    out_sha = write_json_atomic(out_path, payload)
    output = {"path": str(out_path), "sha256": out_sha}
    ws.ledger.append(
        "diff_prevalence_recorded",
        {"run": prefix, **settings, "sources": sources, "results_table": payload["results_table"], "output": output},
    )
    return {"output": output, **payload}
