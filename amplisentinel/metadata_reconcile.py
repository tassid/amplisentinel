"""Workspace metadata vs ENA inventory reconciler (`amplisentinel metadata-reconcile`).

Cross-checks a local workspace metadata TSV against `.amplisentinel/inventory/ena_cache.json`
(or an explicit `--ena-table` TSV) without modifying the metadata or raw files. Reports:
- accessions present only in metadata vs only in ENA inventory,
- field-by-field discrepancies (`library_layout`, `instrument_model`, `instrument_platform`,
  `study_accession`, `scientific_name`),
- multi-marker or multi-region mixtures within the same BioProject/study.

Data only: reports exact discrepancies with source paths and SHA-256 digests; never edits
source spreadsheets or proposes overrides.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .common import (
    column_separator,
    read_labeled_tsv,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .mixs_checks import one_line
from .workspace import Workspace

_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "library_layout": ("library_layout", "layout"),
    "instrument_model": ("instrument_model", "instrument", "sequencer"),
    "instrument_platform": ("instrument_platform", "platform"),
    "study_accession": ("study_accession", "bioproject", "project_accession"),
    "scientific_name": ("scientific_name", "organism"),
}


class MetadataReconcileRefused(Exception):
    pass


def _norm(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val).strip()
    if s.lower() in {"na", "n/a", "nan", "none", "null"}:
        return ""
    return s


def _load_ena_records(ws: Workspace, ena_table_path: Path | None) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    if ena_table_path is not None:
        if not ena_table_path.is_file():
            raise MetadataReconcileRefused(f"tabela ENA não encontrada: {ena_table_path}")
        sep = column_separator(ena_table_path)
        df = read_labeled_tsv(ena_table_path, MetadataReconcileRefused, sep=sep, dtype=str)
        if df.empty:
            raise MetadataReconcileRefused(f"tabela ENA vazia: {ena_table_path}")
        cols_lower = {c.lower().strip(): c for c in df.columns}
        acc_col = next(
            (cols_lower[k] for k in ("run_accession", "accession", "run", "sample-id") if k in cols_lower),
            df.columns[0],
        )
        records: dict[str, dict[str, str]] = {}
        for _, row in df.iterrows():
            acc = _norm(row[acc_col])
            if not acc:
                continue
            records[acc] = {c.lower().strip(): _norm(row[c]) for c in df.columns}
        return records, {"path": str(ena_table_path), "sha256": sha256_file(ena_table_path)}

    cache_path = ws.inventory_dir / "ena_cache.json"
    if not cache_path.is_file():
        raise MetadataReconcileRefused(
            f"cache ENA não encontrado em {cache_path}; execute `amplisentinel inventory` ou passe --ena-table"
        )
    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise MetadataReconcileRefused(f"cache ENA vazio ou inválido: {cache_path}")
    records = {
        str(acc).strip(): {str(k).lower().strip(): _norm(v) for k, v in rec.items()}
        for acc, rec in raw.items()
        if isinstance(rec, dict)
    }
    return records, {"path": str(cache_path), "sha256": sha256_file(cache_path)}


def run_metadata_reconcile(
    ws: Workspace,
    *,
    metadata_path: Path,
    ena_table_path: Path | None = None,
    key_col: str | None = None,
    marker_col: str | None = None,
    study_col: str | None = None,
) -> dict[str, Any]:
    """Reconcile workspace metadata against ENA inventory, write atomic outputs + ledger."""
    if not metadata_path.is_file():
        raise MetadataReconcileRefused(f"arquivo de metadados não encontrado: {metadata_path}")

    sep = column_separator(metadata_path)
    meta_df = read_labeled_tsv(metadata_path, MetadataReconcileRefused, sep=sep, dtype=str, keep_default_na=True)
    if meta_df.empty:
        raise MetadataReconcileRefused(f"metadados vazios: {metadata_path}")
    first_col = meta_df.columns[0]
    meta_df = meta_df.loc[~meta_df[first_col].astype(str).str.strip().str.startswith("#q2:")].copy()
    if meta_df.empty:
        raise MetadataReconcileRefused("metadados sem linhas de amostras após #q2:")

    cols_lower = {c.lower().strip(): c for c in meta_df.columns}
    if key_col is not None:
        if key_col not in meta_df.columns:
            raise MetadataReconcileRefused(f"coluna chave ausente nos metadados: {key_col}")
        eff_key = key_col
    else:
        eff_key = next(
            (cols_lower[k] for k in ("run_accession", "accession", "sample-id", "sample_id") if k in cols_lower),
            first_col,
        )

    ena_records, ena_source = _load_ena_records(ws, ena_table_path)

    meta_by_acc: dict[str, dict[str, str]] = {}
    duplicate_meta_keys: list[str] = []
    for _, row in meta_df.iterrows():
        acc = _norm(row[eff_key])
        if not acc:
            continue
        if acc in meta_by_acc:
            duplicate_meta_keys.append(acc)
            continue
        meta_by_acc[acc] = {c.lower().strip(): _norm(row[c]) for c in meta_df.columns}

    meta_keys = set(meta_by_acc)
    ena_keys = set(ena_records)
    common_keys = sorted(meta_keys & ena_keys)
    only_in_meta = sorted(meta_keys - ena_keys)
    only_in_ena = sorted(ena_keys - meta_keys)

    discrepancies: list[dict[str, str]] = []
    counts_by_field: dict[str, int] = {}

    for acc in common_keys:
        m_row = meta_by_acc[acc]
        e_row = ena_records[acc]
        for canon_field, aliases in _FIELD_ALIASES.items():
            m_val = next((m_row[a] for a in aliases if m_row.get(a)), "")
            e_val = next((e_row[a] for a in aliases if e_row.get(a)), "")
            if not m_val or not e_val:
                continue
            if m_val.lower() != e_val.lower():
                discrepancies.append(
                    {
                        "accession": acc,
                        "field": canon_field,
                        "metadata_value": m_val,
                        "ena_value": e_val,
                        "category": "field_mismatch",
                    }
                )
                counts_by_field[canon_field] = counts_by_field.get(canon_field, 0) + 1

    for wanted in (marker_col, study_col):
        if wanted and wanted.lower().strip() not in cols_lower:
            raise MetadataReconcileRefused(f"coluna ausente nos metadados: {wanted}")

    # Detect mixed markers/regions within the same study
    eff_marker = marker_col.lower().strip() if marker_col else next(
        (k for k in ("marker", "region", "target_gene", "amplicon_region") if k in cols_lower), None
    )
    eff_study = study_col.lower().strip() if study_col else next(
        (k for k in ("study_accession", "bioproject", "study", "project") if k in cols_lower), None
    )
    mixed_marker_studies: dict[str, list[str]] = {}
    if eff_marker and eff_study:
        by_study: dict[str, set[str]] = {}
        for acc, m_row in meta_by_acc.items():
            st = m_row.get(eff_study, "") or (ena_records.get(acc) or {}).get("study_accession", "")
            mk = m_row.get(eff_marker, "")
            if st and mk:
                by_study.setdefault(st, set()).add(mk)
        for st, mks in sorted(by_study.items()):
            if len(mks) > 1:
                mixed_marker_studies[st] = sorted(mks)
                discrepancies.append(
                    {
                        "accession": st,
                        "field": eff_marker,
                        "metadata_value": ",".join(sorted(mks)),
                        "ena_value": "",
                        "category": "mixed_marker_in_study",
                    }
                )
                counts_by_field["mixed_marker_in_study"] = counts_by_field.get("mixed_marker_in_study", 0) + 1

    tsv_cols = ["accession", "field", "metadata_value", "ena_value", "category"]
    tsv_lines = ["\t".join(tsv_cols)]
    for d in discrepancies:
        tsv_lines.append("\t".join(one_line(d[c]) for c in tsv_cols))
    tsv_path = ws.metrics_dir / "metadata_reconcile.tsv"
    tsv_sha = write_text_atomic(tsv_path, "\n".join(tsv_lines) + "\n")

    sources = {
        "metadata": {"path": str(metadata_path), "sha256": sha256_file(metadata_path)},
        "ena_inventory": ena_source,
    }
    out_path = ws.metrics_dir / "metadata_reconcile.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "key_col": eff_key,
        "metadata_rows_unique": len(meta_keys),
        "ena_records_total": len(ena_keys),
        "matched_accessions_count": len(common_keys),
        "only_in_metadata_count": len(only_in_meta),
        "only_in_metadata": only_in_meta[:100],
        "only_in_ena_count": len(only_in_ena),
        "only_in_ena": only_in_ena[:100],
        "duplicate_metadata_keys": sorted(set(duplicate_meta_keys)),
        "discrepancies_count": len(discrepancies),
        "discrepancies_by_field": dict(sorted(counts_by_field.items())),
        "mixed_marker_studies": mixed_marker_studies,
        "discrepancies": discrepancies[:200],
        "sources": sources,
        "discrepancies_table": {"path": str(tsv_path), "sha256": tsv_sha},
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "metadata_reconciled",
        {
            "run": "metadata_reconcile",
            "key_col": eff_key,
            "matched_accessions_count": len(common_keys),
            "only_in_metadata_count": len(only_in_meta),
            "only_in_ena_count": len(only_in_ena),
            "discrepancies_count": len(discrepancies),
            "mixed_marker_studies_count": len(mixed_marker_studies),
            "sources": sources,
            "discrepancies_table": payload["discrepancies_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}
