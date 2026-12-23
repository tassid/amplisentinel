"""Taxonomic rank aggregation with tracked unclassified read mass (`amplisentinel collapse-taxa`).

Aggregates a feature abundance table (TSV, BIOM, or QIIME 2 `.qza`) to any
declared taxonomic rank (`domain`, `phylum`, `class`, `order`, `family`,
`genus`, `species`) using a QIIME 2, DADA2/nf-core/ampliseq, or `.qza` taxonomy
table, with optional nomenclature harmonization (`gtdb`, `ncbi`, `silva`, or
custom `--synonyms` TSV).

Tracks:
- Features matched vs missing from the taxonomy table.
- Global and per-sample unclassified feature counts and read mass (counts & %).
- Homonym collisions if `--label-mode leaf` merges distinct parent lineages.
- Exact read-mass conservation (`reads_before == reads_after + reads_dropped`).

Data only: reports exact counts, proportions, hashes, UUIDs, and file paths.
Never recommends taxonomic ranks, filtering choices, or interpretations.
"""

from __future__ import annotations

import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .bio_export import BioExportRefused, _load_counts_or_qza
from .choices import COLLAPSE_TAXA_LABEL_MODES as LABEL_MODES
from .choices import COLLAPSE_TAXA_UNCLASSIFIED_MODES as UNCLASSIFIED_MODES
from .common import (
    round_value,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .ml import MLRefused, extract_qza_uuid
from .taxonomy import (
    RANKS,
    SCHEMES,
    TaxonomyRefused,
    _build_synonym_lookup,
    _harmonize_name,
    _load_taxonomy_rows,
    ranks_without_column,
    require_rank,
)
from .workspace import Workspace

_RANK_SHORT_PREFIX = {
    "domain": "d__",
    "phylum": "p__",
    "class": "c__",
    "order": "o__",
    "family": "f__",
    "genus": "g__",
    "species": "s__",
}


class CollapseTaxaRefused(Exception):
    """Taxonomic collapse could not start."""


def _load_taxonomy_with_qza(taxonomy_path: Path) -> tuple[str, list[dict[str, Any]], str | None]:
    if not taxonomy_path.is_file():
        raise CollapseTaxaRefused(f"arquivo de taxonomia não encontrado: {taxonomy_path}")
    if taxonomy_path.suffix.lower() != ".qza":
        try:
            fmt, rows = _load_taxonomy_rows(taxonomy_path)
        except TaxonomyRefused as exc:
            raise CollapseTaxaRefused(str(exc)) from None
        return fmt, rows, None

    try:
        qza_uuid = extract_qza_uuid(taxonomy_path)
    except MLRefused as exc:
        raise CollapseTaxaRefused(str(exc)) from None

    try:
        with zipfile.ZipFile(taxonomy_path, "r") as zf:
            tsv_names = [n for n in zf.namelist() if n.endswith("/data/taxonomy.tsv")]
            if not tsv_names:
                raise CollapseTaxaRefused(f".qza de taxonomia não contém data/taxonomy.tsv: {taxonomy_path}")
            raw_bytes = zf.read(min(tsv_names))
    except zipfile.BadZipFile:
        raise CollapseTaxaRefused(f".qza de taxonomia corrompido: {taxonomy_path}") from None

    with tempfile.NamedTemporaryFile(mode="wb", suffix=".tsv", delete=True) as tmp:
        tmp.write(raw_bytes)
        tmp.flush()
        try:
            fmt, rows = _load_taxonomy_rows(Path(tmp.name))
        except TaxonomyRefused as exc:
            raise CollapseTaxaRefused(str(exc)) from None
    return f"qza_{fmt}", rows, qza_uuid


def _resolve_rank(rank: str) -> str:
    low = str(rank).strip().lower()
    if low == "kingdom":
        low = "domain"
    if low not in RANKS:
        raise CollapseTaxaRefused(
            f"rank inválido: {rank}; aceitos: {', '.join(RANKS)}"
        )
    return low


def run_collapse_taxa(
    ws: Workspace,
    table_path: Path,
    taxonomy_path: Path,
    *,
    rank: str = "genus",
    unclassified_mode: str = "ancestor",
    label_mode: str = "lineage",
    target_scheme: str = "none",
    synonyms_path: Path | None = None,
    samples_as_rows: bool = False,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Collapse a feature count table to a declared taxonomic rank."""
    prefix = safe_prefix(prefix, CollapseTaxaRefused)
    resolved_rank = _resolve_rank(rank)
    if unclassified_mode not in UNCLASSIFIED_MODES:
        raise CollapseTaxaRefused(
            f"unclassified_mode inválido: {unclassified_mode}; aceitos: {', '.join(UNCLASSIFIED_MODES)}"
        )
    if label_mode not in LABEL_MODES:
        raise CollapseTaxaRefused(
            f"label_mode inválido: {label_mode}; aceitos: {', '.join(LABEL_MODES)}"
        )
    if target_scheme not in SCHEMES:
        raise CollapseTaxaRefused(
            f"target_scheme inválido: {target_scheme}; aceitos: {', '.join(SCHEMES)}"
        )

    resolved_prefix = prefix or f"collapse_taxa_{resolved_rank}"

    try:
        counts_df, table_qza_uuid = _load_counts_or_qza(table_path, samples_as_rows=samples_as_rows)
    except BioExportRefused as exc:
        raise CollapseTaxaRefused(str(exc)) from None

    tax_fmt, tax_records, tax_qza_uuid = _load_taxonomy_with_qza(taxonomy_path)

    try:
        syn_lookup = _build_synonym_lookup(target_scheme, synonyms_path)
    except TaxonomyRefused as exc:
        raise CollapseTaxaRefused(str(exc)) from None

    try:
        require_rank(tax_records, resolved_rank)
    except TaxonomyRefused as exc:
        raise CollapseTaxaRefused(str(exc)) from None
    absent = ranks_without_column(tax_records)

    # Build harmonized taxonomy index by feature_id
    rank_idx = RANKS.index(resolved_rank)
    tax_by_fid: dict[str, dict[str, str | None]] = {}
    harmonization_changes = 0
    for rec in tax_records:
        fid = rec["feature_id"]
        orig = rec["ranks"]
        cleaned: dict[str, str | None] = {}
        for r in RANKS:
            v = orig[r]
            if v is not None and (target_scheme != "none" or synonyms_path is not None):
                mv = _harmonize_name(r, v, target_scheme, syn_lookup)
                if mv != v:
                    harmonization_changes += 1
                cleaned[r] = mv
            else:
                cleaned[r] = v
        tax_by_fid[fid] = cleaned

    samples = list(counts_df.columns)
    features = list(counts_df.index)
    mat = counts_df.to_numpy(dtype=float)
    total_reads_before = float(mat.sum())
    per_sample_before = mat.sum(axis=0)

    grouped_sums: dict[str, np.ndarray] = {}
    grouped_feature_counts: dict[str, int] = defaultdict(int)
    leaf_lineages: dict[str, set[str]] = defaultdict(set)

    features_matched = 0
    features_missing_taxonomy = 0
    features_assigned_at_rank = 0
    features_unclassified_at_rank = 0
    features_dropped = 0

    unclassified_reads_vec = np.zeros(len(samples), dtype=float)
    missing_tax_reads_vec = np.zeros(len(samples), dtype=float)
    dropped_reads_vec = np.zeros(len(samples), dtype=float)

    for fi, fid in enumerate(features):
        row_vec = mat[fi, :]
        tmap = tax_by_fid.get(fid)
        if tmap is None:
            features_missing_taxonomy += 1
            features_unclassified_at_rank += 1
            missing_tax_reads_vec += row_vec
            unclassified_reads_vec += row_vec
            if unclassified_mode == "drop":
                features_dropped += 1
                dropped_reads_vec += row_vec
                continue
            label = "Unclassified__missing_taxonomy" if unclassified_mode == "ancestor" else "Unclassified"
        else:
            features_matched += 1
            target_val = tmap[resolved_rank]
            lineage_parts: list[str] = []
            deepest_assigned_prefix: list[str] = []
            for j in range(rank_idx + 1):
                rj = RANKS[j]
                if rj in absent:
                    continue
                vj = tmap[rj]
                pref = _RANK_SHORT_PREFIX[rj]
                lineage_parts.append(f"{pref}{vj if vj is not None else 'Unclassified'}")
                if vj is not None:
                    deepest_assigned_prefix.append(f"{pref}{vj}")
            full_lineage = ";".join(lineage_parts)

            if target_val is not None:
                features_assigned_at_rank += 1
                if label_mode == "lineage":
                    label = full_lineage
                else:
                    label = target_val
                    leaf_lineages[label].add(full_lineage)
            else:
                features_unclassified_at_rank += 1
                unclassified_reads_vec += row_vec
                if unclassified_mode == "drop":
                    features_dropped += 1
                    dropped_reads_vec += row_vec
                    continue
                if unclassified_mode == "merge_all":
                    label = "Unclassified"
                else:
                    if deepest_assigned_prefix:
                        label = ";".join(deepest_assigned_prefix) + f";{_RANK_SHORT_PREFIX[resolved_rank]}Unclassified"
                    else:
                        label = f"{_RANK_SHORT_PREFIX[resolved_rank]}Unclassified"

        if label not in grouped_sums:
            grouped_sums[label] = row_vec.copy()
        else:
            grouped_sums[label] += row_vec
        grouped_feature_counts[label] += 1

    if not grouped_sums:
        raise CollapseTaxaRefused(
            f"nenhum táxon restou após colapsar no nível '{resolved_rank}' com unclassified_mode='{unclassified_mode}'"
        )

    sorted_labels = sorted(grouped_sums.keys())
    collapsed_mat = np.vstack([grouped_sums[lbl] for lbl in sorted_labels])
    collapsed_df = pd.DataFrame(collapsed_mat, index=sorted_labels, columns=samples)
    collapsed_df.index.name = "taxon"

    after_sample_sums = collapsed_mat.sum(axis=0)
    safe_den = np.where(after_sample_sums > 0.0, after_sample_sums, 1.0)
    rel_mat = np.where(after_sample_sums[np.newaxis, :] > 0.0, collapsed_mat / safe_den[np.newaxis, :], 0.0)
    rel_df = pd.DataFrame(rel_mat, index=sorted_labels, columns=samples)
    rel_df.index.name = "taxon"

    total_reads_after = float(collapsed_mat.sum())
    total_reads_dropped = float(dropped_reads_vec.sum())
    total_unclassified_reads = float(unclassified_reads_vec.sum())
    total_missing_tax_reads = float(missing_tax_reads_vec.sum())
    conservation_abs_error = abs((total_reads_before - total_reads_dropped) - total_reads_after)

    per_sample_rows: list[dict[str, Any]] = []
    unclass_pcts: list[float] = []
    for si, sid in enumerate(samples):
        rb = float(per_sample_before[si])
        ra = float(after_sample_sums[si])
        ru = float(unclassified_reads_vec[si])
        rm = float(missing_tax_reads_vec[si])
        rd = float(dropped_reads_vec[si])
        u_pct = round(100.0 * ru / rb, 4) if rb > 0.0 else 0.0
        d_pct = round(100.0 * rd / rb, 4) if rb > 0.0 else 0.0
        if rb > 0.0:
            unclass_pcts.append(u_pct)
        per_sample_rows.append(
            {
                "sample_id": sid,
                "reads_before": round_value(rb),
                "reads_after": round_value(ra),
                "unclassified_reads": round_value(ru),
                "unclassified_reads_pct": u_pct,
                "missing_taxonomy_reads": round_value(rm),
                "dropped_reads": round_value(rd),
                "dropped_reads_pct": d_pct,
                "collapsed_taxa_present": int(np.sum(collapsed_mat[:, si] > 0.0)),
            }
        )

    homonym_collisions = [
        {"leaf_label": lbl, "distinct_lineages": sorted(lins)}
        for lbl, lins in sorted(leaf_lineages.items())
        if len(lins) > 1
    ]

    # Top taxa summary by mean relative abundance
    mean_rel = rel_mat.mean(axis=1)
    prev_rel = (collapsed_mat > 0.0).mean(axis=1)
    tot_reads_taxon = collapsed_mat.sum(axis=1)
    top_order = np.argsort(-mean_rel)[:25]
    top_taxa = [
        {
            "taxon": sorted_labels[i],
            "features_merged": int(grouped_feature_counts[sorted_labels[i]]),
            "total_reads": round_value(float(tot_reads_taxon[i])),
            "mean_rel_abund": round(float(mean_rel[i]), 6),
            "prevalence": round(float(prev_rel[i]), 4),
        }
        for i in top_order
    ]

    out_dir = ws.metrics_dir / "collapse_taxa"
    out_dir.mkdir(parents=True, exist_ok=True)
    counts_out = out_dir / f"{resolved_prefix}_counts.tsv"
    rel_out = out_dir / f"{resolved_prefix}_relabund.tsv"
    unclass_out = out_dir / f"{resolved_prefix}_unclassified_per_sample.tsv"

    counts_sha = write_text_atomic(counts_out, collapsed_df.to_csv(sep="\t", index=True))
    rel_sha = write_text_atomic(rel_out, rel_df.to_csv(sep="\t", index=True))
    unclass_sha = write_text_atomic(
        unclass_out, pd.DataFrame(per_sample_rows).to_csv(sep="\t", index=False)
    )

    payload: dict[str, Any] = {
        "generated_at": utc_iso(),
        "prefix": resolved_prefix,
        "rank": resolved_rank,
        "unclassified_mode": unclassified_mode,
        "label_mode": label_mode,
        "target_scheme": target_scheme,
        "taxonomy_format": tax_fmt,
        "features_ranked_by_position": sum(1 for rec in tax_records if rec.get("by_position")),
        "harmonization_changes": int(harmonization_changes),
        "table": {"path": str(table_path), "sha256": sha256_file(table_path), "qza_uuid": table_qza_uuid},
        "taxonomy": {"path": str(taxonomy_path), "sha256": sha256_file(taxonomy_path), "qza_uuid": tax_qza_uuid},
        "synonyms": {"path": str(synonyms_path), "sha256": sha256_file(synonyms_path)} if synonyms_path else None,
        "samples_count": len(samples),
        "features_before": len(features),
        "taxa_after": len(sorted_labels),
        "features_matched_taxonomy": features_matched,
        "features_missing_taxonomy": features_missing_taxonomy,
        "features_assigned_at_rank": features_assigned_at_rank,
        "features_unclassified_at_rank": features_unclassified_at_rank,
        "features_dropped": features_dropped,
        "total_reads_before": round_value(total_reads_before),
        "total_reads_after": round_value(total_reads_after),
        "total_reads_dropped": round_value(total_reads_dropped),
        "unclassified_reads_total": round_value(total_unclassified_reads),
        "unclassified_reads_pct": (
            round(100.0 * total_unclassified_reads / total_reads_before, 4)
            if total_reads_before > 0.0
            else 0.0
        ),
        "missing_taxonomy_reads_total": round_value(total_missing_tax_reads),
        "unclassified_sample_pct_min": round(float(np.min(unclass_pcts)), 4) if unclass_pcts else 0.0,
        "unclassified_sample_pct_median": round(float(np.median(unclass_pcts)), 4) if unclass_pcts else 0.0,
        "unclassified_sample_pct_max": round(float(np.max(unclass_pcts)), 4) if unclass_pcts else 0.0,
        "read_mass_conservation_abs_error": round(conservation_abs_error, 10),
        "homonym_collisions_count": len(homonym_collisions),
        "homonym_collisions": homonym_collisions[:25],
        "top_taxa": top_taxa,
        "per_sample_unclassified": per_sample_rows,
        "artifacts": {
            "collapsed_counts_tsv": {"path": str(counts_out), "sha256": counts_sha},
            "collapsed_relabund_tsv": {"path": str(rel_out), "sha256": rel_sha},
            "unclassified_per_sample_tsv": {"path": str(unclass_out), "sha256": unclass_sha},
        },
    }

    metrics_path = ws.metrics_dir / f"{resolved_prefix}.json"
    metrics_sha = write_json_atomic(metrics_path, payload)

    ws.ledger.append(
        "taxa_collapsed",
        {
            "prefix": resolved_prefix,
            "rank": resolved_rank,
            "unclassified_mode": unclassified_mode,
            "label_mode": label_mode,
            "target_scheme": target_scheme,
            "samples_count": len(samples),
            "features_before": len(features),
            "taxa_after": len(sorted_labels),
            "unclassified_reads_pct": payload["unclassified_reads_pct"],
            "read_mass_conservation_abs_error": payload["read_mass_conservation_abs_error"],
            "table": payload["table"],
            "taxonomy": payload["taxonomy"],
            "artifacts": payload["artifacts"],
            "metrics": {"path": str(metrics_path), "sha256": metrics_sha},
        },
    )

    return {
        "metrics_path": str(metrics_path),
        "metrics_sha256": metrics_sha,
        **payload,
    }
