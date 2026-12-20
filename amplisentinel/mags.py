"""Metagenome-Assembled Genome (MAG) quality auditor under MIMAG criteria.

`amplisentinel mags` merges CheckM2 (`quality_report.tsv`), optional GTDB-Tk
(`gtdbtk.*.summary.tsv`), optional QUAST (`transposed_report.tsv`), and
optional rRNA/tRNA marker counts (`--rna-table`) to classify each genome using
Bowers et al. (2017) MIMAG thresholds:
- `high`: completeness > 90%, contamination < 5%, plus 23S >= 1, 16S >= 1,
  5S >= 1, and tRNA >= 18 when RNA counts are supplied.
- `high_completeness_only`: completeness > 90% and contamination < 5% when
  RNA counts were not provided (explicitly distinguished from full MIMAG-High).
- `medium`: completeness >= 50% and contamination < 10%.
- `low`: completeness < 50% and contamination < 10%.
- `contaminated`: contamination >= 10%.

Numbers, tiers, and SHA-256 hashes only; never gives opinions.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import read_tsv, sha256_file, utc_iso, write_json_atomic, write_text_atomic
from .workspace import Workspace


class MagsRefused(Exception):
    """MAG audit could not start."""


def _col_lookup(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    low = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand in low:
            return low[cand]
    return None


def _classify_mimag(
    completeness: float,
    contamination: float,
    *,
    has_rna: bool,
    rrna_23s: int | None,
    rrna_16s: int | None,
    rrna_5s: int | None,
    trna_count: int | None,
) -> str:
    if contamination >= 10.0:
        return "contaminated"
    if completeness > 90.0 and contamination < 5.0:
        if not has_rna:
            return "high_completeness_only"
        if (
            (rrna_23s or 0) >= 1
            and (rrna_16s or 0) >= 1
            and (rrna_5s or 0) >= 1
            and (trna_count or 0) >= 18
        ):
            return "high"
        return "medium"
    if completeness >= 50.0 and contamination < 10.0:
        return "medium"
    return "low"


def run_mags(
    ws: Workspace,
    *,
    checkm2_path: Path,
    gtdbtk_path: Path | None = None,
    quast_path: Path | None = None,
    rna_path: Path | None = None,
) -> dict[str, Any]:
    """Audit MAG quality tables under Bowers et al. (2017) MIMAG tiers."""
    if not checkm2_path.exists():
        raise MagsRefused(f"relatório CheckM2 não encontrado: {checkm2_path}")

    cm = read_tsv(checkm2_path, MagsRefused)
    if cm.empty:
        raise MagsRefused("relatório CheckM2 vazio")

    name_col = _col_lookup(cm, ("name", "bin id", "genome", "mag_id", "user_genome"))
    comp_col = _col_lookup(cm, ("completeness",))
    cont_col = _col_lookup(cm, ("contamination",))
    if not (name_col and comp_col and cont_col):
        raise MagsRefused("CheckM2 precisa das colunas Name, Completeness e Contamination")

    size_col = _col_lookup(cm, ("genome_size", "genome size (bp)", "total_length"))
    n50_col = _col_lookup(cm, ("contig_n50", "n50", "n50 (contigs)"))
    gc_col = _col_lookup(cm, ("gc_content", "gc", "gc (%)"))
    contigs_col = _col_lookup(cm, ("total_contigs", "contigs", "# contigs"))

    sources: dict[str, Any] = {
        "checkm2": {"path": str(checkm2_path), "sha256": sha256_file(checkm2_path)},
    }

    gtdb_map: dict[str, str] = {}
    if gtdbtk_path is not None:
        if not gtdbtk_path.exists():
            raise MagsRefused(f"tabela GTDB-Tk não encontrada: {gtdbtk_path}")
        gdf = read_tsv(gtdbtk_path, MagsRefused)
        g_id = _col_lookup(gdf, ("user_genome", "genome", "name", "mag_id"))
        g_cl = _col_lookup(gdf, ("classification", "taxonomy"))
        if not (g_id and g_cl):
            raise MagsRefused("GTDB-Tk precisa das colunas user_genome e classification")
        for _, r in gdf.iterrows():
            gtdb_map[str(r[g_id]).strip()] = str(r[g_cl]).strip()
        sources["gtdbtk"] = {"path": str(gtdbtk_path), "sha256": sha256_file(gtdbtk_path)}

    quast_map: dict[str, dict[str, Any]] = {}
    if quast_path is not None:
        if not quast_path.exists():
            raise MagsRefused(f"tabela QUAST não encontrada: {quast_path}")
        qdf = read_tsv(quast_path, MagsRefused)
        q_id = _col_lookup(qdf, ("assembly", "name", "genome", "mag_id"))
        q_n50 = _col_lookup(qdf, ("n50",))
        q_len = _col_lookup(qdf, ("total length", "total_length"))
        q_cnt = _col_lookup(qdf, ("# contigs", "contigs"))
        if not q_id:
            raise MagsRefused("QUAST precisa da coluna Assembly/Name")
        for _, r in qdf.iterrows():
            key = str(r[q_id]).strip()
            try:
                quast_map[key] = {
                    "n50": float(r[q_n50]) if q_n50 and pd.notna(r[q_n50]) else None,
                    "genome_size": float(r[q_len]) if q_len and pd.notna(r[q_len]) else None,
                    "contigs": int(r[q_cnt]) if q_cnt and pd.notna(r[q_cnt]) else None,
                }
            except (ValueError, TypeError):
                raise MagsRefused(f"QUAST contém valores não numéricos para {key}") from None
        sources["quast"] = {"path": str(quast_path), "sha256": sha256_file(quast_path)}

    rna_map: dict[str, dict[str, int]] = {}
    has_rna = rna_path is not None
    if rna_path is not None:
        if not rna_path.exists():
            raise MagsRefused(f"tabela de rRNA/tRNA não encontrada: {rna_path}")
        rdf = read_tsv(rna_path, MagsRefused)
        r_id = _col_lookup(rdf, ("name", "genome", "mag_id", "bin id"))
        c23 = _col_lookup(rdf, ("rrna_23s", "23s"))
        c16 = _col_lookup(rdf, ("rrna_16s", "16s"))
        c5 = _col_lookup(rdf, ("rrna_5s", "5s"))
        ct = _col_lookup(rdf, ("trna", "trna_unique", "trna_count"))
        if not (r_id and c23 and c16 and c5 and ct):
            raise MagsRefused("tabela RNA precisa das colunas genome/name, 23S, 16S, 5S e tRNA")
        for _, r in rdf.iterrows():
            key = str(r[r_id]).strip()
            try:
                rna_map[key] = {
                    "rrna_23s": int(r[c23]),
                    "rrna_16s": int(r[c16]),
                    "rrna_5s": int(r[c5]),
                    "trna": int(r[ct]),
                }
            except (ValueError, TypeError):
                raise MagsRefused(f"tabela RNA contém contagens não inteiras para {key}") from None
        sources["rna"] = {"path": str(rna_path), "sha256": sha256_file(rna_path)}

    rows: list[dict[str, Any]] = []
    tier_counts: Counter = Counter()
    phylum_counts: Counter = Counter()

    for _, r in cm.iterrows():
        gid = str(r[name_col]).strip()
        try:
            comp = float(r[comp_col])
            cont = float(r[cont_col])
        except (ValueError, TypeError):
            raise MagsRefused(f"CheckM2 contém Completeness/Contamination não numérico para {gid}") from None
        if not (math.isfinite(comp) and math.isfinite(cont)):
            raise MagsRefused(f"CheckM2 contém Completeness/Contamination NaN ou infinito para {gid}")
        q_info = quast_map.get(gid, {})
        gsize = (
            float(r[size_col])
            if size_col and pd.notna(r[size_col])
            else q_info.get("genome_size")
        )
        n50 = float(r[n50_col]) if n50_col and pd.notna(r[n50_col]) else q_info.get("n50")
        gc = float(r[gc_col]) if gc_col and pd.notna(r[gc_col]) else None
        contigs = (
            int(r[contigs_col])
            if contigs_col and pd.notna(r[contigs_col])
            else q_info.get("contigs")
        )
        rna = rna_map.get(gid, {})
        tier = _classify_mimag(
            comp,
            cont,
            has_rna=has_rna,
            rrna_23s=rna.get("rrna_23s"),
            rrna_16s=rna.get("rrna_16s"),
            rrna_5s=rna.get("rrna_5s"),
            trna_count=rna.get("trna"),
        )
        tier_counts[tier] += 1

        cls_str = gtdb_map.get(gid, "")
        if cls_str:
            for part in cls_str.split(";"):
                p = part.strip()
                if p.startswith("p__") and len(p) > 3:
                    phylum_counts[p[3:]] += 1
                    break

        rows.append(
            {
                "genome": gid,
                "completeness": round(comp, 4),
                "contamination": round(cont, 4),
                "mimag_tier": tier,
                "genome_size": int(gsize) if gsize is not None else "",
                "contig_n50": int(n50) if n50 is not None else "",
                "contigs": int(contigs) if contigs is not None else "",
                "gc_content": round(gc, 4) if gc is not None else "",
                "rrna_23s": rna.get("rrna_23s", "") if has_rna else "",
                "rrna_16s": rna.get("rrna_16s", "") if has_rna else "",
                "rrna_5s": rna.get("rrna_5s", "") if has_rna else "",
                "trna_count": rna.get("trna", "") if has_rna else "",
                "gtdb_classification": cls_str,
            }
        )

    out_df = pd.DataFrame(rows).sort_values(by=["completeness", "contamination"], ascending=[False, True])
    tsv_path = ws.metrics_dir / "mags_audit.tsv"
    tsv_sha = write_text_atomic(tsv_path, out_df.to_csv(sep="\t", index=False))

    comps = np.array([r["completeness"] for r in rows], dtype=float)
    conts = np.array([r["contamination"] for r in rows], dtype=float)
    n50_vals = np.array([r["contig_n50"] for r in rows if r["contig_n50"] != ""], dtype=float)

    out_path = ws.metrics_dir / "mags.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "mags_total": len(rows),
        "rna_criteria_evaluated": has_rna,
        "counts_by_tier": {
            "high": int(tier_counts["high"]),
            "high_completeness_only": int(tier_counts["high_completeness_only"]),
            "medium": int(tier_counts["medium"]),
            "low": int(tier_counts["low"]),
            "contaminated": int(tier_counts["contaminated"]),
        },
        "completeness_median": round(float(np.median(comps)), 4),
        "contamination_median": round(float(np.median(conts)), 4),
        "n50_median": round(float(np.median(n50_vals)), 2) if n50_vals.size else None,
        "gtdb_phylum_counts": dict(sorted(phylum_counts.items(), key=lambda x: (-x[1], x[0]))),
        "sources": sources,
        "audit_table": {"path": str(tsv_path), "sha256": tsv_sha},
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "mags_audited",
        {
            "run": "mags",
            "mags_total": len(rows),
            "rna_criteria_evaluated": has_rna,
            "counts_by_tier": payload["counts_by_tier"],
            "completeness_median": payload["completeness_median"],
            "contamination_median": payload["contamination_median"],
            "sources": sources,
            "audit_table": payload["audit_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}
