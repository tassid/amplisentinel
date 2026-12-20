"""MIxS / MIMARKS BioSample & SRA submission draft generator (`amplisentinel mixs-export`).

Generates local draft TSV templates (`biosample.tsv`, `sra_metadata.tsv`, `checklist.tsv`)
for researcher review prior to manual upload to NCBI/ENA portals. NEVER transmits data
over the network, NEVER submits anything, and NEVER invents missing values (empty cells
stay blank and are counted in `checklist.tsv`).

Data only: reports field fill counts, missing counts, format counts (ISO-8601 date,
lat_lon, ENVO ontology prefix), and FASTQ matching counts with SHA-256 digests.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from .common import sha256_file, utc_iso, write_json_atomic, write_text_atomic
from .workspace import Workspace

MIXS_PACKAGES: dict[str, dict[str, list[str]]] = {
    "mimarks-survey": {
        "required": [
            "sample_name",
            "organism",
            "collection_date",
            "geo_loc_name",
            "lat_lon",
            "env_broad_scale",
            "env_local_scale",
            "env_medium",
        ],
        "recommended_columns": ["depth", "elev"],
    },
    "mimarks-soil": {
        "required": [
            "sample_name",
            "organism",
            "collection_date",
            "geo_loc_name",
            "lat_lon",
            "env_broad_scale",
            "env_local_scale",
            "env_medium",
            "depth",
            "elev",
        ],
        "recommended_columns": ["ph", "tot_org_carb", "tot_nitro", "soil_type"],
    },
    "mimarks-human": {
        "required": [
            "sample_name",
            "organism",
            "collection_date",
            "geo_loc_name",
            "lat_lon",
            "env_broad_scale",
            "env_local_scale",
            "env_medium",
            "host",
            "host_body_site",
        ],
        "recommended_columns": ["host_age", "host_sex", "host_disease"],
    },
}

_ISO_DATE_RE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")
_LAT_LON_RE = re.compile(r"^-?\d+(\.\d+)?\s+[NS]\s+-?\d+(\.\d+)?\s+[EW]$|^-?\d+(\.\d+)?\s+-?\d+(\.\d+)?$")
_ENVO_RE = re.compile(r"ENVO:\d{7,8}")
_NA_TOKENS = {"", "na", "n/a", "nan", "none", "null", "missing", "not applicable", "not collected"}


class MixsExportRefused(Exception):
    pass


def _is_empty(val: Any) -> bool:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return True
    return str(val).strip().lower() in _NA_TOKENS


def _clean_str(val: Any) -> str:
    if _is_empty(val):
        return ""
    return str(val).strip()


def _discover_sample_fastqs(fastq_dir: Path, sample_ids: list[str]) -> dict[str, tuple[str, str]]:
    if not fastq_dir.is_dir():
        raise MixsExportRefused(f"pasta FASTQ não encontrada: {fastq_dir}")
    files = sorted(
        p.name
        for p in fastq_dir.iterdir()
        if p.is_file() and (p.name.endswith(".fastq.gz") or p.name.endswith(".fq.gz") or p.name.endswith(".fastq"))
    )
    matched: dict[str, tuple[str, str]] = {}
    for sid in sample_ids:
        cand = [f for f in files if f.startswith(f"{sid}_") or f.startswith(f"{sid}.")]
        r1 = next((f for f in cand if re.search(r"(?:_R1(?:_001)?|_1)\.(?:fastq|fq)(?:\.gz)?$", f)), None)
        r2 = next((f for f in cand if re.search(r"(?:_R2(?:_001)?|_2)\.(?:fastq|fq)(?:\.gz)?$", f)), None)
        if r1 is None and len(cand) == 1:
            r1 = cand[0]
        matched[sid] = (r1 or "", r2 or "")
    return matched


def run_mixs_export(
    ws: Workspace,
    *,
    metadata_path: Path,
    package: str = "mimarks-survey",
    organism: str | None = None,
    platform: str = "ILLUMINA",
    instrument: str = "",
    layout: str = "paired",
    library_strategy: str = "AMPLICON",
    library_source: str = "METAGENOMIC",
    library_selection: str = "PCR",
    fastq_dir: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Build local MIxS BioSample + SRA metadata drafts and checklist, write atomic outputs + ledger."""
    if package not in MIXS_PACKAGES:
        raise MixsExportRefused(f"pacote MIxS inválido: {package}; aceitos: {', '.join(MIXS_PACKAGES)}")
    if layout not in ("paired", "single"):
        raise MixsExportRefused(f"layout inválido: {layout}; aceitos: paired, single")
    if not metadata_path.is_file():
        raise MixsExportRefused(f"arquivo de metadados não encontrado: {metadata_path}")

    sep = "\t" if metadata_path.suffix.lower() in {".tsv", ".txt"} else ","
    df = pd.read_csv(metadata_path, sep=sep, dtype=str, keep_default_na=True)
    if df.empty or len(df.columns) < 1:
        raise MixsExportRefused(f"metadados vazios: {metadata_path}")

    id_col = df.columns[0]
    df = df.loc[~df[id_col].astype(str).str.strip().str.startswith("#q2:")].copy()
    if df.empty:
        raise MixsExportRefused("metadados sem linhas de amostras após remover diretiva #q2:")
    df[id_col] = df[id_col].astype(str).str.strip()
    if df[id_col].duplicated().any():
        raise MixsExportRefused("IDs de amostra duplicados nos metadados")

    sample_ids = df[id_col].tolist()
    n_samples = len(sample_ids)
    cols_lower = {c.lower().strip(): c for c in df.columns}

    pkg_spec = MIXS_PACKAGES[package]
    req_fields = pkg_spec["required"]
    opt_fields = pkg_spec["recommended_columns"]

    # Build BioSample rows (never invent missing values)
    biosample_cols = list(req_fields) + [c for c in opt_fields if c not in req_fields]
    extra_cols = [
        c for c in df.columns
        if c != id_col and c.lower().strip() not in set(biosample_cols)
    ]
    all_bs_cols = biosample_cols + extra_cols

    bs_rows: list[dict[str, str]] = []
    for _, row in df.iterrows():
        sid = str(row[id_col]).strip()
        rec: dict[str, str] = {}
        for col in all_bs_cols:
            if col == "sample_name":
                rec[col] = sid
            elif col == "organism":
                src_col = cols_lower.get("organism")
                val = _clean_str(row[src_col]) if src_col else ""
                rec[col] = val or (organism.strip() if organism else "")
            else:
                src_col = cols_lower.get(col.lower())
                rec[col] = _clean_str(row[src_col]) if src_col else ""
        bs_rows.append(rec)

    # Match FASTQs if fastq_dir supplied
    fq_map: dict[str, tuple[str, str]] = {}
    if fastq_dir is not None:
        fq_map = _discover_sample_fastqs(fastq_dir, sample_ids)

    # Build SRA metadata rows
    sra_cols = [
        "sample_name",
        "library_ID",
        "title",
        "library_strategy",
        "library_source",
        "library_selection",
        "library_layout",
        "platform",
        "instrument_model",
        "design_description",
        "filetype",
        "filename",
        "filename2",
    ]
    sra_rows: list[dict[str, str]] = []
    seen_files: dict[str, int] = {}
    samples_missing_r1 = 0
    samples_missing_r2 = 0

    for rec in bs_rows:
        sid = rec["sample_name"]
        r1, r2 = fq_map.get(sid, ("", ""))
        if fastq_dir is not None:
            if not r1:
                samples_missing_r1 += 1
            if layout == "paired" and not r2:
                samples_missing_r2 += 1
        for fn in (r1, r2):
            if fn:
                seen_files[fn] = seen_files.get(fn, 0) + 1
        sra_rows.append(
            {
                "sample_name": sid,
                "library_ID": f"{sid}_lib",
                "title": f"{library_strategy} sequencing of {sid}",
                "library_strategy": library_strategy,
                "library_source": library_source,
                "library_selection": library_selection,
                "library_layout": layout,
                "platform": platform,
                "instrument_model": instrument.strip(),
                "design_description": "",
                "filetype": "fastq",
                "filename": r1,
                "filename2": r2 if layout == "paired" else "",
            }
        )

    dup_filenames = sorted(fn for fn, cnt in seen_files.items() if cnt > 1)

    # Checklist: field-by-field completeness and format verification
    checklist_rows: list[dict[str, Any]] = []
    total_missing_required = 0
    for field in biosample_cols:
        is_req = field in req_fields
        filled = 0
        invalid_fmt = 0
        for rec in bs_rows:
            v = rec.get(field, "")
            if not v:
                continue
            filled += 1
            if field == "collection_date" and not _ISO_DATE_RE.match(v):
                invalid_fmt += 1
            elif field == "lat_lon" and not _LAT_LON_RE.match(v):
                invalid_fmt += 1
            elif field in ("env_broad_scale", "env_local_scale", "env_medium") and not _ENVO_RE.search(v):
                invalid_fmt += 1
        missing = n_samples - filled
        if is_req:
            total_missing_required += missing
        checklist_rows.append(
            {
                "field": field,
                "required_by_package": is_req,
                "filled_count": filled,
                "missing_count": missing,
                "invalid_format_count": invalid_fmt,
                "completeness_pct": round(100.0 * filled / n_samples, 2),
            }
        )

    target_dir = out_dir or (ws.home / "submissions" / package)
    target_dir.mkdir(parents=True, exist_ok=True)

    bs_lines = ["\t".join(all_bs_cols)] + [
        "\t".join(r.get(c, "") for c in all_bs_cols) for r in bs_rows
    ]
    bs_path = target_dir / "biosample.tsv"
    bs_sha = write_text_atomic(bs_path, "\n".join(bs_lines) + "\n")

    sra_lines = ["\t".join(sra_cols)] + [
        "\t".join(r.get(c, "") for c in sra_cols) for r in sra_rows
    ]
    sra_path = target_dir / "sra_metadata.tsv"
    sra_sha = write_text_atomic(sra_path, "\n".join(sra_lines) + "\n")

    chk_cols = ["field", "required_by_package", "filled_count", "missing_count", "invalid_format_count", "completeness_pct"]
    chk_lines = ["\t".join(chk_cols)] + [
        "\t".join(str(r[c]) for c in chk_cols) for r in checklist_rows
    ]
    chk_path = target_dir / "checklist.tsv"
    chk_sha = write_text_atomic(chk_path, "\n".join(chk_lines) + "\n")

    source = {"path": str(metadata_path), "sha256": sha256_file(metadata_path)}
    out_path = ws.metrics_dir / "mixs_export.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "submitted": False,
        "package": package,
        "layout": layout,
        "platform": platform,
        "samples_count": n_samples,
        "required_fields_count": len(req_fields),
        "required_missing_cells_total": total_missing_required,
        "fastq_checked": fastq_dir is not None,
        "samples_missing_r1": samples_missing_r1 if fastq_dir is not None else None,
        "samples_missing_r2": samples_missing_r2 if (fastq_dir is not None and layout == "paired") else None,
        "duplicate_fastq_filenames": dup_filenames,
        "checklist": checklist_rows,
        "source": source,
        "artifacts": {
            "biosample_tsv": {"path": str(bs_path), "sha256": bs_sha},
            "sra_metadata_tsv": {"path": str(sra_path), "sha256": sra_sha},
            "checklist_tsv": {"path": str(chk_path), "sha256": chk_sha},
        },
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "mixs_exported",
        {
            "run": "mixs_export",
            "submitted": False,
            "package": package,
            "samples_count": n_samples,
            "required_missing_cells_total": total_missing_required,
            "duplicate_fastq_filenames_count": len(dup_filenames),
            "source": source,
            "artifacts": payload["artifacts"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}
