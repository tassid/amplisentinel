"""ENA Webin / NCBI SRA & BioSample local submission preparation and verification kit.

- ``amplisentinel submission-prep``: validates MIxS/BioSample metadata (ISO-8601
  calendar dates, numeric latitude/longitude bounds, ENVO/UBERON/PO ontology
  CURIEs, required package columns), matches paired/single FASTQ files, checks
  gzip CRC/EOF and FASTQ header integrity, computes MD5 and SHA-256 checksums,
  and generates local NCBI BioSample/SRA TSVs, ENA sample/read TSVs, and ENA
  Webin-CLI ``.manifest`` files.
- ``amplisentinel submission-verify``: re-hashes generated submission tables
  and FASTQ files on disk against a prepared manifest, checking byte counts,
  MD5, SHA-256, and gzip integrity.

Local preparation only: NEVER transmits data over the network, NEVER submits to
any portal, and NEVER invents missing metadata values. Reports literal counts,
checksums, and format/integrity findings without opinions.
"""

from __future__ import annotations

import datetime as dt
import gzip
import json
import re
import zlib
from pathlib import Path
from typing import Any

import pandas as pd

from .common import (
    md5_file,
    read_tsv,
    refuse_duplicate_ids,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .workspace import Workspace

PORTALS = ("both", "ena", "ncbi")
LAYOUTS = ("paired", "single")

SUBMISSION_PACKAGES: dict[str, dict[str, list[str]]] = {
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
        "optional": ["depth", "elev", "target_gene", "pcr_primers"],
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
        "optional": ["ph", "tot_org_carb", "tot_nitro", "soil_type", "target_gene", "pcr_primers"],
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
        "optional": ["host_subject_id", "host_age", "host_sex", "host_disease", "target_gene"],
    },
    "mimarks-water": {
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
        ],
        "optional": ["temp", "salinity", "ph", "diss_oxygen", "target_gene"],
    },
    "mimarks-plant": {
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
        ],
        "optional": ["plant_struc", "soil_type", "ph", "target_gene"],
    },
}

_NA_TOKENS = {
    "",
    "na",
    "n/a",
    "nan",
    "none",
    "null",
    "missing",
    "not applicable",
    "not collected",
    "not provided",
}
_ONTOLOGY_RE = re.compile(r"\b(?:ENVO|UBERON|PO|PATO|NCBITaxon|MIXS):\d{5,9}\b")
_GEO_LOC_RE = re.compile(r"^[A-Za-z][A-Za-z\s.'-]+(?::\s*[^\t\r\n]+)?$")
_MIXS_LATLON_RE = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([NS])\s+([0-9]+(?:\.[0-9]+)?)\s*([EW])\s*$",
    re.IGNORECASE,
)
_DEC_LATLON_RE = re.compile(
    r"^\s*(-?[0-9]+(?:\.[0-9]+)?)\s*[, ]\s*(-?[0-9]+(?:\.[0-9]+)?)\s*$"
)
_FASTQ_EXTS = (".fastq.gz", ".fq.gz", ".fastq", ".fq")
_R1_RE = re.compile(r"(?:_R1(?:_001)?|_1)\.(?:fastq|fq)(?:\.gz)?$", re.IGNORECASE)
_R2_RE = re.compile(r"(?:_R2(?:_001)?|_2)\.(?:fastq|fq)(?:\.gz)?$", re.IGNORECASE)


class SubmissionRefused(Exception):
    """Submission preparation or verification could not start."""


def _is_empty(val: Any) -> bool:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return True
    return str(val).strip().lower() in _NA_TOKENS


def _clean_str(val: Any) -> str:
    if _is_empty(val):
        return ""
    return str(val).strip()


def _parse_single_iso_date(token: str) -> tuple[bool, dt.date | None]:
    """Validate YYYY, YYYY-MM, YYYY-MM-DD, or ISO timestamp with real calendar bounds."""
    s = token.strip()
    if not s:
        return False, None
    # Strip optional time component for date part validation
    date_part = s.split("T", 1)[0] if "T" in s else s
    if "T" in s:
        time_part = s.split("T", 1)[1]
        if not re.match(r"^\d{2}:\d{2}(:\d{2})?(Z|[+-]\d{2}:?\d{2})?$", time_part):
            return False, None
        hh = int(time_part[0:2])
        mm = int(time_part[3:5])
        ss = int(time_part[6:8]) if len(time_part) >= 8 and time_part[5] == ":" else 0
        if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
            return False, None

    parts = date_part.split("-")
    if len(parts) == 1 and re.match(r"^\d{4}$", parts[0]):
        y = int(parts[0])
        if 1900 <= y <= 2100:
            return True, dt.date(y, 1, 1)
        return False, None
    if len(parts) == 2 and re.match(r"^\d{4}$", parts[0]) and re.match(r"^\d{2}$", parts[1]):
        y, m = int(parts[0]), int(parts[1])
        if 1900 <= y <= 2100 and 1 <= m <= 12:
            return True, dt.date(y, m, 1)
        return False, None
    if (
        len(parts) == 3
        and re.match(r"^\d{4}$", parts[0])
        and re.match(r"^\d{2}$", parts[1])
        and re.match(r"^\d{2}$", parts[2])
    ):
        y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
        if not (1900 <= y <= 2100):
            return False, None
        try:
            return True, dt.date(y, m, d)
        except ValueError:
            return False, None
    return False, None


def validate_iso_date(val: str) -> bool:
    """Validate ISO-8601 date or start/end interval with calendar checks."""
    s = val.strip()
    if "/" in s:
        parts = s.split("/")
        if len(parts) != 2:
            return False
        ok1, d1 = _parse_single_iso_date(parts[0])
        ok2, d2 = _parse_single_iso_date(parts[1])
        return bool(ok1 and ok2 and d1 is not None and d2 is not None and d1 <= d2)
    ok, _ = _parse_single_iso_date(s)
    return ok


def parse_lat_lon(val: str) -> tuple[bool, float | None, float | None]:
    """Parse MIxS (`23.5 S 46.6 W`) or decimal (`-23.5 -46.6`) coordinates with bounds."""
    s = val.strip()
    m = _MIXS_LATLON_RE.match(s)
    if m:
        lat = float(m.group(1))
        ns = m.group(2).upper()
        lon = float(m.group(3))
        ew = m.group(4).upper()
        if not (0.0 <= lat <= 90.0 and 0.0 <= lon <= 180.0):
            return False, None, None
        signed_lat = -lat if ns == "S" else lat
        signed_lon = -lon if ew == "W" else lon
        return True, round(signed_lat, 6), round(signed_lon, 6)
    m2 = _DEC_LATLON_RE.match(s)
    if m2:
        lat = float(m2.group(1))
        lon = float(m2.group(2))
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return False, None, None
        return True, round(lat, 6), round(lon, 6)
    return False, None, None


def _check_fastq_integrity(path: Path) -> tuple[bool, bool, str | None]:
    """Verify non-empty file, full gzip CRC/EOF integrity (if .gz), and '@' FASTQ header."""
    if not path.is_file():
        return False, False, "file_missing"
    size = path.stat().st_size
    if size == 0:
        return False, False, "empty_file"

    is_gz = path.name.lower().endswith(".gz")
    first_byte = b""
    try:
        if is_gz:
            with gzip.open(path, "rb") as fh:
                chunk = fh.read(65536)
                if not chunk:
                    return False, False, "empty_gzip_stream"
                first_byte = chunk[:1]
                while fh.read(1024 * 1024):
                    pass
            return True, first_byte == b"@", None if first_byte == b"@" else "invalid_fastq_header"
        with path.open("rb") as fh:
            first_byte = fh.read(1)
        return True, first_byte == b"@", None if first_byte == b"@" else "invalid_fastq_header"
    except (OSError, EOFError, gzip.BadGzipFile, zlib.error) as exc:
        return False, False, f"corrupt_gzip: {type(exc).__name__}"


def _discover_fastqs(
    fastq_dir: Path, sample_ids: list[str]
) -> tuple[dict[str, tuple[Path | None, Path | None]], list[str]]:
    if not fastq_dir.is_dir():
        raise SubmissionRefused(f"pasta FASTQ não encontrada: {fastq_dir}")
    all_files = sorted(
        p
        for p in fastq_dir.iterdir()
        if p.is_file() and any(p.name.lower().endswith(ext) for ext in _FASTQ_EXTS)
    )
    matched: dict[str, tuple[Path | None, Path | None]] = {}
    used_names: set[str] = set()
    for sid in sample_ids:
        cands = [p for p in all_files if p.name.startswith((f"{sid}_", f"{sid}."))]
        r1 = next((p for p in cands if _R1_RE.search(p.name)), None)
        r2 = next((p for p in cands if _R2_RE.search(p.name)), None)
        if r1 is None and len(cands) == 1:
            r1 = cands[0]
        matched[sid] = (r1, r2)
        if r1 is not None:
            used_names.add(r1.name)
        if r2 is not None:
            used_names.add(r2.name)
    orphans = [p.name for p in all_files if p.name not in used_names]
    return matched, orphans


def _build_ena_webin_manifest(
    *,
    study: str,
    sample_alias: str,
    run_name: str,
    instrument: str,
    library_source: str,
    library_selection: str,
    library_strategy: str,
    r1_name: str,
    r2_name: str,
) -> str:
    lines = [
        f"STUDY\t{study}",
        f"SAMPLE\t{sample_alias}",
        f"NAME\t{run_name}",
        f"INSTRUMENT\t{instrument}",
        f"LIBRARY_SOURCE\t{library_source}",
        f"LIBRARY_SELECTION\t{library_selection}",
        f"LIBRARY_STRATEGY\t{library_strategy}",
    ]
    if r1_name:
        lines.append(f"FASTQ\t{r1_name}")
    if r2_name:
        lines.append(f"FASTQ\t{r2_name}")
    return "\n".join(lines) + "\n"


def run_submission_prep(
    ws: Workspace,
    *,
    metadata_path: Path,
    fastq_dir: Path | None = None,
    portal: str = "both",
    package: str = "mimarks-survey",
    layout: str = "paired",
    study_accession: str = "",
    organism: str | None = None,
    platform: str = "ILLUMINA",
    instrument: str = "Illumina MiSeq",
    library_strategy: str = "AMPLICON",
    library_source: str = "METAGENOMIC",
    library_selection: str = "PCR",
    out_dir: Path | None = None,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Validate MIxS metadata & FASTQ integrity, compute checksums, and write ENA/SRA drafts."""
    if portal not in PORTALS:
        raise SubmissionRefused(f"portal inválido: {portal!r}; aceitos: {', '.join(PORTALS)}")
    if package not in SUBMISSION_PACKAGES:
        raise SubmissionRefused(
            f"pacote MIxS inválido: {package!r}; aceitos: {', '.join(SUBMISSION_PACKAGES)}"
        )
    if layout not in LAYOUTS:
        raise SubmissionRefused(f"layout inválido: {layout!r}; aceitos: {', '.join(LAYOUTS)}")
    if not metadata_path.is_file():
        raise SubmissionRefused(f"arquivo de metadados não encontrado: {metadata_path}")

    out_pfx = safe_prefix(prefix, SubmissionRefused) or "submission"
    sep = "\t" if metadata_path.suffix.lower() in {".tsv", ".txt"} else ","
    df = read_tsv(metadata_path, SubmissionRefused, sep=sep, dtype=str, keep_default_na=True)
    if df.empty or len(df.columns) < 1:
        raise SubmissionRefused(f"arquivo de metadados vazio: {metadata_path}")

    first_col = df.columns[0]
    df = df.loc[~df[first_col].astype(str).str.strip().str.startswith("#q2:")].copy()
    if df.empty:
        raise SubmissionRefused("metadados sem amostras após remover diretiva #q2:")

    id_col = next(
        (c for c in ("sample_name", "sample", "sample_id", "sample-id", "ID") if c in df.columns),
        first_col,
    )
    df[id_col] = df[id_col].astype(str).str.strip()
    refuse_duplicate_ids(df[id_col], SubmissionRefused, what="metadados")
    sample_ids = df[id_col].tolist()
    n_samples = len(sample_ids)
    cols_lower = {c.lower().strip(): c for c in df.columns}

    pkg_spec = SUBMISSION_PACKAGES[package]
    req_fields = pkg_spec["required"]
    opt_fields = pkg_spec["optional"]
    standard_cols = list(req_fields) + [c for c in opt_fields if c not in req_fields]
    extra_cols = [
        c for c in df.columns if c != id_col and c.lower().strip() not in set(standard_cols)
    ]
    all_bs_cols = standard_cols + extra_cols

    # Build BioSample records and run strict MIxS format checks
    bs_rows: list[dict[str, str]] = []
    latlon_parsed: dict[str, tuple[float | None, float | None]] = {}
    issues: list[dict[str, str]] = []
    missing_required_total = 0
    invalid_format_total = 0

    for _, row in df.iterrows():
        sid = str(row[id_col]).strip()
        rec: dict[str, str] = {}
        for col in all_bs_cols:
            if col == "sample_name":
                rec[col] = sid
            elif col == "organism":
                src_c = cols_lower.get("organism")
                val = _clean_str(row[src_c]) if src_c else ""
                rec[col] = val or (organism.strip() if organism else "")
            else:
                src_c = cols_lower.get(col.lower())
                rec[col] = _clean_str(row[src_c]) if src_c else ""
        bs_rows.append(rec)

        for field in req_fields:
            v = rec.get(field, "")
            if not v:
                missing_required_total += 1
                issues.append(
                    {
                        "sample_name": sid,
                        "field": field,
                        "check_code": "missing_required",
                        "value": "",
                        "detail": f"required field '{field}' is blank",
                    }
                )
                continue

            if field == "collection_date" and not validate_iso_date(v):
                invalid_format_total += 1
                issues.append(
                    {
                        "sample_name": sid,
                        "field": field,
                        "check_code": "invalid_iso8601_date",
                        "value": v,
                        "detail": "expected ISO-8601 calendar date YYYY[-MM[-DD]] or start/end",
                    }
                )
            elif field == "lat_lon":
                ok_ll, lat_v, lon_v = parse_lat_lon(v)
                latlon_parsed[sid] = (lat_v, lon_v)
                if not ok_ll:
                    invalid_format_total += 1
                    issues.append(
                        {
                            "sample_name": sid,
                            "field": field,
                            "check_code": "invalid_lat_lon",
                            "value": v,
                            "detail": "expected MIxS (lat N/S lon E/W) or decimal lat/lon within [-90..90, -180..180]",
                        }
                    )
            elif field in ("env_broad_scale", "env_local_scale", "env_medium") and not _ONTOLOGY_RE.search(v):
                invalid_format_total += 1
                issues.append(
                    {
                        "sample_name": sid,
                        "field": field,
                        "check_code": "missing_ontology_curie",
                        "value": v,
                        "detail": "expected ontology CURIE such as ENVO:00000000 or UBERON:0000000",
                    }
                )
            elif field == "geo_loc_name" and not _GEO_LOC_RE.match(v):
                invalid_format_total += 1
                issues.append(
                    {
                        "sample_name": sid,
                        "field": field,
                        "check_code": "invalid_geo_loc_name",
                        "value": v,
                        "detail": "expected Country or Country: region",
                    }
                )

    # FASTQ matching, checksums, and gzip integrity
    fq_map: dict[str, tuple[Path | None, Path | None]] = {}
    orphan_fastqs: list[str] = []
    if fastq_dir is not None:
        fq_map, orphan_fastqs = _discover_fastqs(fastq_dir, sample_ids)

    checksum_rows: list[dict[str, Any]] = []
    fastq_by_sample: dict[str, dict[str, dict[str, Any]]] = {}
    seen_files: dict[str, int] = {}
    missing_r1 = 0
    missing_r2 = 0
    corrupt_fastqs = 0
    bad_header_fastqs = 0

    for sid in sample_ids:
        r1_p, r2_p = fq_map.get(sid, (None, None))
        fastq_by_sample[sid] = {}
        if fastq_dir is not None:
            if r1_p is None:
                missing_r1 += 1
                issues.append(
                    {
                        "sample_name": sid,
                        "field": "fastq_1",
                        "check_code": "missing_fastq_r1",
                        "value": "",
                        "detail": "no matching R1 FASTQ file in fastq_dir",
                    }
                )
            if layout == "paired" and r2_p is None:
                missing_r2 += 1
                issues.append(
                    {
                        "sample_name": sid,
                        "field": "fastq_2",
                        "check_code": "missing_fastq_r2",
                        "value": "",
                        "detail": "no matching R2 FASTQ file in fastq_dir for paired layout",
                    }
                )

        mates = [("R1", r1_p)] + ([("R2", r2_p)] if layout == "paired" else [])
        for mate, fpath in mates:
            if fpath is None:
                continue
            seen_files[fpath.name] = seen_files.get(fpath.name, 0) + 1
            gz_ok, hdr_ok, err_detail = _check_fastq_integrity(fpath)
            if not gz_ok:
                corrupt_fastqs += 1
                issues.append(
                    {
                        "sample_name": sid,
                        "field": f"fastq_{mate.lower()}",
                        "check_code": "corrupt_or_empty_fastq",
                        "value": fpath.name,
                        "detail": err_detail or "gzip/file integrity failed",
                    }
                )
            elif not hdr_ok:
                bad_header_fastqs += 1
                issues.append(
                    {
                        "sample_name": sid,
                        "field": f"fastq_{mate.lower()}",
                        "check_code": "invalid_fastq_header",
                        "value": fpath.name,
                        "detail": "first byte of decompressed stream is not '@'",
                    }
                )
            md5_hex = md5_file(fpath)
            sha_hex = sha256_file(fpath)
            n_bytes = int(fpath.stat().st_size)
            entry = {
                "sample_name": sid,
                "mate": mate,
                "filename": fpath.name,
                "bytes": n_bytes,
                "md5": md5_hex,
                "sha256": sha_hex,
                "gzip_valid": bool(gz_ok),
                "fastq_header_ok": bool(hdr_ok),
            }
            checksum_rows.append(entry)
            fastq_by_sample[sid][mate] = entry

    dup_filenames = sorted(fn for fn, cnt in seen_files.items() if cnt > 1)
    for fn in dup_filenames:
        issues.append(
            {
                "sample_name": "",
                "field": "fastq",
                "check_code": "duplicate_fastq_assignment",
                "value": fn,
                "detail": f"assigned to {seen_files[fn]} samples",
            }
        )

    target_dir = out_dir or (ws.home / "submission" / out_pfx)
    target_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, dict[str, str]] = {}

    # Always write checksums & compliance checklist
    chk_cols = [
        "sample_name",
        "mate",
        "filename",
        "bytes",
        "md5",
        "sha256",
        "gzip_valid",
        "fastq_header_ok",
    ]
    chk_df = pd.DataFrame(checksum_rows, columns=chk_cols)
    chk_path = target_dir / "fastq_checksums.tsv"
    artifacts["fastq_checksums"] = {
        "path": str(chk_path),
        "sha256": write_text_atomic(chk_path, chk_df.to_csv(sep="\t", index=False)),
    }

    iss_cols = ["sample_name", "field", "check_code", "value", "detail"]
    iss_df = pd.DataFrame(issues, columns=iss_cols)
    iss_path = target_dir / "compliance_checklist.tsv"
    artifacts["compliance_checklist"] = {
        "path": str(iss_path),
        "sha256": write_text_atomic(iss_path, iss_df.to_csv(sep="\t", index=False)),
    }

    # NCBI BioSample + SRA TSVs
    if portal in ("ncbi", "both"):
        bs_df = pd.DataFrame(bs_rows, columns=all_bs_cols)
        bs_path = target_dir / "ncbi_biosample.tsv"
        artifacts["ncbi_biosample"] = {
            "path": str(bs_path),
            "sha256": write_text_atomic(bs_path, bs_df.to_csv(sep="\t", index=False)),
        }

        sra_rows: list[dict[str, str]] = []
        for rec in bs_rows:
            sid = rec["sample_name"]
            r1_info = fastq_by_sample[sid].get("R1") or {}
            r2_info = fastq_by_sample[sid].get("R2") or {}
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
                    "filename": str(r1_info.get("filename") or ""),
                    "filename2": str(r2_info.get("filename") or "") if layout == "paired" else "",
                    "md5_filename": str(r1_info.get("md5") or ""),
                    "md5_filename2": str(r2_info.get("md5") or "") if layout == "paired" else "",
                }
            )
        sra_path = target_dir / "ncbi_sra_metadata.tsv"
        artifacts["ncbi_sra_metadata"] = {
            "path": str(sra_path),
            "sha256": write_text_atomic(sra_path, pd.DataFrame(sra_rows).to_csv(sep="\t", index=False)),
        }

    # ENA Sample sheet, Webin reads table, and per-sample Webin-CLI .manifest files
    webin_manifest_count = 0
    if portal in ("ena", "both"):
        ena_sample_rows: list[dict[str, Any]] = []
        ena_read_rows: list[dict[str, str]] = []
        manifest_dir = target_dir / "ena_webin_manifests"
        manifest_dir.mkdir(parents=True, exist_ok=True)

        for rec in bs_rows:
            sid = rec["sample_name"]
            lat_v, lon_v = latlon_parsed.get(sid, (None, None))
            ena_sample_rows.append(
                {
                    "sample_alias": sid,
                    "scientific_name": rec.get("organism", ""),
                    "collection date": rec.get("collection_date", ""),
                    "geographic location (country and/or sea)": rec.get("geo_loc_name", "").split(":", 1)[0].strip(),
                    "geographic location (region and locality)": (
                        rec.get("geo_loc_name", "").split(":", 1)[1].strip()
                        if ":" in rec.get("geo_loc_name", "")
                        else ""
                    ),
                    "geographic location (latitude)": "" if lat_v is None else str(lat_v),
                    "geographic location (longitude)": "" if lon_v is None else str(lon_v),
                    "broad-scale environmental context": rec.get("env_broad_scale", ""),
                    "local-scale environmental context": rec.get("env_local_scale", ""),
                    "environmental medium": rec.get("env_medium", ""),
                }
            )
            r1_info = fastq_by_sample[sid].get("R1") or {}
            r2_info = fastq_by_sample[sid].get("R2") or {}
            r1_name = str(r1_info.get("filename") or "")
            r2_name = str(r2_info.get("filename") or "") if layout == "paired" else ""
            run_name = f"{sid}_run"
            ena_read_rows.append(
                {
                    "STUDY": study_accession.strip(),
                    "SAMPLE": sid,
                    "NAME": run_name,
                    "INSTRUMENT": instrument.strip(),
                    "LIBRARY_SOURCE": library_source,
                    "LIBRARY_SELECTION": library_selection,
                    "LIBRARY_STRATEGY": library_strategy,
                    "FASTQ_1": r1_name,
                    "MD5_1": str(r1_info.get("md5") or ""),
                    "FASTQ_2": r2_name,
                    "MD5_2": str(r2_info.get("md5") or "") if layout == "paired" else "",
                }
            )
            m_text = _build_ena_webin_manifest(
                study=study_accession.strip(),
                sample_alias=sid,
                run_name=run_name,
                instrument=instrument.strip(),
                library_source=library_source,
                library_selection=library_selection,
                library_strategy=library_strategy,
                r1_name=r1_name,
                r2_name=r2_name,
            )
            m_path = manifest_dir / f"{sid}.manifest"
            write_text_atomic(m_path, m_text)
            webin_manifest_count += 1

        ena_s_path = target_dir / "ena_samples.tsv"
        artifacts["ena_samples"] = {
            "path": str(ena_s_path),
            "sha256": write_text_atomic(
                ena_s_path, pd.DataFrame(ena_sample_rows).to_csv(sep="\t", index=False)
            ),
        }
        ena_r_path = target_dir / "ena_webin_reads.tsv"
        artifacts["ena_webin_reads"] = {
            "path": str(ena_r_path),
            "sha256": write_text_atomic(
                ena_r_path, pd.DataFrame(ena_read_rows).to_csv(sep="\t", index=False)
            ),
        }

    sources: dict[str, dict[str, str]] = {
        "metadata": {"path": str(metadata_path), "sha256": sha256_file(metadata_path)}
    }
    if fastq_dir is not None:
        sources["fastq_dir"] = {"path": str(fastq_dir.resolve()), "sha256": ""}

    summary = {
        "samples_count": n_samples,
        "fastq_files_checksummed": len(checksum_rows),
        "missing_required_count": missing_required_total,
        "invalid_format_count": invalid_format_total,
        "missing_fastq_r1_count": missing_r1,
        "missing_fastq_r2_count": missing_r2,
        "corrupt_or_empty_fastq_count": corrupt_fastqs,
        "invalid_fastq_header_count": bad_header_fastqs,
        "duplicate_fastq_filenames": dup_filenames,
        "orphan_fastq_files": orphan_fastqs,
        "orphan_fastq_count": len(orphan_fastqs),
        "webin_manifests_written": webin_manifest_count,
        "total_issues_count": len(issues),
    }

    out_path = ws.metrics_dir / f"{out_pfx}.json"
    payload: dict[str, Any] = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "prefix": out_pfx,
        "local_only": True,
        "submitted": False,
        "portal": portal,
        "package": package,
        "layout": layout,
        "study_accession": study_accession.strip(),
        "platform": platform,
        "instrument": instrument.strip(),
        "library_strategy": library_strategy,
        "library_source": library_source,
        "library_selection": library_selection,
        "out_dir": str(target_dir),
        "fastq_dir": str(fastq_dir.resolve()) if fastq_dir is not None else None,
        "summary": summary,
        "sources": sources,
        "artifacts": artifacts,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "submission_prepared",
        {
            "run": out_pfx,
            "local_only": True,
            "submitted": False,
            "portal": portal,
            "package": package,
            "layout": layout,
            "summary": summary,
            "sources": sources,
            "artifacts": artifacts,
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        **payload,
    }


def run_submission_verify(
    ws: Workspace,
    *,
    manifest_path: Path | None = None,
    fastq_dir: Path | None = None,
    check_gzip: bool = True,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Re-verify submission TSVs and FASTQ checksums/gzip integrity against a prepared manifest."""
    mpath = manifest_path or (ws.metrics_dir / "submission.json")
    if not mpath.is_file():
        raise SubmissionRefused(f"manifesto de submissão não encontrado: {mpath}")
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SubmissionRefused(f"manifesto de submissão inválido ({exc}): {mpath}") from None
    if not isinstance(manifest, dict) or "artifacts" not in manifest:
        raise SubmissionRefused(f"manifesto de submissão sem campo 'artifacts': {mpath}")

    out_pfx = safe_prefix(prefix, SubmissionRefused) or "submission_verify"
    artifacts_map = manifest.get("artifacts") or {}

    artifact_checks: list[dict[str, Any]] = []
    artifact_mismatches = 0
    for name, info in sorted(artifacts_map.items()):
        if not isinstance(info, dict) or not info.get("path"):
            continue
        p = Path(info["path"])
        exp_sha = str(info.get("sha256") or "")
        if not p.is_file():
            artifact_mismatches += 1
            artifact_checks.append(
                {"artifact": name, "path": str(p), "exists": False, "sha256_match": False}
            )
            continue
        got_sha = sha256_file(p)
        ok = got_sha == exp_sha
        if not ok:
            artifact_mismatches += 1
        artifact_checks.append(
            {
                "artifact": name,
                "path": str(p),
                "exists": True,
                "expected_sha256": exp_sha,
                "actual_sha256": got_sha,
                "sha256_match": ok,
            }
        )

    fq_dir_raw = str(fastq_dir) if fastq_dir is not None else manifest.get("fastq_dir")
    fq_dir_path = Path(fq_dir_raw) if fq_dir_raw else None

    fastq_checks: list[dict[str, Any]] = []
    fastq_missing = 0
    fastq_checksum_mismatches = 0
    fastq_corrupt = 0

    chk_info = artifacts_map.get("fastq_checksums")
    if isinstance(chk_info, dict) and chk_info.get("path") and Path(chk_info["path"]).is_file():
        chk_df = read_tsv(Path(chk_info["path"]), SubmissionRefused)
        if not chk_df.empty:
            if fq_dir_path is None or not fq_dir_path.is_dir():
                raise SubmissionRefused(
                    f"pasta FASTQ não encontrada para verificar checksums: {fq_dir_path}"
                )
            for row in chk_df.itertuples():
                fname = str(row.filename)
                fpath = fq_dir_path / fname
                exp_bytes = int(row.bytes)
                exp_md5 = str(row.md5)
                exp_sha = str(row.sha256)
                if not fpath.is_file():
                    fastq_missing += 1
                    fastq_checks.append(
                        {
                            "sample_name": str(row.sample_name),
                            "filename": fname,
                            "exists": False,
                            "bytes_match": False,
                            "md5_match": False,
                            "sha256_match": False,
                            "gzip_valid": False,
                        }
                    )
                    continue
                got_bytes = int(fpath.stat().st_size)
                got_md5 = md5_file(fpath)
                got_sha = sha256_file(fpath)
                bytes_ok = got_bytes == exp_bytes
                md5_ok = got_md5 == exp_md5
                sha_ok = got_sha == exp_sha
                if not (bytes_ok and md5_ok and sha_ok):
                    fastq_checksum_mismatches += 1
                gz_ok = True
                hdr_ok = True
                if check_gzip:
                    gz_ok, hdr_ok, _ = _check_fastq_integrity(fpath)
                    if not (gz_ok and hdr_ok):
                        fastq_corrupt += 1
                fastq_checks.append(
                    {
                        "sample_name": str(row.sample_name),
                        "filename": fname,
                        "exists": True,
                        "bytes_match": bytes_ok,
                        "md5_match": md5_ok,
                        "sha256_match": sha_ok,
                        "gzip_valid": gz_ok,
                        "fastq_header_ok": hdr_ok,
                    }
                )

    prep_issues = int((manifest.get("summary") or {}).get("total_issues_count") or 0)
    integrity_ok = (
        artifact_mismatches == 0
        and fastq_missing == 0
        and fastq_checksum_mismatches == 0
        and fastq_corrupt == 0
    )

    out_path = ws.metrics_dir / f"{out_pfx}.json"
    payload: dict[str, Any] = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "prefix": out_pfx,
        "manifest_source": {"path": str(mpath), "sha256": sha256_file(mpath)},
        "fastq_dir": str(fq_dir_path) if fq_dir_path is not None else None,
        "check_gzip": bool(check_gzip),
        "integrity_ok": bool(integrity_ok),
        "artifacts_checked": len(artifact_checks),
        "artifact_mismatches": artifact_mismatches,
        "fastqs_checked": len(fastq_checks),
        "fastqs_missing": fastq_missing,
        "fastq_checksum_mismatches": fastq_checksum_mismatches,
        "fastq_corrupt_count": fastq_corrupt,
        "prep_compliance_issues_count": prep_issues,
        "artifact_checks": artifact_checks,
        "fastq_checks": fastq_checks,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "submission_verified",
        {
            "run": out_pfx,
            "manifest_source": payload["manifest_source"],
            "integrity_ok": bool(integrity_ok),
            "artifacts_checked": len(artifact_checks),
            "artifact_mismatches": artifact_mismatches,
            "fastqs_checked": len(fastq_checks),
            "fastqs_missing": fastq_missing,
            "fastq_checksum_mismatches": fastq_checksum_mismatches,
            "fastq_corrupt_count": fastq_corrupt,
            "prep_compliance_issues_count": prep_issues,
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        **payload,
    }
