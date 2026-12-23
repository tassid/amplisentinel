"""Biological sample metadata validator (QIIME 2 and MIxS/MIMARKS checks).

`amplisentinel validate-metadata` inspects a tab-separated metadata table
without altering it, checking:
- Sample ID structure, duplicates, and QIIME 2 / nf-core character rules.
- Optional `#q2:types` comment directive validity.
- Missing value token consistency (`""`, `NA`, `N/A`, `null`, etc.).
- Mixed unit suffixes within numeric-like columns (e.g. `um` vs `mm`).
- Text in a column of numbers (e.g. `7,5` next to `7.1`), and values or sample IDs
  that differ only in capital letters or spaces (e.g. `Control` and `control`).
- How QIIME 2 reads the file: the name of the ID column and the type of each column.
- MIxS/MIMARKS required fields and format patterns (`collection_date`,
  `lat_lon`, ENVO CURIEs, `ph` range).
- Optional cross-checks against a FASTQ folder or abundance table.

Reports literal counts and findings only; never edits or invents values.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .common import (
    _open_text,
    input_file_error_message,
    read_labeled_tsv,
    sha256_file,
    utc_iso,
    write_json_atomic,
)
from .fastq_names import fastq_stem, match_samples, split_mate
from .mixs_checks import DECLARED_MISSING, ONTOLOGY_RE, parse_lat_lon, validate_iso_date
from .workspace import Workspace

SAMPLE_ID_CANDIDATES = ("sample-id", "sample_id", "sample", "id", "#sampleid", "feature-id")
VALID_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
ISO_DATE_RE = re.compile(
    r"^\d{4}(-\d{2}(-\d{2}(T\d{2}:\d{2}(:\d{2})?(Z|[+-]\d{2}:?\d{2})?)?)?)?"
    r"(/\d{4}(-\d{2}(-\d{2})?)?)?$"
)
# Names of the first column that QIIME 2 accepts (qiime2.metadata, release 2026.4)
QIIME2_ID_HEADERS = {"id", "sampleid", "sample id", "sample-id", "featureid", "feature id", "feature-id"}
QIIME2_ID_HEADERS_EXACT = {"#SampleID", "#Sample ID", "#OTUID", "#OTU ID", "sample_name"}
_NUMBER_RE = re.compile(r"^[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?$")
NUM_UNIT_RE = re.compile(r"^\s*-?[0-9]+(?:[.,][0-9]+)?\s*([A-Za-zµμ%/_-]+)\s*$")

MISSING_TOKENS_MAP: dict[str, str] = {
    "": "empty",
    "na": "NA",
    "n/a": "N/A",
    "nan": "NaN",
    "none": "None",
    "null": "null",
    **{term: term for term in DECLARED_MISSING},
}

MIXS_PACKAGES: dict[str, tuple[str, ...]] = {
    "none": (),
    "mimarks-survey": (
        "collection_date",
        "geo_loc_name",
        "lat_lon",
        "env_broad_scale",
        "env_local_scale",
        "env_medium",
        "target_gene",
        "pcr_primers",
    ),
    "mimarks-soil": (
        "collection_date",
        "geo_loc_name",
        "lat_lon",
        "env_broad_scale",
        "env_local_scale",
        "env_medium",
        "target_gene",
        "pcr_primers",
        "depth",
        "elev",
        "ph",
        "tot_org_carb",
        "tot_nitro",
    ),
    "mimarks-human": (
        "collection_date",
        "geo_loc_name",
        "env_broad_scale",
        "env_local_scale",
        "env_medium",
        "host_subject_id",
        "host_age",
        "host_sex",
        "host_body_site",
    ),
}


class MetadataRefused(Exception):
    """Metadata validation could not start."""


def _is_missing(val: str) -> str | None:
    low = val.strip().lower()
    return MISSING_TOKENS_MAP.get(low)


def _valid_date(val: str) -> bool:
    """ISO 8601 shape and a day that exists in the calendar."""
    return bool(ISO_DATE_RE.match(val)) and validate_iso_date(val)


def _spelled_differently(values: list[str]) -> dict[str, dict[str, int]]:
    """Values that are equal once capital letters and extra spaces are ignored, each spelling with its count."""
    groups: dict[str, Counter] = {}
    for value in values:
        groups.setdefault(" ".join(value.split()).casefold(), Counter())[value] += 1
    return {key: dict(sorted(c.items())) for key, c in sorted(groups.items()) if len(c) > 1}


def _fastq_sample_ids(fastq_dir: Path, meta_ids: set[str]) -> set[str]:
    """Samples of the folder: the metadata ID when a file fits one, else the sample its name writes."""
    if not fastq_dir.is_dir():
        raise MetadataRefused(f"pasta de FASTQ não encontrada: {fastq_dir}")
    names = [p.name for p in fastq_dir.iterdir() if p.is_file()]
    matched, orphans = match_samples(names, meta_ids)
    found = {sid for sid, files in matched.items() if files.r1 or files.r2}
    return found | {split_mate(fastq_stem(n))[0] for n in orphans}


def _table_sample_ids(table_path: Path, meta_ids: set[str]) -> set[str]:
    if not table_path.exists():
        raise MetadataRefused(f"tabela não encontrada: {table_path}")
    tdf = read_labeled_tsv(table_path, MetadataRefused, index=True)
    cols = {str(c) for c in tdf.columns}
    rows = {str(r) for r in tdf.index}
    return cols if len(cols & meta_ids) >= len(rows & meta_ids) else rows


def validate_metadata_file(
    metadata_path: Path,
    *,
    mixs_package: str = "none",
    required_cols: list[str] | None = None,
    fastq_dir: Path | None = None,
    table_path: Path | None = None,
) -> dict[str, Any]:
    """Inspect a metadata TSV file and return structured factual findings."""
    if not metadata_path.exists():
        raise MetadataRefused(f"arquivo de metadados não encontrado: {metadata_path}")
    if mixs_package not in MIXS_PACKAGES:
        raise MetadataRefused(
            f"pacote MIxS desconhecido: {mixs_package}; aceitos: {', '.join(MIXS_PACKAGES)}"
        )

    try:
        with _open_text(metadata_path) as fh:
            raw_rows = list(csv.reader(fh, delimiter="\t"))
    except UnicodeDecodeError as exc:
        raise MetadataRefused(input_file_error_message(metadata_path, exc)) from None

    if not raw_rows:
        raise MetadataRefused("arquivo de metadados vazio")

    header = raw_rows[0]
    if not header:
        raise MetadataRefused("cabeçalho vazio nos metadados")

    issues: list[dict[str, Any]] = []

    def _add_issue(code: str, column: str | None, detail: str, **extra: Any) -> None:
        issues.append({"code": code, "column": column, "detail": detail, **extra})

    # Header checks: duplicates & whitespace
    col_counts = Counter(header)
    for col, cnt in sorted(col_counts.items()):
        if cnt > 1:
            _add_issue("duplicate_column", col, f"coluna repetida {cnt} vezes")
    for col in header:
        if col != col.strip():
            _add_issue("header_whitespace", col, "espaço em branco no início ou fim do cabeçalho")

    # Identify sample ID column
    id_col_idx = 0
    for idx, col in enumerate(header):
        if col.strip().lower() in SAMPLE_ID_CANDIDATES:
            id_col_idx = idx
            break
    id_col_name = header[id_col_idx]

    # Parse optional #q2:types row and comment rows
    q2_types: dict[str, str] = {}
    data_rows: list[tuple[int, list[str]]] = []
    for line_no, row in enumerate(raw_rows[1:], start=2):
        if not row or all(cell.strip() == "" for cell in row):
            continue
        first = row[0].strip()
        if first.lower() == "#q2:types":
            for c_idx, col in enumerate(header):
                if c_idx == id_col_idx:
                    continue
                tval = row[c_idx].strip().lower() if c_idx < len(row) else ""
                q2_types[col] = tval
                if tval and tval not in ("categorical", "numeric"):
                    _add_issue("invalid_q2_type", col, f"tipo #q2:types inválido: '{tval}'", line=line_no)
            continue
        if first.startswith("#"):
            continue
        data_rows.append((line_no, row))

    if not data_rows:
        raise MetadataRefused("nenhuma linha de amostra encontrada nos metadados")

    # Check row widths, sample IDs, whitespace, missingness, and unit suffixes
    sample_ids: list[str] = []
    seen_ids: dict[str, list[int]] = {}
    missing_tokens_by_col: dict[str, Counter] = {c: Counter() for c in header}
    unit_suffixes_by_col: dict[str, Counter] = {c: Counter() for c in header}
    whitespace_cells_by_col: dict[str, int] = {c: 0 for c in header}
    values_by_col: dict[str, list[tuple[int, str]]] = {c: [] for c in header}

    for line_no, row in data_rows:
        if len(row) != len(header):
            _add_issue(
                "row_width_mismatch",
                None,
                f"linha {line_no} tem {len(row)} colunas, cabeçalho tem {len(header)}",
                line=line_no,
            )
        sid = row[id_col_idx].strip() if id_col_idx < len(row) else ""
        if not sid:
            _add_issue("empty_sample_id", id_col_name, f"ID de amostra vazio na linha {line_no}", line=line_no)
        else:
            sample_ids.append(sid)
            seen_ids.setdefault(sid, []).append(line_no)
            if not VALID_ID_RE.match(sid):
                _add_issue(
                    "invalid_sample_id_chars",
                    id_col_name,
                    f"ID '{sid}' contém caracteres fora de [A-Za-z0-9._-]",
                    line=line_no,
                    sample=sid,
                )

        for c_idx, col in enumerate(header):
            val = row[c_idx] if c_idx < len(row) else ""
            if val != val.strip():
                whitespace_cells_by_col[col] += 1
            m_tok = _is_missing(val)
            if m_tok is not None:
                missing_tokens_by_col[col][m_tok] += 1
            else:
                stripped = val.strip()
                values_by_col[col].append((line_no, stripped))
                m_unit = NUM_UNIT_RE.match(stripped)
                if m_unit:
                    unit_suffixes_by_col[col][m_unit.group(1)] += 1

    # Report duplicates
    duplicate_ids = {sid: lines for sid, lines in seen_ids.items() if len(lines) > 1}
    for sid, lines in sorted(duplicate_ids.items()):
        _add_issue("duplicate_sample_id", id_col_name, f"ID '{sid}' repetido nas linhas {lines}", sample=sid)

    # Report whitespace cells, mixed missingness tokens, and mixed units
    for col in header:
        if whitespace_cells_by_col[col] > 0:
            _add_issue(
                "cell_whitespace",
                col,
                f"{whitespace_cells_by_col[col]} células com espaços no início ou fim",
                count=whitespace_cells_by_col[col],
            )
        mtoks = dict(missing_tokens_by_col[col])
        if len(mtoks) > 1:
            _add_issue(
                "mixed_missing_tokens",
                col,
                f"múltiplas codificações de ausência na coluna: {mtoks}",
                tokens=mtoks,
            )
        units = dict(unit_suffixes_by_col[col])
        if len(units) > 1:
            _add_issue(
                "mixed_units",
                col,
                f"múltiplas unidades na mesma coluna: {units}",
                units=units,
            )

    # Text among numbers, spelling variants, and the type QIIME 2 gives to each column
    columns_read_as: dict[str, str] = {}
    for col in header:
        variants = _spelled_differently([v for _, v in values_by_col[col]])
        if variants:
            shown = "; ".join(", ".join(f"'{v}' ({n})" for v, n in group.items()) for group in list(variants.values())[:5])
            _add_issue(
                "sample_ids_differ_only_in_case" if col == id_col_name else "values_differ_only_in_case_or_spaces",
                col,
                f"escritas diferentes do mesmo texto: {shown}",
                variants=variants,
            )
        if col == id_col_name:
            continue
        declared = q2_types.get(col)
        text = [(ln, v) for ln, v in values_by_col[col] if not _NUMBER_RE.match(v)]
        numbers = len(values_by_col[col]) - len(text)
        absent = {t: n for t, n in missing_tokens_by_col[col].items() if t != "empty"}
        if text and (declared == "numeric" or (declared != "categorical" and numbers >= len(text))):
            shown = ", ".join(f"'{v}' (linha {ln})" for ln, v in text[:5])
            _add_issue(
                "text_among_numbers",
                col,
                f"{numbers} números e {len(text)} células que não são número: {shown}",
                cells=[{"line": ln, "value": v} for ln, v in text[:20]],
            )
        elif numbers and not text and absent and declared != "categorical":
            _add_issue(
                "missing_token_in_numeric_column",
                col,
                f"coluna de números com ausência escrita como texto: {', '.join(f'{t} ({n})' for t, n in absent.items())}; o QIIME 2 só lê a célula vazia como ausente",
                tokens=absent,
            )
        columns_read_as[col] = "categorical" if text or absent or declared == "categorical" else "numeric"

    # Required columns and MIxS package fields
    header_lower_map = {c.strip().lower(): c for c in header}
    mixs_fields = list(MIXS_PACKAGES[mixs_package])
    req_list = list(dict.fromkeys([*(required_cols or []), *mixs_fields]))

    mixs_coverage: dict[str, dict[str, Any]] = {}
    for req in req_list:
        actual = header_lower_map.get(req.lower())
        is_mixs = req in mixs_fields
        if actual is None:
            _add_issue(
                "missing_mixs_column" if is_mixs else "missing_required_column",
                req,
                f"coluna obrigatória '{req}' ausente",
            )
            if is_mixs:
                mixs_coverage[req] = {"present": False, "filled": 0, "missing": len(data_rows)}
        else:
            miss_n = sum(missing_tokens_by_col[actual].values())
            filled_n = len(data_rows) - miss_n
            if is_mixs:
                mixs_coverage[req] = {"present": True, "filled": filled_n, "missing": miss_n}
            if miss_n > 0:
                _add_issue(
                    "missing_values_in_required_column",
                    actual,
                    f"{miss_n} de {len(data_rows)} amostras sem valor em '{actual}'",
                    missing_count=miss_n,
                )

    # MIxS format checks on present columns (regardless of package if column exists)
    if "collection_date" in header_lower_map:
        col = header_lower_map["collection_date"]
        bad_dates = [ln for ln, v in values_by_col[col] if not _valid_date(v)]
        if bad_dates:
            _add_issue(
                "invalid_collection_date",
                col,
                f"{len(bad_dates)} datas fora do formato ISO 8601 ou que não existem no calendário",
                lines=bad_dates[:20],
            )

    if "lat_lon" in header_lower_map:
        col = header_lower_map["lat_lon"]
        bad_ll = [ln for ln, v in values_by_col[col] if not parse_lat_lon(v)[0]]
        if bad_ll:
            _add_issue("invalid_lat_lon", col, f"{len(bad_ll)} coordenadas inválidas ou fora do intervalo", lines=bad_ll[:20])

    for envo_col in ("env_broad_scale", "env_local_scale", "env_medium"):
        if envo_col in header_lower_map:
            col = header_lower_map[envo_col]
            no_envo = [ln for ln, v in values_by_col[col] if not ONTOLOGY_RE.search(v)]
            if no_envo:
                _add_issue(
                    "missing_envo_curie",
                    col,
                    f"{len(no_envo)} valores sem identificador de ontologia (ENVO:00000000, UBERON:0000000)",
                    lines=no_envo[:20],
                )

    if "ph" in header_lower_map:
        col = header_lower_map["ph"]
        bad_ph: list[int] = []
        for ln, v in values_by_col[col]:
            try:
                num = float(v.replace(",", "."))
                if not (0.0 <= num <= 14.0):
                    bad_ph.append(ln)
            except ValueError:
                bad_ph.append(ln)
        if bad_ph:
            _add_issue("invalid_ph_value", col, f"{len(bad_ph)} valores de pH não numéricos ou fora de [0, 14]", lines=bad_ph[:20])

    # Optional cross-checks against FASTQ directory and/or abundance table
    meta_id_set = set(sample_ids)
    cross_checks: dict[str, Any] = {}
    if fastq_dir is not None:
        fq_ids = _fastq_sample_ids(fastq_dir, meta_id_set)
        in_meta_only = sorted(meta_id_set - fq_ids)
        in_fq_only = sorted(fq_ids - meta_id_set)
        cross_checks["fastq"] = {
            "fastq_dir": str(fastq_dir),
            "matched": len(meta_id_set & fq_ids),
            "in_metadata_only": in_meta_only,
            "in_fastq_only": in_fq_only,
        }
        if in_meta_only:
            _add_issue("metadata_samples_missing_fastq", id_col_name, f"{len(in_meta_only)} amostras sem FASTQ correspondente", samples=in_meta_only[:20])
        if in_fq_only:
            _add_issue("fastq_samples_missing_metadata", id_col_name, f"{len(in_fq_only)} FASTQs ausentes nos metadados", samples=in_fq_only[:20])

    if table_path is not None:
        tbl_ids = _table_sample_ids(table_path, meta_id_set)
        in_meta_only = sorted(meta_id_set - tbl_ids)
        in_tbl_only = sorted(tbl_ids - meta_id_set)
        cross_checks["table"] = {
            "table_path": str(table_path),
            "table_sha256": sha256_file(table_path),
            "matched": len(meta_id_set & tbl_ids),
            "in_metadata_only": in_meta_only,
            "in_table_only": in_tbl_only,
        }
        if in_meta_only:
            _add_issue("metadata_samples_missing_in_table", id_col_name, f"{len(in_meta_only)} amostras dos metadados ausentes na tabela", samples=in_meta_only[:20])
        if in_tbl_only:
            _add_issue("table_samples_missing_in_metadata", id_col_name, f"{len(in_tbl_only)} amostras da tabela ausentes nos metadados", samples=in_tbl_only[:20])

    column_summary = {
        col: {
            "non_missing": len(values_by_col[col]),
            "missing": sum(missing_tokens_by_col[col].values()),
            "missing_tokens": dict(missing_tokens_by_col[col]),
            "unique_non_missing": len({v for _, v in values_by_col[col]}),
            "q2_type": q2_types.get(col),
        }
        for col in header
    }

    counts_by_code = dict(Counter(i["code"] for i in issues))
    return {
        "id_column": id_col_name,
        "rows": len(data_rows),
        "unique_sample_ids": len(meta_id_set),
        "duplicate_sample_ids": duplicate_ids,
        "columns_count": len(header),
        "columns": header,
        "qiime2": {
            "id_column_accepted": id_col_idx == 0
            and (id_col_name.strip().lower() in QIIME2_ID_HEADERS or id_col_name.strip() in QIIME2_ID_HEADERS_EXACT),
            "columns_read_as": columns_read_as,
        },
        "mixs_package": mixs_package,
        "mixs_coverage": mixs_coverage,
        "cross_checks": cross_checks,
        "column_summary": column_summary,
        "issues_count": len(issues),
        "issue_counts_by_code": counts_by_code,
        "issues": issues,
    }


def run_validate_metadata(
    ws: Workspace,
    *,
    metadata_path: Path,
    mixs_package: str = "none",
    required_cols: list[str] | None = None,
    fastq_dir: Path | None = None,
    table_path: Path | None = None,
) -> dict[str, Any]:
    """Validate metadata in a workspace, write atomic JSON, and log to ledger."""
    res = validate_metadata_file(
        metadata_path,
        mixs_package=mixs_package,
        required_cols=required_cols,
        fastq_dir=fastq_dir,
        table_path=table_path,
    )
    source = {"path": str(metadata_path), "sha256": sha256_file(metadata_path)}
    out_path = ws.metrics_dir / "metadata_validation.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "source": source,
        **res,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "metadata_validated",
        {
            "run": "metadata",
            "source": source,
            "rows": res["rows"],
            "columns_count": res["columns_count"],
            "mixs_package": mixs_package,
            "issues_count": res["issues_count"],
            "issue_counts_by_code": res["issue_counts_by_code"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        "source": source,
        **res,
    }
