"""FASTQ primer, adapter, orientation, and read-through inspector.

`amplisentinel primers <RUN>` scans FASTQ/FASTQ.gz files for a run (or an
explicit `--fastq-dir`), counting IUPAC-aware matches for:
- Declared primers from `config/runs.yaml` (or `--forward`/`--reverse`) at the
  5' start window, anywhere in the read, and as 3' reverse-complement
  read-through.
- A built-in catalog of standard 16S/ITS/18S primers and Illumina adapters.

Values are compared only against thresholds written in `config/rules.yaml`
(`primers.found_pct_min` / `primers.found_pct_max`). Numbers only, no opinions.
"""

from __future__ import annotations

import gzip
import re
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .common import sha256_file, utc_iso, write_json_atomic
from .measure import _eval_rule
from .rules import load_rules
from .runs import RunConfig
from .samplesheet import SamplesheetError, own_fastq_files, resolve_path
from .workspace import Workspace

IUPAC_BASES: dict[str, str] = {
    "A": "A",
    "C": "C",
    "G": "G",
    "T": "T",
    "U": "T",
    "R": "AG",
    "Y": "CT",
    "S": "GC",
    "W": "AT",
    "K": "GT",
    "M": "AC",
    "B": "CGT",
    "D": "AGT",
    "H": "ACT",
    "V": "ACG",
    "N": "ACGTN",
}

IUPAC_COMPLEMENT: dict[str, str] = {
    "A": "T",
    "T": "A",
    "U": "A",
    "C": "G",
    "G": "C",
    "R": "Y",
    "Y": "R",
    "S": "S",
    "W": "W",
    "K": "M",
    "M": "K",
    "B": "V",
    "V": "B",
    "D": "H",
    "H": "D",
    "N": "N",
}

STANDARD_PRIMERS: list[dict[str, str]] = [
    {"name": "515F_Parada", "region": "16S_V4", "direction": "forward", "seq": "GTGYCAGCMGCCGCGGTAA"},
    {"name": "806R_Apprill", "region": "16S_V4", "direction": "reverse", "seq": "GGACTACNVGGGTWTCTAAT"},
    {"name": "341F_Klindworth", "region": "16S_V3-V4", "direction": "forward", "seq": "CCTACGGGNGGCWGCAG"},
    {"name": "805R_Klindworth", "region": "16S_V3-V4", "direction": "reverse", "seq": "GACTACHVGGGTATCTAATCC"},
    {"name": "27F_16S", "region": "16S_V1-V3", "direction": "forward", "seq": "AGAGTTTGATCMTGGCTCAG"},
    {"name": "534R_16S", "region": "16S_V1-V3", "direction": "reverse", "seq": "ATTACCGCGGCTGCTGG"},
    {"name": "926R_Quince", "region": "16S_V4-V5", "direction": "reverse", "seq": "CCGYCAATTYMTTTRAGTTT"},
    {"name": "1492R_16S", "region": "16S_V1-V9", "direction": "reverse", "seq": "TACGGYTACCTTGTTACGACTT"},
    {"name": "ITS1F", "region": "ITS1", "direction": "forward", "seq": "CTTGGTCATTTAGAGGAAGTAA"},
    {"name": "ITS2", "region": "ITS1", "direction": "reverse", "seq": "GCTGCGTTCTTCATCGATGC"},
    {"name": "fITS7", "region": "ITS2", "direction": "forward", "seq": "GTGARTCATCGAATCTTTG"},
    {"name": "ITS4", "region": "ITS2", "direction": "reverse", "seq": "TCCTCCGCTTATTGATATGC"},
    {"name": "1391F_18S", "region": "18S_V9", "direction": "forward", "seq": "GTACACACCGCCCGTC"},
    {"name": "EukBr_18S", "region": "18S_V9", "direction": "reverse", "seq": "TGATCCTTCTGCAGGTTCACCTAC"},
]

STANDARD_ADAPTERS: list[dict[str, str]] = [
    {"name": "Nextera_Transposase_R1", "seq": "TCGTCGGCAGCGTCAGATGTGTATAAGAGACAG"},
    {"name": "Nextera_Transposase_R2", "seq": "GTCTCGTGGGCTCGGAGATGTGTATAAGAGACAG"},
    {"name": "Illumina_TruSeq_Universal", "seq": "AGATCGGAAGAGCACACGTCTGAACTCCAGTCA"},
    {"name": "Illumina_TruSeq_R2", "seq": "AGATCGGAAGAGCGTCGTGTAGGGAAAGAGTGT"},
]

_R1_RE = re.compile(r"(_1|_R1)(_001)?\.f(ast)?q(\.gz)?$", re.IGNORECASE)
_R2_RE = re.compile(r"(_2|_R2)(_001)?\.f(ast)?q(\.gz)?$", re.IGNORECASE)
_FASTQ_EXTS = (".fastq", ".fq", ".fastq.gz", ".fq.gz")


class PrimersRefused(Exception):
    """Primer inspection could not start."""


def normalize_iupac(seq: str) -> str:
    cleaned = seq.strip().upper().replace(" ", "")
    if not cleaned:
        raise PrimersRefused("sequência de primer vazia")
    invalid = sorted({c for c in cleaned if c not in IUPAC_BASES})
    if invalid:
        raise PrimersRefused(f"caracteres IUPAC inválidos no primer '{seq}': {invalid}")
    return cleaned


def reverse_complement(seq: str) -> str:
    norm = normalize_iupac(seq)
    return "".join(IUPAC_COMPLEMENT[c] for c in reversed(norm))


def iupac_match_window(read: str, pattern: str, *, max_mismatches: int) -> bool:
    """Return True if IUPAC `pattern` aligns inside `read` with <= max_mismatches."""
    plen = len(pattern)
    rlen = len(read)
    if plen == 0 or rlen < plen:
        return False
    allowed = [IUPAC_BASES[c] for c in pattern]
    limit = rlen - plen + 1
    for offset in range(limit):
        mm = 0
        for i in range(plen):
            base = read[offset + i]
            if base not in allowed[i]:
                mm += 1
                if mm > max_mismatches:
                    break
        if mm <= max_mismatches:
            return True
    return False


def iter_fastq_records(path: Path, *, max_reads: int | None = None) -> Iterator[tuple[str, str]]:
    """Yield (sequence, quality) pairs from a FASTQ or FASTQ.gz file."""
    opener = gzip.open if path.name.endswith(".gz") else open
    count = 0
    try:
        with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
            while max_reads is None or count < max_reads:
                header = fh.readline()
                seq = fh.readline().strip().upper()
                plus = fh.readline()
                qual = fh.readline()
                # A read trimmed down to nothing is still a read; only the end of the file stops here.
                if not header or not plus or (seq and not qual.strip()):
                    break
                yield seq, qual.strip()
                count += 1
    except (gzip.BadGzipFile, zlib.error, EOFError):
        raise PrimersRefused(f"arquivo .gz corrompido ou incompleto: {path}") from None


def _detect_mate(name: str) -> str:
    if _R1_RE.search(name):
        return "R1"
    if _R2_RE.search(name):
        return "R2"
    return "SE"


def _discover_fastq_files(fastq_dir: Path) -> list[Path]:
    if not fastq_dir.exists() or not fastq_dir.is_dir():
        raise PrimersRefused(f"pasta de FASTQ não encontrada: {fastq_dir}")
    files = sorted(
        p for p in fastq_dir.iterdir()
        if p.is_file() and any(p.name.lower().endswith(ext) for ext in _FASTQ_EXTS)
    )
    if not files:
        raise PrimersRefused(f"nenhum arquivo FASTQ encontrado em {fastq_dir}")
    return files


def own_files(ws: Workspace, rc: RunConfig) -> dict[Path, str]:
    """FASTQ files declared in the researcher's sample sheet, with the mate of each one."""
    try:
        files = own_fastq_files(ws.root, rc.samplesheet or "")
    except SamplesheetError as exc:
        raise PrimersRefused(str(exc)) from None
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise PrimersRefused(f"arquivos da samplesheet não encontrados: {', '.join(missing)}")
    if not files:
        raise PrimersRefused(f"nenhuma coluna fastq_1 ou fastq_2 em {rc.samplesheet}")
    return files


def inspect_fastq_primers(
    fastq_files: list[Path],
    *,
    forward_primer: str | None = None,
    reverse_primer: str | None = None,
    max_reads: int = 2000,
    max_error_rate: float = 0.1,
    start_window: int = 35,
    scan_catalog: bool = True,
    mates: dict[Path, str] | None = None,
) -> dict[str, Any]:
    """Inspect FASTQ files for declared primers, read-through, catalog primers, and adapters.

    `mates` gives R1, R2 or SE per file; without it the file name decides.
    """
    if max_reads < 1:
        raise PrimersRefused("max_reads precisa ser >= 1")
    if not (0.0 <= max_error_rate <= 0.5):
        raise PrimersRefused("max_error_rate precisa estar entre 0.0 e 0.5")
    if start_window < 1:
        raise PrimersRefused("start_window precisa ser >= 1")

    fwd_norm = normalize_iupac(forward_primer) if forward_primer else None
    rev_norm = normalize_iupac(reverse_primer) if reverse_primer else None
    fwd_rc = reverse_complement(fwd_norm) if fwd_norm else None
    rev_rc = reverse_complement(rev_norm) if rev_norm else None

    fwd_mm = int(len(fwd_norm) * max_error_rate) if fwd_norm else 0
    rev_mm = int(len(rev_norm) * max_error_rate) if rev_norm else 0

    catalog_entries = [
        {**item, "mm": int(len(item["seq"]) * max_error_rate)}
        for item in STANDARD_PRIMERS
    ] if scan_catalog else []
    adapter_entries = [
        {**item, "mm": int(len(item["seq"]) * max_error_rate)}
        for item in STANDARD_ADAPTERS
    ] if scan_catalog else []

    per_file: list[dict[str, Any]] = []
    total_reads_all = 0
    total_declared_hits_5prime = 0
    total_declared_eligible_reads = 0
    catalog_totals: dict[str, int] = {e["name"]: 0 for e in catalog_entries}
    adapter_totals: dict[str, int] = {e["name"]: 0 for e in adapter_entries}

    for path in fastq_files:
        mate = mates[path] if mates else _detect_mate(path.name)
        reads_checked = 0
        fwd_5p = 0
        fwd_any = 0
        rev_5p = 0
        rev_any = 0
        readthrough_rev_rc = 0
        readthrough_fwd_rc = 0
        file_cat: dict[str, int] = {e["name"]: 0 for e in catalog_entries}
        file_adp: dict[str, int] = {e["name"]: 0 for e in adapter_entries}

        for seq, _ in iter_fastq_records(path, max_reads=max_reads):
            reads_checked += 1
            head = seq[: max(start_window, len(fwd_norm or ""), len(rev_norm or ""))]
            if fwd_norm:
                if iupac_match_window(head, fwd_norm, max_mismatches=fwd_mm):
                    fwd_5p += 1
                    fwd_any += 1
                elif iupac_match_window(seq, fwd_norm, max_mismatches=fwd_mm):
                    fwd_any += 1
                if fwd_rc and iupac_match_window(seq, fwd_rc, max_mismatches=fwd_mm):
                    readthrough_fwd_rc += 1
            if rev_norm:
                if iupac_match_window(head, rev_norm, max_mismatches=rev_mm):
                    rev_5p += 1
                    rev_any += 1
                elif iupac_match_window(seq, rev_norm, max_mismatches=rev_mm):
                    rev_any += 1
                if rev_rc and iupac_match_window(seq, rev_rc, max_mismatches=rev_mm):
                    readthrough_rev_rc += 1

            for entry in catalog_entries:
                win = seq[: max(start_window, len(entry["seq"]))]
                if iupac_match_window(win, entry["seq"], max_mismatches=entry["mm"]):
                    file_cat[entry["name"]] += 1
            for adp in adapter_entries:
                # Match 16-bp prefix of adapter anywhere in the read for speed and sensitivity
                probe = adp["seq"][:16]
                if iupac_match_window(seq, probe, max_mismatches=min(1, adp["mm"])):
                    file_adp[adp["name"]] += 1

        total_reads_all += reads_checked
        for k, v in file_cat.items():
            catalog_totals[k] += v
        for k, v in file_adp.items():
            adapter_totals[k] += v

        expected_hits = 0
        if reads_checked > 0:
            if mate == "R1" and fwd_norm:
                expected_hits = fwd_5p
                total_declared_hits_5prime += fwd_5p
                total_declared_eligible_reads += reads_checked
            elif mate == "R2" and rev_norm:
                expected_hits = rev_5p
                total_declared_hits_5prime += rev_5p
                total_declared_eligible_reads += reads_checked
            elif mate == "SE" and (fwd_norm or rev_norm):
                expected_hits = max(fwd_5p, rev_5p)
                total_declared_hits_5prime += expected_hits
                total_declared_eligible_reads += reads_checked

        def _pct(count: int, denom: int = reads_checked) -> float:
            return round(100.0 * count / denom, 4) if denom > 0 else 0.0

        per_file.append(
            {
                "file": path.name,
                "path": str(path),
                "sha256": sha256_file(path),
                "mate": mate,
                "reads_checked": reads_checked,
                "declared": {
                    "forward_5prime_hits": fwd_5p,
                    "forward_5prime_pct": _pct(fwd_5p),
                    "forward_anywhere_hits": fwd_any,
                    "forward_anywhere_pct": _pct(fwd_any),
                    "reverse_5prime_hits": rev_5p,
                    "reverse_5prime_pct": _pct(rev_5p),
                    "reverse_anywhere_hits": rev_any,
                    "reverse_anywhere_pct": _pct(rev_any),
                    "expected_mate_5prime_pct": _pct(expected_hits),
                    "readthrough_rev_rc_hits": readthrough_rev_rc,
                    "readthrough_rev_rc_pct": _pct(readthrough_rev_rc),
                    "readthrough_fwd_rc_hits": readthrough_fwd_rc,
                    "readthrough_fwd_rc_pct": _pct(readthrough_fwd_rc),
                },
                "catalog_hits": {
                    k: {"hits": v, "pct": _pct(v)}
                    for k, v in file_cat.items()
                    if v > 0
                },
                "adapter_hits": {
                    k: {"hits": v, "pct": _pct(v)}
                    for k, v in file_adp.items()
                    if v > 0
                },
            }
        )

    found_pct = (
        round(100.0 * total_declared_hits_5prime / total_declared_eligible_reads, 4)
        if total_declared_eligible_reads > 0
        else None
    )

    catalog_summary = [
        {
            "name": e["name"],
            "region": e["region"],
            "direction": e["direction"],
            "seq": e["seq"],
            "hits": catalog_totals[e["name"]],
            "pct": round(100.0 * catalog_totals[e["name"]] / total_reads_all, 4) if total_reads_all else 0.0,
        }
        for e in catalog_entries
        if catalog_totals[e["name"]] > 0
    ]
    catalog_summary.sort(key=lambda r: (-r["hits"], r["name"]))

    adapter_summary = [
        {
            "name": e["name"],
            "seq": e["seq"],
            "hits": adapter_totals[e["name"]],
            "pct": round(100.0 * adapter_totals[e["name"]] / total_reads_all, 4) if total_reads_all else 0.0,
        }
        for e in adapter_entries
        if adapter_totals[e["name"]] > 0
    ]
    adapter_summary.sort(key=lambda r: (-r["hits"], r["name"]))

    return {
        "files_checked": len(per_file),
        "total_reads_checked": total_reads_all,
        "max_reads_per_file": max_reads,
        "max_error_rate": max_error_rate,
        "start_window": start_window,
        "declared_primers": {
            "forward": fwd_norm,
            "reverse": rev_norm,
            "forward_rc": fwd_rc,
            "reverse_rc": rev_rc,
            "found_pct": found_pct,
        },
        "catalog_summary": catalog_summary,
        "adapter_summary": adapter_summary,
        "files": per_file,
    }


def run_primers(
    ws: Workspace,
    run: str,
    *,
    fastq_dir: Path | None = None,
    forward_primer: str | None = None,
    reverse_primer: str | None = None,
    max_reads: int = 2000,
    max_error_rate: float = 0.1,
    start_window: int = 35,
    scan_catalog: bool = True,
) -> dict[str, Any]:
    """Inspect FASTQ primers for a workspace run, evaluate rules, and append ledger event."""
    runs = ws.runs()
    rc = runs.get(run)
    if fastq_dir is None:
        if rc is None:
            raise PrimersRefused(f"corrida desconhecida neste workspace: {run}")
        target_dir = ws.root / "runs" / run / "fastq"
        if rc.samplesheet:
            target_dir = resolve_path(ws.root, rc.samplesheet)
    else:
        target_dir = fastq_dir

    fwd = forward_primer if forward_primer is not None else (rc.primers.forward if rc else None)
    rev = reverse_primer if reverse_primer is not None else (rc.primers.reverse if rc else None)

    mates = own_files(ws, rc) if fastq_dir is None and rc is not None and rc.samplesheet else None
    fastq_files = list(mates) if mates else _discover_fastq_files(target_dir)
    result = inspect_fastq_primers(
        fastq_files,
        forward_primer=fwd,
        reverse_primer=rev,
        max_reads=max_reads,
        max_error_rate=max_error_rate,
        start_window=start_window,
        scan_catalog=scan_catalog,
        mates=mates,
    )

    rules = load_rules(ws.rules_file)
    found_pct = result["declared_primers"]["found_pct"]
    rule_eval: dict[str, Any] = {"metric": "primers.found_pct", "value": found_pct, "rule": None, "result": "no_rule"}
    if found_pct is not None:
        rule_ref, verdict = _eval_rule("primers.found_pct", found_pct, rules)
        rule_eval = {"metric": "primers.found_pct", "value": found_pct, "rule": rule_ref, "result": verdict}

    out_path = ws.metrics_dir / f"primers_{run}.json"
    payload = {
        "workspace": ws.name,
        "run": run,
        "generated_at": utc_iso(),
        "fastq_dir": str(target_dir),
        "declared_region": rc.region if rc else None,
        "rule_evaluation": rule_eval,
        "rules_source": (
            {"path": str(ws.rules_file), "sha256": sha256_file(ws.rules_file)}
            if ws.rules_file.exists()
            else None
        ),
        **result,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "primers_inspected",
        {
            "run": run,
            "fastq_dir": str(target_dir),
            "files_checked": result["files_checked"],
            "total_reads_checked": result["total_reads_checked"],
            "declared_primers": result["declared_primers"],
            "rule_evaluation": rule_eval,
            "catalog_detected": [c["name"] for c in result["catalog_summary"]],
            "adapters_detected": [a["name"] for a in result["adapter_summary"]],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "run": run,
        "output": {"path": str(out_path), "sha256": out_sha},
        "rule_evaluation": rule_eval,
        **result,
    }
