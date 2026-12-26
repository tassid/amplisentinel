"""Plasmid sequences of each sample in one table (`amplisentinel plasmids`).

A plasmid is a piece of DNA outside the chromosome, often a circle, that bacteria can
pass to each other. Two kinds of file, one per sample, all from the same program:

- `*_plasmid_summary.tsv` of geNomad, which nf-core/mag runs on the contigs. One row
  per contig that geNomad calls a plasmid. The limit of the score was already used by
  the pipeline, so nothing is filtered here;
- PAF of minimap2, with the contigs aligned to a plasmid database, as in the plasmid
  tutorial of the Galaxy metagenomics pathway. The two limits of the tutorial are
  required and have no default: `--min-coverage` (equal bases / length of the plasmid
  in the database) and `--min-mapq` (mapping quality, column 12). With `--gff`, the
  annotation of the database, the features of the plasmids found are listed for each
  contig: they are the genes of the plasmid in the database, not genes found in the
  contig.

A row is a contig, not a whole plasmid: a plasmid that the assembly left in pieces has
one row for each piece, so the number of rows is not the number of plasmids.

Data only. A sample whose file has no plasmid counts as 0; a sample of the samplesheet
without a file is listed apart, never as 0.
"""

from __future__ import annotations

import csv
import gzip
import io
import math
import re
import zlib
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from .common import (
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .profile_table import ProfileTableRefused, named_reports, samplesheet_rows
from .workspace import Workspace

GENOMAD, PAF = "genomad_plasmid_summary", "minimap2_paf"
PIPELINE_FOLDER = "VirusIdentification/geNomad"
SUMMARY_END = "_plasmid_summary.tsv"
# columns of geNomad that every release since 1.0 writes and that are used here
GENOMAD_COLUMNS = ("seq_name", "length", "topology", "n_genes", "plasmid_score", "conjugation_genes", "amr_genes")
PAF_COLUMNS = ("contig", "contig_length", "contig_start", "contig_end", "strand", "plasmid", "plasmid_length",
               "plasmid_start", "plasmid_end", "equal_bases", "aligned_bases", "mapq")
PAF_NUMBERS = tuple(c for c in PAF_COLUMNS if c not in ("contig", "strand", "plasmid"))
GFF_COLUMNS = ("sample", "contig", "plasmid", "type", "id", "gene", "product")


class PlasmidsRefused(Exception):
    """The table of plasmids could not start."""


def _lines(path: Path) -> list[str]:
    try:
        raw = path.read_bytes()
        return (gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw).decode("utf-8").splitlines()
    except FileNotFoundError:
        raise PlasmidsRefused(f"arquivo não encontrado: {path}") from None
    except (OSError, EOFError, zlib.error, UnicodeDecodeError) as exc:
        raise PlasmidsRefused(f"{path}: {type(exc).__name__}: {exc}") from None


def _number(text: str, where: str, *, whole: bool = True) -> float:
    try:
        value = int(text) if whole else float(text)
    except ValueError:
        raise PlasmidsRefused(f"{where}: esperado um número, lido {text!r}") from None
    if not math.isfinite(value) or value < 0:
        raise PlasmidsRefused(f"{where}: esperado um número a partir de 0, lido {text!r}")
    return value


def _named(value: str) -> bool:
    return value.strip() not in ("", "NA")


def read_genomad(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Header and rows of a `*_plasmid_summary.tsv`, with the text of each cell as geNomad wrote it."""
    lines = _lines(path)
    header = lines[0].split("\t") if lines else []
    if "virus_score" in header:
        raise PlasmidsRefused(f"{path}: é a tabela de vírus do geNomad; a de plasmídeos termina em {SUMMARY_END}")
    missing = [c for c in GENOMAD_COLUMNS if c not in header]
    if missing:
        raise PlasmidsRefused(f"{path}: não é a tabela de plasmídeos do geNomad; faltam as colunas {', '.join(missing)}")
    rows = []
    for number, line in enumerate(lines[1:], start=2):
        cells = line.split("\t")
        if len(cells) != len(header):
            raise PlasmidsRefused(f"{path} linha {number}: {len(cells)} colunas; o cabeçalho tem {len(header)}")
        row = dict(zip(header, cells, strict=True))
        _number(row["length"], f"{path} linha {number}")
        _number(row["plasmid_score"], f"{path} linha {number}", whole=False)
        rows.append(row)
    names = Counter(r["seq_name"] for r in rows)
    repeated = next((n for n, times in names.items() if times > 1), None)
    if repeated:
        raise PlasmidsRefused(f"{path}: sequência repetida: {repeated}")
    return header, rows


def read_paf(path: Path) -> list[dict[str, Any]]:
    """Alignments of a PAF file, with `plasmid_coverage` = equal bases / length of the plasmid in the database."""
    rows = []
    for number, line in enumerate(_lines(path), start=1):
        if not line.strip():
            continue
        cells = line.split("\t")
        at = f"{path} linha {number}"
        if len(cells) < len(PAF_COLUMNS) or cells[4] not in ("+", "-"):
            raise PlasmidsRefused(f"{at}: não é PAF do minimap2 (12 colunas, com + ou - na quinta)")
        row: dict[str, Any] = dict(zip(PAF_COLUMNS, cells, strict=False))
        for column in PAF_NUMBERS:
            row[column] = int(_number(row[column], f"{at}, coluna {column}"))
        if not row["plasmid_length"]:
            raise PlasmidsRefused(f"{at}: tamanho 0 para {row['plasmid']}")
        row["plasmid_coverage"] = row["equal_bases"] / row["plasmid_length"]
        rows.append(row)
    return rows


def read_gff(path: Path, wanted: set[str]) -> dict[str, list[dict[str, str]]]:
    """Features of the plasmids in `wanted`: {plasmid: [type, id, gene, product]}, in the order of the file."""
    found: dict[str, list[dict[str, str]]] = {}
    for number, line in enumerate(_lines(path), start=1):
        if line.startswith("##FASTA"):
            break
        if line.startswith("#") or not line.strip():
            continue
        cells = line.split("\t")
        if len(cells) != 9:
            raise PlasmidsRefused(f"{path} linha {number}: não é GFF ({len(cells)} colunas em vez de 9)")
        if cells[0] in wanted:
            tags = dict(re.findall(r"([^=;]+)=([^;]*)", cells[8]))
            found.setdefault(cells[0], []).append(
                {"type": cells[2], **{key: unquote(tags.get(tag, "")) for key, tag in (("id", "ID"), ("gene", "gene"), ("product", "product"))}})
    return found


def pipeline_summaries(ws: Workspace, run: str, assembler: str | None) -> tuple[dict[str, Path], str, list[str]]:
    """Tables of geNomad in the results of one run: {sample or group: file}, the assembler, samples without a table."""
    top = ws.root / "runs" / run / "results" / PIPELINE_FOLDER
    found: dict[str, dict[str, Path]] = {}
    for path in sorted(top.glob(f"*/*_summary/*{SUMMARY_END}")):
        sample = path.relative_to(top).parts[0]
        program, sep, _ = path.name.partition(f"-{sample}")
        if not sep:
            raise PlasmidsRefused(f"{path}: o nome do arquivo não traz a amostra {sample}")
        if sample in found.setdefault(program, {}):
            raise PlasmidsRefused(f"dois arquivos dão a mesma amostra {sample}: {found[program][sample]} e {path}")
        found[program][sample] = path
    if not found:
        raise PlasmidsRefused(f"nenhuma tabela de plasmídeos do geNomad em {top}")
    if assembler not in found and (assembler or len(found) > 1):
        what = f"montador {assembler} não encontrado" if assembler else "mais de um montador"
        raise PlasmidsRefused(f"{what} em {top}; informe --assembler com um destes: {', '.join(sorted(found))}")
    program = assembler or next(iter(found))
    try:
        rows = samplesheet_rows(ws, run, ("sample",))
    except ProfileTableRefused as exc:
        raise PlasmidsRefused(str(exc)) from None
    # with coassemble_group the contigs belong to a group of samples, and the folder is group-<name>
    names = {r["sample"] for r in rows}
    if not names & set(found[program]):
        names = {f"group-{r.get('group', '')}" for r in rows}
    unknown = sorted(set(found[program]) - names)
    if unknown:
        raise PlasmidsRefused(f"{found[program][unknown[0]]}: {unknown[0]} não está na samplesheet da corrida {run}")
    return found[program], program, sorted(names - set(found[program]))


def _table(header: list[str], rows: list[list[Any]]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue()


def _genomad_tables(paths: dict[str, Path]) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    per_sample, lines, headers = [], [], {}
    for sample in sorted(paths):
        header, rows = read_genomad(paths[sample])
        headers.setdefault(tuple(header), sample)
        if len(headers) > 1:
            raise PlasmidsRefused("tabelas do geNomad com colunas diferentes, de versões diferentes: "
                                  + " e ".join(str(paths[s]) for s in headers.values()))
        scores = [float(r["plasmid_score"]) for r in rows]
        per_sample.append({
            "sample": sample,
            "plasmid_contigs": len(rows),
            "total_length": sum(int(r["length"]) for r in rows),
            "topology": dict(sorted(Counter(r["topology"] for r in rows).items())),
            "with_conjugation_genes": sum(_named(r["conjugation_genes"]) for r in rows),
            "with_amr_genes": sum(_named(r["amr_genes"]) for r in rows),
            "score_min": min(scores, default=None),
            "score_max": max(scores, default=None),
        })
        lines += [[sample, *r.values()] for r in rows]
    header = list(next(iter(headers)))
    ends = sorted({t for r in per_sample for t in r["topology"]})
    columns = [c for c in per_sample[0] if c != "topology"]
    samples = _table([*columns, *(f"topology: {t}" for t in ends)],
                     [[*("" if r[c] is None else r[c] for c in columns), *(r["topology"].get(t, 0) for t in ends)] for r in per_sample])
    return per_sample, {"sequences_tsv": _table(["sample", *header], lines), "samples_tsv": samples}, {}


def _paf_tables(
    paths: dict[str, Path], min_coverage: float, min_mapq: int, gff: Path | None
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    per_sample, kept_by_sample = [], {}
    for sample in sorted(paths):
        rows = read_paf(paths[sample])
        kept = [r for r in rows if r["plasmid_coverage"] >= min_coverage and r["mapq"] >= min_mapq]
        kept_by_sample[sample] = kept
        per_sample.append({
            "sample": sample,
            "alignments": len(rows),
            "alignments_kept": len(kept),
            "contigs_aligned": len({r["contig"] for r in rows}),
            "contigs_kept": len({r["contig"] for r in kept}),
            "database_plasmids": len({r["plasmid"] for r in kept}),
        })
    columns = [*PAF_COLUMNS, "plasmid_coverage"]
    texts = {
        "sequences_tsv": _table(["sample", *columns], [
            [s, *(f"{r[c]:.6g}" if c == "plasmid_coverage" else r[c] for c in columns)] for s, kept in kept_by_sample.items() for r in kept]),
        "samples_tsv": _table(list(per_sample[0]), [list(r.values()) for r in per_sample]),
    }
    more: dict[str, Any] = {"min_coverage": min_coverage, "min_mapq": min_mapq}
    if gff is not None:
        features = read_gff(gff, {r["plasmid"] for kept in kept_by_sample.values() for r in kept})
        lines, types = [], Counter()
        for sample, kept in kept_by_sample.items():
            for contig, plasmid in dict.fromkeys((r["contig"], r["plasmid"]) for r in kept):
                for f in features.get(plasmid, []):
                    lines.append([sample, contig, plasmid, *f.values()])
                    types[f["type"]] += 1
        without = sorted({r["plasmid"] for kept in kept_by_sample.values() for r in kept} - set(features))
        texts["features_tsv"] = _table(list(GFF_COLUMNS), lines)
        more |= {"features": dict(sorted(types.items())), "database_plasmids_without_features": without}
    return per_sample, texts, more


def run_plasmids(
    ws: Workspace,
    tables: list[Path] | None = None,
    *,
    run: str | None = None,
    assembler: str | None = None,
    suffix: str | None = None,
    min_coverage: float | None = None,
    min_mapq: int | None = None,
    gff: Path | None = None,
    prefix: str | None = None,
) -> dict[str, Any]:
    """One table with the plasmid contigs of all samples, and the numbers of each sample."""
    if bool(tables) == bool(run):
        raise PlasmidsRefused("informe as tabelas ou --run, um dos dois")
    if (run and suffix) or (tables and assembler):
        raise PlasmidsRefused("--suffix é para tabelas informadas uma a uma; --assembler é para --run")
    name = safe_prefix(prefix, PlasmidsRefused) or "plasmids"
    missing: list[str] = []
    program: str | None = None
    if run:
        if run not in ws.runs():
            raise PlasmidsRefused(f"corrida desconhecida neste workspace: {run}")
        paths, program, missing = pipeline_summaries(ws, run, assembler)
        kind = GENOMAD
    else:
        if not suffix and all(p.name.endswith(SUMMARY_END) for p in tables or []):
            suffix = SUMMARY_END
        try:
            paths = named_reports(tables or [], suffix)
        except ProfileTableRefused as exc:
            raise PlasmidsRefused(str(exc)) from None
        kinds = {p: PAF if p.name.removesuffix(".gz").endswith(".paf") else GENOMAD for p in paths.values()}
        if len(set(kinds.values())) > 1:
            raise PlasmidsRefused("arquivos de programas diferentes na mesma tabela; os do minimap2 terminam em .paf")
        kind = next(iter(kinds.values()))

    if kind == PAF:
        if min_coverage is None or min_mapq is None:
            raise PlasmidsRefused("arquivos .paf precisam de --min-coverage e --min-mapq; os dois limites são sua escolha")
        if not 0.0 <= min_coverage <= 1.0 or min_mapq < 0:
            raise PlasmidsRefused("--min-coverage vai de 0 a 1, e --min-mapq começa em 0")
        per_sample, texts, more = _paf_tables(paths, min_coverage, min_mapq, gff)
    else:
        if min_coverage is not None or min_mapq is not None or gff is not None:
            raise PlasmidsRefused("--min-coverage, --min-mapq e --gff são para arquivos .paf do minimap2")
        per_sample, texts, more = _genomad_tables(paths)

    out_dir = ws.metrics_dir / "plasmids"
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for key, text in texts.items():
        path = out_dir / f"{name}_{key.removesuffix('_tsv')}.tsv"
        artifacts[key] = {"path": str(path), "sha256": write_text_atomic(path, text)}
    payload: dict[str, Any] = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "prefix": name,
        "format": kind,
        "run": run,
        "assembler": program,
        "samples_without_table": missing,
        "samples_count": len(paths),
        **more,
        "per_sample": per_sample,
        "sources": [{"sample": s, "path": str(paths[s]), "sha256": sha256_file(paths[s])} for s in sorted(paths)],
        **({"gff": {"path": str(gff), "sha256": sha256_file(gff)}} if gff else {}),
        "artifacts": artifacts,
    }
    metrics_path = ws.metrics_dir / f"{name}.json"
    metrics = {"path": str(metrics_path), "sha256": write_json_atomic(metrics_path, payload)}
    keep = ("prefix", "format", "run", "assembler", "samples_without_table", "samples_count", *more, "artifacts")
    ws.ledger.append("plasmids_recorded", {**{k: payload[k] for k in keep}, "metrics": metrics})
    return {"metrics": metrics, **payload}
