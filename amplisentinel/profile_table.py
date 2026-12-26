"""One table for the project from one read-classification report per sample (`amplisentinel profile-table`).

Kraken2, Bracken and MetaPhlAn write one file per sample, with every rank of the
tree mixed in the same column. The diversity commands need the opposite: one
table with all samples, and one rank only. This command does that conversion and
keeps the lineage of each taxon apart, in the format that `collapse-taxa` reads.

Accepted files, all from the same program:

- report of Kraken2, or the report with the same columns that Bracken writes
  (6 columns, or 8 with the minimizer columns);
- table of Bracken (`name`, `taxonomy_id`, `taxonomy_lvl`, ..., `new_est_reads`),
  which has one rank and no lineage;
- profile of MetaPhlAn (`#clade_name`, ..., `relative_abundance`). Its numbers are
  percentages, not reads, and many of its taxa have no taxid, so the lineage is
  the name of the row.

In the reports of Kraken2 the count of a taxon is the number of reads of its whole
branch, so a read given to a strain counts for its species. Reads that stopped above
the chosen rank are not shared among the taxa below: they stay out of the table and
are counted per sample (`reads_without_rank`). `reads_without_line` counts the reads
that a branch has and that no line below it explains, as in a file that lost lines.

The reports are given one by one, or found in the results of a run of
nf-core/taxprofiler (`--run`), where the samplesheet of the run gives the names
of the samples and tells which ones have no report.
Data only; the rank is always the researcher's choice.
"""

from __future__ import annotations

import csv
import gzip
import io
import re
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .choices import TAXONOMY_RANKS as RANKS
from .common import (
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .workspace import Workspace

RANK_CODES = {"domain": "D", "phylum": "P", "class": "C", "order": "O", "family": "F", "genus": "G", "species": "S"}
CODE_RANKS = {code: rank for rank, code in RANK_CODES.items()}
UNCLASSIFIED = "U"
KRAKEN = "kraken_report"
BRACKEN = "bracken_table"
METAPHLAN = "metaphlan_profile"
# {folder of results/: end of the name of the reports}, in nf-core/taxprofiler 2.0.1.
PIPELINE_REPORTS = {
    "kraken2": ".kraken2.kraken2.report.txt",
    "bracken": ".bracken.kraken2.report_bracken.txt",
    "metaphlan": ".metaphlan_profile.txt",
}
BRACKEN_COLUMNS = ("name", "taxonomy_id", "taxonomy_lvl", "new_est_reads")
SAMPLE_COLUMNS = ("sample", "total_reads", "unclassified_reads", "unclassified_pct", "classified_reads",
                  "reads_at_rank", "reads_at_rank_pct", "reads_without_rank", "taxa_present", "reads_without_line")


class ProfileTableRefused(Exception):
    """The reports cannot become one table. The message names the file and the problem."""


@dataclass
class _Node:
    depth: int
    code: str
    name: str
    clade: int
    direct: int
    children: int = 0


@dataclass
class Profile:
    """What one report says about one sample, at one rank."""

    kind: str
    counts: dict[str, float] = field(default_factory=dict)  # reads, or percent in MetaPhlAn
    lineages: dict[str, dict[str, str]] = field(default_factory=dict)
    classified: int = 0
    unclassified: int | None = None  # None: the file has no line for it
    without_line: int | None = None
    unclassified_pct: float | None = None  # only MetaPhlAn writes it; in the others it comes from the reads
    database: str | None = None


def _read_text(path: Path) -> str:
    if not path.is_file():
        what = "é uma pasta; informe os arquivos" if path.is_dir() else "arquivo não encontrado"
        raise ProfileTableRefused(f"{path}: {what}")
    raw = path.read_bytes()
    try:
        if path.suffix.lower() == ".gz":
            raw = gzip.decompress(raw)
        return raw.decode("utf-8-sig")
    except (gzip.BadGzipFile, zlib.error, EOFError):
        raise ProfileTableRefused(f"{path}: arquivo .gz cortado ou corrompido") from None
    except UnicodeDecodeError as exc:
        raise ProfileTableRefused(f"{path}: não é texto UTF-8 ({exc.reason} na posição {exc.start})") from None


def _count(text: str, where: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise ProfileTableRefused(f"{where}: esperado um número inteiro de leituras, lido {text!r}") from None
    if value < 0:
        raise ProfileTableRefused(f"{where}: número de leituras negativo: {value}")
    return value


def _add(profile: Profile, taxid: str, count: float, lineage: dict[str, str], where: str) -> None:
    if not taxid:
        raise ProfileTableRefused(f"{where}: táxon sem identificador (taxid)")
    if taxid in profile.counts:
        raise ProfileTableRefused(f"{where}: táxon {taxid} repetido no mesmo relatório")
    if count:
        profile.counts[taxid] = count
        profile.lineages[taxid] = lineage


def _lineage(stack: list[_Node], rank: str) -> dict[str, str]:
    """Names from the domain down to `rank`. A kingdom counts as domain only when there is no domain above it."""
    names: dict[str, str] = {}
    for node in stack:
        if node.code == "K":
            names.setdefault("domain", node.name)
        elif node.code in CODE_RANKS:
            names[CODE_RANKS[node.code]] = node.name
    last = RANKS.index(rank)
    return {r: names[r] for r in RANKS[: last + 1] if r in names}


def parse_kraken_report(text: str, rank: str, where: str) -> Profile:
    """Counts of one rank from a report with the columns of Kraken2. Two spaces before a name are one level."""
    profile = Profile(KRAKEN, without_line=0)
    stack: list[_Node] = []

    def close(depth: int) -> None:
        while stack and stack[-1].depth >= depth:
            node = stack.pop()
            profile.without_line += max(0, node.clade - node.direct - node.children)

    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.startswith("#"):
            continue
        at = f"{where} linha {number}"
        cells = line.split("\t")
        if len(cells) not in (6, 8):
            raise ProfileTableRefused(f"{at}: {len(cells)} colunas; o relatório do Kraken2 tem 6, ou 8 com os minimizers")
        clade, direct = _count(cells[1].strip(), at), _count(cells[2].strip(), at)
        if direct > clade:
            raise ProfileTableRefused(f"{at}: {direct} leituras no próprio táxon e só {clade} no ramo inteiro")
        code, taxid, label = cells[-3].strip(), cells[-2].strip(), cells[-1]
        name = label.strip()
        if code == UNCLASSIFIED:
            profile.unclassified = (profile.unclassified or 0) + clade
            continue
        depth = (len(label) - len(label.lstrip(" "))) // 2
        close(depth)
        if stack:
            stack[-1].children += clade
        else:
            profile.classified += clade
        stack.append(_Node(depth, code, name, clade, direct))
        wanted = ("D", "K") if rank == "domain" else (RANK_CODES[rank],)
        if code in wanted and not any(n.code in wanted for n in stack[:-1]):  # each read counts once
            _add(profile, taxid, clade, _lineage(stack, rank), at)
    close(0)
    return profile


def parse_bracken_table(text: str, rank: str, where: str) -> Profile:
    """Counts (`new_est_reads`) of a Bracken table. The table has one rank, and it must be the one asked for."""
    rows = list(csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE))
    column = {name.strip(): i for i, name in enumerate(rows[0])}
    profile = Profile(BRACKEN)
    for number, row in enumerate(rows[1:], start=2):
        if not any(c.strip() for c in row):
            continue
        at = f"{where} linha {number}"
        if len(row) != len(rows[0]):
            raise ProfileTableRefused(f"{at}: {len(row)} colunas; o cabeçalho tem {len(rows[0])}")
        name, taxid, level, reads = (row[column[c]].strip() for c in BRACKEN_COLUMNS)
        if level != RANK_CODES[rank]:
            raise ProfileTableRefused(
                f"{at}: a tabela do Bracken está no nível {CODE_RANKS.get(level, level)} e --rank pede {rank}"
            )
        count = _count(reads, at)
        profile.classified += count
        _add(profile, taxid, count, {rank: name}, at)
    return profile


def _percent(text: str, where: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise ProfileTableRefused(f"{where}: esperado uma porcentagem, lido {text!r}") from None
    if not 0.0 <= value <= 100.0:  # also refuses NaN
        raise ProfileTableRefused(f"{where}: porcentagem fora de 0 a 100: {text}")
    return value


def parse_metaphlan_profile(text: str, rank: str, where: str) -> Profile:
    """Percentages of one rank from a MetaPhlAn profile, also after `sgb_to_gtdb_profile.py`."""
    profile = Profile(METAPHLAN)
    column: dict[str, int] | None = None
    for number, line in enumerate(text.splitlines(), start=1):
        at = f"{where} linha {number}"
        cells = [c.strip() for c in line.split("\t")]
        if line.startswith("#"):
            if cells[0] == "#clade_name":
                column = {name: i for i, name in enumerate(cells)}
            elif profile.database is None and line.startswith("#mpa_"):
                profile.database = line[1:].strip()
            continue
        if not line.strip():
            continue
        if column is None or "relative_abundance" not in column:
            raise ProfileTableRefused(f"{at}: falta o cabeçalho do MetaPhlAn com #clade_name e relative_abundance")
        if len(cells) <= column["relative_abundance"]:
            raise ProfileTableRefused(f"{at}: {len(cells)} colunas; o cabeçalho tem {len(column)}")
        value = _percent(cells[column["relative_abundance"]], at)
        if cells[0].upper() in ("UNCLASSIFIED", "UNKNOWN"):
            profile.unclassified_pct = value
            continue
        names: dict[str, str] = {}
        parts = re.split(r"[|;]", cells[0])
        for part in parts:
            code, _, name = part.partition("__")
            names[code.upper().replace("K", "D")] = name
        last = parts[-1].partition("__")[0].upper().replace("K", "D")
        if last == RANK_CODES[rank] and names[last]:
            lineage = {r: names[RANK_CODES[r]] for r in RANKS if names.get(RANK_CODES[r])}
            label = ";".join(f"{RANK_CODES[r].lower()}__{name}" for r, name in lineage.items())
            _add(profile, label, value, lineage, at)
    return profile


def parse_report(path: Path, rank: str) -> Profile:
    text = _read_text(path)
    if any(line.startswith("#clade_name\t") for line in text.splitlines()[:20]):
        return parse_metaphlan_profile(text, rank, str(path))
    first = next((line for line in text.splitlines() if line.strip() and not line.startswith("#")), "")
    if not first:
        raise ProfileTableRefused(f"{path}: arquivo vazio")
    header = [c.strip() for c in first.split("\t")]
    if all(c in header for c in BRACKEN_COLUMNS):
        return parse_bracken_table(text, rank, str(path))
    if len(header) in (6, 8) and header[1].isdigit() and header[2].isdigit():
        return parse_kraken_report(text, rank, str(path))
    if header[0] == "clade_name":
        raise ProfileTableRefused(
            f"{path}: tabela do MetaPhlAn com as amostras já juntas; informe os perfis, um arquivo por amostra"
        )
    raise ProfileTableRefused(
        f"{path}: formato não reconhecido; aceitos: relatório do Kraken2 ou do Bracken (6 ou 8 colunas), "
        f"tabela do Bracken ({', '.join(BRACKEN_COLUMNS)}) e perfil do MetaPhlAn (#clade_name, relative_abundance). "
        f"Primeira linha: {first[:120]!r}"
    )


def sample_name(path: Path, suffix: str | None) -> str:
    """Name of the file without `suffix`, or without .txt, .tsv, .tabular, .paf, .report, .kreport and .gz when none is given."""
    name = path.name
    if suffix:
        if not name.endswith(suffix):
            raise ProfileTableRefused(f"{path}: o nome não termina em {suffix!r} (--suffix)")
        name = name[: -len(suffix)]
    else:
        name = name.removesuffix(".gz")
        for ending in (".txt", ".tsv", ".tabular", ".paf", ".kreport", ".report"):
            name = name.removesuffix(ending)
    if not name.strip():
        raise ProfileTableRefused(f"{path}: não sobra nome de amostra depois de tirar {suffix!r}")
    return name


def named_reports(reports: list[Path], suffix: str | None) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for path in reports:
        sample = sample_name(path, suffix)
        if sample in paths:
            raise ProfileTableRefused(f"dois arquivos dão a mesma amostra {sample}: {paths[sample]} e {path}")
        paths[sample] = path
    return paths


def samplesheet_rows(ws: Workspace, run: str, columns: tuple[str, ...]) -> list[dict[str, str]]:
    """Rows of the samplesheet that `run` wrote for the pipeline."""
    folder = ws.root / "runs" / run / "pipeline"
    sheet = next((folder / f"samplesheet.{end}" for end in ("csv", "tsv") if (folder / f"samplesheet.{end}").is_file()), None)
    if sheet is None:
        raise ProfileTableRefused(f"corrida {run}: samplesheet não encontrada em {folder}; ela é escrita por amplisentinel run")
    with sheet.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="," if sheet.suffix == ".csv" else "\t"))
    if not rows or not set(columns) <= set(rows[0]):
        raise ProfileTableRefused(f"{sheet}: sem as colunas {' e '.join(columns)}")
    return rows


def _sheet_names(ws: Workspace, run: str) -> dict[str, str]:
    """{name that nf-core/taxprofiler gives to the files: name of the sample}."""
    rows = samplesheet_rows(ws, run, ("sample", "run_accession"))
    times = Counter(r["sample"] for r in rows)
    names: dict[str, str] = {}
    for r in rows:
        file_name = f"{r['sample']}_{r['run_accession']}"
        names[file_name] = r["sample"] if times[r["sample"]] == 1 else file_name
    return names


def pipeline_reports(ws: Workspace, runs: list[str], db: str | None) -> tuple[dict[str, Path], str, list[str]]:
    """Reports of one database in the results of the runs: {sample: file}, the database, samples without a report."""
    found: dict[str, dict[str, list[Path]]] = {}
    for run in runs:
        results = ws.root / "runs" / run / "results"
        for program, end in PIPELINE_REPORTS.items():
            for folder in sorted(p for p in (results / program).glob("*") if p.is_dir()):
                files = sorted(folder.glob(f"*_{folder.name}{end}"))
                if files:
                    found.setdefault(f"{program}/{folder.name}", {})[run] = files
    where = ", ".join(runs)
    if not found:
        raise ProfileTableRefused(f"nenhum relatório do Kraken2, do Bracken ou do MetaPhlAn em results/ de {where}")
    chosen = [key for key in found if db is None or db in (key, key.split("/")[1])]
    if len(chosen) != 1:
        what = "mais de um banco" if db is None or chosen else f"o banco {db} não está"
        raise ProfileTableRefused(f"{what} em results/ de {where}; informe --db com um destes: {', '.join(sorted(found))}")

    program, name = chosen[0].split("/")
    paths: dict[str, Path] = {}
    missing: list[str] = []
    for run in runs:
        names = _sheet_names(ws, run)
        reported = set()
        for path in found[chosen[0]].get(run, []):
            stem = path.name.removesuffix(f"_{name}{PIPELINE_REPORTS[program]}")
            # with perform_runmerging the files of a sample are one, named only with the sample
            sample = names.get(stem) or (stem if any(s.startswith(f"{stem}_") for s in names) else None)
            if sample is None:
                raise ProfileTableRefused(f"{path}: {stem} não está na samplesheet da corrida {run}")
            if sample in paths:
                raise ProfileTableRefused(f"dois arquivos dão a mesma amostra {sample}: {paths[sample]} e {path}")
            paths[sample] = path
            reported |= {s for s in names if s == stem or s.startswith(f"{stem}_")}
        missing += [names[s] for s in names if s not in reported]
    return paths, chosen[0], sorted(set(missing))


def _table_text(header: list[str], rows: list[list[Any]]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue()


def _pct(part: float, whole: int) -> float | None:
    return round(100.0 * part / whole, 4) if whole else None


def _sample_row(sample: str, p: Profile) -> dict[str, Any]:
    """Reads of one sample. What the file does not say is None, not zero."""
    at_rank = sum(p.counts.values())
    row: dict[str, Any] = dict.fromkeys(SAMPLE_COLUMNS)
    row.update(sample=sample, taxa_present=len(p.counts), reads_without_line=p.without_line)
    if p.kind == METAPHLAN:
        row.update(unclassified_pct=p.unclassified_pct, reads_at_rank_pct=round(at_rank, 4))
        return row
    total = p.classified + (p.unclassified or 0)
    row.update(total_reads=total, unclassified_reads=p.unclassified, classified_reads=p.classified,
               reads_at_rank=at_rank, reads_at_rank_pct=_pct(at_rank, total))
    if p.unclassified is not None:
        row["unclassified_pct"] = _pct(p.unclassified, total)
    if p.kind == KRAKEN:
        row["reads_without_rank"] = p.classified - at_rank
    return row


def run_profile_table(
    ws: Workspace,
    reports: list[Path] | None = None,
    *,
    rank: str,
    suffix: str | None = None,
    runs: list[str] | None = None,
    db: str | None = None,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Join the reports of all samples in one count table and one taxonomy table at `rank`."""
    if rank not in RANKS:
        raise ProfileTableRefused(f"rank inválido: {rank}; aceitos: {', '.join(RANKS)}")
    if bool(reports) == bool(runs):
        raise ProfileTableRefused("informe os relatórios ou --run, um dos dois")
    if (runs and suffix) or (reports and db):
        raise ProfileTableRefused("--suffix é para relatórios informados um a um; --db é para --run")
    name = safe_prefix(prefix, ProfileTableRefused) or f"profile_table_{rank}"
    source_db: str | None = None
    missing: list[str] = []
    if runs:
        for run in runs:
            if run not in ws.runs():
                raise ProfileTableRefused(f"corrida desconhecida neste workspace: {run}")
        paths, source_db, missing = pipeline_reports(ws, list(dict.fromkeys(runs)), db)
    else:
        paths = named_reports(reports or [], suffix)
    samples = sorted(paths)
    profiles = {s: parse_report(paths[s], rank) for s in samples}

    kinds = sorted({p.kind for p in profiles.values()})
    if len(kinds) > 1:
        examples = [str(next(paths[s] for s in samples if profiles[s].kind == k)) for k in kinds]
        raise ProfileTableRefused(f"arquivos de formatos diferentes na mesma tabela: {' e '.join(examples)}")

    databases = {profiles[s].database: s for s in reversed(samples) if profiles[s].database}
    if len(databases) > 1:
        shown = " e ".join(f"{paths[s]} ({name})" for name, s in databases.items())
        raise ProfileTableRefused(f"os perfis vêm de bancos diferentes do MetaPhlAn: {shown}")

    lineages: dict[str, dict[str, str]] = {}
    seen_in: dict[str, str] = {}
    for s in samples:
        for taxid, lineage in profiles[s].lineages.items():
            if lineages.setdefault(taxid, lineage) != lineage:
                raise ProfileTableRefused(
                    f"o taxid {taxid} tem linhagens diferentes em {paths[seen_in[taxid]]} "
                    f"({'; '.join(lineages[taxid].values())}) e {paths[s]} ({'; '.join(lineage.values())}): "
                    "os relatórios vêm de bancos ou versões de banco diferentes"
                )
            seen_in.setdefault(taxid, s)
    if not lineages:
        raise ProfileTableRefused(f"nenhum táxon com leituras no nível {rank} em {len(samples)} relatórios")
    taxa = sorted(lineages, key=lambda t: (0, int(t), t) if t.isdigit() else (1, 0, t))

    levels = [rank] if kinds == [BRACKEN] else list(RANKS[: RANKS.index(rank) + 1])
    per_sample = [_sample_row(s, profiles[s]) for s in samples]

    out_dir = ws.metrics_dir / "profile_table"
    out_dir.mkdir(parents=True, exist_ok=True)
    texts = {
        "counts_tsv": ("counts", _table_text(
            ["taxonomy_id", *samples], [[t, *(profiles[s].counts.get(t, 0) for s in samples)] for t in taxa])),
        "taxonomy_tsv": ("taxonomy", _table_text(
            ["feature_id", *levels], [[t, *(lineages[t].get(r, "") for r in levels)] for t in taxa])),
        "samples_tsv": ("samples", _table_text(
            list(SAMPLE_COLUMNS), [["" if row[c] is None else row[c] for c in SAMPLE_COLUMNS] for row in per_sample])),
    }
    artifacts = {}
    for key, (what, text) in texts.items():
        path = out_dir / f"{name}_{what}.tsv"
        artifacts[key] = {"path": str(path), "sha256": write_text_atomic(path, text)}

    payload: dict[str, Any] = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "prefix": name,
        "rank": rank,
        "format": kinds[0],
        "unit": "percent" if kinds == [METAPHLAN] else "reads",
        "database": next(iter(databases), None),
        "suffix": suffix,
        "runs": list(dict.fromkeys(runs or [])),
        "pipeline_db": source_db,
        "samples_without_report": missing,
        "samples_count": len(samples),
        "taxa_count": len(taxa),
        "taxonomy_columns": levels,
        "per_sample": per_sample,
        "sources": [{"sample": s, "path": str(paths[s]), "sha256": sha256_file(paths[s])} for s in samples],
        "artifacts": artifacts,
    }
    metrics_path = ws.metrics_dir / f"{name}.json"
    metrics = {"path": str(metrics_path), "sha256": write_json_atomic(metrics_path, payload)}
    ws.ledger.append("profile_table_recorded", {
        **{k: payload[k] for k in ("prefix", "rank", "format", "unit", "database", "suffix", "runs", "pipeline_db",
                                 "samples_without_report", "samples_count", "taxa_count", "artifacts")},
        "metrics": metrics,
    })
    return {"metrics": metrics, **payload}
