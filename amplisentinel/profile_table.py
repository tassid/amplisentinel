"""One table for the project from one read-classification report per sample (`amplisentinel profile-table`).

Kraken2 and Bracken write one file per sample, with every rank of the tree mixed
in the same column. The diversity commands need the opposite: one table with all
samples, and one rank only. This command does that conversion and keeps the
lineage of each taxon apart, in the format that `collapse-taxa` reads.

Accepted files, all from the same program:

- report of Kraken2, or the report with the same columns that Bracken writes
  (6 columns, or 8 with the minimizer columns);
- table of Bracken (`name`, `taxonomy_id`, `taxonomy_lvl`, ..., `new_est_reads`),
  which has one rank and no lineage.

The count of a taxon is the number of reads of its whole branch, so a read given
to a strain counts for its species. Reads that stopped above the chosen rank are
not shared among the taxa below: they stay out of the table and are counted per
sample (`reads_without_rank`). `reads_without_line` counts the reads that a branch
has and that no line below it explains, as in a file that lost lines.
Data only; the rank is always the researcher's choice.
"""

from __future__ import annotations

import csv
import gzip
import io
import zlib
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
    counts: dict[str, int] = field(default_factory=dict)
    lineages: dict[str, dict[str, str]] = field(default_factory=dict)
    classified: int = 0
    unclassified: int | None = None  # None: the file has no line for it
    without_line: int | None = None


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


def _add(profile: Profile, taxid: str, count: int, lineage: dict[str, str], where: str) -> None:
    if not taxid:
        raise ProfileTableRefused(f"{where}: táxon sem identificador (taxid)")
    if taxid in profile.counts:
        raise ProfileTableRefused(f"{where}: taxid {taxid} repetido no mesmo relatório")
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


def parse_report(path: Path, rank: str) -> Profile:
    text = _read_text(path)
    first = next((line for line in text.splitlines() if line.strip() and not line.startswith("#")), "")
    if not first:
        raise ProfileTableRefused(f"{path}: arquivo vazio")
    header = [c.strip() for c in first.split("\t")]
    if all(c in header for c in BRACKEN_COLUMNS):
        return parse_bracken_table(text, rank, str(path))
    if len(header) in (6, 8) and header[1].isdigit() and header[2].isdigit():
        return parse_kraken_report(text, rank, str(path))
    raise ProfileTableRefused(
        f"{path}: formato não reconhecido; aceitos: relatório do Kraken2 ou do Bracken (6 ou 8 colunas) "
        f"e tabela do Bracken ({', '.join(BRACKEN_COLUMNS)}). Primeira linha: {first[:120]!r}"
    )


def sample_name(path: Path, suffix: str | None) -> str:
    """Name of the file without `suffix`, or without .txt, .tsv, .report, .kreport and .gz when none is given."""
    name = path.name
    if suffix:
        if not name.endswith(suffix):
            raise ProfileTableRefused(f"{path}: o nome não termina em {suffix!r} (--suffix)")
        name = name[: -len(suffix)]
    else:
        name = name.removesuffix(".gz")
        for ending in (".txt", ".tsv", ".kreport", ".report"):
            name = name.removesuffix(ending)
    if not name.strip():
        raise ProfileTableRefused(f"{path}: não sobra nome de amostra depois de tirar {suffix!r}")
    return name


def _table_text(header: list[str], rows: list[list[Any]]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue()


def _pct(part: int, whole: int) -> float | None:
    return round(100.0 * part / whole, 4) if whole else None


def run_profile_table(
    ws: Workspace,
    reports: list[Path],
    *,
    rank: str,
    suffix: str | None = None,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Join the reports of all samples in one count table and one taxonomy table at `rank`."""
    if rank not in RANKS:
        raise ProfileTableRefused(f"rank inválido: {rank}; aceitos: {', '.join(RANKS)}")
    if not reports:
        raise ProfileTableRefused("nenhum relatório informado")
    name = safe_prefix(prefix, ProfileTableRefused) or f"profile_table_{rank}"

    paths: dict[str, Path] = {}
    for path in reports:
        sample = sample_name(path, suffix)
        if sample in paths:
            raise ProfileTableRefused(f"dois arquivos dão a mesma amostra {sample}: {paths[sample]} e {path}")
        paths[sample] = path
    samples = sorted(paths)
    profiles = {s: parse_report(paths[s], rank) for s in samples}

    kinds = sorted({p.kind for p in profiles.values()})
    if len(kinds) > 1:
        examples = [str(next(paths[s] for s in samples if profiles[s].kind == k)) for k in kinds]
        raise ProfileTableRefused(f"arquivos de formatos diferentes na mesma tabela: {' e '.join(examples)}")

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
    per_sample = []
    for s in samples:
        p = profiles[s]
        at_rank = sum(p.counts.values())
        total = p.classified + (p.unclassified or 0)
        per_sample.append({
            "sample": s,
            "total_reads": total,
            "unclassified_reads": p.unclassified,
            "unclassified_pct": None if p.unclassified is None else _pct(p.unclassified, total),
            "classified_reads": p.classified,
            "reads_at_rank": at_rank,
            "reads_at_rank_pct": _pct(at_rank, total),
            "reads_without_rank": None if p.kind == BRACKEN else p.classified - at_rank,
            "taxa_present": len(p.counts),
            "reads_without_line": p.without_line,
        })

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
        "suffix": suffix,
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
        **{k: payload[k] for k in ("prefix", "rank", "format", "suffix", "samples_count", "taxa_count", "artifacts")},
        "metrics": metrics,
    })
    return {"metrics": metrics, **payload}
