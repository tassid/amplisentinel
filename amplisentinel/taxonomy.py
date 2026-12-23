"""Taxonomic hierarchy validator and SILVA/GTDB/NCBI nomenclature harmonizer.

`amplisentinel taxonomy-check` parses QIIME 2 (`Feature ID`/`Taxon`) or DADA2 /
nf-core/ampliseq (`ASV_tax*.tsv`) taxonomy tables and reports:
- Per-rank completeness (assigned vs unassigned counts and percentages),
  compared against `config/rules.yaml` (`taxonomy.unassigned_<rank>_pct_*`).
- Hierarchy gaps (deeper rank assigned while an ancestor rank is empty).
- Homonym / polyphyletic ambiguities (same `(rank, name)` occurring under
  multiple distinct parent lineages).
- Non-target / organelle counts (`Mitochondria`, `Chloroplast`, `Eukaryota`,
  `Archaea`, `Bacteria`, `Unassigned`).
- Deterministic nomenclature harmonization across `gtdb`, `ncbi`, and `silva`
  schemes (plus optional researcher-supplied `--synonyms` TSV), always writing
  a new harmonized TSV without modifying the source file.

Numbers and factual mappings only; never gives opinions.
"""

from __future__ import annotations

import csv
import gzip
import io
import re
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .choices import TAXONOMY_RANKS as RANKS
from .choices import TAXONOMY_SCHEMES as SCHEMES
from .common import (
    input_file_error_message,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .lineage import LineageRefused, split_lineage
from .measure import _eval_rule
from .rules import load_rules
from .workspace import Workspace

RANK_PREFIXES = ("d__", "k__", "p__", "c__", "o__", "f__", "g__", "s__")
COL_ALIASES: dict[str, str] = {
    "domain": "domain",
    "kingdom": "domain",
    "superkingdom": "domain",
    "phylum": "phylum",
    "class": "class",
    "order": "order",
    "family": "family",
    "genus": "genus",
    "species": "species",
}
UNASSIGNED_TOKENS = {
    "",
    "na",
    "n/a",
    "nan",
    "none",
    "unassigned",
    "unclassified",
    "uncultured",
    "uncultured bacterium",
    "uncultured organism",
    "metagenome",
    "ambiguous_taxa",
    "unknown",
    "incertae sedis",
    "incertae_sedis",
}

# Canonical ICNP / GTDB / NCBI / SILVA phylum synonym mappings.
# Each entry maps (rank, lowercase_alias) -> {scheme: canonical_name}.
PHYLUM_SYNONYMS: list[dict[str, str]] = [
    {"gtdb": "Bacillota", "ncbi": "Bacillota", "silva": "Firmicutes", "aliases": "firmicutes,bacillota"},
    {"gtdb": "Pseudomonadota", "ncbi": "Pseudomonadota", "silva": "Proteobacteria", "aliases": "proteobacteria,pseudomonadota"},
    {"gtdb": "Actinomycetota", "ncbi": "Actinomycetota", "silva": "Actinobacteriota", "aliases": "actinobacteria,actinobacteriota,actinomycetota"},
    {"gtdb": "Bacteroidota", "ncbi": "Bacteroidota", "silva": "Bacteroidota", "aliases": "bacteroidetes,bacteroidota"},
    {"gtdb": "Fusobacteriota", "ncbi": "Fusobacteriota", "silva": "Fusobacteriota", "aliases": "fusobacteria,fusobacteriota"},
    {"gtdb": "Mycoplasmatota", "ncbi": "Mycoplasmatota", "silva": "Firmicutes", "aliases": "tenericutes,mycoplasmatota"},
    {"gtdb": "Verrucomicrobiota", "ncbi": "Verrucomicrobiota", "silva": "Verrucomicrobiota", "aliases": "verrucomicrobia,verrucomicrobiota"},
    {"gtdb": "Planctomycetota", "ncbi": "Planctomycetota", "silva": "Planctomycetota", "aliases": "planctomycetes,planctomycetota"},
    {"gtdb": "Acidobacteriota", "ncbi": "Acidobacteriota", "silva": "Acidobacteriota", "aliases": "acidobacteria,acidobacteriota"},
    {"gtdb": "Chloroflexota", "ncbi": "Chloroflexota", "silva": "Chloroflexi", "aliases": "chloroflexi,chloroflexota"},
    {"gtdb": "Cyanobacteriota", "ncbi": "Cyanobacteriota", "silva": "Cyanobacteria", "aliases": "cyanobacteria,cyanobacteriota"},
    {"gtdb": "Spirochaetota", "ncbi": "Spirochaetota", "silva": "Spirochaetota", "aliases": "spirochaetes,spirochaetota"},
    {"gtdb": "Campylobacterota", "ncbi": "Campylobacterota", "silva": "Campilobacterota", "aliases": "epsilonbacteraeota,campilobacterota,campylobacterota"},
    {"gtdb": "Gemmatimonadota", "ncbi": "Gemmatimonadota", "silva": "Gemmatimonadota", "aliases": "gemmatimonadetes,gemmatimonadota"},
    {"gtdb": "Desulfobacterota", "ncbi": "Desulfobacterota", "silva": "Desulfobacterota", "aliases": "desulfobacterota"},
]

# GTDB writes Firmicutes_A or, in a species, "Clostridium_P perfringens". In Family_XIII, Lineage_IV or
# Marine_Group_II the last part is the name itself, not a suffix.
_GTDB_SUFFIX_RE = re.compile(
    r"(?<!family)(?<!lineage)(?<!group)(?<!clade)(?<!cluster)(?<!order)(?<!class)(?<!phylum)(?<!genus)"
    r"_(?-i:[A-Z]+)(?=\s|$)",
    re.IGNORECASE,
)


class TaxonomyRefused(Exception):
    """Taxonomy check could not start."""


def _clean_rank_value(raw: str | None) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    for pfx in RANK_PREFIXES:
        if text.lower().startswith(pfx):
            text = text[len(pfx) :].strip()
            break
    if not text or text.lower() in UNASSIGNED_TOKENS or text.lower().replace("_", " ") in UNASSIGNED_TOKENS:
        return None
    return text


def _taxonomy_text(path: Path) -> str:
    """Text of a taxonomy table: plain, `.gz`, or the one inside a QIIME 2 `.qza`."""
    try:
        if path.suffix.lower() == ".qza":
            with zipfile.ZipFile(path) as zf:
                names = [n for n in zf.namelist() if n.endswith("/data/taxonomy.tsv")]
                if not names:
                    raise TaxonomyRefused(f".qza não contém data/taxonomy.tsv: {path}")
                raw = zf.read(min(names))
        elif path.suffix.lower() == ".gz":
            raw = gzip.decompress(path.read_bytes())
        else:
            raw = path.read_bytes()
    except (zipfile.BadZipFile, gzip.BadGzipFile, zlib.error, EOFError):
        raise TaxonomyRefused(f"arquivo corrompido ou inválido: {path}") from None
    return raw.decode("utf-8-sig", errors="replace")


def _load_taxonomy_rows(path: Path) -> tuple[str, list[dict[str, Any]]]:
    if not path.exists():
        raise TaxonomyRefused(f"arquivo de taxonomia não encontrado: {path}")

    rows = [row for row in csv.reader(io.StringIO(_taxonomy_text(path)), delimiter="\t") if any(c.strip() for c in row)]
    if len(rows) >= 2 and all(len(row) == len(rows[0]) + 1 for row in rows[1:]):
        rows[0] = ["", *rows[0]]  # R writes no name for the column of row names
    if len(rows) < 2:
        raise TaxonomyRefused("arquivo de taxonomia vazio ou sem linhas de dados")

    header = [h.strip() for h in rows[0]]
    low_map = {h.lower(): idx for idx, h in enumerate(header)}

    # Detect QIIME 2 format (Feature ID + Taxon) vs tabular rank columns (DADA2/ampliseq)
    if "taxon" in low_map:
        fmt = "qiime2"
        id_idx = next(
            (low_map[k] for k in ("feature id", "feature-id", "feature_id", "asv_id", "id") if k in low_map),
            0,
        )
        tax_idx = low_map["taxon"]
        conf_idx = low_map.get("confidence")
        out: list[dict[str, Any]] = []
        for row in rows[1:]:
            if not row or all(c.strip() == "" for c in row):
                continue
            fid = row[id_idx].strip() if id_idx < len(row) else ""
            tstr = row[tax_idx].strip() if tax_idx < len(row) else ""
            try:
                named, by_position = split_lineage(tstr)
            except LineageRefused as exc:
                raise TaxonomyRefused(str(exc)) from None
            parsed = {r: _clean_rank_value(named.get(r)) for r in RANKS}
            conf = row[conf_idx].strip() if (conf_idx is not None and conf_idx < len(row)) else None
            out.append({"feature_id": fid, "ranks": parsed, "confidence": conf,
                        "by_position": by_position and any(parsed.values())})
        return fmt, out

    rank_indices: dict[str, int] = {}
    for h_low, idx in low_map.items():
        if h_low in COL_ALIASES and COL_ALIASES[h_low] not in rank_indices:
            rank_indices[COL_ALIASES[h_low]] = idx
    if not rank_indices:
        raise TaxonomyRefused(
            "formato de taxonomia não reconhecido (esperada coluna 'Taxon' ou colunas Domain/Kingdom..Species)"
        )

    id_idx = next(
        (low_map[k] for k in ("asv_id", "feature_id", "feature id", "id", "sequence") if k in low_map),
        0,
    )
    absent = tuple(r for r in RANKS if r not in rank_indices)  # PR2 has no phylum
    out = []
    for row in rows[1:]:
        if not row or all(c.strip() == "" for c in row):
            continue
        fid = row[id_idx].strip() if id_idx < len(row) else ""
        parsed = {r: None for r in RANKS}
        for rname, c_idx in rank_indices.items():
            raw_val = row[c_idx] if c_idx < len(row) else ""
            parsed[rname] = _clean_rank_value(raw_val)
        out.append({"feature_id": fid, "ranks": parsed, "confidence": None, "absent": absent})
    return "tabular", out


def ranks_without_column(records: list[dict[str, Any]]) -> tuple[str, ...]:
    """Ranks that the table has no column for. It is not the same as a rank without a name."""
    return tuple(records[0].get("absent") or ()) if records else ()


def require_rank(records: list[dict[str, Any]], rank: str) -> None:
    """Refuse a rank that the database of the table does not have: every feature would be unclassified."""
    absent = ranks_without_column(records)
    if rank in absent:
        has = ", ".join(r for r in RANKS if r not in absent)
        raise TaxonomyRefused(f"a tabela de taxonomia não tem a coluna do nível {rank}; níveis que ela tem: {has}")


def _build_synonym_lookup(
    target_scheme: str,
    synonyms_path: Path | None,
) -> dict[tuple[str, str], str]:
    lookup: dict[tuple[str, str], str] = {}
    if target_scheme != "none":
        for entry in PHYLUM_SYNONYMS:
            target = entry[target_scheme]
            for alias in entry["aliases"].split(","):
                lookup[("phylum", alias.strip().lower())] = target

    if synonyms_path is not None:
        if not synonyms_path.exists():
            raise TaxonomyRefused(f"arquivo de sinônimos não encontrado: {synonyms_path}")
        try:
            with synonyms_path.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh, delimiter="\t")
                req = {"rank", "source_name", "target_name"}
                if not reader.fieldnames or not req.issubset({f.strip().lower() for f in reader.fieldnames}):
                    raise TaxonomyRefused("arquivo de sinônimos precisa das colunas: rank, source_name, target_name")
                for row in reader:
                    norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
                    r = norm["rank"].lower()
                    if r == "kingdom":
                        r = "domain"
                    if r in RANKS and norm["source_name"] and norm["target_name"]:
                        lookup[(r, norm["source_name"].lower())] = norm["target_name"]
        except UnicodeDecodeError as exc:
            raise TaxonomyRefused(input_file_error_message(synonyms_path, exc)) from None
    return lookup


def _harmonize_name(rank: str, name: str, target_scheme: str, lookup: dict[tuple[str, str], str]) -> str:
    # Exact lookup first
    hit = lookup.get((rank, name.lower()))
    if hit:
        return hit
    # Strip GTDB polyphyletic suffixes (e.g. Firmicutes_A -> Firmicutes) when mapping to ncbi/silva
    base = _GTDB_SUFFIX_RE.sub("", name)
    if base != name:
        hit_base = lookup.get((rank, base.lower()))
        if hit_base:
            return hit_base
        if target_scheme in ("ncbi", "silva"):
            return base
    return name


def check_taxonomy(
    taxonomy_path: Path,
    *,
    target_scheme: str = "none",
    synonyms_path: Path | None = None,
    rules: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate hierarchy, detect ambiguities/organelles, and optionally harmonize taxonomy."""
    if target_scheme not in SCHEMES:
        raise TaxonomyRefused(f"target_scheme inválido: {target_scheme}; aceitos: {', '.join(SCHEMES)}")

    fmt, records = _load_taxonomy_rows(taxonomy_path)
    if not records:
        raise TaxonomyRefused("nenhum registro de taxonomia encontrado")

    absent = ranks_without_column(records)
    lookup = _build_synonym_lookup(target_scheme, synonyms_path)
    n = len(records)

    assigned_counts: Counter = Counter()
    unique_taxa: dict[str, set[str]] = {r: set() for r in RANKS}
    parents_by_node: dict[tuple[str, str], set[tuple[str | None, ...]]] = defaultdict(set)
    hierarchy_gaps: list[dict[str, Any]] = []

    organelle_counts = {
        "mitochondria": 0,
        "chloroplast": 0,
        "eukaryota": 0,
        "archaea": 0,
        "bacteria": 0,
        "unassigned_all_ranks": 0,
    }

    mappings_applied: Counter = Counter()
    harmonized_rows: list[dict[str, Any]] = []

    for rec in records:
        fid = rec["feature_id"]
        orig_ranks = rec["ranks"]
        new_ranks: dict[str, str | None] = {}

        for r in RANKS:
            val = orig_ranks[r]
            if val is not None and (target_scheme != "none" or synonyms_path is not None):
                mapped = _harmonize_name(r, val, target_scheme, lookup)
                if mapped != val:
                    mappings_applied[(r, val, mapped)] += 1
                new_ranks[r] = mapped
            else:
                new_ranks[r] = val

        # Hierarchy gap check: any assigned rank after an unassigned ancestor
        seen_none_rank: str | None = None
        for r in RANKS:
            if r in absent:
                continue
            if new_ranks[r] is None:
                if seen_none_rank is None:
                    seen_none_rank = r
            else:
                assigned_counts[r] += 1
                unique_taxa[r].add(new_ranks[r])
                if seen_none_rank is not None:
                    hierarchy_gaps.append(
                        {
                            "feature_id": fid,
                            "missing_ancestor_rank": seen_none_rank,
                            "assigned_child_rank": r,
                            "assigned_child_name": new_ranks[r],
                        }
                    )
                    break

        # Parent-child tracking for homonym/polyphyletic detection
        for idx, r in enumerate(RANKS):
            val = new_ranks[r]
            if val is None:
                continue
            if idx > 0:
                parent_lineage = tuple(new_ranks[RANKS[j]] for j in range(idx))
                parents_by_node[(r, val)].add(parent_lineage)

        # Organelle & domain tallies
        all_vals_lower = [v.lower() for v in new_ranks.values() if v is not None]
        if not all_vals_lower:
            organelle_counts["unassigned_all_ranks"] += 1
        if any("mitochondria" in v for v in all_vals_lower):
            organelle_counts["mitochondria"] += 1
        if any("chloroplast" in v for v in all_vals_lower):
            organelle_counts["chloroplast"] += 1
        dom = (new_ranks["domain"] or "").lower()
        if "eukaryot" in dom:
            organelle_counts["eukaryota"] += 1
        elif "archae" in dom:
            organelle_counts["archaea"] += 1
        elif "bacteri" in dom:
            organelle_counts["bacteria"] += 1

        harmonized_rows.append({"feature_id": fid, **new_ranks})

    ambiguous_nodes: list[dict[str, Any]] = []
    for (rank, name), lineages in sorted(parents_by_node.items()):
        if len(lineages) > 1:
            ambiguous_nodes.append(
                {
                    "rank": rank,
                    "name": name,
                    "parent_lineage_count": len(lineages),
                    "parent_lineages": [
                        ";".join(p or "<unassigned>" for p in lin)
                        for lin in sorted(lineages, key=lambda lin: [p or "" for p in lin])
                    ],
                }
            )

    active_rules = rules or {}
    rank_summary: dict[str, dict[str, Any]] = {}
    rule_evaluations: list[dict[str, Any]] = []
    for r in RANKS:
        if r in absent:
            continue
        ass = int(assigned_counts[r])
        unass = n - ass
        unass_pct = round(100.0 * unass / n, 4)
        metric_key = f"taxonomy.unassigned_{r}_pct"
        rule_ref, verdict = _eval_rule(metric_key, unass_pct, active_rules)
        rank_summary[r] = {
            "assigned": ass,
            "unassigned": unass,
            "assigned_pct": round(100.0 * ass / n, 4),
            "unassigned_pct": unass_pct,
            "unique_taxa": len(unique_taxa[r]),
            "rule": rule_ref,
            "rule_result": verdict,
        }
        if rule_ref is not None:
            rule_evaluations.append(
                {"metric": metric_key, "value": unass_pct, "rule": rule_ref, "result": verdict}
            )

    mapping_rows = [
        {"rank": r, "from": src, "to": dst, "features_updated": int(cnt)}
        for (r, src, dst), cnt in sorted(mappings_applied.items(), key=lambda x: (-x[1], x[0]))
    ]

    summary = {
        "input_format": fmt,
        "target_scheme": target_scheme,
        "features_total": n,
        "features_ranked_by_position": sum(1 for rec in records if rec.get("by_position")),
        "ranks_without_column": list(absent),
        "rank_summary": rank_summary,
        "organelle_and_domain_counts": organelle_counts,
        "hierarchy_gaps_count": len(hierarchy_gaps),
        "hierarchy_gaps": hierarchy_gaps[:100],
        "ambiguous_parent_nodes_count": len(ambiguous_nodes),
        "ambiguous_parent_nodes": ambiguous_nodes[:100],
        "harmonization_changes_total": sum(m["features_updated"] for m in mapping_rows),
        "harmonization_mappings": mapping_rows,
        "rule_evaluations": rule_evaluations,
    }
    return summary, harmonized_rows


def run_taxonomy_check(
    ws: Workspace,
    *,
    taxonomy_path: Path,
    target_scheme: str = "none",
    synonyms_path: Path | None = None,
    run: str | None = None,
) -> dict[str, Any]:
    """Run taxonomy hierarchy check & harmonization in a workspace and append ledger event."""
    rules = load_rules(ws.rules_file)
    summary, harmonized_rows = check_taxonomy(
        taxonomy_path,
        target_scheme=target_scheme,
        synonyms_path=synonyms_path,
        rules=rules,
    )

    suffix = f"_{run}" if run else ""
    tsv_lines = ["feature_id\t" + "\t".join(RANKS)]
    for row in harmonized_rows:
        vals = [row[r] or "" for r in RANKS]
        tsv_lines.append(f"{row['feature_id']}\t" + "\t".join(vals))
    harm_path = ws.metrics_dir / f"taxonomy_harmonized{suffix}.tsv"
    harm_sha = write_text_atomic(harm_path, "\n".join(tsv_lines) + "\n")

    sources: dict[str, Any] = {
        "taxonomy": {"path": str(taxonomy_path), "sha256": sha256_file(taxonomy_path)},
    }
    if synonyms_path is not None:
        sources["synonyms"] = {"path": str(synonyms_path), "sha256": sha256_file(synonyms_path)}
    if ws.rules_file.exists():
        sources["rules"] = {"path": str(ws.rules_file), "sha256": sha256_file(ws.rules_file)}

    out_path = ws.metrics_dir / f"taxonomy_check{suffix}.json"
    payload = {
        "workspace": ws.name,
        "run": run or "taxonomy",
        "generated_at": utc_iso(),
        "sources": sources,
        "harmonized_table": {"path": str(harm_path), "sha256": harm_sha},
        **summary,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "taxonomy_checked",
        {
            "run": run or "taxonomy",
            "target_scheme": target_scheme,
            "features_total": summary["features_total"],
            "hierarchy_gaps_count": summary["hierarchy_gaps_count"],
            "ambiguous_parent_nodes_count": summary["ambiguous_parent_nodes_count"],
            "harmonization_changes_total": summary["harmonization_changes_total"],
            "organelle_and_domain_counts": summary["organelle_and_domain_counts"],
            "sources": sources,
            "harmonized_table": payload["harmonized_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        "harmonized_table": payload["harmonized_table"],
        **summary,
    }
