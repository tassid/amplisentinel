"""Cross-run ASV sequence indexer and similarity searcher.

`amplisentinel asv-search` indexes representative ASV FASTA files across runs
in a workspace (either auto-discovered under `runs/<RUN>/results/dada2/*.fasta`
or provided explicitly via `--fasta RUN=path.fasta`), computing:
- Exact MD5/SHA-256 hash, length, and GC% per unique sequence.
- Cross-run sharing matrix (which exact ASV sequences appear in multiple runs).
- Optional query search (`--query <DNA>` or `--query-fasta <file>`) supporting
  exact match (forward and reverse complement), substring match, and k-mer
  Jaccard similarity (`k=8`).

Numbers, sequences, and hashes only; never gives opinions.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

from .common import sha256_file, utc_iso, write_json_atomic, write_text_atomic
from .primers import PrimersRefused, normalize_iupac, reverse_complement
from .workspace import Workspace


class AsvSearchRefused(Exception):
    """ASV indexing or search could not start."""


def parse_fasta(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        raise AsvSearchRefused(f"arquivo FASTA não encontrado: {path}")
    records: list[tuple[str, str]] = []
    cur_id: str | None = None
    chunks: list[str] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_id is not None:
                records.append((cur_id, "".join(chunks).upper()))
            cur_id = line[1:].split()[0]
            chunks = []
        else:
            chunks.append(line)
    if cur_id is not None:
        records.append((cur_id, "".join(chunks).upper()))
    if not records:
        raise AsvSearchRefused(f"nenhuma sequência encontrada em {path}")
    return records


def _kmers(seq: str, k: int = 8) -> set[str]:
    if len(seq) < k:
        return {seq} if seq else set()
    return {seq[i : i + k] for i in range(len(seq) - k + 1)}


def _discover_run_fastas(ws: Workspace) -> dict[str, Path]:
    found: dict[str, Path] = {}
    runs_root = ws.root / "runs"
    if not runs_root.exists():
        return found
    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        for rel in (
            Path("results/dada2/ASV_seqs.fasta"),
            Path("results/dada2/ASV_seqs.len.fasta"),
            Path("results/qiime2/representative_sequences/dna-sequences.fasta"),
        ):
            cand = run_dir / rel
            if cand.exists() and cand.is_file():
                found[run_dir.name] = cand
                break
    return found


def run_asv_search(
    ws: Workspace,
    *,
    fasta_map: dict[str, Path] | None = None,
    query_seq: str | None = None,
    query_fasta: Path | None = None,
    kmer_size: int = 8,
    min_jaccard: float = 0.3,
    top_k: int = 20,
) -> dict[str, Any]:
    """Index ASV sequences across runs and optionally search query sequence(s)."""
    if kmer_size < 3:
        raise AsvSearchRefused("kmer_size precisa ser >= 3")
    if not (0.0 <= min_jaccard <= 1.0):
        raise AsvSearchRefused("min_jaccard precisa estar entre 0.0 e 1.0")

    fastas = dict(fasta_map) if fasta_map else _discover_run_fastas(ws)
    if not fastas:
        raise AsvSearchRefused(
            "nenhum FASTA de ASVs encontrado (use --fasta RUN=caminho.fasta ou processe corridas antes)"
        )

    seq_index: dict[str, dict[str, Any]] = {}
    sources: dict[str, dict[str, str]] = {}
    per_run_counts: dict[str, int] = {}

    for rname, fpath in sorted(fastas.items()):
        recs = parse_fasta(fpath)
        sources[rname] = {"path": str(fpath), "sha256": sha256_file(fpath)}
        per_run_counts[rname] = len(recs)
        for fid, seq in recs:
            seq_md5 = hashlib.md5(seq.encode("utf-8"), usedforsecurity=False).hexdigest()
            entry = seq_index.get(seq)
            if entry is None:
                gc = round(100.0 * (seq.count("G") + seq.count("C")) / len(seq), 4) if seq else 0.0
                entry = {
                    "seq_md5": seq_md5,
                    "length": len(seq),
                    "gc_pct": gc,
                    "sequence": seq,
                    "occurrences": defaultdict(list),
                }
                seq_index[seq] = entry
            entry["occurrences"][rname].append(fid)

    shared_rows: list[dict[str, Any]] = []
    shared_count = 0
    for seq, entry in sorted(seq_index.items(), key=lambda kv: (-len(kv[1]["occurrences"]), kv[1]["seq_md5"])):
        runs_present = sorted(entry["occurrences"].keys())
        if len(runs_present) >= 2:
            shared_count += 1
        shared_rows.append(
            {
                "seq_md5": entry["seq_md5"],
                "length": entry["length"],
                "gc_pct": entry["gc_pct"],
                "runs_count": len(runs_present),
                "runs": ",".join(runs_present),
                "feature_ids": ";".join(
                    f"{r}:{','.join(entry['occurrences'][r])}" for r in runs_present
                ),
            }
        )

    tsv_lines = ["seq_md5\tlength\tgc_pct\truns_count\truns\tfeature_ids"]
    for row in shared_rows:
        tsv_lines.append(
            f"{row['seq_md5']}\t{row['length']}\t{row['gc_pct']}\t{row['runs_count']}\t{row['runs']}\t{row['feature_ids']}"
        )
    shared_tsv_path = ws.metrics_dir / "asv_shared.tsv"
    shared_tsv_sha = write_text_atomic(shared_tsv_path, "\n".join(tsv_lines) + "\n")

    queries: list[tuple[str, str]] = []
    if query_seq:
        try:
            q_norm = normalize_iupac(query_seq)
        except PrimersRefused as exc:
            raise AsvSearchRefused(str(exc)) from None
        queries.append(("query_cli", q_norm))
    if query_fasta is not None:
        queries.extend(parse_fasta(query_fasta))
        sources["query_fasta"] = {"path": str(query_fasta), "sha256": sha256_file(query_fasta)}

    query_results: list[dict[str, Any]] = []
    if queries:
        index_kmers = {seq: _kmers(seq, kmer_size) for seq in seq_index}
        for qid, qseq in queries:
            try:
                qrc = reverse_complement(qseq)
            except PrimersRefused:
                qrc = ""
            qk_fwd = _kmers(qseq, kmer_size)
            qk_rc = _kmers(qrc, kmer_size) if qrc else set()
            hits: list[dict[str, Any]] = []
            for seq, entry in seq_index.items():
                exact_fwd = seq == qseq
                exact_rc = bool(qrc) and seq == qrc
                sub_fwd = (not exact_fwd) and (qseq in seq or seq in qseq)
                sub_rc = (not exact_rc) and bool(qrc) and (qrc in seq or seq in qrc)
                tk = index_kmers[seq]
                j_fwd = len(qk_fwd & tk) / len(qk_fwd | tk) if (qk_fwd | tk) else 0.0
                j_rc = len(qk_rc & tk) / len(qk_rc | tk) if (qk_rc | tk) else 0.0
                best_j = max(j_fwd, j_rc)
                strand = "+" if j_fwd >= j_rc else "-"
                if exact_fwd or exact_rc or sub_fwd or sub_rc or best_j >= min_jaccard:
                    match_type = (
                        "exact"
                        if (exact_fwd or exact_rc)
                        else ("substring" if (sub_fwd or sub_rc) else "kmer")
                    )
                    hits.append(
                        {
                            "seq_md5": entry["seq_md5"],
                            "length": entry["length"],
                            "strand": "+" if (exact_fwd or sub_fwd) else ("-" if (exact_rc or sub_rc) else strand),
                            "match_type": match_type,
                            "kmer_jaccard": round(float(best_j), 6),
                            "runs": sorted(entry["occurrences"].keys()),
                            "occurrences": dict(entry["occurrences"]),
                        }
                    )
            hits.sort(
                key=lambda h: (
                    0 if h["match_type"] == "exact" else (1 if h["match_type"] == "substring" else 2),
                    -h["kmer_jaccard"],
                    h["seq_md5"],
                )
            )
            query_results.append(
                {
                    "query_id": qid,
                    "query_length": len(qseq),
                    "hits_count": len(hits),
                    "hits": hits[:top_k],
                }
            )

    out_path = ws.metrics_dir / "asv_search.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "runs_indexed": len(fastas),
        "asvs_per_run": per_run_counts,
        "unique_sequences_total": len(seq_index),
        "shared_across_runs_count": shared_count,
        "kmer_size": kmer_size,
        "min_jaccard": min_jaccard,
        "sources": sources,
        "shared_table": {"path": str(shared_tsv_path), "sha256": shared_tsv_sha},
        "queries": query_results,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "asv_searched",
        {
            "run": "asv_search",
            "runs_indexed": len(fastas),
            "unique_sequences_total": len(seq_index),
            "shared_across_runs_count": shared_count,
            "queries_count": len(query_results),
            "sources": sources,
            "shared_table": payload["shared_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        **payload,
    }
