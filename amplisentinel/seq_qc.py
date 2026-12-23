"""ASV / representative sequence quality audit (`amplisentinel seq-qc`).

Inspects a FASTA file (plain, `.gz`, or QIIME 2 `FeatureData[Sequence]` `.qza`) and
reports exact factual sequence metrics: length distribution and Tukey IQR outlier counts,
optional declared min/max length bound violations, GC% quartiles, ambiguous/non-ACGT
bases, homopolymer runs, exact sequence duplicates, reverse-complement duplicates
(mixed strand orientation), and per-sequence Shannon base entropy.

Data only: never recommends length cutoffs or sequence filtering thresholds.
"""

from __future__ import annotations

import gzip
import math
import zipfile
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .common import sha256_file, utc_iso, write_json_atomic, write_text_atomic
from .workspace import Workspace

_COMP = str.maketrans(
    "ACGTRYSWKMBDHVN",
    "TGCAYRSWMKVHDBN",
)


class SeqQcRefused(Exception):
    pass


def _revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def _max_homopolymer(seq: str) -> tuple[int, str]:
    if not seq:
        return 0, ""
    best_len = 1
    best_base = seq[0]
    cur_len = 1
    cur_base = seq[0]
    for ch in seq[1:]:
        if ch == cur_base:
            cur_len += 1
            if cur_len > best_len:
                best_len = cur_len
                best_base = cur_base
        else:
            cur_base = ch
            cur_len = 1
    return best_len, best_base


def _base_entropy_bits(seq: str) -> float:
    if not seq:
        return 0.0
    counts = Counter(ch for ch in seq if ch in "ACGT")
    total = sum(counts.values())
    if total == 0:
        return 0.0
    ent = 0.0
    for c in counts.values():
        p = c / float(total)
        ent -= p * math.log2(p)
    return ent


def _load_fasta_records(path: Path) -> tuple[list[tuple[str, str]], str | None]:
    if not path.is_file():
        raise SeqQcRefused(f"arquivo FASTA não encontrado: {path}")
    qza_uuid: str | None = None
    if path.suffix.lower() == ".qza":
        try:
            with zipfile.ZipFile(path, "r") as zf:
                fa_names = [n for n in zf.namelist() if n.endswith("/data/dna-sequences.fasta")]
                if not fa_names:
                    raise SeqQcRefused(f".qza não contém data/dna-sequences.fasta: {path}")
                fa_name = min(fa_names)
                qza_uuid = fa_name.split("/")[0]
                text = zf.read(fa_name).decode("utf-8", errors="replace")
        except zipfile.BadZipFile:
            raise SeqQcRefused(f".qza corrompido ou inválido: {path}") from None
        lines = text.splitlines()
    elif path.suffix.lower() == ".gz":
        try:
            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
                lines = fh.read().splitlines()
        except (gzip.BadGzipFile, zlib.error, EOFError):
            raise SeqQcRefused(f"arquivo .gz corrompido ou incompleto: {path}") from None
    else:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

    records: list[tuple[str, str]] = []
    cur_id: str | None = None
    cur_chunks: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_id is not None:
                records.append((cur_id, "".join(cur_chunks).upper().replace("U", "T")))
            cur_id = line[1:].split()[0] if line[1:].strip() else ""
            cur_chunks = []
        else:
            if cur_id is None:
                raise SeqQcRefused(f"arquivo não está em formato FASTA válido: {path}")
            cur_chunks.append(line)
    if cur_id is not None:
        records.append((cur_id, "".join(cur_chunks).upper().replace("U", "T")))
    if not records:
        raise SeqQcRefused(f"nenhuma sequência encontrada em: {path}")
    return records, qza_uuid


def run_seq_qc(
    ws: Workspace,
    *,
    fasta_path: Path,
    run: str | None = None,
    min_length: int | None = None,
    max_length: int | None = None,
    homopolymer_min: int = 6,
) -> dict[str, Any]:
    """Audit ASV/representative FASTA sequences, write atomic outputs + ledger."""
    if homopolymer_min < 2 or homopolymer_min > 100:
        raise SeqQcRefused("--homopolymer-min deve estar entre 2 e 100")
    if min_length is not None and min_length < 1:
        raise SeqQcRefused("--min-length deve ser >= 1")
    if max_length is not None and min_length is not None and max_length < min_length:
        raise SeqQcRefused("--max-length deve ser >= --min-length")

    records, qza_uuid = _load_fasta_records(fasta_path)
    ids = [r[0] for r in records]
    id_counts = Counter(ids)
    duplicate_ids = sorted(k for k, v in id_counts.items() if v > 1)

    seq_to_ids: dict[str, list[str]] = {}
    for fid, seq in records:
        seq_to_ids.setdefault(seq, []).append(fid)
    seq_set = set(seq_to_ids)

    non_acgt_counts: Counter[str] = Counter()
    hp_base_counts: Counter[str] = Counter()
    lengths: list[int] = []
    gcs: list[float] = []
    entropies: list[float] = []
    rows: list[dict[str, Any]] = []

    empty_count = 0
    seq_with_n = 0
    total_n = 0
    seq_with_non_acgt = 0
    seq_with_hp = 0
    max_hp_overall = 0
    rc_dup_seqs = 0
    low_entropy_count = 0

    for fid, seq in records:
        L = len(seq)
        lengths.append(L)
        if L == 0:
            empty_count += 1
        gc = (100.0 * (seq.count("G") + seq.count("C")) / L) if L > 0 else 0.0
        gcs.append(gc)

        n_cnt = seq.count("N")
        total_n += n_cnt
        if n_cnt > 0:
            seq_with_n += 1

        non_acgt = [ch for ch in seq if ch not in "ACGT"]
        if non_acgt:
            seq_with_non_acgt += 1
            non_acgt_counts.update(non_acgt)

        hp_len, hp_base = _max_homopolymer(seq)
        max_hp_overall = max(max_hp_overall, hp_len)
        if hp_len >= homopolymer_min:
            seq_with_hp += 1
            hp_base_counts[hp_base] += 1

        ent = _base_entropy_bits(seq)
        entropies.append(ent)
        if L > 0 and ent < 1.2:
            low_entropy_count += 1

        exact_dup_cnt = len(seq_to_ids[seq])
        rc = _revcomp(seq)
        has_rc_dup = bool(L > 0 and rc != seq and rc in seq_set)
        if has_rc_dup:
            rc_dup_seqs += 1

        rows.append(
            {
                "feature_id": fid,
                "length": L,
                "gc_pct": round(gc, 4),
                "n_count": n_cnt,
                "non_acgt_count": len(non_acgt),
                "max_homopolymer": hp_len,
                "homopolymer_base": hp_base,
                "base_entropy_bits": round(ent, 4),
                "exact_seq_copies": exact_dup_cnt,
                "rc_match_in_file": has_rc_dup,
            }
        )

    arr_len = np.array(lengths, dtype=float)
    q25, med, q75 = [float(x) for x in np.percentile(arr_len, [25, 50, 75])]
    p05, p95 = [float(x) for x in np.percentile(arr_len, [5, 95])]
    iqr = q75 - q25
    tukey_lo = q25 - 1.5 * iqr
    tukey_hi = q75 + 1.5 * iqr
    tukey_low_cnt = int(np.sum(arr_len < tukey_lo))
    tukey_high_cnt = int(np.sum(arr_len > tukey_hi))

    below_min = int(np.sum(arr_len < min_length)) if min_length is not None else None
    above_max = int(np.sum(arr_len > max_length)) if max_length is not None else None

    arr_gc = np.array(gcs, dtype=float)
    gc_q25, gc_med, gc_q75 = [float(x) for x in np.percentile(arr_gc, [25, 50, 75])]

    # Compact length distribution (top 15 exact lengths or histogram buckets)
    len_counts = Counter(lengths)
    exact_dup_groups = sum(1 for v in seq_to_ids.values() if len(v) > 1)
    exact_dup_excess = sum(len(v) - 1 for v in seq_to_ids.values() if len(v) > 1)

    suffix = f"_{run}" if run else ""
    tsv_cols = [
        "feature_id",
        "length",
        "gc_pct",
        "n_count",
        "non_acgt_count",
        "max_homopolymer",
        "homopolymer_base",
        "base_entropy_bits",
        "exact_seq_copies",
        "rc_match_in_file",
    ]
    tsv_lines = ["\t".join(tsv_cols)]
    for row in rows:
        tsv_lines.append("\t".join(str(row[c]) for c in tsv_cols))
    tsv_path = ws.metrics_dir / f"seq_qc{suffix}.tsv"
    tsv_sha = write_text_atomic(tsv_path, "\n".join(tsv_lines) + "\n")

    source = {"path": str(fasta_path), "sha256": sha256_file(fasta_path), "qza_uuid": qza_uuid}
    out_path = ws.metrics_dir / f"seq_qc{suffix}.json"
    payload = {
        "workspace": ws.name,
        "run": run,
        "generated_at": utc_iso(),
        "sequences_total": len(records),
        "empty_sequences": empty_count,
        "duplicate_ids_count": len(duplicate_ids),
        "duplicate_ids": duplicate_ids[:50],
        "exact_duplicate_sequence_groups": exact_dup_groups,
        "exact_duplicate_excess_records": exact_dup_excess,
        "reverse_complement_duplicate_sequences": rc_dup_seqs,
        "length_summary": {
            "min": int(arr_len.min()),
            "p05": round(p05, 2),
            "q25": round(q25, 2),
            "median": round(med, 2),
            "mean": round(float(arr_len.mean()), 2),
            "q75": round(q75, 2),
            "p95": round(p95, 2),
            "max": int(arr_len.max()),
            "sd": round(float(arr_len.std(ddof=1)) if arr_len.size > 1 else 0.0, 2),
            "iqr": round(iqr, 2),
            "tukey_low_bound": round(tukey_lo, 2),
            "tukey_high_bound": round(tukey_hi, 2),
            "tukey_low_outliers": tukey_low_cnt,
            "tukey_high_outliers": tukey_high_cnt,
            "declared_min_length": min_length,
            "declared_max_length": max_length,
            "below_declared_min": below_min,
            "above_declared_max": above_max,
            "top_lengths": [{"length": int(k), "count": int(v)} for k, v in len_counts.most_common(12)],
        },
        "gc_pct_summary": {
            "min": round(float(arr_gc.min()), 4),
            "q25": round(gc_q25, 4),
            "median": round(gc_med, 4),
            "mean": round(float(arr_gc.mean()), 4),
            "q75": round(gc_q75, 4),
            "max": round(float(arr_gc.max()), 4),
        },
        "ambiguous_bases": {
            "sequences_with_n": seq_with_n,
            "total_n_bases": total_n,
            "sequences_with_non_acgt": seq_with_non_acgt,
            "non_acgt_counts": dict(sorted(non_acgt_counts.items())),
        },
        "homopolymers": {
            "threshold": int(homopolymer_min),
            "max_run_length": int(max_hp_overall),
            "sequences_at_or_above_threshold": seq_with_hp,
            "counts_by_base": dict(sorted(hp_base_counts.items())),
        },
        "entropy_summary": {
            "median_bits": round(float(np.median(entropies)), 4),
            "min_bits": round(float(np.min(entropies)), 4),
            "sequences_below_1_2_bits": low_entropy_count,
        },
        "source": source,
        "sequences_table": {"path": str(tsv_path), "sha256": tsv_sha},
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "seq_qc_recorded",
        {
            "run": run or "seq_qc",
            "sequences_total": len(records),
            "length_median": payload["length_summary"]["median"],
            "gc_median": payload["gc_pct_summary"]["median"],
            "sequences_with_n": seq_with_n,
            "homopolymer_threshold": int(homopolymer_min),
            "sequences_with_homopolymer": seq_with_hp,
            "exact_duplicate_sequence_groups": exact_dup_groups,
            "reverse_complement_duplicate_sequences": rc_dup_seqs,
            "source": source,
            "sequences_table": payload["sequences_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}
