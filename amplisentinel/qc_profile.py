"""FASTQ Phred quality profile and factual R1/R2 overlap calculator.

`amplisentinel qc-profile <RUN>` reads Phred+33 quality strings from FASTQ or
FASTQ.gz files and reports:
- Per-orientation (R1 / R2 / SE) read length quartiles, GC%, N-base fraction,
  and Expected Error (EE = sum(10^(-Q/10))) distribution.
- Per-cycle Phred quartiles (Q10, Q25, Q50/median, Q75, mean) and percentage of
  reads reaching each cycle.
- Exact drop coordinates (first cycle where median Phred falls below Q30, Q25,
  or Q20, and first cycle where fewer than 75% of reads remain).
- Optional R1/R2 arithmetic overlap table when `--amplicon-length` is provided
  by the researcher, including exact survival counts for declared `--trunc-f`,
  `--trunc-r`, `--trim-left-f`, `--trim-left-r`, `--max-ee-f`, and `--max-ee-r`.

Numbers only. Never chooses or recommends truncation lengths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .common import sha256_file, utc_iso, write_json_atomic, write_text_atomic
from .primers import (
    PrimersRefused,
    _detect_mate,
    _discover_fastq_files,
    iter_fastq_records,
    own_files,
)
from .samplesheet import resolve_path
from .workspace import Workspace


class QcProfileRefused(Exception):
    """QC profile calculation could not start."""


def _phred_to_ee_table(max_q: int = 93) -> np.ndarray:
    qs = np.arange(max_q + 1, dtype=float)
    return np.power(10.0, -qs / 10.0)


_EE_TABLE = _phred_to_ee_table()


def _first_cycle_below(cycles: list[dict[str, Any]], key: str, threshold: float) -> int | None:
    for c in cycles:
        if c[key] < threshold:
            return int(c["cycle"])
    return None


def _summarize_orientation(
    seqs_quals: list[tuple[str, str]],
    *,
    phred_offset: int = 33,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[np.ndarray]]:
    """Compute summary stats, per-cycle Phred profile, and raw Q arrays for one mate."""
    n = len(seqs_quals)
    if n == 0:
        return {"reads_checked": 0}, [], []

    lengths = np.empty(n, dtype=int)
    gc_pcts = np.empty(n, dtype=float)
    has_n = np.zeros(n, dtype=bool)
    ees = np.empty(n, dtype=float)
    q_arrays: list[np.ndarray] = []

    max_len = 0
    for idx, (seq, qual) in enumerate(seqs_quals):
        rlen = min(len(seq), len(qual))
        lengths[idx] = rlen
        max_len = max(max_len, rlen)
        if rlen > 0:
            s = seq[:rlen]
            gc = s.count("G") + s.count("C")
            gc_pcts[idx] = 100.0 * gc / rlen
            has_n[idx] = "N" in s
            q_arr = np.frombuffer(qual[:rlen].encode("ascii", errors="ignore"), dtype=np.uint8).astype(int) - phred_offset
            q_arr = np.clip(q_arr, 0, len(_EE_TABLE) - 1)
            ees[idx] = float(_EE_TABLE[q_arr].sum())
            q_arrays.append(q_arr)
        else:
            gc_pcts[idx] = 0.0
            ees[idx] = 0.0
            q_arrays.append(np.empty((0,), dtype=int))

    # Build padded matrix (n x max_len) with -1 sentinel for shorter reads.
    mat = np.full((n, max_len), -1, dtype=np.int16)
    for idx, q_arr in enumerate(q_arrays):
        if q_arr.size:
            mat[idx, : q_arr.size] = q_arr

    cycles: list[dict[str, Any]] = []
    for pos in range(max_len):
        col = mat[:, pos]
        valid = col[col >= 0]
        cnt = int(valid.size)
        if cnt == 0:
            continue
        q10, q25, q50, q75 = np.percentile(valid, [10, 25, 50, 75])
        cycles.append(
            {
                "cycle": pos + 1,
                "reads_reaching": cnt,
                "pct_reads_reaching": round(100.0 * cnt / n, 4),
                "q10": round(float(q10), 2),
                "q25": round(float(q25), 2),
                "q50_median": round(float(q50), 2),
                "q75": round(float(q75), 2),
                "mean_q": round(float(np.mean(valid)), 2),
            }
        )

    len_p10, len_med, len_p90 = np.percentile(lengths, [10, 50, 90])
    ee_med, ee_p75, ee_p90 = np.percentile(ees, [50, 75, 90])

    summary = {
        "reads_checked": n,
        "length_min": int(lengths.min()),
        "length_p10": round(float(len_p10), 2),
        "length_median": round(float(len_med), 2),
        "length_p90": round(float(len_p90), 2),
        "length_max": int(lengths.max()),
        "gc_pct_mean": round(float(gc_pcts.mean()), 4),
        "reads_with_N_count": int(has_n.sum()),
        "reads_with_N_pct": round(100.0 * float(has_n.sum()) / n, 4),
        "expected_errors_median": round(float(ee_med), 4),
        "expected_errors_p75": round(float(ee_p75), 4),
        "expected_errors_p90": round(float(ee_p90), 4),
        "pct_reads_ee_le_2": round(100.0 * float(np.sum(ees <= 2.0)) / n, 4),
        "pct_reads_ee_le_5": round(100.0 * float(np.sum(ees <= 5.0)) / n, 4),
        "first_cycle_median_below_q30": _first_cycle_below(cycles, "q50_median", 30.0),
        "first_cycle_median_below_q25": _first_cycle_below(cycles, "q50_median", 25.0),
        "first_cycle_median_below_q20": _first_cycle_below(cycles, "q50_median", 20.0),
        "first_cycle_reads_below_75pct": _first_cycle_below(cycles, "pct_reads_reaching", 75.0),
    }
    return summary, cycles, q_arrays


def _evaluate_truncation_scenario(
    label: str,
    *,
    q_r1: list[np.ndarray],
    q_r2: list[np.ndarray],
    trunc_f: int,
    trunc_r: int,
    trim_left_f: int,
    trim_left_r: int,
    amplicon_length: int,
    max_ee_f: float,
    max_ee_r: float,
) -> dict[str, Any]:
    """Evaluate exact survival fractions and arithmetic overlap for a given (trunc_f, trunc_r)."""
    eff_f = max(0, trunc_f - trim_left_f)
    eff_r = max(0, trunc_r - trim_left_r)
    overlap_bp = eff_f + eff_r - amplicon_length

    def _survive(q_list: list[np.ndarray], tlen: int, tleft: int, max_ee: float) -> tuple[int, int]:
        if not q_list or tlen <= tleft:
            return 0, len(q_list)
        kept = 0
        for q_arr in q_list:
            if q_arr.size < tlen:
                continue
            sub = q_arr[tleft:tlen]
            if float(_EE_TABLE[sub].sum()) <= max_ee:
                kept += 1
        return kept, len(q_list)

    k1, n1 = _survive(q_r1, trunc_f, trim_left_f, max_ee_f)
    k2, n2 = _survive(q_r2, trunc_r, trim_left_r, max_ee_r)
    return {
        "scenario": label,
        "trunc_f": int(trunc_f),
        "trunc_r": int(trunc_r),
        "trim_left_f": int(trim_left_f),
        "trim_left_r": int(trim_left_r),
        "effective_len_f": int(eff_f),
        "effective_len_r": int(eff_r),
        "amplicon_length": int(amplicon_length),
        "overlap_bp": int(overlap_bp),
        "max_ee_f": float(max_ee_f),
        "max_ee_r": float(max_ee_r),
        "r1_surviving": k1,
        "r1_checked": n1,
        "r1_surviving_pct": round(100.0 * k1 / n1, 4) if n1 else 0.0,
        "r2_surviving": k2,
        "r2_checked": n2,
        "r2_surviving_pct": round(100.0 * k2 / n2, 4) if n2 else 0.0,
    }


def _cutoff_from_drop(summary: dict[str, Any], key: str) -> int:
    drop = summary.get(key)
    max_l = int(summary.get("length_max", 0))
    if drop is None:
        return max_l
    return max(0, int(drop) - 1)


def compute_qc_profile(
    fastq_files: list[Path],
    *,
    max_reads: int = 5000,
    amplicon_length: int | None = None,
    trunc_f: int | None = None,
    trunc_r: int | None = None,
    trim_left_f: int = 0,
    trim_left_r: int = 0,
    max_ee_f: float = 2.0,
    max_ee_r: float = 2.0,
    mates: dict[Path, str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute per-mate Phred quality profiles and optional overlap scenarios.

    `mates` gives R1, R2 or SE per file; without it the file name decides.
    """
    if max_reads < 1:
        raise QcProfileRefused("max_reads precisa ser >= 1")
    if amplicon_length is not None and amplicon_length < 1:
        raise QcProfileRefused("amplicon_length precisa ser >= 1")
    if trim_left_f < 0 or trim_left_r < 0:
        raise QcProfileRefused("trim_left_f e trim_left_r precisam ser >= 0")

    grouped_records: dict[str, list[tuple[str, str]]] = {"R1": [], "R2": [], "SE": []}
    file_entries: list[dict[str, Any]] = []

    for path in fastq_files:
        mate = mates[path] if mates else _detect_mate(path.name)
        try:
            recs = list(iter_fastq_records(path, max_reads=max_reads))
        except PrimersRefused as exc:
            raise QcProfileRefused(str(exc)) from None
        grouped_records[mate].extend(recs)
        file_entries.append(
            {
                "file": path.name,
                "path": str(path),
                "sha256": sha256_file(path),
                "mate": mate,
                "reads_checked": len(recs),
            }
        )

    orientations: dict[str, dict[str, Any]] = {}
    all_cycles: list[dict[str, Any]] = []
    q_by_mate: dict[str, list[np.ndarray]] = {}

    for mate in ("R1", "R2", "SE"):
        if not grouped_records[mate]:
            continue
        summary, cycles, q_arrs = _summarize_orientation(grouped_records[mate])
        orientations[mate] = summary
        q_by_mate[mate] = q_arrs
        for c in cycles:
            all_cycles.append({"mate": mate, **c})

    if not orientations:
        raise QcProfileRefused("nenhuma leitura válida encontrada nos arquivos FASTQ")

    overlap_scenarios: list[dict[str, Any]] = []
    if amplicon_length is not None and "R1" in orientations and "R2" in orientations:
        r1_sum = orientations["R1"]
        r2_sum = orientations["R2"]
        # Reference coordinate scenarios purely from observed Phred drop thresholds
        ref_pairs = [
            ("median_q30_drop", _cutoff_from_drop(r1_sum, "first_cycle_median_below_q30"), _cutoff_from_drop(r2_sum, "first_cycle_median_below_q30")),
            ("median_q25_drop", _cutoff_from_drop(r1_sum, "first_cycle_median_below_q25"), _cutoff_from_drop(r2_sum, "first_cycle_median_below_q25")),
            ("median_q20_drop", _cutoff_from_drop(r1_sum, "first_cycle_median_below_q20"), _cutoff_from_drop(r2_sum, "first_cycle_median_below_q20")),
        ]
        if trunc_f is not None and trunc_r is not None:
            ref_pairs.insert(0, ("declared_trunc", trunc_f, trunc_r))
        for label, tf, tr in ref_pairs:
            overlap_scenarios.append(
                _evaluate_truncation_scenario(
                    label,
                    q_r1=q_by_mate["R1"],
                    q_r2=q_by_mate["R2"],
                    trunc_f=tf,
                    trunc_r=tr,
                    trim_left_f=trim_left_f,
                    trim_left_r=trim_left_r,
                    amplicon_length=amplicon_length,
                    max_ee_f=max_ee_f,
                    max_ee_r=max_ee_r,
                )
            )

    summary_payload = {
        "files_checked": len(file_entries),
        "max_reads_per_file": max_reads,
        "amplicon_length": amplicon_length,
        "files": file_entries,
        "orientations": orientations,
        "overlap_scenarios": overlap_scenarios,
    }
    return summary_payload, all_cycles


def run_qc_profile(
    ws: Workspace,
    run: str,
    *,
    fastq_dir: Path | None = None,
    max_reads: int = 5000,
    amplicon_length: int | None = None,
    trunc_f: int | None = None,
    trunc_r: int | None = None,
    trim_left_f: int = 0,
    trim_left_r: int = 0,
    max_ee_f: float = 2.0,
    max_ee_r: float = 2.0,
) -> dict[str, Any]:
    """Run FASTQ QC profiling for a workspace run, write atomic outputs, and log to ledger."""
    runs = ws.runs()
    if fastq_dir is None:
        if run not in runs:
            raise QcProfileRefused(f"corrida desconhecida neste workspace: {run}")
        rc = runs[run]
        target_dir = resolve_path(ws.root, rc.samplesheet) if rc.samplesheet else ws.root / "runs" / run / "fastq"
    else:
        target_dir = fastq_dir

    try:
        mates = own_files(ws, runs[run]) if fastq_dir is None and runs[run].samplesheet else None
        fastq_files = list(mates) if mates else _discover_fastq_files(target_dir)
    except PrimersRefused as exc:
        raise QcProfileRefused(str(exc)) from None

    summary, cycles = compute_qc_profile(
        fastq_files,
        max_reads=max_reads,
        amplicon_length=amplicon_length,
        trunc_f=trunc_f,
        trunc_r=trunc_r,
        trim_left_f=trim_left_f,
        trim_left_r=trim_left_r,
        max_ee_f=max_ee_f,
        max_ee_r=max_ee_r,
        mates=mates,
    )

    cycles_lines = ["mate\tcycle\treads_reaching\tpct_reads_reaching\tq10\tq25\tq50_median\tq75\tmean_q"]
    for c in cycles:
        cycles_lines.append(
            f"{c['mate']}\t{c['cycle']}\t{c['reads_reaching']}\t{c['pct_reads_reaching']}\t"
            f"{c['q10']}\t{c['q25']}\t{c['q50_median']}\t{c['q75']}\t{c['mean_q']}"
        )
    cycles_path = ws.metrics_dir / f"qc_profile_{run}_cycles.tsv"
    cycles_sha = write_text_atomic(cycles_path, "\n".join(cycles_lines) + "\n")

    out_path = ws.metrics_dir / f"qc_profile_{run}.json"
    payload = {
        "workspace": ws.name,
        "run": run,
        "generated_at": utc_iso(),
        "fastq_dir": str(target_dir),
        "cycles_table": {"path": str(cycles_path), "sha256": cycles_sha},
        **summary,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "qc_profile_recorded",
        {
            "run": run,
            "fastq_dir": str(target_dir),
            "files_checked": summary["files_checked"],
            "orientations": summary["orientations"],
            "amplicon_length": amplicon_length,
            "overlap_scenarios": summary["overlap_scenarios"],
            "cycles_table": payload["cycles_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "run": run,
        "output": {"path": str(out_path), "sha256": out_sha},
        "cycles_table": payload["cycles_table"],
        **summary,
    }
