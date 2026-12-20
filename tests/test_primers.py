"""Tests for FASTQ primer, adapter, orientation, and read-through inspection."""

import gzip
import json
import re
from pathlib import Path

import pytest

from amplisentinel import primers
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace

FWD_515 = "GTGYCAGCMGCCGCGGTAA"  # 19 bp (IUPAC degenerate)
REV_806 = "GGACTACNVGGGTWTCTAAT"  # 20 bp (IUPAC degenerate)


def _write_fastq_gz(path: Path, seqs: list[str]) -> None:
    lines: list[str] = []
    for i, seq in enumerate(seqs, 1):
        lines.extend([f"@read{i}", seq, "+", "I" * len(seq)])
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _setup_run_with_fastqs(tmp_path: Path, r1_seqs: list[str], r2_seqs: list[str]) -> Workspace:
    ws = Workspace.create(tmp_path / "ws", name="bio")
    ws.runs_file.write_text(
        "runs:\n"
        "  P1:\n"
        "    region: V4\n"
        "    primers:\n"
        f"      forward: {FWD_515}\n"
        f"      reverse: {REV_806}\n",
        encoding="utf-8",
    )
    ws.state.register(["P1"])
    fq_dir = ws.root / "runs" / "P1" / "fastq"
    fq_dir.mkdir(parents=True, exist_ok=True)
    _write_fastq_gz(fq_dir / "SRR1_1.fastq.gz", r1_seqs)
    _write_fastq_gz(fq_dir / "SRR1_2.fastq.gz", r2_seqs)
    return ws


def test_primers_iupac_fuzzy_readthrough_adapters_and_rules(tmp_path):
    # Concrete reverse-complement of an 806R sequence (simulating 3' read-through in a real FASTQ read)
    rev_rc_concrete = primers.reverse_complement("GGACTACCGGGGTATCTAAT")
    # Concrete expansions of IUPAC degenerate 515F / 806R
    r1_reads = [
        "GTGCCAGCAGCCGCGGTAA" + "ACGT" * 20,  # exact IUPAC match
        "GTGTCAGCCGCCGCGGTAA" + "TGCA" * 15 + rev_rc_concrete,  # exact IUPAC + 3' read-through
        "GTGCCAGCAGCCGCGGTAT" + "CCGG" * 20,  # 1 mismatch (within 0.1 of 19 -> 1 mm allowed)
        "ATGCTAGCTAGCTAGCTAG" + "TCGTCGGCAGCGTCAGATGTGTATAAGAGACAG",  # no primer, has Nextera R1 adapter
    ]
    r2_reads = [
        "GGACTACCGGGGTATCTAAT" + "ACGT" * 20,  # exact IUPAC match
        "GGACTACAGGGGTATCTAAT" + "TGCA" * 20,  # exact IUPAC match
        "GGACTACTGGGGTATCTAAT" + "CCGG" * 20,  # exact IUPAC match
        "GGACTACGGGGGTATCTAAT" + "TTAA" * 20,  # exact IUPAC match
    ]
    ws = _setup_run_with_fastqs(tmp_path, r1_reads, r2_reads)
    ws.rules_file.write_text("primers:\n  found_pct_min: 80\n", encoding="utf-8")

    res = primers.run_primers(ws, "P1")
    # 3/4 R1 + 4/4 R2 = 7/8 = 87.5%
    assert res["files_checked"] == 2
    assert res["total_reads_checked"] == 8
    assert res["declared_primers"]["found_pct"] == 87.5
    assert res["rule_evaluation"]["result"] == "within"
    assert res["rule_evaluation"]["rule"] == "primers.found_pct_min"

    r1_info = next(f for f in res["files"] if f["mate"] == "R1")
    assert r1_info["declared"]["forward_5prime_hits"] == 3
    assert r1_info["declared"]["readthrough_rev_rc_hits"] == 1

    cat_names = {c["name"] for c in res["catalog_summary"]}
    assert "515F_Parada" in cat_names
    assert "806R_Apprill" in cat_names
    adp_names = {a["name"] for a in res["adapter_summary"]}
    assert "Nextera_Transposase_R1" in adp_names

    raw = (ws.metrics_dir / "primers_P1.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert ws.ledger.entries()[-1]["event"] == "primers_inspected"
    assert ws.ledger.verify().ok


def test_primers_rule_below_threshold_and_cli_show(tmp_path, capsys):
    ws = _setup_run_with_fastqs(
        tmp_path,
        ["AAAAAAAAAAAAAAAAAAAAAAAAAAAA", "TTTTTTTTTTTTTTTTTTTTTTTTTTTT"],
        ["CCCCCCCCCCCCCCCCCCCCCCCCCCCC", "GGGGGGGGGGGGGGGGGGGGGGGGGGGG"],
    )
    ws.rules_file.write_text("primers:\n  found_pct_min: 80\n", encoding="utf-8")

    assert main(["-w", str(ws.root), "primers", "P1"]) == 0
    capsys.readouterr()
    assert main(["-w", str(ws.root), "show", "primers", "P1"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["primers"]["declared_primers"]["found_pct"] == 0.0
    assert shown["primers"]["rule_evaluation"]["result"] == "below"
    assert main(["-w", str(ws.root), "verify"]) == 0


def test_primers_refusals(tmp_path):
    ws = Workspace.create(tmp_path / "ws_err", name="bio")
    with pytest.raises(primers.PrimersRefused):
        primers.run_primers(ws, "UNKNOWN")
    with pytest.raises(primers.PrimersRefused):
        primers.normalize_iupac("ACGT123")
    empty_dir = tmp_path / "empty_fq"
    empty_dir.mkdir()
    with pytest.raises(primers.PrimersRefused):
        primers.run_primers(ws, "P1", fastq_dir=empty_dir)
