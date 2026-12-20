"""Tests for FASTQ Phred quality profiles and R1/R2 overlap arithmetic."""

import gzip
import json
import re
from pathlib import Path

import pytest

from amplisentinel import qc_profile
from amplisentinel.cli import main
from amplisentinel.common import sha256_file
from amplisentinel.workspace import Workspace


def _phred(q: int) -> str:
    return chr(q + 33)


def _write_fastq_gz(path: Path, records: list[tuple[str, str]]) -> None:
    lines: list[str] = []
    for i, (seq, qual) in enumerate(records, 1):
        lines.extend([f"@r{i}", seq, "+", qual])
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _build_ws_with_profiles(tmp_path: Path) -> Workspace:
    ws = Workspace.create(tmp_path / "ws_qc", name="bio")
    ws.runs_file.write_text("runs:\n  P1: {}\n", encoding="utf-8")
    ws.state.register(["P1"])
    fq_dir = ws.root / "runs" / "P1" / "fastq"
    fq_dir.mkdir(parents=True, exist_ok=True)

    # R1: 150 bp high quality (Q35) for first 120 bp, Q22 for 121-135, Q15 for 136-150
    q_r1 = _phred(35) * 120 + _phred(22) * 15 + _phred(15) * 15
    s_r1 = ("ACGT" * 38)[:150]
    # Include 2 shorter reads (length 110) out of 4 so cycles > 110 have only 50% (<75%) reads reaching
    r1_recs = [
        (s_r1, q_r1),
        (s_r1, q_r1),
        (s_r1[:110], q_r1[:110]),
        ("N" + s_r1[1:110], q_r1[:110]),
    ]

    # R2: 150 bp, Q35 for first 100 bp, Q27 for 101-115, Q18 for 116-150
    q_r2 = _phred(35) * 100 + _phred(27) * 15 + _phred(18) * 35
    s_r2 = ("TGCA" * 38)[:150]
    r2_recs = [(s_r2, q_r2) for _ in range(4)]

    _write_fastq_gz(fq_dir / "SRR9_1.fastq.gz", r1_recs)
    _write_fastq_gz(fq_dir / "SRR9_2.fastq.gz", r2_recs)
    return ws


def test_qc_profile_drop_coordinates_ee_and_overlap_scenarios(tmp_path):
    ws = _build_ws_with_profiles(tmp_path)
    res = qc_profile.run_qc_profile(
        ws,
        "P1",
        amplicon_length=200,
        trunc_f=110,
        trunc_r=115,
        trim_left_f=0,
        trim_left_r=0,
        max_ee_f=2.0,
        max_ee_r=2.0,
    )

    r1 = res["orientations"]["R1"]
    r2 = res["orientations"]["R2"]
    assert r1["reads_checked"] == 4
    assert r1["reads_with_N_count"] == 1
    assert r1["reads_with_N_pct"] == 25.0
    assert r1["first_cycle_reads_below_75pct"] == 111
    assert r1["first_cycle_median_below_q30"] == 121
    assert r1["first_cycle_median_below_q25"] == 121
    assert r1["first_cycle_median_below_q20"] == 136

    assert r2["first_cycle_median_below_q30"] == 101
    assert r2["first_cycle_median_below_q25"] == 116
    assert r2["first_cycle_median_below_q20"] == 116

    declared = next(sc for sc in res["overlap_scenarios"] if sc["scenario"] == "declared_trunc")
    # 110 + 115 - 200 = 25 bp overlap; all 4 R1 reads have length >= 110 and EE(110 x Q35) << 2
    assert declared["overlap_bp"] == 25
    assert declared["r1_surviving_pct"] == 100.0
    assert declared["r2_surviving_pct"] == 100.0

    cycles_path = Path(res["cycles_table"]["path"])
    assert cycles_path.exists()
    assert sha256_file(cycles_path) == res["cycles_table"]["sha256"]

    raw = (ws.metrics_dir / "qc_profile_P1.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert ws.ledger.entries()[-1]["event"] == "qc_profile_recorded"
    assert ws.ledger.verify().ok


def test_cli_qc_profile_and_show(tmp_path, capsys):
    ws = _build_ws_with_profiles(tmp_path)
    assert main([
        "-w", str(ws.root),
        "qc-profile", "P1",
        "--amplicon-length", "210",
        "--trunc-f", "110",
        "--trunc-r", "115",
    ]) == 0
    capsys.readouterr()
    assert main(["-w", str(ws.root), "show", "qc-profile", "P1"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["qc_profile"]["amplicon_length"] == 210
    assert shown["qc_profile"]["orientations"]["R1"]["first_cycle_median_below_q30"] == 121
    assert main(["-w", str(ws.root), "verify"]) == 0


def test_qc_profile_refusals(tmp_path):
    ws = Workspace.create(tmp_path / "ws_qerr", name="bio")
    with pytest.raises(qc_profile.QcProfileRefused):
        qc_profile.run_qc_profile(ws, "NOPE")
    with pytest.raises(qc_profile.QcProfileRefused):
        qc_profile.compute_qc_profile([], max_reads=0)
