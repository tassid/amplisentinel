"""Tests for multi-region primer and amplicon coordinate compatibility."""

import json
import re
from pathlib import Path

import pytest

from amplisentinel import region_compat
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace


def test_region_compat_multi_region_16s_and_its(tmp_path):
    ws = Workspace.create(tmp_path / "ws_reg", name="bio")
    ws.runs_file.write_text(
        "runs:\n"
        "  P1:\n"
        "    region: V4\n"
        "    primers:\n"
        "      forward: GTGYCAGCMGCCGCGGTAA\n"
        "      reverse: GGACTACNVGGGTWTCTAAT\n"
        "  P2:\n"
        "    region: V4\n"
        "    primers:\n"
        "      forward: GTGYCAGCMGCCGCGGTAA\n"
        "      reverse: GGACTACNVGGGTWTCTAAT\n"
        "  P3:\n"
        "    region: V3-V4\n"
        "    primers:\n"
        "      forward: CCTACGGGNGGCWGCAG\n"
        "      reverse: GACTACHVGGGTATCTAATCC\n"
        "  P4:\n"
        "    region: V1-V3\n"
        "    primers:\n"
        "      forward: AGAGTTTGATCMTGGCTCAG\n"
        "      reverse: ATTACCGCGGCTGCTGG\n"
        "  P5:\n"
        "    region: ITS1\n"
        "    primers:\n"
        "      forward: CTTGGTCATTTAGAGGAAGTAA\n"
        "      reverse: GCTGCGTTCTTCATCGATGC\n",
        encoding="utf-8",
    )

    res = region_compat.run_region_compat(ws)
    assert res["runs_checked"] == 5
    assert res["distinct_markers"] == ["16S", "ITS1"]
    assert set(res["distinct_regions"]) == {"V4", "V3-V4", "V1-V3", "ITS1"}

    by_pair = {(p["run_a"], p["run_b"]): p for p in res["pairs"]}
    assert by_pair[("P1", "P2")]["compatibility_class"] == "exact_asv_compatible"
    assert by_pair[("P1", "P3")]["compatibility_class"] == "trim_overlap_possible"
    assert by_pair[("P1", "P3")]["overlap_bp"] == 290  # 515..805
    assert by_pair[("P1", "P4")]["compatibility_class"] == "genus_or_phylogeny_only"
    assert by_pair[("P1", "P4")]["overlap_bp"] == 19  # 515..534
    assert by_pair[("P1", "P5")]["compatibility_class"] == "incompatible_markers"

    assert Path(res["pairs_table"]["path"]).exists()
    raw = (ws.metrics_dir / "region_compat.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert ws.ledger.entries()[-1]["event"] == "region_compat_analyzed"
    assert ws.ledger.verify().ok


def test_cli_region_compat_subset_and_show(tmp_path, capsys):
    ws = Workspace.create(tmp_path / "ws_rc", name="bio")
    ws.runs_file.write_text(
        "runs:\n"
        "  P1:\n"
        "    region: V4\n"
        "    primers: {forward: GTGYCAGCMGCCGCGGTAA, reverse: GGACTACNVGGGTWTCTAAT}\n"
        "  P2:\n"
        "    region: V3-V4\n"
        "    primers: {forward: CCTACGGGNGGCWGCAG, reverse: GACTACHVGGGTATCTAATCC}\n",
        encoding="utf-8",
    )
    assert main(["-w", str(ws.root), "region-compat", "--runs", "P1,P2"]) == 0
    capsys.readouterr()
    assert main(["-w", str(ws.root), "show", "region-compat"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["region_compat"]["global_16s_intersection"]["overlap_bp"] == 290
    assert main(["-w", str(ws.root), "verify"]) == 0


def test_region_compat_refusals(tmp_path):
    ws = Workspace.create(tmp_path / "ws_empty", name="bio")
    with pytest.raises(region_compat.RegionCompatRefused):
        region_compat.run_region_compat(ws)
