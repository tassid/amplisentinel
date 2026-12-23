"""Tests for `amplisentinel bundle` (reproducible RO-Crate 1.1 ZIP packager)."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path

import pytest

from amplisentinel import bundle
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace
from tests._opinion import assert_no_opinion

OPINION_WORDS = ("recommend", "should", "good", "bad", "suspicious", "sugiro", "recomendo", "suspeito")


def _populated_workspace(tmp_path: Path) -> Workspace:
    ws = Workspace.create(tmp_path / "ws_bundle", name="ws_bundle", title="Soil Microplastics Study")
    ws.runs_file.write_text("runs:\n  P1: {}\n", encoding="utf-8")
    ws.state.register(["P1"])
    ws.ledger.append("between_metrics", {"run": "between", "seed": 42})
    ws.ledger.append("permdisp_metrics", {"run": "permdisp", "seed": 42})
    ws.ledger.append(
        "diff_abund_recorded",
        {"run": "diff_abund_ancombc", "method": "ancombc", "multigroup_tests": ["global", "trend"]},
    )
    ws.ledger.append("phylo_diversity_recorded", {"run": "phylo", "seed": 42})
    ws.ledger.append("bio_exported", {"run": "bio_export", "formats": ["biom"]})

    ws.metrics_dir.mkdir(parents=True, exist_ok=True)
    (ws.metrics_dir / "between.json").write_text(json.dumps({"seed": 42, "R2": 0.21}), encoding="utf-8")
    (ws.metrics_dir / "permdisp.json").write_text(json.dumps({"seed": 42, "pseudo_F": 1.3}), encoding="utf-8")

    # Add raw sequencing files that MUST be excluded from the RO-Crate bundle
    fq_dir = ws.root / "runs" / "P1" / "fastq"
    fq_dir.mkdir(parents=True, exist_ok=True)
    (fq_dir / "SRR1_1.fastq.gz").write_bytes(b"FAKE_FASTQ_DATA_1")
    (fq_dir / "SRR1_2.fq.gz").write_bytes(b"FAKE_FASTQ_DATA_2")
    (fq_dir / "aligned.bam").write_bytes(b"FAKE_BAM_DATA")
    return ws


def test_bundle_ro_crate_manifest_citations_and_no_raw_reads(tmp_path):
    ws = _populated_workspace(tmp_path)

    res = bundle.create_bundle(ws, include_report=True)
    zip_path = Path(res["bundle"]["path"])
    assert zip_path.is_file()
    assert res["ledger_verified"] is True
    assert res["excluded_raw_files_count"] == 3
    assert set(res["excluded_raw_extensions"]) == {".bam", ".fastq.gz", ".fq.gz"}

    # Check citations match ONLY observed workspace events
    expected_cites = {
        "amplisentinel",
        "anderson2001permanova",
        "anderson2006permdisp",
        "lin2020ancombc",
        "lin2024ancombc2",
        "faith1992pd",
        "lozupone2005unifrac",
        "mcdonald2012biom",
    }
    assert expected_cites.issubset(set(res["citations_keys"]))
    # Unobserved methods must NOT be cited
    assert "bowers2017mimag" not in res["citations_keys"]
    assert "douglas2020picrust2" not in res["citations_keys"]

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "ro-crate-metadata.json" in names
        assert "MANIFEST.sha256" in names
        assert "citations.bib" in names
        assert ".amplisentinel/ledger.jsonl" in names
        assert ".amplisentinel/state.json" in names
        assert ".amplisentinel/metrics/between.json" in names
        assert ".amplisentinel/report.html" in names

        # Zero raw sequencing reads anywhere in the ZIP
        for n in names:
            assert not n.lower().endswith((".fastq", ".fastq.gz", ".fq", ".fq.gz", ".bam", ".cram", ".sra"))

        # Verify RO-Crate 1.1 JSON-LD structure
        crate = json.loads(zf.read("ro-crate-metadata.json").decode("utf-8"))
        assert crate["@context"] == "https://w3id.org/ro/crate/1.1/context"
        ids = {node["@id"] for node in crate["@graph"]}
        assert {"ro-crate-metadata.json", "./", "#amplisentinel-bundle-action", "citations.bib"}.issubset(ids)

        # Verify every single line in MANIFEST.sha256 matches the actual entry bytes in ZIP
        manifest_lines = [
            ln.strip()
            for ln in zf.read("MANIFEST.sha256").decode("utf-8").splitlines()
            if ln.strip()
        ]
        assert len(manifest_lines) == len(names) - 1  # all files except MANIFEST.sha256 itself
        for ln in manifest_lines:
            digest, rel = ln.split("  ", 1)
            assert rel in names
            assert hashlib.sha256(zf.read(rel)).hexdigest() == digest

        bib_text = zf.read("citations.bib").decode("utf-8")
        assert "@article{lin2024ancombc2," in bib_text
        assert "@article{faith1992pd," in bib_text

    assert ws.ledger.verify().ok is True
    raw_json = Path(res["output"]["path"]).read_text(encoding="utf-8").lower()
    for word in OPINION_WORDS:
        assert not re.search(rf"\b{word}\b", raw_json)


def test_bundle_cli_and_tampered_ledger_refusal(tmp_path, capsys):
    ws = _populated_workspace(tmp_path)
    custom_zip = tmp_path / "custom_crate.zip"

    rc = main(["--workspace", str(ws.root), "bundle", "--out", str(custom_zip)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "bundle (ro-crate-1.1):" in out
    assert "raw_excluidos=3" in out
    assert custom_zip.is_file()
    assert_no_opinion(out, OPINION_WORDS)

    assert main(["--workspace", str(ws.root), "show", "bundle"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["bundle"]["format"] == "ro-crate-1.1"
    assert shown["bundle"]["ledger_verified"] is True

    # Tamper with ledger -> bundle MUST refuse
    lines = ws.ledger.path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["event"] = "tampered_event"
    lines[0] = json.dumps(tampered)
    ws.ledger.path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(bundle.BundleRefused, match="ledger quebrado"):
        bundle.create_bundle(ws)

    rc_fail = main(["--workspace", str(ws.root), "bundle"])
    assert rc_fail == 2


def test_bundle_keeps_linked_config_names_private_paths_and_cites_the_tool_used(tmp_path, monkeypatch):
    ws = _populated_workspace(tmp_path)
    elsewhere = tmp_path / "elsewhere.yaml"
    elsewhere.write_text("note: 1\n", encoding="utf-8")
    (ws.root / "config").mkdir(exist_ok=True)
    (ws.root / "config" / "linked.yaml").symlink_to(elsewhere)
    monkeypatch.setenv("HOME", "/Users/someone")
    (ws.metrics_dir / "with_path.json").write_text('{"path": "/Users/someone/data/t.tsv"}', encoding="utf-8")
    ws.ledger.append("functional_recorded", {"run": "f", "mode": "humann"})

    res = bundle.create_bundle(ws)
    with zipfile.ZipFile(res["bundle"]["path"]) as zf:
        assert zf.read("config/linked.yaml") == b"note: 1\n"
    assert res["files_with_home_folder_path"] == [".amplisentinel/metrics/with_path.json"]
    assert "beghini2021humann3" in res["citations_keys"] and "douglas2020picrust2" not in res["citations_keys"]
