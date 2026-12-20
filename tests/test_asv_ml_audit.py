"""Tests for cross-run ASV sequence search and biological ML auditing."""

import json
import re
from pathlib import Path

import pytest

from amplisentinel import asv_search, ml_audit
from amplisentinel.cli import main
from amplisentinel.common import sha256_file
from amplisentinel.primers import reverse_complement
from amplisentinel.workspace import Workspace


def test_asv_search_shared_exact_rc_and_kmer(tmp_path, capsys):
    seq_shared = "GTGCCAGCAGCCGCGGTAATACGTAGGTGGCAAGCGTTGTCCGGAATTATTGGGCGTAAAGCGCGCGCAG"
    seq_p1 = "ATGCTAGCTAGCTAGCTAGCATGCATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGAT"
    seq_p2 = "GTGCCAGCAGCCGCGGTAATACGTAGGTGGCAAGCGTTGTCCGGAATTATTGGGCGTAAAGCGCGCGCAC"  # 1 SNP from shared

    ws = Workspace.create(tmp_path / "ws_asv", name="bio")
    p1_fa = ws.root / "runs" / "P1" / "results" / "dada2" / "ASV_seqs.fasta"
    p2_fa = ws.root / "runs" / "P2" / "results" / "dada2" / "ASV_seqs.fasta"
    p1_fa.parent.mkdir(parents=True, exist_ok=True)
    p2_fa.parent.mkdir(parents=True, exist_ok=True)
    p1_fa.write_text(f">ASV_1\n{seq_shared}\n>ASV_2\n{seq_p1}\n", encoding="utf-8")
    p2_fa.write_text(f">ASV_A\n{seq_shared}\n>ASV_B\n{seq_p2}\n", encoding="utf-8")

    rc_query = reverse_complement(seq_shared)
    assert main(["-w", str(ws.root), "asv-search", "--query", rc_query, "--min-jaccard", "0.5"]) == 0
    capsys.readouterr()
    assert main(["-w", str(ws.root), "show", "asv-search"]) == 0
    shown = json.loads(capsys.readouterr().out)["asv_search"]
    assert shown["runs_indexed"] == 2
    assert shown["unique_sequences_total"] == 3
    assert shown["shared_across_runs_count"] == 1
    top_hit = shown["queries"][0]["hits"][0]
    assert top_hit["match_type"] == "exact"
    assert top_hit["strand"] == "-"
    assert top_hit["runs"] == ["P1", "P2"]

    raw = (ws.metrics_dir / "asv_search.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert main(["-w", str(ws.root), "verify"]) == 0


def test_ml_audit_clean_and_leakage_detection_with_shap_stability(tmp_path, capsys):
    ws = Workspace.create(tmp_path / "ws_ml", name="bio")
    ml_dir = ws.home / "ml"
    ml_dir.mkdir(parents=True, exist_ok=True)

    meta = tmp_path / "meta.tsv"
    meta.write_text(
        "sample\tstudy\tdiagnosis\n"
        "S1\tP1\tcontrol\nS2\tP1\tcase\n"
        "S3\tP2\tcontrol\nS4\tP2\tcase\n",
        encoding="utf-8",
    )
    folds_path = ml_dir / "folds.json"
    folds_path.write_text(
        json.dumps(
            {
                "source_qza_uuid": "uuid-1234",
                "folds": [
                    {
                        "fold": 0,
                        "test_project": "P1",
                        "train_samples": ["S3", "S4"],
                        "test_samples": ["S1", "S2"],
                        "train_class_counts": {"control": 1, "case": 1},
                        "test_class_counts": {"control": 1, "case": 1},
                    },
                    {
                        "fold": 1,
                        "test_project": "P2",
                        "train_samples": ["S1", "S2"],
                        "test_samples": ["S3", "S4"],
                        "train_class_counts": {"control": 1, "case": 1},
                        "test_class_counts": {"control": 1, "case": 1},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (ml_dir / "train_manifest.json").write_text(
        json.dumps({"source_qza_uuid": "uuid-1234", "folds_sha256": sha256_file(folds_path)}),
        encoding="utf-8",
    )
    (ml_dir / "shap_values.tsv").write_text(
        "sample\tF1\tF2\tF3\n"
        "S1\t0.50\t0.20\t0.05\n"
        "S2\t0.45\t0.18\t0.04\n"
        "S3\t0.48\t0.22\t0.03\n"
        "S4\t0.52\t0.19\t0.06\n",
        encoding="utf-8",
    )

    assert main(["-w", str(ws.root), "ml-audit", "--metadata", str(meta), "--top-k", "2"]) == 0
    capsys.readouterr()
    assert main(["-w", str(ws.root), "show", "ml-audit"]) == 0
    shown = json.loads(capsys.readouterr().out)["ml_audit"]
    assert shown["zero_leakage"] is True
    assert shown["provenance"]["qza_uuid_consistent"] is True
    assert shown["provenance"]["train_folds_sha256_match"] is True
    assert shown["shap_stability"]["cross_study_stability"]["mean_spearman_rho"] == 1.0
    assert shown["shap_stability"]["cross_study_stability"]["mean_top_2_jaccard"] == 1.0

    # Inject sample + study leakage and verify auditor catches both
    leaky = tmp_path / "leaky_folds.json"
    leaky.write_text(
        json.dumps(
            {
                "folds": [
                    {
                        "fold": 0,
                        "test_project": "P1",
                        "train_samples": ["S1", "S3", "S4"],
                        "test_samples": ["S1", "S2"],
                        "train_class_counts": {"control": 2, "case": 1},
                        "test_class_counts": {"control": 1, "case": 1},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_leak = ml_audit.run_ml_audit(ws, folds_path=leaky, metadata_path=meta)
    assert res_leak["zero_leakage"] is False
    assert res_leak["sample_leakage_folds"] == 1
    assert res_leak["study_leakage_folds"] == 1

    raw = (ws.metrics_dir / "ml_audit.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert main(["-w", str(ws.root), "verify"]) == 0


def test_asv_search_and_ml_audit_refusals(tmp_path):
    ws = Workspace.create(tmp_path / "ws_err", name="bio")
    with pytest.raises(asv_search.AsvSearchRefused):
        asv_search.run_asv_search(ws)
    with pytest.raises(ml_audit.MlAuditRefused):
        ml_audit.run_ml_audit(ws)
