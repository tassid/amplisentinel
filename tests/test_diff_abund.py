"""Tests for compositional differential abundance and multi-method DA consensus."""

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from amplisentinel import da_consensus, diff_abund
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace


def _write_da_inputs(tmp_path: Path) -> tuple[Path, Path]:
    # 12 samples across 2 studies (6 control, 6 case)
    # TaxUp strongly enriched in case; TaxDown strongly depleted in case;
    # TaxFlat unchanged; TaxZero absent in all case samples (structural zero)
    table = tmp_path / "counts.tsv"
    table.write_text(
        "feature_id\tS1\tS2\tS3\tS4\tS5\tS6\tS7\tS8\tS9\tS10\tS11\tS12\n"
        "TaxUp\t5\t6\t4\t7\t5\t6\t500\t480\t520\t510\t490\t530\n"
        "TaxDown\t400\t420\t390\t410\t380\t430\t5\t6\t4\t7\t5\t6\n"
        "TaxFlat1\t100\t105\t95\t102\t98\t101\t102\t98\t104\t99\t101\t100\n"
        "TaxFlat2\t80\t82\t78\t81\t79\t80\t79\t81\t80\t82\t78\t80\n"
        "TaxZero\t60\t55\t65\t58\t62\t60\t0\t0\t0\t0\t0\t0\n",
        encoding="utf-8",
    )
    meta = tmp_path / "meta.tsv"
    meta.write_text(
        "sample\tstudy\tdiagnosis\n"
        "S1\tP1\tcontrol\n"
        "S2\tP1\tcontrol\n"
        "S3\tP1\tcontrol\n"
        "S4\tP2\tcontrol\n"
        "S5\tP2\tcontrol\n"
        "S6\tP2\tcontrol\n"
        "S7\tP1\tcase\n"
        "S8\tP1\tcase\n"
        "S9\tP1\tcase\n"
        "S10\tP2\tcase\n"
        "S11\tP2\tcase\n"
        "S12\tP2\tcase\n",
        encoding="utf-8",
    )
    return table, meta


def test_diff_abund_ancombc_covariate_sensitivity_and_consensus(tmp_path):
    table, meta = _write_da_inputs(tmp_path)
    ws = Workspace.create(tmp_path / "ws_da", name="bio")

    r_ancom = diff_abund.run_diff_abund(
        ws,
        table_path=table,
        metadata_path=meta,
        group_col="diagnosis",
        reference="control",
        target_level="case",
        covariates=["study"],
        method="ancombc",
        min_prevalence=0.2,
        pseudocount=1.0,
        alpha=0.05,
        sensitivity=True,
    )
    assert r_ancom["formula"] == "diagnosis + study"
    assert r_ancom["structural_zero_count"] >= 1
    assert r_ancom["sensitivity"]["enabled"] is True

    df_a = pd.read_csv(r_ancom["results_table"]["path"], sep="\t", index_col=0)
    assert df_a.loc["TaxUp", "direction"] == "up"
    assert df_a.loc["TaxDown", "direction"] == "down"
    assert bool(df_a.loc["TaxZero", "structural_zero"]) is True

    r_mw = diff_abund.run_diff_abund(
        ws,
        table_path=table,
        metadata_path=meta,
        group_col="diagnosis",
        reference="control",
        target_level="case",
        method="clr_mw",
        min_prevalence=0.2,
        pseudocount=0.5,
        alpha=0.05,
    )
    r_w = diff_abund.run_diff_abund(
        ws,
        table_path=table,
        metadata_path=meta,
        group_col="diagnosis",
        reference="control",
        target_level="case",
        method="clr_welch",
        min_prevalence=0.2,
        pseudocount=0.5,
        alpha=0.05,
    )

    cons = da_consensus.run_da_consensus(
        ws,
        method_tables={
            "ancombc": Path(r_ancom["results_table"]["path"]),
            "clr_mw": Path(r_mw["results_table"]["path"]),
            "clr_welch": Path(r_w["results_table"]["path"]),
        },
        alpha=0.05,
    )
    assert "TaxUp" in cons["all_methods_agree_features"]
    assert "TaxDown" in cons["all_methods_agree_features"]
    assert len(cons["pairwise_overlap"]) == 3
    assert Path(cons["consensus_table"]["path"]).exists()

    for fname in ("diff_abund_ancombc.json", "da_consensus.json"):
        raw = (ws.metrics_dir / fname).read_text(encoding="utf-8").lower()
        assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert ws.ledger.verify().ok


def test_da_consensus_direction_conflict_and_cli_show(tmp_path, capsys):
    m1 = tmp_path / "maaslin2.tsv"
    m1.write_text("feature\tcoef\tqval\nTaxA\t2.0\t0.001\nTaxB\t-1.5\t0.002\n", encoding="utf-8")
    m2 = tmp_path / "aldex2.tsv"
    m2.write_text("taxon\tdiff\tfdr\nTaxA\t1.8\t0.003\nTaxB\t1.4\t0.004\n", encoding="utf-8")

    ws = Workspace.create(tmp_path / "ws_cons", name="bio")
    assert main([
        "-w", str(ws.root),
        "da-consensus",
        "--method", f"maaslin2={m1}",
        "--method", f"aldex2={m2}",
        "--alpha", "0.05",
    ]) == 0
    capsys.readouterr()
    assert main(["-w", str(ws.root), "show", "da-consensus"]) == 0
    shown = json.loads(capsys.readouterr().out)
    # TaxA agrees in direction (+/+); TaxB conflicts (-/+) so excluded when require_same_direction=True
    assert shown["da_consensus"]["all_methods_agree_features"] == ["TaxA"]
    assert main(["-w", str(ws.root), "verify"]) == 0


def test_diff_abund_and_consensus_refusals(tmp_path):
    table, meta = _write_da_inputs(tmp_path)
    ws = Workspace.create(tmp_path / "ws_err", name="bio")
    with pytest.raises(diff_abund.DiffAbundRefused):
        diff_abund.run_diff_abund(ws, table_path=table, metadata_path=meta, reference="nonexistent")
    with pytest.raises(da_consensus.ConsensusRefused):
        da_consensus.run_da_consensus(ws, method_tables={"only_one": table})
