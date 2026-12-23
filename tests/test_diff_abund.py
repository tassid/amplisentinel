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


def test_da_consensus_needs_one_row_per_feature(tmp_path):
    """MaAsLin has a row per covariate; keeping the first one mixed the age test with the diagnosis test."""
    many = tmp_path / "maaslin.tsv"
    many.write_text(
        "feature\tmetadata\tvalue\tcoef\tqval\n"
        "TaxA\tage\tage\t-0.4\t0.0001\nTaxA\tdx\tCIN1\t1.2\t0.30\nTaxB\tdx\tCIN1\t0.9\t0.01\n",
        encoding="utf-8",
    )
    one = tmp_path / "aldex.tsv"
    one.write_text("taxon\tdiff\tfdr\nTaxA\t1.8\t0.003\nTaxB\t0\t0.004\n", encoding="utf-8")
    bare = tmp_path / "bare.tsv"
    bare.write_text("taxon\tfdr\nTaxA\t0.003\n", encoding="utf-8")
    ws = Workspace.create(tmp_path / "ws_rows", name="bio")
    tables = {"maaslin": many, "aldex": one}
    with pytest.raises(da_consensus.ConsensusRefused, match="metadata: age, dx"):
        da_consensus.run_da_consensus(ws, method_tables=tables)
    with pytest.raises(da_consensus.ConsensusRefused, match=r"metadata=sex \(valores: age, dx\)"):
        da_consensus.run_da_consensus(ws, method_tables=tables, rows={"maaslin": [("metadata", "sex")]})
    with pytest.raises(da_consensus.ConsensusRefused, match="direção"):
        da_consensus.run_da_consensus(ws, method_tables={"aldex": one, "bare": bare})

    assert main([
        "-w", str(ws.root), "da-consensus", "--method", f"maaslin={many}", "--method", f"aldex={one}",
        "--rows", "maaslin:metadata=dx", "--rows", "maaslin:value=CIN1",
    ]) == 0
    res = json.loads((ws.metrics_dir / "da_consensus.json").read_text(encoding="utf-8"))
    assert res["per_method_below_alpha"] == {"aldex": 2, "maaslin": 1}
    # TaxB is below alpha in both, but one of them has effect 0: no direction to agree on.
    assert res["all_methods_agree_features"] == []


def test_diff_abund_and_consensus_refusals(tmp_path):
    table, meta = _write_da_inputs(tmp_path)
    ws = Workspace.create(tmp_path / "ws_err", name="bio")
    with pytest.raises(diff_abund.DiffAbundRefused):
        diff_abund.run_diff_abund(ws, table_path=table, metadata_path=meta, reference="nonexistent")
    with pytest.raises(da_consensus.ConsensusRefused):
        da_consensus.run_da_consensus(ws, method_tables={"only_one": table})


def test_ancombc_numeric_covariate_enters_as_a_number(tmp_path):
    from skbio.stats.composition import ancombc

    table, meta = _write_da_inputs(tmp_path)
    frame = pd.read_csv(meta, sep="\t")
    frame["age at-visit"] = [31.5, 44.0, 52.25, 39.0, 61.0, 47.5, 35.0, 58.0, 41.0, 66.5, 50.0, 29.0]
    frame["batch"] = [1, 2, 3] * 4
    frame["same"] = "x"
    frame["arm"] = frame["diagnosis"].str.upper()
    frame.to_csv(meta, sep="\t", index=False)
    ws = Workspace.create(tmp_path / "ws_num", name="bio")
    args = {
        "table_path": table, "metadata_path": meta, "group_col": "diagnosis",
        "reference": "control", "target_level": "case",
    }

    res = diff_abund.run_diff_abund(ws, covariates=["age at-visit"], **args)
    assert res["formula"] == "diagnosis + age at-visit"
    assert res["covariate_types"] == {"age at-visit": "numeric"}
    got = pd.read_csv(res["results_table"]["path"], sep="\t", index_col=0).sort_index()

    # The same model written by hand (scikit-bio, which agrees with the R package ANCOMBC 2.12)
    design = pd.DataFrame(
        {
            "g": pd.Categorical(frame["diagnosis"], categories=["control", "case"]),
            "age": frame["age at-visit"],
        }
    ).set_index(frame["sample"])
    counts = pd.read_csv(table, sep="\t", index_col=0).T
    ref = ancombc(counts + 1.0, design, formula="g + age", p_adjust="bh").result.xs("g[T.case]", level="Covariate")
    for mine, theirs in (("effect_size", "Log(FC)"), ("se", "SE"), ("p_value", "pvalue")):
        assert got[mine].to_numpy() == pytest.approx(ref.sort_index()[theirs].to_numpy(), rel=1e-9)

    # Codes 1, 2, 3 are numbers unless declared as categories
    assert diff_abund.run_diff_abund(ws, covariates=["batch"], **args)["covariate_types"] == {"batch": "numeric"}
    as_cat = diff_abund.run_diff_abund(ws, covariates=["batch"], categorical_covariates=["batch"], **args)
    assert as_cat["covariate_types"] == {"batch": "categorical"}

    for bad, message in (
        ({"covariates": ["same"]}, "um só valor"),
        ({"covariates": ["arm"]}, "colinearidade exata"),
        ({"covariates": ["diagnosis"]}, "em group_col e em covariates"),
        ({"covariates": ["age at-visit"], "categorical_covariates": ["age at-visit"]}, "colinearidade|graus de liberdade"),
        ({"covariates": ["study"], "categorical_covariates": ["batch"]}, "fora de covariates"),
        ({"covariates": ["study"], "method": "clr_mw"}, "não ajusta por covariáveis"),
    ):
        with pytest.raises(diff_abund.DiffAbundRefused, match=message):
            diff_abund.run_diff_abund(ws, **args, **bad)
