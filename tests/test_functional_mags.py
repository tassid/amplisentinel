"""Tests for functional/resistome summaries and MIMAG MAG quality auditing."""

import json
import re
from pathlib import Path

import pytest

from amplisentinel import functional, mags
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace


def test_functional_picrust2_nsti_and_nitrogen_panel(tmp_path, capsys):
    ko = tmp_path / "pred_metagenome_unstrat.tsv"
    ko.write_text(
        "function\tS1\tS2\tS3\tS4\tS5\tS6\n"
        "K10944\t12.5\t15.0\t10.0\t0.0\t0.0\t1.0\n"
        "K02588\t50.0\t45.0\t48.0\t52.0\t49.0\t51.0\n"
        "K00376\t30.0\t28.0\t32.0\t10.0\t12.0\t11.0\n"
        "K99999\t100.0\t100.0\t100.0\t100.0\t100.0\t100.0\n",
        encoding="utf-8",
    )
    nsti = tmp_path / "weighted_nsti.tsv"
    nsti.write_text(
        "sample\tweighted_NSTI\n"
        "S1\t0.12\nS2\t0.15\nS3\t0.14\n"
        "S4\t0.85\nS5\t0.92\nS6\t1.25\n",
        encoding="utf-8",
    )
    meta = tmp_path / "meta.tsv"
    meta.write_text(
        "sample\tgroup\n"
        "S1\tbulk\nS2\tbulk\nS3\tbulk\n"
        "S4\tplastisphere\nS5\tplastisphere\nS6\tplastisphere\n",
        encoding="utf-8",
    )

    ws = Workspace.create(tmp_path / "ws_func", name="bio")
    res = functional.run_functional(
        ws,
        table_path=ko,
        mode="picrust2",
        nsti_path=nsti,
        metadata_path=meta,
        group_col="group",
        max_nsti=1.0,
        panel="nitrogen_cycle",
    )
    assert res["features_total"] == 4
    assert res["panel_features_queried"] == 7
    assert res["panel_features_detected"] == 3
    assert res["weighted_nsti"]["samples_above_max_nsti"] == ["S6"]
    assert res["weighted_nsti"]["group_comparison"]["kruskal_p_value"] < 0.1

    raw = (ws.metrics_dir / "functional_picrust2.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert ws.ledger.entries()[-1]["event"] == "functional_recorded"
    assert ws.ledger.verify().ok

    capsys.readouterr()
    assert main(["-w", str(ws.root), "show", "functional"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["functional"]["panel"] == "nitrogen_cycle"


def test_functional_amr_mode(tmp_path):
    amr = tmp_path / "amrfinder.tsv"
    amr.write_text(
        "Sample\tGene symbol\tClass\tElement type\n"
        "S1\ttet(M)\tTETRACYCLINE\tAMR\n"
        "S1\tblaTEM-1\tBETA-LACTAM\tAMR\n"
        "S2\ttet(M)\tTETRACYCLINE\tAMR\n",
        encoding="utf-8",
    )
    ws = Workspace.create(tmp_path / "ws_amr", name="bio")
    assert main(["-w", str(ws.root), "functional", "--table", str(amr), "--mode", "amr"]) == 0
    out = json.loads((ws.metrics_dir / "functional_amr.json").read_text(encoding="utf-8"))
    assert out["total_hits"] == 3
    assert out["unique_genes"] == 2
    assert out["hits_by_class"]["TETRACYCLINE"] == 2
    assert main(["-w", str(ws.root), "verify"]) == 0


def test_mags_mimag_tiers_with_and_without_rna(tmp_path, capsys):
    cm2 = tmp_path / "quality_report.tsv"
    cm2.write_text(
        "Name\tCompleteness\tContamination\tGenome_Size\tContig_N50\tGC_Content\tTotal_Contigs\n"
        "MAG1\t96.5\t1.2\t3200000\t45000\t0.54\t80\n"
        "MAG2\t94.0\t2.0\t2900000\t32000\t0.49\t110\n"
        "MAG3\t72.0\t4.5\t2100000\t15000\t0.61\t200\n"
        "MAG4\t40.0\t3.0\t1200000\t8000\t0.45\t350\n"
        "MAG5\t95.0\t14.0\t4500000\t25000\t0.52\t220\n",
        encoding="utf-8",
    )
    gtdb = tmp_path / "gtdbtk.tsv"
    gtdb.write_text(
        "user_genome\tclassification\n"
        "MAG1\td__Bacteria;p__Pseudomonadota;c__Gammaproteobacteria\n"
        "MAG2\td__Bacteria;p__Bacillota;c__Bacilli\n"
        "MAG3\td__Bacteria;p__Pseudomonadota;c__Alphaproteobacteria\n",
        encoding="utf-8",
    )
    rna = tmp_path / "rna.tsv"
    rna.write_text(
        "genome\t23S\t16S\t5S\ttRNA\n"
        "MAG1\t1\t1\t1\t20\n"
        "MAG2\t0\t1\t1\t19\n"
        "MAG3\t1\t1\t1\t18\n"
        "MAG4\t0\t0\t0\t10\n"
        "MAG5\t1\t1\t1\t20\n",
        encoding="utf-8",
    )

    ws1 = Workspace.create(tmp_path / "ws_no_rna", name="bio")
    r_no = mags.run_mags(ws1, checkm2_path=cm2, gtdbtk_path=gtdb)
    assert r_no["rna_criteria_evaluated"] is False
    assert r_no["counts_by_tier"] == {
        "high": 0,
        "high_completeness_only": 2,
        "medium": 1,
        "low": 1,
        "contaminated": 1,
    }
    assert r_no["gtdb_phylum_counts"]["Pseudomonadota"] == 2

    ws2 = Workspace.create(tmp_path / "ws_rna", name="bio")
    assert main([
        "-w", str(ws2.root),
        "mags",
        "--checkm2", str(cm2),
        "--gtdbtk", str(gtdb),
        "--rna-table", str(rna),
    ]) == 0
    capsys.readouterr()
    assert main(["-w", str(ws2.root), "show", "mags"]) == 0
    shown = json.loads(capsys.readouterr().out)
    # MAG1 passes full MIMAG High; MAG2 lacks 23S -> Medium; MAG3 -> Medium; MAG4 -> Low; MAG5 -> Contaminated
    assert shown["mags"]["counts_by_tier"] == {
        "high": 1,
        "high_completeness_only": 0,
        "medium": 2,
        "low": 1,
        "contaminated": 1,
    }
    raw = (ws2.metrics_dir / "mags.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert main(["-w", str(ws2.root), "verify"]) == 0


def test_functional_and_mags_refusals(tmp_path):
    ws = Workspace.create(tmp_path / "ws_err", name="bio")
    with pytest.raises(functional.FunctionalRefused):
        functional.run_functional(ws, table_path=tmp_path / "missing.tsv")
    with pytest.raises(mags.MagsRefused):
        mags.run_mags(ws, checkm2_path=tmp_path / "missing.tsv")


def test_mags_names_with_and_without_the_fasta_ending(tmp_path):
    """nf-core/mag writes `x.1` in the CheckM2 table and `x.1.fa` in the GTDB-Tk and QUAST tables."""
    cm2, gtdb, quast = (tmp_path / n for n in ("cm2.tsv", "gtdb.tsv", "quast.tsv"))
    cm2.write_text("Name\tCompleteness\tContamination\nA.1\t96\t1\nA.2\t60\t2\nA.3\t60\t2\n", encoding="utf-8")
    gtdb.write_text("user_genome\tclassification\nA.1.fa\td__Bacteria;p__Bacillota\nA.2.fa\t\n", encoding="utf-8")
    quast.write_text("Assembly\tN50\nA.1.fa\t111\nA.2.fa.gz\t222\nA.3\t333\n", encoding="utf-8")
    res = mags.run_mags(Workspace.create(tmp_path / "ws", name="bio"), checkm2_path=cm2, gtdbtk_path=gtdb,
                        quast_path=quast)
    assert res["genomes_not_in_table"] == {"gtdbtk": ["A.3"], "quast": []}
    assert res["genomes_without_gtdb_name"] == 1
    assert res["gtdb_phylum_counts"] == {"Bacillota": 1}
    assert res["n50_median"] == 222
    table = Path(res["audit_table"]["path"]).read_text(encoding="utf-8")
    assert "nan" not in table and "A.1.fa" not in table

    quast.write_text("Assembly\tN50\nA.1.fa\t111\nA.1\t222\n", encoding="utf-8")
    with pytest.raises(mags.MagsRefused, match="mesmo genoma"):
        mags.run_mags(Workspace.create(tmp_path / "ws2", name="bio"), checkm2_path=cm2, quast_path=quast)
