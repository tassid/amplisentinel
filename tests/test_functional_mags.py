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


QUAST_REPORT = """Assembly\tbin.1\tbin.2
# contigs (>= 0 bp)\t4\t9
Total length (>= 0 bp)\t500100\t499976
# contigs\t3\t1
Total length\t499982\t499976
GC (%)\t65.06\t35.03
N50\t200111\t499976
"""


def test_mags_reads_the_checkm_and_quast_tables_of_galaxy(tmp_path):
    """CheckM `--tab_table`, and the `report.tsv` of QUAST, with one column per genome."""
    checkm, quast = tmp_path / "checkm.tsv", tmp_path / "report.tsv"
    checkm.write_text("Bin Id\tMarker lineage\t# genomes\tCompleteness\tContamination\tGC\n"
                      "bin.1\tk__Bacteria (UID203)\t5449\t95.67\t0.00\t65.1\nbin.2\troot (UID1)\t5656\t0.00\t0.00\t\n",
                      encoding="utf-8")
    quast.write_text(QUAST_REPORT, encoding="utf-8")
    ws = Workspace.create(tmp_path / "ws", name="bio")
    res = mags.run_mags(ws, checkm2_path=checkm, quast_path=quast)
    assert res["quality_program"] == "CheckM" and res["genomes_not_in_table"] == {"quast": []}
    rows = [line.split("\t") for line in Path(res["audit_table"]["path"]).read_text(encoding="utf-8").splitlines()]
    assert [dict(zip(rows[0], r))["contig_n50"] for r in rows[1:]] == ["200111", "499976"]
    assert [dict(zip(rows[0], r))["contigs"] for r in rows[1:]] == ["3", "1"]
    assert [dict(zip(rows[0], r))["gc_content"] for r in rows[1:]] == ["0.651", "0.3503"]
    assert ws.ledger.entries()[-1]["data"]["quality_program"] == "CheckM"


def test_mags_reads_the_table_of_binette(tmp_path):
    table = tmp_path / "final_bins_quality_reports.tsv"
    table.write_text("name\torigin\tcompleteness\tcontamination\tscore\tcheckm2_model\tsize\tN50\tcoding_density\tcontig_count\n"
                     "binette_bin1\tA\t96.1\t1.2\t93.7\tGradient Boost\t3200000\t51000\t0.9\t77\n", encoding="utf-8")
    res = mags.run_mags(Workspace.create(tmp_path / "ws", name="bio"), checkm2_path=table)
    row = Path(res["audit_table"]["path"]).read_text(encoding="utf-8").splitlines()[1].split("\t")
    assert res["quality_program"] == "Binette" and row[4:7] == ["3200000", "51000", "77"]


def _humann(name, rows, unit="-RPKs"):
    return f"# Gene Family\t{name}_Abundance{unit}\n" + "".join(f"{i}\t{v}\n" for i, v in rows)


def test_humann_tables_of_one_sample_each_become_one(tmp_path, capsys):
    """Galaxy gives one file per sample, always with the header humann_Abundance."""
    ws = Workspace.create(tmp_path / "ws", name="bio")
    one, two = tmp_path / "T1A_genes.tabular", tmp_path / "T1B_genes.tabular"
    one.write_text(_humann("humann", [("UNMAPPED", 50.0), ("UniRef90_A", 30.0), ("UniRef90_A|g__X.s__Y", 30.0),
                                      ("UniRef90_B: name", 20.0)]), encoding="utf-8")
    two.write_text(_humann("humann", [("UNMAPPED", 10.0), ("UniRef90_A", 10.0), ("UNGROUPED", 0.0)]), encoding="utf-8")
    assert main(["-w", str(ws.root), "functional", "--mode", "humann", "--table", str(two), str(one),
                 "--suffix", "_genes.tabular"]) == 0
    assert "UNMAPPED, fora da tabela: mediana=50.0%" in capsys.readouterr().out
    data = json.loads((ws.metrics_dir / "functional_humann.json").read_text(encoding="utf-8"))
    assert (data["features_total"], data["samples_count"], data["unit"]) == (2, 2, "RPKs")
    assert data["sample_sum_max"] == 50.0, "the reads without a function are not in the sum"
    assert data["left_out"]["UNGROUPED"]["pct_max"] == 0.0 and len(data["sources"]["tables"]) == 2
    assert Path(data["function_table"]["path"]).read_text(encoding="utf-8") == (
        "function\tT1A\tT1B\nUniRef90_A\t30.0\t10.0\nUniRef90_B: name\t20.0\t0.0\n")
    assert main(["-w", str(ws.root), "alpha", "--table", data["function_table"]["path"], "--depth", "0"]) == 0


def test_humann_refusals(tmp_path):
    ws = Workspace.create(tmp_path / "ws", name="bio")
    rpk, cpm, only, two = (tmp_path / f"{n}.tsv" for n in ("rpk", "cpm", "only", "two"))
    rpk.write_text(_humann("a", [("F1", 1)]), encoding="utf-8")
    cpm.write_text(_humann("b", [("F1", 1)], "-CPM"), encoding="utf-8")
    only.write_text(_humann("a", [("UNMAPPED", 9)]), encoding="utf-8")
    two.write_text("# Gene Family\ts1\ts2\nF1\t1\t2\n", encoding="utf-8")
    for message, tables, options in (
        ("unidades diferentes: CPM, RPKs", [rpk, cpm], {}),
        ("só leituras sem função", [only], {}),
        ("2 amostras; com mais de uma tabela", [rpk, two], {}),
        ("mesma amostra", [rpk, rpk], {}),
        ("mais de uma tabela", [rpk], {"suffix": ".tsv"}),
        ("lê uma tabela", [rpk, cpm], {"mode": "picrust2"}),
    ):
        with pytest.raises(functional.FunctionalRefused, match=message):
            functional.run_functional(ws, table_path=tables, **{"mode": "humann", **options})


def test_gene_counts_of_metatdenovo_become_functions_by_sample(tmp_path, capsys):
    import gzip

    ws = Workspace.create(tmp_path / "ws", name="bio")
    counts, ko = tmp_path / "megahit.prodigal.counts.tsv.gz", tmp_path / "megahit.prodigal.kofamscan-uniq.tsv.gz"
    rows = [("g1", "R1", 10), ("g2", "R1", 5), ("g3", "R1", 5), ("g1", "R2", 1), ("g4", "R2", 3)]
    counts.write_bytes(gzip.compress(("orf\tchr\tstart\tsample\tcount\ttpm\n" + "".join(
        f"{g}\tk1\t1\t{s}\t{c}\t1.5\n" for g, s, c in rows)).encode()))
    ko.write_bytes(gzip.compress(b"orf\tko\tscore\ng1\tK10944\t9\ng2\tK10944\t9\ng3\t-\t9\n"))
    base = ["-w", str(ws.root), "functional", "--mode", "metatdenovo", "--table", str(counts)]
    assert main(base) == 0
    table = ws.metrics_dir / "functional_metatdenovo_table.tsv"
    assert table.read_text(encoding="utf-8").splitlines()[:2] == ["gene\tR1\tR2", "g1\t10.0\t1.0"]
    assert main([*base, "--annotation", str(ko), "--by", "ko", "--panel", "nitrogen_cycle"]) == 0
    assert "gene sem ko, fora da tabela: mediana=50.0%  de 25.0% a 75.0%" in capsys.readouterr().out
    assert table.read_text(encoding="utf-8") == "ko\tR1\tR2\nK10944\t15.0\t1.0\n"
    data = json.loads((ws.metrics_dir / "functional_metatdenovo.json").read_text(encoding="utf-8"))
    assert data["panel_features_detected"] == 1 and data["sources"]["annotation"]["column"] == "ko"

    ko.write_bytes(gzip.compress(b"orf\tKEGG_ko\ng1\tko:K10944,ko:K10945\ng2\tko:K10944\ng3\t-\n"))
    data = functional.run_functional(ws, table_path=counts, mode="metatdenovo", annotation_path=ko, annotation_by="KEGG_ko",
                                     panel="nitrogen_cycle")
    found = {r["feature_id"]: r["total_abundance"] for r in data["panel_results"] if r["detected"]}
    assert found["K10944"] == 16.0

    ko.write_bytes(gzip.compress(b"orf\ttaxid\tgenus\ng1\t5\tEscherichia\ng2\t5\tNA\ng4\t7\tBacteroides\n"))
    assert main([*base, "--annotation", str(ko), "--by", "genus"]) == 0
    assert table.read_text(encoding="utf-8") == "genus\tR1\tR2\nBacteroides\t0.0\t3.0\nEscherichia\t10.0\t1.0\n"

    # KofamScan: g1 reaches the limit of its KO, g2 does not, g3 has a KO without a limit
    ko.write_bytes(gzip.compress(b"orf\tko\tthrshld\tscore\ng1\tK1\t100\t100\ng2\tK2\t100\t99.9\ng3\tK3\t\t500\n"))
    data = functional.run_functional(ws, table_path=counts, mode="metatdenovo", annotation_path=ko, annotation_by="ko")
    assert data["features_total"] == 3 and data["reads_below_threshold"] == {"pct_min": 0.0, "pct_median": 25.0, "pct_max": 50.0}
    options = ["--annotation", str(ko), "--by", "ko", "--above-threshold"]
    capsys.readouterr()
    assert main([*base, *options]) == 0
    assert table.read_text(encoding="utf-8") == "ko\tR1\tR2\nK1\t10.0\t1.0\n"
    assert "ou KO sem limite (fora da tabela): mediana=25.0%  de 0.0% a 50.0%" in capsys.readouterr().out

    ko.write_bytes(gzip.compress(b"orf\tko\ng1\tK1\n"))
    with pytest.raises(functional.FunctionalRefused, match="colunas score e thrshld"):
        functional.run_functional(ws, table_path=counts, mode="metatdenovo", annotation_path=ko, annotation_by="ko",
                                  above_threshold=True)
    ko.write_bytes(gzip.compress(b"orf\tko\ng1\tK1\ng1\tK2\n"))
    for message, options in (("mais de uma linha para o gene g1", {"annotation_by": "ko"}),
                             ("precisa das colunas orf e name", {"annotation_by": "name"}),
                             ("vão juntos", {})):
        with pytest.raises(functional.FunctionalRefused, match=message):
            functional.run_functional(ws, table_path=counts, mode="metatdenovo", annotation_path=ko, **options)


def test_each_name_counts_a_gene_in_every_name_it_has(tmp_path, capsys):
    ws = Workspace.create(tmp_path / "ws", name="bio")
    counts, names = tmp_path / "counts.tsv", tmp_path / "names.tsv"
    counts.write_text("orf\tsample\tcount\n" + "".join(
        f"{g}\t{s}\t{c}\n" for g, s, c in [("g1", "R1", 10), ("g2", "R1", 5), ("g3", "R1", 5), ("g1", "R2", 1), ("g4", "R2", 3)]),
        encoding="utf-8")
    table = ws.metrics_dir / "functional_metatdenovo_table.tsv"
    base = ["-w", str(ws.root), "functional", "--mode", "metatdenovo", "--table", str(counts), "--annotation", str(names), "--by"]

    # eggNOG-mapper: a list in the cell; a name repeated in the list counts once
    names.write_text("orf\tKEGG_ko\ng1\tko:K1,ko:K2,ko:K1\ng2\tko:K2\ng3\t-\n", encoding="utf-8")
    assert main([*base, "KEGG_ko"]) == 0
    assert table.read_text(encoding="utf-8") == "KEGG_ko\tR1\tR2\nko:K1,ko:K2,ko:K1\t10.0\t1.0\nko:K2\t5.0\t0.0\n"
    assert main([*base, "KEGG_ko", "--each-name"]) == 0
    assert table.read_text(encoding="utf-8") == "KEGG_ko\tR1\tR2\nko:K1\t10.0\t1.0\nko:K2\t15.0\t1.0\n"
    out = capsys.readouterr().out
    assert "gene sem KEGG_ko, fora da tabela: mediana=50.0%  de 25.0% a 75.0%" in out
    assert "contadas em cada nome: mediana=37.5%  de 25.0% a 50.0%" in out

    # InterProScan: several rows for one gene, and another separator
    names.write_text("orf\tgo_terms\ng1\tGO:1|GO:2\ng1\tGO:2\ng1\t-\ng4\tGO:3\n", encoding="utf-8")
    assert main([*base, "go_terms"]) == 2 and "Com --each-name" in capsys.readouterr().err
    assert main([*base, "go_terms", "--each-name", "--separator", "|"]) == 0
    assert table.read_text(encoding="utf-8") == "go_terms\tR1\tR2\nGO:1\t10.0\t1.0\nGO:2\t10.0\t1.0\nGO:3\t0.0\t3.0\n"

    # KofamScan with all its rows: each row has its own limit; g2 has no row at the limit
    names.write_text("orf\tko\tthrshld\tscore\ng1\tK1\t50\t90\ng1\tK2\t100\t95\ng2\tK2\t100\t20\n", encoding="utf-8")
    data = functional.run_functional(ws, table_path=counts, mode="metatdenovo", annotation_path=names, annotation_by="ko",
                                     each_name=True, above_threshold=True)
    assert table.read_text(encoding="utf-8") == "ko\tR1\tR2\nK1\t10.0\t1.0\n"
    assert data["reads_below_threshold"] == {"pct_min": 0.0, "pct_median": 12.5, "pct_max": 25.0}
    assert data["reads_with_more_than_one_name"]["pct_max"] == 0.0
    assert data["sources"]["annotation"]["each_name"] is True

    with pytest.raises(functional.FunctionalRefused, match="só vale com --each-name"):
        functional.run_functional(ws, table_path=counts, mode="metatdenovo", annotation_path=names, annotation_by="ko", separator=";")
    with pytest.raises(functional.FunctionalRefused, match="precisam de --annotation"):
        functional.run_functional(ws, table_path=counts, mode="metatdenovo", each_name=True)
