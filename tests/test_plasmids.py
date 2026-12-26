"""`amplisentinel plasmids`: plasmid contigs of each sample, from geNomad or from minimap2 against a database."""

import csv
import gzip
import json

import pytest

from amplisentinel import cli, report, ui
from amplisentinel import queries as q
from amplisentinel.bundle import _detect_citations
from amplisentinel.plasmids import PlasmidsRefused, run_plasmids
from amplisentinel.workspace import Workspace

# geNomad 1.11.2, as nf-core/mag 5.5.0 delivered it for a community made of a chromosome and two known plasmids
HEADER = "seq_name\tlength\ttopology\tn_genes\tgenetic_code\tplasmid_score\tfdr\tn_hallmarks\tmarker_enrichment\tconjugation_genes\tamr_genes"
WHOLE = "k141_11\t49644\tDTR\t61\t11\t1.0000\tNA\t0\t1.3406\tNA\tNA"
PIECES = ("k141_0\t8238\tNo terminal repeats\t9\t11\t0.9999\tNA\t0\t1.3878\tF_traE;MOBP1\tNA",
          "k141_4\t34047\tNo terminal repeats\t32\t11\t0.9998\tNA\t0\t0.9921\tNA\tNF012171;NF000052")


def _paf(contig, plasmid, length, equal, mapq):
    return "\t".join(map(str, [contig, 9000, 0, equal, "+", plasmid, length, 0, equal, equal, equal, mapq, "tp:A:P"]))


def _rows(artifact):
    with open(artifact["path"], encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


@pytest.fixture
def ws(tmp_path):
    ws = Workspace.create(tmp_path / "ws", name="solo")
    ws.runs_file.write_text("runs:\n  MAG1:\n    pipeline: {name: nf-core/mag, release: 5.5.0}\n", encoding="utf-8")
    ws.state.register(["MAG1"])
    return ws


def _results(ws, tables, sheet="sample,group\nM1,0\nM2,0\nM3,0\nM4,0\n", assembler="MEGAHIT"):
    folder = ws.root / "runs" / "MAG1"
    (folder / "pipeline").mkdir(parents=True, exist_ok=True)
    (folder / "pipeline" / "samplesheet.csv").write_text(sheet, encoding="utf-8")
    for sample, lines in tables.items():
        name = f"{assembler}-{sample}.contigs"
        out = folder / "results" / "VirusIdentification" / "geNomad" / sample / f"{name}_summary"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name}_plasmid_summary.tsv").write_text("\n".join([HEADER, *lines]) + "\n", encoding="utf-8")


def test_tables_of_a_run_and_the_sample_without_one(ws, capsys):
    _results(ws, {"M1": [WHOLE], "M2": [WHOLE, *PIECES], "M3": []})
    assert cli.main(["-w", str(ws.root), "plasmids", "--run", "MAG1"]) == 0
    out = capsys.readouterr().out
    assert "M3  contigs de plasmídeo=0  bases=0" in out and "sem tabela do geNomad: M4" in out
    data = q.plasmids_report(ws)["plasmids"]
    assert data["assembler"] == "MEGAHIT" and data["samples_without_table"] == ["M4"]
    m2 = data["per_sample"][1]
    assert m2 == {"sample": "M2", "plasmid_contigs": 3, "total_length": 91929, "topology": {"DTR": 1, "No terminal repeats": 2},
                  "with_conjugation_genes": 1, "with_amr_genes": 1, "score_min": 0.9998, "score_max": 1.0}
    assert data["per_sample"][2]["score_min"] is None
    rows = _rows(data["artifacts"]["sequences_tsv"])
    assert [(r["sample"], r["seq_name"]) for r in rows] == [("M1", "k141_11"), ("M2", "k141_11"), ("M2", "k141_0"), ("M2", "k141_4")]
    assert rows[3]["amr_genes"] == "NF012171;NF000052" and rows[0]["amr_genes"] == "NA"
    assert _rows(data["artifacts"]["samples_tsv"])[1]["topology: No terminal repeats"] == "2"
    event = ws.ledger.entries()[-1]
    assert event["event"] == "plasmids_recorded" and event["data"]["samples_without_table"] == ["M4"]
    assert "camargo2024genomad" in _detect_citations(ws.ledger.entries())
    assert "<th>Plasmid contigs</th>" in report.render_report_html(ws)[0]


def test_groups_of_samples_assembled_together(ws):
    _results(ws, {"group-a": [WHOLE]}, sheet="sample,group\nM1,a\nM2,a\nM3,b\n")
    res = run_plasmids(ws, run="MAG1")
    assert [r["sample"] for r in res["per_sample"]] == ["group-a"] and res["samples_without_table"] == ["group-b"]


def test_two_assemblers_need_a_choice(ws):
    _results(ws, {"M1": [WHOLE]})
    _results(ws, {"M1": [WHOLE, *PIECES]}, assembler="SPAdes")
    with pytest.raises(PlasmidsRefused, match="informe --assembler com um destes: MEGAHIT, SPAdes"):
        run_plasmids(ws, run="MAG1")
    assert run_plasmids(ws, run="MAG1", assembler="SPAdes")["per_sample"][0]["plasmid_contigs"] == 3
    assert ui.build_args(ws, "plasmids", {"run": "MAG1", "assembler": "SPAdes"}) == ["plasmids", "--run", "MAG1", "--assembler=SPAdes"]
    for wrong in ({"run": "outra"}, {"run": "MAG1", "assembler": "--x"}):
        with pytest.raises(ui.UiRefused):
            ui.build_args(ws, "plasmids", wrong)


def test_alignments_with_the_two_limits_of_the_tutorial(ws, tmp_path, capsys):
    a, b, gff = tmp_path / "M1.paf", tmp_path / "M2.paf.gz", tmp_path / "db.gff"
    a.write_text("\n".join([
        _paf("c1", "pA", 1000, 800, 40), _paf("c2", "pA", 1000, 799, 60), _paf("c3", "pA", 1000, 1000, 39),
        _paf("c1", "pB", 500, 500, 60)]) + "\n", encoding="utf-8")
    b.write_bytes(gzip.compress(b""))  # minimap2 writes an empty file when nothing aligns
    gff.write_text("##gff-version 3\npA\tProdigal\tCDS\t1\t90\t.\t+\t0\tID=g1;gene=repA;product=Replication protein%2C RepA\n"
                   "pA\tAragorn\ttRNA\t100\t170\t.\t+\t.\tID=t1\npC\tProdigal\tCDS\t1\t90\t.\t+\t0\tID=g9\n"
                   "##FASTA\n>pA\nACGT\n", encoding="utf-8")
    args = ["-w", str(ws.root), "plasmids", str(a), str(b)]
    assert cli.main(args) == 2 and "os dois limites são sua escolha" in capsys.readouterr().err
    assert cli.main([*args, "--min-coverage", "0.8", "--min-mapq", "40", "--gff", str(gff)]) == 0
    data = q.plasmids_report(ws)["plasmids"]
    assert data["per_sample"] == [
        {"sample": "M1", "alignments": 4, "alignments_kept": 2, "contigs_aligned": 3, "contigs_kept": 1, "database_plasmids": 2},
        {"sample": "M2", "alignments": 0, "alignments_kept": 0, "contigs_aligned": 0, "contigs_kept": 0, "database_plasmids": 0}]
    assert data["features"] == {"CDS": 1, "tRNA": 1} and data["database_plasmids_without_features"] == ["pB"]
    first = _rows(data["artifacts"]["features_tsv"])[0]
    assert (first["contig"], first["gene"], first["product"]) == ("c1", "repA", "Replication protein, RepA")
    assert "li2018minimap2" in _detect_citations(ws.ledger.entries())


@pytest.mark.parametrize(("name", "text", "options", "message"), [
    ("a.tsv", HEADER.replace("plasmid_score", "virus_score") + "\n", {}, "é a tabela de vírus"),
    ("a.tsv", "seq\tlen\n", {}, "faltam as colunas seq_name"),
    ("a.tsv", f"{HEADER}\n{WHOLE}\n{WHOLE}\n", {}, "sequência repetida: k141_11"),
    ("a.tsv", f"{HEADER}\n{WHOLE}\tx\n", {}, "12 colunas; o cabeçalho tem 11"),
    ("a.tsv", f"{HEADER}\n", {"min_mapq": 1}, "são para arquivos .paf"),
    ("a.paf", "c1\t10\n", {"min_mapq": 1, "min_coverage": 0.5}, "não é PAF"),
    ("a.paf", _paf("c", "p", 0, 1, 1), {"min_mapq": 1, "min_coverage": 0.5}, "tamanho 0"),
    ("a.paf", "", {"min_mapq": 1, "min_coverage": 80}, "vai de 0 a 1"),
    ("a.paf", "", {"min_mapq": 1, "min_coverage": float("nan")}, "vai de 0 a 1"),
])
def test_refused_files(ws, tmp_path, name, text, options, message):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    with pytest.raises(PlasmidsRefused, match=message):
        run_plasmids(ws, [path], **options)
    assert not list(ws.metrics_dir.glob("plasmids*"))
    assert json.dumps([e["event"] for e in ws.ledger.entries()]).count("plasmids") == 0


def test_citations_of_the_programs_that_made_the_tables():
    def cited(event, **data):
        return set(_detect_citations([{"event": event, "data": data}])) - {"amplisentinel"}

    table = "profile_table_recorded"
    assert cited(table, format="kraken_report", pipeline_db="kraken2/db") == {"wood2019kraken2"}
    assert cited(table, format="kraken_report", pipeline_db="bracken/db") == {"wood2019kraken2", "lu2017bracken"}
    assert cited(table, format="metaphlan_profile", database="mpa_vJun23_CHOCOPhlAnSGB_202403") == {"blancomiguez2023metaphlan4"}
    assert cited(table, format="metaphlan_profile", database="mpa_v31_CHOCOPhlAn_201901") == {"beghini2021humann3"}
    assert cited("functional_recorded", mode="metatdenovo", reads_below_threshold={"pct_min": 0}) == {"aramaki2020kofamkoala"}
