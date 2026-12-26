"""`amplisentinel profile-table`: Kraken2 or Bracken reports, one per sample, in one table at one rank."""

import csv
import gzip
import json

import pytest

from amplisentinel import cli, profile_table, report
from amplisentinel import queries as q
from amplisentinel.profile_table import ProfileTableRefused, run_profile_table
from amplisentinel.workspace import Workspace

BACILLUS = [("P", 1239, 6, "Bacillota"), ("C", 91061, 8, "Bacilli"), ("O", 1385, 10, "Bacillales"),
            ("F", 186817, 12, "Bacillaceae"), ("G", 1386, 14, "Bacillus")]


def _line(clade, direct, code, taxid, spaces, name, extra=()):
    return "\t".join(["1.00", str(clade), str(direct), *map(str, extra), code, str(taxid), " " * spaces + name])


def _report(subtilis, strain, cereus, genus_only, fungi, unclassified, extra=()):
    """Bacillus with two species, one strain below the first one, and a yeast with a kingdom."""
    genus = subtilis + strain + cereus + genus_only
    lines = [
        _line(unclassified, unclassified, "U", 0, 0, "unclassified", extra),
        _line(genus + fungi, 0, "R", 1, 0, "root", extra),
        _line(genus + fungi, 0, "R1", 131567, 2, "cellular organisms", extra),
        _line(genus, 0, "D", 2, 4, "Bacteria", extra),
        *[_line(genus, genus_only if code == "G" else 0, code, taxid, spaces, name, extra)
          for code, taxid, spaces, name in BACILLUS],
        _line(subtilis + strain, subtilis, "S", 1423, 16, "Bacillus subtilis", extra),
        _line(strain, strain, "S1", 224308, 18, "Bacillus subtilis subsp. subtilis str. 168", extra),
        _line(cereus, cereus, "S", 1396, 16, "Bacillus cereus", extra),
        _line(fungi, 0, "D", 2759, 4, "Eukaryota", extra),
        _line(fungi, 0, "K", 4751, 6, "Fungi", extra),
        _line(fungi, fungi, "S", 4932, 8, "Saccharomyces cerevisiae", extra),
    ]
    return "\n".join(line for line in lines if line.split("\t")[1] != "0") + "\n"


def _bracken(rows, level="S"):
    head = "name\ttaxonomy_id\ttaxonomy_lvl\tkraken_assigned_reads\tadded_reads\tnew_est_reads\tfraction_total_reads"
    return "\n".join([head, *(f"{n}\t{t}\t{level}\t{c}\t0\t{c}\t0.1" for n, t, c in rows)]) + "\n"


@pytest.fixture
def ws(tmp_path):
    return Workspace.create(tmp_path / "ws", name="solo")


@pytest.fixture
def reports(tmp_path):
    a, b = tmp_path / "A_db1.kraken2.report.txt", tmp_path / "B_db1.kraken2.report.txt"
    a.write_text(_report(60, 20, 10, 5, 0, 100), encoding="utf-8")
    b.write_text(_report(10, 0, 0, 0, 30, 60), encoding="utf-8")
    return [b, a]


def _rows(artifact):
    with open(artifact["path"], encoding="utf-8", newline="") as fh:
        return list(csv.reader(fh, delimiter="\t"))


def test_species_table_taxonomy_and_reads_per_sample(ws, reports):
    res = run_profile_table(ws, reports, rank="species", suffix="_db1.kraken2.report.txt")
    # the 20 reads of the strain belong to its species; the 5 that stopped in the genus stay out
    assert _rows(res["artifacts"]["counts_tsv"]) == [
        ["taxonomy_id", "A", "B"], ["1396", "10", "0"], ["1423", "80", "10"], ["4932", "0", "30"]]
    taxonomy = _rows(res["artifacts"]["taxonomy_tsv"])
    assert taxonomy[0] == ["feature_id", "domain", "phylum", "class", "order", "family", "genus", "species"]
    assert taxonomy[2] == ["1423", "Bacteria", "Bacillota", "Bacilli", "Bacillales", "Bacillaceae", "Bacillus",
                           "Bacillus subtilis"]
    assert taxonomy[3] == ["4932", "Eukaryota", "", "", "", "", "", "Saccharomyces cerevisiae"]
    a, b = res["per_sample"]
    assert (a["total_reads"], a["unclassified_reads"], a["classified_reads"]) == (195, 100, 95)
    assert (a["reads_at_rank"], a["reads_without_rank"], a["reads_without_line"]) == (90, 5, 0)
    assert (b["unclassified_pct"], b["reads_at_rank_pct"], b["taxa_present"]) == (60.0, 40.0, 2)
    assert [s["sample"] for s in res["sources"]] == ["A", "B"]


def test_genus_and_domain(ws, reports):
    genus = run_profile_table(ws, reports, rank="genus", suffix="_db1.kraken2.report.txt")
    assert _rows(genus["artifacts"]["counts_tsv"])[1:] == [["1386", "95", "10"]]
    assert genus["per_sample"][1]["reads_without_rank"] == 30, "the yeast has no genus in this report"
    domain = run_profile_table(ws, reports, rank="domain", suffix="_db1.kraken2.report.txt")
    assert _rows(domain["artifacts"]["counts_tsv"])[1:] == [["2", "95", "10"], ["2759", "0", "30"]]


def test_kingdom_stands_for_a_domain_that_the_database_does_not_have(ws, tmp_path):
    path = tmp_path / "K.txt"
    path.write_text("\n".join([_line(9, 0, "R", 1, 0, "root"), _line(9, 0, "K", 4751, 2, "Fungi"),
                               _line(9, 9, "S", 4932, 4, "Saccharomyces cerevisiae")]), encoding="utf-8")
    assert _rows(run_profile_table(ws, [path], rank="domain")["artifacts"]["counts_tsv"])[1:] == [["4751", "9"]]
    species = run_profile_table(ws, [path], rank="species")
    assert _rows(species["artifacts"]["taxonomy_tsv"])[1][1] == "Fungi"
    assert species["per_sample"][0]["unclassified_reads"] is None, "no line for them is not zero"


def test_minimizer_columns_and_gz_give_the_same_table(ws, tmp_path):
    plain, wide = tmp_path / "S1.report", tmp_path / "x" / "S1.report.gz"
    wide.parent.mkdir()
    plain.write_text(_report(60, 20, 10, 5, 4, 100), encoding="utf-8")
    wide.write_bytes(gzip.compress(_report(60, 20, 10, 5, 4, 100, extra=(900, 800)).encode()))
    first = run_profile_table(ws, [plain], rank="species", prefix="plain")
    second = run_profile_table(ws, [wide], rank="species", prefix="wide")
    assert first["per_sample"] == second["per_sample"]
    assert first["artifacts"]["counts_tsv"]["sha256"] == second["artifacts"]["counts_tsv"]["sha256"]


def test_file_that_lost_lines_shows_the_reads_without_a_line(ws, tmp_path):
    path = tmp_path / "cut.txt"
    path.write_text("\n".join(_report(60, 20, 10, 5, 0, 100).splitlines()[:-2]) + "\n", encoding="utf-8")
    row = run_profile_table(ws, [path], rank="species")["per_sample"][0]
    assert row["reads_without_line"] == 30  # 20 of the strain and 10 of B. cereus


def test_bracken_tables_have_the_diversity_of_krakentools(ws, tmp_path):
    """Values printed by alpha_diversity.py and beta_diversity.py of KrakenTools for these three files."""
    one, two, three = (tmp_path / f"S{n}.tsv" for n in (1, 2, 3))
    one.write_text(_bracken([("Bacillus subtilis", 1423, 50), ("Bacillus cereus", 1396, 30), ("Homo sapiens", 9606, 20)]))
    two.write_text(_bracken([("Bacillus subtilis", 1423, 10), ("Homo sapiens", 9606, 60)]))
    three.write_text(_bracken([("Bacillus cereus", 1396, 25), ("Homo sapiens", 9606, 75)]))
    assert cli.main(["-w", str(ws.root), "profile-table", str(one), str(two), str(three), "--rank", "species"]) == 0
    data = q.profile_table_report(ws)["profile_table"]
    assert data["format"] == "bracken_table" and data["taxonomy_columns"] == ["species"]
    assert data["per_sample"][0]["reads_without_rank"] is None
    table = data["artifacts"]["counts_tsv"]["path"]
    assert cli.main(["-w", str(ws.root), "alpha", "--table", table, "--depth", "0"]) == 0
    assert cli.main(["-w", str(ws.root), "beta", "--table", table, "--depth", "0", "--metric", "braycurtis"]) == 0
    alpha = _rows({"path": ws.metrics_dir / "alpha_samples.tsv"})
    shannon = alpha[0].index("shannon_mean")
    assert [float(r[shannon]) for r in alpha[1:]] == pytest.approx([1.0296530140645737, 0.410116318288409, 0.5623351446188083], abs=1e-6)
    beta = _rows({"path": ws.metrics_dir / "beta_braycurtis_matrix.tsv"})
    assert [round(float(v), 3) for v in (beta[1][2], beta[1][3], beta[2][3])] == [0.647, 0.55, 0.294]


def test_table_and_taxonomy_go_into_collapse_taxa_report_and_ledger(ws, reports, capsys):
    base = ["-w", str(ws.root)]
    assert cli.main([*base, "profile-table", *map(str, reports), "--rank", "species",
                     "--suffix", "_db1.kraken2.report.txt"]) == 0
    out = capsys.readouterr().out
    assert "amostras=2  táxons=3" in out and "sem nome nesse nível=5" in out
    data = q.profile_table_report(ws)["profile_table"]
    files = data["artifacts"]
    assert cli.main([*base, "collapse-taxa", "--table", files["counts_tsv"]["path"],
                     "--taxonomy", files["taxonomy_tsv"]["path"], "--rank", "phylum"]) == 0
    collapsed = json.loads((ws.metrics_dir / "collapse_taxa_phylum.json").read_text(encoding="utf-8"))
    assert collapsed["features_missing_taxonomy"] == 0 and collapsed["total_reads_before"] == 130
    event = next(e for e in ws.ledger.entries() if e["event"] == "profile_table_recorded")
    assert event["data"]["artifacts"] == files and len(event["data"]["metrics"]["sha256"]) == 64
    assert ws.ledger.verify().ok
    html, _ = report.render_report_html(ws)
    assert "Read classification table (species: profile_table_species)" in html


def test_refusals(ws, tmp_path):
    def refused(message, files, **options):
        paths = []
        for name, text in files.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            paths.append(path)
        with pytest.raises(ProfileTableRefused, match=message):
            run_profile_table(ws, paths, **{"rank": "species", **options})

    good = _report(6, 2, 1, 1, 0, 9)
    bracken = _bracken([("Bacillus subtilis", 1423, 5)])
    refused("bancos ou versões de banco diferentes", {"a.txt": good, "b.txt": good.replace("Bacillota", "Firmicutes")})
    refused("mesma amostra", {"a.txt": good, "a.report": good})
    refused("formatos diferentes", {"a.txt": good, "b.txt": bracken})
    refused("está no nível species e --rank pede genus", {"a.txt": bracken}, rank="genus")
    refused("vazio", {"a.txt": "\n"})
    refused("formato não reconhecido", {"a.txt": "C\tread1\t1423\t150\t0:10\n"})
    refused("formato não reconhecido", {"a.txt": "%\treads\ttaxReads\tkmers\tdup\tcov\ttaxID\trank\ttaxName\n"})
    refused("linha 3: 3 colunas", {"a.txt": "\n".join(good.splitlines()[:2]) + "\n1.0\t5\t5\n"})
    refused("número inteiro", {"a.txt": good + "1.00\tx\t0\tS\t5\tnome\n"})
    refused("ramo inteiro", {"a.txt": good + _line(1, 2, "S", 5, 0, "nome")})
    refused("repetido", {"a.txt": bracken + "Bacillus subtilis\t1423\tS\t5\t0\t5\t0.1\n"})
    refused("não termina em", {"a.txt": good}, suffix=".report")
    refused("não sobra nome", {"a.txt": good}, suffix="a.txt")
    refused("nenhum táxon", {"a.txt": _line(5, 5, "U", 0, 0, "unclassified")})
    refused("prefix inválido", {"a.txt": good}, prefix="../x")
    with pytest.raises(ProfileTableRefused, match="não encontrado"):
        run_profile_table(ws, [tmp_path / "none.txt"], rank="species")
    with pytest.raises(ProfileTableRefused, match="é uma pasta"):
        run_profile_table(ws, [tmp_path], rank="species")
    assert not (ws.metrics_dir / "profile_table").exists(), "a refused table writes nothing"
    assert profile_table.sample_name(tmp_path / "S1.kreport.txt.gz", None) == "S1"
