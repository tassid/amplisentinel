"""Which rank each name of a taxonomy text is, in databases with other levels than the usual seven."""

import json

import pytest

from amplisentinel import bio_export, taxonomy
from amplisentinel.cli import main
from amplisentinel.lineage import LineageRefused, split_lineage
from amplisentinel.workspace import Workspace

# PR2 5.1.0: Domain, Supergroup, Division, Subdivision, Class, Order, Family, Genus, Species.
PR2 = "Eukaryota;TSAR;Alveolata;Ciliophora;Spirotrichea;Tintinnida;Codonellidae;Tintinnopsis;Tintinnopsis_beroidea"


def _table(ws: Workspace):
    path = ws.root / "table.tsv"
    path.write_text("feature_id\ts1\ts2\na1\t10\t5\na2\t3\t8\n", encoding="utf-8")
    return path


def test_prefixes_tell_the_rank_and_other_prefixes_are_not_a_rank() -> None:
    ranks, by_position = split_lineage("d__Bacteria; p__Bacillota; c__Bacilli; o__X; f__Y; sf__Z")
    assert ranks == {"domain": "Bacteria", "phylum": "Bacillota", "class": "Bacilli", "order": "X", "family": "Y"}
    assert not by_position
    ranks, _ = split_lineage("k__Fungi;p__A;c__B;o__C;f__D;g__E;s__F;sh__SH1.10FU;t__x")
    assert ranks["species"] == "F" and ranks["genus"] == "E"
    ranks, by_position = split_lineage("Bacteria;Bacillota;;;;;")
    assert ranks == {"domain": "Bacteria", "phylum": "Bacillota"} and by_position


def test_more_levels_than_names_are_refused() -> None:
    with pytest.raises(LineageRefused, match="9 níveis sem prefixo"):
        split_lineage(PR2)


def test_pr2_text_never_becomes_the_wrong_genus(tmp_path, capsys) -> None:
    ws = Workspace.create(tmp_path / "ws", name="pr2")
    table = _table(ws)
    text = ws.root / "taxonomy.tsv"
    text.write_text(f"Feature ID\tTaxon\na1\t{PR2}\na2\tEukaryota;TSAR\n", encoding="utf-8")
    for command in (
        ["collapse-taxa", "--table", str(table), "--taxonomy", str(text), "--rank", "genus"],
        ["taxonomy-check", "--taxonomy", str(text)],
        ["figure", "taxa-bar", "--table", str(table), "--taxonomy", str(text)],
    ):
        assert main(["-w", str(ws.root), *command]) == 2, command
        assert "9 níveis sem prefixo" in capsys.readouterr().err
    with pytest.raises(bio_export.BioExportRefused, match="9 níveis"):
        bio_export._load_taxonomy_table(text)


def test_pr2_columns_are_read_by_name_and_a_missing_level_is_told(tmp_path, capsys) -> None:
    ws = Workspace.create(tmp_path / "ws", name="pr2")
    table = _table(ws)
    columns = ws.root / "ASV_tax.pr2.tsv"
    head = "ASV_ID\tDomain\tSupergroup\tDivision\tSubdivision\tClass\tOrder\tFamily\tGenus\tSpecies\n"
    columns.write_text(head + "a1\t" + PR2.replace(";", "\t") + "\na2\tEukaryota" + "\t" * 8 + "\n", encoding="utf-8")
    ws.rules_file.write_text("taxonomy:\n  unassigned_phylum_pct_max: 10\n", encoding="utf-8")

    assert main(["-w", str(ws.root), "taxonomy-check", "--taxonomy", str(columns)]) == 0
    assert "níveis sem coluna nesta tabela: phylum" in capsys.readouterr().out
    check = json.loads((ws.metrics_dir / "taxonomy_check.json").read_text(encoding="utf-8"))
    assert check["hierarchy_gaps_count"] == 0  # the database has no phylum: it is not a gap of the ASV
    assert "phylum" not in check["rank_summary"] and check["rule_evaluations"] == []

    base = ["-w", str(ws.root), "collapse-taxa", "--table", str(table), "--taxonomy", str(columns), "--rank"]
    assert main([*base, "genus"]) == 0
    collapsed = (ws.metrics_dir / "collapse_taxa" / "collapse_taxa_genus_counts.tsv").read_text(encoding="utf-8")
    assert "d__Eukaryota;c__Spirotrichea;o__Tintinnida;f__Codonellidae;g__Tintinnopsis\t10" in collapsed
    capsys.readouterr()
    assert main([*base, "phylum"]) == 2
    assert "não tem a coluna do nível phylum" in capsys.readouterr().err


def test_ranks_read_by_position_are_told(tmp_path, capsys) -> None:
    ws = Workspace.create(tmp_path / "ws", name="nifh")
    text = ws.root / "taxonomy.tsv"
    text.write_text("Feature ID\tTaxon\na1\tBacteria;Bacillota\na2\tUnassigned\n", encoding="utf-8")
    assert main(["-w", str(ws.root), "taxonomy-check", "--taxonomy", str(text)]) == 0
    assert "1 linhas sem prefixo (como g__): o nível foi lido pela posição (1º domain" in capsys.readouterr().out
    assert taxonomy._load_taxonomy_rows(text)[1][0]["ranks"]["phylum"] == "Bacillota"


def test_export_keeps_every_level_in_its_place(tmp_path) -> None:
    path = tmp_path / "ASV_tax.tsv"
    head = "ASV_ID\tDomain\tSupergroup\tDivision\tSubdivision\tClass\tOrder\tFamily\tGenus\tSpecies\tconfidence\n"
    path.write_text(head + "a1\t" + PR2.replace(";", "\t") + "\t0.9\na2\tEukaryota\t\tAlveolata" + "\t" * 7 + "0.5\n",
                    encoding="utf-8")
    table, _ = bio_export._load_taxonomy_table(path)
    assert table.loc["a1", "Taxon"] == PR2.replace(";", "; ") and table.loc["a1", "Genus"] == "Tintinnopsis"
    assert table.loc["a2", "Taxon"] == "Eukaryota; ; Alveolata"
