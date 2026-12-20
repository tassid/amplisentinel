"""Tests for taxonomic hierarchy validation and SILVA/GTDB/NCBI harmonization."""

import json
import re
from pathlib import Path

import pytest

from amplisentinel import taxonomy
from amplisentinel.cli import main
from amplisentinel.common import sha256_file
from amplisentinel.workspace import Workspace


def test_taxonomy_qiime2_harmonization_gaps_homonyms_organelles_and_rules(tmp_path):
    tax = tmp_path / "taxonomy.tsv"
    tax.write_text(
        "Feature ID\tTaxon\tConfidence\n"
        "ASV1\td__Bacteria; p__Firmicutes; c__Bacilli; o__Lactobacillales; f__Lactobacillaceae; g__Lactobacillus; s__crispatus\t0.99\n"
        "ASV2\td__Bacteria; p__Proteobacteria; c__Alphaproteobacteria; o__Rickettsiales; f__Mitochondria; g__Mitochondria\t0.98\n"
        "ASV3\td__Bacteria; p__Cyanobacteria; c__Cyanobacteriia; o__Chloroplast; f__Chloroplast\t0.95\n"
        "ASV4\td__Bacteria; p__Firmicutes_A; c__Clostridia; o__Oscillospirales; f__Ruminococcaceae; g__SharedGenus\t0.90\n"
        "ASV5\td__Bacteria; p__Bacteroidetes; c__Bacteroidia; o__Bacteroidales; f__Prevotellaceae; g__SharedGenus\t0.91\n"
        "ASV6\td__Bacteria; p__; c__; o__; f__OrphanFamily; g__OrphanGenus\t0.85\n"
        "ASV7\tUnassigned\t0.10\n",
        encoding="utf-8",
    )
    syns = tmp_path / "custom_syns.tsv"
    syns.write_text("rank\tsource_name\ttarget_name\ngenus\tLactobacillus\tLactobacillus_s_l\n", encoding="utf-8")

    ws = Workspace.create(tmp_path / "ws_tax", name="bio")
    ws.rules_file.write_text("taxonomy:\n  unassigned_phylum_pct_max: 25\n", encoding="utf-8")

    res = taxonomy.run_taxonomy_check(
        ws,
        taxonomy_path=tax,
        target_scheme="gtdb",
        synonyms_path=syns,
    )
    assert res["input_format"] == "qiime2"
    assert res["features_total"] == 7
    assert res["hierarchy_gaps_count"] == 1
    assert res["hierarchy_gaps"][0]["feature_id"] == "ASV6"
    assert res["ambiguous_parent_nodes_count"] == 1
    assert res["ambiguous_parent_nodes"][0]["name"] == "SharedGenus"

    org = res["organelle_and_domain_counts"]
    assert org["mitochondria"] == 1
    assert org["chloroplast"] == 1
    assert org["bacteria"] == 6
    assert org["unassigned_all_ranks"] == 1

    # Firmicutes -> Bacillota, Proteobacteria -> Pseudomonadota, Cyanobacteria -> Cyanobacteriota,
    # Firmicutes_A -> Bacillota, Bacteroidetes -> Bacteroidota, Lactobacillus -> Lactobacillus_s_l
    assert res["harmonization_changes_total"] == 6
    harm_path = Path(res["harmonized_table"]["path"])
    assert harm_path.exists()
    assert sha256_file(harm_path) == res["harmonized_table"]["sha256"]
    harm_text = harm_path.read_text(encoding="utf-8")
    assert "Bacillota" in harm_text
    assert "Pseudomonadota" in harm_text
    assert "Lactobacillus_s_l" in harm_text

    # 2/7 unassigned at phylum (ASV6 + ASV7) = 28.57% > 25% -> above
    assert res["rank_summary"]["phylum"]["rule_result"] == "above"

    raw = (ws.metrics_dir / "taxonomy_check.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert ws.ledger.entries()[-1]["event"] == "taxonomy_checked"
    assert ws.ledger.verify().ok


def test_taxonomy_tabular_dada2_format_and_cli_show(tmp_path, capsys):
    tax = tmp_path / "ASV_tax.tsv"
    tax.write_text(
        "ASV_ID\tKingdom\tPhylum\tClass\tOrder\tFamily\tGenus\tSpecies\n"
        "asv1\tBacteria\tBacillota\tBacilli\tLactobacillales\tLactobacillaceae\tLactobacillus\t\n"
        "asv2\tArchaea\tEuryarchaeota\tMethanobacteria\t\t\t\t\n",
        encoding="utf-8",
    )
    ws = Workspace.create(tmp_path / "ws_tab", name="bio")
    assert main([
        "-w", str(ws.root),
        "taxonomy-check",
        "--taxonomy", str(tax),
        "--target-scheme", "silva",
    ]) == 0
    capsys.readouterr()
    assert main(["-w", str(ws.root), "show", "taxonomy-check"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["taxonomy_check"]["input_format"] == "tabular"
    assert shown["taxonomy_check"]["organelle_and_domain_counts"]["archaea"] == 1
    assert shown["taxonomy_check"]["harmonization_changes_total"] == 1  # Bacillota -> Firmicutes
    assert main(["-w", str(ws.root), "verify"]) == 0


def test_taxonomy_refusals(tmp_path):
    ws = Workspace.create(tmp_path / "ws_err", name="bio")
    with pytest.raises(taxonomy.TaxonomyRefused):
        taxonomy.run_taxonomy_check(ws, taxonomy_path=tmp_path / "missing.tsv")
    bad = tmp_path / "bad.tsv"
    bad.write_text("colA\tcolB\n1\t2\n", encoding="utf-8")
    with pytest.raises(taxonomy.TaxonomyRefused):
        taxonomy.run_taxonomy_check(ws, taxonomy_path=bad)
