"""Real files that used to be read wrong: taxonomy, FASTQ, FASTA, gene sets and genome tables."""

import gzip
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from amplisentinel import (
    assembly,
    asv_search,
    bio_export,
    mags,
    metadata_reconcile,
    pathway_enrich,
    phylo,
    primers,
    qc_profile,
    taxonomy,
)
from amplisentinel.workspace import Workspace


def _ranks(text, tmp_path, name="tax.tsv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return [row["ranks"] for row in taxonomy._load_taxonomy_rows(path)[1]]


def test_same_genus_under_a_complete_and_an_incomplete_lineage(tmp_path):
    path = tmp_path / "tax.tsv"
    path.write_text(
        "Feature ID\tTaxon\n"
        "a\td__Bacteria; p__Bacillota; c__Clostridia; o__O; f__F; g__G\n"
        "b\td__Bacteria; p__Bacillota; c__; o__; f__; g__G\n",
        encoding="utf-8",
    )
    summary, _ = taxonomy.check_taxonomy(path)
    assert summary["ambiguous_parent_nodes"][0]["parent_lineages"] == [
        "Bacteria;Bacillota;<unassigned>;<unassigned>;<unassigned>",
        "Bacteria;Bacillota;Clostridia;O;F",
    ]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Family_XIII", "Family_XIII"),
        ("Marine_Group_II", "Marine_Group_II"),
        ("Lineage_IV", "Lineage_IV"),
        ("Clostridium_P", "Clostridium"),
        ("Clostridium_P perfringens", "Clostridium perfringens"),
        ("Escherichia coli_D", "Escherichia coli"),
    ],
)
def test_only_the_gtdb_suffix_is_removed(name, expected):
    assert taxonomy._harmonize_name("genus", name, "ncbi", {}) == expected


def test_ranks_keep_their_place(tmp_path):
    empty_middle, old_silva, underscore = _ranks(
        "Feature ID\tTaxon\n"
        "a\tBacteria;Bacillota;;;;Lactobacillus\n"
        "b\tD_0__Bacteria;D_1__Firmicutes;D_5__Lactobacillus\n"
        "c\td__Bacteria;s__uncultured_bacterium\n",
        tmp_path,
    )
    assert empty_middle["genus"] == "Lactobacillus" and empty_middle["class"] is None
    assert old_silva["phylum"] == "Firmicutes" and old_silva["genus"] == "Lactobacillus"
    assert underscore["species"] is None
    for text in ("Bacteria;Bacillota;;;;Lactobacillus", "D_0__Bacteria;D_1__Bacillota;D_5__Lactobacillus"):
        ranks = bio_export._parse_taxon_ranks(text)
        assert (ranks["Phylum"], ranks["Class"], ranks["Genus"]) == ("Bacillota", "", "Lactobacillus")


def test_taxonomy_written_by_r_compressed_or_from_qiime2(tmp_path):
    # write.table in R gives no name to the column of row names
    (row,) = _ranks("Kingdom\tPhylum\nASV1\tBacteria\tBacillota\n", tmp_path)
    assert (row["domain"], row["phylum"]) == ("Bacteria", "Bacillota")
    text = "Feature ID\tTaxon\na\td__Bacteria;p__Bacillota\n"
    with gzip.open(tmp_path / "t.tsv.gz", "wt") as fh:
        fh.write(text)
    with zipfile.ZipFile(tmp_path / "t.qza", "w") as zf:
        zf.writestr("0b1f/data/taxonomy.tsv", text)
    for name in ("t.tsv.gz", "t.qza"):
        assert taxonomy._load_taxonomy_rows(tmp_path / name)[1][0]["ranks"]["phylum"] == "Bacillota"
    (tmp_path / "bad.qza").write_bytes(b"x")
    with pytest.raises(taxonomy.TaxonomyRefused):
        taxonomy._load_taxonomy_rows(tmp_path / "bad.qza")


def test_domain_column_reaches_the_export(tmp_path):
    path = tmp_path / "ASV_tax.tsv"
    path.write_text("ASV_ID\tDomain\tPhylum\nASV1\tBacteria\tBacillota\n", encoding="utf-8")
    table, _ = bio_export._load_taxonomy_table(path)
    assert table.loc["ASV1", "Kingdom"] == "Bacteria"


def test_empty_read_does_not_end_the_file(tmp_path):
    path = tmp_path / "a_1.fastq"
    path.write_text("@1\nACGT\n+\nIIII\n@2\n\n+\n\n@3\nACGT\n+\nIIII\n", encoding="utf-8")
    assert [s for s, _ in primers.iter_fastq_records(path)] == ["ACGT", "", "ACGT"]
    assert len(list(primers.iter_fastq_records(path, max_reads=2))) == 2
    path.write_text("@1\nACGT\n+\nIIII\n@2\n\n+\n", encoding="utf-8")
    assert len(list(primers.iter_fastq_records(path))) == 2


def test_cut_gzip_is_refused(tmp_path):
    path = tmp_path / "a_1.fastq.gz"
    path.write_bytes(gzip.compress(b"@1\nACGT\n+\nIIII\n" * 50)[:-12])
    with pytest.raises(primers.PrimersRefused, match="incompleto"):
        list(primers.iter_fastq_records(path))
    with pytest.raises(qc_profile.QcProfileRefused, match="incompleto"):
        qc_profile.compute_qc_profile([path])


def test_asv_search_reads_rna_and_compressed_files(tmp_path):
    ws = Workspace.create(tmp_path / "ws", name="bio")
    with gzip.open(tmp_path / "a.fasta.gz", "wt") as fh:
        fh.write(">a\nACGTTGCAACGTAGCT\n>\nGGGGTTTTCCCCAAAA\n")
    res = asv_search.run_asv_search(ws, fasta_map={"R1": tmp_path / "a.fasta.gz"}, query_seq="ACGUUGCAACGUAGCU")
    assert res["queries"][0]["hits"][0]["match_type"] == "exact"


def test_gene_sets_without_description_and_features_without_q(tmp_path):
    ws = Workspace.create(tmp_path / "ws", name="bio")
    gmt = tmp_path / "sets.gmt"
    gmt.write_text("P1\t\tg1\tg2\tg3\n", encoding="utf-8")
    table = pd.DataFrame({"feature_id": [f"g{i}" for i in range(1, 13)], "lfc": range(12)})
    table["q_value"] = [0.01, 0.01, 0.9, 0.01] + [0.9] * 4 + [None] * 4
    table.to_csv(tmp_path / "stats.tsv", sep="\t", index=False)
    res = pathway_enrich.run_pathway_enrich(ws, tmp_path / "stats.tsv", library=None, gmt_path=gmt)
    (row,) = res["results"]
    assert row["set_size_defined"] == 3 and row["ora_hits"] == 2
    assert res["features_without_q_value"] == 4 and res["ora_background_features_count"] == 8
    # 8 tested, 3 in the set, 3 selected: P(X >= 2) = (3*5 + 1) / 56
    assert row["ora_p_value"] == pytest.approx(16 / 56, abs=1e-6)


def test_genome_without_rna_counts_is_not_read_as_zero(tmp_path, capsys):
    ws = Workspace.create(tmp_path / "ws", name="bio")
    checkm = tmp_path / "quality_report.tsv"
    checkm.write_text("Name\tCompleteness\tContamination\nm1\t95\t1\nm2\t95\t1\n", encoding="utf-8")
    rna = tmp_path / "rna.tsv"
    rna.write_text("name\t23S\t16S\t5S\ttRNA\nm1\t1\t1\t1\t20\n", encoding="utf-8")
    res = mags.run_mags(ws, checkm2_path=checkm, rna_path=rna)
    assert res["counts_by_tier"]["high"] == 1 and res["counts_by_tier"]["high_completeness_only"] == 1
    assert res["genomes_not_in_table"] == {"rna": ["m2"]}
    checkm.write_text("Name\tCompleteness\tContamination\nm1\t95\t1\nm1\t50\t1\n", encoding="utf-8")
    with pytest.raises(mags.MagsRefused, match="repetidos"):
        mags.run_mags(ws, checkm2_path=checkm)


def test_reconcile_refuses_a_column_that_does_not_exist(tmp_path):
    ws = Workspace.create(tmp_path / "ws", name="bio")
    (tmp_path / "m.tsv").write_text("run_accession\tregion\nSRR1\tV4\n", encoding="utf-8")
    ws.inventory_dir.mkdir(parents=True, exist_ok=True)
    (ws.inventory_dir / "ena_cache.json").write_text(json.dumps({"SRR1": {"study_accession": "P"}}), encoding="utf-8")
    with pytest.raises(metadata_reconcile.MetadataReconcileRefused, match="marcador"):
        metadata_reconcile.run_metadata_reconcile(ws, metadata_path=tmp_path / "m.tsv", marker_col="marcador")


def test_underscore_in_tree_names_is_kept(tmp_path):
    ws = Workspace.create(tmp_path / "ws", name="bio")
    (tmp_path / "t.tsv").write_text(
        "id\tS1\tS2\tS3\nASV_1\t1\t4\t0\nASV_2\t2\t0\t5\nASV_3\t3\t1\t1\n", encoding="utf-8"
    )
    (tmp_path / "t.nwk").write_text("((ASV_1:1,ASV_2:2):0.5,ASV_3:1);", encoding="utf-8")
    res = phylo.run_phylo(ws, table_path=tmp_path / "t.tsv", tree_path=tmp_path / "t.nwk")
    assert res["common_features"] == 3 and res["features_missing_from_tree"] == 0
    exported = bio_export.run_bio_export(ws, table_path=tmp_path / "t.tsv", tree_path=tmp_path / "t.nwk")
    assert exported["alignment"]["tree_tips_missing_from_tree"] == 0


def test_phylo_with_decimals_and_with_an_empty_sample(tmp_path):
    ws = Workspace.create(tmp_path / "ws", name="bio")
    (tmp_path / "t.nwk").write_text("((A:1,B:2):0.5,(C:1,D:1):0.5);", encoding="utf-8")
    counts = pd.DataFrame(
        {"S1": [10, 0, 5, 5], "S2": [0, 4, 4, 0], "S3": [7, 1, 0, 2], "S4": [0, 0, 0, 0]}, index=list("ABCD")
    )

    def distances(table):
        table.to_csv(tmp_path / "t.tsv", sep="\t", index_label="id")
        res = phylo.run_phylo(ws, table_path=tmp_path / "t.tsv", tree_path=tmp_path / "t.nwk")
        assert res["dropped_samples"] == ["S4"]
        mats = [pd.read_csv(res[k]["distance_matrix"]["path"], sep="\t", index_col=0) for k in
                ("unweighted_unifrac", "weighted_unifrac")]
        return res, [m.to_numpy() for m in mats]

    whole, whole_mats = distances(counts)
    parts, parts_mats = distances(counts / counts.sum().replace(0, 1))
    assert whole["faith_pd_summary"] == parts["faith_pd_summary"] and whole["faith_pd_summary"]["min"] > 0
    assert parts["table_has_decimals"] and not whole["table_has_decimals"]
    for a, b in zip(whole_mats, parts_mats):
        assert np.allclose(a, b) and a.max() > 0
    with pytest.raises(assembly.AssemblyRefused, match="contagens inteiras"):
        assembly.run_assembly(ws, tmp_path / "t.tsv", null_reps=9)


def test_assembly_roots_the_tree_when_asked(tmp_path):
    ws = Workspace.create(tmp_path / "ws", name="bio")
    (tmp_path / "t.nwk").write_text("(A:1,B:2,(C:1,D:1):0.5);", encoding="utf-8")
    (tmp_path / "t.tsv").write_text("id\tS1\tS2\tS3\nA\t3\t0\t2\nB\t0\t4\t2\nC\t5\t1\t0\nD\t0\t0\t6\n", encoding="utf-8")
    kw = {"tree_path": tmp_path / "t.nwk", "null_reps": 9}
    with pytest.raises(assembly.AssemblyRefused, match="--midpoint-root"):
        assembly.run_assembly(ws, tmp_path / "t.tsv", **kw)
    res = assembly.run_assembly(ws, tmp_path / "t.tsv", midpoint_root=True, **kw)
    assert res["tree"]["midpoint_root_applied"] and res["beta_nti_summary"]["median"] is not None
