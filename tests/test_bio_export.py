"""Tests for `amplisentinel bio-export` (BIOM v1, phyloseq, AnnData interoperability)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import biom
import numpy as np
import pandas as pd
import pytest
from scipy.io import mmread

from amplisentinel import bio_export
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace
from tests._opinion import assert_no_opinion

OPINION_WORDS = ("recommend", "should", "good", "bad", "suspicious", "sugiro", "recomendo", "suspeito")


def _make_fake_qza(path: Path, uuid: str, data_relpath: str, payload: bytes) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{uuid}/metadata.yaml", f"uuid: {uuid}\ntype: FeatureTable[Frequency]\nformat: BIOMV210DirFmt\n")
        zf.writestr(f"{uuid}/data/{data_relpath}", payload)
    return path


def _make_inputs(tmp_path: Path):
    ws = Workspace.create(tmp_path / "ws_exp", name="ws_exp")
    ws.ledger.append("init", {"workspace": "ws_exp"})

    counts = pd.DataFrame(
        {
            "S1": [10, 0, 5],
            "S2": [0, 20, 3],
            "S3": [4, 6, 0],
            "S_extra_table": [1, 1, 1],
        },
        index=pd.Index(["ASV1", "ASV2", "ASV3"], name="feature_id"),
    )
    table_path = tmp_path / "counts.tsv"
    counts.to_csv(table_path, sep="\t")

    meta_text = (
        "sample-id\tgroup\tstudy\n"
        "#q2:types\tcategorical\tcategorical\n"
        "S2\tcase\tP1\n"
        "S1\tctrl\tP1\n"
        "S3\tcase\tP2\n"
        "S_extra_meta\tctrl\tP2\n"
    )
    meta_path = tmp_path / "metadata.tsv"
    meta_path.write_text(meta_text, encoding="utf-8")

    tax_text = (
        "Feature ID\tTaxon\tConfidence\n"
        "ASV1\tk__Bacteria; p__Firmicutes; c__Bacilli; o__Bacillales; f__Bacillaceae; g__Bacillus; s__subtilis\t0.99\n"
        "ASV2\tk__Bacteria; p__Proteobacteria; g__Pseudomonas\t0.95\n"
    )
    tax_path = tmp_path / "taxonomy.tsv"
    tax_path.write_text(tax_text, encoding="utf-8")

    tree_path = tmp_path / "tree.nwk"
    tree_path.write_text("((ASV1:0.1,ASV2:0.2):0.3,ASV_other:0.4);\n", encoding="utf-8")

    qza_uuid = "11111111-2222-3333-4444-555555555555"
    qza_path = _make_fake_qza(tmp_path / "table.qza", qza_uuid, "dummy.txt", b"ok")
    return ws, table_path, meta_path, tax_path, tree_path, qza_path, qza_uuid


def test_bio_export_all_formats_alignment_and_provenance(tmp_path):
    ws, table_path, meta_path, tax_path, tree_path, qza_path, qza_uuid = _make_inputs(tmp_path)

    res = bio_export.run_bio_export(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        taxonomy_path=tax_path,
        tree_path=tree_path,
        qza_path=qza_path,
        formats=["biom", "phyloseq", "anndata"],
    )

    al = res["alignment"]
    assert al["samples_in_table"] == 4
    assert al["samples_in_metadata"] == 4
    assert al["samples_exported"] == 3
    assert al["samples_only_in_table"] == ["S_extra_table"]
    assert al["samples_only_in_metadata"] == ["S_extra_meta"]
    assert al["features_exported"] == 3
    assert al["features_with_taxonomy"] == 2
    assert al["features_missing_taxonomy"] == 1
    assert al["tree_tips_matched"] == 2
    assert al["tree_tips_missing_from_tree"] == 1
    assert res["source_qza_uuid"] == qza_uuid
    assert res["ledger_verified"] is True
    assert res["ledger_head_hash"] is not None

    # 1. BIOM v1.0 JSON round-trip via biom-format
    biom_path = Path(res["artifacts"]["biom_json"]["path"])
    biom_doc = json.loads(biom_path.read_text(encoding="utf-8"))
    assert biom_doc["amplisentinel_provenance"]["source_qza_uuid"] == qza_uuid
    assert biom_doc["amplisentinel_provenance"]["ledger_head_hash"] == res["ledger_head_hash"]
    bt = biom.Table.from_json(biom_doc)
    assert list(bt.ids(axis="sample")) == ["S1", "S2", "S3"]
    assert list(bt.ids(axis="observation")) == ["ASV1", "ASV2", "ASV3"]
    assert bt.metadata("S1", axis="sample")["group"] == "ctrl"
    assert bt.metadata("S2", axis="sample")["group"] == "case"
    assert "Bacillus" in bt.metadata("ASV1", axis="observation")["taxonomy"]

    # 2. Phyloseq aligned tables + loader R script
    otu = pd.read_csv(res["artifacts"]["phyloseq_otu_table"]["path"], sep="\t", index_col=0)
    tax = pd.read_csv(res["artifacts"]["phyloseq_tax_table"]["path"], sep="\t", index_col=0, dtype=str).fillna("")
    sdata = pd.read_csv(res["artifacts"]["phyloseq_sample_data"]["path"], sep="\t", index_col=0)
    assert list(otu.columns) == ["S1", "S2", "S3"]
    assert list(sdata.index) == ["S1", "S2", "S3"]
    assert list(otu.index) == list(tax.index) == ["ASV1", "ASV2", "ASV3"]
    assert tax.loc["ASV1", "Genus"] == "Bacillus"
    assert Path(res["artifacts"]["phyloseq_phy_tree"]["path"]).is_file()
    loader_r = Path(res["artifacts"]["phyloseq_loader_r"]["path"]).read_text(encoding="utf-8")
    assert "stopifnot(identical(colnames(otu), rownames(meta)))" in loader_r
    assert "phy_tree.nwk" in loader_r

    # 3. AnnData aligned matrices + Matrix Market roundtrip + uns.json
    x_tsv = pd.read_csv(res["artifacts"]["anndata_x_tsv"]["path"], sep="\t", index_col=0)
    obs = pd.read_csv(res["artifacts"]["anndata_obs_tsv"]["path"], sep="\t", index_col=0)
    var = pd.read_csv(res["artifacts"]["anndata_var_tsv"]["path"], sep="\t", index_col=0)
    mtx = mmread(res["artifacts"]["anndata_x_mtx"]["path"], spmatrix=False).toarray()
    assert x_tsv.shape == (3, 3)
    assert list(x_tsv.index) == list(obs.index) == ["S1", "S2", "S3"]
    assert list(x_tsv.columns) == list(var.index) == ["ASV1", "ASV2", "ASV3"]
    assert np.allclose(mtx, x_tsv.to_numpy(dtype=float))
    uns = json.loads(Path(res["artifacts"]["anndata_uns_json"]["path"]).read_text(encoding="utf-8"))
    assert uns["amplisentinel_provenance"]["source_qza_uuid"] == qza_uuid

    # Ledger integrity & no opinion words
    assert ws.ledger.verify().ok is True
    raw_json = Path(res["output"]["path"]).read_text(encoding="utf-8").lower()
    for word in OPINION_WORDS:
        assert not re.search(rf"\b{word}\b", raw_json)


def test_bio_export_direct_qza_inputs_and_cli_refusals(tmp_path, capsys):
    ws = Workspace.create(tmp_path / "ws_qza", name="ws_qza")
    ws.ledger.append("init", {"workspace": "ws_qza"})

    bt = biom.Table(
        np.array([[15.0, 2.0], [0.0, 9.0]]),
        observation_ids=["F1", "F2"],
        sample_ids=["A1", "A2"],
    )
    tbl_uuid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    tax_uuid = "99999999-8888-7777-6666-555555555555"
    tree_uuid = "12121212-3434-5656-7878-909090909090"

    qza_tbl = _make_fake_qza(
        tmp_path / "ft.qza", tbl_uuid, "feature-table.biom", bt.to_json("test").encode("utf-8")
    )
    qza_tax = _make_fake_qza(
        tmp_path / "tax.qza",
        tax_uuid,
        "taxonomy.tsv",
        b"Feature ID\tTaxon\nF1\tk__Bacteria; g__Lactobacillus\nF2\tk__Bacteria; g__Gardnerella\n",
    )
    qza_tree = _make_fake_qza(
        tmp_path / "tree.qza", tree_uuid, "tree.nwk", b"(F1:0.2,F2:0.3);\n"
    )

    rc = main(
        [
            "--workspace",
            str(ws.root),
            "bio-export",
            "--table",
            str(qza_tbl),
            "--taxonomy",
            str(qza_tax),
            "--tree",
            str(qza_tree),
            "--formats",
            "biom,anndata",
            "--prefix",
            "bio_export_qza",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert tbl_uuid in out
    assert_no_opinion(out, OPINION_WORDS)

    assert main(["--workspace", str(ws.root), "show", "bio-export", "bio_export_qza"]) == 0
    shown = json.loads(capsys.readouterr().out)
    be = shown["bio_export"]
    assert be["source_qza_uuid"] == tbl_uuid
    assert be["taxonomy_qza_uuid"] == tax_uuid
    assert be["tree_qza_uuid"] == tree_uuid
    assert be["alignment"]["tree_tips_matched"] == 2
    assert ws.ledger.verify().ok is True

    # Refusal: invalid format
    with pytest.raises(bio_export.BioExportRefused, match="formato inválido"):
        bio_export.run_bio_export(ws, table_path=qza_tbl, formats=["unknown_fmt"])

    # Refusal: zero overlapping samples
    bad_meta = tmp_path / "bad_meta.tsv"
    bad_meta.write_text("sample_id\tgroup\nZ1\tA\nZ2\tB\n", encoding="utf-8")
    with pytest.raises(bio_export.BioExportRefused, match="nenhuma amostra em comum"):
        bio_export.run_bio_export(ws, table_path=qza_tbl, metadata_path=bad_meta)


def test_exported_python_loader_keeps_a_sample_called_na(tmp_path: Path) -> None:
    from amplisentinel.bio_export import _anndata_loader_py

    source = _anndata_loader_py()
    start = source.index("def labeled(name)")
    space = {"pd": pd, "base": tmp_path}
    exec(source[start:source.index("obs = labeled(")], space)  # noqa: S102
    (tmp_path / "obs.tsv").write_text("sample_id\tage\tgroup\nNA\t31\tcase\n007\t\tNA\n", encoding="utf-8")

    obs = space["labeled"]("obs.tsv")

    assert obs.index.tolist() == ["NA", "007"]
    assert obs["age"].iloc[0] == 31 and pd.isna(obs["age"].iloc[1])
    assert pd.isna(obs["group"].iloc[1])


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript is not installed")
def test_exported_r_loader_keeps_a_sample_called_na(tmp_path: Path) -> None:
    from amplisentinel.bio_export import READ_LABELED_R

    (tmp_path / "obs.tsv").write_text("sample_id\tage\tgroup\nNA\t31\tcase\n007\t\tNA\n", encoding="utf-8")
    script = tmp_path / "check.R"
    script.write_text(
        READ_LABELED_R + 'df <- read_labeled("obs.tsv")\n'
        'stopifnot(identical(rownames(df), c("NA", "007")), df$age[1] == 31, is.na(df$age[2]), is.na(df$group[2]))\n',
        encoding="utf-8",
    )
    subprocess.run(["Rscript", str(script)], cwd=tmp_path, check=True)
