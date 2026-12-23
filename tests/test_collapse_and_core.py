"""Tests for taxonomic collapse (`collapse-taxa`) and core microbiome (`core-microbiome`)."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amplisentinel import (
    aldex,
    bundle,
    cli,
    collapse_taxa,
    compositional,
    confounders,
    core_microbiome,
    diff_abund,
    report,
)
from amplisentinel import queries as q
from amplisentinel.workspace import Workspace


def _init_ws(tmp_path: Path) -> Workspace:
    ws_dir = tmp_path / "ws"
    assert cli.main(["new", str(ws_dir), "--name", "taxa_core_test"]) == 0
    return Workspace.open(ws_dir)


def _write_tsv(path: Path, df: pd.DataFrame, *, index: bool = True) -> Path:
    df.to_csv(path, sep="\t", index=index)
    return path


def test_collapse_taxa_ancestor_merge_drop_harmonize_and_homonyms(tmp_path: Path, capsys) -> None:
    ws = _init_ws(tmp_path)
    counts = pd.DataFrame(
        {
            "S1": [100, 50, 200, 30, 20, 10],
            "S2": [150, 60, 100, 40, 25, 15],
            "S3": [80, 40, 120, 10, 30, 5],
        },
        index=["ASV1", "ASV2", "ASV3", "ASV4", "ASV5", "ASV6_notax"],
    )
    counts.index.name = "ASV_ID"
    tbl = _write_tsv(ws.root / "asvs.tsv", counts)

    # QIIME 2 style taxonomy with SILVA Firmicutes -> GTDB Bacillota harmonization,
    # an unassigned genus (ASV4), a homonym genus under two families (ASV2 & ASV5),
    # and ASV6_notax missing from taxonomy.
    tax = pd.DataFrame(
        {
            "Feature ID": ["ASV1", "ASV2", "ASV3", "ASV4", "ASV5"],
            "Taxon": [
                "d__Bacteria; p__Firmicutes; c__Bacilli; o__Bacillales; f__Bacillaceae; g__Bacillus",
                "d__Bacteria; p__Firmicutes; c__Bacilli; o__Bacillales; f__Bacillaceae; g__HomonymX",
                "d__Bacteria; p__Proteobacteria; c__Gammaproteobacteria; o__Pseudomonadales; f__Pseudomonadaceae; g__Pseudomonas",
                "d__Bacteria; p__Firmicutes; c__Bacilli; o__Bacillales; f__Bacillaceae; g__",
                "d__Bacteria; p__Bacteroidota; c__Bacteroidia; o__Bacteroidales; f__Bacteroidaceae; g__HomonymX",
            ],
            "Confidence": ["0.99", "0.95", "0.98", "0.90", "0.92"],
        }
    )
    tax_path = _write_tsv(ws.root / "taxonomy.tsv", tax, index=False)

    # 1) Default ancestor + lineage + GTDB harmonization
    rc = cli.main(
        [
            "-w",
            str(ws.root),
            "collapse-taxa",
            "--table",
            str(tbl),
            "--taxonomy",
            str(tax_path),
            "--rank",
            "genus",
            "--harmonize",
            "gtdb",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "rank=genus" in out
    assert "taxa_out=6" in out

    rep = q.collapse_taxa_report(ws)["collapse_taxa"]
    assert rep["read_mass_conservation_abs_error"] == pytest.approx(0.0)
    assert rep["features_missing_taxonomy"] == 1
    assert rep["features_unclassified_at_rank"] == 2  # ASV4 + ASV6_notax
    assert rep["harmonization_changes"] >= 4  # Firmicutes->Bacillota (x3), Proteobacteria->Pseudomonadota
    assert rep["homonym_collisions_count"] == 0

    col_counts = pd.read_csv(rep["artifacts"]["collapsed_counts_tsv"]["path"], sep="\t", index_col=0)
    assert any("p__Bacillota" in idx for idx in col_counts.index)
    assert any("f__Bacillaceae;g__Unclassified" in idx for idx in col_counts.index)
    assert "Unclassified__missing_taxonomy" in col_counts.index
    assert col_counts.to_numpy().sum() == pytest.approx(counts.to_numpy().sum())

    # 2) Leaf mode detects homonym collision (HomonymX under two distinct families)
    res_leaf = collapse_taxa.run_collapse_taxa(
        ws,
        tbl,
        tax_path,
        rank="genus",
        unclassified_mode="drop",
        label_mode="leaf",
        prefix="collapse_taxa_genus_drop",
    )
    assert res_leaf["homonym_collisions_count"] == 1
    assert res_leaf["homonym_collisions"][0]["leaf_label"] == "HomonymX"
    assert res_leaf["features_dropped"] == 2
    assert res_leaf["total_reads_dropped"] == pytest.approx(counts.loc[["ASV4", "ASV6_notax"]].to_numpy().sum())
    assert res_leaf["read_mass_conservation_abs_error"] == pytest.approx(0.0)
    assert ws.ledger.verify().ok


def test_collapse_taxa_qza_taxonomy_and_refusals(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    counts = pd.DataFrame({"S1": [10, 20], "S2": [30, 40]}, index=["F1", "F2"])
    tbl = _write_tsv(ws.root / "c.tsv", counts)

    tax_uuid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    tax_qza = ws.root / "tax.qza"
    with zipfile.ZipFile(tax_qza, "w") as zf:
        zf.writestr(f"{tax_uuid}/metadata.yaml", f"uuid: {tax_uuid}\ntype: FeatureData[Taxonomy]\n")
        zf.writestr(
            f"{tax_uuid}/data/taxonomy.tsv",
            "Feature ID\tTaxon\nF1\td__Bacteria; p__Bacillota\nF2\td__Bacteria; p__Bacteroidota\n",
        )

    res = collapse_taxa.run_collapse_taxa(ws, tbl, tax_qza, rank="phylum")
    assert res["taxonomy"]["qza_uuid"] == tax_uuid
    assert res["taxa_after"] == 2
    assert res["unclassified_reads_pct"] == 0.0

    with pytest.raises(collapse_taxa.CollapseTaxaRefused):
        collapse_taxa.run_collapse_taxa(ws, tbl, tax_qza, rank="subspecies")


def test_core_microbiome_grid_sloan_and_groups(tmp_path: Path, capsys) -> None:
    ws = _init_ws(tmp_path)
    rng = np.random.default_rng(12345)

    n_samples = 24
    samples = [f"S{i:02d}" for i in range(1, n_samples + 1)]
    # Generate a realistic metacommunity following neutral-like occupancy vs abundance
    n_taxa = 40
    taxa = [f"T{i:02d}" for i in range(1, n_taxa + 1)]
    # Log-spaced metacommunity proportions
    raw_p = np.geomspace(0.25, 0.0005, n_taxa)
    raw_p = raw_p / raw_p.sum()

    # Sample local communities via Dirichlet-Multinomial (approximate Sloan neutral dynamics)
    Nm = 50.0
    mat = np.zeros((n_taxa, n_samples), dtype=float)
    for j in range(n_samples):
        local_p = rng.dirichlet(np.maximum(Nm * raw_p, 1e-4))
        mat[:, j] = rng.multinomial(5000, local_p)

    # Make T01 and T02 strictly core in all samples
    mat[0, :] = np.maximum(mat[0, :], 300)
    mat[1, :] = np.maximum(mat[1, :], 250)
    # Make T03 group-A exclusive core and T04 group-B exclusive core
    mat[2, :12] = 400
    mat[2, 12:] = 0
    mat[3, :12] = 0
    mat[3, 12:] = 400

    counts_df = pd.DataFrame(mat, index=taxa, columns=samples)
    counts_df.index.name = "ASV_ID"
    tbl = _write_tsv(ws.root / "core_counts.tsv", counts_df)

    meta_df = pd.DataFrame(
        {
            "sample": samples,
            "habitat": ["soil"] * 12 + ["plastisphere"] * 12,
        }
    )
    meta = _write_tsv(ws.root / "core_meta.tsv", meta_df, index=False)

    rc = cli.main(
        [
            "-w",
            str(ws.root),
            "core-microbiome",
            "--table",
            str(tbl),
            "--metadata",
            str(meta),
            "--group-col",
            "habitat",
            "--core-prevalence",
            "0.8",
            "--core-detection",
            "0.001",
            "--bootstraps",
            "15",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "core-microbiome" in out
    assert "sloan_m=" in out

    rep = q.core_microbiome_report(ws)["core_microbiome"]
    assert rep["sloan_neutral"]["fitted"] is True
    assert 0.0 < rep["sloan_neutral"]["migration_rate_m"] <= 1.0
    assert rep["sloan_neutral"]["r2_neutral"] is not None
    assert rep["sloan_neutral"]["bootstrap"]["bootstraps_completed"] == 15
    assert "T01" in rep["primary_core"]["core_features"]
    assert "T02" in rep["primary_core"]["core_features"]

    ga = rep["group_analysis"]
    assert ga["group_col"] == "habitat"
    assert "T01" in ga["shared_core_features"]
    assert "T03" in ga["exclusive_core_features"]["soil"]
    assert "T04" in ga["exclusive_core_features"]["plastisphere"]
    assert len(ga["pairwise_jaccard"]) == 1

    # Determinism check with same seed
    res2 = core_microbiome.run_core_microbiome(
        ws,
        tbl,
        metadata_path=meta,
        group_col="habitat",
        core_prevalence=0.8,
        core_detection=0.001,
        bootstraps=15,
        seed=42,
        prefix="core_microbiome_rep2",
    )
    assert res2["sloan_neutral"]["migration_rate_m"] == rep["sloan_neutral"]["migration_rate_m"]
    assert res2["sloan_neutral"]["bootstrap"] == rep["sloan_neutral"]["bootstrap"]

    # HTML report contains deterministic Sloan SVG, heatmap SVG & tables
    html_text, meta_rep = report.render_report_html(ws, generated_at="2026-12-20T00:00:00Z")
    html_text_2, _ = report.render_report_html(ws, generated_at="2026-12-20T00:00:00Z")
    assert html_text == html_text_2
    assert "Core microbiome &amp; Sloan neutral model" in html_text
    assert "Observed occupancy" in html_text
    assert "Core grid: taxa count (read mass %)" in html_text
    assert "<polyline" in html_text
    assert meta_rep["bioinfo_count"] >= 2

    # RO-Crate bundle includes sloan2006neutral citation
    bres = bundle.create_bundle(ws)
    assert "sloan2006neutral" in bres["citations_keys"]
    assert ws.ledger.verify().ok


def test_rich_svg_visuals_stacked_taxa_and_volcano(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    counts = pd.DataFrame(
        {"S1": [60, 30, 10], "S2": [20, 50, 30], "S3": [10, 20, 70]},
        index=["F1", "F2", "F3"],
    )
    tbl = _write_tsv(ws.root / "c.tsv", counts)
    tax = _write_tsv(
        ws.root / "t.tsv",
        pd.DataFrame(
            {
                "Feature ID": ["F1", "F2", "F3"],
                "Taxon": [
                    "d__Bacteria; p__Bacillota; g__Bacillus",
                    "d__Bacteria; p__Bacteroidota; g__Bacteroides",
                    "d__Bacteria; p__Pseudomonadota; g__Pseudomonas",
                ],
            }
        ),
        index=False,
    )
    collapse_taxa.run_collapse_taxa(ws, tbl, tax, rank="genus")

    # The report reads what the analyses write, so the results come from the analyses.
    many = pd.DataFrame(
        {f"S{i}": [100 + 10 * i, 300 - 20 * i, 50 + i, 80 + (i % 3) * 7] for i in range(1, 9)},
        index=["F1", "F2", "F3", "F4"],
    )
    many_tbl = _write_tsv(ws.root / "many.tsv", many)
    meta = _write_tsv(
        ws.root / "m.tsv",
        pd.DataFrame({"sample-id": many.columns, "grp": ["A"] * 4 + ["B"] * 4, "site": ["x", "y"] * 4}),
        index=False,
    )
    diff_abund.run_diff_abund(
        ws, table_path=many_tbl, metadata_path=meta, group_col="grp", method="clr_welch", prefix="diff_abund_volcano"
    )
    aldex.run_aldex(
        ws, table_path=many_tbl, metadata_path=meta, group_col="grp", mc_samples=16, prefix="aldex_volcano"
    )
    confounders.run_confounders(ws, metadata_path=meta, target_col="grp", batch_cols=["site"])
    compositional.run_clr(ws, table_path=many_tbl, min_prevalence=0.0)

    html1, _ = report.render_report_html(ws, generated_at="2026-12-20T00:00:00Z")
    html2, _ = report.render_report_html(ws, generated_at="2026-12-20T00:00:00Z")
    assert html1 == html2
    assert "Per-sample stacked composition (genus)" in html1
    assert "Volcano plot (diff_abund_volcano)" in html1
    assert "ALDEx2-like CLR DA (aldex_volcano)" in html1
    assert "-log10(q)" in html1
    assert "<td></td>" not in html1
    assert "<script" not in html1.lower()


def test_report_draws_only_the_tables_of_its_own_project(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path)
    tbl = _write_tsv(ws.root / "c.tsv", pd.DataFrame({"S1": [60, 40], "S2": [20, 80]}, index=["F1", "F2"]))
    tax = _write_tsv(
        ws.root / "t.tsv",
        pd.DataFrame({"Feature ID": ["F1", "F2"], "Taxon": ["d__B; g__Bacillus", "d__B; g__Vibrio"]}),
        index=False,
    )
    res = collapse_taxa.run_collapse_taxa(ws, tbl, tax, rank="genus")
    rel = Path(res["artifacts"]["collapsed_relabund_tsv"]["path"])
    copy_dir = tmp_path / "copy"
    shutil.copytree(ws.root, copy_dir)
    copy = Workspace.open(copy_dir)
    title = "Per-sample stacked composition (genus)"

    # The copy uses its own file, also when the project it came from has changed or is gone.
    rel.write_text("changed", encoding="utf-8")
    assert title in report.render_report_html(copy)[0]
    html = report.render_report_html(ws)[0]
    assert title not in html
    assert f"Plot not drawn, sha256 differs from the recorded one: <code>{rel.relative_to(ws.root)}</code>" in html
    (copy.root / rel.relative_to(ws.root)).unlink()
    assert "Plot not drawn, file not found" in report.render_report_html(copy)[0]
