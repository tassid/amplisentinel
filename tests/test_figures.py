"""Comprehensive unit, CLI, determinism, refusal, report, UI and MCP tests for `amplisentinel figure`."""

from __future__ import annotations

import asyncio
import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from amplisentinel import (
    aldex,
    cli,
    cooccurrence,
    da_consensus,
    diversity,
    figures,
    maaslin,
    queries,
    rarefaction,
    report,
    richness_extrap,
    ui,
)
from amplisentinel.cli_help import fill_missing_help
from amplisentinel.mcp_server import build_server
from amplisentinel.workspace import Workspace
from tests._opinion import assert_no_opinion

OPINION_WORDS = [
    "good",
    "bad",
    "suspicious",
    "expected",
    "recommend",
    "should",
    "significant",
    "bom",
    "ruim",
    "suspeito",
    "recomenda",
    "significativo",
]

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _ws(tmp_path: Path, name: str = "ws_fig") -> Workspace:
    ws_dir = tmp_path / name
    assert cli.main(["new", str(ws_dir), "--name", name]) == 0
    return Workspace.open(ws_dir)


def _synthetic_study(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create deterministic synthetic count table (18 features x 12 samples), metadata and taxonomy."""
    rng = np.random.default_rng(12345)
    samples = [f"S{i:02d}" for i in range(1, 13)]
    groups = ["Control"] * 6 + ["Case"] * 6
    studies = ["StudyA", "StudyA", "StudyA", "StudyB", "StudyB", "StudyB"] * 2
    ages = [25, 30, 35, 28, 32, 40, 26, 31, 36, 29, 34, 42]

    n_feat = 18
    feats = [f"ASV{i:02d}" for i in range(1, n_feat + 1)]
    mat = np.zeros((n_feat, len(samples)), dtype=int)
    for i in range(n_feat):
        base = int(20 + (n_feat - i) * 18)
        for j in range(len(samples)):
            mult = 1.0
            if i < 4 and groups[j] == "Case":
                mult = 5.0
            elif 4 <= i < 8 and groups[j] == "Control":
                mult = 4.5
            mat[i, j] = max(0, int(rng.poisson(base * mult)))
    # Ensure a few singletons/doubletons for richness-extrap
    mat[16, :] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    mat[17, :] = [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    table_path = tmp_path / "counts.tsv"
    pd.DataFrame(mat, index=feats, columns=samples).to_csv(
        table_path, sep="\t", index_label="feature_id"
    )

    meta_path = tmp_path / "metadata.tsv"
    pd.DataFrame(
        {"sample": samples, "diagnosis": groups, "study": studies, "age": ages}
    ).to_csv(meta_path, sep="\t", index=False)

    genera = [
        "Lactobacillus", "Gardnerella", "Prevotella", "Atopobium",
        "Streptococcus", "Bifidobacterium", "Sneathia", "Megasphaera",
        "Bacteroides", "Faecalibacterium", "Escherichia", "Roseburia",
    ]
    tax_rows = []
    for i, fid in enumerate(feats):
        g = genera[i % len(genera)]
        tax_rows.append(
            {
                "Feature ID": fid,
                "Taxon": f"d__Bacteria; p__Firmicutes; c__Bacilli; o__Lactobacillales; f__Fam{i % 4}; g__{g}",
                "Confidence": 0.99,
            }
        )
    tax_path = tmp_path / "taxonomy.tsv"
    pd.DataFrame(tax_rows).to_csv(tax_path, sep="\t", index=False)
    return table_path, meta_path, tax_path


def _verify_figure_artifacts(res: dict, *, expect_svg: bool = True, expect_png: bool = True) -> None:
    arts = res["artifacts"]
    manifest_text = json.dumps(res, ensure_ascii=False)
    assert_no_opinion(manifest_text, OPINION_WORDS)

    if expect_svg:
        assert "svg" in arts
        svg_p = Path(arts["svg"]["path"])
        assert svg_p.is_file()
        svg_bytes = svg_p.read_bytes()
        assert len(svg_bytes) == arts["svg"]["bytes"]
        assert len(arts["svg"]["sha256"]) == 64
        root = ET.fromstring(svg_bytes.decode("utf-8"))
        assert root.tag.endswith("svg")
        # Verify SVG text contains no opinion words
        all_svg_text = " ".join(t.strip() for t in root.itertext() if t and t.strip())
        assert_no_opinion(all_svg_text, OPINION_WORDS)

    if expect_png:
        assert "png" in arts
        png_p = Path(arts["png"]["path"])
        assert png_p.is_file()
        png_bytes = png_p.read_bytes()
        assert png_bytes.startswith(PNG_MAGIC)
        assert len(png_bytes) == arts["png"]["bytes"]
        assert len(arts["png"]["sha256"]) == 64
        with Image.open(io.BytesIO(png_bytes)) as im:
            assert im.width > 100 and im.height > 100


# ---------------------------------------------------------------------------
# 1. PCoA figure
# ---------------------------------------------------------------------------


def test_figure_pcoa_from_beta_and_dist_deterministic(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_pcoa")
    table_p, meta_p, _ = _synthetic_study(tmp_path)
    beta_res = diversity.run_beta(ws, table_path=table_p, metric="braycurtis", depth=0, seed=42)
    pcoa_tsv = Path(beta_res["pcoa_table"]["path"])
    dist_tsv = Path(beta_res["distance_matrix"]["path"])

    r1 = figures.run_figure_pcoa(
        ws,
        pcoa_path=pcoa_tsv,
        metadata_path=meta_p,
        group_col="diagnosis",
        shape_col="study",
        axes="1,2",
        ellipse_level=0.95,
        palette="okabe_ito",
        fmt="both",
        dpi=150,
        seed=42,
        prefix="pcoa_a",
    )
    r2 = figures.run_figure_pcoa(
        ws,
        pcoa_path=pcoa_tsv,
        metadata_path=meta_p,
        group_col="diagnosis",
        shape_col="study",
        axes="1,2",
        ellipse_level=0.95,
        palette="okabe_ito",
        fmt="both",
        dpi=150,
        seed=42,
        prefix="pcoa_b",
    )
    _verify_figure_artifacts(r1)
    assert r1["artifacts"]["svg"]["sha256"] == r2["artifacts"]["svg"]["sha256"]
    assert r1["artifacts"]["png"]["sha256"] == r2["artifacts"]["png"]["sha256"]
    assert r1["summary"]["samples_plotted"] == 12
    assert r1["summary"]["group_counts"] == {"Case": 6, "Control": 6}
    assert sorted(r1["summary"]["ellipses_drawn"]) == ["Case", "Control"]
    assert r1["summary"]["variance_explained_axes"][0] is not None

    # Check SVG text mentions PC1 %, group n=6, and 95% data ellipse
    svg_txt = Path(r1["artifacts"]["svg"]["path"]).read_text(encoding="utf-8")
    assert "PC1 (" in svg_txt
    assert "Control (n=6)" in svg_txt
    assert "95% data ellipse" in svg_txt

    # Also test directly from distance matrix without metadata
    r_dist = figures.run_figure_pcoa(
        ws,
        dist_path=dist_tsv,
        metric_label="Bray-Curtis",
        palette="viridis",
        fmt="svg",
        prefix="pcoa_dist",
    )
    _verify_figure_artifacts(r_dist, expect_svg=True, expect_png=False)
    assert r_dist["summary"]["samples_plotted"] == 12
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 2. Rarefaction figure
# ---------------------------------------------------------------------------


def test_figure_rarefaction_grouped_and_markers_deterministic(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_rare")
    table_p, meta_p, _ = _synthetic_study(tmp_path)
    rarefaction.run_rarefaction_curve(ws, table_path=table_p, steps=5, iterations=5, seed=42)

    r1 = figures.run_figure_rarefaction(
        ws,
        metric="observed",
        metadata_path=meta_p,
        group_col="diagnosis",
        ci_mode="ci95",
        depth_markers=[500, 1500],
        palette="okabe_ito",
        dpi=150,
        seed=42,
        prefix="rare_1",
    )
    r2 = figures.run_figure_rarefaction(
        ws,
        metric="observed",
        metadata_path=meta_p,
        group_col="diagnosis",
        ci_mode="ci95",
        depth_markers=[500, 1500],
        palette="okabe_ito",
        dpi=150,
        seed=42,
        prefix="rare_2",
    )
    _verify_figure_artifacts(r1)
    assert r1["artifacts"]["svg"]["sha256"] == r2["artifacts"]["svg"]["sha256"]
    assert r1["artifacts"]["png"]["sha256"] == r2["artifacts"]["png"]["sha256"]
    assert len(r1["summary"]["marker_retention"]) == 2
    assert r1["summary"]["samples_plotted"] == 12

    svg_txt = Path(r1["artifacts"]["svg"]["path"]).read_text(encoding="utf-8")
    assert "mean +/- 95% CI" in svg_txt
    assert "d=500" in svg_txt

    # Ungrouped Shannon with SD ribbon & coverage metric via CLI
    r_un = figures.run_figure_rarefaction(
        ws, metric="shannon", ci_mode="sd", palette="cividis", fmt="svg", prefix="rare_shan"
    )
    _verify_figure_artifacts(r_un, expect_svg=True, expect_png=False)
    assert "mean +/- SD" in Path(r_un["artifacts"]["svg"]["path"]).read_text(encoding="utf-8")
    assert (
        cli.main(
            [
                "-w", str(ws.root), "figure", "rarefaction",
                "--metric", "coverage", "--format", "svg", "--prefix", "rare_cov",
            ]
        )
        == 0
    )
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 3. Taxa-bar figure
# ---------------------------------------------------------------------------


def test_figure_taxa_bar_taxonomy_grouped_and_group_mean(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_bar")
    table_p, meta_p, tax_p = _synthetic_study(tmp_path)

    r1 = figures.run_figure_taxa_bar(
        ws,
        table_path=table_p,
        taxonomy_path=tax_p,
        rank="genus",
        metadata_path=meta_p,
        group_col="diagnosis",
        top_n=6,
        palette="okabe_ito",
        dpi=150,
        prefix="bar_1",
    )
    r2 = figures.run_figure_taxa_bar(
        ws,
        table_path=table_p,
        taxonomy_path=tax_p,
        rank="genus",
        metadata_path=meta_p,
        group_col="diagnosis",
        top_n=6,
        palette="okabe_ito",
        dpi=150,
        prefix="bar_2",
    )
    _verify_figure_artifacts(r1)
    assert r1["artifacts"]["svg"]["sha256"] == r2["artifacts"]["svg"]["sha256"]
    assert r1["artifacts"]["png"]["sha256"] == r2["artifacts"]["png"]["sha256"]
    assert r1["summary"]["bars_plotted"] == 12
    assert r1["summary"]["has_other"] is True
    assert len(r1["summary"]["top_taxa"]) == 6

    # Group mean mode
    r_gm = figures.run_figure_taxa_bar(
        ws,
        table_path=table_p,
        metadata_path=meta_p,
        group_col="diagnosis",
        group_mean=True,
        top_n=5,
        palette="tol_bright",
        fmt="svg",
        prefix="bar_mean",
    )
    _verify_figure_artifacts(r_gm, expect_svg=True, expect_png=False)
    assert r_gm["summary"]["bars_plotted"] == 2
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 4. Volcano + MA figure (ALDEx, MaAsLin, da-consensus)
# ---------------------------------------------------------------------------


def test_figure_volcano_from_aldex_maaslin_and_consensus(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_volc")
    table_p, meta_p, _ = _synthetic_study(tmp_path)

    aldex_res = aldex.run_aldex(
        ws, table_path=table_p, metadata_path=meta_p, group_col="diagnosis",
        mc_samples=16, seed=42, prefix="aldex_fig",
    )
    maas_res = maaslin.run_maaslin(
        ws, table_path=table_p, metadata_path=meta_p,
        fixed_effects=["diagnosis", "age"], prefix="maaslin_fig",
    )
    cons_res = da_consensus.run_da_consensus(
        ws,
        method_tables={
            "aldex": Path(aldex_res["results_table"]["path"]),
            "maaslin": Path(maas_res["results_table"]["path"]),
        },
        alpha=0.05,
        rows={"maaslin": [("metadata", "diagnosis")]},
    )
    assert cons_res["rows_selected"] == {"maaslin": ["metadata=diagnosis"]}

    # ALDEx -> automatic Volcano + MA (has rab_all)
    rv1 = figures.run_figure_volcano(
        ws, results_path=Path(aldex_res["results_table"]["path"]),
        alpha=0.05, effect_cutoff=0.5, label_top=6, dpi=150, prefix="volc_aldex_1",
    )
    rv2 = figures.run_figure_volcano(
        ws, results_path=Path(aldex_res["results_table"]["path"]),
        alpha=0.05, effect_cutoff=0.5, label_top=6, dpi=150, prefix="volc_aldex_2",
    )
    _verify_figure_artifacts(rv1)
    assert rv1["parameters"]["mode"] == "both"
    assert rv1["parameters"]["abundance_col"] == "rab_all"
    assert rv1["artifacts"]["svg"]["sha256"] == rv2["artifacts"]["svg"]["sha256"]
    assert rv1["artifacts"]["png"]["sha256"] == rv2["artifacts"]["png"]["sha256"]

    # MaAsLin with --term filter
    rv_m = figures.run_figure_volcano(
        ws, results_path=Path(maas_res["results_table"]["path"]),
        term="diagnosis", mode="volcano", fmt="svg", prefix="volc_maas",
    )
    _verify_figure_artifacts(rv_m, expect_svg=True, expect_png=False)
    assert rv_m["parameters"]["mode"] == "volcano"
    # One row per covariate and feature: without a choice the points would mix covariates.
    with pytest.raises(figures.FigureRefused, match=r"--term \(.*age.*diagnosis"):
        figures.run_figure_volcano(
            ws, results_path=Path(maas_res["results_table"]["path"]), mode="volcano", fmt="svg", prefix="volc_mix",
        )

    # da-consensus auto-detects effect_* and q_*
    rv_c = figures.run_figure_volcano(
        ws, results_path=Path(cons_res["consensus_table"]["path"]),
        mode="volcano", fmt="svg", prefix="volc_cons",
    )
    _verify_figure_artifacts(rv_c, expect_svg=True, expect_png=False)
    assert rv_c["summary"]["features_plotted"] >= 10
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 5. Heatmap figure
# ---------------------------------------------------------------------------


def test_figure_heatmap_clustered_with_metadata_strips(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_hm")
    table_p, meta_p, _ = _synthetic_study(tmp_path)

    r1 = figures.run_figure_heatmap(
        ws,
        table_path=table_p,
        metadata_path=meta_p,
        annot_cols=["diagnosis", "study"],
        top_n=12,
        scale="row",
        linkage_method="average",
        dpi=150,
        prefix="hm_1",
    )
    r2 = figures.run_figure_heatmap(
        ws,
        table_path=table_p,
        metadata_path=meta_p,
        annot_cols=["diagnosis", "study"],
        top_n=12,
        scale="row",
        linkage_method="average",
        dpi=150,
        prefix="hm_2",
    )
    _verify_figure_artifacts(r1)
    assert r1["artifacts"]["svg"]["sha256"] == r2["artifacts"]["svg"]["sha256"]
    assert r1["artifacts"]["png"]["sha256"] == r2["artifacts"]["png"]["sha256"]
    assert r1["summary"]["features_plotted"] == 12
    assert r1["summary"]["samples_plotted"] == 12

    # Explicit features without clustering
    r_nc = figures.run_figure_heatmap(
        ws,
        table_path=table_p,
        features=["ASV01", "ASV02", "ASV05", "ASV06"],
        scale="none",
        cluster_rows=False,
        cluster_cols=False,
        fmt="svg",
        prefix="hm_noclust",
    )
    _verify_figure_artifacts(r_nc, expect_svg=True, expect_png=False)
    assert r_nc["summary"]["features_plotted"] == 4
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 6. Network figure
# ---------------------------------------------------------------------------


def test_figure_network_spring_and_circular_deterministic(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_net")
    table_p, _, _ = _synthetic_study(tmp_path)
    cooccurrence.run_cooccurrence(
        ws, table_path=table_p, min_prevalence=0.2, min_abs_corr=0.35, max_fdr=0.5, seed=42
    )

    r1 = figures.run_figure_network(
        ws, layout="spring", max_nodes=30, label_top=8, dpi=150, seed=42, prefix="net_1"
    )
    r2 = figures.run_figure_network(
        ws, layout="spring", max_nodes=30, label_top=8, dpi=150, seed=42, prefix="net_2"
    )
    _verify_figure_artifacts(r1)
    assert r1["artifacts"]["svg"]["sha256"] == r2["artifacts"]["svg"]["sha256"]
    assert r1["artifacts"]["png"]["sha256"] == r2["artifacts"]["png"]["sha256"]
    assert r1["summary"]["nodes_plotted"] >= 2
    assert r1["summary"]["edges_plotted"] >= 1
    assert r1["summary"]["communities_count"] >= 1

    r_circ = figures.run_figure_network(
        ws, layout="circular", fmt="svg", seed=42, prefix="net_circ"
    )
    _verify_figure_artifacts(r_circ, expect_svg=True, expect_png=False)
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 7. Richness figure
# ---------------------------------------------------------------------------


def test_figure_richness_hill_and_accumulation_deterministic(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_rich")
    table_p, _, _ = _synthetic_study(tmp_path)
    rex = richness_extrap.run_richness_extrap(
        ws, table_path=table_p, steps=6, extrap_factor=2.0, permutations=49, seed=42
    )

    r1 = figures.run_figure_richness(
        ws,
        samples_table_path=Path(rex["artifacts"]["samples_table"]["path"]),
        dpi=150,
        seed=42,
        prefix="rich_1",
    )
    r2 = figures.run_figure_richness(
        ws,
        samples_table_path=Path(rex["artifacts"]["samples_table"]["path"]),
        dpi=150,
        seed=42,
        prefix="rich_2",
    )
    _verify_figure_artifacts(r1)
    assert r1["artifacts"]["svg"]["sha256"] == r2["artifacts"]["svg"]["sha256"]
    assert r1["artifacts"]["png"]["sha256"] == r2["artifacts"]["png"]["sha256"]
    assert r1["summary"]["hill_points"] > 0
    assert r1["summary"]["accumulation_samples"] == 12
    assert r1["summary"]["median_sample_chao1"] is not None
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 8. CLI, show, report gallery, UI page & MCP integration
# ---------------------------------------------------------------------------


def test_cli_report_ui_and_mcp_figure_integration(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ws = _ws(tmp_path, "ws_int")
    table_p, meta_p, tax_p = _synthetic_study(tmp_path)

    # Verify 100% CLI help coverage with all new figure subcommands
    assert fill_missing_help(cli.build_parser()) == []

    # Generate two figures via CLI
    assert (
        cli.main(
            [
                "-w", str(ws.root), "figure", "taxa-bar",
                "--table", str(table_p), "--taxonomy", str(tax_p), "--rank", "genus",
                "--metadata", str(meta_p), "--group-col", "diagnosis",
                "--top-n", "5", "--dpi", "120", "--prefix", "cli_bar",
            ]
        )
        == 0
    )
    out_bar = capsys.readouterr().out
    assert "figure taxa_bar" in out_bar
    assert_no_opinion(out_bar, OPINION_WORDS)

    beta_res = diversity.run_beta(ws, table_path=table_p, metric="aitchison", seed=42)
    assert (
        cli.main(
            [
                "-w", str(ws.root), "figure", "pcoa",
                "--pcoa", beta_res["pcoa_table"]["path"],
                "--metadata", str(meta_p), "--group-col", "diagnosis",
                "--format", "png", "--dpi", "120", "--prefix", "cli_pcoa",
            ]
        )
        == 0
    )
    capsys.readouterr()

    # `show figure` lists both figures; `show figure cli_bar` returns one
    assert cli.main(["-w", str(ws.root), "show", "figure"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["figures_count"] == 2

    assert cli.main(["-w", str(ws.root), "show", "figure", "cli_bar"]) == 0
    one = json.loads(capsys.readouterr().out)
    assert one["prefix"] == "figure_cli_bar"
    assert one["figure"]["figure_type"] == "taxa_bar"

    # Catalog classifies figures cleanly
    cat = queries.bioinfo_catalog(ws)
    assert cat["counts_by_kind"].get("figure") == 2

    # HTML report embeds both SVG (base64) and PNG (base64) figures
    rep = report.generate_report(ws)
    html_text = Path(rep["output"]["path"]).read_text(encoding="utf-8")
    assert "Publication figure:" in html_text
    assert "data:image/svg+xml;base64," in html_text
    assert "data:image/png;base64," in html_text
    assert_no_opinion(html_text, OPINION_WORDS)

    # UI /bioinfo page renders figure forms and embedded figure gallery cleanly
    jobs = ui.JobManager(ws)
    bio_html = ui.page_bioinfo(ws, "tok", jobs)
    assert "figure pcoa" in bio_html
    assert "data:image/svg+xml;base64," in bio_html

    # MCP figure_report works read-only and refuses path traversal
    pytest.importorskip("mcp")
    from mcp.server.mcpserver.exceptions import ToolError as McpToolError

    srv = build_server(ws)

    async def _go() -> None:
        all_figs = json.loads((await srv.call_tool("figure_report", {})).content[0].text)
        assert all_figs["figures_count"] == 2
        single = json.loads((await srv.call_tool("figure_report", {"prefix": "cli_bar"})).content[0].text)
        assert single["figure"]["figure_type"] == "taxa_bar"
        with pytest.raises(McpToolError):
            await srv.call_tool("figure_report", {"prefix": "../evil"})

    asyncio.run(_go())
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 9. Strict input validation & neutral refusals
# ---------------------------------------------------------------------------


def test_figure_refusals_strict_and_neutral(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ws = _ws(tmp_path, "ws_ref")
    table_p, meta_p, _ = _synthetic_study(tmp_path)

    latin1 = tmp_path / "latin1.tsv"
    latin1.write_bytes("feature_id\tSção\nF1\t10\n".encode("latin-1"))
    empty = tmp_path / "empty.tsv"
    empty.write_bytes(b"")

    # Non-UTF-8 and empty TSV refusals
    with pytest.raises(figures.FigureRefused, match="não está em UTF-8") as exc1:
        figures.run_figure_taxa_bar(ws, table_path=latin1)
    assert_no_opinion(str(exc1.value), OPINION_WORDS)

    with pytest.raises(figures.FigureRefused, match="arquivo vazio") as exc2:
        figures.run_figure_volcano(ws, results_path=empty)
    assert_no_opinion(str(exc2.value), OPINION_WORDS)

    # PCoA missing both inputs or invalid axes
    with pytest.raises(figures.FigureRefused, match="informe --dist"):
        figures.run_figure_pcoa(ws)
    with pytest.raises(figures.FigureRefused, match="distintos"):
        figures.run_figure_pcoa(ws, pcoa_path=table_p, axes="1,1")

    # NaN/inf dimensions via CLI
    rc = cli.main(
        ["-w", str(ws.root), "figure", "taxa-bar", "--table", str(table_p), "--width", "nan"]
    )
    err = capsys.readouterr().err
    assert rc == 2 and err.startswith("recusado:") and "finito" in err
    assert_no_opinion(err, OPINION_WORDS)

    # Invalid DPI / prefix traversal via CLI
    rc2 = cli.main(
        ["-w", str(ws.root), "figure", "taxa-bar", "--table", str(table_p), "--dpi", "10"]
    )
    err2 = capsys.readouterr().err
    assert rc2 == 2 and "dpi" in err2

    rc3 = cli.main(
        ["-w", str(ws.root), "figure", "taxa-bar", "--table", str(table_p), "--prefix", "../escape"]
    )
    err3 = capsys.readouterr().err
    assert rc3 == 2 and "prefix" in err3

    # Zero-sum sample refused in taxa-bar
    zero_tbl = tmp_path / "zero.tsv"
    zero_tbl.write_text("feature_id\tS1\tS2\nF1\t10\t0\nF2\t5\t0\n", encoding="utf-8")
    with pytest.raises(figures.FigureRefused, match="soma zero"):
        figures.run_figure_taxa_bar(ws, table_path=zero_tbl)

    # Missing rarefaction/network/richness default artifacts refused cleanly
    with pytest.raises(figures.FigureRefused):
        figures.run_figure_rarefaction(ws)
    with pytest.raises(figures.FigureRefused):
        figures.run_figure_network(ws)
    with pytest.raises(figures.FigureRefused):
        figures.run_figure_richness(ws)

    # Missing metadata column refused
    with pytest.raises(figures.FigureRefused, match="ausente nos metadados"):
        figures.run_figure_heatmap(
            ws, table_path=table_p, metadata_path=meta_p, annot_cols=["nonexistent_col"]
        )

    assert ws.ledger.verify().ok


@pytest.mark.parametrize("palette", ["okabe_ito", "tol_bright", "viridis"])
def test_no_color_is_used_twice(palette: str) -> None:
    colors = figures._palette_colors(palette, 30)
    assert len(set(colors)) == 30
    # "Other" in the bar plot
    assert "#cbd5e0" not in colors


def test_equal_or_empty_last_names_show_the_rank_above() -> None:
    names = ["d__B;f__A;g__uncultured", "d__B;f__C;g__uncultured", "d__B;f__D;g__", "d__B;f__E;__", "d__B;f__F;g__Ok"]
    assert figures._short_labels(names) == [
        "f__A; g__uncultured",
        "f__C; g__uncultured",
        "f__D; g__",
        "f__E; __",
        "g__Ok",
    ]
    long = ["x" * 40 + "1", "x" * 40 + "2"]
    assert figures._short_labels(long) == long


def test_two_linked_nodes_are_one_community() -> None:
    edges = [(0, 1, 0.9), (2, 3, -0.8), (3, 4, 0.7), (2, 4, 0.7)]
    assert figures._detect_communities(list("abcde"), edges) == [1, 1, 0, 0, 0]


def test_heatmap_of_a_transformed_table_keeps_the_names_visible(tmp_path: Path) -> None:
    ws = Workspace.create(tmp_path / "ws", name="fig")
    path = tmp_path / "clr.tsv"
    path.write_text("id\tS1\tS2\tS3\nF1\t-1.5\t0.5\t1\nF2\t1\t-0.5\t-2\nF3\t0.5\t0\t1\n", encoding="utf-8")
    seen = {}
    save = figures._save_and_record

    def keep(ws, *, fig, **kw):
        seen["fig"] = fig
        return save(ws, fig=fig, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(figures, "_save_and_record", keep)
        res = figures.run_figure_heatmap(
            ws, table_path=path, already_transformed=True, features=["F1", "F2", "F9"], fmt="png", dpi=80
        )
    assert res["summary"]["features_not_found"] == ["F9"]
    fig = seen["fig"]
    renderer = fig.canvas.get_renderer()
    heat = next(ax for ax in fig.axes if ax.images)
    bar = fig.axes[-1]
    widest = max(t.get_window_extent(renderer).x1 for t in heat.get_yticklabels())
    assert widest < bar.get_window_extent(renderer).x0


def test_rarefaction_mean_shows_where_samples_are_missing(tmp_path: Path) -> None:
    rows = pd.DataFrame(
        {"sample": ["a", "a", "b"], "depth": [10, 20, 10], "observed_mean": [5.0, 6.0, 9.0]}
    )
    depths, mean, half, whole = figures._mean_curve(rows, "observed_mean", "ci95", 2)
    assert depths.tolist() == [10, 20] and mean.tolist() == [7.0, 6.0]
    assert whole.tolist() == [True, False] and half[0] > 0 and np.isnan(half[1])
    ws = Workspace.create(tmp_path / "ws", name="fig")
    rows.to_csv(tmp_path / "r.tsv", sep="\t", index=False)
    res = figures.run_figure_rarefaction(ws, rarefaction_path=tmp_path / "r.tsv", fmt="svg")
    assert res["summary"]["samples_per_depth"] == {"10": 2, "20": 1}
    svg = Path(res["artifacts"]["svg"]["path"]).read_text(encoding="utf-8")
    assert "samples that reach the depth" in svg
    assert "'DejaVu Sans', sans-serif" in svg


def test_figure_does_not_mix_tables_of_two_analyses(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    ws.metrics_dir.mkdir(parents=True, exist_ok=True)
    (ws.metrics_dir / "cooccurrence_nodes.tsv").write_text("feature_id\tabove_hub_quantile\nA\tTrue\n", encoding="utf-8")
    edges = tmp_path / "other_edges.tsv"
    edges.write_text("source\ttarget\tcorrelation\nA\tB\t0.8\nB\tC\t0.7\n", encoding="utf-8")
    assert "nodes_table" not in figures.run_figure_network(ws, edges_path=edges, fmt="png", dpi=72)["sources"]
    (tmp_path / "other_nodes.tsv").write_text("feature_id\tabove_hub_quantile\nB\tTrue\n", encoding="utf-8")
    res = figures.run_figure_network(ws, edges_path=edges, fmt="png", dpi=72, max_nodes=2)
    assert res["sources"]["nodes_table"]["path"].endswith("other_nodes.tsv")
    assert (res["summary"]["nodes_plotted"], res["summary"]["nodes_total"]) == (2, 3)
    assert (res["summary"]["edges_plotted"], res["summary"]["edges_total"]) == (1, 2)

    table, _, _ = _synthetic_study(tmp_path)
    richness_extrap.run_richness_extrap(ws, table_path=table, permutations=19)
    richness_extrap.run_richness_extrap(ws, table_path=table, permutations=19, prefix="mine")
    mine = ws.metrics_dir / "mine_hill_curve.tsv"
    both = figures.run_figure_richness(ws, hill_curve_path=mine, fmt="png", dpi=72)
    assert both["sources"]["accumulation_table"]["path"].endswith("/mine_accumulation.tsv")
    alone = tmp_path / "hill.tsv"
    alone.write_bytes(mine.read_bytes())
    assert "accumulation_table" not in figures.run_figure_richness(ws, hill_curve_path=alone, fmt="png", dpi=72)["sources"]


def test_figure_lists_the_samples_without_metadata(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ws = _ws(tmp_path)
    table, meta, _ = _synthetic_study(tmp_path)
    lines = meta.read_text(encoding="utf-8").splitlines()
    meta.write_text("\n".join(line for line in lines if not line.startswith("S03")) + "\n", encoding="utf-8")
    common = {"table_path": table, "metadata_path": meta, "fmt": "png", "dpi": 72}
    bar = figures.run_figure_taxa_bar(ws, group_col="diagnosis", **common)
    heat = figures.run_figure_heatmap(ws, annot_cols=["diagnosis"], **common)
    assert bar["summary"]["samples_without_metadata"] == heat["summary"]["samples_without_metadata"] == ["S03"]
    capsys.readouterr()
    args = ["-w", str(ws.root), "figure", "taxa-bar", "--table", str(table), "--metadata", str(meta)]
    assert cli.main([*args, "--group-col", "diagnosis", "--format", "png", "--dpi", "72"]) == 0
    assert "sem linha nos metadados: 1 (S03)" in capsys.readouterr().out
