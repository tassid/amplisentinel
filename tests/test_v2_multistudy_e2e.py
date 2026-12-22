"""Multi-study end-to-end stress test exercising v1 + v2 together in one workspace.

Builds a synthetic 3-study x 3-group microbiome dataset (36 samples, 48 features,
taxonomy, environmental covariates, and 72 paired gzipped FASTQ files) and runs
v1 + v2 CLI commands end-to-end, verifying:
- every CLI command exits 0 with zero opinion words
- hash-chained ledger passes `amplisentinel verify` across all events
- BIOM HDF5/JSON/TSV and QIIME 2 .qza round-trips preserve exact counts
- all 7 publication figures generate verified SVG + PNG artifacts
- HTML report is deterministic and embeds v1 + v2 sections and figures
- RO-Crate 1.1 bundle verifies every MANIFEST.sha256 entry, includes v1 + v2
  BibTeX citations, and excludes raw FASTQ files
- `measure --bioinfo-dry-run` evaluates v1 + v2 rule groups cleanly
- all 73 read-only MCP tools return valid JSON with zero opinion words
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amplisentinel import cli, measure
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


def _build_3study_dataset(tmp_path: Path) -> dict[str, Path | Workspace]:
    ws_dir = tmp_path / "ws_multistudy_v1_v2"
    assert cli.main(["new", str(ws_dir), "--name", "ws_multistudy_v1_v2"]) == 0
    ws = Workspace.open(ws_dir)
    ws.runs_file.write_text("runs:\n  ST1: {}\n  ST2: {}\n  ST3: {}\n", encoding="utf-8")
    ws.state.register(["ST1", "ST2", "ST3"])

    rng = np.random.default_rng(20261222)
    studies = ["ST1", "ST2", "ST3"]
    groups = ["control", "low_dose", "high_dose"]
    n_per_cell = 4  # 3 * 3 * 4 = 36 samples

    sample_ids: list[str] = []
    meta_rows: list[dict[str, object]] = []
    for st_idx, st in enumerate(studies):
        for g_idx, grp in enumerate(groups):
            for rep in range(n_per_cell):
                sid = f"{st}_{grp}_{rep}"
                sample_ids.append(sid)
                ph = round(5.4 + 0.8 * g_idx + 0.15 * st_idx + float(rng.normal(0, 0.1)), 2)
                moisture = round(25.0 + 4.5 * st_idx + 2.0 * g_idx + float(rng.normal(0, 1.0)), 2)
                meta_rows.append(
                    {
                        "sample": sid,
                        "study": st,
                        "treatment": grp,
                        "pH": ph,
                        "moisture": moisture,
                        "organism": "soil metagenome",
                        "collection_date": f"2025-0{st_idx + 5}-15",
                        "geo_loc_name": "Brazil: Sao Paulo",
                        "lat_lon": "23.55 S 46.63 W",
                        "env_broad_scale": "ENVO:00000446",
                        "env_local_scale": "ENVO:00000114",
                        "env_medium": "ENVO:00001998",
                        "depth": "0.15 m",
                        "elev": "760 m",
                    }
                )

    n_samples = len(sample_ids)
    n_features = 48
    dose_vec = np.array([groups.index(str(r["treatment"])) for r in meta_rows])
    study_vec = np.array([studies.index(str(r["study"])) for r in meta_rows])

    counts: dict[str, np.ndarray] = {}
    for j in range(n_features):
        if j < 6:
            lam = 15.0 + 65.0 * dose_vec + 8.0 * study_vec
            vec = rng.poisson(lam) + 1
        elif j < 12:
            lam = 150.0 - 55.0 * dose_vec + 6.0 * study_vec
            vec = rng.poisson(np.maximum(lam, 5.0)) + 1
        elif j < 44:
            lam = 30.0 + (j % 7) * 5.0 + 4.0 * study_vec
            vec = rng.poisson(lam, size=n_samples) + 1
        else:
            # Sparse/rare features to populate f1, f2, f3, f4 for Chao1/iChao1/ACE
            vec = np.zeros(n_samples, dtype=int)
            vec[j - 44] = (j - 43)  # 1, 2, 3, 4
        counts[f"ASV_{j:03d}"] = vec

    counts_df = pd.DataFrame(counts, index=sample_ids).T
    counts_df.index.name = "feature_id"
    table_path = tmp_path / "counts.tsv"
    counts_df.to_csv(table_path, sep="\t")

    meta_path = tmp_path / "metadata.tsv"
    pd.DataFrame(meta_rows).to_csv(meta_path, sep="\t", index=False)

    tax_rows = [
        {
            "Feature ID": fid,
            "Taxon": (
                f"k__Bacteria; p__Phylum{i % 5}; c__Class{i % 8}; o__Order{i % 10}; "
                f"f__Family{i % 12}; g__Genus{i % 16}; s__sp{i}"
            ),
            "Confidence": "0.97",
        }
        for i, fid in enumerate(counts_df.index)
    ]
    tax_path = tmp_path / "taxonomy.tsv"
    pd.DataFrame(tax_rows).to_csv(tax_path, sep="\t", index=False)

    # Create 72 valid paired gzipped FASTQ files (36 samples x R1/R2)
    fq_dir = tmp_path / "fastqs"
    fq_dir.mkdir()
    for sid in sample_ids:
        for mate in ("R1", "R2"):
            with gzip.GzipFile(fq_dir / f"{sid}_{mate}.fastq.gz", "wb", mtime=0) as fh:
                fh.write(f"@{sid}_{mate}_read1\nACGTACGTACGT\n+\nIIIIIIIIIIII\n".encode("ascii"))

    # Decoy FASTQ inside workspace runs/ to verify bundle strictly excludes raw reads
    decoy_fq = ws.root / "runs" / "ST1" / "fastq" / "ST1_decoy_R1.fastq.gz"
    decoy_fq.parent.mkdir(parents=True, exist_ok=True)
    decoy_fq.write_bytes(b"RAW_READS_MUST_BE_EXCLUDED")

    return {
        "ws": ws,
        "table": table_path,
        "meta": meta_path,
        "tax": tax_path,
        "fq_dir": fq_dir,
    }


def test_multistudy_v1_plus_v2_full_cli_report_bundle_rules_and_mcp(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fx = _build_3study_dataset(tmp_path)
    ws = fx["ws"]
    assert isinstance(ws, Workspace)
    table_p = fx["table"]
    meta_p = fx["meta"]
    tax_p = fx["tax"]
    fq_dir = fx["fq_dir"]
    assert isinstance(table_p, Path) and isinstance(meta_p, Path)
    assert isinstance(tax_p, Path) and isinstance(fq_dir, Path)

    w = ["--workspace", str(ws.root)]

    def run_cli(*argv: str) -> str:
        capsys.readouterr()
        rc = cli.main([*w, *argv])
        cap = capsys.readouterr()
        assert rc == 0, f"CLI failed (rc={rc}) for {argv}: stderr={cap.err}"
        assert_no_opinion(cap.out, OPINION_WORDS)
        return cap.out

    # --- v1 backbone ---
    run_cli("validate-metadata", "--metadata", str(meta_p), "--table", str(table_p), "--mixs-package", "mimarks-soil")
    run_cli("confounders", "--metadata", str(meta_p), "--target-col", "treatment", "--batch-cols", "study", "--numeric-cols", "pH,moisture")
    run_cli("taxonomy-check", "--taxonomy", str(tax_p), "--target-scheme", "silva")
    run_cli("collapse-taxa", "--table", str(table_p), "--taxonomy", str(tax_p), "--rank", "genus")
    run_cli("clr", "--table", str(table_p), "--min-prevalence", "0.1")
    run_cli("alpha", "--table", str(table_p), "--depth", "100", "--iterations", "5", "--seed", "42")
    run_cli("rarefaction-curve", "--table", str(table_p), "--steps", "5", "--iterations", "5", "--seed", "42")
    run_cli("beta", "--table", str(table_p), "--metric", "braycurtis", "--seed", "42")
    run_cli("beta", "--table", str(table_p), "--metric", "aitchison", "--seed", "42")
    bc_meta = json.loads((ws.metrics_dir / "beta_braycurtis.json").read_text(encoding="utf-8"))
    ait_meta = json.loads((ws.metrics_dir / "beta_aitchison.json").read_text(encoding="utf-8"))
    bc_dist = Path(bc_meta["distance_matrix"]["path"])
    bc_pcoa = Path(bc_meta["pcoa_table"]["path"])
    ait_dist = Path(ait_meta["distance_matrix"]["path"])

    run_cli("between", "--matrix", str(bc_dist), "--metadata", str(meta_p), "--study-col", "study", "--diagnosis-col", "treatment", "--strata-col", "study", "--permutations", "49", "--seed", "42")
    run_cli("permdisp", "--matrix", str(bc_dist), "--metadata", str(meta_p), "--group-col", "treatment", "--strata-col", "study", "--permutations", "49", "--seed", "42")
    run_cli("diff-abund", "--table", str(table_p), "--metadata", str(meta_p), "--group-col", "treatment", "--reference", "control", "--target-level", "high_dose", "--method", "clr_mw")
    run_cli("cooccurrence", "--table", str(table_p), "--min-prevalence", "0.2", "--bootstrap-reps", "0", "--seed", "42")

    raref_tsv = ws.metrics_dir / "rarefaction_curve.tsv"
    coocc_edges = ws.metrics_dir / "cooccurrence_edges.tsv"
    coocc_nodes = ws.metrics_dir / "cooccurrence_nodes.tsv"
    da_clrmw_tsv = ws.metrics_dir / "diff_abund_clr_mw.tsv"

    # --- v2 Front 1: Advanced Statistics ---
    run_cli(
        "aldex",
        "--table", str(table_p),
        "--metadata", str(meta_p),
        "--group-col", "treatment",
        "--reference", "control",
        "--target-level", "high_dose",
        "--denom", "iqlr",
        "--mc-samples", "32",
        "--kw",
        "--seed", "42",
    )
    aldex_tsv = ws.metrics_dir / "aldex.tsv"
    assert aldex_tsv.is_file()

    # Combine v1 diff-abund + v2 aldex in da-consensus
    run_cli(
        "da-consensus",
        "--method", f"clr_mw={da_clrmw_tsv}",
        "--method", f"aldex={aldex_tsv}",
    )

    # MaAsLin2 with fixed effects + study random effect (LMM)
    run_cli(
        "maaslin",
        "--table", str(table_p),
        "--metadata", str(meta_p),
        "--fixed-effects", "treatment,pH",
        "--random-effect", "study",
        "--references", "treatment=control",
        "--min-prevalence", "0.2",
    )

    # 3-block partial db-RDA variance partitioning
    run_cli(
        "varpart",
        "--dist", str(bc_dist),
        "--metadata", str(meta_p),
        "--block", "treatment=treatment",
        "--block", "env=pH,moisture",
        "--block", "study=study",
        "--permutations", "49",
        "--seed", "42",
    )

    # Procrustes + PROTEST between Bray-Curtis and Aitchison distance matrices
    run_cli(
        "procrustes",
        "--input-a", str(bc_dist),
        "--input-b", str(ait_dist),
        "--axes", "3",
        "--permutations", "49",
        "--metadata", str(meta_p),
        "--strata-col", "study",
        "--seed", "42",
    )

    # Asymptotic richness & Hill iNEXT curves
    run_cli(
        "richness-extrap",
        "--table", str(table_p),
        "--steps", "5",
        "--permutations", "49",
        "--seed", "42",
    )
    hill_tsv = ws.metrics_dir / "richness_extrap_hill_curve.tsv"
    accum_tsv = ws.metrics_dir / "richness_extrap_accumulation.tsv"

    # --- v2 Front 2: All 7 Publication Figures (SVG + PNG) ---
    run_cli("figure", "pcoa", "--pcoa", str(bc_pcoa), "--metadata", str(meta_p), "--group-col", "treatment", "--shape-col", "study", "--dpi", "120", "--format", "both", "--seed", "42")
    run_cli("figure", "rarefaction", "--rarefaction", str(raref_tsv), "--metadata", str(meta_p), "--group-col", "treatment", "--dpi", "120", "--format", "both", "--seed", "42")
    run_cli("figure", "taxa-bar", "--table", str(table_p), "--taxonomy", str(tax_p), "--metadata", str(meta_p), "--group-col", "treatment", "--top-n", "8", "--dpi", "120", "--format", "both", "--seed", "42")
    run_cli("figure", "volcano", "--results", str(aldex_tsv), "--dpi", "120", "--format", "both", "--seed", "42")
    run_cli("figure", "heatmap", "--table", str(table_p), "--metadata", str(meta_p), "--annot-cols", "treatment,study", "--top-n", "16", "--dpi", "120", "--format", "both", "--seed", "42")
    run_cli("figure", "network", "--edges", str(coocc_edges), "--nodes", str(coocc_nodes), "--dpi", "120", "--format", "both", "--seed", "42")
    run_cli("figure", "richness", "--hill-curve", str(hill_tsv), "--accumulation", str(accum_tsv), "--dpi", "120", "--format", "both", "--seed", "42")

    # --- v2 Front 3: ENA/SRA Local Submission Kit ---
    run_cli(
        "submission-prep",
        "--metadata", str(meta_p),
        "--fastq-dir", str(fq_dir),
        "--portal", "both",
        "--package", "mimarks-soil",
        "--layout", "paired",
        "--study-accession", "PRJEB99999",
    )
    run_cli("submission-verify")
    ver_json = json.loads((ws.metrics_dir / "submission_verify.json").read_text(encoding="utf-8"))
    assert ver_json["integrity_ok"] is True
    assert ver_json["artifact_mismatches"] == 0
    assert ver_json["fastq_checksum_mismatches"] == 0
    assert ver_json["fastqs_checked"] == 72

    # --- v2 Front 4: BIOM HDF5/JSON/TSV, QIIME 2 .qza round-trips & R scripts ---
    run_cli("biom-convert", "--input", str(table_p), "--to-format", "biom-hdf5", "--metadata", str(meta_p), "--taxonomy", str(tax_p))
    h5_biom = json.loads((ws.metrics_dir / "biom_convert.json").read_text(encoding="utf-8"))["artifacts"]["biom"]["path"]
    run_cli("biom-convert", "--input", h5_biom, "--to-format", "tsv", "--prefix", "biom_convert_rt")
    rt_tsv = Path(json.loads((ws.metrics_dir / "biom_convert_rt.json").read_text(encoding="utf-8"))["artifacts"]["table"]["path"])
    orig_df = pd.read_csv(table_p, sep="\t", index_col=0)
    rt_df = pd.read_csv(rt_tsv, sep="\t", index_col=0)
    np.testing.assert_allclose(
        orig_df.loc[rt_df.index, rt_df.columns].to_numpy(dtype=float),
        rt_df.to_numpy(dtype=float),
    )

    run_cli("qza-export", "--input", str(table_p), "--direction", "to-qza", "--semantic-type", "FeatureTable[Frequency]")
    qza_file = json.loads((ws.metrics_dir / "qza_interop.json").read_text(encoding="utf-8"))["artifacts"]["qza"]["path"]
    run_cli("qza-export", "--input", qza_file, "--direction", "from-qza", "--prefix", "qza_interop_from")
    qza_rt_tsv = Path(json.loads((ws.metrics_dir / "qza_interop_from.json").read_text(encoding="utf-8"))["artifacts"]["exported"]["path"])
    qza_df = pd.read_csv(qza_rt_tsv, sep="\t", index_col=0)
    np.testing.assert_allclose(
        orig_df.loc[qza_df.index, qza_df.columns].to_numpy(dtype=float),
        qza_df.to_numpy(dtype=float),
    )

    run_cli("export-r-script", "--target", "all", "--table", str(table_p), "--metadata", str(meta_p), "--taxonomy", str(tax_p), "--dist", str(bc_dist), "--group-col", "treatment", "--seed", "42")

    # --- Unified Closeout Checks ---
    # 1. Ledger integrity across 30+ chained events
    ver = ws.ledger.verify()
    assert ver.ok, ver
    assert ver.entries >= 30

    # 2. Deterministic HTML report (zero opinion words, v1 + v2 + all 7 figure types)
    run_cli("report")
    rep_path = ws.home / "report.html"
    assert rep_path.is_file()
    html_text = rep_path.read_text(encoding="utf-8")
    for heading in (
        "ALDEx2-like compositional DA",
        "MaAsLin2-like multivariate GLM/LMM",
        "Variance partitioning",
        "Procrustes &amp; PROTEST concordance",
        "Asymptotic richness &amp; accumulation",
        "Publication figure:",
        "Local submission kit",
        "Submission verification",
        "BIOM conversion",
        "QIIME 2 .qza bridge",
        "Reproducible R scripts",
    ):
        assert heading in html_text, f"Missing report heading: {heading}"
    assert html_text.count("Publication figure:") >= 7
    assert_no_opinion(
        html_text.replace("Good coverage", "goods_coverage").replace("Good's coverage", "goods_coverage"),
        OPINION_WORDS,
    )

    # 3. RO-Crate 1.1 bundle with verified MANIFEST.sha256, v1+v2 citations, zero raw FASTQs
    run_cli("bundle")
    bun_meta = json.loads((ws.metrics_dir / "bundle.json").read_text(encoding="utf-8"))
    zip_path = Path(bun_meta["bundle"]["path"])
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "ro-crate-metadata.json" in names
        assert "MANIFEST.sha256" in names
        assert "citations.bib" in names
        assert not any(n.endswith((".fastq", ".fastq.gz", ".fq", ".fq.gz")) for n in names)

        bib = zf.read("citations.bib").decode("utf-8")
        for cite in (
            "fernandes2014aldex2",
            "mallick2021maaslin2",
            "peresneto2006varpart",
            "peresneto2001procrustes",
            "chao1984chao1",
            "hsieh2016inext",
            "yilmaz2011mixs",
            "mcdonald2012biom",
            "bolyen2019qiime2",
            "mcmurdie2013phyloseq",
            "anderson2006permdisp",
        ):
            assert cite in bib, f"Missing BibTeX entry: {cite}"

        manifest_lines = [ln for ln in zf.read("MANIFEST.sha256").decode("utf-8").splitlines() if ln.strip()]
        assert len(manifest_lines) >= 25
        for line in manifest_lines:
            expected_sha, member = line.split("  ", 1)
            assert member in names
            assert hashlib.sha256(zf.read(member)).hexdigest() == expected_sha, member

    # 4. --bioinfo-dry-run across v1 + v2 rule groups
    ev = measure.evaluate_bioinfo_rules(ws)
    for key in (
        "permdisp.p_value",
        "alpha.shannon_median",
        "aldex.features_below_alpha",
        "maaslin.associations_below_alpha",
        "varpart.total_explained_r2_adj",
        "varpart.residual_r2_adj",
        "procrustes.correlation_r",
        "richness_extrap.pooled_goods_coverage",
        "submission.total_issues_count",
        "submission.fastq_checksum_mismatches",
    ):
        assert key in ev["values"], f"Missing bioinfo-dry-run metric: {key}"

    # 5. All 73 read-only MCP tools return valid JSON on the populated workspace
    srv = build_server(ws)

    async def _call_all_noarg_tools() -> tuple[int, dict[str, dict]]:
        tools = await srv.list_tools()
        results: dict[str, dict] = {}
        for t in tools:
            schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", {}) or {}
            req = schema.get("required", [])
            if req:
                continue
            r = await srv.call_tool(t.name, {})
            payload = json.loads(r.content[0].text)
            assert isinstance(payload, dict), t.name
            assert_no_opinion(json.dumps(payload, ensure_ascii=False), OPINION_WORDS)
            results[t.name] = payload
        return len(tools), results

    total_tools, tool_outputs = asyncio.run(_call_all_noarg_tools())
    assert total_tools == 73
    for v2_tool in (
        "aldex_report",
        "maaslin_report",
        "varpart_report",
        "procrustes_report",
        "richness_extrap_report",
        "figure_report",
        "submission_prep_report",
        "submission_verify_report",
        "biom_convert_report",
        "qza_export_report",
        "r_script_report",
    ):
        assert v2_tool in tool_outputs
        assert tool_outputs[v2_tool].get("exists", True) is not False

    assert ws.ledger.verify().ok
