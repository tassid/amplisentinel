"""End-to-end synthetic multi-study bioinformatics workflow test.

Exercises a complete 2-study x 3-group microbiome workspace across:
validate-metadata -> confounders -> taxonomy-check -> clr -> alpha ->
alpha-lmm -> rarefaction-curve -> beta (braycurtis + aitchison) ->
between (stratified) -> permdisp (stratified) -> db-rda (partial) ->
mantel (+ Procrustes) -> diff-abund (multigroup ancombc + clr_mw) ->
da-consensus -> indval (stratified) -> cooccurrence -> cooccurrence-compare ->
bio-export (biom, phyloseq, anndata) -> doctor --record ->
measure --bioinfo-dry-run -> report -> bundle (RO-Crate 1.1) -> verify + MCP.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amplisentinel.cli import main
from amplisentinel.workspace import Workspace


def _build_multistudy_fixture(tmp_path: Path):
    ws = Workspace.create(tmp_path / "soil_e2e", name="soil_e2e", title="Synthetic Multi-Study Soil E2E")
    ws.runs_file.write_text("runs:\n  P1: {}\n  P2: {}\n", encoding="utf-8")
    ws.state.register(["P1", "P2"])
    ws.ledger.append("init", {"workspace": ws.name})

    rng = np.random.default_rng(20261219)
    studies = ["S1", "S2"]
    groups = ["control", "low_dose", "high_dose"]
    n_per_cell = 4  # 2 studies x 3 groups x 4 = 24 samples

    sample_ids: list[str] = []
    meta_rows: list[dict] = []
    ph_vals: list[float] = []
    for st in studies:
        for gi, grp in enumerate(groups):
            for rep in range(n_per_cell):
                sid = f"{st}_{grp}_{rep}"
                sample_ids.append(sid)
                ph = round(5.5 + 0.9 * gi + (0.2 if st == "S2" else 0.0) + float(rng.normal(0, 0.12)), 2)
                ph_vals.append(ph)
                meta_rows.append(
                    {
                        "sample": sid,
                        "study": st,
                        "treatment": grp,
                        "pH": ph,
                        "collection_date": "2025-06-15",
                        "geo_loc_name": "Brazil:Sao Paulo",
                        "lat_lon": "-23.55 -46.63",
                        "env_broad_scale": "ENVO:00000446",
                        "env_local_scale": "ENVO:00001998",
                        "env_medium": "ENVO:00001998",
                    }
                )

    n = len(sample_ids)
    counts: dict[str, np.ndarray] = {}
    # Signal features
    dose_idx = np.array([groups.index(r["treatment"]) for r in meta_rows])
    study_idx = np.array([0 if r["study"] == "S1" else 1 for r in meta_rows])
    counts["ASV_inc_1"] = rng.poisson(15 + 75 * dose_idx + 10 * study_idx) + 1
    counts["ASV_inc_2"] = rng.poisson(20 + 60 * dose_idx) + 1
    counts["ASV_dec_1"] = rng.poisson(160 - 70 * dose_idx) + 1
    counts["ASV_umb_1"] = rng.poisson(np.where(dose_idx == 1, 140, 15)) + 1
    for j in range(10):
        counts[f"ASV_bg_{j}"] = rng.poisson(35 + j * 4 + 5 * study_idx, n) + 1

    counts_df = pd.DataFrame(counts, index=sample_ids).T
    counts_df.index.name = "feature_id"
    table_path = tmp_path / "counts.tsv"
    counts_df.to_csv(table_path, sep="\t")

    meta_path = tmp_path / "metadata.tsv"
    pd.DataFrame(meta_rows).to_csv(meta_path, sep="\t", index=False)

    tax_rows = [
        {"Feature ID": fid, "Taxon": f"k__Bacteria; p__Proteobacteria; c__Alphaproteobacteria; o__Rhizobiales; f__Rhizobiaceae; g__Genus{i}; s__sp{i}", "Confidence": "0.98"}
        for i, fid in enumerate(counts_df.index)
    ]
    tax_path = tmp_path / "taxonomy.tsv"
    pd.DataFrame(tax_rows).to_csv(tax_path, sep="\t", index=False)

    qza_uuid = "e2e00000-1111-2222-3333-444455556666"
    qza_path = tmp_path / "table.qza"
    with zipfile.ZipFile(qza_path, "w") as zf:
        zf.writestr(f"{qza_uuid}/metadata.yaml", f"uuid: {qza_uuid}\ntype: FeatureTable[Frequency]\n")
        zf.writestr(f"{qza_uuid}/data/placeholder.txt", "ok")

    # Add one raw FASTQ file inside runs/P1/fastq to verify bundle excludes it
    fq_dir = ws.root / "runs" / "P1" / "fastq"
    fq_dir.mkdir(parents=True, exist_ok=True)
    (fq_dir / "S1_1.fastq.gz").write_bytes(b"RAW_READS_MUST_NOT_BE_BUNDLED")

    return ws, table_path, meta_path, tax_path, qza_path, qza_uuid


def test_full_multistudy_bioinformatics_pipeline_end_to_end(tmp_path, capsys):
    ws, table_path, meta_path, tax_path, qza_path, qza_uuid = _build_multistudy_fixture(tmp_path)
    w = ["--workspace", str(ws.root)]

    def run_cli(*argv: str) -> str:
        rc = main([*w, *argv])
        captured = capsys.readouterr()
        assert rc == 0, f"CLI failed ({rc}) for {argv}: {captured.err}"
        return captured.out

    # 1. Metadata validation, confounders & taxonomy check
    run_cli("validate-metadata", "--metadata", str(meta_path), "--table", str(table_path), "--mixs-package", "mimarks-soil")
    run_cli("confounders", "--metadata", str(meta_path), "--target-col", "treatment", "--batch-cols", "study", "--numeric-cols", "pH")
    run_cli("taxonomy-check", "--taxonomy", str(tax_path), "--target-scheme", "silva")

    # 2. Compositional CLR, alpha, alpha-lmm & rarefaction curve
    run_cli("clr", "--table", str(table_path), "--min-prevalence", "0.1", "--zero-method", "multi_replace")
    run_cli("alpha", "--table", str(table_path), "--depth", "300", "--iterations", "5", "--seed", "42")
    alpha_samples = ws.metrics_dir / "alpha_samples.tsv"
    run_cli(
        "alpha-lmm",
        "--alpha-table",
        str(alpha_samples),
        "--metadata",
        str(meta_path),
        "--group-col",
        "study",
        "--predictors",
        "treatment,pH",
    )
    run_cli("rarefaction-curve", "--table", str(table_path), "--depths", "100,200,300", "--iterations", "4", "--seed", "42")

    # 3. Beta diversity (Bray-Curtis & Aitchison), stratified PERMANOVA, PERMDISP, partial db-RDA & Mantel
    run_cli("beta", "--table", str(table_path), "--metric", "braycurtis", "--depth", "300", "--iterations", "4", "--seed", "42")
    run_cli("beta", "--table", str(table_path), "--metric", "aitchison", "--seed", "42")
    bc_dist = Path(json.loads((ws.metrics_dir / "beta_braycurtis.json").read_text(encoding="utf-8"))["distance_matrix"]["path"])
    ait_dist = Path(json.loads((ws.metrics_dir / "beta_aitchison.json").read_text(encoding="utf-8"))["distance_matrix"]["path"])

    run_cli("between", "--matrix", str(bc_dist), "--metadata", str(meta_path), "--study-col", "study", "--diagnosis-col", "treatment", "--strata-col", "study", "--permutations", "49", "--seed", "42")
    run_cli("permdisp", "--matrix", str(bc_dist), "--metadata", str(meta_path), "--group-col", "treatment", "--strata-col", "study", "--pairwise", "--permutations", "49", "--seed", "42")
    run_cli("db-rda", "--dist", str(bc_dist), "--metadata", str(meta_path), "--constraints", "treatment,pH", "--condition", "study", "--strata", "study", "--permutations", "49", "--seed", "42")
    run_cli("mantel", "--dist-a", str(bc_dist), "--dist-b", str(ait_dist), "--method", "spearman", "--permutations", "49", "--seed", "42")

    # 4. Multi-group differential abundance + consensus + IndVal + co-occurrence + group comparison
    run_cli(
        "diff-abund",
        "--table", str(table_path),
        "--metadata", str(meta_path),
        "--group-col", "treatment",
        "--reference", "control",
        "--target-level", "high_dose",
        "--covariates", "study",
        "--method", "ancombc",
        "--global-test", "--pairwise", "--dunnett",
        "--trend-order", "control,low_dose,high_dose",
        "--bootstraps", "25", "--permutations", "39", "--seed", "42",
    )
    run_cli(
        "diff-abund",
        "--table", str(table_path),
        "--metadata", str(meta_path),
        "--group-col", "treatment",
        "--reference", "control",
        "--target-level", "high_dose",
        "--method", "clr_mw",
        "--global-test", "--pairwise", "--dunnett",
        "--trend-order", "control,low_dose,high_dose",
        "--permutations", "39", "--seed", "42",
    )
    run_cli(
        "da-consensus",
        "--method", f"ancombc={ws.metrics_dir / 'diff_abund_ancombc.tsv'}",
        "--method", f"clr_mw={ws.metrics_dir / 'diff_abund_clr_mw.tsv'}",
    )
    run_cli("indval", "--table", str(table_path), "--metadata", str(meta_path), "--group-col", "treatment", "--strata-col", "study", "--permutations", "39", "--seed", "42")
    run_cli("cooccurrence", "--table", str(table_path), "--min-prevalence", "0.1", "--bootstrap-reps", "10", "--seed", "42")
    run_cli(
        "cooccurrence-compare",
        "--table", str(table_path),
        "--metadata", str(meta_path),
        "--group-col", "treatment",
        "--group-a", "control",
        "--group-b", "high_dose",
        "--permutations", "25",
        "--seed", "42",
    )

    # 5. Phase 2 deepening: collapse-taxa, core-microbiome, batch-audit, community-types, assembly
    run_cli("collapse-taxa", "--table", str(table_path), "--taxonomy", str(tax_path), "--rank", "genus", "--harmonize", "gtdb")
    run_cli("core-microbiome", "--table", str(table_path), "--metadata", str(meta_path), "--group-col", "treatment", "--seed", "42")
    run_cli("batch-audit", "--table", str(table_path), "--metadata", str(meta_path), "--batch-col", "study", "--target-col", "treatment", "--adjust", "clr_center", "--permutations", "29", "--seed", "42")
    run_cli("community-types", "--table", str(table_path), "--metric", "jsd", "--method", "pam", "--k-range", "2..3", "--bootstraps", "10", "--ps-splits", "5", "--seed", "42")
    run_cli("assembly", "--table", str(table_path), "--metadata", str(meta_path), "--group-col", "treatment", "--null-reps", "19", "--seed", "42")

    # 6. Interoperability export + doctor + bioinfo dry-run rules + HTML report + RO-Crate bundle
    run_cli(
        "bio-export",
        "--table", str(table_path),
        "--metadata", str(meta_path),
        "--taxonomy", str(tax_path),
        "--qza", str(qza_path),
        "--formats", "biom,phyloseq,anndata",
    )
    run_cli("doctor", "--record", "--ports", "8765")
    run_cli("measure", "--bioinfo-dry-run")
    run_cli("report")
    run_cli("bundle")
    run_cli("report")

    # 6. Verify ledger hash chain across all recorded events
    verify_out = run_cli("verify")
    assert "ledger íntegro:" in verify_out
    assert ws.ledger.verify().ok is True
    assert len(ws.ledger.entries()) >= 20

    # 7. Inspect produced RO-Crate ZIP and HTML report
    bundle_meta = json.loads((ws.metrics_dir / "bundle.json").read_text(encoding="utf-8"))
    assert bundle_meta["excluded_raw_files_count"] == 1
    assert {"anderson2001permanova", "anderson2006permdisp", "lin2024ancombc2", "legendre1999dbrda", "mantel1967", "mcdonald2012biom", "sloan2006neutral", "buttner2019kbet", "koren2013enterotypes", "stegen2013assembly"}.issubset(
        set(bundle_meta["citations_keys"])
    )
    with zipfile.ZipFile(bundle_meta["bundle"]["path"], "r") as zf:
        names = set(zf.namelist())
        assert "ro-crate-metadata.json" in names
        assert "MANIFEST.sha256" in names
        assert ".amplisentinel/report.html" in names
        assert all(not n.endswith(".fastq.gz") for n in names)

    html_text = (ws.home / "report.html").read_text(encoding="utf-8")
    assert "Constrained ordination (db-RDA)" in html_text
    assert "Distance matrix concordance" in html_text
    assert "Interoperability export" in html_text
    assert "Reproducible RO-Crate bundle" in html_text

    # 8. Read-only MCP catalog over this real workspace without mutating ledger
    pytest.importorskip("mcp")
    from amplisentinel.mcp_server import build_server

    ledger_sha = hashlib.sha256(ws.ledger.path.read_bytes()).hexdigest()
    srv = build_server(ws)

    async def check_mcp():
        cat = json.loads((await srv.call_tool("bioinfo_catalog", {})).content[0].text)
        assert cat["total_artifacts"] >= 18
        be = json.loads((await srv.call_tool("bio_export_report", {})).content[0].text)
        assert be["bio_export"]["source_qza_uuid"] == qza_uuid
        bn = json.loads((await srv.call_tool("bundle_report", {})).content[0].text)
        assert bn["bundle"]["ledger_verified"] is True

    asyncio.run(check_mcp())
    assert hashlib.sha256(ws.ledger.path.read_bytes()).hexdigest() == ledger_sha
