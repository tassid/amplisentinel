"""End-to-end integration tests for v2 modules across report, RO-Crate bundle, rules and bioinfo-dry-run."""

from __future__ import annotations

import gzip
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from amplisentinel import (
    aldex,
    bundle,
    cli,
    diversity,
    figures,
    interop,
    maaslin,
    measure,
    procrustes,
    report,
    richness_extrap,
    submission,
    varpart,
)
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


def test_v2_suite_unified_report_bundle_citations_and_rules(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws_v2"
    assert cli.main(["new", str(ws_dir), "--name", "ws_v2"]) == 0
    ws = Workspace.open(ws_dir)

    rng = np.random.default_rng(7)
    samples = [f"S{i:02d}" for i in range(1, 11)]
    groups = ["Control"] * 5 + ["Case"] * 5
    mat = np.zeros((12, 10), dtype=int)
    for i in range(12):
        for j in range(10):
            mult = 4.0 if (i < 3 and groups[j] == "Case") else 1.0
            mat[i, j] = max(0, int(rng.poisson(30 * mult)))
    mat[11, :] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    table_p = tmp_path / "counts.tsv"
    pd.DataFrame(mat, index=[f"F{i:02d}" for i in range(1, 13)], columns=samples).to_csv(
        table_p, sep="\t", index_label="feature_id"
    )
    meta_p = tmp_path / "meta.tsv"
    pd.DataFrame(
        {
            "sample": samples,
            "diagnosis": groups,
            "ph": np.linspace(5.5, 7.5, 10).round(2),
            "temp": np.linspace(18.0, 28.0, 10).round(2),
            "organism": ["soil metagenome"] * 10,
            "collection_date": ["2024-07-01"] * 10,
            "geo_loc_name": ["Brazil: SP"] * 10,
            "lat_lon": ["23.5 S 46.6 W"] * 10,
            "env_broad_scale": ["ENVO:00000446"] * 10,
            "env_local_scale": ["ENVO:00000114"] * 10,
            "env_medium": ["ENVO:00001998"] * 10,
        }
    ).to_csv(meta_p, sep="\t", index=False)

    fq_dir = tmp_path / "fastqs"
    fq_dir.mkdir()
    for sid in samples:
        for mate in ("R1", "R2"):
            with gzip.GzipFile(fq_dir / f"{sid}_{mate}.fastq.gz", mode="wb", mtime=0) as fh:
                fh.write(f"@{sid}_{mate}\nACGTACGT\n+\nIIIIIIII\n".encode("ascii"))

    # Run v2 pipeline end-to-end
    beta_bc = diversity.run_beta(ws, table_path=table_p, metric="braycurtis", seed=42)
    beta_ait = diversity.run_beta(ws, table_path=table_p, metric="aitchison", seed=42)
    aldex.run_aldex(ws, table_path=table_p, metadata_path=meta_p, group_col="diagnosis", mc_samples=16, seed=42)
    maaslin.run_maaslin(ws, table_path=table_p, metadata_path=meta_p, fixed_effects=["diagnosis", "ph"])
    varpart.run_varpart(
        ws,
        dist_path=Path(beta_bc["distance_matrix"]["path"]),
        metadata_path=meta_p,
        blocks={"group": ["diagnosis"], "env": ["ph", "temp"]},
        permutations=19,
        seed=42,
    )
    procrustes.run_procrustes(
        ws,
        input_a_path=Path(beta_bc["distance_matrix"]["path"]),
        input_b_path=Path(beta_ait["distance_matrix"]["path"]),
        permutations=19,
        seed=42,
    )
    richness_extrap.run_richness_extrap(ws, table_path=table_p, steps=4, permutations=19, seed=42)
    figures.run_figure_pcoa(
        ws,
        pcoa_path=Path(beta_bc["pcoa_table"]["path"]),
        metadata_path=meta_p,
        group_col="diagnosis",
        dpi=100,
        fmt="svg",
    )
    submission.run_submission_prep(ws, metadata_path=meta_p, fastq_dir=fq_dir)
    submission.run_submission_verify(ws)
    interop.run_biom_convert(ws, input_path=table_p, to_format="biom-json")
    interop.run_qza_export(
        ws, input_path=Path(beta_bc["distance_matrix"]["path"]), direction="to-qza", semantic_type="DistanceMatrix"
    )
    interop.run_export_r_script(ws, target="phyloseq", table_path=table_p, metadata_path=meta_p, seed=42)

    # 1. HTML report renders all v2 sections + embedded figure SVG without opinion words
    rep = report.generate_report(ws)
    html_text = Path(rep["output"]["path"]).read_text(encoding="utf-8")
    for needle in (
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
        assert needle in html_text, f"Missing report section: {needle}"
    assert_no_opinion(html_text, OPINION_WORDS)

    # 2. RO-Crate bundle includes all v2 BibTeX citations & excludes raw FASTQ
    bun = bundle.create_bundle(ws)
    cites = set(bun["citations_keys"])
    for key in (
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
    ):
        assert key in cites, f"Missing BibTeX citation: {key}"
    with zipfile.ZipFile(bun["bundle"]["path"], "r") as zf:
        bib_txt = zf.read("citations.bib").decode("utf-8")
        assert "@article{fernandes2014aldex2" in bib_txt
        assert "@article{mallick2021maaslin2" in bib_txt
        assert not any(n.endswith(".fastq.gz") for n in zf.namelist())

    # 3. --bioinfo-dry-run evaluates v2 rules cleanly
    rules_p = tmp_path / "v2_rules.yaml"
    rules_p.write_text(
        "aldex:\n  features_below_alpha_min: 0\n"
        "maaslin:\n  models_non_converged_max: 0\n"
        "procrustes:\n  correlation_r_min: 0.1\n"
        "richness_extrap:\n  pooled_goods_coverage_min: 0.5\n"
        "submission:\n  total_issues_count_max: 0\n  artifact_mismatches_max: 0\n  fastq_checksum_mismatches_max: 0\n",
        encoding="utf-8",
    )
    ev = measure.evaluate_bioinfo_rules(ws, rules_path=rules_p)
    assert ev["violations_count"] == 0
    assert "aldex.features_below_alpha" in ev["values"]
    assert "procrustes.correlation_r" in ev["values"]
    assert "submission.total_issues_count" in ev["values"]
    assert "submission.fastq_checksum_mismatches" in ev["values"]
    assert ws.ledger.verify().ok
