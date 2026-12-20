"""Tests for deterministic HTML report with Bioinformatics sections and inline SVG charts."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

from amplisentinel import (
    compositional,
    confounders,
    diversity,
    mags,
    metadata_check,
    permdisp,
    primers,
    qc_profile,
    refdb,
    region_compat,
    report,
    taxonomy,
)
from amplisentinel.workspace import Workspace


def _strip_timestamp(html_text: str) -> str:
    text = re.sub(r'<meta name="generated-at" content="[^"]+">', "", html_text)
    return re.sub(r"Generated at: <code>[^<]+</code>", "", text)


def _write_fastq_gz(path: Path, seqs: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for i, (seq, qual) in enumerate(seqs, 1):
            fh.write(f"@read{i}\n{seq}\n+\n{qual}\n")


def test_report_renders_all_bioinfo_sections_and_inline_svgs_deterministically(tmp_path):
    ws = Workspace.create(tmp_path / "bio_ws", name="bio_ws", title="Microbiome Bioinfo Study")
    ws.runs_file.write_text(
        "runs:\n"
        "  P1:\n"
        "    region: V4\n"
        "    primers: {forward: GTGYCAGCMGCCGCGGTAA, reverse: GGACTACNVGGGTWTCTAAT}\n"
        "  P2:\n"
        "    region: V3-V4\n"
        "    primers: {forward: CCTACGGGNGGCWGCAG, reverse: GACTACHVGGGTATCTAATCC}\n",
        encoding="utf-8",
    )
    ws.state.register(["P1", "P2"])

    # 1. FASTQ files for P1 -> primers + qc_profile (produces Phred+33 cycles TSV -> inline SVG polyline)
    fq_dir = ws.root / "runs" / "P1" / "fastq"
    seq_f = "GTGCCAGCMGCCGCGGTAA".replace("M", "A") + "ACGT" * 20
    qual_f = "I" * 50 + "F" * 25 + "5" * (len(seq_f) - 75)
    seq_r = "GGACTACHVGGGTWTCTAAT".replace("H", "A").replace("V", "G").replace("W", "A") + "TGCA" * 20
    qual_r = "I" * 40 + "?" * 30 + "2" * (len(seq_r) - 70)
    _write_fastq_gz(fq_dir / "S1_R1.fastq.gz", [(seq_f, qual_f)] * 10)
    _write_fastq_gz(fq_dir / "S1_R2.fastq.gz", [(seq_r, qual_r)] * 10)
    primers.run_primers(ws, "P1", max_reads=10)
    qc_profile.run_qc_profile(ws, "P1", max_reads=10, amplicon_length=150)

    # 2. Metadata + Confounders
    meta_path = tmp_path / "metadata.tsv"
    meta_path.write_text(
        "sample-id\tdiagnosis\tproject\tage\n"
        "#q2:types\tcategorical\tcategorical\tnumeric\n"
        "S1\tcase\tP1\t32\n"
        "S2\tcase\tP1\t35\n"
        "S3\tctrl\tP1\t29\n"
        "S4\tctrl\tP1\t31\n"
        "S5\tcase\tP2\t44\n"
        "S6\tcase\tP2\t48\n"
        "S7\tctrl\tP2\t41\n"
        "S8\tctrl\tP2\t40\n",
        encoding="utf-8",
    )
    metadata_check.run_validate_metadata(ws, metadata_path=meta_path)
    confounders.run_confounders(
        ws,
        metadata_path=meta_path,
        target_col="diagnosis",
        batch_cols=["project"],
        numeric_cols=["age"],
    )

    # 3. Region compat & Reference DB
    region_compat.run_region_compat(ws)
    db_file = tmp_path / "silva.qza"
    db_file.write_bytes(b"silva-db-bytes")
    refdb.register_refdb(ws, name="silva138", file_path=db_file, db_type="silva", version="138.1", marker="16S")
    refdb.verify_refdbs(ws)

    # 4. Taxonomy check
    tax_path = tmp_path / "taxonomy.tsv"
    tax_path.write_text(
        "Feature ID\tTaxon\tConfidence\n"
        "ASV1\td__Bacteria; p__Firmicutes; c__Bacilli; o__Lactobacillales; f__Lactobacillaceae; g__Lactobacillus; s__Lactobacillus_crispatus\t0.99\n"
        "ASV2\td__Bacteria; p__Bacteroidota; c__Bacteroidia; o__Bacteroidales; f__Prevotellaceae; g__Prevotella\t0.95\n"
        "ASV3\td__Bacteria; p__Proteobacteria\t0.91\n",
        encoding="utf-8",
    )
    taxonomy.run_taxonomy_check(ws, taxonomy_path=tax_path, target_scheme="silva")

    # 5. Feature table -> CLR, Alpha, Beta (produces PCoA TSV -> inline SVG scatter), PERMDISP
    table_path = tmp_path / "counts.tsv"
    table_path.write_text(
        "feature_id\tS1\tS2\tS3\tS4\tS5\tS6\tS7\tS8\n"
        "ASV1\t50\t60\t10\t12\t55\t48\t8\t11\n"
        "ASV2\t10\t15\t65\t70\t12\t18\t60\t58\n"
        "ASV3\t25\t20\t22\t18\t28\t24\t25\t21\n"
        "ASV4\t15\t10\t13\t10\t15\t12\t17\t15\n",
        encoding="utf-8",
    )
    compositional.run_clr(ws, table_path=table_path, min_prevalence=0.2, zero_method="multi_replace")
    diversity.run_alpha(ws, table_path=table_path, depth=80, iterations=5, seed=42)
    diversity.run_beta(ws, table_path=table_path, metric="braycurtis", depth=80, iterations=3, seed=42)
    permdisp.run_permdisp(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        group_col="diagnosis",
        strata_col="project",
        permutations=49,
        seed=42,
    )

    # 6. MAGs audit (produces MIMAG tiers bar chart)
    checkm_path = tmp_path / "checkm2.tsv"
    checkm_path.write_text(
        "Name\tCompleteness\tContamination\n"
        "MAG1\t96.5\t1.2\n"
        "MAG2\t75.0\t4.0\n"
        "MAG3\t40.0\t2.0\n"
        "MAG4\t88.0\t12.5\n",
        encoding="utf-8",
    )
    mags.run_mags(ws, checkm2_path=checkm_path)

    # 7. Additional structured JSONs (between stratified, diff_abund, da_consensus, indval, cooccurrence, functional, asv_search, ml_audit)
    (ws.metrics_dir / "between.json").write_text(
        json.dumps(
            {
                "seed": 42,
                "results": {"diagnosis": {"R2": 0.31, "pseudo_F": 4.2, "p_value": 0.01, "permutations": 99}},
                "stratified": {
                    "strata_col": "project",
                    "terms": [
                        {"term": "project", "df": 1, "R2": 0.12, "pseudo_F": 1.8, "p_value": 0.2},
                        {"term": "diagnosis", "df": 1, "R2": 0.29, "pseudo_F": 4.1, "p_value": 0.01},
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    (ws.metrics_dir / "diff_abund_ancombc.json").write_text(
        json.dumps(
            {
                "prefix": "diff_abund_ancombc",
                "method": "ancombc",
                "group_col": "diagnosis",
                "reference": "ctrl",
                "target_level": "case",
                "alpha": 0.05,
                "taxa_tested": 4,
                "features_below_alpha": 2,
                "features_up_below_alpha": 1,
                "features_down_below_alpha": 1,
            }
        ),
        encoding="utf-8",
    )
    (ws.metrics_dir / "da_consensus.json").write_text(
        json.dumps(
            {
                "methods": ["ancombc", "clr_mw"],
                "alpha": 0.05,
                "features_union": 4,
                "all_methods_agree_count": 2,
                "features_by_agreement_count": {"0": 1, "1": 1, "2": 2},
            }
        ),
        encoding="utf-8",
    )
    (ws.metrics_dir / "indval.json").write_text(
        json.dumps(
            {
                "taxa_tested": 4,
                "features_below_alpha": 2,
                "seed": 42,
                "features_below_alpha_by_group": {"case": 1, "ctrl": 1},
            }
        ),
        encoding="utf-8",
    )
    (ws.metrics_dir / "cooccurrence.json").write_text(
        json.dumps(
            {
                "method": "spearman",
                "bootstrap_reps": 50,
                "seed": 42,
                "topology": {"nodes": 4, "edges": 3, "density": 0.5, "connected_components": 1},
            }
        ),
        encoding="utf-8",
    )
    (ws.metrics_dir / "functional_picrust2.json").write_text(
        json.dumps(
            {
                "mode": "picrust2",
                "features_total": 100,
                "samples_count": 8,
                "panel_features_detected": 5,
                "panel_features_queried": 10,
                "weighted_nsti": {"median": 0.072},
            }
        ),
        encoding="utf-8",
    )
    (ws.metrics_dir / "asv_search.json").write_text(
        json.dumps(
            {
                "runs_indexed": 2,
                "unique_sequences_total": 45,
                "shared_across_runs_count": 12,
                "queries": [{"query_id": "q1", "hits": []}],
            }
        ),
        encoding="utf-8",
    )
    (ws.metrics_dir / "ml_audit.json").write_text(
        json.dumps(
            {
                "n_folds": 2,
                "sample_leakage_folds": 0,
                "study_leakage_folds": 0,
                "single_class_test_folds": 0,
                "zero_leakage": True,
                "shap_stability": {"available": False},
            }
        ),
        encoding="utf-8",
    )

    r1 = report.generate_report(ws, out_path=tmp_path / "r1.html", generated_at="2026-12-19T23:30:00Z")
    r2 = report.generate_report(ws, out_path=tmp_path / "r2.html", generated_at="2026-12-19T23:45:00Z")

    html1 = (tmp_path / "r1.html").read_text(encoding="utf-8")
    html2 = (tmp_path / "r2.html").read_text(encoding="utf-8")

    # Byte-for-byte determinism once timestamp is stripped
    assert _strip_timestamp(html1) == _strip_timestamp(html2)
    assert r1["bioinfo_count"] >= 18
    assert r1["bioinfo_count"] == r2["bioinfo_count"]

    # Section 2 ("Run metrics") must NOT misclassify bioinformatics JSONs as runs
    sec2 = html1.split("<h2>2. Run metrics</h2>")[1].split("<h2>3. Between-project")[0]
    assert "No run metrics recorded." in sec2
    assert "Run permdisp" not in sec2
    assert "Run alpha" not in sec2

    # Section 3 includes stratified sequential PERMANOVA
    assert "Stratified sequential PERMANOVA" in html1

    # Section 6 includes all bioinformatics headings and deterministic inline SVG charts
    assert "<h2>6. Bioinformatics analyses</h2>" in html1
    assert "Primers inspection (P1)" in html1
    assert "FASTQ QC profile (P1)" in html1
    assert "<polyline" in html1  # Phred+33 curve SVG
    assert "Phred+33 quality profile (P1)" in html1
    assert "PCoA (braycurtis)" in html1
    assert "<circle " in html1  # PCoA scatter SVG
    assert "Alpha diversity medians" in html1
    assert "PERMDISP mean distance to center by group" in html1
    assert "Assigned features by taxonomic rank (%)" in html1
    assert "Cramer V by batch variable" in html1
    assert "Features by method agreement count" in html1
    assert "MAG counts by MIMAG tier" in html1
    assert "Biological ML audit" in html1

    # Zero scripts, zero em/en dashes, zero opinion words
    assert "<script" not in html1.lower()
    assert "\u2014" not in html1 and "\u2013" not in html1
    lower = html1.lower()
    for bad in ("recommend", "suspicious", "optimal", "good result", "bad result"):
        assert bad not in lower

    assert ws.ledger.verify().ok


def test_report_handles_missing_optional_tsv_charts_gracefully(tmp_path):
    ws = Workspace.create(tmp_path / "partial_ws", name="partial_ws")
    ws.runs_file.write_text("runs:\n  R1: {}\n", encoding="utf-8")
    ws.state.register(["R1"])
    ws.metrics_dir.mkdir(parents=True, exist_ok=True)
    # Write JSONs pointing to nonexistent TSVs
    (ws.metrics_dir / "qc_profile_R1.json").write_text(
        json.dumps(
            {
                "run": "R1",
                "orientations": {"R1": {"reads_checked": 100, "length_median": 250, "q30_drop_cycle": 220}},
                "cycles_table": {"path": str(ws.metrics_dir / "missing_cycles.tsv")},
            }
        ),
        encoding="utf-8",
    )
    (ws.metrics_dir / "beta_aitchison.json").write_text(
        json.dumps(
            {
                "metric": "aitchison",
                "depth": 0,
                "iterations": 1,
                "seed": 42,
                "samples_kept": 6,
                "distance_summary": {"pairs": 15, "min": 0.1, "median": 1.2, "mean": 1.3, "max": 2.5},
                "pcoa_proportion_explained": [0.55, 0.25],
                "pcoa_table": {"path": str(ws.metrics_dir / "missing_pcoa.tsv")},
            }
        ),
        encoding="utf-8",
    )
    html_text, meta = report.render_report_html(ws, generated_at="2026-12-19T23:35:00Z")
    assert meta["bioinfo_count"] == 2
    assert "FASTQ QC profile (R1)" in html_text
    assert "Beta diversity and PCoA (aitchison)" in html_text
    assert "PCoA variance explained (aitchison)" in html_text
