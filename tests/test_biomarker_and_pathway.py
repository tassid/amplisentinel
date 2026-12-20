"""Tests for `biomarker-eval` and `pathway-enrich` bioinformatics modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amplisentinel import (
    biomarker_eval,
    bundle,
    cli,
    pathway_enrich,
    report,
)
from amplisentinel import queries as q
from amplisentinel.workspace import Workspace


def _init_ws(tmp_path: Path, name: str = "bp_test") -> Workspace:
    ws_dir = tmp_path / name
    assert cli.main(["new", str(ws_dir), "--name", name]) == 0
    return Workspace.open(ws_dir)


def _write_tsv(path: Path, df: pd.DataFrame, *, index: bool = False) -> Path:
    df.to_csv(path, sep="\t", index=index)
    return path


def test_biomarker_eval_discrimination_calibration_cutoffs_and_lopo_studies(tmp_path: Path, capsys) -> None:
    ws = _init_ws(tmp_path, "bm_ws")
    rng = np.random.default_rng(101)

    # 3 held-out LOPO studies, well-calibrated probabilities from true logistic model
    rows = []
    for st, shift in [("Study1", 0.0), ("Study2", 0.1), ("Study3", -0.1)]:
        logits = rng.normal(loc=shift, scale=1.8, size=40)
        probs = 1.0 / (1.0 + np.exp(-logits))
        ys = rng.binomial(1, probs)
        for i in range(40):
            rows.append(
                {
                    "sample_id": f"{st}_{i+1:02d}",
                    "study": st,
                    "label": "case" if ys[i] == 1 else "control",
                    "prob": round(float(probs[i]), 6),
                }
            )
    preds_path = _write_tsv(ws.root / "preds.tsv", pd.DataFrame(rows))

    rc = cli.main(
        [
            "-w",
            str(ws.root),
            "biomarker-eval",
            "--predictions",
            str(preds_path),
            "--y-true-col",
            "label",
            "--y-prob-col",
            "prob",
            "--positive-label",
            "case",
            "--study-col",
            "study",
            "--cutoffs",
            "0.25,0.5,0.75",
            "--n-bins",
            "8",
            "--bootstraps",
            "50",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "biomarker-eval" in out
    assert "ROC_AUC=" in out
    assert "ECE=" in out

    rep = q.biomarker_eval_report(ws)["biomarker_eval"]
    assert rep["n_samples"] == 120
    disc = rep["discrimination"]
    assert 0.7 < disc["roc_auc"] <= 1.0
    assert disc["delong_ci95"][0] < disc["roc_auc"] < disc["delong_ci95"][1]
    assert disc["bootstrap"]["bootstraps"] == 50
    assert disc["pr_auc"] > rep["prevalence"]

    cal = rep["calibration"]
    assert 0.0 <= cal["brier_score"] < cal["brier_baseline"]
    assert cal["brier_skill_score"] > 0.0
    assert 0.0 <= cal["ece"] <= cal["mce"] <= 1.0
    assert cal["calibration_slope"] is not None

    assert len(rep["cutoffs"]) == 3
    for c in rep["cutoffs"]:
        assert c["tp"] + c["fp"] + c["tn"] + c["fn"] == 120

    assert rep["study_macro"]["studies_count"] == 3
    assert len(rep["per_study"]) == 3

    # Determinism check
    res2 = biomarker_eval.run_biomarker_eval(
        ws,
        preds_path,
        y_true_col="label",
        y_prob_col="prob",
        positive_label="case",
        study_col="study",
        cutoffs="0.25,0.5,0.75",
        n_bins=8,
        bootstraps=50,
        seed=42,
        prefix="biomarker_eval_rep2",
    )
    assert res2["discrimination"] == rep["discrimination"]
    assert res2["calibration"] == rep["calibration"]

    # HTML report contains both ROC curve & calibration reliability SVG panels
    html_text, _ = report.render_report_html(ws, generated_at="2026-12-20T00:00:00Z")
    assert "Biomarker evaluation &amp; calibration audit" in html_text
    assert "ROC curve (AUC=" in html_text
    assert "Reliability diagram (ECE=" in html_text

    bres = bundle.create_bundle(ws)
    assert "delong1988roc" in bres["citations_keys"]
    assert ws.ledger.verify().ok


def test_biomarker_eval_perfect_and_refusals(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path, "bm_edge")
    perfect = _write_tsv(
        ws.root / "perfect.tsv",
        pd.DataFrame({"y_true": [0, 0, 0, 0, 1, 1, 1, 1], "y_prob": [0.05, 0.1, 0.15, 0.2, 0.8, 0.85, 0.9, 0.95]}),
    )
    res = biomarker_eval.run_biomarker_eval(ws, perfect, bootstraps=0, n_bins=4)
    assert res["discrimination"]["roc_auc"] == pytest.approx(1.0)
    assert res["discrimination"]["pr_auc"] == pytest.approx(1.0)
    assert res["calibration"]["brier_score"] < 0.03

    bad_prob = _write_tsv(ws.root / "bad.tsv", pd.DataFrame({"y_true": [0, 0, 1, 1], "y_prob": [0.1, 1.5, 0.8, 0.9]}))
    with pytest.raises(biomarker_eval.BiomarkerEvalRefused):
        biomarker_eval.run_biomarker_eval(ws, bad_prob)

    one_class = _write_tsv(ws.root / "one.tsv", pd.DataFrame({"y_true": [0, 0, 0, 0], "y_prob": [0.1, 0.2, 0.3, 0.4]}))
    with pytest.raises(biomarker_eval.BiomarkerEvalRefused):
        biomarker_eval.run_biomarker_eval(ws, one_class)


def test_pathway_enrich_builtin_kegg_ora_and_rank(tmp_path: Path, capsys) -> None:
    ws = _init_ws(tmp_path, "pe_ws")

    # Construct KO table where denitrification KOs have high positive LFC and q < 0.01,
    # while sulfur + background KOs have near-zero LFC and q > 0.3.
    denit_kos = ["K00370", "K00371", "K02567", "K00368", "K15864", "K04561", "K02305", "K00376"]
    sulfur_kos = ["K11180", "K11181", "K00394", "K00395", "K17222", "K17224"]
    plastic_kos = ["K00496", "K20938", "K15778", "K14338"]
    bg_kos = [f"K90{i:03d}" for i in range(60)]

    rows = []
    for k in denit_kos:
        rows.append({"feature_id": f"ko:{k}", "lfc": 2.4, "q_value": 0.002})
    for k in sulfur_kos:
        rows.append({"feature_id": k, "lfc": -0.1, "q_value": 0.65})
    for k in plastic_kos:
        rows.append({"feature_id": k, "lfc": 0.2, "q_value": 0.50})
    for idx, k in enumerate(bg_kos):
        rows.append({"feature_id": k, "lfc": (idx % 5 - 2) * 0.1, "q_value": 0.45})

    stats_path = _write_tsv(ws.root / "ko_stats.tsv", pd.DataFrame(rows))

    rc = cli.main(
        [
            "-w",
            str(ws.root),
            "pathway-enrich",
            "--stats",
            str(stats_path),
            "--mode",
            "both",
            "--library",
            "all_builtin",
            "--q-threshold",
            "0.05",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "pathway-enrich" in out

    rep = q.pathway_enrich_report(ws)["pathway_enrich"]
    assert rep["universe_features_count"] == len(rows)
    assert rep["ora_selected_features_count"] == len(denit_kos)
    by_id = {r["pathway_id"]: r for r in rep["results"]}
    assert "N_DENITRIFICATION" in by_id
    denit = by_id["N_DENITRIFICATION"]
    assert denit["ora_hits"] == len(denit_kos)
    assert denit["ora_q_value"] < 1e-4
    assert denit["rank_biserial_r"] > 0.95
    assert denit["rank_q_value"] < 1e-3
    assert "K00376" in denit["leading_edge_features"]

    # HTML report & RO-Crate citation
    html_text, _ = report.render_report_html(ws, generated_at="2026-12-20T00:00:00Z")
    assert "Functional pathway enrichment" in html_text
    assert "Top pathways (-log10 p)" in html_text
    bres = bundle.create_bundle(ws)
    assert "subramanian2005gsea" in bres["citations_keys"]
    assert ws.ledger.verify().ok


def test_pathway_enrich_custom_gmt_and_gene_sets_tsv_and_refusals(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path, "pe_custom")
    stats_path = _write_tsv(
        ws.root / "f_stats.tsv",
        pd.DataFrame(
            {
                "feature": [f"G{i}" for i in range(1, 21)],
                "score": [3.0, 2.8, 2.5, 2.2] + [0.1] * 16,
                "padj": [0.001, 0.002, 0.005, 0.01] + [0.5] * 16,
            }
        ),
    )
    gmt_path = ws.root / "custom.gmt"
    gmt_path.write_text(
        "CUSTOM_PW1\tCustom Pathway 1\tG1\tG2\tG3\tG4\n"
        "CUSTOM_PW2\tCustom Pathway 2\tG10\tG11\tG12\tG13\n",
        encoding="utf-8",
    )
    res = pathway_enrich.run_pathway_enrich(
        ws,
        stats_path,
        mode="both",
        library=None,
        gmt_path=gmt_path,
        prefix="pathway_enrich_gmt",
    )
    assert res["pathways_tested"] == 2
    top = res["results"][0]
    assert top["pathway_id"] == "CUSTOM_PW1"
    assert top["ora_hits"] == 4
    assert top["ora_q_value"] < 0.01

    # Refusal when no sets match universe
    with pytest.raises(pathway_enrich.PathwayEnrichRefused):
        pathway_enrich.run_pathway_enrich(ws, stats_path, library="kegg_nitrogen")
    with pytest.raises(pathway_enrich.PathwayEnrichRefused):
        pathway_enrich.run_pathway_enrich(ws, stats_path, library=None)
