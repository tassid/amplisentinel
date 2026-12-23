"""Tests for `db-rda`, `mantel` (Partial Mantel + Procrustes), and `longitudinal`."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist, squareform

from amplisentinel import longitudinal, ordination, report, varpart
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace

OPINION_WORDS = ("recommend", "should", "good", "bad", "suspicious", "sugiro", "recomendo", "suspeito")


def _write_dist(path: Path, samples: list[str], mat: np.ndarray) -> Path:
    df = pd.DataFrame(mat, index=samples, columns=samples)
    df.to_csv(path, sep="\t")
    return path


def test_db_rda_partial_stratified_determinism_and_refusals(tmp_path, capsys):
    ws = Workspace.create(tmp_path / "ws_ord", name="ws_ord")
    rng = np.random.default_rng(101)

    n = 24
    samples = [f"S{i}" for i in range(n)]
    study = ["P1"] * 12 + ["P2"] * 12
    ph = np.concatenate([np.linspace(4.5, 8.0, 12), np.linspace(4.6, 8.1, 12)])
    treatment = ["ctrl", "trt"] * 12
    noise = rng.normal(0.0, 1.0, n)

    # Construct 3D community coordinates driven strongly by pH + study batch
    batch_shift = np.array([0.0 if s == "P1" else 2.5 for s in study])
    trt_shift = np.array([0.0 if t == "ctrl" else 1.2 for t in treatment])
    coords = np.column_stack(
        [
            2.0 * (ph - np.mean(ph)) + batch_shift + rng.normal(0, 0.25, n),
            trt_shift + rng.normal(0, 0.25, n),
            rng.normal(0, 0.4, n),
        ]
    )
    D = squareform(pdist(coords, metric="euclidean"))
    dist_path = _write_dist(tmp_path / "dist.tsv", samples, D)

    meta = pd.DataFrame(
        {
            "sample": samples,
            "study": study,
            "pH": ph,
            "treatment": treatment,
            "noise_var": noise,
        }
    )
    meta_path = tmp_path / "meta.tsv"
    meta.to_csv(meta_path, sep="\t", index=False)

    r1 = ordination.run_db_rda(
        ws,
        dist_path=dist_path,
        metadata_path=meta_path,
        constraints=["pH", "treatment", "noise_var"],
        condition=["study"],
        strata_col="study",
        permutations=99,
        seed=42,
    )
    r2 = ordination.run_db_rda(
        ws,
        dist_path=dist_path,
        metadata_path=meta_path,
        constraints=["pH", "treatment", "noise_var"],
        condition=["study"],
        strata_col="study",
        permutations=99,
        seed=42,
    )
    assert r1["R2"] == r2["R2"]
    assert r1["R2_adjusted"] == r2["R2_adjusted"]
    assert r1["p_value"] == r2["p_value"]
    assert r1["sites_table"]["sha256"] == r2["sites_table"]["sha256"]

    # Strong signal from pH + treatment after conditioning out study
    assert r1["inertia_conditioned"] > 0.0
    assert r1["R2"] > 0.7
    assert r1["R2_adjusted"] > 0.65
    # Share of the total, as vegan::RsquareAdj gives it: the same as fraction [a] of varpart
    assert r1["R2_of_total"] == pytest.approx(r1["inertia_constrained"] / r1["inertia_total"], abs=2e-6)
    parts = varpart.run_varpart(
        ws,
        dist_path=dist_path,
        metadata_path=meta_path,
        blocks={"a": ["pH", "treatment", "noise_var"], "b": ["study"]},
        permutations=19,
    )
    assert r1["R2_of_total_adjusted"] == pytest.approx(parts["fractions"][0]["r2_adj"], abs=2e-6)
    assert r1["p_value"] <= 0.05

    terms = {t["term"]: t for t in r1["term_tests"]}
    assert terms["pH"]["p_value"] <= 0.05
    assert terms["treatment"]["p_value"] <= 0.05
    assert terms["noise_var"]["p_value"] > 0.05

    # CLI db-rda + show + verify
    rc = main(
        [
            "--workspace",
            str(ws.root),
            "db-rda",
            "--dist",
            str(dist_path),
            "--metadata",
            str(meta_path),
            "--constraints",
            "pH,treatment",
            "--condition",
            "study",
            "--strata",
            "study",
            "--permutations",
            "49",
            "--seed",
            "9",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "db-rda (" in out
    for word in OPINION_WORDS:
        assert not re.search(rf"\b{word}\b", out.lower())

    assert main(["--workspace", str(ws.root), "show", "db-rda"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["db_rda"]["seed"] == 9
    assert ws.ledger.verify().ok is True

    # Refusal: missing column
    with pytest.raises(ordination.OrdinationRefused, match="ausente"):
        ordination.run_db_rda(
            ws, dist_path=dist_path, metadata_path=meta_path, constraints=["missing_col"]
        )


def test_conditioned_tests_keep_the_error_rate_with_many_covariates(tmp_path):
    """The shuffled residuals must be adjusted for the condition again: noise gave p <= 0.05 in 16% of the cases."""
    ws = Workspace.create(tmp_path / "ws_null", name="null")
    n, runs, hits_rda, hits_vp = 16, 60, 0, 0
    ids = [f"s{i}" for i in range(n)]
    cond = [f"z{i}" for i in range(6)]
    for i in range(runs):
        rng = np.random.default_rng(i)
        dist = squareform(pdist(rng.normal(size=(n, 4))))
        pd.DataFrame(dist, index=ids, columns=ids).to_csv(tmp_path / "d.tsv", sep="\t")
        meta = pd.DataFrame(rng.normal(size=(n, 7)), columns=["x", *cond])
        meta.insert(0, "sample", ids)
        meta.to_csv(tmp_path / "m.tsv", sep="\t", index=False)
        res = ordination.run_db_rda(
            ws, dist_path=tmp_path / "d.tsv", metadata_path=tmp_path / "m.tsv", constraints=["x"],
            condition=cond, permutations=39, seed=i,
        )
        hits_rda += res["p_value"] <= 0.05
        x = meta[["x"]].to_numpy() - meta["x"].mean()
        z = meta[cond].to_numpy() - meta[cond].to_numpy().mean(axis=0)
        perms = [rng.permutation(n) for _ in range(39)]
        hits_vp += varpart._partial_perm_test(ordination._gower_centered(dist), x, z, perms)["p_value"] <= 0.05
    assert hits_rda <= 7  # 3 expected
    assert hits_vp <= 7


def test_mantel_partial_mantel_and_procrustes(tmp_path, capsys):
    ws = Workspace.create(tmp_path / "ws_mt", name="ws_mt")
    rng = np.random.default_rng(77)

    n = 16
    samples = [f"S{i}" for i in range(n)]
    X = rng.normal(0.0, 1.0, size=(n, 3))
    # Rotated + scaled + slight noise version of X
    theta = 0.7
    rot = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    Y = 2.0 * (X @ rot) + rng.normal(0.0, 0.15, size=(n, 3))
    Z = rng.normal(0.0, 1.0, size=(n, 3))  # independent control distance

    da = _write_dist(tmp_path / "da.tsv", samples, squareform(pdist(X)))
    db = _write_dist(tmp_path / "db.tsv", samples, squareform(pdist(Y)))
    dc = _write_dist(tmp_path / "dc.tsv", samples, squareform(pdist(Z)))

    r1 = ordination.run_mantel(
        ws, dist_a_path=da, dist_b_path=db, method="spearman", permutations=99, seed=42
    )
    r2 = ordination.run_mantel(
        ws, dist_a_path=da, dist_b_path=db, method="spearman", permutations=99, seed=42
    )
    assert r1["mantel_r"] == r2["mantel_r"] > 0.85
    assert r1["p_value_two_sided"] == r2["p_value_two_sided"] <= 0.05
    assert r1["procrustes"]["M2"] < 0.15
    assert r1["procrustes"]["procrustes_r"] > 0.9
    assert r1["procrustes"]["p_value"] <= 0.05

    # Partial Mantel via CLI
    rc = main(
        [
            "--workspace",
            str(ws.root),
            "mantel",
            "--dist-a",
            str(da),
            "--dist-b",
            str(db),
            "--control-dist",
            str(dc),
            "--method",
            "pearson",
            "--permutations",
            "49",
            "--seed",
            "12",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "partial_mantel (" in out
    assert main(["--workspace", str(ws.root), "show", "mantel"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["mantel"]["test_type"] == "partial_mantel"
    assert shown["mantel"]["mantel_r"] > 0.85
    assert ws.ledger.verify().ok is True


def test_longitudinal_paired_and_multitimepoint_with_beta_volatility(tmp_path, capsys):
    ws = Workspace.create(tmp_path / "ws_lg", name="ws_lg")
    rng = np.random.default_rng(55)

    # 1. Paired design (T0 -> T1) with 12 complete subjects (6 ctrl, 6 trt) + 1 incomplete subject
    meta_rows = []
    metric_rows = []
    for i in range(12):
        subj = f"SUBJ_{i:02d}"
        grp = "ctrl" if i < 6 else "trt"
        base_shannon = 2.0 + rng.normal(0, 0.15)
        shift = 0.05 if grp == "ctrl" else 1.2
        for tp, val in (("T0", base_shannon), ("T1", base_shannon + shift + rng.normal(0, 0.05))):
            sid = f"{subj}_{tp}"
            meta_rows.append({"sample": sid, "subject": subj, "time": tp, "arm": grp})
            metric_rows.append(
                {
                    "sample": sid,
                    "shannon": val,
                    "constant_metric": 1.0,
                }
            )
    # Add 1 incomplete subject (only T0)
    meta_rows.append({"sample": "SUBJ_INC_T0", "subject": "SUBJ_INC", "time": "T0", "arm": "ctrl"})
    metric_rows.append({"sample": "SUBJ_INC_T0", "shannon": 2.1, "constant_metric": 1.0})

    meta_2 = tmp_path / "meta_paired.tsv"
    pd.DataFrame(meta_rows).to_csv(meta_2, sep="\t", index=False)
    met_2 = tmp_path / "alpha_paired.tsv"
    pd.DataFrame(metric_rows).to_csv(met_2, sep="\t", index=False)

    res_paired = longitudinal.run_longitudinal(
        ws,
        metadata_path=meta_2,
        subject_col="subject",
        time_col="time",
        time_order=["T0", "T1"],
        metrics_path=met_2,
        group_col="arm",
    )
    assert res_paired["design"] == "paired"
    assert res_paired["complete_subjects_count"] == 12
    assert res_paired["incomplete_subjects_dropped_count"] == 1
    assert res_paired["incomplete_subjects_dropped"] == ["SUBJ_INC"]
    by_t = {r["target"]: r for r in res_paired["results"]}
    assert by_t["shannon"]["test"] == "wilcoxon_signed_rank"
    assert by_t["shannon"]["p_value"] <= 0.05
    assert by_t["shannon"]["delta_group_p_value"] <= 0.05  # trt shifts much more than ctrl!
    assert by_t["constant_metric"]["p_value"] == 1.0

    # 2. 3-timepoint longitudinal design (T0 -> T1 -> T2) + beta volatility distance matrix via CLI
    meta3_rows = []
    met3_rows = []
    sids_all = []
    coords = []
    for i in range(10):
        subj = f"P_{i:02d}"
        grp = "stable" if i < 5 else "volatile"
        base = 2.0 + 0.1 * i
        for t_idx, tp in enumerate(("T0", "T1", "T2")):
            sid = f"{subj}_{tp}"
            sids_all.append(sid)
            meta3_rows.append({"sample": sid, "subject": subj, "time": tp, "arm": grp})
            met3_rows.append({"sample": sid, "shannon": base + 0.6 * t_idx + rng.normal(0, 0.05)})
            step_scale = 0.05 if grp == "stable" else 2.5
            coords.append([i * 0.1 + t_idx * step_scale, rng.normal(0, 0.05)])

    meta_3 = tmp_path / "meta_3t.tsv"
    pd.DataFrame(meta3_rows).to_csv(meta_3, sep="\t", index=False)
    met_3 = tmp_path / "alpha_3t.tsv"
    pd.DataFrame(met3_rows).to_csv(met_3, sep="\t", index=False)
    dist_3 = _write_dist(tmp_path / "dist_3t.tsv", sids_all, squareform(pdist(np.array(coords))))

    rc = main(
        [
            "--workspace",
            str(ws.root),
            "longitudinal",
            "--metadata",
            str(meta_3),
            "--subject-col",
            "subject",
            "--time-col",
            "time",
            "--time-order",
            "T0,T1,T2",
            "--metrics-tsv",
            str(met_3),
            "--dist",
            str(dist_3),
            "--group-col",
            "arm",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "longitudinal (longitudinal" in out
    for word in OPINION_WORDS:
        assert not re.search(rf"\b{word}\b", out.lower())

    assert main(["--workspace", str(ws.root), "show", "longitudinal"]) == 0
    shown = json.loads(capsys.readouterr().out)["longitudinal"]
    assert shown["results"][0]["test"] == "friedman"
    assert shown["results"][0]["kendall_w"] > 0.7
    assert shown["results"][0]["p_value"] <= 0.01
    assert shown["beta_volatility"]["group_comparison"]["p_value"] <= 0.05

    # HTML report renders db_rda/mantel/longitudinal cleanly
    html_text, _ = report.render_report_html(ws)
    assert "Paired &amp; longitudinal analysis" in html_text
    assert ws.ledger.verify().ok is True

    # Refusal: duplicate (subject, timepoint)
    dup_df = pd.DataFrame(meta_rows + [meta_rows[0]])
    dup_df.iloc[-1, dup_df.columns.get_loc("sample")] = "DUP_SAMPLE"
    dup_path = tmp_path / "dup_meta.tsv"
    dup_df.to_csv(dup_path, sep="\t", index=False)
    with_dup = tmp_path / "alpha_dup.tsv"
    pd.DataFrame(metric_rows + [{**metric_rows[0], "sample": "DUP_SAMPLE"}]).to_csv(with_dup, sep="\t", index=False)
    common = {"metadata_path": dup_path, "subject_col": "subject", "time_col": "time", "time_order": ["T0", "T1"]}
    with pytest.raises(longitudinal.LongitudinalRefused, match="duplicadas"):
        longitudinal.run_longitudinal(ws, metrics_path=with_dup, **common)
    # Without data, the second sample of that day has nothing to be confused with
    assert longitudinal.run_longitudinal(ws, metrics_path=met_2, **common)["complete_subjects_count"] == 12
