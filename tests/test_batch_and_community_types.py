"""Tests for `batch-audit` and `community-types` bioinformatics modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amplisentinel import batch_audit, bundle, cli, community_types, report
from amplisentinel import queries as q
from amplisentinel.workspace import Workspace


def _init_ws(tmp_path: Path, name: str = "bc_test") -> Workspace:
    ws_dir = tmp_path / name
    assert cli.main(["new", str(ws_dir), "--name", name]) == 0
    return Workspace.open(ws_dir)


def _write_tsv(path: Path, df: pd.DataFrame, *, index: bool = True) -> Path:
    df.to_csv(path, sep="\t", index=index)
    return path


def test_batch_audit_detects_strong_batch_and_verifies_clr_centering(tmp_path: Path, capsys) -> None:
    ws = _init_ws(tmp_path, "batch_ws")
    rng = np.random.default_rng(77)

    # 24 samples across 3 studies, balanced across 2 biological targets (control vs treated)
    samples = []
    batches = []
    targets = []
    rows = []
    n_taxa = 15
    for b_idx, b_name in enumerate(["StudyA", "StudyB", "StudyC"]):
        for t_idx, t_name in enumerate(["control", "treated"]):
            for rep in range(4):
                sid = f"{b_name}_{t_name}_{rep+1}"
                samples.append(sid)
                batches.append(b_name)
                targets.append(t_name)
                base = np.full(n_taxa, 100.0)
                # Strong batch effect on first 6 taxa
                base[b_idx * 2 : b_idx * 2 + 2] *= 15.0
                # Biological signal on taxa 8..11
                if t_name == "treated":
                    base[8:12] *= 5.0
                counts = rng.poisson(base) + 1
                rows.append(counts)

    counts_df = pd.DataFrame(rows, index=samples, columns=[f"T{i+1}" for i in range(n_taxa)]).T
    counts_df.index.name = "ASV_ID"
    tbl = _write_tsv(ws.root / "counts.tsv", counts_df)
    meta_df = pd.DataFrame({"sample": samples, "study": batches, "treatment": targets})
    meta = _write_tsv(ws.root / "meta.tsv", meta_df, index=False)

    rc = cli.main(
        [
            "-w",
            str(ws.root),
            "batch-audit",
            "--table",
            str(tbl),
            "--metadata",
            str(meta),
            "--batch-col",
            "study",
            "--target-col",
            "treatment",
            "--adjust",
            "clr_center",
            "--permutations",
            "99",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "batch-audit" in out
    assert "after (clr_center)" in out

    rep = q.batch_audit_report(ws)["batch_audit"]
    assert rep["batches_count"] == 3
    assert rep["confounding"]["cramers_v"] == pytest.approx(0.0, abs=1e-6)
    assert rep["confounding"]["single_class_batches_count"] == 0

    # Before adjustment: strong batch R2, positive silhouette, high kBET rejection
    assert rep["before"]["permanova_batch"]["R2"] > 0.4
    assert rep["before"]["permanova_batch"]["p_value"] <= 0.02
    assert rep["before"]["silhouette_batch"] > 0.2
    assert rep["before"]["kbet_local_mixing"]["rejection_rate"] > 0.5

    # After clr_center: batch R2 drops near zero while biological target signal is preserved/enhanced
    assert rep["after"]["permanova_batch"]["R2"] < 1e-6
    assert rep["before_vs_after"]["r2_batch_delta"] < -0.4
    assert rep["after"]["permanova_target"]["R2"] > rep["before"]["permanova_target"]["R2"]
    assert rep["after"]["permanova_target"]["p_value"] <= 0.02

    # Determinism check
    res2 = batch_audit.run_batch_audit(
        ws,
        tbl,
        meta,
        batch_col="study",
        target_col="treatment",
        adjust="clr_center",
        permutations=99,
        seed=42,
        prefix="batch_audit_rep2",
    )
    assert res2["before"]["permanova_batch"] == rep["before"]["permanova_batch"]
    assert res2["after"]["permanova_target"] == rep["after"]["permanova_target"]

    # HTML report & RO-Crate citation
    html_text, _ = report.render_report_html(ws, generated_at="2026-12-20T00:00:00Z")
    assert "Batch-effect &amp; CLR adjustment audit" in html_text
    assert "PC variance explained by batch" in html_text
    bres = bundle.create_bundle(ws)
    assert "buttner2019kbet" in bres["citations_keys"]
    assert ws.ledger.verify().ok


def test_batch_audit_detects_confounded_single_class_batches_and_refusals(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path, "batch_conf")
    df = pd.DataFrame(
        {
            "S1": [100, 10, 50],
            "S2": [110, 12, 48],
            "S3": [15, 120, 45],
            "S4": [18, 130, 52],
        },
        index=["F1", "F2", "F3"],
    )
    tbl = _write_tsv(ws.root / "c.tsv", df)
    meta = _write_tsv(
        ws.root / "m.tsv",
        pd.DataFrame(
            {
                "sample": ["S1", "S2", "S3", "S4"],
                "study": ["B1", "B1", "B2", "B2"],
                "target": ["case", "case", "ctrl", "ctrl"],
                "single": ["X", "X", "X", "X"],
            }
        ),
        index=False,
    )
    res = batch_audit.run_batch_audit(
        ws, tbl, meta, batch_col="study", target_col="target", adjust="clr_zscore", permutations=19, seed=7
    )
    assert res["confounding"]["cramers_v"] == pytest.approx(1.0)
    assert res["confounding"]["single_class_batches_count"] == 2

    with pytest.raises(batch_audit.BatchAuditRefused):
        batch_audit.run_batch_audit(ws, tbl, meta, batch_col="single")
    with pytest.raises(batch_audit.BatchAuditRefused):
        batch_audit.run_batch_audit(ws, tbl, meta, batch_col="missing_col")


def test_community_types_recovers_three_distinct_enterotypes_and_stability(tmp_path: Path, capsys) -> None:
    ws = _init_ws(tmp_path, "cst_ws")
    rng = np.random.default_rng(2026)

    # 30 samples cleanly split into 3 distinct enterotypes (10 each)
    samples = []
    true_groups = []
    mat_rows = []
    archetypes = [
        np.array([700, 50, 50, 40, 40, 30, 30, 20, 20, 20], dtype=float),
        np.array([50, 700, 50, 40, 40, 30, 30, 20, 20, 20], dtype=float),
        np.array([50, 50, 700, 40, 40, 30, 30, 20, 20, 20], dtype=float),
    ]
    for g_idx, arch in enumerate(archetypes):
        for r in range(10):
            samples.append(f"E{g_idx+1}_{r+1:02d}")
            true_groups.append(f"Type{g_idx+1}")
            mat_rows.append(rng.poisson(arch) + 1)

    taxa = [f"Tax{i+1}" for i in range(10)]
    counts_df = pd.DataFrame(mat_rows, index=samples, columns=taxa).T
    counts_df.index.name = "ASV_ID"
    tbl = _write_tsv(ws.root / "cst_counts.tsv", counts_df)
    meta = _write_tsv(
        ws.root / "cst_meta.tsv",
        pd.DataFrame({"sample": samples, "true_type": true_groups}),
        index=False,
    )

    rc = cli.main(
        [
            "-w",
            str(ws.root),
            "community-types",
            "--table",
            str(tbl),
            "--metric",
            "jsd",
            "--method",
            "both",
            "--k-range",
            "2..4",
            "--bootstraps",
            "20",
            "--ps-splits",
            "8",
            "--metadata",
            str(meta),
            "--group-col",
            "true_type",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "community-types" in out
    assert "pam k=3:" in out
    assert "ward k=3:" in out

    rep = q.community_types_report(ws)["community_types"]
    assert rep["k_values"] == [2, 3, 4]
    by_mk = {(r["method"], r["k"]): r for r in rep["k_evaluations"]}
    pam3 = by_mk[("pam", 3)]
    pam2 = by_mk[("pam", 2)]
    # k=3 should have higher silhouette, prediction strength near 1, bootstrap ARI near 1, and metadata ARI=1
    assert pam3["silhouette_mean"] > pam2["silhouette_mean"]
    assert pam3["silhouette_mean"] > 0.6
    assert pam3["prediction_strength_mean"] > 0.9
    assert pam3["bootstrap_ari_mean"] > 0.95
    assert pam3["metadata_association"]["adjusted_rand_index"] == pytest.approx(1.0)

    # PAM and Ward should agree completely at k=3
    cross = {r["k"]: r["pam_vs_ward_ari"] for r in rep["cross_method_ari"]}
    assert cross[3] == pytest.approx(1.0)

    # Drivers TSV identifies Tax1, Tax2, Tax3 as rank-1 drivers at k=3
    drv = pd.read_csv(rep["artifacts"]["drivers_tsv"]["path"], sep="\t")
    pam3_top = set(drv[(drv["method"] == "pam") & (drv["k"] == 3) & (drv["rank"] == 1)]["feature_id"])
    assert pam3_top == {"Tax1", "Tax2", "Tax3"}

    # Determinism check
    res2 = community_types.run_community_types(
        ws,
        table_path=tbl,
        metric="jsd",
        method="both",
        k_range="2..4",
        bootstraps=20,
        ps_splits=8,
        metadata_path=meta,
        group_col="true_type",
        seed=42,
        prefix="community_types_rep2",
    )
    assert res2["k_evaluations"] == rep["k_evaluations"]

    # HTML report & RO-Crate citation
    html_text, _ = report.render_report_html(ws, generated_at="2026-12-20T00:00:00Z")
    assert "Community typing &amp; stability audit" in html_text
    assert "Mean silhouette width by k" in html_text
    bres = bundle.create_bundle(ws)
    assert "koren2013enterotypes" in bres["citations_keys"]
    assert ws.ledger.verify().ok


def test_community_types_precomputed_dist_and_refusals(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path, "cst_dist")
    # 6 samples in 2 tight pairs/triples
    dmat = np.array(
        [
            [0.0, 0.1, 0.1, 0.9, 0.9, 0.9],
            [0.1, 0.0, 0.1, 0.9, 0.9, 0.9],
            [0.1, 0.1, 0.0, 0.9, 0.9, 0.9],
            [0.9, 0.9, 0.9, 0.0, 0.1, 0.1],
            [0.9, 0.9, 0.9, 0.1, 0.0, 0.1],
            [0.9, 0.9, 0.9, 0.1, 0.1, 0.0],
        ]
    )
    ddf = pd.DataFrame(dmat, index=[f"S{i}" for i in range(1, 7)], columns=[f"S{i}" for i in range(1, 7)])
    dp = _write_tsv(ws.root / "dist.tsv", ddf)

    res = community_types.run_community_types(
        ws, dist_path=dp, method="average", k_range="2,3", bootstraps=10, ps_splits=4, seed=11
    )
    assert res["source"]["kind"] == "distance_matrix"
    k2 = res["k_evaluations"][0]
    assert k2["k"] == 2
    assert k2["silhouette_mean"] > 0.8

    with pytest.raises(community_types.CommunityTypesRefused):
        community_types.run_community_types(ws, dist_path=dp, table_path=dp)
    with pytest.raises(community_types.CommunityTypesRefused):
        community_types.run_community_types(ws, dist_path=dp, k_range="2..6")  # k == n_samples
    with pytest.raises(community_types.CommunityTypesRefused):
        community_types.run_community_types(ws, dist_path=dp, k_range="1..2")
