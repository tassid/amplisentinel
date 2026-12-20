"""Tests for multivariate homogeneity of group dispersions (PERMDISP)."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amplisentinel import permdisp
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace


def _write_dispersion_inputs(tmp_path: Path) -> tuple[Path, Path]:
    # Group A: tightly clustered samples; Group B: widely dispersed samples across two studies
    table = tmp_path / "table.tsv"
    table.write_text(
        "ASV_ID\tS1\tS2\tS3\tS4\tS5\tS6\tS7\tS8\tS9\tS10\tS11\tS12\n"
        "asv1\t100\t98\t102\t99\t101\t97\t100\t10\t0\t90\t5\t50\n"
        "asv2\t50\t51\t49\t50\t52\t48\t0\t100\t5\t5\t95\t10\n"
        "asv3\t20\t21\t19\t20\t19\t21\t5\t0\t100\t10\t10\t90\n",
        encoding="utf-8",
    )
    meta = tmp_path / "meta.tsv"
    meta.write_text(
        "sample\tstudy\tdiagnosis\n"
        "S1\tP1\tcontrol\n"
        "S2\tP1\tcontrol\n"
        "S3\tP1\tcontrol\n"
        "S4\tP2\tcontrol\n"
        "S5\tP2\tcontrol\n"
        "S6\tP2\tcontrol\n"
        "S7\tP1\tcase\n"
        "S8\tP1\tcase\n"
        "S9\tP1\tcase\n"
        "S10\tP2\tcase\n"
        "S11\tP2\tcase\n"
        "S12\tP2\tcase\n",
        encoding="utf-8",
    )
    return table, meta


def test_permdisp_detects_dispersion_difference_and_is_deterministic(tmp_path):
    table, meta = _write_dispersion_inputs(tmp_path)
    ws1 = Workspace.create(tmp_path / "ws1", name="t")
    ws2 = Workspace.create(tmp_path / "ws2", name="t")

    r1 = permdisp.run_permdisp(
        ws1,
        metadata_path=meta,
        table_path=table,
        group_col="diagnosis",
        strata_col="study",
        center="median",
        permutations=199,
        seed=42,
    )
    r2 = permdisp.run_permdisp(
        ws2,
        metadata_path=meta,
        table_path=table,
        group_col="diagnosis",
        strata_col="study",
        center="median",
        permutations=199,
        seed=42,
    )

    assert r1["F_statistic"] == r2["F_statistic"]
    assert r1["p_value"] == r2["p_value"]
    assert r1["groups"]["case"]["mean_distance"] > r1["groups"]["control"]["mean_distance"] * 5
    assert r1["F_statistic"] > 10.0
    assert r1["p_value"] < 0.05
    assert r1["strata_col"] == "study"
    assert r1["strata_counts"] == {"P1": 6, "P2": 6}
    assert Path(r1["distances_table"]["path"]).exists()

    raw = (ws1.metrics_dir / "permdisp.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert ws1.ledger.entries()[-1]["event"] == "permdisp_metrics"
    assert ws1.ledger.verify().ok


def test_permdisp_centroid_bias_adjust_and_pairwise_3_groups(tmp_path):
    ids = [f"S{i}" for i in range(1, 10)]
    # 3 groups: A tight, B medium, C dispersed
    coords = np.array([
        [0.0, 0.0], [0.05, 0.0], [0.0, 0.05],
        [5.0, 0.0], [5.5, 0.2], [4.6, -0.3],
        [10.0, 0.0], [13.0, 2.0], [7.0, -2.5],
    ])
    D = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    meta = pd.DataFrame(
        {"grp": ["A", "A", "A", "B", "B", "B", "C", "C", "C"]},
        index=ids,
    )

    r_no_adj = permdisp.compute_permdisp(
        D, ids, meta, "grp", center="centroid", bias_adjust=False, pairwise=True, permutations=99, seed=7
    )
    r_adj = permdisp.compute_permdisp(
        D, ids, meta, "grp", center="centroid", bias_adjust=True, pairwise=True, permutations=99, seed=7
    )

    assert r_adj["groups"]["C"]["mean_distance"] > r_no_adj["groups"]["C"]["mean_distance"]
    assert len(r_adj["pairwise"]) == 3
    for pair in r_adj["pairwise"]:
        assert 0.0 < pair["p_value"] <= 1.0
        assert 0.0 < pair["p_adj_bh"] <= 1.0
        assert pair["p_adj_bh"] >= pair["p_value"] - 1e-6


def test_permdisp_handles_negative_eigenvalues_and_missing_values():
    # Non-Euclidean matrix that violates triangle inequality -> negative Gower eigenvalues
    D = np.array([
        [0.0, 0.1, 0.1, 0.9, 0.9, 0.9, 0.5],
        [0.1, 0.0, 0.8, 0.9, 0.9, 0.9, 0.5],
        [0.1, 0.8, 0.0, 0.9, 0.9, 0.9, 0.5],
        [0.9, 0.9, 0.9, 0.0, 0.2, 0.2, 0.5],
        [0.9, 0.9, 0.9, 0.2, 0.0, 0.9, 0.5],
        [0.9, 0.9, 0.9, 0.2, 0.9, 0.0, 0.5],
        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0],
    ], dtype=float)
    ids = [f"S{i}" for i in range(1, 8)]
    meta = pd.DataFrame({"grp": ["A", "A", "A", "B", "B", "B", "NA"]}, index=ids)

    res = permdisp.compute_permdisp(D, ids, meta, "grp", center="centroid", permutations=49, seed=3)
    assert res["negative_axes"] > 0
    assert res["dropped_count"] == 1
    assert res["dropped_samples"] == ["S7"]
    assert all(row["distance_to_center"] >= 0.0 for row in res["sample_distances"])


def test_permdisp_refusals(tmp_path):
    table, meta = _write_dispersion_inputs(tmp_path)
    ws = Workspace.create(tmp_path / "ws_ref", name="t")
    with pytest.raises(permdisp.PermdispRefused):
        permdisp.run_permdisp(ws, metadata_path=meta, table_path=table, group_col="missing_col")
    with pytest.raises(permdisp.PermdispRefused):
        permdisp.run_permdisp(ws, metadata_path=meta, table_path=table, center="invalid")
    with pytest.raises(permdisp.PermdispRefused):
        permdisp.run_permdisp(ws, metadata_path=meta, table_path=table, permutations=0)


def test_cli_permdisp_and_show(tmp_path, capsys):
    table, meta = _write_dispersion_inputs(tmp_path)
    ws = Workspace.create(tmp_path / "ws_cli", name="t")
    assert main([
        "-w", str(ws.root),
        "permdisp",
        "--metadata", str(meta),
        "--table", str(table),
        "--group-col", "diagnosis",
        "--strata-col", "study",
        "--pairwise",
        "--permutations", "49",
        "--seed", "11",
    ]) == 0
    capsys.readouterr()
    assert main(["-w", str(ws.root), "show", "permdisp"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["permdisp"]["group_col"] == "diagnosis"
    assert shown["permdisp"]["strata_col"] == "study"
    assert len(shown["permdisp"]["pairwise"]) == 1
    assert main(["-w", str(ws.root), "verify"]) == 0
