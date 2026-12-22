"""Unit and CLI tests for Procrustes superimposition & PROTEST (`amplisentinel procrustes`)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import procrustes as scipy_procrustes
from scipy.spatial.distance import pdist, squareform

from amplisentinel import cli, procrustes, queries
from amplisentinel.mcp_server import build_server
from amplisentinel.workspace import Workspace
from tests._opinion import assert_no_opinion

OPINION_WORDS = (
    "good",
    "bad",
    "suspicious",
    "expected",
    "recommend",
    "should",
    "bom",
    "ruim",
    "suspeito",
    "recomenda",
    "significativo",
    "significant",
)


def _ws(tmp_path: Path, name: str = "ws_proc") -> Workspace:
    ws_dir = tmp_path / name
    assert cli.main(["new", str(ws_dir), "--name", name]) == 0
    return Workspace.open(ws_dir)


def _rotation_3d(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


# ---------------------------------------------------------------------------
# 1. Mathematical exactness against scipy.spatial.procrustes & known rotation
# ---------------------------------------------------------------------------


def test_compute_procrustes_matches_scipy_and_recovers_exact_similarity() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(loc=[2.0, -1.0, 0.5], scale=1.5, size=(20, 3))
    R_true = _rotation_3d(0.85)
    # Exact similarity transform: Y = (X @ R_true.T) / 2.5 + translation
    Y_exact = (X @ R_true.T) / 2.5 + np.array([10.0, -5.0, 3.0])

    fit_sym = procrustes.compute_procrustes(X, Y_exact, symmetric=True)
    assert fit_sym["m2"] == pytest.approx(0.0, abs=1e-12)
    assert fit_sym["correlation_r"] == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(fit_sym["residuals"], 0.0, atol=1e-11)

    # Asymmetric preserves target X scale and recovers scale ~ 2.5
    fit_asym = procrustes.compute_procrustes(X, Y_exact, symmetric=False)
    assert fit_asym["m2"] == pytest.approx(0.0, abs=1e-12)
    assert fit_asym["scale"] == pytest.approx(2.5, abs=1e-10)
    np.testing.assert_allclose(fit_asym["rotated_coords"], X, atol=1e-10)

    # Noisy case matches scipy.spatial.procrustes disparity (M2) and residual sum of squares
    Y_noisy = Y_exact + rng.normal(scale=0.35, size=X.shape)
    mtx1, mtx2, disp = scipy_procrustes(X, Y_noisy)
    fit_noisy = procrustes.compute_procrustes(X, Y_noisy, symmetric=True)
    assert fit_noisy["m2"] == pytest.approx(disp, abs=1e-12)
    assert fit_noisy["correlation_r"] == pytest.approx(np.sqrt(1.0 - disp), abs=1e-12)
    assert float(np.sum(fit_noisy["residuals"] ** 2)) == pytest.approx(disp, abs=1e-12)
    np.testing.assert_allclose(fit_noisy["target_coords"], mtx1, atol=1e-12)
    np.testing.assert_allclose(fit_noisy["rotated_coords"], mtx2, atol=1e-12)

    # Different column widths zero-padded cleanly (3D vs 2D)
    fit_pad = procrustes.compute_procrustes(X, Y_noisy[:, :2], symmetric=True)
    assert fit_pad["axes_used"] == 3
    assert 0.0 <= fit_pad["m2"] <= 1.0


# ---------------------------------------------------------------------------
# 2. Auto-detection of distance matrices vs ordinations, symmetric & asymmetric
# ---------------------------------------------------------------------------


def test_procrustes_distance_and_ordination_modes_and_determinism(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_modes")
    rng = np.random.default_rng(42)
    n = 24
    samples = [f"S{i:02d}" for i in range(n)]
    X = rng.normal(size=(n, 3))
    Y_concordant = (X @ _rotation_3d(1.1)) * 1.8 + rng.normal(scale=0.25, size=(n, 3))
    Y_indep = rng.normal(size=(n, 3))

    ord_a = tmp_path / "ord_a.tsv"
    ord_b = tmp_path / "ord_b.tsv"
    ord_indep = tmp_path / "ord_indep.tsv"
    pd.DataFrame(X, index=samples, columns=["PC1", "PC2", "PC3"]).to_csv(ord_a, sep="\t")
    pd.DataFrame(Y_concordant, index=samples, columns=["PC1", "PC2", "PC3"]).to_csv(ord_b, sep="\t")
    pd.DataFrame(Y_indep, index=samples, columns=["PC1", "PC2", "PC3"]).to_csv(ord_indep, sep="\t")

    dist_a = tmp_path / "dist_a.tsv"
    dist_b = tmp_path / "dist_b.tsv"
    pd.DataFrame(squareform(pdist(X)), index=samples, columns=samples).to_csv(dist_a, sep="\t")
    pd.DataFrame(squareform(pdist(Y_concordant)), index=samples, columns=samples).to_csv(dist_b, sep="\t")

    meta_path = tmp_path / "meta.tsv"
    pd.DataFrame({"sample": samples, "study": [f"P{i % 3}" for i in range(n)]}).to_csv(
        meta_path, sep="\t", index=False
    )

    # Concordant ordinations (symmetric + stratified PROTEST + determinism)
    r1 = procrustes.run_procrustes(
        ws,
        input_a_path=ord_a,
        input_b_path=ord_b,
        axes=3,
        symmetric=True,
        permutations=199,
        metadata_path=meta_path,
        strata_col="study",
        seed=55,
        prefix="procrustes_a",
    )
    r2 = procrustes.run_procrustes(
        ws,
        input_a_path=ord_a,
        input_b_path=ord_b,
        axes=3,
        symmetric=True,
        permutations=199,
        metadata_path=meta_path,
        strata_col="study",
        seed=55,
        prefix="procrustes_b",
    )
    assert r1["input_a_kind"] == "ordination" and r1["input_b_kind"] == "ordination"
    assert r1["correlation_r"] > 0.90
    assert r1["m2"] < 0.20
    assert r1["p_value"] <= 0.05
    assert r1["residuals_table"]["sha256"] == r2["residuals_table"]["sha256"]
    assert r1["p_value"] == r2["p_value"]

    # Independent ordinations have high M2 and non-extreme p-value
    r_ind = procrustes.run_procrustes(
        ws,
        input_a_path=ord_a,
        input_b_path=ord_indep,
        axes=3,
        permutations=199,
        seed=55,
        prefix="procrustes_indep",
    )
    assert r_ind["m2"] > 0.5
    assert r_ind["p_value"] > 0.05

    # Distance matrices auto-detected and converted via PCoA (asymmetric mode)
    r_dist = procrustes.run_procrustes(
        ws,
        input_a_path=dist_a,
        input_b_path=dist_b,
        input_kind="auto",
        axes=3,
        symmetric=False,
        permutations=99,
        seed=42,
        prefix="procrustes_dist",
    )
    assert r_dist["input_a_kind"] == "distance" and r_dist["input_b_kind"] == "distance"
    assert r_dist["symmetric"] is False
    assert r_dist["pcoa_a_proportion_explained"] is not None
    assert r_dist["correlation_r"] > 0.90
    assert r_dist["p_value"] <= 0.05

    res_df = pd.read_csv(r_dist["residuals_table"]["path"], sep="\t")
    assert list(res_df.columns) == [
        "sample_id",
        "residual",
        "target_axis1",
        "target_axis2",
        "target_axis3",
        "rotated_axis1",
        "rotated_axis2",
        "rotated_axis3",
    ]
    assert len(res_df) == n
    assert ws.ledger.verify().ok
    assert_no_opinion(json.dumps(r1, ensure_ascii=False), OPINION_WORDS)
    assert_no_opinion(json.dumps(r_dist, ensure_ascii=False), OPINION_WORDS)


# ---------------------------------------------------------------------------
# 3. CLI, show, bioinfo_catalog, MCP, and strict refusals
# ---------------------------------------------------------------------------


def test_procrustes_cli_show_mcp_and_refusals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = _ws(tmp_path, "ws_cli")
    rng = np.random.default_rng(7)
    samples = [f"S{i:02d}" for i in range(12)]
    X = rng.normal(size=(12, 3))
    Y = X @ _rotation_3d(0.5) + rng.normal(scale=0.1, size=(12, 3))

    ord_a = tmp_path / "a.tsv"
    ord_b = tmp_path / "b.tsv"
    pd.DataFrame(X, index=samples, columns=["A1", "A2", "A3"]).to_csv(ord_a, sep="\t")
    pd.DataFrame(Y, index=samples, columns=["B1", "B2", "B3"]).to_csv(ord_b, sep="\t")

    rc = cli.main(
        [
            "-w",
            str(ws.root),
            "procrustes",
            "--input-a",
            str(ord_a),
            "--input-b",
            str(ord_b),
            "--permutations",
            "49",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "procrustes (simétrico" in out
    assert_no_opinion(out, OPINION_WORDS)

    capsys.readouterr()
    assert cli.main(["-w", str(ws.root), "show", "procrustes"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["procrustes"]["method"] == "procrustes_protest"

    cat = queries.bioinfo_catalog(ws)
    assert cat["counts_by_kind"].get("procrustes", 0) == 1

    srv = build_server(ws)

    async def _call() -> dict:
        r = await srv.call_tool("procrustes_report", {})
        return json.loads(r.content[0].text)

    mcp_out = asyncio.run(_call())
    assert mcp_out["procrustes"]["samples_used"] == 12
    assert_no_opinion(json.dumps(mcp_out, ensure_ascii=False), OPINION_WORDS)

    # Strict refusals
    latin = tmp_path / "latin.tsv"
    latin.write_bytes("sample\tA1\tA2\nSção\t1\t2\n".encode("latin-1"))
    with pytest.raises(procrustes.ProcrustesRefused, match="não está em UTF-8") as exc_info:
        procrustes.run_procrustes(ws, input_a_path=latin, input_b_path=ord_b, permutations=19)
    assert_no_opinion(str(exc_info.value), OPINION_WORDS)

    nan_ord = tmp_path / "nan.tsv"
    pd.DataFrame(
        [[1.0, float("nan")], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]],
        index=samples[:4],
        columns=["A1", "A2"],
    ).to_csv(nan_ord, sep="\t")
    with pytest.raises(procrustes.ProcrustesRefused, match="NaN ou infinito"):
        procrustes.run_procrustes(ws, input_a_path=nan_ord, input_b_path=ord_b, permutations=19)

    for kw in (
        {"input_kind": "unknown"},
        {"axes": 1},
        {"permutations": 5},
        {"strata_col": "study"},  # missing metadata_path
        {"prefix": "../escape"},
    ):
        with pytest.raises(procrustes.ProcrustesRefused) as exc_info:
            procrustes.run_procrustes(ws, input_a_path=ord_a, input_b_path=ord_b, **kw)
        assert_no_opinion(str(exc_info.value), OPINION_WORDS)

    capsys.readouterr()
    rc_bad = cli.main(
        [
            "-w",
            str(ws.root),
            "procrustes",
            "--input-a",
            str(ord_a),
            "--input-b",
            str(ord_b),
            "--axes",
            "1",
        ]
    )
    err = capsys.readouterr().err
    assert rc_bad == 2
    assert err.startswith("recusado:")
    assert "Traceback" not in err
    assert_no_opinion(err, OPINION_WORDS)
    assert ws.ledger.verify().ok
