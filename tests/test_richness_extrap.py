"""Unit and CLI tests for asymptotic richness, Hill iNEXT curves & accumulation (`richness-extrap`)."""

from __future__ import annotations

import asyncio
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amplisentinel import cli, queries, richness_extrap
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


def _ws(tmp_path: Path, name: str = "ws_rich") -> Workspace:
    ws_dir = tmp_path / name
    assert cli.main(["new", str(ws_dir), "--name", name]) == 0
    return Workspace.open(ws_dir)


# ---------------------------------------------------------------------------
# 1. Exact closed-form verification of Chao1, Chao1_bc, iChao1, ACE, Good's coverage
# ---------------------------------------------------------------------------


def test_sample_estimators_match_exact_formulas() -> None:
    # Hand-crafted vector:
    # f1=4, f2=2, f3=2, f4=1, plus two abundant taxa (20, 30) -> S_obs = 11, N = 68
    counts = np.array([1, 1, 1, 1, 2, 2, 3, 3, 4, 20, 30, 0, 0], dtype=int)
    est = richness_extrap.compute_sample_estimators(counts, rare_cutoff=10)

    assert est["reads"] == 68
    assert est["s_obs"] == 11
    assert est["f1"] == 4 and est["f2"] == 2 and est["f3"] == 2 and est["f4"] == 1
    assert est["goods_coverage"] == pytest.approx(1.0 - 4.0 / 68.0, abs=1e-6)
    # Chao1 = 11 + 16 / 4 = 15.0; Chao1_bc = 11 + 12 / 6 = 13.0
    assert est["chao1"] == pytest.approx(15.0, abs=1e-6)
    assert est["chao1_bc"] == pytest.approx(13.0, abs=1e-6)
    # iChao1 = 15 + (2 / 4) * max(4 - (2*2)/2, 0) = 15 + 0.5 * 2 = 16.0
    assert est["ichao1"] == pytest.approx(16.0, abs=1e-6)
    # ACE: S_abund=2, S_rare=9, N_rare=18, C_ace = 1 - 4/18 = 14/18
    # sum k(k-1) f_k = 2*1*2 + 3*2*2 + 4*3*1 = 4 + 12 + 12 = 28
    # gamma2 = max((9/(14/18)) * (28/(18*17)) - 1, 0) = max((162/14)*(28/306) - 1, 0) = max(324/306 - 1, 0) = 18/306
    c_ace = 14.0 / 18.0
    gamma2 = (9.0 / c_ace) * (28.0 / (18.0 * 17.0)) - 1.0
    ace_expected = 2.0 + (9.0 / c_ace) + (4.0 / c_ace) * gamma2
    assert est["ace"] == pytest.approx(ace_expected, abs=1e-5)
    assert est["ace_fallback"] is False

    # Edge case: all singletons -> ACE falls back to bias-corrected Chao1
    all_sing = np.array([1, 1, 1, 1], dtype=int)
    est_s = richness_extrap.compute_sample_estimators(all_sing)
    assert est_s["ace_fallback"] is True
    assert est_s["ace"] == est_s["chao1_bc"]

    # Edge case: all zeros
    est_z = richness_extrap.compute_sample_estimators(np.zeros(5, dtype=int))
    assert est_z["reads"] == 0 and est_z["chao1"] == 0.0 and est_z["goods_coverage"] == 0.0


# ---------------------------------------------------------------------------
# 2. Hill iNEXT monotonicity & ordering (q0 >= q1 >= q2), Mao Tau accumulation
# ---------------------------------------------------------------------------


def test_hill_curve_and_accumulation_invariants() -> None:
    rng = np.random.default_rng(17)
    counts = np.array([1] * 8 + [2] * 4 + [3] * 3 + [5, 8, 12, 25, 40, 80], dtype=int)
    curve = richness_extrap.compute_hill_ie_curve(counts, steps=8, extrap_factor=2.0)
    assert len(curve) >= 10
    obs = [r for r in curve if r["method"] == "observed"]
    assert len(obs) == 1
    assert obs[0]["size_m"] == int(counts.sum())
    assert obs[0]["hill_q0"] == pytest.approx(float(counts.size), abs=1e-6)

    # Monotonicity in size_m and Hill ordering q0 >= q1 >= q2 at every point
    for i, r in enumerate(curve):
        assert r["hill_q0"] >= r["hill_q1"] - 1e-6
        assert r["hill_q1"] >= r["hill_q2"] - 1e-6
        assert 0.0 <= r["coverage"] <= 1.0
        if i > 0:
            assert r["hill_q0"] >= curve[i - 1]["hill_q0"] - 1e-6
            assert r["coverage"] >= curve[i - 1]["coverage"] - 1e-6

    # Extrapolation end exceeds observed richness because singletons > 0
    assert curve[-1]["method"] == "extrapolated"
    assert curve[-1]["hill_q0"] > obs[0]["hill_q0"]

    # Accumulation curve: Mao Tau starts at mean sample richness, ends at total richness
    pres = rng.random(size=(40, 12)) < 0.35
    acc = richness_extrap.compute_accumulation_curve(pres, permutations=199, seed=42)
    assert len(acc) == 12
    assert acc[0]["mao_tau_mean"] == pytest.approx(float(pres.sum(axis=0).mean()), abs=1e-5)
    assert acc[-1]["mao_tau_mean"] == pytest.approx(float((pres.sum(axis=1) > 0).sum()), abs=1e-5)
    for row in acc:
        assert row["ci95_low"] <= row["perm_mean"] <= row["ci95_high"]
        # Permutation mean tracks Mao Tau closely
        assert abs(row["perm_mean"] - row["mao_tau_mean"]) < 1.5


def test_hill_curve_matches_inext_reference_values() -> None:
    # Values from the functions TD.m.est and Chat.Ind of iNEXT 3.0.2.
    x = np.array([1] * 300 + [2] + [400, 5000])
    curve = {r["size_m"]: r for r in richness_extrap.compute_hill_ie_curve(x, steps=4, extrap_factor=2.5)}
    reference = {
        1426: (0.9471239, 77.46397, 1.985601, 1.292028),
        4277: (0.9472993, 227.96388, 2.104801, 1.292204),
        5702: (0.9473869, 303.0, 2.137039, 1.292226),
        9978: (0.9476494, 527.41203, 2.216407, 1.292255),
        14255: (0.9479105, 750.75683, 2.286105, 1.292266),
    }
    for size, values in reference.items():
        got = [curve[size][k] for k in ("coverage", "hill_q0", "hill_q1", "hill_q2")]
        assert got == pytest.approx(values, rel=1e-6)


def test_hill_q1_does_not_jump_between_subsample_sizes() -> None:
    rng = np.random.default_rng(3)
    x = rng.multinomial(60_000, rng.dirichlet(np.full(1000, 0.05)))
    curve = [r["hill_q1"] for r in richness_extrap.compute_hill_ie_curve(x, steps=5)]
    observed = curve[5]
    assert curve[1] > 0.95 * observed  # 12 000 reads already carry most of the Shannon diversity
    assert all(b >= a for a, b in pairwise(curve))
    # 200 random draws of 12 000 reads agree with the exact expectation.
    draws = rng.multivariate_hypergeometric(x, 12_001, size=200)
    p = draws / 12_001
    entropy = -np.where(draws > 0, p * np.log(np.where(draws > 0, p, 1.0)), 0.0).sum(axis=1)
    assert np.log(curve[1]) == pytest.approx(entropy.mean(), abs=4 * entropy.std() / np.sqrt(200))


def test_ichao1_without_quadrupletons() -> None:
    est = richness_extrap.compute_sample_estimators(np.array([1] * 6 + [2] * 2 + [3] * 2 + [9]))
    # Chao1 = 11 + 36/4 = 20; f4 = 0 uses 1: + 2/4 * max(6 - 2*2/2, 0) = 22
    assert est["ichao1"] == pytest.approx(22.0)


# ---------------------------------------------------------------------------
# 3. End-to-end run, determinism, CLI, show, bioinfo_catalog, MCP, and refusals
# ---------------------------------------------------------------------------


def test_richness_extrap_cli_determinism_mcp_and_refusals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = _ws(tmp_path, "ws_re_cli")
    rng = np.random.default_rng(29)
    samples = [f"S{i:02d}" for i in range(10)]
    features = [f"ASV{i:02d}" for i in range(30)]
    mat = rng.poisson(rng.gamma(0.5, 6.0, len(features))[:, None], (len(features), len(samples)))
    table_path = tmp_path / "counts.tsv"
    pd.DataFrame(mat, index=features, columns=samples).to_csv(table_path, sep="\t")

    rc = cli.main(
        [
            "-w",
            str(ws.root),
            "richness-extrap",
            "--table",
            str(table_path),
            "--steps",
            "6",
            "--extrap-factor",
            "2.0",
            "--permutations",
            "49",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "richness-extrap (amostras=10" in out
    assert_no_opinion(out, OPINION_WORDS)

    # Repeat with same seed -> bit-for-bit identical TSV outputs
    r2 = richness_extrap.run_richness_extrap(
        ws,
        table_path=table_path,
        steps=6,
        extrap_factor=2.0,
        permutations=49,
        seed=42,
        prefix="richness_extrap_b",
    )
    shown_q = queries.richness_extrap_report(ws)["richness_extrap"]
    for art_key in ("samples_table", "hill_curve_table", "accumulation_table"):
        assert r2["artifacts"][art_key]["sha256"] == shown_q["artifacts"][art_key]["sha256"]

    # `show richness-extrap`, `bioinfo_catalog`, and MCP `richness_extrap_report`
    capsys.readouterr()
    assert cli.main(["-w", str(ws.root), "show", "richness-extrap"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["richness_extrap"]["samples_count"] == 10

    cat = queries.bioinfo_catalog(ws)
    assert cat["counts_by_kind"].get("richness_extrap", 0) == 2

    srv = build_server(ws)

    async def _call() -> dict:
        r = await srv.call_tool("richness_extrap_report", {})
        return json.loads(r.content[0].text)

    mcp_out = asyncio.run(_call())
    assert mcp_out["richness_extrap"]["method"] == "asymptotic_richness_hill_accumulation"
    assert_no_opinion(json.dumps(mcp_out, ensure_ascii=False), OPINION_WORDS)

    # Strict refusals: proportions, fractional counts, Latin-1, bad params
    prop_path = tmp_path / "props.tsv"
    pd.DataFrame(mat / np.maximum(mat.sum(axis=0, keepdims=True), 1), index=features, columns=samples).to_csv(
        prop_path, sep="\t"
    )
    with pytest.raises(richness_extrap.RichnessExtrapRefused, match="abundância relativa"):
        richness_extrap.run_richness_extrap(ws, table_path=prop_path)

    frac_path = tmp_path / "frac.tsv"
    pd.DataFrame(mat + 0.3, index=features, columns=samples).to_csv(frac_path, sep="\t")
    with pytest.raises(richness_extrap.RichnessExtrapRefused, match="fracionários"):
        richness_extrap.run_richness_extrap(ws, table_path=frac_path)

    latin = tmp_path / "latin.tsv"
    latin.write_bytes("feat\tSção\nF1\t10\n".encode("latin-1"))
    with pytest.raises(richness_extrap.RichnessExtrapRefused, match="não está em UTF-8") as exc_info:
        richness_extrap.run_richness_extrap(ws, table_path=latin)
    assert_no_opinion(str(exc_info.value), OPINION_WORDS)

    for kw in (
        {"rare_cutoff": 1},
        {"steps": 1},
        {"extrap_factor": 0.5},
        {"extrap_factor": float("nan")},
        {"permutations": 5},
        {"prefix": "../escape"},
    ):
        with pytest.raises(richness_extrap.RichnessExtrapRefused) as exc_info:
            richness_extrap.run_richness_extrap(ws, table_path=table_path, **kw)
        assert_no_opinion(str(exc_info.value), OPINION_WORDS)

    capsys.readouterr()
    rc_bad = cli.main(
        [
            "-w",
            str(ws.root),
            "richness-extrap",
            "--table",
            str(table_path),
            "--extrap-factor",
            "nan",
        ]
    )
    err = capsys.readouterr().err
    assert rc_bad == 2
    assert err.startswith("recusado:")
    assert "Traceback" not in err
    assert_no_opinion(err, OPINION_WORDS)
    assert ws.ledger.verify().ok
