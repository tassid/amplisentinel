"""Unit and CLI tests for ALDEx2-style Monte Carlo Dirichlet-CLR DA (`amplisentinel aldex`)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from amplisentinel import aldex, cli, da_consensus, diff_abund, queries
from amplisentinel.mcp_server import build_server
from amplisentinel.permdisp import _bh_adjust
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


def _ws(tmp_path: Path, name: str = "ws_aldex") -> Workspace:
    ws_dir = tmp_path / name
    assert cli.main(["new", str(ws_dir), "--name", name]) == 0
    return Workspace.open(ws_dir)


def _write_two_group_dataset(
    tmp_path: Path,
    *,
    n_ref: int = 12,
    n_tgt: int = 12,
    n_null: int = 18,
    seed: int = 7,
    depth_scale_tgt: float = 1.0,
) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    samples = [f"R{i:02d}" for i in range(n_ref)] + [f"T{i:02d}" for i in range(n_tgt)]
    features = ["TaxUp1", "TaxUp2", "TaxDown1", "TaxDown2"] + [
        f"TaxNull{i:02d}" for i in range(n_null)
    ]

    # Base relative rates: strong up/down signals + stable background
    n_feat = len(features)
    mat = np.zeros((n_feat, len(samples)), dtype=int)
    for j in range(len(samples)):
        is_tgt = j >= n_ref
        scale = depth_scale_tgt if is_tgt else 1.0
        rates = np.full(n_feat, 80.0 * scale, dtype=float)
        if is_tgt:
            rates[0] = 650.0 * scale
            rates[1] = 480.0 * scale
            rates[2] = 6.0 * scale
            rates[3] = 8.0 * scale
        else:
            rates[0] = 8.0 * scale
            rates[1] = 10.0 * scale
            rates[2] = 550.0 * scale
            rates[3] = 420.0 * scale
        mat[:, j] = rng.poisson(rates)

    table_path = tmp_path / "counts.tsv"
    pd.DataFrame(mat, index=features, columns=samples).to_csv(table_path, sep="\t")

    meta_path = tmp_path / "meta.tsv"
    pd.DataFrame(
        {
            "sample": samples,
            "diagnosis": ["ctrl"] * n_ref + ["case"] * n_tgt,
        }
    ).to_csv(meta_path, sep="\t", index=False)
    return table_path, meta_path


def _write_three_group_dataset(tmp_path: Path, seed: int = 13) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    groups = ["g1"] * 8 + ["g2"] * 8 + ["g3"] * 8
    samples = [f"S{i:02d}" for i in range(len(groups))]
    features = ["TaxGradUp", "TaxPeakG2"] + [f"TaxBg{i:02d}" for i in range(14)]
    n_feat = len(features)
    mat = np.zeros((n_feat, len(samples)), dtype=int)
    for j, grp in enumerate(groups):
        rates = np.full(n_feat, 70.0, dtype=float)
        if grp == "g1":
            rates[0] = 10.0
            rates[1] = 15.0
        elif grp == "g2":
            rates[0] = 120.0
            rates[1] = 520.0
        else:
            rates[0] = 620.0
            rates[1] = 15.0
        mat[:, j] = rng.poisson(rates)
    table_path = tmp_path / "counts3.tsv"
    pd.DataFrame(mat, index=features, columns=samples).to_csv(table_path, sep="\t")
    meta_path = tmp_path / "meta3.tsv"
    pd.DataFrame({"sample": samples, "diagnosis": groups}).to_csv(
        meta_path, sep="\t", index=False
    )
    return table_path, meta_path


# ---------------------------------------------------------------------------
# 1. Mathematical verification against reference SciPy / BH functions
# ---------------------------------------------------------------------------


def test_vectorized_stats_match_scipy_reference() -> None:
    rng = np.random.default_rng(101)
    x_tgt = rng.normal(loc=1.5, scale=0.8, size=(30, 12))
    x_ref = rng.normal(loc=0.0, scale=1.2, size=(30, 10))
    # Inject tied and constant rows
    x_tgt[0, :4] = 2.0
    x_ref[0, :4] = 2.0
    x_tgt[1, :] = 3.0
    x_ref[1, :] = 3.0

    # Welch t-test
    t_vec, se_vec, *p_sides = aldex._welch(x_tgt, x_ref)
    for i in range(x_tgt.shape[0]):
        if i == 1:
            assert t_vec[i] == 0.0 and se_vec[i] == 0.0
            assert p_sides[0][i] == p_sides[1][i] == 1.0
            continue
        for side, alternative in zip(p_sides, ("greater", "less")):
            ref = stats.ttest_ind(x_tgt[i], x_ref[i], equal_var=False, alternative=alternative)
            assert t_vec[i] == pytest.approx(ref.statistic, abs=1e-12)
            assert side[i] == pytest.approx(min(2.0 * ref.pvalue, 1.0), abs=1e-12)
    p_vec = np.minimum(*p_sides)

    # Mann-Whitney U (Wilcoxon rank-sum): exact without ties, else normal without continuity correction
    u_vec, *pw_sides = aldex._wilcoxon(x_tgt, x_ref)
    for i in range(x_tgt.shape[0]):
        if i == 1:
            assert pw_sides[0][i] == pw_sides[1][i] == 1.0
            continue
        how = {"method": "exact"} if i else {"method": "asymptotic", "use_continuity": False}
        for side, alternative in zip(pw_sides, ("greater", "less")):
            ref_u = stats.mannwhitneyu(x_tgt[i], x_ref[i], alternative=alternative, **how)
            assert u_vec[i] == pytest.approx(ref_u.statistic, abs=1e-12)
            assert side[i] == pytest.approx(min(2.0 * ref_u.pvalue, 1.0), abs=1e-12)

    # 50 samples in a group: normal approximation
    big = rng.normal(size=(3, 50))
    _, up, _ = aldex._wilcoxon(big, x_ref[2:5])
    for i in range(3):
        ref_u = stats.mannwhitneyu(
            big[i], x_ref[2 + i], alternative="greater", method="asymptotic", use_continuity=False
        )
        assert up[i] == pytest.approx(min(2.0 * ref_u.pvalue, 1.0), abs=1e-12)

    # BH FDR matches permdisp._bh_adjust
    q_vec = aldex._bh_adjust_array(p_vec)
    q_ref = np.array(_bh_adjust(p_vec.tolist()))
    np.testing.assert_allclose(q_vec, q_ref, atol=1e-12)

    # One-way F-test & Kruskal-Wallis across 3 groups
    g3 = rng.normal(loc=-1.0, scale=1.0, size=(30, 9))
    g3[1, :] = 3.0
    f_vec, pf_vec = aldex._oneway_f_test([x_ref, x_tgt, g3])
    h_vec, ph_vec = aldex._kruskal_test([x_ref, x_tgt, g3])
    for i in range(x_tgt.shape[0]):
        if i == 1:
            assert f_vec[i] == 0.0 and pf_vec[i] == 1.0
            assert h_vec[i] == 0.0 and ph_vec[i] == 1.0
            continue
        ref_f = stats.f_oneway(x_ref[i], x_tgt[i], g3[i])
        assert f_vec[i] == pytest.approx(ref_f.statistic, abs=1e-12)
        assert pf_vec[i] == pytest.approx(ref_f.pvalue, abs=1e-12)
        ref_k = stats.kruskal(x_ref[i], x_tgt[i], g3[i])
        assert h_vec[i] == pytest.approx(ref_k.statistic, abs=1e-12)
        assert ph_vec[i] == pytest.approx(ref_k.pvalue, abs=1e-12)


def test_pooled_effects_against_known_distributions() -> None:
    # Target ~ N(1, 1), reference ~ N(0, 1): between-group difference ~ N(1, 2)
    rng = np.random.default_rng(5)
    draws = rng.normal(size=(500, 3, 40))
    draws[:, 0, 20:] += 1.0
    draws[:, 1, 20:] += 40.0
    cols = np.arange(40)
    out = aldex._pooled_effects(draws, cols[:20], cols[20:], np.random.default_rng(1))
    assert out["diff_btw"][0] == pytest.approx(1.0, abs=0.06)
    assert out["overlap"][0] == pytest.approx(stats.norm.cdf(-1.0 / np.sqrt(2.0)), abs=0.02)
    # Median of the larger of two |N(0, 2)|: P(|x| < m)^2 = 0.5
    assert out["diff_win"][0] == pytest.approx(np.sqrt(2.0) * stats.norm.ppf((1.0 + np.sqrt(0.5)) / 2.0), abs=0.05)
    # Groups without a common value: only the 0.5 added to each side remains
    assert out["overlap"][1] == pytest.approx(0.5 / 10_001)
    assert out["effect"][1] > 10.0
    assert abs(out["effect"][2]) < 0.05 and out["overlap"][2] == pytest.approx(0.5, abs=0.02)
    assert out["rab_win_ref"][1] == pytest.approx(0.0, abs=0.05)
    assert out["rab_win_target"][1] == pytest.approx(40.0, abs=0.05)


def test_draws_in_a_temporary_file_give_the_same_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _ws(tmp_path, "ws_file")
    table_path, meta_path = _write_two_group_dataset(tmp_path)
    args = {"table_path": table_path, "metadata_path": meta_path, "group_col": "diagnosis", "mc_samples": 16}
    in_memory = aldex.run_aldex(ws, prefix="aldex_mem", **args)
    monkeypatch.setattr(aldex, "_DRAWS_IN_MEMORY_BYTES", 0)
    in_file = aldex.run_aldex(ws, prefix="aldex_file", **args)
    assert in_memory["results_table"]["sha256"] == in_file["results_table"]["sha256"]


def test_features_without_reads_are_left_out_and_small_iqlr_is_refused(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_zero")
    table_path, meta_path = _write_two_group_dataset(tmp_path)
    table = pd.read_csv(table_path, sep="\t", index_col=0)
    table.loc["TaxEmpty"] = 0
    table.to_csv(table_path, sep="\t")
    args = {"table_path": table_path, "metadata_path": meta_path, "group_col": "diagnosis", "mc_samples": 16}
    res = aldex.run_aldex(ws, min_prevalence=0.0, **args)
    assert res["taxa_without_reads"] == 1
    assert res["taxa_tested"] == 22

    table.iloc[:6].to_csv(table_path, sep="\t")
    with pytest.raises(aldex.AldexRefused, match="exige mais de 5"):
        aldex.run_aldex(ws, denom="iqlr", **args)


# ---------------------------------------------------------------------------
# 2. Signal recovery, compositional invariance, IQLR, primary_test, and KW
# ---------------------------------------------------------------------------


def test_aldex_signal_recovery_and_compositional_invariance(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_sig")
    # 4x deeper library size in target group; compositional CLR must keep null taxa centered
    table_path, meta_path = _write_two_group_dataset(tmp_path, depth_scale_tgt=4.0)

    res = aldex.run_aldex(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        group_col="diagnosis",
        reference="ctrl",
        target_level="case",
        mc_samples=64,
        seed=42,
    )
    assert res["method"] == "aldex2_mc_dirichlet_clr"
    assert res["contrast"] == "case_vs_ctrl"
    assert res["denom"] == "all"
    assert res["denom_features_count"] == 22
    assert res["seed"] == 42
    assert res["taxa_tested"] == 22
    assert ws.ledger.verify().ok

    df = pd.read_csv(res["results_table"]["path"], sep="\t", index_col=0)
    for fid in ("TaxUp1", "TaxUp2"):
        assert df.loc[fid, "direction"] == "up"
        assert df.loc[fid, "diff_btw"] > 2.0
        assert df.loc[fid, "effect_size"] > 1.0
        assert df.loc[fid, "overlap"] < 0.05
        assert df.loc[fid, "we_eBH"] <= 0.05
        assert df.loc[fid, "wi_eBH"] <= 0.05
        assert bool(df.loc[fid, "below_alpha_both"]) is True

    for fid in ("TaxDown1", "TaxDown2"):
        assert df.loc[fid, "direction"] == "down"
        assert df.loc[fid, "diff_btw"] < -2.0
        assert df.loc[fid, "effect_size"] < -1.0
        assert df.loc[fid, "overlap"] < 0.05
        assert df.loc[fid, "we_eBH"] <= 0.05
        assert df.loc[fid, "wi_eBH"] <= 0.05
        assert bool(df.loc[fid, "below_alpha_both"]) is True

    null_rows = df.loc[[f"TaxNull{i:02d}" for i in range(18)]]
    assert float(null_rows["diff_btw"].abs().median()) < 0.3
    assert int(null_rows["below_alpha_both"].sum()) == 0
    assert (df["overlap"] >= 0.0).all() and (df["overlap"] <= 0.5).all()

    assert_no_opinion(json.dumps(res, ensure_ascii=False), OPINION_WORDS)
    assert_no_opinion(Path(res["results_table"]["path"]).read_text(encoding="utf-8"), OPINION_WORDS)


def test_aldex_iqlr_and_primary_test_wilcoxon(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_iqlr")
    table_path, meta_path = _write_two_group_dataset(tmp_path)

    res_w = aldex.run_aldex(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        group_col="diagnosis",
        reference="ctrl",
        target_level="case",
        denom="iqlr",
        primary_test="welch",
        mc_samples=32,
        seed=17,
        prefix="aldex_iqlr_w",
    )
    res_u = aldex.run_aldex(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        group_col="diagnosis",
        reference="ctrl",
        target_level="case",
        denom="iqlr",
        primary_test="wilcoxon",
        mc_samples=32,
        seed=17,
        prefix="aldex_iqlr_u",
    )
    assert res_w["denom"] == "iqlr"
    assert 5 < res_w["denom_features_count"] < res_w["taxa_tested"]

    df_w = pd.read_csv(res_w["results_table"]["path"], sep="\t", index_col=0)
    df_u = pd.read_csv(res_u["results_table"]["path"], sep="\t", index_col=0)
    # Same seed & denom -> Welch and Wilcoxon columns match exactly, only primary columns switch
    pd.testing.assert_series_equal(df_w["we_eBH"].sort_index(), df_u["we_eBH"].sort_index())
    pd.testing.assert_series_equal(df_w["wi_eBH"].sort_index(), df_u["wi_eBH"].sort_index())
    pd.testing.assert_series_equal(df_w["q_value"].sort_index(), df_w["we_eBH"].sort_index(), check_names=False)
    pd.testing.assert_series_equal(df_u["q_value"].sort_index(), df_u["wi_eBH"].sort_index(), check_names=False)
    assert ws.ledger.verify().ok


def test_aldex_multigroup_kw_and_determinism(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_kw")
    table_path, meta_path = _write_three_group_dataset(tmp_path)

    r1 = aldex.run_aldex(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        group_col="diagnosis",
        reference="g1",
        target_level="g3",
        mc_samples=32,
        kw=True,
        seed=99,
        prefix="aldex_kw_a",
    )
    r2 = aldex.run_aldex(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        group_col="diagnosis",
        reference="g1",
        target_level="g3",
        mc_samples=32,
        kw=True,
        seed=99,
        prefix="aldex_kw_b",
    )
    r3 = aldex.run_aldex(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        group_col="diagnosis",
        reference="g1",
        target_level="g3",
        mc_samples=32,
        kw=True,
        seed=100,
        prefix="aldex_kw_c",
    )
    # Bit-for-bit identical TSV and KW TSV for identical seed
    assert r1["results_table"]["sha256"] == r2["results_table"]["sha256"]
    assert r1["kw"]["results_table"]["sha256"] == r2["kw"]["results_table"]["sha256"]
    assert r1["results_table"]["sha256"] != r3["results_table"]["sha256"]

    kw_df = pd.read_csv(r1["kw"]["results_table"]["path"], sep="\t", index_col=0)
    assert bool(kw_df.loc["TaxGradUp", "below_alpha_kw"]) is True
    assert bool(kw_df.loc["TaxPeakG2", "below_alpha_kw"]) is True
    assert bool(kw_df.loc["TaxGradUp", "below_alpha_glm"]) is True
    assert bool(kw_df.loc["TaxPeakG2", "below_alpha_glm"]) is True
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 3. Compatibility with da-consensus, CLI, show, bioinfo_catalog, and MCP
# ---------------------------------------------------------------------------


def test_aldex_da_consensus_cli_show_and_mcp(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = _ws(tmp_path, "ws_cli")
    table_path, meta_path = _write_two_group_dataset(tmp_path)

    rc = cli.main(
        [
            "-w",
            str(ws.root),
            "aldex",
            "--table",
            str(table_path),
            "--metadata",
            str(meta_path),
            "--group-col",
            "diagnosis",
            "--reference",
            "ctrl",
            "--target-level",
            "case",
            "--mc-samples",
            "32",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "aldex (all  mc=32" in out
    assert_no_opinion(out, OPINION_WORDS)

    # Combine with clr_welch inside da-consensus
    da_res = diff_abund.run_diff_abund(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        group_col="diagnosis",
        reference="ctrl",
        target_level="case",
        method="clr_welch",
    )
    aldex_tsv = ws.metrics_dir / "aldex.tsv"
    cons = da_consensus.run_da_consensus(
        ws,
        method_tables={
            "aldex": aldex_tsv,
            "clr_welch": Path(da_res["results_table"]["path"]),
        },
        alpha=0.05,
    )
    for fid in ("TaxUp1", "TaxUp2", "TaxDown1", "TaxDown2"):
        assert fid in cons["all_methods_agree_features"]

    # `amplisentinel show aldex`
    capsys.readouterr()
    assert cli.main(["-w", str(ws.root), "show", "aldex"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["aldex"]["method"] == "aldex2_mc_dirichlet_clr"
    assert shown["source"]["exists"] is True

    # `bioinfo_catalog` recognizes aldex kind
    cat = queries.bioinfo_catalog(ws)
    assert cat["counts_by_kind"].get("aldex", 0) == 1

    # MCP `aldex_report`
    srv = build_server(ws)

    async def _call() -> dict:
        res = await srv.call_tool("aldex_report", {})
        return json.loads(res.content[0].text)

    mcp_out = asyncio.run(_call())
    assert mcp_out["aldex"]["taxa_tested"] == 22
    assert mcp_out["source"]["exists"] is True
    assert_no_opinion(json.dumps(mcp_out, ensure_ascii=False), OPINION_WORDS)

    # samples_as_rows produces identical TSV
    transposed = tmp_path / "counts_T.tsv"
    pd.read_csv(table_path, sep="\t", index_col=0).T.to_csv(transposed, sep="\t")
    res_t = aldex.run_aldex(
        ws,
        table_path=transposed,
        metadata_path=meta_path,
        group_col="diagnosis",
        reference="ctrl",
        target_level="case",
        mc_samples=32,
        seed=42,
        samples_as_rows=True,
        prefix="aldex_transposed",
    )
    assert res_t["results_table"]["sha256"] == shown["aldex"]["results_table"]["sha256"]
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 4. Strict error refusals & input hardening
# ---------------------------------------------------------------------------


def test_aldex_refuses_bad_inputs_and_parameters(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = _ws(tmp_path, "ws_ref")
    table_path, meta_path = _write_two_group_dataset(tmp_path)

    # Non-UTF-8 metadata & table
    latin_meta = tmp_path / "latin_meta.tsv"
    latin_meta.write_bytes("sample\tdiagnosis\nR00\tção\n".encode("latin-1"))
    with pytest.raises(aldex.AldexRefused, match="não está em UTF-8") as exc_info:
        aldex.run_aldex(ws, table_path=table_path, metadata_path=latin_meta)
    assert_no_opinion(str(exc_info.value), OPINION_WORDS)

    latin_tab = tmp_path / "latin_tab.tsv"
    latin_tab.write_bytes("feat\tR00\nTção\t10\n".encode("latin-1"))
    with pytest.raises(aldex.AldexRefused, match="não está em UTF-8"):
        aldex.run_aldex(ws, table_path=latin_tab, metadata_path=meta_path)

    # Empty files
    empty = tmp_path / "empty.tsv"
    empty.write_bytes(b"")
    with pytest.raises(aldex.AldexRefused, match="arquivo vazio"):
        aldex.run_aldex(ws, table_path=table_path, metadata_path=empty)

    # Duplicate sample IDs in metadata
    dup_meta = tmp_path / "dup_meta.tsv"
    dup_meta.write_text(
        "sample\tdiagnosis\nR00\tctrl\nR00\tctrl\nT00\tcase\nT01\tcase\n",
        encoding="utf-8",
    )
    with pytest.raises(aldex.AldexRefused, match="IDs de amostra duplicados"):
        aldex.run_aldex(ws, table_path=table_path, metadata_path=dup_meta)

    # Proportions table refused unless allow_proportions=True
    raw_df = pd.read_csv(table_path, sep="\t", index_col=0)
    prop_path = tmp_path / "props.tsv"
    (raw_df / raw_df.sum(axis=0)).to_csv(prop_path, sep="\t")
    with pytest.raises(aldex.AldexRefused, match="abundância relativa"):
        aldex.run_aldex(ws, table_path=prop_path, metadata_path=meta_path, mc_samples=16)

    # Parameter validation
    bad_kwargs = [
        {"denom": "invalid"},
        {"primary_test": "invalid"},
        {"mc_samples": 4},
        {"dirichlet_prior": 0.0},
        {"dirichlet_prior": float("nan")},
        {"alpha": 1.0},
        {"alpha": float("inf")},
        {"min_prevalence": 1.5},
        {"min_total_reads": -1.0},
        {"kw": True},  # only 2 groups
        {"prefix": "../escape"},
    ]
    for kw in bad_kwargs:
        with pytest.raises(aldex.AldexRefused) as exc_info:
            aldex.run_aldex(ws, table_path=table_path, metadata_path=meta_path, **kw)
        assert_no_opinion(str(exc_info.value), OPINION_WORDS)

    # CLI refusal formatting (exit code 2, neutral message, no traceback)
    capsys.readouterr()
    rc = cli.main(
        [
            "-w",
            str(ws.root),
            "aldex",
            "--table",
            str(table_path),
            "--metadata",
            str(meta_path),
            "--dirichlet-prior",
            "nan",
        ]
    )
    err = capsys.readouterr().err
    assert rc == 2
    assert err.startswith("recusado:")
    assert "Traceback" not in err
    assert_no_opinion(err, OPINION_WORDS)

    # Nothing written to metrics dir on refusal and ledger intact
    assert not list(ws.metrics_dir.glob("aldex*"))
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 5. Edge cases: zero-count samples, missing metadata, prevalence filter, IQLR fallback
# ---------------------------------------------------------------------------


def test_aldex_edge_cases_zero_sample_missing_meta_filter_and_proportions(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_edge")
    table_path, meta_path = _write_two_group_dataset(tmp_path, n_ref=6, n_tgt=6, n_null=8)
    counts = pd.read_csv(table_path, sep="\t", index_col=0)
    # Set one sample to all zeros and add a rare taxon that fails min_prevalence
    counts["R00"] = 0
    counts.loc["TaxRare"] = [0] * (counts.shape[1] - 1) + [5]
    counts.to_csv(table_path, sep="\t")

    meta = pd.read_csv(meta_path, sep="\t")
    meta.loc[meta["sample"] == "T05", "diagnosis"] = ""
    meta.to_csv(meta_path, sep="\t", index=False)

    res = aldex.run_aldex(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        min_prevalence=0.25,
        min_total_reads=10.0,
        mc_samples=16,
        seed=42,
        prefix="aldex_edge",
    )
    assert res["dropped_missing_samples"] == ["T05"]
    assert res["taxa_before_filter"] == 13
    assert res["taxa_tested"] == 12  # TaxRare dropped
    df = pd.read_csv(res["results_table"]["path"], sep="\t", index_col=0)
    assert "TaxRare" not in df.index
    assert np.isfinite(df[["effect_size", "diff_btw", "diff_win", "we_eBH", "wi_eBH"]].to_numpy()).all()

    # Proportions accepted when allow_proportions=True
    prop_counts = counts.drop(index=["TaxRare"])
    prop_counts["R00"] = 1  # avoid 0/0
    prop_path = tmp_path / "props_ok.tsv"
    (prop_counts / prop_counts.sum(axis=0)).to_csv(prop_path, sep="\t")
    res_p = aldex.run_aldex(
        ws,
        table_path=prop_path,
        metadata_path=meta_path,
        mc_samples=16,
        allow_proportions=True,
        seed=42,
        prefix="aldex_prop",
    )
    assert res_p["taxa_tested"] == 12

    assert ws.ledger.verify().ok


def test_aldex_multithread_bit_for_bit_determinism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single-worker and multi-worker execution must produce bit-for-bit identical TSV SHA-256."""
    ws = _ws(tmp_path, "ws_mt")
    # 50 features x 40 samples x 32 MC draws = 64k work units; lower threshold via monkeypatch or larger matrix
    table_path, meta_path = _write_two_group_dataset(
        tmp_path, n_ref=30, n_tgt=30, n_null=120, seed=19
    )
    # 124 features x 60 samples x 300 MC draws > 2_000_000 work units -> exercises ThreadPoolExecutor
    monkeypatch.setenv("AMPLISENTINEL_ALDEX_WORKERS", "1")
    r1 = aldex.run_aldex(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        group_col="diagnosis",
        denom="iqlr",
        mc_samples=280,
        seed=99,
        prefix="aldex_w1",
    )
    monkeypatch.setenv("AMPLISENTINEL_ALDEX_WORKERS", "4")
    r4 = aldex.run_aldex(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        group_col="diagnosis",
        denom="iqlr",
        mc_samples=280,
        seed=99,
        prefix="aldex_w4",
    )
    assert r1["results_table"]["sha256"] == r4["results_table"]["sha256"]
    assert ws.ledger.verify().ok


