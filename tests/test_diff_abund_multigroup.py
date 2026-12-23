"""Tests for multi-group differential abundance (global, pairwise, Dunnett, trend/umbrella)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amplisentinel import diff_abund
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace
from tests._opinion import assert_no_opinion

OPINION_WORDS = ("recommend", "should", "good", "bad", "suspicious", "sugiro", "recomendo", "suspeito")


def _make_multigroup_dataset(tmp_path: Path, n_per_group: int = 8) -> tuple[Workspace, Path, Path]:
    ws = Workspace.create(tmp_path / "ws_mg", name="ws_mg")
    rng = np.random.default_rng(2026)

    groups = ["low", "mid", "high"]
    sample_ids: list[str] = []
    meta_rows: list[dict] = []
    for g in groups:
        for i in range(n_per_group):
            sid = f"{g}_{i}"
            sample_ids.append(sid)
            meta_rows.append(
                {
                    "sample": sid,
                    "dose": g,
                    "study": "S1" if i % 2 == 0 else "S2",
                }
            )

    n = len(sample_ids)
    # 12 features: monotonic up, monotonic down, umbrella peak at mid, umbrella valley at mid, 8 nulls
    data: dict[str, np.ndarray] = {}
    data["F_inc"] = np.concatenate(
        [
            rng.poisson(8, n_per_group) + 1,
            rng.poisson(45, n_per_group) + 1,
            rng.poisson(180, n_per_group) + 1,
        ]
    )
    data["F_dec"] = np.concatenate(
        [
            rng.poisson(180, n_per_group) + 1,
            rng.poisson(45, n_per_group) + 1,
            rng.poisson(8, n_per_group) + 1,
        ]
    )
    data["F_umb_peak"] = np.concatenate(
        [
            rng.poisson(10, n_per_group) + 1,
            rng.poisson(150, n_per_group) + 1,
            rng.poisson(10, n_per_group) + 1,
        ]
    )
    data["F_umb_valley"] = np.concatenate(
        [
            rng.poisson(150, n_per_group) + 1,
            rng.poisson(10, n_per_group) + 1,
            rng.poisson(150, n_per_group) + 1,
        ]
    )
    for j in range(8):
        data[f"F_null_{j}"] = rng.poisson(30 + j * 3, n) + 1

    table_df = pd.DataFrame(data, index=sample_ids).T
    table_df.index.name = "feature_id"
    table_path = tmp_path / "counts.tsv"
    table_df.to_csv(table_path, sep="\t")

    meta_path = tmp_path / "meta.tsv"
    pd.DataFrame(meta_rows).to_csv(meta_path, sep="\t", index=False)
    return ws, table_path, meta_path


def test_ancombc_multigroup_global_pairwise_dunnett_trend_and_determinism(tmp_path):
    ws, table_path, meta_path = _make_multigroup_dataset(tmp_path, n_per_group=8)

    r1 = diff_abund.run_diff_abund(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        group_col="dose",
        reference="low",
        target_level="high",
        covariates=["study"],
        method="ancombc",
        alpha=0.05,
        p_adjust="bh",
        global_test=True,
        pairwise=True,
        dunnett=True,
        trend_order=["low", "mid", "high"],
        bootstraps=40,
        permutations=49,
        seed=77,
        prefix="diff_abund_mg_a1",
    )
    r2 = diff_abund.run_diff_abund(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        group_col="dose",
        reference="low",
        target_level="high",
        covariates=["study"],
        method="ancombc",
        alpha=0.05,
        p_adjust="bh",
        global_test=True,
        pairwise=True,
        dunnett=True,
        trend_order=["low", "mid", "high"],
        bootstraps=40,
        permutations=49,
        seed=77,
        prefix="diff_abund_mg_a2",
    )

    # All four multi-group tables emitted and identical across runs with same seed
    assert set(r1["multigroup_tables"].keys()) == {"global", "pairwise", "dunnett", "trend"}
    for key in ("global", "pairwise", "dunnett", "trend"):
        assert r1["multigroup_tables"][key]["sha256"] == r2["multigroup_tables"][key]["sha256"]

    g_df = pd.read_csv(r1["multigroup_tables"]["global"]["path"], sep="\t").set_index("feature_id")
    assert bool(g_df.loc["F_inc", "below_alpha"]) is True
    assert bool(g_df.loc["F_umb_peak", "below_alpha"]) is True

    pw_df = pd.read_csv(r1["multigroup_tables"]["pairwise"]["path"], sep="\t")
    assert {"feature_id", "contrast", "effect_size", "se", "statistic", "p_value", "q_value", "below_alpha"}.issubset(
        pw_df.columns
    )
    assert len(pw_df) == 12 * 3  # 12 features x 3 pairs

    dun_df = pd.read_csv(r1["multigroup_tables"]["dunnett"]["path"], sep="\t")
    assert len(dun_df) == 12 * 2  # 12 features x 2 non-reference groups
    assert set(dun_df["reference"]) == {"low"}

    tr_df = pd.read_csv(r1["multigroup_tables"]["trend"]["path"], sep="\t").set_index("feature_id")
    assert bool(tr_df.loc["F_inc", "below_alpha_ancombc_trend"]) is True
    assert tr_df.loc["F_inc", "best_pattern"] == "increasing"
    assert tr_df.loc["F_dec", "best_pattern"] == "decreasing"
    assert tr_df.loc["F_umb_peak", "best_pattern"] == "umbrella_peak"
    assert tr_df.loc["F_umb_peak", "best_peak_group"] == "mid"
    assert tr_df.loc["F_umb_valley", "best_pattern"] == "umbrella_valley"
    assert tr_df.loc["F_umb_valley", "best_peak_group"] == "mid"

    assert ws.ledger.verify().ok is True


@pytest.mark.parametrize("method", ["clr_mw", "clr_welch"])
def test_clr_multigroup_global_pairwise_dunnett_and_umbrella(tmp_path, method):
    ws, table_path, meta_path = _make_multigroup_dataset(tmp_path, n_per_group=8)

    res = diff_abund.run_diff_abund(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        group_col="dose",
        reference="low",
        target_level="high",
        method=method,
        global_test=True,
        pairwise=True,
        dunnett=True,
        trend_order=["low", "mid", "high"],
        permutations=99,
        seed=42,
        prefix=f"diff_abund_mg_{method}",
    )

    assert set(res["multigroup_tables"].keys()) == {"global", "pairwise", "dunnett", "trend"}

    g_df = pd.read_csv(res["multigroup_tables"]["global"]["path"], sep="\t").set_index("feature_id")
    assert bool(g_df.loc["F_inc", "below_alpha"]) is True
    assert bool(g_df.loc["F_dec", "below_alpha"]) is True
    assert bool(g_df.loc["F_umb_peak", "below_alpha"]) is True

    pw_df = pd.read_csv(res["multigroup_tables"]["pairwise"]["path"], sep="\t")
    assert "p_holm_within_feature" in pw_df.columns
    assert len(pw_df) == 12 * 3

    dun_df = pd.read_csv(res["multigroup_tables"]["dunnett"]["path"], sep="\t")
    assert len(dun_df) == 12 * 2
    f_inc_dun = dun_df[dun_df["feature_id"] == "F_inc"]
    assert bool(f_inc_dun["below_alpha"].all()) is True

    tr_df = pd.read_csv(res["multigroup_tables"]["trend"]["path"], sep="\t").set_index("feature_id")
    assert float(tr_df.loc["F_inc", "jt_z"]) > 3.0
    assert bool(tr_df.loc["F_inc", "below_alpha_jt"]) is True
    assert float(tr_df.loc["F_dec", "jt_z"]) < -3.0
    assert bool(tr_df.loc["F_dec", "below_alpha_jt"]) is True
    assert tr_df.loc["F_umb_peak", "best_pattern"] == "umbrella_peak"
    assert tr_df.loc["F_umb_peak", "best_peak_group"] == "mid"
    assert bool(tr_df.loc["F_umb_peak", "below_alpha_pattern"]) is True
    assert tr_df.loc["F_umb_valley", "best_pattern"] == "umbrella_valley"
    assert tr_df.loc["F_umb_valley", "best_peak_group"] == "mid"
    assert bool(tr_df.loc["F_umb_valley", "below_alpha_pattern"]) is True

    # Data only, zero opinions
    raw_json = Path(res["output"]["path"]).read_text(encoding="utf-8").lower()
    assert_no_opinion(raw_json, OPINION_WORDS)

    assert ws.ledger.verify().ok is True


def test_multigroup_cli_and_refusals(tmp_path, capsys):
    ws, table_path, meta_path = _make_multigroup_dataset(tmp_path, n_per_group=6)

    rc = main(
        [
            "--workspace",
            str(ws.root),
            "diff-abund",
            "--table",
            str(table_path),
            "--metadata",
            str(meta_path),
            "--group-col",
            "dose",
            "--reference",
            "low",
            "--target-level",
            "high",
            "--method",
            "clr_welch",
            "--global-test",
            "--pairwise",
            "--dunnett",
            "--trend-order",
            "low,mid,high",
            "--permutations",
            "49",
            "--seed",
            "11",
            "--prefix",
            "diff_abund_cli_mg",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "multigrupo[global]:" in out
    assert "multigrupo[pairwise]:" in out
    assert "multigrupo[dunnett]:" in out
    assert "multigrupo[trend]:" in out
    assert_no_opinion(out, OPINION_WORDS)

    # Show read-only query returns multigroup summary
    rc_show = main(["--workspace", str(ws.root), "show", "diff-abund", "diff_abund_cli_mg"])
    assert rc_show == 0
    shown = json.loads(capsys.readouterr().out)
    assert set(shown["diff_abund"]["multigroup"].keys()) == {
        "global_test",
        "pairwise_test",
        "dunnett_test",
        "trend_test",
    }

    assert main(["--workspace", str(ws.root), "verify"]) == 0
    capsys.readouterr()

    # Refusal: unknown group in trend_order
    with pytest.raises(diff_abund.DiffAbundRefused, match="ausentes"):
        diff_abund.run_diff_abund(
            ws,
            table_path=table_path,
            metadata_path=meta_path,
            group_col="dose",
            method="clr_mw",
            trend_order=["low", "mid", "unknown_level"],
        )

    # Refusal: fewer than 3 groups in trend_order
    with pytest.raises(diff_abund.DiffAbundRefused, match="pelo menos 3"):
        diff_abund.run_diff_abund(
            ws,
            table_path=table_path,
            metadata_path=meta_path,
            group_col="dose",
            method="clr_mw",
            trend_order=["low", "high"],
        )

    # Refusal: multigroup flag on 2-group dataset
    meta_2g = pd.read_csv(meta_path, sep="\t")
    meta_2g = meta_2g[meta_2g["dose"].isin(["low", "high"])]
    meta_2g_path = tmp_path / "meta_2g.tsv"
    meta_2g.to_csv(meta_2g_path, sep="\t", index=False)
    with pytest.raises(diff_abund.DiffAbundRefused, match="pelo menos 3"):
        diff_abund.run_diff_abund(
            ws,
            table_path=table_path,
            metadata_path=meta_2g_path,
            group_col="dose",
            method="clr_mw",
            global_test=True,
        )


def test_umbrella_score_has_unit_variance_without_an_effect() -> None:
    # Mack and Wolfe (1981): the arms on both sides of the peak share the peak group
    rng = np.random.default_rng(3)
    names = ["a", "b", "c"]
    sizes = [6, 14, 6]
    scores = []
    for _ in range(4000):
        low, peak, high = np.split(rng.permutation(26).astype(float), np.cumsum(sizes)[:-1])
        u = diff_abund._mann_whitney_u_greater(low, peak) + diff_abund._mann_whitney_u_greater(high, peak)
        scores.append(u)
    # A clear peak: the pattern score must be U standardized by the variance seen in random orders
    groups = [np.arange(6.0), np.arange(100.0, 114.0), np.arange(20.0, 26.0)]
    pattern, at, score = diff_abund._umbrella_pattern_score(groups, names)
    assert (pattern, at) == ("umbrella_peak", "b")
    assert score == pytest.approx((168.0 - 84.0) / np.std(scores), rel=0.04)
