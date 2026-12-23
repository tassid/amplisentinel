"""Tests for DerSimonian-Laird multi-study meta-analysis (`meta-effect`) and bootstrap power (`power`)."""

from __future__ import annotations

import asyncio
import json
import math
import re

import numpy as np
import pytest

from amplisentinel import meta_effect, power, report
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace


def test_dersimonian_laird_exact_math_homogeneous_and_heterogeneous():
    # Homogeneous: identical effects across 4 studies -> Q=0, I2=0, tau2=0, RE == FE
    hom = meta_effect.dersimonian_laird(
        np.array([1.0, 1.0, 1.0, 1.0]),
        np.array([0.25, 0.25, 0.25, 0.25]),
    )
    assert hom["cochran_Q"] == 0.0
    assert hom["I2_pct"] == 0.0
    assert hom["tau2"] == 0.0
    assert hom["theta_fe"] == 1.0
    assert hom["theta_re"] == 1.0
    assert math.isclose(hom["se_re"], 0.25, abs_tol=1e-6)
    assert hom["sign_agreement_pct"] == 100.0

    # Heterogeneous: widely dispersed effects with small within-study variance -> tau2 > 0, I2 > 80%
    het = meta_effect.dersimonian_laird(
        np.array([0.1, 0.9, 1.8, 2.6]),
        np.array([0.04, 0.04, 0.04, 0.04]),
    )
    assert het["cochran_Q"] > 3.0
    assert het["tau2"] > 0.5
    assert het["I2_pct"] > 80.0
    assert het["se_re"] > het["se_fe"]
    assert het["pi95_lo"] is not None and het["pi95_hi"] is not None
    assert het["pi95_lo"] < het["ci95_lo"] and het["pi95_hi"] > het["ci95_hi"]


def test_meta_effect_precomputed_mode_loso_and_bh(tmp_path):
    ws = Workspace.create(tmp_path / "ws_me", name="ws_me")
    eff_path = tmp_path / "effects.tsv"
    eff_path.write_text(
        "feature\tstudy\teffect\tse\n"
        # Consistent strong positive effect across 4 studies
        "TaxonA\tS1\t1.2\t0.25\n"
        "TaxonA\tS2\t1.4\t0.30\n"
        "TaxonA\tS3\t1.1\t0.20\n"
        "TaxonA\tS4\t1.3\t0.25\n"
        # Sign-flipping LOSO feature (dominated by one outlier study S3)
        "TaxonFlip\tS1\t-0.3\t0.20\n"
        "TaxonFlip\tS2\t-0.25\t0.20\n"
        "TaxonFlip\tS3\t1.6\t0.15\n"
        # Only 1 study -> skipped
        "TaxonSkip\tS1\t0.9\t0.20\n",
        encoding="utf-8",
    )

    res = meta_effect.run_meta_effect(ws, effects_table_path=eff_path, min_studies=2)
    assert res["mode"] == "precomputed_effects"
    assert res["features_tested"] == 2
    assert res["features_skipped_few_studies"] == 1

    by_f = {r["feature"]: r for r in res["results"]}
    a = by_f["TaxonA"]
    assert a["k_studies"] == 4
    assert a["theta_re"] > 1.0
    assert a["p_re"] < 0.0001
    assert a["q_re_bh"] < 0.001
    assert a["sign_agreement_pct"] == 100.0
    assert a["loso_sign_flip"] is False

    fl = by_f["TaxonFlip"]
    assert fl["loso_sign_flip"] is True
    assert fl["I2_pct"] > 50.0
    assert (ws.metrics_dir / "meta_effect_loso.tsv").is_file()

    raw = (ws.metrics_dir / "meta_effect.json").read_text(encoding="utf-8")
    assert "\u2014" not in raw and "\u2013" not in raw
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw.lower())
    assert ws.ledger.entries()[-1]["event"] == "meta_effect_recorded"
    assert ws.ledger.verify().ok


def test_meta_effect_raw_hedges_g_mode_and_refusals(tmp_path):
    ws = Workspace.create(tmp_path / "ws_me_raw", name="ws_me_raw")
    rng = np.random.default_rng(99)
    studies = ["PRJ1", "PRJ2", "PRJ3", "PRJ4"]
    meta_lines = ["sample-id\tstudy\tdiagnosis"]
    sids = []
    f_pos, f_neg = [], []
    for st in studies:
        for j in range(10):
            sid = f"{st}_{j}"
            sids.append(sid)
            diag = "case" if j < 5 else "ctrl"
            meta_lines.append(f"{sid}\t{st}\t{diag}")
            f_pos.append(10.0 + (3.0 if diag == "case" else 0.0) + float(rng.normal(0, 0.8)))
            f_neg.append(10.0 + (-2.5 if diag == "case" else 0.0) + float(rng.normal(0, 0.8)))

    meta_p = tmp_path / "meta.tsv"
    meta_p.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")
    tbl_p = tmp_path / "table.tsv"
    tbl_p.write_text(
        "feature_id\t" + "\t".join(sids) + "\n"
        "F_up\t" + "\t".join(f"{v:.4f}" for v in f_pos) + "\n"
        "F_down\t" + "\t".join(f"{v:.4f}" for v in f_neg) + "\n",
        encoding="utf-8",
    )

    res = meta_effect.run_meta_effect(
        ws,
        table_path=tbl_p,
        metadata_path=meta_p,
        study_col="study",
        group_col="diagnosis",
        reference="ctrl",
        target_level="case",
    )
    by_f = {r["feature"]: r for r in res["results"]}
    assert by_f["F_up"]["theta_re"] > 1.5 and by_f["F_up"]["sign_agreement_pct"] == 100.0
    assert by_f["F_down"]["theta_re"] < -1.5 and by_f["F_down"]["sign_agreement_pct"] == 100.0
    assert by_f["F_up"]["pi95_lo"] is not None

    with pytest.raises(meta_effect.MetaEffectRefused):
        meta_effect.run_meta_effect(ws)
    with pytest.raises(meta_effect.MetaEffectRefused):
        meta_effect.run_meta_effect(ws, table_path=tbl_p, metadata_path=meta_p, reference="ctrl", target_level="ctrl")
    with pytest.raises(meta_effect.MetaEffectRefused):
        meta_effect.run_meta_effect(ws, effects_table_path=tmp_path / "missing.tsv")


def test_power_alpha_and_permanova_determinism_and_refusals(tmp_path):
    rng = np.random.default_rng(77)
    n_each = 12
    sids = [f"C{i}" for i in range(n_each)] + [f"H{i}" for i in range(n_each)]
    meta_lines = ["sample-id\tdiagnosis"] + [f"C{i}\tcase" for i in range(n_each)] + [f"H{i}\tctrl" for i in range(n_each)]
    meta_p = tmp_path / "meta.tsv"
    meta_p.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    # Alpha table with moderate separation (~1.0 SD)
    alpha_lines = ["sample\tshannon_mean"]
    for i in range(n_each):
        alpha_lines.append(f"C{i}\t{3.0 + rng.normal(0, 0.8):.4f}")
    for i in range(n_each):
        alpha_lines.append(f"H{i}\t{3.9 + rng.normal(0, 0.8):.4f}")
    alpha_p = tmp_path / "alpha.tsv"
    alpha_p.write_text("\n".join(alpha_lines) + "\n", encoding="utf-8")

    ws1 = Workspace.create(tmp_path / "ws_p1", name="ws_p1")
    ws2 = Workspace.create(tmp_path / "ws_p2", name="ws_p2")
    r1 = power.run_power(
        ws1, mode="alpha", metadata_path=meta_p, alpha_table_path=alpha_p,
        alpha_metric="shannon_mean", sizes=[4, 15, 30], replicates=60, seed=42,
    )
    r2 = power.run_power(
        ws2, mode="alpha", metadata_path=meta_p, alpha_table_path=alpha_p,
        alpha_metric="shannon_mean", sizes=[4, 15, 30], replicates=60, seed=42,
    )
    assert r1["curve"] == r2["curve"]
    by_n = {c["n_per_group"]: c for c in r1["curve"]}
    assert by_n[30]["empirical_power"] >= by_n[4]["empirical_power"]
    for c in r1["curve"]:
        assert 0.0 <= c["power_ci95_lo"] <= c["empirical_power"] <= c["power_ci95_hi"] <= 1.0

    # PERMANOVA mode on count table with clear community shift
    counts_rows = ["feature_id\t" + "\t".join(sids)]
    for f_idx in range(6):
        vals = []
        for s in sids:
            is_case = s.startswith("C")
            lam = (80 if (is_case and f_idx < 3) or (not is_case and f_idx >= 3) else 25)
            vals.append(str(int(rng.poisson(lam))))
        counts_rows.append(f"ASV{f_idx+1}\t" + "\t".join(vals))
    tbl_p = tmp_path / "counts.tsv"
    tbl_p.write_text("\n".join(counts_rows) + "\n", encoding="utf-8")

    rp1 = power.run_power(
        ws1, mode="permanova", metadata_path=meta_p, table_path=tbl_p,
        beta_metric="braycurtis", sizes=[4, 10], replicates=25, permutations=39, seed=42,
    )
    rp2 = power.run_power(
        ws2, mode="permanova", metadata_path=meta_p, table_path=tbl_p,
        beta_metric="braycurtis", sizes=[4, 10], replicates=25, permutations=39, seed=42,
    )
    assert rp1["curve"] == rp2["curve"]
    assert rp1["empirical_R2"] > 0.2
    assert rp1["curve"][-1]["empirical_power"] >= 0.8

    raw = (ws1.metrics_dir / "power.json").read_text(encoding="utf-8")
    assert "\u2014" not in raw and "\u2013" not in raw
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw.lower())
    assert ws1.ledger.verify().ok

    # Refusals
    with pytest.raises(power.PowerRefused):
        power.run_power(ws1, mode="invalid", metadata_path=meta_p, sizes=[5])
    with pytest.raises(power.PowerRefused):
        power.run_power(ws1, mode="alpha", metadata_path=meta_p, alpha_table_path=alpha_p, sizes=[2])
    with pytest.raises(power.PowerRefused):
        power.run_power(ws1, mode="permanova", metadata_path=meta_p, sizes=[5])


def test_cli_mcp_and_report_integration_for_meta_effect_and_power(tmp_path, capsys):
    pytest.importorskip("mcp")
    from amplisentinel.mcp_server import build_server

    ws = Workspace.create(tmp_path / "ws_int", name="ws_int")
    ws.runs_file.write_text("runs:\n  P1: {}\n", encoding="utf-8")
    ws.state.register(["P1"])

    eff_p = tmp_path / "eff.tsv"
    eff_p.write_text(
        "feature\tstudy\teffect\tse\n"
        "GenusA\tS1\t0.8\t0.2\n"
        "GenusA\tS2\t1.0\t0.25\n"
        "GenusA\tS3\t0.9\t0.2\n",
        encoding="utf-8",
    )
    meta_p = tmp_path / "meta.tsv"
    meta_p.write_text(
        "sample-id\tdiagnosis\n"
        "A1\tcase\nA2\tcase\nA3\tcase\nA4\tcase\n"
        "B1\tctrl\nB2\tctrl\nB3\tctrl\nB4\tctrl\n",
        encoding="utf-8",
    )
    alpha_p = tmp_path / "alpha.tsv"
    alpha_p.write_text(
        "sample\tshannon_mean\n"
        "A1\t2.1\nA2\t2.3\nA3\t2.0\nA4\t2.4\n"
        "B1\t3.8\nB2\t3.9\nB3\t3.7\nB4\t4.1\n",
        encoding="utf-8",
    )

    assert main(["-w", str(ws.root), "meta-effect", "--effects-table", str(eff_p)]) == 0
    assert main([
        "-w", str(ws.root), "power", "--mode", "alpha",
        "--metadata", str(meta_p), "--alpha-table", str(alpha_p),
        "--sizes", "4,8", "--replicates", "25", "--seed", "7",
    ]) == 0
    capsys.readouterr()

    assert main(["-w", str(ws.root), "show", "meta-effect"]) == 0
    me_cli = json.loads(capsys.readouterr().out)
    assert main(["-w", str(ws.root), "show", "power"]) == 0
    pw_cli = json.loads(capsys.readouterr().out)

    srv = build_server(ws)

    async def go():
        me_m = json.loads((await srv.call_tool("meta_effect_report", {})).content[0].text)
        pw_m = json.loads((await srv.call_tool("power_report", {})).content[0].text)
        return me_m, pw_m

    me_m, pw_m = asyncio.run(go())
    assert me_m["source"]["sha256"] == me_cli["source"]["sha256"]
    assert pw_m["source"]["sha256"] == pw_cli["source"]["sha256"]

    html_text, meta = report.render_report_html(ws, generated_at="2026-12-19T23:50:00Z")
    assert "Multi-study meta-analysis (DerSimonian-Laird)" in html_text
    assert "Random-effects pooled estimates (95% CI)" in html_text
    assert "Bootstrap power curve (alpha)" in html_text
    assert "Bootstrap detection rate curve (alpha)" in html_text
    assert meta["bioinfo_count"] >= 2
    assert ws.ledger.verify().ok


def test_power_permanova_draws_new_samples_and_not_copies(tmp_path):
    rng = np.random.default_rng(11)

    def distances(n1, n2, shift):
        x = rng.normal(size=(n1 + n2, 60))
        x[:n1, :6] += shift
        return ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)

    # The drawn distances keep the spread and the corrected distance between the centers
    pilot = distances(12, 9, 1.0)
    source = power._NewSamples(pilot, 12)
    assert 0.0 < source.corrected < source.seen
    means = []
    for _ in range(3000):
        d2 = source.draw(6, rng)
        inside = [d2[:6, :6].sum() / 60, d2[6:, 6:].sum() / 60]
        means.append([d2[:6, 6:].mean() - sum(inside), *inside])
    center, first, second = np.mean(means, axis=0)
    assert center == pytest.approx(source.corrected, abs=0.6)
    assert first == pytest.approx(pilot[:12, :12].sum() / (2 * 12 * 11), rel=0.02)
    assert second == pytest.approx(pilot[12:, 12:].sum() / (2 * 9 * 8), rel=0.02)
    assert np.allclose(d2, d2.T) and not np.diag(d2).any()

    # Without a real difference the detection rate stays near the level of the test
    rates = []
    for _ in range(20):
        source = power._NewSamples(distances(30, 30, 0.0), 30)
        p = [power._permanova_two_group_fast(source.draw(20, rng), 20, 20, 99, rng)[1] for _ in range(20)]
        rates.append(np.mean(np.array(p) < 0.05))
    assert np.mean(rates) < 0.2

    meta_p = tmp_path / "meta.tsv"
    meta_p.write_text("sample-id\tg\n" + "".join(f"S{i}\t{'ab'[i // 3]}\n" for i in range(6)), encoding="utf-8")
    names = [f"S{i}" for i in range(6)]
    dm = np.sqrt(distances(3, 3, 1.0))
    dm_p = tmp_path / "dm.tsv"
    dm_p.write_text(
        "\t".join(["", *names]) + "\n" + "".join("\t".join([s, *map(repr, map(float, r))]) + "\n" for s, r in zip(names, dm)),
        encoding="utf-8",
    )
    ws = Workspace.create(tmp_path / "ws", name="ws")
    args = {"mode": "permanova", "metadata_path": meta_p, "matrix_path": dm_p, "group_col": "g", "sizes": [3, 5]}
    res = power.run_power(ws, replicates=10, permutations=39, **args)
    assert [c["n_per_group"] for c in res["curve"]] == [3, 5]
    # 19 permutations never give p below 0.05
    with pytest.raises(power.PowerRefused, match="menor p possível é 0.05"):
        power.run_power(ws, replicates=10, permutations=19, **args)


def test_meta_effect_refuses_a_repeated_study_and_lists_what_was_left_out(tmp_path):
    ws = Workspace.create(tmp_path / "ws", name="meta")
    path = tmp_path / "effects.tsv"
    path.write_text(
        "feature\tstudy\teffect\tse\nF1\tA\t0.5\t0.1\nF1\tA\t-0.4\t0.1\nF1\tB\t0.3\t0.1\n", encoding="utf-8"
    )
    with pytest.raises(meta_effect.MetaEffectRefused, match="F1 em A"):
        meta_effect.run_meta_effect(ws, effects_table_path=path)
    path.write_text(
        "feature\tstudy\teffect\tse\nF1\tA\t0.5\t0.1\nF1\tB\t0.3\t0.1\nF1\tC\t0.2\tNA\n", encoding="utf-8"
    )
    res = meta_effect.run_meta_effect(ws, effects_table_path=path)
    assert res["results"][0]["studies"] == ["A", "B"]
    assert [(r["feature"], r["study"]) for r in res["study_effects_left_out"]] == [("F1", "C")]
