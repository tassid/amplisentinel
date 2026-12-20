"""Tests for Mixed-Effects Alpha LRT (`alpha-lmm`) and Rarefaction Curves (`rarefaction-curve`)."""

from __future__ import annotations

import asyncio
import json
import re

import numpy as np
import pytest

from amplisentinel import alpha_lmm, diversity, rarefaction, report, ui
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace


def _multi_study_alpha_and_meta(tmp_path):
    rng = np.random.default_rng(123)
    studies = [f"PRJ{i}" for i in range(1, 7)]
    study_offsets = {s: float(idx - 2.5) * 1.2 for idx, s in enumerate(studies)}

    alpha_lines = ["sample\traw_depth\trarefied_depth\tobserved_mean\tshannon_mean"]
    meta_lines = ["sample-id\tstudy\tdiagnosis\tage\tplatform\tC"]
    meta_lines.append("#q2:types\tcategorical\tcategorical\tnumeric\tcategorical\tcategorical")

    sample_idx = 0
    for s_idx, st in enumerate(studies):
        plat = "MiSeq" if s_idx % 2 == 0 else "NovaSeq"
        for j in range(8):
            sample_idx += 1
            sid = f"S{sample_idx:02d}"
            diag = "case" if j % 2 == 0 else "ctrl"
            age = 25.0 + (j // 2) * 10.0
            c_val = "A" if j < 4 else "B"
            noise = float(rng.normal(0.0, 0.12))
            # Orthogonal strong project random intercept + diagnosis & age effects on shannon
            shannon = 3.0 + study_offsets[st] + (1.2 if diag == "case" else 0.0) + 0.05 * (age - 40.0) + noise
            observed = 50.0 + study_offsets[st] * 10.0 + (12.0 if diag == "case" else 0.0) + noise * 3.0
            alpha_lines.append(f"{sid}\t5000\t2000\t{observed:.4f}\t{shannon:.4f}")
            meta_lines.append(f"{sid}\t{st}\t{diag}\t{age:.1f}\t{plat}\t{c_val}")

    alpha_path = tmp_path / "alpha_samples.tsv"
    meta_path = tmp_path / "metadata.tsv"
    alpha_path.write_text("\n".join(alpha_lines) + "\n", encoding="utf-8")
    meta_path.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")
    return alpha_path, meta_path


def test_alpha_lmm_ml_lrt_icc_bh_and_constant_within_group(tmp_path):
    ws = Workspace.create(tmp_path / "ws_lmm", name="ws_lmm")
    alpha_path, meta_path = _multi_study_alpha_and_meta(tmp_path)

    res = alpha_lmm.run_alpha_lmm(
        ws,
        metadata_path=meta_path,
        alpha_table_path=alpha_path,
        group_col="study",
        predictors=["diagnosis", "age", "platform", "C"],
    )
    assert res["estimation"] == "ML (reml=False)"
    assert res["samples_common"] == 48
    assert res["models_total"] == 8  # 2 metrics x 4 predictors
    assert res["models_testable"] == 6  # platform is constant within every study -> 2 untestable
    assert res["models_untestable"] == 2

    by_pair = {(r["metric"], r["predictor"]): r for r in res["results"]}

    # Strong planted diagnosis effect on shannon
    diag_sh = by_pair[("shannon_mean", "diagnosis")]
    assert diag_sh["testable"] is True
    assert diag_sh["predictor_type"] == "categorical"
    assert diag_sh["n_groups"] == 6
    assert diag_sh["n_groups_with_variation"] == 6
    assert diag_sh["df"] == 1
    assert diag_sh["lrt_stat"] > 20.0
    assert diag_sh["p_value"] < 0.001
    assert diag_sh["q_value_bh"] is not None and diag_sh["q_value_bh"] >= diag_sh["p_value"]
    assert diag_sh["icc"] > 0.3  # substantial study random-intercept variance

    # Continuous numeric predictor (age)
    age_sh = by_pair[("shannon_mean", "age")]
    assert age_sh["testable"] is True
    assert age_sh["predictor_type"] == "numeric"
    assert age_sh["p_value"] < 0.05

    # Study-confounded predictor (platform does not vary within any study)
    plat_sh = by_pair[("shannon_mean", "platform")]
    assert plat_sh["testable"] is False
    assert plat_sh["n_groups_with_variation"] == 0
    assert "não varia dentro de nenhum grupo" in plat_sh["reason"]

    # Patsy-reserved column name "C" works cleanly without formula collision
    c_sh = by_pair[("shannon_mean", "C")]
    assert c_sh["testable"] is True
    assert c_sh["df"] == 1

    # No opinion words, no em/en dashes, valid ledger
    raw = (ws.metrics_dir / "alpha_lmm.json").read_text(encoding="utf-8")
    assert "\u2014" not in raw and "\u2013" not in raw
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw.lower())
    assert ws.ledger.entries()[-1]["event"] == "alpha_lmm_recorded"
    assert ws.ledger.verify().ok


def test_alpha_lmm_refusals(tmp_path):
    ws = Workspace.create(tmp_path / "ws_lmm_ref", name="ws_lmm_ref")
    alpha_path, meta_path = _multi_study_alpha_and_meta(tmp_path)

    with pytest.raises(alpha_lmm.AlphaLmmRefused):
        alpha_lmm.run_alpha_lmm(ws, metadata_path=meta_path, alpha_table_path=alpha_path, predictors=["study"], group_col="study")
    with pytest.raises(alpha_lmm.AlphaLmmRefused):
        alpha_lmm.run_alpha_lmm(ws, metadata_path=meta_path, alpha_table_path=alpha_path, predictors=["missing_col"], group_col="study")
    with pytest.raises(alpha_lmm.AlphaLmmRefused):
        alpha_lmm.run_alpha_lmm(ws, metadata_path=meta_path, alpha_table_path=alpha_path, predictors=["diagnosis"], group_col="missing_group")
    with pytest.raises(alpha_lmm.AlphaLmmRefused):
        alpha_lmm.run_alpha_lmm(ws, metadata_path=meta_path, alpha_table_path=tmp_path / "nope.tsv", predictors=["diagnosis"])


def _count_table(tmp_path):
    # 12 features x 6 samples with diverse library sizes: 40, 80, 120, 200, 300, 400
    rows = ["feature_id\tS1\tS2\tS3\tS4\tS5\tS6"]
    weights = [30, 20, 15, 10, 8, 6, 4, 3, 2, 1, 1, 0]
    totals = [40, 80, 120, 200, 300, 400]
    rng = np.random.default_rng(7)
    probs = np.array(weights, dtype=float)
    probs[-1] = 0.5
    probs = probs / probs.sum()
    cols = [rng.multinomial(t, probs) for t in totals]
    for i in range(len(weights)):
        vals = "\t".join(str(int(cols[j][i])) for j in range(len(totals)))
        rows.append(f"ASV{i+1:02d}\t{vals}")
    p = tmp_path / "counts.tsv"
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return p


def test_rarefaction_curve_determinism_retention_and_goods_coverage(tmp_path):
    ws1 = Workspace.create(tmp_path / "ws_rc1", name="ws_rc1")
    ws2 = Workspace.create(tmp_path / "ws_rc2", name="ws_rc2")
    tbl = _count_table(tmp_path)

    r1 = rarefaction.run_rarefaction_curve(
        ws1, table_path=tbl, depths=[20, 60, 150, 300], iterations=8, seed=42
    )
    r2 = rarefaction.run_rarefaction_curve(
        ws2, table_path=tbl, depths=[20, 60, 150, 300], iterations=8, seed=42
    )
    assert r1["depth_summary"] == r2["depth_summary"]
    assert (ws1.metrics_dir / "rarefaction_curve.tsv").read_text(encoding="utf-8") == (
        ws2.metrics_dir / "rarefaction_curve.tsv"
    ).read_text(encoding="utf-8")

    by_d = {d["depth"]: d for d in r1["depth_summary"]}
    assert by_d[20]["samples_retained"] == 6 and by_d[20]["samples_dropped"] == 0
    assert by_d[60]["samples_retained"] == 5 and by_d[60]["samples_dropped"] == 1
    assert by_d[150]["samples_retained"] == 3 and by_d[150]["samples_dropped"] == 3
    assert by_d[300]["samples_retained"] == 2 and by_d[300]["samples_dropped"] == 4

    assert by_d[300]["observed_median"] >= by_d[20]["observed_median"]
    for d in r1["depth_summary"]:
        assert 0.0 <= d["goods_coverage_median"] <= 1.0
    assert by_d[60]["slope_observed_per_1k_reads"] is not None
    assert by_d[20]["slope_observed_per_1k_reads"] is None

    raw = (ws1.metrics_dir / "rarefaction_curve.json").read_text(encoding="utf-8")
    assert "\u2014" not in raw and "\u2013" not in raw
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw.lower())
    assert ws1.ledger.entries()[-1]["event"] == "rarefaction_curve_recorded"
    assert ws1.ledger.verify().ok


def test_rarefaction_curve_refusals(tmp_path):
    ws = Workspace.create(tmp_path / "ws_rc_ref", name="ws_rc_ref")
    tbl = _count_table(tmp_path)
    with pytest.raises(rarefaction.RarefactionRefused):
        rarefaction.run_rarefaction_curve(ws, table_path=tbl, depths=[99999])
    with pytest.raises(rarefaction.RarefactionRefused):
        rarefaction.run_rarefaction_curve(ws, table_path=tbl, steps=1)
    with pytest.raises(rarefaction.RarefactionRefused):
        rarefaction.run_rarefaction_curve(ws, table_path=tbl, iterations=0)

    prop_tbl = tmp_path / "props.tsv"
    prop_tbl.write_text("feature_id\tS1\tS2\nASV1\t0.6\t0.4\nASV2\t0.4\t0.6\n", encoding="utf-8")
    with pytest.raises(rarefaction.RarefactionRefused):
        rarefaction.run_rarefaction_curve(ws, table_path=prop_tbl, steps=4)


def test_cli_mcp_report_and_ui_integration_for_alpha_lmm_and_rarefaction(tmp_path, capsys):
    pytest.importorskip("mcp")
    from amplisentinel.mcp_server import build_server

    ws = Workspace.create(tmp_path / "ws_full", name="ws_full")
    ws.runs_file.write_text("runs:\n  P1: {}\n", encoding="utf-8")
    ws.state.register(["P1"])

    alpha_path, meta_path = _multi_study_alpha_and_meta(ws.root)
    tbl_path = _count_table(ws.root)

    # Copy alpha_samples.tsv into default metrics location to test zero --alpha-table CLI default
    ws.metrics_dir.mkdir(parents=True, exist_ok=True)
    (ws.metrics_dir / "alpha_samples.tsv").write_text(alpha_path.read_text(encoding="utf-8"), encoding="utf-8")

    assert main(["-w", str(ws.root), "alpha-lmm", "--metadata", str(meta_path), "--predictors", "diagnosis,age"]) == 0
    assert main(["-w", str(ws.root), "rarefaction-curve", "--table", str(tbl_path), "--steps", "5", "--iterations", "5", "--seed", "7"]) == 0
    capsys.readouterr()

    assert main(["-w", str(ws.root), "show", "alpha-lmm"]) == 0
    lmm_shown = json.loads(capsys.readouterr().out)
    assert lmm_shown["alpha_lmm"]["models_testable"] == 4

    assert main(["-w", str(ws.root), "show", "rarefaction-curve"]) == 0
    rc_shown = json.loads(capsys.readouterr().out)
    assert len(rc_shown["rarefaction_curve"]["depths"]) == 5

    # MCP read-only queries return identical hashes
    srv = build_server(ws)

    async def go():
        a_mcp = json.loads((await srv.call_tool("alpha_lmm_report", {})).content[0].text)
        r_mcp = json.loads((await srv.call_tool("rarefaction_curve_report", {})).content[0].text)
        return a_mcp, r_mcp

    a_mcp, r_mcp = asyncio.run(go())
    assert a_mcp["source"]["sha256"] == lmm_shown["source"]["sha256"]
    assert r_mcp["source"]["sha256"] == rc_shown["source"]["sha256"]

    # HTML report includes both sections and inline SVG rarefaction polyline
    html_text, meta = report.render_report_html(ws, generated_at="2026-12-19T23:45:00Z")
    assert "Mixed-effects alpha diversity LRT" in html_text
    assert "Rarefaction curves" in html_text
    assert "Rarefaction curve (median observed features)" in html_text
    assert "<polyline" in html_text
    assert meta["bioinfo_count"] >= 2

    # UI build_args validates both actions
    assert ui.build_args(ws, "alpha-lmm", {"metadata": "metadata.tsv", "predictors": "diagnosis,age", "group_col": "study"})[0] == "alpha-lmm"
    assert ui.build_args(ws, "rarefaction-curve", {"table": "counts.tsv", "steps": "5", "iterations": "5", "seed": "7"})[0] == "rarefaction-curve"
    assert ws.ledger.verify().ok
