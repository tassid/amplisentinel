"""Session 7: performance paths, perturbation counts, MCP/report/UI with real outputs, help and docs audit.

- ``env_gradient._mantel_perm_test`` fast path must give the same statistic and
  p-value as one ``_corr_pair`` call per permutation (same RNG stream).
- ``source_track._em_mixture_batch`` must match ``_em_mixture`` row by row.
- ``temporal-dynamics`` reports how many samples/subjects fall before and after
  a declared perturbation, and refuses a non-finite perturbation time.
- Every Phase 3 artifact is readable through MCP, the HTML report and the UI.
- Every CLI option has help text and every ledger event in code is documented.
"""

from __future__ import annotations

import ast
import asyncio
import http.client
import json
import re
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist, squareform

from amplisentinel import (
    cli,
    cli_help,
    env_gradient,
    niche_audit,
    outlier_audit,
    report,
    sensitivity,
    source_track,
    temporal_dynamics,
    ui,
)
from amplisentinel.workspace import Workspace
from tests._opinion import assert_no_opinion

ROOT = Path(__file__).resolve().parents[1]
OPINION_WORDS = (
    "recomend", "sugerimos", "sugere-se", "ideal", "melhor valor", "ruim", "suspeit",
    "should", "recommend", "we suggest", "good", "bad",
)


def _ws(tmp_path: Path) -> Workspace:
    assert cli.main(["new", str(tmp_path / "ws"), "--name", "ws"]) == 0
    return Workspace.open(tmp_path / "ws")


def _write_inputs(tmp_path: Path, n: int = 24, f: int = 40, seed: int = 5) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    samples = [f"S{i:02d}" for i in range(n)]
    feats = [f"F{i:02d}" for i in range(f)]
    counts = rng.poisson(rng.gamma(0.8, 15.0, f)[:, None], (f, n)) + 1
    table = tmp_path / "counts.tsv"
    pd.DataFrame(counts, index=feats, columns=samples).to_csv(table, sep="\t")
    meta = pd.DataFrame(
        {
            "sample": samples,
            "group": (["A", "B"] * n)[:n],
            "time": [float(i % 6) for i in range(n)],
            "subject": [f"P{i // 6}" for i in range(n)],
            "SourceSink": ["source"] * 6 + ["sink"] * (n - 6),
            "Env": ["solo", "solo", "agua", "agua", "ar", "ar"] + [""] * (n - 6),
            "pH": rng.normal(6.0, 1.0, n),
            "temp": rng.normal(20.0, 3.0, n),
            "lat": rng.uniform(-23.0, -22.0, n),
            "lon": rng.uniform(-46.0, -45.0, n),
        }
    )
    meta_p = tmp_path / "meta.tsv"
    meta.to_csv(meta_p, sep="\t", index=False)
    d = squareform(pdist((counts / counts.sum(axis=0)).T, metric="braycurtis"))
    dist_p = tmp_path / "dist.tsv"
    pd.DataFrame(d, index=samples, columns=samples).to_csv(dist_p, sep="\t")
    return {"table": table, "meta": meta_p, "dist": dist_p}


# ---------------------------------------------------------------- Mantel fast path


def _mantel_reference(d_comm, d_other, *, method, permutations, seed, two_sided):
    """Previous implementation: one _corr_pair call per permutation."""
    rng = np.random.default_rng(seed)
    n = d_comm.shape[0]
    iu = np.triu_indices(n, k=1)
    v1 = d_comm[iu]
    r_obs = env_gradient._corr_pair(v1, d_other[iu], method)
    if r_obs is None:
        return None, None
    exceed = 0
    for _ in range(permutations):
        perm = rng.permutation(n)
        rp = env_gradient._corr_pair(v1, d_other[np.ix_(perm, perm)][iu], method)
        if rp is None:
            continue
        if (abs(rp) >= abs(r_obs) - 1e-12) if two_sided else (rp >= r_obs - 1e-12):
            exceed += 1
    return r_obs, (exceed + 1) / (permutations + 1)


@pytest.mark.parametrize("method", ["spearman", "pearson"])
@pytest.mark.parametrize("two_sided", [True, False])
def test_mantel_fast_path_matches_reference(method, two_sided):
    rng = np.random.default_rng(11)
    pts = rng.normal(size=(18, 3))
    d_comm = squareform(pdist(pts))
    # Rounded environmental distances create many ties (Spearman average ranks).
    d_other = np.round(squareform(pdist(pts[:, :1] + rng.normal(scale=0.5, size=(18, 1)))), 1)
    for seed in (1, 42, 2024):
        fast = env_gradient._mantel_perm_test(
            d_comm, d_other, method=method, permutations=199,
            rng=np.random.default_rng(seed), two_sided=two_sided,
        )
        ref = _mantel_reference(d_comm, d_other, method=method, permutations=199, seed=seed, two_sided=two_sided)
        assert fast[0] == pytest.approx(ref[0], abs=1e-12)
        assert fast[1] == pytest.approx(ref[1], abs=1e-12)


def test_mantel_constant_matrix_returns_none():
    d = squareform(pdist(np.arange(10, dtype=float)[:, None]))
    const = np.ones_like(d)
    np.fill_diagonal(const, 0.0)
    assert env_gradient._mantel_perm_test(
        d, const, method="spearman", permutations=19, rng=np.random.default_rng(0)
    ) == (None, None)


# ---------------------------------------------------------------- batched EM


def test_em_batch_matches_single_rows():
    rng = np.random.default_rng(3)
    profiles = rng.dirichlet(np.ones(50), size=4)
    rows = [rng.multinomial(500, rng.dirichlet(np.ones(50))) for _ in range(6)]
    rows.append(np.zeros(50, dtype=int))  # zero row keeps the uniform start
    sparse = np.zeros(50)
    sparse[:3] = [5, 0, 7]
    rows.append(sparse)
    counts = np.vstack(rows).astype(float)
    batch = source_track._em_mixture_batch(counts, profiles, max_iter=300, tol=1e-9)
    for i in range(counts.shape[0]):
        single, _, _, _ = source_track._em_mixture(counts[i], profiles, max_iter=300, tol=1e-9)
        np.testing.assert_allclose(batch[i], single, atol=1e-10)
    np.testing.assert_allclose(batch.sum(axis=1), 1.0, atol=1e-12)


def test_source_track_bootstrap_deterministic(tmp_path):
    inp = _write_inputs(tmp_path)
    ws = _ws(tmp_path)
    kw = {"table_path": inp["table"], "metadata_path": inp["meta"], "bootstraps": 15, "seed": 9}
    a = source_track.run_source_track(ws, prefix="st_a", **kw)
    b = source_track.run_source_track(ws, prefix="st_b", **kw)
    assert a["sinks"] == b["sinks"]
    for sink in a["sinks"]:
        for ci in sink["bootstrap_ci95"].values():
            assert 0.0 <= ci["ci95_low"] <= ci["ci95_high"] <= 1.0
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------- temporal perturbation counts


def test_temporal_perturbation_counts(tmp_path):
    inp = _write_inputs(tmp_path)
    ws = _ws(tmp_path)
    base = {"table_path": inp["table"], "metadata_path": inp["meta"], "time_col": "time",
                "subject_col": "subject", "permutations": 19}

    mid = temporal_dynamics.run_temporal_dynamics(ws, perturbation_time=2.0, prefix="td_mid", **base)
    res = mid["resilience"]
    assert res["samples_at_or_before"] == 12 and res["samples_after"] == 12
    assert res["subjects_evaluated"] == 4
    assert res["subjects_without_pre_samples"] == 0 and res["subjects_without_post_samples"] == 0
    assert res["subjects_not_evaluated"] == []

    late = temporal_dynamics.run_temporal_dynamics(ws, perturbation_time=99.0, prefix="td_late", **base)
    res = late["resilience"]
    assert res["samples_after"] == 0 and res["samples_at_or_before"] == 24
    assert res["subjects_evaluated"] == 0
    assert res["subjects_without_post_samples"] == 4
    assert res["subjects_not_evaluated"] == ["P0", "P1", "P2", "P3"]
    assert res["per_subject"] == [] and res["recovery_index_summary"]["n"] == 0
    assert "resilience_tsv" not in late["artifacts"]

    early = temporal_dynamics.run_temporal_dynamics(ws, perturbation_time=-1.0, prefix="td_early", **base)
    assert early["resilience"]["subjects_without_pre_samples"] == 4

    none = temporal_dynamics.run_temporal_dynamics(ws, prefix="td_none", **base)
    assert none["resilience"] is None

    events = [e for e in ws.ledger.entries() if e.get("event") == "temporal_dynamics_recorded"]
    got = [e["data"]["resilience_subjects_evaluated"] for e in events]
    assert got == [4, 0, 0, None]
    assert ws.ledger.verify().ok
    text = json.dumps(late, ensure_ascii=False).lower()
    assert_no_opinion(text, OPINION_WORDS)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_temporal_refuses_non_finite_perturbation(tmp_path, value):
    inp = _write_inputs(tmp_path)
    ws = _ws(tmp_path)
    with pytest.raises(temporal_dynamics.TemporalDynamicsRefused, match="finito"):
        temporal_dynamics.run_temporal_dynamics(
            ws, table_path=inp["table"], metadata_path=inp["meta"], time_col="time",
            perturbation_time=value, permutations=19,
        )
    assert not list(ws.metrics_dir.glob("temporal_dynamics*"))


def test_temporal_cli_refuses_nan(tmp_path, capsys):
    inp = _write_inputs(tmp_path)
    ws = _ws(tmp_path)
    rc = cli.main([
        "-w", str(ws.root), "temporal-dynamics", "--table", str(inp["table"]),
        "--metadata", str(inp["meta"]), "--time-col", "time", "--perturbation-time", "nan",
        "--permutations", "19",
    ])
    assert rc == 2
    assert "finito" in capsys.readouterr().err


# ---------------------------------------------------------------- MCP / report / UI with real outputs

PHASE3_KINDS = ("sensitivity", "niche_audit", "env_gradient", "outlier_audit", "source_track", "temporal_dynamics")


@pytest.fixture
def phase3_ws(tmp_path):
    inp = _write_inputs(tmp_path)
    ws = _ws(tmp_path)
    sensitivity.run_sensitivity(ws, table_path=inp["table"], metadata_path=inp["meta"], group_col="group",
                                prevalences=[0.0, 0.2], pseudocounts=[0.5], permutations=19)
    niche_audit.run_niche_audit(ws, table_path=inp["table"], metadata_path=inp["meta"], group_col="group",
                                permutations=19)
    env_gradient.run_env_gradient(ws, dist_path=inp["dist"], metadata_path=inp["meta"], env_cols=["pH", "temp"],
                                  spatial_cols=["lat", "lon"], permutations=19)
    outlier_audit.run_outlier_audit(ws, table_path=inp["table"])
    source_track.run_source_track(ws, table_path=inp["table"], metadata_path=inp["meta"], bootstraps=5)
    temporal_dynamics.run_temporal_dynamics(ws, table_path=inp["table"], metadata_path=inp["meta"],
                                            time_col="time", subject_col="subject", perturbation_time=2.0,
                                            permutations=19)
    return ws


def test_phase3_outputs_through_mcp(phase3_ws):
    from amplisentinel.mcp_server import build_server

    ws = phase3_ws
    srv = build_server(ws)

    async def go():
        out = {}
        for kind in PHASE3_KINDS:
            res = await srv.call_tool(f"{kind}_report", {})
            out[kind] = json.loads(res.content[0].text)
        return out

    results = asyncio.run(go())
    for kind, res in results.items():
        path = ws.metrics_dir / f"{kind}.json"
        on_disk = json.loads(path.read_text(encoding="utf-8"))
        assert res[kind] == on_disk, kind
        assert res["source"]["exists"] is True
        assert len(res["source"]["sha256"]) == 64
        assert res["workspace"] == "ws"
    assert results["temporal_dynamics"]["temporal_dynamics"]["resilience"]["samples_after"] == 12


def test_phase3_outputs_in_report(phase3_ws):
    from amplisentinel.common import sha256_file

    html, _ = report.render_report_html(phase3_ws, generated_at="2026-12-20T00:00:00Z")
    for kind in PHASE3_KINDS:
        digest = sha256_file(phase3_ws.metrics_dir / f"{kind}.json")
        assert digest in html, kind
    assert "samples after t=12" in html
    assert "subjects evaluated=4" in html
    html2, _ = report.render_report_html(phase3_ws, generated_at="2026-12-20T00:00:00Z")
    assert html == html2


def test_phase3_outputs_in_ui(phase3_ws):
    srv = ui.UiServer(phase3_ws, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        def get(path):
            conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=15)
            conn.request("GET", path, headers={"Host": f"127.0.0.1:{srv.port}"})
            resp = conn.getresponse()
            body = resp.read().decode("utf-8")
            conn.close()
            return resp.status, body

        status, body = get("/bioinfo")
        assert status == 200
        for kind in PHASE3_KINDS:
            assert f"/bioinfo/artifact/{kind}" in body, kind
            st, art = get(f"/bioinfo/artifact/{kind}")
            assert st == 200, kind
            assert kind in art
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------- help and docs audit


def test_every_cli_option_has_help():
    parser = cli.build_parser()
    assert cli_help.fill_missing_help(parser) == []
    import argparse

    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    described = {ca.dest: ca.help for ca in sub._choices_actions}
    assert all(described.get(name) for name in sub.choices)

    def walk(p, name):
        for a in p._actions:
            if isinstance(a, argparse._SubParsersAction):
                for child_name, child in a.choices.items():
                    yield from walk(child, f"{name} {child_name}")
            elif not isinstance(a, argparse._HelpAction):
                yield name, a

    count = 0
    for name, action in walk(parser, ""):
        count += 1
        assert action.help, f"{name}: {action.option_strings or action.dest}"
        low = action.help.lower()
        assert "\u2014" not in low and "\u2013" not in low
        for word in OPINION_WORDS:
            assert word not in low, f"{name} {action.option_strings}: {word!r}"
    assert count > 400


@pytest.mark.parametrize("cmd", ["sensitivity", "source-track", "temporal-dynamics", "mixs-export", "refdb"])
def test_help_screens_show_defaults(cmd, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([cmd, "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "usage:" in out
    if cmd in ("sensitivity", "source-track", "temporal-dynamics"):
        assert "padrão: 42" in out  # --seed default is printed


def test_every_ledger_event_in_code_is_documented():
    events: set[str] = set()
    for path in (ROOT / "amplisentinel").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "append"
                and "ledger" in ast.unparse(node.func.value)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                events.add(node.args[0].value)
    documented = set(re.findall(r"^\| `([a-z_]+)`", (ROOT / "docs" / "ledger-events.md").read_text(encoding="utf-8"), re.MULTILINE))
    assert len(events) >= 70
    assert events - documented == set()
    assert "resilience_subjects_evaluated" in (ROOT / "docs" / "ledger-events.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------- runtime guards (generous bounds)


def test_env_gradient_runtime_guard(tmp_path):
    inp = _write_inputs(tmp_path, n=150, f=60)
    ws = _ws(tmp_path)
    t0 = time.perf_counter()
    res = env_gradient.run_env_gradient(ws, dist_path=inp["dist"], metadata_path=inp["meta"],
                                        env_cols=["pH", "temp"], spatial_cols=["lat", "lon"], permutations=199)
    elapsed = time.perf_counter() - t0
    assert res["seed"] == 42
    assert elapsed < 30.0, f"env-gradient took {elapsed:.1f}s"


def test_source_track_runtime_guard(tmp_path):
    inp = _write_inputs(tmp_path, n=120, f=300)
    ws = _ws(tmp_path)
    t0 = time.perf_counter()
    res = source_track.run_source_track(ws, table_path=inp["table"], metadata_path=inp["meta"], bootstraps=20)
    elapsed = time.perf_counter() - t0
    assert res["sinks_analyzed"] == 114
    assert elapsed < 30.0, f"source-track took {elapsed:.1f}s"


# ---------------------------------------------------------------- temporal permutation regression pin

# Values produced by the former nested-loop permutation test (commit a0c1884)
# on the data below; the vectorized loop must reproduce them exactly.
_TD_PINNED = {
    ("subject", "braycurtis"): (0.733333, 0.019728, 0.125598),
    ("subject", "aitchison"): (0.933333, -0.002566, 5.393592),
    ("subject", "jaccard"): (0.683333, -0.034793, 0.098592),
    (None, "braycurtis"): (0.566667, 0.018146, 0.127283),
    (None, "aitchison"): (0.483333, 0.042707, 5.194348),
    (None, "jaccard"): (0.633333, 0.021941, 0.105556),
}


@pytest.mark.parametrize("subject_col,metric", sorted(_TD_PINNED, key=str))
def test_temporal_permutation_matches_previous_implementation(tmp_path, subject_col, metric):
    ns, nf = 60, 80
    rng = np.random.default_rng(4)
    samples = [f"S{i}" for i in range(ns)]
    counts = rng.poisson(rng.gamma(0.5, 20, nf)[:, None], (nf, ns))
    pd.DataFrame(counts, index=[f"F{i}" for i in range(nf)], columns=samples).to_csv(tmp_path / "t.tsv", sep="\t")
    pd.DataFrame(
        {"sample": samples, "time": [float(i % 7) for i in range(ns)], "subject": [f"P{i // 7}" for i in range(ns)]}
    ).to_csv(tmp_path / "m.tsv", sep="\t", index=False)
    ws = _ws(tmp_path)
    res = temporal_dynamics.run_temporal_dynamics(
        ws, table_path=tmp_path / "t.tsv", metadata_path=tmp_path / "m.tsv", time_col="time",
        subject_col=subject_col, metric=metric, permutations=59, seed=3,
    )
    p, rho, lag1 = _TD_PINNED[(subject_col, metric)]
    assert res["distance_decay"]["permutation_p"] == p
    assert res["distance_decay"]["spearman_r"] == rho
    assert res["lag1_turnover_summary"]["median"] == lag1


def test_source_track_block_size_does_not_change_results(tmp_path, monkeypatch):
    inp = _write_inputs(tmp_path)
    ws = _ws(tmp_path)
    kw = {"table_path": inp["table"], "metadata_path": inp["meta"], "bootstraps": 7, "seed": 21}
    big = source_track.run_source_track(ws, prefix="blk_big", **kw)
    monkeypatch.setattr(source_track, "_BOOT_BLOCK_ROWS", 5)  # forces many flushes, odd boundaries
    small = source_track.run_source_track(ws, prefix="blk_small", **kw)
    assert big["sinks"] == small["sinks"]


def test_benchmark_script_smoke(capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location("bench_phase3", ROOT / "benchmarks" / "bench_phase3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--samples", "30", "--features", "40", "--permutations", "19"]) == 0
    out = capsys.readouterr().out
    data = json.loads(out[out.index("{"):])
    assert set(data["seconds"]) == set(mod.MODULES)
    assert all(v >= 0.0 for v in data["seconds"].values())
    assert data["ledger_ok"] is True
    assert data["samples"] == 30 and data["seed"] == 1


def test_every_cli_command_is_mentioned_in_docs():
    import argparse

    parser = cli.build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    text = (ROOT / "README.md").read_text(encoding="utf-8") + "".join(
        p.read_text(encoding="utf-8") for p in sorted((ROOT / "docs").glob("*.md"))
    )
    pattern = r"(amplisentinel (-w \S+\s+)?|`){}(\b|`)"
    missing = [c for c in sub.choices if not re.search(pattern.format(re.escape(c)), text)]
    assert missing == []


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "NaN"])
def test_cli_refuses_non_finite_float_options(tmp_path, capsys, value):
    inp = _write_inputs(tmp_path)
    ws = _ws(tmp_path)
    rc = cli.main(["-w", str(ws.root), "outlier-audit", "--table", str(inp["table"]), f"--pseudocount={value}"])
    assert rc == 2
    assert "--pseudocount precisa ser um número finito" in capsys.readouterr().err
    assert not list(ws.metrics_dir.glob("outlier_audit*"))
    assert ws.ledger.verify().ok


def test_cli_finite_float_options_still_accepted(tmp_path):
    inp = _write_inputs(tmp_path)
    ws = _ws(tmp_path)
    assert cli.main(["-w", str(ws.root), "outlier-audit", "--table", str(inp["table"]), "--pseudocount", "0.25"]) == 0


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_ui_refuses_non_finite_perturbation_time(tmp_path, value):
    inp = _write_inputs(tmp_path)
    ws = _ws(tmp_path)
    import shutil

    shutil.copy(inp["table"], ws.root / "counts.tsv")
    shutil.copy(inp["meta"], ws.root / "meta.tsv")
    form = {"table": "counts.tsv", "metadata": "meta.tsv", "time_col": "time", "perturbation_time": value}
    with pytest.raises(ui.UiRefused, match="finito"):
        ui.build_args(ws, "temporal-dynamics", form)
    form["perturbation_time"] = "2.5"
    assert ui.build_args(ws, "temporal-dynamics", form)[-2:] == ["--perturbation-time", "2.5"]


def test_require_finite_helper():
    from amplisentinel.common import require_finite

    require_finite(ValueError, a=1, b=0.5, c=[0.1, 2], d=None, e=True)
    for bad in (float("nan"), float("inf"), [0.1, float("-inf")]):
        with pytest.raises(ValueError, match="finito"):
            require_finite(ValueError, x=bad)
    with pytest.raises(ValueError, match="numérico"):
        require_finite(ValueError, x="abc")


@pytest.mark.parametrize(
    "call,exc",
    [
        (lambda ws, i: sensitivity.run_sensitivity(ws, table_path=i["table"], metadata_path=i["meta"], group_col="group",
                                                   prevalences=[0.0], pseudocounts=[float("nan")], permutations=19),
         sensitivity.SensitivityRefused),
        (lambda ws, i: outlier_audit.run_outlier_audit(ws, table_path=i["table"], pseudocount=float("nan")),
         outlier_audit.OutlierAuditRefused),
        (lambda ws, i: outlier_audit.run_outlier_audit(ws, table_path=i["table"], iqr_k=float("inf")),
         outlier_audit.OutlierAuditRefused),
        (lambda ws, i: source_track.run_source_track(ws, table_path=i["table"], metadata_path=i["meta"],
                                                     source_smoothing=float("nan")),
         source_track.SourceTrackRefused),
        (lambda ws, i: source_track.run_source_track(ws, table_path=i["table"], metadata_path=i["meta"], tol=float("nan")),
         source_track.SourceTrackRefused),
        (lambda ws, i: temporal_dynamics.run_temporal_dynamics(ws, table_path=i["table"], metadata_path=i["meta"],
                                                               time_col="time", pseudocount=float("nan")),
         temporal_dynamics.TemporalDynamicsRefused),
    ],
    ids=["sensitivity-pseudocount", "outlier-pseudocount", "outlier-iqr", "source-smoothing", "source-tol", "temporal-pseudocount"],
)
def test_modules_refuse_non_finite_parameters(tmp_path, call, exc):
    inp = _write_inputs(tmp_path)
    ws = _ws(tmp_path)
    with pytest.raises(exc, match="finito"):
        call(ws, inp)
    assert not any(ws.metrics_dir.glob("*.json"))
    assert ws.ledger.verify().ok


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0.0, -1.0])
def test_older_modules_refuse_non_finite_or_non_positive_pseudocount(tmp_path, value):
    from amplisentinel import compositional, diff_abund, diversity

    inp = _write_inputs(tmp_path)
    ws = _ws(tmp_path)
    df = pd.read_csv(inp["table"], sep="\t", index_col=0)
    with pytest.raises(compositional.CompositionalRefused):
        compositional.compute_clr(df, min_prevalence=0.0, pseudocount=value)
    with pytest.raises(diversity.DiversityRefused):
        diversity.run_beta(ws, table_path=inp["table"], metric="aitchison", pseudocount=value)
    with pytest.raises(diff_abund.DiffAbundRefused):
        diff_abund.run_diff_abund(ws, table_path=inp["table"], metadata_path=inp["meta"], group_col="group",
                                  method="clr_mw", pseudocount=value)
    assert ws.ledger.verify().ok


def test_older_modules_still_accept_positive_pseudocount(tmp_path):
    from amplisentinel import compositional

    inp = _write_inputs(tmp_path)
    df = pd.read_csv(inp["table"], sep="\t", index_col=0)
    clr_df, _, _ = compositional.compute_clr(df, min_prevalence=0.0, pseudocount=0.5)
    assert np.isfinite(clr_df.to_numpy()).all()
