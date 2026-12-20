"""Phase 3 hardening: input refusals and edge cases shared by the Session 5 modules.

Covers the bugs found in Session 6:
- output ``prefix`` could escape ``.amplisentinel/metrics`` ("../x", "a/b");
- infinite counts crashed sensitivity/source-track/outlier-audit instead of refusing;
- repeated sample/feature labels were silently renamed by pandas;
- asymmetric distance matrices were silently averaged.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist, squareform

from amplisentinel import (
    cli,
    common,
    env_gradient,
    niche_audit,
    outlier_audit,
    sensitivity,
    source_track,
    temporal_dynamics,
)
from amplisentinel.workspace import Workspace

N = 12


def _ws(tmp_path: Path) -> Workspace:
    assert cli.main(["new", str(tmp_path / "ws"), "--name", "ws"]) == 0
    return Workspace.open(tmp_path / "ws")


def _meta(tmp_path: Path, samples: list[str]) -> Path:
    n = len(samples)
    meta = pd.DataFrame(
        {
            "sample": samples,
            "group": (["A", "B"] * n)[:n],
            "time": [float(i % 4) for i in range(n)],
            "subject": [f"P{i // 4}" for i in range(n)],
            "SourceSink": ["source"] * 4 + ["sink"] * (n - 4),
            "Env": ["soil", "soil", "agua", "agua"] + [""] * (n - 4),
            "pH": np.linspace(4.0, 8.0, n),
            "temp": np.linspace(25.0, 10.0, n) ** 1.3,
            "lat": np.linspace(-23.0, -22.0, n),
            "lon": np.linspace(-46.0, -45.0, n),
        }
    )
    p = tmp_path / "meta.tsv"
    meta.to_csv(p, sep="\t", index=False)
    return p


def _counts(rows: list[str], cols: list[str], seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.poisson(20, (len(rows), len(cols))), index=rows, columns=cols)


def _runners(ws, table, meta, tag):
    return {
        "sensitivity": (
            sensitivity.SensitivityRefused,
            lambda: sensitivity.run_sensitivity(
                ws, table_path=table, metadata_path=meta, group_col="group",
                prevalences=[0.0], pseudocounts=[0.5], permutations=19, prefix=f"s_{tag}",
            ),
        ),
        "niche": (
            niche_audit.NicheAuditRefused,
            lambda: niche_audit.run_niche_audit(ws, table_path=table, permutations=19, prefix=f"n_{tag}"),
        ),
        "outlier": (
            outlier_audit.OutlierAuditRefused,
            lambda: outlier_audit.run_outlier_audit(ws, table_path=table, pcs=3, prefix=f"o_{tag}"),
        ),
        "source": (
            source_track.SourceTrackRefused,
            lambda: source_track.run_source_track(
                ws, table_path=table, metadata_path=meta, bootstraps=5, prefix=f"st_{tag}"
            ),
        ),
        "temporal": (
            temporal_dynamics.TemporalDynamicsRefused,
            lambda: temporal_dynamics.run_temporal_dynamics(
                ws, table_path=table, metadata_path=meta, time_col="time",
                subject_col="subject", permutations=19, prefix=f"td_{tag}",
            ),
        ),
    }


# ---------------------------------------------------------------- prefix safety


@pytest.mark.parametrize("bad", ["../x", "a/b", "..", "a\\b", "", ".hidden", "-x", "x" * 200, "evil\x00"])
def test_safe_prefix_rejects_unsafe_values(bad):
    with pytest.raises(ValueError):
        common.safe_prefix(bad)


@pytest.mark.parametrize("good", ["sensitivity", "run_01", "Proj-A.v2", "x"])
def test_safe_prefix_accepts_plain_tokens(good):
    assert common.safe_prefix(good) == good
    assert common.safe_prefix(None) is None


def test_module_prefix_traversal_refused_and_nothing_written(tmp_path):
    ws = _ws(tmp_path)
    samples = [f"S{i}" for i in range(N)]
    table = tmp_path / "t.tsv"
    _counts([f"A{i}" for i in range(10)], samples).to_csv(table, sep="\t")
    meta = _meta(tmp_path, samples)
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    for name, (exc, _fn) in _runners(ws, table, meta, "x").items():
        # rebuild each runner with a traversal prefix
        bad = {
            "sensitivity": lambda: sensitivity.run_sensitivity(
                ws, table_path=table, metadata_path=meta, group_col="group",
                prevalences=[0.0], pseudocounts=[0.5], permutations=19, prefix="../../evil",
            ),
            "niche": lambda: niche_audit.run_niche_audit(ws, table_path=table, permutations=19, prefix="../evil"),
            "outlier": lambda: outlier_audit.run_outlier_audit(ws, table_path=table, prefix="a/b"),
            "source": lambda: source_track.run_source_track(
                ws, table_path=table, metadata_path=meta, bootstraps=0, prefix="../evil"
            ),
            "temporal": lambda: temporal_dynamics.run_temporal_dynamics(
                ws, table_path=table, metadata_path=meta, time_col="time", permutations=19, prefix="..\\evil"
            ),
        }[name]
        with pytest.raises(exc, match="prefix inválido"):
            bad()
    after = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    assert before == after
    assert not list(tmp_path.rglob("evil*"))
    assert ws.ledger.verify().ok


def test_cli_prefix_traversal_refused_for_any_command(tmp_path, capsys):
    ws = _ws(tmp_path)
    samples = [f"S{i}" for i in range(N)]
    table = tmp_path / "t.tsv"
    _counts([f"A{i}" for i in range(10)], samples).to_csv(table, sep="\t")
    for cmd in (
        ["niche-audit", "--table", str(table), "--prefix", "../evil"],
        ["outlier-audit", "--table", str(table), "--prefix", "a/b"],
        ["clr", "--table", str(table), "--min-prevalence", "0", "--prefix", "../../evil"],
    ):
        capsys.readouterr()
        assert cli.main(["-w", str(ws.root), *cmd]) == 2
        assert "prefix inválido" in capsys.readouterr().err
    assert not list(tmp_path.rglob("evil*"))
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------- table validation


def test_infinite_values_refused_by_all_modules(tmp_path):
    ws = _ws(tmp_path)
    samples = [f"S{i}" for i in range(N)]
    c = _counts([f"A{i}" for i in range(10)], samples).astype(float)
    c.iloc[2, 2] = np.inf
    table = tmp_path / "inf.tsv"
    c.to_csv(table, sep="\t")
    meta = _meta(tmp_path, samples)
    for name, (exc, fn) in _runners(ws, table, meta, "inf").items():
        with pytest.raises(exc, match="infinitos"):
            fn()
    assert ws.ledger.verify().ok


def test_repeated_sample_labels_refused(tmp_path):
    ws = _ws(tmp_path)
    samples = [f"S{i}" for i in range(N)]
    c = _counts([f"A{i}" for i in range(10)], samples)
    c.columns = samples[:-1] + [samples[0]]
    table = tmp_path / "dup.tsv"
    c.to_csv(table, sep="\t")
    meta = _meta(tmp_path, samples)
    for name, (exc, fn) in _runners(ws, table, meta, "dup").items():
        with pytest.raises(exc, match="coluna repetidos: S0"):
            fn()


def test_repeated_feature_labels_refused(tmp_path):
    ws = _ws(tmp_path)
    samples = [f"S{i}" for i in range(N)]
    c = _counts([f"A{i}" for i in range(9)] + ["A0"], samples)
    table = tmp_path / "dupf.tsv"
    c.to_csv(table, sep="\t")
    with pytest.raises(niche_audit.NicheAuditRefused, match="linha repetidos: A0"):
        niche_audit.run_niche_audit(ws, table_path=table, permutations=19)


def test_all_zero_table_refused_everywhere(tmp_path):
    ws = _ws(tmp_path)
    samples = [f"S{i}" for i in range(N)]
    table = tmp_path / "zero.tsv"
    (_counts([f"A{i}" for i in range(10)], samples) * 0).to_csv(table, sep="\t")
    meta = _meta(tmp_path, samples)
    for name, (exc, fn) in _runners(ws, table, meta, "zero").items():
        with pytest.raises(exc):
            fn()
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------- edge cases that must succeed


def _finite_json(obj) -> str:
    return json.dumps(obj, default=str, allow_nan=False, ensure_ascii=False)


def test_unicode_ids_tied_values_and_empty_sample_produce_finite_json(tmp_path):
    ws = _ws(tmp_path)
    samples = [f"Amostra_ã{i}" for i in range(N)]
    rows = [f"ASV_ç{i}" for i in range(10)]
    c = _counts(rows, samples)
    c.iloc[:, 5] = 0  # one empty sample
    c.iloc[3, :] = 7  # perfectly tied feature
    table = tmp_path / "uni.tsv"
    c.to_csv(table, sep="\t")
    meta = _meta(tmp_path, samples)
    mentions = 0
    for name, (_exc, fn) in _runners(ws, table, meta, "uni").items():
        text = _finite_json(fn())
        mentions += "Amostra_ã" in text or "ASV_ç" in text
    # per-sample modules (outlier/source/temporal) keep Unicode labels intact
    assert mentions >= 2
    assert any("Amostra_ã" in f.read_text(encoding="utf-8") for f in (ws.home / "metrics").glob("*.tsv"))
    assert ws.ledger.verify().ok


def test_single_taxon_refused_or_finite(tmp_path):
    ws = _ws(tmp_path)
    samples = [f"S{i}" for i in range(N)]
    table = tmp_path / "one.tsv"
    _counts(["A0"], samples).to_csv(table, sep="\t")
    meta = _meta(tmp_path, samples)
    for name, (exc, fn) in _runners(ws, table, meta, "one").items():
        try:
            _finite_json(fn())
        except exc:
            pass
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------- distance matrices


def _dist_file(tmp_path: Path, samples: list[str], D: np.ndarray, name: str) -> Path:
    p = tmp_path / f"{name}.tsv"
    pd.DataFrame(D, index=samples, columns=samples).to_csv(p, sep="\t")
    return p


def test_env_gradient_refuses_asymmetric_and_nonzero_diagonal(tmp_path):
    ws = _ws(tmp_path)
    samples = [f"S{i}" for i in range(N)]
    meta = _meta(tmp_path, samples)
    rng = np.random.default_rng(5)
    A = np.abs(rng.normal(size=(N, N)))
    np.fill_diagonal(A, 0.0)
    with pytest.raises(env_gradient.EnvGradientRefused, match="não é simétrica"):
        env_gradient.run_env_gradient(
            ws, dist_path=_dist_file(tmp_path, samples, A, "asym"), metadata_path=meta,
            env_cols=["pH"], permutations=19,
        )
    S = (A + A.T) / 2
    S[0, 0] = 0.5
    with pytest.raises(env_gradient.EnvGradientRefused, match="diagonal"):
        env_gradient.run_env_gradient(
            ws, dist_path=_dist_file(tmp_path, samples, S, "diag"), metadata_path=meta,
            env_cols=["pH"], permutations=19,
        )
    assert ws.ledger.verify().ok


def test_env_gradient_tolerates_float_noise_and_refuses_constant_env(tmp_path):
    ws = _ws(tmp_path)
    samples = [f"S{i}" for i in range(N)]
    meta = _meta(tmp_path, samples)
    rng = np.random.default_rng(9)
    D = squareform(pdist(rng.random((N, 4)), metric="euclidean"))
    D_noisy = D + np.triu(np.full((N, N), 1e-12), 1)
    r = env_gradient.run_env_gradient(
        ws, dist_path=_dist_file(tmp_path, samples, D_noisy, "noisy"), metadata_path=meta,
        env_cols=["pH", "temp"], spatial_cols=["lat", "lon"], permutations=19,
    )
    assert r["samples_analyzed"] == N
    _finite_json(r)
    const = pd.read_csv(meta, sep="\t")
    const["temp"] = 20.0
    const.to_csv(tmp_path / "meta_const.tsv", sep="\t", index=False)
    with pytest.raises(env_gradient.EnvGradientRefused, match="variância zero"):
        env_gradient.run_env_gradient(
            ws, dist_path=_dist_file(tmp_path, samples, D, "clean"), metadata_path=tmp_path / "meta_const.tsv",
            env_cols=["pH", "temp"], permutations=19,
        )


# ---------------------------------------------------------------- CLI end to end for Session 5 commands


def test_cli_sensitivity_env_outlier_temporal_success_and_refusal(tmp_path, capsys):
    ws = _ws(tmp_path)
    samples = [f"S{i}" for i in range(N)]
    table = tmp_path / "t.tsv"
    c = _counts([f"A{i}" for i in range(15)], samples)
    c.to_csv(table, sep="\t")
    meta = _meta(tmp_path, samples)
    rel = c.div(c.sum(axis=0), axis=1).T.values
    dist = _dist_file(tmp_path, samples, squareform(pdist(rel, "braycurtis")), "bc")
    w = ["-w", str(ws.root)]
    ok_cmds = [
        ["sensitivity", "--table", str(table), "--metadata", str(meta), "--group-col", "group",
         "--prevalences", "0,0.5", "--pseudocounts", "0.5", "--permutations", "19"],
        ["env-gradient", "--dist", str(dist), "--metadata", str(meta), "--env-cols", "pH,temp",
         "--spatial-cols", "lat,lon", "--permutations", "19"],
        ["outlier-audit", "--table", str(table), "--metadata", str(meta), "--group-col", "group", "--pcs", "3"],
        ["temporal-dynamics", "--table", str(table), "--metadata", str(meta), "--time-col", "time",
         "--subject-col", "subject", "--perturbation-time", "1", "--permutations", "19"],
    ]
    for cmd in ok_cmds:
        capsys.readouterr()
        assert cli.main([*w, *cmd]) == 0, cmd
        out = capsys.readouterr().out
        assert "sha256=" in out
    metrics = ws.home / "metrics"
    for stem in ("sensitivity", "env_gradient", "outlier_audit", "temporal_dynamics"):
        assert (metrics / f"{stem}.json").is_file(), stem
    bad_cmds = [
        ["sensitivity", "--table", str(table), "--metadata", str(meta), "--group-col", "group",
         "--prevalences", "abc", "--pseudocounts", "0.5"],
        ["sensitivity", "--table", str(table), "--metadata", str(meta), "--group-col", "nada",
         "--prevalences", "0", "--pseudocounts", "0.5", "--permutations", "19"],
        ["env-gradient", "--dist", str(dist), "--metadata", str(meta), "--env-cols", "fantasma"],
        ["outlier-audit", "--table", str(table), "--pcs", "0"],
        ["temporal-dynamics", "--table", str(table), "--metadata", str(meta), "--time-col", "nada"],
    ]
    for cmd in bad_cmds:
        capsys.readouterr()
        assert cli.main([*w, *cmd]) == 2, cmd
        assert "recusado" in capsys.readouterr().err
    assert ws.ledger.verify().ok
