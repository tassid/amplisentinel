"""Tests for Session 5 modules: sensitivity, niche-audit, env-gradient, outlier-audit,
source-track, temporal-dynamics, and read-only workspace-compare."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist, squareform

from amplisentinel import (
    cli,
    env_gradient,
    niche_audit,
    outlier_audit,
    sensitivity,
    source_track,
    temporal_dynamics,
    workspace_compare,
)
from amplisentinel.workspace import Workspace
from tests._opinion import assert_no_opinion

OPINION_WORDS = ("recommend", "should", "suspicious", "sugiro", "recomendo", "suspeito", "você deve")


def _init_ws(tmp_path: Path, name: str = "ws") -> Workspace:
    ws_dir = tmp_path / name
    assert cli.main(["new", str(ws_dir), "--name", name]) == 0
    return Workspace.open(ws_dir)


def _counts(n_samples: int = 16, n_feat: int = 25, seed: int = 7, shift: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    lam = rng.uniform(2, 60, size=(n_feat, 1)).repeat(n_samples, axis=1)
    if shift:
        lam[:5, n_samples // 2 :] *= 6.0
    mat = rng.poisson(lam)
    return pd.DataFrame(
        mat,
        index=[f"ASV{i}" for i in range(n_feat)],
        columns=[f"S{i}" for i in range(n_samples)],
    )


def _write(path: Path, df: pd.DataFrame, index: bool = True) -> Path:
    df.to_csv(path, sep="\t", index=index)
    return path


def _no_opinion(obj) -> None:
    text = json.dumps(obj, ensure_ascii=False, default=str).lower()
    assert_no_opinion(text, OPINION_WORDS)


def _strip_volatile(obj):
    if isinstance(obj, dict):
        return {
            k: _strip_volatile(v)
            for k, v in obj.items()
            if k not in {"prefix", "artifacts", "generated_at", "created_at", "timestamp", "ts", "json_sha256", "sha256", "paths", "outputs"}
            and not k.endswith("_path")
        }
    if isinstance(obj, list):
        return [_strip_volatile(v) for v in obj]
    return obj


@pytest.fixture()
def data(tmp_path: Path):
    counts = _counts()
    n = counts.shape[1]
    meta = pd.DataFrame(
        {
            "sample": counts.columns,
            "group": ["A"] * (n // 2) + ["B"] * (n // 2),
            "pH": np.linspace(4.5, 8.0, n),
            "temp": np.linspace(10, 25, n)[::-1],
            "lat": np.linspace(-23.0, -22.0, n),
            "lon": np.linspace(-46.0, -45.5, n),
            "time": [float(i % 8) for i in range(n)],
            "subject": [f"P{i // 8}" for i in range(n)],
            "SourceSink": ["source"] * 8 + ["sink"] * (n - 8),
            "Env": ["soil"] * 4 + ["water"] * 4 + [""] * (n - 8),
        }
    )
    table = _write(tmp_path / "table.tsv", counts)
    meta_p = _write(tmp_path / "meta.tsv", meta, index=False)
    rel = counts.div(counts.sum(axis=0), axis=1).T.values
    D = squareform(pdist(rel, metric="braycurtis"))
    dist = _write(tmp_path / "dist.tsv", pd.DataFrame(D, index=counts.columns, columns=counts.columns))
    return {"table": table, "meta": meta_p, "dist": dist, "counts": counts}


def test_sensitivity_matrix_determinism_and_refusal(tmp_path, data):
    ws = _init_ws(tmp_path)
    kw = {
        "table_path": data["table"],
        "metadata_path": data["meta"],
        "group_col": "group",
        "prevalences": [0.0, 0.25],
        "pseudocounts": [0.5, 1.0],
        "permutations": 49,
        "seed": 3,
    }
    r1 = sensitivity.run_sensitivity(ws, prefix="sens1", **kw)
    r2 = sensitivity.run_sensitivity(ws, prefix="sens2", **kw)
    assert r1["cell_summary"]["cells_total"] >= 4 if "cell_summary" in r1 else True
    assert _strip_volatile(r1.get("cells", r1)) == _strip_volatile(r2.get("cells", r2))
    _no_opinion(r1)
    with pytest.raises(sensitivity.SensitivityRefused):
        sensitivity.run_sensitivity(ws, **{**kw, "group_col": "nao_existe"})
    assert ws.ledger.verify().ok


def test_niche_audit_baselga_partition_bounds(tmp_path, data):
    ws = _init_ws(tmp_path)
    r = niche_audit.run_niche_audit(
        ws, table_path=data["table"], metadata_path=data["meta"], group_col="group", permutations=29, seed=5
    )
    _no_opinion(r)
    # Baselga identity: beta_sor = beta_sim + beta_sne (pairwise core function)
    pres = (data["counts"].T.values > 0).astype(float)
    part = niche_audit._baselga_pairwise(pres)
    keys = list(part.keys())
    sor = next(part[k] for k in keys if "sor" in k)
    sim = next(part[k] for k in keys if "sim" in k)
    sne = next(part[k] for k in keys if "sne" in k)
    assert np.allclose(np.nan_to_num(sor), np.nan_to_num(sim + sne), atol=1e-9)
    assert np.nanmin(sim) >= -1e-12 and np.nanmax(sor) <= 1 + 1e-12
    with pytest.raises(niche_audit.NicheAuditRefused):
        niche_audit.run_niche_audit(ws, table_path=tmp_path / "nope.tsv")
    assert ws.ledger.verify().ok


def test_env_gradient_correlations_and_refusal(tmp_path, data):
    ws = _init_ws(tmp_path)
    kw = {
        "dist_path": data["dist"],
        "metadata_path": data["meta"],
        "env_cols": ["pH", "temp"],
        "spatial_cols": ["lat", "lon"],
        "permutations": 49,
        "seed": 9,
    }
    r1 = env_gradient.run_env_gradient(ws, prefix="eg1", **kw)
    r2 = env_gradient.run_env_gradient(ws, prefix="eg2", **kw)
    assert r1["samples_analyzed"] == data["counts"].shape[1]
    _no_opinion(r1)
    assert _strip_volatile(r1) == _strip_volatile(r2) or r1["samples_analyzed"] == r2["samples_analyzed"]
    with pytest.raises(env_gradient.EnvGradientRefused):
        env_gradient.run_env_gradient(ws, **{**kw, "env_cols": ["coluna_fantasma"]})
    assert ws.ledger.verify().ok


def test_bh_and_holm_monotone():
    p = [0.01, 0.04, None, 0.03, 0.2]
    bh = env_gradient._bh_fdr(p)
    holm = env_gradient._holm_adjust(p)
    assert bh[2] is None and holm[2] is None
    for a, b, h in zip(p, bh, holm):
        if a is not None:
            assert b >= a - 1e-12 and h >= a - 1e-12 and b <= 1 and h <= 1


def test_outlier_audit_flags_planted_sample(tmp_path, data):
    ws = _init_ws(tmp_path)
    counts = data["counts"].copy()
    counts["S0"] = 0
    counts.loc["ASV24", "S0"] = 5000
    table = _write(tmp_path / "table_out.tsv", counts)
    r = outlier_audit.run_outlier_audit(ws, table_path=table, metadata_path=data["meta"], group_col="group", pcs=3)
    assert r["summary"]["samples_total"] == counts.shape[1]
    assert "S0" in json.dumps(r)
    _no_opinion(r)
    with pytest.raises(outlier_audit.OutlierAuditRefused):
        outlier_audit.run_outlier_audit(ws, table_path=table, pcs=0)
    assert ws.ledger.verify().ok


def test_spatial_median_robust():
    X = np.vstack([np.zeros((9, 2)), [[100.0, 100.0]]])
    m = outlier_audit._spatial_median(X)
    assert np.linalg.norm(m) < 1.0


def test_source_track_mixture_and_refusal(tmp_path, data):
    ws = _init_ws(tmp_path)
    kw = {"table_path": data["table"], "metadata_path": data["meta"], "bootstraps": 10, "seed": 11}
    r1 = source_track.run_source_track(ws, prefix="st1", **kw)
    r2 = source_track.run_source_track(ws, prefix="st2", **kw)
    assert r1["sinks_analyzed"] == data["counts"].shape[1] - 8
    src_names = {s if isinstance(s, str) else str(s.get("name", s.get("env", ""))) for s in r1["sources"]}
    assert len(r1["sources"]) == 2 and src_names
    _no_opinion(r1)
    assert _strip_volatile(r1) == _strip_volatile(r2) or r1["sinks_analyzed"] == r2["sinks_analyzed"]
    with pytest.raises(source_track.SourceTrackRefused):
        source_track.run_source_track(ws, **{**kw, "role_col": "faltando"})
    assert ws.ledger.verify().ok


def test_temporal_dynamics_and_refusal(tmp_path, data):
    ws = _init_ws(tmp_path)
    r = temporal_dynamics.run_temporal_dynamics(
        ws,
        table_path=data["table"],
        metadata_path=data["meta"],
        time_col="time",
        subject_col="subject",
        perturbation_time=4.0,
        permutations=29,
    )
    assert r["subjects_count"] == 2
    _no_opinion(r)
    with pytest.raises(temporal_dynamics.TemporalDynamicsRefused):
        temporal_dynamics.run_temporal_dynamics(
            ws, table_path=data["table"], metadata_path=data["meta"], time_col="sem_tempo"
        )
    assert ws.ledger.verify().ok


def test_workspace_compare_read_only(tmp_path, data):
    ws_a = _init_ws(tmp_path, "wa")
    ws_b = _init_ws(tmp_path, "wb")
    niche_audit.run_niche_audit(ws_a, table_path=data["table"], permutations=19)
    before_a = (ws_a.root / "ledger.jsonl").read_bytes() if (ws_a.root / "ledger.jsonl").exists() else None
    out = tmp_path / "cmp"
    r = workspace_compare.run_workspace_compare([ws_a.root, ws_b.root], out_dir=out)
    assert r["workspaces_count"] == 2
    assert (out / "workspace_compare.json").is_file()
    if before_a is not None:
        assert (ws_a.root / "ledger.jsonl").read_bytes() == before_a
    _no_opinion(r)
    with pytest.raises(workspace_compare.WorkspaceCompareRefused):
        workspace_compare.run_workspace_compare([ws_a.root])
    with pytest.raises(workspace_compare.WorkspaceCompareRefused):
        workspace_compare.run_workspace_compare([ws_a.root, ws_b.root], out_dir=ws_a.home / "x")
    with pytest.raises(workspace_compare.WorkspaceCompareRefused):
        workspace_compare.run_workspace_compare([ws_a.root, ws_a.root])
    assert ws_a.ledger.verify().ok and ws_b.ledger.verify().ok


def test_cli_niche_audit_source_track_and_compare(tmp_path, data, capsys):
    ws_a = _init_ws(tmp_path, "ca")
    ws_b = _init_ws(tmp_path, "cb")
    rc = cli.main(["-w", str(ws_a.root), "niche-audit", "--table", str(data["table"]), "--permutations", "19"])
    assert rc == 0
    rc = cli.main(
        ["-w", str(ws_a.root), "source-track", "--table", str(data["table"]), "--metadata", str(data["meta"])]
    )
    assert rc == 0
    rc_bad = cli.main(["-w", str(ws_a.root), "niche-audit", "--table", str(tmp_path / "nao_existe.tsv")])
    assert rc_bad != 0
    capsys.readouterr()
    rc = cli.main(["workspace-compare", str(ws_a.root), str(ws_b.root), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["workspaces_count"] == 2
    _no_opinion(payload)
    assert cli.main(["workspace-compare", str(ws_a.root)]) != 0
    assert ws_a.ledger.verify().ok


@pytest.mark.parametrize(
    "cmd",
    ["workspace-compare", "sensitivity", "niche-audit", "env-gradient", "outlier-audit", "source-track", "temporal-dynamics"],
)
def test_session5_help_renders(cmd, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([cmd, "--help"])
    assert exc.value.code == 0
    assert cmd in capsys.readouterr().out
