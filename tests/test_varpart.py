"""Unit and CLI tests for partial db-RDA variance partitioning (`amplisentinel varpart`)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist, squareform

from amplisentinel import cli, ordination, queries, varpart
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


def _ws(tmp_path: Path, name: str = "ws_varpart") -> Workspace:
    ws_dir = tmp_path / name
    assert cli.main(["new", str(ws_dir), "--name", name]) == 0
    return Workspace.open(ws_dir)


def _write_varpart_dataset(tmp_path: Path, *, n: int = 36, seed: int = 31) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    samples = [f"S{i:02d}" for i in range(n)]
    shared_driver = rng.normal(size=n)
    env_ph = 0.7 * shared_driver + 0.7 * rng.normal(size=n)
    env_temp = rng.normal(size=n)
    host_age = 0.7 * shared_driver + 0.7 * rng.normal(size=n)
    host_bmi = rng.normal(size=n)
    noise_x = rng.normal(size=n)
    study = [f"P{i % 3}" for i in range(n)]

    # 6D community embedding driven by env_ph, env_temp, host_age, host_bmi (not noise_x)
    coords = np.column_stack(
        [
            2.4 * env_ph + 1.1 * host_age + 0.5 * rng.normal(size=n),
            1.8 * host_bmi - 0.9 * env_temp + 0.5 * rng.normal(size=n),
            1.4 * env_temp + 0.7 * rng.normal(size=n),
            1.2 * host_age + 0.7 * rng.normal(size=n),
            0.5 * rng.normal(size=n),
            0.5 * rng.normal(size=n),
        ]
    )
    dist = squareform(pdist(coords, metric="euclidean"))
    dist_path = tmp_path / "dist.tsv"
    pd.DataFrame(dist, index=samples, columns=samples).to_csv(dist_path, sep="\t")

    meta_path = tmp_path / "meta.tsv"
    pd.DataFrame(
        {
            "sample": samples,
            "pH": np.round(env_ph, 4),
            "temp": np.round(env_temp, 4),
            "age": np.round(host_age, 4),
            "bmi": np.round(host_bmi, 4),
            "noise": np.round(noise_x, 4),
            "study": study,
        }
    ).to_csv(meta_path, sep="\t", index=False)
    return dist_path, meta_path


# ---------------------------------------------------------------------------
# 1. Exact algebraic identity of fast permutation trace vs naive slicing
# ---------------------------------------------------------------------------


def test_partial_perm_fast_trace_matches_naive_slicing() -> None:
    rng = np.random.default_rng(19)
    n = 24
    pts = rng.normal(size=(n, 4))
    G = ordination._gower_centered(squareform(pdist(pts)))
    X = rng.normal(size=(n, 2))
    X -= X.mean(axis=0, keepdims=True)
    Z = rng.normal(size=(n, 2))
    Z -= Z.mean(axis=0, keepdims=True)
    perm_list = [rng.permutation(n) for _ in range(49)]

    fast = varpart._partial_perm_test(G, X, Z, perm_list)

    # Naive reference mirroring ordination.run_db_rda
    Pz = ordination._proj_matrix(Z)
    Mz = np.eye(n) - Pz
    X_adj = Mz @ X
    Px = ordination._proj_matrix(X_adj)
    G_res = Mz @ G @ Mz
    df_x = int(np.linalg.matrix_rank(X_adj))
    df_z = int(np.linalg.matrix_rank(Z))
    df_r = n - 1 - df_z - df_x
    ss_c = float(np.trace(Px @ G_res))
    ss_r = float(np.trace(G_res) - ss_c)
    f_obs = (ss_c / df_x) / (ss_r / df_r)
    ge = 0
    for pidx in perm_list:
        G_p = G_res[np.ix_(pidx, pidx)]
        c_p = float(np.trace(Px @ G_p))
        r_p = float(np.trace(Mz @ G_p) - c_p)
        if (c_p / df_x) / (r_p / df_r) >= f_obs - 1e-12:
            ge += 1
    p_ref = (1 + ge) / (1 + len(perm_list))

    assert fast["f_statistic"] == pytest.approx(round(f_obs, 6), abs=1e-6)
    assert fast["p_value"] == pytest.approx(round(p_ref, 6), abs=1e-6)


# ---------------------------------------------------------------------------
# 2. 2-block partitioning, db-RDA parity, and sum-to-1 identity
# ---------------------------------------------------------------------------


def test_varpart_two_blocks_identities_and_dbrda_parity(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_vp2")
    dist_path, meta_path = _write_varpart_dataset(tmp_path)

    res = varpart.run_varpart(
        ws,
        dist_path=dist_path,
        metadata_path=meta_path,
        blocks={"env": ["pH", "temp"], "host": ["age", "bmi"]},
        permutations=199,
        seed=42,
        prefix="varpart_2b",
    )
    assert res["n_blocks"] == 2
    fracs = {r["fraction"]: r for r in res["fractions"]}
    assert set(fracs.keys()) == {"[a]", "[b]", "[c]", "[d]"}
    total_frac = sum(r["r2_adj"] for r in res["fractions"])
    assert total_frac == pytest.approx(1.0, abs=1e-5)

    # Strong unique & shared components recovered
    assert fracs["[a]"]["r2_adj"] > 0.15 and fracs["[a]"]["p_value"] <= 0.05
    assert fracs["[b]"]["r2_adj"] > 0.05  # correlated driver creates positive shared variance
    assert fracs["[c]"]["r2_adj"] > 0.15 and fracs["[c]"]["p_value"] <= 0.05
    assert res["full_model"]["p_value"] <= 0.05

    # Cross-check against db-rda full model and partial db-rda for unique [a]
    rda_full = ordination.run_db_rda(
        ws,
        dist_path=dist_path,
        metadata_path=meta_path,
        constraints=["pH", "temp", "age", "bmi"],
        permutations=199,
        seed=42,
    )
    assert res["full_model"]["r2"] == pytest.approx(rda_full["R2"], abs=1e-5)
    assert res["full_model"]["r2_adj"] == pytest.approx(rda_full["R2_adjusted"], abs=1e-5)
    assert res["full_model"]["f_statistic"] == pytest.approx(rda_full["F_statistic"], abs=1e-5)

    rda_part = ordination.run_db_rda(
        ws,
        dist_path=dist_path,
        metadata_path=meta_path,
        constraints=["pH", "temp"],
        condition=["age", "bmi"],
        permutations=199,
        seed=42,
    )
    assert fracs["[a]"]["f_statistic"] == pytest.approx(rda_part["F_statistic"], abs=1e-5)
    assert fracs["[a]"]["p_value"] == pytest.approx(rda_part["p_value"], abs=1e-5)

    assert ws.ledger.verify().ok
    assert_no_opinion(json.dumps(res, ensure_ascii=False), OPINION_WORDS)
    assert_no_opinion(Path(res["fractions_table"]["path"]).read_text(encoding="utf-8"), OPINION_WORDS)


# ---------------------------------------------------------------------------
# 3. 3-block partitioning Venn identities & determinism
# ---------------------------------------------------------------------------


def test_varpart_three_blocks_venn_identities_and_determinism(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_vp3")
    dist_path, meta_path = _write_varpart_dataset(tmp_path)

    kw = {
        "dist_path": dist_path,
        "metadata_path": meta_path,
        "blocks": {
            "env": ["pH", "temp"],
            "host": ["age", "bmi"],
            "noise": ["noise"],
        },
        "strata_col": "study",
        "permutations": 99,
        "seed": 77,
    }
    r1 = varpart.run_varpart(ws, prefix="varpart_3a", **kw)
    r2 = varpart.run_varpart(ws, prefix="varpart_3b", **kw)

    assert r1["fractions_table"]["sha256"] == r2["fractions_table"]["sha256"]
    assert r1["fractions"] == r2["fractions"]

    f = {r["fraction"]: r["r2_adj"] for r in r1["fractions"]}
    assert set(f.keys()) == {"[a]", "[b]", "[c]", "[d]", "[e]", "[f]", "[g]", "[h]"}
    assert sum(f.values()) == pytest.approx(1.0, abs=1e-4)

    # Marginal block totals must reconstruct each single-block adjusted R2
    assert f["[a]"] + f["[d]"] + f["[f]"] + f["[g]"] == pytest.approx(
        r1["models"]["env"]["r2_adj"], abs=1e-4
    )
    assert f["[b]"] + f["[d]"] + f["[e]"] + f["[g]"] == pytest.approx(
        r1["models"]["host"]["r2_adj"], abs=1e-4
    )
    assert f["[c]"] + f["[e]"] + f["[f]"] + f["[g]"] == pytest.approx(
        r1["models"]["noise"]["r2_adj"], abs=1e-4
    )

    # Pure noise block has near-zero unique fraction and non-extreme p-value
    frac_map = {r["fraction"]: r for r in r1["fractions"]}
    assert frac_map["[a]"]["p_value"] <= 0.05
    assert frac_map["[b]"]["p_value"] <= 0.05
    assert abs(frac_map["[c]"]["r2_adj"]) < 0.05
    assert frac_map["[c]"]["p_value"] > 0.05
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 4. CLI, show, bioinfo_catalog, MCP, and strict refusals
# ---------------------------------------------------------------------------


def test_varpart_cli_show_mcp_and_refusals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = _ws(tmp_path, "ws_vp_cli")
    dist_path, meta_path = _write_varpart_dataset(tmp_path)

    rc = cli.main(
        [
            "-w",
            str(ws.root),
            "varpart",
            "--dist",
            str(dist_path),
            "--metadata",
            str(meta_path),
            "--block",
            "env=pH,temp",
            "--block",
            "host=age,bmi",
            "--permutations",
            "49",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "varpart (blocos=2" in out
    assert_no_opinion(out, OPINION_WORDS)

    capsys.readouterr()
    assert cli.main(["-w", str(ws.root), "show", "varpart"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["varpart"]["n_blocks"] == 2

    cat = queries.bioinfo_catalog(ws)
    assert cat["counts_by_kind"].get("varpart", 0) == 1

    srv = build_server(ws)

    async def _call() -> dict:
        r = await srv.call_tool("varpart_report", {})
        return json.loads(r.content[0].text)

    mcp_out = asyncio.run(_call())
    assert mcp_out["varpart"]["method"] == "partial_db_rda_varpart"
    assert_no_opinion(json.dumps(mcp_out, ensure_ascii=False), OPINION_WORDS)

    # Strict refusals
    latin = tmp_path / "latin.tsv"
    latin.write_bytes("sample\tpH\nS00\tção\n".encode("latin-1"))
    with pytest.raises(varpart.VarpartRefused, match="não está em UTF-8") as exc_info:
        varpart.run_varpart(
            ws,
            dist_path=dist_path,
            metadata_path=latin,
            blocks={"a": ["pH"], "b": ["temp"]},
            permutations=19,
        )
    assert_no_opinion(str(exc_info.value), OPINION_WORDS)

    for bad_specs in (["onlyone=pH"], ["a=pH", "b=temp", "c=age", "d=bmi"], ["a=pH", "a=temp"], ["noequals"]):
        with pytest.raises(varpart.VarpartRefused) as exc_info:
            varpart.parse_block_specs(bad_specs)
        assert_no_opinion(str(exc_info.value), OPINION_WORDS)

    capsys.readouterr()
    rc_bad = cli.main(
        [
            "-w",
            str(ws.root),
            "varpart",
            "--dist",
            str(dist_path),
            "--metadata",
            str(meta_path),
            "--block",
            "env=pH",
            "--permutations",
            "49",
        ]
    )
    err = capsys.readouterr().err
    assert rc_bad == 2
    assert err.startswith("recusado:")
    assert "Traceback" not in err
    assert_no_opinion(err, OPINION_WORDS)
    assert ws.ledger.verify().ok
