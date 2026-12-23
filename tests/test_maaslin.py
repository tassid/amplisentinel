"""Unit and CLI tests for MaAsLin2-style multivariate GLM/LMM (`amplisentinel maaslin`)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from amplisentinel import cli, da_consensus, maaslin, queries
from amplisentinel.mcp_server import build_server
from amplisentinel.mixed_model import fit_random_intercept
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


def _ws(tmp_path: Path, name: str = "ws_maaslin") -> Workspace:
    ws_dir = tmp_path / name
    assert cli.main(["new", str(ws_dir), "--name", name]) == 0
    return Workspace.open(ws_dir)


def _write_multistudy_dataset(
    tmp_path: Path,
    *,
    n_studies: int = 4,
    per_study: int = 12,
    seed: int = 23,
) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    n = n_studies * per_study
    samples = [f"S{i:03d}" for i in range(n)]
    studies = [f"Study{i // per_study}" for i in range(n)]
    diagnosis = ["ctrl" if (i % 2 == 0) else "case" for i in range(n)]
    age = rng.normal(45.0, 12.0, size=n)
    age_z = (age - age.mean()) / age.std(ddof=1)
    study_effects = {f"Study{k}": (k - 1.5) * 1.4 for k in range(n_studies)}

    features = ["TaxDiagUp", "TaxDiagDown", "TaxAgePos", "TaxStudyShift"] + [
        f"TaxNull{i:02d}" for i in range(12)
    ]
    n_feat = len(features)
    mat = np.zeros((n_feat, n), dtype=int)
    for j in range(n):
        is_case = 1.0 if diagnosis[j] == "case" else 0.0
        st_eff = study_effects[studies[j]]
        log_rates = np.full(n_feat, 4.5, dtype=float)
        log_rates[0] += 1.9 * is_case + 0.3 * st_eff
        log_rates[1] -= 1.8 * is_case
        log_rates[2] += 1.1 * age_z[j]
        log_rates[3] += 1.5 * st_eff
        mat[:, j] = rng.poisson(np.exp(log_rates))

    table_path = tmp_path / "counts.tsv"
    pd.DataFrame(mat, index=features, columns=samples).to_csv(table_path, sep="\t")

    meta_path = tmp_path / "meta.tsv"
    pd.DataFrame(
        {
            "sample": samples,
            "diagnosis": diagnosis,
            "age": np.round(age, 3),
            "study": studies,
        }
    ).to_csv(meta_path, sep="\t", index=False)
    return table_path, meta_path


# ---------------------------------------------------------------------------
# 1. Exact numerical match against statsmodels.OLS
# ---------------------------------------------------------------------------


def test_ols_batch_matches_statsmodels_ols() -> None:
    rng = np.random.default_rng(77)
    n, d = 40, 15
    x1 = rng.normal(size=n)
    x2 = (rng.random(size=n) > 0.5).astype(float)
    X = np.column_stack([np.ones(n), x1, x2])
    Y = rng.normal(size=(n, d)) + 2.0 * x1[:, None] - 1.5 * x2[:, None]

    betas, se, t_stats, p_vals = maaslin._fit_ols_batch(X, Y)
    for j in range(d):
        fit = sm.OLS(Y[:, j], X).fit()
        np.testing.assert_allclose(betas[:, j], fit.params, atol=1e-11)
        np.testing.assert_allclose(se[:, j], fit.bse, atol=1e-11)
        np.testing.assert_allclose(t_stats[:, j], fit.tvalues, atol=1e-10)
        np.testing.assert_allclose(p_vals[:, j], fit.pvalues, atol=1e-10)


# ---------------------------------------------------------------------------
# 2. Multivariate OLS, normalizations/transforms, and explicit references
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "norm,trans",
    [("tss", "log"), ("tss", "ast"), ("clr", "none")],
)
def test_maaslin_ols_multivariate_modes(tmp_path: Path, norm: str, trans: str) -> None:
    ws = _ws(tmp_path, f"ws_{norm}_{trans}")
    table_path, meta_path = _write_multistudy_dataset(tmp_path)

    res = maaslin.run_maaslin(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        fixed_effects=["diagnosis", "age"],
        references=["diagnosis=ctrl"],
        normalization=norm,
        transform=trans,
        min_prevalence=0.1,
        alpha=0.05,
        prefix=f"maaslin_{norm}_{trans}",
    )
    assert res["method"] == "maaslin_ols"
    assert res["models_ols"] == 16
    assert res["models_lmm_reml"] == 0
    assert res["models_ols_fallback"] == 0
    assert res["fixed_effect_types"] == {"diagnosis": "categorical", "age": "numeric"}
    if norm == "tss" and trans == "log":
        assert res["log_zero_floor"] is not None and res["log_zero_floor"] > 0.0

    df = pd.read_csv(res["results_table"]["path"], sep="\t")
    diag_df = df[df["metadata"] == "diagnosis"].set_index("feature_id")
    age_df = df[df["metadata"] == "age"].set_index("feature_id")

    assert diag_df.loc["TaxDiagUp", "direction"] == "up"
    assert diag_df.loc["TaxDiagUp", "reference_level"] == "ctrl"
    assert diag_df.loc["TaxDiagUp", "value"] == "case"
    assert bool(diag_df.loc["TaxDiagUp", "below_alpha"]) is True

    assert diag_df.loc["TaxDiagDown", "direction"] == "down"
    assert bool(diag_df.loc["TaxDiagDown", "below_alpha"]) is True

    assert age_df.loc["TaxAgePos", "direction"] == "up"
    assert bool(age_df.loc["TaxAgePos", "below_alpha"]) is True

    # Null taxa not falsely flagged
    null_diag = diag_df.loc[[f"TaxNull{i:02d}" for i in range(12)]]
    assert int(null_diag["below_alpha"].sum()) == 0

    assert ws.ledger.verify().ok
    assert_no_opinion(json.dumps(res, ensure_ascii=False), OPINION_WORDS)
    assert_no_opinion(Path(res["results_table"]["path"]).read_text(encoding="utf-8"), OPINION_WORDS)


# ---------------------------------------------------------------------------
# 3. REML random-intercept MixedLM and explicit OLS fallback tracking
# ---------------------------------------------------------------------------


def test_maaslin_reml_lmm_and_explicit_ols_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _ws(tmp_path, "ws_lmm")
    table_path, meta_path = _write_multistudy_dataset(tmp_path)

    res = maaslin.run_maaslin(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        fixed_effects=["diagnosis", "age"],
        random_effect="study",
        references=["diagnosis=ctrl"],
        normalization="clr",
        transform="none",
        prefix="maaslin_lmm",
    )
    assert res["method"] == "maaslin_lmm_reml"
    assert res["random_groups_count"] == 4
    assert res["models_lmm_reml"] >= 14
    df = pd.read_csv(res["results_table"]["path"], sep="\t")
    diag_df = df[df["metadata"] == "diagnosis"].set_index("feature_id")
    assert bool(diag_df.loc["TaxDiagUp", "below_alpha"]) is True
    assert bool(diag_df.loc["TaxDiagDown", "below_alpha"]) is True
    # TaxStudyShift was simulated with strong study random intercept -> high ICC
    study_icc = float(diag_df.loc["TaxStudyShift", "icc"])
    assert study_icc > 0.3

    # Verify exact REML agreement with statsmodels MixedLM on balanced & unbalanced data
    from statsmodels.regression.mixed_linear_model import MixedLM

    rng_cmp = np.random.default_rng(77)
    g_unbal = np.array([0] * 7 + [1] * 11 + [2] * 9 + [3] * 13)
    n_u = g_unbal.size
    X_u = np.column_stack([np.ones(n_u), rng_cmp.binomial(1, 0.5, n_u), rng_cmp.normal(size=n_u)])
    u_eff = np.array([-1.2, 0.4, 1.5, -0.7])
    y_u = X_u @ np.array([1.0, 0.9, -0.4]) + u_eff[g_unbal] + rng_cmp.normal(0, 0.8, n_u)
    sm_fit = MixedLM(endog=y_u, exog=X_u, groups=g_unbal).fit(reml=True, method="lbfgs")

    _, inv_u = np.unique(g_unbal, return_inverse=True)
    ng_u = np.bincount(inv_u).astype(float)
    xg_u = np.zeros((4, 3), dtype=float)
    np.add.at(xg_u, inv_u, X_u)
    yg_u = np.bincount(inv_u, weights=y_u)
    fast_fit = fit_random_intercept(X_u.T @ X_u, xg_u, ng_u, X_u.T @ y_u, yg_u, float(y_u @ y_u), reml=True)
    np.testing.assert_allclose(fast_fit["betas"], np.asarray(sm_fit.fe_params, dtype=float), atol=1e-4)
    # Analytical GLS SE matches exact REML Fisher info (and statsmodels bse_fe within ~1%)
    lam_sm = float(sm_fit.cov_re[0, 0]) / float(sm_fit.scale)
    w_sm = lam_sm / (1.0 + lam_sm * ng_u)
    a_sm = X_u.T @ X_u - (xg_u.T * w_sm) @ xg_u
    se_gls_sm = np.sqrt(np.diag(float(sm_fit.scale) * np.linalg.inv(a_sm)))
    np.testing.assert_allclose(fast_fit["se"], se_gls_sm, atol=1e-4)
    np.testing.assert_allclose(fast_fit["se"], np.asarray(sm_fit.bse_fe, dtype=float), rtol=2e-2)
    assert fast_fit["random_intercept_var"] == pytest.approx(float(sm_fit.cov_re[0, 0]), abs=1e-3)

    # Force REML solver to fail -> every feature must explicitly record ols_fallback
    def _boom(*args, **kwargs):
        raise np.linalg.LinAlgError("singular test matrix")

    monkeypatch.setattr(maaslin, "fit_random_intercept", _boom)
    res_fb = maaslin.run_maaslin(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        fixed_effects=["diagnosis"],
        random_effect="study",
        references=["diagnosis=ctrl"],
        normalization="clr",
        transform="none",
        prefix="maaslin_fb",
    )
    assert res_fb["models_lmm_reml"] == 0
    assert res_fb["models_ols_fallback"] == res_fb["taxa_tested"]
    df_fb = pd.read_csv(res_fb["results_table"]["path"], sep="\t")
    assert (df_fb["model_used"] == "ols_fallback").all()
    assert (df_fb["converged"] == False).all()
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 4. Filtering counts, determinism, CLI, show, MCP, and da-consensus
# ---------------------------------------------------------------------------


def test_maaslin_filtering_cli_show_mcp_and_consensus(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = _ws(tmp_path, "ws_cli")
    table_path, meta_path = _write_multistudy_dataset(tmp_path)
    counts = pd.read_csv(table_path, sep="\t", index_col=0)
    # Add one rare feature (fails prevalence) and one constant feature (fails variance under none/none)
    counts.loc["TaxRare"] = [0] * (counts.shape[1] - 1) + [10]
    counts.loc["TaxConst"] = [50] * counts.shape[1]
    counts.to_csv(table_path, sep="\t")

    res_filt = maaslin.run_maaslin(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        fixed_effects=["diagnosis"],
        references=["diagnosis=ctrl"],
        normalization="none",
        transform="none",
        min_prevalence=0.2,
        min_variance=1e-6,
        prefix="maaslin_filt",
    )
    assert res_filt["taxa_before_filter"] == 18
    assert res_filt["taxa_dropped_prevalence"] == 1
    assert res_filt["taxa_dropped_variance"] == 1
    assert res_filt["taxa_tested"] == 16

    # CLI execution (default prefix = maaslin) + determinism
    rc = cli.main(
        [
            "-w",
            str(ws.root),
            "maaslin",
            "--table",
            str(table_path),
            "--metadata",
            str(meta_path),
            "--fixed-effects",
            "diagnosis",
            "--references",
            "diagnosis=ctrl",
            "--normalization",
            "clr",
            "--transform",
            "none",
            "--min-prevalence",
            "0.2",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "maaslin (maaslin_ols" in out
    assert_no_opinion(out, OPINION_WORDS)

    res_repeat = maaslin.run_maaslin(
        ws,
        table_path=table_path,
        metadata_path=meta_path,
        fixed_effects=["diagnosis"],
        references=["diagnosis=ctrl"],
        normalization="clr",
        transform="none",
        min_prevalence=0.2,
        prefix="maaslin_repeat",
    )
    shown_json = queries.maaslin_report(ws)["maaslin"]
    assert res_repeat["results_table"]["sha256"] == shown_json["results_table"]["sha256"]

    # `show maaslin` and MCP `maaslin_report`
    capsys.readouterr()
    assert cli.main(["-w", str(ws.root), "show", "maaslin"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["maaslin"]["method"] == "maaslin_ols"

    cat = queries.bioinfo_catalog(ws)
    assert cat["counts_by_kind"].get("maaslin", 0) == 3

    srv = build_server(ws)

    async def _call() -> dict:
        r = await srv.call_tool("maaslin_report", {})
        return json.loads(r.content[0].text)

    mcp_out = asyncio.run(_call())
    assert mcp_out["maaslin"]["taxa_tested"] == 17
    assert_no_opinion(json.dumps(mcp_out, ensure_ascii=False), OPINION_WORDS)

    # Compatible with da-consensus
    cons = da_consensus.run_da_consensus(
        ws,
        method_tables={
            "maaslin_clr": Path(shown["maaslin"]["results_table"]["path"]),
            "maaslin_raw": Path(res_filt["results_table"]["path"]),
        },
        alpha=0.05,
    )
    assert "TaxDiagUp" in cons["all_methods_agree_features"]
    assert "TaxDiagDown" in cons["all_methods_agree_features"]
    assert ws.ledger.verify().ok


# ---------------------------------------------------------------------------
# 5. Strict refusals and input hardening
# ---------------------------------------------------------------------------


def test_maaslin_refuses_bad_inputs_and_parameters(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = _ws(tmp_path, "ws_ref")
    table_path, meta_path = _write_multistudy_dataset(tmp_path)

    latin = tmp_path / "latin.tsv"
    latin.write_bytes("sample\tdiagnosis\nS000\tção\n".encode("latin-1"))
    with pytest.raises(maaslin.MaaslinRefused, match="não está em UTF-8") as exc_info:
        maaslin.run_maaslin(ws, table_path=table_path, metadata_path=latin, fixed_effects=["diagnosis"])
    assert_no_opinion(str(exc_info.value), OPINION_WORDS)

    empty = tmp_path / "empty.tsv"
    empty.write_bytes(b"")
    with pytest.raises(maaslin.MaaslinRefused, match="arquivo vazio"):
        maaslin.run_maaslin(ws, table_path=table_path, metadata_path=empty, fixed_effects=["diagnosis"])

    dup_meta = tmp_path / "dup.tsv"
    dup_meta.write_text(
        "sample\tdiagnosis\nS000\tctrl\nS000\tcase\nS001\tctrl\nS002\tcase\n",
        encoding="utf-8",
    )
    with pytest.raises(maaslin.MaaslinRefused, match="IDs de amostra duplicados"):
        maaslin.run_maaslin(ws, table_path=table_path, metadata_path=dup_meta, fixed_effects=["diagnosis"])

    # Collinear fixed effects refused
    meta_df = pd.read_csv(meta_path, sep="\t")
    meta_df["diag_copy"] = meta_df["diagnosis"]
    col_meta = tmp_path / "collinear.tsv"
    meta_df.to_csv(col_meta, sep="\t", index=False)
    with pytest.raises(maaslin.MaaslinRefused, match="colinearidade"):
        maaslin.run_maaslin(
            ws,
            table_path=table_path,
            metadata_path=col_meta,
            fixed_effects=["diagnosis", "diag_copy"],
        )

    bad_cases = [
        {"fixed_effects": []},
        {"fixed_effects": ["diagnosis"], "normalization": "clr", "transform": "log"},
        {"fixed_effects": ["diagnosis"], "normalization": "none", "transform": "ast"},
        {"fixed_effects": ["diagnosis"], "random_effect": "diagnosis"},
        {"fixed_effects": ["diagnosis"], "references": ["diagnosis"]},
        {"fixed_effects": ["diagnosis"], "references": ["unknown=ctrl"]},
        {"fixed_effects": ["diagnosis"], "alpha": float("nan")},
        {"fixed_effects": ["diagnosis"], "min_variance": -0.1},
        {"fixed_effects": ["diagnosis"], "prefix": "../escape"},
    ]
    for kw in bad_cases:
        with pytest.raises(maaslin.MaaslinRefused) as exc_info:
            maaslin.run_maaslin(ws, table_path=table_path, metadata_path=meta_path, **kw)
        assert_no_opinion(str(exc_info.value), OPINION_WORDS)

    capsys.readouterr()
    rc = cli.main(
        [
            "-w",
            str(ws.root),
            "maaslin",
            "--table",
            str(table_path),
            "--metadata",
            str(meta_path),
            "--fixed-effects",
            "diagnosis",
            "--normalization",
            "clr",
            "--transform",
            "log",
        ]
    )
    err = capsys.readouterr().err
    assert rc == 2
    assert err.startswith("recusado:")
    assert "Traceback" not in err
    assert_no_opinion(err, OPINION_WORDS)
    assert not list(ws.metrics_dir.glob("maaslin*"))
    assert ws.ledger.verify().ok


def test_log_zero_floor_of_the_table_or_of_the_feature(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_floor")
    table_path, meta_path = _write_multistudy_dataset(tmp_path)
    kw = {"table_path": table_path, "metadata_path": meta_path, "fixed_effects": ["diagnosis"], "references": ["diagnosis=ctrl"]}
    whole = maaslin.run_maaslin(ws, prefix="f_table", **kw)
    by_feature = maaslin.run_maaslin(ws, prefix="f_feature", log_zero_floor="feature", **kw)
    assert whole["log_zero_floor"] > 0.0 and whole["log_zero_floor_mode"] == "table"
    assert by_feature["log_zero_floor"] is None and by_feature["log_zero_floor_mode"] == "feature"

    mat = np.array([[0.0, 4.0, 6.0], [50.0, 0.0, 34.0], [50.0, 96.0, 60.0]])
    norm = mat / mat.sum(axis=0)
    got, _ = maaslin._normalize_and_transform(
        mat, normalization="tss", transform="log", pseudocount=0.5, log_zero_floor="feature"
    )
    assert got[0, 0] == pytest.approx(np.log2(norm[0, 1] / 2))
    assert got[1, 1] == pytest.approx(np.log2(norm[1, 2] / 2))
    with pytest.raises(maaslin.MaaslinRefused, match="log_zero_floor"):
        maaslin.run_maaslin(ws, log_zero_floor="sample", **kw)
