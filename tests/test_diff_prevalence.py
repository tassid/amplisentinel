"""`amplisentinel diff-prevalence`: presence of each taxon between groups, by Firth logistic regression."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

from amplisentinel import bundle, cli, da_consensus, diff_prevalence, queries, report
from amplisentinel.firth import fit_firth
from amplisentinel.workspace import Workspace

COUNTS = {
    "f1": [3, 0, 1, 2, 0, 0, 0, 1, 3, 1, 0, 1, 0, 1, 2, 1],
    "f2": [0, 0, 0, 0, 0, 0, 0, 0, 8, 1, 1, 2, 8, 6, 8, 2],  # in every sample of b, in none of a
    "f3": [0, 0, 1, 0, 1, 2, 0, 1, 1, 1, 0, 0, 0, 1, 2, 1],
    "f4": [869, 305, 593, 508, 450, 367, 236, 481, 778, 267, 484, 877, 866, 350, 205, 670],  # in every sample
}
SAMPLES = [f"s{i + 1}" for i in range(16)]
# logistf 1.26.1 in R 4.5.3, y ~ group + study + total: coefficient, se, p, lower and upper limit of group b
LOGISTF = {
    "f1": (0.79188473, 0.98757208, 0.42514272, -1.15598433, 2.94003401),
    "f2": (4.39247846, 1.51705369, 0.00016159, 1.87262750, 11.89911312),
    "f3": (0.64038545, 0.97504090, 0.50979005, -1.24053260, 2.79270851),
}


@pytest.fixture
def files(tmp_path: Path) -> tuple[Workspace, Path, Path]:
    table, meta = tmp_path / "t.tsv", tmp_path / "m.tsv"
    pd.DataFrame(COUNTS, index=SAMPLES).T.rename_axis("id").to_csv(table, sep="\t")
    pd.DataFrame({"sample": SAMPLES, "group": ["a"] * 8 + ["b"] * 8, "study": ["P1", "P2"] * 8}).to_csv(
        meta, sep="\t", index=False)
    return Workspace.create(tmp_path / "ws", name="prev"), table, meta


def _rows(res: dict, **where: str) -> pd.DataFrame:
    df = pd.read_csv(res["results_table"]["path"], sep="\t").set_index("feature_id")
    for key, value in where.items():
        df = df[df[key] == value]
    return df


def test_same_numbers_as_logistf(files):
    ws, table, meta = files
    res = diff_prevalence.run_diff_prevalence(ws, table_path=table, metadata_path=meta, fixed_effects=["group", "study"])
    assert res["taxa_tested"] == 3 and res["taxa_present_in_all"] == 1 and res["models_non_converged"] == 0
    group = _rows(res, metadata="group")
    for name, wanted in LOGISTF.items():
        got = group.loc[name, ["effect_size", "se", "p_value", "ci95_low", "ci95_high"]].astype(float)
        assert np.allclose(got, wanted, atol=2e-6), name
    assert group.loc["f2", ["present_in_value", "n_value", "present_in_reference", "n_reference"]].tolist() == [8, 8, 0, 8]
    assert group["all_or_none"].to_dict() == {"f2": True, "f1": False, "f3": False}
    # BH inside each metadata column: 3 tests of group, not the 6 of the table
    assert group.loc["f2", "q_value"] == pytest.approx(3 * 0.00016158731)
    swapped = diff_prevalence.run_diff_prevalence(
        ws, table_path=table, metadata_path=meta, fixed_effects=["group", "study"], references=["group=b"], prefix="other")
    assert _rows(swapped, metadata="group")["effect_size"].to_dict() == pytest.approx(
        {k: -v for k, v in group["effect_size"].items()}, abs=2e-6)


def test_firth_equals_direct_maximization():
    rng = np.random.default_rng(3)
    x = np.column_stack([np.ones(40), rng.integers(0, 2, 40), rng.normal(size=40), rng.normal(50_000, 9_000, 40)])
    y = (rng.random((12, 40)) < rng.uniform(0.1, 0.9, (12, 1))).astype(float)
    y[0] = x[:, 1]  # separates the groups completely
    y[1] = 0
    y[1, 4] = 1
    fit = fit_firth(x, y, [1, 2])
    assert fit["converged"].all()
    z = np.column_stack([x[:, :3], (x[:, 3] - 50_000) / 9_000])

    def minus_loglik(beta, row):
        eta = z @ beta
        w = np.exp(-np.logaddexp(0, eta) - np.logaddexp(0, -eta))
        return -(np.sum(row * eta - np.logaddexp(0, eta)) + 0.5 * np.linalg.slogdet((z.T * w) @ z)[1])

    def top(row, at=None):
        """Best penalized log-likelihood, with coefficient 1 free or moved in small steps from 0 to `at`."""
        found = np.zeros(4 if at is None else 3)
        for held in [None] if at is None else np.linspace(0.0, at, 25):
            def value(b, held=held):
                return minus_loglik(b if held is None else np.insert(b, 1, held), row)
            for method in ("BFGS", "Nelder-Mead", "BFGS"):  # each one starts where the other stopped
                found = optimize.minimize(value, found, method=method).x
        return -value(found)

    for i in (0, 1, 2, 3):
        best = top(y[i])
        assert fit["chi2"][i, 0] == pytest.approx(2 * (best - top(y[i], at=0.0)), abs=1e-5)
        for limit in ("low", "high"):  # at both limits the test gives p = 0.05
            assert 2 * (best - top(y[i], at=fit[limit][i, 0])) == pytest.approx(3.841459, abs=1e-4)


def test_reads_enter_the_model(files):
    ws, table, meta = files
    runs = {mode: _rows(diff_prevalence.run_diff_prevalence(
        ws, table_path=table, metadata_path=meta, fixed_effects=["group"], depth_covariate=mode, prefix=f"d_{mode}"))
        for mode in ("reads", "log", "none")}
    assert len({round(r.loc["f1", "p_value"], 8) for r in runs.values()}) == 3
    # without covariates, f3 is 5 of 8 against 4 of 8: the odds ratio of Firth adds one half to each cell
    assert runs["none"].loc["f3", "odds_ratio"] == pytest.approx((5.5 / 3.5) / (4.5 / 4.5), rel=1e-5)
    counts = pd.read_csv(table, sep="\t", index_col=0)
    other = table.with_name("other.tsv")
    (counts / counts.sum()).to_csv(other, sep="\t")
    with pytest.raises(diff_prevalence.DiffPrevalenceRefused, match="decimais"):
        diff_prevalence.run_diff_prevalence(ws, table_path=other, metadata_path=meta, fixed_effects=["group"])
    diff_prevalence.run_diff_prevalence(ws, table_path=other, metadata_path=meta, fixed_effects=["group"], depth_covariate="none")
    counts.loc["f4"] = 1000 - counts.iloc[:3].sum()
    counts.to_csv(other, sep="\t")
    with pytest.raises(diff_prevalence.DiffPrevalenceRefused, match="mesmo total"):
        diff_prevalence.run_diff_prevalence(ws, table_path=other, metadata_path=meta, fixed_effects=["group"])


def test_detection_filter_missing_values_and_refusals(files):
    ws, table, meta = files
    kw = {"table_path": table, "metadata_path": meta, "fixed_effects": ["group"]}
    high = diff_prevalence.run_diff_prevalence(ws, detection=400, prefix="high", **kw)
    assert high["taxa_tested"] == 1 and high["taxa_below_min_prevalence"] == 3  # only f4 is above 400 anywhere
    assert _rows(high).loc["f4", "n_present"] == sum(v > 400 for v in COUNTS["f4"])
    df = pd.read_csv(meta, sep="\t")
    df["age"] = np.arange(16) * 1.5
    df["copy"] = df["group"]
    df.loc[0, "group"] = "NA"
    df.to_csv(meta, sep="\t", index=False)
    aged = diff_prevalence.run_diff_prevalence(ws, prefix="aged", **{**kw, "fixed_effects": ["group", "age"]})
    assert aged["dropped_missing_samples"] == ["s1"] and aged["samples_used"] == 15
    assert _rows(aged, metadata="age")["present_in_value"].isna().all()
    for bad, text in [
        ({"fixed_effects": []}, "efeito fixo"), ({"fixed_effects": ["nope"]}, "ausente"),
        ({"fixed_effects": ["group", "copy"]}, "colinearidade"), ({"depth_covariate": "sqrt"}, "depth_covariate"),
        ({"detection": -1}, "detection"), ({"min_prevalence": 1.0}, "nenhum táxon"), ({"alpha": 0}, "alpha"),
        ({"references": ["study=P1"]}, "--references"), ({"metadata_path": meta.with_name("no.tsv")}, "não encontrado"),
    ]:
        with pytest.raises(diff_prevalence.DiffPrevalenceRefused, match=text):
            diff_prevalence.run_diff_prevalence(ws, prefix="bad", **{**kw, **bad})
    assert not list(ws.metrics_dir.glob("bad*"))


def test_cli_report_rules_bundle_and_consensus(files, capsys):
    ws, table, meta = files
    w = ["-w", str(ws.root)]
    assert cli.main([*w, "diff-prevalence", "--table", str(table), "--metadata", str(meta), "--fixed-effects", "group,study"]) == 0
    out = capsys.readouterr().out
    assert "testados=3" in out and "group[b]: abaixo_alpha=1" in out
    first = queries.diff_prevalence_report(ws)["diff_prevalence"]
    assert cli.main([*w, "diff-prevalence", "--table", str(table), "--metadata", str(meta), "--fixed-effects", "group,study"]) == 0
    assert queries.diff_prevalence_report(ws)["diff_prevalence"]["results_table"] == first["results_table"]
    capsys.readouterr()
    assert cli.main([*w, "show", "diff-prevalence"]) == 0
    assert json.loads(capsys.readouterr().out)["diff_prevalence"]["depth_covariate"] == "reads"
    assert cli.main([*w, "diff-prevalence", "--table", str(table), "--metadata", str(meta), "--fixed-effects", "x"]) == 2
    assert "recusado" in capsys.readouterr().err
    assert queries.bioinfo_catalog(ws)["counts_by_kind"]["diff_prevalence"] == 1
    assert "Differential prevalence (diff_prevalence)" in report.render_report_html(ws)[0]
    entries = ws.ledger.entries()
    assert entries[-1]["event"] == "diff_prevalence_recorded" and ws.ledger.verify().ok
    assert {"firth1993bias", "heinze2002separation"} <= set(bundle._detect_citations(entries))
    # the table goes into da-consensus, one term at a time
    result = Path(first["results_table"]["path"])
    res = da_consensus.run_da_consensus(ws, method_tables={"p1": result, "p2": result},
                                        rows={m: [("metadata", "group")] for m in ("p1", "p2")})
    assert res["per_method_below_alpha"] == {"p1": 1, "p2": 1}
