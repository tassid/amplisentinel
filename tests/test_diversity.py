"""Tests for alpha and beta microbial diversity with repeated rarefaction."""

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amplisentinel import between, diversity, permdisp
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace


def _write_diversity_table(tmp_path: Path) -> Path:
    p = tmp_path / "counts.tsv"
    # S1: uniform 4 taxa (depth 400); S2: dominated by T1 (depth 400);
    # S3: different composition (depth 400); S4: depth 400; S_LOW: depth 50 (dropped at depth 200)
    p.write_text(
        "ASV\tS1\tS2\tS3\tS4\tS_LOW\n"
        "T1\t100\t370\t10\t20\t25\n"
        "T2\t100\t10\t350\t20\t25\n"
        "T3\t100\t10\t20\t340\t0\n"
        "T4\t100\t10\t20\t20\t0\n",
        encoding="utf-8",
    )
    return p


def test_alpha_unrarefied_exact_math_and_repeated_rarefaction_determinism(tmp_path):
    table = _write_diversity_table(tmp_path)
    ws_un = Workspace.create(tmp_path / "ws_un", name="bio")
    res_un = diversity.run_alpha(ws_un, table_path=table, depth=0)
    assert res_un["rarefied"] is False
    assert res_un["samples_kept"] == 5
    df_un = pd.read_csv(res_un["samples_table"]["path"], sep="\t", index_col=0)
    # Uniform 4 taxa -> Shannon = ln(4), Simpson = 1 - 4*(0.25^2) = 0.75, Pielou = 1.0
    assert abs(df_un.loc["S1", "shannon_mean"] - math.log(4)) < 1e-5
    assert abs(df_un.loc["S1", "simpson_mean"] - 0.75) < 1e-5
    assert abs(df_un.loc["S1", "pielou_evenness_mean"] - 1.0) < 1e-5
    assert df_un.loc["S1", "observed_features_mean"] == 4.0
    assert df_un.loc["S1", "shannon_mean"] > df_un.loc["S2", "shannon_mean"]

    # Repeated rarefaction determinism & dropping S_LOW (< 200)
    ws1 = Workspace.create(tmp_path / "ws_r1", name="bio")
    ws2 = Workspace.create(tmp_path / "ws_r2", name="bio")
    r1 = diversity.run_alpha(ws1, table_path=table, depth=200, iterations=15, seed=99)
    r2 = diversity.run_alpha(ws2, table_path=table, depth=200, iterations=15, seed=99)
    assert r1["samples_kept"] == 4
    assert r1["samples_dropped"] == 1
    assert r1["dropped_samples"] == ["S_LOW"]
    assert r1["metrics_summary"] == r2["metrics_summary"]

    raw = (ws1.metrics_dir / "alpha.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert ws1.ledger.entries()[-1]["event"] == "alpha_diversity_recorded"
    assert ws1.ledger.verify().ok


def test_beta_all_metrics_avgdist_pcoa_and_pipeline_handoff(tmp_path):
    table = _write_diversity_table(tmp_path)
    ws = Workspace.create(tmp_path / "ws_beta", name="bio")

    for metric in ("braycurtis", "jaccard", "sorensen", "aitchison"):
        depth = 200 if metric != "aitchison" else 0
        res = diversity.run_beta(
            ws,
            table_path=table,
            metric=metric,
            depth=depth,
            iterations=10,
            seed=42,
        )
        mat_path = Path(res["distance_matrix"]["path"])
        pcoa_path = Path(res["pcoa_table"]["path"])
        assert mat_path.exists() and pcoa_path.exists()
        dm = pd.read_csv(mat_path, sep="\t", index_col=0)
        assert np.allclose(dm.to_numpy(), dm.to_numpy().T, atol=1e-7)
        assert np.allclose(np.diag(dm.to_numpy()), 0.0, atol=1e-7)
        if metric != "aitchison":
            assert res["dropped_samples"] == ["S_LOW"]
            assert res["samples_kept"] == 4
        assert sum(res["pcoa_proportion_explained"]) <= 1.0001

    # Hand off Bray-Curtis avgdist matrix directly into between & permdisp
    meta = tmp_path / "meta.tsv"
    meta.write_text(
        "sample\tstudy\tdiagnosis\n"
        "S1\tP1\tcontrol\n"
        "S2\tP1\tcase\n"
        "S3\tP2\tcontrol\n"
        "S4\tP2\tcase\n",
        encoding="utf-8",
    )
    bc_matrix = ws.metrics_dir / "beta_braycurtis_matrix.tsv"
    b_res = between.run_between(ws, metadata_path=meta, matrix_path=bc_matrix, permutations=19, seed=7)
    p_res = permdisp.run_permdisp(ws, metadata_path=meta, matrix_path=bc_matrix, permutations=19, seed=7)
    assert b_res["results"]["study"]["sample_size"] == 4
    assert p_res["sample_size"] == 4

    raw = (ws.metrics_dir / "beta_braycurtis.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert ws.ledger.verify().ok


def test_cli_alpha_beta_and_show(tmp_path, capsys):
    table = _write_diversity_table(tmp_path)
    ws = Workspace.create(tmp_path / "ws_cli", name="bio")
    assert main(["-w", str(ws.root), "alpha", "--table", str(table), "--depth", "200", "--iterations", "5"]) == 0
    assert main(["-w", str(ws.root), "beta", "--table", str(table), "--metric", "aitchison"]) == 0
    capsys.readouterr()
    assert main(["-w", str(ws.root), "show", "alpha"]) == 0
    a_json = json.loads(capsys.readouterr().out)
    assert a_json["alpha"]["samples_kept"] == 4
    assert main(["-w", str(ws.root), "show", "beta", "aitchison"]) == 0
    b_json = json.loads(capsys.readouterr().out)
    assert b_json["beta"]["metric"] == "aitchison"
    assert main(["-w", str(ws.root), "verify"]) == 0


def test_diversity_refusals(tmp_path):
    table = _write_diversity_table(tmp_path)
    ws = Workspace.create(tmp_path / "ws_err", name="bio")
    with pytest.raises(diversity.DiversityRefused):
        diversity.run_alpha(ws, table_path=table, depth=10000)
    with pytest.raises(diversity.DiversityRefused):
        diversity.run_beta(ws, table_path=table, metric="unknown_dist")


def test_beta_relative_is_bray_curtis_of_proportions(tmp_path, capsys):
    """The same table with one sample sequenced ten times deeper gives the same distances."""
    counts = pd.DataFrame({"S1": [10, 30, 60], "S2": [50, 50, 0], "S3": [5, 5, 90]}, index=pd.Index(["a", "b", "c"], name="id"))
    ws = Workspace.create(tmp_path / "ws", name="bio")
    found = []
    for name, table in (("t1.tsv", counts), ("t2.tsv", counts.assign(S1=counts["S1"] * 10))):
        table.to_csv(tmp_path / name, sep="\t")
        res = diversity.run_beta(ws, table_path=tmp_path / name, relative=True)
        found.append(pd.read_csv(res["distance_matrix"]["path"], sep="\t", index_col=0))
        assert res["relative_abundance"] is True
    assert found[0].equals(found[1])
    assert found[0].loc["S1", "S2"] == pytest.approx(1 - (0.1 + 0.3))
    assert diversity.run_beta(ws, table_path=tmp_path / "t2.tsv")["relative_abundance"] is False
    assert pd.read_csv(ws.metrics_dir / "beta_braycurtis_matrix.tsv", sep="\t", index_col=0).loc["S1", "S2"] > 0.7
    for args in (["--metric", "jaccard"], ["--depth", "50"]):
        assert main(["-w", str(ws.root), "beta", "--table", str(tmp_path / "t1.tsv"), "--relative", *args]) == 2
        assert "--relative" in capsys.readouterr().err


def test_alpha_extra_indices_match_scikit_bio(tmp_path):
    from skbio.diversity.alpha import berger_parker_d, fisher_alpha

    table = _write_diversity_table(tmp_path)
    counts = pd.read_csv(table, sep="\t", index_col=0)
    ws = Workspace.create(tmp_path / "ws", name="bio")
    assert main(["-w", str(ws.root), "alpha", "--table", str(table), "--depth", "0",
                 "--extra", "fisher_alpha", "berger_parker", "inverse_simpson"]) == 0
    got = pd.read_csv(ws.metrics_dir / "alpha_samples.tsv", sep="\t", index_col=0)
    for s in counts:
        c = counts[s].to_numpy()
        c = c[c > 0]
        assert got.loc[s, "berger_parker_mean"] == pytest.approx(berger_parker_d(c), abs=1e-6)
        assert got.loc[s, "fisher_alpha_mean"] == pytest.approx(fisher_alpha(c), abs=1e-5)
        assert got.loc[s, "inverse_simpson_mean"] == pytest.approx(1 / np.sum((c / c.sum()) ** 2), abs=1e-6)
    assert np.isnan(diversity.fisher_alpha(3, 3.0)) and diversity.fisher_alpha(0, 0.0) == 0.0
    plain = diversity.run_alpha(ws, table_path=table, depth=0)
    assert list(plain["metrics_summary"]) == list(diversity.ALPHA_METRICS), "the five usual indices do not change"
    with pytest.raises(diversity.DiversityRefused):
        diversity.run_alpha(ws, table_path=table, depth=0, extra=("other",))


def test_alpha_of_percentages_has_no_chao1(tmp_path, capsys):
    table = tmp_path / "pct.tsv"
    table.write_text("taxon\tS1\tS2\nA\t60.5\t100.0\nB\t39.5\t0\n", encoding="utf-8")
    ws = Workspace.create(tmp_path / "ws", name="bio")
    assert main(["-w", str(ws.root), "alpha", "--table", str(table), "--depth", "0", "--extra", "fisher_alpha"]) == 0
    assert "chao1: sem valor nas 2 amostras" in capsys.readouterr().out
    data = json.loads((ws.metrics_dir / "alpha.json").read_text(encoding="utf-8"))
    assert data["samples_without_value"] == {"chao1": ["S1", "S2"], "fisher_alpha": ["S1", "S2"]}
    assert data["metrics_summary"]["chao1"]["median"] is None and data["metrics_summary"]["shannon"]["max"] > 0
    got = pd.read_csv(ws.metrics_dir / "alpha_samples.tsv", sep="\t", index_col=0)
    assert got["chao1_mean"].isna().all() and got["shannon_mean"].notna().all()


def test_rule_of_observed_taxa_reads_what_alpha_writes(tmp_path):
    from amplisentinel.measure import evaluate_bioinfo_rules

    ws = Workspace.create(tmp_path / "ws", name="bio")
    diversity.run_alpha(ws, table_path=_write_diversity_table(tmp_path), depth=0)
    ws.rules_file.write_text("alpha:\n  observed_median_min: 10\n", encoding="utf-8")
    res = evaluate_bioinfo_rules(ws)
    assert [(v["metric"], v["value"]) for v in res["violations"]] == [("alpha.observed_median", 4.0)]
