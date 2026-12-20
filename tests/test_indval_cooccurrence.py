"""Tests for stratified IndVal.g and compositional co-occurrence networks."""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amplisentinel import cooccurrence, indval
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace


def test_indval_stratified_exclusive_indicator_and_determinism(tmp_path):
    table = tmp_path / "counts.tsv"
    # TaxCtrl exclusive to control (A=1, B=1 -> IndVal=1.0)
    # TaxCase exclusive to case (A=1, B=1 -> IndVal=1.0)
    # TaxUbiq equal everywhere
    table.write_text(
        "feature_id\tS1\tS2\tS3\tS4\tS5\tS6\tS7\tS8\tS9\tS10\tS11\tS12\n"
        "TaxCtrl\t80\t90\t85\t75\t88\t92\t0\t0\t0\t0\t0\t0\n"
        "TaxCase\t0\t0\t0\t0\t0\t0\t80\t90\t85\t75\t88\t92\n"
        "TaxUbiq\t50\t50\t50\t50\t50\t50\t50\t50\t50\t50\t50\t50\n",
        encoding="utf-8",
    )
    meta = tmp_path / "meta.tsv"
    meta.write_text(
        "sample\tstudy\tdiagnosis\n"
        "S1\tP1\tcontrol\nS2\tP1\tcontrol\nS3\tP1\tcontrol\n"
        "S4\tP2\tcontrol\nS5\tP2\tcontrol\nS6\tP2\tcontrol\n"
        "S7\tP1\tcase\nS8\tP1\tcase\nS9\tP1\tcase\n"
        "S10\tP2\tcase\nS11\tP2\tcase\nS12\tP2\tcase\n",
        encoding="utf-8",
    )
    ws1 = Workspace.create(tmp_path / "ws1", name="bio")
    ws2 = Workspace.create(tmp_path / "ws2", name="bio")

    r1 = indval.run_indval(ws1, table_path=table, metadata_path=meta, strata_col="study", permutations=99, seed=13)
    r2 = indval.run_indval(ws2, table_path=table, metadata_path=meta, strata_col="study", permutations=99, seed=13)
    assert r1["features_below_alpha_by_group"] == r2["features_below_alpha_by_group"]

    df = pd.read_csv(r1["results_table"]["path"], sep="\t", index_col=0)
    assert df.loc["TaxCtrl", "best_group"] == "control"
    assert abs(df.loc["TaxCtrl", "indval"] - 1.0) < 1e-6
    assert df.loc["TaxCase", "best_group"] == "case"
    assert abs(df.loc["TaxCase", "indval"] - 1.0) < 1e-6
    assert df.loc["TaxCtrl", "q_value"] <= 0.05
    assert df.loc["TaxCase", "q_value"] <= 0.05

    raw = (ws1.metrics_dir / "indval.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert ws1.ledger.entries()[-1]["event"] == "indval_recorded"
    assert ws1.ledger.verify().ok


def test_cooccurrence_network_topology_bootstrap_and_graphml(tmp_path, capsys):
    # 16 samples with 6 taxa: T1, T2, T3 co-vary strongly together; T4 inversely with T1..T3; T5, T6 noise
    rng = np.random.default_rng(7)
    n = 16
    signal = np.linspace(10, 500, n)
    t1 = np.round(signal + rng.normal(0, 5, n)).clip(5)
    t2 = np.round(signal * 1.1 + rng.normal(0, 5, n)).clip(5)
    t3 = np.round(signal * 0.9 + rng.normal(0, 5, n)).clip(5)
    t4 = np.round((520 - signal) + rng.normal(0, 5, n)).clip(5)
    t5 = np.round(rng.uniform(40, 120, n))
    t6 = np.round(rng.uniform(40, 120, n))
    df = pd.DataFrame(
        [t1, t2, t3, t4, t5, t6],
        index=["T1", "T2", "T3", "T4", "T5", "T6"],
        columns=[f"S{i}" for i in range(1, n + 1)],
    )
    table = tmp_path / "net_counts.tsv"
    df.to_csv(table, sep="\t", index_label="feature_id")

    ws = Workspace.create(tmp_path / "ws_net", name="bio")
    res = cooccurrence.run_cooccurrence(
        ws,
        table_path=table,
        min_prevalence=0.2,
        method="clr_spearman",
        min_abs_corr=0.6,
        max_fdr=0.05,
        bootstrap_reps=10,
        seed=42,
    )
    top = res["topology"]
    assert top["nodes_count"] == 6
    assert top["edges_count"] >= 3
    assert top["positive_edges"] >= 1
    assert top["negative_edges"] >= 1
    assert 0.0 <= top["density"] <= 1.0
    assert 0.0 <= top["global_clustering_transitivity"] <= 1.0

    # GraphML parses cleanly as valid XML
    gml = Path(res["graphml"]["path"])
    assert gml.exists()
    root = ET.fromstring(gml.read_text(encoding="utf-8"))
    assert root.tag.endswith("graphml")

    edges_df = pd.read_csv(res["edges_table"]["path"], sep="\t")
    assert edges_df["bootstrap_stability"].notna().all()

    raw = (ws.metrics_dir / "cooccurrence.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert ws.ledger.entries()[-1]["event"] == "cooccurrence_recorded"
    assert ws.ledger.verify().ok

    # CLI show check
    capsys.readouterr()
    assert main(["-w", str(ws.root), "show", "cooccurrence"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["cooccurrence"]["topology"]["nodes_count"] == 6


def test_indval_and_cooccurrence_refusals(tmp_path):
    ws = Workspace.create(tmp_path / "ws_err", name="bio")
    with pytest.raises(indval.IndValRefused):
        indval.run_indval(ws, table_path=tmp_path / "no.tsv", metadata_path=tmp_path / "no2.tsv")
    with pytest.raises(cooccurrence.CooccurrenceRefused):
        cooccurrence.run_cooccurrence(ws, table_path=tmp_path / "no.tsv", method="bad_method")
