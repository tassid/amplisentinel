"""Tests for study batch effect and confounder collinearity detection."""

import json
import re
from pathlib import Path

import pytest

from amplisentinel import confounders
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace


def test_confounders_perfect_confounding_vs_balanced_batch(tmp_path):
    meta = tmp_path / "meta.tsv"
    # `study` is 100% confounded with `diagnosis` (P1=control, P2=case)
    # `plate` is perfectly balanced across `diagnosis`
    # `reads` differs systematically between control and case
    meta.write_text(
        "sample\tstudy\tplate\tdiagnosis\treads\n"
        "S1\tP1\tPL1\tcontrol\t10000\n"
        "S2\tP1\tPL2\tcontrol\t11000\n"
        "S3\tP1\tPL1\tcontrol\t10500\n"
        "S4\tP1\tPL2\tcontrol\t10200\n"
        "S5\tP2\tPL1\tcase\t50000\n"
        "S6\tP2\tPL2\tcase\t52000\n"
        "S7\tP2\tPL1\tcase\t49000\n"
        "S8\tP2\tPL2\tcase\t51000\n",
        encoding="utf-8",
    )
    ws = Workspace.create(tmp_path / "ws_conf", name="bio")
    res = confounders.run_confounders(
        ws,
        metadata_path=meta,
        target_col="diagnosis",
        batch_cols=["study", "plate"],
        numeric_cols=["reads"],
    )

    by_batch = {c["batch_col"]: c for c in res["categorical"]}
    study = by_batch["study"]
    plate = by_batch["plate"]

    assert study["cramers_v"] == 1.0
    assert study["theils_u_target_given_batch"] == 1.0
    assert study["batches_with_single_target_class_count"] == 2
    assert study["lopo_evaluable_batches_count"] == 0
    assert study["fisher_p_value"] is not None

    assert plate["cramers_v"] == 0.0
    assert plate["theils_u_target_given_batch"] == 0.0
    assert plate["batches_with_single_target_class_count"] == 0
    assert plate["lopo_evaluable_batches_count"] == 2

    num = res["numeric"][0]
    assert num["column"] == "reads"
    assert num["testable"] is True
    assert num["kruskal_p_value"] < 0.05
    assert num["groups"]["case"]["median"] > num["groups"]["control"]["median"]

    assert Path(res["crosstab_table"]["path"]).exists()
    raw = (ws.metrics_dir / "confounders.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert ws.ledger.entries()[-1]["event"] == "confounders_analyzed"
    assert ws.ledger.verify().ok


def test_cli_confounders_and_show(tmp_path, capsys):
    meta = tmp_path / "m.tsv"
    meta.write_text(
        "sample\tstudy\tdiagnosis\tph\n"
        "S1\tP1\tcontrol\t6.1\n"
        "S2\tP1\tcase\t6.8\n"
        "S3\tP2\tcontrol\t6.2\n"
        "S4\tP2\tcase\t6.9\n",
        encoding="utf-8",
    )
    ws = Workspace.create(tmp_path / "ws_cli", name="bio")
    assert main([
        "-w", str(ws.root),
        "confounders",
        "--metadata", str(meta),
        "--target-col", "diagnosis",
        "--batch-cols", "study",
        "--numeric-cols", "ph",
    ]) == 0
    capsys.readouterr()
    assert main(["-w", str(ws.root), "show", "confounders"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["confounders"]["categorical"][0]["lopo_evaluable_batches_count"] == 2
    assert main(["-w", str(ws.root), "verify"]) == 0


def test_confounders_refusals(tmp_path):
    ws = Workspace.create(tmp_path / "ws_err", name="bio")
    with pytest.raises(confounders.ConfoundersRefused):
        confounders.run_confounders(ws, metadata_path=tmp_path / "missing.tsv")
    meta = tmp_path / "m.tsv"
    meta.write_text("sample\tstudy\nS1\tP1\n", encoding="utf-8")
    with pytest.raises(confounders.ConfoundersRefused):
        confounders.run_confounders(ws, metadata_path=meta, target_col="diagnosis")
