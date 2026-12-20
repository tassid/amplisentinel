"""Tests for compositional CLR transformation and prevalence filtering."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amplisentinel import compositional
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace


def _write_counts(tmp_path: Path) -> Path:
    p = tmp_path / "counts.tsv"
    p.write_text(
        "taxon\tS1\tS2\tS3\tS4\n"
        "TaxA\t100\t80\t90\t110\n"
        "TaxB\t50\t40\t0\t60\n"
        "TaxC\t0\t10\t20\t30\n"
        "Rare1\t5\t0\t0\t0\n"
        "Rare2\t0\t0\t2\t0\n",
        encoding="utf-8",
    )
    return p


def test_clr_pseudocount_and_multi_replace_invariants(tmp_path):
    table = _write_counts(tmp_path)
    ws = Workspace.create(tmp_path / "ws_clr", name="bio")

    res = compositional.run_clr(
        ws,
        table_path=table,
        min_prevalence=0.5,
        pseudocount=0.5,
        zero_method="pseudocount",
    )
    # TaxA (1.0), TaxB (0.75), TaxC (0.75) pass >= 0.5; Rare1 (0.25) & Rare2 (0.25) dropped
    assert res["taxa_before"] == 5
    assert res["taxa_after"] == 3
    assert res["taxa_dropped"] == 2
    assert res["max_abs_sample_clr_mean"] < 1e-10
    assert Path(res["filtered_counts"]["path"]).exists()
    assert Path(res["clr_matrix"]["path"]).exists()

    clr_df = pd.read_csv(res["clr_matrix"]["path"], sep="\t", index_col=0)
    assert list(clr_df.index) == ["TaxA", "TaxB", "TaxC"]
    # Every sample column in CLR must sum to 0
    assert np.allclose(clr_df.mean(axis=0).to_numpy(), 0.0, atol=1e-6)

    # Also test multi_replace mode
    res_mr = compositional.run_clr(
        ws,
        table_path=table,
        min_prevalence=0.5,
        zero_method="multi_replace",
        prefix="clr_mr",
    )
    assert res_mr["zero_method"] == "multi_replace"
    assert res_mr["pseudocount"] is None
    assert res_mr["max_abs_sample_clr_mean"] < 1e-10

    raw = (ws.metrics_dir / "clr.json").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw)
    assert ws.ledger.entries()[-1]["event"] == "clr_transformed"
    assert ws.ledger.verify().ok


def test_clr_refuses_relative_abundance_with_pseudocount(tmp_path):
    rel = tmp_path / "rel.tsv"
    rel.write_text(
        "taxon\tS1\tS2\n"
        "TaxA\t0.6\t0.7\n"
        "TaxB\t0.4\t0.3\n",
        encoding="utf-8",
    )
    ws = Workspace.create(tmp_path / "ws_rel", name="bio")
    with pytest.raises(compositional.CompositionalRefused):
        compositional.run_clr(ws, table_path=rel, min_prevalence=0.5, pseudocount=0.5)

    # Allowed when using multi_replace
    res = compositional.run_clr(ws, table_path=rel, min_prevalence=0.5, zero_method="multi_replace")
    assert res["taxa_after"] == 2


def test_cli_clr_and_show(tmp_path, capsys):
    table = _write_counts(tmp_path)
    ws = Workspace.create(tmp_path / "ws_cli", name="bio")
    assert main([
        "-w", str(ws.root),
        "clr",
        "--table", str(table),
        "--min-prevalence", "0.5",
        "--pseudocount", "1.0",
    ]) == 0
    capsys.readouterr()
    assert main(["-w", str(ws.root), "show", "clr"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["clr"]["pseudocount"] == 1.0
    assert shown["clr"]["taxa_after"] == 3
    assert main(["-w", str(ws.root), "verify"]) == 0
