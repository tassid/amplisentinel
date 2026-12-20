"""Tests for ecological assembly null models (`amplisentinel assembly`: RC_bray & betaNTI)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from amplisentinel import assembly, bundle, cli, report
from amplisentinel import queries as q
from amplisentinel.workspace import Workspace


def _init_ws(tmp_path: Path, name: str = "asm_ws") -> Workspace:
    ws_dir = tmp_path / name
    assert cli.main(["new", str(ws_dir), "--name", name]) == 0
    return Workspace.open(ws_dir)


def _write_tsv(path: Path, df: pd.DataFrame, *, index: bool = True) -> Path:
    df.to_csv(path, sep="\t", index=index)
    return path


def test_assembly_rc_bray_and_beta_nti_determinism_and_groups(tmp_path: Path, capsys) -> None:
    ws = _init_ws(tmp_path, "asm_phylo")

    # Two phylogenetic clades: Clade A (T1..T4) and Clade B (T5..T8), separated by long branch
    tree_nwk = (
        "(((T1:0.05,T2:0.05):0.05,(T3:0.05,T4:0.05):0.05):1.5,"
        "((T5:0.05,T6:0.05):0.05,(T7:0.05,T8:0.05):0.05):1.5);\n"
    )
    tree_path = ws.root / "tree.nwk"
    tree_path.write_text(tree_nwk, encoding="utf-8")

    # Group A samples dominated by Clade A (partially overlapping subsets), Group B by Clade B
    counts = pd.DataFrame(
        {
            "A1": [450, 350, 200, 0, 0, 0, 0, 0],
            "A2": [0, 400, 350, 250, 0, 0, 0, 0],
            "A3": [420, 0, 330, 250, 0, 0, 0, 0],
            "B1": [0, 0, 0, 0, 450, 350, 200, 0],
            "B2": [0, 0, 0, 0, 0, 400, 350, 250],
            "B3": [0, 0, 0, 0, 420, 0, 330, 250],
        },
        index=[f"T{i}" for i in range(1, 9)],
    )
    counts.index.name = "ASV_ID"
    tbl = _write_tsv(ws.root / "counts.tsv", counts)
    meta = _write_tsv(
        ws.root / "meta.tsv",
        pd.DataFrame({"sample": ["A1", "A2", "A3", "B1", "B2", "B3"], "env": ["acid", "acid", "acid", "alk", "alk", "alk"]}),
        index=False,
    )

    rc = cli.main(
        [
            "-w",
            str(ws.root),
            "assembly",
            "--table",
            str(tbl),
            "--tree",
            str(tree_path),
            "--metadata",
            str(meta),
            "--group-col",
            "env",
            "--null-reps",
            "29",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "assembly (" in out
    assert "phylo=True" in out

    rep = q.assembly_report(ws)["assembly"]
    assert rep["pairs_count"] == 15  # 6*5/2
    assert rep["has_phylogeny"] is True
    assert rep["beta_nti_summary"]["median"] is not None
    assert rep["rc_bray_summary"]["min"] >= -1.0
    assert rep["rc_bray_summary"]["max"] <= 1.0
    assert "between:acid_vs_alk" in rep["interval_counts_by_scope"]
    assert "within:acid" in rep["interval_counts_by_scope"]

    # Between-clade pairs should have positive RC_bray and high positive betaNTI
    pairs = pd.read_csv(rep["artifacts"]["pairs_tsv"]["path"], sep="\t")
    between_p = pairs[pairs["pair_scope"] == "between:acid_vs_alk"]
    within_p = pairs[pairs["pair_scope"] == "within:acid"]
    assert float(between_p["beta_nti"].mean()) > float(within_p["beta_nti"].mean())
    assert float(between_p["rc_bray"].mean()) > 0.5

    # Exact determinism with same seed
    res2 = assembly.run_assembly(
        ws,
        tbl,
        tree_path=tree_path,
        metadata_path=meta,
        group_col="env",
        null_reps=29,
        seed=42,
        prefix="assembly_rep2",
    )
    assert res2["rc_bray_summary"] == rep["rc_bray_summary"]
    assert res2["beta_nti_summary"] == rep["beta_nti_summary"]
    assert res2["interval_counts"] == rep["interval_counts"]

    # HTML report & RO-Crate citation
    html_text, _ = report.render_report_html(ws, generated_at="2026-12-20T00:00:00Z")
    assert "Ecological assembly null models" in html_text
    assert "Pairwise null-model interval share (%)" in html_text
    bres = bundle.create_bundle(ws)
    assert "stegen2013assembly" in bres["citations_keys"]
    assert ws.ledger.verify().ok


def test_assembly_rc_bray_only_prune_and_refusals(tmp_path: Path) -> None:
    ws = _init_ws(tmp_path, "asm_notree")
    counts = pd.DataFrame(
        {"S1": [50, 30, 10, 5], "S2": [45, 35, 12, 8], "S3": [5, 10, 40, 45], "S4": [8, 12, 38, 42]},
        index=["T1", "T2", "T3", "T4"],
    )
    tbl = _write_tsv(ws.root / "c.tsv", counts)
    res = assembly.run_assembly(ws, tbl, null_reps=19, seed=7)
    assert res["has_phylogeny"] is False
    assert res["beta_nti_summary"] is None
    assert res["pairs_count"] == 6

    # Partial tree refused without --prune-missing, succeeds with --prune-missing
    part_tree = ws.root / "part.nwk"
    part_tree.write_text("((T1:0.1,T2:0.1):0.2,T3:0.3);\n", encoding="utf-8")
    with pytest.raises(assembly.AssemblyRefused):
        assembly.run_assembly(ws, tbl, tree_path=part_tree, null_reps=19, prune_missing=False)
    res_p = assembly.run_assembly(
        ws, tbl, tree_path=part_tree, null_reps=19, prune_missing=True, prefix="assembly_pruned"
    )
    assert res_p["tree"]["common_features"] == 3
    assert res_p["tree"]["features_missing_in_tree"] == 1

    with pytest.raises(assembly.AssemblyRefused):
        assembly.run_assembly(ws, tbl, null_reps=3)
    with pytest.raises(assembly.AssemblyRefused):
        assembly.run_assembly(ws, tbl, rc_cutoff=1.2)
