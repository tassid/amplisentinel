"""Tests for two-group co-occurrence network comparison (`cooccurrence-compare`)."""

from __future__ import annotations

import asyncio
import json
import re

import numpy as np
import pytest

from amplisentinel import cooccurrence, report
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace


def _two_group_network_data(tmp_path):
    rng = np.random.default_rng(2026)
    n_g = 12
    sids = [f"A{i}" for i in range(n_g)] + [f"B{i}" for i in range(n_g)]
    meta_p = tmp_path / "meta.tsv"
    meta_p.write_text(
        "sample-id\tdiagnosis\n"
        + "".join(f"A{i}\tcase\n" for i in range(n_g))
        + "".join(f"B{i}\tctrl\n" for i in range(n_g)),
        encoding="utf-8",
    )

    # Group A ("case"): T1, T2, T3 strongly co-vary; T4, T5 independent
    # Group B ("ctrl"): T1 and T2 are anti-correlated; T4 and T5 co-vary
    z_a = rng.normal(0, 1.2, size=n_g)
    z_b = rng.normal(0, 1.2, size=n_g)

    def _counts(log_mu):
        return np.maximum(1, np.round(np.exp(np.clip(log_mu, 0.5, 6.5))).astype(int))

    mat = np.zeros((6, 2 * n_g), dtype=int)
    # T1, T2, T3
    mat[0, :n_g] = _counts(4.0 + z_a + rng.normal(0, 0.1, n_g))
    mat[1, :n_g] = _counts(4.0 + z_a + rng.normal(0, 0.1, n_g))
    mat[2, :n_g] = _counts(4.0 + z_a + rng.normal(0, 0.1, n_g))
    mat[3, :n_g] = _counts(3.5 + rng.normal(0, 0.4, n_g))
    mat[4, :n_g] = _counts(3.5 + rng.normal(0, 0.4, n_g))
    mat[5, :n_g] = _counts(3.5 + rng.normal(0, 0.4, n_g))

    mat[0, n_g:] = _counts(4.0 + z_b + rng.normal(0, 0.1, n_g))
    mat[1, n_g:] = _counts(4.0 - z_b + rng.normal(0, 0.1, n_g))
    mat[2, n_g:] = _counts(3.5 + rng.normal(0, 0.5, n_g))
    mat[3, n_g:] = _counts(4.0 + z_b + rng.normal(0, 0.1, n_g))
    mat[4, n_g:] = _counts(4.0 + z_b + rng.normal(0, 0.1, n_g))
    mat[5, n_g:] = _counts(3.5 + rng.normal(0, 0.4, n_g))

    rows = ["feature_id\t" + "\t".join(sids)]
    for i in range(6):
        rows.append(f"Taxon{i+1}\t" + "\t".join(str(int(v)) for v in mat[i]))
    tbl_p = tmp_path / "counts.tsv"
    tbl_p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return tbl_p, meta_p


def test_cooccurrence_compare_determinism_overlap_and_cli_mcp_report(tmp_path, capsys):
    pytest.importorskip("mcp")
    from amplisentinel.mcp_server import build_server

    tbl_p, meta_p = _two_group_network_data(tmp_path)
    ws1 = Workspace.create(tmp_path / "ws_cc1", name="ws_cc1")
    ws2 = Workspace.create(tmp_path / "ws_cc2", name="ws_cc2")

    r1 = cooccurrence.run_cooccurrence_compare(
        ws1, table_path=tbl_p, metadata_path=meta_p, group_col="diagnosis",
        min_prevalence=0.2, min_abs_corr=0.4, max_fdr=0.1, permutations=39, seed=42,
    )
    r2 = cooccurrence.run_cooccurrence_compare(
        ws2, table_path=tbl_p, metadata_path=meta_p, group_col="diagnosis",
        min_prevalence=0.2, min_abs_corr=0.4, max_fdr=0.1, permutations=39, seed=42,
    )
    assert r1["global_comparison"] == r2["global_comparison"]
    assert r1["overlap"] == r2["overlap"]
    assert r1["shared_taxa_count"] == 6
    assert r1["diff_edges_q_below_0_05"] >= 1
    assert (ws1.metrics_dir / "cooccurrence_compare_nodes.tsv").is_file()
    assert (ws1.metrics_dir / "cooccurrence_compare_edges.tsv").is_file()

    # CLI + show + MCP + HTML report
    assert main([
        "-w", str(ws1.root), "cooccurrence-compare",
        "--table", str(tbl_p), "--metadata", str(meta_p),
        "--permutations", "25", "--seed", "7",
    ]) == 0
    capsys.readouterr()
    assert main(["-w", str(ws1.root), "show", "cooccurrence-compare"]) == 0
    cli_out = json.loads(capsys.readouterr().out)

    srv = build_server(ws1)

    async def go():
        return json.loads((await srv.call_tool("cooccurrence_compare_report", {})).content[0].text)

    mcp_out = asyncio.run(go())
    assert mcp_out["source"]["sha256"] == cli_out["source"]["sha256"]

    html_text, _ = report.render_report_html(ws1, generated_at="2026-12-19T23:54:00Z")
    assert "Co-occurrence network comparison (case vs ctrl)" in html_text

    raw = (ws1.metrics_dir / "cooccurrence_compare.json").read_text(encoding="utf-8")
    assert "\u2014" not in raw and "\u2013" not in raw
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw.lower())
    assert ws1.ledger.entries()[-1]["event"] == "cooccurrence_compared"
    assert ws1.ledger.verify().ok


def test_cooccurrence_compare_refusals(tmp_path):
    tbl_p, meta_p = _two_group_network_data(tmp_path)
    ws = Workspace.create(tmp_path / "ws_cc_ref", name="ws_cc_ref")
    with pytest.raises(cooccurrence.CooccurrenceRefused):
        cooccurrence.run_cooccurrence_compare(
            ws, table_path=tbl_p, metadata_path=meta_p, group_a="case", group_b="case",
        )
    with pytest.raises(cooccurrence.CooccurrenceRefused):
        cooccurrence.run_cooccurrence_compare(
            ws, table_path=tbl_p, metadata_path=meta_p, permutations=5,
        )


def test_eigenvector_centrality_is_exact_for_star_chain_and_tied_parts():
    star = np.zeros((5, 5))
    star[0, 1:] = star[1:, 0] = 1.0
    # A star with 4 leaves: 1/sqrt(2) in the middle and 1/sqrt(8) in each leaf
    want = [0.5**0.5] + [0.125**0.5] * 4
    assert cooccurrence._eigenvector_centrality(star) == pytest.approx(want, abs=1e-12)

    chain = np.zeros((5, 5))
    for i, w in enumerate((0.9, 0.8, 0.7)):
        chain[i, i + 1] = chain[i + 1, i] = w
    got = cooccurrence._eigenvector_centrality(chain)
    assert chain @ got == pytest.approx(np.linalg.eigvalsh(chain)[-1] * got, abs=1e-12)
    assert got[4] == 0.0

    pairs = np.zeros((5, 5))
    pairs[0, 1] = pairs[1, 0] = pairs[2, 3] = pairs[3, 2] = 0.8
    assert cooccurrence._eigenvector_centrality(pairs) == pytest.approx([0.5, 0.5, 0.5, 0.5, 0.0], abs=1e-12)
    assert not cooccurrence._eigenvector_centrality(np.zeros((3, 3))).any()
