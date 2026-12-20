"""Tests for Phylogenetic Diversity (`phylo`) and ASV Sequence QC (`seq-qc`)."""

from __future__ import annotations

import asyncio
import gzip
import json
import re
import zipfile

import pytest

from amplisentinel import phylo, report, seq_qc
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace


def _phylo_fixtures(tmp_path):
    tree_p = tmp_path / "rooted.nwk"
    tree_p.write_text("((ASV1:0.2,ASV2:0.3):0.5,((ASV3:0.4,ASV4:0.1):0.3,EXTRA_TIP:0.9):0.2);\n", encoding="utf-8")
    tbl_p = tmp_path / "counts.tsv"
    tbl_p.write_text(
        "feature_id\tS1\tS2\tS3\tS4\n"
        "ASV1\t40\t35\t0\t20\n"
        "ASV2\t20\t25\t0\t10\n"
        "ASV3\t0\t0\t45\t20\n"
        "ASV4\t0\t0\t15\t10\n",
        encoding="utf-8",
    )
    return tbl_p, tree_p


def test_phylo_faith_pd_unifrac_rarefaction_determinism_and_qza(tmp_path):
    tbl_p, tree_p = _phylo_fixtures(tmp_path)
    ws1 = Workspace.create(tmp_path / "ws_ph1", name="ws_ph1")
    ws2 = Workspace.create(tmp_path / "ws_ph2", name="ws_ph2")

    r1 = phylo.run_phylo(ws1, table_path=tbl_p, tree_path=tree_p, depth=40, iterations=6, seed=42)
    r2 = phylo.run_phylo(ws2, table_path=tbl_p, tree_path=tree_p, depth=40, iterations=6, seed=42)

    assert r1["faith_pd_summary"] == r2["faith_pd_summary"]
    assert r1["unweighted_unifrac"]["distance_summary"] == r2["unweighted_unifrac"]["distance_summary"]
    assert r1["weighted_unifrac"]["distance_summary"] == r2["weighted_unifrac"]["distance_summary"]
    assert r1["tree_tips_pruned"] == 1  # EXTRA_TIP sheared cleanly
    assert r1["common_features"] == 4
    assert r1["samples_kept"] == 4
    assert r1["faith_pd_summary"]["min"] > 0.0
    assert (ws1.metrics_dir / "phylo_faith_pd.tsv").is_file()
    assert (ws1.metrics_dir / "phylo_weighted_unifrac_pcoa.tsv").is_file()

    # QIIME 2 .qza tree support with UUID provenance
    qza_tree = tmp_path / "tree.qza"
    fake_uuid = "11111111-2222-3333-4444-555555555555"
    with zipfile.ZipFile(qza_tree, "w") as zf:
        zf.writestr(f"{fake_uuid}/data/tree.nwk", tree_p.read_text(encoding="utf-8"))
    rq = phylo.run_phylo(ws1, table_path=tbl_p, tree_path=qza_tree, depth=0)
    assert rq["sources"]["tree"]["qza_uuid"] == fake_uuid

    raw = (ws1.metrics_dir / "phylo.json").read_text(encoding="utf-8")
    assert "\u2014" not in raw and "\u2013" not in raw
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw.lower())
    assert ws1.ledger.entries()[-1]["event"] == "phylo_diversity_recorded"
    assert ws1.ledger.verify().ok


def test_phylo_refusals_unrooted_missing_features_and_midpoint_prune(tmp_path):
    ws = Workspace.create(tmp_path / "ws_ph_ref", name="ws_ph_ref")
    tbl_p, tree_p = _phylo_fixtures(tmp_path)

    # Unrooted tree refused unless --midpoint-root
    unrooted = tmp_path / "unrooted.nwk"
    unrooted.write_text("(ASV1:0.2,ASV2:0.3,(ASV3:0.4,ASV4:0.1):0.3);\n", encoding="utf-8")
    with pytest.raises(phylo.PhyloRefused):
        phylo.run_phylo(ws, table_path=tbl_p, tree_path=unrooted)
    rm = phylo.run_phylo(ws, table_path=tbl_p, tree_path=unrooted, midpoint_root=True)
    assert rm["tree"]["midpoint_root_applied"] is True

    # Missing table feature in tree refused unless --prune-missing
    tbl_extra = tmp_path / "counts_extra.tsv"
    tbl_extra.write_text(
        tbl_p.read_text(encoding="utf-8") + "ASV_MISSING\t5\t5\t5\t5\n",
        encoding="utf-8",
    )
    with pytest.raises(phylo.PhyloRefused):
        phylo.run_phylo(ws, table_path=tbl_extra, tree_path=tree_p)
    rp = phylo.run_phylo(ws, table_path=tbl_extra, tree_path=tree_p, prune_missing=True)
    assert rp["features_missing_from_tree"] == 1
    assert rp["read_mass_retained_pct_median"] < 100.0

    # Negative branch length refused
    bad_tree = tmp_path / "neg.nwk"
    bad_tree.write_text("((ASV1:-0.2,ASV2:0.3):0.5,(ASV3:0.4,ASV4:0.1):0.2);\n", encoding="utf-8")
    with pytest.raises(phylo.PhyloRefused):
        phylo.run_phylo(ws, table_path=tbl_p, tree_path=bad_tree)


def test_seq_qc_lengths_gc_homopolymers_ambiguous_rc_dups_and_qza(tmp_path):
    ws = Workspace.create(tmp_path / "ws_sq", name="ws_sq")
    ws.runs_file.write_text("runs:\n  P1: {}\n", encoding="utf-8")
    ws.state.register(["P1"])

    s_norm = "ACGTTGCATGCAACGTACGT"  # 20 bp, 50% GC
    s_rc = "ACGTACGTTGCATGCAACGT"    # exact reverse complement of s_norm
    s_hp = "ACGTAAAAAAACGTACGTAC"    # 20 bp, 7-A homopolymer
    s_amb = "ACGTNNRYACGTACGTACGT"   # 20 bp, 2 N + R + Y
    s_short = "ACGTACGT"             # 8 bp outlier

    fa = tmp_path / "asvs.fasta"
    fa.write_text(
        f">ASV1\n{s_norm}\n"
        f">ASV2\n{s_norm}\n"      # exact duplicate of ASV1
        f">ASV3\n{s_rc}\n"        # RC match of ASV1/ASV2
        f">ASV4\n{s_hp}\n"        # homopolymer >= 6
        f">ASV5\n{s_amb}\n"       # ambiguous N + IUPAC
        f">ASV6\n{s_short}\n",    # short outlier
        encoding="utf-8",
    )

    res = seq_qc.run_seq_qc(ws, fasta_path=fa, run="P1", min_length=15, max_length=30, homopolymer_min=6)
    assert res["sequences_total"] == 6
    assert res["exact_duplicate_sequence_groups"] == 1
    assert res["exact_duplicate_excess_records"] == 1
    assert res["reverse_complement_duplicate_sequences"] == 3  # ASV1, ASV2, ASV3 all have RC in file
    assert res["length_summary"]["min"] == 8
    assert res["length_summary"]["median"] == 20.0
    assert res["length_summary"]["below_declared_min"] == 1
    assert res["length_summary"]["above_declared_max"] == 0
    assert res["ambiguous_bases"]["sequences_with_n"] == 1
    assert res["ambiguous_bases"]["total_n_bases"] == 2
    assert res["ambiguous_bases"]["non_acgt_counts"] == {"N": 2, "R": 1, "Y": 1}
    assert res["homopolymers"]["max_run_length"] == 7
    assert res["homopolymers"]["sequences_at_or_above_threshold"] == 1
    assert res["homopolymers"]["counts_by_base"] == {"A": 1}

    # Test .gz and .qza inputs
    fa_gz = tmp_path / "asvs.fasta.gz"
    with gzip.open(fa_gz, "wt", encoding="utf-8") as fh:
        fh.write(fa.read_text(encoding="utf-8"))
    rgz = seq_qc.run_seq_qc(ws, fasta_path=fa_gz)
    assert rgz["sequences_total"] == 6

    fa_qza = tmp_path / "rep_seqs.qza"
    fake_uuid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    with zipfile.ZipFile(fa_qza, "w") as zf:
        zf.writestr(f"{fake_uuid}/data/dna-sequences.fasta", fa.read_text(encoding="utf-8"))
    rqza = seq_qc.run_seq_qc(ws, fasta_path=fa_qza)
    assert rqza["source"]["qza_uuid"] == fake_uuid

    raw = (ws.metrics_dir / "seq_qc_P1.json").read_text(encoding="utf-8")
    assert "\u2014" not in raw and "\u2013" not in raw
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw.lower())
    assert ws.ledger.verify().ok

    # Refusals
    bad = tmp_path / "not_fasta.txt"
    bad.write_text("ACGTACGT\n", encoding="utf-8")
    with pytest.raises(seq_qc.SeqQcRefused):
        seq_qc.run_seq_qc(ws, fasta_path=bad)
    with pytest.raises(seq_qc.SeqQcRefused):
        seq_qc.run_seq_qc(ws, fasta_path=fa, min_length=30, max_length=10)


def test_cli_mcp_and_report_integration_for_phylo_and_seq_qc(tmp_path, capsys):
    pytest.importorskip("mcp")
    from amplisentinel.mcp_server import build_server

    ws = Workspace.create(tmp_path / "ws_int2", name="ws_int2")
    ws.runs_file.write_text("runs:\n  P1: {}\n", encoding="utf-8")
    ws.state.register(["P1"])

    tbl_p, tree_p = _phylo_fixtures(tmp_path)
    fa = tmp_path / "seqs.fasta"
    fa.write_text(">ASV1\nACGTTGCATGCAACGTACGT\n>ASV2\nTGCAACGTACGTTGCATGCA\n", encoding="utf-8")

    assert main(["-w", str(ws.root), "phylo", "--table", str(tbl_p), "--tree", str(tree_p)]) == 0
    assert main(["-w", str(ws.root), "seq-qc", "--fasta", str(fa), "--run", "P1"]) == 0
    capsys.readouterr()

    assert main(["-w", str(ws.root), "show", "phylo"]) == 0
    ph_cli = json.loads(capsys.readouterr().out)
    assert main(["-w", str(ws.root), "show", "seq-qc", "P1"]) == 0
    sq_cli = json.loads(capsys.readouterr().out)

    srv = build_server(ws)

    async def go():
        ph_m = json.loads((await srv.call_tool("phylo_report", {})).content[0].text)
        sq_m = json.loads((await srv.call_tool("seq_qc_report", {"run": "P1"})).content[0].text)
        return ph_m, sq_m

    ph_m, sq_m = asyncio.run(go())
    assert ph_m["source"]["sha256"] == ph_cli["source"]["sha256"]
    assert sq_m["source"]["sha256"] == sq_cli["source"]["sha256"]

    html_text, meta = report.render_report_html(ws, generated_at="2026-12-19T23:52:00Z")
    assert "Phylogenetic diversity (Faith PD and UniFrac)" in html_text
    assert "ASV sequence QC audit (P1)" in html_text
    assert "Top ASV sequence lengths" in html_text
    assert meta["bioinfo_count"] >= 2
    assert ws.ledger.verify().ok
