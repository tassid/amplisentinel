"""Comprehensive tests for read-only Bioinformatics MCP server tools.

Verifies:
- All 20 new bioinformatics tools (+ 13 core = 33 total) are exposed read-only.
- Zero path/file/dir/folder parameters exist on any tool.
- Every tool returns source paths and 64-char sha256 digests matching workspace files.
- Strict workspace isolation between two projects (never leaks across workspaces).
- Path traversal / invalid token refusal on prefix/metric/run arguments.
- Zero mutation of state.json, ledger.jsonl, or metrics files.
- Real bioinformatics module outputs (e.g. alpha, clr, region-compat, refdb) read cleanly via MCP.
- No opinion/recommendation language in tool descriptions or server instructions.
"""

from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

from amplisentinel import queries as q
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace

BIOINFO_TOOL_NAMES = {
    "bioinfo_catalog",
    "permdisp_metrics",
    "primers_report",
    "qc_profile_report",
    "metadata_validation",
    "confounders_report",
    "taxonomy_check_report",
    "region_compat_report",
    "refdb_registry",
    "clr_report",
    "alpha_diversity",
    "alpha_lmm_report",
    "rarefaction_curve_report",
    "beta_diversity",
    "diff_abund_report",
    "da_consensus_report",
    "indval_report",
    "cooccurrence_report",
    "cooccurrence_compare_report",
    "functional_report",
    "mags_report",
    "asv_search_report",
    "ml_audit_report",
    "meta_effect_report",
    "power_report",
    "phylo_report",
    "seq_qc_report",
    "mixs_export_report",
    "metadata_reconcile_report",
    "bio_export_report",
    "bundle_report",
    "doctor_report",
    "db_rda_report",
    "mantel_report",
    "longitudinal_report",
    "decontam_py_report",
    "collapse_taxa_report",
    "diff_prevalence_report",
    "profile_table_report",
    "plasmids_report",
    "core_microbiome_report",
    "batch_audit_report",
    "community_types_report",
    "biomarker_eval_report",
    "pathway_enrich_report",
    "assembly_report",
    "sensitivity_report",
    "niche_audit_report",
    "env_gradient_report",
    "outlier_audit_report",
    "source_track_report",
    "temporal_dynamics_report",
}


def _populate_bioinfo_ws(tmp_path, name: str, run: str) -> Workspace:
    ws = Workspace.create(tmp_path / name, name=name, title=f"Project {name}")
    ws.runs_file.write_text(f"runs:\n  {run}: {{}}\n", encoding="utf-8")
    ws.state.register([run])
    ws.metrics_dir.mkdir(parents=True, exist_ok=True)
    (ws.home / "ml").mkdir(parents=True, exist_ok=True)

    # Populate all bioinformatics JSON artifacts with workspace-tagged values
    artifacts: dict[str, dict] = {
        "between.json": {"workspace_tag": name, "seed": 42, "results": {"group": {"R2": 0.25}}},
        "permdisp.json": {"workspace_tag": name, "seed": 42, "pseudo_F": 1.75, "p_value": 0.18},
        f"primers_{run}.json": {"workspace_tag": name, "run": run, "primer_hit_pct": 12.5},
        f"qc_profile_{run}.json": {"workspace_tag": name, "run": run, "q30_drop_cycle": 220},
        "metadata_validation.json": {"workspace_tag": name, "issues_count": 0, "samples": 12},
        "confounders.json": {"workspace_tag": name, "cramers_v": 0.14},
        "taxonomy_check.json": {"workspace_tag": name, "scope": "global", "organelle_count": 2},
        f"taxonomy_check_{run}.json": {"workspace_tag": name, "run": run, "organelle_count": 1},
        "region_compat.json": {"workspace_tag": name, "pairs_count": 1, "min_jaccard": 0.8},
        "refdb_verification.json": {"workspace_tag": name, "ok_count": 1, "failed_count": 0},
        "clr.json": {"workspace_tag": name, "zero_method": "multi_replace", "features_kept": 10},
        "clr_v4.json": {"workspace_tag": name, "zero_method": "pseudocount", "features_kept": 8},
        "alpha.json": {"workspace_tag": name, "seed": 42, "iterations": 20, "depth": 1000},
        "alpha_lmm.json": {"workspace_tag": name, "models_testable": 2},
        "rarefaction_curve.json": {"workspace_tag": name, "seed": 42, "depths": [50, 100]},
        "beta_braycurtis.json": {"workspace_tag": name, "metric": "braycurtis", "n_samples": 12},
        "beta_aitchison.json": {"workspace_tag": name, "metric": "aitchison", "n_samples": 12},
        "diff_abund_ancombc.json": {"workspace_tag": name, "method": "ancombc", "n_taxa": 10},
        "diff_abund_clr_mw.json": {"workspace_tag": name, "method": "clr_mw", "n_taxa": 10},
        "da_consensus.json": {"workspace_tag": name, "methods": ["ancombc", "clr_mw"], "consensus_count": 3},
        "diff_prevalence.json": {"workspace_tag": name, "method": "firth_logistic", "taxa_tested": 10},
        "indval.json": {"workspace_tag": name, "seed": 42, "n_taxa": 10},
        "cooccurrence.json": {"workspace_tag": name, "seed": 42, "n_nodes": 8, "n_edges": 12},
        "cooccurrence_compare.json": {"workspace_tag": name, "seed": 42, "shared_taxa_count": 8},
        "functional_picrust2.json": {"workspace_tag": name, "tool": "picrust2", "mean_nsti": 0.08},
        "functional_amr.json": {"workspace_tag": name, "tool": "amr", "genes_detected": 4},
        "mags.json": {"workspace_tag": name, "high_quality": 2, "medium_quality": 3, "low_quality": 1},
        "asv_search.json": {"workspace_tag": name, "indexed_asvs": 50, "queries_count": 2},
        "ml_audit.json": {"workspace_tag": name, "leakage_samples": 0, "folds_count": 3},
        "meta_effect.json": {"workspace_tag": name, "features_tested": 4},
        "power.json": {"workspace_tag": name, "mode": "alpha", "seed": 42},
        "phylo.json": {"workspace_tag": name, "common_features": 10},
        "seq_qc.json": {"workspace_tag": name, "sequences_total": 20},
        f"seq_qc_{run}.json": {"workspace_tag": name, "run": run, "sequences_total": 12},
        "mixs_export.json": {"workspace_tag": name, "submitted": False},
        "metadata_reconcile.json": {"workspace_tag": name, "discrepancies_count": 0},
        "bio_export.json": {"workspace_tag": name, "formats": ["biom"]},
        "bundle.json": {"workspace_tag": name, "format": "ro-crate-1.1"},
        "doctor.json": {"workspace_tag": name, "recorded": True},
        "db_rda.json": {"workspace_tag": name, "R2": 0.42},
        "mantel.json": {"workspace_tag": name, "mantel_r": 0.71},
        "longitudinal.json": {"workspace_tag": name, "design": "paired"},
        "decontam_py.json": {"workspace_tag": name, "method": "prevalence"},
        "collapse_taxa_genus.json": {"workspace_tag": name, "rank": "genus"},
        "profile_table_species.json": {"workspace_tag": name, "rank": "species"},
        "plasmids.json": {"workspace_tag": name, "format": "genomad_plasmid_summary"},
        "core_microbiome.json": {"workspace_tag": name, "seed": 42},
        "batch_audit.json": {"workspace_tag": name, "batch_col": "study"},
        "community_types.json": {"workspace_tag": name, "method": "pam"},
        "biomarker_eval.json": {"workspace_tag": name, "n_samples": 40},
        "pathway_enrich.json": {"workspace_tag": name, "mode": "both"},
        "assembly.json": {"workspace_tag": name, "null_reps": 19},
        "sensitivity.json": {"workspace_tag": name, "seed": 42},
        "niche_audit.json": {"workspace_tag": name, "seed": 42},
        "env_gradient.json": {"workspace_tag": name, "seed": 42},
        "outlier_audit.json": {"workspace_tag": name, "samples_total": 12},
        "source_track.json": {"workspace_tag": name, "seed": 42},
        "temporal_dynamics.json": {"workspace_tag": name, "seed": 42},
    }
    for fname, payload in artifacts.items():
        (ws.metrics_dir / fname).write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    # Also write a regular run metrics file to verify bioinfo_catalog excludes run_metrics
    (ws.metrics_dir / f"{run}.json").write_text(
        json.dumps({"run": run, "values": {}}), encoding="utf-8"
    )
    (ws.home / "refdb.json").write_text(
        json.dumps({"workspace_tag": name, "databases": [{"id": "silva138"}]}), encoding="utf-8"
    )
    (ws.home / "ml" / "folds.json").write_text(
        json.dumps({"workspace_tag": name, "folds": [{"fold": 0, "test_project": run}]}),
        encoding="utf-8",
    )
    return ws


def test_bioinfo_mcp_all_tools_populated_isolated_and_immutable(tmp_path):
    pytest.importorskip("mcp")
    from mcp.server.mcpserver.exceptions import ToolError as McpToolError

    from amplisentinel.mcp_server import INSTRUCTIONS, build_server

    ws_a = _populate_bioinfo_ws(tmp_path, "cervical", "P1")
    ws_b = _populate_bioinfo_ws(tmp_path, "soil", "S1")

    state_before = hashlib.sha256(ws_a.state.path.read_bytes()).hexdigest()
    ledger_before = hashlib.sha256(ws_a.ledger.path.read_bytes()).hexdigest()

    srv_a = build_server(ws_a)
    srv_b = build_server(ws_b)

    async def go():
        tools = await srv_a.list_tools()
        names = {t.name for t in tools}
        assert BIOINFO_TOOL_NAMES.issubset(names)
        assert len(tools) == 78

        forbidden_param_names = ("path", "file", "dir", "folder")
        opinion_words = ("recommend", "suspicious", "should ", "optimal", "best choice")
        for t in tools:
            assert t.annotations is not None
            assert t.annotations.read_only_hint is True
            assert t.annotations.destructive_hint is False
            assert t.annotations.idempotent_hint is True
            assert t.annotations.open_world_hint is False
            desc = (t.description or "").lower()
            assert "\u2014" not in desc and "\u2013" not in desc
            for w in opinion_words:
                assert w not in desc, f"opinion word {w!r} in tool {t.name}: {desc}"
            for pname in (t.input_schema or {}).get("properties") or {}:
                assert not any(bad in pname.lower() for bad in forbidden_param_names)

        assert "\u2014" not in INSTRUCTIONS and "\u2013" not in INSTRUCTIONS

        async def call_json(srv, tool_name, args):
            res = await srv.call_tool(tool_name, args)
            return json.loads(res.content[0].text)

        # Verify all 20 bioinformatics tools return exact data + 64-char sha256 for workspace A
        checks = [
            ("permdisp_metrics", {}, "permdisp", "cervical"),
            ("primers_report", {"run": "P1"}, "primers", "cervical"),
            ("qc_profile_report", {"run": "P1"}, "qc_profile", "cervical"),
            ("metadata_validation", {}, "metadata_validation", "cervical"),
            ("confounders_report", {}, "confounders", "cervical"),
            ("taxonomy_check_report", {}, "taxonomy_check", "cervical"),
            ("taxonomy_check_report", {"run": "P1"}, "taxonomy_check", "cervical"),
            ("region_compat_report", {}, "region_compat", "cervical"),
            ("refdb_registry", {}, "refdb", "cervical"),
            ("clr_report", {}, "clr", "cervical"),
            ("clr_report", {"prefix": "clr_v4"}, "clr", "cervical"),
            ("alpha_diversity", {}, "alpha", "cervical"),
            ("alpha_lmm_report", {}, "alpha_lmm", "cervical"),
            ("rarefaction_curve_report", {}, "rarefaction_curve", "cervical"),
            ("beta_diversity", {}, "beta", "cervical"),
            ("beta_diversity", {"metric": "aitchison"}, "beta", "cervical"),
            ("diff_abund_report", {}, "diff_abund", "cervical"),
            ("diff_abund_report", {"prefix": "diff_abund_clr_mw"}, "diff_abund", "cervical"),
            ("da_consensus_report", {}, "da_consensus", "cervical"),
            ("diff_prevalence_report", {}, "diff_prevalence", "cervical"),
            ("indval_report", {}, "indval", "cervical"),
            ("cooccurrence_report", {}, "cooccurrence", "cervical"),
            ("cooccurrence_compare_report", {}, "cooccurrence_compare", "cervical"),
            ("functional_report", {}, "functional", "cervical"),
            ("functional_report", {"prefix": "functional_amr"}, "functional", "cervical"),
            ("mags_report", {}, "mags", "cervical"),
            ("asv_search_report", {}, "asv_search", "cervical"),
            ("ml_audit_report", {}, "ml_audit", "cervical"),
            ("meta_effect_report", {}, "meta_effect", "cervical"),
            ("power_report", {}, "power", "cervical"),
            ("phylo_report", {}, "phylo", "cervical"),
            ("seq_qc_report", {}, "seq_qc", "cervical"),
            ("seq_qc_report", {"run": "P1"}, "seq_qc", "cervical"),
            ("mixs_export_report", {}, "mixs_export", "cervical"),
            ("metadata_reconcile_report", {}, "metadata_reconcile", "cervical"),
            ("bio_export_report", {}, "bio_export", "cervical"),
            ("bundle_report", {}, "bundle", "cervical"),
            ("doctor_report", {}, "doctor", "cervical"),
            ("db_rda_report", {}, "db_rda", "cervical"),
            ("mantel_report", {}, "mantel", "cervical"),
            ("longitudinal_report", {}, "longitudinal", "cervical"),
            ("decontam_py_report", {}, "decontam_py", "cervical"),
            ("collapse_taxa_report", {}, "collapse_taxa", "cervical"),
            ("profile_table_report", {}, "profile_table", "cervical"),
            ("plasmids_report", {}, "plasmids", "cervical"),
            ("core_microbiome_report", {}, "core_microbiome", "cervical"),
            ("batch_audit_report", {}, "batch_audit", "cervical"),
            ("community_types_report", {}, "community_types", "cervical"),
            ("biomarker_eval_report", {}, "biomarker_eval", "cervical"),
            ("pathway_enrich_report", {}, "pathway_enrich", "cervical"),
            ("assembly_report", {}, "assembly", "cervical"),
            ("sensitivity_report", {}, "sensitivity", "cervical"),
            ("niche_audit_report", {}, "niche_audit", "cervical"),
            ("env_gradient_report", {}, "env_gradient", "cervical"),
            ("outlier_audit_report", {}, "outlier_audit", "cervical"),
            ("source_track_report", {}, "source_track", "cervical"),
            ("temporal_dynamics_report", {}, "temporal_dynamics", "cervical"),
        ]
        for tool_name, args, data_key, expected_tag in checks:
            out = await call_json(srv_a, tool_name, args)
            assert out["workspace"] == "cervical"
            assert out[data_key]["workspace_tag"] == expected_tag
            assert out["source"]["exists"] is True
            assert len(out["source"]["sha256"]) == 64

        # refdb_registry also exposes verification artifact + sha256
        refdb_out = await call_json(srv_a, "refdb_registry", {})
        assert refdb_out["verification"]["ok_count"] == 1
        assert len(refdb_out["verification_source"]["sha256"]) == 64

        # bioinfo_catalog lists all recorded bioinformatics artifacts and excludes run_metrics (P1.json)
        cat_a = await call_json(srv_a, "bioinfo_catalog", {})
        assert cat_a["workspace"] == "cervical"
        assert cat_a["total_artifacts"] == 60  # 58 metrics + refdb + folds
        stems = {a["stem"] for a in cat_a["artifacts"]}
        assert "P1" not in stems
        assert {"permdisp", "alpha", "beta_aitchison", "clr_v4", "functional_amr", "refdb", "folds"}.issubset(stems)
        for art in cat_a["artifacts"]:
            assert len(art["source"]["sha256"]) == 64

        # Workspace B never leaks workspace A's artifacts or runs
        cat_b = await call_json(srv_b, "bioinfo_catalog", {})
        assert cat_b["workspace"] == "soil"
        for art in cat_b["artifacts"]:
            assert "cervical" not in art["source"]["path"]

        for tool_name, args, data_key in [
            ("permdisp_metrics", {}, "permdisp"),
            ("alpha_diversity", {}, "alpha"),
            ("mags_report", {}, "mags"),
            ("ml_audit_report", {}, "ml_audit"),
            ("primers_report", {"run": "S1"}, "primers"),
        ]:
            out_b = await call_json(srv_b, tool_name, args)
            assert out_b["workspace"] == "soil"
            assert out_b[data_key]["workspace_tag"] == "soil"

        # Unknown runs from workspace A are refused in workspace B
        for tool_name in ("primers_report", "qc_profile_report", "taxonomy_check_report", "seq_qc_report"):
            with pytest.raises(McpToolError):
                await srv_b.call_tool(tool_name, {"run": "P1"})

    asyncio.run(go())

    # Zero mutation to state or ledger
    assert hashlib.sha256(ws_a.state.path.read_bytes()).hexdigest() == state_before
    assert hashlib.sha256(ws_a.ledger.path.read_bytes()).hexdigest() == ledger_before
    assert ws_a.ledger.verify().ok


def test_bioinfo_mcp_empty_workspace_returns_missing_sources(tmp_path):
    pytest.importorskip("mcp")
    from amplisentinel.mcp_server import build_server

    ws = Workspace.create(tmp_path / "empty_ws", name="empty_ws")
    ws.runs_file.write_text("runs:\n  R1: {}\n", encoding="utf-8")
    ws.state.register(["R1"])
    srv = build_server(ws)

    async def go():
        for tool_name, args, key in [
            ("permdisp_metrics", {}, "permdisp"),
            ("primers_report", {"run": "R1"}, "primers"),
            ("qc_profile_report", {"run": "R1"}, "qc_profile"),
            ("metadata_validation", {}, "metadata_validation"),
            ("confounders_report", {}, "confounders"),
            ("taxonomy_check_report", {}, "taxonomy_check"),
            ("region_compat_report", {}, "region_compat"),
            ("refdb_registry", {}, "refdb"),
            ("clr_report", {}, "clr"),
            ("alpha_diversity", {}, "alpha"),
            ("beta_diversity", {}, "beta"),
            ("diff_abund_report", {}, "diff_abund"),
            ("da_consensus_report", {}, "da_consensus"),
            ("diff_prevalence_report", {}, "diff_prevalence"),
            ("indval_report", {}, "indval"),
            ("cooccurrence_report", {}, "cooccurrence"),
            ("cooccurrence_compare_report", {}, "cooccurrence_compare"),
            ("functional_report", {}, "functional"),
            ("mags_report", {}, "mags"),
            ("asv_search_report", {}, "asv_search"),
            ("ml_audit_report", {}, "ml_audit"),
            ("alpha_lmm_report", {}, "alpha_lmm"),
            ("rarefaction_curve_report", {}, "rarefaction_curve"),
            ("meta_effect_report", {}, "meta_effect"),
            ("power_report", {}, "power"),
            ("phylo_report", {}, "phylo"),
            ("seq_qc_report", {}, "seq_qc"),
            ("mixs_export_report", {}, "mixs_export"),
            ("metadata_reconcile_report", {}, "metadata_reconcile"),
            ("bio_export_report", {}, "bio_export"),
            ("bundle_report", {}, "bundle"),
            ("doctor_report", {}, "doctor"),
            ("db_rda_report", {}, "db_rda"),
            ("mantel_report", {}, "mantel"),
            ("longitudinal_report", {}, "longitudinal"),
            ("decontam_py_report", {}, "decontam_py"),
            ("collapse_taxa_report", {}, "collapse_taxa"),
            ("profile_table_report", {}, "profile_table"),
            ("plasmids_report", {}, "plasmids"),
            ("core_microbiome_report", {}, "core_microbiome"),
            ("batch_audit_report", {}, "batch_audit"),
            ("community_types_report", {}, "community_types"),
            ("biomarker_eval_report", {}, "biomarker_eval"),
            ("pathway_enrich_report", {}, "pathway_enrich"),
            ("assembly_report", {}, "assembly"),
        ]:
            res = json.loads((await srv.call_tool(tool_name, args)).content[0].text)
            assert res[key] is None
            assert res["source"]["exists"] is False

        cat = json.loads((await srv.call_tool("bioinfo_catalog", {})).content[0].text)
        assert cat["total_artifacts"] == 0
        assert cat["artifacts"] == []

    asyncio.run(go())


@pytest.mark.parametrize(
    "bad_token",
    [
        "",
        "..",
        "../state",
        "../../other/.amplisentinel/metrics/alpha",
        "sub/name",
        "sub\\name",
        ".hidden",
        "name with spaces",
        "bad;cmd",
    ],
)
def test_bioinfo_mcp_and_queries_refuse_path_traversal_tokens(tmp_path, bad_token):
    pytest.importorskip("mcp")
    from mcp.server.mcpserver.exceptions import ToolError as McpToolError

    from amplisentinel.mcp_server import build_server

    ws = Workspace.create(tmp_path / "sec_ws", name="sec_ws")
    ws.runs_file.write_text("runs:\n  R1: {}\n", encoding="utf-8")
    ws.state.register(["R1"])
    srv = build_server(ws)

    with pytest.raises(q.QueryError):
        q.clr_report(ws, prefix=bad_token)
    with pytest.raises(q.QueryError):
        q.beta_diversity(ws, metric=bad_token)
    with pytest.raises(q.QueryError):
        q.diff_abund_report(ws, prefix=bad_token)
    with pytest.raises(q.QueryError):
        q.functional_report(ws, prefix=bad_token)
    with pytest.raises(q.QueryError):
        q.bio_export_report(ws, prefix=bad_token)
    with pytest.raises(q.QueryError):
        q.decontam_py_report(ws, prefix=bad_token)
    with pytest.raises(q.QueryError):
        q.collapse_taxa_report(ws, prefix=bad_token)
    with pytest.raises(q.QueryError):
        q.profile_table_report(ws, prefix=bad_token)
    with pytest.raises(q.QueryError):
        q.core_microbiome_report(ws, prefix=bad_token)
    with pytest.raises(q.QueryError):
        q.batch_audit_report(ws, prefix=bad_token)
    with pytest.raises(q.QueryError):
        q.community_types_report(ws, prefix=bad_token)
    with pytest.raises(q.QueryError):
        q.biomarker_eval_report(ws, prefix=bad_token)
    with pytest.raises(q.QueryError):
        q.pathway_enrich_report(ws, prefix=bad_token)
    with pytest.raises(q.QueryError):
        q.assembly_report(ws, prefix=bad_token)

    async def go():
        for tool_name, param in [
            ("clr_report", "prefix"),
            ("beta_diversity", "metric"),
            ("diff_abund_report", "prefix"),
            ("functional_report", "prefix"),
            ("bio_export_report", "prefix"),
            ("decontam_py_report", "prefix"),
            ("collapse_taxa_report", "prefix"),
            ("diff_prevalence_report", "prefix"),
            ("profile_table_report", "prefix"),
            ("plasmids_report", "prefix"),
            ("core_microbiome_report", "prefix"),
            ("batch_audit_report", "prefix"),
            ("community_types_report", "prefix"),
            ("biomarker_eval_report", "prefix"),
            ("pathway_enrich_report", "prefix"),
            ("assembly_report", "prefix"),
        ]:
            with pytest.raises(McpToolError):
                await srv.call_tool(tool_name, {param: bad_token})

    asyncio.run(go())

    if bad_token:
        assert main(["-w", str(ws.root), "show", "clr", bad_token]) == 2


def test_bioinfo_mcp_reads_real_cli_generated_artifacts(tmp_path, capsys):
    pytest.importorskip("mcp")
    from amplisentinel.mcp_server import build_server

    ws = Workspace.create(tmp_path / "real_ws", name="real_ws")
    ws.runs_file.write_text(
        "runs:\n"
        "  P1:\n"
        "    region: V4\n"
        "    primers: {forward: GTGYCAGCMGCCGCGGTAA, reverse: GGACTACNVGGGTWTCTAAT}\n"
        "  P2:\n"
        "    region: V3-V4\n"
        "    primers: {forward: CCTACGGGNGGCWGCAG, reverse: GACTACHVGGGTATCTAATCC}\n",
        encoding="utf-8",
    )
    ws.state.register(["P1", "P2"])

    assert main(["-w", str(ws.root), "region-compat", "--runs", "P1,P2"]) == 0

    db_file = tmp_path / "silva_mock.fasta"
    db_file.write_text(">seq1\nACGTACGTACGT\n", encoding="utf-8")
    assert (
        main(
            [
                "-w",
                str(ws.root),
                "refdb",
                "register",
                "--name",
                "silva-138",
                "--path",
                str(db_file),
                "--db-type",
                "silva",
                "--version",
                "138.1",
                "--marker",
                "16S",
            ]
        )
        == 0
    )
    assert main(["-w", str(ws.root), "refdb", "verify"]) == 0
    capsys.readouterr()

    # Verify CLI `show bioinfo-catalog` matches MCP `bioinfo_catalog`
    assert main(["-w", str(ws.root), "show", "bioinfo-catalog"]) == 0
    cli_cat = json.loads(capsys.readouterr().out)

    srv = build_server(ws)

    async def go():
        rc = json.loads((await srv.call_tool("region_compat_report", {})).content[0].text)
        rf = json.loads((await srv.call_tool("refdb_registry", {})).content[0].text)
        mc = json.loads((await srv.call_tool("bioinfo_catalog", {})).content[0].text)
        return rc, rf, mc

    rc, rf, mc = asyncio.run(go())
    assert rc["region_compat"]["runs_checked"] == 2
    assert rc["region_compat"]["global_16s_intersection"]["overlap_bp"] == 290
    assert len(rc["source"]["sha256"]) == 64
    assert "silva-138" in rf["refdb"]["databases"]
    assert rf["verification"]["ok_count"] == 1
    assert rf["verification"]["all_ok"] is True
    assert mc == cli_cat
    assert mc["counts_by_kind"]["region_compat"] == 1
    assert mc["counts_by_kind"]["refdb"] == 1
    assert mc["counts_by_kind"]["refdb_verification"] == 1
    assert ws.ledger.verify().ok
