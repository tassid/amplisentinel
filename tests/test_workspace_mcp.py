import asyncio
import json

import pytest

from amplisentinel import queries as q
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace, WorkspaceError


def _make(tmp_path, name, runs):
    ws = Workspace.create(tmp_path / name, name)
    ws.runs_file.write_text("runs:\n" + "".join(f"  {r}: {{}}\n" for r in runs))
    ws.state.register(ws.configured_runs())
    return ws


def test_workspaces_are_separate(tmp_path):
    a = _make(tmp_path, "cervical", ["P1", "P14"])
    b = _make(tmp_path, "rice", ["R1"])
    a.state.move("P1", "FETCHING")
    assert q.status(a)["runs"] == {"P1": "FETCHING", "P14": "PENDING"}
    assert q.status(b)["runs"] == {"R1": "PENDING"}
    assert a.ledger.path != b.ledger.path
    with pytest.raises(q.QueryError):
        q.run_detail(b, "P1")


def test_open_requires_marker(tmp_path):
    with pytest.raises(WorkspaceError):
        Workspace.open(tmp_path)


def test_queries_cite_source(tmp_path):
    ws = _make(tmp_path, "cervical", ["P1"])
    out = q.run_metrics(ws, "P1")
    assert out["metrics"] is None
    assert out["source"]["exists"] is False
    (ws.metrics_dir).mkdir(parents=True)
    (ws.metrics_dir / "P1.json").write_text(json.dumps({"dada2_merged_pct": 81.2}))
    out = q.run_metrics(ws, "P1")
    assert out["metrics"]["dada2_merged_pct"] == 81.2
    assert len(out["source"]["sha256"]) == 64


def test_cli_with_workspace_flag(tmp_path, capsys):
    root = tmp_path / "coral"
    assert main(["new", str(root), "--name", "coral"]) == 0
    (root / "config" / "runs.yaml").write_text("runs:\n  C1: {}\n")
    assert main(["-w", str(root), "init"]) == 0
    assert main(["-w", str(root), "status"]) == 0
    assert "C1  PENDING" in capsys.readouterr().out
    assert main(["-w", str(root), "verify"]) == 0


def test_mcp_tools_are_read_only_and_scoped(tmp_path):
    pytest.importorskip("mcp")
    from amplisentinel.mcp_server import build_server

    ws = _make(tmp_path, "cervical", ["P1"])
    server = build_server(ws)

    async def go():
        tools = await server.list_tools()
        names = {t.name for t in tools}
        assert names == {
            "workspace", "status", "run_detail", "analysis_steps", "watch_status", "run_metrics",
            "inventory", "ledger_tail", "ledger_verify", "errors",
            "reconciliation", "fetch_manifest", "process_events",
            "between_metrics", "folds",
            "bioinfo_catalog", "permdisp_metrics", "primers_report",
            "qc_profile_report", "metadata_validation", "confounders_report",
            "taxonomy_check_report", "region_compat_report", "refdb_registry",
            "clr_report", "alpha_diversity", "alpha_lmm_report",
            "rarefaction_curve_report", "beta_diversity",
            "diff_abund_report", "diff_prevalence_report", "da_consensus_report", "indval_report",
            "cooccurrence_report", "cooccurrence_compare_report", "functional_report", "mags_report",
            "asv_search_report", "ml_audit_report",
            "meta_effect_report", "power_report",
            "phylo_report", "seq_qc_report",
            "mixs_export_report", "metadata_reconcile_report",
            "bio_export_report", "bundle_report", "doctor_report",
            "db_rda_report", "mantel_report", "longitudinal_report",
            "decontam_py_report", "collapse_taxa_report", "profile_table_report", "plasmids_report", "core_microbiome_report",
            "batch_audit_report", "community_types_report",
            "biomarker_eval_report", "pathway_enrich_report", "assembly_report",
            "sensitivity_report", "niche_audit_report",
            "env_gradient_report", "outlier_audit_report",
            "source_track_report", "temporal_dynamics_report",
            "aldex_report", "maaslin_report", "varpart_report",
            "procrustes_report", "richness_extrap_report", "figure_report",
            "submission_prep_report", "submission_verify_report",
            "biom_convert_report", "qza_export_report", "r_script_report",
        }
        forbidden_param_names = ("path", "file", "dir", "folder")
        for t in tools:
            assert t.annotations is not None and t.annotations.read_only_hint is True
            props = (t.input_schema or {}).get("properties") or {}
            for pname in props:
                assert not any(bad in pname.lower() for bad in forbidden_param_names)
        return await server.call_tool("status", {})

    result = asyncio.run(go())
    assert "P1" in json.dumps(result, default=str)
