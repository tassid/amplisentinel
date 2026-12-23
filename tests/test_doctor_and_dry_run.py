"""Tests for `amplisentinel doctor`, `measure --dry-run`, and opt-in bioinformatics rules."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from amplisentinel import doctor, measure, report, rules
from amplisentinel.cli import main
from amplisentinel.runs import ConfigError
from amplisentinel.workspace import Workspace

OPINION_WORDS = ("recommend", "should", "good", "bad", "suspicious", "sugiro", "recomendo", "suspeito")


def _setup_measured_workspace(tmp_path: Path) -> Workspace:
    ws = Workspace.create(tmp_path / "ws_doc", name="ws_doc")
    ws.runs_file.write_text("runs:\n  P1: {}\n", encoding="utf-8")
    ws.state.register(["P1"])
    ws.state.move("P1", "FETCHING")
    ws.state.move("P1", "MD5_OK")
    ws.state.move("P1", "PROCESSING")

    dada2_dir = ws.root / "runs" / "P1" / "results" / "dada2"
    dada2_dir.mkdir(parents=True, exist_ok=True)
    (dada2_dir / "DADA2_stats.tsv").write_text(
        "sample\tDADA2_input\tfiltered\tdenoisedF\tdenoisedR\tmerged\tnonchim\n"
        "S1\t1000\t850\t840\t835\t800\t760\n"
        "S2\t1000\t850\t840\t835\t800\t760\n",
        encoding="utf-8",
    )
    return ws


def test_doctor_read_only_vs_record_and_injected_checks(tmp_path, capsys):
    ws = _setup_measured_workspace(tmp_path)
    ledger_before = hashlib.sha256(ws.ledger.path.read_bytes()).hexdigest()
    state_before = hashlib.sha256(ws.state.path.read_bytes()).hexdigest()

    fake_bins = {"java": "/usr/bin/java", "git": "/usr/bin/git", "nextflow": "/opt/bin/nextflow"}
    res = doctor.run_doctor(
        ws,
        ports=[8765, 8701],
        record=False,
        which_fn=lambda name: fake_bins.get(name),
        runner=lambda cmd: (0, f"{Path(cmd[0]).name} 1.2.3"),
        port_probe=lambda port: port == 8765,
    )
    assert res["recorded"] is False
    assert res["external_tools_found"] == 3
    assert res["python_packages_installed"] >= 5
    port_map = {p["port"]: p for p in res["ports"]}
    assert port_map[8765]["in_use"] is True
    assert port_map[8701]["available"] is True
    assert res["workspace_check"]["ledger_ok"] is True
    assert res["workspace_check"]["rules_yaml_valid"] is True
    assert res["workspace_check"]["runs_yaml_valid"] is True

    # Read-only default did not touch ledger or state or create doctor.json
    assert hashlib.sha256(ws.ledger.path.read_bytes()).hexdigest() == ledger_before
    assert hashlib.sha256(ws.state.path.read_bytes()).hexdigest() == state_before
    assert not (ws.metrics_dir / "doctor.json").exists()

    # CLI --record persists doctor.json + ledger event
    rc = main(["--workspace", str(ws.root), "doctor", "--record", "--ports", "8765"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "doctor (AmpliSentinel" in out
    assert (ws.metrics_dir / "doctor.json").is_file()
    for word in OPINION_WORDS:
        assert not re.search(rf"\b{word}\b", out.lower())

    assert main(["--workspace", str(ws.root), "show", "doctor"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["doctor"]["recorded"] is True
    assert ws.ledger.verify().ok is True

    # Invalid rules.yaml causes doctor CLI to exit 1 with literal error
    ws.rules_file.write_text("bogus_group:\n  x: 1\n", encoding="utf-8")
    rc_bad = main(["--workspace", str(ws.root), "doctor", "--json"])
    assert rc_bad == 1
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["workspace_check"]["rules_yaml_valid"] is False
    assert "bogus_group" in bad_out["workspace_check"]["rules_yaml_error"]


def test_measure_dry_run_raw_and_recorded_zero_mutation(tmp_path, capsys):
    ws = _setup_measured_workspace(tmp_path)

    # 1. Dry-run on PROCESSING (raw_results mode) with strict draft rules -> zero mutation
    strict_rules = tmp_path / "strict_rules.yaml"
    strict_rules.write_text("dada2:\n  nonchim_pct_min: 90\n", encoding="utf-8")

    ledger_sha_1 = hashlib.sha256(ws.ledger.path.read_bytes()).hexdigest()
    state_sha_1 = hashlib.sha256(ws.state.path.read_bytes()).hexdigest()

    sim_raw = measure.dry_run_measure(ws, "P1", rules_path=strict_rules)
    assert sim_raw["dry_run"] is True
    assert sim_raw["source_mode"] == "raw_results"
    assert sim_raw["current_state"] == "PROCESSING"
    assert sim_raw["simulated_state"] == "BLOCKED"
    assert sim_raw["violations_count"] == 1
    assert sim_raw["violations"][0]["metric"] == "dada2.nonchim_pct"
    assert hashlib.sha256(ws.ledger.path.read_bytes()).hexdigest() == ledger_sha_1
    assert hashlib.sha256(ws.state.path.read_bytes()).hexdigest() == state_sha_1
    assert not (ws.metrics_dir / "P1.json").exists()

    # 2. Actually measure P1 with empty rules -> MEASURED
    real = measure.measure_run(ws, "P1")
    assert real["state"] == "MEASURED"

    ledger_sha_2 = hashlib.sha256(ws.ledger.path.read_bytes()).hexdigest()
    state_sha_2 = hashlib.sha256(ws.state.path.read_bytes()).hexdigest()
    metrics_sha_2 = hashlib.sha256((ws.metrics_dir / "P1.json").read_bytes()).hexdigest()

    # 3. CLI dry-run against strict_rules on MEASURED run -> exit 1 (simulated BLOCKED), zero mutation!
    rc = main(
        [
            "--workspace",
            str(ws.root),
            "measure",
            "P1",
            "--dry-run",
            "--rules",
            str(strict_rules),
        ]
    )
    assert rc == 1
    out = capsys.readouterr().out
    assert "dry-run, recorded_metrics" in out
    assert "atual=MEASURED -> simulado=BLOCKED" in out
    assert hashlib.sha256(ws.ledger.path.read_bytes()).hexdigest() == ledger_sha_2
    assert hashlib.sha256(ws.state.path.read_bytes()).hexdigest() == state_sha_2
    assert hashlib.sha256((ws.metrics_dir / "P1.json").read_bytes()).hexdigest() == metrics_sha_2

    # 4. Dry-run with lenient draft rules -> exit 0 (simulated MEASURED)
    lenient_rules = tmp_path / "lenient_rules.yaml"
    lenient_rules.write_text("dada2:\n  nonchim_pct_min: 50\n", encoding="utf-8")
    rc_ok = main(
        [
            "--workspace",
            str(ws.root),
            "measure",
            "P1",
            "--dry-run",
            "--rules",
            str(lenient_rules),
            "--json",
        ]
    )
    assert rc_ok == 0
    sim_ok = json.loads(capsys.readouterr().out)
    assert sim_ok["simulated_state"] == "MEASURED"
    assert sim_ok["violations_count"] == 0
    assert any(c["metric"] == "dada2.nonchim_pct" and c["simulated_result"] == "within" for c in sim_ok["changes_vs_recorded"])
    assert hashlib.sha256(ws.ledger.path.read_bytes()).hexdigest() == ledger_sha_2
    assert ws.ledger.verify().ok is True


def test_extended_opt_in_bioinfo_rules_and_report_rendering(tmp_path, capsys):
    ws = _setup_measured_workspace(tmp_path)
    ws.metrics_dir.mkdir(parents=True, exist_ok=True)

    # Populate bioinfo JSONs
    (ws.metrics_dir / "permdisp.json").write_text(
        json.dumps({"p_value": 0.02, "F_statistic": 5.4}), encoding="utf-8"
    )
    (ws.metrics_dir / "alpha.json").write_text(
        json.dumps(
            {
                "samples_dropped": 2,
                "metrics_summary": {
                    "observed": {"median": 45.0},
                    "shannon": {"median": 2.4},
                    "simpson": {"median": 0.85},
                },
            }
        ),
        encoding="utf-8",
    )
    (ws.metrics_dir / "mags.json").write_text(
        json.dumps(
            {
                "counts_by_tier": {"high_quality": 3, "medium_quality": 4, "low_quality": 1},
                "completeness_median": 88.5,
                "contamination_median": 2.1,
            }
        ),
        encoding="utf-8",
    )
    (ws.metrics_dir / "functional_picrust2.json").write_text(
        json.dumps({"weighted_nsti": {"median": 0.25, "samples_above_max_nsti": 3}}),
        encoding="utf-8",
    )
    (ws.metrics_dir / "ml_audit.json").write_text(
        json.dumps(
            {
                "sample_leakage_folds": 1,
                "study_leakage_folds": 0,
                "single_class_test_folds": 0,
                "class_balance": {"min_class_count": 12},
            }
        ),
        encoding="utf-8",
    )

    # Empty rules.yaml -> no_rule only, 0 violations
    res_empty = measure.evaluate_bioinfo_rules(ws)
    assert res_empty["metrics_evaluated"] >= 10
    assert res_empty["violations_count"] == 0
    assert all(v["result"] == "no_rule" for v in res_empty["values"].values())

    # Opt-in draft rules triggering specific violations
    bio_rules = tmp_path / "bio_rules.yaml"
    bio_rules.write_text(
        "permdisp:\n"
        "  p_value_min: 0.05\n"
        "alpha:\n"
        "  shannon_median_min: 2.0\n"
        "  samples_dropped_max: 1\n"
        "mags:\n"
        "  high_quality_min: 2\n"
        "  contamination_median_max: 5.0\n"
        "functional:\n"
        "  weighted_nsti_median_max: 0.15\n"
        "ml_audit:\n"
        "  sample_leakage_folds_max: 0\n"
        "  min_class_count_min: 10\n",
        encoding="utf-8",
    )

    rc = main(
        [
            "--workspace",
            str(ws.root),
            "measure",
            "--bioinfo-dry-run",
            "--rules",
            str(bio_rules),
            "--json",
        ]
    )
    assert rc == 1
    ev = json.loads(capsys.readouterr().out)
    violated_keys = {v["metric"] for v in ev["violations"]}
    assert violated_keys == {
        "permdisp.p_value",
        "alpha.samples_dropped",
        "functional.weighted_nsti_median",
        "ml_audit.sample_leakage_folds",
    }
    assert ev["values"]["alpha.shannon_median"]["result"] == "within"
    assert ev["values"]["mags.high_quality"]["result"] == "within"
    assert ev["values"]["ml_audit.min_class_count"]["result"] == "within"

    # Unknown key in new opt-in group refused
    with pytest.raises(ConfigError, match="chave desconhecida"):
        rules.parse_rules({"ml_audit": {"unknown_key": 1}})

    # Also check HTML report renders doctor + bio_export + bundle cleanly
    doctor.run_doctor(ws, record=True, which_fn=lambda _: None, port_probe=lambda _: False)
    (ws.metrics_dir / "bio_export.json").write_text(
        json.dumps(
            {
                "prefix": "bio_export",
                "formats": ["biom"],
                "source_qza_uuid": "1111-2222",
                "ledger_verified": True,
                "alignment": {"samples_exported": 4, "features_exported": 10},
                "artifacts": {"biom_json": {"path": "/tmp/table.biom.json", "sha256": "a" * 64}},
            }
        ),
        encoding="utf-8",
    )
    (ws.metrics_dir / "bundle.json").write_text(
        json.dumps(
            {
                "format": "ro-crate-1.1",
                "bundle": {"path": "/tmp/ws-rocrate.zip", "sha256": "b" * 64, "bytes": 1234},
                "files_packaged_count": 7,
                "excluded_raw_files_count": 2,
                "citations_keys": ["amplisentinel"],
            }
        ),
        encoding="utf-8",
    )
    html_text, _ = report.render_report_html(ws)
    assert "Preflight environment" in html_text
    assert "Interoperability export" in html_text
    assert "Reproducible RO-Crate bundle" in html_text


def test_phase2_opt_in_rules_decontam_batch_biomarker(tmp_path) -> None:
    ws = _setup_measured_workspace(tmp_path)
    ws.metrics_dir.mkdir(parents=True, exist_ok=True)
    (ws.metrics_dir / "decontam_py.json").write_text(
        json.dumps(
            {
                "flagged_pct": 12.5,
                "biological_reads_removed_pct_median": 4.2,
                "zero_total_controls": ["NTC_0"],
            }
        ),
        encoding="utf-8",
    )
    (ws.metrics_dir / "batch_audit.json").write_text(
        json.dumps(
            {
                "before": {
                    "permanova_batch": {"R2": 0.35},
                    "silhouette_batch": 0.42,
                    "kbet_local_mixing": {"rejection_rate": 0.8},
                }
            }
        ),
        encoding="utf-8",
    )
    (ws.metrics_dir / "biomarker_eval.json").write_text(
        json.dumps(
            {
                "discrimination": {"roc_auc": 0.72, "pr_auc": 0.68},
                "calibration": {"brier_score": 0.19, "ece": 0.11},
            }
        ),
        encoding="utf-8",
    )
    rpath = tmp_path / "phase2_rules.yaml"
    rpath.write_text(
        "decontam_py:\n  flagged_pct_max: 10.0\n  zero_total_controls_max: 0\n"
        "batch_audit:\n  r2_batch_max: 0.2\n  kbet_rejection_max: 0.5\n"
        "biomarker_eval:\n  roc_auc_min: 0.8\n  ece_max: 0.08\n",
        encoding="utf-8",
    )
    ev = measure.evaluate_bioinfo_rules(ws, rules_path=rpath)
    violated = {v["metric"] for v in ev["violations"]}
    assert violated == {
        "decontam_py.flagged_pct",
        "decontam_py.zero_total_controls",
        "batch_audit.r2_batch",
        "batch_audit.kbet_rejection",
        "biomarker_eval.roc_auc",
        "biomarker_eval.ece",
    }


def test_all_cli_subcommands_help_succeeds(capsys) -> None:
    """Verify --help renders cleanly for root CLI and all new Phase 2 commands (catches unescaped % in argparse)."""
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    capsys.readouterr()

    for subcmd in (
        "seq-qc",
        "decontam-py",
        "collapse-taxa",
        "core-microbiome",
        "batch-audit",
        "community-types",
        "biomarker-eval",
        "pathway-enrich",
        "assembly",
    ):
        with pytest.raises(SystemExit) as s_exc:
            main([subcmd, "--help"])
        assert s_exc.value.code == 0
        out = capsys.readouterr().out
        assert "usage:" in out.lower()


def test_doctor_asks_each_tool_for_one_version_line_in_the_declared_order() -> None:
    from amplisentinel import doctor

    asked: list[tuple[str, ...]] = []

    def runner(cmd):
        asked.append(tuple(cmd))
        return 0, f"{cmd[0]} 1.0"

    rows = doctor._check_external_tools(which_fn=lambda name: name, runner=runner)
    assert [r["tool"] for r in rows] == [name for name, _ in doctor.EXTERNAL_TOOLS]
    # `nextflow -version` prints a banner first; `nextflow -v` prints the version.
    assert ("nextflow", "-v") in asked
