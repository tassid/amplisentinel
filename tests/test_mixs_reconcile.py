"""Tests for MIxS SRA/ENA submission drafts (`mixs-export`) and ENA metadata reconciler (`metadata-reconcile`)."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest

from amplisentinel import metadata_reconcile, mixs_export, report
from amplisentinel.cli import main
from amplisentinel.workspace import Workspace


def test_mixs_export_soil_drafts_checklist_and_fastq_matching(tmp_path):
    ws = Workspace.create(tmp_path / "ws_mixs", name="ws_mixs")
    meta_p = tmp_path / "meta_soil.tsv"
    meta_p.write_text(
        "sample-id\torganism\tcollection_date\tgeo_loc_name\tlat_lon\tenv_broad_scale\tenv_local_scale\tenv_medium\tdepth\telev\tph\n"
        "#q2:types\tcategorical\tcategorical\tcategorical\tcategorical\tcategorical\tcategorical\tcategorical\tnumeric\tnumeric\tnumeric\n"
        "S1\tsoil metagenome\t2026-05-10\tBrazil: Sao Paulo\t23.55 S 46.63 W\tENVO:00000446\tENVO:00002001\tENVO:00001998\t0.1 m\t760 m\t6.2\n"
        "S2\tsoil metagenome\t10/05/2026\tBrazil: Sao Paulo\t\tforest\tENVO:00002001\tENVO:00001998\t0.1 m\t760 m\tNA\n",
        encoding="utf-8",
    )
    fq_dir = tmp_path / "fastqs"
    fq_dir.mkdir()
    (fq_dir / "S1_R1.fastq.gz").write_bytes(b"r1")
    (fq_dir / "S1_R2.fastq.gz").write_bytes(b"r2")
    (fq_dir / "S2_R1.fastq.gz").write_bytes(b"r1")

    res = mixs_export.run_mixs_export(
        ws,
        metadata_path=meta_p,
        package="mimarks-soil",
        instrument="Illumina MiSeq",
        layout="paired",
        fastq_dir=fq_dir,
    )
    assert res["submitted"] is False
    assert res["samples_count"] == 2
    assert res["required_missing_cells_total"] == 1  # S2 lat_lon missing (never invented!)
    assert res["samples_missing_r1"] == 0
    assert res["samples_missing_r2"] == 1  # S2 R2 missing
    assert res["duplicate_fastq_filenames"] == []

    by_f = {c["field"]: c for c in res["checklist"]}
    assert by_f["collection_date"]["invalid_format_count"] == 1  # 10/05/2026
    assert by_f["env_broad_scale"]["invalid_format_count"] == 1  # "forest" lacks ENVO:
    assert by_f["lat_lon"]["missing_count"] == 1

    bs_text = Path(res["artifacts"]["biosample_tsv"]["path"]).read_text(encoding="utf-8")
    sra_text = Path(res["artifacts"]["sra_metadata_tsv"]["path"]).read_text(encoding="utf-8")
    assert "S1\tsoil metagenome\t2026-05-10" in bs_text
    assert "S1_R1.fastq.gz\tS1_R2.fastq.gz" in sra_text
    assert "Illumina MiSeq" in sra_text

    raw = (ws.metrics_dir / "mixs_export.json").read_text(encoding="utf-8")
    assert "\u2014" not in raw and "\u2013" not in raw
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw.lower())
    assert ws.ledger.entries()[-1]["event"] == "mixs_exported"
    assert ws.ledger.verify().ok

    # Refusals
    with pytest.raises(mixs_export.MixsExportRefused):
        mixs_export.run_mixs_export(ws, metadata_path=meta_p, package="bad-pkg")
    with pytest.raises(mixs_export.MixsExportRefused):
        mixs_export.run_mixs_export(ws, metadata_path=meta_p, layout="triple")


def test_metadata_reconcile_ena_cache_mismatches_and_mixed_markers(tmp_path):
    ws = Workspace.create(tmp_path / "ws_rec", name="ws_rec")
    ws.inventory_dir.mkdir(parents=True, exist_ok=True)
    (ws.inventory_dir / "ena_cache.json").write_text(
        json.dumps(
            {
                "SRR101": {
                    "run_accession": "SRR101",
                    "study_accession": "PRJNA1",
                    "library_layout": "PAIRED",
                    "instrument_model": "Illumina MiSeq",
                    "scientific_name": "soil metagenome",
                },
                "SRR102": {
                    "run_accession": "SRR102",
                    "study_accession": "PRJNA1",
                    "library_layout": "SINGLE",
                    "instrument_model": "Illumina NovaSeq 6000",
                    "scientific_name": "soil metagenome",
                },
                "SRR999": {
                    "run_accession": "SRR999",
                    "study_accession": "PRJNA2",
                    "library_layout": "PAIRED",
                    "instrument_model": "Illumina MiSeq",
                },
            }
        ),
        encoding="utf-8",
    )

    meta_p = tmp_path / "meta_rec.tsv"
    meta_p.write_text(
        "run_accession\tbioproject\tlayout\tinstrument\tmarker\n"
        "SRR101\tPRJNA1\tPAIRED\tIllumina MiSeq\t16S_V4\n"
        "SRR102\tPRJNA1\tPAIRED\tIllumina MiSeq\tITS1\n"   # layout + instrument mismatch + mixed marker in PRJNA1
        "SRR_LOCAL\tPRJNA3\tPAIRED\tIllumina MiSeq\t16S_V4\n",
        encoding="utf-8",
    )

    res = metadata_reconcile.run_metadata_reconcile(ws, metadata_path=meta_p)
    assert res["matched_accessions_count"] == 2
    assert res["only_in_metadata"] == ["SRR_LOCAL"]
    assert res["only_in_ena"] == ["SRR999"]
    assert res["discrepancies_by_field"]["library_layout"] == 1
    assert res["discrepancies_by_field"]["instrument_model"] == 1
    assert res["mixed_marker_studies"] == {"PRJNA1": ["16S_V4", "ITS1"]}
    assert res["discrepancies_count"] == 3
    assert (ws.metrics_dir / "metadata_reconcile.tsv").is_file()

    raw = (ws.metrics_dir / "metadata_reconcile.json").read_text(encoding="utf-8")
    assert "\u2014" not in raw and "\u2013" not in raw
    assert not re.search(r"\b(good|bad|bom|ruim|significant|significativo|recommend\w*)\b", raw.lower())
    assert ws.ledger.entries()[-1]["event"] == "metadata_reconciled"
    assert ws.ledger.verify().ok

    # Refusals
    ws_empty = Workspace.create(tmp_path / "ws_empty_rec", name="ws_empty_rec")
    with pytest.raises(metadata_reconcile.MetadataReconcileRefused):
        metadata_reconcile.run_metadata_reconcile(ws_empty, metadata_path=meta_p)


def test_cli_mcp_and_report_integration_for_mixs_and_reconcile(tmp_path, capsys):
    pytest.importorskip("mcp")
    from amplisentinel.mcp_server import build_server

    ws = Workspace.create(tmp_path / "ws_int3", name="ws_int3")
    ws.runs_file.write_text("runs:\n  P1: {}\n", encoding="utf-8")
    ws.state.register(["P1"])

    meta_p = tmp_path / "m.tsv"
    meta_p.write_text(
        "run_accession\torganism\tcollection_date\tlayout\n"
        "SRR1\tsoil metagenome\t2026-01-01\tPAIRED\n",
        encoding="utf-8",
    )
    ena_p = tmp_path / "ena.tsv"
    ena_p.write_text("run_accession\tlibrary_layout\nSRR1\tSINGLE\n", encoding="utf-8")

    assert main(["-w", str(ws.root), "mixs-export", "--metadata", str(meta_p), "--package", "mimarks-survey"]) == 0
    assert main(["-w", str(ws.root), "metadata-reconcile", "--metadata", str(meta_p), "--ena-table", str(ena_p)]) == 0
    capsys.readouterr()

    assert main(["-w", str(ws.root), "show", "mixs-export"]) == 0
    mx_cli = json.loads(capsys.readouterr().out)
    assert main(["-w", str(ws.root), "show", "metadata-reconcile"]) == 0
    mr_cli = json.loads(capsys.readouterr().out)

    srv = build_server(ws)

    async def go():
        mx_m = json.loads((await srv.call_tool("mixs_export_report", {})).content[0].text)
        mr_m = json.loads((await srv.call_tool("metadata_reconcile_report", {})).content[0].text)
        return mx_m, mr_m

    mx_m, mr_m = asyncio.run(go())
    assert mx_m["source"]["sha256"] == mx_cli["source"]["sha256"]
    assert mr_m["source"]["sha256"] == mr_cli["source"]["sha256"]

    html_text, meta = report.render_report_html(ws, generated_at="2026-12-19T23:54:00Z")
    assert "MIxS submission draft checklist (mimarks-survey)" in html_text
    assert "Metadata vs ENA inventory reconciliation" in html_text
    assert meta["bioinfo_count"] >= 2
    assert ws.ledger.verify().ok
