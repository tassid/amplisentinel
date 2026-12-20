"""Tests for Local Browser Dashboard `/bioinfo` tab and CSRF-protected bioinformatics actions."""

from __future__ import annotations

import http.client
import threading
from urllib.parse import urlencode

import pytest

from amplisentinel import ui
from amplisentinel.workspace import Workspace


def _bio_ws(tmp_path):
    ws = Workspace.create(tmp_path / "ws", name="bio_ui", title="Bioinfo UI Workspace")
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
    (ws.root / "counts.tsv").write_text(
        "feature_id\tS1\tS2\tS3\tS4\n"
        "ASV1\t50\t40\t10\t12\n"
        "ASV2\t15\t20\t60\t55\n"
        "ASV3\t20\t25\t18\t22\n",
        encoding="utf-8",
    )
    (ws.root / "metadata.tsv").write_text(
        "sample-id\tdiagnosis\tstudy\n"
        "S1\tcase\tP1\n"
        "S2\tcase\tP1\n"
        "S3\tctrl\tP2\n"
        "S4\tctrl\tP2\n",
        encoding="utf-8",
    )
    (ws.root / "taxonomy.tsv").write_text(
        "Feature ID\tTaxon\nASV1\td__Bacteria; p__Firmicutes\n",
        encoding="utf-8",
    )
    (ws.root / "effects.tsv").write_text("feature\tstudy\teffect\tse\nA\tS1\t1.0\t0.2\n", encoding="utf-8")
    (ws.root / "tree.nwk").write_text("((ASV1:0.2,ASV2:0.3):0.5,ASV3:0.4);\n", encoding="utf-8")
    (ws.root / "asvs.fasta").write_text(">ASV1\nACGTACGT\n", encoding="utf-8")
    return ws


def test_bioinfo_build_args_allowlist_and_security_refusals(tmp_path):
    ws = _bio_ws(tmp_path)
    outside = tmp_path / "outside.tsv"
    outside.write_text("a\tb\n1\t2\n", encoding="utf-8")

    # Valid workspace bioinfo actions
    assert ui.build_args(ws, "region-compat", {}) == ["region-compat"]
    assert ui.build_args(ws, "refdb-verify", {}) == ["refdb", "verify"]
    assert ui.build_args(ws, "asv-search", {}) == ["asv-search"]
    assert ui.build_args(ws, "ml-audit", {}) == ["ml-audit"]

    # Valid run-level bioinfo actions
    assert ui.build_args(ws, "primers", {"run": "P1", "max_reads": "500"}) == [
        "primers", "P1", "--max-reads", "500",
    ]
    assert ui.build_args(ws, "qc-profile", {"run": "P1", "max_reads": "1000", "amplicon_length": "253"}) == [
        "qc-profile", "P1", "--max-reads", "1000", "--amplicon-length", "253",
    ]

    # Valid workspace-file bioinfo actions
    assert ui.build_args(ws, "validate-metadata", {"metadata": "metadata.tsv", "mixs_package": "mimarks-human"})[0:2] == [
        "validate-metadata", "--metadata",
    ]
    assert ui.build_args(ws, "confounders", {"metadata": "metadata.tsv", "target_col": "diagnosis", "batch_cols": "study"})[0] == "confounders"
    assert ui.build_args(ws, "taxonomy-check", {"taxonomy": "taxonomy.tsv", "target_scheme": "silva"})[0] == "taxonomy-check"
    assert ui.build_args(ws, "clr", {"table": "counts.tsv", "min_prevalence": "0.2", "zero_method": "multi_replace"})[0] == "clr"
    assert ui.build_args(ws, "alpha", {"table": "counts.tsv", "depth": "50", "iterations": "5", "seed": "42"})[0] == "alpha"
    assert ui.build_args(ws, "beta", {"table": "counts.tsv", "metric": "aitchison", "depth": "0", "seed": "42"})[0] == "beta"
    assert ui.build_args(ws, "meta-effect", {"effects_table": "effects.tsv", "min_studies": "2"})[0] == "meta-effect"
    assert "--prune-missing" in ui.build_args(ws, "phylo", {"table": "counts.tsv", "tree": "tree.nwk", "prune_missing": "yes"})
    assert ui.build_args(ws, "seq-qc", {"fasta": "asvs.fasta", "homopolymer_min": "6"})[0] == "seq-qc"
    assert ui.build_args(ws, "mixs-export", {"metadata": "metadata.tsv", "package": "mimarks-soil", "layout": "paired"})[0] == "mixs-export"
    assert ui.build_args(ws, "metadata-reconcile", {"metadata": "metadata.tsv"})[0] == "metadata-reconcile"
    assert ui.build_args(ws, "cooccurrence-compare", {"table": "counts.tsv", "metadata": "metadata.tsv", "group_col": "diagnosis"})[0] == "cooccurrence-compare"
    assert ui.build_args(ws, "decontam-py", {"table": "counts.tsv", "metadata": "metadata.tsv", "method": "prevalence", "neg_col": "diagnosis"})[0] == "decontam-py"
    assert ui.build_args(ws, "collapse-taxa", {"table": "counts.tsv", "taxonomy": "taxonomy.tsv", "rank": "genus"})[0] == "collapse-taxa"
    assert ui.build_args(ws, "core-microbiome", {"table": "counts.tsv", "core_prevalence": "0.8", "core_detection": "0.001"})[0] == "core-microbiome"
    assert ui.build_args(ws, "batch-audit", {"table": "counts.tsv", "metadata": "metadata.tsv", "batch_col": "study", "adjust": "clr_center"})[0] == "batch-audit"
    assert ui.build_args(ws, "community-types", {"table": "counts.tsv", "metric": "jsd", "method": "pam", "k_range": "2..3"})[0] == "community-types"
    assert ui.build_args(ws, "biomarker-eval", {"predictions": "effects.tsv", "y_true_col": "y_true", "y_prob_col": "y_prob"})[0] == "biomarker-eval"
    assert ui.build_args(ws, "pathway-enrich", {"stats": "effects.tsv", "mode": "both", "library": "kegg_nitrogen"})[0] == "pathway-enrich"
    assert ui.build_args(ws, "assembly", {"table": "counts.tsv", "tree": "tree.nwk", "null_reps": "19", "prune_missing": "yes"})[0] == "assembly"
    assert "--pairwise" in ui.build_args(
        ws,
        "permdisp",
        {
            "table": "counts.tsv",
            "metadata": "metadata.tsv",
            "group_col": "diagnosis",
            "metric": "braycurtis",
            "center": "median",
            "permutations": "49",
            "seed": "42",
            "pairwise": "yes",
        },
    )

    # Security refusals: traversal, absolute path, flag injection, bad enum, bad int, unknown run
    refusal_cases = [
        ("validate-metadata", {"metadata": "../outside.tsv", "mixs_package": "none"}),
        ("validate-metadata", {"metadata": str(outside), "mixs_package": "none"}),
        ("validate-metadata", {"metadata": "--help", "mixs_package": "none"}),
        ("validate-metadata", {"metadata": "missing.tsv", "mixs_package": "none"}),
        ("validate-metadata", {"metadata": "metadata.tsv", "mixs_package": "invalid-pkg"}),
        ("alpha", {"table": "counts.tsv", "depth": "-5"}),
        ("alpha", {"table": "counts.tsv", "depth": "abc"}),
        ("beta", {"table": "counts.tsv", "metric": "unifrac_evil"}),
        ("clr", {"table": "counts.tsv", "min_prevalence": "1.5"}),
        ("clr", {"table": "counts.tsv", "zero_method": "bogus"}),
        ("taxonomy-check", {"taxonomy": "taxonomy.tsv", "target_scheme": "evil"}),
        ("confounders", {"metadata": "metadata.tsv", "target_col": "diag;rm", "batch_cols": "study"}),
        ("permdisp", {"table": "counts.tsv", "metadata": "metadata.tsv", "center": "bad"}),
        ("primers", {"run": "UNKNOWN"}),
        ("qc-profile", {"run": "P1", "amplicon_length": "10"}),
    ]
    for action, form in refusal_cases:
        with pytest.raises(ui.UiRefused):
            ui.build_args(ws, action, form)


@pytest.fixture
def bio_server(tmp_path):
    ws = _bio_ws(tmp_path)
    srv = ui.UiServer(ws, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _req(srv, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=15)
    h = {"Host": f"127.0.0.1:{srv.port}"}
    if body is not None:
        h["Content-Type"] = "application/x-www-form-urlencoded"
    h.update(headers or {})
    conn.request(method, path, body=body, headers=h)
    resp = conn.getresponse()
    data = resp.read().decode("utf-8")
    conn.close()
    return resp.status, resp.getheader("Location"), data


def test_bioinfo_dashboard_end_to_end_csrf_and_charts(bio_server):
    # Initial GET /bioinfo renders cleanly with navigation link and forms
    status, _, body = _req(bio_server, "GET", "/bioinfo")
    assert status == 200
    assert "Bioinformática" in body
    assert 'action="/action/region-compat"' in body
    assert 'action="/action/alpha"' in body
    assert 'action="/action/doctor-record"' in body
    assert 'action="/action/bundle"' in body
    assert 'action="/action/bio-export"' in body
    assert 'action="/action/db-rda"' in body
    assert 'action="/action/mantel"' in body
    assert 'action="/action/longitudinal"' in body
    assert 'action="/action/decontam-py"' in body
    assert 'action="/action/collapse-taxa"' in body
    assert 'action="/action/core-microbiome"' in body
    assert 'action="/action/batch-audit"' in body
    assert 'action="/action/community-types"' in body
    assert 'action="/action/biomarker-eval"' in body
    assert 'action="/action/pathway-enrich"' in body
    assert 'action="/action/assembly"' in body
    assert "<script" not in body.lower()
    assert "\u2014" not in body and "\u2013" not in body

    # Reject missing/wrong CSRF token and path escape
    assert _req(bio_server, "POST", "/action/region-compat", urlencode({"token": "wrong"}))[0] == 403
    assert _req(
        bio_server,
        "POST",
        "/action/alpha",
        urlencode({"token": bio_server.token, "table": "../secret.tsv", "depth": "0"}),
        headers={"Origin": f"http://127.0.0.1:{bio_server.port}"},
    )[0] == 409

    # Execute region-compat via POST + JobManager
    status, loc, _ = _req(
        bio_server,
        "POST",
        "/action/region-compat",
        urlencode({"token": bio_server.token}),
        headers={"Origin": f"http://127.0.0.1:{bio_server.port}"},
    )
    assert status == 303 and loc.startswith("/job/")
    bio_server.jobs.wait_all()
    job1 = bio_server.jobs.get(loc[len("/job/"):])
    assert job1.exit_code == 0

    # Execute alpha diversity via POST + JobManager
    status, loc2, _ = _req(
        bio_server,
        "POST",
        "/action/alpha",
        urlencode({"token": bio_server.token, "table": "counts.tsv", "depth": "50", "iterations": "5", "seed": "42"}),
        headers={"Origin": f"http://127.0.0.1:{bio_server.port}"},
    )
    assert status == 303 and loc2.startswith("/job/")
    bio_server.jobs.wait_all()
    job2 = bio_server.jobs.get(loc2[len("/job/"):])
    assert job2.exit_code == 0

    # GET /bioinfo now lists both artifacts and renders inline SVG charts
    status, _, body = _req(bio_server, "GET", "/bioinfo")
    assert status == 200
    assert "/bioinfo/artifact/region_compat" in body
    assert "/bioinfo/artifact/alpha" in body
    assert "Alpha diversity medians" in body
    assert "<svg " in body

    # Artifact viewer renders exact JSON + sha256, and refuses traversal / unknown stems
    status, _, art_body = _req(bio_server, "GET", "/bioinfo/artifact/alpha")
    assert status == 200 and "&quot;seed&quot;: 42" in art_body and "sha256=" in art_body
    assert _req(bio_server, "GET", "/bioinfo/artifact/nonexistent")[0] == 404
    assert _req(bio_server, "GET", "/bioinfo/artifact/..%2Fstate")[0] == 404

    assert bio_server.ws.ledger.verify().ok
