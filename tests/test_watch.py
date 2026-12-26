"""`amplisentinel watch`: declared folders, list of files, and what is done without a command."""

import asyncio
import csv
import gzip
import json
import os
import plistlib
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest

from amplisentinel import fetch, run, steps, ui, watch, watch_files
from amplisentinel.cli import main
from amplisentinel.locks import run_lock_path, try_lock
from amplisentinel.qiime2 import read_qiime2_file
from amplisentinel.runs import ConfigError
from amplisentinel.workspace import Workspace
from tests._opinion import assert_no_opinion
from tests.test_any_sequencing import RNASEQ, _with_results, own_ws
from tests.test_run import FakeRunTools
from tests.test_ui import _req

OPINION = ("recomend", "melhor", "pior", "suspeito", "adequado", "ruim", "bom", "good", "bad", "recommend", "should")


def simple_ws(tmp_path: Path, runs: str = "runs:\n  P1: {}\n  P2: {}\n") -> tuple[Workspace, Path]:
    ws = Workspace.create(tmp_path / "ws", name="t")
    ws.runs_file.write_text(runs, encoding="utf-8")
    ws.state.register(ws.configured_runs())
    seq = tmp_path / "seq"
    seq.mkdir()
    return ws, seq


def look(ws: Workspace, **kw) -> dict:
    return watch.look_once(ws, settle=0, **kw)


def tree(folder: Path) -> dict:
    return {str(p): (p.read_bytes(), p.lstat().st_mtime_ns, p.lstat().st_mode)
            for p in sorted(folder.rglob("*")) if p.is_file()}


def events(ws: Workspace, name: str) -> list[dict]:
    return [e["data"] for e in ws.ledger.entries() if e["event"] == name]


def listed(ws: Workspace) -> dict[str, dict]:
    return {Path(f["path"]).name: f for f in watch_files.load_inventory(ws)}


def action(plugin: str, name: str, params: str = "") -> str:
    return (
        "execution:\n    uuid: x\n    runtime:\n        end: 2024-05-02T10:00:00.5-07:00\n"
        f"action:\n    type: method\n    plugin: !ref 'environment:plugins:{plugin}'\n    action: {name}\n"
        f"    parameters:\n{params or '    -   sampling_depth: 1000'}\n"
        "    citations:\n    - !cite 'framework|qiime2:2024.5.0|0'\n"
        f"environment:\n    plugins:\n        {plugin}:\n            version: 2024.5.0\n"
    )


IMPORT = "action:\n    type: import\n    format: X\n"


def qza(path: Path, uuid: str, kind: str, own: str, before: dict[str, tuple[str, str]] | None = None) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{uuid}/metadata.yaml", f"uuid: {uuid}\ntype: {kind}\nformat: null\n")
        zf.writestr(f"{uuid}/provenance/action/action.yaml", own)
        for other, (other_kind, text) in (before or {}).items():
            base = f"{uuid}/provenance/artifacts/{other}"
            zf.writestr(f"{base}/metadata.yaml", f"uuid: {other}\ntype: {other_kind}\n")
            zf.writestr(f"{base}/action/action.yaml", text)
        zf.writestr(f"{uuid}/data/feature-table.biom", b"not read")
    return path


# Declaration ------------------------------------------------------------------


def test_folders_that_cannot_be_watched(tmp_path, monkeypatch):
    ws, seq = simple_ws(tmp_path)
    home = tmp_path / "home"
    (home / "Documents").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    (ws.root / "runs" / "P1").mkdir(parents=True)
    for folder in (home, tmp_path, Path(tmp_path.anchor)):
        with pytest.raises(ConfigError, match="pasta pessoal inteira"):
            watch_files.add_folder(ws, str(folder))
    for folder in (ws.home, ws.root / "runs", ws.root / "runs" / "P1"):
        with pytest.raises(ConfigError, match="próprio AmpliSentinel"):
            watch_files.add_folder(ws, str(folder))
    for folder in ("", "  ", str(seq / "nope")):
        with pytest.raises(ConfigError, match="não encontrada"):
            watch_files.add_folder(ws, folder)
    with pytest.raises(ConfigError, match="P9"):
        watch_files.add_folder(ws, str(seq), "P9")
    assert not watch_files.config_path(ws).exists()
    assert events(ws, "watch_config") == []
    assert watch_files.add_folder(ws, "~/Documents").folders[0].path == (home / "Documents").resolve()


@pytest.mark.parametrize(("text", "message"), [
    ("folders: x\n", "lista 'folders'"),
    ("- a\n", "lista 'folders'"),
    ("folders: [\n", "config.yaml"),
    ("pastas: []\n", "chave desconhecida"),
    ("folders:\n- {folder: ''}\n", "cada item"),
    ("folders:\n- {folder: runs/P1}\n", "AmpliSentinel escreve"),
    ("folders:\n- {folder: /, }\n", "pasta pessoal"),
    ("folders:\n- {folder: /x, runs: P1}\n", "cada item"),
    ("folders:\n- {folder: /x, run: 3}\n", "precisa ser texto"),
    ("interval_seconds: 1\n", "intervalo"),
    ("interval_seconds: true\n", "intervalo"),
    ("auto: [publish]\n", "'auto'"),
    ("auto: fetch\n", "'auto'"),
])
def test_written_configuration_is_checked(tmp_path, text, message):
    ws, _ = simple_ws(tmp_path)
    watch_files.watch_dir(ws).mkdir(parents=True)
    watch_files.config_path(ws).write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        watch_files.load_config(ws)


def test_a_folder_inside_the_project_is_still_watched_after_the_project_is_renamed(tmp_path):
    ws, seq = simple_ws(tmp_path)
    inside = ws.root / "reads"
    inside.mkdir()
    (inside / "a_1.fastq.gz").write_bytes(b"x")
    watch_files.add_folder(ws, str(inside))
    watch_files.add_folder(ws, str(seq))
    moved = Workspace(ws.root.rename(tmp_path / "other name"))
    cfg = watch_files.load_config(moved)
    assert [f.path for f in cfg.folders] == [moved.root / "reads", seq.resolve()]
    assert str(moved.root / "reads" / "a_1.fastq.gz") in watch_files.scan(moved, cfg).files
    assert watch_files.remove_folder(moved, str(moved.root / "reads")).folders[0].path == seq.resolve()


def test_add_twice_changes_the_run_and_remove_keeps_the_files(tmp_path):
    ws, seq = simple_ws(tmp_path)
    (seq / "a_1.fastq.gz").write_bytes(b"x")
    before = tree(seq)
    watch_files.add_folder(ws, str(seq))
    cfg = watch_files.add_folder(ws, str(seq), "P1")
    assert [(f.path, f.run) for f in cfg.folders] == [(seq.resolve(), "P1")]
    look(ws)
    assert listed(ws)["a_1.fastq.gz"]["run"] == "P1"
    watch_files.remove_folder(ws, str(seq))
    look(ws)
    assert listed(ws) == {}
    assert tree(seq) == before
    with pytest.raises(ConfigError, match="não está na lista"):
        watch_files.remove_folder(ws, str(seq))
    assert [e["folders"] for e in events(ws, "watch_config")] == [1, 1, 0]
    assert ws.ledger.verify().ok


# List of files -----------------------------------------------------------------


def test_new_files_are_listed_after_they_stop_changing_and_a_quiet_folder_writes_nothing(tmp_path):
    ws, seq = simple_ws(tmp_path)
    watch_files.add_folder(ws, str(seq))
    f = seq / "s1_S1_L001_R1_001.fastq.gz"
    f.write_bytes(b"one")
    first = watch.one_pass(ws)
    assert first["changes"]["added"] == 0 and str(f.resolve()) in first["settling"]
    f.write_bytes(b"one two")  # still being copied
    assert watch.one_pass(ws)["changes"]["added"] == 0
    assert events(ws, "watch_files") == []
    assert watch.one_pass(ws)["changes"]["added"] == 1
    entries = len(ws.ledger.entries())
    for _ in range(3):
        assert not any(watch.one_pass(ws)["changes"].values())
    assert len(ws.ledger.entries()) == entries
    f.write_bytes(b"changed content")
    look(ws)
    assert events(ws, "watch_files")[-1]["changed"] == 1
    f.unlink()
    look(ws)
    last = events(ws, "watch_files")[-1]
    assert (last["no_longer_listed"], last["files"]) == (1, 0)
    changes = json.loads(Path(last["changes"]["path"]).read_text(encoding="utf-8"))
    assert changes["no_longer_listed"] == [str(f.resolve())]


@pytest.mark.parametrize(("name", "expected"), [
    ("s1_S12_L001_R1_001.fastq.gz", ("s1", "R1")),
    ("s1_S12_L001_I2_001.fastq.gz", ("s1", "I2")),
    ("SRR123_2.fastq.gz", ("SRR123", "R2")),
    ("a.b_R1.fq", ("a.b", "R1")),
    ("plain.fastq", ("plain", None)),
    ("dia_10.fastq", ("dia_10", None)),
])
def test_sample_and_mate_from_the_name(name, expected):
    assert watch_files.name_parts(name) == expected


def test_runs_are_found_by_sheet_accession_folder_and_name(tmp_path):
    ws, seq = simple_ws(
        tmp_path, 'runs:\n  P1: {accessions: data/acc.txt}\n  P2: {}\n  S1: {samplesheet: "../sheet.csv"}\n  S2: {samplesheet: "../sheet.csv"}\n')
    (ws.root / "data").mkdir(exist_ok=True)
    (ws.root / "data" / "acc.txt").write_text("SRR001\n", encoding="utf-8")
    (seq / "P2" / "deep").mkdir(parents=True)
    (seq / "mine").mkdir()
    for name in ("SRR001_1.fastq.gz", "SRR002_1.fastq.gz", "x.fastq.gz", "P2/deep/y.fastq.gz", "mine/table.tsv",
                 "notes.docx", ".hidden.fastq.gz"):
        (seq / name).write_bytes(b"x")
    (tmp_path / "sheet.csv").write_text("sample,fastq_1\nreal,seq/x.fastq.gz\n", encoding="utf-8")
    watch_files.add_folder(ws, str(seq))
    watch_files.add_folder(ws, str(seq / "mine"), "P1")
    status = look(ws, act=False)
    files = listed(ws)
    assert {n: (f["run"], f["run_from"]) for n, f in files.items()} == {
        "SRR001_1.fastq.gz": ("P1", "accessions"),
        "SRR002_1.fastq.gz": (None, None),
        "x.fastq.gz": ("S1", "samplesheet"),
        "y.fastq.gz": ("P2", "folder name"),
        "table.tsv": ("P1", "watch"),
    }
    assert (files["x.fastq.gz"]["sample"], files["x.fastq.gz"]["other_runs"]) == ("real", ["S2"])
    by_run = watch.watch_report(ws)["runs"]
    assert (by_run["S1"]["files"], by_run["S2"]["files"]) == (1, 1)
    assert status["files_of_other_types"] == 1
    rows = list(csv.DictReader(watch_files.table_path(ws).open(encoding="utf-8"), delimiter="\t"))
    assert [r["run"] for r in rows] == ["P1", "P1", "P2", "S1", ""]


@pytest.mark.skipif(os.name == "nt", reason="links need a privilege on Windows")
def test_reports_of_species_profiles_are_a_kind_of_their_own(tmp_path):
    ws, seq = simple_ws(tmp_path)
    for name in ("S1_db1.kraken2.report.txt", "S1.kreport", "S1_db1.metaphlan_profile.txt", "notes.txt", "t.tsv"):
        (seq / name).write_text("x\n", encoding="utf-8")
    watch_files.add_folder(ws, str(seq))
    look(ws)
    look(ws)
    assert {n: f["kind"] for n, f in listed(ws).items()} == {
        "S1_db1.kraken2.report.txt": "profile", "S1.kreport": "profile", "S1_db1.metaphlan_profile.txt": "profile",
        "t.tsv": "table"}
    assert set(watch.KIND_NAMES) == {kind for kind, _ in watch_files.KINDS}


def test_links_to_folders_are_not_followed(tmp_path):
    ws, seq = simple_ws(tmp_path)
    outside = tmp_path / "private"
    outside.mkdir()
    (outside / "p.fastq.gz").write_bytes(b"x")
    (seq / "link").symlink_to(outside)
    (seq / "loop").symlink_to(seq)
    watch_files.add_folder(ws, str(seq))
    look(ws)
    assert listed(ws) == {}


def test_missing_disk_keeps_the_list(tmp_path):
    ws, seq = simple_ws(tmp_path)
    (seq / "a.fastq.gz").write_bytes(b"x")
    watch_files.add_folder(ws, str(seq))
    look(ws)
    seq.rename(tmp_path / "away")
    status = look(ws)
    assert status["problems"] == [{"folder": str(seq.resolve()), "reason": "pasta não encontrada"}]
    assert list(listed(ws)) == ["a.fastq.gz"]
    assert len(events(ws, "watch_files")) == 1
    (tmp_path / "away").rename(seq)
    assert look(ws)["problems"] == []


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0), reason="needs file permissions")
def test_folder_without_permission_is_a_problem_and_keeps_its_files(tmp_path):
    ws, seq = simple_ws(tmp_path)
    closed = seq / "closed"
    closed.mkdir()
    (closed / "a.fastq.gz").write_bytes(b"x")
    (seq / "b.fastq.gz").write_bytes(b"x")
    watch_files.add_folder(ws, str(seq))
    look(ws)
    closed.chmod(0)
    try:
        status = look(ws)
    finally:
        closed.chmod(0o755)
    assert status["problems"][0]["folder"] == str(closed.resolve())
    assert "PermissionError" in status["problems"][0]["reason"]
    assert set(listed(ws)) == {"a.fastq.gz", "b.fastq.gz"}


def test_limit_of_files_does_not_drop_what_was_listed(tmp_path, monkeypatch):
    ws, seq = simple_ws(tmp_path)
    for i in range(4):
        (seq / f"s{i}.fastq").write_bytes(b"x")
    watch_files.add_folder(ws, str(seq))
    look(ws)
    monkeypatch.setattr(watch_files, "MAX_FILES", 2)
    status = look(ws)
    assert "mais de 2 arquivos" in status["problems"][0]["reason"]
    assert len(listed(ws)) == 4


# QIIME 2 files ------------------------------------------------------------------


def test_qiime2_file_tells_its_command_and_fills_the_steps(tmp_path):
    ws, seq = simple_ws(tmp_path)
    denoise = action("dada2", "denoise_paired", "    -   trunc_len_f: 240\n    -   trunc_len_r: 200")
    reads = {"u0": ("SampleData[PairedEndSequencesWithQuality]", IMPORT)}
    qza(seq / "table.qza", "u1", "FeatureTable[Frequency]", denoise, reads)
    qza(seq / "bars.qzv", "u2", "Visualization", action("taxa", "barplot"),
        {"u1": ("FeatureTable[Frequency]", denoise), "u3": ("FeatureData[Taxonomy]", IMPORT)})
    before = tree(seq)
    got = read_qiime2_file(seq / "table.qza")
    assert (got["type"], got["uuid"], got["made_by"], got["plugin_version"]) == (
        "FeatureTable[Frequency]", "u1", "dada2 denoise-paired", "2024.5.0")
    assert got["parameters"] == {"trunc_len_f": 240, "trunc_len_r": 200}
    assert got["history"] == ["tools import SampleData[PairedEndSequencesWithQuality]"]
    assert got["problem"] is None

    def status_of() -> dict:
        return {s["id"]: (s["status"], s["records"]) for s in steps.steps_report(ws, "P1")["steps"]}

    assert status_of()["asv"][0] == steps.NOT_RECORDED
    watch_files.add_folder(ws, str(seq), "P1")
    look(ws)
    after = status_of()
    recorded = {k for k, (status, _) in after.items() if status == steps.RECORDED}
    assert recorded == {"arquivos", "asv", "composicao"}, recorded
    rec = after["asv"][1][0]
    assert (rec["path"], rec["uuid"], rec["in_history"]) == (str((seq / "table.qza").resolve()), "u1", False)
    assert after["arquivos"][1][0]["in_history"] is True
    assert {s["status"] for s in steps.steps_report(ws, "P2")["steps"]} & {steps.RECORDED} == set()
    assert tree(seq) == before


@pytest.mark.parametrize("damage", ["text", "cut", "no metadata", "bad yaml", "huge"])
def test_unreadable_qiime2_file_is_listed_with_the_reason(tmp_path, damage, monkeypatch):
    ws, seq = simple_ws(tmp_path)
    f = qza(seq / "a.qza", "u1", "X", action("dada2", "denoise_paired"))
    if damage == "text":
        f.write_text("not a zip", encoding="utf-8")
    elif damage == "cut":
        f.write_bytes(f.read_bytes()[:200])
    elif damage == "no metadata":
        with zipfile.ZipFile(f, "w") as zf:
            zf.writestr("a/b.txt", "x")
    elif damage == "bad yaml":
        qza(f, "u1", "X", "action: [\n")
    else:
        monkeypatch.setattr("amplisentinel.qiime2.MAX_RECORD_BYTES", 10)
    watch_files.add_folder(ws, str(seq), "P1")
    look(ws)
    entry = listed(ws)["a.qza"]
    assert entry["note"].startswith("não é um arquivo QIIME 2 legível")
    assert entry["run"] == "P1"
    assert steps.steps_report(ws, "P1")["steps"]


def test_yaml_tags_never_build_python_objects(tmp_path):
    f = qza(tmp_path / "a.qza", "u1", "X", "action: !!python/object/apply:os.system ['echo x']\n")
    got = read_qiime2_file(f)
    assert got["made_by"] is None


# Files of a run -------------------------------------------------------------------


def test_own_files_are_checked_without_a_command_and_stay_as_they_are(tmp_path):
    ws, lab = own_ws(tmp_path)
    watch_files.add_folder(ws, str(lab))
    before = tree(lab)
    status = look(ws)
    assert ws.state.get("S1") == "MD5_OK"
    assert status["actions"]["S1"]["result"] == "MD5_OK"
    assert events(ws, "watch_action") == [{"run": "S1", "action": "fetch", "result": "MD5_OK"}]
    assert status["settling"] == {}
    assert (listed(ws)["samples.tsv"]["run"], listed(ws)["samples.tsv"]["run_from"]) == ("S1", "runs.yaml")
    assert len(events(ws, "fetch_completed")) == 1
    assert tree(lab) == before
    entries = len(ws.ledger.entries())
    look(ws)
    assert len(ws.ledger.entries()) == entries
    assert ws.ledger.verify().ok


def test_list_only_and_auto_off_never_check(tmp_path):
    ws, lab = own_ws(tmp_path)
    watch_files.add_folder(ws, str(lab))
    look(ws, act=False)
    assert ws.state.get("S1") == "PENDING"
    config = watch_files.config_path(ws)
    config.write_text(config.read_text(encoding="utf-8").replace("- fetch\n", ""), encoding="utf-8")
    look(ws)
    assert ws.state.get("S1") == "PENDING"
    assert events(ws, "watch_action") == []


def test_waits_for_missing_files_then_checks(tmp_path):
    ws, lab = own_ws(tmp_path)
    watch_files.add_folder(ws, str(lab))
    late = (lab / "b_rev.fq.gz").read_bytes()
    (lab / "b_rev.fq.gz").unlink()
    status = look(ws)
    assert status["waiting"]["S1"].startswith("faltam 1 de 4")
    assert ws.state.get("S1") == "PENDING"
    (lab / "b_rev.fq.gz").write_bytes(late[:30])  # the copy started
    assert "ainda podem estar sendo copiados" in watch.one_pass(ws)["waiting"]["S1"]
    (lab / "b_rev.fq.gz").write_bytes(late)
    assert "ainda podem estar sendo copiados" in watch.one_pass(ws)["waiting"]["S1"]
    watch.one_pass(ws)
    assert ws.state.get("S1") == "MD5_OK"


def test_incomplete_file_leaves_the_run_pending_and_is_reported_once(tmp_path):
    ws, lab = own_ws(tmp_path)
    watch_files.add_folder(ws, str(lab))
    whole = (lab / "a_rev.fq.gz").read_bytes()
    (lab / "a_rev.fq.gz").write_bytes(whole[:-9])
    for _ in range(3):
        look(ws)
    assert ws.state.get("S1") == "PENDING"
    assert events(ws, "error") == [] and events(ws, "fetch_started") == []
    done = events(ws, "watch_action")
    assert [d["result"] for d in done] == ["not_done"]
    assert [Path(p["file"]).name for p in done[0]["problems"]] == ["a_rev.fq.gz"]
    assert "a_rev.fq.gz" in watch.render_report(watch.watch_report(ws))
    (lab / "a_rev.fq.gz").write_bytes(whole)
    look(ws)
    assert ws.state.get("S1") == "MD5_OK"


def test_different_md5_leaves_the_run_pending(tmp_path):
    header = "sample\tfastq_1\tmd5_1"
    ws, lab = own_ws(tmp_path, header=header, rows=["alpha\ta_fwd.fq.gz\t" + "0" * 32])
    watch_files.add_folder(ws, str(lab))
    look(ws)
    assert ws.state.get("S1") == "PENDING"
    assert events(ws, "watch_action")[0]["problems"][0]["reason"] == "MD5 local diferente do MD5 da samplesheet"


def test_blocked_unregistered_and_public_runs_are_left_alone(tmp_path, monkeypatch):
    ws, lab = own_ws(tmp_path)
    text = ws.runs_file.read_text(encoding="utf-8")
    ws.runs_file.write_text(text + "  NEW:\n" + text.split("  S1:\n")[1] + "  PUB:\n    accessions: data/acc.txt\n",
                            encoding="utf-8")
    (ws.root / "data").mkdir(exist_ok=True)
    (ws.root / "data" / "acc.txt").write_text("SRR001\n", encoding="utf-8")
    ws.state.register(["PUB"])
    ws.state.move("S1", "FETCHING")
    ws.state.move("S1", "BLOCKED")
    monkeypatch.setattr(watch, "run_fetch", lambda *a, **k: pytest.fail("fetch"))
    monkeypatch.setattr(watch, "measure_run", lambda *a, **k: pytest.fail("measure"))
    watch_files.add_folder(ws, str(lab))
    status = look(ws)
    assert ws.state.all() == {"S1": "BLOCKED", "PUB": "PENDING"}
    assert "amplisentinel init" in status["waiting"]["NEW"]
    assert events(ws, "watch_action") == []


def test_run_in_use_by_another_command_is_left_alone(tmp_path):
    ws, lab = own_ws(tmp_path)
    watch_files.add_folder(ws, str(lab))
    with try_lock(run_lock_path(ws, "S1")) as held:
        assert held
        look(ws)
        assert ws.state.get("S1") == "PENDING"
        with pytest.raises(fetch.FetchRefused, match="em uso por outro comando"):
            fetch.run_fetch(ws, "S1")
    look(ws)
    assert ws.state.get("S1") == "MD5_OK"


# Numbers -----------------------------------------------------------------------


def test_numbers_are_collected_when_the_pipeline_ends(tmp_path):
    ws, lab = own_ws(tmp_path, RNASEQ)
    watch_files.add_folder(ws, str(lab))
    _with_results(ws)
    assert ws.state.get("S1") == "PROCESSING"
    ws.ledger.append("environment", {"run": "S1"})  # the pipeline started again
    status = look(ws)
    assert ws.state.get("S1") == "PROCESSING"
    assert "nenhum fim de pipeline" in status["waiting"]["S1"]
    ws.ledger.append("run_completed", {"run": "S1", "result": "PROCESSING"})
    status = look(ws)
    assert ws.state.get("S1") == "MEASURED"
    assert status["actions"]["S1"] | {"at": 0, "key": 0} == {"action": "measure", "result": "MEASURED", "at": 0, "key": 0}
    assert (ws.metrics_dir / "S1.json").is_file()
    entries = len(ws.ledger.entries())
    look(ws)
    assert len(ws.ledger.entries()) == entries


def test_a_run_sent_back_by_the_researcher_waits_for_a_new_pipeline(tmp_path):
    ws, lab = own_ws(tmp_path, RNASEQ)
    watch_files.add_folder(ws, str(lab))
    _with_results(ws)
    ws.state.move("S1", "BLOCKED")
    ws.state.move("S1", "PROCESSING", "text of the researcher")
    look(ws)
    assert ws.state.get("S1") == "PROCESSING"
    assert events(ws, "metrics_recorded") == []


def test_measure_that_fails_is_recorded_once(tmp_path):
    ws, lab = own_ws(tmp_path, RNASEQ)
    watch_files.add_folder(ws, str(lab))
    fetch.run_fetch(ws, "S1")
    run.run_pipeline(ws, "S1", runner=FakeRunTools(), environ={})
    ws.rules_file.write_text("metrics: [\n", encoding="utf-8")
    for _ in range(3):
        look(ws)
    done = events(ws, "watch_action")
    assert len(done) == 1 and done[0]["result"] == "not_done" and done[0]["problems"][0]["reason"]
    assert ws.state.get("S1") == "PROCESSING"


# Watcher -----------------------------------------------------------------------


def test_keep_watching_survives_errors_and_only_one_runs(tmp_path):
    ws, lab = own_ws(tmp_path)
    watch_files.add_folder(ws, str(lab))
    good = ws.runs_file.read_text(encoding="utf-8")
    ws.runs_file.write_text("runs: [\n", encoding="utf-8")
    said: list[str] = []
    stop = threading.Event()
    t = threading.Thread(target=watch.keep_watching, args=(ws, stop),
                         kwargs={"interval": 0.05, "say": said.append, "settle": 0}, daemon=True)
    t.start()
    try:
        deadline = time.monotonic() + 20
        while not said and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.3)
        assert len(said) == 1, said  # the same error is said once
        assert watch.is_watching(ws)
        with pytest.raises(watch.AlreadyWatching):
            look(ws)
        ws.runs_file.write_text(good, encoding="utf-8")
        while ws.state.get("S1") != "MD5_OK" and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        stop.set()
        t.join(10)
    assert not t.is_alive()
    assert ws.state.get("S1") == "MD5_OK"
    assert not watch.is_watching(ws)


def test_a_folder_added_while_watching_is_looked_at_without_waiting(tmp_path):
    ws, seq = simple_ws(tmp_path)
    (seq / "a.fastq").write_bytes(b"x")
    stop = threading.Event()
    t = threading.Thread(target=watch.keep_watching, args=(ws, stop), kwargs={"interval": 600, "settle": 0}, daemon=True)
    t.start()
    try:
        time.sleep(0.3)
        watch_files.add_folder(ws, str(seq))
        deadline = time.monotonic() + 20
        while not listed(ws) and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        stop.set()
        t.join(10)
    assert list(listed(ws)) == ["a.fastq"]


def test_without_folders_the_dashboard_watcher_writes_nothing(tmp_path):
    ws, _ = simple_ws(tmp_path)
    before = ws.ledger.path.read_bytes()
    stop = threading.Event()
    t = threading.Thread(target=watch.keep_watching, args=(ws, stop), kwargs={"interval": 0.01}, daemon=True)
    t.start()
    time.sleep(0.2)
    stop.set()
    t.join(10)
    assert ws.ledger.path.read_bytes() == before
    assert not watch.status_path(ws).exists() and not watch_files.inventory_path(ws).exists()


def test_state_changes_of_parallel_processes_are_all_kept(tmp_path):
    names = [f"R{i}" for i in range(24)]
    ws, _ = simple_ws(tmp_path, "runs:\n" + "".join(f"  {n}: {{}}\n" for n in names))
    code = (
        "import sys; from amplisentinel.workspace import Workspace\n"
        "ws = Workspace.open(sys.argv[1])\n"
        "for n in sys.argv[2:]: ws.state.move(n, 'FETCHING')\n"
    )
    procs = [subprocess.Popen([sys.executable, "-c", code, str(ws.root), *names[i::4]]) for i in range(4)]
    assert all(p.wait(timeout=120) == 0 for p in procs)
    assert set(ws.state.all().values()) == {"FETCHING"}
    assert ws.ledger.verify().ok


# Interfaces ----------------------------------------------------------------------


def test_cli(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(watch, "SETTLE_SECONDS", 0)
    monkeypatch.setattr(watch, "look_once", lambda ws, _f=watch.look_once, **kw: _f(ws, settle=0, **kw))
    ws, lab = own_ws(tmp_path)
    cli = ["-w", str(ws.root), "watch"]
    assert main(cli) == 2
    assert main([*cli, "--run", "S1"]) == 2
    assert main([*cli, "--add", str(tmp_path / "nope")]) == 2
    err = capsys.readouterr().err
    assert "watch --add <PASTA>" in err and "não encontrada" in err
    assert main([*cli, "--add", str(lab), "--run", "S1"]) == 0
    assert main([*cli, "--interval", "1"]) == 2
    capsys.readouterr()
    assert main([*cli, "--once"]) == 0
    out = capsys.readouterr().out
    assert "S1  MD5_OK  4 FASTQ, 1 de tabela" in out and "amostra alpha R1" in out
    assert_no_opinion(out, OPINION)
    assert main([*cli, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["runs"]["S1"]["files"] == 5 and data["watching_now"] is False
    assert main([*cli, "--remove", str(lab)]) == 0
    assert "pastas vigiadas: 0" in capsys.readouterr().out


def test_dashboard_page_escapes_names_and_changes_only_the_list(tmp_path):
    ws, seq = simple_ws(tmp_path)
    odd = seq / "a&b's"
    odd.mkdir()
    (odd / "x&y_1.fastq").write_bytes(b"x")
    assert ui.build_args(ws, "watch-add", {"folder": str(odd), "run": "P1"}) == ["watch", f"--add={odd}", "--run", "P1"]
    for form in ({"folder": ""}, {"folder": "seq"}, {"folder": str(odd / "no")}, {"folder": str(odd), "run": "--help"},
                 {"folder": str(odd) + "\x00"}):
        with pytest.raises(ui.UiRefused):
            ui.build_args(ws, "watch-add", form)
    with pytest.raises(ui.UiRefused):
        ui.build_args(ws, "watch-remove", {"folder": str(odd)})
    watch_files.add_folder(ws, str(odd), "P1")
    look(ws)
    stored = str(watch_files.load_config(ws).folders[0].path)
    assert ui.build_args(ws, "watch-remove", {"folder": stored}) == ["watch", f"--remove={stored}"]
    srv = ui.UiServer(ws, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        status, _, body = _req(srv, "GET", "/watch")
    finally:
        srv.shutdown()
        srv.server_close()
    assert status == 200
    assert "x&amp;y_1.fastq" in body and "x&y_1" not in body
    assert "vigia desligado" in body and "1 FASTQ" in body


def test_mcp_tool(tmp_path):
    pytest.importorskip("mcp")
    from amplisentinel.mcp_server import build_server

    ws, lab = own_ws(tmp_path)
    (lab / "a_rev.fq.gz").write_bytes(gzip.compress(b"")[:8])
    watch_files.add_folder(ws, str(lab))
    look(ws)
    result = asyncio.run(build_server(ws).call_tool("watch_status", {}))
    text = json.dumps(result, default=str, ensure_ascii=False)
    assert "a_rev.fq.gz" in text and "not_done" in text
    assert_no_opinion(text, OPINION)


def test_launchd_file_for_the_watcher(tmp_path, capsys):
    ws, _ = simple_ws(tmp_path)
    assert main(["-w", str(ws.root), "launchd", "--service", "watch", "--amplisentinel-bin", "/x/amplisentinel"]) == 0
    out = capsys.readouterr().out
    data = plistlib.loads(out[out.index("<?xml"): out.index("</plist>") + 8].encode())
    assert data["Label"] == "org.amplisentinel.watch.t"
    assert data["ProgramArguments"] == ["/x/amplisentinel", "-w", str(ws.root), "watch"]
    assert data["RunAtLoad"] is True


def test_watch_records_stay_out_of_the_bundle(tmp_path):
    ws, lab = own_ws(tmp_path)
    watch_files.add_folder(ws, str(lab))
    look(ws)
    assert main(["-w", str(ws.root), "bundle"]) == 0
    with zipfile.ZipFile(next((ws.root / "exports").glob("*.zip"))) as zf:
        names = zf.namelist()
    assert names and not [n for n in names if "watch" in n]
