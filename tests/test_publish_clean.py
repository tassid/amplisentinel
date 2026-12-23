"""Stage 6: publish and clean with fakes for rclone and DVC."""

import hashlib
import json
from pathlib import Path

import pytest

from amplisentinel import publish, ui
from amplisentinel.cli import main
from amplisentinel.ext import CallResult
from amplisentinel.workspace import Workspace


def _md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


class FakePublishTools:
    """Simulates rclone copyto/lsjson and dvc add/push."""

    def __init__(self, *, corrupt_remote: str | None = None):
        self.remote: dict[str, bytes] = {}
        self.corrupt_remote = corrupt_remote
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> CallResult:
        self.calls.append(list(argv))
        if argv[:2] == ["rclone", "version"]:
            return CallResult(0, b"rclone v1.68.0-test\n", b"")
        if argv[:2] == ["rclone", "copyto"]:
            src = Path(argv[2])
            dest = argv[3].split(":", 1)[1].split("/", 2)[-1]
            self.remote[dest] = src.read_bytes()
            return CallResult(0, b"", b"")
        if argv[:2] == ["rclone", "lsjson"]:
            items = []
            for rel, data in sorted(self.remote.items()):
                digest = "0" * 32 if rel == self.corrupt_remote else _md5(data)
                items.append(
                    {
                        "Name": rel.rsplit("/", 1)[-1],
                        "Path": rel,
                        "IsDir": False,
                        "Hashes": {"md5": digest},
                    }
                )
            return CallResult(0, json.dumps(items).encode("utf-8"), b"")
        if argv[0] == "dvc":
            if argv[1] == "version":
                return CallResult(0, b"3.55.0\n", b"")
            if argv[3] == "add":
                target = Path(argv[2], argv[4])
                target.with_suffix(target.suffix + ".dvc").write_text("outs: []\n", encoding="utf-8")
            return CallResult(0, b"", b"")
        raise AssertionError(f"unexpected call: {argv}")


def _fetch_manifest(run_dir: Path, source: str, expected: str) -> None:
    fq = run_dir / "fastq" / "SRR1_1.fastq.gz"
    entry = {"file": fq.name, "source": source, "location": str(fq), "md5_expected": expected, "md5_obtained": _md5(fq.read_bytes())}
    (run_dir / "fetch_manifest.json").write_text(json.dumps({"files": [entry]}), encoding="utf-8")


def _measured_ws(tmp_path: Path) -> Workspace:
    ws = Workspace.create(tmp_path / "ws", name="cervical")
    ws.runs_file.write_text("runs:\n  P1:\n    region: V4\n", encoding="utf-8")
    ws.state.register(["P1"])
    ws.state.move("P1", "FETCHING")
    ws.state.move("P1", "MD5_OK")
    ws.state.move("P1", "PROCESSING")
    ws.state.move("P1", "MEASURED")

    run_dir = ws.root / "runs" / "P1"
    (run_dir / "fastq").mkdir(parents=True)
    (run_dir / "fastq" / "SRR1_1.fastq.gz").write_bytes(b"fq-data-1")
    _fetch_manifest(run_dir, "ena", _md5(b"fq-data-1"))
    (run_dir / "work" / "tmp").mkdir(parents=True)
    (run_dir / "work" / "tmp" / "intermediate.bin").write_bytes(b"work-bytes")
    (run_dir / "results" / "qiime2").mkdir(parents=True)
    (run_dir / "results" / "qiime2" / "table.qza").write_bytes(b"qza-table")
    (run_dir / "results" / "qiime2" / "rep.qzv").write_bytes(b"qzv-view")
    ws.metrics_dir.mkdir(parents=True, exist_ok=True)
    (ws.metrics_dir / "P1.json").write_text(
        json.dumps({"run": "P1", "values": {"dada2.filtered_pct": {"value": 90.0}}}),
        encoding="utf-8",
    )
    return ws


def test_clean_refused_in_every_state_except_published(tmp_path):
    ws = _measured_ws(tmp_path)
    tools = FakePublishTools()
    with pytest.raises(publish.CleanRefused, match="MEASURED"):
        publish.clean_run(ws, "P1", runner=tools)
    assert (ws.root / "runs" / "P1" / "fastq" / "SRR1_1.fastq.gz").exists()
    assert main(["-w", str(ws.root), "clean", "P1"]) == 2


def test_publish_and_clean_verify_remote_hashes_and_record_mlflow(tmp_path):
    ws = _measured_ws(tmp_path)
    tools = FakePublishTools()
    pub = publish.publish_run(ws, "P1", runner=tools)
    assert pub["state"] == "PUBLISHED"
    assert ws.state.get("P1") == "PUBLISHED"

    # MLflow run records git commit and ledger hash
    if pub["mlflow"] is not None:
        import mlflow

        mlflow.set_tracking_uri(pub["mlflow"]["tracking_uri"])
        run_obj = mlflow.get_run(pub["mlflow"]["run_id"])
        assert "git_commit" in run_obj.data.tags
        assert "ledger_head" in run_obj.data.tags

    # Divergent remote hash blocks clean without deleting any file
    tools.corrupt_remote = "artifacts/results/qiime2/table.qza"
    with pytest.raises(publish.CleanRefused, match="hash remoto divergente"):
        publish.clean_run(ws, "P1", runner=tools)
    assert ws.state.get("P1") == "PUBLISHED"
    assert (ws.root / "runs" / "P1" / "fastq" / "SRR1_1.fastq.gz").exists()
    assert (ws.root / "runs" / "P1" / "work" / "tmp" / "intermediate.bin").exists()

    # Valid remote hashes allow clean -> CLEANED
    tools.corrupt_remote = None
    cln = publish.clean_run(ws, "P1", runner=tools)
    assert cln["state"] == "CLEANED"
    assert ws.state.get("P1") == "CLEANED"
    assert not (ws.root / "runs" / "P1" / "fastq").exists()
    assert not (ws.root / "runs" / "P1" / "work").exists()
    cleaned_ev = [e for e in ws.ledger.entries() if e["event"] == "cleaned"][-1]
    assert cleaned_ev["data"]["deleted_count"] == 2
    assert ws.ledger.verify().ok


def test_publish_tells_how_many_result_files_were_not_sent(tmp_path, capsys, monkeypatch):
    ws = _measured_ws(tmp_path)
    results = ws.root / "runs" / "P1" / "results"
    (results / "bins").mkdir()
    (results / "bins" / "one.fa.gz").write_bytes(b"bin")
    (results / "summary.tsv").write_text("a\n", encoding="utf-8")
    ws.runs_file.write_text(
        "runs:\n  P1:\n    region: V4\n    pipeline:\n      publish: ['*.tsv']\n", encoding="utf-8"
    )
    tools = FakePublishTools()
    original = publish.publish_run
    monkeypatch.setattr(publish, "publish_run", lambda ws, run: original(ws, run, runner=tools))
    assert main(["-w", str(ws.root), "publish", "P1"]) == 0
    assert "arquivos de results/ não enviados: 1 (continuam neste computador" in capsys.readouterr().out
    event = [e for e in ws.ledger.entries() if e["event"] == "published"][-1]
    assert event["data"]["results_not_sent"] == 1
    assert (results / "bins" / "one.fa.gz").exists() and "artifacts/results/summary.tsv" in tools.remote


def _published_ws(tmp_path: Path) -> tuple[Workspace, FakePublishTools, Path]:
    ws, tools = _measured_ws(tmp_path), FakePublishTools()
    assert publish.publish_run(ws, "P1", runner=tools)["state"] == "PUBLISHED"
    return ws, tools, ws.root / "runs" / "P1"


def _refused_and_kept(ws: Workspace, tools: FakePublishTools, run_dir: Path, match: str) -> None:
    before = {p: p.is_symlink() or p.read_bytes() for p in run_dir.rglob("*") if not p.is_dir()}
    with pytest.raises(publish.CleanRefused, match=match):
        publish.clean_run(ws, "P1", runner=tools)
    assert {p: p.is_symlink() or p.read_bytes() for p in run_dir.rglob("*") if not p.is_dir()} == before
    assert ws.state.get("P1") == "PUBLISHED"


def test_clean_keeps_fastq_that_have_no_other_known_copy(tmp_path):
    ws, tools, run_dir = _published_ws(tmp_path)
    extra = run_dir / "fastq" / "my_own_sample.fastq.gz"
    extra.write_bytes(b"only copy")
    _refused_and_kept(ws, tools, run_dir, "my_own_sample")
    extra.unlink()

    fq = run_dir / "fastq" / "SRR1_1.fastq.gz"
    fq.write_bytes(b"changed after fetch")
    _refused_and_kept(ws, tools, run_dir, "SRR1_1")
    fq.write_bytes(b"fq-data-1")

    _fetch_manifest(run_dir, "samplesheet", _md5(b"fq-data-1"))  # the sample sheet points into the run folder
    _refused_and_kept(ws, tools, run_dir, "SRR1_1")
    _fetch_manifest(run_dir, "local", "0" * 32)  # was there before fetch and differs from ENA
    _refused_and_kept(ws, tools, run_dir, "SRR1_1")

    _fetch_manifest(run_dir, "local", _md5(b"fq-data-1"))
    (run_dir / "fastq" / "SRR1_1.fastq.gz.part").write_bytes(b"fq-")
    assert publish.clean_run(ws, "P1", runner=tools)["deleted_count"] == 3


def test_clean_refuses_when_a_result_is_only_a_link_into_work(tmp_path):
    ws, tools, run_dir = _published_ws(tmp_path)
    (run_dir / "results" / "counts.tsv").symlink_to(run_dir / "work" / "tmp" / "intermediate.bin")
    _refused_and_kept(ws, tools, run_dir, "counts.tsv")


def test_clean_that_stops_halfway_records_what_was_deleted(tmp_path, monkeypatch):
    ws, tools, _run_dir = _published_ws(tmp_path)
    real = publish.shutil.rmtree

    def rmtree(path):
        if Path(path).name == "work":
            raise PermissionError(13, "Permission denied", str(path))
        real(path)

    monkeypatch.setattr(publish.shutil, "rmtree", rmtree)
    with pytest.raises(publish.CleanRefused, match="1 de 2 arquivos"):
        publish.clean_run(ws, "P1", runner=tools)
    error = [e for e in ws.ledger.entries() if e["event"] == "error"][-1]["data"]
    assert [Path(f["path"]).name for f in error["deleted_files"]] == ["SRR1_1.fastq.gz"]
    monkeypatch.undo()
    assert publish.clean_run(ws, "P1", runner=tools)["state"] == "CLEANED"


def test_publish_checks_its_programs_before_anything_is_sent(tmp_path):
    ws, tools = _measured_ws(tmp_path), FakePublishTools()
    missing = {"rclone"}

    def runner(argv):
        if argv[0] in missing or "default" in missing.intersection(argv):
            return CallResult(1, b"", b"not found")
        return tools(argv)

    with pytest.raises(publish.PublishRefused, match="rclone"):
        publish.publish_run(ws, "P1", runner=runner)
    (ws.root / ".dvc").mkdir()
    for name, text in (("dvc", "programa dvc"), ("default", "destino padrão")):
        missing = {name}
        with pytest.raises(publish.PublishRefused, match=text):
            publish.publish_run(ws, "P1", runner=runner)
    assert tools.remote == {} and ws.state.get("P1") == "MEASURED"

    missing = set()
    res = publish.publish_run(ws, "P1", runner=runner)
    assert res["state"] == "PUBLISHED" and (ws.root / "published" / "P1.json.dvc").exists()
    assert res["dvc"]["dvc_file"]["path"] == str(ws.root / "published" / "P1.json.dvc")


def test_publish_outside_a_dvc_repository_does_not_need_dvc(tmp_path):
    ws, tools = _measured_ws(tmp_path), FakePublishTools()
    res = publish.publish_run(ws, "P1", runner=tools)
    assert res["state"] == "PUBLISHED" and res["dvc"] is None
    assert not any(c[0] == "dvc" for c in tools.calls)


def test_published_and_cleaned_are_not_set_by_hand(tmp_path, capsys):
    ws = _measured_ws(tmp_path)
    for to in ("PUBLISHED", "cleaned"):
        assert main(["-w", str(ws.root), "move", "P1", to]) == 2
    assert "amplisentinel publish P1" in capsys.readouterr().err
    assert ws.state.get("P1") == "MEASURED"
    with pytest.raises(ui.UiRefused):
        ui.build_args(ws, "move", {"run": "P1", "to": "PUBLISHED"})
