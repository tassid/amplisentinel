"""Warnings of a pipeline are repeated word for word, from its own log."""

from amplisentinel import (
    cli,
    measure,
    nextflow_log,
    queries,
    run,
    steps,
    ui,
    watch,
    watch_files,
)
from tests.test_measure import _setup_ws

LOG = """Dec-23 01:11:55.315 [main] WARN  nextflow.config.ConfigCmdAdapter - It appears you have never run this project before
Dec-23 01:11:55.978 [Actor Thread 2] WARN  nextflow.weblog.WebLogObserver - java.net.ConnectException: Connection refused
java.net.ConnectException: Connection refused
\tat java.base/jdk.internal.net.http.HttpClientImpl.send(HttpClientImpl.java:951)
Dec-23 01:12:06.348 [main] WARN  nextflow.Nextflow - No DADA2 read truncation cutoffs were specified (`--trunclenf`)
The chosen cutoffs do not account for <required> overlap.

Dec-23 01:12:07.000 [main] INFO  nextflow.Session - a line that is not a warning
its second line
Dec-23 01:15:09.998 [Actor Thread 3] WARN  nextflow.Nextflow - `--trunclenf` was set automatically to 230
Dec-23 01:16:09.998 [Actor Thread 3] WARN  nextflow.Nextflow - `--trunclenf` was set automatically to 230
"""
EXPECTED = [
    {"at": "01:12:06", "text": "No DADA2 read truncation cutoffs were specified (`--trunclenf`)\n"
                               "The chosen cutoffs do not account for <required> overlap."},
    {"at": "01:15:09", "text": "`--trunclenf` was set automatically to 230"},
]


def _with_log(ws, text: str = LOG, stamp: str = "20261223T041128313905Z") -> None:
    folder = ws.root / "runs" / "P14" / "ampliseq"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"nextflow-{stamp}.log").write_text(text, encoding="utf-8")


def test_only_the_pipelines_own_warnings_word_for_word(tmp_path):
    ws = _setup_ws(tmp_path)
    run_dir = ws.root / "runs" / "P14"
    assert nextflow_log.pipeline_warnings(run_dir) == {"messages": [], "source": None}
    _with_log(ws)
    data = nextflow_log.pipeline_warnings(run_dir)
    assert data["messages"] == EXPECTED
    assert len(data["source"]["sha256"]) == 64
    _with_log(ws, "", "20261224T041128313905Z")  # a newer execution that had nothing to say
    assert nextflow_log.pipeline_warnings(run_dir)["messages"] == []


def test_colours_and_broken_bytes_do_not_hide_a_warning(tmp_path):
    path = tmp_path / "nextflow-1.log"
    path.write_bytes(b"Dec-23 01:15:09.998 [main] WARN  nextflow.Nextflow - \x1b[33mcaf\xe9\x1b[0m\n")
    assert nextflow_log.warnings_in(path) == [{"at": "01:15:09", "text": "caf\ufffd"}]


def test_steps_and_both_pages_show_them(tmp_path, capsys):
    ws = _setup_ws(tmp_path)
    _with_log(ws)
    assert steps.steps_report(ws, "P14")["pipeline_warnings"] == EXPECTED
    assert cli.main(["-w", str(ws.root), "steps", "P14"]) == 0
    out = capsys.readouterr().out
    assert f"{steps.WARNINGS_TITLE}:\n    01:12:06  No DADA2 read" in out
    assert "nextflow-20261223T041128313905Z.log" in out
    assert "Connection refused" not in out
    jobs = ui.JobManager(ws)
    for page in (ui.page_steps(ws, "P14"), ui.page_run(ws, "token", jobs, "P14")):
        assert "for &lt;required&gt; overlap." in page and "Connection refused" not in page


def test_the_watcher_says_how_many(tmp_path):
    ws = _setup_ws(tmp_path)
    _with_log(ws)
    ws.ledger.append("run_completed", {"run": "P14", "result": "PROCESSING"})
    folder = tmp_path / "lab"
    folder.mkdir()
    watch_files.add_folder(ws, str(folder))
    said: list[str] = []
    watch.one_pass(ws, say=said.append)
    assert ws.state.get("P14") == "MEASURED"
    assert "P14: o pipeline escreveu 2 avisos; para ler: amplisentinel steps P14" in said


def test_samples_the_pipeline_left_out_are_named(tmp_path, capsys):
    ws = _setup_ws(tmp_path)
    _with_log(ws)
    (ws.root / "runs" / "P14" / "ampliseq" / "samplesheet.tsv").write_text(
        "sample\tfastq_1\nSRR1\ta\nSRR2\tb\nSRR3\tc\n", encoding="utf-8")
    assert cli.main(["-w", str(ws.root), "measure", "P14"]) == 0
    assert "sem números em DADA2_stats.tsv: 1 de 3 (SRR3)" in capsys.readouterr().out
    event = [e for e in ws.ledger.entries() if e["event"] == "metrics_recorded"][-1]
    assert event["data"]["samples_without_numbers"] == ["SRR3"]


def test_without_a_samplesheet_there_is_nothing_to_compare(tmp_path):
    ws = _setup_ws(tmp_path)
    assert measure.measure_run(ws, "P14")["samples_sent"] is None


STOPPED = LOG + """Dec-23 14:45:43.181 [TaskFinalizer-7] ERROR nextflow.processor.TaskProcessor - Error executing process > 'BUSCO (bin1)'

Caused by:
  Process `BUSCO (bin1)` terminated with an error exit status (125)


Command executed [/pipeline/templates/busco.sh]:

  busco --in <bins>
  Work dir: a line of the script

Command exit status:
  125

Command error:
  write /db/tree: no space left on device

Work dir:
  /project/runs/P14/work/37/82d66f

Tip: view the complete command output by changing to the process work dir
Dec-23 14:45:43.329 [Actor Thread 64] ERROR nextflow.extension.OperatorImpl - @unknown
java.lang.RuntimeException: java.io.IOException: No space left on device
\tat nextflow.sort.BigSort.sort(BigSort.java:254)
Caused by: java.io.IOException: No space left on device
\t... 18 common frames omitted
Dec-23 14:45:43.535 [Actor Thread 42] ERROR nextflow.extension.OperatorImpl - @unknown
java.lang.RuntimeException: java.io.IOException: No space left on device
\tat nextflow.sort.Other.sort(Other.java:1)
Caused by: java.io.IOException: No space left on device
Dec-23 14:45:44.000 [main] INFO  nextflow.Session - closing
"""
ERRORS = [
    {"at": "14:45:43", "text": """Error executing process > 'BUSCO (bin1)'

Caused by:
  Process `BUSCO (bin1)` terminated with an error exit status (125)

Command exit status:
  125

Command error:
  write /db/tree: no space left on device

Work dir:
  /project/runs/P14/work/37/82d66f"""},
    {"at": "14:45:43", "text": "java.lang.RuntimeException: java.io.IOException: No space left on device\n"
                               "Caused by: java.io.IOException: No space left on device"},
]


def test_errors_word_for_word_without_the_script_and_the_code_places(tmp_path):
    ws = _setup_ws(tmp_path)
    run_dir = ws.root / "runs" / "P14"
    assert nextflow_log.pipeline_errors(run_dir) == {"messages": [], "source": None}
    _with_log(ws, STOPPED)
    data = nextflow_log.pipeline_errors(run_dir)
    assert data["messages"] == ERRORS
    assert len(data["source"]["sha256"]) == 64
    assert nextflow_log.pipeline_warnings(run_dir)["messages"] == EXPECTED


def test_every_place_that_shows_a_run_shows_its_errors(tmp_path, capsys):
    ws = _setup_ws(tmp_path)
    _with_log(ws, STOPPED)
    assert steps.steps_report(ws, "P14")["pipeline_errors"] == ERRORS
    assert cli.main(["-w", str(ws.root), "steps", "P14"]) == 0
    assert f"{steps.ERRORS_TITLE}:\n    14:45:43  Error executing process > 'BUSCO (bin1)'" in capsys.readouterr().out
    assert queries.errors(ws, "P14")["pipeline_log"]["messages"] == ERRORS
    assert "pipeline_log" not in queries.errors(ws)
    jobs = ui.JobManager(ws)
    for page in (ui.page_steps(ws, "P14"), ui.page_run(ws, "token", jobs, "P14")):
        assert "write /db/tree: no space left on device" in page and "busco --in" not in page


def test_a_stopped_run_prints_its_error_and_the_free_space(tmp_path, capsys, monkeypatch):
    ws = _setup_ws(tmp_path)
    _with_log(ws, STOPPED)
    source = {"path": "x", "sha256": "0" * 64}
    monkeypatch.setattr(run, "run_pipeline", lambda *a, **k: {
        "run": "P14", "state": "BLOCKED", "samples": 3, "samplesheet": source, "params": source,
        "manifest": source, "error_log": source, "disk_free_bytes": 119_000_000})
    assert cli.main(["-w", str(ws.root), "run", "P14"]) == 1
    out = capsys.readouterr().out
    assert "espaço livre no disco quando parou: 0.1 GB" in out
    assert "write /db/tree: no space left on device" in out


def test_a_step_that_failed_and_was_ignored_is_told(tmp_path):
    path = tmp_path / "nextflow-1.log"
    note = "[9a/4d17ab] NOTE: Process `MAG:MAXBIN2 (MEGAHIT-s2)` terminated with an error exit status (255) -- Error is ignored"
    path.write_text(
        "Dec-23 16:41:08.051 [Task submitter] INFO  nextflow.Session - [9a/4d17ab] Submitted process > MAG:MAXBIN2 (MEGAHIT-s2)\n"
        f"Dec-23 16:41:21.703 [TaskFinalizer-1] INFO  nextflow.processor.TaskProcessor - {note}\n",
        encoding="utf-8",
    )
    assert nextflow_log.warnings_in(path) == [{"at": "16:41:21", "text": note}]
