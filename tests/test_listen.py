"""Stage 4: real-time Nextflow weblog listener on 127.0.0.1."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from amplisentinel import cli, listen
from amplisentinel.run import project_key
from amplisentinel.workspace import Workspace


def _post_json(url: str, payload: dict | str) -> tuple[int, dict]:
    raw = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=raw, method="POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_listen_records_weblog_events_in_order_and_preserves_chain(tmp_path):
    ws = Workspace.create(tmp_path / "ws", name="t")
    server = listen.make_server(ws, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        url = f"http://127.0.0.1:{port}/events"
        outdir = str(ws.root / "runs" / "P1" / "results")

        events = [
            {"event": "started", "runName": "p1_run", "utcTime": "2026-11-19T20:00:00Z"},
            {
                "event": "process_started",
                "runName": "p1_run",
                "utcTime": "2026-11-19T20:00:01Z",
                "trace": {"task_id": 1, "hash": "ab/1234", "process": "CUTADAPT_BASIC", "status": "RUNNING"},
                "metadata": {"workflow": {"params": {"outdir": outdir}}},
            },
            {
                "event": "process_completed",
                "runName": "p1_run",
                "utcTime": "2026-11-19T20:00:05Z",
                "trace": {"task_id": 1, "hash": "ab/1234", "process": "CUTADAPT_BASIC", "status": "COMPLETED", "exit": 0},
                "metadata": {"workflow": {"params": {"outdir": outdir}}},
            },
            {
                "event": "process_started",
                "runName": "p1_run",
                "utcTime": "2026-11-19T20:00:06Z",
                "trace": {"task_id": 2, "hash": "cd/5678", "process": "DADA2_DENOISING", "status": "RUNNING"},
                "metadata": {"workflow": {"params": {"outdir": outdir}}},
            },
            {
                "event": "process_completed",
                "runName": "p1_run",
                "utcTime": "2026-11-19T20:00:09Z",
                "trace": {"task_id": 2, "hash": "cd/5678", "process": "DADA2_DENOISING", "status": "FAILED", "exit": 137},
                "metadata": {"workflow": {"params": {"outdir": outdir}}},
            },
        ]
        for ev in events:
            code, body = _post_json(url, ev)
            assert code == 200 and body["ok"] is True

        bad_code, _ = _post_json(url, "{not-json")
        assert bad_code == 400
    finally:
        server.shutdown()
        server.server_close()

    entries = ws.ledger.entries()
    assert [e["event"] for e in entries] == [
        "process_started",
        "process_completed",
        "process_started",
        "process_failed",
    ]
    assert [e["data"]["process"] for e in entries] == [
        "CUTADAPT_BASIC",
        "CUTADAPT_BASIC",
        "DADA2_DENOISING",
        "DADA2_DENOISING",
    ]
    assert all(e["data"]["run"] == "P1" for e in entries)
    assert entries[-1]["data"]["exit_code"] == 137
    assert ws.ledger.verify().ok


def test_listen_refuses_non_loopback_host(tmp_path):
    ws = Workspace.create(tmp_path / "ws", name="t")
    with pytest.raises(ValueError, match="127.0.0.1"):
        listen.make_server(ws, host="0.0.0.0", port=0)


def test_events_of_a_run_of_another_project_stay_out_of_this_ledger(tmp_path):
    """Both projects have a run P1 and use the default port."""
    ours = Workspace.create(tmp_path / "ours", name="same")
    other = Workspace.create(tmp_path / "other", name="same")
    event = {"event": "process_started", "trace": {"task_id": 1, "process": "FASTQC"}}
    query = {"run": ["P1"], "project": [project_key(other)]}
    assert listen.handle_weblog_payload(ours, event, query=query)["recorded"] is False
    assert ours.ledger.entries() == []
    assert listen.handle_weblog_payload(other, event, query=query)["recorded"] is True
    assert listen.handle_weblog_payload(ours, event, query={"run": ["P1"]})["recorded"] is True


@pytest.mark.parametrize("command", ["ui", "listen"])
def test_a_port_in_use_is_one_line_and_not_a_traceback(tmp_path, capsys, command):
    ws = Workspace.create(tmp_path / "ws", name="t")
    server = listen.make_server(ws, port=0)
    port = server.server_address[1]
    extra = ["--no-browser", "--no-listen", "--no-watch"] if command == "ui" else []
    try:
        assert cli.main(["-w", str(ws.root), command, "--port", str(port), *extra]) == 2
    finally:
        server.server_close()
    assert f"erro: a porta {port} já está em uso por outro programa" in capsys.readouterr().err
    assert cli.main(["-w", str(ws.root), command, "--port", "99999", *extra]) == 2
    assert "porta inválida: 99999" in capsys.readouterr().err
