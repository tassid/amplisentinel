"""Ctrl+C while a command runs: the tool closes itself, the ledger says it, nothing is lost."""

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from amplisentinel import cli, ui
from amplisentinel.ext import CallResult, Interrupted, call, runner, subprocess_runner
from amplisentinel.workspace import Workspace

posix_only = pytest.mark.skipif(os.name == "nt", reason="process groups")

# Child of the dashboard: prints when it is ready, ends in its own way with Ctrl+C.
CHILD = (
    "import signal, sys, time\n"
    "signal.signal(signal.SIGINT, signal.default_int_handler)\n"  # a shell with & leaves it ignored
    "print('pronto', flush=True)\n"
    "try:\n"
    "    time.sleep(float(sys.argv[1]))\n"
    "except KeyboardInterrupt:\n"
    "    print('fechou sozinho', flush=True)\n"
    "    sys.exit(130)\n"
)
PANEL = (
    "import signal, subprocess, sys\n"
    "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
    "from pathlib import Path\n"
    "from amplisentinel import ui\n"
    "from amplisentinel.workspace import Workspace\n"
    "ws = Workspace(Path(sys.argv[1]))\n"
    "def launch(argv, log):\n"
    "    with open(log, 'wb') as fh:\n"
    "        return subprocess.Popen([sys.executable, '-c', sys.argv[2], sys.argv[3]], stdout=fh,\n"
    "                                start_new_session=True)\n"
    "srv = ui.UiServer(ws, 0, launch)\n"
    "job = srv.jobs.start(['run', 'P1']) if sys.argv[3] != '0' else None\n"
    "print('aberto', flush=True)\n"
    "ui._serve_until_stopped(srv)\n"
    "srv.server_close()\n"
    "print('fechado', flush=True)\n"
)


def _ws(tmp_path):
    ws = Workspace.create(tmp_path / "ws", name="bio")
    ws.runs_file.write_text("runs:\n  P1: {}\n", encoding="utf-8")
    ws.state.register(["P1"])
    return ws


def _events(ws, name):
    return [e["data"] for e in ws.ledger.entries() if e["event"] == name]


def test_interrupted_tool_is_recorded_and_the_interruption_goes_on(tmp_path):
    ws = _ws(tmp_path)

    def fake(argv):
        if argv == ["tool", "--version"]:
            return CallResult(0, b"tool 1.0", b"")
        raise Interrupted(CallResult(130, b"half", b"closing"))

    with pytest.raises(KeyboardInterrupt):
        call(ws, ["tool", "go"], version_argv=["tool", "--version"], runner=fake, context={"run": "P1"})
    error = _events(ws, "error")[0]
    assert error["reason"] == "interrompido (Ctrl+C)" and error["exit_code"] == 130 and error["run"] == "P1"
    assert Path(error["stderr"]["path"]).read_bytes() == b"closing"
    assert _events(ws, "tool_call")[0]["exit_code"] == 130
    assert ws.state.get("P1") == "PENDING"


@posix_only
def test_runner_gives_the_tool_time_to_close(tmp_path):
    ready = tmp_path / "ready"
    slow_close = (
        "import signal, sys, time\n"
        "def end(*_):\n"
        "    time.sleep(1); print('containers parados', flush=True); sys.exit(3)\n"
        "signal.signal(signal.SIGUSR1, end)\n"
        f"open({str(ready)!r}, 'w').write(str(__import__('os').getpid()))\n"
        "time.sleep(30)\n"
    )

    def ctrl_c():
        while not (ready.exists() and ready.read_text()):
            time.sleep(0.02)
        os.kill(int(ready.read_text()), signal.SIGUSR1)
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)

    old = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        threading.Thread(target=ctrl_c, daemon=True).start()
        with pytest.raises(Interrupted) as stopped:
            subprocess_runner([sys.executable, "-c", slow_close])
    finally:
        signal.signal(signal.SIGINT, old)
    assert stopped.value.result.returncode == 3
    assert b"containers parados" in stopped.value.result.stdout


@posix_only
def test_runner_stops_a_tool_that_does_not_close(monkeypatch):
    monkeypatch.setattr(runner, "INTERRUPT_WAIT_S", 0.2)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert runner._close_interrupted(proc) == (b"", b"")
    assert proc.returncode == -signal.SIGTERM


def test_command_line_ends_without_a_traceback(tmp_path, monkeypatch, capsys):
    ws = _ws(tmp_path)

    def stopped(*_a, **_k):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.run_worker, "run_pipeline", stopped)
    assert cli.main(["-w", str(ws.root), "run", "P1"]) == 130
    err = capsys.readouterr().err
    assert "interrompido (Ctrl+C)" in err and "-resume" in err and "Traceback" not in err


def _panel(ws, seconds):
    proc = subprocess.Popen([sys.executable, "-c", PANEL, str(ws.root), CHILD, seconds],
                            stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline() == "aberto\n"
    if seconds != "0":
        end = time.monotonic() + 20
        while not any("pronto" in p.read_text() for p in (ws.home / "ui" / "jobs").glob("*.log")):
            assert time.monotonic() < end
            time.sleep(0.02)
    return proc


@posix_only
def test_dashboard_closes_at_once_without_a_command(tmp_path):
    proc = _panel(_ws(tmp_path), "0")
    time.sleep(0.3)
    proc.send_signal(signal.SIGINT)
    assert proc.communicate(timeout=10)[0] == "fechado\n"


@posix_only
def test_first_ctrl_c_waits_for_the_command(tmp_path):
    ws = _ws(tmp_path)
    proc = _panel(ws, "3")
    proc.send_signal(signal.SIGINT)
    out = proc.communicate(timeout=20)[0]
    assert "ainda em execução: amplisentinel run P1" in out and "interrompendo" not in out
    assert _events(ws, "ui_command_finished")[0]["exit_code"] == 0


@posix_only
def test_second_ctrl_c_interrupts_the_command_and_records_it(tmp_path):
    ws = _ws(tmp_path)
    proc = _panel(ws, "60")
    proc.send_signal(signal.SIGINT)
    assert proc.stdout.readline() == "\n"
    assert "ainda em execução" in proc.stdout.readline()
    time.sleep(0.3)
    proc.send_signal(signal.SIGINT)
    out = proc.communicate(timeout=20)[0]
    assert "comando interrompido" in out and out.endswith("fechado\n")
    done = _events(ws, "ui_command_finished")[0]
    assert done["exit_code"] == 130
    assert "fechou sozinho" in Path(done["log"]["path"]).read_text(encoding="utf-8")


@posix_only
def test_command_has_its_own_session(tmp_path):
    proc = ui.default_launcher(["--version"], tmp_path / "log")
    try:
        assert os.getsid(proc.pid) == proc.pid
    finally:
        proc.wait(timeout=60)
    assert ui.__version__ in (tmp_path / "log").read_text(encoding="utf-8")


def test_a_reader_that_stops_reading_gets_no_traceback():
    code = "import sys; from amplisentinel.cli import main; sys.exit(main(['steps', '--path', 'other', '--format', 'json']))"
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    proc.stdout.close()  # before the first line is written
    assert proc.stderr.read() == ""
    proc.stderr.close()
    assert proc.wait(timeout=60) == 141
