"""`amplisentinel watch`: look at the declared folders and keep the records up to date.

Each pass:

1. lists the files of known types in the folders that the researcher declared
   (`watch --add`), says what each one is and of which run, and records in the
   ledger only what changed since the last pass;
2. for a run whose own files (`samplesheet`) are all there and stopped changing,
   checks them as `amplisentinel fetch` does;
3. for a run whose pipeline ended, collects the numbers as `amplisentinel measure`
   does, with the researcher's rules.

It never downloads, starts a pipeline, publishes, cleans, takes a run out of
BLOCKED or writes a decision, and it never moves, renames, changes or deletes a
file of the researcher. An incomplete file does not block a run: the run stays
as it was, the reason is recorded once, and the check repeats when a file changes.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from .common import utc_iso, utc_stamp, write_json_atomic, write_text_atomic
from .ext import ToolError
from .fetch import FetchRefused, run_fetch
from .locks import WAIT_SECONDS, run_lock_path, try_lock
from .measure import MeasureRefused, measure_run
from .nextflow_log import pipeline_warnings
from .queries import _source
from .runs import ConfigError
from .samplesheet import SamplesheetError, inspect_file, read_samplesheet
from .state import TransitionError
from .steps import path_of, step_of_command
from .watch_files import (
    Owners,
    config_path,
    describe,
    inventory_path,
    load_config,
    load_inventory,
    render_tsv,
    scan,
    signature,
    table_path,
    watch_dir,
)
from .workspace import Workspace

SETTLE_SECONDS = 10  # a file that has the same size and time after this long stopped changing
EXPECTED = (FetchRefused, MeasureRefused, ConfigError, SamplesheetError, TransitionError, ToolError, OSError)
RECENT = 20

Say = Callable[[str], None]


def status_path(ws: Workspace) -> Path:
    return watch_dir(ws) / "status.json"


def lock_path(ws: Workspace) -> Path:
    return watch_dir(ws) / "watch.lock"


def load_status(ws: Workspace) -> dict[str, Any]:
    path = status_path(ws)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


# Files -----------------------------------------------------------------------


def _inside(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def _update_files(ws: Workspace, cfg, runs: dict, settling: dict) -> tuple[dict, dict, list[dict], int]:
    """Refresh the list. Returns counts of changes, files still changing, problems, files of other types."""
    old = {f["path"]: f for f in load_inventory(ws)}
    found = scan(ws, cfg)
    owners = Owners(ws, runs)
    waiting: dict[str, list[int]] = {}
    new: dict[str, dict] = {}
    now = utc_iso()
    for path, obs in found.files.items():
        sig = [obs["bytes"], obs["mtime_ns"]]
        before = old.get(path)
        if before and [before["bytes"], before["mtime_ns"]] == sig:
            entry = dict(before)
        elif settling.get(path) == sig:
            entry = {**describe(path, obs), "seen_at": now}
        else:
            waiting[path] = sig
            if not before:
                continue
            entry = dict(before)
        entry.update(owners.of(path, obs))
        new[path] = entry
    watched = [str(f.path.resolve()) for f in cfg.folders]
    for path, entry in old.items():  # a disk that is not plugged in does not empty the list
        if path not in found.files and any(_inside(path, w) for w in watched) \
                and any(_inside(path, u) for u in found.unreadable):
            new[path] = entry
    changes = {
        "added": sorted(set(new) - set(old)),
        "changed": sorted(p for p in set(new) & set(old) if new[p] != old[p]),
        "no_longer_listed": sorted(set(old) - set(new)),
    }
    counts = {k: len(v) for k, v in changes.items()}
    if any(counts.values()) or (cfg.folders and not inventory_path(ws).exists() and not waiting):
        _write_inventory(ws, runs, list(new.values()), changes, counts, now)
    return counts, waiting, found.problems + owners.problems, found.other_files


def _step_of(entry: dict, runs: dict) -> str | None:
    made_by = (entry["qiime2"] or {}).get("made_by")
    if entry["kind"] == "fastq":
        return "arquivos" if path_of(runs.get(entry["run"])) != "other" else None
    return step_of_command(path_of(runs.get(entry["run"])), made_by) if made_by else None


def _write_inventory(ws: Workspace, runs: dict, files: list[dict], changes: dict, counts: dict, now: str) -> None:
    files = sorted(files, key=lambda f: f["path"])
    digest = write_json_atomic(inventory_path(ws), {"generated_at": now, "workspace": ws.name, "files": files})
    table = write_text_atomic(table_path(ws), render_tsv(files, {f["path"]: _step_of(f, runs) for f in files}))
    log = watch_dir(ws) / "changes" / f"{utc_stamp()}.json"
    log_digest = write_json_atomic(log, {"at": now, **changes})
    ws.ledger.append("watch_files", {
        **counts, "files": len(files),
        "changes": {"path": str(log), "sha256": log_digest},
        "inventory": {"path": str(inventory_path(ws)), "sha256": digest},
        "table": {"path": str(table_path(ws)), "sha256": table},
    })


# Runs ------------------------------------------------------------------------


def _busy(ws: Workspace, run: str) -> bool:
    path = run_lock_path(ws, run)
    if not path.exists():
        return False
    with try_lock(path) as free:
        return not free


def _record(ws: Workspace, run: str, action: str, key: str, result: str, **more: Any) -> dict[str, Any]:
    done = {"action": action, "key": key, "result": result, "at": utc_iso(), **more}
    ws.ledger.append("watch_action", {"run": run, **{k: v for k, v in done.items() if k not in ("key", "at")}})
    return done


def _do(ws: Workspace, run: str, action: str, key: str, command: Callable[[], str]) -> tuple[dict | None, str | None]:
    """Run one command and record how it ended. A failure is not tried again until an input changes."""
    try:
        return _record(ws, run, action, key, command()), None
    except Exception as exc:  # noqa: BLE001 (one run that fails must not stop the others)
        if _busy(ws, run):
            return None, str(exc)
        reason = str(exc) if isinstance(exc, EXPECTED) else f"{type(exc).__name__}: {exc}"
        return _record(ws, run, action, key, "not_done", problems=[{"reason": reason}]), None


def _check_own_files(ws: Workspace, run: str, rc, last: dict | None, settling: dict, waiting: dict,
                     say: Say) -> tuple[dict | None, str | None]:
    """(new record, what the run waits for). Reads the files only when all of them stopped changing."""
    data = read_samplesheet(ws.root, rc.samplesheet)
    paths = list(dict.fromkeys(f.path for f in data.files))
    now = {str(p): signature(p) for p in paths}
    missing = [p for p, sig in now.items() if sig is None]
    if missing:
        return None, f"faltam {len(missing)} de {len(paths)} arquivos da samplesheet; o primeiro é {missing[0]}"
    key = json.dumps([data.sha256, now], sort_keys=True)
    if last and last["action"] == "fetch" and last["key"] == key and last["result"] == "not_done":
        return None, None
    unsettled = [p for p, sig in now.items() if settling.get(p) != sig]
    if unsettled:
        waiting.update(now)
        return None, f"{len(unsettled)} de {len(paths)} arquivos da samplesheet ainda podem estar sendo copiados"
    say(f"{run}: conferindo {len(paths)} arquivos")
    checked = {p: inspect_file(p) for p in paths}
    if {str(p): signature(p) for p in paths} != now:
        return None, "um arquivo da samplesheet mudou durante a conferência"
    problems = [{"file": str(p), "reason": got["problem"]} for p, got in checked.items() if got["problem"]]
    problems += [
        {"file": str(f.path), "reason": "MD5 local diferente do MD5 da samplesheet"}
        for f in data.files if f.md5 and checked[f.path]["md5"] not in (None, f.md5)
    ]
    if problems:
        return _record(ws, run, "fetch", key, "not_done", problems=problems), None
    return _do(ws, run, "fetch", key, lambda: run_fetch(ws, run, inspected=checked)["state"])


def _finished_pipeline(entries: list[dict], run: str) -> str | None:
    """Hash of the event that ended the last pipeline of a run, or None while it is not over."""
    end = None
    for e in entries:
        data = e.get("data") or {}
        if data.get("run") != run:
            continue
        if e["event"] == "run_completed" and data.get("result") == "PROCESSING":
            end = e["hash"]
        elif e["event"] == "environment" or (e["event"] == "state_change" and data.get("to") == "PROCESSING"):
            end = None  # the pipeline started again, or the researcher sent the run back here
    return end


def _collect_numbers(ws: Workspace, run: str, last: dict | None, entries: list[dict],
                     say: Say) -> tuple[dict | None, str | None]:
    end = _finished_pipeline(entries, run)
    if end is None:
        return None, "nenhum fim de pipeline no ledger depois da última entrada em PROCESSING"
    key = f"{end} {signature(ws.rules_file)}"
    if last and last["action"] == "measure" and last["key"] == key and last["result"] == "not_done":
        return None, None
    say(f"{run}: coletando os números")
    done, wait = _do(ws, run, "measure", key, lambda: measure_run(ws, run)["state"])
    messages = pipeline_warnings(ws.root / "runs" / run)["messages"]
    if done and messages:
        say(f"{run}: o pipeline escreveu {len(messages)} avisos; para ler: amplisentinel steps {run}")
    return done, wait


def _follow_runs(ws: Workspace, cfg, runs: dict, status: dict, settling: dict, waiting: dict, say: Say) -> tuple:
    actions = dict(status.get("actions") or {})
    waits: dict[str, str] = {}
    problems: list[dict] = []
    states = ws.state.all()
    entries: list[dict] | None = None
    for run, rc in runs.items():
        state = states.get(run)
        last = actions.get(run)
        done = wait = None
        try:
            if state is None:
                wait = "a corrida ainda não foi registrada com `amplisentinel init`"
            elif state in ("PENDING", "FETCHING") and rc.samplesheet and "fetch" in cfg.auto:
                if not _busy(ws, run):
                    done, wait = _check_own_files(ws, run, rc, last, settling, waiting, say)
            elif state == "PROCESSING" and "measure" in cfg.auto and not _busy(ws, run):
                entries = ws.ledger.entries() if entries is None else entries
                done, wait = _collect_numbers(ws, run, last, entries, say)
        except EXPECTED as exc:
            problems.append({"run": run, "reason": str(exc)})
        if done:
            actions[run] = done
            say(f"{run}: {action_text(done)}")
        if wait:
            waits[run] = wait
    return {r: a for r, a in actions.items() if r in runs}, waits, problems


def action_text(done: dict[str, Any]) -> str:
    what = {"fetch": "arquivos conferidos", "measure": "números coletados"}[done["action"]]
    if done["result"] != "not_done":
        return f"{what}, estado {done['result']}"
    first = done["problems"][0]
    where = f"{first['file']}: " if first.get("file") else ""
    more = f" (e mais {len(done['problems']) - 1})" if len(done["problems"]) > 1 else ""
    return f"não concluído. {where}{first['reason']}{more}"


# Passes ----------------------------------------------------------------------


def one_pass(ws: Workspace, *, act: bool = True, say: Say = lambda text: None) -> dict[str, Any]:
    """Look once. Returns the status that is also written to `.amplisentinel/watch/status.json`."""
    status = load_status(ws)
    settling = status.get("settling") or {}
    cfg = load_config(ws)
    runs = ws.runs()
    started = time.monotonic()
    counts, waiting, problems, others = _update_files(ws, cfg, runs, settling)
    scan_seconds = time.monotonic() - started
    if any(counts.values()):
        say(f"arquivos: {counts['added']} novos, {counts['changed']} mudaram, "
            f"{counts['no_longer_listed']} saíram da lista")
    actions, waits = status.get("actions") or {}, {}
    if act and cfg.folders:
        actions, waits, more = _follow_runs(ws, cfg, runs, status, settling, waiting, say)
        problems += more
    for p in problems:
        if p not in (status.get("problems") or []):
            say(problem_text(p))
    status = {
        "last_pass_at": utc_iso(),
        "scan_seconds": round(scan_seconds, 3),
        "changes": counts,
        "settling": waiting,
        "files_of_other_types": others,
        "actions": actions,
        "waiting": waits,
        "problems": problems,
        "automatic": list(cfg.auto) if act else [],
    }
    write_json_atomic(status_path(ws), status)
    return status


def problem_text(p: dict[str, Any]) -> str:
    where = p.get("file") or p.get("folder") or p.get("run")
    return f"{where}: {p['reason']}" if where else p["reason"]


class AlreadyWatching(Exception):
    """Another process watches this workspace."""


def look_once(ws: Workspace, *, act: bool = True, say: Say = lambda text: None,
              settle: float = SETTLE_SECONDS) -> dict[str, Any]:
    """One complete look: a second pass follows when files were seen for the first time."""
    with try_lock(lock_path(ws), WAIT_SECONDS) as free:
        if not free:
            raise AlreadyWatching("já existe um vigia ligado neste projeto")
        status = one_pass(ws, act=act, say=say)
        if status["settling"]:
            time.sleep(settle)
            status = one_pass(ws, act=act, say=say)
        return status


def _pause(ws: Workspace, stop: threading.Event, seconds: float) -> None:
    """Wait, but not longer than a moment after the researcher adds or removes a folder."""
    before = signature(config_path(ws))
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0 and not stop.wait(min(left, 2.0)):
        if signature(config_path(ws)) != before:
            return


def keep_watching(ws: Workspace, stop: threading.Event, *, act: bool = True, interval: int | None = None,
                  say: Say = lambda text: None, settle: float = SETTLE_SECONDS) -> None:
    """Look again and again until `stop` is set. Without declared folders it waits and writes nothing."""
    with try_lock(lock_path(ws), WAIT_SECONDS) as free:
        if not free:
            raise AlreadyWatching("já existe um vigia ligado neste projeto")
        last_error = None
        while not stop.is_set():
            pause = float(interval or 60)
            try:
                cfg = load_config(ws)
                pause = float(interval or cfg.interval)
                if cfg.folders or load_inventory(ws):
                    status = one_pass(ws, act=act, say=say)
                    if status["settling"]:
                        # Reading a very large folder should not become the only thing it does.
                        pause = min(pause, max(settle, 4 * status["scan_seconds"]))
                last_error = None
            except Exception as exc:  # noqa: BLE001 (a file being edited must not end the watcher)
                text = f"{type(exc).__name__}: {exc}"
                if text != last_error:
                    say(text)
                last_error = text
            _pause(ws, stop, pause)


# Report ----------------------------------------------------------------------


def is_watching(ws: Workspace) -> bool:
    if not lock_path(ws).exists():
        return False
    with try_lock(lock_path(ws)) as free:
        return not free


def watch_report(ws: Workspace) -> dict[str, Any]:
    """What is watched, the last pass and the files by run. Reads only."""
    cfg = load_config(ws)
    status = load_status(ws)
    files = load_inventory(ws)
    runs = ws.runs()
    states = ws.state.all()
    by_run: dict[str, Any] = {}
    for run in runs:
        own = [f for f in files if run == f["run"] or run in f["other_runs"]]
        action = (status.get("actions") or {}).get(run)
        by_run[run] = {
            "state": states.get(run),
            "files": len(own),
            "bytes": sum(f["bytes"] for f in own),
            "kinds": dict(sorted(Counter(f["kind"] for f in own).items())),
            "last_action": {k: v for k, v in action.items() if k != "key"} if action else None,
            "waiting_for": (status.get("waiting") or {}).get(run),
        }
    recent = sorted(files, key=lambda f: (f["seen_at"], f["path"]), reverse=True)[:RECENT]
    return {
        "workspace": ws.name,
        "watching_now": is_watching(ws),
        "folders": [{"path": str(f.path), "run": f.run} for f in cfg.folders],
        "interval_seconds": cfg.interval,
        "automatic": list(cfg.auto),
        "last_pass_at": status.get("last_pass_at"),
        "files": len(files),
        "files_without_run": sum(f["run"] is None for f in files),
        "files_still_changing": len(status.get("settling") or {}),
        "files_of_other_types": status.get("files_of_other_types"),
        "runs": by_run,
        "recent_files": [{**{k: f[k] for k in ("path", "kind", "run", "run_from", "other_runs", "sample", "mate",
                                              "bytes", "seen_at", "note")},
                          "made_by": (f["qiime2"] or {}).get("made_by"),
                          "step": _step_of(f, runs)} for f in recent],
        "problems": status.get("problems") or [],
        "sources": [_source(p) for p in (config_path(ws), status_path(ws), inventory_path(ws), table_path(ws))],
    }


KIND_NAMES = {"fastq": "FASTQ", "qiime2": "do QIIME 2", "table": "de tabela", "profile": "de perfil de espécies",
              "sequences": "de sequências", "tree": "de árvore", "alignment": "de alinhamento"}
RUN_FROM = {"samplesheet": "pela samplesheet", "runs.yaml": "por config/runs.yaml",
            "accessions": "pelo código de acesso", "watch": "pela pasta indicada", "folder name": "pelo nome da pasta"}


def size_text(n: int) -> str:
    value = float(n)
    for unit in ("B", "kB", "MB", "GB"):
        if value < 1000:
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1000
    return f"{value:.1f} TB"


def kinds_text(kinds: dict[str, int]) -> str:
    return ", ".join(f"{n} {KIND_NAMES[k]}" for k, n in kinds.items()) or "nenhum arquivo"


def local_time(iso: str | None) -> str:
    """Time of a record in the clock of this computer. The records themselves are in UTC."""
    return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d %H:%M:%S") if iso else "nenhuma"


def file_text(f: dict[str, Any]) -> str:
    """What one file is, in one line."""
    parts = [f"arquivo {KIND_NAMES[f['kind']]}"]
    if f["made_by"]:
        parts.append(f"feito por {f['made_by']}")
    if f["sample"]:
        parts.append(f"amostra {f['sample']}" + (f" {f['mate']}" if f["mate"] else ""))
    parts.append(f"corrida {f['run']} ({RUN_FROM[f['run_from']]})" if f["run"] else "sem corrida")
    if f["other_runs"]:
        parts.append(f"também em {', '.join(f['other_runs'])}")
    if f["note"]:
        parts.append(f["note"])
    return ", ".join(parts)


def render_report(data: dict[str, Any]) -> str:
    on = "ligado" if data["watching_now"] else "desligado"
    out = [f"vigia {on}   última olhada: {local_time(data['last_pass_at'])}", "", "PASTAS"]
    out += [f"  {f['path']}" + (f"  corrida {f['run']}" if f["run"] else "") for f in data["folders"]] or ["  nenhuma"]
    out += ["", "CORRIDAS"]
    for run, r in data["runs"].items():
        out.append(f"  {run}  {r['state'] or 'não registrada'}  {kinds_text(r['kinds'])}  {size_text(r['bytes'])}")
        if r["last_action"]:
            out.append(f"    {local_time(r['last_action']['at'])}  {action_text(r['last_action'])}")
        if r["waiting_for"]:
            out.append(f"    à espera: {r['waiting_for']}")
    out.append(f"  arquivos sem corrida: {data['files_without_run']}")
    if data["files_still_changing"]:
        out.append(f"  ainda mudando ou recém-chegados: {data['files_still_changing']} arquivos")
    if data["recent_files"]:
        out += ["", "ÚLTIMOS ARQUIVOS VISTOS"]
        out += [f"  {f['path']}\n    {file_text(f)}" for f in data["recent_files"]]
    if data["problems"]:
        out += ["", "PROBLEMAS"] + [f"  {problem_text(p)}" for p in data["problems"]]
    out += [""] + [f"fonte: {s['path']} (sha256 {s['sha256'][:12]})" for s in data["sources"] if s.get("sha256")]
    return "\n".join(out)
