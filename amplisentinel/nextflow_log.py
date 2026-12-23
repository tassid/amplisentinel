"""Warnings and errors that a pipeline wrote about its own run, word for word, from the Nextflow log.

nf-core pipelines use the warnings to say what they chose when a parameter was left out, such as the DADA2
cut positions. The errors name the step that stopped: Nextflow writes them in its log, and the terminal
output of a stopped run often has none. The text is the pipeline's, never this program's: nothing here
ranks or explains it.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .common import sha256_file

# Dec-23 01:15:09.998 [Actor Thread 3] WARN  nextflow.Nextflow - text, which can go on for several lines
_ENTRY = re.compile(r"^[A-Z][a-z]{2}-\d{2} (\d{2}:\d{2}:\d{2})\.\d{3} \[.*?\] ([A-Z]+)\s+(\S+) - (.*)$")
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# `log.warn` inside a pipeline. The other loggers are Nextflow talking about itself (dashboard port, cache).
_PIPELINE_LOGGERS = ("nextflow.Nextflow", "nextflow.script.BaseScript")

# A step that failed while the pipeline went on without its result. The run still ends well, and Nextflow
# writes this line at the level of its everyday messages.
_IGNORED = "-- Error is ignored"

# Parts of an error that are not the error: the script of the step, the place in Nextflow's own code, a hint.
_SCRIPT_START = "Command executed"
_SCRIPT_END = re.compile(r"^(Command exit status|Command output|Command error|Command wrapper|Work dir|Container):")
_CODE_PLACE = re.compile(r"^\s+(at \S+\(|\.\.\. \d+ (more|common frames omitted))")


def newest_log(run_dir: Path) -> Path | None:
    """Log of the last execution. The name carries the UTC time, so the names sort by time."""
    logs = sorted(run_dir.glob("*/nextflow-*.log"), key=lambda p: p.name)
    return logs[-1] if logs else None


def _messages(path: Path, level: str, loggers: tuple[str, ...] | None, also: str | None = None) -> list[dict[str, Any]]:
    """[{"at", "lines"}] of one level, in the order of the log, and of every line that ends with `also`."""
    found: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = _ANSI.sub("", raw.rstrip("\n"))
            entry = _ENTRY.match(line)
            if entry is None:
                if current is not None:
                    current["lines"].append(line)
                continue
            at, entry_level, logger, text = entry.groups()
            current = None
            wanted = entry_level == level and (loggers is None or logger in loggers)
            if wanted or (also is not None and text.rstrip().endswith(also)):
                current = {"at": at, "lines": [text]}
                found.append(current)
    return found


def _once(found: list[dict[str, Any]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in found:
        text = "\n".join(item["lines"]).strip()
        if text and text not in seen:
            seen.add(text)
            out.append({"at": item["at"], "text": text})
    return out


def warnings_in(path: Path) -> list[dict[str, str]]:
    """[{"at": local time in the log, "text": literal message}], repeated messages once.

    The steps that failed and were ignored are among them.
    """
    return _once(_messages(path, "WARN", _PIPELINE_LOGGERS, also=_IGNORED))


def _error_lines(lines: list[str]) -> list[str]:
    out: list[str] = []
    in_script = False
    for line in lines:
        if line.startswith("Tip: "):
            break
        if line.startswith(_SCRIPT_START):
            in_script = True
        elif in_script and _SCRIPT_END.match(line):
            in_script = False
        if in_script or line == "@unknown" or _CODE_PLACE.match(line) or (not line.strip() and out and not out[-1]):
            continue
        out.append(line.rstrip())
    return out


def errors_in(path: Path) -> list[dict[str, str]]:
    """The same for errors. The script of the step is left out: it is in the work dir that the error names."""
    return _once([{**m, "lines": _error_lines(m["lines"])} for m in _messages(path, "ERROR", None)])


def pipeline_errors(run_dir: Path) -> dict[str, Any]:
    """Errors of the last execution and the log they come from. No log: nothing to report."""
    log = newest_log(run_dir)
    if log is None:
        return {"messages": [], "source": None}
    return {"messages": errors_in(log), "source": {"path": str(log), "sha256": sha256_file(log)}}


def pipeline_warnings(run_dir: Path) -> dict[str, Any]:
    """Warnings of the last execution and the log they come from. No log: nothing to report."""
    log = newest_log(run_dir)
    if log is None:
        return {"messages": [], "source": None}
    return {"messages": warnings_in(log), "source": {"path": str(log), "sha256": sha256_file(log)}}
