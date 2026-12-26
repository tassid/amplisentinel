"""Folders that `amplisentinel watch` looks at, and what each file in them is.

The researcher declares the folders. Nothing outside them is listed, links to
folders are not followed, and no file is ever moved, renamed, changed or
deleted. The declaration stays in `.amplisentinel/watch/config.yaml`, which Git
ignores and `bundle` leaves out, because folder names can be private.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import stat
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .common import input_file_error_message, sha256_file, write_text_atomic
from .fastq_names import split_mate
from .inventory import read_accessions
from .qiime2 import read_qiime2_file
from .runs import ConfigError, RunConfig
from .samplesheet import SamplesheetError, read_samplesheet, resolve_path
from .workspace import Workspace

ACTIONS = ("fetch", "measure")
DEFAULT_INTERVAL = 60
MIN_INTERVAL = 5
MAX_FILES = 50_000
CONFIG_KEYS = ("folders", "interval_seconds", "auto")
FOLDER_KEYS = ("folder", "run")
CLOUD_ONLY = 0x40000000  # macOS SF_DATALESS: the content is only in iCloud or another cloud drive

KINDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("fastq", (".fastq.gz", ".fq.gz", ".fastq", ".fq")),
    ("qiime2", (".qza", ".qzv")),
    ("profile", (".kraken2.report.txt", ".kraken2.report_bracken.txt", ".kreport", ".kreport.txt", ".metaphlan_profile.txt")),
    ("table", (".tsv", ".csv", ".biom", ".xlsx", ".xls")),
    ("sequences", (".fasta.gz", ".fa.gz", ".fna.gz", ".fasta", ".fa", ".fna", ".faa", ".faa.gz")),
    ("tree", (".nwk", ".tree", ".tre")),
    ("alignment", (".bam", ".cram", ".sam")),
)
ACCESSION_RE = re.compile(r"^([SED]RR\d+)")


@dataclass(frozen=True)
class Folder:
    path: Path
    run: str | None = None


@dataclass(frozen=True)
class WatchConfig:
    folders: tuple[Folder, ...] = ()
    interval: int = DEFAULT_INTERVAL
    auto: tuple[str, ...] = ACTIONS


@dataclass
class Scan:
    files: dict[str, dict[str, Any]] = field(default_factory=dict)
    problems: list[dict[str, Any]] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)  # folders whose files stay in the list as they were
    other_files: int = 0


def watch_dir(ws: Workspace) -> Path:
    return ws.home / "watch"


def config_path(ws: Workspace) -> Path:
    return watch_dir(ws) / "config.yaml"


def inventory_path(ws: Workspace) -> Path:
    return watch_dir(ws) / "inventory.json"


def table_path(ws: Workspace) -> Path:
    return watch_dir(ws) / "inventory.tsv"


# Configuration ---------------------------------------------------------------


def check_interval(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < MIN_INTERVAL:
        raise ConfigError(f"intervalo do vigia: esperado inteiro maior ou igual a {MIN_INTERVAL} segundos")
    return value


def refused_folder(ws: Workspace, folder: Path) -> str | None:
    """Reason why a folder cannot be watched, or None. Does not need the folder to exist."""
    real, home = folder.resolve(), Path.home().resolve()
    if home == real or home.is_relative_to(real):
        return "é a pasta pessoal inteira ou contém ela; indique uma pasta dentro dela"
    for own in (ws.home.resolve(), (ws.root / "runs").resolve()):
        if real.is_relative_to(own):
            return "é uma pasta que o próprio AmpliSentinel escreve"
    return None


def load_config(ws: Workspace) -> WatchConfig:
    path = config_path(ws)
    if not path.exists():
        return WatchConfig()
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"{path}: {exc}") from None
    if not isinstance(data, dict) or not isinstance(data.get("folders") or [], list):
        raise ConfigError(f"{path}: esperado um mapa com a lista 'folders'")
    unknown = sorted(str(k) for k in data if k not in CONFIG_KEYS)
    if unknown:
        raise ConfigError(f"{path}: chave desconhecida {unknown}; aceitas: {', '.join(CONFIG_KEYS)}")
    folders = []
    for item in data.get("folders") or []:
        if not isinstance(item, dict) or not isinstance(item.get("folder"), str) or not item["folder"] or set(item) - set(FOLDER_KEYS):
            raise ConfigError(f"{path}: cada item de 'folders' tem 'folder' e, se quiser, 'run'; lido: {item!r}")
        if item.get("run") is not None and not isinstance(item["run"], str):
            raise ConfigError(f"{path}: 'run' precisa ser texto; lido: {item['run']!r}")
        folder = resolve_path(ws.root, item["folder"])
        reason = refused_folder(ws, folder)
        if reason:
            raise ConfigError(f"{path}: {folder} {reason}")
        folders.append(Folder(folder, item.get("run")))
    auto = data.get("auto", list(ACTIONS))
    if not isinstance(auto, list) or any(a not in ACTIONS for a in auto):
        raise ConfigError(f"{path}: 'auto' é uma lista com {', '.join(ACTIONS)}; lido: {auto!r}")
    return WatchConfig(tuple(folders), check_interval(data.get("interval_seconds", DEFAULT_INTERVAL)), tuple(auto))


def _portable(ws: Workspace, folder: Path) -> str:
    """A folder inside the project is written from the project folder, which can then be renamed or moved."""
    return str(folder.relative_to(ws.root)) if folder.is_relative_to(ws.root) else str(folder)


def _save_config(ws: Workspace, cfg: WatchConfig) -> None:
    data = {
        "folders": [{"folder": _portable(ws, f.path), **({"run": f.run} if f.run else {})} for f in cfg.folders],
        "interval_seconds": cfg.interval,
        "auto": list(cfg.auto),
    }
    text = "# Written by `amplisentinel watch --add` and `--remove`.\n" + yaml.safe_dump(
        data, sort_keys=False, allow_unicode=True)
    digest = write_text_atomic(config_path(ws), text)
    ws.ledger.append("watch_config", {
        "folders": len(cfg.folders), "runs": sorted({f.run for f in cfg.folders if f.run}),
        "auto": list(cfg.auto), "config": {"path": str(config_path(ws)), "sha256": digest},
    })


def add_folder(ws: Workspace, value: str, run: str | None = None) -> WatchConfig:
    """Declare one folder. The same folder again changes its run."""
    cfg = load_config(ws)
    folder = Path(value).expanduser()
    if not value.strip() or not folder.is_dir():
        raise ConfigError(f"pasta não encontrada: {value}")
    folder = folder.resolve()
    reason = refused_folder(ws, folder)
    if reason:
        raise ConfigError(f"{folder} {reason}")
    if run is not None and run not in ws.runs():
        raise ConfigError(f"corrida {run} não está em config/runs.yaml")
    others = tuple(f for f in cfg.folders if f.path.resolve() != folder)
    cfg = replace(cfg, folders=(*others, Folder(folder, run)))
    _save_config(ws, cfg)
    return cfg


def remove_folder(ws: Workspace, value: str) -> WatchConfig:
    """Stop looking at one folder. The folder and its files stay as they are."""
    cfg = load_config(ws)
    folder = Path(value).expanduser()
    left = tuple(f for f in cfg.folders if f.path != folder and f.path.resolve() != folder.resolve())
    if len(left) == len(cfg.folders):
        raise ConfigError(f"a pasta não está na lista do vigia: {value}")
    cfg = replace(cfg, folders=left)
    _save_config(ws, cfg)
    return cfg


# Files -----------------------------------------------------------------------


def kind_of(name: str) -> str | None:
    low = name.lower()
    return next((kind for kind, endings in KINDS if low.endswith(endings)), None)


def signature(path: Path) -> list[int] | None:
    """Size and modification time, or None when there is no such file."""
    try:
        st = path.stat()
    except OSError:
        return None
    return [st.st_size, st.st_mtime_ns] if stat.S_ISREG(st.st_mode) else None


def scan(ws: Workspace, cfg: WatchConfig) -> Scan:
    """List the files of a known type in the declared folders. Opens no file."""
    out = Scan()
    skip = {ws.home.resolve(), (ws.root / "runs").resolve()}
    # The deepest folder wins, so a folder tied to a run can be inside a general one.
    for folder in sorted(cfg.folders, key=lambda f: len(f.path.resolve().parts), reverse=True):
        top = folder.path.resolve()

        def failed(exc: OSError, top: Path = top) -> None:
            where = str(exc.filename or top)
            out.unreadable.append(where)
            out.problems.append({"folder": where, "reason": f"{type(exc).__name__}: {exc.strerror or exc}"})

        if not top.is_dir():
            out.unreadable.append(str(top))
            out.problems.append({"folder": str(top), "reason": "pasta não encontrada"})
            continue
        for here, dirs, names in os.walk(top, onerror=failed, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and Path(here, d) not in skip)
            for name in sorted(names):
                if name.startswith("."):
                    continue
                kind = kind_of(name)
                path = os.path.join(here, name)
                if kind is None:
                    out.other_files += 1
                    continue
                if path in out.files:
                    continue
                try:
                    path.encode("utf-8")
                    st = os.stat(path)
                    link = os.path.islink(path)
                except (OSError, UnicodeEncodeError) as exc:
                    out.problems.append({"file": path.encode("utf-8", "replace").decode(), "reason":
                                         f"{type(exc).__name__}: {exc}".encode("utf-8", "replace").decode()})
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                if len(out.files) >= MAX_FILES:
                    out.unreadable += [str(f.path.resolve()) for f in cfg.folders]
                    out.problems.append({"folder": str(top), "reason":
                                         f"mais de {MAX_FILES} arquivos; os seguintes não foram listados"})
                    return out
                out.files[path] = {
                    "kind": kind, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "link": link,
                    "cloud_only": bool(getattr(st, "st_flags", 0) & CLOUD_ONLY),
                    "folder": str(top), "folder_run": folder.run,
                }
    return out


def _stem(name: str) -> str:
    low = name.lower()
    ending = max((e for _, endings in KINDS for e in endings if low.endswith(e)), key=len, default="")
    return name[: len(name) - len(ending)] if ending else name


def name_parts(name: str) -> tuple[str, str | None]:
    """Sample and mate (R1, R2, I1, I2) as the file name writes them. Only a reading of the name."""
    return split_mate(_stem(name))


def _same(path: str | Path) -> str:
    """One spelling per file: links resolved, and accents as macOS and Linux write them."""
    return unicodedata.normalize("NFC", os.path.realpath(path))


class Owners:
    """To which run a file belongs, and what says so."""

    def __init__(self, ws: Workspace, runs: dict[str, RunConfig]):
        self.runs = runs
        self.declared: dict[str, list[dict[str, Any]]] = {}
        self.accessions: dict[str, str] = {}
        self.problems: list[dict[str, Any]] = []
        for run, rc in runs.items():
            try:
                for table in filter(None, (rc.samplesheet, rc.metadata)):
                    self._declare(resolve_path(ws.root, table), run, "runs.yaml")
                if rc.samplesheet:
                    for f in read_samplesheet(ws.root, rc.samplesheet).files:
                        mate = {"fastq_1": "R1", "fastq_2": "R2"}.get(f.column)
                        self._declare(f.path, run, "samplesheet", f.sample, mate)
                elif rc.accessions and (ws.root / rc.accessions).is_file():
                    for acc in read_accessions(ws.root / rc.accessions):
                        self.accessions.setdefault(acc, run)
            except (SamplesheetError, OSError, UnicodeDecodeError) as exc:
                self.problems.append({"run": run, "reason": input_file_error_message(rc.accessions or run, exc)
                                      or str(exc)})

    def _declare(self, path: Path, run: str, source: str, sample: str | None = None, mate: str | None = None) -> None:
        """The first run that names a file owns it; the others stay in `other_runs`."""
        found = self.declared.setdefault(_same(path), [])
        if run not in [d["run"] for d in found]:
            found.append({"run": run, "run_from": source, "sample": sample, "mate": mate,
                          "sample_from": source if sample else None})

    def of(self, path: str, obs: dict[str, Any]) -> dict[str, Any]:
        """`run_from` names the source: the declaration, the accession, or a folder."""
        name = os.path.basename(path)
        out: dict[str, Any] = {"run": None, "run_from": None, "other_runs": [],
                               "sample": None, "mate": None, "sample_from": None}
        if obs["kind"] == "fastq":
            out["sample"], out["mate"] = name_parts(name)
            out["sample_from"] = "file name"
        declared = self.declared.get(_same(path))
        if declared:
            return {**declared[0], "other_runs": [d["run"] for d in declared[1:]]}
        acc = ACCESSION_RE.match(name)
        if acc and acc[1] in self.accessions:
            return {**out, "run": self.accessions[acc[1]], "run_from": "accessions"}
        if obs["folder_run"]:
            return {**out, "run": obs["folder_run"], "run_from": "watch"}
        parents = Path(path).relative_to(Path(obs["folder"]).parent).parts[:-1]
        named = next((p for p in reversed(parents) if p in self.runs), None)
        return {**out, "run": named, "run_from": "folder name" if named else None}


def describe(path: str, obs: dict[str, Any]) -> dict[str, Any]:
    """The entry of one file. Only QIIME 2 files are opened, to read their own records."""
    entry: dict[str, Any] = {
        "path": path,
        "kind": obs["kind"],
        "bytes": obs["bytes"],
        "mtime_ns": obs["mtime_ns"],
        "modified_at": datetime.fromtimestamp(obs["mtime_ns"] // 10**9, timezone.utc).isoformat(timespec="seconds"),
        "sha256": None,
        "qiime2": None,
        "note": None,
    }
    if obs["cloud_only"]:
        entry["note"] = "só na nuvem; o conteúdo não está neste computador"
    elif obs["kind"] == "qiime2" and obs["link"]:
        entry["note"] = "atalho para outro arquivo; conteúdo não lido"
    elif obs["kind"] == "qiime2":
        entry["qiime2"] = read_qiime2_file(Path(path))
        entry["note"] = entry["qiime2"].pop("problem")
        try:
            entry["sha256"] = sha256_file(Path(path))
        except OSError as exc:
            entry["note"] = f"{type(exc).__name__}: {exc}"
    return entry


def load_inventory(ws: Workspace) -> list[dict[str, Any]]:
    """Files of the last list, or nothing when `watch` never ran here."""
    path = inventory_path(ws)
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))["files"]


TSV_COLUMNS = ("run", "sample", "mate", "kind", "step", "made_by", "path", "bytes", "modified_at", "seen_at",
               "run_from", "other_runs", "sample_from", "uuid", "sha256", "note")


def render_tsv(files: Iterable[dict[str, Any]], steps_by_path: dict[str, str | None]) -> str:
    """The list as one table, ordered by run, sample and file."""
    buf = io.StringIO()
    out = csv.writer(buf, delimiter="\t", lineterminator="\n")
    out.writerow(TSV_COLUMNS)
    for f in sorted(files, key=lambda f: (f["run"] is None, f["run"] or "", f["sample"] or "", f["path"])):
        q2 = f["qiime2"] or {}
        row = {**f, "other_runs": ", ".join(f["other_runs"]), "step": steps_by_path.get(f["path"]), "made_by": q2.get("made_by"), "uuid": q2.get("uuid")}
        out.writerow(["" if row[c] is None else row[c] for c in TSV_COLUMNS])
    return buf.getvalue()
