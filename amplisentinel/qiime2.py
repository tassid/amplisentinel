"""What a QIIME 2 file (`.qza` or `.qzv`) says about itself.

Both are ZIP files. QIIME 2 writes in them the type, the identifier (UUID), the
command that made the file with its parameters, and the same record for every
file used before it. Only these records are read, never the data, and nothing is
extracted to disk.
"""

from __future__ import annotations

import re
import zipfile
import zlib
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml

MAX_RECORD_BYTES = 4 * 1024 * 1024
MAX_HISTORY = 500
MAX_VALUE = 200
IMPORT = "tools import"
ACTION_RE = re.compile(r"^[^/]+/provenance/(artifacts/[^/]+/)?action/action\.yaml$")


class RecordError(Exception):
    """A record inside the file is missing, too large or not readable."""


class _Loader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    """Safe YAML loader that reads the tags of QIIME 2 (`!ref`, `!cite`, `!metadata`) as plain values."""


def _plain(loader: Any, _suffix: str, node: yaml.Node) -> Any:
    if isinstance(node, yaml.ScalarNode):
        return loader.construct_scalar(node)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_mapping(node, deep=True)


_Loader.add_multi_constructor("!", _plain)


def _record(zf: zipfile.ZipFile, name: str) -> dict[str, Any]:
    info = zf.getinfo(name)
    if info.file_size > MAX_RECORD_BYTES:
        raise RecordError(f"registro com {info.file_size} bytes: {name}")
    data = yaml.load(zf.read(info).decode("utf-8"), Loader=_Loader)
    if not isinstance(data, dict):
        raise RecordError(f"registro ilegível: {name}")
    return data


def _text(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    text = str(value)
    return text if len(text) <= MAX_VALUE else text[:MAX_VALUE] + "..."


def command_of(record: dict[str, Any]) -> tuple[str | None, str | None]:
    """(`dada2 denoise-paired`, `dada2`): the command as typed after `qiime`, and its plugin."""
    action = record.get("action")
    if not isinstance(action, dict):
        return None, None
    if action.get("type") == "import":
        return IMPORT, None
    plugin, name = action.get("plugin"), action.get("action")
    if not isinstance(plugin, str) or not isinstance(name, str):
        return None, None
    plugin = plugin.rsplit(":", 1)[-1]
    return f"{plugin.replace('_', '-')} {name.replace('_', '-')}", plugin


def read_qiime2_file(path: Path) -> dict[str, Any]:
    """Records of one file. `problem` holds the reason when it cannot be read."""
    out: dict[str, Any] = {"type": None, "uuid": None, "made_by": None, "plugin_version": None,
                           "ended_at": None, "parameters": {}, "history": [], "problem": None}
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            top = [n for n in names if n.count("/") == 1 and n.endswith("/metadata.yaml")]
            if len(top) != 1:
                raise RecordError("falta metadata.yaml")
            meta = _record(zf, top[0])
            out["type"], out["uuid"] = _text(meta.get("type")), _text(meta.get("uuid"))
            history: set[str] = set()
            own = top[0].split("/", 1)[0] + "/provenance/action/action.yaml"
            for name in [n for n in names if ACTION_RE.match(n)][:MAX_HISTORY]:
                record = _record(zf, name)
                command, plugin = command_of(record)
                if name != own:
                    if command == IMPORT:  # an import can be sequences or a reference database
                        kind = _record(zf, name[: -len("action/action.yaml")] + "metadata.yaml").get("type")
                        command = f"{IMPORT} {_text(kind)}"
                    if command:
                        history.add(command)
                    continue
                if command == IMPORT:
                    command = f"{IMPORT} {out['type']}"
                out["made_by"] = command
                plugins = (record.get("environment") or {}).get("plugins") or {}
                out["plugin_version"] = _text((plugins.get(plugin) or {}).get("version")) if plugin else None
                out["ended_at"] = _text(((record.get("execution") or {}).get("runtime") or {}).get("end"))
                for item in (record.get("action") or {}).get("parameters") or []:
                    if isinstance(item, dict):
                        out["parameters"].update({str(k): _text(v) for k, v in item.items()})
            out["history"] = sorted(history)
    except (OSError, zipfile.BadZipFile, zlib.error, yaml.YAMLError, RecordError, ValueError, KeyError,
            AttributeError, RuntimeError, NotImplementedError, EOFError) as exc:
        out["problem"] = f"não é um arquivo QIIME 2 legível: {type(exc).__name__}: {exc}"
    return out
