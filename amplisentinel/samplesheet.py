"""The researcher's own sequencing files, declared in a sample sheet.

A run in config/runs.yaml points to a TSV or CSV file with `samplesheet`. Each
row is one sample (or one lane of a sample) and has these columns:

- `sample`: name of the sample (required);
- file columns: `fastq_1`, `fastq_2`, and `file_<name>` for any other input file
  of the pipeline, such as `file_long_reads`. At least one is required;
- `md5_1`, `md5_2`, `md5_<name>`: MD5 given by the sequencing centre (optional);
- any other column is kept as text and can be used in `pipeline.columns`.

A relative path starts at the folder of the sample sheet. The files are read
where they are. AmpliSentinel never copies, moves, renames or deletes them.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FILE_COLUMN_RE = re.compile(r"^(fastq_[12]|file_[A-Za-z][A-Za-z0-9_]*)$")
MD5_RE = re.compile(r"^[0-9a-f]{32}$")
CHUNK = 1024 * 1024
RESERVED_COLUMNS = ("run", "workspace")


class SamplesheetError(Exception):
    """The sample sheet cannot be used. The message names the line and the problem."""


@dataclass(frozen=True)
class OwnFile:
    sample: str
    column: str
    path: Path
    md5: str | None


@dataclass(frozen=True)
class OwnData:
    path: Path
    sha256: str
    file_columns: tuple[str, ...]
    rows: tuple[dict[str, str], ...]  # file columns hold absolute paths, empty when absent
    files: tuple[OwnFile, ...]


def _md5_column(column: str) -> str:
    return "md5_" + column.split("_", 1)[1]


def resolve_path(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def _refuse_managed_folder(root: Path, path: Path, where: str) -> None:
    """Files inside runs/ belong to AmpliSentinel, and `clean` deletes part of them."""
    managed = (root / "runs").resolve()
    for candidate in (path.absolute(), path.resolve()):
        if candidate.is_relative_to(managed) or candidate.is_relative_to((root / "runs").absolute()):
            raise SamplesheetError(
                f"{where}: {path} está dentro de {managed}, pasta que o `clean` apaga em parte; "
                "os originais precisam ficar fora dela"
            )


def read_samplesheet(root: Path, value: str) -> OwnData:
    """Read and check the sample sheet. The sequencing files are not opened here."""
    path = resolve_path(root, value)
    if not path.is_file():
        raise SamplesheetError(f"samplesheet não encontrada: {path}")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SamplesheetError(f"{path}: não é texto UTF-8 ({exc})") from None
    lines = text.splitlines()
    if not lines:
        raise SamplesheetError(f"{path}: arquivo vazio")
    reader = csv.reader(lines, delimiter="\t" if "\t" in lines[0] else ",")
    try:
        table = [(reader.line_num, [c.strip() for c in cells]) for cells in reader]
    except csv.Error as exc:
        raise SamplesheetError(f"{path}: {exc}") from None

    header = table[0][1]
    if "" in header or len(set(header)) != len(header):
        raise SamplesheetError(f"{path}: cabeçalho com coluna sem nome ou repetida: {header}")
    file_columns = tuple(c for c in header if FILE_COLUMN_RE.match(c))
    if "sample" not in header or not file_columns:
        raise SamplesheetError(
            f"{path}: o cabeçalho precisa ter 'sample' e uma coluna de arquivo "
            f"(fastq_1, fastq_2 ou file_<nome>); lido: {header}"
        )
    reserved = [c for c in header if c in RESERVED_COLUMNS]
    if reserved:
        raise SamplesheetError(f"{path}: nome de coluna reservado: {reserved}")
    md5_columns = {_md5_column(c): c for c in file_columns}
    orphan = [c for c in header if re.match(r"^(fastq|file|md5)_", c) and c not in file_columns and c not in md5_columns]
    if orphan:
        raise SamplesheetError(
            f"{path}: coluna sem uso {orphan}; arquivos em fastq_1, fastq_2 ou file_<nome>, "
            "com o MD5 em md5_1, md5_2 ou md5_<nome>"
        )

    rows: list[dict[str, str]] = []
    files: list[OwnFile] = []
    fastq_seen: dict[Path, int] = {}
    md5_seen: dict[Path, str] = {}
    for line_no, cells in table[1:]:
        if not any(cells):
            continue
        where = f"{path} linha {line_no}"
        if len(cells) != len(header):
            raise SamplesheetError(f"{where}: {len(cells)} colunas; o cabeçalho tem {len(header)}")
        row = dict(zip(header, cells))
        if not row["sample"]:
            raise SamplesheetError(f"{where}: 'sample' vazio")
        present = [c for c in file_columns if row[c]]
        if not present:
            raise SamplesheetError(f"{where}: nenhum arquivo declarado")
        if "fastq_2" in present and "fastq_1" not in present:
            raise SamplesheetError(f"{where}: fastq_2 sem fastq_1")
        for column in present:
            file_path = resolve_path(path.parent, row[column])
            _refuse_managed_folder(root, file_path, where)
            real = file_path.resolve()
            if column.startswith("fastq_"):
                if real in fastq_seen:
                    raise SamplesheetError(f"{where}: {file_path} já aparece na linha {fastq_seen[real]}")
                fastq_seen[real] = line_no
            md5 = row.get(_md5_column(column), "").lower() or None
            if md5 is not None:
                if not MD5_RE.match(md5):
                    raise SamplesheetError(f"{where}: {_md5_column(column)} não é um MD5 de 32 caracteres: {md5}")
                if md5_seen.setdefault(real, md5) != md5:
                    raise SamplesheetError(f"{where}: {file_path} tem dois MD5 declarados diferentes")
            files.append(OwnFile(row["sample"], column, file_path.absolute(), md5))
            row[column] = str(file_path.absolute())
        rows.append(row)
    if not rows:
        raise SamplesheetError(f"{path}: nenhuma amostra depois do cabeçalho")
    return OwnData(path, hashlib.sha256(raw).hexdigest(), file_columns, tuple(rows), tuple(files))


def inspect_file(path: Path) -> dict[str, Any]:
    """Size and MD5 of one file. A .gz file is also decompressed to its end.

    `problem` is None, or the reason why the file cannot be used. Failures are
    returned, not raised, so one bad file does not hide the others.
    """
    out: dict[str, Any] = {"bytes": None, "md5": None, "problem": None}
    if not path.is_file():
        out["problem"] = "arquivo não encontrado"
        return out
    md5 = hashlib.md5(usedforsecurity=False)
    size = 0
    is_gzip = path.name.lower().endswith(".gz")
    try:
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(CHUNK), b""):
                md5.update(chunk)
                size += len(chunk)
        if is_gzip and size:
            with gzip.open(path, "rb") as gz:
                while gz.read(CHUNK):
                    pass
    except (EOFError, gzip.BadGzipFile, zlib.error) as exc:
        out["problem"] = f"gzip incompleto ou corrompido: {type(exc).__name__}: {exc}"
    except OSError as exc:
        out["problem"] = f"falha de leitura: {type(exc).__name__}: {exc}"
        return out
    out["bytes"], out["md5"] = size, md5.hexdigest()
    if size == 0:
        out["problem"] = "arquivo vazio"
    return out


def rows_now(root: Path, value: str, manifest: dict[str, Any]) -> list[dict[str, str]]:
    """Rows checked by `fetch`, with the paths of today: the project folder may have a new name or place."""
    data = _same_sheet(root, value, manifest)
    return list(data.rows) if data else list(manifest.get("rows") or [])


def _same_sheet(root: Path, value: str, manifest: dict[str, Any]) -> OwnData | None:
    """The sample sheet read again, when its content is still the one `fetch` checked."""
    try:
        data = read_samplesheet(root, value)
    except SamplesheetError:
        return None
    recorded = (manifest.get("samplesheet") or {}).get("sha256")
    same = data.sha256 == recorded and len(data.files) == len(manifest.get("files") or [])
    return data if same else None


def changed_since_fetch(root: Path, value: str, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Differences between the files checked by `fetch` and the files as they are now."""
    sheet = resolve_path(root, value)
    recorded = (manifest.get("samplesheet") or {}).get("sha256")
    now = hashlib.sha256(sheet.read_bytes()).hexdigest() if sheet.is_file() else None
    if now != recorded:
        return [{"file": str(sheet), "reason": "samplesheet diferente da conferida pelo fetch",
                 "expected": recorded, "obtained": now}]
    problems: list[dict[str, Any]] = []
    seen: set[str] = set()
    data = _same_sheet(root, value, manifest)
    for i, entry in enumerate(manifest.get("files") or []):
        location = str(data.files[i].path) if data else entry["location"]
        if location in seen:
            continue
        seen.add(location)
        path = Path(location)
        if not path.is_file():
            problems.append({"file": location, "reason": "arquivo não encontrado",
                             "expected": entry["md5_obtained"], "obtained": None})
            continue
        digest = hashlib.md5(usedforsecurity=False)
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(CHUNK), b""):
                digest.update(chunk)
        if digest.hexdigest() != entry["md5_obtained"]:
            problems.append({"file": location, "reason": "MD5 diferente do conferido pelo fetch",
                             "expected": entry["md5_obtained"], "obtained": digest.hexdigest()})
    return problems


def own_fastq_files(root: Path, value: str) -> dict[Path, str]:
    """FASTQ files of the sample sheet and their mate (R1, R2 or SE), from the column they are in."""
    data = read_samplesheet(root, value)
    out: dict[Path, str] = {}
    for row in data.rows:
        if row.get("fastq_1"):
            out[Path(row["fastq_1"])] = "R1" if row.get("fastq_2") else "SE"
        if row.get("fastq_2"):
            out[Path(row["fastq_2"])] = "R2"
    return dict(sorted(out.items()))
