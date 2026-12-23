"""Shared low-level utilities for hashing, atomic file writes, and MLflow logging."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .ledger import git_commit, replacing
from .workspace import Workspace

CHUNK = 1024 * 1024

_SAFE_PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def own_file(ws: Workspace, path: Path) -> Path:
    """The file of this project for a full path recorded before its folder was moved or copied.

    The one in the old place belongs to another project.
    """
    if path.is_relative_to(ws.root) or ws.home.name not in path.parts:
        return path
    inside = path.parts[len(path.parts) - path.parts[::-1].index(ws.home.name):]
    return ws.home.joinpath(*inside)


def space_in_folder(root: Path) -> str | None:
    """Notice for a project folder whose path has a space: every nf-core pipeline refuses such a path."""
    if not re.search(r"\s", str(root)):
        return None
    return (
        f"a pasta do projeto tem espaço no caminho: {root}; os pipelines nf-core não aceitam espaço "
        "(nem em pastas acima dela); com outro nome, por exemplo com _ no lugar do espaço, os registros do projeto continuam valendo"
    )


def require_finite(exc_cls: type[Exception] = ValueError, **values: object) -> None:
    """Refuse NaN or +/-inf in numeric parameters (also inside lists/tuples).

    NaN fails every comparison, so range checks such as ``x <= 0`` let it
    through; call this before them.
    """
    for name, value in values.items():
        items = value if isinstance(value, (list, tuple)) else [value]
        for v in items:
            if v is None or isinstance(v, bool):
                continue
            try:
                ok = math.isfinite(float(v))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                raise exc_cls(f"{name} precisa ser numérico: {v!r}") from None
            if not ok:
                raise exc_cls(f"{name} precisa ser um número finito: {v!r}")


def safe_prefix(prefix: str | None, exc_cls: type[Exception] = ValueError) -> str | None:
    """Validate an output prefix so artifacts never escape the metrics folder.

    Accepts 1 to 128 chars of letters, digits, '.', '_' or '-', starting with a
    letter or digit, and refuses '..', path separators and NUL bytes.
    """
    if prefix is None:
        return None
    if (
        not isinstance(prefix, str)
        or ".." in prefix
        or "/" in prefix
        or "\\" in prefix
        or "\x00" in prefix
        or not _SAFE_PREFIX_RE.match(prefix)
    ):
        raise exc_cls(
            f"prefix inválido: {prefix!r}; use apenas letras, números, '.', '_' ou '-' "
            "(sem '..', '/' ou '\\')"
        )
    return prefix


def input_file_error_message(path: Path | str, exc: BaseException) -> str | None:
    """Neutral refusal text for unreadable TSV input, or None for other errors.

    Covers files that are not UTF-8 (for example Latin-1 exports), empty files
    and rows with a different number of fields.
    """
    import pandas as pd

    if isinstance(exc, UnicodeDecodeError):
        magic = bytes(exc.object[:4])
        if magic == b"\x89HDF":
            return f"arquivo BIOM, não TSV; para converter: amplisentinel biom-convert --to-format tsv --input {path}"
        if magic == b"PK\x03\x04":
            return f"arquivo compactado (.qza ou .zip), não TSV; para extrair um .qza: amplisentinel qza-export --direction from-qza --input {path}"
        bad = exc.object[exc.start : exc.start + 1].hex() if exc.object else "?"
        return f"arquivo não está em UTF-8 (byte 0x{bad} na posição {exc.start}); codificação aceita: UTF-8: {path}"
    if isinstance(exc, pd.errors.EmptyDataError):
        return f"arquivo vazio: {path}"
    if isinstance(exc, pd.errors.ParserError):
        return f"arquivo TSV malformado ({str(exc).strip()}): {path}"
    return None


def read_tsv(path: Path, exc_cls: type[Exception] = ValueError, *, sep: str = "\t", **kwargs: Any):
    """``pd.read_csv(path, sep=sep, **kwargs)`` that raises ``exc_cls`` for unreadable input."""
    import pandas as pd

    try:
        return pd.read_csv(path, sep=sep, **kwargs)
    except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise exc_cls(input_file_error_message(path, exc)) from None


_SAMPLE_COLUMNS = ("sample", "ID", "sample_id", "sample-id")

# What pandas reads as an empty cell. In a label column only the empty cell is empty: `NA` can be a sample.
_EMPTY_CELLS = ("", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>",
                "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null")


def _open_text(path: Path, encoding: str = "utf-8-sig"):
    if path.suffix == ".gz":
        import gzip

        return gzip.open(path, "rt", encoding=encoding, newline="")
    return path.open(encoding=encoding, newline="")


def _comment_lines(path: Path) -> list[int]:
    """Lines that are not data: `# Constructed from biom file` above the header, and the ones that start
    with `#` below it (`#q2:types` and comments of QIIME 2). The header itself can start with `#`."""
    skip: list[int] = []
    header_seen = False
    with _open_text(path) as fh:
        for number, line in enumerate(fh):
            text = line.lstrip().lstrip('"')
            if not header_seen:
                if text.startswith("# Constructed from biom file"):
                    skip.append(number)
                elif text.strip():
                    header_seen = True
            elif text.startswith("#"):
                skip.append(number)
    return skip


def round_p(p: Any, digits: int = 6) -> Any:
    """Round a p or q value (number or array) for a file. A small one keeps ``digits`` significant digits.

    With a fixed number of decimals 1e-9 would be written as 0.0, a value that no test here gives.
    """
    if isinstance(p, (list, tuple)) or getattr(p, "ndim", 0):
        return [round_p(v, digits) for v in p]
    p = float(p)
    return round(p, digits) if not 0.0 < abs(p) < 1e-3 else float(f"{p:.{digits - 1}e}")


def column_separator(path: Path) -> str:
    """Comma for `.csv` and `.csv.gz`, tab for every other name."""
    return "," if path.name.lower().removesuffix(".gz").endswith(".csv") else "\t"


def round_value(value: float) -> float:
    """At least 4 decimals and 10 significant digits.

    With 4 decimals alone, 29.99996 reached a minimum of 30 in rules.yaml and 0.00004 became 0.
    """
    number = float(value)
    if number == 0 or not math.isfinite(number):
        return number
    return round(number, max(4, 9 - math.floor(math.log10(abs(number)))))


def read_labeled_tsv(
    path: Path, exc_cls: type[Exception] = ValueError, *, sep: str = "\t", index: bool = False, **kwargs: Any
):
    """``read_tsv`` for a table with sample or feature labels, which stay exactly as written.

    pandas alone reads the label ``007`` as the number 7 and the label ``NA`` as an empty cell, and then the
    sample no longer matches the other files. The first column and the usual sample columns are read as text here, and the
    comment lines of QIIME 2 and BIOM are skipped, so that a numeric column stays numeric.
    ``index=True`` turns the first column into the row index.
    """
    import pandas as pd

    try:
        kwargs["skiprows"] = _comment_lines(path)
    except (UnicodeDecodeError, EOFError) as exc:
        raise exc_cls(input_file_error_message(path, exc)) from None
    header = {k: v for k, v in kwargs.items() if k not in ("dtype", "keep_default_na")}
    columns = read_tsv(path, exc_cls, sep=sep, nrows=0, **header).columns
    labels = {i for i, name in enumerate(columns) if i == 0 or name in _SAMPLE_COLUMNS}
    kwargs["keep_default_na"] = False
    kwargs["na_values"] = {name: [""] if i in labels else list(_EMPTY_CELLS) for i, name in enumerate(columns)}
    if "dtype" not in kwargs:
        kwargs["dtype"] = {columns[i]: str for i in labels}  # a converter hides empty labels in pandas 2
    df = read_tsv(path, exc_cls, sep=sep, **kwargs)
    if len(df) and not isinstance(df.index, pd.RangeIndex):
        raise exc_cls(f"o cabeçalho tem menos colunas que as linhas de dados: {path}")
    return df.set_index(df.columns[0]) if index else df


def read_metadata(path: Path, exc_cls: type[Exception] = ValueError, *, sep: str = "\t"):
    """Sample metadata with every cell as the text that was written; the analyses turn numbers into numbers.

    pandas alone reads the group codes 1 and 2 as 1.0 and 2.0 when one cell of the column is empty, and `TRUE`
    as `True`: the groups then have names that are not in the file. As in QIIME 2, spaces around a value do
    not count, so `case` and `case ` are one group.
    """
    df = read_labeled_tsv(path, exc_cls, sep=sep, dtype=str)
    for name in df.columns[1:]:
        if name not in _SAMPLE_COLUMNS:
            df[name] = df[name].str.strip().replace("", None)
    return df


def refuse_duplicate_ids(ids: Any, exc_cls: type[Exception], what: str = "metadados") -> None:
    """Refuse repeated sample IDs (a repeated ID makes the sample-to-row mapping ambiguous)."""
    import pandas as pd

    idx = pd.Index([str(v) for v in ids])
    dup = sorted(set(idx[idx.duplicated()].tolist()))
    if dup:
        raise exc_cls(f"IDs de amostra duplicados nos {what}: {dup[:10]}")


def raw_header_labels(path: Path, sep: str = "\t") -> list[str]:
    """Return the column labels of the first line exactly as written (no pandas renaming).

    pandas turns an empty label into ``Unnamed: N`` and a repeated label ``S1``
    into ``S1.1``; reading the raw line lets callers refuse both instead.
    """
    import csv

    with _open_text(path) as fh:
        rows = csv.reader(fh, delimiter=sep)
        first = next(rows, [])
        if first and first[0].startswith("# Constructed from biom file"):
            first = next(rows, [])
    return [cell.strip() for cell in first]


def check_header_labels(path: Path, exc_cls: type[Exception] = ValueError, sep: str = "\t") -> list[str]:
    """Refuse empty or repeated column labels (the first column is the row-label column)."""
    labels = raw_header_labels(path, sep)[1:]
    empty = [i + 2 for i, lab in enumerate(labels) if lab == ""]
    if empty:
        cols = ", ".join(str(c) for c in empty[:10])
        raise exc_cls(f"tabela contém rótulos de coluna vazios nas colunas: {cols}")
    dup = sorted({lab for lab in labels if labels.count(lab) > 1})
    if dup:
        raise exc_cls(f"tabela contém rótulos de coluna repetidos: {', '.join(dup[:10])}")
    return labels


def load_distance_matrix(path: Path, exc_cls: type[Exception] = ValueError, sep: str = "\t"):
    """Load a square TSV distance matrix strictly and return it as a float DataFrame.

    Refuses: missing file, empty, non-square, empty or repeated labels, row and
    column label sets that differ, non-numeric cells, NaN or infinity, negative
    values, asymmetry or a non-zero diagonal beyond ``1e-6 * max(1, max|d|)``.
    Columns are reordered to the row order; values within the tolerance are
    symmetrised and the diagonal is set to exactly 0.
    """
    import numpy as np
    import pandas as pd

    if not path.is_file():
        raise exc_cls(f"matriz de distância não encontrada: {path}")
    df = read_labeled_tsv(path, exc_cls, sep=sep, index=True)
    if df.empty or df.shape[0] != df.shape[1]:
        raise exc_cls(f"matriz de distância precisa ser quadrada e não vazia ({df.shape[0]}x{df.shape[1]}): {path}")
    check_header_labels(path, exc_cls, sep=sep)
    if df.index.isna().any() or (df.index.astype(str).str.strip() == "").any():
        raise exc_cls(f"matriz de distância contém rótulos de linha vazios: {path}")
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    dup = sorted(set(df.index[df.index.duplicated()].tolist()))
    if dup:
        raise exc_cls(f"matriz de distância contém rótulos repetidos: {', '.join(dup[:10])}")
    if set(df.index) != set(df.columns):
        only_rows = sorted(set(df.index) - set(df.columns))[:5]
        only_cols = sorted(set(df.columns) - set(df.index))[:5]
        raise exc_cls(
            f"linhas e colunas da matriz de distância diferem (só nas linhas: {only_rows}; "
            f"só nas colunas: {only_cols}): {path}"
        )
    df = df.loc[df.index, df.index]
    try:
        mat = df.apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise exc_cls(f"matriz de distância contém valores não numéricos: {exc}") from None
    if not np.all(np.isfinite(mat)):
        raise exc_cls(f"matriz de distância contém NaN ou infinito: {path}")
    if np.min(mat) < -1e-9:
        raise exc_cls(f"matriz de distância contém valores negativos (min = {float(np.min(mat)):.6g}): {path}")
    tol = 1e-6 * max(1.0, float(np.max(np.abs(mat))))
    asym = float(np.max(np.abs(mat - mat.T)))
    if asym > tol:
        raise exc_cls(f"matriz de distância não é simétrica (max |d_ij - d_ji| = {asym:.6g}): {path}")
    diag = float(np.max(np.abs(np.diag(mat))))
    if diag > tol:
        raise exc_cls(f"diagonal da matriz de distância não é zero (max |d_ii| = {diag:.6g}): {path}")
    mat = 0.5 * (mat + mat.T)
    np.fill_diagonal(mat, 0.0)
    return pd.DataFrame(mat, index=df.index, columns=df.index)


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def write_bytes_atomic(path: Path, data: bytes) -> str:
    with replacing(path) as tmp:
        tmp.write_bytes(data)
    return sha256_file(path)


def write_text_atomic(path: Path, text: str) -> str:
    return write_bytes_atomic(path, text.encode("utf-8"))


def write_json_atomic(path: Path, data: Any) -> str:
    return write_text_atomic(path, json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True))


def file_info(path: Path) -> dict | None:
    if not path.exists():
        return None
    return {"path": str(path), "sha256": sha256_file(path)}


def mlflow_tracking_uri(ws: Workspace) -> str:
    ws.home.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(ws.home / 'mlflow.db').resolve().as_posix()}"


def log_mlflow_run(
    ws: Workspace,
    *,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float] | None = None,
    tags: dict[str, str] | None = None,
    artifacts: list[Path] | None = None,
) -> dict | None:
    """Record one run in the workspace's local MLflow tracking store.

    Returns tracking metadata or None if mlflow is not installed in the Python
    environment.
    """
    try:
        import mlflow
    except ImportError:
        return None

    mlruns_dir = ws.home / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = mlflow_tracking_uri(ws)
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(ws.name) is None:
        mlflow.create_experiment(ws.name, artifact_location=mlruns_dir.resolve().as_uri())
    mlflow.set_experiment(ws.name)

    entries = ws.ledger.entries()
    ledger_head = entries[-1]["hash"] if entries else ("0" * 64)
    all_tags = {
        "workspace": ws.name,
        "git_commit": git_commit(ws.root) or "unknown",
        "ledger_head": ledger_head,
        **(tags or {}),
    }

    with mlflow.start_run(run_name=run_name) as active:
        mlflow.set_tags({k: str(v) for k, v in all_tags.items() if v is not None})
        if params:
            mlflow.log_params({str(k): str(v) for k, v in params.items()})
        if metrics:
            clean_metrics = {
                str(k): float(v)
                for k, v in metrics.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            if clean_metrics:
                mlflow.log_metrics(clean_metrics)
        for art in artifacts or []:
            if art.exists() and art.is_file():
                mlflow.log_artifact(str(art))
        run_id = active.info.run_id

    return {
        "tracking_uri": tracking_uri,
        "experiment": ws.name,
        "run_id": run_id,
        "run_name": run_name,
    }
