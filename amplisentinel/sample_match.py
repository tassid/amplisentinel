"""Which samples of a table or distance matrix have a metadata row, and which have an empty value in a used column.

The analyses use only the samples present in both files and with a value in the columns they read. This
module says which samples are not in that set, and which cells hold text where the column holds numbers: the CLI prints it and writes one `sample_match` event.
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .common import (
    _open_text,
    column_separator,
    raw_header_labels,
    read_labeled_tsv,
    sha256_file,
)

ID_COLUMNS = ("sample", "ID", "sample_id")
DATA_OPTIONS = ("table", "matrix", "dist", "dist_a", "input_a", "alpha_table", "input")
COLUMN_OPTIONS = ("batch_cols", "numeric_cols", "covariates", "fixed_effects", "random_effect", "predictors",
                  "constraints", "condition", "strata", "env_cols", "spatial_cols", "block")
SHOWN = 10


def _first_column(path: Path) -> list[str]:
    with _open_text(path) as fh:
        rows = [r[0].strip() for r in csv.reader(fh, delimiter="\t") if r]
    return [r for r in rows[1:] if not r.startswith("#")]


def used_columns(args: Any) -> list[str]:
    """Metadata columns named in the options of a command (`--group-col`, `--covariates a,b`, `--block x=a,b`)."""
    names: list[str] = []
    for option, value in vars(args).items():
        if option in COLUMN_OPTIONS or option.endswith("_col"):
            for text in value if isinstance(value, list) else [value]:
                if isinstance(text, str):
                    names += [n.strip() for n in text.rpartition("=")[2].split(",")]
    return list(dict.fromkeys(names))


def _text_among_numbers(col: Any, missing: Any) -> dict[str, str]:
    """Sample to text for the cells that are not numbers in a column that also has numbers (`7,5` next to `7.1`)."""
    import pandas as pd

    filled = col[~missing]
    text = pd.to_numeric(filled, errors="coerce").isna()
    return {str(s): str(v) for s, v in filled[text].items()} if text.any() and not text.all() else {}


def match_samples(
    data_path: Path, metadata_path: Path, *, columns: list[str] | None = None, samples_as_rows: bool = False
) -> dict[str, Any] | None:
    """Sample names in both files and in only one, and the ones in both without a value in `columns`.

    `text_among_numbers` has the cells that are not a number in a column that has numbers too.

    None when one of the files is not a readable TSV.
    """
    from .between import _is_missing_series

    try:
        meta = read_labeled_tsv(metadata_path, sep=column_separator(metadata_path))
        id_col = next((c for c in ID_COLUMNS if c in meta.columns), meta.columns[0])
        meta = meta.dropna(subset=[id_col])
        meta = meta.set_index(meta[id_col].astype(str))
        rows, header = _first_column(data_path), raw_header_labels(data_path)[1:]
    except (OSError, ValueError, csv.Error, IndexError):
        return None
    known = set(meta.index)
    as_rows = samples_as_rows or len(known & set(rows)) > len(known & set(header))
    in_data = rows if as_rows else header
    names = set(in_data)
    both = meta[meta.index.isin(names)]
    used = [c for c in columns or [] if c in both.columns]
    missing = {c: _is_missing_series(both[c]) for c in used}
    texts = {c: _text_among_numbers(both[c], missing[c]) for c in used}
    return {
        "in_both": len(known & names),
        "only_in_data": [s for s in in_data if s not in known],
        "only_in_metadata": [s for s in meta.index if s not in names],
        "without_value": {c: list(both.index[m]) for c, m in missing.items() if m.any()},
        "text_among_numbers": {c: cells for c, cells in texts.items() if cells},
    }


def _names(ids: list[str]) -> str:
    more = f" e mais {len(ids) - SHOWN}" if len(ids) > SHOWN else ""
    return f"{len(ids)} ({', '.join(ids[:SHOWN])}{more})"


def report_match(args: Any, open_ws: Callable[[Any], Any] | None) -> list[str]:
    """Lines for the terminal; empty when both files name the same samples and no used value is missing.

    `open_ws` is None when the command failed: then nothing goes to the ledger, because no analysis was made.
    """
    metadata = getattr(args, "metadata", None)
    data = next((v for o in DATA_OPTIONS if (v := getattr(args, o, None))), None)
    if not metadata or not data:
        return []
    data, metadata = Path(data), Path(metadata)
    by_row = bool(getattr(args, "samples_as_rows", False))
    res = match_samples(data, metadata, columns=used_columns(args), samples_as_rows=by_row)
    if res is None or not any(v for k, v in res.items() if k != "in_both"):
        return []
    if open_ws is not None:
        open_ws(args).ledger.append(
            "sample_match",
            {
                "command": args.cmd,
                **res,
                "data": {"path": str(data), "sha256": sha256_file(data)},
                "metadata": {"path": str(metadata), "sha256": sha256_file(metadata)},
            },
        )
    lines = [f"amostras em {data.name} e em {metadata.name}: {res['in_both']}"]
    if res["only_in_data"]:
        lines.append(f"  só em {data.name}: {_names(res['only_in_data'])}")
    if res["only_in_metadata"]:
        lines.append(f"  só em {metadata.name}: {_names(res['only_in_metadata'])}")
    lines += [f"  sem valor na coluna {c}: {_names(ids)}" for c, ids in res["without_value"].items()]
    lines += [
        f"  texto numa coluna com números, {c}: {_names([f'{s}={v}' for s, v in cells.items()])}"
        for c, cells in res["text_among_numbers"].items()
    ]
    return lines
