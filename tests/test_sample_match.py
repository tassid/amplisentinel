"""Samples named in only one file, or without a value in a used column: stated, recorded, and never a group."""

import json

import numpy as np
import pandas as pd
import pytest

from amplisentinel import between, cooccurrence, interop
from amplisentinel.cli import main
from amplisentinel.sample_match import match_samples
from amplisentinel.workspace import Workspace

IDS = [f"S{i:02d}" for i in range(12)]


@pytest.fixture
def files(tmp_path):
    """12 samples; S10 has an empty group, S11 has NA, S09 is missing from the metadata, X1 from the data."""
    rng = np.random.default_rng(3)
    groups = ["case" if i % 2 else "control" for i in range(10)] + ["", "NA"]
    rows = [f"{s}\t{g}\t{20 + i}" for i, (s, g) in enumerate(zip(IDS, groups)) if s != "S09"]
    meta = tmp_path / "m.tsv"
    meta.write_text("sample-id\tdiagnosis\tage\n" + "\n".join(rows) + "\nX1\tcase\t30\n", encoding="utf-8")
    counts = pd.DataFrame(rng.integers(1, 90, size=(12, 12)), index=[f"f{i}" for i in range(12)], columns=IDS)
    table = tmp_path / "t.tsv"
    counts.to_csv(table, sep="\t", index_label="feature")
    d = np.abs(np.subtract.outer(np.arange(12.0), np.arange(12.0))) / 20
    dist = tmp_path / "d.tsv"
    pd.DataFrame(d, index=IDS, columns=IDS).to_csv(dist, sep="\t")
    return Workspace.create(tmp_path / "ws", name="t"), meta, table, dist


def _events(ws):
    ledger = ws.root / ".amplisentinel/ledger.jsonl"
    lines = ledger.read_text(encoding="utf-8").splitlines() if ledger.exists() else []
    return [e["data"] for e in map(json.loads, lines) if e["event"] == "sample_match"]


def test_command_states_and_records_the_samples_it_did_not_use(files, capsys):
    ws, meta, table, _ = files
    argv = ["-w", str(ws.root), "diff-abund", "--table", str(table), "--metadata", str(meta), "--group-col", "diagnosis"]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "amostras em t.tsv e em m.tsv: 11" in out
    assert "só em t.tsv: 1 (S09)" in out
    assert "só em m.tsv: 1 (X1)" in out
    assert "sem valor na coluna diagnosis: 2 (S10, S11)" in out
    (event,) = _events(ws)
    assert event["only_in_data"] == ["S09"]
    assert event["without_value"] == {"diagnosis": ["S10", "S11"]}


def test_refused_command_writes_no_event(files, capsys):
    ws, meta, table, _ = files
    argv = ["-w", str(ws.root), "diff-abund", "--table", str(table), "--metadata", str(meta), "--group-col", "nope"]
    assert main(argv) == 2
    assert "só em t.tsv: 1 (S09)" in capsys.readouterr().err
    assert _events(ws) == []


def test_match_reads_comma_metadata_and_samples_as_rows(files, tmp_path):
    _, meta, table, _ = files
    comma = tmp_path / "m.csv"
    comma.write_text(meta.read_text(encoding="utf-8").replace("\t", ","), encoding="utf-8")
    turned = tmp_path / "turned.tsv"
    pd.read_csv(table, sep="\t", index_col=0).T.to_csv(turned, sep="\t", index_label="sample")
    expected = match_samples(table, meta, columns=["age"])
    assert expected["in_both"] == 11
    assert expected["without_value"] == {}
    assert match_samples(table, comma, columns=["age"]) == expected
    assert match_samples(turned, meta, columns=["age"]) == expected


def test_decimal_comma_in_a_numeric_column_is_named(files):
    """`31,5` is not a number to pandas: the sample left the analysis, or age became a set of groups."""
    _ws, meta, table, _ = files
    full = pd.read_csv(meta, sep="\t", dtype=str)
    full.loc[2, "age"] = "31,5"
    full.to_csv(meta, sep="\t", index=False)
    name = str(full.iloc[2, 0])
    res = match_samples(table, meta, columns=["age", "diagnosis"])
    assert res["text_among_numbers"] == {"age": {name: "31,5"}}


def test_empty_group_is_left_out_of_between_and_cooccurrence_compare(files):
    ws, meta, table, dist = files
    full = pd.read_csv(meta, sep="\t")
    full["study"] = ["a", "b", "c"] * 4
    full.to_csv(meta, sep="\t", index=False)
    res = between.run_between(ws, metadata_path=meta, matrix_path=dist, stratified=False, permutations=19)
    assert res["results"]["study"]["sample_size"] == 11
    assert res["results"]["study"]["dropped_samples"] == []
    assert res["results"]["diagnosis"]["sample_size"] == 9
    assert res["results"]["diagnosis"]["dropped_samples"] == ["S10", "S11"]
    out = cooccurrence.run_cooccurrence_compare(ws, table_path=table, metadata_path=meta, permutations=19)
    assert "nan" not in json.dumps(out).lower().split('"')


def test_biom_with_metadata_for_some_samples_only(files, tmp_path):
    ws, meta, table, _ = files
    tax = tmp_path / "x.tsv"
    tax.write_text("Feature ID\tTaxon\nf0\td__Bacteria; p__A\n", encoding="utf-8")
    res = interop.run_biom_convert(ws, input_path=table, metadata_path=meta, taxonomy_path=tax)
    assert res["samples_count"] == 12


def test_r_scripts_keep_labels_and_leave_out_empty_groups(files):
    ws, meta, table, dist = files
    interop.run_export_r_script(ws, target="all", table_path=table, metadata_path=meta, dist_path=dist)
    folder = ws.root / ".amplisentinel/interop/r_script_all"
    for script in folder.glob("*.R"):
        text = script.read_text(encoding="utf-8")
        assert 'colClasses = c("character"' in text, script.name
        assert "row.names = 1" not in text, script.name
    vegan = (folder / "run_vegan.R").read_text(encoding="utf-8")
    assert "group = factor(group[has_value])" in vegan
    assert "samples in both files:" in vegan
