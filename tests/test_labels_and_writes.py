"""Sample labels stay as written, files written by two commands at once, and small-sample p-values."""

import gzip
import json
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amplisentinel import (
    between,
    confounders,
    cooccurrence,
    diff_abund,
    longitudinal,
    permdisp,
)
from amplisentinel.common import (
    load_distance_matrix,
    read_labeled_tsv,
    write_json_atomic,
)
from amplisentinel.ledger import replacing
from amplisentinel.workspace import Workspace

IDS = [f"{i:02d}" for i in range(1, 13)]


@pytest.fixture
def numbered(tmp_path):
    """Metadata and tables of a project whose samples are called 01 to 12, as QIIME 2 writes them."""
    rng = np.random.default_rng(1)
    meta = tmp_path / "meta.tsv"
    rows = ["sample-id\tdiagnosis\tage\tstudy", "#q2:types\tcategorical\tnumeric\tcategorical"]
    rows += [f"{s}\t{'case' if i % 2 else 'control'}\t{30 + i}\tst{i % 3}" for i, s in enumerate(IDS)]
    meta.write_text("\n".join(rows) + "\n", encoding="utf-8")
    counts = rng.integers(1, 200, size=(15, 12))
    lines = ["# Constructed from biom file", "#OTU ID\t" + "\t".join(IDS)]
    lines += [f"f{i}\t" + "\t".join(f"{v}.0" for v in row) for i, row in enumerate(counts)]
    table = tmp_path / "table.tsv"
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    d = np.abs(np.subtract.outer(np.arange(12.0), np.arange(12.0))) / 20
    dist = tmp_path / "dist.tsv"
    pd.DataFrame(d, index=IDS, columns=IDS).to_csv(dist, sep="\t")
    return meta, table, dist


def test_labels_are_text_and_numbers_stay_numbers(numbered):
    meta, table, _ = numbered
    df = read_labeled_tsv(meta)
    assert list(df["sample-id"]) == IDS
    assert pd.api.types.is_numeric_dtype(df["age"])
    counts = read_labeled_tsv(table, index=True)
    assert list(counts.columns) == IDS
    assert counts.shape == (15, 12)


@pytest.mark.parametrize("kwargs", [{}, {"dtype": str}, {"dtype": str, "keep_default_na": True}])
def test_a_sample_named_na_is_a_sample_and_an_na_value_is_empty(tmp_path, kwargs):
    path = tmp_path / "m.tsv"
    path.write_text("sample\tgroup\tage\nNA\tcase\t30\nNone\tNA\tNA\n\tcase\t31\n", encoding="utf-8")
    df = read_labeled_tsv(path, **kwargs)
    assert list(df["sample"][:2]) == ["NA", "None"]
    assert df["sample"].isna().tolist() == [False, False, True]
    assert df["group"].isna().tolist() == [False, True, False]
    assert df["age"].isna().tolist() == [False, True, False]
    assert pd.api.types.is_numeric_dtype(df["age"]) is not bool(kwargs)


def test_a_sample_named_na_enters_the_analysis(numbered, tmp_path):
    meta, _, dist = numbered
    before = permdisp.run_permdisp(Workspace.create(tmp_path / "a", "a"), metadata_path=meta, matrix_path=dist, permutations=99)
    for path in (meta, dist):
        lines = path.read_text(encoding="utf-8").split("\n")
        path.write_text("\n".join("\t".join("NA" if c == "03" else c for c in x.split("\t")) for x in lines), encoding="utf-8")
    after = permdisp.run_permdisp(Workspace.create(tmp_path / "b", "b"), metadata_path=meta, matrix_path=dist, permutations=99)
    assert (after["groups"], after["p_value"]) == (before["groups"], before["p_value"])


def test_labels_in_gzip_and_with_a_short_header(tmp_path):
    gz = tmp_path / "t.tsv.gz"
    with gzip.open(gz, "wt", encoding="utf-8") as fh:
        fh.write("sample\tx\n007\t1\n008\t2\n")
    assert list(read_labeled_tsv(gz)["sample"]) == ["007", "008"]
    short = tmp_path / "s.tsv"
    short.write_text("a\tb\nr1\t1\t2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="menos colunas"):
        read_labeled_tsv(short)


def test_all_numbered_samples_enter_the_analyses(numbered, tmp_path):
    meta, table, dist = numbered
    ws = Workspace.create(tmp_path / "ws", name="t")
    assert list(load_distance_matrix(dist).index) == IDS
    out = permdisp.run_permdisp(ws, metadata_path=meta, matrix_path=dist, permutations=9)
    assert out["sample_size"] == 12
    out = between.run_between(ws, metadata_path=meta, matrix_path=dist, permutations=9)
    assert out["results"]["study"]["sample_size"] == 12
    out = diff_abund.run_diff_abund(ws, table_path=table, metadata_path=meta, method="clr_mw")
    assert out["samples_used"] == 12


def test_files_that_are_not_tsv_say_which_command_converts_them(tmp_path):
    biom = tmp_path / "t.biom"
    biom.write_bytes(b"\x89HDF\r\n\x1a\n" + bytes(20))
    with pytest.raises(ValueError, match="biom-convert --to-format tsv"):
        read_labeled_tsv(biom)
    qza = tmp_path / "t.qza"
    qza.write_bytes(b"PK\x03\x04" + b"\xff\xfe" * 20)
    with pytest.raises(ValueError, match="qza-export --direction from-qza"):
        read_labeled_tsv(qza)


def test_two_writers_of_the_same_file_never_break_each_other(tmp_path):
    out = tmp_path / "m.json"
    errors = []

    def write(k):
        try:
            for _ in range(60):
                write_json_atomic(out, {"k": k, "x": list(range(500))})
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(json.loads(out.read_text())["x"]) == 500
    assert [p.name for p in tmp_path.iterdir()] == ["m.json"]


def test_a_failed_write_keeps_the_old_file(tmp_path):
    out = tmp_path / "a.txt"
    out.write_text("old")
    with pytest.raises(RuntimeError), replacing(out) as tmp:
        tmp.write_text("half")
        raise RuntimeError
    assert out.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["a.txt"]


def test_permdisp_without_residuals_has_no_p_value():
    d = np.array([[0, 0.2, 0.9, 0.8], [0.2, 0, 0.9, 0.7], [0.9, 0.9, 0, 0.4], [0.8, 0.7, 0.4, 0]])
    meta = pd.DataFrame({"diagnosis": ["a", "a", "b", "b"]}, index=list("wxyz"))
    res = permdisp.compute_permdisp(d, list("wxyz"), meta, "diagnosis", pairwise=True, permutations=99)
    assert res["F_statistic"] is None
    assert res["p_value"] is None
    assert res["pairwise"][0]["p_value"] is None
    assert res["pairwise"][0]["p_adj_bh"] is None


@pytest.mark.parametrize("n, orders", [(4, 24), (5, 120), (6, 720)])
def test_spearman_p_value_with_few_samples_counts_the_orders(n, orders):
    x = np.arange(n, dtype=float)
    _, p = cooccurrence._corr_and_pvalues(np.vstack([x, x * 2, -x]), "clr_spearman")
    assert p[0, 1] == pytest.approx(2 / orders)
    assert p[0, 2] == pytest.approx(2 / orders)


def test_spearman_exact_p_value_matches_scipy_permutations():
    from scipy import stats

    x = np.arange(6.0)
    y = np.array([1.0, 0, 3, 2, 5, 4])
    r, p = cooccurrence._corr_and_pvalues(np.vstack([x, y]), "clr_spearman")
    ref = stats.permutation_test(
        (x,), lambda v: stats.spearmanr(v, y).statistic, permutation_type="pairings", n_resamples=np.inf
    )
    assert r[0, 1] == pytest.approx(ref.statistic)
    assert p[0, 1] == pytest.approx(ref.pvalue)


def test_the_same_column_in_two_roles_is_refused(numbered, tmp_path):
    meta, table, _ = numbered
    ws = Workspace.create(tmp_path / "ws", name="t")
    with pytest.raises(confounders.ConfoundersRefused, match="ela mesma"):
        confounders.run_confounders(ws, metadata_path=meta, target_col="study", batch_cols=["study"])
    with pytest.raises(longitudinal.LongitudinalRefused, match="dois papéis"):
        longitudinal.run_longitudinal(
            ws, metadata_path=meta, subject_col="study", time_col="study", time_order=["st0", "st1"], table_path=table
        )


def test_a_small_p_value_is_not_written_as_zero():
    from amplisentinel.common import round_p

    assert round_p(0.0493827160) == 0.049383
    assert round_p(1.23456789e-9) == 1.23457e-9
    assert round_p([0.5, 3e-20, 0.0], 8) == [0.5, 3e-20, 0.0]
    assert round_p(1.0) == 1.0


def test_group_codes_keep_the_text_of_the_file_when_a_cell_is_empty(numbered, tmp_path):
    _, table, dist = numbered
    rows = ["sample\tarm\tvisit\tsubject\tflag"]
    rows += [f"{s}\t{i % 2 + 1}\t{i // 2 % 2}\t{i // 4}-{i % 2}\t{'TRUE' if i % 2 else 'FALSE'}" for i, s in enumerate(IDS)]
    rows[1:3] = [rows[1].replace("\t1\t", "\t1 \t"), rows[2]]
    meta = tmp_path / "codes.tsv"
    meta.write_text("\n".join([*rows, "EXTRA\t\t\t\t"]) + "\n", encoding="utf-8")
    ws = Workspace.create(tmp_path / "ws", name="t")
    res = permdisp.run_permdisp(ws, metadata_path=meta, matrix_path=dist, group_col="arm", permutations=99)
    assert set(res["groups"]) == {"1", "2"}
    res = permdisp.run_permdisp(ws, metadata_path=meta, matrix_path=dist, group_col="flag", permutations=99)
    assert set(res["groups"]) == {"TRUE", "FALSE"}
    res = diff_abund.run_diff_abund(
        ws, metadata_path=meta, table_path=table, group_col="arm", method="clr_mw", reference="1", target_level="2")
    assert res["reference"] == "1"
    res = longitudinal.run_longitudinal(
        ws, metadata_path=meta, table_path=table, subject_col="subject", time_col="visit", time_order=["0", "1"])
    assert res["complete_subjects_count"] == 6


def test_an_empty_true_class_is_not_counted_as_negative(tmp_path):
    from amplisentinel import biomarker_eval

    path = tmp_path / "p.tsv"
    path.write_text("sample\ty\tp\na\tcase\t0.9\nb\tctrl\t0.1\nc\tcase\t0.8\nd\tctrl\t0.3\ne\t\t0.5\n", encoding="utf-8")
    ws = Workspace.create(tmp_path / "ws", name="t")
    with pytest.raises(biomarker_eval.BiomarkerEvalRefused, match="1 célula"):
        biomarker_eval.run_biomarker_eval(
            ws, predictions_path=path, y_true_col="y", y_prob_col="p", positive_label="case")


def test_hand_written_inputs_saved_by_excel_as_utf8_are_read(tmp_path: Path) -> None:
    """Excel puts an invisible mark at the start of a UTF-8 file; it is not part of the first name."""
    from amplisentinel.inventory import read_accessions
    from amplisentinel.pathway_enrich import _load_gene_sets
    from amplisentinel.taxonomy import _build_synonym_lookup

    synonyms = tmp_path / "synonyms.tsv"
    synonyms.write_text("rank\tsource_name\ttarget_name\nphylum\tOld\tNew\n", encoding="utf-8-sig")
    assert _build_synonym_lookup("none", synonyms) == {("phylum", "old"): "New"}

    genes = tmp_path / "genes.tsv"
    genes.write_text("pathway_id\tfeature_id\nP1\tK00001\n", encoding="utf-8-sig")
    gmt = tmp_path / "sets.gmt"
    gmt.write_text("P2\t\tK00002\n", encoding="utf-8-sig")
    sets, _ = _load_gene_sets(library=None, gmt_path=gmt, gene_sets_tsv=genes)
    assert sorted(sets) == ["P1", "P2"]

    runs = tmp_path / "PRJ_runs.txt"
    runs.write_text("SRR000001\nSRR000002\n", encoding="utf-8-sig")
    assert read_accessions(runs) == ["SRR000001", "SRR000002"]
