"""Seeded fuzz-style malformed-input tests for Bioinformatics Suite v2 modules.

Exercises every v2 reader and CLI command against adversarial inputs:
- non-UTF-8 (Latin-1), empty files, malformed TSV rows, missing files
- negative, text, NaN, +/-inf, duplicate IDs, empty headers, all-zero tables
- asymmetric, non-zero-diagonal, negative, NaN/inf, non-square, mismatched-label
  distance matrices
- corrupt BIOM JSON/HDF5, corrupt .qza ZIP archives, corrupt submission manifest
  JSON, corrupt gzip FASTQ
- non-finite CLI floats (nan, inf, -inf) and path-traversal --prefix values

Every malformed input must raise the module's own ``*Refused`` exception (never
a raw traceback or silent success), emit neutral text with zero opinion words,
and preserve a valid hash-chained workspace ledger.
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist, squareform

from amplisentinel import (
    aldex,
    cli,
    figures,
    interop,
    maaslin,
    procrustes,
    richness_extrap,
    submission,
    varpart,
)
from amplisentinel.workspace import Workspace
from tests._opinion import assert_no_opinion

OPINION_WORDS = [
    "good",
    "bad",
    "suspicious",
    "expected",
    "recommend",
    "should",
    "significant",
    "bom",
    "ruim",
    "suspeito",
    "recomenda",
    "significativo",
]

TABLE_REFUSE_KINDS = (
    "negative",
    "text",
    "nan",
    "inf",
    "dup_sample",
    "dup_feature",
    "empty_header",
    "latin1",
    "empty_file",
)

DIST_REFUSE_KINDS = (
    "asymmetric",
    "nonzero_diag",
    "negative",
    "nan",
    "inf",
    "text",
    "non_square",
    "mismatched_labels",
    "dup_label",
    "latin1",
    "empty_file",
)

META_REFUSE_KINDS = (
    "latin1",
    "empty_file",
    "dup_sample",
)


def _ws(tmp_path: Path, name: str = "ws_fuzz") -> Workspace:
    ws_dir = tmp_path / name
    assert cli.main(["new", str(ws_dir), "--name", name]) == 0
    return Workspace.open(ws_dir)


def _assert_neutral(exc: BaseException) -> None:
    msg = str(exc)
    assert msg.strip(), "empty refusal message"
    assert_no_opinion(msg, OPINION_WORDS)


def _valid_fixture(tmp_path: Path, seed: int = 17) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    ns, nf = 10, 8
    samples = [f"S{i:02d}" for i in range(ns)]
    feats = [f"F{j:02d}" for j in range(nf)]
    mat = rng.poisson(20, (nf, ns)) + 1
    table_p = tmp_path / f"ok_counts_{seed}.tsv"
    pd.DataFrame(mat, index=feats, columns=samples).to_csv(
        table_p, sep="\t", index_label="feature_id"
    )
    meta_p = tmp_path / f"ok_meta_{seed}.tsv"
    pd.DataFrame(
        {
            "sample": samples,
            "group": ["A"] * 5 + ["B"] * 5,
            "ph": np.linspace(5.5, 7.5, ns).round(2),
            "temp": np.linspace(18.0, 26.0, ns).round(2),
            "organism": ["soil metagenome"] * ns,
            "collection_date": ["2025-07-01"] * ns,
            "geo_loc_name": ["Brazil: SP"] * ns,
            "lat_lon": ["23.5 S 46.6 W"] * ns,
            "env_broad_scale": ["ENVO:00000446"] * ns,
            "env_local_scale": ["ENVO:00000114"] * ns,
            "env_medium": ["ENVO:00001998"] * ns,
        }
    ).to_csv(meta_p, sep="\t", index=False)

    d = squareform(pdist((mat / mat.sum(axis=0)).T, "braycurtis"))
    dist_p = tmp_path / f"ok_dist_{seed}.tsv"
    pd.DataFrame(d, index=samples, columns=samples).to_csv(dist_p, sep="\t")

    tax_p = tmp_path / f"ok_tax_{seed}.tsv"
    pd.DataFrame(
        {
            "Feature ID": feats,
            "Taxon": [f"k__Bacteria; p__Firmicutes; g__Genus{j}" for j in range(nf)],
        }
    ).to_csv(tax_p, sep="\t", index=False)

    return {
        "table": table_p,
        "meta": meta_p,
        "dist": dist_p,
        "tax": tax_p,
    }


def _write_bad_table(tmp_path: Path, kind: str, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    p = tmp_path / f"bad_tab_{kind}_{seed}.tsv"
    if kind == "latin1":
        p.write_bytes("feature_id\tSção0\tS1\nF0\t10\t20\n".encode("latin-1"))
        return p
    if kind == "empty_file":
        p.write_bytes(b"")
        return p

    ns, nf = 10, 8
    samples = [f"S{i:02d}" for i in range(ns)]
    feats = [f"F{j:02d}" for j in range(nf)]
    c = (rng.poisson(15, (nf, ns)) + 1).astype(object)
    if kind == "negative":
        c[0, 0] = -5
    elif kind == "text":
        c[1, 2] = "not_a_num"
    elif kind == "nan":
        c[2, 3] = np.nan
    elif kind == "inf":
        c[2, 3] = np.inf
    elif kind == "dup_sample":
        samples[1] = samples[0]
    elif kind == "dup_feature":
        feats[1] = feats[0]
    elif kind == "empty_header":
        samples[0] = ""
    pd.DataFrame(c, index=feats, columns=samples).to_csv(p, sep="\t", index_label="feature_id")
    return p


def _write_bad_dist(tmp_path: Path, kind: str, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    p = tmp_path / f"bad_dist_{kind}_{seed}.tsv"
    if kind == "latin1":
        p.write_bytes("\tSção0\tS01\nSção0\t0.0\t0.2\nS01\t0.2\t0.0\n".encode("latin-1"))
        return p
    if kind == "empty_file":
        p.write_bytes(b"")
        return p

    ns = 10
    samples = [f"S{i:02d}" for i in range(ns)]
    pts = rng.normal(size=(ns, 3))
    d = squareform(pdist(pts)).astype(object)
    cols = list(samples)
    rows = list(samples)
    if kind == "asymmetric":
        d[0, 1] = float(d[0, 1]) + 0.5
    elif kind == "nonzero_diag":
        d[0, 0] = 0.25
    elif kind == "negative":
        d[0, 1] = -0.1
        d[1, 0] = -0.1
    elif kind == "nan":
        d[0, 1] = np.nan
        d[1, 0] = np.nan
    elif kind == "inf":
        d[0, 1] = np.inf
        d[1, 0] = np.inf
    elif kind == "text":
        d[0, 1] = "abc"
        d[1, 0] = "abc"
    elif kind == "non_square":
        d = d[:, :-1]
        cols = cols[:-1]
    elif kind == "mismatched_labels":
        cols[0] = "UNKNOWN_SAMPLE"
    elif kind == "dup_label":
        rows[1] = rows[0]
        cols[1] = cols[0]
    pd.DataFrame(d, index=rows, columns=cols).to_csv(p, sep="\t")
    return p


def _write_bad_meta(tmp_path: Path, kind: str, seed: int) -> Path:
    p = tmp_path / f"bad_meta_{kind}_{seed}.tsv"
    if kind == "latin1":
        p.write_bytes("sample\tgroup\tph\nSção\tA\t6.5\n".encode("latin-1"))
        return p
    if kind == "empty_file":
        p.write_bytes(b"")
        return p
    if kind == "dup_sample":
        p.write_text(
            "sample\tgroup\tph\ttemp\n"
            "S00\tA\t6.0\t20.0\n"
            "S00\tB\t6.2\t21.0\n"
            "S01\tA\t6.5\t22.0\n"
            "S02\tB\t7.0\t23.0\n",
            encoding="utf-8",
        )
        return p
    raise AssertionError(kind)


# ---------------------------------------------------------------------------
# 1. Seeded malformed count-table fuzzing across v2 table readers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", TABLE_REFUSE_KINDS)
def test_v2_table_readers_refuse_malformed_tables(tmp_path: Path, kind: str) -> None:
    ws = _ws(tmp_path, f"ws_tab_{kind}")
    ok = _valid_fixture(tmp_path, seed=101)
    bad = _write_bad_table(tmp_path, kind, seed=101)

    with pytest.raises(aldex.AldexRefused) as e1:
        aldex.run_aldex(ws, table_path=bad, metadata_path=ok["meta"], group_col="group", mc_samples=8)
    _assert_neutral(e1.value)

    with pytest.raises(maaslin.MaaslinRefused) as e2:
        maaslin.run_maaslin(ws, table_path=bad, metadata_path=ok["meta"], fixed_effects=["group"])
    _assert_neutral(e2.value)

    with pytest.raises(richness_extrap.RichnessExtrapRefused) as e3:
        richness_extrap.run_richness_extrap(ws, table_path=bad, steps=3, permutations=19)
    _assert_neutral(e3.value)

    with pytest.raises(figures.FigureRefused) as e4:
        figures.run_figure_taxa_bar(ws, table_path=bad, fmt="svg", dpi=100)
    _assert_neutral(e4.value)

    with pytest.raises(figures.FigureRefused) as e5:
        figures.run_figure_heatmap(ws, table_path=bad, fmt="svg", dpi=100)
    _assert_neutral(e5.value)

    with pytest.raises(interop.InteropRefused) as e6:
        interop.run_biom_convert(ws, input_path=bad, to_format="biom-json")
    _assert_neutral(e6.value)

    with pytest.raises(interop.InteropRefused) as e7:
        interop.run_qza_export(
            ws, input_path=bad, direction="to-qza", semantic_type="FeatureTable[Frequency]"
        )
    _assert_neutral(e7.value)

    assert ws.ledger.verify().ok



# ---------------------------------------------------------------------------
# 2. Seeded malformed distance-matrix fuzzing across v2 distance readers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", DIST_REFUSE_KINDS)
def test_v2_distance_readers_refuse_malformed_matrices(tmp_path: Path, kind: str) -> None:
    ws = _ws(tmp_path, f"ws_dist_{kind}")
    ok = _valid_fixture(tmp_path, seed=202)
    bad = _write_bad_dist(tmp_path, kind, seed=202)

    with pytest.raises(varpart.VarpartRefused) as e1:
        varpart.run_varpart(
            ws,
            dist_path=bad,
            metadata_path=ok["meta"],
            blocks={"g": ["group"], "e": ["ph"]},
            permutations=19,
        )
    _assert_neutral(e1.value)

    with pytest.raises(procrustes.ProcrustesRefused) as e2:
        procrustes.run_procrustes(
            ws, input_a_path=bad, input_b_path=ok["dist"], input_kind="distance", permutations=19
        )
    _assert_neutral(e2.value)

    with pytest.raises(figures.FigureRefused) as e3:
        figures.run_figure_pcoa(ws, dist_path=bad, fmt="svg", dpi=100)
    _assert_neutral(e3.value)

    with pytest.raises(interop.InteropRefused) as e4:
        interop.run_qza_export(
            ws, input_path=bad, direction="to-qza", semantic_type="DistanceMatrix"
        )
    _assert_neutral(e4.value)

    assert ws.ledger.verify().ok



# ---------------------------------------------------------------------------
# 3. Seeded malformed metadata fuzzing across v2 metadata readers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", META_REFUSE_KINDS)
def test_v2_metadata_readers_refuse_malformed_metadata(tmp_path: Path, kind: str) -> None:
    ws = _ws(tmp_path, f"ws_meta_{kind}")
    ok = _valid_fixture(tmp_path, seed=303)
    bad = _write_bad_meta(tmp_path, kind, seed=303)

    with pytest.raises(aldex.AldexRefused) as e1:
        aldex.run_aldex(ws, table_path=ok["table"], metadata_path=bad, group_col="group", mc_samples=8)
    _assert_neutral(e1.value)

    with pytest.raises(maaslin.MaaslinRefused) as e2:
        maaslin.run_maaslin(ws, table_path=ok["table"], metadata_path=bad, fixed_effects=["group"])
    _assert_neutral(e2.value)

    with pytest.raises(varpart.VarpartRefused) as e3:
        varpart.run_varpart(
            ws,
            dist_path=ok["dist"],
            metadata_path=bad,
            blocks={"g": ["group"], "e": ["ph"]},
            permutations=19,
        )
    _assert_neutral(e3.value)

    with pytest.raises(submission.SubmissionRefused) as e4:
        submission.run_submission_prep(ws, metadata_path=bad)
    _assert_neutral(e4.value)

    with pytest.raises(figures.FigureRefused) as e5:
        figures.run_figure_pcoa(ws, dist_path=ok["dist"], metadata_path=bad, group_col="group", fmt="svg")
    _assert_neutral(e5.value)

    with pytest.raises(figures.FigureRefused) as e6:
        figures.run_figure_taxa_bar(ws, table_path=ok["table"], metadata_path=bad, group_col="group", fmt="svg")
    _assert_neutral(e6.value)

    with pytest.raises(figures.FigureRefused) as e7:
        figures.run_figure_heatmap(ws, table_path=ok["table"], metadata_path=bad, annot_cols=["group"], fmt="svg")
    _assert_neutral(e7.value)

    with pytest.raises(interop.InteropRefused) as e8:
        interop.run_biom_convert(ws, input_path=ok["table"], to_format="biom-json", metadata_path=bad)
    _assert_neutral(e8.value)

    assert ws.ledger.verify().ok



# ---------------------------------------------------------------------------
# 4. Corrupt BIOM / QZA / Manifest / FASTQ / Figure auxiliary tables
# ---------------------------------------------------------------------------


def test_corrupt_biom_qza_manifest_and_figure_aux_tables_refused(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_corrupt")
    ok = _valid_fixture(tmp_path, seed=404)

    # Corrupt BIOM JSON & HDF5
    bad_biom_json = tmp_path / "broken.biom.json"
    bad_biom_json.write_text("{not_json", encoding="utf-8")
    with pytest.raises(interop.InteropRefused) as e:
        interop.run_biom_convert(ws, input_path=bad_biom_json, to_format="tsv")
    _assert_neutral(e.value)

    bad_biom_h5 = tmp_path / "broken.biom"
    bad_biom_h5.write_bytes(b"\x89HDF\r\n\x1a\nCORRUPT_BODY")
    with pytest.raises(interop.InteropRefused) as e:
        interop.run_biom_convert(ws, input_path=bad_biom_h5, to_format="tsv")
    _assert_neutral(e.value)

    # Corrupt .qza (not a zip, and valid zip missing metadata.yaml / data)
    bad_qza = tmp_path / "not_a_zip.qza"
    bad_qza.write_bytes(b"definitely not a zip")
    with pytest.raises(interop.InteropRefused) as e:
        interop.run_qza_export(ws, input_path=bad_qza, direction="from-qza")
    _assert_neutral(e.value)

    empty_qza = tmp_path / "empty.qza"
    with zipfile.ZipFile(empty_qza, "w") as zf:
        zf.writestr("readme.txt", "no uuid here")
    with pytest.raises(interop.InteropRefused) as e:
        interop.run_qza_export(ws, input_path=empty_qza, direction="from-qza")
    _assert_neutral(e.value)

    # Corrupt submission manifest JSON for submission-verify
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text("{broken json", encoding="utf-8")
    with pytest.raises(submission.SubmissionRefused) as e:
        submission.run_submission_verify(ws, manifest_path=bad_manifest)
    _assert_neutral(e.value)

    # Corrupt gzip FASTQ detected as an integrity issue (not a crash) by submission-prep
    fq_dir = tmp_path / "corrupt_fqs"
    fq_dir.mkdir()
    (fq_dir / "S00_R1.fastq.gz").write_bytes(b"\x1f\x8bcorrupt_gzip_stream")
    with gzip.GzipFile(fq_dir / "S00_R2.fastq.gz", "wb", mtime=0) as fh:
        fh.write(b"NOT_A_FASTQ_HEADER\nACGT\n+\nIIII\n")
    prep = submission.run_submission_prep(ws, metadata_path=ok["meta"], fastq_dir=fq_dir)
    assert prep["summary"]["corrupt_or_empty_fastq_count"] >= 1
    assert prep["summary"]["invalid_fastq_header_count"] >= 1
    assert_no_opinion(str(prep), OPINION_WORDS)

    # Malformed volcano / rarefaction / network / richness figure inputs
    latin1 = tmp_path / "latin1.tsv"
    latin1.write_bytes("col_ção\tval\nF1\t1.0\n".encode("latin-1"))
    empty = tmp_path / "empty.tsv"
    empty.write_bytes(b"")

    for bad_p in (latin1, empty):
        with pytest.raises(figures.FigureRefused) as e:
            figures.run_figure_volcano(ws, results_path=bad_p, fmt="svg")
        _assert_neutral(e.value)
        with pytest.raises(figures.FigureRefused) as e:
            figures.run_figure_rarefaction(ws, rarefaction_path=bad_p, fmt="svg")
        _assert_neutral(e.value)
        with pytest.raises(figures.FigureRefused) as e:
            figures.run_figure_network(ws, edges_path=bad_p, fmt="svg")
        _assert_neutral(e.value)
        with pytest.raises(figures.FigureRefused) as e:
            figures.run_figure_richness(ws, hill_curve_path=bad_p, fmt="svg")
        _assert_neutral(e.value)

    # All-zero count table refused cleanly by aldex, maaslin, richness-extrap, figure taxa-bar
    all_zero = tmp_path / "all_zero.tsv"
    pd.DataFrame(0, index=[f"F{i}" for i in range(4)], columns=[f"S{i:02d}" for i in range(10)]).to_csv(
        all_zero, sep="\t", index_label="feature_id"
    )
    with pytest.raises(aldex.AldexRefused) as e:
        aldex.run_aldex(ws, table_path=all_zero, metadata_path=ok["meta"], group_col="group", mc_samples=8)
    _assert_neutral(e.value)
    with pytest.raises(maaslin.MaaslinRefused) as e:
        maaslin.run_maaslin(ws, table_path=all_zero, metadata_path=ok["meta"], fixed_effects=["group"])
    _assert_neutral(e.value)
    with pytest.raises(richness_extrap.RichnessExtrapRefused) as e:
        richness_extrap.run_richness_extrap(ws, table_path=all_zero, steps=3, permutations=19)
    _assert_neutral(e.value)
    with pytest.raises(figures.FigureRefused) as e:
        figures.run_figure_taxa_bar(ws, table_path=all_zero, fmt="svg")
    _assert_neutral(e.value)

    assert ws.ledger.verify().ok



# ---------------------------------------------------------------------------
# 5. CLI non-finite floats & --prefix path-traversal fuzzing across all v2 commands
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_prefix", ["../escape", "/tmp/evil", ".hidden", "-dash", "sub/dir"])
def test_v2_cli_refuses_unsafe_prefixes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad_prefix: str
) -> None:
    ws = _ws(tmp_path, "ws_pfx")
    ok = _valid_fixture(tmp_path, seed=505)
    w = ["-w", str(ws.root)]

    commands = [
        [*w, "aldex", "--table", str(ok["table"]), "--metadata", str(ok["meta"]), "--group-col", "group", f"--prefix={bad_prefix}"],
        [*w, "maaslin", "--table", str(ok["table"]), "--metadata", str(ok["meta"]), "--fixed-effects", "group", f"--prefix={bad_prefix}"],
        [*w, "varpart", "--dist", str(ok["dist"]), "--metadata", str(ok["meta"]), "--block", "g=group", "--block", "e=ph", f"--prefix={bad_prefix}"],
        [*w, "procrustes", "--input-a", str(ok["dist"]), "--input-b", str(ok["dist"]), f"--prefix={bad_prefix}"],
        [*w, "richness-extrap", "--table", str(ok["table"]), f"--prefix={bad_prefix}"],
        [*w, "figure", "pcoa", "--dist", str(ok["dist"]), f"--prefix={bad_prefix}"],
        [*w, "figure", "taxa-bar", "--table", str(ok["table"]), f"--prefix={bad_prefix}"],
        [*w, "figure", "heatmap", "--table", str(ok["table"]), f"--prefix={bad_prefix}"],
        [*w, "submission-prep", "--metadata", str(ok["meta"]), f"--prefix={bad_prefix}"],
        [*w, "biom-convert", "--input", str(ok["table"]), "--to-format", "biom-json", f"--prefix={bad_prefix}"],
        [*w, "qza-export", "--input", str(ok["table"]), "--direction", "to-qza", "--semantic-type", "FeatureTable[Frequency]", f"--prefix={bad_prefix}"],
        [*w, "export-r-script", "--target", "phyloseq", "--table", str(ok["table"]), f"--prefix={bad_prefix}"],
    ]
    for argv in commands:
        capsys.readouterr()
        rc = cli.main(argv)
        err = capsys.readouterr().err
        assert rc == 2, f"expected rc=2 for {argv}, got {rc} (err={err!r})"
        assert "Traceback" not in err
        assert_no_opinion(err, OPINION_WORDS)
    assert ws.ledger.verify().ok



@pytest.mark.parametrize("bad_float", ["nan", "inf", "-inf"])
def test_v2_cli_refuses_non_finite_float_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad_float: str
) -> None:
    ws = _ws(tmp_path, "ws_nan")
    ok = _valid_fixture(tmp_path, seed=606)
    w = ["-w", str(ws.root)]

    cases = [
        [*w, "aldex", "--table", str(ok["table"]), "--metadata", str(ok["meta"]), f"--alpha={bad_float}"],
        [*w, "aldex", "--table", str(ok["table"]), "--metadata", str(ok["meta"]), f"--dirichlet-prior={bad_float}"],
        [*w, "maaslin", "--table", str(ok["table"]), "--metadata", str(ok["meta"]), "--fixed-effects", "group", f"--min-prevalence={bad_float}"],
        [*w, "maaslin", "--table", str(ok["table"]), "--metadata", str(ok["meta"]), "--fixed-effects", "group", f"--pseudocount={bad_float}"],
        [*w, "richness-extrap", "--table", str(ok["table"]), f"--extrap-factor={bad_float}"],
        [*w, "figure", "pcoa", "--dist", str(ok["dist"]), f"--ellipse-level={bad_float}"],
        [*w, "figure", "pcoa", "--dist", str(ok["dist"]), f"--width={bad_float}"],
        [*w, "figure", "heatmap", "--table", str(ok["table"]), f"--pseudocount={bad_float}"],
        [*w, "figure", "volcano", "--results", str(ok["table"]), f"--alpha={bad_float}"],
    ]
    for argv in cases:
        capsys.readouterr()
        rc = cli.main(argv)
        err = capsys.readouterr().err
        assert rc == 2, f"expected rc=2 for {argv}, got {rc} (err={err!r})"
        assert "finito" in err or "recusado:" in err, err
        assert "Traceback" not in err
        assert_no_opinion(err, OPINION_WORDS)
    assert ws.ledger.verify().ok



def test_procrustes_auto_and_ordination_refuse_malformed_inputs(tmp_path: Path) -> None:
    ws = _ws(tmp_path, "ws_proc_ord")
    ok = _valid_fixture(tmp_path, seed=707)

    # Ordination table with NaN, text, duplicate sample, zero variance
    ord_ok = tmp_path / "ord_ok.tsv"
    pd.DataFrame(
        {"PC1": np.linspace(-1, 1, 10), "PC2": np.linspace(1, -1, 10) ** 2},
        index=[f"S{i:02d}" for i in range(10)],
    ).to_csv(ord_ok, sep="\t", index_label="sample")

    ord_nan = tmp_path / "ord_nan.tsv"
    pd.DataFrame(
        {"PC1": [np.nan] + list(range(9)), "PC2": list(range(10))},
        index=[f"S{i:02d}" for i in range(10)],
    ).to_csv(ord_nan, sep="\t", index_label="sample")

    ord_zero = tmp_path / "ord_zero.tsv"
    pd.DataFrame(
        {"PC1": [1.0] * 10, "PC2": [2.0] * 10},
        index=[f"S{i:02d}" for i in range(10)],
    ).to_csv(ord_zero, sep="\t", index_label="sample")

    ord_dup = tmp_path / "ord_dup.tsv"
    pd.DataFrame(
        {"PC1": list(range(10)), "PC2": list(range(10))},
        index=["S00", "S00"] + [f"S{i:02d}" for i in range(2, 10)],
    ).to_csv(ord_dup, sep="\t", index_label="sample")

    for bad_ord in (ord_nan, ord_zero, ord_dup):
        with pytest.raises(procrustes.ProcrustesRefused) as e:
            procrustes.run_procrustes(
                ws, input_a_path=bad_ord, input_b_path=ord_ok, input_kind="ordination", permutations=19
            )
        _assert_neutral(e.value)

    # Disjoint sample IDs (< 4 overlap)
    ord_disjoint = tmp_path / "ord_disjoint.tsv"
    pd.DataFrame(
        {"PC1": list(range(10)), "PC2": list(range(10))},
        index=[f"OTHER{i:02d}" for i in range(10)],
    ).to_csv(ord_disjoint, sep="\t", index_label="sample")
    with pytest.raises(procrustes.ProcrustesRefused) as e:
        procrustes.run_procrustes(
            ws, input_a_path=ord_disjoint, input_b_path=ok["dist"], input_kind="auto", permutations=19
        )
    _assert_neutral(e.value)

    assert ws.ledger.verify().ok

def test_bench_v2_runs_on_tiny_input() -> None:
    """Smoke-test benchmarks/bench_v2.py on a tiny synthetic table."""
    root = Path(__file__).resolve().parents[1]
    mods = [
        "aldex",
        "maaslin_ols",
        "maaslin_lmm",
        "varpart_2block",
        "procrustes_dist",
        "richness_extrap",
        "figure_pcoa",
        "submission_prep",
        "biom_convert_hdf5",
        "qza_export",
        "export_r_script",
    ]
    proc = subprocess.run(
        [
            sys.executable,
            str(root / "benchmarks" / "bench_v2.py"),
            "--samples",
            "30",
            "--features",
            "40",
            "--permutations",
            "19",
            "--mc-samples",
            "16",
            "--modules",
            *mods,
        ],
        capture_output=True,
        text=True,
        cwd=root,
        env={"PYTHONPATH": str(root), "PATH": "/usr/bin:/bin"},
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout[proc.stdout.index("{") :])
    assert set(out["seconds"]) == set(mods)
    assert out["amplisentinel_version"] == "0.3.0"
    assert out["ledger_ok"] is True
    assert_no_opinion(json.dumps(out), OPINION_WORDS)
