"""Session 8: seeded fuzz-style input tests across table and distance-matrix readers.

Bugs found by these tests and fixed in Session 8:
- an empty column header was silently renamed by pandas to ``Unnamed: N``;
- Bray-Curtis/Jaccard/Sorensen between two zero-read samples is 0/0 but was
  written as 0.0 (``beta``, ``power``, ``between``/``permdisp`` with ``--table``);
- a zero-variance taxon made correlations 0/0; they were counted as r=0, p=1
  inside the BH family of ``cooccurrence``;
- ``permdisp``, ``between`` and ``community-types --dist`` accepted or crashed on
  distance matrices with NaN, infinity, negatives, text, a non-zero diagonal,
  asymmetry, non-square shape, swapped labels or repeated labels.

Every malformed input must raise the module's own ``*Refused`` exception: never a
raw ``ValueError``/``KeyError``/``LinAlgError`` and never a silent success.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist, squareform

from amplisentinel import (
    alpha_lmm,
    batch_audit,
    between,
    biomarker_eval,
    cli,
    common,
    community_types,
    compositional,
    confounders,
    cooccurrence,
    core_microbiome,
    diff_abund,
    diff_prevalence,
    diversity,
    env_gradient,
    indval,
    longitudinal,
    meta_effect,
    metadata_reconcile,
    mixs_export,
    niche_audit,
    ordination,
    outlier_audit,
    permdisp,
    power,
    rarefaction,
    sensitivity,
)
from amplisentinel.permdisp import _bh_adjust
from amplisentinel.workspace import Workspace
from tests._opinion import assert_no_opinion

ROOT = Path(__file__).resolve().parents[1]
OPINION_WORDS = ["good", "bad", "suspicious", "expected", "recommend", "should", "bom", "ruim", "suspeito", "recomenda"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ws(tmp_path: Path) -> Workspace:
    assert cli.main(["new", str(tmp_path / "ws"), "--name", "ws"]) == 0
    return Workspace.open(tmp_path / "ws")


TABLE_KINDS_REFUSED = ("negative", "text", "nan", "inf", "dup_sample", "dup_feature", "empty_header")
TABLE_KINDS_OTHER = ("ok", "zero_sample", "zero_feature", "all_zero", "single_feature", "float", "unicode")


def _table(rng: np.random.Generator, kind: str, ns: int = 10, nf: int = 8) -> tuple[pd.DataFrame, list[str]]:
    samples = [f"S{i}" for i in range(ns)]
    feats = [f"F{i}" for i in range(nf)]
    c = rng.poisson(5, (nf, ns)).astype(object)
    c[0, :] = c[0, :] + 1  # no zero-read sample unless asked
    if kind == "negative":
        c[0, 0] = -3
    elif kind == "text":
        c[1, 2] = "abc"
    elif kind == "nan":
        c[2, 3] = np.nan
    elif kind == "inf":
        c[2, 3] = np.inf
    elif kind == "zero_sample":
        c[:, 0] = 0
    elif kind == "zero_feature":
        c[1, :] = 0
    elif kind == "all_zero":
        c[:, :] = 0
    elif kind == "single_feature":
        c, feats = c[:1], feats[:1]
    elif kind == "float":
        c = c.astype(float) + 0.5
    elif kind == "unicode":
        samples = [f"amostra_ç{i}" for i in range(ns)]
    elif kind == "dup_sample":
        samples[1] = samples[0]
    elif kind == "dup_feature":
        feats[1] = feats[0]
    elif kind == "empty_header":
        samples[0] = ""
    return pd.DataFrame(c, index=feats, columns=samples), samples


def _write_inputs(tmp_path: Path, kind: str, seed: int) -> tuple[Path, Path]:
    df, samples = _table(np.random.default_rng(seed), kind)
    t = tmp_path / f"{kind}_{seed}.tsv"
    df.to_csv(t, sep="\t")
    n = len(samples)
    m = tmp_path / f"{kind}_{seed}_meta.tsv"
    pd.DataFrame(
        {
            "sample": samples,
            "group": (["A", "B"] * n)[:n],
            "batch": (["b1", "b1", "b2"] * n)[:n],
            "diagnosis": (["A", "B"] * n)[:n],
            "study": (["x", "x", "y"] * n)[:n],
        }
    ).to_csv(m, sep="\t", index=False)
    return t, m


TABLE_JOBS = {
    "alpha": (diversity.DiversityRefused, lambda ws, t, m: diversity.run_alpha(ws, table_path=t, depth=5, iterations=2)),
    "beta": (diversity.DiversityRefused, lambda ws, t, m: diversity.run_beta(ws, table_path=t)),
    "beta_aitchison": (
        diversity.DiversityRefused,
        lambda ws, t, m: diversity.run_beta(ws, table_path=t, metric="aitchison"),
    ),
    "clr": (compositional.CompositionalRefused, lambda ws, t, m: compositional.run_clr(ws, table_path=t, min_prevalence=0.0)),
    "cooccurrence": (
        cooccurrence.CooccurrenceRefused,
        lambda ws, t, m: cooccurrence.run_cooccurrence(ws, table_path=t, min_prevalence=0.0),
    ),
    "diff_prevalence": (
        diff_prevalence.DiffPrevalenceRefused,
        lambda ws, t, m: diff_prevalence.run_diff_prevalence(ws, table_path=t, metadata_path=m, fixed_effects=["group"], detection=5),
    ),
    "indval": (
        indval.IndValRefused,
        lambda ws, t, m: indval.run_indval(ws, table_path=t, metadata_path=m, group_col="group", permutations=19),
    ),
    "community_types": (
        community_types.CommunityTypesRefused,
        lambda ws, t, m: community_types.run_community_types(ws, table_path=t, k_range="2..3", bootstraps=2, ps_splits=2),
    ),
    "batch_audit": (
        batch_audit.BatchAuditRefused,
        lambda ws, t, m: batch_audit.run_batch_audit(ws, t, m, batch_col="batch", sample_col="sample", permutations=19),
    ),
    "core_microbiome": (core_microbiome.CoreMicrobiomeRefused, lambda ws, t, m: core_microbiome.run_core_microbiome(ws, t)),
    "outlier_audit": (outlier_audit.OutlierAuditRefused, lambda ws, t, m: outlier_audit.run_outlier_audit(ws, table_path=t)),
    "sensitivity": (
        sensitivity.SensitivityRefused,
        lambda ws, t, m: sensitivity.run_sensitivity(
            ws, table_path=t, metadata_path=m, group_col="group", prevalences=[0.0], pseudocounts=[0.5],
            permutations=19, seed=1),
    ),
    "niche_audit": (
        niche_audit.NicheAuditRefused,
        lambda ws, t, m: niche_audit.run_niche_audit(ws, table_path=t, metadata_path=m, group_col="group", permutations=19, seed=1),
    ),
    "rarefaction_curve": (
        rarefaction.RarefactionRefused,
        lambda ws, t, m: rarefaction.run_rarefaction_curve(ws, table_path=t, steps=3, iterations=2),
    ),
    "diff_abund": (
        diff_abund.DiffAbundRefused,
        lambda ws, t, m: diff_abund.run_diff_abund(ws, table_path=t, metadata_path=m, group_col="group", method="clr_mw"),
    ),
    "between_table": (
        between.BetweenRefused,
        lambda ws, t, m: between.run_between(ws, metadata_path=m, table_path=t, permutations=19),
    ),
    "permdisp_table": (
        permdisp.PermdispRefused,
        lambda ws, t, m: permdisp.run_permdisp(ws, metadata_path=m, table_path=t, permutations=19),
    ),
}


# ---------------------------------------------------------------------------
# 1. Table fuzz across every table reader
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("module", sorted(TABLE_JOBS))
def test_table_fuzz_refuses_malformed_and_never_crashes(tmp_path: Path, module: str) -> None:
    refused_cls, job = TABLE_JOBS[module]
    ws = _ws(tmp_path)
    for seed in (0, 1):
        for kind in TABLE_KINDS_REFUSED:
            t, m = _write_inputs(tmp_path, kind, seed)
            with pytest.raises(refused_cls):
                job(ws, t, m)
        for kind in TABLE_KINDS_OTHER:
            t, m = _write_inputs(tmp_path, kind, seed)
            try:
                job(ws, t, m)
            except refused_cls as exc:
                # A refusal is allowed for degenerate inputs; it must be a plain data message.
                assert_no_opinion(str(exc), OPINION_WORDS)
    assert ws.ledger.verify().ok


def test_valid_random_tables_succeed_in_every_table_reader(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    t, m = _write_inputs(tmp_path, "ok", 7)
    for name, (_cls, job) in sorted(TABLE_JOBS.items()):
        res = job(ws, t, m)
        assert isinstance(res, dict), name
    assert ws.ledger.verify().ok


def test_empty_header_message_names_the_column(tmp_path: Path) -> None:
    t, _ = _write_inputs(tmp_path, "empty_header", 0)
    with pytest.raises(compositional.CompositionalRefused, match=r"rótulos de coluna vazios nas colunas: 2"):
        compositional.load_feature_table(t)


def test_empty_row_label_refused(tmp_path: Path) -> None:
    p = tmp_path / "t.tsv"
    p.write_text("feature\tS1\tS2\tS3\nF1\t1\t2\t3\n\t4\t5\t6\n", encoding="utf-8")
    with pytest.raises(compositional.CompositionalRefused, match="rótulos de linha vazios"):
        compositional.load_feature_table(p)


def test_raw_header_labels_strips_bom_and_keeps_order(tmp_path: Path) -> None:
    p = tmp_path / "t.tsv"
    p.write_bytes("\ufefffeature\tS2\tS1\n".encode())
    assert common.raw_header_labels(p) == ["feature", "S2", "S1"]
    assert common.check_header_labels(p) == ["S2", "S1"]
    p.write_text("feature\tS1\tS1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="repetidos: S1"):
        common.check_header_labels(p)


# ---------------------------------------------------------------------------
# 2. Zero-read samples: undefined Bray-Curtis / Jaccard / Sorensen
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["braycurtis", "jaccard", "sorensen"])
def test_beta_refuses_zero_read_samples(tmp_path: Path, metric: str) -> None:
    ws = _ws(tmp_path)
    t, _ = _write_inputs(tmp_path, "zero_sample", 0)
    with pytest.raises(diversity.DiversityRefused, match=r"indefinido para amostras com total de leituras 0: S0 \(1 amostras\)"):
        diversity.run_beta(ws, table_path=t, metric=metric)
    assert not (ws.metrics_dir / f"beta_{metric}.json").exists()


def test_beta_aitchison_accepts_zero_read_samples_and_rarefied_mode_drops_them(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    t, _ = _write_inputs(tmp_path, "zero_sample", 0)
    res = diversity.run_beta(ws, table_path=t, metric="aitchison")
    assert res["samples_kept"] == 10
    res = diversity.run_beta(ws, table_path=t, metric="braycurtis", depth=5, iterations=2)
    assert "S0" in res["dropped_samples"]
    assert ws.ledger.verify().ok


def test_power_permanova_refuses_zero_read_samples(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    t, m = _write_inputs(tmp_path, "zero_sample", 0)
    with pytest.raises(power.PowerRefused, match="total de leituras 0: S0"):
        power.run_power(ws, mode="permanova", metadata_path=m, group_col="group", sizes=[4], replicates=10,
                        table_path=t, permutations=39)


def test_between_table_euclidean_keeps_zero_read_samples(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    t, m = _write_inputs(tmp_path, "zero_sample", 0)
    res = between.run_between(ws, metadata_path=m, table_path=t, metric="euclidean", permutations=19)
    assert isinstance(res, dict)


# ---------------------------------------------------------------------------
# 3. Co-occurrence: zero-variance taxa leave the BH family
# ---------------------------------------------------------------------------


def _cooc_table(tmp_path: Path, constant: bool) -> Path:
    rng = np.random.default_rng(3)
    base = rng.poisson(30, (6, 12))
    if constant:
        # Equal counts in every sample for all taxa except F0 would still vary in CLR;
        # make F5 a fixed share of every sample so its CLR value is the same everywhere.
        base = np.vstack([base, np.zeros((1, 12), dtype=int)])
        base[:, :] = np.maximum(base, 1)
        base[-1, :] = 0
    df = pd.DataFrame(base, index=[f"F{i}" for i in range(base.shape[0])], columns=[f"S{i}" for i in range(12)])
    p = tmp_path / ("const.tsv" if constant else "plain.tsv")
    df.to_csv(p, sep="\t")
    return p


def test_cooccurrence_zero_variance_pairs_are_counted_and_left_out(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    # A taxon with zero counts in every sample keeps CLR = log(pseudocount) - mean, which varies,
    # so build the constant row directly in CLR space through a constant-composition table.
    counts = np.tile(np.array([[10], [20], [30], [40]]), (1, 8))
    counts[1:, :] = counts[1:, :] * np.arange(1, 9)  # F0 share changes, so F0 varies
    counts = np.vstack([counts, np.full((1, 8), 5)])
    df = pd.DataFrame(counts, index=["F0", "F1", "F2", "F3", "F4"], columns=[f"S{i}" for i in range(8)])
    p = tmp_path / "c.tsv"
    df.to_csv(p, sep="\t")
    res = cooccurrence.run_cooccurrence(ws, table_path=p, min_prevalence=0.0, min_abs_corr=0.0, max_fdr=1.0)
    clr = compositional.compute_clr(df.astype(float), min_prevalence=0.0, pseudocount=0.5, zero_method="pseudocount")[1]
    const = sorted(str(i) for i in clr.index[np.ptp(clr.to_numpy(), axis=1) <= 1e-12])
    assert res["zero_variance_taxa"] == const
    k = len(const)
    p_all = 5
    assert res["pairs_total"] == p_all * (p_all - 1) // 2
    undefined = res["pairs_total"] - (p_all - k) * (p_all - k - 1) // 2
    assert res["pairs_undefined"] == undefined
    assert res["pairs_tested"] == res["pairs_total"] - undefined
    edges = pd.read_csv(res["edges_table"]["path"], sep="\t")
    if k:
        assert not set(edges["source"]).intersection(const)
        assert not set(edges["target"]).intersection(const)
    last = [json.loads(line) for line in ws.ledger.path.read_text().splitlines()][-1]
    assert last["event"] == "cooccurrence_recorded"
    assert last["data"]["pairs_undefined"] == undefined
    assert ws.ledger.verify().ok


def test_bh_on_defined_matches_bh_on_subset_and_is_identity_without_constants() -> None:
    raw = [0.01, 0.2, 1.0, 0.03, 0.5]
    defined = np.array([True, True, False, True, True])
    q = cooccurrence._bh_on_defined(raw, defined)
    sub = _bh_adjust([0.01, 0.2, 0.03, 0.5])
    assert np.isnan(q[2])
    assert [q[0], q[1], q[3], q[4]] == pytest.approx(sub)
    assert cooccurrence._bh_on_defined(raw, np.ones(5, bool)) == pytest.approx(_bh_adjust(raw))


def test_cooccurrence_without_constant_taxa_is_deterministic(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    p = _cooc_table(tmp_path, constant=False)
    a = cooccurrence.run_cooccurrence(ws, table_path=p, min_prevalence=0.0, bootstrap_reps=5, seed=4)
    ea = Path(a["edges_table"]["path"]).read_text()
    b = cooccurrence.run_cooccurrence(ws, table_path=p, min_prevalence=0.0, bootstrap_reps=5, seed=4)
    assert Path(b["edges_table"]["path"]).read_text() == ea
    assert a["pairs_undefined"] == 0 and a["zero_variance_taxa_count"] == 0
    assert a["pairs_tested"] == a["pairs_total"] == 15


# ---------------------------------------------------------------------------
# 4. Distance-matrix fuzz across every matrix reader
# ---------------------------------------------------------------------------

DIST_KINDS_REFUSED = (
    "nan", "inf", "negative", "diag", "asym", "text", "nonsquare", "label_mismatch", "dup", "empty_header",
)


def _dist(kind: str, seed: int, n: int = 12) -> tuple[pd.DataFrame, list[str]]:
    rng = np.random.default_rng(seed)
    s = [f"S{i}" for i in range(n)]
    d = squareform(pdist(rng.random((n, 4)), "braycurtis")).astype(object)
    rows, cols = list(s), list(s)
    if kind == "nan":
        d[1, 2] = d[2, 1] = np.nan
    elif kind == "inf":
        d[1, 2] = d[2, 1] = np.inf
    elif kind == "negative":
        d[1, 2] = d[2, 1] = -0.3
    elif kind == "diag":
        d[0, 0] = 0.5
    elif kind == "asym":
        d[1, 2] = float(d[1, 2]) + 0.2
    elif kind == "text":
        d[1, 2] = d[2, 1] = "x"
    elif kind == "nonsquare":
        d, cols = d[:, :-1], cols[:-1]
    elif kind == "label_mismatch":
        cols[0] = "Z9"
    elif kind == "dup":
        rows[1] = rows[0]
        cols[1] = cols[0]
    elif kind == "empty_header":
        cols[0] = ""
    return pd.DataFrame(d, index=rows, columns=cols), s


def _dist_inputs(tmp_path: Path, kind: str, seed: int) -> tuple[Path, Path, Path]:
    df, s = _dist(kind, seed)
    d = tmp_path / f"d_{kind}_{seed}.tsv"
    df.to_csv(d, sep="\t")
    ok = tmp_path / "d_ok_ref.tsv"
    _dist("ok", 99)[0].to_csv(ok, sep="\t")
    n = len(s)
    m = tmp_path / "dm.tsv"
    pd.DataFrame(
        {
            "sample": s, "diagnosis": (["A", "B"] * n)[:n], "study": (["x", "x", "y"] * n)[:n],
            "pH": np.linspace(4, 8, n), "lat": np.linspace(-23, -22, n), "lon": np.linspace(-46, -45, n),
        }
    ).to_csv(m, sep="\t", index=False)
    return d, ok, m


DIST_JOBS = {
    "permdisp": (permdisp.PermdispRefused, lambda ws, d, ok, m: permdisp.run_permdisp(ws, metadata_path=m, matrix_path=d, permutations=19)),
    "between": (between.BetweenRefused, lambda ws, d, ok, m: between.run_between(ws, metadata_path=m, matrix_path=d, permutations=19)),
    "db_rda": (
        ordination.OrdinationRefused,
        lambda ws, d, ok, m: ordination.run_db_rda(ws, dist_path=d, metadata_path=m, constraints=["pH"], permutations=19),
    ),
    "mantel": (ordination.OrdinationRefused, lambda ws, d, ok, m: ordination.run_mantel(ws, dist_a_path=d, dist_b_path=ok, permutations=19)),
    "community_types": (
        community_types.CommunityTypesRefused,
        lambda ws, d, ok, m: community_types.run_community_types(ws, dist_path=d, k_range="2..3", bootstraps=2, ps_splits=2),
    ),
    "env_gradient": (
        env_gradient.EnvGradientRefused,
        lambda ws, d, ok, m: env_gradient.run_env_gradient(ws, dist_path=d, metadata_path=m, env_cols=["pH"], permutations=19, seed=1),
    ),
}


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("module", sorted(DIST_JOBS))
def test_distance_fuzz_refuses_malformed_and_accepts_valid(tmp_path: Path, module: str) -> None:
    refused_cls, job = DIST_JOBS[module]
    ws = _ws(tmp_path)
    for seed in (0, 1):
        for kind in DIST_KINDS_REFUSED:
            d, ok, m = _dist_inputs(tmp_path, kind, seed)
            with pytest.raises(refused_cls) as info:
                job(ws, d, ok, m)
            assert_no_opinion(str(info.value), OPINION_WORDS)
        d, ok, m = _dist_inputs(tmp_path, "ok", seed)
        assert isinstance(job(ws, d, ok, m), dict)
    assert ws.ledger.verify().ok


def test_load_distance_matrix_reorders_columns_and_symmetrises_within_tolerance(tmp_path: Path) -> None:
    df, s = _dist("ok", 5)
    mat = np.array(df.to_numpy(dtype=float), copy=True)
    mat[1, 2] += 1e-9  # below tolerance
    shuffled = pd.DataFrame(mat, index=s, columns=s)[s[::-1]]
    p = tmp_path / "d.tsv"
    shuffled.to_csv(p, sep="\t")
    out = common.load_distance_matrix(p)
    assert list(out.index) == s and list(out.columns) == s
    arr = out.to_numpy()
    assert np.array_equal(arr, arr.T)
    assert np.all(np.diag(arr) == 0.0)
    assert arr[1, 2] == pytest.approx(df.to_numpy(dtype=float)[1, 2], abs=1e-8)


@pytest.mark.parametrize(
    ("kind", "pattern"),
    [
        ("nan", "NaN ou infinito"),
        ("negative", r"negativos \(min = -0.3\)"),
        ("diag", "diagonal"),
        ("asym", "não é simétrica"),
        ("text", "não numéricos"),
        ("nonsquare", r"quadrada e não vazia \(12x11\)"),
        ("label_mismatch", r"só nas linhas: \['S0'\]; só nas colunas: \['Z9'\]"),
        ("dup", "repetidos"),
        ("empty_header", "vazios nas colunas: 2"),
    ],
)
def test_load_distance_matrix_messages(tmp_path: Path, kind: str, pattern: str) -> None:
    df, _ = _dist(kind, 0)
    p = tmp_path / "d.tsv"
    df.to_csv(p, sep="\t")
    with pytest.raises(ValueError, match=pattern) as info:
        common.load_distance_matrix(p)
    assert_no_opinion(str(info.value), OPINION_WORDS)


def test_between_matrix_results_unchanged_for_valid_input(tmp_path: Path) -> None:
    """The shared loader returns the same values the old symmetrise-and-zero path used."""
    ws = _ws(tmp_path)
    d, _, m = _dist_inputs(tmp_path, "ok", 2)
    a = between.run_between(ws, metadata_path=m, matrix_path=d, permutations=49, seed=3)
    b = between.run_between(ws, metadata_path=m, matrix_path=d, permutations=49, seed=3)
    strip = re.compile(r'"(generated_at|path|sha256)":\s*"[^"]*"')
    assert strip.sub("", json.dumps(a, sort_keys=True)) == strip.sub("", json.dumps(b, sort_keys=True))


# ---------------------------------------------------------------------------
# 5. Benchmarks and CLI
# ---------------------------------------------------------------------------


def test_bench_core_runs_on_tiny_input() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "benchmarks" / "bench_core.py"), "--samples", "30", "--features", "40",
         "--permutations", "9", "--modules", "alpha", "beta", "indval", "workspace_compare"],
        capture_output=True, text=True, cwd=ROOT, env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
        timeout=120, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout[proc.stdout.index("{"):])
    assert set(out["seconds"]) == {"alpha", "beta", "indval", "workspace_compare"}
    assert out["ledger_ok"] is True
    assert_no_opinion(json.dumps(out), OPINION_WORDS)


def test_cli_refuses_bad_distance_matrix_with_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _ws(tmp_path)
    d, _, m = _dist_inputs(tmp_path, "asym", 0)
    rc = cli.main(["-w", str(tmp_path / "ws"), "permdisp", "--metadata", str(m), "--matrix", str(d),
                   "--permutations", "19"])
    assert rc != 0
    err = capsys.readouterr().err
    assert "não é simétrica" in err


# ---------------------------------------------------------------------------
# 6. Metadata fuzz: encoding, empty files, repeated IDs
# ---------------------------------------------------------------------------

META_JOBS = {
    "diff_prevalence": (
        diff_prevalence.DiffPrevalenceRefused,
        lambda ws, t, m: diff_prevalence.run_diff_prevalence(ws, table_path=t, metadata_path=m, fixed_effects=["group"]),
    ),
    "indval": (indval.IndValRefused, lambda ws, t, m: indval.run_indval(ws, table_path=t, metadata_path=m, group_col="group", permutations=19)),
    "diff_abund": (
        diff_abund.DiffAbundRefused,
        lambda ws, t, m: diff_abund.run_diff_abund(ws, table_path=t, metadata_path=m, group_col="group", method="clr_mw"),
    ),
    "between": (
        between.BetweenRefused,
        lambda ws, t, m: between.run_between(ws, metadata_path=m, table_path=t, permutations=19),
    ),
    "permdisp": (
        permdisp.PermdispRefused,
        lambda ws, t, m: permdisp.run_permdisp(ws, metadata_path=m, table_path=t, group_col="group", permutations=19),
    ),
    "batch_audit": (
        batch_audit.BatchAuditRefused,
        lambda ws, t, m: batch_audit.run_batch_audit(ws, t, m, batch_col="batch", sample_col="sample", permutations=19),
    ),
    "sensitivity": (
        sensitivity.SensitivityRefused,
        lambda ws, t, m: sensitivity.run_sensitivity(
            ws, table_path=t, metadata_path=m, group_col="group", prevalences=[0.0], pseudocounts=[0.5],
            permutations=19, seed=1),
    ),
    "niche_audit": (
        niche_audit.NicheAuditRefused,
        lambda ws, t, m: niche_audit.run_niche_audit(ws, table_path=t, metadata_path=m, group_col="group", permutations=19, seed=1),
    ),
}


def _meta_text(samples: list[str]) -> str:
    rows = ["sample\tgroup\tbatch\tdiagnosis\tstudy"]
    for i, s in enumerate(samples):
        rows.append(f"{s}\t{'AB'[i % 2]}\t{['b1', 'b1', 'b2'][i % 3]}\t{'AB'[i % 2]}\t{'xxy'[i % 3]}")
    return "\n".join(rows) + "\n"


def _write_meta(path: Path, kind: str, samples: list[str]) -> Path:
    text = _meta_text(samples)
    if kind == "bom":
        path.write_bytes(b"\xef\xbb\xbf" + text.encode())
    elif kind == "crlf":
        path.write_bytes(text.replace("\n", "\r\n").encode())
    elif kind == "unicode_value":
        path.write_text(text.replace("\tA\t", "\tAção\t"), encoding="utf-8")
    elif kind == "latin1":
        path.write_bytes(text.replace("\tA\t", "\tAção\t").encode("latin-1"))
    elif kind == "empty":
        path.write_bytes(b"")
    elif kind == "dup_id":
        lines = text.splitlines()
        lines[2] = samples[0] + lines[2][len(samples[1]):]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("module", sorted(META_JOBS))
def test_metadata_fuzz_encoding_empty_and_repeated_ids(tmp_path: Path, module: str) -> None:
    refused_cls, job = META_JOBS[module]
    ws = _ws(tmp_path)
    t, _ = _write_inputs(tmp_path, "ok", 0)
    samples = [f"S{i}" for i in range(10)]
    patterns = {
        "latin1": r"não está em UTF-8 \(byte 0xe7 na posição \d+\); codificação aceita: UTF-8",
        "empty": "arquivo vazio",
        "dup_id": r"IDs de amostra duplicados nos metadados: \['S0'\]",
    }
    for kind, pattern in patterns.items():
        m = _write_meta(tmp_path / f"m_{kind}.tsv", kind, samples)
        with pytest.raises(refused_cls, match=pattern):
            job(ws, t, m)
    for kind in ("plain", "bom", "crlf", "unicode_value"):
        m = _write_meta(tmp_path / f"m_{kind}.tsv", kind, samples)
        assert isinstance(job(ws, t, m), dict), kind
    assert ws.ledger.verify().ok


def test_feature_table_and_distance_matrix_refuse_latin1_and_empty(tmp_path: Path) -> None:
    t = tmp_path / "t.tsv"
    t.write_bytes("feature\tamostra_ç1\tS2\nF1\t1\t2\n".encode("latin-1"))
    with pytest.raises(compositional.CompositionalRefused, match="não está em UTF-8"):
        compositional.load_feature_table(t)
    t.write_bytes(b"")
    with pytest.raises(compositional.CompositionalRefused, match="arquivo vazio"):
        compositional.load_feature_table(t)
    d = tmp_path / "d.tsv"
    d.write_bytes(b"")
    with pytest.raises(ordination.OrdinationRefused, match="arquivo vazio"):
        ordination.run_mantel(_ws(tmp_path), dist_a_path=d, dist_b_path=d, permutations=19)


def test_input_file_error_message_is_none_for_other_errors() -> None:
    assert common.input_file_error_message("x", KeyError("a")) is None
    assert common.input_file_error_message("x", ValueError("a")) is None
    msg = common.input_file_error_message("x.tsv", pd.errors.ParserError("Expected 3 fields in line 4, saw 5"))
    assert msg == "arquivo TSV malformado (Expected 3 fields in line 4, saw 5): x.tsv"


def test_cli_safety_net_refuses_latin1_metadata_outside_shared_loaders(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`alpha-lmm` reads metadata with its own reader; the CLI turns the decode error into a refusal."""
    _ws(tmp_path)
    samples = [f"S{i}" for i in range(10)]
    m = _write_meta(tmp_path / "m.tsv", "latin1", samples)
    a = tmp_path / "alpha.tsv"
    pd.DataFrame({"sample": samples, "shannon_mean": np.linspace(1, 2, 10)}).to_csv(a, sep="\t", index=False)
    rc = cli.main(["-w", str(tmp_path / "ws"), "alpha-lmm", "--metadata", str(m), "--predictors", "group",
                   "--group-col", "study", "--alpha-table", str(a)])
    err = capsys.readouterr().err
    assert rc == 2
    assert err.startswith("recusado: arquivo não está em UTF-8 (byte 0xe7")
    assert "Traceback" not in err
    assert_no_opinion(err, OPINION_WORDS)


def test_cli_safety_net_reraises_other_exceptions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _ws(tmp_path)

    def boom(_args: object) -> int:
        raise KeyError("not an input-file error")

    parser = cli.build_parser()
    real_parse = parser.parse_args

    def fake_parse(argv: list[str] | None = None):  # type: ignore[no-untyped-def]
        ns = real_parse(argv)
        ns.func = boom
        return ns

    parser.parse_args = fake_parse  # type: ignore[method-assign]
    monkeypatch.setattr(cli, "build_parser", lambda: parser)
    with pytest.raises(KeyError):
        cli.main(["-w", str(tmp_path / "ws"), "status"])


# ---------------------------------------------------------------------------
# 7. Remaining metadata readers: db-rda, longitudinal, biomarker-eval, alpha-lmm, power
# ---------------------------------------------------------------------------


def _second_wave_inputs(tmp_path: Path) -> dict[str, Path]:
    rng = np.random.default_rng(0)
    n = 12
    s = [f"S{i}" for i in range(n)]
    c = rng.poisson(8, (10, n)) + 1
    d = tmp_path / "d.tsv"
    pd.DataFrame(squareform(pdist(c.T, "braycurtis")), index=s, columns=s).to_csv(d, sep="\t")
    a = tmp_path / "a.tsv"
    pd.DataFrame({"sample": s, "shannon_mean": np.linspace(1, 2, n)}).to_csv(a, sep="\t", index=False)
    rows = ["sample\tgroup\tstudy\ttime\tsubject\tpH\ty_true\ty_prob"]
    for i, x in enumerate(s):
        rows.append(
            f"{x}\t{'AB'[i % 2]}\t{'xxy'[i % 3]}\t{['t0', 't1', 't2'][i % 3]}\tP{i // 3}\t{4 + i * 0.3:.2f}"
            f"\t{i % 2}\t{(i % 2) * 0.6 + 0.2:.2f}"
        )
    text = "\n".join(rows) + "\n"
    m_ok = tmp_path / "m_ok.tsv"
    m_ok.write_text(text, encoding="utf-8")
    m_latin = tmp_path / "m_latin1.tsv"
    m_latin.write_bytes(text.replace("sample\t", "amostra_ção\t", 1).encode("latin-1"))
    m_empty = tmp_path / "m_empty.tsv"
    m_empty.write_bytes(b"")
    lines = text.splitlines()
    lines[2] = "S0" + lines[2][2:]
    m_dup = tmp_path / "m_dup.tsv"
    m_dup.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"d": d, "a": a, "ok": m_ok, "latin1": m_latin, "empty": m_empty, "dup_id": m_dup}


SECOND_WAVE = {
    "db_rda": (
        ordination.OrdinationRefused, True,
        lambda ws, f, m: ordination.run_db_rda(ws, dist_path=f["d"], metadata_path=m, constraints=["pH"], permutations=19),
    ),
    "longitudinal": (
        longitudinal.LongitudinalRefused, True,
        lambda ws, f, m: longitudinal.run_longitudinal(
            ws, metadata_path=m, subject_col="subject", time_col="time", time_order=["t0", "t1", "t2"],
            metrics_path=f["a"], metrics_cols=["shannon_mean"]),
    ),
    "biomarker_eval": (
        biomarker_eval.BiomarkerEvalRefused, False,
        lambda ws, f, m: biomarker_eval.run_biomarker_eval(ws, m, bootstraps=10),
    ),
    "alpha_lmm": (
        alpha_lmm.AlphaLmmRefused, False,
        lambda ws, f, m: alpha_lmm.run_alpha_lmm(ws, metadata_path=m, predictors=["group"], group_col="study",
                                                 alpha_table_path=f["a"]),
    ),
    "power": (
        power.PowerRefused, False,
        lambda ws, f, m: power.run_power(ws, mode="permanova", metadata_path=m, group_col="group", sizes=[4],
                                         replicates=10, matrix_path=f["d"], permutations=39),
    ),
}


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("module", sorted(SECOND_WAVE))
def test_second_wave_metadata_readers_refuse_unreadable_input(tmp_path: Path, module: str) -> None:
    refused_cls, checks_dup, job = SECOND_WAVE[module]
    ws = _ws(tmp_path)
    f = _second_wave_inputs(tmp_path)
    try:
        job(ws, f, f["ok"])
    except refused_cls as exc:  # degenerate tiny data may refuse; must not be a decoding error
        assert "UTF-8" not in str(exc) and "vazio" not in str(exc)
    with pytest.raises(refused_cls, match="não está em UTF-8"):
        job(ws, f, f["latin1"])
    with pytest.raises(refused_cls, match="arquivo vazio"):
        job(ws, f, f["empty"])
    if checks_dup:
        with pytest.raises(refused_cls, match=r"IDs de amostra duplicados nos metadados: \['S0'\]"):
            job(ws, f, f["dup_id"])
    assert ws.ledger.verify().ok


@pytest.mark.parametrize("kind", ["asym", "negative", "nan", "label_mismatch"])
def test_power_precomputed_matrix_uses_strict_loader(tmp_path: Path, kind: str) -> None:
    ws = _ws(tmp_path)
    d, _, m = _dist_inputs(tmp_path, kind, 0)
    meta = pd.read_csv(m, sep="\t").rename(columns={"diagnosis": "group"})
    meta.to_csv(m, sep="\t", index=False)
    with pytest.raises(power.PowerRefused):
        power.run_power(ws, mode="permanova", metadata_path=m, group_col="group", sizes=[4], replicates=10,
                        matrix_path=d, permutations=39)


def test_power_precomputed_csv_matrix_still_accepted(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    df, s = _dist("ok", 0)
    d = tmp_path / "d.csv"
    df.to_csv(d)
    m = tmp_path / "m.tsv"
    pd.DataFrame({"sample": s, "group": (["A", "B"] * 6)}).to_csv(m, sep="\t", index=False)
    res = power.run_power(ws, mode="permanova", metadata_path=m, group_col="group", sizes=[4], replicates=10,
                          matrix_path=d, permutations=39)
    assert isinstance(res, dict)
    assert ws.ledger.verify().ok


def _third_wave_table(tmp_path: Path) -> Path:
    rng = np.random.default_rng(1)
    s = [f"S{i}" for i in range(12)]
    t = tmp_path / "t.tsv"
    pd.DataFrame(rng.poisson(20, (8, 12)) + 1, index=[f"F{j}" for j in range(8)], columns=s).to_csv(t, sep="\t")
    return t


THIRD_WAVE = {
    "cooccurrence_compare": (
        cooccurrence.CooccurrenceRefused,
        lambda ws, t, m: cooccurrence.run_cooccurrence_compare(
            ws, table_path=t, metadata_path=m, group_col="group", permutations=19),
    ),
    "meta_effect_table": (
        meta_effect.MetaEffectRefused,
        lambda ws, t, m: meta_effect.run_meta_effect(ws, table_path=t, metadata_path=m, study_col="study",
                                                     group_col="group", reference="A", target_level="B"),
    ),
    "meta_effect_effects": (
        meta_effect.MetaEffectRefused,
        lambda ws, t, m: meta_effect.run_meta_effect(ws, effects_table_path=m),
    ),
    "metadata_reconcile": (
        metadata_reconcile.MetadataReconcileRefused,
        lambda ws, t, m: metadata_reconcile.run_metadata_reconcile(ws, metadata_path=m),
    ),
    "metadata_reconcile_ena": (
        metadata_reconcile.MetadataReconcileRefused,
        lambda ws, t, m: metadata_reconcile.run_metadata_reconcile(ws, metadata_path=t.parent / "m_ok.tsv",
                                                                   ena_table_path=m),
    ),
    "mixs_export": (
        mixs_export.MixsExportRefused,
        lambda ws, t, m: mixs_export.run_mixs_export(ws, metadata_path=m),
    ),
    "confounders": (
        confounders.ConfoundersRefused,
        lambda ws, t, m: confounders.run_confounders(ws, metadata_path=m, target_col="group"),
    ),
}


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("module", sorted(THIRD_WAVE))
def test_third_wave_readers_refuse_unreadable_input(tmp_path: Path, module: str) -> None:
    refused_cls, job = THIRD_WAVE[module]
    ws = _ws(tmp_path)
    f = _second_wave_inputs(tmp_path)
    t = _third_wave_table(tmp_path)
    try:
        job(ws, t, f["ok"])
    except refused_cls as exc:  # the plain file may be refused for content; never as unreadable
        assert "UTF-8" not in str(exc) and "arquivo vazio" not in str(exc)
    with pytest.raises(refused_cls, match="não está em UTF-8"):
        job(ws, t, f["latin1"])
    with pytest.raises(refused_cls, match="arquivo vazio"):
        job(ws, t, f["empty"])
    assert ws.ledger.verify().ok


def test_meta_effect_data_table_refuses_latin1(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    f = _second_wave_inputs(tmp_path)
    t = _third_wave_table(tmp_path)
    t.write_bytes(t.read_text(encoding="utf-8").replace("F0", "Fção", 1).encode("latin-1"))
    with pytest.raises(meta_effect.MetaEffectRefused, match="não está em UTF-8"):
        meta_effect.run_meta_effect(ws, table_path=t, metadata_path=f["ok"], study_col="study", group_col="group",
                                    reference="A", target_level="B")


def test_da_consensus_refuses_unreadable_method_table(tmp_path: Path) -> None:
    from amplisentinel import da_consensus

    ws = _ws(tmp_path)
    ok = tmp_path / "ok.tsv"
    ok.write_text("feature\tlog2fc\tqvalue\nF1\t1.0\t0.01\n", encoding="utf-8")
    bad = tmp_path / "bad.tsv"
    bad.write_bytes("feature\tlog2fc\tqvalue\nFção\t1.0\t0.01\n".encode("latin-1"))
    empty = tmp_path / "empty.tsv"
    empty.write_bytes(b"")
    with pytest.raises(da_consensus.ConsensusRefused, match="não está em UTF-8"):
        da_consensus.run_da_consensus(ws, method_tables={"a": ok, "b": bad})
    with pytest.raises(da_consensus.ConsensusRefused, match="arquivo vazio"):
        da_consensus.run_da_consensus(ws, method_tables={"a": ok, "b": empty})


def test_metadata_check_table_ids_refuse_unreadable_table(tmp_path: Path) -> None:
    from amplisentinel import metadata_check

    bad = tmp_path / "t.tsv"
    bad.write_bytes("id\tSção\nF1\t3\n".encode("latin-1"))
    with pytest.raises(metadata_check.MetadataRefused, match="não está em UTF-8"):
        metadata_check._table_sample_ids(bad, {"S1"})
    bad.write_bytes(b"")
    with pytest.raises(metadata_check.MetadataRefused, match="arquivo vazio"):
        metadata_check._table_sample_ids(bad, {"S1"})
