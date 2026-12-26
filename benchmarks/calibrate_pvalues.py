"""Share of p-values at or below 0.05 when the data hold no difference at all.

Every scenario draws random counts in which the tested variable has no effect, runs
the command and collects its p-values. A test that keeps its error rate gives about
5% of them at or below 0.05. Nothing is written outside a temporary folder.

    PYTHONPATH=. python benchmarks/calibrate_pvalues.py --repeats 100
"""

from __future__ import annotations

import argparse
import contextlib
import io
import tempfile
import warnings
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from amplisentinel.workspace import Workspace

PERMUTATIONS = 99


class Draw:
    """One random data set and the files written for it."""

    def __init__(self, folder: Path, ws: Workspace, seed: int) -> None:
        self.folder, self.ws, self.seed = folder, ws, seed
        self.rng = np.random.default_rng(seed)

    def counts(self, n: int, features: int = 30, shift: Any = 0.0) -> pd.DataFrame:
        log_mean = self.rng.normal(3, 1, size=(features, 1)) + self.rng.normal(0, 0.7, size=(features, n)) + shift
        return pd.DataFrame(
            self.rng.poisson(np.exp(log_mean)),
            index=pd.Index([f"f{i}" for i in range(features)], name="id"),
            columns=[f"s{i}" for i in range(n)],
        )

    def block_shift(self, flag: np.ndarray, sd: float = 1.0) -> np.ndarray:
        """A real difference between blocks, the same for every sample of the block."""
        return np.outer(self.rng.normal(0, sd, 30), flag)

    def write(self, name: str, df: pd.DataFrame, *, index: bool = True) -> Path:
        path = self.folder / name
        df.to_csv(path, sep="\t", index=index)
        return path

    def distances(self, name: str, table: pd.DataFrame) -> Path:
        d = squareform(pdist(table.T.to_numpy(dtype=float), "braycurtis"))
        return self.write(name, pd.DataFrame(d, index=table.columns, columns=table.columns))


def _column(result: dict[str, Any], column: str, **where: str) -> list[float]:
    df = pd.read_csv(result["results_table"]["path"], sep="\t")
    for key, value in where.items():
        df = df[df[key].astype(str) == value]
    return [float(v) for v in df[column].dropna()]


def _two_groups(d: Draw, n: int, covariates: int) -> tuple[Path, Path, list[str]]:
    table = d.counts(n)
    names = [f"z{k}" for k in range(covariates)]
    meta = pd.DataFrame({"sample": table.columns, "diagnosis": ["a"] * (n // 2) + ["b"] * (n - n // 2)})
    for name in names:
        meta[name] = d.rng.normal(size=n)
    return d.write("t.tsv", table), d.write("m.tsv", meta, index=False), names


def _diff_abund(n: int, covariates: int, method: str) -> Callable[[Draw], dict[str, list[float]]]:
    def scenario(d: Draw) -> dict[str, list[float]]:
        from amplisentinel.diff_abund import run_diff_abund

        table, meta, names = _two_groups(d, n, covariates)
        out = run_diff_abund(
            d.ws, table_path=table, metadata_path=meta, reference="a", covariates=names, method=method
        )
        return {"group": _column(out, "p_value")}

    return scenario


def _maaslin(n: int, covariates: int) -> Callable[[Draw], dict[str, list[float]]]:
    def scenario(d: Draw) -> dict[str, list[float]]:
        from amplisentinel.maaslin import run_maaslin

        table, meta, names = _two_groups(d, n, covariates)
        out = run_maaslin(d.ws, table_path=table, metadata_path=meta, fixed_effects=["diagnosis", *names])
        return {"group": _column(out, "p_value", metadata="diagnosis")}

    return scenario


def _diff_prevalence(n: int, depth_covariate: str) -> Callable[[Draw], dict[str, list[float]]]:
    """The taxa are rare, and the second group has three times more reads: only the reads differ."""
    def scenario(d: Draw) -> dict[str, list[float]]:
        from amplisentinel.diff_prevalence import run_diff_prevalence

        group = np.repeat(["a", "b"], n // 2)
        reads = d.rng.lognormal(9, 0.4, n) * np.where(group == "b", 3.0, 1.0)
        share = np.exp(d.rng.normal(-9.5, 0.8, (30, 1)) + d.rng.normal(0, 0.7, (30, n)))
        table = pd.DataFrame(d.rng.poisson(share * reads), index=pd.Index([f"f{i}" for i in range(30)], name="id"),
                             columns=[f"s{i}" for i in range(n)])
        table.loc["common"] = d.rng.poisson(reads)
        meta = pd.DataFrame({"sample": table.columns, "diagnosis": group})
        out = run_diff_prevalence(d.ws, table_path=d.write("t.tsv", table), metadata_path=d.write("m.tsv", meta, index=False),
                                  fixed_effects=["diagnosis"], depth_covariate=depth_covariate)
        return {"group": _column(out, "p_value", metadata="diagnosis")}

    return scenario


def _permdisp(bias_adjust: bool) -> Callable[[Draw], dict[str, list[float]]]:
    def scenario(d: Draw) -> dict[str, list[float]]:
        from amplisentinel.permdisp import run_permdisp

        table = d.counts(18)
        meta = pd.DataFrame({"sample": table.columns, "g": ["a"] * 5 + ["b"] * 13})
        out = run_permdisp(
            d.ws,
            metadata_path=d.write("m.tsv", meta, index=False),
            table_path=d.write("t.tsv", table),
            group_col="g",
            permutations=PERMUTATIONS,
            seed=d.seed,
            bias_adjust=bias_adjust,
        )
        return {"dispersion": [_find(out, "p_value")]}

    return scenario


def _find(node: Any, key: str) -> float:
    """First value of `key`, depth first."""
    if isinstance(node, dict):
        if isinstance(node.get(key), (int, float)):
            return float(node[key])
        node = list(node.values())
    if isinstance(node, list):
        for item in node:
            value = _find(item, key)
            if np.isfinite(value):
                return value
    return float("nan")


def _indval(d: Draw) -> dict[str, list[float]]:
    from amplisentinel.indval import run_indval

    table = d.counts(16)
    meta = pd.DataFrame({"sample": table.columns, "g": ["a"] * 5 + ["b"] * 11, "st": d.rng.choice(["x", "y"], 16)})
    out = run_indval(
        d.ws,
        table_path=d.write("t.tsv", table),
        metadata_path=d.write("m.tsv", meta, index=False),
        group_col="g",
        strata_col="st",
        permutations=PERMUTATIONS,
        seed=d.seed,
    )
    return {"features": _column(out, "p_value")}


def _procrustes(d: Draw) -> dict[str, list[float]]:
    from amplisentinel.procrustes import run_procrustes

    block = np.repeat([1, 0], 10)
    a, b = d.counts(20, shift=d.block_shift(block)), d.counts(20, shift=d.block_shift(block))
    meta = pd.DataFrame({"sample": a.columns, "st": np.where(block == 1, "x", "y")})
    out = run_procrustes(
        d.ws,
        input_a_path=d.distances("a.tsv", a),
        input_b_path=d.distances("b.tsv", b),
        input_kind="distance",
        metadata_path=d.write("m.tsv", meta, index=False),
        strata_col="st",
        permutations=PERMUTATIONS,
        seed=d.seed,
    )
    return {"PROTEST": [_find(out, "p_value")]}


def _batch_audit(d: Draw) -> dict[str, list[float]]:
    from amplisentinel.batch_audit import run_batch_audit

    # The batch is real and the target is unevenly spread over it (7 to 3 and 2 to 8)
    block = np.repeat([1, 0], 10)
    table = d.counts(20, shift=d.block_shift(block, 0.7))
    target = ["a"] * 7 + ["b"] * 3 + ["a"] * 2 + ["b"] * 8
    meta = pd.DataFrame({"sample": table.columns, "b": np.where(block == 1, "x", "y"), "g": target})
    out = run_batch_audit(
        d.ws,
        d.write("t.tsv", table),
        d.write("m.tsv", meta, index=False),
        batch_col="b",
        target_col="g",
        permutations=PERMUTATIONS,
        seed=d.seed,
    )["before"]
    return {
        "target, batch ignored": [_find(out["permanova_target"], "p_value")],
        "target, shuffled inside each batch": [_find(out["permanova_target_stratified_by_batch"], "p_value")],
    }


def _alpha_lmm(d: Draw) -> dict[str, list[float]]:
    from amplisentinel.alpha_lmm import run_alpha_lmm

    groups, size = 5, 8
    n = groups * size
    meta = pd.DataFrame({
        "sample": [f"s{i}" for i in range(n)],
        "study": np.repeat([f"g{i}" for i in range(groups)], size),
        "x": d.rng.normal(size=n),
        "two": np.tile(["a", "b"], n // 2),
    })
    shannon = d.rng.normal(size=n) + d.rng.normal(size=groups).repeat(size)
    alpha = pd.DataFrame({"sample": meta["sample"], "shannon": shannon})
    out = run_alpha_lmm(
        d.ws,
        metadata_path=d.write("m.tsv", meta, index=False),
        alpha_table_path=d.write("a.tsv", alpha, index=False),
        predictors=["x", "two"],
        metrics=["shannon"],
    )
    return {"predictors": [float(r["p_value"]) for r in out["results"]]}


def _env_gradient(d: Draw) -> dict[str, list[float]]:
    from amplisentinel.env_gradient import run_env_gradient

    table = d.counts(20)
    meta = pd.DataFrame(d.rng.normal(size=(20, 4)), columns=list("wxyz"))
    meta.insert(0, "sample", table.columns)
    out = run_env_gradient(
        d.ws,
        dist_path=d.distances("d.tsv", table),
        metadata_path=d.write("m.tsv", meta, index=False),
        env_cols=list("wxyz"),
        permutations=PERMUTATIONS,
        seed=d.seed,
    )["bioenv"]
    best = [r for r in out["best_by_size"] if r["size"] == 2]
    return {
        "single variables": [float(r["p_value"]) for r in out["single_variables"]],
        "best pair, `p_value`": [float(r["p_value"]) for r in best],
        "best pair, `p_value_with_search`": [float(r["p_value_with_search"]) for r in best],
    }


def _varpart(d: Draw) -> dict[str, list[float]]:
    from amplisentinel.varpart import run_varpart

    table = d.counts(16)
    meta = pd.DataFrame(d.rng.normal(size=(16, 7)), columns=["a", *(f"z{i}" for i in range(6))])
    meta.insert(0, "sample", table.columns)
    out = run_varpart(
        d.ws,
        dist_path=d.distances("d.tsv", table),
        metadata_path=d.write("m.tsv", meta, index=False),
        blocks={"A": ["a"], "Z": [f"z{i}" for i in range(6)]},
        permutations=PERMUTATIONS,
        seed=d.seed,
    )
    pure = [float(f["p_value"]) for f in out["fractions"] if f.get("p_value") is not None]
    return {"pure fractions": pure}


def _temporal(d: Draw) -> dict[str, list[float]]:
    from amplisentinel.temporal_dynamics import run_temporal_dynamics

    subjects, days = 6, [0, 1, 3, 7, 14, 30]
    table = d.counts(36, shift=d.rng.normal(0, 1, size=(30, subjects)).repeat(6, axis=1))
    meta = pd.DataFrame({
        "sample": table.columns,
        "subject": np.repeat([f"p{i}" for i in range(subjects)], 6),
        "day": days * subjects,
    })
    out = run_temporal_dynamics(
        d.ws,
        table_path=d.write("t.tsv", table),
        metadata_path=d.write("m.tsv", meta, index=False),
        time_col="day",
        subject_col="subject",
        permutations=PERMUTATIONS,
        seed=d.seed,
    )
    return {"time decay": [_find(out, "permutation_p")]}


SCENARIOS: dict[str, Callable[[Draw], dict[str, list[float]]]] = {
    "`diff-abund` ANCOM-BC, 8 samples": _diff_abund(8, 0, "ancombc"),
    "`diff-abund` ANCOM-BC, 20 samples": _diff_abund(20, 0, "ancombc"),
    "`diff-abund` ANCOM-BC, 20 samples, 4 covariates": _diff_abund(20, 4, "ancombc"),
    "`diff-abund` ANCOM-BC, 60 samples": _diff_abund(60, 0, "ancombc"),
    "`diff-abund` CLR + Mann-Whitney, 20 samples": _diff_abund(20, 0, "clr_mw"),
    "`diff-abund` CLR + Welch, 20 samples": _diff_abund(20, 0, "clr_welch"),
    "`maaslin`, 8 samples": _maaslin(8, 0),
    "`maaslin`, 20 samples, 4 covariates": _maaslin(20, 4),
    "`diff-prevalence`, 40 samples, 3 times more reads in one group": _diff_prevalence(40, "reads"),
    "`diff-prevalence --depth-covariate log`, same tables": _diff_prevalence(40, "log"),
    "`diff-prevalence --depth-covariate none`, same tables": _diff_prevalence(40, "none"),
    "`diff-prevalence`, 200 samples, 3 times more reads in one group": _diff_prevalence(200, "reads"),
    "`diff-prevalence --depth-covariate log`, same 200 samples": _diff_prevalence(200, "log"),
    "`permdisp`, 5 and 13 samples": _permdisp(False),
    "`permdisp --bias-adjust`, 5 and 13 samples": _permdisp(True),
    "`indval` with strata, 5 and 11 samples": _indval,
    "`procrustes` with strata, 20 samples": _procrustes,
    "`batch-audit`, 20 samples, uneven batches": _batch_audit,
    "`alpha-lmm`, 5 groups of 8": _alpha_lmm,
    "`env-gradient`, 20 samples, 4 variables": _env_gradient,
    "`varpart`, 16 samples, 6 covariates": _varpart,
    "`temporal-dynamics`, 6 subjects, 6 days": _temporal,
}


def _run(name: str, first: int, repeats: int) -> tuple[str, dict[str, list[float]]]:
    warnings.filterwarnings("ignore")
    found: dict[str, list[float]] = defaultdict(list)
    with tempfile.TemporaryDirectory() as tmp:
        ws = Workspace.create(Path(tmp) / "ws", name="calibration")
        for i in range(first, first + repeats):
            with contextlib.redirect_stdout(io.StringIO()):
                for label, values in SCENARIOS[name](Draw(Path(tmp), ws, i)).items():
                    found[label] += [v for v in values if np.isfinite(v)]
    return name, dict(found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=100, help="random data sets per scenario")
    parser.add_argument("--seed", type=int, default=1, help="first random seed")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(_run, name, args.seed, args.repeats) for name in SCENARIOS]
        done = dict(job.result() for job in jobs)
    print("| Command | Tested | p-values | At or below 0.05 |\n|---|---|---|---|")
    for name in SCENARIOS:
        for label, values in done[name].items():
            print(f"| {name} | {label} | {len(values)} | {100 * float(np.mean(np.array(values) <= 0.05)):.1f}% |")


if __name__ == "__main__":
    main()
