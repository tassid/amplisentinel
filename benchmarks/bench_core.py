"""Runtime benchmark for older (Phase 1/2) modules on a synthetic count table.

Usage (from the repository root):

    PYTHONPATH=. python benchmarks/bench_core.py --samples 500 --features 2000

Uses the same synthetic inputs as ``bench_phase3.py``. Prints one JSON object
with the wall-clock seconds of each module. The workspaces and inputs live in
a temporary folder that is deleted at the end. Reports timings only; it does
not compare them with any target.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from amplisentinel import (
    __version__,
    batch_audit,
    cli,
    community_types,
    cooccurrence,
    core_microbiome,
    diversity,
    indval,
    workspace_compare,
)
from amplisentinel.workspace import Workspace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_phase3 import _inputs

MODULES = (
    "alpha", "beta", "cooccurrence", "indval", "community_types",
    "batch_audit", "core_microbiome", "workspace_compare",
)


def build_jobs(ws: Workspace, tmp: Path, inp: dict[str, Path], permutations: int, seed: int) -> dict:
    """Return name -> zero-argument callable for each benchmarked module."""
    T, M, P, S = inp["table"], inp["meta"], permutations, seed
    # Rarefaction depth: 500 reads, or the smallest sample depth when a tiny table is used.
    depth = int(min(500, pd.read_csv(T, sep="\t", index_col=0).sum(axis=0).min()))

    def _wscompare() -> dict:
        cli.main(["new", str(tmp / "ws2"), "--name", "bench2"])
        return workspace_compare.run_workspace_compare(
            [ws.root, tmp / "ws2"], out_dir=tmp / "wscompare")

    return {
        "alpha": lambda: diversity.run_alpha(ws, table_path=T, depth=depth, iterations=10, seed=S),
        "beta": lambda: diversity.run_beta(ws, table_path=T, metric="braycurtis", seed=S),
        "cooccurrence": lambda: cooccurrence.run_cooccurrence(
            ws, table_path=T, min_prevalence=0.5, bootstrap_reps=0, seed=S),
        "indval": lambda: indval.run_indval(
            ws, table_path=T, metadata_path=M, group_col="group", permutations=P, seed=S),
        "community_types": lambda: community_types.run_community_types(
            ws, table_path=T, metric="braycurtis", method="pam", k_range="2..4",
            bootstraps=5, ps_splits=3, seed=S),
        "batch_audit": lambda: batch_audit.run_batch_audit(
            ws, T, M, batch_col="group", sample_col="sample", permutations=P, seed=S),
        "core_microbiome": lambda: core_microbiome.run_core_microbiome(ws, T, seed=S),
        "workspace_compare": _wscompare,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", type=int, default=500, help="number of synthetic samples")
    ap.add_argument("--features", type=int, default=2000, help="number of synthetic features")
    ap.add_argument("--permutations", type=int, default=99, help="permutations per test")
    ap.add_argument("--seed", type=int, default=1, help="seed for synthetic data and analyses")
    ap.add_argument("--modules", nargs="*", choices=MODULES, default=list(MODULES), help="modules to time")
    args = ap.parse_args(argv)

    tmp = Path(tempfile.mkdtemp(prefix="amplisentinel_bench_core_"))
    try:
        cli.main(["new", str(tmp / "ws"), "--name", "bench"])
        ws = Workspace.open(tmp / "ws")
        inp = _inputs(tmp, args.samples, args.features, args.seed)
        jobs = build_jobs(ws, tmp, inp, args.permutations, args.seed)
        timings: dict[str, float] = {}
        for name in args.modules:
            t0 = time.perf_counter()
            jobs[name]()
            timings[name] = round(time.perf_counter() - t0, 3)
        out = {
            "amplisentinel_version": __version__,
            "python": platform.python_version(),
            "machine": platform.machine(),
            "samples": args.samples,
            "features": args.features,
            "permutations": args.permutations,
            "seed": args.seed,
            "seconds": timings,
            "ledger_ok": ws.ledger.verify().ok,
        }
        print(json.dumps(out, indent=2))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
