"""Runtime benchmark for the Phase 3 modules on a synthetic count table.

Usage (from the repository root):

    PYTHONPATH=. python benchmarks/bench_phase3.py --samples 500 --features 2000

Prints one JSON object with the wall-clock seconds of each module. The
workspace and inputs live in a temporary folder that is deleted at the end.
Reports timings only; it does not compare them with any target.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from amplisentinel import (
    __version__,
    cli,
    env_gradient,
    niche_audit,
    outlier_audit,
    sensitivity,
    source_track,
    temporal_dynamics,
)
from amplisentinel.workspace import Workspace

MODULES = (
    "sensitivity", "env_gradient", "outlier_audit", "niche_audit",
    "source_track", "temporal_subject", "temporal_nosubject",
)


def _inputs(tmp: Path, ns: int, nf: int, seed: int) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    samples = [f"S{i}" for i in range(ns)]
    feats = [f"F{i}" for i in range(nf)]
    counts = rng.poisson(rng.gamma(0.3, 20, nf)[:, None], (nf, ns))
    counts[0, :] += 1  # no all-zero sample
    pd.DataFrame(counts, index=feats, columns=samples).to_csv(tmp / "t.tsv", sep="\t")
    n_src = min(20, ns // 5)
    pd.DataFrame(
        {
            "sample": samples,
            "group": (["A", "B"] * ns)[:ns],
            "time": [float(i % 10) for i in range(ns)],
            "subject": [f"P{i // 10}" for i in range(ns)],
            "SourceSink": ["source"] * n_src + ["sink"] * (ns - n_src),
            "Env": [f"e{i % 4}" for i in range(n_src)] + [""] * (ns - n_src),
            "pH": rng.normal(6, 1, ns),
            "temp": rng.normal(20, 3, ns),
            "lat": rng.uniform(-23, -22, ns),
            "lon": rng.uniform(-46, -45, ns),
        }
    ).to_csv(tmp / "m.tsv", sep="\t", index=False)
    d = squareform(pdist((counts / counts.sum(axis=0)).T, "braycurtis"))
    pd.DataFrame(d, index=samples, columns=samples).to_csv(tmp / "d.tsv", sep="\t")
    return {"table": tmp / "t.tsv", "meta": tmp / "m.tsv", "dist": tmp / "d.tsv"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", type=int, default=500, help="número de amostras sintéticas")
    ap.add_argument("--features", type=int, default=2000, help="número de features sintéticas")
    ap.add_argument("--permutations", type=int, default=99, help="permutações por teste")
    ap.add_argument("--seed", type=int, default=1, help="semente dos dados sintéticos e das análises")
    ap.add_argument("--modules", nargs="*", choices=MODULES, default=list(MODULES), help="módulos medidos")
    args = ap.parse_args(argv)

    tmp = Path(tempfile.mkdtemp(prefix="amplisentinel_bench_"))
    try:
        cli.main(["new", str(tmp / "ws"), "--name", "bench"])
        ws = Workspace.open(tmp / "ws")
        inp = _inputs(tmp, args.samples, args.features, args.seed)
        T, M, D, P, S = inp["table"], inp["meta"], inp["dist"], args.permutations, args.seed
        jobs = {
            "sensitivity": lambda: sensitivity.run_sensitivity(
                ws, table_path=T, metadata_path=M, group_col="group", prevalences=[0.0, 0.1],
                pseudocounts=[0.5], permutations=P, seed=S),
            "env_gradient": lambda: env_gradient.run_env_gradient(
                ws, dist_path=D, metadata_path=M, env_cols=["pH", "temp"], spatial_cols=["lat", "lon"],
                permutations=P, seed=S),
            "outlier_audit": lambda: outlier_audit.run_outlier_audit(ws, table_path=T),
            "niche_audit": lambda: niche_audit.run_niche_audit(
                ws, table_path=T, metadata_path=M, group_col="group", permutations=P, seed=S),
            "source_track": lambda: source_track.run_source_track(
                ws, table_path=T, metadata_path=M, bootstraps=10, seed=S),
            "temporal_subject": lambda: temporal_dynamics.run_temporal_dynamics(
                ws, table_path=T, metadata_path=M, time_col="time", subject_col="subject",
                perturbation_time=4.0, permutations=P, seed=S, prefix="td_subject"),
            "temporal_nosubject": lambda: temporal_dynamics.run_temporal_dynamics(
                ws, table_path=T, metadata_path=M, time_col="time", permutations=P, seed=S,
                prefix="td_nosubject"),
        }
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
