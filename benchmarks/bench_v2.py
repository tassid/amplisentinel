"""Runtime benchmark for Bioinformatics Suite v2 modules on a synthetic count table.

Usage (from the repository root):

    PYTHONPATH=. python benchmarks/bench_v2.py --samples 500 --features 2000

Uses the same synthetic count table as ``bench_phase3.py`` and prints one JSON
object with the wall-clock seconds of each v2 module. The workspace and inputs
live in a temporary folder that is deleted at the end. Reports timings only; it
does not compare them with any target.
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

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from amplisentinel import (
    __version__,
    aldex,
    cli,
    figures,
    interop,
    maaslin,
    procrustes,
    rarefaction,
    richness_extrap,
    submission,
    varpart,
)
from amplisentinel.workspace import Workspace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_phase3 import _inputs

MODULES = (
    "aldex",
    "maaslin_ols",
    "maaslin_lmm",
    "varpart_2block",
    "varpart_3block",
    "procrustes_dist",
    "richness_extrap",
    "figure_pcoa",
    "figure_rarefaction",
    "figure_taxa_bar",
    "figure_volcano",
    "figure_heatmap",
    "figure_network",
    "figure_richness",
    "submission_prep",
    "biom_convert_hdf5",
    "qza_export",
    "export_r_script",
)


def _v2_inputs(tmp: Path, ns: int, nf: int, seed: int) -> dict[str, Path]:
    base = _inputs(tmp, ns, nf, seed)
    rng = np.random.default_rng(seed + 101)
    counts = pd.read_csv(base["table"], sep="\t", index_col=0)
    samples = list(counts.columns)
    feats = list(counts.index)

    # Enrich metadata with MIxS fields for submission_prep and extra numeric block for 3-block varpart
    meta = pd.read_csv(base["meta"], sep="\t")
    meta["moisture"] = rng.normal(35.0, 5.0, ns)
    meta["organism"] = "soil metagenome"
    meta["collection_date"] = "2025-07-01"
    meta["geo_loc_name"] = "Brazil: Sao Paulo"
    meta["lat_lon"] = "23.55 S 46.63 W"
    meta["env_broad_scale"] = "ENVO:00000446"
    meta["env_local_scale"] = "ENVO:00000114"
    meta["env_medium"] = "ENVO:00001998"
    meta_v2 = tmp / "m_v2.tsv"
    meta.to_csv(meta_v2, sep="\t", index=False)

    # Second distance matrix (Jaccard) for Procrustes
    presence = (counts.to_numpy() > 0).astype(float).T
    d_jac = squareform(pdist(presence, "jaccard"))
    d_jac = np.nan_to_num(d_jac, nan=0.0)
    dist_b = tmp / "d_jaccard.tsv"
    pd.DataFrame(d_jac, index=samples, columns=samples).to_csv(dist_b, sep="\t")

    # Taxonomy table for taxa-bar and R script
    genera = [f"Genus{i % 25}" for i in range(nf)]
    tax_p = tmp / "taxonomy.tsv"
    pd.DataFrame(
        {
            "Feature ID": feats,
            "Taxon": [
                f"k__Bacteria; p__Phylum{i % 6}; c__Class{i % 10}; o__Order{i % 15}; "
                f"f__Family{i % 20}; g__{genera[i]}"
                for i in range(nf)
            ],
        }
    ).to_csv(tax_p, sep="\t", index=False)

    # Synthetic 60-node signed co-occurrence network for figure_network benchmark
    n_nodes = 60
    node_ids = [f"F{i}" for i in range(n_nodes)]
    edge_rows = []
    for i in range(n_nodes):
        for step in (1, 2, 7):
            j = (i + step) % n_nodes
            if i < j:
                corr = 0.65 if (i + j) % 3 != 0 else -0.58
                edge_rows.append(
                    {
                        "source": node_ids[i],
                        "target": node_ids[j],
                        "correlation": corr,
                        "q_value": 0.001,
                    }
                )
    edges_p = tmp / "net_edges.tsv"
    pd.DataFrame(edge_rows).to_csv(edges_p, sep="\t", index=False)
    nodes_p = tmp / "net_nodes.tsv"
    pd.DataFrame(
        {
            "feature_id": node_ids,
            "degree": [6] * n_nodes,
            "community": [i % 4 for i in range(n_nodes)],
        }
    ).to_csv(nodes_p, sep="\t", index=False)

    return {
        "table": base["table"],
        "meta": meta_v2,
        "dist_a": base["dist"],
        "dist_b": dist_b,
        "taxonomy": tax_p,
        "edges": edges_p,
        "nodes": nodes_p,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", type=int, default=500, help="number of synthetic samples")
    ap.add_argument("--features", type=int, default=2000, help="number of synthetic features")
    ap.add_argument("--permutations", type=int, default=99, help="permutations per test")
    ap.add_argument("--mc-samples", type=int, default=128, help="Monte Carlo instances for aldex")
    ap.add_argument("--seed", type=int, default=1, help="seed for synthetic data and analyses")
    ap.add_argument(
        "--modules", nargs="*", choices=MODULES, default=list(MODULES), help="modules to time"
    )
    args = ap.parse_args(argv)

    tmp = Path(tempfile.mkdtemp(prefix="amplisentinel_bench_v2_"))
    try:
        cli.main(["new", str(tmp / "ws"), "--name", "bench_v2"])
        ws = Workspace.open(tmp / "ws")
        inp = _v2_inputs(tmp, args.samples, args.features, args.seed)
        T, M, DA, DB, TX = inp["table"], inp["meta"], inp["dist_a"], inp["dist_b"], inp["taxonomy"]
        P, S, MC = args.permutations, args.seed, args.mc_samples

        # Shared upstream outputs used by downstream figure benchmarks
        state: dict[str, Path] = {}

        def _ensure_aldex() -> Path:
            if "aldex_tsv" not in state:
                res = aldex.run_aldex(
                    ws,
                    table_path=T,
                    metadata_path=M,
                    group_col="group",
                    denom="iqlr",
                    mc_samples=MC,
                    seed=S,
                    prefix="bench_aldex",
                )
                state["aldex_tsv"] = Path(res["results_table"]["path"])
            return state["aldex_tsv"]

        def _ensure_rarefaction() -> Path:
            if "raref_tsv" not in state:
                res = rarefaction.run_rarefaction_curve(
                    ws, table_path=T, steps=5, iterations=5, seed=S
                )
                state["raref_tsv"] = Path(res["curve_table"]["path"])
            return state["raref_tsv"]

        def _ensure_richness() -> tuple[Path, Path]:
            if "hill_tsv" not in state:
                res = richness_extrap.run_richness_extrap(
                    ws, table_path=T, steps=5, permutations=P, seed=S, prefix="bench_rich"
                )
                state["hill_tsv"] = Path(res["artifacts"]["hill_curve_table"]["path"])
                state["accum_tsv"] = Path(res["artifacts"]["accumulation_table"]["path"])
            return state["hill_tsv"], state["accum_tsv"]

        def _run_aldex() -> None:
            res = aldex.run_aldex(
                ws,
                table_path=T,
                metadata_path=M,
                group_col="group",
                denom="iqlr",
                mc_samples=MC,
                seed=S,
                prefix="bench_aldex",
            )
            state["aldex_tsv"] = Path(res["results_table"]["path"])

        def _run_richness() -> None:
            res = richness_extrap.run_richness_extrap(
                ws, table_path=T, steps=5, permutations=P, seed=S, prefix="bench_rich"
            )
            state["hill_tsv"] = Path(res["artifacts"]["hill_curve_table"]["path"])
            state["accum_tsv"] = Path(res["artifacts"]["accumulation_table"]["path"])

        def _run_fig_raref() -> None:
            raref_tsv = _ensure_rarefaction()
            figures.run_figure_rarefaction(
                ws,
                rarefaction_path=raref_tsv,
                metadata_path=M,
                group_col="group",
                fmt="both",
                dpi=150,
                seed=S,
                prefix="bench_fig_raref",
            )

        def _run_fig_volcano() -> None:
            aldex_tsv = _ensure_aldex()
            figures.run_figure_volcano(
                ws,
                results_path=aldex_tsv,
                fmt="both",
                dpi=150,
                seed=S,
                prefix="bench_fig_volc",
            )

        def _run_fig_network() -> None:
            figures.run_figure_network(
                ws,
                edges_path=inp["edges"],
                nodes_path=inp["nodes"],
                max_nodes=60,
                fmt="both",
                dpi=150,
                seed=S,
                prefix="bench_fig_net",
            )

        def _run_fig_richness() -> None:
            hill_p, accum_p = _ensure_richness()
            figures.run_figure_richness(
                ws,
                hill_curve_path=hill_p,
                accumulation_path=accum_p,
                fmt="both",
                dpi=150,
                seed=S,
                prefix="bench_fig_rich",
            )

        jobs = {
            "aldex": _run_aldex,
            "maaslin_ols": lambda: maaslin.run_maaslin(
                ws,
                table_path=T,
                metadata_path=M,
                fixed_effects=["group", "pH"],
                min_prevalence=0.1,
                prefix="bench_maaslin_ols",
            ),
            "maaslin_lmm": lambda: maaslin.run_maaslin(
                ws,
                table_path=T,
                metadata_path=M,
                fixed_effects=["group", "pH"],
                random_effect="subject",
                min_prevalence=0.5,
                prefix="bench_maaslin_lmm",
            ),
            "varpart_2block": lambda: varpart.run_varpart(
                ws,
                dist_path=DA,
                metadata_path=M,
                blocks={"group": ["group"], "env": ["pH", "temp"]},
                permutations=P,
                seed=S,
                prefix="bench_vp2",
            ),
            "varpart_3block": lambda: varpart.run_varpart(
                ws,
                dist_path=DA,
                metadata_path=M,
                blocks={
                    "group": ["group"],
                    "env": ["pH", "temp"],
                    "spatial": ["lat", "lon"],
                },
                permutations=P,
                seed=S,
                prefix="bench_vp3",
            ),
            "procrustes_dist": lambda: procrustes.run_procrustes(
                ws,
                input_a_path=DA,
                input_b_path=DB,
                axes=3,
                permutations=P,
                seed=S,
                prefix="bench_proc",
            ),
            "richness_extrap": _run_richness,
            "figure_pcoa": lambda: figures.run_figure_pcoa(
                ws,
                dist_path=DA,
                metadata_path=M,
                group_col="group",
                fmt="both",
                dpi=150,
                seed=S,
                prefix="bench_fig_pcoa",
            ),
            "figure_rarefaction": _run_fig_raref,
            "figure_taxa_bar": lambda: figures.run_figure_taxa_bar(
                ws,
                table_path=T,
                taxonomy_path=TX,
                metadata_path=M,
                group_col="group",
                group_mean=True,
                top_n=10,
                fmt="both",
                dpi=150,
                seed=S,
                prefix="bench_fig_taxa",
            ),
            "figure_volcano": _run_fig_volcano,
            "figure_heatmap": lambda: figures.run_figure_heatmap(
                ws,
                table_path=T,
                metadata_path=M,
                annot_cols=["group"],
                top_n=30,
                fmt="both",
                dpi=150,
                seed=S,
                prefix="bench_fig_heat",
            ),
            "figure_network": _run_fig_network,
            "figure_richness": _run_fig_richness,
            "submission_prep": lambda: submission.run_submission_prep(
                ws, metadata_path=M, portal="both", package="mimarks-survey", prefix="bench_sub"
            ),
            "biom_convert_hdf5": lambda: interop.run_biom_convert(
                ws,
                input_path=T,
                to_format="biom-hdf5",
                metadata_path=M,
                taxonomy_path=TX,
                prefix="bench_biom",
            ),
            "qza_export": lambda: interop.run_qza_export(
                ws,
                input_path=T,
                direction="to-qza",
                semantic_type="FeatureTable[Frequency]",
                prefix="bench_qza",
            ),
            "export_r_script": lambda: interop.run_export_r_script(
                ws,
                target="all",
                table_path=T,
                metadata_path=M,
                taxonomy_path=TX,
                dist_path=DA,
                seed=S,
                prefix="bench_r",
            ),
        }

        # Pre-warm upstream dependencies outside timed blocks when only figure is timed
        if "figure_rarefaction" in args.modules:
            _ensure_rarefaction()
        if "figure_volcano" in args.modules and "aldex" not in args.modules:
            _ensure_aldex()
        if "figure_richness" in args.modules and "richness_extrap" not in args.modules:
            _ensure_richness()

        timings: dict[str, float] = {}
        for name in args.modules:
            t0 = time.perf_counter()
            jobs[name]()
            dt_s = round(time.perf_counter() - t0, 3)
            timings[name] = dt_s
            print(f"[bench_v2] {name}: {dt_s:.3f}s", file=sys.stderr, flush=True)

        out = {
            "amplisentinel_version": __version__,
            "python": platform.python_version(),
            "machine": platform.machine(),
            "samples": args.samples,
            "features": args.features,
            "permutations": args.permutations,
            "mc_samples": args.mc_samples,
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
