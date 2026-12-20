"""Deterministic repeated-subsampling rarefaction curves (`amplisentinel rarefaction-curve`).

Draws repeated multivariate hypergeometric subsamples without replacement across a
declared sequence of sequencing depths for every sample with library size >= depth.
Computes per-(sample, depth) mean, SD, and CV% for Observed features, Shannon (log e),
Simpson (1 - sum p^2), and Good's coverage (1 - f1 / depth), plus per-depth sample
retention and empirical observed-richness slope per 1,000 reads.

Data only: reports depth grids, retention counts, diversity summaries, and slopes.
Never suggests a rarefaction depth or declares saturation sufficient/insufficient.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .common import sha256_file, utc_iso, write_json_atomic, write_text_atomic
from .compositional import CompositionalRefused, load_feature_table
from .workspace import Workspace


class RarefactionRefused(Exception):
    pass


def _metrics_for_counts(vec: np.ndarray, depth: int) -> tuple[float, float, float, float]:
    pos = vec[vec > 0]
    observed = float(pos.size)
    if observed == 0 or depth <= 0:
        return 0.0, 0.0, 0.0, 1.0
    p = pos / float(depth)
    shannon = float(-np.sum(p * np.log(p)))
    simpson = float(1.0 - np.sum(p * p))
    singletons = int(np.sum(pos == 1))
    goods = float(1.0 - singletons / float(depth))
    return observed, shannon, simpson, goods


def _resolve_depths(
    lib_sizes: np.ndarray,
    *,
    depths: list[int] | None,
    steps: int,
    min_depth: int | None,
    max_depth: int | None,
) -> list[int]:
    max_lib = int(lib_sizes.max())
    min_lib = int(lib_sizes.min())
    if max_lib < 2:
        raise RarefactionRefused("profundidade máxima da tabela é menor que 2 leituras")

    if depths is not None:
        cleaned = sorted({int(d) for d in depths})
        if not cleaned or any(d < 1 for d in cleaned):
            raise RarefactionRefused("todas as profundidades em --depths devem ser inteiros >= 1")
        if all(d > max_lib for d in cleaned):
            raise RarefactionRefused(f"nenhuma amostra atinge a menor profundidade solicitada ({cleaned[0]} > {max_lib})")
        return cleaned

    if steps < 2 or steps > 200:
        raise RarefactionRefused(f"--steps deve estar entre 2 e 200 (recebido: {steps})")
    hi = int(max_depth) if max_depth is not None else max_lib
    lo = int(min_depth) if min_depth is not None else max(1, min(min_lib, max(1, hi // steps)))
    if lo < 1 or hi < lo:
        raise RarefactionRefused(f"intervalo de profundidades inválido: min={lo}, max={hi}")
    if lo > max_lib:
        raise RarefactionRefused(f"min_depth ({lo}) excede a maior biblioteca ({max_lib})")

    grid = np.linspace(lo, min(hi, max_lib), steps)
    resolved = sorted({max(1, int(round(v))) for v in grid})  # noqa: RUF046
    return resolved


def run_rarefaction_curve(
    ws: Workspace,
    *,
    table_path: Path,
    depths: list[int] | None = None,
    steps: int = 10,
    min_depth: int | None = None,
    max_depth: int | None = None,
    iterations: int = 10,
    seed: int = 42,
    samples_as_rows: bool = False,
) -> dict[str, Any]:
    """Compute deterministic rarefaction curves across depths, write atomic outputs + ledger."""
    if iterations < 1 or iterations > 500:
        raise RarefactionRefused(f"--iterations deve estar entre 1 e 500 (recebido: {iterations})")

    try:
        df = load_feature_table(
            table_path,
            samples_as_rows=samples_as_rows,
        )
    except CompositionalRefused as exc:
        raise RarefactionRefused(str(exc)) from None

    mat = df.to_numpy(dtype=float)
    if not np.all(np.abs(mat - np.round(mat)) <= 1e-9):
        raise RarefactionRefused("curva de rarefação exige tabela de contagens inteiras")
    int_mat = np.round(mat).astype(np.int64)
    sample_names = [str(c) for c in df.columns]
    lib_sizes = int_mat.sum(axis=0)
    n_samples = len(sample_names)

    depth_grid = _resolve_depths(
        lib_sizes,
        depths=depths,
        steps=steps,
        min_depth=min_depth,
        max_depth=max_depth,
    )

    rng = np.random.default_rng(int(seed))
    curve_rows: list[dict[str, Any]] = []
    depth_summary: list[dict[str, Any]] = []

    prev_depth: int | None = None
    prev_med_obs: float | None = None

    for d in depth_grid:
        obs_means: list[float] = []
        shan_means: list[float] = []
        simp_means: list[float] = []
        goods_means: list[float] = []

        for j, sname in enumerate(sample_names):
            lib_n = int(lib_sizes[j])
            if lib_n < d:
                continue
            counts = int_mat[:, j]
            obs_arr = np.empty(iterations, dtype=float)
            shan_arr = np.empty(iterations, dtype=float)
            simp_arr = np.empty(iterations, dtype=float)
            goods_arr = np.empty(iterations, dtype=float)

            for it in range(iterations):
                if lib_n == d:
                    sub = counts
                else:
                    sub = rng.multivariate_hypergeometric(counts, d)
                o, sh, si, gc = _metrics_for_counts(sub, d)
                obs_arr[it] = o
                shan_arr[it] = sh
                simp_arr[it] = si
                goods_arr[it] = gc

            def _agg(arr: np.ndarray) -> tuple[float, float, float]:
                m = float(arr.mean())
                sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
                cv = (100.0 * sd / m) if m > 1e-12 else 0.0
                return round(m, 6), round(sd, 6), round(cv, 4)

            om, osd, ocv = _agg(obs_arr)
            shm, shsd, shcv = _agg(shan_arr)
            sim, sisd, sicv = _agg(simp_arr)
            gm, gsd, gcv = _agg(goods_arr)

            obs_means.append(om)
            shan_means.append(shm)
            simp_means.append(sim)
            goods_means.append(gm)

            curve_rows.append(
                {
                    "sample": sname,
                    "library_size": lib_n,
                    "depth": d,
                    "observed_mean": om,
                    "observed_sd": osd,
                    "observed_cv_pct": ocv,
                    "shannon_mean": shm,
                    "shannon_sd": shsd,
                    "shannon_cv_pct": shcv,
                    "simpson_mean": sim,
                    "simpson_sd": sisd,
                    "simpson_cv_pct": sicv,
                    "goods_coverage_mean": gm,
                    "goods_coverage_sd": gsd,
                    "goods_coverage_cv_pct": gcv,
                }
            )

        retained = len(obs_means)
        dropped = n_samples - retained
        med_obs = round(float(np.median(obs_means)), 6) if retained else None
        mean_obs = round(float(np.mean(obs_means)), 6) if retained else None
        med_shan = round(float(np.median(shan_means)), 6) if retained else None
        mean_shan = round(float(np.mean(shan_means)), 6) if retained else None
        med_goods = round(float(np.median(goods_means)), 6) if retained else None
        min_goods = round(float(np.min(goods_means)), 6) if retained else None

        slope_1k: float | None = None
        if prev_depth is not None and prev_med_obs is not None and med_obs is not None and d > prev_depth:
            slope_1k = round(((med_obs - prev_med_obs) / float(d - prev_depth)) * 1000.0, 6)
        if med_obs is not None:
            prev_depth = d
            prev_med_obs = med_obs

        depth_summary.append(
            {
                "depth": d,
                "samples_retained": retained,
                "samples_retained_pct": round(100.0 * retained / n_samples, 4) if n_samples else 0.0,
                "samples_dropped": dropped,
                "observed_median": med_obs,
                "observed_mean": mean_obs,
                "shannon_median": med_shan,
                "shannon_mean": mean_shan,
                "goods_coverage_median": med_goods,
                "goods_coverage_min": min_goods,
                "slope_observed_per_1k_reads": slope_1k,
            }
        )

    tsv_cols = [
        "sample",
        "library_size",
        "depth",
        "observed_mean",
        "observed_sd",
        "observed_cv_pct",
        "shannon_mean",
        "shannon_sd",
        "shannon_cv_pct",
        "simpson_mean",
        "simpson_sd",
        "simpson_cv_pct",
        "goods_coverage_mean",
        "goods_coverage_sd",
        "goods_coverage_cv_pct",
    ]
    tsv_lines = ["\t".join(tsv_cols)]
    for row in curve_rows:
        tsv_lines.append("\t".join(str(row[c]) for c in tsv_cols))
    tsv_path = ws.metrics_dir / "rarefaction_curve.tsv"
    tsv_sha = write_text_atomic(tsv_path, "\n".join(tsv_lines) + "\n")

    source = {"path": str(table_path), "sha256": sha256_file(table_path)}
    out_path = ws.metrics_dir / "rarefaction_curve.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "seed": int(seed),
        "iterations": int(iterations),
        "samples_total": n_samples,
        "features_total": int(int_mat.shape[0]),
        "library_size_min": int(lib_sizes.min()),
        "library_size_median": round(float(np.median(lib_sizes)), 2),
        "library_size_max": int(lib_sizes.max()),
        "depths": depth_grid,
        "depth_summary": depth_summary,
        "source": source,
        "curve_table": {"path": str(tsv_path), "sha256": tsv_sha},
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "rarefaction_curve_recorded",
        {
            "run": "rarefaction_curve",
            "seed": int(seed),
            "iterations": int(iterations),
            "samples_total": n_samples,
            "depths_count": len(depth_grid),
            "depth_min": depth_grid[0],
            "depth_max": depth_grid[-1],
            "source": source,
            "curve_table": payload["curve_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}
