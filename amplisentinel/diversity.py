"""Alpha and Beta microbial diversity with deterministic repeated rarefaction.

- `amplisentinel alpha`: computes Observed features, Shannon (base e),
  Gini-Simpson, Pielou evenness, and bias-corrected Chao1 using deterministic
  multivariate hypergeometric rarefaction (without replacement) repeated
  `iterations` times at a researcher-declared `--depth` (or `--depth 0` for
  unrarefied counts). Reports per-sample mean, SD, and CV% across iterations.
  `--extra` adds Berger-Parker (share of the most abundant taxon), inverse
  Simpson (1 / sum of p squared) and Fisher's alpha. Chao1 and Fisher's alpha
  count reads, so they are empty for a table of percentages or proportions.
- `amplisentinel beta`: computes Bray-Curtis, Jaccard, Sørensen-Dice (with
  optional `avgdist`-style repeated rarefaction averaging) or Aitchison
  (Euclidean on CLR) distance matrices plus PCoA coordinates and variance
  explained. The saved distance matrix TSV feeds directly into `between` and
  `permdisp`.
  With `--depth 0`, Bray-Curtis reads the table values as given (no rarefaction
  and no conversion to proportions); `sample_total_min` and `sample_total_max`
  record the range of sample totals in the table. With `--relative`, each sample
  is divided by its total first, as in the OMA book and in `bray` of mia.

Numbers and hashes only; never chooses rarefaction depth for the researcher.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .choices import DIVERSITY_ALPHA_EXTRA as ALPHA_EXTRA
from .choices import DIVERSITY_BETA_METRICS as BETA_METRICS
from .common import sha256_file, utc_iso, write_json_atomic, write_text_atomic
from .compositional import CompositionalRefused, load_feature_table
from .workspace import Workspace

ALPHA_METRICS = ("observed_features", "shannon", "simpson", "pielou_evenness", "chao1")
COUNT_METRICS = ("chao1", "fisher_alpha")


class DiversityRefused(Exception):
    """Diversity calculation could not start."""


def _rarefy_matrix(counts: np.ndarray, depth: int, rng: np.random.Generator) -> np.ndarray:
    """Rarefy each column (sample) of integer counts without replacement to `depth`."""
    n_features, n_samples = counts.shape
    out = np.zeros((n_features, n_samples), dtype=np.int64)
    for j in range(n_samples):
        col = counts[:, j]
        total = int(col.sum())
        if total == depth:
            out[:, j] = col
        else:
            out[:, j] = rng.multivariate_hypergeometric(col, depth)
    return out


def fisher_alpha(taxa: int, reads: float) -> float:
    """Solve S = a * ln(1 + N / a) for a. Without a solution (every taxon with one read) it is NaN."""
    from scipy.optimize import brentq

    if taxa == 0:
        return 0.0
    if taxa >= reads:
        return float("nan")

    def gap(log_a: float) -> float:
        a = np.exp(log_a)
        return float(a * np.log1p(reads / a) - taxa)

    return float(np.exp(brentq(gap, -30.0, 60.0, xtol=1e-12)))


def _alpha_extra_once(mat: np.ndarray, metrics: tuple[str, ...]) -> dict[str, np.ndarray]:
    out = {m: np.zeros(mat.shape[1], dtype=float) for m in metrics}
    for j in range(mat.shape[1]):
        nz = mat[:, j][mat[:, j] > 0]
        if not nz.size:
            continue
        p = nz / nz.sum()
        if "berger_parker" in out:
            out["berger_parker"][j] = float(p.max())
        if "inverse_simpson" in out:
            out["inverse_simpson"][j] = float(1.0 / np.sum(p ** 2))
        if "fisher_alpha" in out:
            out["fisher_alpha"][j] = fisher_alpha(int(nz.size), float(nz.sum()))
    return out


def _alpha_metrics_once(mat: np.ndarray) -> dict[str, np.ndarray]:
    """Compute alpha diversity vectors (length = n_samples) on (taxa x samples) array."""
    n_samples = mat.shape[1]
    observed = np.sum(mat > 0, axis=0).astype(float)
    totals = mat.sum(axis=0).astype(float)
    shannon = np.zeros(n_samples, dtype=float)
    simpson = np.zeros(n_samples, dtype=float)
    pielou = np.zeros(n_samples, dtype=float)
    chao1 = np.zeros(n_samples, dtype=float)

    for j in range(n_samples):
        col = mat[:, j]
        tot = totals[j]
        if tot <= 0:
            continue
        nz = col[col > 0]
        p = nz / tot
        h = float(-np.sum(p * np.log(p)))
        shannon[j] = h
        simpson[j] = float(1.0 - np.sum(p ** 2))
        s_obs = float(nz.size)
        pielou[j] = float(h / np.log(s_obs)) if s_obs > 1.0 else 0.0
        f1 = float(np.sum(nz == 1))
        f2 = float(np.sum(nz == 2))
        chao1[j] = s_obs + (f1 * (f1 - 1.0)) / (2.0 * (f2 + 1.0))

    return {
        "observed_features": observed,
        "shannon": shannon,
        "simpson": simpson,
        "pielou_evenness": pielou,
        "chao1": chao1,
    }


def _validate_integer_counts(mat: np.ndarray) -> np.ndarray:
    if np.any(np.abs(mat - np.round(mat)) > 1e-6):
        raise DiversityRefused("rarefação exige tabela de contagens inteiras (não abundância relativa)")
    return np.round(mat).astype(np.int64)


def run_alpha(
    ws: Workspace,
    *,
    table_path: Path,
    depth: int,
    iterations: int = 10,
    seed: int = 42,
    samples_as_rows: bool = False,
    extra: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Compute alpha diversity with optional deterministic repeated rarefaction."""
    unknown = [m for m in extra if m not in ALPHA_EXTRA]
    if unknown:
        raise DiversityRefused(f"índice desconhecido em --extra: {', '.join(unknown)}; aceitos: {', '.join(ALPHA_EXTRA)}")
    extra = tuple(m for m in ALPHA_EXTRA if m in extra)
    metrics = ALPHA_METRICS + extra
    if depth < 0:
        raise DiversityRefused("depth precisa ser >= 0 (use 0 para sem rarefação)")
    if iterations < 1:
        raise DiversityRefused("iterations precisa ser >= 1")

    try:
        df = load_feature_table(table_path, samples_as_rows=samples_as_rows)
    except CompositionalRefused as exc:
        raise DiversityRefused(str(exc)) from None

    raw_mat = df.to_numpy(dtype=float)
    sample_names = list(df.columns)
    raw_depths = raw_mat.sum(axis=0)

    if depth > 0:
        int_mat = _validate_integer_counts(raw_mat)
        keep_idx = [j for j, d in enumerate(raw_depths) if int(round(d)) >= depth]  # noqa: RUF046
        dropped = [sample_names[j] for j, d in enumerate(raw_depths) if int(round(d)) < depth]  # noqa: RUF046
        if not keep_idx:
            raise DiversityRefused(f"nenhuma amostra atingiu a profundidade declarada ({depth})")
        sub_int = int_mat[:, keep_idx]
        kept_names = [sample_names[j] for j in keep_idx]
        kept_raw_depths = [int(round(raw_depths[j])) for j in keep_idx]  # noqa: RUF046

        rng = np.random.default_rng(seed)
        stacks: dict[str, list[np.ndarray]] = {m: [] for m in metrics}
        for _ in range(iterations):
            rare = _rarefy_matrix(sub_int, depth, rng)
            vals = {**_alpha_metrics_once(rare), **_alpha_extra_once(rare, extra)}
            for m in metrics:
                stacks[m].append(vals[m])
        eff_iterations = iterations
    else:
        kept_names = sample_names
        dropped = []
        kept_raw_depths = [int(round(d)) for d in raw_depths]  # noqa: RUF046
        vals = {**_alpha_metrics_once(raw_mat), **_alpha_extra_once(raw_mat, extra)}
        if np.any(np.abs(raw_mat - np.round(raw_mat)) > 1e-6):
            for m in COUNT_METRICS:
                if m in vals:
                    vals[m] = np.full(raw_mat.shape[1], np.nan)
        stacks = {m: [vals[m]] for m in metrics}
        eff_iterations = 1

    per_metric_arrays = {m: np.vstack(stacks[m]) for m in metrics}

    # Build per-sample TSV and global summary
    header = ["sample", "raw_depth", "rarefied_depth"]
    for m in metrics:
        header.extend([f"{m}_mean", f"{m}_sd", f"{m}_cv_pct"])
    tsv_lines = ["\t".join(header)]

    sample_means: dict[str, np.ndarray] = {}
    sample_cvs: dict[str, np.ndarray] = {}
    for m in metrics:
        arr = per_metric_arrays[m]
        means = arr.mean(axis=0)
        sds = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros(arr.shape[1], dtype=float)
        cvs = np.where(means > 1e-12, 100.0 * sds / np.where(means > 1e-12, means, 1.0), 0.0)
        cvs[np.isnan(means)] = np.nan
        sample_means[m] = means
        sample_cvs[m] = cvs

    for i, sname in enumerate(kept_names):
        row = [sname, str(kept_raw_depths[i]), str(depth if depth > 0 else kept_raw_depths[i])]
        for m in metrics:
            arr = per_metric_arrays[m]
            mean_v = float(sample_means[m][i])
            if np.isnan(mean_v):
                row.extend(["", "", ""])
                continue
            sd_v = float(arr[:, i].std(ddof=1)) if arr.shape[0] > 1 else 0.0
            cv_v = float(sample_cvs[m][i])
            row.extend([f"{mean_v:.6f}", f"{sd_v:.6f}", f"{cv_v:.4f}"])
        tsv_lines.append("\t".join(row))

    samples_tsv_path = ws.metrics_dir / "alpha_samples.tsv"
    samples_tsv_sha = write_text_atomic(samples_tsv_path, "\n".join(tsv_lines) + "\n")

    metric_summary: dict[str, dict[str, float | None]] = {}
    undefined: dict[str, list[str]] = {}
    for m in metrics:
        defined = ~np.isnan(sample_means[m])
        if not defined.all():
            undefined[m] = [name for name, ok in zip(kept_names, defined, strict=True) if not ok]
        if not defined.any():
            metric_summary[m] = dict.fromkeys(
                ("min", "median", "mean", "max", "iteration_cv_pct_median", "iteration_cv_pct_max"))
            continue
        vals_m, cvs_m = sample_means[m][defined], sample_cvs[m][defined]
        metric_summary[m] = {
            "min": round(float(np.min(vals_m)), 6),
            "median": round(float(np.median(vals_m)), 6),
            "mean": round(float(np.mean(vals_m)), 6),
            "max": round(float(np.max(vals_m)), 6),
            "iteration_cv_pct_median": round(float(np.median(cvs_m)), 4),
            "iteration_cv_pct_max": round(float(np.max(cvs_m)), 4),
        }

    source = {"path": str(table_path), "sha256": sha256_file(table_path)}
    out_path = ws.metrics_dir / "alpha.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "depth": int(depth),
        "rarefied": depth > 0,
        "iterations": int(eff_iterations),
        "seed": int(seed),
        "shannon_log_base": "e",
        "samples_total": len(sample_names),
        "samples_kept": len(kept_names),
        "samples_dropped": len(dropped),
        "dropped_samples": dropped,
        "source": source,
        "samples_table": {"path": str(samples_tsv_path), "sha256": samples_tsv_sha},
        "metrics_summary": metric_summary,
        "samples_without_value": undefined,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "alpha_diversity_recorded",
        {
            "run": "alpha",
            "depth": int(depth),
            "rarefied": depth > 0,
            "iterations": int(eff_iterations),
            "seed": int(seed),
            "samples_kept": len(kept_names),
            "samples_dropped": len(dropped),
            "source": source,
            "samples_table": payload["samples_table"],
            "metrics_summary": metric_summary,
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        "samples_table": payload["samples_table"],
        **payload,
    }


def _pairwise_distance(mat: np.ndarray, metric: str, *, pseudocount: float = 0.5) -> np.ndarray:
    """Compute symmetric (n_samples x n_samples) distance matrix from (taxa x samples) array."""
    from scipy.spatial.distance import pdist, squareform

    X = mat.T.astype(float)  # samples x taxa
    if metric == "braycurtis":
        # Handle all-zero rows defensively
        D = squareform(pdist(X, metric="braycurtis"))
        D = np.nan_to_num(D, nan=0.0)
    elif metric == "jaccard":
        B = (X > 0).astype(float)
        D = squareform(pdist(B, metric="jaccard"))
        D = np.nan_to_num(D, nan=0.0)
    elif metric == "sorensen":
        B = (X > 0).astype(float)
        D = squareform(pdist(B, metric="dice"))
        D = np.nan_to_num(D, nan=0.0)
    elif metric == "aitchison":
        log_x = np.log(X + pseudocount)
        clr_x = log_x - log_x.mean(axis=1, keepdims=True)
        D = squareform(pdist(clr_x, metric="euclidean"))
    else:
        raise DiversityRefused(f"métrica beta desconhecida: {metric}; aceitas: {', '.join(BETA_METRICS)}")
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return D


def _pcoa_from_distance(D: np.ndarray, max_axes: int = 10) -> tuple[np.ndarray, list[float], int]:
    """Classical PCoA via Gower double-centering, returning positive-eigenvalue axes."""
    n = D.shape[0]
    J = np.eye(n, dtype=float) - (1.0 / n)
    G = J @ (-0.5 * (D ** 2)) @ J
    eigvals, eigvecs = np.linalg.eigh(G)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    pos_mask = eigvals > 1e-10
    pos_vals = eigvals[pos_mask]
    pos_vecs = eigvecs[:, pos_mask]
    neg_count = int(np.sum(eigvals < -1e-10))

    if pos_vals.size == 0:
        return np.zeros((n, 0), dtype=float), [], neg_count

    total_pos = float(pos_vals.sum())
    k = min(max_axes, int(pos_vals.size))
    coords = pos_vecs[:, :k] * np.sqrt(pos_vals[:k])
    # Deterministic sign convention: largest absolute entry per axis is positive
    for j in range(k):
        idx = int(np.argmax(np.abs(coords[:, j])))
        if coords[idx, j] < 0:
            coords[:, j] *= -1.0
    prop = [round(float(v / total_pos), 6) for v in pos_vals[:k]]
    return coords, prop, neg_count


def run_beta(
    ws: Workspace,
    *,
    table_path: Path,
    metric: str = "braycurtis",
    depth: int = 0,
    iterations: int = 10,
    pseudocount: float = 0.5,
    seed: int = 42,
    samples_as_rows: bool = False,
    relative: bool = False,
) -> dict[str, Any]:
    """Compute beta diversity distance matrix (with optional avgdist rarefaction) and PCoA."""
    if metric not in BETA_METRICS:
        raise DiversityRefused(f"métrica beta desconhecida: {metric}; aceitas: {', '.join(BETA_METRICS)}")
    if depth < 0:
        raise DiversityRefused("depth precisa ser >= 0")
    if relative and (metric != "braycurtis" or depth > 0):
        raise DiversityRefused(
            "--relative só muda o Bray-Curtis sem rarefação (--metric braycurtis --depth 0): com rarefação todas as "
            "amostras já têm o mesmo total, Jaccard e Sørensen só veem presença, e Aitchison compara razões entre os táxons")
    if iterations < 1:
        raise DiversityRefused("iterations precisa ser >= 1")
    if metric == "aitchison" and not (0.0 < pseudocount < float("inf")):
        raise DiversityRefused("pseudocount precisa ser > 0")

    try:
        df = load_feature_table(table_path, samples_as_rows=samples_as_rows)
    except CompositionalRefused as exc:
        raise DiversityRefused(str(exc)) from None

    raw_mat = df.to_numpy(dtype=float)
    sample_names = list(df.columns)
    raw_depths = raw_mat.sum(axis=0)

    if depth > 0 and metric != "aitchison":
        int_mat = _validate_integer_counts(raw_mat)
        keep_idx = [j for j, d in enumerate(raw_depths) if int(round(d)) >= depth]  # noqa: RUF046
        dropped = [sample_names[j] for j, d in enumerate(raw_depths) if int(round(d)) < depth]  # noqa: RUF046
        if len(keep_idx) < 3:
            raise DiversityRefused(f"menos de 3 amostras atingiram a profundidade ({depth})")
        sub_int = int_mat[:, keep_idx]
        kept_names = [sample_names[j] for j in keep_idx]
        rng = np.random.default_rng(seed)
        acc = np.zeros((len(kept_names), len(kept_names)), dtype=float)
        for _ in range(iterations):
            rare = _rarefy_matrix(sub_int, depth, rng)
            acc += _pairwise_distance(rare, metric, pseudocount=pseudocount)
        D = acc / iterations
        eff_iterations = iterations
    else:
        if len(sample_names) < 3:
            raise DiversityRefused("beta diversidade precisa de pelo menos 3 amostras")
        if metric != "aitchison":
            zero = [sample_names[j] for j, d in enumerate(raw_depths) if d <= 0]
            if zero:
                # Bray-Curtis, Jaccard and Sorensen are 0/0 between two zero-read samples.
                raise DiversityRefused(
                    f"{metric} indefinido para amostras com total de leituras 0: "
                    f"{', '.join(zero[:10])} ({len(zero)} amostras)"
                )
        kept_names = sample_names
        dropped = []
        D = _pairwise_distance(raw_mat / raw_depths if relative else raw_mat, metric, pseudocount=pseudocount)
        eff_iterations = 1

    coords, prop_explained, neg_eigs = _pcoa_from_distance(D)

    dm_df = pd.DataFrame(D, index=kept_names, columns=kept_names)
    matrix_path = ws.metrics_dir / f"beta_{metric}_matrix.tsv"
    matrix_sha = write_text_atomic(matrix_path, dm_df.round(8).to_csv(sep="\t", index_label="sample"))

    pc_cols = [f"PC{i + 1}" for i in range(coords.shape[1])]
    pcoa_df = pd.DataFrame(coords, index=kept_names, columns=pc_cols)
    pcoa_path = ws.metrics_dir / f"beta_{metric}_pcoa.tsv"
    pcoa_sha = write_text_atomic(pcoa_path, pcoa_df.round(8).to_csv(sep="\t", index_label="sample"))

    tri = D[np.triu_indices(len(kept_names), k=1)]
    dist_summary = {
        "pairs": int(tri.size),
        "min": round(float(np.min(tri)), 6),
        "median": round(float(np.median(tri)), 6),
        "mean": round(float(np.mean(tri)), 6),
        "max": round(float(np.max(tri)), 6),
    }

    source = {"path": str(table_path), "sha256": sha256_file(table_path)}
    out_path = ws.metrics_dir / f"beta_{metric}.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "metric": metric,
        "depth": int(depth) if metric != "aitchison" else 0,
        "rarefied": bool(depth > 0 and metric != "aitchison"),
        "relative_abundance": bool(relative),
        "iterations": int(eff_iterations),
        "pseudocount": float(pseudocount) if metric == "aitchison" else None,
        "seed": int(seed),
        "samples_total": len(sample_names),
        "samples_kept": len(kept_names),
        "samples_dropped": len(dropped),
        "dropped_samples": dropped,
        "sample_total_min": float(raw_depths.min()),
        "sample_total_max": float(raw_depths.max()),
        "distance_summary": dist_summary,
        "pcoa_axes": len(prop_explained),
        "pcoa_proportion_explained": prop_explained,
        "pcoa_negative_eigenvalues_count": neg_eigs,
        "source": source,
        "distance_matrix": {"path": str(matrix_path), "sha256": matrix_sha},
        "pcoa_table": {"path": str(pcoa_path), "sha256": pcoa_sha},
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "beta_diversity_recorded",
        {
            "run": f"beta_{metric}",
            "metric": metric,
            "depth": payload["depth"],
            "rarefied": payload["rarefied"],
            "relative_abundance": payload["relative_abundance"],
            "iterations": int(eff_iterations),
            "seed": int(seed),
            "samples_kept": len(kept_names),
            "samples_dropped": len(dropped),
            "distance_summary": dist_summary,
            "pcoa_proportion_explained": prop_explained[:5],
            "source": source,
            "distance_matrix": payload["distance_matrix"],
            "pcoa_table": payload["pcoa_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        **payload,
    }
