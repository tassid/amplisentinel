"""Environmental gradient analysis (`amplisentinel env-gradient`): BIOENV and Mantel correlogram.

Implements two classical multivariate ecology tools in pure Python/NumPy/SciPy:
1. **BIOENV** (Clarke & Ainsworth 1993): evaluates subsets of z-standardized
   numeric environmental variables via Euclidean distance correlated against a
   community dissimilarity matrix (Spearman or Pearson), with deterministic
   permutation p-values for single variables and best subset per size.
   ``p_value`` of a best subset treats it as if it had been chosen beforehand;
   ``p_value_with_search`` repeats the choice of the best subset of that size
   in every permutation (exhaustive search only).
2. **Mantel Correlogram** (Oden & Sokal 1986; Legendre & Legendre 2012):
   partitions pairwise environmental or geographic (Haversine km / Euclidean)
   distances into distance classes and computes per-class standardized Mantel
   correlation (positive = samples in class are more similar than average),
   permutation p-values, Holm-Bonferroni, and Benjamini-Hochberg q-values.

Data only: reports correlations, p/q-values, distance class bounds, pair
counts, seed, and SHA-256 digests. Never recommends variable subsets.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import spatial, stats

from .choices import ENV_GRADIENT_BINNING_MODES as BINNING_MODES
from .choices import ENV_GRADIENT_CORR_METHODS as CORR_METHODS
from .choices import ENV_GRADIENT_SPATIAL_METRICS as SPATIAL_METRICS
from .common import round_p, safe_prefix, utc_iso, write_json_atomic, write_text_atomic
from .decontam_py import DecontamPyRefused
from .decontam_py import _load_metadata_sha as _load_metadata
from .ordination import OrdinationRefused, _load_distance_tsv
from .workspace import Workspace


class EnvGradientRefused(Exception):
    """Environmental gradient analysis could not start."""


def _corr_pair(x: np.ndarray, y: np.ndarray, method: str) -> float | None:
    if x.size < 3 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return None
    if method == "spearman":
        r, _ = stats.spearmanr(x, y)
    else:
        r, _ = stats.pearsonr(x, y)
    return float(r) if np.isfinite(r) else None


def _bh_fdr(pvals: list[float | None]) -> list[float | None]:
    idx_valid = [i for i, p in enumerate(pvals) if p is not None and np.isfinite(p)]
    out: list[float | None] = [None] * len(pvals)
    m = len(idx_valid)
    if m == 0:
        return out
    arr = np.asarray([pvals[i] for i in idx_valid], dtype=float)
    order = np.argsort(arr)
    ranked = arr[order]
    q = ranked * (m / np.arange(1, m + 1, dtype=float))
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    res = np.empty(m, dtype=float)
    res[order] = q
    for pos, orig_i in enumerate(idx_valid):
        out[orig_i] = round_p(float(res[pos]), 6)
    return out


def _holm_adjust(pvals: list[float | None]) -> list[float | None]:
    idx_valid = [i for i, p in enumerate(pvals) if p is not None and np.isfinite(p)]
    out: list[float | None] = [None] * len(pvals)
    m = len(idx_valid)
    if m == 0:
        return out
    arr = np.asarray([pvals[i] for i in idx_valid], dtype=float)
    order = np.argsort(arr)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, k in enumerate(order):
        val = min(1.0, float(arr[k]) * float(m - rank))
        running_max = max(running_max, val)
        adj[k] = running_max
    for pos, orig_i in enumerate(idx_valid):
        out[orig_i] = round_p(float(adj[pos]), 6)
    return out


def _haversine_matrix_km(coords_deg: np.ndarray) -> np.ndarray:
    """Pairwise Haversine great-circle distance in km for (n x 2) [lat, lon] degrees."""
    lat = np.radians(coords_deg[:, 0])
    lon = np.radians(coords_deg[:, 1])
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * (np.sin(dlon / 2.0) ** 2)
    a = np.clip(a, 0.0, 1.0)
    d = 2.0 * 6371.0088 * np.arcsin(np.sqrt(a))
    np.fill_diagonal(d, 0.0)
    return d


def _mantel_perm_test(
    d_comm: np.ndarray,
    d_other: np.ndarray,
    *,
    method: str,
    permutations: int,
    rng: np.random.Generator,
    two_sided: bool = True,
) -> tuple[float | None, float | None]:
    n = d_comm.shape[0]
    iu = np.triu_indices(n, k=1)
    v1 = d_comm[iu]
    v2 = d_other[iu]
    r_obs = _corr_pair(v1, v2, method)
    if r_obs is None:
        return None, None
    # Fast path (same RNG stream and same statistic as calling _corr_pair per
    # permutation): a symmetric row/column permutation only rearranges the
    # upper-triangle values of ``d_other``, so their ranks (Spearman) or raw
    # values (Pearson) are rearranged too. Rank once, centre once, and each
    # permutation reduces to one dot product.
    if method == "spearman":
        a = stats.rankdata(v1)
        b = stats.rankdata(v2)
    else:
        a = v1.astype(float)
        b = v2.astype(float)
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = float(np.sqrt(np.dot(a_c, a_c) * np.dot(b_c, b_c)))
    if not np.isfinite(denom) or denom <= 0.0:
        return r_obs, None
    other_c = np.zeros((n, n), dtype=float)
    other_c[iu] = b_c
    other_c = other_c + other_c.T
    r_ref = float(np.dot(a_c, b_c) / denom)
    exceed = 0
    for _ in range(permutations):
        perm = rng.permutation(n)
        rp = float(np.dot(a_c, other_c[np.ix_(perm, perm)][iu]) / denom)
        if two_sided:
            if abs(rp) >= abs(r_ref) - 1e-12:
                exceed += 1
        else:
            if rp >= r_ref - 1e-12:
                exceed += 1
    p_val = float((exceed + 1) / (permutations + 1))
    return r_obs, p_val


def _search_pvalues(
    d_comm: np.ndarray, env_z: np.ndarray, sizes: list[int], *, method: str, permutations: int, seed: int
) -> dict[int, float]:
    """p-value of the largest correlation of each subset size, with the search repeated per permutation."""
    n, p_vars = env_z.shape
    iu = np.triu_indices(n, k=1)
    rank = stats.rankdata if method == "spearman" else (lambda v: np.asarray(v, dtype=float))
    comm = rank(d_comm[iu])
    comm = (comm - comm.mean()) / np.linalg.norm(comm - comm.mean())
    square = np.zeros((n, n))
    square[iu] = comm
    square += square.T
    rng = np.random.default_rng([int(seed), 1])
    shuffled = [comm, *(square[np.ix_(o, o)][iu] for o in (rng.permutation(n) for _ in range(permutations)))]
    sq_diff = [(env_z[:, [i]] - env_z[:, i][None, :])[iu] ** 2 for i in range(p_vars)]
    out: dict[int, float] = {}
    for k in sizes:
        combos = list(itertools.combinations(range(p_vars), k))
        best = np.full(permutations + 1, -2.0)
        for start in range(0, len(combos), 64):
            block = []
            for combo in combos[start:start + 64]:
                v = rank(np.sqrt(sum(sq_diff[i] for i in combo)))
                v = v - v.mean()
                norm = np.linalg.norm(v)
                if norm > 0:
                    block.append(v / norm)
            if block:
                mat = np.vstack(block)
                best = np.maximum(best, [float((mat @ s).max()) for s in shuffled])
        out[k] = float((np.sum(best[1:] >= best[0] - 1e-12) + 1) / (permutations + 1))
    return out


def run_env_gradient(
    ws: Workspace,
    *,
    dist_path: Path,
    metadata_path: Path,
    env_cols: list[str],
    spatial_cols: list[str] | None = None,
    spatial_metric: str = "haversine",
    method: str = "spearman",
    n_classes: int = 0,
    binning: str = "equal_width",
    max_subset_size: int = 4,
    permutations: int = 199,
    seed: int = 42,
    prefix: str = "env_gradient",
) -> dict[str, Any]:
    """Run BIOENV subset correlations and Mantel correlogram across distance classes."""
    prefix = safe_prefix(prefix, EnvGradientRefused)
    if method not in CORR_METHODS:
        raise EnvGradientRefused(f"method inválido: {method}; aceitos: {', '.join(CORR_METHODS)}")
    if spatial_metric not in SPATIAL_METRICS:
        raise EnvGradientRefused(f"spatial_metric inválido: {spatial_metric}; aceitos: {', '.join(SPATIAL_METRICS)}")
    if binning not in BINNING_MODES:
        raise EnvGradientRefused(f"binning inválido: {binning}; aceitos: {', '.join(BINNING_MODES)}")
    if not env_cols:
        raise EnvGradientRefused("informe ao menos uma coluna numérica em --env-cols")
    if spatial_cols is not None and len(spatial_cols) != 2:
        raise EnvGradientRefused("--spatial-cols exige exatamente 2 colunas (ex.: lat,lon ou x,y)")
    if max_subset_size < 1:
        raise EnvGradientRefused("max_subset_size precisa ser >= 1")
    if n_classes < 0 or n_classes == 1:
        raise EnvGradientRefused("n_classes precisa ser 0 (Sturges) ou >= 2")
    if permutations < 19:
        raise EnvGradientRefused("permutations precisa ser >= 19")

    try:
        dist_df = _load_distance_tsv(dist_path)
    except OrdinationRefused as exc:
        raise EnvGradientRefused(str(exc)) from None
    try:
        meta_df, meta_sha = _load_metadata(metadata_path)
    except DecontamPyRefused as exc:
        raise EnvGradientRefused(str(exc)) from None

    env_unique = list(dict.fromkeys(c.strip() for c in env_cols if c.strip()))
    all_needed = list(env_unique)
    if spatial_cols:
        for c in spatial_cols:
            if c not in all_needed:
                all_needed.append(c)

    missing_cols = [c for c in all_needed if c not in meta_df.columns]
    if missing_cols:
        raise EnvGradientRefused(f"colunas ausentes nos metadados: {', '.join(missing_cols)}")

    shared = [s for s in dist_df.index if s in meta_df.index]
    if len(shared) < 5:
        raise EnvGradientRefused(f"amostras alinhadas insuficientes: {len(shared)} (mínimo 5)")

    meta_num = pd.DataFrame(index=shared)
    for col in all_needed:
        meta_num[col] = pd.to_numeric(meta_df.loc[shared, col], errors="coerce")
    complete_mask = meta_num.notna().all(axis=1)
    kept_samples = [s for s, ok in zip(shared, complete_mask.tolist()) if ok]
    if len(kept_samples) < 5:
        raise EnvGradientRefused(
            f"menos de 5 amostras com valores numéricos completos em {', '.join(all_needed)}"
        )

    env_raw = meta_num.loc[kept_samples, env_unique].to_numpy(dtype=float)
    env_sds = np.std(env_raw, axis=0, ddof=1)
    zero_var = [env_unique[i] for i, sd in enumerate(env_sds) if sd <= 1e-12]
    if zero_var:
        raise EnvGradientRefused(f"variáveis ambientais com variância zero: {', '.join(zero_var)}")
    env_z = (env_raw - np.mean(env_raw, axis=0, keepdims=True)) / env_sds[None, :]

    d_comm = dist_df.loc[kept_samples, kept_samples].to_numpy(dtype=float)
    n = len(kept_samples)
    iu = np.triu_indices(n, k=1)
    v_comm = d_comm[iu]
    if np.allclose(v_comm, v_comm[0]):
        raise EnvGradientRefused("matriz de distância comunitária é constante nas amostras válidas")

    rng = np.random.default_rng(int(seed))

    # 1. BIOENV
    p_vars = len(env_unique)
    k_max = min(max_subset_size, p_vars)
    total_combos = sum(math.comb(p_vars, k) for k in range(1, k_max + 1))

    single_var_results: list[dict[str, Any]] = []
    single_pvals: list[float | None] = []
    for idx_v, name in enumerate(env_unique):
        d_v = spatial.distance.squareform(spatial.distance.pdist(env_z[:, [idx_v]], metric="euclidean"))
        r_v, p_v = _mantel_perm_test(d_comm, d_v, method=method, permutations=permutations, rng=rng, two_sided=False)
        single_pvals.append(p_v)
        single_var_results.append(
            {
                "variable": name,
                "correlation": round(r_v, 6) if r_v is not None else None,
                "p_value": round_p(p_v, 6) if p_v is not None else None,
                "q_bh": None,
            }
        )
    q_single = _bh_fdr(single_pvals)
    for row, qv in zip(single_var_results, q_single):
        row["q_bh"] = qv
    single_var_results.sort(key=lambda r: (-(r["correlation"] if r["correlation"] is not None else -2.0), r["variable"]))

    all_subsets: list[dict[str, Any]] = []
    best_by_size: list[dict[str, Any]] = []
    if total_combos <= 2000:
        search_mode = "exhaustive"
        for k in range(1, k_max + 1):
            best_k: dict[str, Any] | None = None
            for combo in itertools.combinations(range(p_vars), k):
                d_sub = spatial.distance.squareform(spatial.distance.pdist(env_z[:, list(combo)], metric="euclidean"))
                r_sub = _corr_pair(v_comm, d_sub[iu], method)
                rec = {
                    "size": k,
                    "variables": [env_unique[i] for i in combo],
                    "correlation": round(r_sub, 6) if r_sub is not None else None,
                }
                all_subsets.append(rec)
                if r_sub is not None and (best_k is None or r_sub > best_k["_raw_r"]):
                    best_k = {**rec, "_raw_r": r_sub, "_combo": combo}
            if best_k is not None:
                d_b = spatial.distance.squareform(
                    spatial.distance.pdist(env_z[:, list(best_k["_combo"])], metric="euclidean")
                )
                _, p_b = _mantel_perm_test(d_comm, d_b, method=method, permutations=permutations, rng=rng, two_sided=False)
                best_by_size.append(
                    {
                        "size": k,
                        "variables": best_k["variables"],
                        "correlation": best_k["correlation"],
                        "p_value": round_p(p_b, 6) if p_b is not None else None,
                    }
                )
    else:
        search_mode = "greedy_forward"
        chosen: list[int] = []
        remaining = list(range(p_vars))
        for k in range(1, k_max + 1):
            best_cand = None
            best_r = -2.0
            for idx_c in remaining:
                trial = chosen + [idx_c]
                d_sub = spatial.distance.squareform(spatial.distance.pdist(env_z[:, trial], metric="euclidean"))
                r_sub = _corr_pair(v_comm, d_sub[iu], method)
                rec = {
                    "size": k,
                    "variables": [env_unique[i] for i in trial],
                    "correlation": round(r_sub, 6) if r_sub is not None else None,
                }
                all_subsets.append(rec)
                if r_sub is not None and r_sub > best_r:
                    best_r = r_sub
                    best_cand = idx_c
            if best_cand is None:
                break
            chosen.append(best_cand)
            remaining.remove(best_cand)
            d_b = spatial.distance.squareform(spatial.distance.pdist(env_z[:, chosen], metric="euclidean"))
            _, p_b = _mantel_perm_test(d_comm, d_b, method=method, permutations=permutations, rng=rng, two_sided=False)
            best_by_size.append(
                {
                    "size": k,
                    "variables": [env_unique[i] for i in chosen],
                    "correlation": round(best_r, 6),
                    "p_value": round_p(p_b, 6) if p_b is not None else None,
                }
            )

    all_subsets.sort(
        key=lambda r: (-(r["correlation"] if r["correlation"] is not None else -2.0), r["size"], ",".join(r["variables"]))
    )

    p_search = (
        _search_pvalues(
            d_comm, env_z, [r["size"] for r in best_by_size], method=method, permutations=permutations, seed=seed
        )
        if search_mode == "exhaustive"
        else {}
    )
    for row in best_by_size:
        row["p_value_with_search"] = round_p(p_search[row["size"]], 6) if row["size"] in p_search else None

    # 2. Mantel Correlogram
    if spatial_cols:
        coords = meta_num.loc[kept_samples, spatial_cols].to_numpy(dtype=float)
        if spatial_metric == "haversine":
            d_grad = _haversine_matrix_km(coords)
            grad_source = f"haversine_km({','.join(spatial_cols)})"
        else:
            d_grad = spatial.distance.squareform(spatial.distance.pdist(coords, metric="euclidean"))
            grad_source = f"euclidean({','.join(spatial_cols)})"
    else:
        d_grad = spatial.distance.squareform(spatial.distance.pdist(env_z, metric="euclidean"))
        grad_source = f"z_euclidean({','.join(env_unique)})"
    np.fill_diagonal(d_grad, 0.0)

    v_grad = d_grad[iu]
    n_pairs = v_grad.size
    if n_classes == 0:
        # Sturges rule on number of pairs, capped at [3, 12]
        n_cls = max(3, min(12, int(round(1.0 + 3.322 * math.log10(max(2, n_pairs))))))  # noqa: RUF046
    else:
        n_cls = int(n_classes)

    g_min = float(np.min(v_grad))
    g_max = float(np.max(v_grad))
    if g_max <= g_min + 1e-12:
        edges = np.array([g_min, g_max + 1e-9], dtype=float)
    elif binning == "quantile":
        edges = np.quantile(v_grad, np.linspace(0.0, 1.0, n_cls + 1))
        edges = np.unique(edges)
        if edges.size < 2:
            edges = np.array([g_min, g_max], dtype=float)
    else:
        edges = np.linspace(g_min, g_max, n_cls + 1)

    correlogram_rows: list[dict[str, Any]] = []
    raw_pvals: list[float | None] = []
    for c_idx in range(len(edges) - 1):
        lo = float(edges[c_idx])
        hi = float(edges[c_idx + 1])
        is_last = c_idx == (len(edges) - 2)
        if is_last:
            in_cls = (d_grad >= lo) & (d_grad <= hi)
        else:
            in_cls = (d_grad >= lo) & (d_grad < hi)
        np.fill_diagonal(in_cls, False)
        n_in = int(np.sum(in_cls[iu]))
        if n_in < 2 or n_in == n_pairs:
            correlogram_rows.append(
                {
                    "class_index": c_idx + 1,
                    "dist_min": round(lo, 6),
                    "dist_max": round(hi, 6),
                    "dist_midpoint": round(0.5 * (lo + hi), 6),
                    "pairs_count": n_in,
                    "mantel_r": None,
                    "p_raw": None,
                    "p_holm": None,
                    "p_bh": None,
                }
            )
            raw_pvals.append(None)
            continue

        # Negative indicator so positive Mantel r means greater similarity within distance class
        model_mat = -in_cls.astype(float)
        np.fill_diagonal(model_mat, 0.0)
        r_c, p_c = _mantel_perm_test(d_comm, model_mat, method=method, permutations=permutations, rng=rng, two_sided=True)
        raw_pvals.append(p_c)
        correlogram_rows.append(
            {
                "class_index": c_idx + 1,
                "dist_min": round(lo, 6),
                "dist_max": round(hi, 6),
                "dist_midpoint": round(0.5 * (lo + hi), 6),
                "pairs_count": n_in,
                "mantel_r": round(r_c, 6) if r_c is not None else None,
                "p_raw": round_p(p_c, 6) if p_c is not None else None,
                "p_holm": None,
                "p_bh": None,
            }
        )

    holm_adj = _holm_adjust(raw_pvals)
    bh_adj = _bh_fdr(raw_pvals)
    for row, ph, pb in zip(correlogram_rows, holm_adj, bh_adj):
        row["p_holm"] = ph
        row["p_bh"] = pb

    # Write TSV artifacts
    ws.metrics_dir.mkdir(parents=True, exist_ok=True)
    bioenv_tsv = ws.metrics_dir / f"{prefix}_bioenv.tsv"
    bioenv_df = pd.DataFrame(
        [
            {"size": r["size"], "variables": ",".join(r["variables"]), "correlation": r["correlation"]}
            for r in all_subsets
        ]
    )
    corr_tsv = ws.metrics_dir / f"{prefix}_correlogram.tsv"
    corr_df = pd.DataFrame(correlogram_rows)

    artifacts: dict[str, Any] = {
        "bioenv_tsv": {
            "path": str(bioenv_tsv),
            "sha256": write_text_atomic(bioenv_tsv, bioenv_df.to_csv(sep="\t", index=False)),
        },
        "correlogram_tsv": {
            "path": str(corr_tsv),
            "sha256": write_text_atomic(corr_tsv, corr_df.to_csv(sep="\t", index=False)),
        },
    }

    from .common import sha256_file

    top_subset = all_subsets[0] if all_subsets else None
    json_path = ws.metrics_dir / f"{prefix}.json"
    payload: dict[str, Any] = {
        "generated_at": utc_iso(),
        "prefix": prefix,
        "seed": int(seed),
        "permutations": int(permutations),
        "method": method,
        "binning": binning,
        "gradient_distance_source": grad_source,
        "distance_matrix": {"path": str(dist_path.resolve()), "sha256": sha256_file(dist_path)},
        "metadata": {"path": str(metadata_path.resolve()), "sha256": meta_sha},
        "env_cols": env_unique,
        "spatial_cols": spatial_cols,
        "spatial_metric": spatial_metric if spatial_cols else None,
        "samples_analyzed": len(kept_samples),
        "samples_dropped": len(shared) - len(kept_samples),
        "bioenv": {
            "search_mode": search_mode,
            "max_subset_size": k_max,
            "subsets_evaluated": len(all_subsets),
            "top_subset": top_subset,
            "best_by_size": best_by_size,
            "single_variables": single_var_results,
            "top_subsets": all_subsets[:20],
        },
        "correlogram": {
            "classes_count": len(correlogram_rows),
            "classes_evaluated": sum(1 for r in correlogram_rows if r["mantel_r"] is not None),
            "classes_p_holm_below_0_05": sum(
                1 for r in correlogram_rows if r["p_holm"] is not None and r["p_holm"] < 0.05
            ),
            "classes": correlogram_rows,
        },
        "artifacts": artifacts,
    }
    json_sha = write_json_atomic(json_path, payload)
    payload["artifacts"]["json"] = {"path": str(json_path), "sha256": json_sha}

    ws.ledger.append(
        "env_gradient_recorded",
        {
            "prefix": prefix,
            "seed": int(seed),
            "method": method,
            "samples_analyzed": len(kept_samples),
            "env_cols_count": len(env_unique),
            "bioenv_top_r": top_subset["correlation"] if top_subset else None,
            "bioenv_top_vars": top_subset["variables"] if top_subset else [],
            "correlogram_classes": len(correlogram_rows),
            "json_path": str(json_path),
            "json_sha256": json_sha,
        },
    )
    return payload
