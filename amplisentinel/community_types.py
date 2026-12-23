"""Community typing / enterotype clustering and stability audit (`amplisentinel community-types`).

Evaluates unsupervised community state types (CSTs / enterotypes) across a
researcher-declared range of cluster counts (`--k-range`, e.g. `2..5` or
`2,3,4`) on Jensen-Shannon distance (`jsd`), Bray-Curtis (`braycurtis`),
Jaccard (`jaccard`), Aitchison CLR (`aitchison`), or a precomputed distance
matrix (`--dist`):
- Deterministic PAM (k-medoids BUILD + SWAP, as `cluster::pam` in R) and/or
  hierarchical Ward (`hclust` method `ward.D2` on the distance matrix) / UPGMA
  clustering, with cross-method Adjusted Rand Index (ARI) when `--method both`.
- Bray-Curtis reads the table values as given: a table of counts is neither
  rarefied nor converted to proportions. `source.abundance_used` and
  `source.sample_total_min` / `sample_total_max` record this.
- Per-k internal validity metrics: Silhouette width (mean & min),
  Calinski-Harabasz and Davies-Bouldin indices (on every PCoA axis with a
  positive eigenvalue).
- Tibshirani & Walther (2005) / Koren et al. (2013) split-half Prediction
  Strength with explicit `--seed`.
- Seeded bootstrap cluster stability (ARI mean/SD and mean best-match cluster
  Jaccard).
- Top cluster driver taxa (mean relative abundance & fold enrichment) and
  optional association against a metadata factor (chi2, Cramer's V, ARI).

Data only: reports exact indices for every declared k. Never declares an
optimal k or asserts biological enterotypes.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import cluster, spatial

from .batch_audit import _cramers_v, _silhouette_from_dist
from .bio_export import BioExportRefused, _load_counts_or_qza
from .choices import COMMUNITY_TYPES_METHODS as METHODS
from .choices import COMMUNITY_TYPES_METRICS as METRICS
from .common import (
    load_distance_matrix,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .decontam_py import DecontamPyRefused, _load_metadata
from .workspace import Workspace

ABUNDANCE_USED = {
    "jsd": "proportions of the sample total",
    "braycurtis": "table values as given",
    "jaccard": "presence or absence",
    "aitchison": "centered log-ratio of the table values plus the pseudocount",
}


class CommunityTypesRefused(Exception):
    """Community typing audit could not start."""


def _parse_k_range(spec: str) -> list[int]:
    text = str(spec).strip()
    if not text:
        raise CommunityTypesRefused("k_range vazio")
    ks: set[int] = set()
    for part in text.split(","):
        tok = part.strip()
        if not tok:
            continue
        if ".." in tok:
            bounds = tok.split("..", 1)
            try:
                lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
            except ValueError as exc:
                raise CommunityTypesRefused(f"k_range inválido: {spec} ({exc})") from None
            if lo < 2 or hi < lo:
                raise CommunityTypesRefused(f"k_range inválido: {tok} (exige 2 <= lo <= hi)")
            ks.update(range(lo, hi + 1))
        else:
            try:
                v = int(tok)
            except ValueError as exc:
                raise CommunityTypesRefused(f"k_range inválido: {spec} ({exc})") from None
            if v < 2:
                raise CommunityTypesRefused(f"k precisa ser >= 2: {v}")
            ks.add(v)
    if not ks:
        raise CommunityTypesRefused("k_range sem valores válidos")
    return sorted(ks)


def _adjusted_rand_index(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """Exact Hubert-Arabie Adjusted Rand Index."""
    n = len(labels_a)
    if n < 2:
        return 0.0
    _, a_idx = np.unique(labels_a, return_inverse=True)
    _, b_idx = np.unique(labels_b, return_inverse=True)
    ka = int(a_idx.max()) + 1
    kb = int(b_idx.max()) + 1
    cont = np.zeros((ka, kb), dtype=np.int64)
    np.add.at(cont, (a_idx, b_idx), 1)

    def comb2(arr: np.ndarray) -> float:
        return float(np.sum(arr * (arr - 1) // 2))

    sum_comb_c = comb2(cont)
    sum_comb_a = comb2(cont.sum(axis=1))
    sum_comb_b = comb2(cont.sum(axis=0))
    total_comb = float(n * (n - 1) // 2)
    if total_comb <= 0.0:
        return 0.0
    expected = (sum_comb_a * sum_comb_b) / total_comb
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    if abs(denom) <= 1e-12:
        return 1.0 if abs(sum_comb_c - expected) <= 1e-12 else 0.0
    return float((sum_comb_c - expected) / denom)


def _mean_best_jaccard(ref_labels: np.ndarray, boot_labels: np.ndarray) -> float:
    ref_uniq = np.unique(ref_labels)
    boot_uniq = np.unique(boot_labels)
    scores: list[float] = []
    for r in ref_uniq:
        r_set = ref_labels == r
        best = 0.0
        for b in boot_uniq:
            b_set = boot_labels == b
            inter = int(np.sum(r_set & b_set))
            uni = int(np.sum(r_set | b_set))
            if uni > 0:
                best = max(best, inter / float(uni))
        scores.append(best)
    return float(np.mean(scores)) if scores else 0.0


def _pcoa_coords(dist_mat: np.ndarray) -> np.ndarray:
    """Coordinates on every classical PCoA axis with a positive eigenvalue."""
    n = dist_mat.shape[0]
    d2 = dist_mat * dist_mat
    j = np.eye(n) - np.ones((n, n)) / float(n)
    b = -0.5 * (j @ d2 @ j)
    b = 0.5 * (b + b.T)
    eigvals, eigvecs = np.linalg.eigh(b)
    order = np.argsort(-eigvals)
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    pos = eigvals > 1e-10
    if not np.any(pos):
        return np.zeros((n, 1), dtype=float)
    keep = int(np.sum(pos))
    return eigvecs[:, :keep] * np.sqrt(eigvals[:keep])[np.newaxis, :]


def _calinski_harabasz(coords: np.ndarray, labels: np.ndarray) -> float | None:
    n = coords.shape[0]
    uniq = np.unique(labels)
    k = len(uniq)
    if k < 2 or k >= n:
        return None
    grand = coords.mean(axis=0, keepdims=True)
    ss_b = 0.0
    ss_w = 0.0
    for u in uniq:
        sub = coords[labels == u]
        c = sub.mean(axis=0, keepdims=True)
        ss_b += float(sub.shape[0]) * float(np.sum((c - grand) ** 2))
        ss_w += float(np.sum((sub - c) ** 2))
    if ss_w <= 1e-30:
        return None
    return round((ss_b / float(k - 1)) / (ss_w / float(n - k)), 6)


def _davies_bouldin(coords: np.ndarray, labels: np.ndarray) -> float | None:
    uniq = np.unique(labels)
    k = len(uniq)
    if k < 2:
        return None
    centroids = []
    scatters = []
    for u in uniq:
        sub = coords[labels == u]
        c = sub.mean(axis=0)
        centroids.append(c)
        dists = np.linalg.norm(sub - c, axis=1)
        scatters.append(float(np.mean(dists)))
    c_arr = np.vstack(centroids)
    ratios: list[float] = []
    for i in range(k):
        max_r = 0.0
        for j in range(k):
            if i == j:
                continue
            d_ij = float(np.linalg.norm(c_arr[i] - c_arr[j]))
            if d_ij > 1e-12:
                max_r = max(max_r, (scatters[i] + scatters[j]) / d_ij)
        ratios.append(max_r)
    return round(float(np.mean(ratios)), 6)


def _pam_cluster(dist_mat: np.ndarray, k: int, max_iter: int = 100) -> tuple[np.ndarray, list[int]]:
    """Deterministic PAM (Partitioning Around Medoids: BUILD + SWAP)."""
    n = dist_mat.shape[0]
    # BUILD phase
    medoids: list[int] = [int(np.argmin(dist_mat.sum(axis=1)))]
    nearest_d = dist_mat[:, medoids[0]].copy()
    while len(medoids) < k:
        best_cand = -1
        best_gain = -1.0
        med_set = set(medoids)
        for cand in range(n):
            if cand in med_set:
                continue
            gain = float(np.sum(np.maximum(0.0, nearest_d - dist_mat[:, cand])))
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_cand = cand
        if best_cand < 0:
            # Fallback for duplicate zero-distance rows
            best_cand = next(i for i in range(n) if i not in med_set)
        medoids.append(best_cand)
        nearest_d = np.minimum(nearest_d, dist_mat[:, best_cand])

    # SWAP phase
    def _cost(meds: list[int]) -> float:
        return float(np.sum(np.min(dist_mat[:, meds], axis=1)))

    cur_cost = _cost(medoids)
    for _ in range(max_iter):
        improved = False
        best_meds = medoids
        best_cost = cur_cost
        med_set = set(medoids)
        for mi in range(k):
            for cand in range(n):
                if cand in med_set:
                    continue
                trial = list(medoids)
                trial[mi] = cand
                c = _cost(trial)
                if c < best_cost - 1e-12:
                    best_cost = c
                    best_meds = trial
                    improved = True
        if not improved:
            break
        medoids = best_meds
        cur_cost = best_cost

    # Deterministic canonical relabeling by first occurrence of sample index
    raw_assign = np.argmin(dist_mat[:, medoids], axis=1)
    first_seen = {}
    for idx, cid in enumerate(raw_assign):
        if int(cid) not in first_seen:
            first_seen[int(cid)] = idx
    order = sorted(first_seen.keys(), key=lambda c: first_seen[c])
    remap = {old: new + 1 for new, old in enumerate(order)}
    labels = np.array([remap[int(c)] for c in raw_assign], dtype=int)
    ordered_medoids = [medoids[old] for old in order]
    return labels, ordered_medoids


def _hierarchical_cluster(dist_mat: np.ndarray, k: int, linkage_method: str) -> np.ndarray:
    n = dist_mat.shape[0]
    cond = spatial.distance.squareform(dist_mat, checks=False)
    z = cluster.hierarchy.linkage(cond, method="ward" if linkage_method == "ward" else "average")
    # Keep the first n - k merges: always k clusters, also when merge heights tie.
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    for step in range(n - k):
        members[n + step] = members.pop(int(z[step, 0])) + members.pop(int(z[step, 1]))
    raw = np.empty(n, dtype=int)
    for cid, idxs in members.items():
        raw[idxs] = cid
    first_seen: dict[int, int] = {}
    for idx, cid in enumerate(raw):
        if int(cid) not in first_seen:
            first_seen[int(cid)] = idx
    order = sorted(first_seen.keys(), key=lambda c: first_seen[c])
    remap = {old: new + 1 for new, old in enumerate(order)}
    return np.array([remap[int(c)] for c in raw], dtype=int)


def _cluster_dispatch(dist_mat: np.ndarray, k: int, method: str) -> tuple[np.ndarray, list[int] | None]:
    if method == "pam":
        return _pam_cluster(dist_mat, k)
    return _hierarchical_cluster(dist_mat, k, method), None


def _prediction_strength(
    dist_mat: np.ndarray,
    coords: np.ndarray,
    k: int,
    method: str,
    *,
    n_splits: int,
    rng: np.random.Generator,
) -> tuple[float | None, float | None]:
    """Tibshirani & Walther (2005) split-half Prediction Strength."""
    n = dist_mat.shape[0]
    half = n // 2
    if half < k + 1 or (n - half) < k + 1 or n_splits <= 0:
        return None, None

    ps_vals: list[float] = []
    for _ in range(n_splits):
        perm = rng.permutation(n)
        tr = perm[:half]
        te = perm[half:]
        d_tr = dist_mat[np.ix_(tr, tr)]
        d_te = dist_mat[np.ix_(te, te)]
        c_tr = coords[tr]
        c_te = coords[te]

        lbl_tr, meds_tr = _cluster_dispatch(d_tr, k, method)
        lbl_te, _ = _cluster_dispatch(d_te, k, method)

        # Assign each test sample to nearest training cluster
        if meds_tr is not None:
            med_global = [tr[m] for m in meds_tr]
            pred_te = np.argmin(dist_mat[np.ix_(te, med_global)], axis=1) + 1
        else:
            # Nearest training centroid in PCoA space
            tr_uniq = np.unique(lbl_tr)
            cents = np.vstack([c_tr[lbl_tr == u].mean(axis=0) for u in tr_uniq])
            d_to_c = spatial.distance.cdist(c_te, cents, metric="euclidean")
            pred_te = tr_uniq[np.argmin(d_to_c, axis=1)]

        cluster_scores: list[float] = []
        for u in np.unique(lbl_te):
            idx_u = np.where(lbl_te == u)[0]
            m = len(idx_u)
            if m < 2:
                continue
            p_sub = pred_te[idx_u]
            same_pairs = 0
            tot_pairs = m * (m - 1) // 2
            for a in range(m):
                for b in range(a + 1, m):
                    if p_sub[a] == p_sub[b]:
                        same_pairs += 1
            cluster_scores.append(same_pairs / float(tot_pairs))
        if cluster_scores:
            ps_vals.append(min(cluster_scores))

    if not ps_vals:
        return None, None
    return round(float(np.mean(ps_vals)), 6), round(float(np.std(ps_vals, ddof=1)) if len(ps_vals) > 1 else 0.0, 6)


def _bootstrap_stability(
    dist_mat: np.ndarray,
    ref_labels: np.ndarray,
    k: int,
    method: str,
    *,
    bootstraps: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    n = dist_mat.shape[0]
    if bootstraps <= 0:
        return {"bootstraps": 0, "ari_mean": None, "ari_sd": None, "jaccard_mean": None}
    aris: list[float] = []
    jaccards: list[float] = []
    for _ in range(bootstraps):
        drawn = rng.integers(0, n, size=n)
        uniq = np.unique(drawn)
        if len(uniq) <= k:
            continue
        sub_d = dist_mat[np.ix_(uniq, uniq)]
        sub_lbl, _ = _cluster_dispatch(sub_d, k, method)
        ref_sub = ref_labels[uniq]
        aris.append(_adjusted_rand_index(ref_sub, sub_lbl))
        jaccards.append(_mean_best_jaccard(ref_sub, sub_lbl))
    return {
        "bootstraps": len(aris),
        "ari_mean": round(float(np.mean(aris)), 6) if aris else None,
        "ari_sd": round(float(np.std(aris, ddof=1)), 6) if len(aris) > 1 else 0.0,
        "jaccard_mean": round(float(np.mean(jaccards)), 6) if jaccards else None,
    }


def _compute_distance(
    counts_df: pd.DataFrame,
    metric: str,
    pseudocount: float,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Compute symmetric distance matrix (samples x samples) and relative abundance DataFrame."""
    mat = counts_df.to_numpy(dtype=float)  # (taxa x samples)
    col_sums = mat.sum(axis=0)
    if np.any(col_sums <= 0.0):
        zero_s = [str(counts_df.columns[i]) for i, s in enumerate(col_sums) if s <= 0.0]
        raise CommunityTypesRefused(f"amostras com soma zero impedem cálculo de distância: {zero_s[:5]}")
    rel = mat / col_sums[np.newaxis, :]
    rel_df = pd.DataFrame(rel, index=counts_df.index, columns=counts_df.columns)
    samples_mat = rel.T  # (samples x taxa)

    if metric == "jsd":
        cond = spatial.distance.pdist(samples_mat, metric="jensenshannon")
        cond = np.nan_to_num(cond, nan=0.0, posinf=1.0, neginf=0.0)
    elif metric == "braycurtis":
        cond = spatial.distance.pdist(mat.T, metric="braycurtis")
    elif metric == "jaccard":
        cond = spatial.distance.pdist((mat.T > 0.0).astype(float), metric="jaccard")
    elif metric == "aitchison":
        log_m = np.log(mat + float(pseudocount))
        clr_m = (log_m - log_m.mean(axis=0, keepdims=True)).T
        cond = spatial.distance.pdist(clr_m, metric="euclidean")
    else:
        raise CommunityTypesRefused(f"metric inválido: {metric}")

    dist_mat = spatial.distance.squareform(cond)
    np.fill_diagonal(dist_mat, 0.0)
    return dist_mat, rel_df


def run_community_types(
    ws: Workspace,
    *,
    table_path: Path | None = None,
    dist_path: Path | None = None,
    metric: str = "jsd",
    method: str = "pam",
    k_range: str = "2..5",
    pseudocount: float = 0.5,
    bootstraps: int = 30,
    ps_splits: int = 10,
    seed: int = 42,
    metadata_path: Path | None = None,
    group_col: str | None = None,
    sample_col: str | None = None,
    samples_as_rows: bool = False,
    prefix: str = "community_types",
) -> dict[str, Any]:
    """Run community typing / enterotype clustering and stability audit."""
    prefix = safe_prefix(prefix, CommunityTypesRefused)
    if (table_path is None) == (dist_path is None):
        raise CommunityTypesRefused("informe exatamente um entre --table ou --dist")
    if metric not in METRICS:
        raise CommunityTypesRefused(f"metric inválido: {metric}; aceitos: {', '.join(METRICS)}")
    if method not in METHODS:
        raise CommunityTypesRefused(f"method inválido: {method}; aceitos: {', '.join(METHODS)}")
    if bootstraps < 0 or ps_splits < 0:
        raise CommunityTypesRefused("bootstraps e ps_splits precisam ser >= 0")

    ks = _parse_k_range(k_range)

    rel_df: pd.DataFrame | None = None
    source_info: dict[str, Any]
    if table_path is not None:
        try:
            counts_df, qza_uuid = _load_counts_or_qza(table_path, samples_as_rows=samples_as_rows)
        except BioExportRefused as exc:
            raise CommunityTypesRefused(str(exc)) from None
        # PAM breaks exact ties by position: a fixed order gives the same groups for the same samples.
        counts_df = counts_df[sorted(counts_df.columns)]
        samples = list(counts_df.columns)
        dist_mat, rel_df = _compute_distance(counts_df, metric, pseudocount)
        source_info = {
            "kind": "feature_table",
            "path": str(table_path),
            "sha256": sha256_file(table_path),
            "qza_uuid": qza_uuid,
            "metric": metric,
            "abundance_used": ABUNDANCE_USED[metric],
            "sample_total_min": float(counts_df.sum(axis=0).min()),
            "sample_total_max": float(counts_df.sum(axis=0).max()),
        }
    else:
        assert dist_path is not None
        ddf = load_distance_matrix(dist_path, CommunityTypesRefused)
        ddf = ddf.sort_index()
        ddf = ddf[list(ddf.index)]
        samples = list(ddf.index)
        dist_mat = ddf.to_numpy(dtype=float)
        source_info = {
            "kind": "distance_matrix",
            "path": str(dist_path),
            "sha256": sha256_file(dist_path),
            "metric": "precomputed",
        }

    n_samples = len(samples)
    if n_samples < 4:
        raise CommunityTypesRefused(f"amostras insuficientes para agrupamento: {n_samples} (mínimo 4)")
    max_k = max(ks)
    if max_k >= n_samples:
        raise CommunityTypesRefused(f"maior k ({max_k}) precisa ser menor que o número de amostras ({n_samples})")

    meta_labels: np.ndarray | None = None
    meta_mask: np.ndarray | None = None
    meta_info: dict[str, Any] | None = None
    if group_col is not None and metadata_path is None:
        raise CommunityTypesRefused("--group-col exige --metadata")
    if metadata_path is not None and group_col is not None:
        try:
            meta_df, resolved_sample_col = _load_metadata(metadata_path, sample_col)
        except DecontamPyRefused as exc:
            raise CommunityTypesRefused(str(exc)) from None
        if group_col not in meta_df.columns:
            raise CommunityTypesRefused(f"coluna de grupo ausente nos metadados: {group_col}")
        meta_info = {
            "path": str(metadata_path),
            "sha256": sha256_file(metadata_path),
            "sample_col": resolved_sample_col,
            "group_col": group_col,
        }
        vals = []
        valid_m = []
        for s in samples:
            if s in meta_df.index and str(meta_df.loc[s, group_col]).strip():
                vals.append(str(meta_df.loc[s, group_col]).strip())
                valid_m.append(True)
            else:
                vals.append("")
                valid_m.append(False)
        meta_labels = np.array(vals, dtype=object)
        meta_mask = np.array(valid_m, dtype=bool)

    coords = _pcoa_coords(dist_mat)
    methods_to_run = ["pam", "ward"] if method == "both" else [method]
    rng = np.random.default_rng(int(seed))

    k_rows: list[dict[str, Any]] = []
    assignments: dict[str, list[Any]] = {"sample_id": list(samples)}
    drivers_rows: list[dict[str, Any]] = []
    labels_by_method_k: dict[tuple[str, int], np.ndarray] = {}

    for m_name in methods_to_run:
        for k in ks:
            labels, medoids = _cluster_dispatch(dist_mat, k, m_name)
            labels_by_method_k[(m_name, k)] = labels
            assignments[f"{m_name}_k{k}"] = [f"CST{int(c)}" for c in labels]

            sil = _silhouette_from_dist(dist_mat, labels)
            ch = _calinski_harabasz(coords, labels)
            db = _davies_bouldin(coords, labels)
            ps_mean, ps_sd = _prediction_strength(
                dist_mat, coords, k, m_name, n_splits=ps_splits, rng=rng
            )
            boot = _bootstrap_stability(
                dist_mat, labels, k, m_name, bootstraps=bootstraps, rng=rng
            )

            sizes = {f"CST{int(u)}": int(np.sum(labels == u)) for u in sorted(np.unique(labels))}
            min_size = min(sizes.values()) if sizes else 0

            meta_assoc: dict[str, Any] | None = None
            if meta_labels is not None and meta_mask is not None and int(np.sum(meta_mask)) >= 4:
                cv, cp, _ = _cramers_v(labels[meta_mask], meta_labels[meta_mask])
                ari_m = round(_adjusted_rand_index(labels[meta_mask], meta_labels[meta_mask]), 6)
                meta_assoc = {
                    "group_col": group_col,
                    "cramers_v": cv,
                    "chi2_p_value": cp,
                    "adjusted_rand_index": ari_m,
                }

            k_rows.append(
                {
                    "method": m_name,
                    "k": int(k),
                    "silhouette_mean": sil,
                    "calinski_harabasz": ch,
                    "davies_bouldin": db,
                    "prediction_strength_mean": ps_mean,
                    "prediction_strength_sd": ps_sd,
                    "bootstrap_ari_mean": boot["ari_mean"],
                    "bootstrap_ari_sd": boot["ari_sd"],
                    "bootstrap_jaccard_mean": boot["jaccard_mean"],
                    "min_cluster_size": int(min_size),
                    "cluster_sizes": sizes,
                    "medoid_samples": [samples[m] for m in medoids] if medoids is not None else None,
                    "metadata_association": meta_assoc,
                }
            )

            # Cluster driver taxa
            if rel_df is not None:
                rel_mat = rel_df.to_numpy(dtype=float)  # (taxa x samples)
                taxa_names = list(rel_df.index)
                for u in sorted(np.unique(labels)):
                    in_c = labels == u
                    out_c = ~in_c
                    in_mean = rel_mat[:, in_c].mean(axis=1)
                    out_mean = rel_mat[:, out_c].mean(axis=1) if np.any(out_c) else np.zeros_like(in_mean)
                    top_idx = np.argsort(-in_mean)[:5]
                    for rank_pos, ti in enumerate(top_idx, start=1):
                        im = float(in_mean[ti])
                        om = float(out_mean[ti])
                        fc = round(im / om, 4) if om > 1e-12 else (float("inf") if im > 0 else 0.0)
                        drivers_rows.append(
                            {
                                "method": m_name,
                                "k": int(k),
                                "cluster": f"CST{int(u)}",
                                "rank": rank_pos,
                                "feature_id": taxa_names[ti],
                                "mean_rel_abund_in_cluster": round(im, 6),
                                "mean_rel_abund_outside": round(om, 6),
                                "fold_enrichment": "inf" if isinstance(fc, float) and math.isinf(fc) else fc,
                            }
                        )

    cross_method_ari: list[dict[str, Any]] = []
    if method == "both":
        for k in ks:
            ari_pw = _adjusted_rand_index(labels_by_method_k[("pam", k)], labels_by_method_k[("ward", k)])
            cross_method_ari.append({"k": int(k), "pam_vs_ward_ari": round(ari_pw, 6)})

    out_dir = ws.metrics_dir / "community_types"
    out_dir.mkdir(parents=True, exist_ok=True)
    k_metrics_path = out_dir / f"{prefix}_k_metrics.tsv"
    assign_path = out_dir / f"{prefix}_assignments.tsv"
    drivers_path = out_dir / f"{prefix}_drivers.tsv"

    flat_k_rows = [
        {
            "method": r["method"],
            "k": r["k"],
            "silhouette_mean": r["silhouette_mean"],
            "calinski_harabasz": r["calinski_harabasz"],
            "davies_bouldin": r["davies_bouldin"],
            "prediction_strength_mean": r["prediction_strength_mean"],
            "prediction_strength_sd": r["prediction_strength_sd"],
            "bootstrap_ari_mean": r["bootstrap_ari_mean"],
            "bootstrap_ari_sd": r["bootstrap_ari_sd"],
            "bootstrap_jaccard_mean": r["bootstrap_jaccard_mean"],
            "min_cluster_size": r["min_cluster_size"],
        }
        for r in k_rows
    ]
    k_metrics_sha = write_text_atomic(k_metrics_path, pd.DataFrame(flat_k_rows).to_csv(sep="\t", index=False))
    assign_sha = write_text_atomic(assign_path, pd.DataFrame(assignments).to_csv(sep="\t", index=False))

    artifacts: dict[str, Any] = {
        "k_metrics_tsv": {"path": str(k_metrics_path), "sha256": k_metrics_sha},
        "assignments_tsv": {"path": str(assign_path), "sha256": assign_sha},
    }
    if drivers_rows:
        drivers_sha = write_text_atomic(drivers_path, pd.DataFrame(drivers_rows).to_csv(sep="\t", index=False))
        artifacts["drivers_tsv"] = {"path": str(drivers_path), "sha256": drivers_sha}

    payload: dict[str, Any] = {
        "generated_at": utc_iso(),
        "prefix": prefix,
        "seed": int(seed),
        "method": method,
        "methods_evaluated": methods_to_run,
        "k_values": ks,
        "bootstraps": int(bootstraps),
        "prediction_strength_splits": int(ps_splits),
        "samples_count": n_samples,
        "source": source_info,
        "metadata": meta_info,
        "k_evaluations": k_rows,
        "cross_method_ari": cross_method_ari,
        "drivers_preview": drivers_rows[:40],
        "artifacts": artifacts,
    }

    metrics_path = ws.metrics_dir / f"{prefix}.json"
    metrics_sha = write_json_atomic(metrics_path, payload)

    ws.ledger.append(
        "community_types_recorded",
        {
            "prefix": prefix,
            "seed": int(seed),
            "method": method,
            "metric": source_info["metric"],
            "k_values": ks,
            "samples_count": n_samples,
            "bootstraps": int(bootstraps),
            "source": source_info,
            "artifacts": artifacts,
            "metrics": {"path": str(metrics_path), "sha256": metrics_sha},
        },
    )

    return {
        "metrics_path": str(metrics_path),
        "metrics_sha256": metrics_sha,
        **payload,
    }
