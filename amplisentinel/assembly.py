"""Ecological assembly null models (`amplisentinel assembly`): RC_bray and phylogenetic betaNTI.

Implements deterministic null-model community assembly diagnostics following
Chase et al. (2011) and Stegen et al. (2012, 2013):
- `RC_bray` (Raup-Crick Bray-Curtis): null communities preserve each sample's
  observed richness and total count while drawing taxa with probability
  proportional to metacommunity occupancy and distributing reads proportional
  to metacommunity abundance.
- `betaNTI` (Beta Nearest Taxon Index, when `--tree` Newick or `.qza` is
  supplied): abundance-weighted `betaMNTD` compared against tip-shuffled
  phylogenetic null distributions.
- Purely numeric interval partitioning at researcher-declared cutoffs
  (`--beta-nti-cutoff`, default `2.0`; `--rc-cutoff`, default `0.95`),
  optionally stratified by within-group vs between-group pairs (`--metadata`
  + `--group-col`).

Data only: reports raw pairwise `betaNTI`, `RC_bray`, `betaMNTD`, Bray-Curtis
values, summary quantiles, and interval counts with explicit `--seed` and
SHA-256 digests. Never asserts ecological assembly mechanisms as facts.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import spatial

from .bio_export import BioExportRefused, _load_counts_or_qza
from .common import (
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .decontam_py import DecontamPyRefused, _load_metadata
from .phylo import PhyloRefused, _load_tree_text, _validate_and_prepare_tree
from .workspace import Workspace


class AssemblyRefused(Exception):
    """Ecological assembly null-model audit could not start."""


def _compute_rc_bray(
    counts_mat: np.ndarray,
    *,
    null_reps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute observed Bray-Curtis and Raup-Crick Bray-Curtis (RC_bray) matrices.

    `counts_mat` has shape (n_features, n_samples).
    """
    _n_features, n_samples = counts_mat.shape
    obs_cond = spatial.distance.pdist(counts_mat.T, metric="braycurtis")
    obs_cond = np.nan_to_num(obs_cond, nan=0.0)
    obs_bc = spatial.distance.squareform(obs_cond)
    np.fill_diagonal(obs_bc, 0.0)

    # Metacommunity weights
    occ_counts = (counts_mat > 0.0).sum(axis=1).astype(float)
    valid_taxa = occ_counts > 0.0
    sub_mat = counts_mat[valid_taxa, :]
    occ_w = occ_counts[valid_taxa]
    occ_prob = occ_w / float(occ_w.sum())

    abund_w = sub_mat.sum(axis=1)
    n_valid = sub_mat.shape[0]
    richness = (sub_mat > 0.0).sum(axis=0).astype(int)
    totals = np.maximum(np.rint(sub_mat.sum(axis=0)).astype(int), richness)

    n_pairs = obs_cond.shape[0]
    n_less = np.zeros(n_pairs, dtype=float)
    n_equal = np.zeros(n_pairs, dtype=float)

    for _ in range(null_reps):
        null_comm = np.zeros((n_samples, n_valid), dtype=float)
        for j in range(n_samples):
            s_j = int(richness[j])
            if s_j <= 0:
                continue
            if s_j >= n_valid:
                chosen = np.arange(n_valid, dtype=int)
            else:
                chosen = rng.choice(n_valid, size=s_j, replace=False, p=occ_prob)
            null_comm[j, chosen] = 1.0
            rem = int(totals[j]) - s_j
            if rem > 0:
                w = abund_w[chosen]
                w_sum = float(w.sum())
                p_sub = w / w_sum if w_sum > 0.0 else np.full(s_j, 1.0 / float(s_j))
                null_comm[j, chosen] += rng.multinomial(rem, p_sub)
        null_cond = spatial.distance.pdist(null_comm, metric="braycurtis")
        null_cond = np.nan_to_num(null_cond, nan=0.0)
        eq = np.abs(null_cond - obs_cond) <= 1e-12
        lt = (null_cond < obs_cond) & (~eq)
        n_less += lt.astype(float)
        n_equal += eq.astype(float)

    rc_cond = 2.0 * ((n_less + 0.5 * n_equal) / float(null_reps)) - 1.0
    rc_mat = spatial.distance.squareform(rc_cond)
    np.fill_diagonal(rc_mat, 0.0)
    return obs_bc, rc_mat


def _compute_beta_mntd_matrix(
    rel_mat: np.ndarray, phylo_dist: np.ndarray, tips: np.ndarray | None = None
) -> np.ndarray:
    """Abundance-weighted pairwise betaMNTD matrix (n_samples x n_samples).

    `rel_mat` has shape (n_taxa, n_samples) with columns summing to 1. `tips[i]` is
    the row of the symmetric `phylo_dist` where taxon i sits (default: row i).
    """
    n_taxa, n_samples = rel_mat.shape
    if tips is None:
        tips = np.arange(n_taxa)
    # nearest[i, b]: distance from taxon i to the nearest taxon present in sample b
    nearest = np.zeros((n_taxa, n_samples), dtype=float)
    for b in range(n_samples):
        present = np.flatnonzero(rel_mat[:, b] > 0.0)
        if present.size:
            nearest[:, b] = phylo_dist[tips[present]].min(axis=0)[tips]
    directional = rel_mat.T @ nearest
    out = 0.5 * (directional + directional.T)
    np.fill_diagonal(out, 0.0)
    return out


def _compute_beta_nti(
    rel_mat: np.ndarray,
    phylo_dist: np.ndarray,
    *,
    null_reps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Observed betaMNTD and tip-shuffled null z-score betaNTI matrices."""
    n_taxa, n_samples = rel_mat.shape
    obs_mntd = _compute_beta_mntd_matrix(rel_mat, phylo_dist)

    # Running mean and sum of squares (Welford) of the null matrices
    null_mean = np.zeros((n_samples, n_samples), dtype=float)
    null_ss = np.zeros_like(null_mean)
    for r in range(1, null_reps + 1):
        null = _compute_beta_mntd_matrix(rel_mat, phylo_dist, rng.permutation(n_taxa))
        delta = null - null_mean
        null_mean += delta / r
        null_ss += delta * (null - null_mean)

    null_sd = np.sqrt(null_ss / (null_reps - 1)) if null_reps > 1 else np.zeros_like(null_mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta_nti = np.where(null_sd > 1e-12, (obs_mntd - null_mean) / null_sd, np.nan)
    np.fill_diagonal(beta_nti, 0.0)
    return obs_mntd, beta_nti


def _quantiles(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"min": None, "q25": None, "median": None, "q75": None, "max": None, "mean": None}
    arr = np.array(vals, dtype=float)
    return {
        "min": round(float(np.min(arr)), 6),
        "q25": round(float(np.percentile(arr, 25)), 6),
        "median": round(float(np.median(arr)), 6),
        "q75": round(float(np.percentile(arr, 75)), 6),
        "max": round(float(np.max(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
    }


def run_assembly(
    ws: Workspace,
    table_path: Path,
    *,
    tree_path: Path | None = None,
    metadata_path: Path | None = None,
    group_col: str | None = None,
    sample_col: str | None = None,
    null_reps: int = 99,
    beta_nti_cutoff: float = 2.0,
    rc_cutoff: float = 0.95,
    prune_missing: bool = False,
    midpoint_root: bool = False,
    seed: int = 42,
    samples_as_rows: bool = False,
    prefix: str = "assembly",
) -> dict[str, Any]:
    """Run deterministic RC_bray and optional phylogenetic betaNTI null-model audit."""
    prefix = safe_prefix(prefix, AssemblyRefused)
    if null_reps < 9:
        raise AssemblyRefused("null_reps precisa ser >= 9")
    if not (0.0 < beta_nti_cutoff < float("inf")):
        raise AssemblyRefused("beta_nti_cutoff precisa ser > 0")
    if not (0.0 < rc_cutoff < 1.0):
        raise AssemblyRefused("rc_cutoff precisa estar estritamente em (0, 1)")
    if group_col is not None and metadata_path is None:
        raise AssemblyRefused("--group-col exige --metadata")

    try:
        counts_df, qza_uuid = _load_counts_or_qza(table_path, samples_as_rows=samples_as_rows)
    except BioExportRefused as exc:
        raise AssemblyRefused(str(exc)) from None

    values = counts_df.to_numpy(dtype=float)
    if not np.all(np.abs(values - np.round(values)) <= 1e-9):
        raise AssemblyRefused(
            "a tabela tem números quebrados; o modelo nulo RC_bray sorteia leituras e exige contagens inteiras"
        )
    col_sums = counts_df.sum(axis=0).to_numpy(dtype=float)
    active_samples = [str(counts_df.columns[i]) for i, s in enumerate(col_sums) if s > 0.0]
    zero_samples = [str(counts_df.columns[i]) for i, s in enumerate(col_sums) if s <= 0.0]
    if len(active_samples) < 3:
        raise AssemblyRefused(f"amostras com leitura > 0 insuficientes: {len(active_samples)} (mínimo 3)")

    active_df = counts_df[active_samples].copy()
    counts_mat = active_df.to_numpy(dtype=float)
    n_samples = len(active_samples)

    rng = np.random.default_rng(int(seed))
    obs_bc, rc_mat = _compute_rc_bray(counts_mat, null_reps=null_reps, rng=rng)

    # Optional phylogenetic betaNTI
    tree_info: dict[str, Any] | None = None
    beta_mntd_mat: np.ndarray | None = None
    beta_nti_mat: np.ndarray | None = None

    if tree_path is not None:
        try:
            tree_text, tree_uuid = _load_tree_text(tree_path)
            tree, tree_stats = _validate_and_prepare_tree(tree_text, midpoint_root=midpoint_root)
        except PhyloRefused as exc:
            raise AssemblyRefused(str(exc)) from None

        tip_set = {t.name for t in tree.tips()}
        table_feats = list(active_df.index)
        common_feats = [f for f in table_feats if f in tip_set]
        missing_in_tree = [f for f in table_feats if f not in tip_set]
        if missing_in_tree and not prune_missing:
            raise AssemblyRefused(
                f"{len(missing_in_tree)} features da tabela não estão na árvore (informe --prune-missing para podar)"
            )
        if len(common_feats) < 3:
            raise AssemblyRefused(
                f"features em comum com a árvore insuficientes: {len(common_feats)} (mínimo 3)"
            )

        pruned_tree = tree.shear(common_feats)
        dm = pruned_tree.tip_tip_distances(endpoints=common_feats)
        phylo_dist = np.asarray(dm.data, dtype=float)
        phylo_dist = 0.5 * (phylo_dist + phylo_dist.T)
        np.fill_diagonal(phylo_dist, 0.0)

        sub_counts = active_df.loc[common_feats].to_numpy(dtype=float)
        sub_sums = sub_counts.sum(axis=0)
        if np.any(sub_sums <= 0.0):
            raise AssemblyRefused("amostra com soma zero após restringir às folhas da árvore")
        rel_phylo = sub_counts / sub_sums[np.newaxis, :]

        beta_mntd_mat, beta_nti_mat = _compute_beta_nti(
            rel_phylo, phylo_dist, null_reps=null_reps, rng=rng
        )
        tree_info = {
            "path": str(tree_path),
            "sha256": sha256_file(tree_path),
            "qza_uuid": tree_uuid,
            "tips_total": len(tip_set),
            "common_features": len(common_feats),
            "features_missing_in_tree": len(missing_in_tree),
            "midpoint_root_applied": tree_stats["midpoint_root_applied"],
        }

    # Optional group labels
    group_map: dict[str, str] | None = None
    meta_info: dict[str, Any] | None = None
    if metadata_path is not None and group_col is not None:
        try:
            meta_df, resolved_sample_col = _load_metadata(metadata_path, sample_col)
        except DecontamPyRefused as exc:
            raise AssemblyRefused(str(exc)) from None
        if group_col not in meta_df.columns:
            raise AssemblyRefused(f"coluna de grupo ausente nos metadados: {group_col}")
        meta_info = {
            "path": str(metadata_path),
            "sha256": sha256_file(metadata_path),
            "sample_col": resolved_sample_col,
            "group_col": group_col,
        }
        group_map = {
            s: str(meta_df.loc[s, group_col]).strip()
            for s in active_samples
            if s in meta_df.index and str(meta_df.loc[s, group_col]).strip()
        }

    # Build pairwise table & interval tallies
    pair_rows: list[dict[str, Any]] = []
    rc_vals: list[float] = []
    bnti_vals: list[float] = []
    bucket_counts_all: dict[str, int] = {}
    bucket_counts_by_scope: dict[str, dict[str, int]] = {}

    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            sa, sb = active_samples[i], active_samples[j]
            bc_v = float(obs_bc[i, j])
            rc_v = float(rc_mat[i, j])
            rc_vals.append(rc_v)

            bm_v: float | None = None
            bn_v: float | None = None
            if beta_mntd_mat is not None and beta_nti_mat is not None:
                bm_v = round(float(beta_mntd_mat[i, j]), 6)
                raw_bn = float(beta_nti_mat[i, j])
                if math.isfinite(raw_bn):
                    bn_v = round(raw_bn, 6)
                    bnti_vals.append(raw_bn)

            # Numeric cutoff bucket (Stegen 2013 interval partition, purely numeric labels)
            if beta_nti_mat is not None:
                if bn_v is None:
                    bucket = "beta_nti_na"
                elif bn_v > beta_nti_cutoff:
                    bucket = "beta_nti_gt_pos_cutoff"
                elif bn_v < -beta_nti_cutoff:
                    bucket = "beta_nti_lt_neg_cutoff"
                elif rc_v > rc_cutoff:
                    bucket = "within_beta_nti_rc_gt_pos_cutoff"
                elif rc_v < -rc_cutoff:
                    bucket = "within_beta_nti_rc_lt_neg_cutoff"
                else:
                    bucket = "within_both_cutoffs"
            else:
                if rc_v > rc_cutoff:
                    bucket = "rc_gt_pos_cutoff"
                elif rc_v < -rc_cutoff:
                    bucket = "rc_lt_neg_cutoff"
                else:
                    bucket = "rc_within_cutoffs"

            ga = group_map.get(sa) if group_map is not None else None
            gb = group_map.get(sb) if group_map is not None else None
            if group_map is None:
                scope = "all_pairs"
            elif ga is None or gb is None:
                scope = "unassigned"
            elif ga == gb:
                scope = f"within:{ga}"
            else:
                pair_g = sorted([ga, gb])
                scope = f"between:{pair_g[0]}_vs_{pair_g[1]}"

            bucket_counts_all[bucket] = bucket_counts_all.get(bucket, 0) + 1
            sc_map = bucket_counts_by_scope.setdefault(scope, {})
            sc_map[bucket] = sc_map.get(bucket, 0) + 1

            pair_rows.append(
                {
                    "sample_a": sa,
                    "sample_b": sb,
                    "group_a": ga,
                    "group_b": gb,
                    "pair_scope": scope,
                    "bray_curtis": round(bc_v, 6),
                    "rc_bray": round(rc_v, 6),
                    "beta_mntd": bm_v,
                    "beta_nti": bn_v,
                    "interval_bucket": bucket,
                }
            )

    n_pairs = len(pair_rows)
    bucket_pcts = {
        k: round(100.0 * v / float(n_pairs), 4) for k, v in sorted(bucket_counts_all.items())
    }

    out_dir = ws.metrics_dir / "assembly"
    out_dir.mkdir(parents=True, exist_ok=True)
    rc_path = out_dir / f"{prefix}_rc_bray.tsv"
    pairs_path = out_dir / f"{prefix}_pairs.tsv"
    rc_df = pd.DataFrame(np.round(rc_mat, 6), index=active_samples, columns=active_samples)
    rc_df.index.name = "sample_id"
    rc_sha = write_text_atomic(rc_path, rc_df.to_csv(sep="\t", index=True))
    pairs_sha = write_text_atomic(pairs_path, pd.DataFrame(pair_rows).to_csv(sep="\t", index=False))

    artifacts: dict[str, Any] = {
        "rc_bray_tsv": {"path": str(rc_path), "sha256": rc_sha},
        "pairs_tsv": {"path": str(pairs_path), "sha256": pairs_sha},
    }
    if beta_nti_mat is not None and beta_mntd_mat is not None:
        bnti_path = out_dir / f"{prefix}_beta_nti.tsv"
        bmntd_path = out_dir / f"{prefix}_beta_mntd.tsv"
        bnti_df = pd.DataFrame(np.round(beta_nti_mat, 6), index=active_samples, columns=active_samples)
        bnti_df.index.name = "sample_id"
        bmntd_df = pd.DataFrame(np.round(beta_mntd_mat, 6), index=active_samples, columns=active_samples)
        bmntd_df.index.name = "sample_id"
        artifacts["beta_nti_tsv"] = {"path": str(bnti_path), "sha256": write_text_atomic(bnti_path, bnti_df.to_csv(sep="\t", index=True))}
        artifacts["beta_mntd_tsv"] = {"path": str(bmntd_path), "sha256": write_text_atomic(bmntd_path, bmntd_df.to_csv(sep="\t", index=True))}

    payload: dict[str, Any] = {
        "generated_at": utc_iso(),
        "prefix": prefix,
        "seed": int(seed),
        "null_reps": int(null_reps),
        "beta_nti_cutoff": float(beta_nti_cutoff),
        "rc_cutoff": float(rc_cutoff),
        "has_phylogeny": tree_info is not None,
        "table": {"path": str(table_path), "sha256": sha256_file(table_path), "qza_uuid": qza_uuid},
        "tree": tree_info,
        "metadata": meta_info,
        "samples_active_nonzero": n_samples,
        "zero_total_samples": zero_samples,
        "pairs_count": n_pairs,
        "rc_bray_summary": _quantiles(rc_vals),
        "beta_nti_summary": _quantiles(bnti_vals) if tree_info is not None else None,
        "interval_counts": dict(sorted(bucket_counts_all.items())),
        "interval_pcts": bucket_pcts,
        "interval_counts_by_scope": {k: dict(sorted(v.items())) for k, v in sorted(bucket_counts_by_scope.items())},
        "artifacts": artifacts,
    }

    metrics_path = ws.metrics_dir / f"{prefix}.json"
    metrics_sha = write_json_atomic(metrics_path, payload)

    ws.ledger.append(
        "assembly_recorded",
        {
            "prefix": prefix,
            "seed": int(seed),
            "null_reps": int(null_reps),
            "has_phylogeny": tree_info is not None,
            "samples_active_nonzero": n_samples,
            "pairs_count": n_pairs,
            "beta_nti_cutoff": float(beta_nti_cutoff),
            "rc_cutoff": float(rc_cutoff),
            "interval_counts": payload["interval_counts"],
            "table": payload["table"],
            "tree": tree_info,
            "artifacts": artifacts,
            "metrics": {"path": str(metrics_path), "sha256": metrics_sha},
        },
    )

    return {
        "metrics_path": str(metrics_path),
        "metrics_sha256": metrics_sha,
        **payload,
    }
