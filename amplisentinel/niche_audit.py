"""Niche breadth, overlap, Baselga beta partitioning, and functional redundancy (`amplisentinel niche-audit`).

Computes four ecological structure diagnostics in pure Python/NumPy/SciPy:
1. **Baselga Beta-Diversity Partitioning** (Baselga 2010, 2012, 2013):
   - Incidence-based Sørensen (`beta_SOR = beta_SIM + beta_SNE`) and Jaccard
     (`beta_JAC = beta_JTU + beta_JNE`) turnover vs nestedness-resultant
     components (both pairwise matrices and deterministic fixed-size multi-site
     subsampling across groups).
   - Abundance-based Bray-Curtis (`beta_BC = beta_BC.bal + beta_BC.gra`)
     balanced variation vs abundance gradient components.
2. **Levins' Niche Breadth** (`B` and standardized `B_A`, Levins 1968 / Hurlbert
   1978) per taxon across samples (and across habitat groups when `--group-col`
   is supplied).
3. **Pianka (`O_jk`) and Schoener (`D_jk`) Pairwise Niche Overlap** across top
   prevalent/abundant taxa.
4. **Functional Redundancy Audit** (optional `--functional-table`): compares
   pairwise taxonomic vs functional Bray-Curtis dissimilarity (`d_tax - d_func`,
   ratio `1 - d_func / d_tax`, and deterministic Mantel Spearman correlation).

Data only: reports numeric indices, quantiles, pairwise matrices, seed, and
SHA-256 digests. Never labels taxa as generalists/specialists or recommends
ecological interpretations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import spatial, stats

from .bio_export import BioExportRefused, _load_counts_or_qza
from .common import round_p, safe_prefix, utc_iso, write_json_atomic, write_text_atomic
from .decontam_py import DecontamPyRefused
from .decontam_py import _load_metadata_sha as _load_metadata
from .workspace import Workspace


class NicheAuditRefused(Exception):
    """Niche and beta-partitioning audit could not start."""


def _quantiles(vals: np.ndarray | list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "min": None, "q25": None, "median": None, "q75": None, "max": None, "mean": None}
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "min": round(float(np.min(arr)), 6),
        "q25": round(float(q25), 6),
        "median": round(float(med), 6),
        "q75": round(float(q75), 6),
        "max": round(float(np.max(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
    }


def _baselga_pairwise(mat: np.ndarray) -> dict[str, np.ndarray]:
    """Compute pairwise Baselga partitioning matrices for (taxa x samples) array."""
    n_samples = mat.shape[1]
    pres = (mat > 0.0).astype(float)
    # a[j, k] = shared taxa, richness[j] = total taxa in j
    a_mat = pres.T @ pres
    rich = np.diag(a_mat)
    b_mat = rich[:, None] - a_mat
    c_mat = rich[None, :] - a_mat
    min_bc = np.minimum(b_mat, c_mat)

    # Sorensen: (b+c)/(2a+b+c), Simpson turnover: min(b,c)/(a+min(b,c))
    denom_sor = 2.0 * a_mat + b_mat + c_mat
    beta_sor = np.divide(b_mat + c_mat, denom_sor, out=np.zeros_like(denom_sor), where=denom_sor > 0)
    denom_sim = a_mat + min_bc
    beta_sim = np.divide(min_bc, denom_sim, out=np.zeros_like(denom_sim), where=denom_sim > 0)
    beta_sne = np.clip(beta_sor - beta_sim, 0.0, 1.0)

    # Jaccard: (b+c)/(a+b+c), JTU: 2*min(b,c)/(a+2*min(b,c))
    denom_jac = a_mat + b_mat + c_mat
    beta_jac = np.divide(b_mat + c_mat, denom_jac, out=np.zeros_like(denom_jac), where=denom_jac > 0)
    denom_jtu = a_mat + 2.0 * min_bc
    beta_jtu = np.divide(2.0 * min_bc, denom_jtu, out=np.zeros_like(denom_jtu), where=denom_jtu > 0)
    beta_jne = np.clip(beta_jac - beta_jtu, 0.0, 1.0)

    # Abundance-based Bray-Curtis partitioning (Baselga 2013)
    beta_bc = np.zeros((n_samples, n_samples), dtype=float)
    beta_bc_bal = np.zeros((n_samples, n_samples), dtype=float)
    beta_bc_gra = np.zeros((n_samples, n_samples), dtype=float)
    for j in range(n_samples):
        xj = mat[:, j]
        for k in range(j + 1, n_samples):
            xk = mat[:, k]
            a_val = float(np.sum(np.minimum(xj, xk)))
            b_val = float(np.sum(np.maximum(0.0, xj - xk)))
            c_val = float(np.sum(np.maximum(0.0, xk - xj)))
            denom_t = 2.0 * a_val + b_val + c_val
            tot = (b_val + c_val) / denom_t if denom_t > 0.0 else 0.0
            mn = min(b_val, c_val)
            denom_b = a_val + mn
            bal = mn / denom_b if denom_b > 0.0 else 0.0
            gra = max(0.0, tot - bal)
            beta_bc[j, k] = beta_bc[k, j] = tot
            beta_bc_bal[j, k] = beta_bc_bal[k, j] = bal
            beta_bc_gra[j, k] = beta_bc_gra[k, j] = gra

    for m in (beta_sor, beta_sim, beta_sne, beta_jac, beta_jtu, beta_jne, beta_bc, beta_bc_bal, beta_bc_gra):
        np.fill_diagonal(m, 0.0)

    return {
        "beta_sor": beta_sor,
        "beta_sim": beta_sim,
        "beta_sne": beta_sne,
        "beta_jac": beta_jac,
        "beta_jtu": beta_jtu,
        "beta_jne": beta_jne,
        "beta_bc": beta_bc,
        "beta_bc_bal": beta_bc_bal,
        "beta_bc_gra": beta_bc_gra,
    }


def _baselga_multisite_once(pres_sub: np.ndarray) -> dict[str, float]:
    """Multi-site Baselga (2010, 2012) on binary (taxa x m_samples) matrix."""
    m = pres_sub.shape[1]
    if m < 2:
        return {
            "beta_sor_multi": 0.0,
            "beta_sim_multi": 0.0,
            "beta_sne_multi": 0.0,
            "beta_jac_multi": 0.0,
            "beta_jtu_multi": 0.0,
            "beta_jne_multi": 0.0,
        }
    rich = pres_sub.sum(axis=0)
    s_total = float(np.sum(pres_sub.sum(axis=1) > 0))
    sum_si_minus_st = float(np.sum(rich) - s_total)

    a_mat = pres_sub.T @ pres_sub
    b_mat = rich[:, None] - a_mat
    c_mat = rich[None, :] - a_mat
    iu = np.triu_indices(m, k=1)
    min_sum = float(np.sum(np.minimum(b_mat[iu], c_mat[iu])))
    max_sum = float(np.sum(np.maximum(b_mat[iu], c_mat[iu])))

    d_sor = 2.0 * sum_si_minus_st + min_sum + max_sum
    sor = (min_sum + max_sum) / d_sor if d_sor > 0.0 else 0.0
    d_sim = sum_si_minus_st + min_sum
    sim = min_sum / d_sim if d_sim > 0.0 else 0.0
    sne = max(0.0, sor - sim)

    d_jac = sum_si_minus_st + min_sum + max_sum
    jac = (min_sum + max_sum) / d_jac if d_jac > 0.0 else 0.0
    d_jtu = sum_si_minus_st + 2.0 * min_sum
    jtu = (2.0 * min_sum) / d_jtu if d_jtu > 0.0 else 0.0
    jne = max(0.0, jac - jtu)

    return {
        "beta_sor_multi": sor,
        "beta_sim_multi": sim,
        "beta_sne_multi": sne,
        "beta_jac_multi": jac,
        "beta_jtu_multi": jtu,
        "beta_jne_multi": jne,
    }


def _baselga_multisite_sampled(
    pres: np.ndarray,
    *,
    subsample_n: int,
    draws: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Fixed-size multi-site Baselga summary via deterministic subsampling."""
    n = pres.shape[1]
    k = min(subsample_n, n)
    if k < 2:
        return {"subsample_n": k, "draws": 0, "metrics": None}
    if k == n:
        once = _baselga_multisite_once(pres)
        return {
            "subsample_n": k,
            "draws": 1,
            "metrics": {key: {"mean": round(val, 6), "sd": 0.0} for key, val in once.items()},
        }
    acc: dict[str, list[float]] = {
        "beta_sor_multi": [],
        "beta_sim_multi": [],
        "beta_sne_multi": [],
        "beta_jac_multi": [],
        "beta_jtu_multi": [],
        "beta_jne_multi": [],
    }
    for _ in range(draws):
        idx = rng.choice(n, size=k, replace=False)
        res = _baselga_multisite_once(pres[:, idx])
        for key, val in res.items():
            acc[key].append(val)
    return {
        "subsample_n": k,
        "draws": int(draws),
        "metrics": {
            key: {
                "mean": round(float(np.mean(vals)), 6),
                "sd": round(float(np.std(vals, ddof=1)), 6) if len(vals) > 1 else 0.0,
            }
            for key, vals in acc.items()
        },
    }


def _summarize_partition(
    total_m: np.ndarray,
    turn_m: np.ndarray,
    nest_m: np.ndarray,
    pair_indices: tuple[np.ndarray, np.ndarray],
) -> dict[str, Any]:
    t_vals = total_m[pair_indices]
    u_vals = turn_m[pair_indices]
    n_vals = nest_m[pair_indices]
    pos = t_vals > 1e-12
    frac = np.divide(u_vals[pos], t_vals[pos]) if np.any(pos) else np.array([], dtype=float)
    return {
        "total": _quantiles(t_vals),
        "turnover_or_balanced": _quantiles(u_vals),
        "nestedness_or_gradient": _quantiles(n_vals),
        "turnover_fraction_of_total": _quantiles(frac),
    }


def _mantel_spearman(
    d1: np.ndarray,
    d2: np.ndarray,
    *,
    permutations: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    n = d1.shape[0]
    iu = np.triu_indices(n, k=1)
    v1 = d1[iu]
    v2 = d2[iu]
    if v1.size < 3 or np.allclose(v1, v1[0]) or np.allclose(v2, v2[0]):
        return {"spearman_r": None, "p_value": None, "permutations": int(permutations)}
    r_obs, _ = stats.spearmanr(v1, v2)
    if not np.isfinite(r_obs):
        return {"spearman_r": None, "p_value": None, "permutations": int(permutations)}
    exceed = 0
    for _ in range(permutations):
        perm = rng.permutation(n)
        d2p = d2[np.ix_(perm, perm)]
        rp, _ = stats.spearmanr(v1, d2p[iu])
        if np.isfinite(rp) and abs(rp) >= abs(r_obs) - 1e-12:
            exceed += 1
    p_val = float((exceed + 1) / (permutations + 1))
    return {
        "spearman_r": round(float(r_obs), 6),
        "p_value": round_p(p_val, 6),
        "permutations": int(permutations),
    }


def run_niche_audit(
    ws: Workspace,
    *,
    table_path: Path,
    metadata_path: Path | None = None,
    group_col: str | None = None,
    functional_table_path: Path | None = None,
    max_overlap_taxa: int = 50,
    top_pairs: int = 30,
    multisite_n: int = 5,
    multisite_draws: int = 25,
    permutations: int = 199,
    seed: int = 42,
    samples_as_rows: bool = False,
    prefix: str = "niche_audit",
) -> dict[str, Any]:
    """Compute Baselga beta partitioning, Levins niche breadth, Pianka/Schoener overlap, and optional FRI."""
    prefix = safe_prefix(prefix, NicheAuditRefused)
    if max_overlap_taxa < 2:
        raise NicheAuditRefused("max_overlap_taxa precisa ser >= 2")
    if top_pairs < 1:
        raise NicheAuditRefused("top_pairs precisa ser >= 1")
    if multisite_n < 2:
        raise NicheAuditRefused("multisite_n precisa ser >= 2")
    if multisite_draws < 1:
        raise NicheAuditRefused("multisite_draws precisa ser >= 1")
    if permutations < 19:
        raise NicheAuditRefused("permutations precisa ser >= 19")
    if group_col and metadata_path is None:
        raise NicheAuditRefused("--group-col exige --metadata")

    try:
        counts_df, table_meta = _load_counts_or_qza(table_path, samples_as_rows=samples_as_rows)
    except BioExportRefused as exc:
        raise NicheAuditRefused(str(exc)) from None

    meta_info: dict[str, Any] | None = None
    meta_df: pd.DataFrame | None = None
    if metadata_path is not None:
        try:
            meta_df, meta_sha = _load_metadata(metadata_path)
        except DecontamPyRefused as exc:
            raise NicheAuditRefused(str(exc)) from None
        meta_info = {"path": str(metadata_path.resolve()), "sha256": meta_sha}
        if group_col and group_col not in meta_df.columns:
            raise NicheAuditRefused(f"coluna de grupo '{group_col}' ausente nos metadados")

    if meta_df is not None and group_col:
        shared = [s for s in counts_df.columns if s in meta_df.index]
        meta_sub = meta_df.loc[shared]
        valid = meta_sub[group_col].notna() & (meta_sub[group_col].astype(str).str.strip() != "")
        sample_ids = [s for s, ok in zip(shared, valid.tolist()) if ok]
    else:
        sample_ids = list(counts_df.columns)

    if len(sample_ids) < 3:
        raise NicheAuditRefused(f"exige pelo menos 3 amostras alinhadas; encontrado: {len(sample_ids)}")

    aligned = counts_df[sample_ids].astype(float)
    raw_mat = aligned.to_numpy(dtype=float)
    col_sums = raw_mat.sum(axis=0)
    nonzero_idx = [i for i, s in enumerate(col_sums) if s > 0.0]
    zero_samples = [sample_ids[i] for i, s in enumerate(col_sums) if s <= 0.0]
    if len(nonzero_idx) < 3:
        raise NicheAuditRefused("menos de 3 amostras com contagem total > 0")

    active_samples = [sample_ids[i] for i in nonzero_idx]
    mat = raw_mat[:, nonzero_idx]
    active_sums = mat.sum(axis=0)
    rel_mat = mat / active_sums[None, :]
    taxa_names = list(aligned.index)
    n_taxa, n_samples = mat.shape

    rng = np.random.default_rng(int(seed))

    # 1. Baselga beta-diversity partitioning
    baselga_mats = _baselga_pairwise(mat)
    iu_all = np.triu_indices(n_samples, k=1)
    pres = (mat > 0.0).astype(float)
    equal_totals = bool(np.allclose(active_sums, active_sums[0], rtol=1e-6, atol=1e-9))

    baselga_summary: dict[str, Any] = {
        "pairs_count": int(iu_all[0].size),
        "input_totals_equal": equal_totals,
        "sorensen": _summarize_partition(
            baselga_mats["beta_sor"], baselga_mats["beta_sim"], baselga_mats["beta_sne"], iu_all
        ),
        "jaccard": _summarize_partition(
            baselga_mats["beta_jac"], baselga_mats["beta_jtu"], baselga_mats["beta_jne"], iu_all
        ),
        "braycurtis": _summarize_partition(
            baselga_mats["beta_bc"], baselga_mats["beta_bc_bal"], baselga_mats["beta_bc_gra"], iu_all
        ),
        "multisite_overall": _baselga_multisite_sampled(
            pres, subsample_n=multisite_n, draws=multisite_draws, rng=rng
        ),
    }

    groups_arr: np.ndarray | None = None
    baselga_by_group: dict[str, Any] | None = None
    if meta_df is not None and group_col:
        groups_arr = meta_df.loc[active_samples, group_col].astype(str).to_numpy()
        uniq_groups = sorted(set(groups_arr.tolist()))
        within_r: list[int] = []
        within_c: list[int] = []
        between_r: list[int] = []
        between_c: list[int] = []
        for j, k in zip(iu_all[0].tolist(), iu_all[1].tolist()):
            if groups_arr[j] == groups_arr[k]:
                within_r.append(j)
                within_c.append(k)
            else:
                between_r.append(j)
                between_c.append(k)

        per_group_multi: dict[str, Any] = {}
        for g in uniq_groups:
            g_idx = np.where(groups_arr == g)[0]
            if g_idx.size >= 2:
                per_group_multi[g] = {
                    "n_samples": int(g_idx.size),
                    **_baselga_multisite_sampled(
                        pres[:, g_idx], subsample_n=multisite_n, draws=multisite_draws, rng=rng
                    ),
                }
            else:
                per_group_multi[g] = {"n_samples": int(g_idx.size), "subsample_n": int(g_idx.size), "draws": 0, "metrics": None}

        baselga_by_group = {
            "group_col": group_col,
            "within_pairs_count": len(within_r),
            "between_pairs_count": len(between_r),
            "within_sorensen": _summarize_partition(
                baselga_mats["beta_sor"],
                baselga_mats["beta_sim"],
                baselga_mats["beta_sne"],
                (np.asarray(within_r, dtype=int), np.asarray(within_c, dtype=int)),
            )
            if within_r
            else None,
            "between_sorensen": _summarize_partition(
                baselga_mats["beta_sor"],
                baselga_mats["beta_sim"],
                baselga_mats["beta_sne"],
                (np.asarray(between_r, dtype=int), np.asarray(between_c, dtype=int)),
            )
            if between_r
            else None,
            "within_braycurtis": _summarize_partition(
                baselga_mats["beta_bc"],
                baselga_mats["beta_bc_bal"],
                baselga_mats["beta_bc_gra"],
                (np.asarray(within_r, dtype=int), np.asarray(within_c, dtype=int)),
            )
            if within_r
            else None,
            "between_braycurtis": _summarize_partition(
                baselga_mats["beta_bc"],
                baselga_mats["beta_bc_bal"],
                baselga_mats["beta_bc_gra"],
                (np.asarray(between_r, dtype=int), np.asarray(between_c, dtype=int)),
            )
            if between_r
            else None,
            "multisite_by_group": per_group_multi,
        }

    # 2. Levins' Niche Breadth per taxon
    # Resource utilization profile per taxon: p_ij = rel_ij / sum_k rel_ik
    row_rel_sums = rel_mat.sum(axis=1)
    nonzero_taxa_idx = np.where(row_rel_sums > 0.0)[0]
    if nonzero_taxa_idx.size == 0:
        raise NicheAuditRefused("nenhum táxon com abundância > 0 nas amostras ativas")

    group_means_mat: np.ndarray | None = None
    n_groups = 0
    if groups_arr is not None:
        uniq_groups = sorted(set(groups_arr.tolist()))
        n_groups = len(uniq_groups)
        if n_groups >= 2:
            group_means_mat = np.column_stack(
                [rel_mat[:, groups_arr == g].mean(axis=1) for g in uniq_groups]
            )

    niche_rows: list[dict[str, Any]] = []
    ba_vals: list[float] = []
    b_vals: list[float] = []
    for idx in nonzero_taxa_idx.tolist():
        p = rel_mat[idx, :] / row_rel_sums[idx]
        denom = float(np.sum(p ** 2))
        b_val = (1.0 / denom) if denom > 0.0 else 0.0
        ba_val = (b_val - 1.0) / (n_samples - 1.0) if n_samples > 1 else 0.0
        ba_val = float(np.clip(ba_val, 0.0, 1.0))
        prev = float(np.mean(mat[idx, :] > 0.0))
        mean_rel = float(np.mean(rel_mat[idx, :]))

        b_grp: float | None = None
        ba_grp: float | None = None
        if group_means_mat is not None and n_groups >= 2:
            gm = group_means_mat[idx, :]
            gm_sum = float(gm.sum())
            if gm_sum > 0.0:
                pg = gm / gm_sum
                b_g = 1.0 / float(np.sum(pg ** 2))
                b_grp = round(float(b_g), 6)
                ba_grp = round(float(np.clip((b_g - 1.0) / (n_groups - 1.0), 0.0, 1.0)), 6)

        b_vals.append(b_val)
        ba_vals.append(ba_val)
        niche_rows.append(
            {
                "taxon": taxa_names[idx],
                "prevalence": round(prev, 6),
                "mean_rel_abundance": round(mean_rel, 8),
                "levins_B": round(float(b_val), 6),
                "levins_BA": round(ba_val, 6),
                "levins_B_group": b_grp,
                "levins_BA_group": ba_grp,
            }
        )

    niche_rows.sort(key=lambda r: (-r["levins_BA"], -r["mean_rel_abundance"], r["taxon"]))

    # 3. Pianka & Schoener Pairwise Niche Overlap (top prevalent/abundant taxa)
    ranked_taxa = sorted(
        nonzero_taxa_idx.tolist(),
        key=lambda i: (-float(np.mean(mat[i, :] > 0.0)), -float(np.mean(rel_mat[i, :])), taxa_names[i]),
    )[: min(max_overlap_taxa, int(nonzero_taxa_idx.size))]

    overlap_pairs: list[dict[str, Any]] = []
    pianka_vals: list[float] = []
    schoener_vals: list[float] = []
    if len(ranked_taxa) >= 2:
        p_sub = rel_mat[ranked_taxa, :] / row_rel_sums[ranked_taxa, None]
        norms = np.sqrt(np.sum(p_sub ** 2, axis=1))
        for a_i in range(len(ranked_taxa)):
            pa = p_sub[a_i]
            na = norms[a_i]
            for b_i in range(a_i + 1, len(ranked_taxa)):
                pb = p_sub[b_i]
                nb = norms[b_i]
                pianka = float(np.dot(pa, pb) / (na * nb)) if (na * nb) > 0.0 else 0.0
                pianka = float(np.clip(pianka, 0.0, 1.0))
                schoener = float(1.0 - 0.5 * np.sum(np.abs(pa - pb)))
                schoener = float(np.clip(schoener, 0.0, 1.0))
                pianka_vals.append(pianka)
                schoener_vals.append(schoener)
                overlap_pairs.append(
                    {
                        "taxon_a": taxa_names[ranked_taxa[a_i]],
                        "taxon_b": taxa_names[ranked_taxa[b_i]],
                        "pianka_O": round(pianka, 6),
                        "schoener_D": round(schoener, 6),
                    }
                )
        overlap_pairs.sort(key=lambda r: (-r["pianka_O"], -r["schoener_D"], r["taxon_a"], r["taxon_b"]))

    # 4. Optional Functional Redundancy Index (taxonomic vs functional Bray-Curtis)
    fri_section: dict[str, Any] | None = None
    fri_pairs_df: pd.DataFrame | None = None
    if functional_table_path is not None:
        try:
            func_df, func_meta = _load_counts_or_qza(functional_table_path, samples_as_rows=samples_as_rows)
        except BioExportRefused as exc:
            raise NicheAuditRefused(f"tabela funcional inválida: {exc}") from None

        common_f = [s for s in active_samples if s in func_df.columns]
        if len(common_f) < 3:
            raise NicheAuditRefused(
                f"amostras compartilhadas entre tabela taxonômica e funcional insuficientes: {len(common_f)} (mínimo 3)"
            )
        func_sub = func_df[common_f].astype(float).to_numpy(dtype=float)
        f_sums = func_sub.sum(axis=0)
        f_nonzero = [i for i, s in enumerate(f_sums) if s > 0.0]
        if len(f_nonzero) < 3:
            raise NicheAuditRefused("menos de 3 amostras compartilhadas com soma funcional > 0")

        fri_samples = [common_f[i] for i in f_nonzero]
        tax_pos = [active_samples.index(s) for s in fri_samples]
        tax_rel_f = rel_mat[:, tax_pos]
        func_mat_f = func_sub[:, f_nonzero]
        func_rel_f = func_mat_f / func_mat_f.sum(axis=0, keepdims=True)

        d_tax = spatial.distance.squareform(
            np.nan_to_num(spatial.distance.pdist(tax_rel_f.T, metric="braycurtis"), nan=0.0)
        )
        d_func = spatial.distance.squareform(
            np.nan_to_num(spatial.distance.pdist(func_rel_f.T, metric="braycurtis"), nan=0.0)
        )
        np.fill_diagonal(d_tax, 0.0)
        np.fill_diagonal(d_func, 0.0)

        iu_f = np.triu_indices(len(fri_samples), k=1)
        dt_vec = d_tax[iu_f]
        df_vec = d_func[iu_f]
        gap_vec = dt_vec - df_vec
        pos_dt = dt_vec > 1e-12
        ratio_vec = (1.0 - df_vec[pos_dt] / dt_vec[pos_dt]) if np.any(pos_dt) else np.array([], dtype=float)

        mantel_res = _mantel_spearman(d_tax, d_func, permutations=permutations, rng=rng)
        fri_rows = []
        for idx_p, (j, k) in enumerate(zip(iu_f[0].tolist(), iu_f[1].tolist())):
            dt_v = float(dt_vec[idx_p])
            df_v = float(df_vec[idx_p])
            fri_rows.append(
                {
                    "sample_a": fri_samples[j],
                    "sample_b": fri_samples[k],
                    "taxonomic_bc": round(dt_v, 6),
                    "functional_bc": round(df_v, 6),
                    "redundancy_gap": round(dt_v - df_v, 6),
                    "redundancy_ratio": round(1.0 - df_v / dt_v, 6) if dt_v > 1e-12 else None,
                }
            )
        fri_pairs_df = pd.DataFrame(fri_rows)
        fri_section = {
            "functional_table": func_meta,
            "samples_aligned": len(fri_samples),
            "samples_not_in_functional_table": [s for s in active_samples if s not in func_df.columns],
            "samples_with_zero_functional_total": [s for i, s in enumerate(common_f) if i not in set(f_nonzero)],
            "functional_features": int(func_mat_f.shape[0]),
            "pairs_count": int(iu_f[0].size),
            "taxonomic_bc_summary": _quantiles(dt_vec),
            "functional_bc_summary": _quantiles(df_vec),
            "redundancy_gap_summary": _quantiles(gap_vec),
            "redundancy_ratio_summary": _quantiles(ratio_vec),
            "mantel_tax_vs_func": mantel_res,
        }

    # Write TSV artifacts atomically
    ws.metrics_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Any] = {}

    breadth_path = ws.metrics_dir / f"{prefix}_levins_breadth.tsv"
    artifacts["levins_breadth_tsv"] = {
        "path": str(breadth_path),
        "sha256": write_text_atomic(breadth_path, pd.DataFrame(niche_rows).to_csv(sep="\t", index=False)),
    }

    overlap_path = ws.metrics_dir / f"{prefix}_niche_overlap.tsv"
    artifacts["niche_overlap_tsv"] = {
        "path": str(overlap_path),
        "sha256": write_text_atomic(overlap_path, pd.DataFrame(overlap_pairs).to_csv(sep="\t", index=False)),
    }

    for key in ("beta_sor", "beta_sim", "beta_sne", "beta_bc", "beta_bc_bal", "beta_bc_gra"):
        df_m = pd.DataFrame(np.round(baselga_mats[key], 6), index=active_samples, columns=active_samples)
        df_m.index.name = "sample_id"
        p_m = ws.metrics_dir / f"{prefix}_{key}.tsv"
        artifacts[f"{key}_tsv"] = {
            "path": str(p_m),
            "sha256": write_text_atomic(p_m, df_m.to_csv(sep="\t")),
        }

    if fri_pairs_df is not None:
        fri_path = ws.metrics_dir / f"{prefix}_functional_redundancy.tsv"
        artifacts["functional_redundancy_tsv"] = {
            "path": str(fri_path),
            "sha256": write_text_atomic(fri_path, fri_pairs_df.to_csv(sep="\t", index=False)),
        }

    json_path = ws.metrics_dir / f"{prefix}.json"
    payload: dict[str, Any] = {
        "generated_at": utc_iso(),
        "prefix": prefix,
        "seed": int(seed),
        "permutations": int(permutations),
        "multisite_n": int(multisite_n),
        "multisite_draws": int(multisite_draws),
        "max_overlap_taxa": int(max_overlap_taxa),
        "table": table_meta,
        "metadata": meta_info,
        "group_col": group_col,
        "samples_active_nonzero": len(active_samples),
        "zero_total_samples": zero_samples,
        "taxa_total": int(n_taxa),
        "taxa_nonzero": int(nonzero_taxa_idx.size),
        "baselga": baselga_summary,
        "baselga_by_group": baselga_by_group,
        "levins_breadth": {
            "B_summary": _quantiles(b_vals),
            "BA_summary": _quantiles(ba_vals),
            "top_broadest_taxa": niche_rows[:20],
            "top_narrowest_taxa": list(reversed(niche_rows[-20:])) if niche_rows else [],
        },
        "niche_overlap": {
            "taxa_evaluated": len(ranked_taxa),
            "pairs_evaluated": len(overlap_pairs),
            "pianka_O_summary": _quantiles(pianka_vals),
            "schoener_D_summary": _quantiles(schoener_vals),
            "top_pairs": overlap_pairs[:top_pairs],
        },
        "functional_redundancy": fri_section,
        "artifacts": artifacts,
    }
    json_sha = write_json_atomic(json_path, payload)
    payload["artifacts"]["json"] = {"path": str(json_path), "sha256": json_sha}

    ws.ledger.append(
        "niche_audit_recorded",
        {
            "prefix": prefix,
            "seed": int(seed),
            "samples_active_nonzero": len(active_samples),
            "taxa_nonzero": int(nonzero_taxa_idx.size),
            "beta_sor_median": baselga_summary["sorensen"]["total"]["median"],
            "beta_sim_median": baselga_summary["sorensen"]["turnover_or_balanced"]["median"],
            "beta_sne_median": baselga_summary["sorensen"]["nestedness_or_gradient"]["median"],
            "levins_BA_median": payload["levins_breadth"]["BA_summary"]["median"],
            "pianka_O_median": payload["niche_overlap"]["pianka_O_summary"]["median"],
            "has_functional_redundancy": fri_section is not None,
            "json_path": str(json_path),
            "json_sha256": json_sha,
        },
    )
    return payload
