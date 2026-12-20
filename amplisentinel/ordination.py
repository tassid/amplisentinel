"""Constrained ordination (`db-rda`) and matrix concordance (`mantel` + Procrustes `protest`).

- `amplisentinel db-rda`: Distance-based Redundancy Analysis (Legendre & Anderson 1999)
  with optional conditioning covariates (partial db-RDA), Ezekiel adjusted R2,
  canonical axis eigenvalues, site/biplot scores, and global + marginal per-term
  permutation pseudo-F tests (optionally stratified within `--strata`).
- `amplisentinel mantel`: Mantel and Partial Mantel correlation tests (Pearson or
  Spearman) on aligned distance matrices, plus PCoA Procrustes `protest` (M2 and
  Procrustes correlation r) with deterministic permutation p-values.

Data only: reports inertia, R2, adjusted R2, pseudo-F, Mantel r, Procrustes M2,
permutation p-values, seed, and file SHA-256 hashes. Never recommends variables or cutoffs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import spatial, stats

from .between import _is_missing_series
from .common import sha256_file, utc_iso, write_json_atomic, write_text_atomic
from .diversity import _pcoa_from_distance
from .workspace import Workspace

MANTEL_METHODS = ("pearson", "spearman")


class OrdinationRefused(Exception):
    """Ordination or matrix concordance calculation could not start."""


def _load_distance_tsv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise OrdinationRefused(f"matriz de distância não encontrada: {path}")
    df = pd.read_csv(path, sep="\t", index_col=0)
    if df.empty or df.shape[0] != df.shape[1]:
        raise OrdinationRefused(f"matriz de distância precisa ser quadrada e não vazia: {path}")
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    if df.index.duplicated().any():
        raise OrdinationRefused(f"matriz de distância contém rótulos repetidos: {path}")
    if set(df.index) != set(df.columns):
        raise OrdinationRefused(f"linhas e colunas da matriz de distância diferem: {path}")
    df = df.loc[df.index, df.index].astype(float)
    mat = df.to_numpy(dtype=float)
    if not np.all(np.isfinite(mat)):
        raise OrdinationRefused(f"matriz de distância contém NaN ou infinito: {path}")
    if np.min(mat) < -1e-9:
        raise OrdinationRefused(f"matriz de distância contém valores negativos: {path}")
    tol = 1e-6 * max(1.0, float(np.max(np.abs(mat))))
    asym = float(np.max(np.abs(mat - mat.T)))
    if asym > tol:
        raise OrdinationRefused(f"matriz de distância não é simétrica (max |d_ij - d_ji| = {asym:.6g}): {path}")
    diag = float(np.max(np.abs(np.diag(mat))))
    if diag > tol:
        raise OrdinationRefused(f"diagonal da matriz de distância não é zero (max |d_ii| = {diag:.6g}): {path}")
    mat = 0.5 * (mat + mat.T)
    np.fill_diagonal(mat, 0.0)
    return pd.DataFrame(mat, index=df.index, columns=df.index)


def _design_matrix(meta: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, list[str], dict[str, list[int]]]:
    """Encode numeric and categorical metadata columns into a centered design matrix."""
    blocks: list[np.ndarray] = []
    names: list[str] = []
    term_slices: dict[str, list[int]] = {}
    cursor = 0
    for col in cols:
        series = meta[col]
        num = pd.to_numeric(series, errors="coerce")
        if num.notna().all() and num.nunique() > 1:
            arr = num.to_numpy(dtype=float).reshape(-1, 1)
            arr = arr - np.mean(arr, axis=0, keepdims=True)
            sd = float(np.std(arr, ddof=1))
            if sd > 1e-12:
                arr = arr / sd
            blocks.append(arr)
            names.append(col)
            term_slices[col] = [cursor]
            cursor += 1
        else:
            cats = sorted(series.astype(str).unique().tolist())
            if len(cats) < 2:
                raise OrdinationRefused(f"variável '{col}' é constante nas amostras válidas")
            dummies = pd.get_dummies(series.astype(str), drop_first=True, dtype=float)
            arr = dummies.to_numpy(dtype=float)
            arr = arr - np.mean(arr, axis=0, keepdims=True)
            blocks.append(arr)
            col_names = [f"{col}[{c}]" for c in dummies.columns]
            names.extend(col_names)
            term_slices[col] = list(range(cursor, cursor + arr.shape[1]))
            cursor += arr.shape[1]
    X = np.hstack(blocks) if blocks else np.zeros((len(meta), 0), dtype=float)
    return X, names, term_slices


def _proj_matrix(M: np.ndarray) -> np.ndarray:
    if M.shape[1] == 0:
        return np.zeros((M.shape[0], M.shape[0]), dtype=float)
    Q, _ = np.linalg.qr(M, mode="reduced")
    # Drop rank-deficient columns via SVD threshold for stability
    u, s, _ = np.linalg.svd(M, full_matrices=False)
    rank = int(np.sum(s > 1e-10 * (s[0] if len(s) else 1.0)))
    if rank == 0:
        return np.zeros((M.shape[0], M.shape[0]), dtype=float)
    U_r = u[:, :rank]
    return U_r @ U_r.T


def _permute_indices(
    n: int, strata: np.ndarray | None, rng: np.random.Generator
) -> np.ndarray:
    if strata is None:
        return rng.permutation(n)
    perm = np.arange(n, dtype=int)
    for level in dict.fromkeys(strata.tolist()):
        idx = np.where(strata == level)[0]
        perm[idx] = rng.permutation(idx)
    return perm


def _gower_centered(D: np.ndarray) -> np.ndarray:
    n = D.shape[0]
    A = -0.5 * (D ** 2)
    row_m = A.mean(axis=1, keepdims=True)
    col_m = A.mean(axis=0, keepdims=True)
    return A - row_m - col_m + float(A.mean())


def run_db_rda(
    ws: Workspace,
    *,
    dist_path: Path,
    metadata_path: Path,
    constraints: list[str],
    condition: list[str] | None = None,
    strata_col: str | None = None,
    permutations: int = 999,
    seed: int = 42,
    sqrt_dist: bool = False,
) -> dict[str, Any]:
    """Run (partial) db-RDA with global and marginal per-term permutation tests."""
    if not constraints:
        raise OrdinationRefused("informe pelo menos uma variável em --constraints")
    if not metadata_path.is_file():
        raise OrdinationRefused(f"arquivo de metadados não encontrado: {metadata_path}")
    if permutations < 19:
        raise OrdinationRefused("permutations precisa ser >= 19")

    dist_df = _load_distance_tsv(dist_path)
    meta_df = pd.read_csv(metadata_path, sep="\t")
    if meta_df.empty:
        raise OrdinationRefused("metadados vazios")
    id_col = next(
        (c for c in ("sample", "ID", "sample_id", "sample-id") if c in meta_df.columns),
        meta_df.columns[0],
    )
    meta_df[id_col] = meta_df[id_col].astype(str)
    meta_df = meta_df.set_index(id_col)

    cons_cols = list(dict.fromkeys(constraints))
    cond_cols = [c for c in dict.fromkeys(condition or []) if c not in cons_cols]
    req_cols = list(dict.fromkeys([*cons_cols, *cond_cols] + ([strata_col] if strata_col else [])))
    for col in req_cols:
        if col not in meta_df.columns:
            raise OrdinationRefused(f"coluna '{col}' ausente em {metadata_path}")

    common = [s for s in dist_df.index if s in meta_df.index]
    if len(common) < 5:
        raise OrdinationRefused("menos de 5 amostras em comum entre matriz de distância e metadados")

    aligned_meta = meta_df.loc[common, req_cols].copy()
    bad_mask = np.zeros(len(common), dtype=bool)
    for col in req_cols:
        bad_mask |= _is_missing_series(aligned_meta[col])
    dropped = [s for s, b in zip(common, bad_mask) if b]
    kept = [s for s, b in zip(common, bad_mask) if not b]
    if len(kept) < 5:
        raise OrdinationRefused("menos de 5 amostras válidas após remover valores ausentes")

    aligned_meta = aligned_meta.loc[kept]
    D = dist_df.loc[kept, kept].to_numpy(dtype=float)
    if sqrt_dist:
        D = np.sqrt(np.maximum(D, 0.0))

    X_raw, x_names, term_slices = _design_matrix(aligned_meta, cons_cols)
    Z_raw, z_names, _ = _design_matrix(aligned_meta, cond_cols) if cond_cols else (np.zeros((len(kept), 0)), [], {})

    n = len(kept)
    G = _gower_centered(D)
    inertia_total = float(np.trace(G))
    if inertia_total <= 1e-12:
        raise OrdinationRefused("inércia total da matriz de distância é zero")

    # Orthogonal complement of conditioning variables Z
    if Z_raw.shape[1] > 0:
        Pz = _proj_matrix(Z_raw)
        df_z = int(np.linalg.matrix_rank(Z_raw))
        inertia_cond = float(np.trace(Pz @ G))
        Mz = np.eye(n) - Pz
    else:
        Pz = np.zeros((n, n), dtype=float)
        df_z = 0
        inertia_cond = 0.0
        Mz = np.eye(n)

    # Residualized constraints and Gram matrix
    X_adj = Mz @ X_raw
    df_x = int(np.linalg.matrix_rank(X_adj))
    if df_x == 0:
        raise OrdinationRefused("variáveis de restrição colineares com as condicionantes (posto 0)")
    df_resid = n - 1 - df_z - df_x
    if df_resid < 1:
        raise OrdinationRefused(
            f"graus de liberdade residuais insuficientes (n={n}, df_cond={df_z}, df_constr={df_x})"
        )

    G_res = Mz @ G @ Mz
    Px = _proj_matrix(X_adj)
    inertia_constr = float(np.trace(Px @ G_res))
    inertia_unconstr = float(np.trace(G_res) - inertia_constr)
    denom_inert = inertia_total - inertia_cond
    r2 = inertia_constr / denom_inert if denom_inert > 1e-12 else 0.0
    r2_adj = 1.0 - (1.0 - r2) * ((n - 1 - df_z) / df_resid)
    f_obs = (
        (inertia_constr / df_x) / (inertia_unconstr / df_resid)
        if inertia_unconstr > 1e-12
        else float("inf")
    )

    # Canonical eigenvalues and site scores (Legendre & Anderson 1999)
    G_hat = 0.5 * (Px @ G_res @ Px + (Px @ G_res @ Px).T)
    eigvals, eigvecs = np.linalg.eigh(G_hat)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    pos_mask = eigvals > 1e-10
    pos_vals = eigvals[pos_mask]
    pos_vecs = eigvecs[:, pos_mask]
    n_axes = min(len(pos_vals), df_x, 5)
    site_scores = pos_vecs[:, :n_axes] * np.sqrt(pos_vals[:n_axes])[None, :]

    # Biplot correlations between constraint columns and canonical axes
    biplot_rows: list[dict[str, Any]] = []
    for j, cname in enumerate(x_names):
        col_vec = X_adj[:, j]
        row_b: dict[str, Any] = {"variable": cname}
        for ax in range(n_axes):
            ax_vec = site_scores[:, ax]
            if np.std(col_vec) > 1e-12 and np.std(ax_vec) > 1e-12:
                corr = float(np.corrcoef(col_vec, ax_vec)[0, 1])
            else:
                corr = 0.0
            row_b[f"CAP{ax + 1}"] = round(corr, 6)
        biplot_rows.append(row_b)

    # Permutation tests (global + marginal per term)
    rng = np.random.default_rng(seed)
    strata_arr = aligned_meta[strata_col].astype(str).to_numpy() if strata_col else None
    perm_list = [_permute_indices(n, strata_arr, rng) for _ in range(permutations)]

    ge_global = 0
    for pidx in perm_list:
        G_p = G_res[np.ix_(pidx, pidx)]
        ss_c = float(np.trace(Px @ G_p))
        ss_r = float(np.trace(G_p) - ss_c)
        f_p = (ss_c / df_x) / (ss_r / df_resid) if ss_r > 1e-12 else float("inf")
        if f_p >= f_obs - 1e-12:
            ge_global += 1
    p_global = float((1 + ge_global) / (1 + permutations))

    # Marginal (Type III) test for each constraint term
    term_results: list[dict[str, Any]] = []
    for term in cons_cols:
        other_cols = [idx for t, idxs in term_slices.items() if t != term for idx in idxs]
        if other_cols:
            P_other = _proj_matrix(X_adj[:, other_cols])
            df_other = int(np.linalg.matrix_rank(X_adj[:, other_cols]))
        else:
            P_other = np.zeros((n, n), dtype=float)
            df_other = 0
        df_term = df_x - df_other
        if df_term < 1:
            term_results.append(
                {
                    "term": term,
                    "df": 0,
                    "inertia": 0.0,
                    "R2_marginal": 0.0,
                    "F_statistic": None,
                    "p_value": 1.0,
                }
            )
            continue
        P_diff = Px - P_other
        ss_term = float(np.trace(P_diff @ G_res))
        f_term = (ss_term / df_term) / (inertia_unconstr / df_resid) if inertia_unconstr > 1e-12 else float("inf")
        ge_t = 0
        for pidx in perm_list:
            G_p = G_res[np.ix_(pidx, pidx)]
            ss_tp = float(np.trace(P_diff @ G_p))
            ss_rp = float(np.trace(G_p) - float(np.trace(Px @ G_p)))
            f_tp = (ss_tp / df_term) / (ss_rp / df_resid) if ss_rp > 1e-12 else float("inf")
            if f_tp >= f_term - 1e-12:
                ge_t += 1
        p_term = float((1 + ge_t) / (1 + permutations))
        term_results.append(
            {
                "term": term,
                "df": df_term,
                "inertia": round(ss_term, 6),
                "R2_marginal": round(ss_term / denom_inert if denom_inert > 1e-12 else 0.0, 6),
                "F_statistic": round(f_term, 6) if np.isfinite(f_term) else None,
                "p_value": round(p_term, 6),
            }
        )

    sites_df = pd.DataFrame(
        site_scores,
        index=pd.Index(kept, name="sample_id"),
        columns=[f"CAP{i + 1}" for i in range(n_axes)],
    )
    sites_path = ws.metrics_dir / "db_rda_sites.tsv"
    sites_sha = write_text_atomic(sites_path, sites_df.to_csv(sep="\t", index_label="sample_id"))

    biplot_df = pd.DataFrame(biplot_rows)
    biplot_path = ws.metrics_dir / "db_rda_biplot.tsv"
    biplot_sha = write_text_atomic(biplot_path, biplot_df.to_csv(sep="\t", index=False))

    axes_summary = [
        {
            "axis": f"CAP{i + 1}",
            "eigenvalue": round(float(pos_vals[i]), 6),
            "proportion_of_constrained": round(
                float(pos_vals[i] / inertia_constr) if inertia_constr > 1e-12 else 0.0, 6
            ),
            "proportion_of_total": round(float(pos_vals[i] / inertia_total), 6),
        }
        for i in range(n_axes)
    ]

    sources = {
        "distance_matrix": {"path": str(dist_path), "sha256": sha256_file(dist_path)},
        "metadata": {"path": str(metadata_path), "sha256": sha256_file(metadata_path)},
    }
    out_path = ws.metrics_dir / "db_rda.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "constraints": cons_cols,
        "condition": cond_cols,
        "strata_col": strata_col,
        "sqrt_dist": bool(sqrt_dist),
        "samples_used": n,
        "dropped_missing_samples": dropped,
        "permutations": int(permutations),
        "seed": int(seed),
        "df_conditioned": df_z,
        "df_constrained": df_x,
        "df_residual": df_resid,
        "inertia_total": round(inertia_total, 6),
        "inertia_conditioned": round(inertia_cond, 6),
        "inertia_constrained": round(inertia_constr, 6),
        "inertia_unconstrained": round(inertia_unconstr, 6),
        "R2": round(float(r2), 6),
        "R2_adjusted": round(float(r2_adj), 6),
        "F_statistic": round(float(f_obs), 6) if np.isfinite(f_obs) else None,
        "p_value": round(p_global, 6),
        "axes": axes_summary,
        "term_tests": term_results,
        "sources": sources,
        "sites_table": {"path": str(sites_path), "sha256": sites_sha},
        "biplot_table": {"path": str(biplot_path), "sha256": biplot_sha},
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "db_rda_recorded",
        {
            "run": "db_rda",
            "constraints": cons_cols,
            "condition": cond_cols,
            "strata_col": strata_col,
            "samples_used": n,
            "R2": payload["R2"],
            "R2_adjusted": payload["R2_adjusted"],
            "F_statistic": payload["F_statistic"],
            "p_value": payload["p_value"],
            "permutations": int(permutations),
            "seed": int(seed),
            "sources": sources,
            "sites_table": payload["sites_table"],
            "biplot_table": payload["biplot_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}


def _corr_pair(x: np.ndarray, y: np.ndarray, method: str) -> float:
    if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0
    if method == "spearman":
        r = stats.spearmanr(x, y).statistic
        return float(r) if np.isfinite(r) else 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray, method: str) -> float:
    r_xy = _corr_pair(x, y, method)
    r_xz = _corr_pair(x, z, method)
    r_yz = _corr_pair(y, z, method)
    denom = np.sqrt(max(0.0, (1.0 - r_xz ** 2) * (1.0 - r_yz ** 2)))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip((r_xy - r_xz * r_yz) / denom, -1.0, 1.0))


def run_mantel(
    ws: Workspace,
    *,
    dist_a_path: Path,
    dist_b_path: Path,
    control_dist_path: Path | None = None,
    method: str = "spearman",
    permutations: int = 999,
    seed: int = 42,
    procrustes_axes: int = 3,
) -> dict[str, Any]:
    """Run Mantel / Partial Mantel correlation and PCoA Procrustes (`protest`) tests."""
    if method not in MANTEL_METHODS:
        raise OrdinationRefused(f"método inválido: {method}; aceitos: {', '.join(MANTEL_METHODS)}")
    if permutations < 19:
        raise OrdinationRefused("permutations precisa ser >= 19")
    if procrustes_axes < 2:
        raise OrdinationRefused("procrustes_axes precisa ser >= 2")

    da = _load_distance_tsv(dist_a_path)
    db = _load_distance_tsv(dist_b_path)
    common = [s for s in da.index if s in db.index]

    sources: dict[str, dict[str, str]] = {
        "dist_a": {"path": str(dist_a_path), "sha256": sha256_file(dist_a_path)},
        "dist_b": {"path": str(dist_b_path), "sha256": sha256_file(dist_b_path)},
    }

    dc_df: pd.DataFrame | None = None
    if control_dist_path is not None:
        dc_df = _load_distance_tsv(control_dist_path)
        common = [s for s in common if s in dc_df.index]
        sources["control_dist"] = {
            "path": str(control_dist_path),
            "sha256": sha256_file(control_dist_path),
        }

    if len(common) < 4:
        raise OrdinationRefused("menos de 4 amostras em comum entre as matrizes de distância")

    A = da.loc[common, common].to_numpy(dtype=float)
    B = db.loc[common, common].to_numpy(dtype=float)
    C = dc_df.loc[common, common].to_numpy(dtype=float) if dc_df is not None else None

    tri = np.triu_indices(len(common), k=1)
    vA = A[tri]
    vB = B[tri]
    vC = C[tri] if C is not None else None

    r_obs = _corr_pair(vA, vB, method) if vC is None else _partial_corr(vA, vB, vC, method)

    rng = np.random.default_rng(seed)
    perm_list = [rng.permutation(len(common)) for _ in range(permutations)]

    ge_two_sided = 0
    ge_greater = 0
    for pidx in perm_list:
        vB_p = B[np.ix_(pidx, pidx)][tri]
        r_p = _corr_pair(vA, vB_p, method) if vC is None else _partial_corr(vA, vB_p, vC, method)
        if abs(r_p) >= abs(r_obs) - 1e-12:
            ge_two_sided += 1
        if r_p >= r_obs - 1e-12:
            ge_greater += 1

    p_two_sided = float((1 + ge_two_sided) / (1 + permutations))
    p_greater = float((1 + ge_greater) / (1 + permutations))

    # Procrustes protest on PCoA embeddings
    pcoa_a, _, _ = _pcoa_from_distance(A, max_axes=procrustes_axes)
    pcoa_b, _, _ = _pcoa_from_distance(B, max_axes=procrustes_axes)
    k_axes = min(pcoa_a.shape[1], pcoa_b.shape[1])
    Xa = pcoa_a[:, :k_axes]
    Xb = pcoa_b[:, :k_axes]

    if k_axes >= 2 and np.linalg.norm(Xa) > 1e-12 and np.linalg.norm(Xb) > 1e-12:
        _, _, m2_obs = spatial.procrustes(Xa, Xb)
        m2_obs = float(np.clip(m2_obs, 0.0, 1.0))
        proc_r = float(np.sqrt(max(0.0, 1.0 - m2_obs)))
        le_m2 = 0
        for pidx in perm_list:
            _, _, m2_p = spatial.procrustes(Xa, Xb[pidx])
            if float(m2_p) <= m2_obs + 1e-12:
                le_m2 += 1
        proc_p = float((1 + le_m2) / (1 + permutations))
        procrustes_info = {
            "axes_used": int(k_axes),
            "M2": round(m2_obs, 6),
            "procrustes_r": round(proc_r, 6),
            "p_value": round(proc_p, 6),
        }
    else:
        procrustes_info = {
            "axes_used": int(k_axes),
            "M2": None,
            "procrustes_r": None,
            "p_value": None,
        }

    out_path = ws.metrics_dir / "mantel.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "test_type": "partial_mantel" if C is not None else "mantel",
        "method": method,
        "common_samples": len(common),
        "pairs_count": int(len(vA)),
        "permutations": int(permutations),
        "seed": int(seed),
        "mantel_r": round(float(r_obs), 6),
        "p_value_two_sided": round(p_two_sided, 6),
        "p_value_greater": round(p_greater, 6),
        "procrustes": procrustes_info,
        "sources": sources,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "mantel_recorded",
        {
            "run": "mantel",
            "test_type": payload["test_type"],
            "method": method,
            "common_samples": len(common),
            "mantel_r": payload["mantel_r"],
            "p_value_two_sided": payload["p_value_two_sided"],
            "procrustes_m2": procrustes_info["M2"],
            "procrustes_p_value": procrustes_info["p_value"],
            "permutations": int(permutations),
            "seed": int(seed),
            "sources": sources,
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}
