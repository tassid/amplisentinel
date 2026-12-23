"""Partial db-RDA variance partitioning (`amplisentinel varpart`, Peres-Neto et al. 2006).

Partitions total community distance inertia (Gower-centered distance matrix)
across 2 or 3 declared explanatory variable blocks using Ezekiel adjusted R2
(`vegan::varpart` formulation):
- 2 blocks (`X1`, `X2`): unique `[a]`, shared `[b]`, unique `[c]`, residual `[d]`.
- 3 blocks (`X1`, `X2`, `X3`): unique `[a]`, `[b]`, `[c]`, pairwise shared `[d]`,
  `[e]`, `[f]`, triple shared `[g]`, residual `[h]`.
- Deterministic permutation pseudo-F tests (`--permutations`, `--seed`, optional
  `--strata-col`) for the full model and every testable unique fraction
  (`X_k | X_-k`).

Outputs atomic TSV of all fractions, atomic JSON summary, and hash-chained
ledger event `varpart_recorded`. Numbers only, no opinions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .between import _is_missing_series
from .common import (
    load_distance_matrix,
    read_metadata,
    refuse_duplicate_ids,
    round_p,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .ordination import (
    OrdinationRefused,
    _design_matrix,
    _gower_centered,
    _permute_indices,
)
from .workspace import Workspace


class VarpartRefused(Exception):
    """Variance partitioning calculation could not start."""


def _orthonormal_basis(M: np.ndarray) -> np.ndarray:
    """Return orthonormal column basis U (n x r) of M via SVD rank thresholding."""
    if M.shape[1] == 0:
        return np.zeros((M.shape[0], 0), dtype=float)
    u, s, _ = np.linalg.svd(M, full_matrices=False)
    if s.size == 0 or s[0] <= 1e-12:
        return np.zeros((M.shape[0], 0), dtype=float)
    rank = int(np.sum(s > 1e-10 * s[0]))
    if rank == 0:
        return np.zeros((M.shape[0], 0), dtype=float)
    return u[:, :rank]


def _model_r2_adj(G: np.ndarray, X: np.ndarray, total_inertia: float) -> dict[str, Any]:
    """Compute raw R2, Ezekiel adjusted R2, inertia, and rank for design matrix X."""
    n = G.shape[0]
    U = _orthonormal_basis(X)
    df = int(U.shape[1])
    if df == 0:
        return {"df": 0, "inertia": 0.0, "r2": 0.0, "r2_adj": 0.0}
    if n - 1 - df < 1:
        raise VarpartRefused(
            f"graus de liberdade residuais insuficientes para bloco (n={n}, df={df})"
        )
    inertia = float(np.sum(U * (G @ U)))
    r2 = inertia / total_inertia if total_inertia > 1e-12 else 0.0
    r2_adj = 1.0 - (1.0 - r2) * (float(n - 1) / float(n - 1 - df))
    return {"df": df, "inertia": inertia, "r2": r2, "r2_adj": r2_adj}


def _partial_perm_test(
    G: np.ndarray,
    X_target: np.ndarray,
    X_cond: np.ndarray | None,
    perm_list: list[np.ndarray],
) -> dict[str, Any]:
    """Permutation pseudo-F test for X_target | X_cond on Gower matrix G."""
    n = G.shape[0]
    if X_cond is not None and X_cond.shape[1] > 0:
        Uz = _orthonormal_basis(X_cond)
        df_z = int(Uz.shape[1])
        # Residualize X_target and G onto orthogonal complement of Z: Mz = I - Uz Uz^T
        X_adj = X_target - Uz @ (Uz.T @ X_target)
        GUz = G @ Uz
        G_res = G - Uz @ GUz.T - GUz @ Uz.T + Uz @ ((Uz.T @ GUz) @ Uz.T)
    else:
        Uz = np.zeros((n, 0), dtype=float)
        df_z = 0
        X_adj = X_target
        G_res = G

    Ux = _orthonormal_basis(X_adj)
    df_x = int(Ux.shape[1])
    df_resid = n - 1 - df_z - df_x
    if df_x < 1:
        return {
            "testable": False,
            "df": 0,
            "df_resid": int(max(df_resid, 0)),
            "inertia": 0.0,
            "f_statistic": None,
            "p_value": 1.0,
        }
    if df_resid < 1:
        raise VarpartRefused(
            f"graus de liberdade residuais insuficientes no teste parcial (n={n}, df_cond={df_z}, df_target={df_x})"
        )

    tr_gres = float(np.trace(G_res))
    ss_obs = float(np.sum(Ux * (G_res @ Ux)))
    ss_res_obs = tr_gres - ss_obs
    f_obs = (ss_obs / float(df_x)) / (ss_res_obs / float(df_resid)) if ss_res_obs > 1e-12 else float("inf")

    ge_count = 0
    W = np.empty_like(Ux)
    Wz = np.empty_like(Uz)
    for pidx in perm_list:
        # tr(Ux^T G_res[pidx, pidx] Ux) == tr(W^T G_res W) where W[pidx] = Ux
        W[pidx] = Ux
        ss_p = float(np.sum(W * (G_res @ W)))
        # Freedman-Lane: shuffled residuals carry a share of Z again, and Z is fitted again. With that share
        # left in the residual sum, p came out too small.
        Wz[pidx] = Uz
        ss_rp = tr_gres - float(np.sum(Wz * (G_res @ Wz))) - ss_p
        f_p = (ss_p / float(df_x)) / (ss_rp / float(df_resid)) if ss_rp > 1e-12 else float("inf")
        if f_p >= f_obs - 1e-12:
            ge_count += 1

    p_val = float((1 + ge_count) / (1 + len(perm_list)))
    return {
        "testable": True,
        "df": df_x,
        "df_resid": df_resid,
        "inertia": round(ss_obs, 6),
        "f_statistic": round(float(f_obs), 6) if np.isfinite(f_obs) else None,
        "p_value": round_p(p_val, 6),
    }


def parse_block_specs(specs: list[str]) -> dict[str, list[str]]:
    """Parse ``--block name=col1,col2`` CLI specs into an ordered mapping."""
    if not specs or len(specs) not in (2, 3):
        raise VarpartRefused("varpart exige 2 ou 3 blocos (--block nome=col1,col2)")
    blocks: dict[str, list[str]] = {}
    for raw in specs:
        if "=" not in raw:
            raise VarpartRefused(
                f"especificação de bloco inválida (formato aceito nome=col1,col2): {raw!r}"
            )
        bname, cols_str = raw.split("=", 1)
        bname = bname.strip()
        cols = list(dict.fromkeys(c.strip() for c in cols_str.split(",") if c.strip()))
        if not bname:
            raise VarpartRefused(f"nome de bloco vazio em: {raw!r}")
        if bname in blocks:
            raise VarpartRefused(f"nome de bloco duplicado: {bname!r}")
        if not cols:
            raise VarpartRefused(f"bloco '{bname}' não contém nenhuma variável")
        blocks[bname] = cols
    return blocks


def run_varpart(
    ws: Workspace,
    *,
    dist_path: Path,
    metadata_path: Path,
    blocks: dict[str, list[str]],
    strata_col: str | None = None,
    permutations: int = 999,
    seed: int = 42,
    sqrt_dist: bool = False,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Run 2- or 3-block partial db-RDA variance partitioning, save TSV/JSON, log to ledger."""
    prefix = safe_prefix(prefix, VarpartRefused)
    if len(blocks) not in (2, 3):
        raise VarpartRefused(f"varpart aceita 2 ou 3 blocos (recebidos: {len(blocks)})")
    if not isinstance(permutations, int) or isinstance(permutations, bool) or permutations < 19:
        raise VarpartRefused("permutations precisa ser inteiro >= 19")
    if not metadata_path.is_file():
        raise VarpartRefused(f"arquivo de metadados não encontrado: {metadata_path}")

    block_names = list(blocks.keys())
    clean_blocks: dict[str, list[str]] = {}
    all_var_cols: list[str] = []
    for bname in block_names:
        cols = list(dict.fromkeys(c.strip() for c in blocks[bname] if str(c).strip()))
        if not cols:
            raise VarpartRefused(f"bloco '{bname}' não contém variáveis")
        clean_blocks[bname] = cols
        for c in cols:
            if c not in all_var_cols:
                all_var_cols.append(c)

    dist_df = load_distance_matrix(dist_path, VarpartRefused)
    meta_df = read_metadata(metadata_path, VarpartRefused)
    if meta_df.empty:
        raise VarpartRefused("metadados vazios")
    id_col = next(
        (c for c in ("sample", "ID", "sample_id", "sample-id") if c in meta_df.columns),
        meta_df.columns[0],
    )
    meta_df[id_col] = meta_df[id_col].astype(str)
    refuse_duplicate_ids(meta_df[id_col], VarpartRefused)
    meta_df = meta_df.set_index(id_col)

    req_cols = list(dict.fromkeys([*all_var_cols, *([strata_col] if strata_col else [])]))
    for col in req_cols:
        if col not in meta_df.columns:
            raise VarpartRefused(f"coluna '{col}' ausente em {metadata_path}")

    common = [s for s in dist_df.index if s in meta_df.index]
    if len(common) < 6:
        raise VarpartRefused("menos de 6 amostras em comum entre matriz de distância e metadados")

    aligned_meta = meta_df.loc[common, req_cols].copy()
    bad_mask = np.zeros(len(common), dtype=bool)
    for col in req_cols:
        bad_mask |= np.asarray(_is_missing_series(aligned_meta[col]), dtype=bool)
    dropped_samples = [s for s, b in zip(common, bad_mask) if b]
    kept_samples = [s for s, b in zip(common, bad_mask) if not b]
    if len(kept_samples) < 6:
        raise VarpartRefused("menos de 6 amostras válidas após remover valores ausentes")

    aligned_meta = aligned_meta.loc[kept_samples]
    D = dist_df.loc[kept_samples, kept_samples].to_numpy(dtype=float)
    if sqrt_dist:
        D = np.sqrt(np.maximum(D, 0.0))

    G = _gower_centered(D)
    total_inertia = float(np.trace(G))
    if total_inertia <= 1e-12:
        raise VarpartRefused("inércia total da matriz de distância é zero")

    block_mats: dict[str, np.ndarray] = {}
    block_encoded_cols: dict[str, list[str]] = {}
    for bname in block_names:
        try:
            Xb, xnames, _ = _design_matrix(aligned_meta, clean_blocks[bname])
        except OrdinationRefused as exc:
            raise VarpartRefused(f"bloco '{bname}': {exc}") from None
        block_mats[bname] = Xb
        block_encoded_cols[bname] = xnames

    n = len(kept_samples)
    rng = np.random.default_rng(int(seed))
    strata_arr = aligned_meta[strata_col].astype(str).to_numpy() if strata_col else None
    perm_list = [_permute_indices(n, strata_arr, rng) for _ in range(permutations)]

    models: dict[str, dict[str, Any]] = {}
    fraction_rows: list[dict[str, Any]] = []

    if len(block_names) == 2:
        b1, b2 = block_names
        X1, X2 = block_mats[b1], block_mats[b2]
        X12 = np.hstack([X1, X2])

        m1 = _model_r2_adj(G, X1, total_inertia)
        m2 = _model_r2_adj(G, X2, total_inertia)
        m12 = _model_r2_adj(G, X12, total_inertia)
        models = {
            b1: m1,
            b2: m2,
            f"{b1}+{b2}": m12,
        }

        frac_a = m12["r2_adj"] - m2["r2_adj"]
        frac_c = m12["r2_adj"] - m1["r2_adj"]
        frac_b = m1["r2_adj"] + m2["r2_adj"] - m12["r2_adj"]
        frac_d = 1.0 - m12["r2_adj"]

        test_full = _partial_perm_test(G, X12, None, perm_list)
        test_a = _partial_perm_test(G, X1, X2, perm_list)
        test_c = _partial_perm_test(G, X2, X1, perm_list)

        fraction_rows = [
            {
                "fraction": "[a]",
                "kind": "unique",
                "blocks": b1,
                "conditioned_on": b2,
                "df": test_a["df"],
                "r2_adj": round(frac_a, 6),
                "testable": test_a["testable"],
                "f_statistic": test_a["f_statistic"],
                "p_value": test_a["p_value"],
            },
            {
                "fraction": "[b]",
                "kind": "shared",
                "blocks": f"{b1} & {b2}",
                "conditioned_on": "",
                "df": 0,
                "r2_adj": round(frac_b, 6),
                "testable": False,
                "f_statistic": None,
                "p_value": None,
            },
            {
                "fraction": "[c]",
                "kind": "unique",
                "blocks": b2,
                "conditioned_on": b1,
                "df": test_c["df"],
                "r2_adj": round(frac_c, 6),
                "testable": test_c["testable"],
                "f_statistic": test_c["f_statistic"],
                "p_value": test_c["p_value"],
            },
            {
                "fraction": "[d]",
                "kind": "residual",
                "blocks": "residual",
                "conditioned_on": "",
                "df": int(n - 1 - m12["df"]),
                "r2_adj": round(frac_d, 6),
                "testable": False,
                "f_statistic": None,
                "p_value": None,
            },
        ]
        full_r2 = m12["r2"]
        full_r2_adj = m12["r2_adj"]
    else:
        b1, b2, b3 = block_names
        X1, X2, X3 = block_mats[b1], block_mats[b2], block_mats[b3]
        X12 = np.hstack([X1, X2])
        X23 = np.hstack([X2, X3])
        X13 = np.hstack([X1, X3])
        X123 = np.hstack([X1, X2, X3])

        m1 = _model_r2_adj(G, X1, total_inertia)
        m2 = _model_r2_adj(G, X2, total_inertia)
        m3 = _model_r2_adj(G, X3, total_inertia)
        m12 = _model_r2_adj(G, X12, total_inertia)
        m23 = _model_r2_adj(G, X23, total_inertia)
        m13 = _model_r2_adj(G, X13, total_inertia)
        m123 = _model_r2_adj(G, X123, total_inertia)
        models = {
            b1: m1,
            b2: m2,
            b3: m3,
            f"{b1}+{b2}": m12,
            f"{b2}+{b3}": m23,
            f"{b1}+{b3}": m13,
            f"{b1}+{b2}+{b3}": m123,
        }

        A, B, C = m1["r2_adj"], m2["r2_adj"], m3["r2_adj"]
        AB, BC, AC = m12["r2_adj"], m23["r2_adj"], m13["r2_adj"]
        ABC = m123["r2_adj"]

        frac_a = ABC - BC
        frac_b = ABC - AC
        frac_c = ABC - AB
        frac_d = AC + BC - ABC - C
        frac_e = AB + AC - ABC - A
        frac_f = AB + BC - ABC - B
        frac_g = A + B + C - AB - BC - AC + ABC
        frac_h = 1.0 - ABC

        test_full = _partial_perm_test(G, X123, None, perm_list)
        test_a = _partial_perm_test(G, X1, X23, perm_list)
        test_b = _partial_perm_test(G, X2, X13, perm_list)
        test_c = _partial_perm_test(G, X3, X12, perm_list)

        fraction_rows = [
            {
                "fraction": "[a]",
                "kind": "unique",
                "blocks": b1,
                "conditioned_on": f"{b2}+{b3}",
                "df": test_a["df"],
                "r2_adj": round(frac_a, 6),
                "testable": test_a["testable"],
                "f_statistic": test_a["f_statistic"],
                "p_value": test_a["p_value"],
            },
            {
                "fraction": "[b]",
                "kind": "unique",
                "blocks": b2,
                "conditioned_on": f"{b1}+{b3}",
                "df": test_b["df"],
                "r2_adj": round(frac_b, 6),
                "testable": test_b["testable"],
                "f_statistic": test_b["f_statistic"],
                "p_value": test_b["p_value"],
            },
            {
                "fraction": "[c]",
                "kind": "unique",
                "blocks": b3,
                "conditioned_on": f"{b1}+{b2}",
                "df": test_c["df"],
                "r2_adj": round(frac_c, 6),
                "testable": test_c["testable"],
                "f_statistic": test_c["f_statistic"],
                "p_value": test_c["p_value"],
            },
            {
                "fraction": "[d]",
                "kind": "shared_pair",
                "blocks": f"{b1} & {b2}",
                "conditioned_on": "",
                "df": 0,
                "r2_adj": round(frac_d, 6),
                "testable": False,
                "f_statistic": None,
                "p_value": None,
            },
            {
                "fraction": "[e]",
                "kind": "shared_pair",
                "blocks": f"{b2} & {b3}",
                "conditioned_on": "",
                "df": 0,
                "r2_adj": round(frac_e, 6),
                "testable": False,
                "f_statistic": None,
                "p_value": None,
            },
            {
                "fraction": "[f]",
                "kind": "shared_pair",
                "blocks": f"{b1} & {b3}",
                "conditioned_on": "",
                "df": 0,
                "r2_adj": round(frac_f, 6),
                "testable": False,
                "f_statistic": None,
                "p_value": None,
            },
            {
                "fraction": "[g]",
                "kind": "shared_all",
                "blocks": f"{b1} & {b2} & {b3}",
                "conditioned_on": "",
                "df": 0,
                "r2_adj": round(frac_g, 6),
                "testable": False,
                "f_statistic": None,
                "p_value": None,
            },
            {
                "fraction": "[h]",
                "kind": "residual",
                "blocks": "residual",
                "conditioned_on": "",
                "df": int(n - 1 - m123["df"]),
                "r2_adj": round(frac_h, 6),
                "testable": False,
                "f_statistic": None,
                "p_value": None,
            },
        ]
        full_r2 = m123["r2"]
        full_r2_adj = m123["r2_adj"]

    models_rounded = {
        k: {
            "df": int(v["df"]),
            "inertia": round(float(v["inertia"]), 6),
            "r2": round(float(v["r2"]), 6),
            "r2_adj": round(float(v["r2_adj"]), 6),
        }
        for k, v in models.items()
    }

    out_pfx = prefix or "varpart"
    tsv_path = ws.metrics_dir / f"{out_pfx}_fractions.tsv"
    frac_df = pd.DataFrame(fraction_rows)
    tsv_sha = write_text_atomic(tsv_path, frac_df.to_csv(sep="\t", index=False))

    sources = {
        "dist": {"path": str(dist_path), "sha256": sha256_file(dist_path)},
        "metadata": {"path": str(metadata_path), "sha256": sha256_file(metadata_path)},
    }
    out_path = ws.metrics_dir / f"{out_pfx}.json"
    payload: dict[str, Any] = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "prefix": out_pfx,
        "method": "partial_db_rda_varpart",
        "n_blocks": len(block_names),
        "blocks": clean_blocks,
        "encoded_columns": block_encoded_cols,
        "strata_col": strata_col,
        "sqrt_dist": bool(sqrt_dist),
        "permutations": int(permutations),
        "seed": int(seed),
        "samples_used": n,
        "dropped_missing_samples": dropped_samples,
        "total_inertia": round(total_inertia, 6),
        "full_model": {
            "r2": round(float(full_r2), 6),
            "r2_adj": round(float(full_r2_adj), 6),
            **test_full,
        },
        "models": models_rounded,
        "fractions": fraction_rows,
        "sources": sources,
        "fractions_table": {"path": str(tsv_path), "sha256": tsv_sha},
    }
    out_sha = write_json_atomic(out_path, payload)

    unique_summary = {
        r["blocks"]: {"r2_adj": r["r2_adj"], "p_value": r["p_value"]}
        for r in fraction_rows
        if r["kind"] == "unique"
    }
    ws.ledger.append(
        "varpart_recorded",
        {
            "run": out_pfx,
            "n_blocks": len(block_names),
            "blocks": clean_blocks,
            "strata_col": strata_col,
            "sqrt_dist": bool(sqrt_dist),
            "permutations": int(permutations),
            "seed": int(seed),
            "samples_used": n,
            "full_r2": payload["full_model"]["r2"],
            "full_r2_adj": payload["full_model"]["r2_adj"],
            "full_p_value": payload["full_model"]["p_value"],
            "unique_fractions": unique_summary,
            "sources": sources,
            "fractions_table": payload["fractions_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        **payload,
    }
