"""Procrustes superimposition and PROTEST concordance (`amplisentinel procrustes`).

Computes symmetric (`symmetric=True`, default) or asymmetric (`symmetric=False`)
Procrustes rotation between two sample ordinations or distance matrices (for
example taxonomic vs functional profiles, following Peres-Neto & Jackson 2001):
- Automatically detects distance matrices (converting via PCoA to `--axes`
  dimensions) or ordination coordinate tables (`samples x axes`), or follows
  explicit `--input-kind`.
- Computes Procrustes residual sum of squares `M2`, correlation `r = sqrt(1 - M2)`,
  optimal rotation matrix, scale factor, per-sample residuals, and rotated
  coordinates (ready for Procrustes arrow figures).
- Runs a deterministic permutation PROTEST (`--permutations`, `--seed`, optional
  `--metadata` + `--strata-col`) over the normalized cross-product SVD.

Outputs atomic TSV (`<prefix>_residuals.tsv`), atomic JSON (`<prefix>.json`),
and hash-chained ledger event `procrustes_recorded`. Numbers only, no opinions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .between import _is_missing_series
from .choices import PROCRUSTES_INPUT_KINDS as INPUT_KINDS
from .common import (
    check_header_labels,
    load_distance_matrix,
    read_labeled_tsv,
    read_metadata,
    refuse_duplicate_ids,
    round_p,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .diversity import _pcoa_from_distance
from .ordination import _permute_indices
from .workspace import Workspace


class ProcrustesRefused(Exception):
    """Procrustes / PROTEST calculation could not start."""


def _is_square_distance_df(df: pd.DataFrame) -> bool:
    if df.shape[0] != df.shape[1] or df.shape[0] < 4:
        return False
    if set(df.index.astype(str)) != set(df.columns.astype(str)):
        return False
    ordered = df.loc[df.index, df.index]
    try:
        mat = ordered.apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    except (ValueError, TypeError):
        return False
    if not np.all(np.isfinite(mat)):
        return False
    if np.min(mat) < -1e-9:
        return False
    tol = 1e-6 * max(1.0, float(np.max(np.abs(mat))))
    if float(np.max(np.abs(mat - mat.T))) > tol:
        return False
    return float(np.max(np.abs(np.diag(mat)))) <= tol


def _load_ordination_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise ProcrustesRefused(f"arquivo de ordenação não encontrado: {path}")
    df = read_labeled_tsv(path, ProcrustesRefused, index=True)
    if df.empty or df.shape[1] == 0:
        raise ProcrustesRefused(f"tabela de ordenação vazia: {path}")
    check_header_labels(path, ProcrustesRefused)
    if df.index.isna().any() or (df.index.astype(str).str.strip() == "").any():
        raise ProcrustesRefused(f"tabela de ordenação contém rótulos de amostra vazios: {path}")
    df.index = df.index.astype(str)
    refuse_duplicate_ids(df.index, ProcrustesRefused, what="tabela de ordenação")
    try:
        numeric = df.apply(pd.to_numeric, errors="raise").astype(float)
    except (ValueError, TypeError) as exc:
        raise ProcrustesRefused(f"tabela de ordenação contém valores não numéricos: {exc}") from None
    if not np.all(np.isfinite(numeric.to_numpy())):
        raise ProcrustesRefused(f"tabela de ordenação contém NaN ou infinito: {path}")
    return numeric


def _load_input_matrix(path: Path, kind: str) -> tuple[pd.DataFrame, str]:
    """Load either a distance matrix or an ordination table according to ``kind``."""
    if not path.is_file():
        raise ProcrustesRefused(f"arquivo de entrada não encontrado: {path}")
    if kind == "distance":
        return load_distance_matrix(path, ProcrustesRefused), "distance"
    if kind == "ordination":
        return _load_ordination_table(path), "ordination"

    # auto: inspect strictly with read_labeled_tsv first
    df = read_labeled_tsv(path, ProcrustesRefused, index=True)
    if df.empty or df.shape[1] == 0:
        raise ProcrustesRefused(f"arquivo de entrada vazio: {path}")
    if _is_square_distance_df(df):
        return load_distance_matrix(path, ProcrustesRefused), "distance"
    return _load_ordination_table(path), "ordination"


def _to_coordinates(df: pd.DataFrame, detected_kind: str, common: list[str], axes: int) -> tuple[np.ndarray, list[float] | None]:
    """Extract aligned sample coordinates (n x d) from a distance matrix or ordination."""
    if detected_kind == "distance":
        mat = df.loc[common, common].to_numpy(dtype=float)
        n_comp = min(axes, len(common) - 1)
        coords, prop_exp, _neg = _pcoa_from_distance(mat, max_axes=n_comp)
        if coords.shape[1] < 1:
            raise ProcrustesRefused("matriz de distância não gerou eixos PCoA positivos")
        return coords, [round(float(v), 6) for v in prop_exp]
    sub = df.loc[common].to_numpy(dtype=float)
    n_comp = min(axes, sub.shape[1])
    return sub[:, :n_comp], None


def compute_procrustes(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    symmetric: bool = True,
) -> dict[str, Any]:
    """Compute exact symmetric or asymmetric Procrustes superimposition of Y onto X."""
    if X.shape[0] != Y.shape[0] or X.shape[0] < 4:
        raise ProcrustesRefused("Procrustes exige >= 4 amostras alinhadas em ambas as matrizes")

    n = X.shape[0]
    d = max(X.shape[1], Y.shape[1])
    Xp = np.zeros((n, d), dtype=float)
    Yp = np.zeros((n, d), dtype=float)
    Xp[:, : X.shape[1]] = X
    Yp[:, : Y.shape[1]] = Y

    mean_x = Xp.mean(axis=0, keepdims=True)
    mean_y = Yp.mean(axis=0, keepdims=True)
    X0 = Xp - mean_x
    Y0 = Yp - mean_y

    norm_x = float(np.linalg.norm(X0, ord="fro"))
    norm_y = float(np.linalg.norm(Y0, ord="fro"))
    if norm_x <= 1e-12 or norm_y <= 1e-12:
        raise ProcrustesRefused("uma das matrizes possui variância espacial zero após centralização")

    X_unit = X0 / norm_x
    Y_unit = Y0 / norm_y
    U, s, Vt = np.linalg.svd(X_unit.T @ Y_unit, full_matrices=False)
    R = Vt.T @ U.T  # orthogonal rotation/reflection matrix (d x d)
    trace_s = float(np.sum(s))
    r_corr = float(np.clip(trace_s, 0.0, 1.0))
    m2 = float(np.clip(1.0 - r_corr * r_corr, 0.0, 1.0))

    if symmetric:
        target_coords = X_unit
        rotated_coords = trace_s * (Y_unit @ R)
        scale = trace_s
        ss_raw = float(np.sum((target_coords - rotated_coords) ** 2))
        residuals = np.linalg.norm(target_coords - rotated_coords, axis=1)
        translation = np.zeros(d, dtype=float)
    else:
        scale = trace_s * (norm_x / norm_y)
        target_coords = Xp
        rotated_coords = scale * (Y0 @ R) + mean_x
        ss_raw = float(np.sum((target_coords - rotated_coords) ** 2))
        residuals = np.linalg.norm(target_coords - rotated_coords, axis=1)
        translation = (mean_x - scale * (mean_y @ R)).ravel()

    return {
        "axes_used": d,
        "symmetric": bool(symmetric),
        "m2": m2,
        "correlation_r": r_corr,
        "scale": float(scale),
        "ss_raw": ss_raw,
        "norm_x": norm_x,
        "norm_y": norm_y,
        "rotation_matrix": R,
        "translation": translation,
        "target_coords": target_coords,
        "rotated_coords": rotated_coords,
        "residuals": residuals,
        "X_unit": X_unit,
        "Y_unit": Y_unit,
    }


def _residual_summary(residuals: np.ndarray) -> dict[str, float]:
    q0, q25, q50, q75, q100 = np.quantile(residuals, [0.0, 0.25, 0.5, 0.75, 1.0])
    return {
        "min": round(float(q0), 6),
        "q25": round(float(q25), 6),
        "median": round(float(q50), 6),
        "q75": round(float(q75), 6),
        "max": round(float(q100), 6),
        "mean": round(float(np.mean(residuals)), 6),
        "sd": round(float(np.std(residuals, ddof=1)), 6),
    }


def run_procrustes(
    ws: Workspace,
    *,
    input_a_path: Path,
    input_b_path: Path,
    input_kind: str = "auto",
    axes: int = 3,
    symmetric: bool = True,
    permutations: int = 999,
    metadata_path: Path | None = None,
    strata_col: str | None = None,
    seed: int = 42,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Run Procrustes superimposition + PROTEST permutation test, write TSV/JSON, log to ledger."""
    prefix = safe_prefix(prefix, ProcrustesRefused)
    if input_kind not in INPUT_KINDS:
        raise ProcrustesRefused(
            f"input_kind inválido: {input_kind}; aceitos: {', '.join(INPUT_KINDS)}"
        )
    if not isinstance(axes, int) or isinstance(axes, bool) or axes < 2:
        raise ProcrustesRefused("axes precisa ser inteiro >= 2")
    if not isinstance(permutations, int) or isinstance(permutations, bool) or permutations < 19:
        raise ProcrustesRefused("permutations precisa ser inteiro >= 19")
    if strata_col is not None and metadata_path is None:
        raise ProcrustesRefused("--strata-col exige --metadata")

    df_a, kind_a = _load_input_matrix(input_a_path, input_kind)
    df_b, kind_b = _load_input_matrix(input_b_path, input_kind)

    common = [s for s in df_a.index if s in df_b.index]
    if len(common) < 4:
        raise ProcrustesRefused("menos de 4 amostras em comum entre as duas entradas")

    sources: dict[str, dict[str, str]] = {
        "input_a": {"path": str(input_a_path), "sha256": sha256_file(input_a_path)},
        "input_b": {"path": str(input_b_path), "sha256": sha256_file(input_b_path)},
    }

    strata_arr: np.ndarray | None = None
    dropped_missing: list[str] = []
    if metadata_path is not None and strata_col is not None:
        if not metadata_path.is_file():
            raise ProcrustesRefused(f"arquivo de metadados não encontrado: {metadata_path}")
        meta_df = read_metadata(metadata_path, ProcrustesRefused)
        if meta_df.empty:
            raise ProcrustesRefused("metadados vazios")
        id_col = next(
            (c for c in ("sample", "ID", "sample_id", "sample-id") if c in meta_df.columns),
            meta_df.columns[0],
        )
        meta_df[id_col] = meta_df[id_col].astype(str)
        refuse_duplicate_ids(meta_df[id_col], ProcrustesRefused)
        meta_df = meta_df.set_index(id_col)
        if strata_col not in meta_df.columns:
            raise ProcrustesRefused(f"coluna '{strata_col}' ausente em {metadata_path}")
        common = [s for s in common if s in meta_df.index]
        if len(common) < 4:
            raise ProcrustesRefused("menos de 4 amostras em comum com os metadados")
        s_series = meta_df.loc[common, strata_col]
        bad_mask = np.asarray(_is_missing_series(s_series), dtype=bool)
        dropped_missing = [s for s, b in zip(common, bad_mask) if b]
        common = [s for s, b in zip(common, bad_mask) if not b]
        if len(common) < 4:
            raise ProcrustesRefused("menos de 4 amostras válidas após remover estratos ausentes")
        strata_arr = meta_df.loc[common, strata_col].astype(str).to_numpy()
        sources["metadata"] = {"path": str(metadata_path), "sha256": sha256_file(metadata_path)}

    coords_a, pcoa_a = _to_coordinates(df_a, kind_a, common, axes)
    coords_b, pcoa_b = _to_coordinates(df_b, kind_b, common, axes)
    fit = compute_procrustes(coords_a, coords_b, symmetric=symmetric)

    # PROTEST permutation test via unit-normalized cross-product SVD
    n = len(common)
    rng = np.random.default_rng(int(seed))
    X_u = fit["X_unit"]
    Y_u = fit["Y_unit"]
    r_obs = float(fit["correlation_r"])

    ge_count = 0
    for _ in range(permutations):
        pidx = _permute_indices(n, strata_arr, rng)
        s_p = np.linalg.svd(X_u.T @ Y_u[pidx], compute_uv=False)
        r_p = float(np.clip(np.sum(s_p), 0.0, 1.0))
        if r_p >= r_obs - 1e-12:
            ge_count += 1
    p_value = float((1 + ge_count) / (1 + permutations))

    d = int(fit["axes_used"])
    t_coords = fit["target_coords"]
    r_coords = fit["rotated_coords"]
    res_vec = fit["residuals"]

    rows: list[dict[str, Any]] = []
    for i, sid in enumerate(common):
        row: dict[str, Any] = {
            "sample_id": sid,
            "residual": round(float(res_vec[i]), 6),
        }
        for ax in range(d):
            row[f"target_axis{ax + 1}"] = round(float(t_coords[i, ax]), 6)
        for ax in range(d):
            row[f"rotated_axis{ax + 1}"] = round(float(r_coords[i, ax]), 6)
        rows.append(row)

    res_df = pd.DataFrame(rows)
    out_pfx = prefix or "procrustes"
    tsv_path = ws.metrics_dir / f"{out_pfx}_residuals.tsv"
    tsv_sha = write_text_atomic(tsv_path, res_df.to_csv(sep="\t", index=False))

    order_desc = np.argsort(-res_vec, kind="mergesort")
    top_residuals = [
        {"sample_id": common[int(idx)], "residual": round(float(res_vec[int(idx)]), 6)}
        for idx in order_desc[: min(10, n)]
    ]

    out_path = ws.metrics_dir / f"{out_pfx}.json"
    payload: dict[str, Any] = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "prefix": out_pfx,
        "method": "procrustes_protest",
        "symmetric": bool(symmetric),
        "input_a_kind": kind_a,
        "input_b_kind": kind_b,
        "axes_requested": int(axes),
        "axes_used": d,
        "samples_used": n,
        "dropped_missing_samples": dropped_missing,
        "strata_col": strata_col,
        "permutations": int(permutations),
        "seed": int(seed),
        "m2": round(float(fit["m2"]), 6),
        "correlation_r": round(r_obs, 6),
        "scale": round(float(fit["scale"]), 6),
        "ss_raw": round(float(fit["ss_raw"]), 6),
        "p_value": round_p(p_value, 6),
        "residual_summary": _residual_summary(res_vec),
        "top_residuals": top_residuals,
        "rotation_matrix": [[round(float(v), 6) for v in row] for row in fit["rotation_matrix"]],
        "translation": [round(float(v), 6) for v in fit["translation"]],
        "pcoa_a_proportion_explained": pcoa_a,
        "pcoa_b_proportion_explained": pcoa_b,
        "sources": sources,
        "residuals_table": {"path": str(tsv_path), "sha256": tsv_sha},
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "procrustes_recorded",
        {
            "run": out_pfx,
            "symmetric": bool(symmetric),
            "input_a_kind": kind_a,
            "input_b_kind": kind_b,
            "axes_used": d,
            "samples_used": n,
            "strata_col": strata_col,
            "permutations": int(permutations),
            "seed": int(seed),
            "m2": payload["m2"],
            "correlation_r": payload["correlation_r"],
            "scale": payload["scale"],
            "p_value": payload["p_value"],
            "sources": sources,
            "residuals_table": payload["residuals_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        **payload,
    }
