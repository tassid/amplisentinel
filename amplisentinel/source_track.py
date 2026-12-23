"""Microbial source tracking (`amplisentinel source-track`): convex EM mixture estimator.

Estimates per-sink mixing proportions across named source environments plus a
diffuse Unknown background source using deterministic Expectation-Maximization
on the multinomial simplex (globally concave log-likelihood for fixed source
profiles and uniform Unknown background, following Knights et al. 2011 /
Shenhav et al. 2019), with optional seeded multinomial bootstrap 95% CIs.

Data only: reports estimated source proportions, bootstrap 95% CIs, novel-read
fractions, Jensen-Shannon reconstruction divergence, EM convergence status,
seed, and SHA-256 digests. Never declares contamination sources or recommends
sample filtering.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import spatial

from .bio_export import BioExportRefused, _load_counts_or_qza
from .common import (
    require_finite,
    safe_prefix,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .decontam_py import DecontamPyRefused
from .decontam_py import _load_metadata_sha as _load_metadata
from .workspace import Workspace

_BOOT_BLOCK_ROWS = 1024


class SourceTrackRefused(Exception):
    """Microbial source tracking could not start."""


def _em_mixture(
    sink_counts: np.ndarray,
    source_profiles: np.ndarray,
    *,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, float, int, bool]:
    """Convex EM on the simplex for one sink vector against (K+1 x M) source profiles."""
    k_total = source_profiles.shape[0]
    total = float(sink_counts.sum())
    if total <= 0.0:
        return np.full(k_total, 1.0 / k_total, dtype=float), 0.0, 0, False

    nz = sink_counts > 0.0
    x_nz = sink_counts[nz]
    P = source_profiles[:, nz]  # (K+1 x M_nz)

    alpha = np.full(k_total, 1.0 / k_total, dtype=float)
    converged = False
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        weighted = alpha[:, None] * P  # (K+1 x M_nz)
        denom = weighted.sum(axis=0)
        denom = np.where(denom > 1e-300, denom, 1e-300)
        resp = weighted / denom[None, :]
        new_alpha = (resp @ x_nz) / total
        new_alpha = np.maximum(new_alpha, 0.0)
        s = float(new_alpha.sum())
        if s > 0.0:
            new_alpha /= s
        else:
            new_alpha = np.full(k_total, 1.0 / k_total, dtype=float)
        diff = float(np.sum(np.abs(new_alpha - alpha)))
        alpha = new_alpha
        if diff < tol:
            converged = True
            break

    mix_nz = np.maximum(alpha @ P, 1e-300)
    log_lik = float(np.sum(x_nz * np.log(mix_nz)))
    return alpha, log_lik, iters, converged


def _em_mixture_batch(
    counts: np.ndarray,
    source_profiles: np.ndarray,
    *,
    max_iter: int,
    tol: float,
    with_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run :func:`_em_mixture` for every row of ``counts`` (B x M) at once.

    Each row keeps its own convergence check: a row stops updating at the first
    iteration where its L1 change falls below ``tol``, exactly like the
    single-sink loop. Returns the (B x K+1) proportion matrix, or with
    ``with_diagnostics`` also the per-row log-likelihood, iteration count and
    convergence flag (same definitions as :func:`_em_mixture`).
    """
    b_total, _ = counts.shape
    k_total = source_profiles.shape[0]
    alphas = np.full((b_total, k_total), 1.0 / k_total, dtype=float)
    totals = counts.sum(axis=1)
    active = totals > 0.0
    iters = np.zeros(b_total, dtype=int)
    converged = np.zeros(b_total, dtype=bool)
    if not np.any(active):
        if with_diagnostics:
            return alphas, np.zeros(b_total), iters, converged
        return alphas
    cols = np.any(counts[active] > 0.0, axis=0)
    X = counts[:, cols]
    P = source_profiles[:, cols]  # (K+1 x M_nz)
    for _ in range(max_iter):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        a = alphas[idx]
        denom = a @ P  # (B_act x M_nz)
        denom = np.where(denom > 1e-300, denom, 1e-300)
        new_a = a * ((X[idx] / denom) @ P.T) / totals[idx, None]
        new_a = np.maximum(new_a, 0.0)
        s = new_a.sum(axis=1)
        ok = s > 0.0
        new_a[ok] /= s[ok, None]
        new_a[~ok] = 1.0 / k_total
        diff = np.abs(new_a - a).sum(axis=1)
        alphas[idx] = new_a
        iters[idx] += 1
        done = idx[diff < tol]
        converged[done] = True
        active[done] = False
    if not with_diagnostics:
        return alphas
    mix = np.maximum(alphas @ P, 1e-300)
    log_lik = np.where(X > 0.0, X * np.log(mix), 0.0).sum(axis=1)
    log_lik[totals <= 0.0] = 0.0
    return alphas, log_lik, iters, converged


def run_source_track(
    ws: Workspace,
    *,
    table_path: Path,
    metadata_path: Path,
    role_col: str = "SourceSink",
    env_col: str = "Env",
    source_value: str = "source",
    sink_value: str = "sink",
    source_smoothing: float = 1e-6,
    max_iter: int = 10_000,
    tol: float = 1e-7,
    bootstraps: int = 50,
    seed: int = 42,
    samples_as_rows: bool = False,
    prefix: str = "source_track",
) -> dict[str, Any]:
    """Estimate microbial source proportions per sink with deterministic EM and bootstrap CIs."""
    prefix = safe_prefix(prefix, SourceTrackRefused)
    require_finite(SourceTrackRefused, source_smoothing=source_smoothing, tol=tol)
    if source_smoothing <= 0.0:
        raise SourceTrackRefused("source_smoothing precisa ser > 0")
    if max_iter < 10:
        raise SourceTrackRefused("max_iter precisa ser >= 10")
    if tol <= 0.0:
        raise SourceTrackRefused("tol precisa ser > 0")
    if bootstraps < 0:
        raise SourceTrackRefused("bootstraps precisa ser >= 0")

    try:
        counts_df, table_meta = _load_counts_or_qza(table_path, samples_as_rows=samples_as_rows)
    except BioExportRefused as exc:
        raise SourceTrackRefused(str(exc)) from None
    try:
        meta_df, meta_sha = _load_metadata(metadata_path)
    except DecontamPyRefused as exc:
        raise SourceTrackRefused(str(exc)) from None

    for col in (role_col, env_col):
        if col not in meta_df.columns:
            raise SourceTrackRefused(f"coluna '{col}' ausente nos metadados")

    shared = [s for s in counts_df.columns if s in meta_df.index]
    if len(shared) < 2:
        raise SourceTrackRefused("menos de 2 amostras alinhadas entre tabela e metadados")

    src_val_low = source_value.strip().lower()
    sink_val_low = sink_value.strip().lower()
    source_samples_by_env: dict[str, list[str]] = {}
    sink_samples: list[str] = []

    for s in shared:
        role_raw = meta_df.loc[s, role_col]
        env_raw = meta_df.loc[s, env_col]
        if pd.isna(role_raw):
            continue
        rlow = str(role_raw).strip().lower()
        if rlow == src_val_low:
            if pd.isna(env_raw) or not str(env_raw).strip():
                raise SourceTrackRefused(f"amostra source '{s}' sem valor válido em '{env_col}'")
            env_name = str(env_raw).strip()
            if env_name.lower() == "unknown":
                raise SourceTrackRefused("nome de fonte 'Unknown' é reservado para fração desconhecida")
            source_samples_by_env.setdefault(env_name, []).append(s)
        elif rlow == sink_val_low:
            sink_samples.append(s)

    if not source_samples_by_env:
        raise SourceTrackRefused(f"nenhuma amostra source ('{role_col}'=='{source_value}') encontrada")
    if not sink_samples:
        raise SourceTrackRefused(f"nenhuma amostra sink ('{role_col}'=='{sink_value}') encontrada")

    source_envs = sorted(source_samples_by_env.keys())
    all_mat = counts_df[shared].astype(float)
    n_features = all_mat.shape[0]
    if n_features < 2:
        raise SourceTrackRefused("tabela precisa de pelo menos 2 features")

    if bootstraps > 0 and not np.all(all_mat.to_numpy() == np.round(all_mat.to_numpy())):
        raise SourceTrackRefused(
            "bootstrap reamostra leituras e exige contagens inteiras; a tabela tem valores fracionários "
            "(use a tabela de contagens ou bootstraps=0)"
        )

    # Build smoothed relative abundance profiles per known source + uniform Unknown
    profiles: list[np.ndarray] = []
    source_summary: list[dict[str, Any]] = []
    known_any_present = np.zeros(n_features, dtype=bool)
    for env_name in source_envs:
        s_list = source_samples_by_env[env_name]
        sub_m = all_mat[s_list].to_numpy(dtype=float)
        col_sums = sub_m.sum(axis=0)
        nz_cols = col_sums > 0.0
        if not np.any(nz_cols):
            raise SourceTrackRefused(f"fonte '{env_name}' não possui amostras com contagem > 0")
        # Mean relative abundance across non-zero samples of that source (equal weight per sample)
        rel_sub = sub_m[:, nz_cols] / col_sums[nz_cols][None, :]
        mean_prof = rel_sub.mean(axis=1)
        known_any_present |= mean_prof > 0.0
        smoothed = mean_prof + float(source_smoothing)
        smoothed /= float(smoothed.sum())
        profiles.append(smoothed)
        source_summary.append(
            {
                "source_env": env_name,
                "samples_total": len(s_list),
                "samples_nonzero": int(np.sum(nz_cols)),
                "features_present": int(np.sum(mean_prof > 0.0)),
            }
        )

    # Diffuse Unknown background profile (uniform 1/M)
    unknown_prof = np.full(n_features, 1.0 / float(n_features), dtype=float)
    profiles.append(unknown_prof)
    source_names_all = source_envs + ["Unknown"]
    profile_mat = np.vstack(profiles)  # (K+1 x M)

    rng = np.random.default_rng(int(seed))
    sink_results: list[dict[str, Any]] = []
    skipped_zero_sinks: list[str] = []

    # Main fits for all sinks in one batched EM (no RNG involved).
    sink_mat = np.vstack([all_mat[sid].to_numpy(dtype=float) for sid in sink_samples]) if sink_samples else np.zeros((0, profile_mat.shape[1]))
    if sink_mat.shape[0]:
        main_alpha, main_ll, main_iters, main_conv = _em_mixture_batch(
            sink_mat, profile_mat, max_iter=max_iter, tol=tol, with_diagnostics=True
        )

    # Bootstrap replicates: drawn sink by sink in the same RNG order as the
    # former per-sink loop, then fitted in batched blocks of at most
    # _BOOT_BLOCK_ROWS rows (bounded memory, far fewer small numpy calls).
    boot_by_pos: dict[int, np.ndarray] = {}
    if bootstraps > 0:
        pending_rows: list[np.ndarray] = []
        pending_owners: list[int] = []

        def _flush() -> None:
            if not pending_owners:
                return
            fitted = _em_mixture_batch(
                np.vstack(pending_rows).astype(float), profile_mat, max_iter=max_iter, tol=tol
            )
            for j, owner in enumerate(pending_owners):
                boot_by_pos[owner] = fitted[j * bootstraps:(j + 1) * bootstraps]
            pending_rows.clear()
            pending_owners.clear()

        for s_pos in range(len(sink_samples)):
            x_b = sink_mat[s_pos]
            tot_b = float(x_b.sum())
            if tot_b <= 0.0:
                continue
            n_draw = int(tot_b)
            obs_b = x_b / tot_b
            pending_rows.extend(rng.multinomial(n_draw, obs_b) for _ in range(bootstraps))
            pending_owners.append(s_pos)
            if len(pending_rows) >= _BOOT_BLOCK_ROWS:
                _flush()
        _flush()

    for s_pos, sink_id in enumerate(sink_samples):
        x = sink_mat[s_pos]
        tot = float(x.sum())
        if tot <= 0.0:
            skipped_zero_sinks.append(sink_id)
            continue

        sink_env = str(meta_df.loc[sink_id, env_col]).strip() if pd.notna(meta_df.loc[sink_id, env_col]) else None
        alpha = main_alpha[s_pos]
        log_lik = float(main_ll[s_pos])
        iters = int(main_iters[s_pos])
        conv = bool(main_conv[s_pos])
        obs_rel = x / tot
        recon = alpha @ profile_mat
        jsd = float(spatial.distance.jensenshannon(obs_rel, recon) ** 2)
        novel_frac = float(x[~known_any_present].sum() / tot)

        # Optional multinomial bootstrap CIs
        boot_ci: dict[str, dict[str, float]] = {}
        if bootstraps > 0:
            boot_alphas = boot_by_pos[s_pos]
            for k_i, sname in enumerate(source_names_all):
                lo, hi = np.percentile(boot_alphas[:, k_i], [2.5, 97.5])
                boot_ci[sname] = {
                    "sd": round(float(np.std(boot_alphas[:, k_i], ddof=1)) if bootstraps > 1 else 0.0, 6),
                    "ci95_low": round(float(lo), 6),
                    "ci95_high": round(float(hi), 6),
                }

        props = {sname: round(float(alpha[k_i]), 6) for k_i, sname in enumerate(source_names_all)}
        sink_results.append(
            {
                "sink_id": sink_id,
                "sink_env": sink_env,
                "total_reads": round(tot, 4),
                "novel_read_fraction": round(novel_frac, 6),
                "reconstruction_jsd": round(jsd, 6),
                "log_likelihood": round(log_lik, 4),
                "em_iterations": int(iters),
                "em_converged": bool(conv),
                "proportions": props,
                "bootstrap_ci95": boot_ci if bootstraps > 0 else None,
            }
        )

    if not sink_results:
        raise SourceTrackRefused("nenhuma amostra sink possui contagem total > 0")

    mean_proportions = {
        sname: round(float(np.mean([r["proportions"][sname] for r in sink_results])), 6)
        for sname in source_names_all
    }
    median_proportions = {
        sname: round(float(np.median([r["proportions"][sname] for r in sink_results])), 6)
        for sname in source_names_all
    }

    # Write TSV atomically
    ws.metrics_dir.mkdir(parents=True, exist_ok=True)
    flat_rows = []
    for r in sink_results:
        row: dict[str, Any] = {
            "sink_id": r["sink_id"],
            "sink_env": r["sink_env"],
            "total_reads": r["total_reads"],
            "novel_read_fraction": r["novel_read_fraction"],
            "reconstruction_jsd": r["reconstruction_jsd"],
            "em_iterations": r["em_iterations"],
            "em_converged": r["em_converged"],
        }
        for sname in source_names_all:
            row[f"prop_{sname}"] = r["proportions"][sname]
            if r["bootstrap_ci95"]:
                row[f"ci95_low_{sname}"] = r["bootstrap_ci95"][sname]["ci95_low"]
                row[f"ci95_high_{sname}"] = r["bootstrap_ci95"][sname]["ci95_high"]
        flat_rows.append(row)

    tsv_path = ws.metrics_dir / f"{prefix}_proportions.tsv"
    tsv_sha = write_text_atomic(tsv_path, pd.DataFrame(flat_rows).to_csv(sep="\t", index=False))

    json_path = ws.metrics_dir / f"{prefix}.json"
    payload: dict[str, Any] = {
        "generated_at": utc_iso(),
        "prefix": prefix,
        "seed": int(seed),
        "bootstraps": int(bootstraps),
        "max_iter": int(max_iter),
        "tol": float(tol),
        "source_smoothing": float(source_smoothing),
        "role_col": role_col,
        "env_col": env_col,
        "source_value": source_value,
        "sink_value": sink_value,
        "table": table_meta,
        "metadata": {"path": str(metadata_path.resolve()), "sha256": meta_sha},
        "features_total": int(n_features),
        "sources": source_summary,
        "source_names": source_names_all,
        "sinks_analyzed": len(sink_results),
        "sinks_skipped_zero_total": skipped_zero_sinks,
        "all_converged": all(r["em_converged"] for r in sink_results),
        "mean_proportions": mean_proportions,
        "median_proportions": median_proportions,
        "sinks": sink_results,
        "artifacts": {
            "proportions_tsv": {"path": str(tsv_path), "sha256": tsv_sha},
        },
    }
    json_sha = write_json_atomic(json_path, payload)
    payload["artifacts"]["json"] = {"path": str(json_path), "sha256": json_sha}

    ws.ledger.append(
        "source_track_recorded",
        {
            "prefix": prefix,
            "seed": int(seed),
            "sources_count": len(source_envs),
            "sinks_analyzed": len(sink_results),
            "all_converged": payload["all_converged"],
            "mean_unknown_proportion": mean_proportions["Unknown"],
            "json_path": str(json_path),
            "json_sha256": json_sha,
        },
    )
    return payload
