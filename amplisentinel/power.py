"""Deterministic bootstrap microbiome power & sample-size curve estimator (`amplisentinel power`).

Supports two modes:
- `alpha`: resamples empirical group values (from an alpha TSV + metadata) with replacement
  at each declared per-group sample size `n`, running Mann-Whitney U or Welch t-test.
- `permanova`: draws new samples for each group from the distances between the pilot samples (a count
  table or a distance matrix + metadata) at each declared per-group sample size `n` and runs PERMANOVA
  permutation F-tests on them.

New samples in `permanova` mode are not copies of the pilot samples. Two copies of one sample are at distance
zero, which adds a difference that the data do not have: with no real difference, 100 taxa and 10 pilot
samples per group, copies were detected in 100% of the replicates at n = 20. Each new sample is a random
normal mixture of the pilot samples of its group, with these properties, all taken from the distance matrix:

- the squared distance between the group centers is the pilot value minus the part that sampling alone adds
  (never below zero);
- the spread inside each group is that of the pilot samples;
- the number of directions in which that spread happens is corrected for the pilot size (Himeno and Yamada
  2014), since few samples always look spread over few directions.

In both modes the effect in the pilot is taken as the real one, so its uncertainty is not in the curve.

Reports empirical detection rate (fraction of replicates with p < alpha), 95%
Wilson score interval, and median observed effect size (Hedges' g or PERMANOVA R^2) for
every declared per-group sample size, with explicit seed.

Data only: never recommends a sample size or declares a study underpowered/adequate.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .choices import POWER_ALPHA_TESTS as ALPHA_TESTS
from .choices import POWER_MODES
from .common import (
    column_separator,
    load_distance_matrix,
    read_labeled_tsv,
    round_p,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .compositional import CompositionalRefused, load_feature_table
from .diversity import BETA_METRICS, _pairwise_distance
from .meta_effect import hedges_g
from .workspace import Workspace


class PowerRefused(Exception):
    pass


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)


def _read_metadata(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise PowerRefused(f"arquivo de metadados não encontrado: {path}")
    sep = column_separator(path)
    df = read_labeled_tsv(path, PowerRefused, sep=sep, dtype=str)
    if df.empty or len(df.columns) < 2:
        raise PowerRefused(f"metadados vazios ou inválidos: {path}")
    first_col = df.columns[0]
    df = df.loc[~df[first_col].astype(str).str.strip().str.startswith("#q2:")].copy()
    df[first_col] = df[first_col].astype(str).str.strip()
    df = df.set_index(first_col)
    if df.index.has_duplicates:
        raise PowerRefused("IDs de amostra duplicados nos metadados")
    return df


def _permanova_two_group_fast(
    D2: np.ndarray,
    n1: int,
    n2: int,
    permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Two-group PERMANOVA R^2 and permutation p-value from squared distances, all permutations at once."""
    n = n1 + n2
    ss_total = float(D2.sum()) / (2.0 * n)
    if ss_total <= 1e-15:
        return 0.0, 1.0
    orders = np.vstack([np.arange(n), np.argsort(rng.random((permutations, n)), axis=1)])
    first = np.zeros((permutations + 1, n))
    np.put_along_axis(first, orders[:, :n1], 1.0, axis=1)
    second = 1.0 - first
    ss_within = np.einsum("ij,ij->i", first @ D2, first) / (2.0 * n1)
    ss_within += np.einsum("ij,ij->i", second @ D2, second) / (2.0 * n2)
    r2_obs = max(0.0, 1.0 - float(ss_within[0]) / ss_total)
    # With two groups the F statistic only goes up when the within-group sum goes down
    ge = int(np.sum(ss_within[1:] <= ss_within[0] + 1e-12 * ss_total))
    return r2_obs, float((ge + 1) / (permutations + 1))


def _group_spread(d2: np.ndarray) -> tuple[float, float]:
    """Total variance of one group and the share of it that keeps the directions seen in the pilot.

    The share makes the sum of squared variances over the directions equal to its unbiased estimate
    (Himeno and Yamada 2014; with 3 samples, the version of Srivastava 2005 for normal data).
    """
    n = len(d2)
    row = d2.mean(axis=0)
    gram = -0.5 * (d2 - row[None, :] - row[:, None] + d2.mean())
    total = float(np.trace(gram)) / (n - 1)
    squares = float((gram * gram).sum()) / (n - 1) ** 2
    if total <= 1e-15 or squares <= 1e-30:
        return max(total, 0.0), 1.0
    if n > 3:
        fourth = float((np.diag(gram) ** 2).sum()) / (n - 1)
        unbiased = (n - 1) * ((n - 1) * (n - 2) * squares + total**2 - n * fourth) / (n * (n - 2) * (n - 3))
    else:
        unbiased = (n - 1) ** 2 * (squares - total**2 / (n - 1)) / ((n + 1) * (n - 2))
    return total, float(np.sqrt(min(max(unbiased / squares, 0.0), 1.0)))


class _NewSamples:
    """Draws squared distances between new samples of two groups from the pilot distances."""

    def __init__(self, D2: np.ndarray, n1: int):
        self.D2 = D2
        self.n1 = n1
        self.n2 = len(D2) - n1
        a, b, c = D2[:n1, :n1], D2[n1:, n1:], D2[:n1, n1:]
        # Squared distance between the group centers, as seen and without the part added by sampling
        self.seen = float(c.mean() - a.mean() / 2 - b.mean() / 2)
        pairs = a.sum() / (2 * n1 * (n1 - 1)) + b.sum() / (2 * self.n2 * (self.n2 - 1))
        self.corrected = max(0.0, float(c.mean() - pairs))
        self.keep = min(1.0, math.sqrt(self.corrected / self.seen)) if self.seen > 1e-15 else 0.0
        self.spread = [_group_spread(a), _group_spread(b)]

    def draw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        weights = np.zeros((2 * n, self.n1 + self.n2))
        sizes = (self.n1, self.n2)
        parts = (slice(0, self.n1), slice(self.n1, None))
        own = np.zeros(2 * n)
        for g in (0, 1):
            rows = slice(g * n, (g + 1) * n)
            total, share = self.spread[g]
            mix = rng.standard_normal((n, sizes[g]))
            mix = (mix - mix.mean(axis=1, keepdims=True)) * math.sqrt(share / (sizes[g] - 1))
            weights[rows, parts[g]] = mix + (0.5 + 0.5 * self.keep) / sizes[g]
            weights[rows, parts[1 - g]] = (0.5 - 0.5 * self.keep) / sizes[1 - g]
            own[rows] = (1.0 - share) * total
        gram = -0.5 * weights @ self.D2 @ weights.T
        gram[np.diag_indices(2 * n)] += own
        size = np.diag(gram)
        out = size[:, None] + size[None, :] - 2.0 * gram
        np.fill_diagonal(out, 0.0)
        return out


def run_power(
    ws: Workspace,
    *,
    mode: str,
    metadata_path: Path,
    group_col: str = "diagnosis",
    sizes: list[int],
    alpha_level: float = 0.05,
    replicates: int = 100,
    seed: int = 42,
    # mode == "alpha"
    alpha_table_path: Path | None = None,
    alpha_metric: str = "shannon_mean",
    alpha_test: str = "mannwhitney",
    # mode == "permanova"
    table_path: Path | None = None,
    matrix_path: Path | None = None,
    beta_metric: str = "braycurtis",
    permutations: int = 99,
    samples_as_rows: bool = False,
) -> dict[str, Any]:
    """Run deterministic bootstrap power curve estimation, write atomic outputs + ledger."""
    if mode not in POWER_MODES:
        raise PowerRefused(f"modo inválido: {mode}; aceitos: {', '.join(POWER_MODES)}")
    if not sizes or any(int(s) < 3 for s in sizes):
        raise PowerRefused("todos os tamanhos em --sizes devem ser inteiros >= 3")
    if not (0.0 < alpha_level < 1.0):
        raise PowerRefused("--alpha deve estar entre 0 e 1")
    if replicates < 10 or replicates > 5000:
        raise PowerRefused("--replicates deve estar entre 10 e 5000")

    size_grid = sorted({int(s) for s in sizes})
    meta_df = _read_metadata(metadata_path)
    if group_col not in meta_df.columns:
        raise PowerRefused(f"coluna de grupo ausente nos metadados: {group_col}")

    rng = np.random.default_rng(int(seed))
    sources: dict[str, dict[str, Any]] = {
        "metadata": {"path": str(metadata_path), "sha256": sha256_file(metadata_path)}
    }
    curve_rows: list[dict[str, Any]] = []
    extra_meta: dict[str, Any] = {}

    if mode == "alpha":
        if alpha_test not in ALPHA_TESTS:
            raise PowerRefused(f"--alpha-test inválido: {alpha_test}; aceitos: {', '.join(ALPHA_TESTS)}")
        eff_alpha = alpha_table_path or (ws.metrics_dir / "alpha_samples.tsv")
        if not eff_alpha.is_file():
            raise PowerRefused(f"tabela alfa não encontrada: {eff_alpha}")
        sep = column_separator(eff_alpha)
        adf = read_labeled_tsv(eff_alpha, PowerRefused, sep=sep)
        id_col = adf.columns[0]
        adf[id_col] = adf[id_col].astype(str).str.strip()
        adf = adf.set_index(id_col)
        if alpha_metric not in adf.columns:
            raise PowerRefused(f"métrica alfa ausente na tabela: {alpha_metric}")
        sources["alpha_table"] = {"path": str(eff_alpha), "sha256": sha256_file(eff_alpha)}

        common = [s for s in adf.index if s in meta_df.index]
        vals = pd.to_numeric(adf.loc[common, alpha_metric], errors="coerce")
        grps = meta_df.loc[common, group_col].astype(str).str.strip()
        valid = vals.notna() & grps.notna() & (grps != "") & (grps != "nan")
        vals = vals.loc[valid]
        grps = grps.loc[valid]
        levels = sorted(grps.unique().tolist())
        if len(levels) != 2:
            raise PowerRefused(f"modo alpha exige exatamente 2 níveis em {group_col} (encontrados: {levels})")
        g0, g1 = levels[0], levels[1]
        arr0 = vals.loc[grps == g0].to_numpy(dtype=float)
        arr1 = vals.loc[grps == g1].to_numpy(dtype=float)
        if arr0.size < 3 or arr1.size < 3:
            raise PowerRefused("cada grupo precisa de pelo menos 3 amostras empíricas")

        obs_hg = hedges_g(arr1, arr0)
        extra_meta = {
            "alpha_metric": alpha_metric,
            "alpha_test": alpha_test,
            "groups": [g0, g1],
            "empirical_n": {g0: int(arr0.size), g1: int(arr1.size)},
            "empirical_hedges_g": round(obs_hg[0], 6) if obs_hg else None,
        }

        for n_g in size_grid:
            hits = 0
            effs: list[float] = []
            for _ in range(replicates):
                s0 = rng.choice(arr0, size=n_g, replace=True)
                s1 = rng.choice(arr1, size=n_g, replace=True)
                if alpha_test == "mannwhitney":
                    p = float(stats.mannwhitneyu(s0, s1, alternative="two-sided").pvalue)
                else:
                    if np.std(s0, ddof=1) <= 1e-12 and np.std(s1, ddof=1) <= 1e-12:
                        p = 1.0 if abs(float(np.mean(s1) - np.mean(s0))) <= 1e-12 else 0.0
                    else:
                        p = float(stats.ttest_ind(s0, s1, equal_var=False).pvalue)
                if np.isfinite(p) and p < alpha_level:
                    hits += 1
                hg_rep = hedges_g(s1, s0)
                if hg_rep is not None:
                    effs.append(abs(hg_rep[0]))
            ci_lo, ci_hi = _wilson_ci(hits, replicates)
            curve_rows.append(
                {
                    "n_per_group": n_g,
                    "n_total": 2 * n_g,
                    "replicates": replicates,
                    "detections": hits,
                    "empirical_power": round(hits / float(replicates), 6),
                    "power_ci95_lo": ci_lo,
                    "power_ci95_hi": ci_hi,
                    "effect_metric": "abs_hedges_g",
                    "effect_median": round(float(np.median(effs)), 6) if effs else None,
                    "effect_iqr": round(float(np.percentile(effs, 75) - np.percentile(effs, 25)), 6) if effs else None,
                }
            )
    else:
        if permutations < 19 or permutations > 1999:
            raise PowerRefused("--permutations deve estar entre 19 e 1999 no modo permanova")
        if 1.0 / (permutations + 1) >= alpha_level:
            raise PowerRefused(
                f"com {permutations} permutações o menor p possível é {round_p(1.0 / (permutations + 1), 6)}, "
                f"que não fica abaixo de --alpha {alpha_level}: a curva seria zero em todos os tamanhos"
            )
        if matrix_path is not None:
            if not matrix_path.is_file():
                raise PowerRefused(f"matriz de distância não encontrada: {matrix_path}")
            sep = column_separator(matrix_path)
            dm_df = load_distance_matrix(matrix_path, PowerRefused, sep=sep)
            dm_df.index = dm_df.index.astype(str).str.strip()
            dm_df.columns = [str(c).strip() for c in dm_df.columns]
            sample_ids = list(dm_df.index)
            D_full = dm_df.loc[sample_ids, sample_ids].to_numpy(dtype=float)
            eff_metric = "precomputed"
            sources["matrix"] = {"path": str(matrix_path), "sha256": sha256_file(matrix_path)}
        elif table_path is not None:
            if beta_metric not in BETA_METRICS:
                raise PowerRefused(f"métrica beta inválida: {beta_metric}; aceitas: {', '.join(BETA_METRICS)}")
            try:
                tdf = load_feature_table(table_path, samples_as_rows=samples_as_rows)
            except CompositionalRefused as exc:
                raise PowerRefused(str(exc)) from None
            sample_ids = [str(c) for c in tdf.columns]
            if beta_metric != "aitchison":
                zero = [sid for sid, tot in zip(sample_ids, tdf.sum(axis=0).tolist()) if tot <= 0]
                if zero:
                    raise PowerRefused(
                        f"{beta_metric} indefinido para amostras com total de leituras 0: "
                        f"{', '.join(zero[:10])} ({len(zero)} amostras)"
                    )
            D_full = _pairwise_distance(tdf.to_numpy(dtype=float), beta_metric)
            eff_metric = beta_metric
            sources["table"] = {"path": str(table_path), "sha256": sha256_file(table_path)}
        else:
            raise PowerRefused("modo permanova exige --table ou --matrix")

        id_to_idx = {sid: i for i, sid in enumerate(sample_ids)}
        common = [s for s in sample_ids if s in meta_df.index]
        grps = meta_df.loc[common, group_col].astype(str).str.strip()
        valid = grps.notna() & (grps != "") & (grps != "nan")
        grps = grps.loc[valid]
        levels = sorted(grps.unique().tolist())
        if len(levels) != 2:
            raise PowerRefused(f"modo permanova exige exatamente 2 níveis em {group_col} (encontrados: {levels})")
        g0, g1 = levels[0], levels[1]
        idx0 = np.array([id_to_idx[s] for s in grps.index[grps == g0]], dtype=int)
        idx1 = np.array([id_to_idx[s] for s in grps.index[grps == g1]], dtype=int)
        if idx0.size < 3 or idx1.size < 3:
            raise PowerRefused("cada grupo precisa de pelo menos 3 amostras empíricas")

        obs_idx = np.concatenate([idx0, idx1])
        pilot = D_full[np.ix_(obs_idx, obs_idx)] ** 2
        obs_r2, obs_p = _permanova_two_group_fast(pilot, int(idx0.size), int(idx1.size), permutations, rng)
        source = _NewSamples(pilot, int(idx0.size))
        extra_meta = {
            "beta_metric": eff_metric,
            "permutations": int(permutations),
            "groups": [g0, g1],
            "empirical_n": {g0: int(idx0.size), g1: int(idx1.size)},
            "empirical_R2": round(obs_r2, 6),
            "empirical_p_value": round_p(obs_p, 6),
            "center_sq_distance": round(source.seen, 6),
            "center_sq_distance_corrected": round(source.corrected, 6),
        }

        for n_g in size_grid:
            hits = 0
            r2s: list[float] = []
            for _ in range(replicates):
                r2_rep, p_rep = _permanova_two_group_fast(source.draw(n_g, rng), n_g, n_g, permutations, rng)
                r2s.append(r2_rep)
                if p_rep < alpha_level:
                    hits += 1
            ci_lo, ci_hi = _wilson_ci(hits, replicates)
            curve_rows.append(
                {
                    "n_per_group": n_g,
                    "n_total": 2 * n_g,
                    "replicates": replicates,
                    "detections": hits,
                    "empirical_power": round(hits / float(replicates), 6),
                    "power_ci95_lo": ci_lo,
                    "power_ci95_hi": ci_hi,
                    "effect_metric": "R2",
                    "effect_median": round(float(np.median(r2s)), 6) if r2s else None,
                    "effect_iqr": round(float(np.percentile(r2s, 75) - np.percentile(r2s, 25)), 6) if r2s else None,
                }
            )

    tsv_cols = [
        "n_per_group",
        "n_total",
        "replicates",
        "detections",
        "empirical_power",
        "power_ci95_lo",
        "power_ci95_hi",
        "effect_metric",
        "effect_median",
        "effect_iqr",
    ]
    tsv_lines = ["\t".join(tsv_cols)]
    for row in curve_rows:
        tsv_lines.append("\t".join("" if row.get(c) is None else str(row.get(c)) for c in tsv_cols))
    tsv_path = ws.metrics_dir / "power.tsv"
    tsv_sha = write_text_atomic(tsv_path, "\n".join(tsv_lines) + "\n")

    out_path = ws.metrics_dir / "power.json"
    payload = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "mode": mode,
        "group_col": group_col,
        "alpha_level": float(alpha_level),
        "replicates": int(replicates),
        "seed": int(seed),
        "sizes": size_grid,
        **extra_meta,
        "sources": sources,
        "curve_table": {"path": str(tsv_path), "sha256": tsv_sha},
        "curve": curve_rows,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "power_estimated",
        {
            "run": "power",
            "mode": mode,
            "group_col": group_col,
            "alpha_level": float(alpha_level),
            "replicates": int(replicates),
            "seed": int(seed),
            "sizes": size_grid,
            "sources": sources,
            "curve_table": payload["curve_table"],
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {"output": {"path": str(out_path), "sha256": out_sha}, **payload}
