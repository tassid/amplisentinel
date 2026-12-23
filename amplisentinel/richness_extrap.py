"""Asymptotic richness estimators, Hill iNEXT curves & species accumulation (`amplisentinel richness-extrap`).

Computes per-sample asymptotic richness estimators from count tables:
- Observed richness (`S_obs`), singletons (`f1`), doubletons (`f2`), `f3`, `f4`.
- Classic `Chao1` (+ SE), bias-corrected `Chao1`, `iChao1` (Chiu et al. 2014),
  `ACE` (Chao & Lee 1992 with configurable `--rare-cutoff`, default 10), and
  Good's coverage (`1 - f1 / N`).
- Pooled coverage-based interpolation and extrapolation curves for Hill numbers
  `q=0` (richness), `q=1` (exponential Shannon), and `q=2` (inverse Simpson)
  following Chao et al. (2014) / Hsieh et al. (2016) up to `--extrap-factor * N`,
  with the same formulas as the R package iNEXT 3 (`size_m` reads drawn from the
  pooled counts; interpolation is exact for the three orders).
- Sample-based species accumulation curve: exact Mao Tau analytical mean plus
  deterministic permutation mean, SD, and 95% quantile interval (`--permutations`,
  `--seed`).

Outputs atomic TSVs (`<prefix>_samples.tsv`, `<prefix>_hill_curve.tsv`,
`<prefix>_accumulation.tsv`), atomic JSON (`<prefix>.json`), and hash-chained
ledger event `richness_extrap_recorded`. Numbers only, no opinions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import digamma, gammaln, xlogy

from .common import (
    require_finite,
    safe_prefix,
    sha256_file,
    utc_iso,
    write_json_atomic,
    write_text_atomic,
)
from .compositional import (
    CompositionalRefused,
    _looks_like_proportions,
    load_feature_table,
)
from .workspace import Workspace


class RichnessExtrapRefused(Exception):
    """Asymptotic richness / extrapolation calculation could not start."""


def _log_comb(n: np.ndarray | float, k: np.ndarray | float) -> np.ndarray:
    """Stable log binomial coefficient log(C(n, k)) for n >= k >= 0."""
    n_arr = np.asarray(n, dtype=float)
    k_arr = np.asarray(k, dtype=float)
    return gammaln(n_arr + 1.0) - gammaln(k_arr + 1.0) - gammaln(n_arr - k_arr + 1.0)


def compute_sample_estimators(counts: np.ndarray, *, rare_cutoff: int = 10) -> dict[str, Any]:
    """Compute Chao1, bias-corrected Chao1, iChao1, ACE, and Good's coverage for one integer vector."""
    x = counts[counts > 0].astype(np.int64)
    n_reads = int(x.sum())
    s_obs = int(x.size)
    if n_reads == 0 or s_obs == 0:
        return {
            "reads": 0,
            "s_obs": 0,
            "f1": 0,
            "f2": 0,
            "f3": 0,
            "f4": 0,
            "goods_coverage": 0.0,
            "chao1": 0.0,
            "chao1_se": 0.0,
            "chao1_bc": 0.0,
            "ichao1": 0.0,
            "ace": 0.0,
            "ace_fallback": False,
        }

    f1 = int(np.sum(x == 1))
    f2 = int(np.sum(x == 2))
    f3 = int(np.sum(x == 3))
    f4 = int(np.sum(x == 4))
    goods = 1.0 - (float(f1) / float(n_reads))

    chao1_bc = float(s_obs) + (float(f1) * float(max(f1 - 1, 0))) / (2.0 * float(f2 + 1))
    if f2 > 0:
        chao1 = float(s_obs) + (float(f1) * float(f1)) / (2.0 * float(f2))
        ratio = float(f1) / float(f2)
        var_c = float(f2) * (0.5 * (ratio ** 2) + (ratio ** 3) + 0.25 * (ratio ** 4))
    else:
        chao1 = chao1_bc
        if f1 > 0:
            var_c = (
                0.5 * float(f1 * (f1 - 1))
                + 0.25 * float(f1) * float((2 * f1 - 1) ** 2)
                - (float(f1) ** 4) / (4.0 * max(chao1_bc, 1.0))
            )
        else:
            var_c = 0.0
    chao1_se = float(np.sqrt(max(var_c, 0.0)))

    # iChao1 (Chiu et al. 2014); without quadrupletons f4 + 1 replaces f4, as in SpadeR
    f4_used = float(f4) if f4 > 0 else 1.0
    ichao1 = chao1 + (float(f3) / (4.0 * f4_used)) * max(
        float(f1) - (float(f2) * float(f3)) / (2.0 * f4_used), 0.0
    )

    # ACE (Chao & Lee 1992)
    rare = x[x <= rare_cutoff]
    s_rare = int(rare.size)
    s_abund = int(s_obs - s_rare)
    n_rare = int(rare.sum())
    ace_fallback = False
    if s_rare == 0:
        ace = float(s_obs)
    else:
        c_ace = 1.0 - (float(f1) / float(n_rare)) if n_rare > 0 else 0.0
        if c_ace <= 1e-12:
            ace = chao1_bc
            ace_fallback = True
        else:
            sum_k = float(np.sum(rare * (rare - 1)))
            if n_rare > 1:
                gamma2 = max(
                    (float(s_rare) / c_ace) * (sum_k / float(n_rare * (n_rare - 1))) - 1.0,
                    0.0,
                )
            else:
                gamma2 = 0.0
            ace = float(s_abund) + (float(s_rare) / c_ace) + (float(f1) / c_ace) * gamma2

    return {
        "reads": n_reads,
        "s_obs": s_obs,
        "f1": f1,
        "f2": f2,
        "f3": f3,
        "f4": f4,
        "goods_coverage": round(goods, 6),
        "chao1": round(chao1, 6),
        "chao1_se": round(chao1_se, 6),
        "chao1_bc": round(chao1_bc, 6),
        "ichao1": round(ichao1, 6),
        "ace": round(ace, 6),
        "ace_fallback": ace_fallback,
    }


def _shannon_chao_asym(x: np.ndarray, n: int, f1: int, f2: int) -> float:
    """Asymptotic Shannon entropy estimator (Chao, Wang & Jost 2013)."""
    if n <= 1:
        return 0.0
    mask = x < n
    h_part = float(np.sum((x[mask] / float(n)) * (digamma(float(n)) - digamma(x[mask].astype(float)))))
    if f1 == 0:
        return h_part
    if f2 > 0:
        a = (2.0 * float(f2)) / (float((n - 1) * f1) + 2.0 * float(f2))
    else:
        a = 2.0 / (float((n - 1) * (f1 - 1)) + 2.0)
    if a >= 1.0:
        return h_part
    # (1-a)^(1-n) * (-log(a) - sum_{r=1}^{n-1} (1-a)^r / r) = sum_{j>=0} (1-a)^(j+1) / (n+j),
    # written as an integral: every term counts for any n and nothing cancels out.
    def integrand(u: float) -> float:
        return np.exp(-u) / (n * a - n * (1.0 - a) * np.expm1(-u / n))

    # The integrand has a corner of width n*a at zero when f2 is much smaller than f1.
    corner = min(n * a, 1.0)
    near, _ = quad(integrand, 0.0, corner, epsabs=0.0, epsrel=1e-12, limit=200)
    middle, _ = quad(lambda t: integrand(np.exp(t)) * np.exp(t), np.log(corner), 0.0, epsabs=0.0, epsrel=1e-12, limit=200) if corner < 1.0 else (0.0, 0.0)
    far, _ = quad(integrand, 1.0, 60.0, epsabs=0.0, epsrel=1e-12, limit=200)
    return h_part + (float(f1) / float(n)) * (1.0 - a) * (near + middle + far)


def _rarefied_shannon(sizes: np.ndarray, freq: np.ndarray, n: int, m: int) -> float:
    """Expected Shannon entropy of ``m`` reads drawn without replacement (Chao et al. 2014).

    ``sizes`` are the distinct counts and ``freq`` how many features have each.
    The number of reads a feature keeps is hypergeometric; terms farther than
    12 standard deviations (plus 40 reads) from its mean are below 1e-30.
    """
    log_cnm = float(_log_comb(n, m))
    share = m / n
    total = 0.0
    for size, times in zip(sizes, freq):
        mean = size * share
        spread = 12.0 * np.sqrt(mean * (1.0 - share)) + 40.0
        k_low = max(1, m - (n - int(size)), int(mean - spread))
        k_high = min(int(size), m, int(mean + spread) + 1)
        if k_low > k_high:
            continue
        k = np.arange(k_low, k_high + 1, dtype=float)
        prob = np.exp(_log_comb(float(size), k) + _log_comb(float(n - size), m - k) - log_cnm)
        total += float(times) * float(np.sum(-(k / m) * np.log(k / m) * prob))
    return max(total, 0.0)


def compute_hill_ie_curve(
    pooled_counts: np.ndarray,
    *,
    steps: int = 10,
    extrap_factor: float = 2.0,
) -> list[dict[str, Any]]:
    """Compute interpolation and extrapolation Hill numbers (q=0, 1, 2) and coverage."""
    x = pooled_counts[pooled_counts > 0].astype(np.int64)
    n = int(x.sum())
    s_obs = int(x.size)
    if n < 2 or s_obs < 1:
        return []

    f1 = int(np.sum(x == 1))
    f2 = int(np.sum(x == 2))
    f0 = (float(n - 1) / float(n)) * (
        (float(f1 * f1) / (2.0 * float(f2))) if f2 > 0 else (float(f1 * max(f1 - 1, 0)) / 2.0)
    )
    a_cov = (float(n) * f0) / (float(n) * f0 + float(f1)) if f1 > 0 else 0.0
    c_obs = 1.0 - (float(f1) / float(n)) * a_cov if f1 > 0 else 1.0

    # Observed Hill numbers
    p = x / float(n)
    h_obs = float(-np.sum(p * np.log(p)))
    q1_obs = float(np.exp(h_obs))
    simpson_sum = float(np.sum(x * (x - 1))) / float(n * (n - 1))
    q2_obs = 1.0 / float(np.sum(p * p))

    # q=1 extrapolation runs from the observed value to the asymptotic one at the
    # rate given by the last rarefaction step, as in iNEXT 3 (Hsieh et al. 2016).
    sizes, freq = np.unique(x, return_counts=True)
    q1_asym = float(np.exp(_shannon_chao_asym(x, n, f1, f2)))
    # One read fewer: a feature with `size` reads loses it with probability size/n.
    entropy_part = -xlogy(sizes / (n - 1), sizes / (n - 1))
    entropy_part_less = -xlogy((sizes - 1) / (n - 1), (sizes - 1) / (n - 1))
    lost = sizes / n
    q1_before = float(np.exp(np.sum(freq * (lost * entropy_part_less + (1.0 - lost) * entropy_part))))
    q1_rate = (q1_obs - q1_before) / (q1_asym - q1_before) if q1_asym > q1_before else 0.0

    # Build grid: interpolation points in [1, n-1], observed n, extrapolation points in (n, extrap_factor*n]
    interp_pts = np.unique(np.round(np.linspace(1, n, steps + 1)).astype(np.int64))
    m_max = max(n, round(float(extrap_factor) * n))
    if m_max > n:
        extrap_pts = np.unique(np.round(np.linspace(n, m_max, steps + 1)).astype(np.int64))
        grid = np.unique(np.concatenate([interp_pts, extrap_pts]))
    else:
        grid = interp_pts

    rows: list[dict[str, Any]] = []
    for m_val in grid:
        m = int(m_val)
        if m == n:
            rows.append(
                {
                    "size_m": m,
                    "method": "observed",
                    "coverage": round(float(np.clip(c_obs, 0.0, 1.0)), 6),
                    "hill_q0": round(float(s_obs), 6),
                    "hill_q1": round(q1_obs, 6),
                    "hill_q2": round(q2_obs, 6),
                }
            )
        elif m < n:
            # Exact rarefaction for q=0
            eligible = x <= (n - m)
            prob_absent = np.zeros_like(x, dtype=float)
            if np.any(eligible):
                prob_absent[eligible] = np.exp(
                    _log_comb(n - x[eligible], m) - float(_log_comb(n, m))
                )
            q0_m = float(np.sum(1.0 - prob_absent))

            # Exact rarefaction for q=2 (Chao et al. 2014 Table 1)
            denom_q2 = (1.0 / float(m)) + (float(m - 1) / float(m)) * simpson_sum
            q2_m = 1.0 / max(denom_q2, 1e-15)

            # Exact coverage at size m (Chao & Jost 2012)
            cov_elig = (n - x) >= m
            if np.any(cov_elig) and m <= n - 1:
                c_m = 1.0 - float(
                    np.sum(
                        (x[cov_elig] / float(n))
                        * np.exp(_log_comb(n - x[cov_elig], m) - float(_log_comb(n - 1, m)))
                    )
                )
            else:
                c_m = 1.0

            # Exact rarefaction for q=1 (Chao et al. 2014 Table 1)
            q1_m = float(np.exp(_rarefied_shannon(sizes, freq, n, m)))

            rows.append(
                {
                    "size_m": m,
                    "method": "interpolated",
                    "coverage": round(float(np.clip(c_m, 0.0, 1.0)), 6),
                    "hill_q0": round(q0_m, 6),
                    "hill_q1": round(q1_m, 6),
                    "hill_q2": round(q2_m, 6),
                }
            )
        else:
            m_star = m - n
            # Extrapolation q=0 (Chao et al. 2014 Table 1)
            if f0 > 1e-12 and f1 > 0:
                base0 = max(1.0 - float(f1) / (float(n) * f0 + float(f1)), 0.0)
                q0_m = float(s_obs) + f0 * (1.0 - (base0 ** m_star))
            else:
                q0_m = float(s_obs)

            # Extrapolation q=1
            q1_m = q1_obs + (q1_asym - q1_obs) * (1.0 - (1.0 - q1_rate) ** m_star)

            # Extrapolation q=2 (exact Chao et al. 2014 Table 1)
            denom_q2 = (1.0 / float(m)) + (float(m - 1) / float(m)) * simpson_sum
            q2_m = 1.0 / max(denom_q2, 1e-15)

            # Extrapolation coverage (Chao & Jost 2012)
            c_m = 1.0 - (float(f1) / float(n)) * (a_cov ** (m_star + 1)) if f1 > 0 else 1.0

            rows.append(
                {
                    "size_m": m,
                    "method": "extrapolated",
                    "coverage": round(float(np.clip(c_m, 0.0, 1.0)), 6),
                    "hill_q0": round(q0_m, 6),
                    "hill_q1": round(q1_m, 6),
                    "hill_q2": round(q2_m, 6),
                }
            )

    return rows


def compute_accumulation_curve(
    presence: np.ndarray,
    *,
    permutations: int = 199,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compute sample-based species accumulation curve (Mao Tau + permutation CI).

    ``presence`` is a boolean array of shape (n_features, n_samples).
    """
    _n_features, n_samples = presence.shape
    incidences = presence.sum(axis=1).astype(np.int64)
    present_inc = incidences[incidences > 0]
    s_total = int(present_inc.size)
    if n_samples < 1:
        return []

    # Exact Mao Tau analytical mean for k = 1..n_samples
    mao_tau = np.zeros(n_samples, dtype=float)
    for k in range(1, n_samples + 1):
        elig = (n_samples - present_inc) >= k
        absent = np.zeros(s_total, dtype=float)
        if np.any(elig):
            absent[elig] = np.exp(
                _log_comb(n_samples - present_inc[elig], k) - float(_log_comb(n_samples, k))
            )
        mao_tau[k - 1] = float(s_total) - float(np.sum(absent))

    # Deterministic random sample-order permutations
    rng = np.random.default_rng(int(seed))
    curves = np.empty((permutations, n_samples), dtype=float)
    # Transpose once to (n_samples, n_features) for contiguous row indexing
    pres_t = presence.T
    for rep in range(permutations):
        order = rng.permutation(n_samples)
        ordered = pres_t[order]
        cum_present = np.maximum.accumulate(ordered, axis=0)
        curves[rep] = cum_present.sum(axis=1)

    means = curves.mean(axis=0)
    sds = curves.std(axis=0, ddof=1) if permutations > 1 else np.zeros(n_samples, dtype=float)
    q_low = np.quantile(curves, 0.025, axis=0)
    q_high = np.quantile(curves, 0.975, axis=0)

    return [
        {
            "n_samples": k + 1,
            "mao_tau_mean": round(float(mao_tau[k]), 6),
            "perm_mean": round(float(means[k]), 6),
            "perm_sd": round(float(sds[k]), 6),
            "ci95_low": round(float(q_low[k]), 6),
            "ci95_high": round(float(q_high[k]), 6),
        }
        for k in range(n_samples)
    ]


def _summary_stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0:
        return {"min": 0.0, "q25": 0.0, "median": 0.0, "q75": 0.0, "max": 0.0}
    q0, q25, q50, q75, q100 = np.quantile(arr, [0.0, 0.25, 0.5, 0.75, 1.0])
    return {
        "min": round(float(q0), 6),
        "q25": round(float(q25), 6),
        "median": round(float(q50), 6),
        "q75": round(float(q75), 6),
        "max": round(float(q100), 6),
    }


def run_richness_extrap(
    ws: Workspace,
    *,
    table_path: Path,
    rare_cutoff: int = 10,
    steps: int = 10,
    extrap_factor: float = 2.0,
    permutations: int = 199,
    seed: int = 42,
    samples_as_rows: bool = False,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Run asymptotic richness, Hill iNEXT curves, and species accumulation; log to ledger."""
    prefix = safe_prefix(prefix, RichnessExtrapRefused)
    require_finite(RichnessExtrapRefused, extrap_factor=extrap_factor)
    if not isinstance(rare_cutoff, int) or isinstance(rare_cutoff, bool) or rare_cutoff < 2:
        raise RichnessExtrapRefused("rare_cutoff precisa ser inteiro >= 2")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 2:
        raise RichnessExtrapRefused("steps precisa ser inteiro >= 2")
    if extrap_factor < 1.0:
        raise RichnessExtrapRefused("extrap_factor precisa ser >= 1.0")
    if not isinstance(permutations, int) or isinstance(permutations, bool) or permutations < 19:
        raise RichnessExtrapRefused("permutations precisa ser inteiro >= 19")

    try:
        counts_df = load_feature_table(table_path, samples_as_rows=samples_as_rows)
    except CompositionalRefused as exc:
        raise RichnessExtrapRefused(str(exc)) from None

    mat = counts_df.to_numpy(dtype=float)
    if _looks_like_proportions(mat):
        raise RichnessExtrapRefused(
            "tabela aparenta estar em abundância relativa; estimadores assintóticos Chao1/ACE exigem contagens inteiras"
        )
    if np.any(np.abs(mat - np.round(mat)) > 1e-6):
        raise RichnessExtrapRefused(
            "tabela contém valores fracionários; estimadores Chao1/ACE/iChao1 exigem contagens inteiras"
        )

    int_mat = np.round(mat).astype(np.int64)
    sample_ids = list(counts_df.columns)
    n_features, n_samples = int_mat.shape
    if n_samples < 2:
        raise RichnessExtrapRefused("richness-extrap exige pelo menos 2 amostras")
    if int(int_mat.sum()) == 0:
        raise RichnessExtrapRefused("tabela contém zero leituras no total")

    sample_rows: list[dict[str, Any]] = []
    for j, sid in enumerate(sample_ids):
        est = compute_sample_estimators(int_mat[:, j], rare_cutoff=rare_cutoff)
        sample_rows.append({"sample_id": sid, **est})

    pooled_counts = int_mat.sum(axis=1)
    pooled_est = compute_sample_estimators(pooled_counts, rare_cutoff=rare_cutoff)
    hill_rows = compute_hill_ie_curve(pooled_counts, steps=steps, extrap_factor=extrap_factor)
    accum_rows = compute_accumulation_curve(int_mat > 0, permutations=permutations, seed=seed)

    out_pfx = prefix or "richness_extrap"
    samples_path = ws.metrics_dir / f"{out_pfx}_samples.tsv"
    hill_path = ws.metrics_dir / f"{out_pfx}_hill_curve.tsv"
    accum_path = ws.metrics_dir / f"{out_pfx}_accumulation.tsv"

    samples_sha = write_text_atomic(samples_path, pd.DataFrame(sample_rows).to_csv(sep="\t", index=False))
    hill_sha = write_text_atomic(hill_path, pd.DataFrame(hill_rows).to_csv(sep="\t", index=False))
    accum_sha = write_text_atomic(accum_path, pd.DataFrame(accum_rows).to_csv(sep="\t", index=False))

    sources = {"table": {"path": str(table_path), "sha256": sha256_file(table_path)}}
    artifacts = {
        "samples_table": {"path": str(samples_path), "sha256": samples_sha},
        "hill_curve_table": {"path": str(hill_path), "sha256": hill_sha},
        "accumulation_table": {"path": str(accum_path), "sha256": accum_sha},
    }

    out_path = ws.metrics_dir / f"{out_pfx}.json"
    payload: dict[str, Any] = {
        "workspace": ws.name,
        "generated_at": utc_iso(),
        "prefix": out_pfx,
        "method": "asymptotic_richness_hill_accumulation",
        "samples_count": n_samples,
        "features_total": n_features,
        "features_observed_pooled": int(pooled_est["s_obs"]),
        "rare_cutoff": int(rare_cutoff),
        "steps": int(steps),
        "extrap_factor": float(extrap_factor),
        "permutations": int(permutations),
        "seed": int(seed),
        "pooled": pooled_est,
        "per_sample_summary": {
            "s_obs": _summary_stats([float(r["s_obs"]) for r in sample_rows]),
            "chao1": _summary_stats([float(r["chao1"]) for r in sample_rows]),
            "ichao1": _summary_stats([float(r["ichao1"]) for r in sample_rows]),
            "ace": _summary_stats([float(r["ace"]) for r in sample_rows]),
            "goods_coverage": _summary_stats([float(r["goods_coverage"]) for r in sample_rows]),
        },
        "hill_curve_points": len(hill_rows),
        "hill_observed": next((r for r in hill_rows if r["method"] == "observed"), None),
        "hill_extrap_end": hill_rows[-1] if hill_rows else None,
        "accumulation_end": accum_rows[-1] if accum_rows else None,
        "sources": sources,
        "artifacts": artifacts,
    }
    out_sha = write_json_atomic(out_path, payload)

    ws.ledger.append(
        "richness_extrap_recorded",
        {
            "run": out_pfx,
            "samples_count": n_samples,
            "features_total": n_features,
            "features_observed_pooled": int(pooled_est["s_obs"]),
            "pooled_chao1": pooled_est["chao1"],
            "pooled_ichao1": pooled_est["ichao1"],
            "pooled_ace": pooled_est["ace"],
            "pooled_goods_coverage": pooled_est["goods_coverage"],
            "rare_cutoff": int(rare_cutoff),
            "steps": int(steps),
            "extrap_factor": float(extrap_factor),
            "permutations": int(permutations),
            "seed": int(seed),
            "sources": sources,
            "artifacts": artifacts,
            "output": {"path": str(out_path), "sha256": out_sha},
        },
    )
    return {
        "output": {"path": str(out_path), "sha256": out_sha},
        **payload,
    }
