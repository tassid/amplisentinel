"""Random-intercept linear mixed model, by maximum likelihood (ML) or restricted maximum likelihood (REML).

Models ``y = X beta + Z u + eps`` with ``u ~ N(0, s_u^2 I)`` and ``eps ~ N(0, s_e^2 I)``. With one random
intercept the likelihood depends on one number only, ``lam = s_u^2 / s_e^2 >= 0``. It is evaluated on a grid
from 0 to e^22 and then refined around the best point, so that the search does not stop at a point that is
not the maximum, as a gradient search from one start can (statsmodels ``MixedLM`` does, mostly near ``lam = 0``).

The p-value of a coefficient is from the normal distribution for ML. For REML it is from the t distribution with
Satterthwaite degrees of freedom, as ``lmerTest`` in R: with few samples or groups the normal gives p too small.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import optimize, stats

_LOG_LAM = np.linspace(-14.0, 22.0, 37)


def _satterthwaite_df(
    lam: float, res_var: float, chol_inv: np.ndarray, xg: np.ndarray, n_g: np.ndarray, resid_g: np.ndarray, df: int
) -> np.ndarray:
    """Degrees of freedom of each coefficient: ``2 v^2 / (g' A g)``.

    ``v`` is the variance of the coefficient, ``g`` its gradient over ``(theta, sigma)`` with
    ``theta = sqrt(lam)``, and ``A`` twice the inverse of the Hessian of the REML deviance, all exact.
    ``resid_g`` is the sum of ``y - X beta`` by group.
    """
    d = 1.0 + lam * n_g
    w1, w2 = d**-2, -2.0 * n_g * d**-3  # derivatives of lam / (1 + lam n) over lam
    c = chol_inv.T @ chol_inv
    b1, b2 = (xg.T * w1) @ xg, (xg.T * w2) @ xg
    c1 = c @ b1 @ c
    wr = w1 * resid_g
    q1 = -float(wr @ resid_g)
    q2 = -float((w2 * resid_g) @ resid_g) - 2.0 * float((xg.T @ wr) @ c @ (xg.T @ wr))
    l1 = float(np.sum(n_g / d)) - float(np.trace(c @ b1))
    l2 = -float(np.sum((n_g / d) ** 2)) - float(np.trace(c @ b2)) - float(np.trace(c1 @ b1))
    theta, sigma = float(np.sqrt(lam)), float(np.sqrt(res_var))
    h_tt = 4.0 * lam * (l2 + q2 / res_var) + 2.0 * (l1 + q1 / res_var)
    h_ts = -2.0 * (2.0 * theta * q1) / sigma**3
    values, vectors = np.linalg.eigh(np.array([[h_tt, h_ts], [h_ts, 4.0 * df / res_var]]))
    keep = values > 1e-8
    v = res_var * np.diag(c)
    grad = np.vstack([res_var * np.diag(c1) * 2.0 * theta, 2.0 * v / sigma])
    var_v = 2.0 * np.sum((vectors[:, keep].T @ grad) ** 2 / values[keep, None], axis=0)
    return 2.0 * v * v / var_v


def fit_random_intercept(
    xtx: np.ndarray, xg: np.ndarray, n_g: np.ndarray, xty: np.ndarray, yg: np.ndarray, yty: float, *, reml: bool
) -> dict[str, Any]:
    """Fit from the sums: ``X'X``, ``X`` and ``y`` summed by group, group sizes, ``X'y`` and ``y'y``.

    ``V(lam)^-1 = I - Z diag(lam / (1 + lam n_g)) Z'`` makes each evaluation O(G p^2 + p^3). Raises
    ``ValueError`` or ``LinAlgError`` when the model has no unique solution.
    """
    n = int(np.sum(n_g))
    p = int(xtx.shape[0])
    df = n - p if reml else n
    if n - p < 1:
        raise ValueError("insufficient degrees of freedom")

    def solve(lam: float) -> tuple[float, np.ndarray, np.ndarray, float]:
        w = lam / (1.0 + lam * n_g)
        chol = np.linalg.cholesky(xtx - (xg.T * w) @ xg)
        half = np.linalg.solve(chol, xty - xg.T @ (w * yg))
        quad = yty - float(np.sum(w * yg * yg)) - float(half @ half)
        if not np.isfinite(quad) or quad <= 1e-30:
            raise ValueError("singular or degenerate fit")
        logdet = float(np.sum(np.log1p(lam * n_g)))
        if reml:
            logdet += 2.0 * float(np.sum(np.log(np.diag(chol))))
        llf = -0.5 * (df * float(np.log(2.0 * np.pi * quad / df)) + df + logdet)
        return llf, half, chol, quad

    def cost(log_lam: float) -> float:
        try:
            return -solve(float(np.exp(log_lam)))[0]
        except (np.linalg.LinAlgError, ValueError):
            return float("inf")

    def grid_costs() -> np.ndarray:
        """`cost` for the whole grid in one call of each matrix function."""
        lam = np.exp(_LOG_LAM)[:, None]
        w = lam / (1.0 + lam * n_g)
        chol = np.linalg.cholesky(xtx - np.einsum("lg,gi,gj->lij", w, xg, xg))
        half = np.linalg.solve(chol, (xty - (w * yg) @ xg)[..., None])[..., 0]
        quad = yty - w @ (yg * yg) - np.sum(half * half, axis=1)
        logdet = np.sum(np.log1p(lam * n_g), axis=1)
        if reml:
            logdet = logdet + 2.0 * np.sum(np.log(np.diagonal(chol, axis1=1, axis2=2)), axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            costs = 0.5 * (df * np.log(2.0 * np.pi * quad / df) + df + logdet)
        return np.where(quad > 1e-30, costs, np.inf)

    best_lam, best_cost = 0.0, -solve(0.0)[0]
    try:
        costs = grid_costs()
    except np.linalg.LinAlgError:
        costs = np.array([cost(t) for t in _LOG_LAM])
    i = int(np.argmin(costs))
    if np.isfinite(costs[i]):
        lo, hi = _LOG_LAM[max(i - 1, 0)], _LOG_LAM[min(i + 1, _LOG_LAM.size - 1)]
        res = optimize.minimize_scalar(cost, bounds=(lo, hi), method="bounded", options={"xatol": 1e-7})
        if res.fun < best_cost - 1e-10:
            best_lam = float(np.exp(res.x))

    llf, half, chol, quad = solve(best_lam)
    betas = np.linalg.solve(chol.T, half)
    res_var = quad / df
    re_var = best_lam * res_var
    chol_inv = np.linalg.solve(chol, np.eye(p))
    se = np.sqrt(res_var * np.sum(chol_inv * chol_inv, axis=0))
    if not (np.all(np.isfinite(betas)) and np.all(np.isfinite(se)) and np.all(se > 0.0) and np.isfinite(re_var)):
        raise ValueError("non-finite estimates")
    z = betas / se
    if reml:
        dfs = _satterthwaite_df(best_lam, res_var, chol_inv, xg, n_g, yg - xg @ betas, df)
        if not np.all(np.isfinite(dfs)):
            raise ValueError("non-finite degrees of freedom")
        pvals = 2.0 * stats.t.sf(np.abs(z), dfs)
    else:
        dfs = None
        pvals = 2.0 * stats.norm.sf(np.abs(z))
    return {
        "llf": llf,
        "betas": betas,
        "se": se,
        "stats": z,
        "df": dfs,
        "pvals": np.clip(pvals, 0.0, 1.0),
        "random_intercept_var": re_var,
        "residual_var": res_var,
        "icc": re_var / (re_var + res_var),
    }


def fit_random_intercept_xy(x: np.ndarray, y: np.ndarray, groups: np.ndarray, *, reml: bool) -> dict[str, Any]:
    """The same fit from the design matrix, the response and the group of each row."""
    _, codes = np.unique(groups, return_inverse=True)
    n_g = np.bincount(codes).astype(float)
    xg = np.zeros((n_g.size, x.shape[1]))
    np.add.at(xg, codes, x)
    yg = np.bincount(codes, weights=y)
    return fit_random_intercept(x.T @ x, xg, n_g, x.T @ y, yg, float(y @ y), reml=reml)
