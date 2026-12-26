"""Firth logistic regression for many yes/no responses that share one design matrix.

Plain logistic regression has no finite estimate when a taxon is present in every sample of a group, or in
none. Firth (1993) adds ``0.5 log det(X' W X)`` to the log-likelihood, and the estimate is always finite.

For each coefficient the p-value is from the penalized likelihood ratio test, and the interval is the set of
values that this test does not refuse at 5% (profile likelihood), as Heinze and Schemper (2002) and the R
package ``logistf``. The coefficient that is held fixed stays in the penalty, as there.

All responses are fitted at the same time: ``X' W X`` of every response is one matrix product.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

CI_LEVEL = 0.95
_MAX_ITER = 500
_MAX_STEP = 5.0
_TOL = 1e-9


class _Model:
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x, self.y = x, y  # samples x coefficients, responses x samples
        self.n, self.k = x.shape
        self.xx = (x[:, :, None] * x[:, None, :]).reshape(self.n, -1)

    def state(self, beta: np.ndarray, rows: np.ndarray):
        """Penalized log-likelihood, its gradient and the information matrix, per response."""
        eta = beta @ self.x.T
        y = self.y[rows]
        prob = 1.0 / (1.0 + np.exp(-np.clip(eta, -500, 500)))
        w = prob * (1.0 - prob)
        info = (w @ self.xx).reshape(-1, self.k, self.k)
        sign, logdet = np.linalg.slogdet(info)
        ok = (sign > 0) & np.isfinite(logdet)
        loglik = np.sum(y * eta - np.logaddexp(0.0, eta), axis=1) + 0.5 * np.where(ok, logdet, 0.0)
        loglik = np.where(ok, loglik, -np.inf)
        inv = np.linalg.inv(np.where(ok[:, None, None], info, np.eye(self.k)))
        leverage = w * (inv.reshape(-1, self.k * self.k) @ self.xx.T)
        score = (y - prob + leverage * (0.5 - prob)) @ self.x
        return loglik, score, info

    def standard_errors(self, beta: np.ndarray, info: np.ndarray) -> np.ndarray:
        """From the information of the data with Firth's extra weights (1 + leverage), as ``logistf``."""
        prob = 1.0 / (1.0 + np.exp(-np.clip(beta @ self.x.T, -500, 500)))
        w = prob * (1.0 - prob)
        leverage = w * (np.linalg.inv(info).reshape(-1, self.k * self.k) @ self.xx.T)
        extended = ((w * (1.0 + leverage)) @ self.xx).reshape(-1, self.k, self.k)
        return np.sqrt(np.diagonal(np.linalg.inv(extended), axis1=1, axis2=2))

    def fit(self, beta: np.ndarray, rows: np.ndarray, fixed: int | None = None):
        """Maximize from ``beta``. ``fixed`` is a coefficient that keeps the value it has in ``beta``.

        The information matrix leaves out the penalty, so when a taxon separates the groups the plain steps
        shrink slowly. Each step is first corrected with the change since the last one (Anderson, one term).
        """
        free = [i for i in range(self.k) if i != fixed]
        beta = beta.copy()
        loglik, score, info = self.state(beta, rows)
        converged, stopped = np.zeros((2, len(rows)), dtype=bool)
        last_step, last_beta = np.full((len(rows), len(free)), np.nan), beta[:, free]
        for _ in range(_MAX_ITER):
            todo = np.flatnonzero(~converged & ~stopped & np.isfinite(loglik))
            if not len(todo):
                break
            step = np.linalg.solve(info[todo][:, free][:, :, free], score[todo][:, free, None])[..., 0]
            step *= np.minimum(1.0, _MAX_STEP / np.maximum(np.abs(step).max(axis=1), 1e-300))[:, None]
            small = np.abs(step).max(axis=1) < _TOL
            converged[todo[small]] = True
            todo, step = todo[~small], step[~small]
            change = step - last_step[todo]
            moved = beta[todo][:, free] - last_beta[todo]
            size = np.sum(change * change, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                first = step - (np.sum(step * change, axis=1) / size)[:, None] * (moved + change)
            good = np.isfinite(first).all(axis=1) & (np.abs(first).max(axis=1, initial=0.0) <= _MAX_STEP)
            first = np.where(good[:, None], first, step)
            last_step[todo], last_beta[todo] = step, beta[todo][:, free]
            for tries in range(40):
                if not len(todo):
                    break
                trial = beta[todo]
                trial[:, free] += first if tries == 0 else step
                new = self.state(trial, rows[todo])
                better = new[0] >= loglik[todo] - 1e-12 * np.maximum(1.0, np.abs(loglik[todo]))
                took = todo[better]
                beta[took], loglik[took], score[took], info[took] = (
                    trial[better], new[0][better], new[1][better], new[2][better])
                todo, step = todo[~better], step[~better] / (1.0 if tries == 0 else 2.0)
            stopped[todo] = True  # no better point at any step: the top, or a failure
            converged[todo] = np.abs(last_step[todo]).max(axis=1, initial=0.0) < 1e-6
        return beta, loglik, score, info, converged


def _limit(model: _Model, beta: np.ndarray, top: np.ndarray, se: np.ndarray, j: int, side: float) -> np.ndarray:
    """Value of coefficient ``j`` on one side where the penalized likelihood falls to the 95% limit."""
    drop = stats.chi2.ppf(CI_LEVEL, 1) / 2.0
    rows = np.arange(len(beta))
    inner, outer = beta[:, j].copy(), np.full(len(beta), side * np.inf)
    at = inner + side * stats.norm.ppf(0.5 + CI_LEVEL / 2.0) * se
    start, out = beta.copy(), np.full(len(beta), np.nan)
    for _ in range(60):
        if not len(rows):
            break
        trial = start[rows]
        trial[:, j] = at[rows]
        fitted, loglik, score, _, ok = model.fit(trial, rows, fixed=j)
        gap = loglik - (top[rows] - drop)  # positive inside the interval
        done = ok & (np.abs(gap) < 1e-9)
        out[rows[done]] = at[rows[done]]
        inside = gap > 0
        inner[rows[inside]] = at[rows[inside]]
        outer[rows[~inside]] = at[rows[~inside]]
        start[rows[ok]] = fitted[ok]
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = at[rows] - gap / score[:, j]
        low, high = np.minimum(inner[rows], outer[rows]), np.maximum(inner[rows], outer[rows])
        middle = np.where(np.isfinite(outer[rows]), (inner[rows] + outer[rows]) / 2.0,
                          at[rows] + side * np.maximum(1.0, np.abs(at[rows] - beta[rows, j])))
        at[rows] = np.where(ok & np.isfinite(newton) & (newton > low) & (newton < high)
                            & (np.abs(newton - at[rows]) < 10.0 * np.maximum(1.0, se[rows])), newton, middle)
        rows = rows[~done & (np.abs(at[rows]) < 1e4)]
    return out


def fit_firth(x: np.ndarray, present: np.ndarray, tested: list[int], *, chunk: int = 512) -> dict[str, np.ndarray]:
    """Fit ``present`` (responses x samples, 0 or 1) on ``x`` (samples x coefficients, the first one of ones).

    Returns arrays of responses x tested coefficients: ``coef``, ``se``, ``chi2``, ``p``, ``low``, ``high``; and ``converged`` per response. What did not converge is NaN.
    """
    # Read totals and yes/no columns are put in the same scale for the steps; the results go back to theirs.
    varies = np.ptp(x, axis=0) > 0
    spread = np.where(varies, x.std(axis=0), 1.0)
    z = (x - np.where(varies, x.mean(axis=0), 0.0)) / spread
    out = {name: np.full((len(present), len(tested)), np.nan) for name in ("coef", "se", "chi2", "p", "low", "high")}
    converged = np.zeros(len(present), dtype=bool)
    for first in range(0, len(present), chunk):
        part = slice(first, first + chunk)
        model = _Model(z, np.asarray(present[part], dtype=float))
        rows = np.arange(len(model.y))
        beta, top, _, info, ok = model.fit(np.zeros((len(rows), z.shape[1])), rows)
        converged[part] = ok
        se = model.standard_errors(beta, info)
        for col, j in enumerate(tested):
            null = beta.copy()
            null[:, j] = 0.0
            _, below, _, _, ok_null = model.fit(null, rows, fixed=j)
            both = ok & ok_null
            chi2 = np.maximum(2.0 * (top - below), 0.0)
            values = {
                "coef": beta[:, j] / spread[j], "se": se[:, j] / spread[j], "chi2": chi2, "p": stats.chi2.sf(chi2, 1),
                "low": _limit(model, beta, top, se[:, j], j, -1.0) / spread[j],
                "high": _limit(model, beta, top, se[:, j], j, 1.0) / spread[j],
            }
            for name, value in values.items():
                out[name][part, col] = np.where(both if name in ("chi2", "p") else ok, value, np.nan)
    return {**out, "converged": converged}
