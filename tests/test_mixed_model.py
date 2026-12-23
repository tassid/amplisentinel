"""The random-intercept fit reaches the maximum of the likelihood, also near a group variance of zero."""

import numpy as np
import pytest
from scipy import stats

from amplisentinel.mixed_model import fit_random_intercept_xy


def _dense_llf(x, y, groups, lam, reml=False):
    """Log-likelihood written with the full n x n covariance matrix, with nothing shared with the module."""
    z = (groups[:, None] == np.unique(groups)[None, :]).astype(float)
    v = np.eye(y.size) + lam * z @ z.T
    vi = np.linalg.inv(v)
    a = x.T @ vi @ x
    r = y - x @ np.linalg.solve(a, x.T @ vi @ y)
    df = y.size - (x.shape[1] if reml else 0)
    s2 = float(r @ vi @ r) / df
    det = np.linalg.slogdet(v)[1] + (np.linalg.slogdet(a)[1] if reml else 0.0)
    return -0.5 * (df * np.log(2 * np.pi * s2) + df + det)


@pytest.mark.parametrize("reml", [False, True])
def test_no_point_of_the_likelihood_is_higher(reml):
    lams = np.r_[0.0, np.exp(np.linspace(-10, 8, 120))]
    for seed in range(25):
        rng = np.random.default_rng(seed)
        groups = np.repeat(np.arange(rng.integers(2, 7)), rng.integers(3, 9))
        x = np.column_stack([np.ones(groups.size), rng.normal(size=groups.size)])
        y = rng.normal(size=groups.size) + rng.choice([0, 0.3, 2.0]) * rng.normal(size=9)[groups]
        fit = fit_random_intercept_xy(x, y, groups, reml=reml)
        lam = fit["random_intercept_var"] / fit["residual_var"]
        assert fit["llf"] == pytest.approx(_dense_llf(x, y, groups, lam, reml), abs=1e-7)
        assert fit["llf"] >= max(_dense_llf(x, y, groups, v, reml) for v in lams) - 1e-7


def test_same_numbers_as_nlme_in_r():
    """Reference: nlme::lme(method = "ML") and a dense grid in R 4.4 on the same 16 values."""
    y = np.array([5.0, 6.3, 7.6, 8.9, 10.2, 11.5, 12.8, 5.1, 6.4, 7.7, 9.0, 10.3, 11.6, 12.9, 5.2, 6.5])
    groups = np.array([i // 2 % 3 for i in range(16)])
    case = np.array([i % 2 for i in range(16)], dtype=float)
    ones = np.ones(16)
    null = fit_random_intercept_xy(ones[:, None], y, groups, reml=False)
    full = fit_random_intercept_xy(np.column_stack([ones, case]), y, groups, reml=False)
    lrt = 2 * (full["llf"] - null["llf"])
    assert lrt == pytest.approx(0.01831884, abs=1e-6)
    assert stats.chi2.sf(lrt, 1) == pytest.approx(0.8923374, abs=1e-5)


def test_refuses_columns_without_a_unique_solution():
    x = np.ones((6, 2))
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        fit_random_intercept_xy(x, np.arange(6.0), np.repeat([0, 1], 3), reml=False)


def test_reml_p_values_use_satterthwaite_degrees_of_freedom():
    """Reference: lmerTest::lmer(y ~ a + b + c + (1 | g)) in R, with a covariate c that is constant in each group."""
    groups = np.repeat(np.arange(4), [3, 5, 2, 6])
    a = np.array([2.04, -2.56, 0.42, -0.57, -0.45, -0.22, -2.02, -0.23, -0.87, 3.32, 0.23, -0.35, -0.28, -0.67, -1.06, -0.39])
    b = np.array([i % 2 for i in range(16)], dtype=float)
    c = np.array([0.5, -1.0, 2.0, 0.0])[groups]
    y = 0.4 * b + a + np.array([1.5, -2.0, 0.5, 3.0])[groups] + np.array([(i * 7 % 5) / 4 for i in range(16)])
    x = np.column_stack([np.ones(16), a, b, c])
    fit = fit_random_intercept_xy(x, y, groups, reml=True)
    assert fit["df"] == pytest.approx([2.03509545, 10.00917182, 10.01150898, 2.03312021], rel=1e-4)
    assert fit["pvals"] == pytest.approx([0.480509810, 9.28075963e-07, 0.267956379, 0.656844777], rel=1e-4)


def test_satterthwaite_is_the_ordinary_t_test_without_group_variance():
    x = np.column_stack([np.ones(12), np.arange(12.0) % 5])
    y = np.array([1.0, 2.5, 0.3, 1.1, 2.2, 0.9, 1.0, 2.4, 0.2, 1.3, 2.1, 0.8])
    fit = fit_random_intercept_xy(x, y, np.arange(12) // 6, reml=True)
    ols = stats.linregress(x[:, 1], y)
    assert fit["random_intercept_var"] == 0.0
    assert fit["df"] == pytest.approx([10.0, 10.0])
    assert fit["pvals"][1] == pytest.approx(ols.pvalue, abs=1e-12)
