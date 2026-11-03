"""Means, sample covariance and Ledoit-Wolf shrinkage."""

import numpy as np
import pytest

from portfolio_backtest.estimate import constant_correlation_target, ledoit_wolf, mean_returns, sample_covariance

RNG = np.random.default_rng(7)


def test_mean_and_sample_covariance_worked_example():
    r = np.array([[0.01, 0.02], [0.03, 0.00], [0.02, 0.04]])
    # means: (0.01 + 0.03 + 0.02) / 3 = 0.02 and (0.02 + 0.00 + 0.04) / 3 = 0.02
    assert mean_returns(r) == pytest.approx([0.02, 0.02])
    # deviations A: -0.01, 0.01, 0.00   B: 0.00, -0.02, 0.02
    # var A = (0.0001 + 0.0001 + 0) / 2 = 0.0001
    # var B = (0 + 0.0004 + 0.0004) / 2 = 0.0004
    # cov   = (0 - 0.0002 + 0) / 2 = -0.0001
    assert sample_covariance(r) == pytest.approx(np.array([[0.0001, -0.0001], [-0.0001, 0.0004]]))


def test_constant_correlation_target_worked_example():
    sd = np.array([1.0, 2.0, 3.0])
    corr = np.array([[1, 0.2, 0.4], [0.2, 1, 0.6], [0.4, 0.6, 1]])
    s = corr * np.outer(sd, sd)
    # average correlation (0.2 + 0.4 + 0.6) / 3 = 0.4
    # F_12 = 0.4 * 1 * 2 = 0.8, F_13 = 0.4 * 1 * 3 = 1.2, F_23 = 0.4 * 2 * 3 = 2.4
    expected = np.array([[1, 0.8, 1.2], [0.8, 4, 2.4], [1.2, 2.4, 9]])
    assert constant_correlation_target(s) == pytest.approx(expected)


def test_with_two_stocks_the_target_is_the_sample_and_nothing_changes():
    # with one correlation, the average correlation is that correlation, so F = S
    r = RNG.normal(0, 0.05, size=(36, 2))
    sigma, delta = ledoit_wolf(r)
    x = r - r.mean(axis=0)
    assert sigma == pytest.approx(x.T @ x / 36)
    assert delta == 0.0


def _reference_intensity(r):
    """The shrinkage intensity written out element by element, as in the
    appendix of Ledoit and Wolf (2004), to check the matrix version."""
    t, n = r.shape
    x = r - r.mean(axis=0)
    s = x.T @ x / t
    sd = np.sqrt(np.diag(s))
    rbar = sum(s[i, j] / (sd[i] * sd[j]) for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    f = np.array([[s[i, i] if i == j else rbar * sd[i] * sd[j] for j in range(n)] for i in range(n)])
    pi = np.array([[np.mean((x[:, i] * x[:, j] - s[i, j]) ** 2) for j in range(n)] for i in range(n)])
    theta = lambda k, i, j: np.mean((x[:, k] ** 2 - s[k, k]) * (x[:, i] * x[:, j] - s[i, j]))  # noqa: E731
    rho = sum(pi[i, i] for i in range(n))
    for i in range(n):
        for j in range(n):
            if i != j:
                rho += rbar / 2 * (np.sqrt(s[j, j] / s[i, i]) * theta(i, i, j) + np.sqrt(s[i, i] / s[j, j]) * theta(j, i, j))
    gamma = np.sum((f - s) ** 2)
    return max(0.0, min(1.0, (pi.sum() - rho) / gamma / t)), f, s


def test_shrinkage_intensity_matches_the_papers_element_by_element_formulas():
    # one common factor with different loadings, so the correlations differ
    r = RNG.normal(0, 0.03, size=(60, 5)) + RNG.normal(0, 0.05, size=(60, 1)) * [0.0, 0.3, 0.6, 1.2, 2.0]
    sigma, delta = ledoit_wolf(r)
    expected, f, s = _reference_intensity(r)
    assert delta == pytest.approx(expected, rel=1e-10)
    assert sigma == pytest.approx(expected * f + (1 - expected) * s)
    assert 0 < delta < 1


def test_shrinkage_makes_a_singular_sample_matrix_invertible():
    # 10 months and 20 stocks: the sample matrix has rank 9 at most
    r = RNG.normal(0, 0.05, size=(10, 20)) + RNG.normal(0, 0.03, size=(10, 1))
    sigma, delta = ledoit_wolf(r)
    assert np.linalg.matrix_rank(sample_covariance(r)) < 20
    assert delta > 0
    assert np.linalg.eigvalsh(sigma).min() > 0


def test_one_stock_is_left_alone():
    r = np.array([[0.01], [0.03], [-0.02]])
    sigma, delta = ledoit_wolf(r)
    assert delta == 0.0
    assert sigma.shape == (1, 1)


@pytest.mark.parametrize("bad", [np.empty((0, 3)), np.array([[0.01, np.nan], [0.02, 0.03]]), np.array([[0.01, 0.02]])])
def test_empty_missing_or_one_month_inputs_are_errors(bad):
    with pytest.raises(ValueError):
        sample_covariance(bad)


def test_a_stock_with_no_variance_is_an_error():
    r = np.array([[0.01, 0.0], [0.03, 0.0], [0.02, 0.0]])
    with pytest.raises(ValueError, match="zero variance"):
        ledoit_wolf(r)
