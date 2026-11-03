"""Least squares with Newey-West standard errors."""

import numpy as np
import pandas as pd
import pytest

from portfolio_backtest.factors import factor_regressions, newey_west_lags, ols_newey_west, regression_table


def test_mean_only_regression_worked_example_without_lags():
    # y = 1, 2, 3, 4 on a constant: b = 2.5, residuals -1.5, -0.5, 0.5, 1.5
    # S = sum e^2 = 2.25 + 0.25 + 0.25 + 2.25 = 5, (X'X)^-1 = 1/4
    # Var(b) = 5 / 16, se = 0.559017
    reg = ols_newey_west([1, 2, 3, 4], np.empty((4, 0)), lags=0)
    assert reg.coef == pytest.approx([2.5])
    assert reg.se == pytest.approx([np.sqrt(5 / 16)])


def test_mean_only_regression_worked_example_with_one_lag():
    # sum e_t e_(t-1) = (-0.5)(-1.5) + (0.5)(-0.5) + (1.5)(0.5) = 0.75 - 0.25 + 0.75 = 1.25
    # Bartlett weight 1 - 1/2 = 0.5, so S = 5 + 0.5 * 2 * 1.25 = 6.25
    # Var(b) = 6.25 / 16, se = 0.625
    reg = ols_newey_west([1, 2, 3, 4], np.empty((4, 0)), lags=1)
    assert reg.se == pytest.approx([0.625])


def test_an_exact_line_is_recovered():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    reg = ols_newey_west(1 + 2 * x, x, lags=1, names=["x"])
    assert reg.coef == pytest.approx([1.0, 2.0])
    assert reg.r2 == pytest.approx(1.0)
    assert reg.names == ["alpha", "x"]


def test_lag_rule_of_thumb():
    # 4 * (200/100)^(2/9) = 4 * 1.1665 = 4.67, so 4; 4 * (36/100)^(2/9) = 3.19, so 3
    assert newey_west_lags(200) == 4
    assert newey_west_lags(36) == 3


def test_newey_west_matches_white_with_zero_lags():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, 2))
    y = 0.5 + x @ [1.0, -0.5] + rng.normal(size=60) * (1 + np.abs(x[:, 0]))
    reg = ols_newey_west(y, x, lags=0)
    xc = np.column_stack([np.ones(60), x])
    e = y - xc @ reg.coef
    inv = np.linalg.inv(xc.T @ xc)
    white = inv @ (xc.T * e**2) @ xc @ inv
    assert reg.se == pytest.approx(np.sqrt(np.diag(white)))


def test_too_few_observations_is_an_error():
    with pytest.raises(ValueError, match="more than"):
        ols_newey_west([1.0, 2.0], [[1.0], [2.0]])


def test_missing_values_are_an_error():
    with pytest.raises(ValueError, match="missing"):
        ols_newey_west([1.0, np.nan, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])


def test_empty_regression_is_an_error():
    with pytest.raises(ValueError):
        ols_newey_west([], np.empty((0, 1)))


def test_factor_regression_recovers_known_loadings():
    rng = np.random.default_rng(2)
    index = pd.date_range("2015-01-31", periods=120, freq="ME")
    factors = pd.DataFrame(rng.normal(0, 0.03, size=(120, 6)), index=index, columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"])
    factors["RF"] = 0.002
    # 0.1% a month of alpha, a market beta of 1 and a size loading of 0.5, no noise
    y = 0.001 + factors["Mkt-RF"] + 0.5 * factors["SMB"] + factors["RF"]
    regs = factor_regressions(pd.DataFrame({"s": y}), factors)
    assert regs["s"].coef == pytest.approx([0.001, 1.0, 0.5, 0, 0, 0, 0], abs=1e-12)
    table = regression_table(regs)
    assert table.loc["s", "alpha"] == pytest.approx(0.012)  # 0.001 * 12
    assert table.loc["s", "months"] == 120


def test_factor_regression_without_common_months_is_an_error():
    factors = pd.DataFrame({"Mkt-RF": [0.0]}, index=pd.to_datetime(["2001-01-31"]))
    with pytest.raises(ValueError, match="no months"):
        factor_regressions(pd.DataFrame({"s": [0.0]}, index=pd.to_datetime(["2020-01-31"])), factors)
