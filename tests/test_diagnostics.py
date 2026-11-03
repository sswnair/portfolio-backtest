"""How well the estimates forecast."""

import numpy as np
import pandas as pd
import pytest

from portfolio_backtest.diagnostics import expected_versus_realized, forecast_skill, mean_t_stats


def _returns():
    index = pd.date_range("2020-01-31", periods=3, freq="ME")
    return pd.DataFrame({"A": [0.03, 0.03, 0.03], "B": [0.02, 0.02, 0.02], "C": [0.01, 0.01, 0.01]}, index=index)


def test_forecast_skill_is_one_for_a_perfect_ranking_and_minus_one_for_the_reverse():
    returns = _returns()
    right = pd.DataFrame({"A": [3.0], "B": [2.0], "C": [1.0]}, index=returns.index[:1])
    wrong = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0]}, index=returns.index[:1])
    assert forecast_skill(right, returns, horizon=3).to_list() == pytest.approx([1.0])
    assert forecast_skill(wrong, returns, horizon=3).to_list() == pytest.approx([-1.0])


def test_forecast_skill_skips_rows_without_a_full_window_ahead():
    returns = _returns()
    forecasts = pd.DataFrame({"A": [3.0, 3.0], "B": [2.0, 2.0], "C": [1.0, 1.0]}, index=returns.index[1:])
    assert forecast_skill(forecasts, returns, horizon=3).empty


def test_mean_t_stat_worked_example():
    # 0.01, 0.03, 0.01, 0.03: mean 0.02, std sqrt(4 * 0.0001 / 3) = 0.011547
    # t = 0.02 / (0.011547 / sqrt(4)) = 3.4641
    index = pd.date_range("2020-01-31", periods=4, freq="ME")
    t = mean_t_stats(pd.DataFrame({"A": [0.01, 0.03, 0.01, 0.03]}, index=index), window=4)
    assert t["A"].to_list() == pytest.approx([np.sqrt(12)])


def test_expected_versus_realized():
    index = pd.date_range("2020-01-31", periods=3, freq="ME")
    expected = pd.DataFrame({"excess_return": [0.01, 0.01, 0.01], "volatility": [0.02, 0.02, 0.02]}, index=index)
    # forecast 0.01 / 0.02 = 0.5 a month, times sqrt(12) = 1.7321
    # realized 0.02, 0.00, 0.04 with rf 0: Sharpe sqrt(12) = 3.4641
    out = expected_versus_realized(expected, pd.Series([0.02, 0.0, 0.04], index=index), pd.Series(0.0, index=index))
    assert out["expected_sharpe"] == pytest.approx(0.5 * np.sqrt(12))
    assert out["realized_sharpe"] == pytest.approx(np.sqrt(12))
