"""Performance measures, each worked out by hand."""

import numpy as np
import pandas as pd
import pytest

from portfolio_backtest import metrics


def test_cagr_worked_example():
    # 1.1 * 0.9 = 0.99 over two months; 0.99^(12/2) - 1 = 0.941480149401 - 1
    assert metrics.cagr([0.10, -0.10]) == pytest.approx(-0.058519850599)


def test_cagr_of_a_total_loss():
    assert metrics.cagr([0.1, -1.0]) == -1.0


def test_volatility_worked_example():
    # deviations from 0.02: 0, -0.02, 0.02; variance (0 + 0.0004 + 0.0004) / 2 = 0.0004
    # std 0.02, times sqrt(12) = 0.069282
    assert metrics.volatility([0.02, 0.00, 0.04]) == pytest.approx(0.02 * np.sqrt(12))


def test_sharpe_worked_example():
    # mean excess 0.02 over std 0.02 is 1 a month, times sqrt(12) = 3.4641
    assert metrics.sharpe([0.02, 0.00, 0.04], [0, 0, 0]) == pytest.approx(np.sqrt(12))


def test_sharpe_subtracts_the_risk_free_rate():
    # excess returns 0.01, -0.01, 0.03: same spread, mean 0.01, so half the ratio above
    assert metrics.sharpe([0.02, 0.00, 0.04], [0.01, 0.01, 0.01]) == pytest.approx(np.sqrt(12) / 2)


def test_sharpe_with_no_variation_is_nan():
    assert np.isnan(metrics.sharpe([0.01, 0.01], [0.0, 0.0]))


def test_sortino_worked_example():
    # excess returns 0.03, -0.01, 0.02, -0.02: mean 0.005
    # shortfalls 0, -0.01, 0, -0.02: mean square (0.0001 + 0.0004) / 4 = 0.000125
    # monthly downside deviation sqrt(0.000125) = 0.0111803
    # Sortino = 12 * 0.005 / (0.0111803 * sqrt(12)) = 1.549193
    r = [0.03, -0.01, 0.02, -0.02]
    assert metrics.downside_deviation(r, [0] * 4) == pytest.approx(np.sqrt(0.000125) * np.sqrt(12))
    assert metrics.sortino(r, [0] * 4) == pytest.approx(1.549193, abs=1e-6)


def test_sortino_with_no_losses_is_nan():
    assert np.isnan(metrics.sortino([0.01, 0.02], [0, 0]))


def test_max_drawdown_worked_example():
    # wealth 1.1, 0.55, 0.66: the peak 1.1 falls to 0.55, a 50% drawdown
    assert metrics.max_drawdown([0.10, -0.50, 0.20]) == pytest.approx(-0.5)


def test_drawdown_counts_a_fall_in_the_first_month():
    assert metrics.drawdowns([-0.10, 0.05]) == pytest.approx([-0.10, 0.9 * 1.05 - 1])


def test_max_drawdown_without_a_fall_is_zero():
    assert metrics.max_drawdown([0.01, 0.02]) == 0.0


def test_beta_worked_example():
    # the strategy moves exactly twice as much as the benchmark
    assert metrics.beta([0.02, 0.04, 0.06], [0.01, 0.02, 0.03], [0, 0, 0]) == pytest.approx(2.0)


def test_beta_uses_excess_returns():
    # with rf = 0.01 the excess returns are 0.01, 0.03, 0.05 and 0, 0.01, 0.02: beta 2 again
    assert metrics.beta([0.02, 0.04, 0.06], [0.01, 0.02, 0.03], [0.01] * 3) == pytest.approx(2.0)


def test_tracking_error_and_information_ratio_worked_example():
    # active returns 0.01 and 0.03: mean 0.02, std sqrt(0.0002) = 0.0141421
    # TE = 0.0141421 * sqrt(12) = 0.0489898; IR = 12 * 0.02 / 0.0489898 = 4.898979
    r, b = [0.03, 0.05], [0.02, 0.02]
    assert metrics.tracking_error(r, b) == pytest.approx(0.0489898, abs=1e-7)
    assert metrics.information_ratio(r, b) == pytest.approx(4.898979, abs=1e-6)


def test_empty_returns_are_an_error():
    with pytest.raises(ValueError, match="no returns"):
        metrics.cagr([])


def test_missing_returns_are_an_error():
    with pytest.raises(ValueError, match="missing"):
        metrics.volatility([0.01, np.nan, 0.02])


def test_series_of_different_lengths_are_an_error():
    with pytest.raises(ValueError, match="lengths"):
        metrics.tracking_error([0.01, 0.02], [0.01])


def test_summary_has_a_row_per_strategy_and_the_benchmark():
    index = pd.date_range("2020-01-31", periods=4, freq="ME")
    returns = pd.DataFrame({"a": [0.01, -0.02, 0.03, 0.01]}, index=index)
    bench = pd.Series([0.02, -0.01, 0.02, 0.0], index=index)
    rf = pd.Series(0.0, index=index)
    table = metrics.summary(returns, bench, rf, turnover=pd.DataFrame({"a": [0.5, 0.1, 0.1, 0.1]}, index=index))
    assert list(table.index) == ["a", "S&P 500"]
    assert table.loc["S&P 500", "beta"] == pytest.approx(1.0)
    assert table.loc["a", "turnover"] == pytest.approx(0.2 * 12)  # mean 0.2 a month


def test_sector_weights_add_up_by_sector():
    w = pd.DataFrame({"A": [0.2], "B": [0.3], "C": [0.5]})
    sectors = pd.Series({"A": "Energy", "B": "Energy", "C": "Financials"})
    assert metrics.sector_weights(w, sectors).iloc[0].to_dict() == pytest.approx({"Energy": 0.5, "Financials": 0.5})
