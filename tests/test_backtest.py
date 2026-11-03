"""Drift, costs and the monthly loop."""

import numpy as np
import pandas as pd
import pytest

from portfolio_backtest.backtest import Settings, drift, hindsight, net_return, run, trading_cost


def test_drift_worked_example():
    # 0.5 * 1.1 = 0.55 and 0.5 * 0.9 = 0.45, the portfolio is flat
    assert drift([0.5, 0.5], [0.10, -0.10]) == pytest.approx([0.55, 0.45])


def test_drift_when_the_portfolio_grows():
    # 0.6 * 1.2 = 0.72 and 0.4 * 1.0 = 0.40, total 1.12
    assert drift([0.6, 0.4], [0.20, 0.0]) == pytest.approx([0.72 / 1.12, 0.40 / 1.12])


def test_trading_cost_worked_example():
    # |0.6 - 0.5| + |0.4 - 0.5| = 0.2 traded, at 10bp is 0.0002
    assert trading_cost([0.6, 0.4], [0.5, 0.5], 0.001) == pytest.approx(0.0002)


def test_net_return_worked_example():
    # (1 - 0.0002) * 1.02 - 1 = 0.019796
    assert net_return(0.02, 0.0002) == pytest.approx(0.019796)


def _two_stocks():
    index = pd.date_range("2020-01-31", periods=4, freq="ME")
    returns = pd.DataFrame({"A": [0.01, 0.03, 0.10, 0.02], "B": [0.02, 0.00, -0.10, 0.04]}, index=index)
    return returns, pd.Series(0.0, index=index)


def test_backtest_worked_example():
    returns, rf = _two_stocks()
    result = run(returns, rf, Settings(window=2, cap=1.0, cost_bp=10, shrink=False, strategies=("equal_weight",)))
    # March: buy 50/50 from cash, 1.0 traded, cost 0.001; gross 0.5*0.10 + 0.5*(-0.10) = 0
    #        net (1 - 0.001) * 1 - 1 = -0.001; weights drift to 0.55 / 0.45
    # April: back to 50/50, 0.05 + 0.05 = 0.1 traded, cost 0.0001; gross 0.5*0.02 + 0.5*0.04 = 0.03
    #        net 0.9999 * 1.03 - 1 = 0.029897
    assert list(result.returns.index) == list(returns.index[2:])
    assert result.returns["equal_weight"].to_list() == pytest.approx([-0.001, 0.029897])
    assert result.gross["equal_weight"].to_list() == pytest.approx([0.0, 0.03])
    assert result.turnover["equal_weight"].to_list() == pytest.approx([0.5, 0.05])
    assert result.costs["equal_weight"].to_list() == pytest.approx([0.001, 0.0001])


def test_backtest_without_costs_has_equal_net_and_gross():
    returns, rf = _two_stocks()
    result = run(returns, rf, Settings(window=2, cap=1.0, cost_bp=0, shrink=False, strategies=("equal_weight",)))
    pd.testing.assert_frame_equal(result.returns, result.gross)


def test_backtest_uses_only_past_data():
    # changing the last month's returns must not change the weights held in it
    rng = np.random.default_rng(11)
    index = pd.date_range("2015-01-31", periods=40, freq="ME")
    returns = pd.DataFrame(rng.normal(0.01, 0.05, size=(40, 12)), index=index, columns=list("ABCDEFGHIJKL"))
    rf = pd.Series(0.001, index=index)
    base = run(returns, rf, Settings(window=36, cap=0.2))
    changed = returns.copy()
    changed.iloc[-1] = 0.5
    other = run(changed, rf, Settings(window=36, cap=0.2))
    for s in base.weights:
        pd.testing.assert_frame_equal(base.weights[s], other.weights[s])
    assert len(base.returns) == 4


def test_backtest_start_date_moves_the_first_month():
    rng = np.random.default_rng(5)
    index = pd.date_range("2015-01-31", periods=40, freq="ME")
    returns = pd.DataFrame(rng.normal(0.01, 0.05, size=(40, 12)), index=index, columns=list("ABCDEFGHIJKL"))
    result = run(returns, pd.Series(0.001, index=index), Settings(cap=0.2), start=pd.Timestamp("2018-03-31"))
    assert result.returns.index[0] == pd.Timestamp("2018-03-31")


def test_backtest_with_too_little_history_is_an_error():
    returns, rf = _two_stocks()
    with pytest.raises(ValueError, match="more than 36"):
        run(returns, rf)


def test_backtest_with_gaps_is_an_error():
    returns, rf = _two_stocks()
    returns.iloc[1, 0] = np.nan
    with pytest.raises(ValueError, match="gaps"):
        run(returns, rf, Settings(window=2))


def test_backtest_without_a_risk_free_rate_is_an_error():
    returns, _ = _two_stocks()
    with pytest.raises(ValueError, match="risk-free"):
        run(returns, pd.Series(dtype=float), Settings(window=2, cap=1.0, shrink=False, strategies=("equal_weight",)))


def test_hindsight_equal_weight_is_the_average_return():
    returns, rf = _two_stocks()
    out = hindsight(returns, rf, Settings(cap=1.0, shrink=False, strategies=("equal_weight",)))
    assert out["equal_weight"].to_list() == pytest.approx([0.015, 0.015, 0.0, 0.03])
