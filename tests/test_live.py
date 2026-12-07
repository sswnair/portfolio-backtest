"""Tracking the portfolios day by day after the backtest ends."""

import numpy as np
import pandas as pd
import pytest

from portfolio_backtest import data, live, sources
from portfolio_backtest.backtest import Settings, next_weights, run
from portfolio_backtest.data import BENCHMARK_COLUMN, Dataset


def test_last_complete_month():
    assert data.last_complete_month("2026-12-07") == pd.Timestamp("2026-11-30")
    # on a month's last day, that day's close is not known yet
    assert data.last_complete_month("2026-11-30") == pd.Timestamp("2026-10-31")
    assert data.last_complete_month("2027-01-02") == pd.Timestamp("2026-12-31")


def test_next_weights_are_the_ones_run_would_set(sample):
    # Running on every month but the last, next_weights must give exactly
    # the weights and cost that a run on all of them sets for the last month.
    returns, rf = sample.returns, sample.rf
    settings = Settings()
    full = run(returns, rf, settings)
    short = run(returns.iloc[:-1], rf, settings)
    upcoming = next_weights(returns.iloc[:-1], rf, short)
    last = returns.index[-1]
    for s in settings.strategies:
        w, cost = upcoming[s]
        assert w == pytest.approx(full.weights[s].loc[last].to_numpy(), abs=1e-12)
        assert cost == pytest.approx(full.costs.loc[last, s], abs=1e-15)


def two_stock_case():
    """Two stocks and an index over two months held after the start.

    Month-end closes: A 100 -> 110 -> 99, B 50 -> 50 -> 55, index 1000 ->
    1020 -> 1010. One day inside each month: A 105 and B 52 on Oct 15, A 104
    and B 53 on Nov 13.
    """
    days = pd.to_datetime(["2026-09-30", "2026-10-15", "2026-10-30", "2026-11-13", "2026-11-30"])
    closes = pd.DataFrame({"A": [100, 105, 110, 104, 99], "B": [50, 52, 50, 53, 55], BENCHMARK_COLUMN: [1000, 1010, 1020, 1015, 1010]}, index=days, dtype=float)
    months = pd.to_datetime(["2026-10-31", "2026-11-30"])
    weights = pd.DataFrame({"A": [0.6, 0.5], "B": [0.4, 0.5]}, index=months)
    returns = pd.DataFrame({"A": [0.10, -0.10], "B": [0.0, 0.10]}, index=months)
    return closes, weights, returns


class _Result:
    """Just the parts of backtest.Result that track() reads."""

    def __init__(self, weights, costs):
        self.settings = Settings(strategies=("equal_weight",))
        self.weights = {"equal_weight": weights}
        self.costs = pd.DataFrame({"equal_weight": costs}, index=weights.index)


def test_tracking_worked_example(monkeypatch):
    closes, weights, returns = two_stock_case()
    result = _Result(weights, [0.001, 0.0005])
    monkeypatch.setattr(live.backtest, "next_weights", lambda *a, **k: {"equal_weight": (np.array([0.5, 0.5]), 0.0)})
    dataset = Dataset(returns, returns["A"], pd.DataFrame({"RF": [0.0, 0.0]}, index=returns.index), pd.DataFrame(), pd.DataFrame())
    lv = live.track(dataset, closes, result, start="2026-09-30")
    v = lv.path["equal_weight"]
    # Oct 15: 0.999 * (0.6 * 105/100 + 0.4 * 52/50) = 0.999 * 1.046 = 1.044954
    assert v.loc["2026-10-15"] == pytest.approx(0.999 * 1.046)
    # Oct 30: 0.999 * (0.6 * 1.1 + 0.4 * 1.0) = 0.999 * 1.06 = 1.05894
    oct_end = 0.999 * 1.06
    assert v.loc["2026-10-30"] == pytest.approx(oct_end)
    # Nov 13: 1.05894 * 0.9995 * (0.5 * 104/110 + 0.5 * 53/50)
    assert v.loc["2026-11-13"] == pytest.approx(oct_end * 0.9995 * (0.5 * 104 / 110 + 0.5 * 53 / 50))
    # Nov 30: the month's net return is (1 - c)(1 + w'r) - 1 = 0.9995 * 1.0 - 1
    assert v.loc["2026-11-30"] / v.loc["2026-10-30"] - 1 == pytest.approx(0.9995 * (0.5 * 0.9 + 0.5 * 1.1) - 1)
    assert lv.path["S&P 500"].loc["2026-11-30"] == pytest.approx(1.010)
    assert lv.returns["S&P 500"] == pytest.approx(0.010)


def test_the_current_month_uses_next_weights(monkeypatch):
    closes, weights, returns = two_stock_case()
    extra = pd.DataFrame({"A": [100.0], "B": [60.0], BENCHMARK_COLUMN: [1000.0]}, index=pd.to_datetime(["2026-12-04"]))
    closes = pd.concat([closes, extra])
    result = _Result(weights, [0.0, 0.0])
    monkeypatch.setattr(live.backtest, "next_weights", lambda *a, **k: {"equal_weight": (np.array([0.25, 0.75]), 0.002)})
    dataset = Dataset(returns, returns["A"], pd.DataFrame({"RF": [0.0, 0.0]}, index=returns.index), pd.DataFrame(), pd.DataFrame())
    lv = live.track(dataset, closes, result, start="2026-09-30")
    nov_end = lv.path["equal_weight"].loc["2026-11-30"]
    # Dec 4: 0.998 * (0.25 * 100/99 + 0.75 * 60/55)
    assert lv.path["equal_weight"].loc["2026-12-04"] == pytest.approx(nov_end * 0.998 * (0.25 * 100 / 99 + 0.75 * 60 / 55))
    assert lv.month == pd.Timestamp("2026-12-31")
    assert list(lv.holdings["equal_weight"]) == [0.25, 0.75]


def test_a_missing_price_is_an_error(monkeypatch):
    closes, weights, returns = two_stock_case()
    closes.loc["2026-10-15", "B"] = np.nan
    monkeypatch.setattr(live.backtest, "next_weights", lambda *a, **k: {"equal_weight": (np.array([0.5, 0.5]), 0.0)})
    dataset = Dataset(returns, returns["A"], pd.DataFrame({"RF": [0.0, 0.0]}, index=returns.index), pd.DataFrame(), pd.DataFrame())
    with pytest.raises(ValueError):
        live.track(dataset, closes, _Result(weights, [0.0, 0.0]), start="2026-09-30")


def test_the_live_dataset_stops_at_the_last_complete_month(sample, monkeypatch, tmp_path):
    # Made-up prices that grow 1% a month, with a last price on the run day
    # that must not be used, and factors to September 2026.
    tickers = list(sample.universe.loc[sample.universe["chosen"], "ticker"])
    days = pd.bdate_range("2006-12-01", "2026-12-07")

    def fake_prices(names, start, end, cache, refresh):
        assert end == "2026-12-07"
        kept = days[days < pd.Timestamp(end)]
        price = 1.01 ** ((kept - kept[0]).days / 30.4375)
        frame = pd.DataFrame({"Close": price, "Adj Close": price}, index=kept)
        return {name: frame for name in names}

    factor_months = pd.date_range("2007-01-31", "2026-09-30", freq="ME")
    factors = pd.DataFrame(0.001, index=factor_months, columns=[*data.FACTOR_COLUMNS, "RF"])
    monkeypatch.setattr(sources, "prices", fake_prices)
    monkeypatch.setattr(sources, "french_factors", lambda cache, refresh: ("ff5", "mom"))
    monkeypatch.setattr(data, "parse_french_csv", lambda text: factors)
    monkeypatch.setattr(data, "combine_factors", lambda ff5, mom: factors)
    dataset, closes = data.build_live_dataset(tmp_path, today="2026-12-07")
    assert dataset.returns.index[-1] == pd.Timestamp("2026-11-30")
    assert list(dataset.returns.columns) == tickers
    assert closes.index[-1] == pd.Timestamp("2026-12-04")
    assert BENCHMARK_COLUMN in closes.columns
