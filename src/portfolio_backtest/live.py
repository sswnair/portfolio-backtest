"""The four portfolios tracked day by day since the published backtest ended.

The backtest in the README and the first report runs to September 2026.
From the close on September 30, 2026 (LIVE_START) the same rules keep
running on new data: at each month end every strategy sets new weights from
the last 36 months, pays its trading cost, and holds the weights while they
drift with prices through the month.

Value of 1 invested at the close on LIVE_START, on day t of month m:

    V_t = V_(m-1) * (1 - c_m) * sum_i w_i,m * P_i,t / P_i,(m-1)

    w_i,m     the weights set at the end of month m-1 (backtest.run for a
              complete month, backtest.next_weights for the current one)
    c_m       the cost of trading to them, a fraction of value
    P_i,t     stock i's adjusted close on day t; P_i,(m-1) its last close
              of month m-1
    V_(m-1)   the portfolio's value at the last close of month m-1

At a month end this gives exactly the backtest's net monthly return,
(1 - c)(1 + w'r) - 1. The S&P 500 is its total return index over the same
days. Adjusted closes come from Yahoo Finance, which revises them for every
new dividend, so a day's values can move slightly after the stock goes ex.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from . import backtest
from .data import BENCHMARK_COLUMN, Dataset

LIVE_START = pd.Timestamp("2026-09-30")


@dataclasses.dataclass
class Live:
    start: pd.Timestamp
    end: pd.Timestamp
    path: pd.DataFrame       # value of 1 by trading day, one column per strategy and "S&P 500"
    holdings: pd.DataFrame   # the current month's weights, stocks x strategies
    month: pd.Timestamp      # the month the holdings are for

    @property
    def returns(self) -> pd.Series:
        """Return since the start, by strategy and for the S&P 500."""
        return self.path.iloc[-1] - 1.0


def month_weights(result: backtest.Result, upcoming: dict, month: pd.Timestamp, strategy: str) -> tuple[np.ndarray, float]:
    """The weights and cost for a month: from the backtest if it holds that
    month, otherwise the weights set for the month after its last."""
    weights = result.weights[strategy]
    if month in weights.index:
        return weights.loc[month].to_numpy(), float(result.costs.loc[month, strategy])
    if month == weights.index[-1] + pd.offsets.MonthEnd(1):
        return upcoming[strategy]
    raise ValueError(f"no weights for {month:%b %Y}")


def track(dataset: Dataset, closes: pd.DataFrame, result: backtest.Result, start=LIVE_START) -> Live:
    """Every strategy and the S&P 500 from the close on `start` to the last
    close in `closes`."""
    start = pd.Timestamp(start)
    closes = closes.sort_index()
    known = closes.index[closes.index <= start]
    if known.empty:
        raise ValueError(f"no prices on or before {start:%Y-%m-%d}")
    base = known[-1]
    end = closes.index[-1]
    if end <= base:
        raise ValueError(f"no prices after {start:%Y-%m-%d}")
    tickers = list(result.weights[result.settings.strategies[0]].columns)
    missing = [t for t in [*tickers, BENCHMARK_COLUMN] if t not in closes.columns]
    if missing:
        raise ValueError(f"no daily prices for {', '.join(missing)}")
    if closes.loc[base:, tickers].isna().any().any():
        raise ValueError("a daily price is missing since the start")

    upcoming = backtest.next_weights(dataset.returns, dataset.rf, result)
    first = base + pd.offsets.MonthEnd(0) + pd.offsets.MonthEnd(1)
    months = pd.date_range(first, end + pd.offsets.MonthEnd(0), freq="ME")
    path = {}
    for s in result.settings.strategies:
        value, values = 1.0, {base: 1.0}
        for month in months:
            w, cost = month_weights(result, upcoming, month, s)
            prior = closes.index[closes.index <= month - pd.offsets.MonthEnd(1)]
            p0 = closes.loc[prior[-1], tickers].to_numpy(dtype=float)
            days = closes.index[(closes.index > prior[-1]) & (closes.index <= month)]
            if days.empty:
                continue
            relative = closes.loc[days, tickers].to_numpy(dtype=float) / p0
            series = value * (1 - cost) * (relative @ w)
            values.update(zip(days, series))
            value = float(series[-1])
        path[s] = pd.Series(values)
    bench = closes.loc[base:, BENCHMARK_COLUMN]
    path["S&P 500"] = bench / bench.iloc[0]
    frame = pd.DataFrame(path).sort_index()
    frame.index.name = "date"

    current = months[-1]
    holdings = pd.DataFrame({s: month_weights(result, upcoming, current, s)[0] for s in result.settings.strategies}, index=tickers)
    holdings.index.name = "ticker"
    return Live(start=base, end=end, path=frame, holdings=holdings, month=current)
