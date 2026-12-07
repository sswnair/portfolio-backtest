"""One full analysis: the backtest, its measures, the factor regressions and
the diagnostics, gathered for the report and the command line."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from . import backtest, diagnostics, factors, metrics
from .data import Dataset, big_moves

BACKTEST_START = pd.Timestamp("2010-01-31")


@dataclasses.dataclass
class Analysis:
    dataset: Dataset
    result: backtest.Result
    months: pd.DatetimeIndex      # months with a risk-free rate, used for every measure
    summary: pd.DataFrame
    regressions: pd.DataFrame
    hindsight: pd.DataFrame       # in-sample summary, for comparison only
    sector_weights: pd.DataFrame  # average weight by sector, one row per strategy
    skill: pd.Series
    mean_t: pd.DataFrame
    max_sharpe_check: dict
    big_moves: pd.DataFrame
    live: object = None           # live.Live when the run tracks the portfolios day by day

    @property
    def returns(self) -> pd.DataFrame:
        """Net strategy returns and the S&P 500 over the measured months."""
        frame = self.result.returns.loc[self.months].copy()
        frame["S&P 500"] = self.dataset.benchmark.loc[self.months]
        return frame


def analyze(dataset: Dataset, settings: backtest.Settings = backtest.Settings(), start: pd.Timestamp = BACKTEST_START) -> Analysis:
    result = backtest.run(dataset.returns, dataset.rf, settings, start)
    months = result.returns.index.intersection(dataset.rf.dropna().index)
    if len(months) < 12:
        raise ValueError("fewer than 12 months have both backtest returns and a risk-free rate")
    rf = dataset.rf.loc[months]
    # The first rebalance buys the whole portfolio from cash. Turnover is
    # reported after that purchase; the costs still include it.
    turnover = result.turnover.loc[months].drop(index=result.turnover.index[0], errors="ignore")
    summary = metrics.summary(result.returns.loc[months], dataset.benchmark, rf, turnover, result.costs.loc[months])

    regs = factors.factor_regressions(result.returns.join(dataset.benchmark.rename("S&P 500")), dataset.factors)
    in_sample = backtest.hindsight(dataset.returns.loc[months], rf, settings)
    hindsight = metrics.summary(in_sample, dataset.benchmark, rf)

    sectors = dataset.sectors
    average = {s: metrics.sector_weights(w.loc[months], sectors).mean() for s, w in result.weights.items()}
    sector_table = pd.DataFrame(average).T.fillna(0.0)
    sector_table.loc["S&P 500 top 20 by value"] = _value_weights(dataset)

    return Analysis(
        dataset=dataset,
        result=result,
        months=months,
        summary=summary,
        regressions=factors.regression_table(regs),
        hindsight=hindsight,
        sector_weights=sector_table[sorted(sector_table.columns, key=lambda c: -sector_table.loc["equal_weight", c])],
        skill=diagnostics.forecast_skill(result.forecasts, dataset.returns),
        mean_t=diagnostics.mean_t_stats(dataset.returns, settings.window).loc[result.returns.index[0] - pd.offsets.MonthEnd(1) : months[-1]],
        max_sharpe_check=diagnostics.expected_versus_realized(result.expected.loc[months], result.returns["max_sharpe"].loc[months], rf)
        if "max_sharpe" in result.returns
        else {},
        big_moves=big_moves(dataset.returns),
    )


def _value_weights(dataset: Dataset) -> pd.Series:
    """Sector weights of the chosen stocks by their SPY holding value on 2009-09-30."""
    chosen = dataset.universe[dataset.universe["chosen"]]
    return chosen.groupby("sector")["value"].sum() / chosen["value"].sum()


def median_abs_t(analysis: Analysis) -> float:
    """The typical size of a 36-month mean return's t-statistic, over every
    stock and window in the backtest."""
    values = np.abs(analysis.mean_t.to_numpy().ravel())
    return float(np.nanmedian(values))
