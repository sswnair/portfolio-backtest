"""Why the optimizers struggle: how little the past 36 months say about the next ones."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def forecast_skill(forecasts: pd.DataFrame, returns: pd.DataFrame, horizon: int = 12) -> pd.Series:
    """Spearman rank correlation, across stocks, between each stock's
    estimated mean return at a rebalance and its average return over the
    next `horizon` months.

    forecasts is indexed by the first month the weights are held, so the
    realized window for row t is months t to t + horizon - 1. Rows without a
    full window ahead are left out. A correlation near 0 means the ranking
    of past returns says nothing about the ranking of future ones.
    Source: the information coefficient of Grinold and Kahn (2000),
    Active Portfolio Management, chapter 6.
    """
    rows = {}
    for month in forecasts.index:
        start = returns.index.get_loc(month)
        ahead = returns.iloc[start : start + horizon]
        if len(ahead) < horizon:
            continue
        rho = stats.spearmanr(forecasts.loc[month].to_numpy(), ahead.mean().to_numpy()).statistic
        rows[month] = rho
    return pd.Series(rows, name="rank_correlation", dtype=float)


def mean_t_stats(returns: pd.DataFrame, window: int = 36) -> pd.DataFrame:
    """For each rolling window, each stock's t-statistic for its mean return:
    t = mean / (std / sqrt(window)). Below 2 in absolute value, the window
    cannot tell the mean from zero. Indexed by the window's last month."""
    mean = returns.rolling(window).mean()
    sd = returns.rolling(window).std(ddof=1)
    return (mean / (sd / np.sqrt(window))).dropna(how="all")


def expected_versus_realized(expected: pd.DataFrame, realized: pd.Series, rf: pd.Series) -> dict:
    """Max Sharpe's own forecast of its Sharpe ratio against what it got.

    The forecast at each rebalance is the window's expected monthly excess
    return over its volatility; the average is annualized by sqrt(12). The
    realized figure is the out-of-sample Sharpe ratio of the net returns.
    """
    ex_ante = float((expected["excess_return"] / expected["volatility"]).mean() * np.sqrt(12))
    excess = realized - rf.reindex(realized.index)
    excess = excess.dropna()
    ex_post = float(excess.mean() / excess.std(ddof=1) * np.sqrt(12))
    return {"expected_sharpe": ex_ante, "realized_sharpe": ex_post}
