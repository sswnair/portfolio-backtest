"""Performance measures for monthly returns.

Inputs are monthly returns in decimals. Annualizing assumes 12 months a
year: means are multiplied by 12 and standard deviations by sqrt(12).
Standard deviations use N - 1 in the denominator. Excess returns are over
the one-month Treasury bill rate (Ken French's RF). Results are decimals:
0.12 is 12%.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS = 12


def _arr(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.size == 0:
        raise ValueError("no returns")
    if not np.isfinite(a).all():
        raise ValueError("returns contain missing values")
    return a


def _pair(a, b) -> tuple[np.ndarray, np.ndarray]:
    a, b = _arr(a), _arr(b)
    if a.shape != b.shape:
        raise ValueError("the two series have different lengths")
    return a, b


def wealth(returns) -> np.ndarray:
    """Growth of 1: W_t = prod_{s<=t} (1 + r_s)."""
    return np.cumprod(1 + _arr(returns))


def cagr(returns) -> float:
    """Compound annual growth rate: (prod (1 + r_t))^(12 / T) - 1."""
    r = _arr(returns)
    end = wealth(r)[-1]
    if end <= 0:
        return -1.0
    return end ** (PERIODS / len(r)) - 1


def volatility(returns) -> float:
    """Annualized standard deviation: std(r) * sqrt(12)."""
    r = _arr(returns)
    if len(r) < 2:
        raise ValueError("need at least two months")
    return float(np.std(r, ddof=1) * np.sqrt(PERIODS))


def sharpe(returns, rf) -> float:
    """Annualized Sharpe ratio: mean(r - rf) / std(r - rf) * sqrt(12).

    Source: Sharpe, W. F. (1994), "The Sharpe Ratio", Journal of Portfolio
    Management 21(1). Annualizing by sqrt(12) assumes returns are not
    autocorrelated (Lo, A. W. (2002), "The Statistics of Sharpe Ratios",
    Financial Analysts Journal 58(4)).
    """
    r, f = _pair(returns, rf)
    excess = r - f
    sd = np.std(excess, ddof=1)
    if sd == 0:
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(PERIODS))


def downside_deviation(returns, rf) -> float:
    """Annualized downside deviation below the risk-free rate:
    sqrt((1/T) sum_t min(r_t - rf_t, 0)^2) * sqrt(12). Every month counts in
    T, including the ones above the target."""
    r, f = _pair(returns, rf)
    shortfall = np.minimum(r - f, 0.0)
    return float(np.sqrt(np.mean(shortfall**2)) * np.sqrt(PERIODS))


def sortino(returns, rf) -> float:
    """Annualized Sortino ratio: 12 mean(r - rf) / downside deviation.

    Source: Sortino, F. A. and Price, L. N. (1994), "Performance
    Measurement in a Downside Risk Framework", Journal of Investing 3(3).
    The target is the risk-free rate.
    """
    r, f = _pair(returns, rf)
    dd = downside_deviation(r, f)
    if dd == 0:
        return float("nan")
    return float(PERIODS * np.mean(r - f) / dd)


def drawdowns(returns) -> np.ndarray:
    """D_t = W_t / max_{s<=t} W_s - 1, with W_0 = 1 before the first month."""
    w = np.concatenate([[1.0], wealth(returns)])
    return (w / np.maximum.accumulate(w) - 1)[1:]


def max_drawdown(returns) -> float:
    """The worst fall from a peak, min_t D_t. Negative, or 0 with no fall."""
    return float(drawdowns(returns).min())


def beta(returns, benchmark, rf) -> float:
    """beta = cov(r - rf, b - rf) / var(b - rf), from monthly excess returns."""
    r, b = _pair(returns, benchmark)
    _, f = _pair(returns, rf)
    x, y = b - f, r - f
    var = np.var(x, ddof=1)
    if var == 0:
        return float("nan")
    return float(np.cov(y, x, ddof=1)[0, 1] / var)


def tracking_error(returns, benchmark) -> float:
    """Annualized standard deviation of the active return: std(r - b) * sqrt(12)."""
    r, b = _pair(returns, benchmark)
    return volatility(r - b)


def information_ratio(returns, benchmark) -> float:
    """12 mean(r - b) / tracking error.

    Source: Grinold, R. C. and Kahn, R. N. (2000), Active Portfolio
    Management, 2nd ed., chapter 5. Arithmetic active return.
    """
    r, b = _pair(returns, benchmark)
    te = tracking_error(r, b)
    if te == 0:
        return float("nan")
    return float(PERIODS * np.mean(r - b) / te)


def summary(returns: pd.DataFrame, benchmark: pd.Series, rf: pd.Series, turnover: pd.DataFrame | None = None, costs: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per column of returns, plus one for the benchmark.

    Turnover is the average one-way monthly turnover times 12, and cost the
    average monthly cost times 12, both a fraction of portfolio value a year.
    """
    columns = {**{c: returns[c] for c in returns.columns}, "S&P 500": benchmark.loc[returns.index]}
    f = rf.reindex(returns.index)
    if f.isna().any():
        raise ValueError("risk-free rate missing for some months")
    rows = []
    for name, r in columns.items():
        rows.append(
            {
                "strategy": name,
                "cagr": cagr(r),
                "volatility": volatility(r),
                "sharpe": sharpe(r, f),
                "sortino": sortino(r, f),
                "max_drawdown": max_drawdown(r),
                "beta": beta(r, columns["S&P 500"], f),
                "tracking_error": tracking_error(r, columns["S&P 500"]),
                "information_ratio": information_ratio(r, columns["S&P 500"]) if name != "S&P 500" else float("nan"),
                "turnover": float(turnover[name].mean() * PERIODS) if turnover is not None and name in turnover else float("nan"),
                "cost": float(costs[name].mean() * PERIODS) if costs is not None and name in costs else float("nan"),
            }
        )
    return pd.DataFrame(rows).set_index("strategy")


def sector_weights(weights: pd.DataFrame, sectors: pd.Series) -> pd.DataFrame:
    """Weights added up by sector, one row per month."""
    return weights.T.groupby(sectors.reindex(weights.columns).to_numpy()).sum().T
