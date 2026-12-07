"""The monthly backtest.

At the end of each month t the weights are set from the 36 months that end
with t, and held through month t + 1. So every month's return comes from
weights built only on data from before that month: the test is out of
sample throughout.

Conventions
    Returns are monthly, in decimals, total returns in US dollars.
    Weights drift with prices between rebalances:
        w~_(t+1),i = w_t,i (1 + r_(t+1),i) / (1 + r_p,(t+1))
    Trading cost at a rebalance is the cost rate times the value traded,
    buys plus sells:
        c_t = cost_rate * sum_i |w_t,i - w~_t,i|
    and it is paid out of the portfolio before the next month's return:
        r_net,(t+1) = (1 - c_t)(1 + w_t' r_(t+1)) - 1
    The first rebalance buys the whole portfolio from cash.
    Turnover is reported one way, half the value traded: (1/2) sum_i |w_t,i - w~_t,i|.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from . import estimate, optimize


@dataclasses.dataclass(frozen=True)
class Settings:
    window: int = 36          # months of returns behind each estimate
    cap: float = 0.10         # largest weight in one stock
    cost_bp: float = 10.0     # cost per unit traded, in basis points
    shrink: bool = True       # Ledoit-Wolf covariance, or the plain sample one
    strategies: tuple = optimize.STRATEGIES

    @property
    def cost_rate(self) -> float:
        return self.cost_bp / 10_000


@dataclasses.dataclass
class Result:
    """returns, gross  monthly net and gross returns, one column per strategy
    weights          strategy -> weights set at each rebalance (indexed by the
                     month they are held in)
    turnover, costs  one-way turnover and cost at each rebalance, per strategy
    shrinkage        Ledoit-Wolf intensity at each rebalance
    expected         the estimates behind max Sharpe at each rebalance:
                     expected monthly excess return and volatility of the
                     chosen portfolio
    forecasts        each stock's estimated mean return at each rebalance
    """

    settings: Settings
    returns: pd.DataFrame
    gross: pd.DataFrame
    weights: dict
    turnover: pd.DataFrame
    costs: pd.DataFrame
    shrinkage: pd.Series
    expected: pd.DataFrame
    forecasts: pd.DataFrame


def drift(w, r) -> np.ndarray:
    """Weights at the end of a month in which weights w earned returns r:
    w_i (1 + r_i) / (1 + w' r)."""
    w = np.asarray(w, dtype=float)
    grown = w * (1 + np.asarray(r, dtype=float))
    total = grown.sum()
    if total <= 0:
        raise ValueError("the portfolio lost everything")
    return grown / total


def trading_cost(target, current, cost_rate: float) -> float:
    """c = cost_rate * sum_i |target_i - current_i|, a fraction of portfolio value."""
    return cost_rate * float(np.abs(np.asarray(target) - np.asarray(current)).sum())


def net_return(gross: float, cost: float) -> float:
    """(1 - cost)(1 + gross) - 1: the cost is paid at the start of the month."""
    return (1 - cost) * (1 + gross) - 1


def run(returns: pd.DataFrame, rf: pd.Series, settings: Settings = Settings(), start: pd.Timestamp | None = None) -> Result:
    """Backtests every strategy in settings over returns.

    returns is months x stocks with no gaps; rf is the monthly risk-free
    rate, used as the hurdle for max Sharpe. The first month held is the one
    after the first full estimation window, or start if that is later.
    """
    if returns.isna().any().any():
        raise ValueError("returns have gaps")
    if len(returns) <= settings.window:
        raise ValueError(f"need more than {settings.window} months of returns, got {len(returns)}")
    tickers = list(returns.columns)
    r = returns.to_numpy()
    first = settings.window
    if start is not None:
        first = max(first, int(returns.index.searchsorted(pd.Timestamp(start))))
    months = returns.index[first:]

    current = {s: np.zeros(len(tickers)) for s in settings.strategies}
    out = {key: {s: [] for s in settings.strategies} for key in ("net", "gross", "weights", "turnover", "costs")}
    shrinkage, expected, forecasts = [], [], []

    for k in range(first, len(returns)):
        window = r[k - settings.window : k]
        mu = estimate.mean_returns(window)
        if settings.shrink:
            cov, delta = estimate.ledoit_wolf(window)
        else:
            cov, delta = estimate.sample_covariance(window), 0.0
        rf_window = rf.reindex(returns.index[k - settings.window : k]).dropna()
        if rf_window.empty:
            raise ValueError(f"no risk-free rate for the window ending {returns.index[k - 1]:%b %Y}")
        hurdle = float(rf_window.mean())
        shrinkage.append(delta)
        forecasts.append(mu)

        for s in settings.strategies:
            w = optimize.weights(s, cov, mu, hurdle, settings.cap)
            cost = trading_cost(w, current[s], settings.cost_rate)
            gross = float(w @ r[k])
            out["net"][s].append(net_return(gross, cost))
            out["gross"][s].append(gross)
            out["weights"][s].append(w)
            out["turnover"][s].append(0.5 * float(np.abs(w - current[s]).sum()))
            out["costs"][s].append(cost)
            current[s] = drift(w, r[k])
            if s == "max_sharpe":
                expected.append((float(w @ mu - hurdle), float(np.sqrt(w @ cov @ w))))

    frame = lambda key: pd.DataFrame(out[key], index=months)[list(settings.strategies)]  # noqa: E731
    return Result(
        settings=settings,
        returns=frame("net"),
        gross=frame("gross"),
        weights={s: pd.DataFrame(out["weights"][s], index=months, columns=tickers) for s in settings.strategies},
        turnover=frame("turnover"),
        costs=frame("costs"),
        shrinkage=pd.Series(shrinkage, index=months, name="shrinkage"),
        expected=pd.DataFrame(expected, index=months, columns=["excess_return", "volatility"]) if expected else pd.DataFrame(),
        forecasts=pd.DataFrame(forecasts, index=months, columns=tickers),
    )


def next_weights(returns: pd.DataFrame, rf: pd.Series, result: Result) -> dict[str, tuple[np.ndarray, float]]:
    """The weights each strategy sets for the month after the last one in
    returns, and the cost of trading to them.

    The estimate uses the last `window` months, exactly as run() does for
    every month it holds. The cost is charged on the move from where the
    last month left each portfolio: that month's weights, drifted with its
    returns.
    """
    settings = result.settings
    window = returns.to_numpy()[-settings.window :]
    mu = estimate.mean_returns(window)
    if settings.shrink:
        cov, _ = estimate.ledoit_wolf(window)
    else:
        cov = estimate.sample_covariance(window)
    rf_window = rf.reindex(returns.index[-settings.window :]).dropna()
    if rf_window.empty:
        raise ValueError(f"no risk-free rate for the window ending {returns.index[-1]:%b %Y}")
    hurdle = float(rf_window.mean())
    last = returns.iloc[-1].to_numpy()
    out = {}
    for s in settings.strategies:
        w = optimize.weights(s, cov, mu, hurdle, settings.cap)
        held = drift(result.weights[s].iloc[-1].to_numpy(), last)
        out[s] = (w, trading_cost(w, held, settings.cost_rate))
    return out


def hindsight(returns: pd.DataFrame, rf: pd.Series, settings: Settings = Settings()) -> pd.DataFrame:
    """Fixed weights estimated on the whole period, then applied to that same
    period: what each strategy would have looked like if the future had been
    known. Rebalanced monthly back to the fixed weights, before costs.

    This is in-sample and cannot be traded. It is here to show how much of
    an optimizer's apparent edge depends on knowing the inputs.
    """
    r = returns.to_numpy()
    mu = estimate.mean_returns(r)
    cov = estimate.ledoit_wolf(r)[0] if settings.shrink else estimate.sample_covariance(r)
    hurdle = float(rf.reindex(returns.index).dropna().mean())
    out = {s: r @ optimize.weights(s, cov, mu, hurdle, settings.cap) for s in settings.strategies}
    return pd.DataFrame(out, index=returns.index)
