"""The four ways to weight the portfolio.

Every weighting is long only, fully invested (weights add up to 1) and
capped: 0 <= w_i <= cap. Covariances and expected returns are monthly, in
decimals. The constrained problems are solved with scipy's SLSQP, starting
from equal weights, and any solver failure is raised rather than ignored.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize

STRATEGIES = ("equal_weight", "min_variance", "max_sharpe", "risk_parity")
TOLERANCE = 1e-12


def _check_cap(n: int, cap: float) -> None:
    if n < 1:
        raise ValueError("no stocks to weight")
    if cap * n < 1 - 1e-12:
        raise ValueError(f"a cap of {cap:.0%} cannot hold {n} stocks fully invested; it needs at least {int(np.ceil(1 / cap))}")


def _solve(objective, gradient, n: int, cap: float, start=None) -> np.ndarray:
    x0 = np.full(n, 1.0 / n) if start is None else np.asarray(start, dtype=float)
    result = optimize.minimize(
        objective,
        x0,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, cap)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones_like(w)}],
        options={"ftol": TOLERANCE, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"optimizer failed: {result.message}")
    w = np.clip(result.x, 0.0, cap)
    return w / w.sum()


def equal_weight(n: int, cap: float = 1.0) -> np.ndarray:
    """w_i = 1 / N. The benchmark that needs no estimates at all.

    Source: DeMiguel, V., Garlappi, L. and Uppal, R. (2009), "Optimal Versus
    Naive Diversification", Review of Financial Studies 22(5), 1915-1953.
    """
    _check_cap(n, cap)
    return np.full(n, 1.0 / n)


def min_variance(cov, cap: float = 1.0) -> np.ndarray:
    """The long-only minimum variance portfolio.

        minimize w' Sigma w   subject to sum w = 1, 0 <= w_i <= cap

    Without the bounds the answer is Sigma^-1 1 / (1' Sigma^-1 1). It uses
    no expected returns, only the covariance matrix.
    Source: Markowitz, H. (1952), "Portfolio Selection", Journal of Finance 7(1).
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    _check_cap(n, cap)
    scale = 1.0 / np.mean(np.diag(cov))  # keeps the objective near 1 for the solver
    return _solve(lambda w: scale * w @ cov @ w, lambda w: 2 * scale * cov @ w, n, cap)


def max_sharpe(cov, mu, rf: float = 0.0, cap: float = 1.0) -> np.ndarray:
    """The long-only portfolio with the highest expected Sharpe ratio.

        maximize (w' mu - rf) / sqrt(w' Sigma w)   subject to sum w = 1, 0 <= w_i <= cap

    mu is the vector of expected monthly returns and rf the monthly risk-free
    rate. Without the bounds the answer is proportional to Sigma^-1 (mu - rf).
    When every expected excess return is negative the problem still has an
    answer, the least bad portfolio, and that is what comes back.
    Source: Sharpe, W. F. (1966), "Mutual Fund Performance", Journal of
    Business 39(1); Tobin, J. (1958), "Liquidity Preference as Behavior
    Towards Risk", Review of Economic Studies 25(2).
    """
    cov = np.asarray(cov, dtype=float)
    excess = np.asarray(mu, dtype=float) - rf
    n = cov.shape[0]
    _check_cap(n, cap)

    def negative_sharpe(w):
        return -(w @ excess) / np.sqrt(w @ cov @ w)

    def gradient(w):
        var = w @ cov @ w
        sd = np.sqrt(var)
        return -(excess * sd - (w @ excess) * (cov @ w) / sd) / var

    return _solve(negative_sharpe, gradient, n, cap)


def risk_contributions(w, cov) -> np.ndarray:
    """Each stock's share of portfolio variance: RC_i = w_i (Sigma w)_i / (w' Sigma w).

    The shares add up to 1 (Euler's theorem for the portfolio volatility,
    which is homogeneous of degree one in the weights).
    Source: Maillard, S., Roncalli, T. and Teiletche, J. (2010), "The
    Properties of Equally Weighted Risk Contribution Portfolios", Journal of
    Portfolio Management 36(4), 60-70.
    """
    w = np.asarray(w, dtype=float)
    cov = np.asarray(cov, dtype=float)
    marginal = cov @ w
    return w * marginal / (w @ marginal)


def _equal_risk_unconstrained(cov: np.ndarray, tol: float = 1e-13, max_sweeps: int = 10_000) -> np.ndarray:
    """Solves y_i (Sigma y)_i = 1/N for y > 0 one coordinate at a time.

    Holding the others fixed, y_i is the positive root of the quadratic
    Sigma_ii y_i^2 + b_i y_i - 1/N = 0 with b_i = sum_{j!=i} Sigma_ij y_j:

        y_i = (-b_i + sqrt(b_i^2 + 4 Sigma_ii / N)) / (2 Sigma_ii)

    Each step lowers the convex function of Spinu (2013), so the sweeps
    converge. Source: Griveau-Billion, T., Richard, J.-C. and Roncalli, T.
    (2013), "A Fast Algorithm for Computing High-dimensional Risk Parity
    Portfolios", SSRN 2325255.
    """
    n = cov.shape[0]
    diag = np.diag(cov)
    y = 1.0 / np.sqrt(diag)
    y /= np.sqrt(y @ cov @ y)
    for _ in range(max_sweeps):
        previous = y.copy()
        for i in range(n):
            b = cov[i] @ y - diag[i] * y[i]
            y[i] = (-b + np.sqrt(b * b + 4 * diag[i] / n)) / (2 * diag[i])
        if np.max(np.abs(y - previous)) <= tol * np.max(np.abs(y)):
            return y / y.sum()
    raise RuntimeError("risk parity did not converge")


def risk_parity(cov, cap: float = 1.0) -> np.ndarray:
    """Equal risk contribution weights: RC_i = 1 / N for every stock.

    Solved first without the cap. The weights are w = y / sum y, where y
    minimizes the convex function of Spinu (2013),

        (1/2) y' Sigma y - (1/N) sum_i log y_i,   y > 0,

    whose first-order condition y_i (Sigma y)_i = 1/N gives equal
    contributions. If any weight then breaks the cap, the capped portfolio
    whose contributions are closest to equal is found instead:

        minimize sum_i (RC_i - 1/N)^2   subject to sum w = 1, 0 <= w_i <= cap

    Sources: Maillard, Roncalli and Teiletche (2010), above; Spinu, F. (2013),
    "An Algorithm for Computing Risk Parity Weights", SSRN 2297383.
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    _check_cap(n, cap)
    if n == 1:
        return np.ones(1)
    if (np.diag(cov) <= 0).any():
        raise ValueError("a stock has zero variance")
    scaled = cov / np.mean(np.diag(cov))
    w = _equal_risk_unconstrained(scaled)
    if w.max() <= cap + 1e-10:
        return w

    def spread(w):
        return np.sum((risk_contributions(w, scaled) - 1.0 / n) ** 2) * n

    start = np.minimum(w, cap)
    return _solve(spread, None, n, cap, start=start / start.sum())


def weights(strategy: str, cov, mu, rf: float, cap: float) -> np.ndarray:
    """The weights for one of STRATEGIES."""
    n = np.asarray(cov).shape[0]
    if strategy == "equal_weight":
        return equal_weight(n, cap)
    if strategy == "min_variance":
        return min_variance(cov, cap)
    if strategy == "max_sharpe":
        return max_sharpe(cov, mu, rf, cap)
    if strategy == "risk_parity":
        return risk_parity(cov, cap)
    raise ValueError(f"unknown strategy {strategy!r}; choose from {', '.join(STRATEGIES)}")
