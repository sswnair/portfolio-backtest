"""Factor regressions with Newey-West standard errors.

The model for each strategy's monthly excess return is the Fama-French
five-factor model plus momentum:

    r_t - rf_t = alpha + b MKT_t + s SMB_t + h HML_t + r RMW_t + c CMA_t + m MOM_t + e_t

Alpha is monthly and in decimals; the report shows it times 12. A positive
alpha with a t-statistic above about 2 is return the factors do not
explain. Sources: Fama, E. F. and French, K. R. (2015), "A Five-Factor Asset
Pricing Model", Journal of Financial Economics 116(1), 1-22; Carhart, M. M.
(1997), "On Persistence in Mutual Fund Performance", Journal of Finance
52(1), 57-82.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
from scipy import stats

from .data import FACTOR_COLUMNS


@dataclasses.dataclass
class Regression:
    names: list
    coef: np.ndarray
    se: np.ndarray
    lags: int
    nobs: int
    r2: float

    @property
    def t(self) -> np.ndarray:
        return self.coef / self.se

    @property
    def p(self) -> np.ndarray:
        """Two-sided p-values from Student's t with T - k degrees of freedom."""
        return 2 * stats.t.sf(np.abs(self.t), self.nobs - len(self.coef))

    def table(self) -> pd.DataFrame:
        return pd.DataFrame({"coef": self.coef, "se": self.se, "t": self.t, "p": self.p}, index=self.names)


def newey_west_lags(nobs: int) -> int:
    """The rule of thumb L = floor(4 (T / 100)^(2/9)).

    Source: Newey, W. K. and West, K. D. (1994), "Automatic Lag Selection in
    Covariance Matrix Estimation", Review of Economic Studies 61(4).
    """
    if nobs < 1:
        raise ValueError("no observations")
    return int(np.floor(4 * (nobs / 100) ** (2 / 9)))


def ols_newey_west(y, x, lags: int | None = None, names=None, add_constant: bool = True) -> Regression:
    """Least squares with heteroskedasticity and autocorrelation consistent
    standard errors.

        b = (X'X)^-1 X'y,   e = y - X b
        S = sum_t e_t^2 x_t x_t'
            + sum_{l=1..L} w_l sum_{t>l} e_t e_(t-l) (x_t x_(t-l)' + x_(t-l) x_t')
        w_l = 1 - l / (L + 1)                     (Bartlett weights)
        Var(b) = (X'X)^-1 S (X'X)^-1

    There is no small-sample scaling. With L = 0 this is White's
    heteroskedasticity-consistent estimator.
    Source: Newey, W. K. and West, K. D. (1987), "A Simple, Positive
    Semi-Definite, Heteroskedasticity and Autocorrelation Consistent
    Covariance Matrix", Econometrica 55(3), 703-708.
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if add_constant:
        x = np.column_stack([np.ones(len(y)), x])
    if len(y) == 0 or len(y) != len(x):
        raise ValueError("y and x must have the same number of rows, and at least one")
    if not (np.isfinite(y).all() and np.isfinite(x).all()):
        raise ValueError("missing values in the regression")
    nobs, k = x.shape
    if nobs <= k:
        raise ValueError(f"need more than {k} observations, got {nobs}")
    lags = newey_west_lags(nobs) if lags is None else lags

    xtx_inv = np.linalg.inv(x.T @ x)
    coef = xtx_inv @ x.T @ y
    e = y - x @ coef
    xe = x * e[:, None]
    s = xe.T @ xe
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        gamma = xe[lag:].T @ xe[:-lag]
        s += w * (gamma + gamma.T)
    cov = xtx_inv @ s @ xtx_inv
    tss = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum(e**2) / tss if tss > 0 else float("nan")
    if names is None:
        names = [f"x{i}" for i in range(k)]
    elif add_constant:
        names = ["alpha", *names]
    return Regression(list(names), coef, np.sqrt(np.diag(cov)), lags, nobs, float(r2))


def factor_regressions(returns: pd.DataFrame, factors: pd.DataFrame, lags: int | None = None) -> dict:
    """Each column of returns, less RF, on the six factors, over the months
    both cover. Returns strategy -> Regression."""
    joined = returns.join(factors, how="inner")
    if joined.empty:
        raise ValueError("returns and factors have no months in common")
    x = joined[FACTOR_COLUMNS].to_numpy()
    out = {}
    for name in returns.columns:
        y = joined[name] - joined["RF"]
        out[name] = ols_newey_west(y.to_numpy(), x, lags, names=FACTOR_COLUMNS)
    return out


def regression_table(regressions: dict, annualize: int = 12) -> pd.DataFrame:
    """One row per strategy: annualized alpha with its t-statistic and p-value,
    each factor loading with its t-statistic, and R squared."""
    rows = []
    for name, reg in regressions.items():
        row = {"strategy": name, "alpha": reg.coef[0] * annualize, "alpha_t": reg.t[0], "alpha_p": reg.p[0]}
        for i, factor in enumerate(reg.names[1:], start=1):
            row[factor] = reg.coef[i]
            row[f"{factor}_t"] = reg.t[i]
        row.update({"r2": reg.r2, "months": reg.nobs, "lags": reg.lags})
        rows.append(row)
    return pd.DataFrame(rows).set_index("strategy")
