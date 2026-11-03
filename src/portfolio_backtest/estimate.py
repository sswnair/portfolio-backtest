"""Estimates of expected returns and the covariance matrix from a window of
past monthly returns.

All inputs are T x N arrays of monthly returns in decimals, one row per
month and one column per stock, with no missing values. Outputs are monthly.
"""

from __future__ import annotations

import numpy as np


def _check(returns) -> np.ndarray:
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError("returns must be a T x N array with at least two months and one stock")
    if not np.isfinite(x).all():
        raise ValueError("returns contain missing or infinite values")
    return x


def mean_returns(returns) -> np.ndarray:
    """Sample mean of each column: mu_i = (1/T) sum_t r_it. Monthly, in decimals.

    This is the plain historical estimate that maximum Sharpe weights rest
    on. Its standard error is sigma_i / sqrt(T): about 1.3% a month for a
    stock with 8% monthly volatility over 36 months, more than a typical
    mean return of around 1% a month. That is the estimation error the
    backtest exposes.
    """
    return _check(returns).mean(axis=0)


def sample_covariance(returns, ddof: int = 1) -> np.ndarray:
    """S = X'X / (T - ddof), where X is the returns minus their column means."""
    x = _check(returns)
    centered = x - x.mean(axis=0)
    return centered.T @ centered / (x.shape[0] - ddof)


def constant_correlation_target(sample: np.ndarray) -> np.ndarray:
    """The shrinkage target F of Ledoit and Wolf (2004).

    F keeps each stock's sample variance and replaces every correlation with
    the average one:

        r_bar = 2 / (N (N - 1)) * sum_{i<j} s_ij / sqrt(s_ii s_jj)
        F_ii = s_ii,   F_ij = r_bar sqrt(s_ii s_jj)

    Source: Ledoit, O. and Wolf, M. (2004), "Honey, I Shrunk the Sample
    Covariance Matrix", Journal of Portfolio Management 30(4), 110-119.
    """
    sample = np.asarray(sample, dtype=float)
    n = sample.shape[0]
    sd = np.sqrt(np.diag(sample))
    if n == 1:
        return sample.copy()
    if (sd <= 0).any():
        raise ValueError("a stock has zero variance")
    corr = sample / np.outer(sd, sd)
    r_bar = (corr.sum() - n) / (n * (n - 1))
    target = r_bar * np.outer(sd, sd)
    np.fill_diagonal(target, np.diag(sample))
    return target


def ledoit_wolf(returns) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf shrinkage towards constant correlation.

        Sigma = delta F + (1 - delta) S

    S is the sample covariance with divisor T (the paper's convention), F
    the constant correlation target and delta the estimated optimal
    shrinkage intensity:

        delta = max(0, min(1, kappa / T)),   kappa = (pi - rho) / gamma

        pi    = sum_ij pi_ij, pi_ij = (1/T) sum_t ((x_it x_jt) - s_ij)^2
        rho   = sum_i pi_ii + sum_{i!=j} r_bar sqrt(s_jj / s_ii) theta_ii,ij
                theta_ii,ij = (1/T) sum_t (x_it^2 - s_ii)(x_it x_jt - s_ij)
        gamma = sum_ij (f_ij - s_ij)^2

    where x are the demeaned returns. pi measures how noisy S is, gamma how
    far the target is from S, and rho corrects for the target being
    estimated from the same data. The result follows the authors' published
    covCor.m code.

    Returns (Sigma, delta). Monthly, in squared decimals. Source: Ledoit and
    Wolf (2004), above, and its appendix.
    """
    x = _check(returns)
    t, n = x.shape
    x = x - x.mean(axis=0)
    sample = x.T @ x / t
    target = constant_correlation_target(sample)
    if n == 1:
        return sample, 0.0

    var = np.diag(sample)
    sd = np.sqrt(var)
    y = x**2
    phi_mat = y.T @ y / t - 2 * (x.T @ x) * sample / t + sample**2
    phi = phi_mat.sum()

    r_bar = (sample / np.outer(sd, sd)).sum()
    r_bar = (r_bar - n) / (n * (n - 1))
    theta = (x**3).T @ x / t - var[:, None] * sample
    np.fill_diagonal(theta, 0.0)
    rho = np.trace(phi_mat) + r_bar * (np.outer(1 / sd, sd) * theta).sum()

    gamma = np.sum((sample - target) ** 2)
    if gamma <= 1e-14 * np.sum(sample**2):
        # the target is the sample matrix (always so with two stocks): nothing to shrink
        return sample, 0.0
    delta = float(max(0.0, min(1.0, (phi - rho) / gamma / t)))
    return delta * target + (1 - delta) * sample, delta
