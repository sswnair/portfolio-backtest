"""The four weightings, worked out by hand on small cases."""

import numpy as np
import pytest

from portfolio_backtest.optimize import equal_weight, max_sharpe, min_variance, risk_contributions, risk_parity, weights

TWO = np.diag([0.01, 0.04])  # volatilities 10% and 20%, uncorrelated


def test_equal_weight():
    assert equal_weight(20, cap=0.10) == pytest.approx(np.full(20, 0.05))


def test_a_cap_that_cannot_hold_the_portfolio_is_an_error():
    # five stocks at 10% at most reach only 50%
    with pytest.raises(ValueError, match="at least 10"):
        equal_weight(5, cap=0.10)


def test_no_stocks_is_an_error():
    with pytest.raises(ValueError):
        equal_weight(0)


def test_min_variance_two_uncorrelated_assets():
    # w_1 = sigma_2^2 / (sigma_1^2 + sigma_2^2) = 0.04 / 0.05 = 0.8
    assert min_variance(TWO) == pytest.approx([0.8, 0.2], abs=1e-6)


def test_min_variance_respects_the_cap():
    # the low-risk asset would take almost everything; capped at 50% the
    # other two, identical, split the rest
    cov = np.diag([0.0001, 0.04, 0.04])
    assert min_variance(cov, cap=0.5) == pytest.approx([0.5, 0.25, 0.25], abs=1e-6)


def test_min_variance_matches_the_closed_form_when_no_bound_binds():
    cov = np.array([[0.04, 0.006, 0.004], [0.006, 0.0225, 0.003], [0.004, 0.003, 0.03]])
    inv = np.linalg.inv(cov) @ np.ones(3)
    assert min_variance(cov) == pytest.approx(inv / inv.sum(), abs=1e-6)


def test_max_sharpe_two_uncorrelated_assets():
    # w proportional to Sigma^-1 (mu - rf) = (0.05 / 0.01, 0.05 / 0.04) = (5, 1.25)
    # normalized: 5 / 6.25 = 0.8 and 1.25 / 6.25 = 0.2
    assert max_sharpe(TWO, [0.06, 0.06], rf=0.01) == pytest.approx([0.8, 0.2], abs=1e-6)


def test_max_sharpe_matches_the_closed_form_when_no_bound_binds():
    cov = np.array([[0.04, 0.006, 0.004], [0.006, 0.0225, 0.003], [0.004, 0.003, 0.03]])
    mu = np.array([0.010, 0.008, 0.009])
    raw = np.linalg.solve(cov, mu)
    assert (raw > 0).all()
    assert max_sharpe(cov, mu) == pytest.approx(raw / raw.sum(), abs=1e-5)


def test_max_sharpe_drops_the_asset_with_a_negative_expected_return():
    w = max_sharpe(TWO, [0.02, -0.01])
    assert w == pytest.approx([1.0, 0.0], abs=1e-6)


def test_max_sharpe_with_every_expected_return_negative_still_answers():
    w = max_sharpe(TWO, [-0.01, -0.02])
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0).all()


def test_risk_parity_two_uncorrelated_assets():
    # w proportional to 1 / sigma: (1 / 0.1, 1 / 0.2) = (10, 5), so (2/3, 1/3)
    assert risk_parity(TWO) == pytest.approx([2 / 3, 1 / 3], abs=1e-6)


def test_risk_contributions_worked_example():
    # w = (2/3, 1/3): w_i^2 sigma_i^2 = 4/9 * 0.01 and 1/9 * 0.04, both 0.04/9
    assert risk_contributions([2 / 3, 1 / 3], TWO) == pytest.approx([0.5, 0.5])


def test_risk_parity_gives_equal_contributions_with_correlation():
    cov = np.array([[0.04, 0.012, 0.006], [0.012, 0.0225, 0.0045], [0.006, 0.0045, 0.01]])
    w = risk_parity(cov)
    assert risk_contributions(w, cov) == pytest.approx(np.full(3, 1 / 3), abs=1e-6)


def test_risk_parity_respects_the_cap():
    # uncapped weights would be 100/110, 5/110, 5/110; capped at 50% the
    # closest to equal contributions puts the first at the cap and splits the rest
    cov = np.diag([0.0001, 0.04, 0.04])
    w = risk_parity(cov, cap=0.5)
    assert w == pytest.approx([0.5, 0.25, 0.25], abs=1e-5)


def test_unknown_strategy_is_an_error():
    with pytest.raises(ValueError, match="unknown"):
        weights("momentum", TWO, [0.01, 0.01], 0.0, 1.0)


@pytest.mark.parametrize("strategy", ["equal_weight", "min_variance", "max_sharpe", "risk_parity"])
def test_every_strategy_is_fully_invested_long_only_and_capped(strategy):
    rng = np.random.default_rng(3)
    r = rng.normal(0.008, 0.06, size=(36, 20)) + rng.normal(0, 0.04, size=(36, 1))
    cov = np.cov(r, rowvar=False)
    w = weights(strategy, cov, r.mean(axis=0), 0.001, 0.10)
    assert w.sum() == pytest.approx(1.0)
    assert w.min() >= 0
    assert w.max() <= 0.10 + 1e-9
