"""A full run of the sample: the numbers, the report and the command line."""

import re

import pytest

import pandas as pd

from portfolio_backtest.cli import main
from portfolio_backtest.data import Period
from portfolio_backtest.pipeline import BACKTEST_START, analyze
from portfolio_backtest.report import write_outputs


@pytest.fixture(scope="module")
def analysis(sample):
    return analyze(sample)


def test_sample_covers_january_2010_to_august_2026(analysis):
    # the backtest runs to September 2026; Ken French's T-bill rate ends in August
    assert len(analysis.months) == 200
    assert f"{analysis.months[0]:%Y-%m}" == "2010-01"
    assert f"{analysis.months[-1]:%Y-%m}" == "2026-08"


def test_sample_results_are_unchanged(analysis):
    s = analysis.summary
    assert s.loc["equal_weight", "cagr"] == pytest.approx(0.1454, abs=1e-4)
    assert s.loc["max_sharpe", "cagr"] == pytest.approx(0.1274, abs=1e-4)
    assert s.loc["min_variance", "beta"] == pytest.approx(0.7155, abs=1e-4)
    assert s.loc["S&P 500", "sharpe"] == pytest.approx(0.9123, abs=1e-4)
    assert analysis.regressions.loc["equal_weight", "alpha_t"] == pytest.approx(1.3326, abs=1e-3)


def test_the_stock_choice_ends_the_month_before_the_backtest_starts():
    assert Period().known_by == BACKTEST_START - pd.offsets.MonthEnd(1)


def test_turnover_leaves_out_the_first_purchase(analysis):
    turnover = analysis.result.turnover.loc[analysis.months, "equal_weight"]
    assert turnover.iloc[0] == pytest.approx(0.5)  # buying the whole portfolio from cash
    assert analysis.summary.loc["equal_weight", "turnover"] == pytest.approx(turnover.iloc[1:].mean() * 12)


def test_the_benchmark_regressed_on_the_factors_has_beta_near_one(analysis):
    assert analysis.regressions.loc["S&P 500", "Mkt-RF"] == pytest.approx(1.0, abs=0.02)


def test_every_strategy_stays_inside_its_limits(analysis):
    for weights in analysis.result.weights.values():
        assert weights.sum(axis=1).to_numpy() == pytest.approx(1.0)
        assert weights.to_numpy().min() >= 0
        assert weights.to_numpy().max() <= 0.10 + 1e-9


def test_sector_weights_add_up_to_one(analysis):
    assert analysis.sector_weights.sum(axis=1).to_numpy() == pytest.approx(1.0)


def test_max_sharpe_expected_more_than_it_got(analysis):
    check = analysis.max_sharpe_check
    assert check["expected_sharpe"] > check["realized_sharpe"]


def test_report_is_self_contained(analysis, tmp_path):
    path = write_outputs(analysis, tmp_path)
    page = path.read_text()
    assert "<svg" in page
    assert not re.search(r"""(src|href)=["']https?://""", page)
    assert "\u2014" not in page  # no em dashes
    for name in ("summary.csv", "monthly_returns.csv", "factor_regressions.csv", "sector_weights.csv", "weights_max_sharpe.csv"):
        assert (tmp_path / name).exists()


def test_command_line_runs_the_sample(tmp_path, capsys):
    assert main(["run", "--sample", "--out", str(tmp_path)]) == 0
    assert "Equal weight" in capsys.readouterr().out
    assert (tmp_path / "report.html").exists()


def test_command_line_reports_errors_without_a_traceback(tmp_path, capsys):
    assert main(["run", "--sample", "--out", str(tmp_path), "--cap", "0.02"]) == 1
    assert "cannot hold 20 stocks" in capsys.readouterr().err
