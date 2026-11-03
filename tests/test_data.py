"""Parsers for the SEC filing, Ken French's files and Wikipedia, and the
monthly data built from them."""

import numpy as np
import pandas as pd
import pytest

from conftest import FIXTURES
from portfolio_backtest.data import (
    Dataset,
    big_moves,
    clean_name,
    combine_factors,
    monthly_returns,
    parse_french_csv,
    parse_sector_table,
    parse_spy_schedule,
    select_universe,
    stops_trading,
    validate,
)


# --- SPY schedule of investments -----------------------------------------

def test_spy_schedule_reads_one_line_and_wrapped_names():
    holdings = parse_spy_schedule((FIXTURES / "spy_schedule.txt").read_text())
    assert list(holdings["name"]) == ["Apple, Inc", "3M Co", "American Electric Power Co., Inc", "Abercrombie & Fitch Co. (Class A)"]
    assert holdings.loc[0, "shares"] == 6_872_013
    assert holdings.loc[0, "value"] == 1_273_865_050


def test_spy_schedule_must_add_up_to_the_stated_total():
    # 395,344,238 + 22,194,592 + 1,273,865,050 + 113,352,557 = 1,804,756,437
    text = (FIXTURES / "spy_schedule.txt").read_text().replace("1,804,756,437", "1,804,756,438")
    with pytest.raises(ValueError, match="add up"):
        parse_spy_schedule(text)


def test_spy_schedule_without_a_table_is_an_error():
    with pytest.raises(ValueError, match="COMMON STOCKS"):
        parse_spy_schedule("nothing here")


def test_clean_name_drops_leaders_and_markers():
    assert clean_name("Adobe Systems, Inc. *......") == "Adobe Systems, Inc"
    assert clean_name("  Exxon   Mobil Corp. ....") == "Exxon Mobil Corp"


def test_the_sample_holdings_match_the_filing():
    holdings = pd.read_csv(FIXTURES.parents[1] / "data" / "sample" / "spy_holdings_2009-09-30.csv")
    # 500 holdings worth $71,621,512,714 in total, as the filing states
    assert len(holdings) == 500
    assert holdings["value"].sum() == 71_621_512_714
    assert holdings.loc[0, "name"] == "Exxon Mobil Corp"


# --- Ken French files -----------------------------------------------------

def test_french_csv_monthly_block_in_decimals():
    frame = parse_french_csv((FIXTURES / "french.csv").read_text())
    assert list(frame.index) == list(pd.to_datetime(["2026-06-30", "2026-07-31", "2026-08-31"]))
    assert frame.loc["2026-06-30", "Mkt-RF"] == pytest.approx(0.015)  # 1.50% is 0.015
    assert frame.loc["2026-08-31", "RF"] == pytest.approx(0.0039)


def test_french_csv_missing_marker_is_nan_and_annual_rows_are_ignored():
    frame = parse_french_csv((FIXTURES / "french.csv").read_text())
    assert np.isnan(frame.loc["2026-07-31", "HML"])
    assert len(frame) == 3


def test_combine_factors_keeps_complete_common_months():
    ff5 = parse_french_csv((FIXTURES / "french.csv").read_text())
    mom = pd.DataFrame({"Mom": [0.01, 0.02]}, index=pd.to_datetime(["2026-07-31", "2026-08-31"]))
    joined = combine_factors(ff5, mom)
    # July has a missing HML, June has no momentum, so only August is left
    assert list(joined.index) == [pd.Timestamp("2026-08-31")]
    assert list(joined.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "RF"]


def test_french_csv_without_a_table_is_an_error():
    with pytest.raises(ValueError):
        parse_french_csv("just notes\nno table")


# --- Wikipedia sectors ----------------------------------------------------

def test_sector_table_reads_the_constituents_table_only():
    table = parse_sector_table((FIXTURES / "sp500.html").read_text())
    assert table.to_dict("records") == [
        {"ticker": "MMM", "sector": "Industrials"},
        {"ticker": "GOOGL", "sector": "Communication Services"},
    ]


def test_sector_page_without_the_table_is_an_error():
    with pytest.raises(ValueError):
        parse_sector_table("<html><table id='x'></table></html>")


# --- Monthly returns ------------------------------------------------------

def test_monthly_returns_use_the_last_close_of_each_month():
    days = pd.to_datetime(["2026-01-29", "2026-01-30", "2026-02-02", "2026-02-27", "2026-03-31"])
    daily = pd.DataFrame({"Adj Close": [99.0, 100.0, 104.0, 110.0, 99.0]}, index=days)
    r = monthly_returns(daily)
    # February: 110 / 100 - 1 = 0.10. March: 99 / 110 - 1 = -0.10
    assert list(r.index) == list(pd.to_datetime(["2026-02-28", "2026-03-31"]))
    assert r.to_list() == pytest.approx([0.10, -0.10])


def test_monthly_returns_of_nothing_is_empty():
    assert monthly_returns(pd.DataFrame({"Adj Close": []}, index=pd.DatetimeIndex([]))).empty


# --- Choosing the stocks --------------------------------------------------

def _returns(columns, start="2007-01-31", end="2007-06-30"):
    index = pd.date_range(start, end, freq="ME")
    return pd.DataFrame(0.01, index=index, columns=columns)


def test_universe_takes_the_largest_holdings_with_full_history():
    holdings = pd.DataFrame({"name": ["A Co", "B Co", "C Co", "D Co"], "value": [400, 300, 200, 100]})
    tickers = {"A Co": "A", "B Co": "B", "C Co": "C", "D Co": "D"}
    returns = _returns(["A", "B", "C", "D"])
    returns.loc[:"2007-02-28", "B"] = np.nan  # B starts trading in March
    out = select_universe(holdings, tickers, returns, pd.Timestamp("2007-01-31"), pd.Timestamp("2007-06-30"), size=2)
    assert list(out.loc[out["chosen"], "ticker"]) == ["A", "C"]
    assert out.loc[out["ticker"] == "B", "note"].item() == "history starts Mar 2007"
    assert "D" not in set(out["ticker"])  # never looked at, two were already chosen


def test_universe_looks_at_nothing_after_known_by():
    holdings = pd.DataFrame({"name": ["A Co", "B Co"], "value": [2, 1]})
    returns = _returns(["A", "B"], end="2007-12-31")
    returns.loc["2007-09-30":, "B"] = np.nan  # B stops trading after the choice is made
    out = select_universe(holdings, {"A Co": "A", "B Co": "B"}, returns, pd.Timestamp("2007-01-31"), pd.Timestamp("2007-06-30"), size=2)
    assert list(out.loc[out["chosen"], "ticker"]) == ["A", "B"]


def test_stops_trading_names_the_first_missing_month():
    returns = _returns(["A", "B"], end="2007-12-31")
    returns.loc["2007-09-30":, "B"] = np.nan
    assert stops_trading(returns, pd.Timestamp("2007-06-30")) == {"B": pd.Timestamp("2007-09-30")}
    assert stops_trading(returns[["A"]], pd.Timestamp("2007-06-30")) == {}


def test_universe_with_a_holding_that_has_no_ticker_is_an_error():
    holdings = pd.DataFrame({"name": ["A Co", "Mystery Co"], "value": [2, 1]})
    with pytest.raises(ValueError, match="Mystery"):
        select_universe(holdings, {"A Co": "A"}, _returns(["A"]), pd.Timestamp("2007-01-31"), pd.Timestamp("2007-06-30"), size=2)


def test_universe_with_too_few_full_histories_is_an_error():
    holdings = pd.DataFrame({"name": ["A Co", "B Co"], "value": [2, 1]})
    returns = _returns(["A", "B"])
    returns.loc["2007-04-30", "B"] = np.nan
    with pytest.raises(ValueError, match="only 1"):
        select_universe(holdings, {"A Co": "A", "B Co": "B"}, returns, pd.Timestamp("2007-01-31"), pd.Timestamp("2007-06-30"), size=2)


# --- Checks ---------------------------------------------------------------

def _dataset(returns, benchmark=None):
    benchmark = benchmark if benchmark is not None else pd.Series(0.01, index=returns.index, name="SP500TR")
    factors = pd.DataFrame(0.0, index=returns.index, columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "RF"])
    return Dataset(returns, benchmark, factors, pd.DataFrame(), pd.DataFrame())


def test_validate_stops_on_a_gap():
    returns = _returns(["A"])
    returns.iloc[2, 0] = np.nan
    with pytest.raises(ValueError, match="missing monthly returns for A"):
        validate(_dataset(returns))


def test_validate_stops_on_a_loss_of_100_percent():
    returns = _returns(["A"])
    returns.iloc[2, 0] = -1.0
    with pytest.raises(ValueError, match="-100%"):
        validate(_dataset(returns))


def test_validate_stops_on_skipped_months():
    returns = _returns(["A"]).drop(pd.Timestamp("2007-03-31"))
    with pytest.raises(ValueError, match="consecutive"):
        validate(_dataset(returns))


def test_validate_stops_on_no_data():
    with pytest.raises(ValueError, match="no returns"):
        validate(_dataset(pd.DataFrame(), pd.Series(dtype=float, name="SP500TR")))


def test_big_moves_lists_returns_beyond_the_threshold():
    returns = _returns(["A", "B"])
    returns.loc["2007-03-31", "B"] = -0.55
    moves = big_moves(returns, 0.4)
    assert moves.to_dict("records") == [{"month": pd.Timestamp("2007-03-31"), "ticker": "B", "return": -0.55}]


# --- The sample -----------------------------------------------------------

def test_sample_loads_and_covers_the_whole_period(sample):
    assert sample.returns.shape == (237, 20)  # January 2007 to September 2026
    assert sample.returns.index[0] == pd.Timestamp("2007-01-31")
    assert sample.returns.index[-1] == pd.Timestamp("2026-09-30")
    assert sample.sectors.notna().all()


def test_sample_benchmark_matches_published_sp500_total_returns(sample):
    # S&P 500 total return by calendar year, as S&P publishes it: 2008 -37.00%, 2013 +32.39%
    yearly = (1 + sample.benchmark).groupby(sample.benchmark.index.year).prod() - 1
    assert yearly[2008] == pytest.approx(-0.3700, abs=5e-5)
    assert yearly[2013] == pytest.approx(0.3239, abs=5e-5)
