"""Turning the raw downloads into the monthly data the backtest uses.

The parsers here are pure: they take text and return tables. `build_dataset`
ties them to the downloads in `sources`, and `save_dataset` and
`load_dataset` write and read the folder of CSV files that a run works from.
data/sample holds one such folder, built from real downloads by
scripts/make_sample.py, so `--sample` runs offline.
"""

from __future__ import annotations

import dataclasses
import html.parser
import io
import pathlib
import re

import numpy as np
import pandas as pd

SAMPLE_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "sample"
REFERENCE_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "reference"

FACTOR_COLUMNS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
BENCHMARK_COLUMN = "SP500TR"


@dataclasses.dataclass
class Dataset:
    """Everything a backtest run needs.

    returns    monthly total returns of the stocks, in decimals, indexed by month end
    benchmark  monthly total return of the S&P 500, in decimals
    factors    Fama-French factors and RF, monthly, in decimals
    universe   the chosen stocks: ticker, name, SPY holding value on 2009-09-30, rank, sector
    holdings   every SPY holding on 2009-09-30: name, shares, value
    """

    returns: pd.DataFrame
    benchmark: pd.Series
    factors: pd.DataFrame
    universe: pd.DataFrame
    holdings: pd.DataFrame

    @property
    def rf(self) -> pd.Series:
        return self.factors["RF"]

    @property
    def sectors(self) -> pd.Series:
        return self.universe.set_index("ticker")["sector"]


# ---------------------------------------------------------------------------
# SPY schedule of investments

_ROW = re.compile(r"^(?P<name>.*?)[.\s]*\s(?P<shares>\d{1,3}(?:,\d{3})*)\s+\$?\s*(?P<value>\d{1,3}(?:,\d{3})*)\s*$")
_SKIP = ("<", "---", "===", "COMMON STOCKS", "SPDR TRUST", "SCHEDULE OF INVESTMENTS", "SEPTEMBER 30")


def clean_name(text: str) -> str:
    """A holding's name without the dot leaders, the non-income marker (*) or extra spaces."""
    text = text.replace("*", " ")
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"[\s.]+$", "", text).strip()


def parse_spy_schedule(text: str) -> pd.DataFrame:
    """The common stock holdings from SPDR Trust's schedule of investments.

    The filing is plain text. A holding sits on one line, or its name wraps
    over several lines with the shares and value on the last one:

        Apple, Inc. *..............    6,872,013    1,273,865,050
        American Electric Power
          Co., Inc. ...............    3,657,714      113,352,557

    The table runs from the COMMON STOCKS heading to "Total Common Stocks",
    whose stated value the holdings must add up to exactly. Returns name,
    shares and value (US dollars), largest value first.
    """
    lines = text.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip().startswith("COMMON STOCKS"))
        end = next(i for i, line in enumerate(lines) if line.strip().startswith("Total Common Stocks"))
    except StopIteration:
        raise ValueError("no COMMON STOCKS table in the filing") from None

    rows, pending = [], ""
    for line in lines[start:end]:
        stripped = line.strip()
        if not stripped or stripped.startswith(_SKIP) or stripped.isdigit():
            if stripped.startswith(("SPDR TRUST", "SCHEDULE OF INVESTMENTS")):
                pending = ""
            continue
        joined = f"{pending} {stripped}".strip()
        match = _ROW.match(joined)
        if match:
            rows.append((clean_name(match["name"]), int(match["shares"].replace(",", "")), int(match["value"].replace(",", ""))))
            pending = ""
        else:
            pending = joined
    if pending:
        raise ValueError(f"a holding has a name but no shares or value: {pending!r}")

    # The total is the last dollar amount on the Total Common Stocks line or
    # the one after it; the cost in brackets comes before it.
    totals = [m for line in lines[end : end + 2] if (m := re.search(r"\$\s*([\d,]{5,})\s*$", line.strip()))]
    if not totals:
        raise ValueError("could not read the Total Common Stocks value")
    stated = int(totals[-1].group(1).replace(",", ""))
    frame = pd.DataFrame(rows, columns=["name", "shares", "value"])
    if frame["value"].sum() != stated:
        raise ValueError(f"holdings add up to {frame['value'].sum():,}, the filing states {stated:,}")
    return frame.sort_values("value", ascending=False, kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Kenneth French data library

def parse_french_csv(text: str) -> pd.DataFrame:
    """The monthly table from one of Ken French's CSV files.

    The files open with a few lines of notes, then a header row starting with
    a comma, then rows like `202608,  -5.70`. The monthly block ends at the
    first line that does not start with a six-digit YYYYMM date; the annual
    block follows. Values are in percent and come back in decimals, indexed
    by month end. -99.99 and -999 mark missing values and come back as NaN.
    """
    lines = text.splitlines()
    try:
        header = next(i for i, line in enumerate(lines) if line.startswith(",") and re.match(r"^\s*\d{6}\s*,", lines[i + 1] if i + 1 < len(lines) else ""))
    except StopIteration:
        raise ValueError("no monthly table in the Ken French file") from None
    block = [lines[header]]
    for line in lines[header + 1 :]:
        if not re.match(r"^\s*\d{6}\s*,", line):
            break
        block.append(line)
    frame = pd.read_csv(io.StringIO("\n".join(block)), index_col=0)
    frame.columns = [c.strip() for c in frame.columns]
    frame.index = pd.to_datetime(frame.index.astype(str).str.strip(), format="%Y%m") + pd.offsets.MonthEnd(0)
    frame.index.name = "month"
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.mask(frame.isin([-99.99, -999.0]))
    return frame / 100.0


def combine_factors(ff5: pd.DataFrame, mom: pd.DataFrame) -> pd.DataFrame:
    """Five factors, momentum and RF on the months all of them cover."""
    joined = ff5.join(mom, how="inner")
    missing = set(FACTOR_COLUMNS + ["RF"]) - set(joined.columns)
    if missing:
        raise ValueError(f"factor files are missing {sorted(missing)}")
    return joined[FACTOR_COLUMNS + ["RF"]].dropna()


# ---------------------------------------------------------------------------
# GICS sectors from Wikipedia

class _TableParser(html.parser.HTMLParser):
    """Collects the text of each cell in the table with a given id."""

    def __init__(self, table_id: str):
        super().__init__()
        self.table_id, self.depth, self.rows, self.cell = table_id, 0, [], None

    def handle_starttag(self, tag, attrs):
        if tag == "table" and (self.depth or dict(attrs).get("id") == self.table_id):
            self.depth += 1
        elif self.depth == 1 and tag == "tr":
            self.rows.append([])
        elif self.depth == 1 and tag in ("td", "th"):
            self.cell = []

    def handle_endtag(self, tag):
        if tag == "table" and self.depth:
            self.depth -= 1
        elif self.depth == 1 and tag in ("td", "th") and self.cell is not None:
            self.rows[-1].append(" ".join("".join(self.cell).split()))
            self.cell = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def parse_sector_table(page: str) -> pd.DataFrame:
    """Ticker and GICS sector for each current S&P 500 member, from the table
    with id "constituents" on Wikipedia's list of S&P 500 companies."""
    parser = _TableParser("constituents")
    parser.feed(page)
    if not parser.rows:
        raise ValueError("no constituents table on the page")
    header, *body = parser.rows
    try:
        symbol, sector = header.index("Symbol"), header.index("GICS Sector")
    except ValueError:
        raise ValueError(f"the constituents table has no Symbol or GICS Sector column: {header}") from None
    return pd.DataFrame([(r[symbol], r[sector]) for r in body if len(r) > max(symbol, sector)], columns=["ticker", "sector"])


# ---------------------------------------------------------------------------
# Prices to monthly returns

def monthly_returns(daily: pd.DataFrame, column: str = "Adj Close") -> pd.Series:
    """Month-end to month-end total returns from daily adjusted closes.

    r_m = P_m / P_(m-1) - 1, where P_m is the last adjusted close in month m.
    Yahoo's adjusted close reinvests dividends and treats splits and spin-offs
    as if the proceeds were reinvested in the stock, so this is a total return.
    The first month only provides a starting price and is dropped.
    """
    prices = daily[column].astype(float).dropna()
    if prices.empty:
        return pd.Series(dtype=float)
    month_end = prices.groupby(prices.index.to_period("M")).last()
    month_end.index = month_end.index.to_timestamp(how="end").normalize()
    month_end.index.name = "month"
    return month_end.pct_change().iloc[1:]


def ticker_map(path: pathlib.Path | None = None) -> dict[str, str]:
    """Holding name in the SPY filing to Yahoo Finance ticker."""
    table = pd.read_csv(path or REFERENCE_DIR / "tickers.csv")
    return dict(zip(table["name"], table["ticker"]))


def select_universe(
    holdings: pd.DataFrame,
    tickers: dict[str, str],
    returns: pd.DataFrame,
    first_estimate: pd.Timestamp,
    known_by: pd.Timestamp,
    size: int = 20,
) -> pd.DataFrame:
    """The largest SPY holdings with a full return history up to the start.

    Holdings are taken in order of value on 2009-09-30, the last holdings
    list published before the backtest starts. A holding is skipped if any
    monthly return is missing between first_estimate (the start of the first
    estimation window) and known_by (the month before the weights are first
    held). Nothing after known_by is looked at, so no stock is dropped for
    what happened to it later. Returns ticker, name, value, rank and a note
    for every holding looked at, with `chosen` marking the ones kept.
    """
    out = []
    chosen = 0
    for rank, row in enumerate(holdings.itertuples(index=False), start=1):
        if chosen == size:
            break
        ticker = tickers.get(row.name)
        if ticker is None:
            raise ValueError(f"no ticker for SPY holding {row.name!r}; add it to data/reference/tickers.csv")
        note = ""
        if ticker not in returns.columns:
            note = "no prices"
        else:
            window = returns.loc[first_estimate:known_by, ticker]
            expected = len(pd.period_range(first_estimate, known_by, freq="M"))
            if len(window) < expected or window.isna().any():
                first = returns[ticker].first_valid_index()
                note = f"history starts {first:%b %Y}" if first is not None and first > first_estimate else "missing months"
        keep = note == ""
        chosen += keep
        out.append({"rank": rank, "name": row.name, "ticker": ticker, "value": row.value, "chosen": keep, "note": note})
    if chosen < size:
        raise ValueError(f"only {chosen} holdings have a full history, {size} needed")
    return pd.DataFrame(out)


def stops_trading(returns: pd.DataFrame, after: pd.Timestamp) -> dict[str, pd.Timestamp]:
    """The first month after `after` with no return, for each column that has one.

    The backtest holds the chosen stocks to the end and has no rule for
    selling one that leaves the market, so build_dataset stops on any stock
    listed here rather than quietly choosing a survivor in its place.
    """
    later = returns.loc[returns.index > after]
    out = {}
    for ticker in later.columns:
        missing = later.index[later[ticker].isna()]
        if len(missing):
            out[ticker] = missing[0]
    return out


# ---------------------------------------------------------------------------
# Building, saving and loading a dataset

@dataclasses.dataclass(frozen=True)
class Period:
    """The months the data covers. Prices start a month before first_estimate
    so the first monthly return can be computed. known_by is the last month
    the choice of stocks may look at: the end of the first estimation window,
    the month before the weights are first held."""

    first_estimate: pd.Timestamp = pd.Timestamp("2007-01-31")
    known_by: pd.Timestamp = pd.Timestamp("2009-12-31")
    last_month: pd.Timestamp = pd.Timestamp("2026-09-30")

    @property
    def price_start(self) -> str:
        return (self.first_estimate - pd.offsets.MonthBegin(2)).strftime("%Y-%m-%d")

    @property
    def price_end(self) -> str:
        return (self.last_month + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def build_dataset(cache: pathlib.Path, period: Period = Period(), size: int = 20, candidates: int = 25, refresh: bool = False) -> Dataset:
    """Downloads (or reads from the cache) every source and assembles a Dataset."""
    from . import sources

    holdings = parse_spy_schedule(sources.spy_filing(cache, refresh))
    names = ticker_map()
    top = holdings.head(candidates)
    tickers = [names[n] for n in top["name"] if n in names]
    daily = sources.prices([*tickers, sources.BENCHMARK], period.price_start, period.price_end, cache, refresh)
    monthly = pd.DataFrame({t: monthly_returns(frame) for t, frame in daily.items()}).loc[: period.last_month]

    universe = select_universe(top, names, monthly, period.first_estimate, period.known_by, size)
    sectors = parse_sector_table(sources.sector_page(cache, refresh)).set_index("ticker")["sector"]
    universe["sector"] = universe["ticker"].map(sectors)
    picked = universe[universe["chosen"]]
    if picked["sector"].isna().any():
        raise ValueError(f"no GICS sector for {', '.join(picked.loc[picked['sector'].isna(), 'ticker'])}")
    stopped = stops_trading(monthly[list(picked["ticker"])], period.known_by)
    if stopped:
        listed = ", ".join(f"{t} from {m:%b %Y}" for t, m in stopped.items())
        raise ValueError(
            f"no returns for {listed}. The backtest has no rule for selling a stock that leaves "
            "the market, so it stops here rather than swap in one that survived"
        )

    ff5, mom = sources.french_factors(cache, refresh)
    factors = combine_factors(parse_french_csv(ff5), parse_french_csv(mom)).loc[period.first_estimate : period.last_month]
    returns = monthly.loc[period.first_estimate :, list(picked["ticker"])]
    benchmark = monthly.loc[period.first_estimate :, sources.BENCHMARK].rename(BENCHMARK_COLUMN)
    return Dataset(returns, benchmark, factors, universe, holdings)


def last_complete_month(today) -> pd.Timestamp:
    """The last month end before today's month: on December 7, 2026 that is
    November 30, 2026. A month counts only once a later day has begun, so a
    run on a month's last day does not treat that day's close as known."""
    return (pd.Timestamp(today).normalize() - pd.offsets.MonthEnd(1)).normalize()


def build_live_dataset(cache: pathlib.Path, today=None, refresh: bool = True) -> tuple[Dataset, pd.DataFrame]:
    """The sample's 20 stocks, with prices and factors downloaded again.

    The stocks, their sectors and the SPY holdings come from data/sample,
    since the choice was made on data to December 2009 and does not change.
    Prices run to the close before `today` (end is exclusive), so a run
    during the trading day never sees an intraday price. Monthly returns
    stop at the last complete month; the daily adjusted closes are returned
    as well, for tracking the current month.
    """
    from . import sources

    today = pd.Timestamp(today if today is not None else pd.Timestamp.today()).normalize()
    sample = load_dataset(SAMPLE_DIR)
    tickers = list(sample.universe.loc[sample.universe["chosen"], "ticker"])
    period = Period(last_month=last_complete_month(today))
    daily = sources.prices([*tickers, sources.BENCHMARK], period.price_start, today.strftime("%Y-%m-%d"), cache, refresh)
    monthly = pd.DataFrame({t: monthly_returns(frame) for t, frame in daily.items()}).loc[: period.last_month]
    stopped = stops_trading(monthly[tickers], period.known_by)
    if stopped:
        listed = ", ".join(f"{t} from {m:%b %Y}" for t, m in stopped.items())
        raise ValueError(f"no returns for {listed}; the backtest has no rule for a stock that leaves the market")
    ff5, mom = sources.french_factors(cache, refresh)
    factors = combine_factors(parse_french_csv(ff5), parse_french_csv(mom)).loc[period.first_estimate : period.last_month]
    returns = monthly.loc[period.first_estimate :, tickers]
    benchmark = monthly.loc[period.first_estimate :, sources.BENCHMARK].rename(BENCHMARK_COLUMN)
    dataset = Dataset(returns, benchmark, factors, sample.universe, sample.holdings)
    validate(dataset)
    closes = pd.DataFrame({t: frame["Adj Close"].astype(float) for t, frame in daily.items()}).sort_index()
    closes = closes.rename(columns={sources.BENCHMARK: BENCHMARK_COLUMN})
    return dataset, closes


def save_dataset(dataset: Dataset, folder: pathlib.Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    table = dataset.returns.join(dataset.benchmark)
    table.round(10).to_csv(folder / "returns.csv", date_format="%Y-%m-%d")
    dataset.factors.round(6).to_csv(folder / "factors.csv", date_format="%Y-%m-%d")
    dataset.universe.to_csv(folder / "universe.csv", index=False)
    dataset.holdings.to_csv(folder / "spy_holdings_2009-09-30.csv", index=False)


def load_dataset(folder: pathlib.Path | str = SAMPLE_DIR) -> Dataset:
    """Reads a folder written by save_dataset and checks it is complete."""
    folder = pathlib.Path(folder)
    table = pd.read_csv(folder / "returns.csv", index_col="month", parse_dates=True)
    factors = pd.read_csv(folder / "factors.csv", index_col="month", parse_dates=True)
    universe = pd.read_csv(folder / "universe.csv", keep_default_na=False, na_values=[""])
    universe["chosen"] = universe["chosen"].astype(str).str.lower() == "true"
    holdings = pd.read_csv(folder / "spy_holdings_2009-09-30.csv")
    tickers = list(universe.loc[universe["chosen"], "ticker"])
    missing = set(tickers + [BENCHMARK_COLUMN]) - set(table.columns)
    if missing:
        raise ValueError(f"returns.csv has no column for {sorted(missing)}")
    dataset = Dataset(table[tickers], table[BENCHMARK_COLUMN], factors, universe, holdings)
    validate(dataset)
    return dataset


def validate(dataset: Dataset) -> None:
    """Stops on data that is missing or impossible: a gap in a return series,
    a return of -100% or worse, or factors with gaps inside their range."""
    returns = dataset.returns.join(dataset.benchmark)
    if returns.empty:
        raise ValueError("no returns")
    gaps = returns.columns[returns.isna().any()]
    if len(gaps):
        raise ValueError(f"missing monthly returns for {', '.join(gaps)}")
    if (returns.to_numpy() <= -1).any():
        raise ValueError("a monthly return of -100% or worse")
    expected = pd.date_range(returns.index[0], returns.index[-1], freq="ME")
    if len(expected) != len(returns) or not (expected == returns.index).all():
        raise ValueError("the return months are not consecutive")
    if dataset.factors.isna().any().any():
        raise ValueError("missing factor values")


def big_moves(returns: pd.DataFrame, threshold: float = 0.4) -> pd.DataFrame:
    """Monthly returns larger than threshold either way, for a person to check."""
    stacked = returns.rename_axis(index="month", columns="ticker").stack()
    flagged = stacked[np.abs(stacked) > threshold]
    return flagged.rename("return").reset_index()
