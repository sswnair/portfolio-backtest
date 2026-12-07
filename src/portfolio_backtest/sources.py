"""Downloads from public sources, cached as raw files in data/cache/.

This is the only module that touches the network. Every function saves the
file exactly as the source sends it, and reads it from the cache on later
runs, so a second run gives the same numbers as the first.

Sources
    SPY holdings   SPDR Trust, Series 1, annual report (Form N-30D) for the
                   year to September 30, 2009, from SEC EDGAR.
    Prices         Daily closes and adjusted closes from Yahoo Finance, via yfinance.
    Factors        Fama-French five factors (2x3) and momentum, monthly, from
                   the Kenneth R. French Data Library.
    Sectors        GICS sectors from Wikipedia's list of S&P 500 companies.
"""

from __future__ import annotations

import io
import os
import pathlib
import ssl
import time
import urllib.request
import zipfile

import pandas as pd

SPY_FILING_URL = "https://www.sec.gov/Archives/edgar/data/884394/000095012309066888/b77788a1nv30d.txt"
FF5_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip"
MOM_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip"
SECTORS_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
BENCHMARK = "^SP500TR"

USER_AGENT = "portfolio-backtest/0.1"
DEFAULT_CACHE = pathlib.Path("data/cache")


def sec_user_agent() -> str:
    """The SEC asks every automated request to name a contact, for example
    "Jane Doe jane@example.com". It is read from SEC_USER_AGENT so no address
    is stored in the code."""
    agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if not agent:
        raise RuntimeError(
            "Set SEC_USER_AGENT to your name and email before downloading from the SEC, "
            'for example: export SEC_USER_AGENT="Jane Doe jane@example.com"'
        )
    return agent


def _ssl_context() -> ssl.SSLContext:
    """Python from python.org on macOS ships without root certificates until
    its Install Certificates script is run, so use certifi's bundle when it
    is installed (yfinance brings it in)."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def fetch(url: str, path: pathlib.Path, user_agent: str = USER_AGENT, refresh: bool = False) -> bytes:
    """The bytes at url, saved to path the first time and read from there after."""
    if path.exists() and not refresh:
        return path.read_bytes()
    request = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(request, timeout=60, context=_ssl_context()) as response:
        body = response.read()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return body


def spy_filing(cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False) -> str:
    body = fetch(SPY_FILING_URL, cache / "sec" / "spy_n30d_2009-09-30.txt", sec_user_agent(), refresh)
    return body.decode("latin-1")


def _zipped_csv(url: str, path: pathlib.Path, refresh: bool) -> str:
    body = fetch(url, path, refresh=refresh)
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        return archive.read(name).decode("latin-1")


def french_factors(cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False) -> tuple[str, str]:
    """The five-factor and momentum CSV files, as text."""
    ff5 = _zipped_csv(FF5_URL, cache / "french" / "F-F_Research_Data_5_Factors_2x3_CSV.zip", refresh)
    mom = _zipped_csv(MOM_URL, cache / "french" / "F-F_Momentum_Factor_CSV.zip", refresh)
    return ff5, mom


def sector_page(cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False) -> str:
    return fetch(SECTORS_URL, cache / "wikipedia" / "List_of_SP500_companies.html", refresh=refresh).decode("utf-8")


def prices(tickers, start: str, end: str, cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Daily Close and Adj Close for each ticker from Yahoo Finance.

    Each ticker is cached as data/cache/prices/<ticker>.csv. Tickers are
    downloaded one at a time, because yfinance's threaded download can fail
    on its own timezone cache. end is exclusive, as in yfinance.
    """
    out = {}
    for ticker in tickers:
        path = cache / "prices" / f"{ticker}.csv"
        if path.exists() and not refresh:
            out[ticker] = pd.read_csv(path, index_col="Date", parse_dates=True)
            continue
        import yfinance as yf  # only needed when something has to be downloaded

        frame = yf.download(ticker, start=start, end=end, auto_adjust=False, actions=False, progress=False, threads=False)
        if frame.empty:
            raise RuntimeError(f"Yahoo Finance returned no prices for {ticker}")
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
        frame = frame[["Close", "Adj Close"]]
        frame.index.name = "Date"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path)
        out[ticker] = frame
        time.sleep(0.5)
    return out
