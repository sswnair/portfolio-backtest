# Portfolio construction backtest

[![tests](https://github.com/sswnair/portfolio-backtest/actions/workflows/tests.yml/badge.svg)](https://github.com/sswnair/portfolio-backtest/actions/workflows/tests.yml)

Builds a portfolio of the 20 largest US stocks of 2009 four ways: equal weight, minimum variance, maximum Sharpe and risk parity. It rebalances each one monthly after trading costs and measures it against the S&P 500 on data it was not built on. Then it regresses the returns on the Fama-French factors to see whether any extra return is real or just exposure to market, size, value, profitability, investment and momentum.

## What it does

1. Picks the stocks from the SPDR S&P 500 ETF Trust's holdings on September 30, 2009, as filed with the SEC. It takes the 20 largest whose monthly history goes back to January 2007. The choice looks at nothing after December 2009, so it can't favor the stocks that went on to do well.
2. Downloads daily adjusted closes from Yahoo Finance and turns them into monthly total returns. The S&P 500 total return index is the benchmark.
3. At each month end, estimates expected returns (36-month sample means) and the covariance matrix (Ledoit-Wolf shrinkage towards constant correlation) from the past 36 months only.
4. Sets four sets of weights, long only with at most 10% in a stock, and holds them for the next month. Weights drift with prices, and every rebalance pays 10 basis points on the value traded.
5. Reports CAGR, volatility, Sharpe, Sortino, maximum drawdown, beta, tracking error, information ratio, turnover, costs and sector weights.
6. Regresses each strategy's excess returns on the Fama-French five factors plus momentum, with Newey-West standard errors.
7. Shows why the optimized portfolios struggle. It compares each strategy in hindsight with the tradable version, sets maximum Sharpe's forecast of its own Sharpe ratio against what it earned, and measures how well past returns ranked future ones.
8. Writes a self-contained HTML report with inline SVG charts, and CSV files of every table behind it.
9. With `--live`, keeps the four portfolios running on new prices after the backtest's September 2026 end, and tracks them day by day against the S&P 500.

## How to run it

```bash
git clone https://github.com/sswnair/portfolio-backtest.git
cd portfolio-backtest
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

portfolio-backtest run --sample
```

The run prints a summary and writes `output/report.html` with its CSV files. `--sample` reads `data/sample` and needs no network.

To download everything again from the sources:

```bash
export SEC_USER_AGENT="Your Name you@example.com"
portfolio-backtest download
portfolio-backtest run
```

The SEC asks every automated request to name a contact, so the download reads one from `SEC_USER_AGENT`. Raw files are cached in `data/cache/` and reused on later runs; `--refresh` downloads them again. `python scripts/make_sample.py` rebuilds `data/sample` from the cache.

Options for `run`: `--window` (months behind each estimate, default 36), `--cap` (default 0.10), `--cost-bp` (default 10), `--no-shrink` (sample covariance instead of Ledoit-Wolf) and `--out`.

### Live

```bash
portfolio-backtest run --live
python scripts/make_figures.py
```

`--live` downloads the latest prices from Yahoo Finance and the latest Fama-French factors, keeps the 20 stocks from `data/sample` (they were chosen on data to December 2009 and don't change), and runs the same rules to the close before the run day. New months join the backtest once they are complete, and its measures cover every month that has a published risk-free rate, which the Kenneth French library adds a month or two later. From the close on September 30, 2026, the end of the first published run, the report also tracks each portfolio day by day: the weights set at each month end drift with prices through the month, and every month end gives exactly the backtest's net monthly return. The report shows the return of each since that date and the weights each holds this month, and `summary.json` has the numbers for the website. `--cached` reuses the prices in `data/cache/` instead of downloading them again. `scripts/make_figures.py` draws `docs/live.svg`, `docs/growth.svg` and `docs/hindsight.svg` from a run's output.

The live part of the website reruns this every weekday evening.

## What the sample shows

The sample is real data: monthly returns for the 20 stocks and the S&P 500 total return from January 2007 to September 2026, and the Ken French factors to August 2026. Results cover the 200 months from January 2010 to August 2026, all out of sample and net of costs. Turnover is one-way and leaves out the first purchase from cash.

| | CAGR | Volatility | Sharpe | Max drawdown | Beta | Turnover a year | Alpha a year (t) |
|---|---|---|---|---|---|---|---|
| Equal weight | 14.5% | 14.7% | 0.91 | -22.2% | 0.94 | 26% | +1.3% (1.33) |
| Minimum variance | 12.1% | 12.1% | 0.90 | -21.1% | 0.72 | 53% | +0.1% (0.08) |
| Maximum Sharpe | 12.7% | 13.4% | 0.86 | -22.4% | 0.84 | 115% | -0.8% (-0.61) |
| Risk parity | 13.7% | 13.4% | 0.92 | -21.0% | 0.86 | 29% | +0.9% (0.87) |
| S&P 500 | 14.4% | 14.4% | 0.91 | -23.9% | 1.00 | | -0.1% (-0.39) |

Equal weight, which needs no estimates, kept pace with the index. Maximum Sharpe, the only strategy that relies on forecasts of returns, had the lowest Sharpe ratio, trailed equal weight by 1.8 points a year and traded more than four times as much. No alpha is significant once the six factors are accounted for. The factors explain 83% to 91% of each strategy's monthly variation. The differences come from beta and factor tilts: equal weight leans to value, and minimum variance to profitable, conservatively investing companies.

The reason maximum Sharpe falls short is in its inputs:

- Fitted to the whole period in hindsight, maximum Sharpe weights would have earned a Sharpe ratio of 1.18. The tradable version earned 0.86.
- At each rebalance the optimizer expected a Sharpe ratio of 1.45 on average.
- A stock's past 36-month mean return ranked its next 12 months with an average rank correlation of 0.04, across 190 rebalances.
- The median 36-month mean return had a t-statistic of 1.06, so most estimates could not be told apart from zero.

The optimizer puts the most weight where the estimates are most wrong. Minimum variance and risk parity, which use only the covariance matrix, held up better. Covariances are much easier to estimate than means.

The data checks list four monthly moves larger than 40%. Bank of America fell 53% in January 2009 and rose 73% in March 2009, and Wells Fargo rose 41% in April 2009. Intel rose 114% in April 2026. Each was checked against the daily prices and is a real move. Philip Morris International, the 20th largest holding, was skipped because it only began trading in March 2008, so Goldman Sachs takes its place.

### Live since September 30, 2026

A live run on December 7, 2026, with prices to the close on December 4:

![Return of the four portfolios and the S&P 500 since September 30, 2026](docs/live.svg)

| Since September 30, 2026 | Return |
|---|---|
| Minimum variance | +4.7% |
| Risk parity | +2.5% |
| Maximum Sharpe | +0.1% |
| Equal weight | -0.4% |
| S&P 500 | -4.4% |

Over the same run the measured backtest grew to 201 months, January 2010 to September 2026, as the Ken French files added September's risk-free rate: equal weight 14.4% a year with a Sharpe ratio of 0.90, the S&P 500 14.3% and 0.91, maximum Sharpe 12.3% and 0.83.

## How it is organized

The package is in `src/portfolio_backtest`:

```
sources.py      downloads from the SEC, Yahoo Finance, Ken French and Wikipedia, cached in data/cache
data.py         parsers for each source, monthly returns, choosing the stocks, the sample folder, data checks
estimate.py     mean returns, sample covariance, Ledoit-Wolf shrinkage towards constant correlation
optimize.py     equal weight, minimum variance, maximum Sharpe, risk parity, risk contributions
backtest.py     the monthly loop: estimates, weights, drift, costs, and the in-hindsight comparison
metrics.py      CAGR, volatility, Sharpe, Sortino, drawdown, beta, tracking error, information ratio
factors.py      least squares with Newey-West standard errors, the factor regressions
diagnostics.py  how well past returns forecast future ones
pipeline.py     one full analysis, gathered for the report
report.py       the HTML report and CSV files
cli.py          the portfolio-backtest command
```

`sources.py` is the only module that touches the network. Everything else is pure functions on tables. `data/reference/tickers.csv` maps holding names in the SEC filing to Yahoo tickers. `scripts/make_sample.py` writes `data/sample` from the cache. `docs/formulas.md` lists every formula with its conventions and source.

## Sources

- SPDR Trust, Series 1 (the SPDR S&P 500 ETF Trust), annual report for the year to September 30, 2009, Form N-30D, SEC EDGAR: https://www.sec.gov/Archives/edgar/data/884394/000095012309066888/b77788a1nv30d.txt
- Yahoo Finance daily prices through yfinance, including the S&P 500 total return index `^SP500TR`: https://finance.yahoo.com
- Kenneth R. French Data Library, Fama-French five factors (2x3) and momentum, monthly: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- Wikipedia, List of S&P 500 companies, for GICS sectors: https://en.wikipedia.org/wiki/List_of_S%26P_500_companies
- Ledoit, O. and Wolf, M. (2004), "Honey, I Shrunk the Sample Covariance Matrix", Journal of Portfolio Management 30(4).
- Maillard, S., Roncalli, T. and Teiletche, J. (2010), "The Properties of Equally Weighted Risk Contribution Portfolios", Journal of Portfolio Management 36(4).
- DeMiguel, V., Garlappi, L. and Uppal, R. (2009), "Optimal Versus Naive Diversification", Review of Financial Studies 22(5).
- Fama, E. F. and French, K. R. (2015), "A Five-Factor Asset Pricing Model", Journal of Financial Economics 116(1).
- Newey, W. K. and West, K. D. (1987), "A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix", Econometrica 55(3).

## What it leaves out

- One stock list for the whole period. An index manager would refresh it each year. All 20 traded to the end of the test. Had one left the market, the run would stop with an error rather than quietly swap in a survivor, because the test has no rule yet for selling a delisted stock.
- Yahoo Finance is not an official record. Its adjusted closes treat spin-offs as if the proceeds were reinvested in the parent, which is close to, but not the same as, holding the spun-off shares.
- Sectors are today's GICS sectors, not the ones in force in 2009.
- Costs are a flat 10 basis points on value traded. There is no market impact, bid-ask spread model, tax or securities lending.
- Expected returns are plain sample means. Shrinking them, or using a model such as Black-Litterman, would help maximum Sharpe, and is a natural next step.
- The sample's measures run to August 2026, the last month with a published Treasury bill rate in the Ken French files when it was saved. A live run measures every month that has one.
- This is a portfolio project, not investment advice.

## Tests

```bash
pytest
```

116 tests, offline, in a few seconds. Every formula is checked against a small case worked out by hand. The Ledoit-Wolf intensity is checked against the paper's element-by-element formulas, the optimizers against their closed forms, and the parsers against fixtures in the source formats. A full run of the sample is checked against its expected numbers. The live tracking is checked on a two-stock case worked by hand, and the weights it sets for the current month against the ones a full run sets for the same month.

---

Sanjay Nair, CFA · [sswnair.github.io](https://sswnair.github.io)
