# Formulas

Returns are monthly, in decimals, total returns in US dollars. Annualizing uses 12 months a year: means times 12, standard deviations times sqrt(12). Standard deviations divide by T - 1 unless noted. rf is the one-month Treasury bill return from the Ken French files.

## Estimates (`estimate.py`)

| Quantity | Formula | Source |
|---|---|---|
| Mean return | mu_i = (1/T) sum_t r_it | |
| Sample covariance | S = X'X / (T - 1), X demeaned | |
| Constant correlation target | F_ii = s_ii, F_ij = r_bar sqrt(s_ii s_jj), r_bar the average correlation | Ledoit and Wolf (2004) |
| Shrunk covariance | Sigma = delta F + (1 - delta) S, with S over T | Ledoit and Wolf (2004) |
| Shrinkage intensity | delta = max(0, min(1, (pi - rho) / gamma / T)) | Ledoit and Wolf (2004), appendix |

## Weights (`optimize.py`)

All long only, fully invested, 0 <= w_i <= cap.

| Strategy | Problem | Source |
|---|---|---|
| Equal weight | w_i = 1/N | DeMiguel, Garlappi and Uppal (2009) |
| Minimum variance | min w' Sigma w | Markowitz (1952) |
| Maximum Sharpe | max (w' mu - rf) / sqrt(w' Sigma w) | Sharpe (1966), Tobin (1958) |
| Risk parity | w_i (Sigma w)_i / (w' Sigma w) = 1/N | Maillard, Roncalli and Teiletche (2010) |

Risk parity is solved by cyclical coordinate descent on Spinu's convex problem, min (1/2) y' Sigma y - (1/N) sum log y_i, with each coordinate the positive root of Sigma_ii y_i^2 + b_i y_i - 1/N = 0 (Griveau-Billion, Richard and Roncalli, 2013). If a weight breaks the cap, the capped weights with contributions closest to 1/N are used.

## Backtest (`backtest.py`)

| Quantity | Formula |
|---|---|
| Drift | w~_(t+1),i = w_t,i (1 + r_(t+1),i) / (1 + w_t' r_(t+1)) |
| Cost | c_t = (cost in bp / 10,000) sum_i abs(w_t,i - w~_t,i) |
| Net return | (1 - c_t)(1 + w_t' r_(t+1)) - 1 |
| One-way turnover | (1/2) sum_i abs(w_t,i - w~_t,i) |
| Turnover a year | 12 times the average one-way turnover, leaving out the first purchase from cash |

## Measures (`metrics.py`)

| Measure | Formula | Source |
|---|---|---|
| CAGR | (prod (1 + r_t))^(12/T) - 1 | |
| Volatility | std(r) sqrt(12) | |
| Sharpe | mean(r - rf) / std(r - rf) sqrt(12) | Sharpe (1994) |
| Downside deviation | sqrt((1/T) sum min(r - rf, 0)^2) sqrt(12) | Sortino and Price (1994) |
| Sortino | 12 mean(r - rf) / downside deviation | Sortino and Price (1994) |
| Drawdown | W_t / max_(s<=t) W_s - 1 | |
| Beta | cov(r - rf, b - rf) / var(b - rf) | |
| Tracking error | std(r - b) sqrt(12) | |
| Information ratio | 12 mean(r - b) / tracking error | Grinold and Kahn (2000) |

## Factor regressions (`factors.py`)

r_t - rf_t = alpha + b MKT + s SMB + h HML + r RMW + c CMA + m MOM + e_t, by least squares (Fama and French, 2015; Carhart, 1997).

Newey-West covariance: Var(b) = (X'X)^-1 S (X'X)^-1, with S = sum e_t^2 x_t x_t' + sum_(l=1..L) (1 - l/(L+1)) sum_t e_t e_(t-l) (x_t x_(t-l)' + x_(t-l) x_t') and L = floor(4 (T/100)^(2/9)) (Newey and West, 1987 and 1994). No small-sample scaling. p-values from Student's t with T - k degrees of freedom.

## Diagnostics (`diagnostics.py`)

| Measure | Formula |
|---|---|
| Forecast rank correlation | Spearman correlation across stocks of mu_i at a rebalance and the mean return over the next 12 months |
| t-statistic of a mean | mean / (std / sqrt(36)) over each 36-month window |
| Expected Sharpe of maximum Sharpe | average of (w' mu - rf) / sqrt(w' Sigma w) at each rebalance, times sqrt(12) |

## Live tracking (`live.py`)

From the close on September 30, 2026, value of 1 invested in a strategy, on day t of month m:

V_t = V_(m-1) × (1 - c_m) × Σ_i w_i,m × P_i,t / P_i,(m-1)

w_i,m are the weights set at the end of month m-1 from the previous 36 months, c_m the cost of trading to them (10 basis points of value traded), P_i,t stock i's adjusted close on day t, P_i,(m-1) its last close of month m-1, and V_(m-1) the value at that close. At a month end this is the backtest's net monthly return, (1 - c)(1 + w'r) - 1. For the month still running, the weights come from `backtest.next_weights`, the same estimate `backtest.run` makes for every month it holds. The S&P 500 line is the total return index divided by its close on September 30, 2026.

A month is complete once a later day has begun, so a run on December 7, 2026 holds months to November 30. Prices run to the close before the run day, so an intraday price is never used.

