"""The HTML report and the CSV files behind it.

The report is one self-contained file: charts are inline SVG, styles and
the small hover script are inline, and nothing loads from the network.
"""

from __future__ import annotations

import html
import json
import math
import pathlib
import re

import numpy as np
import pandas as pd

from . import metrics
from .pipeline import Analysis, median_abs_t

LABELS = {
    "equal_weight": "Equal weight",
    "min_variance": "Minimum variance",
    "max_sharpe": "Maximum Sharpe",
    "risk_parity": "Risk parity",
    "S&P 500": "S&P 500",
    "SP500TR": "S&P 500",
    "S&P 500 top 20 by value": "The 20 stocks by 2009 value",
}
SERIES_VAR = {"equal_weight": "--s1", "min_variance": "--s2", "max_sharpe": "--s3", "risk_parity": "--s4", "S&P 500": "--bench"}
SECTOR_VARS = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6", "--s7", "--s8"]
FACTOR_LABELS = {"Mkt-RF": "Market", "SMB": "Size", "HML": "Value", "RMW": "Profitability", "CMA": "Investment", "Mom": "Momentum"}

W, PAD_L, PAD_R, PAD_T, PAD_B = 760, 56, 132, 16, 32


def label(name: str) -> str:
    return LABELS.get(name, name)


def lower(name: str) -> str:
    """A label for the middle of a sentence: "Maximum Sharpe" becomes "maximum Sharpe"."""
    text = label(name)
    return text if text.startswith("S&P") else text[0].lower() + text[1:]


def pct(x: float, digits: int = 1, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    value = round(x * 100, digits) + 0.0  # + 0.0 turns -0.0 into 0.0
    return f"{value:{'+' if sign else ''}.{digits}f}%"


def num(x: float, digits: int = 2, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    value = round(x, digits) + 0.0
    return f"{value:{'+' if sign else ''}.{digits}f}"


def esc(text) -> str:
    return html.escape(str(text))


# ---------------------------------------------------------------------------
# Charts

def _ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / count
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.ceil(lo / step) * step
    return [round(start + i * step, 10) for i in range(int((hi - start) / step) + 1)]


def line_chart(series: dict[str, pd.Series], chart_id: str, fmt, height: int = 300, log: bool = False, ticks=None, baseline=None, end_labels: bool = True, daily: bool = False) -> str:
    """Lines over months with a hover crosshair. series maps name to a
    Series indexed by month; all share one index. With daily=True the index
    is trading days and the axis marks the first day and each new month."""
    index = next(iter(series.values())).index
    values = {k: v.to_numpy(dtype=float) for k, v in series.items()}
    transform = np.log if log else (lambda a: a)
    all_y = np.concatenate([transform(v) for v in values.values()])
    lo, hi = float(all_y.min()), float(all_y.max())
    pad = (hi - lo) * 0.05 or 1.0
    lo, hi = lo - pad, hi + pad
    if baseline is not None:
        hi = max(hi, transform(np.array([baseline]))[0])
    plot_w, plot_h = W - PAD_L - PAD_R, height - PAD_T - PAD_B
    n = len(index)

    def x(i):
        return PAD_L + plot_w * i / max(n - 1, 1)

    def y(v):
        return PAD_T + plot_h * (1 - (transform(np.asarray(v)) - lo) / (hi - lo))

    parts = [f'<svg viewBox="0 0 {W} {height}" class="chart" role="img" id="{chart_id}">']
    tick_values = ticks if ticks is not None else _ticks(lo, hi)
    for t in tick_values:
        yy = float(y(t))
        if PAD_T - 1 <= yy <= PAD_T + plot_h + 1:
            parts.append(f'<line x1="{PAD_L}" x2="{PAD_L + plot_w}" y1="{yy:.1f}" y2="{yy:.1f}" class="grid"/>')
            parts.append(f'<text x="{PAD_L - 8}" y="{yy + 4:.1f}" class="axis" text-anchor="end">{esc(fmt(t))}</text>')
    if daily:
        last_x = -1e9
        for i, d in enumerate(index):
            if (i == 0 or d.month != index[i - 1].month) and x(i) - last_x > 60:
                parts.append(f'<text x="{x(i):.1f}" y="{height - 10}" class="axis" text-anchor="middle">{d:%b} {d.day}</text>' if i == 0 else f'<text x="{x(i):.1f}" y="{height - 10}" class="axis" text-anchor="middle">{d:%b}</text>')
                last_x = x(i)
    else:
        years = sorted({d.year for d in index})
        step = 2 if len(years) > 10 else 1
        for year in years[::step]:
            i = next(k for k, d in enumerate(index) if d.year == year)
            parts.append(f'<text x="{x(i):.1f}" y="{height - 10}" class="axis" text-anchor="middle">{year}</text>')
    parts.append(f'<line x1="{PAD_L}" x2="{PAD_L + plot_w}" y1="{PAD_T + plot_h}" y2="{PAD_T + plot_h}" class="baseline"/>')

    ends = []
    for name, v in values.items():
        points = " ".join(f"{x(i):.1f},{float(y(val)):.1f}" for i, val in enumerate(v))
        dash = ' stroke-dasharray="5 4"' if name == "S&P 500" else ""
        parts.append(f'<polyline points="{points}" class="line" style="stroke:var({SERIES_VAR.get(name, "--s1")})"{dash}/>')
        ends.append([float(y(v[-1])), name, v[-1]])
    # direct labels at the line ends, nudged apart so they do not overlap
    ends.sort()
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 14)
    # a label pushed off its line gets a leader back to the line's end
    nudged = any(yy > float(y(last)) + 0.5 for yy, _, last in ends)
    end_x = x(n - 1)
    for yy, name, last in ends if end_labels else []:
        color = SERIES_VAR.get(name, "--s1")
        parts.append(f'<circle cx="{end_x:.1f}" cy="{float(y(last)):.1f}" r="4" class="dot" style="fill:var({color})"/>')
        if nudged:
            parts.append(f'<polyline points="{end_x + 6:.1f},{float(y(last)):.1f} {end_x + 10:.1f},{yy:.1f} {end_x + 13:.1f},{yy:.1f}" class="leader" style="stroke:var({color})"/>')
        parts.append(f'<text x="{end_x + (16 if nudged else 8):.1f}" y="{yy + 4:.1f}" class="direct">{esc(label(name))} {esc(fmt(last))}</text>')

    payload = {
        "x0": PAD_L,
        "w": plot_w,
        "top": PAD_T,
        "h": plot_h,
        "dates": [f"{d:%b} {d.day}, {d.year}" if daily else d.strftime("%b %Y") for d in index],
        "series": [{"name": label(k), "color": SERIES_VAR.get(k, "--s1"), "values": [fmt(val) for val in v]} for k, v in values.items()],
    }
    parts.append(f'<line class="crosshair" x1="0" x2="0" y1="{PAD_T}" y2="{PAD_T + plot_h}" visibility="hidden"/>')
    parts.append(f'<rect class="hit" x="{PAD_L}" y="{PAD_T}" width="{plot_w}" height="{plot_h}" data-line=\'{esc(json.dumps(payload))}\'/>')
    parts.append("</svg>")
    return "\n".join(parts)


def bar_chart(rows: list[tuple[str, float, str]], fmt, chart_id: str, errors: list[float] | None = None, row_h: int = 30, zero_line: bool = True) -> str:
    """Horizontal bars, one per row: (label, value, color variable). Optional
    error whiskers of +/- errors[i]."""
    lo = min(0.0, *(v - (errors[i] if errors else 0) for i, (_, v, _) in enumerate(rows)))
    hi = max(0.0, *(v + (errors[i] if errors else 0) for i, (_, v, _) in enumerate(rows)))
    pad = (hi - lo) * 0.08 or 1.0
    lo, hi = lo - (pad if lo < 0 else 0), hi + pad
    left, right = 170, 80
    plot_w = W - left - right
    height = PAD_T + row_h * len(rows) + 28

    def x(v):
        return left + plot_w * (v - lo) / (hi - lo)

    parts = [f'<svg viewBox="0 0 {W} {height}" class="chart" role="img" id="{chart_id}">']
    for t in _ticks(lo, hi, 5):
        parts.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{PAD_T}" y2="{height - 24}" class="grid"/>')
        parts.append(f'<text x="{x(t):.1f}" y="{height - 8}" class="axis" text-anchor="middle">{esc(fmt(t))}</text>')
    for i, (name, value, color) in enumerate(rows):
        top = PAD_T + i * row_h + 6
        bar_h = row_h - 12
        x0, x1 = sorted((x(0), x(value)))
        tip = f"{name}: {fmt(value)}" + (f" (plus or minus {fmt(errors[i])})" if errors else "")
        parts.append(f'<text x="{left - 10}" y="{top + bar_h / 2 + 4:.1f}" class="axis" text-anchor="end">{esc(name)}</text>')
        parts.append(f'<rect x="{x0:.1f}" y="{top}" width="{max(x1 - x0, 1):.1f}" height="{bar_h}" rx="4" style="fill:var({color})" data-tip="{esc(tip)}"/>')
        if errors:
            e0, e1 = x(value - errors[i]), x(value + errors[i])
            mid = top + bar_h / 2
            parts.append(f'<line x1="{e0:.1f}" x2="{e1:.1f}" y1="{mid}" y2="{mid}" class="whisker"/>')
            parts.append(f'<line x1="{e0:.1f}" x2="{e0:.1f}" y1="{mid - 5}" y2="{mid + 5}" class="whisker"/>')
            parts.append(f'<line x1="{e1:.1f}" x2="{e1:.1f}" y1="{mid - 5}" y2="{mid + 5}" class="whisker"/>')
        end = x(value + (errors[i] if errors else 0)) if value >= 0 else x(max(value + (errors[i] if errors else 0), 0))
        parts.append(f'<text x="{max(end, x(0)) + 6:.1f}" y="{top + bar_h / 2 + 4:.1f}" class="value">{esc(fmt(value))}</text>')
    if zero_line:
        parts.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{PAD_T}" y2="{height - 24}" class="baseline"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def paired_bars(groups: list[str], first: list[float], second: list[float], names: tuple[str, str], fmt, chart_id: str) -> str:
    """Two bars per group, for an in-sample and out-of-sample comparison."""
    rows = []
    for g, a, b in zip(groups, first, second):
        rows.append((f"{g}, {names[0]}", a, "--seq-light"))
        rows.append((f"{g}, {names[1]}", b, "--seq-dark"))
    return bar_chart(rows, fmt, chart_id, row_h=24)


def stacked_bars(table: pd.DataFrame, chart_id: str) -> str:
    """One 100% bar per row of table, split by its columns, with a 2px gap between segments."""
    left, right = 190, 20
    plot_w = W - left - right
    row_h = 34
    height = PAD_T + row_h * len(table) + 8
    parts = [f'<svg viewBox="0 0 {W} {height}" class="chart" role="img" id="{chart_id}">']
    colors = {c: SECTOR_VARS[i % len(SECTOR_VARS)] for i, c in enumerate(table.columns)}
    for r, (name, row) in enumerate(table.iterrows()):
        top = PAD_T + r * row_h + 6
        parts.append(f'<text x="{left - 10}" y="{top + 15}" class="axis" text-anchor="end">{esc(label(name))}</text>')
        x = float(left)
        for col, value in row.items():
            width = plot_w * value
            if width <= 0.5:
                continue
            parts.append(
                f'<rect x="{x + 1:.1f}" y="{top}" width="{max(width - 2, 0.5):.1f}" height="{row_h - 12}" rx="3" '
                f'style="fill:var({colors[col]})" data-tip="{esc(label(name))}, {esc(col)}: {pct(value)}"/>'
            )
            x += width
    parts.append("</svg>")
    keys = "".join(f'<span class="key"><b class="sq" style="background:var({colors[c]})"></b>{esc(c)}</span>' for c in table.columns)
    return f'<div class="legend-row">{keys}</div>' + "\n".join(parts)


def legend(names: list[str]) -> str:
    items = []
    for n in names:
        style = "dashed" if n == "S&P 500" else "solid"
        items.append(f'<span class="key"><i class="{style}" style="--c:var({SERIES_VAR.get(n, "--s1")})"></i>{esc(label(n))}</span>')
    return f'<div class="legend-row">{"".join(items)}</div>'


# ---------------------------------------------------------------------------
# Tables

def _is_number(text) -> bool:
    return bool(re.match(r"^[-+$]?\d", str(text))) or text == "n/a"


def table_html(frame: pd.DataFrame, formats: dict, index_label: str = "", first_col_labels: bool = True) -> str:
    """A table whose text columns are left-aligned and number columns right-aligned,
    judged by the first row."""
    first = frame.iloc[0] if len(frame) else None
    numeric = {c: first is not None and _is_number(f(first[c])) for c, f in formats.items()}
    head = f"<th>{esc(index_label)}</th>" + "".join(f'<th{"" if numeric[c] else " class=t"}>{esc(c)}</th>' for c in formats)
    body = []
    for idx, row in frame.iterrows():
        name = label(idx) if first_col_labels else idx
        cells = [f'<th scope="row">{esc(name)}</th>']
        for col, fmt in formats.items():
            cells.append(f'<td{"" if numeric[col] else " class=t"}>{esc(fmt(row[col]))}</td>')
        body.append(f"<tr>{''.join(cells)}</tr>")
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


# ---------------------------------------------------------------------------
# Findings

def findings(a: Analysis) -> list[str]:
    """Plain sentences drawn from the numbers."""
    s = a.summary
    strategies = [c for c in a.result.returns.columns]
    best = max(strategies, key=lambda k: s.loc[k, "sharpe"])
    out = []
    ew, ms, bench = s.loc["equal_weight"], s.loc["max_sharpe"], s.loc["S&P 500"]
    out.append(
        f"Equal weight grew {pct(ew['cagr'])} a year after costs, against {pct(bench['cagr'])} for the S&P 500 "
        f"and {pct(ms['cagr'])} for maximum Sharpe, the one strategy that relies on forecasts of returns."
    )
    out.append(
        f"{label(best)} had the highest Sharpe ratio, {num(s.loc[best, 'sharpe'])}, against {num(bench['sharpe'])} for the S&P 500. "
        f"The four strategies sit between {num(s.loc[strategies, 'sharpe'].min())} and {num(s.loc[strategies, 'sharpe'].max())}, "
        f"a spread that {len(a.months) / 12:.0f} years of monthly data cannot tell apart from luck."
    )
    mv = s.loc["min_variance"]
    out.append(
        f"Minimum variance did what it is built for: volatility of {pct(mv['volatility'])} against {pct(bench['volatility'])} "
        f"for the index, and a beta of {num(mv['beta'])}. It gave up return for that, {pct(mv['cagr'])} a year."
    )
    reg = a.regressions.loc[strategies]
    significant = [k for k in strategies if abs(reg.loc[k, "alpha_t"]) >= 2]
    alphas = ", ".join(f"{lower(k)} {pct(reg.loc[k, 'alpha'], 1, sign=True)} (t = {num(reg.loc[k, 'alpha_t'])})" for k in strategies)
    if significant:
        out.append(f"After the six factors, alpha is significant at the 5% level for {', '.join(lower(k) for k in significant)}. Annual alphas: {alphas}.")
    else:
        out.append(f"No strategy has an alpha that is significant at the 5% level once the six factors are accounted for. Annual alphas: {alphas}.")
    tilts = []
    for k in strategies:
        others = [f for f in FACTOR_LABELS if f != "Mkt-RF"]
        f = max(others, key=lambda c: abs(reg.loc[k, f"{c}_t"]))
        tilts.append(f"{lower(k)} {FACTOR_LABELS[f].lower()} {num(reg.loc[k, f], sign=True)}")
    out.append(
        f"The factors explain {pct(reg['r2'].min(), 0)} to {pct(reg['r2'].max(), 0)} of the monthly variation. What sets the strategies apart is "
        f"their market beta and factor tilts. The strongest tilt besides the market for each: {'; '.join(tilts)}."
    )
    hs = a.hindsight
    chk = a.max_sharpe_check
    out.append(
        f"With perfect hindsight, maximum Sharpe weights would have earned a Sharpe ratio of {num(hs.loc['max_sharpe', 'sharpe'])} over the same months. "
        f"At each rebalance the optimizer expected {num(chk['expected_sharpe'])} on average. It got {num(chk['realized_sharpe'])}."
    )
    out.append(
        f"The reason is in the inputs. A stock's average return over the past 36 months ranked its next 12 months with a rank correlation of "
        f"{num(a.skill.mean())} on average, right in {pct((a.skill > 0).mean(), 0)} of months. The median 36-month mean return had a t-statistic of "
        f"{num(median_abs_t(a))}, so most estimates could not be told apart from zero. An optimizer that trusts them leans on noise."
    )
    return out


# ---------------------------------------------------------------------------
# Live tracking

def day(date) -> str:
    """December 4, 2026 style."""
    date = pd.Timestamp(date)
    return f"{date:%B} {date.day}, {date.year}"


def live_section(a: Analysis) -> str:
    lv = a.live
    if lv is None:
        return ""
    names = [*a.result.returns.columns, "S&P 500"]
    gains = {n: lv.path[n] - 1.0 for n in names}
    chart = line_chart(gains, "live", lambda v: pct(v, 1, sign=True), height=280, baseline=0.0, daily=True)
    since = lv.returns
    order = sorted(names, key=lambda n: -since[n])
    rows = pd.DataFrame({"Return": [since[n] for n in order], "Against the S&P 500": [since[n] - since["S&P 500"] for n in order]}, index=[label(n) for n in order])
    returns_table = table_html(rows, {"Return": lambda v: pct(v, 1, sign=True), "Against the S&P 500": lambda v: pct(v, 1, sign=True)}, "Since " + day(lv.start), first_col_labels=False)
    held = lv.holdings.copy()
    held.columns = [label(c) for c in held.columns]
    names_by_ticker = a.dataset.universe.set_index("ticker")["name"]
    held = held.sort_values(label("max_sharpe"), ascending=False)
    held.index = [f"{names_by_ticker.get(t, t)} ({t})" for t in held.index]
    holdings_table = table_html(held, {c: (lambda v: pct(v, 1)) for c in held.columns}, "Stock", first_col_labels=False)
    best = order[0]
    return f"""
<h2>Live since {day(lv.start)}</h2>
<p>The backtest on this page was first published with data to September 2026. Since the close on {day(lv.start)} the same rules have kept running on new prices:
each month end every strategy sets new weights from the last {a.result.settings.window} months and pays its trading cost, and the weights drift with prices
through the month. Values to the close on {day(lv.end)}. {esc(label(best))} is ahead so far.</p>
{chart}
{legend(names)}
{returns_table}
<h3>Weights for {lv.month:%B %Y}</h3>
<p>Set at the close on {day(lv.month - pd.offsets.MonthEnd(1))} and held through the month as prices move.</p>
{holdings_table}
"""


def summary_json(a: Analysis) -> dict:
    """The numbers the website shows, from one run."""
    s = a.summary
    out = {
        "first_month": f"{a.months[0]:%Y-%m-%d}",
        "last_month": f"{a.months[-1]:%Y-%m-%d}",
        "months": int(len(a.months)),
        "returns_to": f"{a.dataset.returns.index[-1]:%Y-%m-%d}",
        "cost_bp": float(a.result.settings.cost_bp),
        "summary": {n: {k: float(s.loc[n, k]) for k in ("cagr", "volatility", "sharpe", "max_drawdown", "beta")} for n in s.index},
        "hindsight_sharpe": float(a.hindsight.loc["max_sharpe", "sharpe"]),
        "expected_sharpe": float(a.max_sharpe_check.get("expected_sharpe", float("nan"))),
        "realized_sharpe": float(a.max_sharpe_check.get("realized_sharpe", float("nan"))),
        "rank_correlation": float(a.skill.mean()),
    }
    if a.live is not None:
        lv = a.live
        out["live"] = {
            "start": f"{lv.start:%Y-%m-%d}",
            "end": f"{lv.end:%Y-%m-%d}",
            "month": f"{lv.month:%Y-%m-%d}",
            "returns": {n: float(v) for n, v in lv.returns.items()},
        }
    return out


# ---------------------------------------------------------------------------
# The page

CSS = """
:root {
  color-scheme: light;
  --bg: #fcfcfb; --panel: #ffffff; --ink: #0b0b0b; --ink-2: #52514e; --ink-3: #7a7974;
  --rule: #e4e3df; --grid: #ecebe7;
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100;
  --s5: #e87ba4; --s6: #008300; --s7: #6250d6; --s8: #e34948;
  --bench: #52514e; --seq-light: #86b6ef; --seq-dark: #1c5cab;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --bg: #1a1a19; --panel: #222220; --ink: #f0efec; --ink-2: #c3c2b7; --ink-3: #9a998f;
    --rule: #3a3a37; --grid: #2e2e2b;
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500;
    --s5: #d55181; --s6: #008300; --s7: #9085e9; --s8: #e66767;
    --bench: #c3c2b7; --seq-light: #6da7ec; --seq-dark: #256abf;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --bg: #1a1a19; --panel: #222220; --ink: #f0efec; --ink-2: #c3c2b7; --ink-3: #9a998f;
  --rule: #3a3a37; --grid: #2e2e2b;
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500;
  --s5: #d55181; --s6: #008300; --s7: #9085e9; --s8: #e66767;
  --bench: #c3c2b7; --seq-light: #6da7ec; --seq-dark: #256abf;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
main { max-width: 860px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 19px; margin: 40px 0 8px; padding-top: 16px; border-top: 1px solid var(--rule); }
h3 { font-size: 15px; margin: 20px 0 6px; }
p, li { color: var(--ink); }
.sub { color: var(--ink-2); margin: 0 0 16px; }
.note { color: var(--ink-2); font-size: 13px; }
ol.findings li { margin-bottom: 8px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 20px 0; }
.tile { background: var(--panel); border: 1px solid var(--rule); border-radius: 8px; padding: 12px 14px; }
.tile .k { color: var(--ink-2); font-size: 13px; }
.tile .v { font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; }
.table-wrap { overflow-x: auto; margin: 8px 0 4px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: 13.5px; }
th, td { padding: 6px 8px; border-bottom: 1px solid var(--rule); text-align: right; white-space: nowrap; }
thead th { white-space: normal; vertical-align: bottom; }
@media (min-width: 1120px) { .table-wrap { margin-left: -100px; margin-right: -100px; } }
th:first-child, td:first-child { text-align: left; }
thead th { color: var(--ink-2); font-weight: 600; }
tbody th { font-weight: 500; }
.chart { width: 100%; height: auto; display: block; margin: 4px 0; overflow: visible; }
.chart text { font-size: 12px; }
.chart .axis { fill: var(--ink-2); }
.chart .value, .chart .direct { fill: var(--ink); }
.chart .legend { fill: var(--ink-2); }
.key b.sq { display: inline-block; width: 12px; height: 12px; border-radius: 3px; }
td.t, th.t { text-align: left; }
.chart .grid { stroke: var(--grid); stroke-width: 1; }
.chart .baseline { stroke: var(--ink-3); stroke-width: 1; }
.chart .line { fill: none; stroke-width: 2; stroke-linejoin: round; }
.chart .dot { stroke: var(--bg); stroke-width: 2; }
.chart .leader { fill: none; stroke-width: 1; }
.chart .whisker { stroke: var(--ink); stroke-width: 1.5; }
.chart .crosshair { stroke: var(--ink-3); stroke-width: 1; }
.chart .hit { fill: transparent; cursor: crosshair; }
.chart [data-tip] { cursor: default; }
.legend-row { display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 8px 0 0; font-size: 13px; color: var(--ink-2); }
.key { display: inline-flex; align-items: center; gap: 6px; }
.key i { display: inline-block; width: 20px; height: 0; border-top: 2px solid var(--c); }
.key i.dashed { border-top-style: dashed; }
#tip { position: fixed; pointer-events: none; background: var(--panel); color: var(--ink); border: 1px solid var(--rule);
  border-radius: 6px; padding: 6px 9px; font-size: 12.5px; box-shadow: 0 2px 8px rgba(0,0,0,.12); display: none; z-index: 10;
  font-variant-numeric: tabular-nums; }
#tip .sw { display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 6px; }
details { margin: 8px 0; }
summary { cursor: pointer; color: var(--ink-2); }
code { font-size: 13px; }
"""

SCRIPT = """
(function () {
  var tip = document.getElementById('tip');
  function show(html, e) { tip.innerHTML = html; tip.style.display = 'block'; move(e); }
  function move(e) {
    var x = e.clientX + 14, y = e.clientY + 14, r = tip.getBoundingClientRect();
    if (x + r.width > window.innerWidth - 8) x = e.clientX - r.width - 14;
    if (y + r.height > window.innerHeight - 8) y = e.clientY - r.height - 14;
    tip.style.left = x + 'px'; tip.style.top = y + 'px';
  }
  function hide() { tip.style.display = 'none'; }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]; }); }
  document.querySelectorAll('[data-tip]').forEach(function (el) {
    el.addEventListener('mouseenter', function (e) { show(esc(el.getAttribute('data-tip')), e); });
    el.addEventListener('mousemove', move);
    el.addEventListener('mouseleave', hide);
  });
  document.querySelectorAll('rect.hit').forEach(function (rect) {
    var d = JSON.parse(rect.getAttribute('data-line')), svg = rect.ownerSVGElement, cross = svg.querySelector('.crosshair');
    var n = d.dates.length;
    rect.addEventListener('mousemove', function (e) {
      var pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
      var p = pt.matrixTransform(svg.getScreenCTM().inverse());
      var i = Math.max(0, Math.min(n - 1, Math.round((p.x - d.x0) / d.w * (n - 1))));
      var cx = d.x0 + d.w * i / Math.max(n - 1, 1);
      cross.setAttribute('x1', cx); cross.setAttribute('x2', cx); cross.setAttribute('visibility', 'visible');
      var rows = d.series.map(function (s) {
        return '<div><span class="sw" style="background:var(' + s.color + ')"></span>' + esc(s.name) + ': <b>' + esc(s.values[i]) + '</b></div>';
      });
      show('<div><b>' + esc(d.dates[i]) + '</b></div>' + rows.join(''), e);
    });
    rect.addEventListener('mouseleave', function () { cross.setAttribute('visibility', 'hidden'); hide(); });
  });
})();
"""


def render(a: Analysis) -> str:
    s = a.summary
    strategies = list(a.result.returns.columns)
    names = [*strategies, "S&P 500"]
    first, last = a.months[0], a.months[-1]
    r = a.returns
    settings = a.result.settings

    growth = {n: pd.Series(metrics.wealth(r[n]), index=r.index) for n in names}
    dd = {n: pd.Series(metrics.drawdowns(r[n]), index=r.index) for n in names}
    top = max(v.max() for v in growth.values())
    growth_ticks = [t for t in (1, 2, 3, 5, 7, 10, 15, 20) if t <= top * 1.05]

    perf = s.rename(index=label)
    perf_formats = {
        "CAGR": lambda v: pct(v),
        "Volatility": lambda v: pct(v),
        "Sharpe": lambda v: num(v),
        "Sortino": lambda v: num(v),
        "Max drawdown": lambda v: pct(v),
        "Beta": lambda v: num(v),
        "Tracking error": lambda v: pct(v),
        "Information ratio": lambda v: num(v),
        "Turnover a year": lambda v: pct(v, 0),
        "Cost a year": lambda v: pct(v, 2),
    }
    perf.columns = list(perf_formats.keys())
    perf_table = table_html(perf, perf_formats, "Strategy", first_col_labels=False)

    reg = a.regressions.loc[names]
    alpha_se = (reg["alpha"] / reg["alpha_t"]).abs()
    alpha_chart = bar_chart(
        [(label(n), reg.loc[n, "alpha"], SERIES_VAR[n]) for n in names],
        lambda v: pct(v, 1),
        "alpha",
        errors=list(1.96 * alpha_se),
    )
    loading_formats = {"Alpha a year": lambda v: pct(v, 2, sign=True), "t": lambda v: num(v)}
    reg_view = pd.DataFrame({"Alpha a year": reg["alpha"], "t": reg["alpha_t"]})
    for f, name in FACTOR_LABELS.items():
        reg_view[name] = [f"{num(c)} ({num(t)})" for c, t in zip(reg[f], reg[f"{f}_t"])]
        loading_formats[name] = lambda v: v
    reg_view["R squared"] = reg["r2"]
    loading_formats["R squared"] = lambda v: num(v)
    reg_table = table_html(reg_view, loading_formats, "Strategy")

    hs = a.hindsight
    sharpe_chart = paired_bars(
        [label(n) for n in strategies],
        [hs.loc[n, "sharpe"] for n in strategies],
        [s.loc[n, "sharpe"] for n in strategies],
        ("in hindsight", "out of sample"),
        lambda v: num(v),
        "hindsight",
    )

    sectors = a.sector_weights
    sector_chart = stacked_bars(sectors, "sectors")
    sector_table = table_html(sectors, {c: (lambda v: pct(v)) for c in sectors.columns}, "Average weight")

    universe = a.dataset.universe.copy()
    universe["Value on 2009-09-30"] = universe["value"].map(lambda v: f"${v / 1e6:,.0f}m")
    universe["Used"] = np.where(universe["chosen"], "yes", "no, " + universe["note"].astype(str))
    universe_view = universe.set_index("rank")[["name", "ticker", "sector", "Value on 2009-09-30", "Used"]]
    universe_view.columns = ["Holding", "Ticker", "GICS sector today", "Value on 2009-09-30", "Used"]
    universe_table = table_html(universe_view, {c: (lambda v: "" if pd.isna(v) else v) for c in universe_view.columns}, "Rank", first_col_labels=False)

    moves = a.big_moves.copy()
    if moves.empty:
        moves_html = "<p>No monthly return above 40% either way.</p>"
    else:
        moves.index = [f"{m:%b %Y}" for m in moves["month"]]
        moves = moves.rename(columns={"ticker": "Ticker", "return": "Return"})
        moves_html = table_html(moves[["Ticker", "Return"]], {"Ticker": str, "Return": lambda v: pct(v)}, "Month", first_col_labels=False)

    chk = a.max_sharpe_check
    skill = a.skill
    ew, ms = s.loc["equal_weight"], s.loc["max_sharpe"]
    tiles = [
        ("Equal weight, a year", pct(ew["cagr"])),
        ("S&P 500, a year", pct(s.loc["S&P 500", "cagr"])),
        ("Maximum Sharpe, a year", pct(ms["cagr"])),
        ("Forecast rank correlation", num(skill.mean())),
    ]
    tile_html = "".join(f'<div class="tile"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div></div>' for k, v in tiles)
    finding_html = "".join(f"<li>{esc(t)}</li>" for t in findings(a))
    n_stocks = a.dataset.returns.shape[1]
    reg_months = int(reg["months"].iloc[0])
    reg_first = a.result.returns.index.intersection(a.dataset.factors.index)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Portfolio construction backtest</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>Portfolio construction backtest</h1>
<p class="sub">{n_stocks} large US stocks weighted four ways, rebalanced monthly after {pct(settings.cost_bp / 10000, 2)} costs on value traded,
measured against the S&amp;P 500 total return from {first:%B %Y} to {last:%B %Y} ({len(a.months)} months), all out of sample.</p>

<div class="tiles">{tile_html}</div>

<h2>Findings</h2>
<ol class="findings">{finding_html}</ol>
{live_section(a)}

<h2>Performance</h2>
<p>Net of trading costs. Excess returns, Sharpe, Sortino and beta are measured over the one-month Treasury bill rate.
Tracking error and information ratio are against the S&amp;P 500 total return. Turnover is one-way and leaves out the first
purchase from cash, which the cost column includes.</p>
{perf_table}

<h3>Growth of $1</h3>
{legend(names)}
{line_chart(growth, "growth", lambda v: f"${v:,.2f}", height=320, log=True, ticks=growth_ticks)}
<p class="note">Log scale, so equal vertical distances are equal percentage moves.</p>

<h3>Drawdown from the previous peak</h3>
{legend(names)}
{line_chart(dd, "drawdown", lambda v: pct(v, 0), height=240, baseline=0.0, end_labels=False)}

<h2>Is the extra return real?</h2>
<p>Each strategy's monthly excess return is regressed on the Fama-French five factors and momentum over {reg_months} months
({reg_first[0]:%b %Y} to {reg_first[-1]:%b %Y}), with Newey-West standard errors over {int(reg["lags"].iloc[0])} lags.
The bars show annual alpha with a 95% confidence interval. An interval that crosses zero means the alpha cannot be told apart from none.</p>
{alpha_chart}
<p class="note">Factor loadings, with t-statistics in brackets.</p>
{reg_table}

<h2>Why the optimizers fall short</h2>
<p>An optimizer is only as good as its inputs. Maximum Sharpe needs expected returns, and 36 months of history give poor ones.
The chart sets each strategy's Sharpe ratio with weights fitted to the whole period, which cannot be traded, against what the
rolling, out-of-sample version earned after costs.</p>
{sharpe_chart}
<div class="legend-row"><span class="key"><i style="--c:var(--seq-light);border-top-width:8px"></i>In hindsight, no costs</span>
<span class="key"><i style="--c:var(--seq-dark);border-top-width:8px"></i>Out of sample, after costs</span></div>
<ul>
<li>At each rebalance, maximum Sharpe expected a Sharpe ratio of {num(chk["expected_sharpe"])} on average. It delivered {num(chk["realized_sharpe"])}.</li>
<li>Ranking stocks by their past 36-month mean return predicted the ranking of the next 12 months with an average rank correlation of {num(skill.mean())}
({len(skill)} rebalances, positive in {pct((skill > 0).mean(), 0)} of them).</li>
<li>The median absolute t-statistic of a stock's 36-month mean return was {num(median_abs_t(a))}. Below 2, the estimate cannot be told apart from zero.</li>
<li>Maximum Sharpe turned over {pct(ms["turnover"], 0)} of the portfolio a year, against {pct(ew["turnover"], 0)} for equal weight, because the estimates move every month.</li>
<li>Minimum variance and risk parity need no return forecasts. Covariances are much easier to estimate, and the Ledoit-Wolf shrinkage
put on average {pct(a.result.shrinkage.mean(), 0)} of the weight on the constant correlation target.</li>
</ul>

<h2>Sector exposure</h2>
<p>Average weight by GICS sector over the backtest, against the sector mix of the same {n_stocks} stocks by their 2009 value.</p>
{sector_chart}
{sector_table}

<h2>The stocks</h2>
<p>The {n_stocks} largest holdings of the SPDR S&amp;P 500 ETF Trust on September 30, 2009, the last holdings list it published before
the backtest starts. A holding is skipped only if its monthly history does not reach back to {a.dataset.returns.index[0]:%B %Y}, the start of
the first estimation window, so the choice uses nothing from after {a.result.returns.index[0] - pd.offsets.MonthEnd(1):%B %Y}. Every stock chosen
traded to the end of the test. Had one left the market, the run would stop with an error rather than quietly swap in a stock that survived.</p>
{universe_table}

<h2>Data checks</h2>
<p>Every month has a return for every stock and the benchmark. These monthly moves are larger than 40% either way and are listed so they can be
checked against the daily prices before the results are trusted.</p>
{moves_html}

<h2>Method and limits</h2>
<ul>
<li>Weights are set at each month end from the {settings.window} months that end there, and held through the next month. Long only, at most {pct(settings.cap, 0)} in a stock.</li>
<li>The covariance matrix is Ledoit-Wolf shrinkage towards constant correlation. Expected returns are 36-month sample means, and maximum Sharpe uses the mean Treasury bill rate over the window as the hurdle.</li>
<li>Costs are {settings.cost_bp:.0f} basis points of value traded, buys and sells, with weights drifting with prices between rebalances. Taxes, market impact and borrowing are left out.</li>
<li>Returns are in US dollars from Yahoo Finance adjusted closes, which reinvest dividends and treat spin-offs as reinvested in the parent.</li>
<li>Sectors are today's GICS sectors from Wikipedia. Some stocks were classed differently in 2009: Alphabet moved from Information Technology to Communication Services in 2018, when GICS widened the old Telecommunication Services sector that held AT&amp;T.</li>
<li>Measures cover {first:%b %Y} to {last:%b %Y}, the months with a published Treasury bill rate. One stock list for the whole period is a simplification: an index manager would refresh it each year.</li>
</ul>

<h2>Sources</h2>
<ul>
<li>SPDR Trust, Series 1, annual report for the year to September 30, 2009 (Form N-30D), SEC EDGAR.</li>
<li>Yahoo Finance daily prices, through yfinance; S&amp;P 500 total return index ^SP500TR.</li>
<li>Kenneth R. French Data Library: Fama-French five factors (2x3) and momentum, monthly.</li>
<li>Wikipedia, List of S&amp;P 500 companies, for GICS sectors.</li>
</ul>
<p class="note">Generated by portfolio-backtest. CSV files of every table sit next to this report.</p>
</main>
<div id="tip"></div>
<script>{SCRIPT}</script>
</body>
</html>
"""


def write_outputs(a: Analysis, out: pathlib.Path) -> pathlib.Path:
    """Writes report.html and the CSV files to out, and returns the report's path."""
    out.mkdir(parents=True, exist_ok=True)
    a.summary.rename(index=label).to_csv(out / "summary.csv", float_format="%.6f")
    a.hindsight.rename(index=label).to_csv(out / "summary_in_hindsight.csv", float_format="%.6f")
    a.returns.rename(columns=label).to_csv(out / "monthly_returns.csv", float_format="%.8f", date_format="%Y-%m-%d")
    a.regressions.rename(index=label).to_csv(out / "factor_regressions.csv", float_format="%.6f")
    a.sector_weights.rename(index=label).to_csv(out / "sector_weights.csv", float_format="%.6f")
    a.result.turnover.rename(columns=label).to_csv(out / "turnover.csv", float_format="%.6f", date_format="%Y-%m-%d")
    for s, w in a.result.weights.items():
        w.to_csv(out / f"weights_{s}.csv", float_format="%.6f", date_format="%Y-%m-%d")
    pd.DataFrame({"rank_correlation": a.skill, "shrinkage": a.result.shrinkage}).to_csv(out / "diagnostics.csv", float_format="%.6f", date_format="%Y-%m-%d")
    a.dataset.universe.to_csv(out / "universe.csv", index=False)
    a.big_moves.to_csv(out / "big_moves.csv", index=False, date_format="%Y-%m-%d")
    if a.live is not None:
        a.live.path.rename(columns=label).to_csv(out / "live_values.csv", float_format="%.8f", date_format="%Y-%m-%d")
        a.live.holdings.rename(columns=label).to_csv(out / "live_weights.csv", float_format="%.6f")
    (out / "summary.json").write_text(json.dumps(summary_json(a), indent=2) + "\n", encoding="utf-8")
    path = out / "report.html"
    path.write_text(render(a), encoding="utf-8")
    return path
